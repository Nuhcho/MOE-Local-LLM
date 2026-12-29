"""Quantized resident (non-expert) weights: attention, shared experts, lm_head, embedding.

After the experts went to NF4, the weights that stay on the GPU for every token dominated
decode: on Qwen1.5-MoE ~1.5 B bf16 parameters (attention q/k/v/o, the 5632-wide shared expert,
lm_head), ~3 GB read per token, while the routed experts read ~0.44 GB. This module shrinks them:

    QuantLinear "nf4"   4-bit codes + one float32 absmax per 64 weights (the expert format)
    QuantLinear "int8"  int8 codes + one float32 scale per output row      (lm_head, or all)
    PinnedEmbedding     the token embedding table stays in pinned RAM; a decode step reads one
                        row (H values) straight from it over PCIe (unified addressing)

Each weight w is stored as codes c and scales s, and used as  w' = round_dtype(level(c) · s):

    nf4:  w'[i] = bf16( NF4[c_i] · absmax[i // 64] )      (flat element order, like experts)
    int8: w'[n, k] = bf16( c[n, k] · scale[n] ),  scale[n] = max_k |w[n, k]| / 127

Two paths, like the NF4 experts:
    exact  (prefill, MOE_NF4_EXACT=1): dequantize w' into a scratch tensor, then F.linear.
           Bitwise equal to an HF model whose weights were replaced by w' (tests check it).
    fused  (decode, one token, CUDA + Triton): a GEMV kernel reads the codes and multiplies in
           registers; w' and each output are rounded like the exact path, only the fp32 sum
           order differs (within tolerance, same greedy tokens).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from . import nf4_kernel
from .quant import NF4, _pair_table, nf4_quantize

GROUP = 64  # NF4 group size, as for the experts
# CLI / suite default for --resident-quant: int8 matched experts-only NF4 quality on Qwen (KL vs bf16
# 0.0205 vs 0.0214). nf4 is faster (Qwen 143 -> 172 tok/s, 2026-12-22) at KL 0.06; mixes such as
# "int8,shared=nf4" sit in between: the user's choice. The library default stays None (bf16).
DEFAULT_RESIDENT_QUANT = "int8"
NF4_TILE = (4, 256, 1, 3)  # grouped NF4 GEMV: rows per program, pairs per step, warps, stages (~300 GB/s; int8 ~410)
INT8_BLOCK = 2**24  # weights quantized to int8 at a time while loading (64 MB in fp32)
LM_CHUNK = 32768  # exact int8 path: rows dequantized at a time (lm_head would be 0.6 GB at once)

if nf4_kernel.triton is not None:
    import triton
    import triton.language as tl
    from .nf4_kernel import _dot

    @triton.jit
    def _nf4_gemv(x_ptr, codes_ptr, scale_ptr, levels_ptr, bias_ptr, out_ptr, N, K,
                  HAS_BIAS: tl.constexpr, GROUP: tl.constexpr, BLOCK_N: tl.constexpr,
                  BLOCK_P: tl.constexpr, GROUPED: tl.constexpr):
        # out[n] = round( Σ_k x[k] · w'[n, k] (+ bias[n]) ),  w' unpacked in registers; GROUPED
        # (rows start on a group boundary) loads each group's scale once, like the experts
        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        rows64 = rows.to(tl.int64)
        ty = out_ptr.dtype.element_ty
        acc = _dot(codes_ptr, scale_ptr, levels_ptr, 0, 0, rows64, rmask, x_ptr, K, ty, GROUP, BLOCK_P, GROUPED)
        if HAS_BIAS:
            acc += tl.load(bias_ptr + rows64, mask=rmask, other=0.0).to(tl.float32)
        tl.store(out_ptr + rows64, acc.to(ty), mask=rmask)

    @triton.jit
    def _int8_gemv(x_ptr, q_ptr, scale_ptr, bias_ptr, out_ptr, N, K,
                   HAS_BIAS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        # out[n] = round( Σ_k x[k] · bf16(q[n, k] · scale[n]) (+ bias[n]) )
        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        rows64 = rows.to(tl.int64)
        ty = out_ptr.dtype.element_ty
        s = tl.load(scale_ptr + rows64, mask=rmask, other=0.0)
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            kmask = k < K
            m = rmask[:, None] & kmask[None, :]
            q = tl.load(q_ptr + rows64[:, None] * K + k[None, :], mask=m, other=0).to(tl.float32)
            w = (q * s[:, None]).to(ty).to(tl.float32)
            x = tl.load(x_ptr + k, mask=kmask, other=0.0).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1)
        if HAS_BIAS:
            acc += tl.load(bias_ptr + rows64, mask=rmask, other=0.0).to(tl.float32)
        tl.store(out_ptr + rows64, acc.to(ty), mask=rmask)

    @triton.jit
    def _pinned_gather(ids_ptr, W, out_ptr, H, BLOCK: tl.constexpr):
        # out[t, :] = W[ids[t], :], W in pinned host memory (read over PCIe)
        t = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = cols < H
        row = tl.load(ids_ptr + t).to(tl.int64)
        src = W.to(tl.pointer_type(out_ptr.dtype.element_ty))
        tl.store(out_ptr + t * H + cols, tl.load(src + row * H + cols, mask=m), mask=m)


GROUPS = ("attn", "shared", "mlp")  # attention projections, shared experts, dense MLPs
MODES = ("int8", "nf4", "none")


# Function: parse_spec
# Params:
#     value (str | None): "int8" / "nf4" / "none" for every group, or a mix: a base mode plus
#         per-group overrides, e.g. "int8,shared=nf4" or "attn=int8,shared=nf4".
# Returns:
#     dict[str, str] | None: group -> "int8" / "nf4" / "none" (none: stays in the model dtype);
#     None if nothing is quantized at all.
# Usage:
#     parse_spec("int8,shared=nf4")  -> {"attn": "int8", "shared": "nf4", "mlp": "int8"}
def parse_spec(value):
    if value is None:
        return None
    base, over = "none", {}
    for part in str(value).replace(" ", "").split(","):
        if not part:
            continue
        k, _, v = part.rpartition("=")
        if v not in MODES or (k and k not in GROUPS):
            raise ValueError(f"bad resident quant {value!r}: use int8 / nf4 / none, optionally "
                             f"with overrides like shared=nf4 (groups: {', '.join(GROUPS)})")
        if k:
            over[k] = v
        else:
            base = v
    spec = {g: over.get(g, base) for g in GROUPS}
    return None if all(m == "none" for m in spec.values()) else spec


# Function: resident_quant
# Params:
#     value (str | None): a --resident-quant value ("int8", "nf4", "none", or a mix like
#         "int8,shared=nf4") or None.
# Returns:
#     str | None: the load_offloaded_model argument (None if nothing is quantized).
# Description:
#     Validates the value (raises ValueError on a typo) and passes it on unchanged.
def resident_quant(value):
    return None if parse_spec(value) is None else value


# Function: check_spec
# Params:
#     value (str): a --resident-quant value.
# Returns:
#     str: value unchanged; raises ValueError (argparse reports it) if parse_spec rejects it.
# Usage:
#     p.add_argument("--resident-quant", type=check_spec, ...)
def check_spec(value: str) -> str:
    parse_spec(value)
    return value


# Function: target_group
# Params:
#     name (str): a quant target's module name.
# Returns:
#     str: its group in GROUPS.
def target_group(name: str) -> str:
    if ".shared_expert" in name:  # shared_expert or shared_experts
        return "shared"
    return "attn" if (".self_attn." in name or ".linear_attn." in name) else "mlp"


# Function: quantized_bytes
# Params:
#     shape (tuple[int, int]): [out, in] of a weight.
#     mode (str): "nf4" or "int8".
# Returns:
#     int: bytes its codes + scales take.
def quantized_bytes(shape, mode: str) -> int:
    n, k = shape
    if mode == "nf4":
        return n * k // 2 + 4 * (n * k // GROUP)
    return n * k + 4 * n


# Function: can_quantize
# Params:
#     shape (tuple[int, int]): [out, in] of a weight.
#     mode (str): "nf4" or "int8".
# Returns:
#     bool: whether the format fits (NF4 needs whole groups and an even row length).
def can_quantize(shape, mode: str) -> bool:
    n, k = shape
    return mode == "int8" or (k % 2 == 0 and (n * k) % GROUP == 0)


# Quantize to int8 with one scale per row, a block of rows at a time.
# A whole lm_head at once needs several fp32 copies (6.6 GB for Qwen4), which overflows VRAM.
def _int8_quantize(weight: torch.Tensor, device) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = weight.shape
    codes = torch.empty((rows, cols), dtype=torch.int8, device=device)
    scales = torch.empty(rows, dtype=torch.float32, device=device)

    step = max(1, INT8_BLOCK // cols)
    for a in range(0, rows, step):
        w = weight[a : a + step].to(device).float()
        scale = w.abs().amax(dim=1) / 127.0
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)  # all-zero rows
        codes[a : a + step] = torch.round(w / scale[:, None]).clamp_(-127, 127).to(torch.int8)
        scales[a : a + step] = scale
    return codes, scales


class QuantLinear(nn.Module):
    """A Linear whose weight is stored quantized (see the module docstring)."""

    # Function: __init__
    # Params:
    #     in_features, out_features (int): as nn.Linear.
    #     mode (str): "nf4" or "int8".
    #     runtime (Runtime | None): its nf4_fused flag picks fused vs exact (None: fused).
    # Returns:
    #     None
    # Description:
    #     An empty shell (no tensors); load() fills it. Building it on the meta device is fine.
    # Usage:
    #     q = QuantLinear(2048, 2048, "nf4", runtime); q.load(weight, bias, device)
    def __init__(self, in_features: int, out_features: int, mode: str, runtime=None):
        super().__init__()
        self.in_features, self.out_features, self.mode, self.runtime = in_features, out_features, mode, runtime
        self.codes = self.scales = self.bias = self.levels = self.table = None
        self.dtype = None

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, mode={self.mode}"

    # Function: load
    # Params:
    #     weight (Tensor [out, in]): the original weight (any device, the model dtype).
    #     bias (Tensor [out] | None): kept unquantized.
    #     device (torch.device): where the codes go.
    # Returns:
    #     QuantLinear: self.
    # Description:
    #     Quantizes on `device`, one weight at a time; int8 also goes in blocks of rows.
    def load(self, weight: torch.Tensor, bias, device) -> "QuantLinear":
        self.dtype = weight.dtype
        if self.mode == "nf4":
            self.codes, self.scales = nf4_quantize(weight.to(device), GROUP)
            self.levels, self.table = NF4.to(device), _pair_table(device)
        else:
            self.codes, self.scales = _int8_quantize(weight, device)
        self.bias = None if bias is None else bias.to(device=device, dtype=self.dtype)
        return self

    # Function: dequantized
    # Params:
    #     rows (slice | None): a row range (int8 only), or all rows.
    # Returns:
    #     Tensor [rows, in]: w' in the model dtype, exactly as the exact path uses it.
    def dequantized(self, rows=None) -> torch.Tensor:
        if self.mode == "int8":
            q, s = (self.codes, self.scales) if rows is None else (self.codes[rows], self.scales[rows])
            return (q.float() * s[:, None]).to(self.dtype)
        out = torch.empty(self.out_features * self.in_features, dtype=self.dtype, device=self.codes.device)
        if nf4_kernel.usable(out):  # bitwise equal to the torch path below
            nf4_kernel.dequantize_into(self.codes, self.scales, self.levels, out, GROUP)
        else:
            levels = self.table.index_select(0, self.codes.int())  # [numel/2, 2] float32
            out.copy_((levels.view(-1, GROUP) * self.scales[:, None]).view(-1))
        return out.view(self.out_features, self.in_features)

    def _fused(self, x) -> bool:
        if not (x.is_cuda and nf4_kernel.AVAILABLE and x.numel() == self.in_features):
            return False
        return self.runtime is None or self.runtime.nf4_fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._fused(x):
            xf = x.reshape(-1).contiguous()
            out = torch.empty(*x.shape[:-1], self.out_features, dtype=x.dtype, device=x.device)
            bias = self.bias if self.bias is not None else xf
            N, K = self.out_features, self.in_features
            if self.mode == "nf4":
                grouped = K % GROUP == 0
                bn, bp, warps, stages = NF4_TILE if grouped else (16, 128, 4, 3)
                _nf4_gemv[(triton.cdiv(N, bn),)](xf, self.codes, self.scales, self.levels, bias, out, N, K,
                                                 HAS_BIAS=self.bias is not None, GROUP=GROUP,
                                                 BLOCK_N=bn, BLOCK_P=bp, GROUPED=grouped,
                                                 num_warps=warps, num_stages=stages)
            else:
                _int8_gemv[(triton.cdiv(N, 32),)](xf, self.codes, self.scales, bias, out, N, K,
                                                  HAS_BIAS=self.bias is not None, BLOCK_N=32, BLOCK_K=256)
            return out
        if self.mode == "int8" and self.out_features > LM_CHUNK:  # lm_head: don't build 0.6 GB at once
            parts = []
            for a in range(0, self.out_features, LM_CHUNK):
                rows = slice(a, min(a + LM_CHUNK, self.out_features))
                parts.append(F.linear(x, self.dequantized(rows), None if self.bias is None else self.bias[rows]))
            return torch.cat(parts, dim=-1)
        return F.linear(x, self.dequantized(), self.bias)


class PinnedEmbedding(nn.Module):
    """nn.Embedding whose table lives in pinned RAM; the GPU reads the rows it needs."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
        self.table = None

    # Function: load
    # Params:
    #     weight (Tensor [V, H]): the embedding table (CPU), in the model dtype.
    # Returns:
    #     PinnedEmbedding: self.
    def load(self, weight: torch.Tensor) -> "PinnedEmbedding":
        self.table = weight.contiguous().pin_memory() if torch.cuda.is_available() else weight.contiguous()
        return self

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if not ids.is_cuda:
            return F.embedding(ids.cpu(), self.table).to(ids.device)
        ids_c = ids.contiguous()
        H = self.embedding_dim
        out = torch.empty(*ids.shape, H, dtype=self.table.dtype, device=ids.device)
        _pinned_gather[(ids_c.numel(), triton.cdiv(H, 1024))](ids_c, self.table.data_ptr(), out, H, BLOCK=1024)
        return out


# Function: quant_targets
# Params:
#     model: the HF model (meta is fine).
#     moe_layers (list[int]), moe_attr (str): which layers are MoE and the block's attribute.
#     spec (str | dict): the resident quant mode(s), as parse_spec takes / returns them.
# Returns:
#     dict[str, str]: name -> "nf4" / "int8" for the nn.Linear modules to quantize: attention
#     projections, the shared expert's projections and dense MLPs, each by its group's mode
#     ("none" groups are skipped). Routers and the shared-expert gate stay as they are (tiny,
#     and they decide which experts run).
def quant_targets(model, moe_layers, moe_attr: str, spec) -> dict[str, str]:
    spec = spec if isinstance(spec, dict) else parse_spec(spec) or {}
    out = {}
    for name in _linear_targets(model, moe_layers, moe_attr):
        mode = spec.get(target_group(name), "none")
        lin = model.get_submodule(name)
        if mode != "none" and can_quantize((lin.out_features, lin.in_features), mode):
            out[name] = mode
    return out


def _linear_targets(model, moe_layers, moe_attr: str) -> list[str]:
    out = []
    for i, layer in enumerate(model.model.layers):
        # full attention, or linear attention (Qwen4's gated delta-net layers)
        subs = [(n, getattr(layer, n)) for n in ("self_attn", "linear_attn") if hasattr(layer, n)]
        mlp = getattr(layer, moe_attr, None) if i in moe_layers else getattr(layer, "mlp", None)
        if i in moe_layers:
            for n in ("shared_expert", "shared_experts"):
                if isinstance(getattr(mlp, n, None), nn.Module):
                    subs.append((f"{moe_attr}.{n}", getattr(mlp, n)))
        elif mlp is not None:
            subs.append(("mlp", mlp))
        for prefix, mod in subs:
            for name, m in mod.named_modules():
                if isinstance(m, nn.Linear):
                    out.append(f"model.layers.{i}.{prefix}.{name}")
    return out
