"""Quantized resident (non-expert) weights: attention, shared experts, lm_head, embedding.

After the experts went to NF4, the weights that stay on the GPU for every token dominated
decode: on Qwen1.5-MoE ~1.5 B bf16 parameters (attention q/k/v/o, the 5632-wide shared expert,
lm_head), ~3 GB read per token, while the routed experts read ~0.44 GB. This module shrinks them:
    QuantLinear "nf4"   4-bit codes + one float32 absmax per 64 weights (the expert format)
    QuantLinear "int8"  int8 codes + one float32 scale per output row      (lm_head, or all)
    PinnedEmbedding     the token embedding table stays in pinned RAM; a decode step reads one
                        row (H values) straight from it over PCIe (unified addressing)

Each weight w is stored as codes c and scales s, and used as  w' = round_dtype(level(c) * s):
    nf4:  w'[i] = bf16( NF4[c_i] * absmax[i // 64] )      (flat element order, like experts)
    int8: w'[n, k] = bf16( c[n, k] * scale[n] ),  scale[n] = max over k of |w[n, k]| / 127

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
# Default of --resident-quant. int8 is as good as quantizing only the experts; nf4 is faster but
# loses more quality, and mixes such as "int8,shared=nf4" sit in between.
DEFAULT_RESIDENT_QUANT = "int8"
NF4_TILE = (4, 256, 1, 3)  # rows per program, pairs per step, warps, stages (rows on group boundaries)
INT8_BLOCK = 2**24  # weights quantized to int8 at a time while loading (64 MB in fp32)
LM_CHUNK = 32768  # rows unpacked at a time in the exact int8 path (all of lm_head would be 0.6 GB)

if nf4_kernel.triton is not None:
    import triton
    import triton.language as tl
    from .nf4_kernel import _dot

    # x times an NF4 weight (plus bias), unpacked as it goes
    @triton.jit
    def _nf4_gemv(x_ptr, codes_ptr, scale_ptr, levels_ptr, bias_ptr, out_ptr, N, K,
                  HAS_BIAS: tl.constexpr, GROUP: tl.constexpr, BLOCK_N: tl.constexpr,
                  BLOCK_P: tl.constexpr, GROUPED: tl.constexpr):
        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = rows < N
        rows64 = rows.to(tl.int64)
        dtype = out_ptr.dtype.element_ty

        total = _dot(codes_ptr, scale_ptr, levels_ptr, 0, 0, rows64, row_mask, x_ptr, K, dtype, GROUP, BLOCK_P,
                     GROUPED)
        if HAS_BIAS:
            total += tl.load(bias_ptr + rows64, mask=row_mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + rows64, total.to(dtype), mask=row_mask)

    # x times an int8 weight (plus bias). Each weight is rounded to the model dtype like in the exact path.
    @triton.jit
    def _int8_gemv(x_ptr, codes_ptr, scale_ptr, bias_ptr, out_ptr, N, K,
                   HAS_BIAS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = rows < N
        rows64 = rows.to(tl.int64)
        dtype = out_ptr.dtype.element_ty

        scale = tl.load(scale_ptr + rows64, mask=row_mask, other=0.0)
        total = tl.zeros([BLOCK_N], dtype=tl.float32)
        for start in range(0, K, BLOCK_K):
            cols = start + tl.arange(0, BLOCK_K)
            col_mask = cols < K
            mask = row_mask[:, None] & col_mask[None, :]
            codes = tl.load(codes_ptr + rows64[:, None] * K + cols[None, :], mask=mask, other=0).to(tl.float32)
            weight = (codes * scale[:, None]).to(dtype).to(tl.float32)
            x = tl.load(x_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            total += tl.sum(weight * x[None, :], axis=1)

        if HAS_BIAS:
            total += tl.load(bias_ptr + rows64, mask=row_mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + rows64, total.to(dtype), mask=row_mask)

    # Copy one table row per id. The table is in pinned RAM, which the GPU reads over PCIe.
    @triton.jit
    def _pinned_gather(ids_ptr, TABLE, out_ptr, H, BLOCK: tl.constexpr):
        token = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < H
        row = tl.load(ids_ptr + token).to(tl.int64)
        src = TABLE.to(tl.pointer_type(out_ptr.dtype.element_ty))
        tl.store(out_ptr + token * H + cols, tl.load(src + row * H + cols, mask=mask), mask=mask)


GROUPS = ("attn", "shared", "mlp")  # attention projections, shared experts, dense MLPs
MODES = ("int8", "nf4", "none")


# Turn "int8", "nf4" or a mix such as "int8,shared=nf4" into a mode per group (None = no quantizing)
def parse_spec(value):
    if value is None:
        return None
    base, overrides = "none", {}
    for part in str(value).replace(" ", "").split(","):
        if not part:
            continue
        group, _, mode = part.rpartition("=")
        if mode not in MODES or (group and group not in GROUPS):
            raise ValueError(f"bad resident quant {value!r}: use int8 / nf4 / none, optionally "
                             f"with overrides like shared=nf4 (groups: {', '.join(GROUPS)})")
        if group:
            overrides[group] = mode
        else:
            base = mode
    spec = {name: overrides.get(name, base) for name in GROUPS}
    return None if all(chosen == "none" for chosen in spec.values()) else spec


# Check the setting (ValueError on a typo) and return it, or None if it quantizes nothing
def resident_quant(value):
    return None if parse_spec(value) is None else value


# Check the setting and return it unchanged (for argparse)
def check_spec(value: str) -> str:
    parse_spec(value)
    return value


# Which group a layer's name belongs to
def target_group(name: str) -> str:
    if ".shared_expert" in name:  # shared_expert or shared_experts
        return "shared"
    return "attn" if (".self_attn." in name or ".linear_attn." in name) else "mlp"


# Bytes of a weight once quantized
def quantized_bytes(shape, mode: str) -> int:
    rows, cols = shape
    if mode == "nf4":
        return rows * cols // 2 + 4 * (rows * cols // GROUP)
    return rows * cols + 4 * rows


# NF4 needs whole bytes and whole groups
def can_quantize(shape, mode: str) -> bool:
    rows, cols = shape
    return mode == "int8" or (cols % 2 == 0 and (rows * cols) % GROUP == 0)


# Quantize to int8 with one scale per row, a block of rows at a time.
# A whole lm_head at once needs several fp32 copies (6.6 GB for Qwen4), which overflows VRAM.
def _int8_quantize(weight: torch.Tensor, device) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = weight.shape
    codes = torch.empty((rows, cols), dtype=torch.int8, device=device)
    scales = torch.empty(rows, dtype=torch.float32, device=device)

    step = max(1, INT8_BLOCK // cols)
    for start in range(0, rows, step):
        block = weight[start : start + step].to(device).float()
        scale = block.abs().amax(dim=1) / 127.0
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)  # all-zero rows
        codes[start : start + step] = torch.round(block / scale[:, None]).clamp_(-127, 127).to(torch.int8)
        scales[start : start + step] = scale
    return codes, scales


# A Linear layer whose weight is stored quantized (see the top of this file)
class QuantLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, mode: str, runtime=None):
        super().__init__()
        self.in_features, self.out_features, self.mode, self.runtime = in_features, out_features, mode, runtime
        self.codes = self.scales = self.bias = self.levels = self.table = None  # filled by load()
        self.dtype = None

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, mode={self.mode}"

    # Quantize the weight and keep it on `device`
    def load(self, weight: torch.Tensor, bias, device) -> "QuantLinear":
        self.dtype = weight.dtype
        if self.mode == "nf4":
            self.codes, self.scales = nf4_quantize(weight.to(device), GROUP)
            self.levels, self.table = NF4.to(device), _pair_table(device)
        else:
            self.codes, self.scales = _int8_quantize(weight, device)
        self.bias = None if bias is None else bias.to(device=device, dtype=self.dtype)
        return self

    # The weight as the layer uses it, unpacked (only some rows if given)
    def dequantized(self, rows=None) -> torch.Tensor:
        if self.mode == "int8":
            codes, scales = (self.codes, self.scales) if rows is None else (self.codes[rows], self.scales[rows])
            return (codes.float() * scales[:, None]).to(self.dtype)
        out = torch.empty(self.out_features * self.in_features, dtype=self.dtype, device=self.codes.device)

        # Both ways are bitwise equal
        if nf4_kernel.usable(out):
            nf4_kernel.dequantize_into(self.codes, self.scales, self.levels, out, GROUP)
        else:
            levels = self.table.index_select(0, self.codes.int())  # [numel/2, 2] float32
            out.copy_((levels.view(-1, GROUP) * self.scales[:, None]).view(-1))
        return out.view(self.out_features, self.in_features)

    # Decode reads the quantized weight directly, one token at a time
    def _fused(self, x) -> bool:
        if not (x.is_cuda and nf4_kernel.AVAILABLE and x.numel() == self.in_features):
            return False
        return self.runtime is None or self.runtime.nf4_fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # One token: straight from the quantized weight
        if self._fused(x):
            flat_input = x.reshape(-1).contiguous()
            out = torch.empty(*x.shape[:-1], self.out_features, dtype=x.dtype, device=x.device)
            bias = self.bias if self.bias is not None else flat_input
            N, K = self.out_features, self.in_features
            if self.mode == "nf4":
                grouped = K % GROUP == 0
                rows_per_block, pairs_per_step, warps, stages = NF4_TILE if grouped else (16, 128, 4, 3)
                _nf4_gemv[(triton.cdiv(N, rows_per_block),)](
                    flat_input, self.codes, self.scales, self.levels, bias, out, N, K,
                    HAS_BIAS=self.bias is not None, GROUP=GROUP, BLOCK_N=rows_per_block, BLOCK_P=pairs_per_step,
                    GROUPED=grouped, num_warps=warps, num_stages=stages)
            else:
                _int8_gemv[(triton.cdiv(N, 32),)](flat_input, self.codes, self.scales, bias, out, N, K,
                                                  HAS_BIAS=self.bias is not None, BLOCK_N=32, BLOCK_K=256)
            return out

        # lm_head: unpack a part at a time, all of it would take 0.6 GB
        if self.mode == "int8" and self.out_features > LM_CHUNK:
            parts = []
            for start in range(0, self.out_features, LM_CHUNK):
                rows = slice(start, min(start + LM_CHUNK, self.out_features))
                parts.append(F.linear(x, self.dequantized(rows), None if self.bias is None else self.bias[rows]))
            return torch.cat(parts, dim=-1)
        return F.linear(x, self.dequantized(), self.bias)


# An embedding whose table is in pinned RAM. The GPU reads the rows it needs over PCIe.
class PinnedEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
        self.table = None

    def load(self, weight: torch.Tensor) -> "PinnedEmbedding":
        self.table = weight.contiguous().pin_memory() if torch.cuda.is_available() else weight.contiguous()
        return self

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if not ids.is_cuda:
            return F.embedding(ids.cpu(), self.table).to(ids.device)
        flat_ids = ids.contiguous()
        H = self.embedding_dim
        out = torch.empty(*ids.shape, H, dtype=self.table.dtype, device=ids.device)
        _pinned_gather[(flat_ids.numel(), triton.cdiv(H, 1024))](flat_ids, self.table.data_ptr(), out, H, BLOCK=1024)
        return out


# Which Linear layers to quantize, and how: {name: mode}
def quant_targets(model, moe_layers, moe_attr: str, spec) -> dict[str, str]:
    spec = spec if isinstance(spec, dict) else parse_spec(spec) or {}
    out = {}
    for name in _linear_targets(model, moe_layers, moe_attr):
        mode = spec.get(target_group(name), "none")
        linear = model.get_submodule(name)
        if mode != "none" and can_quantize((linear.out_features, linear.in_features), mode):
            out[name] = mode
    return out


# Names of all Linear layers in attention, shared experts and dense MLPs
def _linear_targets(model, moe_layers, moe_attr: str) -> list[str]:
    out = []
    for index, layer in enumerate(model.model.layers):
        # full attention, or linear attention (Qwen4's gated delta-net layers)
        parts = [(attr, getattr(layer, attr)) for attr in ("self_attn", "linear_attn") if hasattr(layer, attr)]
        mlp = getattr(layer, moe_attr, None) if index in moe_layers else getattr(layer, "mlp", None)
        if index in moe_layers:
            for attr in ("shared_expert", "shared_experts"):
                if isinstance(getattr(mlp, attr, None), nn.Module):
                    parts.append((f"{moe_attr}.{attr}", getattr(mlp, attr)))
        elif mlp is not None:
            parts.append(("mlp", mlp))
        for prefix, part in parts:
            for name, module in part.named_modules():
                if isinstance(module, nn.Linear):
                    out.append(f"model.layers.{index}.{prefix}.{name}")
    return out
