"""Fused NF4 dequantization kernel (Triton), used by quant.Dequantizer on CUDA/ROCm.

The plain-torch path makes four passes per expert: codes -> int32, a table lookup into a
float32 [numel] buffer, the multiply by the group scale, and the cast into the bf16 output.
This kernel reads the packed record once and writes the output once:

    byte_i  = codes[i // 2]
    code_i  = byte_i & 0xF  (i even)  or  byte_i >> 4  (i odd)
    w'_i    = NF4[code_i] * absmax[i // G]          float32 multiply (one rounding)
    out[i]  = w'_i cast to out's dtype              round-to-nearest-even (second rounding)

That is the same two roundings as the torch path, so the result is bitwise equal
(tests/test_quant.py checks it with torch.equal).

Decode (one token) also multiplies straight from the packed weights, the llama.cpp way
(LayerDecoder): each weight is unpacked in registers as it's used, so no unpacked copy is ever
written (4.9 MB read per Qwen expert instead of 4.9 + 17 + 17 MB), and all of a layer's
experts go in two launches instead of ~5 per expert:

    y[n] = Σ_k x[k] · bf16( NF4[code(n,k)] · absmax[(n·K + k) // G] )      fp32 sum

Each weight, matmul output, SiLU and product is rounded as the unpacked path rounds it, so the
only difference is the order of the fp32 sums: equal up to rounding, not bitwise (on Qwen:
mean KL 0.0018 from the exact path, top-1 agreement 98.8%). Unlike llama.cpp, activations stay
in the model dtype (no 8-bit activations). Runtime.nf4_fused / MOE_NF4_EXACT=1 picks the path.

Triton is optional (`pip install triton`, on Windows `triton-windows`). Without it, or on
CPU/MPS, AVAILABLE is False and Dequantizer keeps the torch path. MOE_NO_FUSED_DEQUANT=1
turns the kernel off.
"""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # not installed, or a broken install: keep the torch path
    triton = None

AVAILABLE = triton is not None and os.environ.get("MOE_NO_FUSED_DEQUANT", "") in ("", "0")
BLOCK = 4096

if triton is not None:

    @triton.jit
    def _nf4_dequant(codes_ptr, absmax_ptr, levels_ptr, out_ptr, numel,
                     GROUP: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = i < numel
        byte = tl.load(codes_ptr + i // 2, mask=mask, other=0).to(tl.int32)
        code = tl.where((i % 2) == 0, byte & 0xF, byte >> 4)
        level = tl.load(levels_ptr + code, mask=mask, other=0.0)
        scale = tl.load(absmax_ptr + i // GROUP, mask=mask, other=0.0)
        w = level * scale
        tl.store(out_ptr + i, w.to(out_ptr.dtype.element_ty), mask=mask)


    @triton.jit
    def _row_dot(buf_ptr, scale_ptr, levels_ptr, code_base, scale_base, rows64, rmask, x_ptr, K,
                 OUT_TY: tl.constexpr, GROUP: tl.constexpr, BLOCK_P: tl.constexpr):
        # Σ_k x[k] · w[row, k] in fp32 for BLOCK_N rows of a packed [*, K] weight; each weight
        # rounded to OUT_TY first, exactly as the unpacked path stores it.
        half = K // 2
        acc = tl.zeros(rows64.shape, dtype=tl.float32)
        for j0 in range(0, half, BLOCK_P):
            j = j0 + tl.arange(0, BLOCK_P)
            jmask = j < half
            m = rmask[:, None] & jmask[None, :]
            byte = tl.load(buf_ptr + code_base + rows64[:, None] * half + j[None, :], mask=m, other=0).to(tl.int32)
            e0 = rows64[:, None] * K + 2 * j[None, :]  # flat index of the pair's first weight
            s0 = tl.load(scale_ptr + scale_base + e0 // GROUP, mask=m, other=0.0)
            s1 = tl.load(scale_ptr + scale_base + (e0 + 1) // GROUP, mask=m, other=0.0)
            w0 = (tl.load(levels_ptr + (byte & 0xF), mask=m, other=0.0) * s0).to(OUT_TY).to(tl.float32)
            w1 = (tl.load(levels_ptr + (byte >> 4), mask=m, other=0.0) * s1).to(OUT_TY).to(tl.float32)
            x0 = tl.load(x_ptr + 2 * j, mask=jmask, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + 2 * j + 1, mask=jmask, other=0.0).to(tl.float32)
            acc += tl.sum(w0 * x0[None, :] + w1 * x1[None, :], axis=1)
        return acc

    @triton.jit
    def _moe_gate_up(x_ptr, buf_ptr, scale_ptr, levels_ptr, idx_ptr, a_ptr, H, I, STRIDE, SCALE0,
                     GROUP: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr):
        # program (row block, expert e): a[e, r] = silu(gate_r · x) * (up_r · x) for rows r of I
        e = tl.program_id(1)
        slot = tl.load(idx_ptr + e)
        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < I
        rows64 = rows.to(tl.int64)
        ty = a_ptr.dtype.element_ty
        code_base = slot * STRIDE
        scale_base = (slot * STRIDE) // 4 + SCALE0
        g = _row_dot(buf_ptr, scale_ptr, levels_ptr, code_base, scale_base, rows64, rmask, x_ptr, H,
                     ty, GROUP, BLOCK_P)
        u = _row_dot(buf_ptr, scale_ptr, levels_ptr, code_base, scale_base, rows64 + I, rmask, x_ptr, H,
                     ty, GROUP, BLOCK_P)
        g = g.to(ty).to(tl.float32)  # F.linear's output rounding
        u = u.to(ty).to(tl.float32)
        act = (g / (1.0 + tl.exp(-g))).to(ty).to(tl.float32)  # SiLU in fp32, rounded like torch
        tl.store(a_ptr + e * I + rows64, (act * u).to(ty), mask=rmask)

    @triton.jit
    def _moe_down_sum(a_ptr, buf_ptr, scale_ptr, levels_ptr, idx_ptr, w_ptr, out_ptr, NE, H, I, STRIDE,
                      CODE0, SCALE0, ACCUMULATE: tl.constexpr,
                      GROUP: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr):
        # program (row block): out[r] = Σ_e in order  w_e · (down_e[r] · a[e]), rounded after
        # every step like the unpacked path's out += y
        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < H
        rows64 = rows.to(tl.int64)
        ty = out_ptr.dtype.element_ty
        if ACCUMULATE:
            out = tl.load(out_ptr + rows64, mask=rmask, other=0.0).to(tl.float32)
        else:
            out = tl.zeros([BLOCK_N], dtype=tl.float32)
        for e in range(NE):
            slot = tl.load(idx_ptr + e)
            w = tl.load(w_ptr + tl.load(idx_ptr + NE + e)).to(tl.float32)
            y = _row_dot(buf_ptr, scale_ptr, levels_ptr, slot * STRIDE + CODE0, (slot * STRIDE) // 4 + SCALE0,
                         rows64, rmask, a_ptr + e * I, I, ty, GROUP, BLOCK_P)
            y = (y.to(ty).to(tl.float32) * w).to(ty).to(tl.float32)
            out = (out + y).to(ty).to(tl.float32)
        tl.store(out_ptr + rows64, out.to(ty), mask=rmask)


MAX_EXPERTS = 64  # routed experts per layer and token that one launch handles
BLOCK_N = 16
BLOCK_P = 128  # pairs per step = 256 weights of a row


class LayerDecoder:
    """One token through all of a layer's routed NF4 experts in two launches (decode only).

    1. _moe_gate_up, grid (I/BLOCK_N, experts): a[e] = SiLU(gate_e · x) * (up_e · x)
    2. _moe_down_sum, grid (H/BLOCK_N):        out = Σ_e (in the given order) w_e · (down_e · a[e])

    Experts are named by their device slot (cache.dev_buf rows) and their position in the
    token's top-k (for the routing weight). Both go to the GPU through a ring of RING pinned
    buffers; each entry's copy is followed by an event, and the entry is only rewritten once
    that copy has run (normally long done: run_experts syncs every layer), so a second batch
    in the same layer can't overwrite the first one's indices before the GPU has read them.
    """

    RING = 16

    # Function: __init__
    # Params:
    #     layout (StoreLayout): an NF4 store's sizes.
    #     dev_buf (Tensor uint8 [slots, slot_numel]): the cache's device tier.
    #     levels (Tensor float32 [16]): the NF4 table on the same device.
    # Returns:
    #     None
    # Usage:
    #     dec = LayerDecoder(cache.layout, cache.dev_buf, cache.dequant.levels)
    def __init__(self, layout, dev_buf, levels):
        self.H, self.I, self.G = layout.hidden, layout.intermediate, layout.group_size
        self.numel = layout.numel
        self.buf = dev_buf
        self.stride = dev_buf.stride(0)
        self.scales = dev_buf.view(-1).view(torch.float32)  # same memory, read as float32
        self.levels = levels
        self.code0 = 2 * self.I * self.H // 2  # down's codes start after gate_up's
        self.scale0 = (self.numel // 2) // 4  # absmax after all codes, in float32 units
        self.down_scale0 = self.scale0 + 2 * self.I * self.H // self.G
        self.host_idx = torch.empty((self.RING, 2 * MAX_EXPERTS), dtype=torch.int64, pin_memory=True)
        self.dev_idx = torch.empty((self.RING, 2 * MAX_EXPERTS), dtype=torch.int64, device=dev_buf.device)
        self.copied = [None] * self.RING  # event after each entry's last copy
        self.turn = 0

    # Function: supports
    # Params:
    #     layout (StoreLayout), dev_buf (Tensor), act (callable), x (Tensor [tokens, H]).
    # Returns:
    #     bool: True if this decoder can run the layer: Triton, a GPU, one token, SiLU, even
    #         H and I, and float32-aligned records (the scales are read as float32).
    # Usage:
    #     if LayerDecoder.supports(layout, cache.dev_buf, act, h): ...
    @staticmethod
    def supports(layout, dev_buf, act, x) -> bool:
        return (AVAILABLE and x.is_cuda and x.dim() == 2 and x.shape[0] == 1 and x.is_contiguous()
                and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and type(act).__name__ in ("SiLUActivation", "SiLU")
                and layout.hidden % 2 == 0 and layout.intermediate % 2 == 0
                and dev_buf.stride(0) % 4 == 0 and (layout.numel // 2) % 4 == 0)

    # Function: run
    # Params:
    #     x (Tensor [1, H]): the token's hidden state.
    #     slots (list[int]): device slots of the experts, in the order they are summed.
    #     positions (list[int]): each expert's position in the token's top-k.
    #     topw (Tensor [1, k]): routing weights.
    #     out (Tensor [1, H] | None): add into this (a second batch of the same layer); None = new.
    # Returns:
    #     Tensor [1, H]: Σ w_e · expert_e(x), in x's dtype.
    # Description:
    #     Two launches on the current stream, whatever the number of experts.
    # Usage:
    #     out = dec.run(h, [3, 9], [1, 0], topw)
    def run(self, x, slots, positions, topw, out=None):
        ne = len(slots)
        if ne > MAX_EXPERTS:
            raise ValueError(f"at most {MAX_EXPERTS} experts per launch")
        r = self.turn = (self.turn + 1) % self.RING
        if self.copied[r] is not None:
            self.copied[r].synchronize()  # that entry's previous copy has run
        host = self.host_idx[r]
        host[:ne] = torch.tensor(slots)
        host[ne : 2 * ne] = torch.tensor(positions)
        idx = self.dev_idx[r, : 2 * ne]
        idx.copy_(host[: 2 * ne], non_blocking=True)
        if self.copied[r] is None:
            self.copied[r] = torch.cuda.Event()
        self.copied[r].record()
        H, I = self.H, self.I
        a = torch.empty((ne, I), dtype=x.dtype, device=x.device)
        _moe_gate_up[(triton.cdiv(I, BLOCK_N), ne)](x, self.buf, self.scales, self.levels, idx, a, H, I,
                                                    self.stride, self.scale0, GROUP=self.G,
                                                    BLOCK_N=BLOCK_N, BLOCK_P=BLOCK_P)
        acc = out is not None
        if out is None:
            out = torch.empty((1, H), dtype=x.dtype, device=x.device)
        w = topw.reshape(-1)
        _moe_down_sum[(triton.cdiv(H, BLOCK_N),)](a, self.buf, self.scales, self.levels, idx, w, out, ne, H, I,
                                                 self.stride, self.code0, self.down_scale0, ACCUMULATE=acc,
                                                 GROUP=self.G, BLOCK_N=BLOCK_N, BLOCK_P=BLOCK_P)
        return out


# Function: usable
# Params:
#     out (Tensor): the destination buffer.
# Returns:
#     bool: True if the fused kernel can write into `out`.
# Description:
#     Needs Triton, a CUDA/ROCm tensor, contiguous memory, and a float dtype Triton stores.
# Usage:
#     if nf4_kernel.usable(scratch): ...
def usable(out: torch.Tensor) -> bool:
    return (AVAILABLE and out.is_cuda and out.is_contiguous()
            and out.dtype in (torch.bfloat16, torch.float16, torch.float32))


# Function: dequantize_into
# Params:
#     codes (Tensor uint8 [numel/2]): packed codes, on the GPU.
#     absmax (Tensor float32 [numel/G]): group scales, on the GPU.
#     levels (Tensor float32 [16]): the NF4 table, on the GPU.
#     out (Tensor [numel]): destination (bf16 / fp16 / fp32, contiguous).
#     group_size (int): G.
# Returns:
#     Tensor: `out`.
# Description:
#     One launch, on the current stream. Bitwise equal to the torch path (module docstring).
# Usage:
#     nf4_kernel.dequantize_into(codes, absmax, self.levels, scratch, 64)
def dequantize_into(codes, absmax, levels, out, group_size: int):
    n = out.numel()
    _nf4_dequant[(triton.cdiv(n, BLOCK),)](codes, absmax, levels, out, n,
                                           GROUP=group_size, BLOCK=BLOCK)
    return out
