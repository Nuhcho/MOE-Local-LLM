"""Small fused decode kernels (Triton) that stay bitwise equal to the torch ops they replace.

At ~130 tok/s each decode token runs ~1,500 kernels, and ~45 per layer are tiny elementwise
ops of 1-3 us each (mostly launch latency, even inside a CUDA graph). An elementwise chain has
no reduction, so a fused kernel can repeat torch's exact rounding: compute each op in fp32 and
round to the tensor dtype after every op, as torch does. The Triton compiler may drop a
`.to(bf16).to(float32)` round trip that feeds an add and contract the multiply and the add into
one FMA (seen on RoPE), so the kernels round with integer bit operations (_bf16) that it can't
fold. That trick is exact for bf16 only: fp16 and fp32 keep the torch ops.

rope_qk: HF's apply_rotary_pos_emb for one token, q and k in one launch instead of ~10:

    out[:D/2] = x1 * cos[:D/2] + (-x2) * sin[:D/2]      (rotate_half(x) = cat(-x2, x1))
    out[D/2:] = x2 * cos[D/2:] +   x1  * sin[D/2:]

MOE_NO_FUSED_ROPE=1 turns it off. tests/test_fused_ops.py checks it with torch.equal.
"""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # no Triton: callers keep the torch ops
    triton = None

ROPE = triton is not None and os.environ.get("MOE_NO_FUSED_ROPE", "") in ("", "0")

if triton is not None:

    @triton.jit
    def _bf16(x):
        # fp32 -> the nearest bf16 value (ties to even), still held in fp32; integer ops, so
        # the compiler can't fuse it away
        b = x.to(tl.int32, bitcast=True)
        b = (b + 0x7FFF + ((b >> 16) & 1)) & -65536
        return b.to(tl.float32, bitcast=True)

    @triton.jit
    def _rope_head(src, dst, cos_ptr, sin_ptr, HALF: tl.constexpr):
        d = tl.arange(0, HALF)
        ty = dst.dtype.element_ty  # bf16
        x1 = tl.load(src + d).to(tl.float32)
        x2 = tl.load(src + HALF + d).to(tl.float32)
        c1 = tl.load(cos_ptr + d).to(tl.float32)
        c2 = tl.load(cos_ptr + HALF + d).to(tl.float32)
        s1 = tl.load(sin_ptr + d).to(tl.float32)
        s2 = tl.load(sin_ptr + HALF + d).to(tl.float32)
        o1 = _bf16(x1 * c1) + _bf16(-x2 * s1)
        o2 = _bf16(x2 * c2) + _bf16(x1 * s2)
        tl.store(dst + d, o1.to(ty))
        tl.store(dst + HALF + d, o2.to(ty))

    @triton.jit
    def _rope_qk(q_ptr, k_ptr, cos_ptr, sin_ptr, qo_ptr, ko_ptr, HQ, D: tl.constexpr, HALF: tl.constexpr):
        # program h: head h of q (h < HQ) or head h - HQ of k; each product and the sum are
        # rounded to the output dtype, as torch's separate bf16 ops round them
        h = tl.program_id(0)
        if h < HQ:
            _rope_head(q_ptr + h * D, qo_ptr + h * D, cos_ptr, sin_ptr, HALF)
        else:
            _rope_head(k_ptr + (h - HQ) * D, ko_ptr + (h - HQ) * D, cos_ptr, sin_ptr, HALF)


# Function: rope_supported
# Params:
#     q, k (Tensor [1, heads, 1, D]): one token's query / key heads (views of the projections).
#     cos, sin (Tensor [1, 1, D]): the position's RoPE tables.
# Returns:
#     bool: True if rope_qk gives bitwise the result of apply_rotary_pos_emb for these.
def rope_supported(q, k, cos, sin) -> bool:
    D = q.shape[-1]
    return (ROPE and q.is_cuda and q.dtype == torch.bfloat16
            and k.dtype == q.dtype == cos.dtype == sin.dtype
            and q.shape[0] == 1 and q.shape[2] == 1 and k.shape[0] == 1 and k.shape[2] == 1
            and k.shape[-1] == D and cos.shape[-1] == D and sin.shape[-1] == D
            and cos.numel() == D and sin.numel() == D and D % 2 == 0 and (D // 2) & (D // 2 - 1) == 0
            and q.stride(1) == D and q.stride(3) == 1 and k.stride(1) == D and k.stride(3) == 1
            and cos.is_contiguous() and sin.is_contiguous())


# Function: rope_qk
# Params:
#     q, k, cos, sin: as in rope_supported (check it first).
# Returns:
#     (Tensor [1, HQ, 1, D], Tensor [1, HK, 1, D]): q and k after RoPE, contiguous.
# Usage:
#     q, k = rope_qk(q, k, cos, sin) if rope_supported(q, k, cos, sin) else apply_rotary_pos_emb(...)
def rope_qk(q, k, cos, sin):
    HQ, HK, D = q.shape[1], k.shape[1], q.shape[-1]
    qo = torch.empty((1, HQ, 1, D), dtype=q.dtype, device=q.device)
    ko = torch.empty((1, HK, 1, D), dtype=k.dtype, device=k.device)
    _rope_qk[(HQ + HK,)](q, k, cos, sin, qo, ko, HQ, D=D, HALF=D // 2, num_warps=1)
    return qo, ko
