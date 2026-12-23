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

route_softmax_topk: OffloadedMoEBlock.route's "softmax_topk" chain for one token (float cast,
softmax, top-k, sum, divide, cast: ~7 launches) in one. It has reductions, so it repeats torch's
order exactly: the softmax as torch's warp softmax (lane l holds elements l, l+32, ...; per-lane
sums in that order, then a butterfly over the lanes), exp as libdevice expf, IEEE division, and
the top-k weights summed (w0 + w2) + (w1 + w3) like torch's 4-wide reduce. Tied probabilities
come out in ascending id order (torch's bitonic sort leaves them in any order): their weights
are equal, so every weight and every logit is the same. MOE_NO_FUSED_ROUTE=1 turns it off.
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
ROUTE = triton is not None and os.environ.get("MOE_NO_FUSED_ROUTE", "") in ("", "0")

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

    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _route_softmax_topk(z_ptr, topi_ptr, topw_ptr, E: tl.constexpr, P: tl.constexpr,
                            WS: tl.constexpr, IT: tl.constexpr, LOG_WS: tl.constexpr,
                            K: tl.constexpr, KP: tl.constexpr, NORM: tl.constexpr):
        # p = softmax(float(z)) as torch's softmax_warp_forward computes it (WS lanes, IT
        # elements per lane, element it*WS + lane); then the K largest p, renormalized if NORM
        lane = tl.arange(0, WS)
        m = tl.full((WS,), float("-inf"), tl.float32)
        for it in tl.static_range(IT):
            idx = it * WS + lane
            m = tl.maximum(m, tl.load(z_ptr + idx, mask=idx < E, other=float("-inf")).to(tl.float32))
        mx = tl.max(m, axis=0)  # max is exact in any order
        s = tl.zeros((WS,), tl.float32)
        for it in tl.static_range(IT):  # per-lane sums in element order
            idx = it * WS + lane
            x = tl.load(z_ptr + idx, mask=idx < E, other=float("-inf")).to(tl.float32)
            s = s + libdevice.exp(x - mx)
        for i in tl.static_range(LOG_WS):  # butterfly: lane l += lane l ^ (WS >> (i + 1))
            s = tl.sum(tl.reshape(s, (2, WS >> (i + 1))), axis=0)
        tot = tl.sum(s, axis=0)  # one element left
        j = tl.arange(0, P)
        x = tl.load(z_ptr + j, mask=j < E, other=float("-inf")).to(tl.float32)
        p = tl.where(j < E, tl.math.div_rn(libdevice.exp(x - mx), tl.full((P,), 1.0, tl.float32) * tot), -1.0)
        kk = tl.arange(0, KP)
        wk = tl.zeros((KP,), tl.float32)
        ik = tl.zeros((KP,), tl.int64)
        for r in tl.static_range(K):  # largest first; ties: lowest id first
            v = tl.max(p, axis=0)
            i = tl.min(tl.where(p == v, j, P), axis=0)
            wk = tl.where(kk == r, v, wk)
            ik = tl.where(kk == r, i.to(tl.int64), ik)
            p = tl.where(j == i, -2.0, p)
        if NORM:
            w0 = tl.sum(tl.where(kk == 0, wk, 0.0), axis=0)
            w1 = tl.sum(tl.where(kk == 1, wk, 0.0), axis=0)
            if K == 2:
                den = w0 + w1
            else:  # K == 4
                w2 = tl.sum(tl.where(kk == 2, wk, 0.0), axis=0)
                w3 = tl.sum(tl.where(kk == 3, wk, 0.0), axis=0)
                den = (w0 + w2) + (w1 + w3)
            wk = tl.math.div_rn(wk, tl.full((KP,), 1.0, tl.float32) * den)
        tl.store(topi_ptr + kk, ik, mask=kk < K)
        tl.store(topw_ptr + kk, wk.to(topw_ptr.dtype.element_ty), mask=kk < K)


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


# Function: route_supported
# Params:
#     logits (Tensor [1, E]): one token's router logits.  k (int): top-k.  norm (bool): renormalize.
# Returns:
#     bool: True if route_softmax_topk gives the same weights as the torch chain for these.
def route_supported(logits, k: int, norm: bool) -> bool:
    return (ROUTE and logits.is_cuda and logits.dtype == torch.bfloat16 and logits.dim() == 2
            and logits.shape[0] == 1 and 2 <= logits.shape[1] <= 1024 and logits.is_contiguous()
            and k <= logits.shape[1] and (not norm or k in (2, 4)))


# Function: route_softmax_topk
# Params:
#     logits, k, norm: as in route_supported (check it first).
# Returns:
#     (topi [1, k] int64, topw [1, k] bf16): as OffloadedMoEBlock.route's softmax_topk branch.
# Usage:
#     topi, topw = route_softmax_topk(logits, self.top_k, self.norm_topk_prob)
def route_softmax_topk(logits, k: int, norm: bool):
    E = logits.shape[1]
    P = triton.next_power_of_2(E)
    WS = min(P, 32)
    topi = torch.empty((1, k), dtype=torch.long, device=logits.device)
    topw = torch.empty((1, k), dtype=logits.dtype, device=logits.device)
    _route_softmax_topk[(1,)](logits, topi, topw, E=E, P=P, WS=WS, IT=P // WS,
                              LOG_WS=WS.bit_length() - 1, K=k, KP=triton.next_power_of_2(k),
                              NORM=norm, num_warps=1)
    return topi, topw
