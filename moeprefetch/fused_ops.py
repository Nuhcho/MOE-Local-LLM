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
    # Round fp32 to the nearest bf16 value (ties to even), still held in fp32. Uses integer ops so the
    # compiler can't merge the rounding away.
    @triton.jit
    def _bf16(x):
        bits = x.to(tl.int32, bitcast=True)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
        return bits.to(tl.float32, bitcast=True)

    # Rotate one head. Every product and sum is rounded, like torch's separate bf16 ops.
    @triton.jit
    def _rope_head(src, dst, cos_ptr, sin_ptr, HALF: tl.constexpr):
        dims = tl.arange(0, HALF)
        dtype = dst.dtype.element_ty  # bf16
        x1 = tl.load(src + dims).to(tl.float32)
        x2 = tl.load(src + HALF + dims).to(tl.float32)
        cos1 = tl.load(cos_ptr + dims).to(tl.float32)
        cos2 = tl.load(cos_ptr + HALF + dims).to(tl.float32)
        sin1 = tl.load(sin_ptr + dims).to(tl.float32)
        sin2 = tl.load(sin_ptr + HALF + dims).to(tl.float32)
        out1 = _bf16(x1 * cos1) + _bf16(-x2 * sin1)
        out2 = _bf16(x2 * cos2) + _bf16(x1 * sin2)
        tl.store(dst + dims, out1.to(dtype))
        tl.store(dst + HALF + dims, out2.to(dtype))

    # The first HQ programs do q's heads, the rest k's
    @triton.jit
    def _rope_qk(q_ptr, k_ptr, cos_ptr, sin_ptr, q_out_ptr, k_out_ptr, HQ, D: tl.constexpr, HALF: tl.constexpr):
        head = tl.program_id(0)
        if head < HQ:
            _rope_head(q_ptr + head * D, q_out_ptr + head * D, cos_ptr, sin_ptr, HALF)
        else:
            _rope_head(k_ptr + (head - HQ) * D, k_out_ptr + (head - HQ) * D, cos_ptr, sin_ptr, HALF)

    from triton.language.extra.cuda import libdevice

    # Softmax over the router logits, then the K largest, scaled to sum to 1 with NORM.
    # The order of every sum copies torch's own kernels, which keeps the result bitwise equal.
    @triton.jit
    def _route_softmax_topk(logits_ptr, ids_ptr, weights_ptr, E: tl.constexpr, E_PADDED: tl.constexpr,
                            LANES: tl.constexpr, PER_LANE: tl.constexpr, LOG_LANES: tl.constexpr,
                            K: tl.constexpr, K_PADDED: tl.constexpr, NORM: tl.constexpr):
        lane = tl.arange(0, LANES)
        lane_max = tl.full((LANES,), float("-inf"), tl.float32)
        for step in tl.static_range(PER_LANE):
            index = step * LANES + lane
            lane_max = tl.maximum(lane_max, tl.load(logits_ptr + index, mask=index < E,
                                                    other=float("-inf")).to(tl.float32))
        highest = tl.max(lane_max, axis=0)

        # Sum per lane in element order, then fold the lanes in half until one is left
        lane_sums = tl.zeros((LANES,), tl.float32)
        for step in tl.static_range(PER_LANE):
            index = step * LANES + lane
            logits = tl.load(logits_ptr + index, mask=index < E, other=float("-inf")).to(tl.float32)
            lane_sums = lane_sums + libdevice.exp(logits - highest)
        for i in tl.static_range(LOG_LANES):
            lane_sums = tl.sum(tl.reshape(lane_sums, (2, LANES >> (i + 1))), axis=0)
        total = tl.sum(lane_sums, axis=0)

        ids = tl.arange(0, E_PADDED)
        logits = tl.load(logits_ptr + ids, mask=ids < E, other=float("-inf")).to(tl.float32)
        probs = tl.where(ids < E, tl.math.div_rn(libdevice.exp(logits - highest),
                                                 tl.full((E_PADDED,), 1.0, tl.float32) * total), -1.0)

        # Largest first. Ties: lowest id first.
        ranks = tl.arange(0, K_PADDED)
        top_weights = tl.zeros((K_PADDED,), tl.float32)
        top_ids = tl.zeros((K_PADDED,), tl.int64)
        for rank in tl.static_range(K):
            best = tl.max(probs, axis=0)
            winner = tl.min(tl.where(probs == best, ids, E_PADDED), axis=0)
            top_weights = tl.where(ranks == rank, best, top_weights)
            top_ids = tl.where(ranks == rank, winner.to(tl.int64), top_ids)
            probs = tl.where(ids == winner, -2.0, probs)

        if NORM:
            w0 = tl.sum(tl.where(ranks == 0, top_weights, 0.0), axis=0)
            w1 = tl.sum(tl.where(ranks == 1, top_weights, 0.0), axis=0)
            if K == 2:
                weight_total = w0 + w1
            else:  # K == 4
                w2 = tl.sum(tl.where(ranks == 2, top_weights, 0.0), axis=0)
                w3 = tl.sum(tl.where(ranks == 3, top_weights, 0.0), axis=0)
                weight_total = (w0 + w2) + (w1 + w3)
            top_weights = tl.math.div_rn(top_weights, tl.full((K_PADDED,), 1.0, tl.float32) * weight_total)

        tl.store(ids_ptr + ranks, top_ids, mask=ranks < K)
        tl.store(weights_ptr + ranks, top_weights.to(weights_ptr.dtype.element_ty), mask=ranks < K)


# Can rope_qk do this step? Only one bf16 token on CUDA.
def rope_supported(q, k, cos, sin) -> bool:
    D = q.shape[-1]
    return (ROPE and q.is_cuda and q.dtype == torch.bfloat16
            and k.dtype == q.dtype == cos.dtype == sin.dtype
            and q.shape[0] == 1 and q.shape[2] == 1 and k.shape[0] == 1 and k.shape[2] == 1
            and k.shape[-1] == D and cos.shape[-1] == D and sin.shape[-1] == D
            and cos.numel() == D and sin.numel() == D and D % 2 == 0 and (D // 2) & (D // 2 - 1) == 0
            and q.stride(1) == D and q.stride(3) == 1 and k.stride(1) == D and k.stride(3) == 1
            and cos.is_contiguous() and sin.is_contiguous())


# HF's apply_rotary_pos_emb for one token, in one kernel
def rope_qk(q, k, cos, sin):
    HQ, HK, D = q.shape[1], k.shape[1], q.shape[-1]
    q_out = torch.empty((1, HQ, 1, D), dtype=q.dtype, device=q.device)
    k_out = torch.empty((1, HK, 1, D), dtype=k.dtype, device=k.device)
    _rope_qk[(HQ + HK,)](q, k, cos, sin, q_out, k_out, HQ, D=D, HALF=D // 2, num_warps=1)
    return q_out, k_out


# Can route_softmax_topk do this step? Only one bf16 token on CUDA.
def route_supported(logits, k: int, norm: bool) -> bool:
    return (ROUTE and logits.is_cuda and logits.dtype == torch.bfloat16 and logits.dim() == 2
            and logits.shape[0] == 1 and 2 <= logits.shape[1] <= 1024 and logits.is_contiguous()
            and k <= logits.shape[1] and (not norm or k in (2, 4)))


# The k most likely experts of one token and their weights
def route_softmax_topk(logits, k: int, norm: bool):
    E = logits.shape[1]
    E_padded = triton.next_power_of_2(E)
    lanes = min(E_padded, 32)
    expert_ids = torch.empty((1, k), dtype=torch.long, device=logits.device)
    expert_weights = torch.empty((1, k), dtype=logits.dtype, device=logits.device)
    _route_softmax_topk[(1,)](logits, expert_ids, expert_weights, E=E, E_PADDED=E_padded, LANES=lanes,
                              PER_LANE=E_padded // lanes, LOG_LANES=lanes.bit_length() - 1, K=k,
                              K_PADDED=triton.next_power_of_2(k), NORM=norm, num_warps=1)
    return expert_ids, expert_weights
