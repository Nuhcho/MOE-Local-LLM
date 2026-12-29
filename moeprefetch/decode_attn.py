"""Split-K decode attention ("flash-decoding") for one query token.

PyTorch's attention for one query token runs one thread block per head, so on Qwen (16 heads)
it uses 16 of the GPU's 56 SMs and each walks the whole context alone: ~124 us per layer at 3k
tokens (~3 ms per token), ~2x the time to read the KV cache once. Here each head's context is
cut into SPLITS chunks of whole BS-token tiles (3k: 58 us per layer, ~420 GB/s; 8k: 317 -> 145):
    program (h, s): online softmax over chunk s of head h (fp32), writes its partial max m_s,
            sum l_s = sum of exp(score - m_s) and acc_s = sum of exp(score - m_s) * v
    combine: M = max of m_s,  out = sum of exp(m_s - M) * acc_s / sum of exp(m_s - M) * l_s

One launch: each program bumps a per-head counter after writing its partials, and the program
that finds itself last does the combine (and resets the counter). The combine always runs over
s = 0..SPLITS-1 in that order, whichever program is last, so results are the same run to run.
(A second combine kernel cost ~11 us of CPU per layer, 24 layers per token.) One split (short
contexts) writes the output directly. K/V are read in place through their strides: StreamingKVCache views and
plain tensors both work.

Registered with HF as "moe_decode" (mask builder: HF's sdpa mask). Single-token bf16 CUDA steps
with at least MIN_TOKENS of context use the kernel (SDPA is faster below that); everything else
(prefill, fp32, masks, batch > 1) calls HF's sdpa function unchanged, so the fp32 equivalence
tests are untouched. The offloaded model and DecodeStep call the same function, which keeps
DecodeStep == model() bitwise. Not bitwise equal to SDPA (another summation order, like the
fused NF4 decode; a deliberate exception). On by default;
MOE_NO_DECODE_ATTN=1 turns it off.
"""

from __future__ import annotations

import math
import os

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # no Triton: SDPA everywhere
    triton = None

AVAILABLE = triton is not None
ENABLED = AVAILABLE and os.environ.get("MOE_NO_DECODE_ATTN", "") in ("", "0")  # off: SDPA everywhere
BS = 64  # tokens per tile
TARGET_PROGRAMS = 128  # about 2 programs per compute unit on an RTX 4070 SUPER
MIN_TOKENS = 768  # below this many tokens SDPA is faster

# The token graph (#32) needs this kernel at every length, since SDPA can't be replayed at a new
# one. model() then uses it at every length too, to stay bitwise equal.
TOKEN_GRAPH = os.environ.get("MOE_NO_TOKEN_GRAPH", "") in ("", "0")
if TOKEN_GRAPH:
    MIN_TOKENS = 1
NAME = "moe_decode"

if triton is not None:
    # Attention of one head over one split of the context. With one split it writes the output, with
    # more the last split of a head to finish combines them all.
    # The length is *n_ptr + n_add. It changes every token, so Triton must not compile it in
    # (do_not_specialize), and reading it from GPU memory lets a recorded graph work at any length.
    @triton.jit(do_not_specialize=["n_add"])
    def _attn_part(q_ptr, k_ptr, v_ptr, out_ptr, part_ptr, done_ptr, n_ptr, n_add, scale, k_head_stride,
                   k_token_stride, v_head_stride, v_token_stride,
                   GROUP: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, SPLITS: tl.constexpr):
        length = tl.load(n_ptr).to(tl.int32) + n_add
        chunk = tl.cdiv(length, SPLITS * BS) * BS  # whole tiles per split
        head = tl.program_id(0)
        split = tl.program_id(1)
        kv_head = head // GROUP
        dims = tl.arange(0, D)
        tile = tl.arange(0, BS)

        # Running softmax: highest score, sum of the weights, weighted sum of the values
        query = tl.load(q_ptr + head * D + dims).to(tl.float32)
        highest = tl.max(tl.full((BS,), float("-inf"), tl.float32), axis=0)
        weight_sum = tl.sum(tl.zeros((BS,), tl.float32), axis=0)
        value_sum = tl.zeros((D,), tl.float32)
        start = split * chunk
        end = tl.minimum(start + chunk, length)
        for tile_start in range(start, end, BS):
            positions = tile_start + tile
            valid = positions < end
            keys = tl.load(k_ptr + kv_head * k_head_stride + positions[:, None] * k_token_stride + dims[None, :],
                           mask=valid[:, None], other=0.0)
            scores = tl.sum(keys.to(tl.float32) * query[None, :], axis=1) * scale
            scores = tl.where(valid, scores, float("-inf"))

            # Rescale the old sums when a new highest score turns up
            new_highest = tl.maximum(highest, tl.max(scores, axis=0))
            weights = tl.exp(scores - new_highest)
            rescale = tl.exp(highest - new_highest)
            values = tl.load(v_ptr + kv_head * v_head_stride + positions[:, None] * v_token_stride + dims[None, :],
                             mask=valid[:, None], other=0.0)
            weight_sum = weight_sum * rescale + tl.sum(weights, axis=0)
            value_sum = value_sum * rescale + tl.sum(weights[:, None] * values.to(tl.float32), axis=0)
            highest = new_highest

        if SPLITS == 1:
            tl.store(out_ptr + head * D + dims, (value_sum / weight_sum).to(out_ptr.dtype.element_ty))
        else:
            partial = part_ptr + (head * SPLITS + split) * (D + 2)
            tl.store(partial + dims, value_sum)
            tl.store(partial + D, highest)
            tl.store(partial + D + 1, weight_sum)
            tl.debug_barrier()  # everything above must be written before the counter goes up
            # acq_rel: the last program sees what all the others wrote
            if tl.atomic_add(done_ptr + head, 1, sem="acq_rel") == SPLITS - 1:
                _combine(part_ptr, out_ptr, head, D, SPLITS)
                tl.store(done_ptr + head, 0)  # ready for the next call (calls on one stream never overlap)

    # Combine the splits of one head, always in the same order. Empty splits have a highest of -inf.
    # .cg loads skip the L1 cache, which may hold old values of what the other programs wrote.
    @triton.jit
    def _combine(part_ptr, out_ptr, head, D: tl.constexpr, SPLITS: tl.constexpr):
        splits = tl.arange(0, SPLITS)
        dims = tl.arange(0, D)
        partial = part_ptr + (head * SPLITS + splits) * (D + 2)
        highest = tl.load(partial + D, cache_modifier=".cg")
        weight_sums = tl.load(partial + D + 1, cache_modifier=".cg")
        value_sums = tl.load(partial[:, None] + dims[None, :], cache_modifier=".cg")
        overall = tl.max(highest, axis=0)
        weights = tl.where(highest == float("-inf"), 0.0, tl.exp(highest - overall))
        out = tl.sum(value_sums * weights[:, None], axis=0) / tl.sum(weight_sums * weights, axis=0)
        tl.store(out_ptr + head * D + dims, out.to(out_ptr.dtype.element_ty))


# Can the kernel do this step? Only one bf16 token on CUDA, without a mask.
def supported(q, k, v, mask) -> bool:
    return (AVAILABLE and mask is None and q.is_cuda and q.dtype == torch.bfloat16
            and k.dtype == v.dtype == q.dtype and q.dim() == 4 and k.dim() == 4
            and q.shape[0] == 1 and q.shape[2] == 1 and k.shape[0] == 1 and k.shape[2] >= MIN_TOKENS
            and q.shape[1] % k.shape[1] == 0 and q.shape[-1] in (8, 16, 32, 64, 128, 256)
            and k.shape[-1] == q.shape[-1] and v.shape == k.shape
            and k.stride(-1) == 1 and v.stride(-1) == 1)


# How many splits each head's context gets (a power of two)
def splits_for(length: int, heads: int) -> int:
    wanted = max(1, min(-(-length // BS), TARGET_PROGRAMS // max(heads, 1)))
    return 1 << (wanted.bit_length() - 1)


# Attention for one token. n_ptr and n_add give the length from GPU memory (for the token graph).
def decode_attention(q, k, v, scale, n_ptr=None, n_add=None):
    H, D, length = q.shape[1], q.shape[-1], k.shape[2]
    out = torch.empty((1, 1, H, D), dtype=q.dtype, device=q.device)
    q = q.contiguous()
    splits = splits_for(capacity(k), H)
    partials, done = _scratch(q.device, H, splits, D) if splits > 1 else (out, out)

    if n_ptr is None:
        n_ptr, n_add = _zero(q.device), length

    _attn_part[(H, splits)](q, k, v, out, partials, done, n_ptr, n_add, scale, k.stride(1), k.stride(2),
                            v.stride(1), v.stride(2), GROUP=H // k.shape[1], D=D, BS=BS, SPLITS=splits,
                            num_warps=4)
    return out


# How many tokens the key buffer behind this view has room for
def capacity(k) -> int:
    D = k.shape[-1]
    if k.stride(2) == D and k.stride(1) % D == 0:
        return max(k.stride(1) // D, k.shape[2])
    return k.shape[2]


_zeros: dict = {}


# A zero in GPU memory, for when the length is passed in n_add
def _zero(device):
    zero = _zeros.get(device)
    if zero is None:
        zero = _zeros[device] = torch.zeros(1, dtype=torch.int64, device=device)
    return zero


_scratch_bufs: dict = {}


# Buffers for the splits' results and the per-head counters. Shared by all calls of one shape, so
# only one stream may run decode attention at a time.
def _scratch(device, H, splits, D):
    key = (device, H, splits, D)
    buffers = _scratch_bufs.get(key)
    if buffers is None:
        buffers = _scratch_bufs[key] = (torch.empty((H, splits, D + 2), dtype=torch.float32, device=device),
                                        torch.zeros(H, dtype=torch.int32, device=device))
    return buffers


# What HF calls as "moe_decode": the kernel when it can do the step, SDPA otherwise
def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    if supported(query, key, value, attention_mask):
        scale = scaling if scaling is not None else 1.0 / math.sqrt(query.shape[-1])
        return decode_attention(query, key, value, scale), None
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                  scaling=scaling, **kwargs)


_registered = False


# Register the attention with HF (once). False if it's turned off.
def register() -> bool:
    global _registered
    if not ENABLED:
        return False
    if not _registered:
        from transformers import AttentionInterface
        from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
        AttentionInterface.register(NAME, attention)
        AttentionMaskInterface.register(NAME, sdpa_mask)
        _registered = True
    return True
