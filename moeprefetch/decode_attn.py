"""Split-K decode attention ("flash-decoding") for one query token.

PyTorch's attention for one query token runs one thread block per head, so on Qwen (16 heads)
it uses 16 of the GPU's 56 SMs and each walks the whole context alone: ~124 us per layer at 3k
tokens (~3 ms per token), ~2x the time to read the KV cache once. Here each head's context is
cut into SPLITS chunks of whole BS-token tiles (3k: 58 us per layer, ~420 GB/s; 8k: 317 -> 145):

    program (h, s): online softmax over chunk s of head h (fp32), writes its partial max m_s,
            sum l_s = Σ exp(score - m_s) and acc_s = Σ exp(score - m_s) · v
    combine: M = max_s m_s,  out = Σ_s exp(m_s - M) acc_s / Σ_s exp(m_s - M) l_s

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
fused NF4 decode; a deliberate exception, user decision 2026-12-22). On by default;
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
# Qwen NF4 at 3k context: 106 -> 127 tok/s (2026-12-22). MOE_NO_DECODE_ATTN=1: SDPA everywhere.
ENABLED = AVAILABLE and os.environ.get("MOE_NO_DECODE_ATTN", "") in ("", "0")
BS = 64  # tokens per tile
TARGET_PROGRAMS = 128  # ~2 programs per SM on a 56-SM card (more made no difference at 1k-8k)
MIN_TOKENS = 768  # shorter contexts keep SDPA: faster there (RTX 4070 SUPER, Qwen: 25 vs 38 us at 512)
# the token graph (#32, DecodeStep's one graph per token; MOE_NO_TOKEN_GRAPH=1 turns it off) needs
# this kernel at every length, since SDPA can't be replayed at a new length; model() uses it too,
# to stay bitwise equal. End to end that costs nothing at short contexts (Qwen NF4, per-layer
# path: 150.0 vs 148.2 tok/s with SDPA below 768 tokens)
TOKEN_GRAPH = os.environ.get("MOE_NO_TOKEN_GRAPH", "") in ("", "0")
if TOKEN_GRAPH:
    MIN_TOKENS = 1
NAME = "moe_decode"

if triton is not None:

    # n and chunk change every token: no value specialization, or Triton compiles new variants
    # mid-generation (seen as 96 -> 126 tok/s over three runs while its disk cache filled)
    @triton.jit(do_not_specialize=["n_add"])
    def _attn_part(q_ptr, k_ptr, v_ptr, out_ptr, part_ptr, cnt_ptr, n_ptr, n_add, scale, k_sh, k_st, v_sh, v_st,
                   GROUP: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, SPLITS: tl.constexpr):
        # program (h, s): softmax(scale · K q_h) V over tokens [s·chunk, min((s+1)·chunk, n)) of kv
        # head h // GROUP; one split writes the output, more write (m, l, acc) and the last one
        # of head h to finish combines them (_combine). n = *n_ptr + n_add: the eager path passes
        # n in n_add (n_ptr -> 0), the token graph (#32) the position buffer + 1, so a recorded
        # graph works at any length; chunk = whole tiles per split, from n.
        n = tl.load(n_ptr).to(tl.int32) + n_add
        chunk = tl.cdiv(n, SPLITS * BS) * BS
        h = tl.program_id(0)
        sp = tl.program_id(1)
        hk = h // GROUP
        d = tl.arange(0, D)
        t = tl.arange(0, BS)
        q = tl.load(q_ptr + h * D + d).to(tl.float32)
        m = tl.max(tl.full((BS,), float("-inf"), tl.float32), axis=0)
        l = tl.sum(tl.zeros((BS,), tl.float32), axis=0)
        acc = tl.zeros((D,), tl.float32)
        lo = sp * chunk
        hi = tl.minimum(lo + chunk, n)
        for b in range(lo, hi, BS):
            pos = b + t
            valid = pos < hi
            k = tl.load(k_ptr + hk * k_sh + pos[:, None] * k_st + d[None, :], mask=valid[:, None], other=0.0)
            s = tl.sum(k.to(tl.float32) * q[None, :], axis=1) * scale
            s = tl.where(valid, s, float("-inf"))
            mn = tl.maximum(m, tl.max(s, axis=0))
            p = tl.exp(s - mn)
            a = tl.exp(m - mn)
            v = tl.load(v_ptr + hk * v_sh + pos[:, None] * v_st + d[None, :], mask=valid[:, None], other=0.0)
            l = l * a + tl.sum(p, axis=0)
            acc = acc * a + tl.sum(p[:, None] * v.to(tl.float32), axis=0)
            m = mn
        if SPLITS == 1:
            tl.store(out_ptr + h * D + d, (acc / l).to(out_ptr.dtype.element_ty))
        else:
            base = part_ptr + (h * SPLITS + sp) * (D + 2)
            tl.store(base + d, acc)
            tl.store(base + D, m)
            tl.store(base + D + 1, l)
            tl.debug_barrier()  # every thread's partials are written before the counter moves
            # acq_rel: the last program sees all the others' partials (their release, its acquire)
            if tl.atomic_add(cnt_ptr + h, 1, sem="acq_rel") == SPLITS - 1:
                _combine(part_ptr, out_ptr, h, D, SPLITS)
                tl.store(cnt_ptr + h, 0)  # ready for the next call (same stream: calls never overlap)

    @triton.jit
    def _combine(part_ptr, out_ptr, h, D: tl.constexpr, SPLITS: tl.constexpr):
        # out_h = Σ_s exp(m_s - M) acc_s / Σ_s exp(m_s - M) l_s,  M = max_s m_s (empty splits: m = -inf);
        # .cg loads skip L1, which may hold stale lines of the other programs' partials
        s = tl.arange(0, SPLITS)
        d = tl.arange(0, D)
        base = part_ptr + (h * SPLITS + s) * (D + 2)
        m = tl.load(base + D, cache_modifier=".cg")
        l = tl.load(base + D + 1, cache_modifier=".cg")
        acc = tl.load(base[:, None] + d[None, :], cache_modifier=".cg")
        M = tl.max(m, axis=0)
        w = tl.where(m == float("-inf"), 0.0, tl.exp(m - M))
        out = tl.sum(acc * w[:, None], axis=0) / tl.sum(l * w, axis=0)
        tl.store(out_ptr + h * D + d, out.to(out_ptr.dtype.element_ty))


# Function: supported
# Params:
#     q (Tensor [1, H, 1, D]): the query.  k, v (Tensor [1, Hkv, n, D]): keys / values.
#     mask: HF's attention mask (None for one decode token without padding).
# Returns:
#     bool: True if attention() should use the kernel for this call: bf16, CUDA, one token, batch 1,
#     at least MIN_TOKENS of context, D a power of 2 in 8..256, H a multiple of Hkv, last dim
#     contiguous. decode_attention itself works for any context length.
def supported(q, k, v, mask) -> bool:
    return (AVAILABLE and mask is None and q.is_cuda and q.dtype == torch.bfloat16
            and k.dtype == v.dtype == q.dtype and q.dim() == 4 and k.dim() == 4
            and q.shape[0] == 1 and q.shape[2] == 1 and k.shape[0] == 1 and k.shape[2] >= MIN_TOKENS
            and q.shape[1] % k.shape[1] == 0 and q.shape[-1] in (8, 16, 32, 64, 128, 256)
            and k.shape[-1] == q.shape[-1] and v.shape == k.shape
            and k.stride(-1) == 1 and v.stride(-1) == 1)


# Function: splits_for
# Params:
#     n (int): context length (decode_attention passes the KV buffer's capacity, so the split
#         count doesn't change token by token and a CUDA graph can replay it).  heads (int): query heads.
# Returns:
#     int: chunks per head, a power of 2 (1 for short contexts), each at least one BS tile.
def splits_for(n: int, heads: int) -> int:
    want = max(1, min(-(-n // BS), TARGET_PROGRAMS // max(heads, 1)))
    return 1 << (want.bit_length() - 1)


# Function: decode_attention
# Params:
#     q (Tensor [1, H, 1, D]).  k, v (Tensor [1, Hkv, n, D]).  scale (float).
# Returns:
#     Tensor [1, 1, H, D]: attention output, laid out like HF's (batch, query, head, dim).
# Usage:
#     out = decode_attention(q, k, v, 1 / math.sqrt(D))   # check supported() first
def decode_attention(q, k, v, scale, n_ptr=None, n_add=None):
    H, D, n = q.shape[1], q.shape[-1], k.shape[2]
    out = torch.empty((1, 1, H, D), dtype=q.dtype, device=q.device)
    q = q.contiguous()
    splits = splits_for(capacity(k), H)
    part, cnt = _scratch(q.device, H, splits, D) if splits > 1 else (out, out)
    if n_ptr is None:
        n_ptr, n_add = _zero(q.device), n
    _attn_part[(H, splits)](q, k, v, out, part, cnt, n_ptr, n_add, scale, k.stride(1), k.stride(2),
                            v.stride(1), v.stride(2), GROUP=H // k.shape[1], D=D, BS=BS, SPLITS=splits,
                            num_warps=4)
    return out


# Function: capacity
# Params:
#     k (Tensor [1, Hkv, n, D]): keys, possibly a view of a longer [1, Hkv, cap, D] buffer
#         (StreamingKVCache) whose rows past n are ignored.
# Returns:
#     int: cap, the buffer's token capacity (n for a plain tensor), read from the head stride.
def capacity(k) -> int:
    D = k.shape[-1]
    if k.stride(2) == D and k.stride(1) % D == 0:
        return max(k.stride(1) // D, k.shape[2])
    return k.shape[2]


_zeros: dict = {}


def _zero(device):
    z = _zeros.get(device)
    if z is None:
        z = _zeros[device] = torch.zeros(1, dtype=torch.int64, device=device)
    return z


_scratch_bufs: dict = {}


# Function: _scratch
# Params:
#     device, H, splits, D: the call's shape.
# Returns:
#     (Tensor [H, splits, D + 2] fp32, Tensor [H] int32 zeros): partials and per-head counters,
#     made once per shape and reused (calls on one stream run one after another; the kernel
#     leaves the counters at 0). Made outside CUDA-graph capture: attention runs eagerly.
def _scratch(device, H, splits, D):
    key = (device, H, splits, D)
    buf = _scratch_bufs.get(key)
    if buf is None:
        buf = _scratch_bufs[key] = (torch.empty((H, splits, D + 2), dtype=torch.float32, device=device),
                                    torch.zeros(H, dtype=torch.int32, device=device))
    return buf


# Function: attention
# Params:
#     HF's attention-function signature (module, query, key, value, attention_mask, ...).
# Returns:
#     (Tensor [B, q, H, D], None)
# Description:
#     "moe_decode": the split-K kernel for single-token bf16 CUDA steps, HF's sdpa otherwise.
def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    if supported(query, key, value, attention_mask):
        scale = scaling if scaling is not None else 1.0 / math.sqrt(query.shape[-1])
        return decode_attention(query, key, value, scale), None
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                  scaling=scaling, **kwargs)


_registered = False


# Function: register
# Params:
#     none
# Returns:
#     bool: True if "moe_decode" is available (Triton present, not turned off).
# Description:
#     Registers the attention function and HF's sdpa mask builder under NAME (once).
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
