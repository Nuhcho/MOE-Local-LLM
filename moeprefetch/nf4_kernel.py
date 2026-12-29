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
experts go in three launches instead of ~5 per expert (gate_up for all experts, down for all
experts in parallel, then the ordered sum over experts):
    y[n] = sum over k of x[k] * NF4[code(n, k)] * absmax[(n * K + k) // G]      fp32 sum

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
    # Unpack a whole record: index the code's level and multiply it by its group's scale
    @triton.jit
    def _nf4_dequant(codes_ptr, absmax_ptr, levels_ptr, out_ptr, numel,
                     GROUP: tl.constexpr, BLOCK: tl.constexpr):
        index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = index < numel
        byte = tl.load(codes_ptr + index // 2, mask=mask, other=0).to(tl.int32)
        code = tl.where((index % 2) == 0, byte & 0xF, byte >> 4)
        level = tl.load(levels_ptr + code, mask=mask, other=0.0)
        scale = tl.load(absmax_ptr + index // GROUP, mask=mask, other=0.0)
        weight = level * scale
        tl.store(out_ptr + index, weight.to(out_ptr.dtype.element_ty), mask=mask)

    # Dot product of x with BLOCK_N rows of a packed weight, summed in fp32. Each byte holds a pair of
    # weights. OUT_TY is unused: weights are not rounded to it.
    @triton.jit
    def _row_dot(buf_ptr, scale_ptr, levels_ptr, code_base, scale_base, rows64, row_mask, x_ptr, K,
                 OUT_TY: tl.constexpr, GROUP: tl.constexpr, BLOCK_P: tl.constexpr):
        half = K // 2
        total = tl.zeros(rows64.shape, dtype=tl.float32)
        for start in range(0, half, BLOCK_P):
            pair = start + tl.arange(0, BLOCK_P)

            pair_mask = pair < half
            mask = row_mask[:, None] & pair_mask[None, :]
            byte = tl.load(buf_ptr + code_base + rows64[:, None] * half + pair[None, :], mask=mask,
                           other=0).to(tl.int32)
            first = rows64[:, None] * K + 2 * pair[None, :]  # position of the pair's first weight
            scale0 = tl.load(scale_ptr + scale_base + first // GROUP, mask=mask, other=0.0)
            scale1 = tl.load(scale_ptr + scale_base + (first + 1) // GROUP, mask=mask, other=0.0)

            # Bytes outside the mask are 0 with scale 0, so the lookups need no mask
            weight0 = tl.load(levels_ptr + (byte & 0xF)) * scale0
            weight1 = tl.load(levels_ptr + (byte >> 4)) * scale1
            x0 = tl.load(x_ptr + 2 * pair, mask=pair_mask, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + 2 * pair + 1, mask=pair_mask, other=0.0).to(tl.float32)
            total += tl.sum(weight0 * x0[None, :] + weight1 * x1[None, :], axis=1)
        return total

    # _row_dot for rows that start on a group boundary (K % GROUP == 0): both weights of a byte share
    # one scale. Index the scale per byte: broadcasting it through a 3D reshape was much slower.
    @triton.jit
    def _row_dot_g(buf_ptr, scale_ptr, levels_ptr, code_base, scale_base, rows64, row_mask, x_ptr, K,
                   OUT_TY: tl.constexpr, GROUP: tl.constexpr, BLOCK_P: tl.constexpr):
        half = K // 2
        PAIRS: tl.constexpr = GROUP // 2  # pairs per group
        total = tl.zeros(rows64.shape, dtype=tl.float32)
        for start in range(0, half, BLOCK_P):
            pair = start + tl.arange(0, BLOCK_P)
            pair_mask = pair < half
            mask = row_mask[:, None] & pair_mask[None, :]
            byte = tl.load(buf_ptr + code_base + rows64[:, None] * half + pair[None, :], mask=mask,
                           other=0).to(tl.int32)
            scale = tl.load(scale_ptr + scale_base + rows64[:, None] * (K // GROUP) + (pair // PAIRS)[None, :],
                            mask=mask, other=0.0)

            # Bytes outside the mask are 0 with scale 0, so the lookups need no mask
            level0 = tl.load(levels_ptr + (byte & 0xF))
            level1 = tl.load(levels_ptr + (byte >> 4))
            x0 = tl.load(x_ptr + 2 * pair, mask=pair_mask, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + 2 * pair + 1, mask=pair_mask, other=0.0).to(tl.float32)
            total += tl.sum((level0 * x0[None, :] + level1 * x1[None, :]) * scale, axis=1)
        return total

    # Dot product with packed rows, using the faster version when rows start on a group boundary
    @triton.jit
    def _dot(buf_ptr, scale_ptr, levels_ptr, code_base, scale_base, rows64, row_mask, x_ptr, K,
             OUT_TY: tl.constexpr, GROUP: tl.constexpr, BLOCK_P: tl.constexpr, GROUPED: tl.constexpr):
        if GROUPED:
            return _row_dot_g(buf_ptr, scale_ptr, levels_ptr, code_base, scale_base, rows64, row_mask, x_ptr, K,
                              OUT_TY, GROUP, BLOCK_P)
        else:
            return _row_dot(buf_ptr, scale_ptr, levels_ptr, code_base, scale_base, rows64, row_mask, x_ptr, K,
                            OUT_TY, GROUP, BLOCK_P)

    # silu(gate * x) * (up * x) for one expert and one block of rows
    @triton.jit
    def _moe_gate_up(x_ptr, buf_ptr, scale_ptr, levels_ptr, index_ptr, act_ptr, H, I, STRIDE, SCALE_START,
                     GROUP: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr, GROUPED: tl.constexpr):
        expert = tl.program_id(1)
        slot = tl.load(index_ptr + expert)

        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = rows < I
        rows64 = rows.to(tl.int64)
        dtype = act_ptr.dtype.element_ty

        code_base = slot * STRIDE
        scale_base = (slot * STRIDE) // 4 + SCALE_START

        gate = _dot(buf_ptr, scale_ptr, levels_ptr, code_base, scale_base, rows64, row_mask, x_ptr, H,
                    dtype, GROUP, BLOCK_P, GROUPED)
        up = _dot(buf_ptr, scale_ptr, levels_ptr, code_base, scale_base, rows64 + I, row_mask, x_ptr, H,
                  dtype, GROUP, BLOCK_P, GROUPED)

        # Rounded where the unpacked path rounds: each matmul output, then the SiLU
        gate = gate.to(dtype).to(tl.float32)
        up = up.to(dtype).to(tl.float32)
        activated = (gate / (1.0 + tl.exp(-gate))).to(dtype).to(tl.float32)
        tl.store(act_ptr + expert * I + rows64, (activated * up).to(dtype), mask=row_mask)

    # weight * (down * act) for one expert and one block of rows, rounded like the unpacked path.
    # Experts run in parallel here; _sum_parts adds them up in order.
    @triton.jit
    def _moe_down_part(act_ptr, buf_ptr, scale_ptr, levels_ptr, index_ptr, weight_ptr, part_ptr,
                       NUM_EXPERTS, H, I, STRIDE, CODE_START, SCALE_START, GROUP: tl.constexpr,
                       BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr, GROUPED: tl.constexpr):
        expert = tl.program_id(1)
        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = rows < H
        rows64 = rows.to(tl.int64)
        dtype = part_ptr.dtype.element_ty

        slot = tl.load(index_ptr + expert)
        weight = tl.load(weight_ptr + tl.load(index_ptr + NUM_EXPERTS + expert)).to(tl.float32)
        output = _dot(buf_ptr, scale_ptr, levels_ptr, slot * STRIDE + CODE_START, (slot * STRIDE) // 4 + SCALE_START,
                      rows64, row_mask, act_ptr + expert * I, I, dtype, GROUP, BLOCK_P, GROUPED)

        tl.store(part_ptr + expert * H + rows64, (output.to(dtype).to(tl.float32) * weight).to(dtype), mask=row_mask)

    # Add up the experts' outputs, rounding after every add like the unpacked path.
    # They are added in the order given, or with SORT in ascending expert id order.
    # ACCUMULATE adds onto what is already in out (a second batch of the same layer).
    @triton.jit
    def _sum_parts(part_ptr, out_ptr, ids_ptr, NUM_EXPERTS, H, ACCUMULATE: tl.constexpr, SORT: tl.constexpr,
                   EXPERTS_PADDED: tl.constexpr, BLOCK: tl.constexpr):
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = rows < H
        dtype = out_ptr.dtype.element_ty

        if ACCUMULATE:
            out = tl.load(out_ptr + rows, mask=mask, other=0.0).to(tl.float32)
        else:
            out = tl.zeros([BLOCK], dtype=tl.float32)

        # How many experts have a smaller id
        index = tl.arange(0, EXPERTS_PADDED)
        valid = index < NUM_EXPERTS
        if SORT:
            ids = tl.load(ids_ptr + index, mask=valid, other=0)
            rank = tl.sum(((ids[None, :] < ids[:, None]) & valid[None, :]).to(tl.int32), axis=1)

        for turn in range(NUM_EXPERTS):
            if SORT:
                expert = tl.sum(tl.where((rank == turn) & valid, index, 0))  # the one with the next smallest id
            else:
                expert = turn
            out = (out + tl.load(part_ptr + expert * H + rows, mask=mask,
                                 other=0.0).to(tl.float32)).to(dtype).to(tl.float32)
        tl.store(out_ptr + rows, out.to(dtype), mask=mask)

    # ---- table-driven variants (sync-free decode) ---------------------------------------------
    # The same math, but each expert is found through a table of GPU addresses: its VRAM slot, or
    # its pinned RAM row, which the GPU reads over PCIe. The ids are on the GPU too, so nothing
    # waits for the CPU. An expert's key is layer * E + expert.

    # Where to read an expert: its staging slot if it was copied there, else what the table says
    @triton.jit
    def _expert_addr(table_ptr, key, staged_ptr, STAGE_START, STAGE_STRIDE, NUM_STAGED: tl.constexpr):
        address = tl.load(table_ptr + key)
        for slot in tl.static_range(NUM_STAGED):
            address = tl.where(tl.load(staged_ptr + slot) == key, STAGE_START + slot * STAGE_STRIDE, address)
        return address

    # Copy one guessed expert from pinned RAM into its staging slot, unless it's already in VRAM.
    # staged[slot] becomes its key, or -1 if nothing was copied. Readers must run after this kernel.
    @triton.jit
    def _stage_copy(table_ptr, host_ptr, guess_ptr, staged_ptr, STAGE_START, STAGE_STRIDE, n_words,
                    VRAM_START, VRAM_END, PROGRAMS: tl.constexpr, BLOCK: tl.constexpr):
        slot = tl.program_id(1)
        key = tl.load(guess_ptr + slot)
        address = tl.load(table_ptr + key)
        resident = (address >= VRAM_START) & (address < VRAM_END)

        if tl.program_id(0) == 0:
            tl.store(staged_ptr + slot, tl.where(resident, -1, key))

        if not resident:
            src = tl.load(host_ptr + key).to(tl.pointer_type(tl.int32))
            dst = (STAGE_START + slot * STAGE_STRIDE).to(tl.pointer_type(tl.int32))
            for start in range(tl.program_id(0) * BLOCK, n_words, PROGRAMS * BLOCK):
                offsets = start + tl.arange(0, BLOCK)
                mask = offsets < n_words
                tl.store(dst + offsets, tl.load(src + offsets, mask=mask), mask=mask)

    # Count how often each expert is used, and this layer's metrics. No reads by the CPU, so it can be
    # part of a graph. flag: 0 = only the uses, 1 = also hits, 2 = also how good the guesses were.
    # stats: lookups, hits (VRAM or staged), staged hits, staged experts, guess demand, guess hits.
    @triton.jit
    def _route_stats(table_ptr, ids_ptr, staged_ptr, guess_ptr, counts_ptr, stats_ptr, flag_ptr, FIRST_KEY, E,
                     VRAM_START, VRAM_END, K: tl.constexpr, K_PADDED: tl.constexpr,
                     NUM_STAGED: tl.constexpr, STAGED_PADDED: tl.constexpr,
                     NUM_GUESSED: tl.constexpr, GUESSED_PADDED: tl.constexpr):
        # Uses
        index = tl.arange(0, K_PADDED)
        valid = index < K
        ids = tl.load(ids_ptr + index, mask=valid, other=0)
        keys = FIRST_KEY + ids
        count = tl.load(counts_ptr + keys, mask=valid, other=0.0)
        tl.store(counts_ptr + keys, count + 1.0, mask=valid)

        # Metrics
        flag = tl.load(flag_ptr)
        if flag >= 1:
            address = tl.load(table_ptr + keys, mask=valid, other=0)
            in_vram = (address >= VRAM_START) & (address < VRAM_END) & valid
            staged = tl.zeros((K_PADDED,), dtype=tl.int1)
            issued = 0

            # Staged experts
            if NUM_STAGED > 0:
                slots = tl.arange(0, STAGED_PADDED)
                staged_keys = tl.load(staged_ptr + slots, mask=slots < NUM_STAGED, other=-1)
                staged = (tl.max((keys[:, None] == staged_keys[None, :]).to(tl.int32), axis=1) > 0) & valid
                issued = tl.sum(((staged_keys >= FIRST_KEY) & (staged_keys < FIRST_KEY + E)).to(tl.int32))

            # Guesses
            guess_hits = 0
            guess_demand = tl.where(flag == 2, K, 0)
            if NUM_GUESSED > 0:
                guess_index = tl.arange(0, GUESSED_PADDED)
                guess = tl.load(guess_ptr + guess_index, mask=guess_index < NUM_GUESSED, other=-1)
                guess_hits = tl.sum(((tl.max((ids[:, None] == guess[None, :]).to(tl.int32), axis=1) > 0)
                                     & valid).to(tl.int32))
                guess_hits = tl.where(flag == 2, guess_hits, 0)
                # Each guess counts once: clear it after reading
                tl.store(guess_ptr + guess_index, tl.full((GUESSED_PADDED,), -1, tl.int64),
                         mask=guess_index < NUM_GUESSED)

            tl.atomic_add(stats_ptr + 0, K)
            tl.atomic_add(stats_ptr + 1, tl.sum((in_vram | staged).to(tl.int32)))
            tl.atomic_add(stats_ptr + 2, tl.sum(staged.to(tl.int32)))
            tl.atomic_add(stats_ptr + 3, issued)
            tl.atomic_add(stats_ptr + 4, guess_demand)
            tl.atomic_add(stats_ptr + 5, guess_hits)

    # _moe_gate_up with the expert's address from the table
    @triton.jit
    def _moe_gate_up_t(x_ptr, table_ptr, ids_ptr, levels_ptr, act_ptr, H, I, FIRST_KEY, SCALE_START,
                       staged_ptr, STAGE_START, STAGE_STRIDE, NUM_STAGED: tl.constexpr,
                       GROUP: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr, GROUPED: tl.constexpr):
        expert = tl.program_id(1)
        address = _expert_addr(table_ptr, FIRST_KEY + tl.load(ids_ptr + expert), staged_ptr, STAGE_START,
                               STAGE_STRIDE, NUM_STAGED)
        codes = address.to(tl.pointer_type(tl.uint8))
        scales = address.to(tl.pointer_type(tl.float32))

        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = rows < I
        rows64 = rows.to(tl.int64)
        dtype = act_ptr.dtype.element_ty

        gate = _dot(codes, scales, levels_ptr, 0, SCALE_START, rows64, row_mask, x_ptr, H, dtype, GROUP,
                    BLOCK_P, GROUPED)
        up = _dot(codes, scales, levels_ptr, 0, SCALE_START, rows64 + I, row_mask, x_ptr, H, dtype, GROUP,
                  BLOCK_P, GROUPED)
        gate = gate.to(dtype).to(tl.float32)
        up = up.to(dtype).to(tl.float32)
        activated = (gate / (1.0 + tl.exp(-gate))).to(dtype).to(tl.float32)
        tl.store(act_ptr + expert * I + rows64, (activated * up).to(dtype), mask=row_mask)

    # _moe_down_part with the expert's address from the table
    @triton.jit
    def _moe_down_part_t(act_ptr, table_ptr, ids_ptr, weight_ptr, levels_ptr, part_ptr, H, I, FIRST_KEY,
                         CODE_START, SCALE_START, staged_ptr, STAGE_START, STAGE_STRIDE, NUM_STAGED: tl.constexpr,
                         GROUP: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr,
                         GROUPED: tl.constexpr):
        expert = tl.program_id(1)
        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = rows < H
        rows64 = rows.to(tl.int64)
        dtype = part_ptr.dtype.element_ty

        address = _expert_addr(table_ptr, FIRST_KEY + tl.load(ids_ptr + expert), staged_ptr, STAGE_START,
                               STAGE_STRIDE, NUM_STAGED)
        weight = tl.load(weight_ptr + expert).to(tl.float32)
        output = _dot(address.to(tl.pointer_type(tl.uint8)), address.to(tl.pointer_type(tl.float32)),
                               levels_ptr, CODE_START, SCALE_START, rows64, row_mask, act_ptr + expert * I, I, dtype,
                               GROUP, BLOCK_P, GROUPED)
        tl.store(part_ptr + expert * H + rows64, (output.to(dtype).to(tl.float32) * weight).to(dtype), mask=row_mask)

    # ---- reading a prompt: many tokens at once ----------------------------------------------------
    # A job is one expert and up to TOKENS of the tokens routed to it: (address, first pair, count).
    # A pair is one (token, expert) routing, and pairs are sorted by expert.

    # x @ weight.T for a block of tokens and a block of packed rows. The weights are rounded to bf16 as
    # the unpacked path does, so that the GPU's matrix units can multiply them.
    @triton.jit
    def _block_dot(code_ptr, scale_ptr, levels_ptr, rows, row_mask, x_ptr, x_rows, x_mask, K,
                   GROUP: tl.constexpr, BLOCK_P: tl.constexpr, TOKENS: tl.constexpr, BLOCK_N: tl.constexpr,
                   MASKED: tl.constexpr):
        half = K // 2
        total = tl.zeros([TOKENS, BLOCK_N], dtype=tl.float32)
        for start in range(0, half, BLOCK_P):
            pair = start + tl.arange(0, BLOCK_P)
            weight_mask, token_mask = row_mask[:, None], x_mask[:, None]
            if MASKED:  # K isn't a multiple of the step
                weight_mask = weight_mask & (pair[None, :] < half)
                token_mask = token_mask & (pair[None, :] < half)

            byte = tl.load(code_ptr + rows[:, None] * half + pair[None, :], mask=weight_mask, other=0).to(tl.int32)
            scale = tl.load(scale_ptr + (rows[:, None] * K + 2 * pair[None, :]) // GROUP, mask=weight_mask, other=0.0)
            weight0 = (tl.load(levels_ptr + (byte & 0xF)) * scale).to(tl.bfloat16)
            weight1 = (tl.load(levels_ptr + (byte >> 4)) * scale).to(tl.bfloat16)
            x_pair = x_ptr + x_rows[:, None] * K + 2 * pair[None, :]
            x0 = tl.load(x_pair, mask=token_mask, other=0.0)
            x1 = tl.load(x_pair + 1, mask=token_mask, other=0.0)
            total = tl.dot(x0, tl.trans(weight0), total)
            total = tl.dot(x1, tl.trans(weight1), total)
        return total

    # silu(gate * x) * (up * x) for one job and one block of rows
    @triton.jit(do_not_specialize=["SCALE_START"])
    def _batch_gate_up(x_ptr, job_ptr, token_ptr, levels_ptr, act_ptr, H, I, SCALE_START,
                       GROUP: tl.constexpr, BLOCK_P: tl.constexpr, TOKENS: tl.constexpr, BLOCK_N: tl.constexpr,
                       MASKED: tl.constexpr):
        job = job_ptr + tl.program_id(1) * 3
        address, first_pair, count = tl.load(job), tl.load(job + 1), tl.load(job + 2)
        code_ptr = address.to(tl.pointer_type(tl.uint8))
        scale_ptr = address.to(tl.pointer_type(tl.float32)) + SCALE_START

        rows = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        row_mask = rows < I
        pairs = first_pair + tl.arange(0, TOKENS)
        pair_mask = tl.arange(0, TOKENS) < count
        tokens = tl.load(token_ptr + pairs, mask=pair_mask, other=0)

        gate = _block_dot(code_ptr, scale_ptr, levels_ptr, rows, row_mask, x_ptr, tokens, pair_mask, H,
                          GROUP, BLOCK_P, TOKENS, BLOCK_N, MASKED)
        up = _block_dot(code_ptr, scale_ptr, levels_ptr, rows + I, row_mask, x_ptr, tokens, pair_mask, H,
                        GROUP, BLOCK_P, TOKENS, BLOCK_N, MASKED)

        # Rounded where the unpacked path rounds
        gate = gate.to(tl.bfloat16).to(tl.float32)
        up = up.to(tl.bfloat16).to(tl.float32)
        activated = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
        tl.store(act_ptr + pairs[:, None] * I + rows[None, :], (activated * up).to(tl.bfloat16),
                 mask=pair_mask[:, None] & row_mask[None, :])

    # weight * (down * act) for one job and one block of rows. Every pair has its own row in `part`.
    @triton.jit(do_not_specialize=["CODE_START", "SCALE_START"])
    def _batch_down(act_ptr, job_ptr, place_ptr, weight_ptr, levels_ptr, part_ptr, H, I, CODE_START, SCALE_START,
                    GROUP: tl.constexpr, BLOCK_P: tl.constexpr, TOKENS: tl.constexpr, BLOCK_N: tl.constexpr,
                    MASKED: tl.constexpr):
        job = job_ptr + tl.program_id(1) * 3
        address, first_pair, count = tl.load(job), tl.load(job + 1), tl.load(job + 2)
        code_ptr = (address + CODE_START).to(tl.pointer_type(tl.uint8))
        scale_ptr = address.to(tl.pointer_type(tl.float32)) + SCALE_START

        rows = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        row_mask = rows < H
        pairs = first_pair + tl.arange(0, TOKENS)
        pair_mask = tl.arange(0, TOKENS) < count

        output = _block_dot(code_ptr, scale_ptr, levels_ptr, rows, row_mask, act_ptr, pairs, pair_mask, I,
                            GROUP, BLOCK_P, TOKENS, BLOCK_N, MASKED)
        weight = tl.load(weight_ptr + pairs, mask=pair_mask, other=0.0).to(tl.float32)
        place = tl.load(place_ptr + pairs, mask=pair_mask, other=0)
        tl.store(part_ptr + place[:, None] * H + rows[None, :],
                 (output.to(tl.bfloat16).to(tl.float32) * weight[:, None]).to(tl.bfloat16),
                 mask=pair_mask[:, None] & row_mask[None, :])


MAX_EXPERTS = 64  # routed experts per layer and token that one launch handles
# Kernel tiles: rows per program, byte pairs per step, warps, stages. Tuned on Qwen1.5-MoE with an
# RTX 4070 SUPER. DOWN_TILE stays at 128 pairs per step: 256 is a bit faster, but the sum order
# then moves further from the exact path.
GATE_UP_TILE = (8, 256, 2, 3)
DOWN_TILE = (8, 128, 1, 3)
SUM_BLOCK = 1024


# Do all rows start on a group boundary, so _row_dot_g can be used?
def grouped(layout) -> bool:
    group_size = layout.group_size
    return (group_size % 2 == 0 and layout.hidden % group_size == 0 and layout.intermediate % group_size == 0
            and max(GATE_UP_TILE[1], DOWN_TILE[1]) % (group_size // 2) == 0)


# The three kernels both decoders share: gate and up, down, then the ordered sum
def _experts(gate_up, down, x, out, num_experts, H, I, accumulate, ids=None):
    activated = torch.empty((num_experts, I), dtype=x.dtype, device=x.device)
    parts = torch.empty((num_experts, H), dtype=x.dtype, device=x.device)
    gate_up((triton.cdiv(I, GATE_UP_TILE[0]), num_experts), GATE_UP_TILE, activated)
    down((triton.cdiv(H, DOWN_TILE[0]), num_experts), DOWN_TILE, activated, parts)
    _sum_parts[(triton.cdiv(H, SUM_BLOCK),)](parts, out, parts if ids is None else ids, num_experts, H,
                                             ACCUMULATE=accumulate, SORT=ids is not None,
                                             EXPERTS_PADDED=triton.next_power_of_2(num_experts), BLOCK=SUM_BLOCK)


# Runs one token through all of a layer's NF4 experts with three kernels (decode only).
# Experts are named by their VRAM slot and their place in the token's top-k. Those numbers reach
# the GPU through a ring of pinned buffers: an entry is only rewritten once its last copy is done,
# so a second batch in the same layer can't overwrite the first one's numbers too early.
class LayerDecoder:
    RING = 16

    def __init__(self, layout, dev_buf, levels):
        self.H, self.I, self.G = layout.hidden, layout.intermediate, layout.group_size
        self.numel = layout.numel
        self.buf = dev_buf
        self.stride = dev_buf.stride(0)
        self.scales = dev_buf.view(-1).view(torch.float32)  # same memory, read as float32
        self.levels = levels

        # Where things start in a record: down's codes (bytes), all scales, down's scales (float32 units)
        self.code0 = 2 * self.I * self.H // 2
        self.scale0 = (self.numel // 2) // 4
        self.down_scale0 = self.scale0 + 2 * self.I * self.H // self.G
        self.grouped = grouped(layout)

        # Ring of pinned buffers
        self.host_index = torch.empty((self.RING, 2 * MAX_EXPERTS), dtype=torch.int64, pin_memory=True)
        self.dev_index = torch.empty((self.RING, 2 * MAX_EXPERTS), dtype=torch.int64, device=dev_buf.device)
        self.copied = [None] * self.RING  # copy-finished event of each entry
        self.turn = 0

    # Can this layout, activation and input run on the fused kernels?
    @staticmethod
    def supports(layout, dev_buf, act, x) -> bool:
        return (AVAILABLE and x.is_cuda and x.dim() == 2 and x.shape[0] == 1 and x.is_contiguous()
                and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and type(act).__name__ in ("SiLUActivation", "SiLU")
                and layout.hidden % 2 == 0 and layout.intermediate % 2 == 0
                and dev_buf.stride(0) % 4 == 0 and (layout.numel // 2) % 4 == 0)

    # One batch of experts, added onto `out` if it's given
    def run(self, x, slots, positions, expert_weights, out=None):
        num_experts = len(slots)
        if num_experts > MAX_EXPERTS:
            raise ValueError(f"at most {MAX_EXPERTS} experts per launch")

        # Send the slots and positions to the GPU
        turn = self.turn = (self.turn + 1) % self.RING
        if self.copied[turn] is not None:
            self.copied[turn].synchronize()  # the entry's last copy must be done before rewriting it
        host_entry = self.host_index[turn]
        host_entry[:num_experts] = torch.tensor(slots)
        host_entry[num_experts : 2 * num_experts] = torch.tensor(positions)
        index = self.dev_index[turn, : 2 * num_experts]
        index.copy_(host_entry[: 2 * num_experts], non_blocking=True)
        if self.copied[turn] is None:
            self.copied[turn] = torch.cuda.Event()
        self.copied[turn].record()

        H, I = self.H, self.I
        accumulate = out is not None
        if out is None:
            out = torch.empty((1, H), dtype=x.dtype, device=x.device)
        weights = expert_weights.reshape(-1)
        _experts(lambda grid, tile, activated: _moe_gate_up[grid](
                     x, self.buf, self.scales, self.levels, index, activated, H, I, self.stride, self.scale0,
                     GROUP=self.G, BLOCK_N=tile[0], BLOCK_P=tile[1], GROUPED=self.grouped,
                     num_warps=tile[2], num_stages=tile[3]),
                 lambda grid, tile, activated, parts: _moe_down_part[grid](
                     activated, self.buf, self.scales, self.levels, index, weights, parts, num_experts, H, I,
                     self.stride, self.code0, self.down_scale0,
                     GROUP=self.G, BLOCK_N=tile[0], BLOCK_P=tile[1], GROUPED=self.grouped,
                     num_warps=tile[2], num_stages=tile[3]),
                 x, out, num_experts, H, I, accumulate)
        return out


# Runs many tokens through a layer's NF4 experts, a few launches per batch instead of ~13 per expert.
# Same rounding as the unpacked path except for the order of the sums, so equal up to rounding.
class BatchDecoder:
    BLOCK_N = 32  # rows per program
    BLOCK_P = 32  # bytes per step

    def __init__(self, layout, levels):
        self.H, self.I, self.G = layout.hidden, layout.intermediate, layout.group_size
        self.levels = levels

        # Where things start in a record: down's codes (bytes), all scales, down's scales (float32 units)
        self.code0 = self.I * self.H
        self.scale0 = (layout.numel // 2) // 4
        self.down_scale0 = self.scale0 + 2 * self.I * self.H // self.G

        # Tiny models: the last step goes past the end of a row
        self.masked = (self.H // 2) % self.BLOCK_P != 0 or (self.I // 2) % self.BLOCK_P != 0

    @staticmethod
    def supports(layout, act, x) -> bool:
        return (AVAILABLE and x.is_cuda and x.dim() == 2 and x.is_contiguous() and x.dtype == torch.bfloat16
                and type(act).__name__ in ("SiLUActivation", "SiLU")
                and layout.hidden % 2 == 0 and layout.intermediate % 2 == 0 and layout.group_size % 2 == 0
                and (layout.numel // 2) % 4 == 0)

    # Sort one layer's routing (ids on the CPU, weights on the GPU) by expert
    def begin(self, x, ids, weights) -> None:
        num_tokens, top_k = ids.shape
        flat = ids.reshape(-1)
        order = flat.argsort(stable=True)
        tokens = order // top_k

        # Each token's outputs are stored in ascending expert order, the order they are added in
        rank = ids.argsort(-1).argsort(-1).reshape(-1)[order]
        place = tokens * top_k + rank

        self.x, self.top_k = x, top_k
        counts = flat.bincount()
        self.count = counts.tolist()
        self.first = (counts.cumsum(0) - counts).tolist()
        self.tokens, self.place, order = _send(torch.stack([tokens, place, order]), x.device).unbind(0)
        self.weights = weights.reshape(-1)[order]
        self.activated = torch.empty((len(flat), self.I), dtype=x.dtype, device=x.device)
        self.parts = torch.empty((num_tokens, top_k, self.H), dtype=x.dtype, device=x.device)

        # Big jobs reuse each unpacked weight more often, small ones waste less on rare experts
        used = sum(1 for count in self.count if count)
        self.job_tokens, self.warps = (64, 2) if len(flat) >= 32 * used else (16, 1)

    # Run some experts: a list of (expert, address of its record)
    def run(self, experts) -> None:
        jobs = [(address, self.first[expert] + start, min(self.job_tokens, self.count[expert] - start))
                for expert, address in experts for start in range(0, self.count[expert], self.job_tokens)]
        if not jobs:
            return
        H, I = self.H, self.I
        job_ptr = _send(torch.tensor(jobs), self.x.device)
        tiles = dict(GROUP=self.G, BLOCK_P=self.BLOCK_P, TOKENS=self.job_tokens, BLOCK_N=self.BLOCK_N,
                     MASKED=self.masked, num_warps=self.warps, num_stages=1)
        _batch_gate_up[(triton.cdiv(I, self.BLOCK_N), len(jobs))](
            self.x, job_ptr, self.tokens, self.levels, self.activated, H, I, self.scale0, **tiles)
        _batch_down[(triton.cdiv(H, self.BLOCK_N), len(jobs))](
            self.activated, job_ptr, self.place, self.weights, self.levels, self.parts, H, I, self.code0,
            self.down_scale0, **tiles)

    # Add up every token's experts, one at a time like the unpacked path
    def finish(self) -> torch.Tensor:
        out = torch.zeros_like(self.x)
        for rank in range(self.top_k):
            out += self.parts[:, rank]
        self.x = self.tokens = self.place = self.weights = self.activated = self.parts = None
        return out


# To the GPU without waiting for it
def _send(tensor: torch.Tensor, device) -> torch.Tensor:
    return tensor.pin_memory().to(device, non_blocking=True)


# Can the fused kernels write to this tensor?
def usable(out: torch.Tensor) -> bool:
    return (AVAILABLE and out.is_cuda and out.is_contiguous()
            and out.dtype in (torch.bfloat16, torch.float16, torch.float32))


# Unpack a record with one kernel, bitwise equal to the torch path
def dequantize_into(codes, absmax, levels, out, group_size: int):
    numel = out.numel()
    _nf4_dequant[(triton.cdiv(numel, BLOCK),)](codes, absmax, levels, out, numel,
                                               GROUP=group_size, BLOCK=BLOCK)
    return out


# LayerDecoder for sync-free decode: ids and weights stay on the GPU, and each expert is read from
# where the table says, VRAM or pinned RAM. All experts go in one batch, added in ascending id
# order, so the result is the same from run to run whatever the cache holds.
class TableDecoder:
    def __init__(self, layout, table, levels):
        self.H, self.I, self.G = layout.hidden, layout.intermediate, layout.group_size
        self.table, self.levels, self.E = table, levels, table.shape[1]

        # Where things start in a record: down's codes (bytes), all scales, down's scales (float32 units)
        self.code0 = 2 * self.I * self.H // 2
        self.scale0 = (layout.numel // 2) // 4
        self.down_scale0 = self.scale0 + 2 * self.I * self.H // self.G
        self.grouped = grouped(layout)

    # Run one layer's experts. Nothing is read back to the CPU, so it can be part of a graph.
    def run(self, x, layer, ids, weights, stage=None):
        H, I, num_experts = self.H, self.I, ids.numel()
        first_key = layer * self.E

        # Staging slots to look in first, if there are any
        staged_keys, stage_start, stage_stride, num_staged = stage if stage is not None else (self.table, 0, 0, 0)
        out = torch.empty((1, H), dtype=x.dtype, device=x.device)
        G, grouped, table, levels = self.G, self.grouped, self.table, self.levels
        _experts(lambda grid, tile, activated: _moe_gate_up_t[grid](
                     x, table, ids, levels, activated, H, I, first_key, self.scale0,
                     staged_keys, stage_start, stage_stride, num_staged,
                     GROUP=G, BLOCK_N=tile[0], BLOCK_P=tile[1], GROUPED=grouped,
                     num_warps=tile[2], num_stages=tile[3]),
                 lambda grid, tile, activated, parts: _moe_down_part_t[grid](
                     activated, table, ids, weights, levels, parts, H, I, first_key, self.code0,
                     self.down_scale0, staged_keys, stage_start, stage_stride, num_staged,
                     GROUP=G, BLOCK_N=tile[0], BLOCK_P=tile[1], GROUPED=grouped,
                     num_warps=tile[2], num_stages=tile[3]),
                 x, out, num_experts, H, I, False, ids)
        return out


# Count uses and metrics on the GPU (see _route_stats)
def route_stats(table, ids, first_key, vram_start, vram_end, counts, stats, flag, stage=None, guess=None):
    num_ids = ids.numel()
    staged_keys, num_staged = (stage[0], stage[3]) if stage is not None else (ids, 0)
    guess_ids, num_guessed = (guess, guess.numel()) if guess is not None else (ids, 0)
    _route_stats[(1,)](table, ids, staged_keys, guess_ids, counts, stats, flag, first_key, table.shape[1],
                       vram_start, vram_end, K=num_ids, K_PADDED=triton.next_power_of_2(num_ids),
                       NUM_STAGED=num_staged, STAGED_PADDED=triton.next_power_of_2(max(num_staged, 1)),
                       NUM_GUESSED=num_guessed, GUESSED_PADDED=triton.next_power_of_2(max(num_guessed, 1)),
                       num_warps=1)


# Lets the GPU copy guessed experts from pinned RAM into VRAM staging slots, on a side stream.
# There are depth + 1 sets of k slots, and MoE layers take turns using them. Each slot is marked
# with the key of its expert (or -1), so slots with another layer's experts never match.
class Stager:
    PROGS = 8  # copy programs per expert: enough for PCIe, few enough to leave the GPU to compute
    BLOCK = 1024  # words per step

    def __init__(self, cache, k: int, depth: int, moe_layers):
        self.cache, self.k, self.depth, self.sets = cache, k, depth, depth + 1
        self.moe_position = {layer: position for position, layer in enumerate(moe_layers)}
        self.E = cache.table.shape[1]

        # Staging slots
        self.n_words = (cache.layout.payload_bytes + 3) // 4  # whole int32 words per record
        self.stride = (self.n_words * 4 + 15) // 16 * 16  # bytes per staging slot
        self.buf = torch.empty((self.sets, k, self.stride), dtype=torch.uint8, device=cache.table.device)
        self.ids = torch.full((self.sets, k), -1, dtype=torch.int64, device=cache.table.device)

        # Address range of the VRAM tier
        vram_start = cache.dev_buf.data_ptr()
        self.lo, self.hi = vram_start, vram_start + cache.dev_buf.numel() * cache.dev_buf.element_size()

        self.stream = torch.cuda.Stream(device=cache.table.device)
        self.ready: dict[int, torch.cuda.Event] = {}  # target layer -> copy finished

    # The staging slots a layer uses: keys, address, stride and how many
    def set_for(self, layer: int):
        slot_set = self.moe_position[layer] % self.sets
        return (self.ids[slot_set], self.buf[slot_set].data_ptr(), self.stride, self.k)

    # Copy a layer's guessed experts on the side stream, after all work queued so far (earlier readers
    # of these slots must be done)
    def stage(self, target: int, guess: torch.Tensor) -> None:
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.copy(target, guess)
            copied_event = torch.cuda.Event()
            copied_event.record(self.stream)
        guess.record_stream(self.stream)  # torch must not reuse its memory while the side stream reads it
        self.ready[target] = copied_event

    # The copy itself, on the current stream. DecodeStep records it as a graph.
    def copy(self, target: int, guess: torch.Tensor) -> torch.Tensor:
        slot_set = self.moe_position[target] % self.sets
        keys = guess.reshape(-1)[: self.k] + target * self.E
        _stage_copy[(self.PROGS, keys.numel())](self.cache.table, self.cache.host_table, keys, self.ids[slot_set],
                                                self.buf[slot_set].data_ptr(), self.stride, self.n_words,
                                                self.lo, self.hi, PROGRAMS=self.PROGS, BLOCK=self.BLOCK)
        return keys

    # The current stream waits for this layer's copy, if there is one
    def wait(self, layer: int) -> None:
        copied_event = self.ready.pop(layer, None)
        if copied_event is not None:
            torch.cuda.current_stream().wait_event(copied_event)
