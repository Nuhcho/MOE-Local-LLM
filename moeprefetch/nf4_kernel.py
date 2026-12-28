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
        # Σ_k x[k] · w[row, k] in fp32 for BLOCK_N rows of a packed [*, K] weight, w = level ·
        # scale kept in fp32 (the unpacked path rounds each weight to OUT_TY first; not done here
        # since 2026-12-22: two conversions per weight, ~15% of the kernel, and fp32 is closer to
        # level · scale). OUT_TY is unused, kept for the callers' signature.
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
            w0 = tl.load(levels_ptr + (byte & 0xF)) * s0  # masked: byte 0 (valid index), scale 0
            w1 = tl.load(levels_ptr + (byte >> 4)) * s1
            x0 = tl.load(x_ptr + 2 * j, mask=jmask, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + 2 * j + 1, mask=jmask, other=0.0).to(tl.float32)
            acc += tl.sum(w0 * x0[None, :] + w1 * x1[None, :], axis=1)
        return acc

    @triton.jit
    def _row_dot_g(buf_ptr, scale_ptr, levels_ptr, code_base, scale_base, rows64, rmask, x_ptr, K,
                   OUT_TY: tl.constexpr, GROUP: tl.constexpr, BLOCK_P: tl.constexpr):
        # _row_dot for rows that start on a group boundary (K % GROUP == 0): both weights of a
        # byte share one group, so one scale load per byte instead of two, indexed directly
        # (row·K/GROUP + j // (GROUP/2)), and the scale multiplies the byte's two products once:
        # s · (level0 · x0 + level1 · x1). Weights stay fp32 like _row_dot's.
        # An earlier version broadcast each group's scale through a 3D reshape; Triton turned
        # that into layout shuffles, and the whole GEMV ran at ~265 GB/s instead of ~370.
        half = K // 2
        GP: tl.constexpr = GROUP // 2  # pairs per group
        acc = tl.zeros(rows64.shape, dtype=tl.float32)
        for j0 in range(0, half, BLOCK_P):
            j = j0 + tl.arange(0, BLOCK_P)
            jmask = j < half
            m = rmask[:, None] & jmask[None, :]
            byte = tl.load(buf_ptr + code_base + rows64[:, None] * half + j[None, :], mask=m, other=0).to(tl.int32)
            s = tl.load(scale_ptr + scale_base + rows64[:, None] * (K // GROUP) + (j // GP)[None, :], mask=m, other=0.0)
            # masked bytes are 0, a valid index, and their scale is 0: no mask needed on the lookups
            l0 = tl.load(levels_ptr + (byte & 0xF))
            l1 = tl.load(levels_ptr + (byte >> 4))
            x0 = tl.load(x_ptr + 2 * j, mask=jmask, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + 2 * j + 1, mask=jmask, other=0.0).to(tl.float32)
            acc += tl.sum((l0 * x0[None, :] + l1 * x1[None, :]) * s, axis=1)
        return acc

    @triton.jit
    def _dot(buf_ptr, scale_ptr, levels_ptr, code_base, scale_base, rows64, rmask, x_ptr, K,
             OUT_TY: tl.constexpr, GROUP: tl.constexpr, BLOCK_P: tl.constexpr, GROUPED: tl.constexpr):
        if GROUPED:
            return _row_dot_g(buf_ptr, scale_ptr, levels_ptr, code_base, scale_base, rows64, rmask, x_ptr, K,
                              OUT_TY, GROUP, BLOCK_P)
        else:
            return _row_dot(buf_ptr, scale_ptr, levels_ptr, code_base, scale_base, rows64, rmask, x_ptr, K,
                            OUT_TY, GROUP, BLOCK_P)

    @triton.jit
    def _moe_gate_up(x_ptr, buf_ptr, scale_ptr, levels_ptr, idx_ptr, a_ptr, H, I, STRIDE, SCALE0,
                     GROUP: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr, GROUPED: tl.constexpr):
        # program (row block, expert e): a[e, r] = silu(gate_r · x) * (up_r · x) for rows r of I
        e = tl.program_id(1)
        slot = tl.load(idx_ptr + e)
        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < I
        rows64 = rows.to(tl.int64)
        ty = a_ptr.dtype.element_ty
        code_base = slot * STRIDE
        scale_base = (slot * STRIDE) // 4 + SCALE0
        g = _dot(buf_ptr, scale_ptr, levels_ptr, code_base, scale_base, rows64, rmask, x_ptr, H,
                 ty, GROUP, BLOCK_P, GROUPED)
        u = _dot(buf_ptr, scale_ptr, levels_ptr, code_base, scale_base, rows64 + I, rmask, x_ptr, H,
                 ty, GROUP, BLOCK_P, GROUPED)
        g = g.to(ty).to(tl.float32)  # F.linear's output rounding
        u = u.to(ty).to(tl.float32)
        act = (g / (1.0 + tl.exp(-g))).to(ty).to(tl.float32)  # SiLU in fp32, rounded like torch
        tl.store(a_ptr + e * I + rows64, (act * u).to(ty), mask=rmask)

    @triton.jit
    def _moe_down_part(a_ptr, buf_ptr, scale_ptr, levels_ptr, idx_ptr, w_ptr, part_ptr, NE, H, I, STRIDE,
                       CODE0, SCALE0, GROUP: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr,
                       GROUPED: tl.constexpr):
        # program (row block, expert e): part[e, r] = w_e · (down_e[r] · a[e]), rounded like the
        # unpacked path (matmul output, then the weighted product). Experts run in parallel; the
        # sum over experts happens in order in _sum_parts.
        e = tl.program_id(1)
        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < H
        rows64 = rows.to(tl.int64)
        ty = part_ptr.dtype.element_ty
        slot = tl.load(idx_ptr + e)
        w = tl.load(w_ptr + tl.load(idx_ptr + NE + e)).to(tl.float32)
        y = _dot(buf_ptr, scale_ptr, levels_ptr, slot * STRIDE + CODE0, (slot * STRIDE) // 4 + SCALE0,
                 rows64, rmask, a_ptr + e * I, I, ty, GROUP, BLOCK_P, GROUPED)
        tl.store(part_ptr + e * H + rows64, (y.to(ty).to(tl.float32) * w).to(ty), mask=rmask)

    @triton.jit
    def _sum_parts(part_ptr, out_ptr, eid_ptr, NE, H, ACCUMULATE: tl.constexpr, SORT: tl.constexpr,
                   MAXE: tl.constexpr, BLOCK: tl.constexpr):
        # out[r] (+)= Σ_e part[e, r], rounded after every add like the unpacked path's out += y.
        # The parts are added in the order given, or with SORT in ascending order of their
        # (distinct) expert ids eid[e], so callers needn't sort the router's top-k first.
        # ACCUMULATE: add onto out (a second batch of the same layer).
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = rows < H
        ty = out_ptr.dtype.element_ty
        if ACCUMULATE:
            out = tl.load(out_ptr + rows, mask=m, other=0.0).to(tl.float32)
        else:
            out = tl.zeros([BLOCK], dtype=tl.float32)
        j = tl.arange(0, MAXE)
        jm = j < NE
        if SORT:
            ids = tl.load(eid_ptr + j, mask=jm, other=0)
            rank = tl.sum(((ids[None, :] < ids[:, None]) & jm[None, :]).to(tl.int32), axis=1)
        for r in range(NE):
            if SORT:
                e = tl.sum(tl.where((rank == r) & jm, j, 0))  # the part with the r-th smallest id
            else:
                e = r
            out = (out + tl.load(part_ptr + e * H + rows, mask=m, other=0.0).to(tl.float32)).to(ty).to(tl.float32)
        tl.store(out_ptr + rows, out.to(ty), mask=m)


    # ---- table-driven variants (sync-free decode) ---------------------------------------------
    # Same math as _moe_gate_up / _moe_down_sum, but each expert's record is found through a
    # GPU table of byte addresses, addr[layer * E + expert]: a VRAM slot when the expert is
    # resident, its pinned RAM row otherwise (read over PCIe, "zero-copy"). The expert ids come
    # from a GPU tensor, so no host-side lists are needed and nothing waits for the CPU.

    @triton.jit
    def _expert_addr(tab_ptr, key, sid_ptr, SBASE, SSTRIDE, NS: tl.constexpr):
        # where to read expert `key` (= layer·E + expert): a staging slot if the GPU-side
        # lookahead copied it there for this layer, else the cache table (VRAM slot or RAM row)
        addr = tl.load(tab_ptr + key)
        for j in tl.static_range(NS):
            addr = tl.where(tl.load(sid_ptr + j) == key, SBASE + j * SSTRIDE, addr)
        return addr

    @triton.jit
    def _stage_copy(tab_ptr, host_ptr, gid_ptr, sid_ptr, DST, DST_STRIDE, n_words, LO, HI,
                    PROGS: tl.constexpr, BLOCK: tl.constexpr):
        # program (p, k): copy guessed expert gid[k] from pinned RAM into staging slot k, unless
        # it's already in VRAM (its table address lies in the device tier); sid[k] = its key, or
        # -1 if nothing was copied. Readers run after this kernel, never during it.
        k = tl.program_id(1)
        key = tl.load(gid_ptr + k)
        addr = tl.load(tab_ptr + key)
        resident = (addr >= LO) & (addr < HI)
        if tl.program_id(0) == 0:
            tl.store(sid_ptr + k, tl.where(resident, -1, key))
        if not resident:
            src = tl.load(host_ptr + key).to(tl.pointer_type(tl.int32))
            dst = (DST + k * DST_STRIDE).to(tl.pointer_type(tl.int32))
            for start in range(tl.program_id(0) * BLOCK, n_words, PROGS * BLOCK):
                offs = start + tl.arange(0, BLOCK)
                m = offs < n_words
                tl.store(dst + offs, tl.load(src + offs, mask=m), mask=m)

    @triton.jit
    def _route_stats(tab_ptr, ids_ptr, sid_ptr, guess_ptr, counts_ptr, stats_ptr, on_ptr, ROW0, E, LO, HI,
                     K: tl.constexpr, KP: tl.constexpr, NS: tl.constexpr, NSP: tl.constexpr,
                     NG: tl.constexpr, NGP: tl.constexpr):
        # One program per MoE layer and token, graph-capturable (no host reads):
        #   counts[key] += 1 for the K routed experts (usage, for Runtime.end_token's rebalancing)
        #   and, when on_ptr[0] >= 1, adds this layer's metrics to stats:
        #   [lookups, device hits (VRAM or staging slot), staged hits, staged experts,
        #    guess demand, guess hits]; the guess ones only when on_ptr[0] == 2 (as the readback
        #   path counts them: demand on every layer, hits against the guess for this layer).
        #   Experts are named by key = layer·E + expert.
        j = tl.arange(0, KP)
        jm = j < K
        ids = tl.load(ids_ptr + j, mask=jm, other=0)
        keys = ROW0 + ids
        c = tl.load(counts_ptr + keys, mask=jm, other=0.0)
        tl.store(counts_ptr + keys, c + 1.0, mask=jm)
        on = tl.load(on_ptr)
        if on >= 1:
            addr = tl.load(tab_ptr + keys, mask=jm, other=0)
            dev = (addr >= LO) & (addr < HI) & jm
            staged = tl.zeros((KP,), dtype=tl.int1)
            issued = 0
            if NS > 0:
                s = tl.arange(0, NSP)
                sid = tl.load(sid_ptr + s, mask=s < NS, other=-1)
                staged = (tl.max((keys[:, None] == sid[None, :]).to(tl.int32), axis=1) > 0) & jm
                issued = tl.sum(((sid >= ROW0) & (sid < ROW0 + E)).to(tl.int32))  # this layer's only
            ghit = 0
            gdemand = tl.where(on == 2, K, 0)
            if NG > 0:  # a guess is used once: cleared after being read (-1 = no guess)
                g = tl.arange(0, NGP)
                guess = tl.load(guess_ptr + g, mask=g < NG, other=-1)
                ghit = tl.sum(((tl.max((ids[:, None] == guess[None, :]).to(tl.int32), axis=1) > 0) & jm).to(tl.int32))
                ghit = tl.where(on == 2, ghit, 0)
                tl.store(guess_ptr + g, tl.full((NGP,), -1, tl.int64), mask=g < NG)
            tl.atomic_add(stats_ptr + 0, K)
            tl.atomic_add(stats_ptr + 1, tl.sum((dev | staged).to(tl.int32)))
            tl.atomic_add(stats_ptr + 2, tl.sum(staged.to(tl.int32)))
            tl.atomic_add(stats_ptr + 3, issued)
            tl.atomic_add(stats_ptr + 4, gdemand)
            tl.atomic_add(stats_ptr + 5, ghit)

    @triton.jit
    def _moe_gate_up_t(x_ptr, tab_ptr, eid_ptr, levels_ptr, a_ptr, H, I, ROW0, SCALE0,
                       sid_ptr, SBASE, SSTRIDE, NS: tl.constexpr,
                       GROUP: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr, GROUPED: tl.constexpr):
        e = tl.program_id(1)
        addr = _expert_addr(tab_ptr, ROW0 + tl.load(eid_ptr + e), sid_ptr, SBASE, SSTRIDE, NS)
        codes = addr.to(tl.pointer_type(tl.uint8))
        scales = addr.to(tl.pointer_type(tl.float32))
        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < I
        rows64 = rows.to(tl.int64)
        ty = a_ptr.dtype.element_ty
        g = _dot(codes, scales, levels_ptr, 0, SCALE0, rows64, rmask, x_ptr, H, ty, GROUP, BLOCK_P, GROUPED)
        u = _dot(codes, scales, levels_ptr, 0, SCALE0, rows64 + I, rmask, x_ptr, H, ty, GROUP, BLOCK_P, GROUPED)
        g = g.to(ty).to(tl.float32)
        u = u.to(ty).to(tl.float32)
        act = (g / (1.0 + tl.exp(-g))).to(ty).to(tl.float32)
        tl.store(a_ptr + e * I + rows64, (act * u).to(ty), mask=rmask)

    @triton.jit
    def _moe_down_part_t(a_ptr, tab_ptr, eid_ptr, w_ptr, levels_ptr, part_ptr, H, I, ROW0,
                         CODE0, SCALE0, sid_ptr, SBASE, SSTRIDE, NS: tl.constexpr,
                         GROUP: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr,
                         GROUPED: tl.constexpr):
        # program (row block, expert e): part[e, r] = w_e · (down_e[r] · a[e]) (see _moe_down_part)
        e = tl.program_id(1)
        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < H
        rows64 = rows.to(tl.int64)
        ty = part_ptr.dtype.element_ty
        addr = _expert_addr(tab_ptr, ROW0 + tl.load(eid_ptr + e), sid_ptr, SBASE, SSTRIDE, NS)
        w = tl.load(w_ptr + e).to(tl.float32)
        y = _dot(addr.to(tl.pointer_type(tl.uint8)), addr.to(tl.pointer_type(tl.float32)),
                 levels_ptr, CODE0, SCALE0, rows64, rmask, a_ptr + e * I, I, ty, GROUP, BLOCK_P, GROUPED)
        tl.store(part_ptr + e * H + rows64, (y.to(ty).to(tl.float32) * w).to(ty), mask=rmask)


MAX_EXPERTS = 64  # routed experts per layer and token that one launch handles
# Tiles (BLOCK_N rows, BLOCK_P byte pairs per step, num_warps, num_stages), tuned on Qwen1.5-MoE
# (H 2048, I 1408) on an RTX 4070 SUPER inside CUDA graphs: gate_up 80 -> 38 us, down 57 -> 22 us
# per layer (4 experts), ~345 / ~300 GB/s. BLOCK_P stays 128 (256 weights per partial sum): the
# fp32 summation order then stays close to the exact path's (relative error 3.7e-5 vs 1.1e-4
# with 256 pairs, which would be ~5 us per layer faster).
GATE_UP_TILE = (8, 256, 2, 3)
DOWN_TILE = (8, 128, 1, 3)
SUM_BLOCK = 1024


# Function: grouped
# Params:
#     layout (StoreLayout): an NF4 store's sizes.
# Returns:
#     bool: True if every weight row starts on a group boundary (H and I multiples of G), so
#         the kernels can use _row_dot_g; otherwise they fall back to _row_dot.
# Usage:
#     g = grouped(layout)
def grouped(layout) -> bool:
    G = layout.group_size
    return (G % 2 == 0 and layout.hidden % G == 0 and layout.intermediate % G == 0
            and max(GATE_UP_TILE[1], DOWN_TILE[1]) % (G // 2) == 0)


# Function: _experts
# Params:
#     gate_up (callable(grid, tile, a)): launches the gate_up kernel writing a [ne, I].
#     down (callable(grid, tile, a, part)): launches the down kernel writing part [ne, H].
#     x (Tensor [1, H]), out (Tensor [1, H]), ne/H/I (int), acc (bool): add onto out.
#     eids (Tensor [ne] | None): expert ids; given, the sum runs in ascending id order,
#         otherwise in launch order.
# Returns:
#     None (writes out)
# Description:
#     The three launches both decoders share: gate_up, down per expert, ordered sum.
def _experts(gate_up, down, x, out, ne, H, I, acc, eids=None):
    a = torch.empty((ne, I), dtype=x.dtype, device=x.device)
    part = torch.empty((ne, H), dtype=x.dtype, device=x.device)
    gate_up((triton.cdiv(I, GATE_UP_TILE[0]), ne), GATE_UP_TILE, a)
    down((triton.cdiv(H, DOWN_TILE[0]), ne), DOWN_TILE, a, part)
    _sum_parts[(triton.cdiv(H, SUM_BLOCK),)](part, out, part if eids is None else eids, ne, H, ACCUMULATE=acc,
                                             SORT=eids is not None, MAXE=triton.next_power_of_2(ne),
                                             BLOCK=SUM_BLOCK)


class LayerDecoder:
    """One token through all of a layer's routed NF4 experts in two launches (decode only).

    1. _moe_gate_up, grid (I/BLOCK_N, experts):   a[e] = SiLU(gate_e · x) * (up_e · x)
    2. _moe_down_part, grid (H/BLOCK_N, experts): part[e] = w_e · (down_e · a[e])
    3. _sum_parts, grid (H/SUM_BLOCK):            out = Σ_e (in the given order) part[e]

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
        self.grouped = grouped(layout)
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
    #     Three launches on the current stream, whatever the number of experts.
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
        acc = out is not None
        if out is None:
            out = torch.empty((1, H), dtype=x.dtype, device=x.device)
        w = topw.reshape(-1)
        _experts(lambda grid, tile, a: _moe_gate_up[grid](x, self.buf, self.scales, self.levels, idx, a, H, I,
                                                            self.stride, self.scale0, GROUP=self.G,
                                                            BLOCK_N=tile[0], BLOCK_P=tile[1], GROUPED=self.grouped,
                                                            num_warps=tile[2], num_stages=tile[3]),
                 lambda grid, tile, a, part: _moe_down_part[grid](a, self.buf, self.scales, self.levels, idx, w,
                                                                   part, ne, H, I, self.stride, self.code0,
                                                                   self.down_scale0, GROUP=self.G,
                                                                   BLOCK_N=tile[0], BLOCK_P=tile[1],
                                                                   GROUPED=self.grouped,
                                                                   num_warps=tile[2], num_stages=tile[3]),
                 x, out, ne, H, I, acc)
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


class TableDecoder:
    """One token through a layer's routed NF4 experts, found through a GPU address table.

    The sync-free twin of LayerDecoder (same per-expert math and rounding): expert ids and
    weights stay on the GPU, and each expert's record is read from wherever the table says,
    VRAM or pinned RAM. All experts go in one batch in ascending id order, so the result is the
    same from run to run whatever the cache holds (LayerDecoder's ready/rest split isn't).
    """

    # Function: __init__
    # Params:
    #     layout (StoreLayout): expert shapes and the NF4 record layout.
    #     table (Tensor int64 [layers, E], CUDA): byte address of each expert's record.
    #     levels (Tensor float32 [16], CUDA): the NF4 table.
    # Returns:
    #     None
    # Usage:
    #     dec = TableDecoder(cache.layout, cache.table, cache.dequant.levels)
    def __init__(self, layout, table, levels):
        self.H, self.I, self.G = layout.hidden, layout.intermediate, layout.group_size
        self.table, self.levels, self.E = table, levels, table.shape[1]
        self.code0 = 2 * self.I * self.H // 2  # bytes: down's codes start after gate_up's
        self.scale0 = (layout.numel // 2) // 4  # float32 units: absmax after all codes
        self.down_scale0 = self.scale0 + 2 * self.I * self.H // self.G
        self.grouped = grouped(layout)

    # Function: run
    # Params:
    #     x (Tensor [1, H]): the token's hidden state.
    #     layer (int): the layer (row of the table).
    #     eids (Tensor int64 [n], CUDA): the routed expert ids (distinct, any order).
    #     w (Tensor [n], CUDA): their routing weights, same order.
    #     stage ((ids, base, stride, n) | None): a Stager set for this layer: experts whose key
    #         is in ids are read from staging slot j (base + j·stride) instead of the table.
    # Returns:
    #     Tensor [1, H]: Σ_e w_e · expert_e(x), summed in ascending expert id order.
    # Description:
    #     Three launches, nothing read back to the host: graph-capturable. Where the bytes come
    #     from never changes the result.
    # Usage:
    #     out = dec.run(h, layer, eids, w)
    def run(self, x, layer, eids, w, stage=None):
        H, I, ne = self.H, self.I, eids.numel()
        row0 = layer * self.E
        sid, sbase, sstride, ns = stage if stage is not None else (self.table, 0, 0, 0)
        out = torch.empty((1, H), dtype=x.dtype, device=x.device)
        G, gr, tab, lv = self.G, self.grouped, self.table, self.levels
        _experts(lambda grid, tile, a: _moe_gate_up_t[grid](x, tab, eids, lv, a, H, I, row0, self.scale0, sid,
                                                             sbase, sstride, ns, GROUP=G, BLOCK_N=tile[0],
                                                             BLOCK_P=tile[1], GROUPED=gr,
                                                             num_warps=tile[2], num_stages=tile[3]),
                 lambda grid, tile, a, part: _moe_down_part_t[grid](a, tab, eids, w, lv, part, H, I, row0,
                                                                     self.code0, self.down_scale0, sid, sbase,
                                                                     sstride, ns, GROUP=G, BLOCK_N=tile[0],
                                                                     BLOCK_P=tile[1], GROUPED=gr,
                                                                     num_warps=tile[2], num_stages=tile[3]),
                 x, out, ne, H, I, False, eids)
        return out


# Function: route_stats
# Params:
#     table (Tensor int64 [layers, E]): cache.table.  ids (Tensor int64 [k]): routed expert ids.
#     row0 (int): layer · E.  lo / hi (int): the device tier's byte range.
#     counts (Tensor float32 [layers, E]): usage counters (bumped).
#     stats (Tensor int64 [6]), on (Tensor int32 [1]): metrics, added only while on[0] == 1.
#     stage ((ids, base, stride, n) | None): the layer's Stager set.  guess (Tensor [n] | None):
#         the predictor's guess for this layer (expert ids).
# Returns:
#     None
# Description:
#     One launch, no host reads: DecodeStep records it into graph C after the experts.
def route_stats(table, ids, row0, lo, hi, counts, stats, on, stage=None, guess=None):
    k = ids.numel()
    sid, ns = (stage[0], stage[3]) if stage is not None else (ids, 0)
    g, ng = (guess, guess.numel()) if guess is not None else (ids, 0)
    _route_stats[(1,)](table, ids, sid, g, counts, stats, on, row0, table.shape[1], lo, hi,
                       K=k, KP=triton.next_power_of_2(k), NS=ns, NSP=triton.next_power_of_2(max(ns, 1)),
                       NG=ng, NGP=triton.next_power_of_2(max(ng, 1)), num_warps=1)


class Stager:
    """GPU-side lookahead prefetch: copies guessed experts into VRAM staging slots.

    A ring of `sets` staging sets of K slots each (sets = depth + 1). MoE layer number t
    reads set t % sets. While layer l runs, the guess for layer t = l + depth is copied from pinned
    RAM into set t % sets on a side stream, overlapping the dense work of the layers in between.
    Experts already in VRAM aren't copied. Each slot's id is the global key layer·E + expert
    (or -1), so a set holding another layer's experts never matches. The bytes of an expert
    never change, so a staged copy stays valid until its slot is overwritten.
    """

    PROGS = 8  # blocks per expert: enough for PCIe, few enough to leave the SMs to compute
    BLOCK = 1024

    # Function: __init__
    # Params:
    #     cache (ExpertCache): with its table enabled (cache.table / cache.host_table).
    #     k (int): guesses per layer (top_k + extra).
    #     depth (int): how many MoE layers ahead the copy is made.
    #     moe_layers (list[int]): the MoE layer indices, in order.
    # Returns:
    #     None
    def __init__(self, cache, k: int, depth: int, moe_layers):
        self.cache, self.k, self.depth, self.sets = cache, k, depth, depth + 1
        self.pos = {l: i for i, l in enumerate(moe_layers)}  # sets go by MoE position, not layer index
        self.E = cache.table.shape[1]
        self.n_words = (cache.layout.payload_bytes + 3) // 4  # whole int32 words per record
        self.stride = (self.n_words * 4 + 15) // 16 * 16  # bytes per staging slot
        self.buf = torch.empty((self.sets, k, self.stride), dtype=torch.uint8, device=cache.table.device)
        self.ids = torch.full((self.sets, k), -1, dtype=torch.int64, device=cache.table.device)
        lo = cache.dev_buf.data_ptr()
        self.lo, self.hi = lo, lo + cache.dev_buf.numel() * cache.dev_buf.element_size()
        self.stream = torch.cuda.Stream(device=cache.table.device)
        self.ready: dict[int, torch.cuda.Event] = {}  # target layer -> copy finished

    # Function: set_for
    # Params:
    #     layer (int): the layer whose experts are about to run.
    # Returns:
    #     tuple: (ids, base address, stride, k) for TableDecoder.run(stage=...).
    def set_for(self, layer: int):
        s = self.pos[layer] % self.sets
        return (self.ids[s], self.buf[s].data_ptr(), self.stride, self.k)

    # Function: stage
    # Params:
    #     target (int): the layer the guess is for.
    #     guess (Tensor int64 [k], CUDA): its guessed expert ids.
    # Returns:
    #     None
    # Description:
    #     Queues the copy on the side stream after everything queued so far on the current
    #     stream (so earlier readers of the set are done), and records when it's finished.
    def stage(self, target: int, guess: torch.Tensor) -> None:
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.copy(target, guess)  # its temporaries belong to the side stream
            ev = torch.cuda.Event()
            ev.record(self.stream)
        guess.record_stream(self.stream)  # made on the current stream, read on the side stream
        self.ready[target] = ev

    # Function: copy
    # Params:
    #     target (int), guess (Tensor int64 [k], CUDA): as in stage.
    # Returns:
    #     Tensor: the global keys it copied (keep alive until the copy ran).
    # Description:
    #     The copy itself, on the current stream, no events: GPU work only, so DecodeStep can
    #     record it as a CUDA graph and replay it on self.stream.
    def copy(self, target: int, guess: torch.Tensor) -> torch.Tensor:
        s = self.pos[target] % self.sets
        keys = guess.reshape(-1)[: self.k] + target * self.E
        _stage_copy[(self.PROGS, keys.numel())](self.cache.table, self.cache.host_table, keys, self.ids[s],
                                                self.buf[s].data_ptr(), self.stride, self.n_words,
                                                self.lo, self.hi, PROGS=self.PROGS, BLOCK=self.BLOCK)
        return keys

    # Function: wait
    # Params:
    #     layer (int): the layer whose experts are about to run.
    # Returns:
    #     None
    # Description:
    #     Makes the current stream wait for that layer's staging copy, if one was queued.
    def wait(self, layer: int) -> None:
        ev = self.ready.pop(layer, None)
        if ev is not None:
            torch.cuda.current_stream().wait_event(ev)
