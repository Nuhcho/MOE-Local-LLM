"""Drop-in replacement for a model's MoE block that pulls experts from the cache.

The math of one MoE block, for a token x [H] with router W_r [E, H]:
    routing weights   w_i  for the top-k experts i (see OffloadedMoEBlock.route)
    expert output     f_i(x) = W_down_i @ ( act(W_gate_i @ x) * (W_up_i @ x) )
    block output      y = sum_{i in topk} w_i * f_i(x)
                          (+ sigmoid(w_sg . x) * shared_expert(x)   for Qwen2-MoE)
"""

from __future__ import annotations

import os
from collections import deque
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN

from . import fused_ops, nf4_kernel
from .cache import ExpertCache
from .predictors import ModelContext, Predictor

_NO_LABEL = nullcontext()


# Function: label
# Params:
#     runtime (Runtime): the runtime; its `profile` flag turns labels on.
#     name (str): the label shown in torch.profiler traces, e.g. "moe.route_sync".
# Returns:
#     context manager: torch.profiler.record_function(name) when profiling, else a no-op.
# Description:
#     Marks a span of the hot path for bench/profile_decode.py. Off by default, so normal runs
#     don't pay for it. Labels never change what is computed.
# Usage:
#     with label(self, "moe.predictor"): ...
def label(runtime, name: str):
    return torch.profiler.record_function(name) if runtime.profile else _NO_LABEL


# Function: _to_host
# Params:
#     a (Tensor): e.g. the routing topi [T, k] (int64), on the device.
#     b (Tensor): e.g. a predictor's queued result, on the same device.
# Returns:
#     (Tensor, Tensor) on the CPU: a and b with their own shapes and dtypes.
# Description:
#     Copies both with ONE device->host transfer (one sync instead of two): flattens them into
#     one buffer and splits it on the host. Mixed dtypes go through float32, which holds every
#     integer below 2^24 exactly (expert ids), so the copy changes no values.
# Usage:
#     topi_cpu, queued_cpu = _to_host(topi, queued)
def _to_host(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dt = a.dtype if a.dtype == b.dtype else torch.float32
    both = torch.cat([a.reshape(-1).to(dt), b.reshape(-1).to(dt)]).cpu()
    n = a.numel()
    return both[:n].view(a.shape).to(a.dtype), both[n:].view(b.shape).to(b.dtype)


class Runtime:
    """Shared state for all offloaded MoE blocks of one model."""

    # Function: __init__
    # Params:
    #     cache (ExpertCache): the expert cache all blocks share.
    #     predictor (Predictor): the prefetch predictor.
    #     ctx (ModelContext): model info (layers, routers, norms).
    # Returns:
    #     None
    # Description:
    #     Holds the per-request state: prefill vs decode, the captured residuals, and which
    #     experts were predicted for each layer (for pred_recall).
    # Usage:
    #     created by load_offloaded_model
    def __init__(self, cache: ExpertCache, predictor: Predictor, ctx: ModelContext):
        self.cache = cache
        self.predictor = predictor
        self.ctx = ctx
        self.decoding = False
        self.residuals: dict[int, torch.Tensor] = {}  # layer -> residual entering its MoE block
        self.predicted: dict[int, set[int]] = {}  # layer -> experts predicted before it ran
        self.profile = False  # True: label hot-path spans for torch.profiler (see label())
        # NF4 decode: multiply straight from the packed weights, all of a layer's experts in two
        # launches (nf4_kernel.LayerDecoder; equal up to rounding) instead of unpacking each
        # expert then F.linear (bitwise exact).
        # MOE_NF4_EXACT=1 or nf4_fused = False keeps the exact path.
        self.nf4_fused = os.environ.get("MOE_NF4_EXACT", "") in ("", "0")
        self._decoder = None  # nf4_kernel.LayerDecoder, built on first use
        # Sync-free NF4 decode (nf4_kernel.TableDecoder): when the RAM tier holds every expert,
        # the GPU finds each expert through cache.table (VRAM slot or pinned RAM row) and the
        # routing is read back asynchronously for bookkeeping, so no layer waits for the CPU.
        # MOE_NO_SYNCFREE=1 turns it off.
        self.syncfree = os.environ.get("MOE_NO_SYNCFREE", "") in ("", "0")
        self._table_dec = None  # TableDecoder; False = not possible with this cache
        self._pending: deque = deque()  # routing copies on their way to the host
        self._pinned: dict = {}  # (numel, dtype) -> free pinned readback buffers
        # GPU-side lookahead prefetch in sync-free mode (nf4_kernel.Stager): the lookahead guess
        # is copied into VRAM staging slots on a side stream, with no CPU decision in between.
        # MOE_NO_GPU_STAGE=1 turns it off (then the CPU prefetches the guesses, ~1 layer late).
        self.gpu_stage = os.environ.get("MOE_NO_GPU_STAGE", "") in ("", "0")
        self._stager = None  # Stager; False = not possible with this predictor / cache
        self._no_stage = None  # (table, predictor) that _stager = False was decided for
        # Sync-free usage counters and GPU-side metrics (_route_buffers, end_token): the VRAM
        # set is rebalanced every `rebalance_period` tokens toward the most used experts.
        self.rebalance = os.environ.get("MOE_NO_REBALANCE", "") in ("", "0")
        # #7: guesses >= 2 MoE layers ahead go disk -> RAM only (no VRAM slot, no eviction)
        self.host_stage = os.environ.get("MOE_NO_HOST_STAGE", "") in ("", "0")
        self.rebalance_period, self.rebalance_decay = 4, 0.8  # decay per period: half-life ~12 tokens
        self.rebalance_swaps, self.rebalance_hyst, self.rebalance_margin = 16, 2.0, 2.0
        self.counts = self.gstats = self.stats_on = self.guess_buf = None
        self._stats_flag = 0  # host copy of stats_on
        self._stats_dirty = False  # route_stats counted something since the last drain
        self._host_hits = 0  # hits counted on the host while every expert is in VRAM
        self._tok = 0
        self._counts_host = self._counts_ev = None

    # Function: begin_request
    # Params:
    #     prompt (PromptInfo | None): prompt length and newest user message, for predictors
    #         that use them (SemanticPredictor); None is fine for the others.
    # Returns:
    #     None
    # Description:
    #     Switches to prefill mode and resets per-request predictor state.
    # Usage:
    #     runtime.begin_request(); model(prompt_ids, ...)   # before every prompt
    def begin_request(self, prompt=None) -> None:
        self.drain_async()
        self.decoding = False
        self.predicted.clear()
        self.predictor.begin_request(prompt)

    # Forget a request that stopped halfway. Everything built during decoding is made again
    # on the next request, because any of it may be half finished.
    def abort(self) -> None:
        self.cache.repair()
        self.decoding = False
        self.predicted.clear()
        self.residuals.clear()
        self._pending.clear()
        self._stats_dirty, self._host_hits = False, 0
        self._decoder = self._table_dec = self._stager = None

    # Function: reset_session
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     A new conversation starts: the predictor forgets state kept across requests.
    # Usage:
    #     runtime.reset_session()   # e.g. on /clear in chat
    def reset_session(self) -> None:
        self.predictor.reset_session()

    # Function: end_prefill
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Switches to decode mode and prefetches the predictor's warm-up experts for the
    #     first decode step.
    # Usage:
    #     model(prompt_ids, ...); runtime.end_prefill()   # then decode token by token
    def end_prefill(self) -> None:
        self.decoding = True
        predicted = self.predictor.on_prefill_end()
        for l, e in predicted:
            self.predicted.setdefault(l, set()).add(e)
        self.cache.prefetch(predicted)

    # Function: _prefetch_guesses
    # Params:
    #     layer (int): the MoE layer the predictor was asked at.
    #     predicted (list[(layer, expert)]): its guesses, nearest layer first.
    # Returns:
    #     None
    # Description:
    #     Guesses for the next MoE layer are prefetched to VRAM; with host_stage (#7, default),
    #     guesses for layers further ahead are only read disk -> RAM, so a less accurate guess
    #     never takes or evicts a VRAM slot. When the predictor runs at the next layer, those
    #     experts become depth-1 guesses and get promoted from RAM. Without a RAM tier (or with
    #     MOE_NO_HOST_STAGE=1) everything goes to VRAM as before.
    # Usage:
    #     self._prefetch_guesses(layer, predicted)
    def _prefetch_guesses(self, layer: int, predicted) -> None:
        nxt = self.ctx.next_layers(layer, 1)
        if not (self.host_stage and self.cache.host_slots and nxt):
            self.cache.prefetch(predicted)
            return
        near = [k for k in predicted if k[0] == nxt[0]]
        self.cache.prefetch(near)
        if len(near) < len(predicted):
            self.cache.prefetch([k for k in predicted if k[0] != nxt[0]], host_only=True)

    # Function: run_experts
    # Params:
    #     layer (int): this MoE layer.
    #     h (Tensor [T, H]): the normalized hidden states of T tokens.
    #     topi (Tensor [T, k]): chosen expert ids per token.
    #     topw (Tensor [T, k]): routing weights per token.
    #     act (callable): the expert activation (e.g. SiLU).
    # Returns:
    #     Tensor [T, H]: y_t = sum_{i in topk(t)} w_{t,i} * f_i(h_t),
    #         f_i(x) = W_down_i @ ( act(W_gate_i @ x) * (W_up_i @ x) )
    # Description:
    #     1. Lets the predictor queue its GPU work (Predictor.queue), then copies the routing
    #        and that result to the host together (the one sync per layer), protects and
    #        urgently loads this layer's experts.
    #     2. While decoding, scores the earlier predictions for this layer (pred_recall) and
    #        asks the predictor about later layers (on_layer, with the queued result).
    #     3. Computes experts already on the device first, so the rest have time to arrive.
    #     4. Sums the results in ascending expert order, which keeps them bitwise identical to
    #        the Hugging Face implementation.
    # Usage:
    #     out = self.runtime.run_experts(self.layer, h, topi, topw, self.act)   # from the block
    def run_experts(self, layer: int, h: torch.Tensor, topi: torch.Tensor, topw: torch.Tensor,
                    act) -> torch.Tensor:
        cache = self.cache
        residual = self.residuals.get(layer)
        dec = self._table_decoder(h, act)
        if dec:
            return self._run_syncfree(dec, layer, h, topi, topw, residual)
        self.drain_async()  # leaving sync-free mode: finish its bookkeeping first
        # The predictor queues its GPU work (e.g. the next layer's router) before the sync, so
        # its answer comes back in the same copy as the routing: one wait per layer, not two.
        with label(self, "moe.predictor_queue"):
            queued = self.predictor.queue(layer, residual, self.decoding)
        # The one device->host sync per layer: everything below indexes with host-side routing,
        # so queuing expert compute never waits for the GPU.
        with label(self, "moe.route_sync"):
            if queued is None:
                topi_cpu = topi.cpu()
            else:
                topi_cpu, queued = _to_host(topi, queued)
        experts = torch.unique(topi_cpu).tolist()
        if experts[-1] >= cache.layout.num_experts:  # would silently read another layer's expert
            raise IndexError(f"layer {layer} routed to expert {experts[-1]} of {cache.layout.num_experts}")
        keys = [(layer, e) for e in experts]
        cache.begin_layer(layer, keys)
        with label(self, "moe.prefetch_urgent"):
            cache.prefetch(keys, urgent=True)  # this layer's experts are known now: most urgent
        if self.decoding:  # score the predictions made for this layer, independent of cache size
            m = cache.metrics
            m.pred_demand += len(experts)  # |needed|
            m.pred_hits += len(self.predicted.pop(layer, set()).intersection(experts))  # |predicted ∩ needed|

        # The predictor runs after the experts that need no disk read are queued: the sync above
        # left the GPU idle, so Python done before those launches is pure latency, while after
        # them it overlaps their compute. It still runs before any wait for a disk read (get()
        # blocks), so the next layer's reads start as early as before.
        # Function: predict
        # Params:
        #     none
        # Returns:
        #     None
        # Description:
        #     Asks the predictor for upcoming experts and prefetches them (once per layer).
        def predict():
            with label(self, "moe.predictor"):
                if queued is None:
                    predicted = self.predictor.on_layer(layer, topi_cpu, residual, self.decoding)
                else:  # pure Python: the guess is already on the host
                    predicted = self.predictor.on_layer(layer, topi_cpu, residual, self.decoding,
                                                        queued=queued)
                for l, e in predicted:
                    self.predicted.setdefault(l, set()).add(e)
                self._prefetch_guesses(layer, predicted)

        # Compute experts that are already resident first, giving the rest time to arrive.
        single = h.shape[0] == 1  # decode: slicing replaces gathers, no index tensors needed
        if (single and self.nf4_fused and cache.dequant is not None
                and nf4_kernel.LayerDecoder.supports(cache.layout, cache.dev_buf, act, h)):
            return self._run_packed(keys, h, topi_cpu, topw.to(h.dtype), predict)
        outputs = {}
        ordered = sorted(keys, key=lambda k: not cache.on_device(k))
        n_ready = sum(1 for k in ordered if cache.on_device(k))
        for i, key in enumerate(ordered):
            if i == n_ready:
                predict()  # before the first expert that still waits for a disk read
            tok, pos = torch.where(topi_cpu == key[1])  # tokens routed to this expert, and their slot in top-k
            with label(self, "moe.cache_get"):
                gate_up, down = cache.get(key)
            if single:
                p = int(pos[0])
                x, w = h[:1], topw[:1, p : p + 1]
            else:
                tok, pos = tok.to(h.device), pos.to(h.device)
                x, w = h[tok], topw[tok, pos, None]
            with label(self, "moe.expert_matmul"):
                # [gate; up] = W_gate_up @ x   (one matmul for both, then split)
                gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
                # y = w * W_down @ (act(gate) * up)
                y = F.linear(act(gate) * up, down) * w
            outputs[key[1]] = (tok, y)
            cache.release(key)
        if n_ready == len(ordered):
            predict()
        cache.unprotect()

        # Accumulate in expert order so results match the reference implementation exactly.
        # out_t = sum over experts e (ascending) of y_{e,t}
        out = torch.zeros_like(h)
        for e in sorted(outputs):
            tok, y = outputs[e]
            if single:
                out += y.to(out.dtype)  # same single add per element as index_add_
            else:
                out.index_add_(0, tok, y.to(out.dtype))
        return out

    # Function: _table_decoder
    # Params:
    #     h (Tensor [T, H]): the layer's input.  act: the expert activation.
    # Returns:
    #     TableDecoder | None: the sync-free decoder if this call can use it, else None.
    # Description:
    #     Sync-free needs: decode, one token, the fused NF4 path, a supported shape/activation,
    #     and a cache whose RAM tier holds every expert (cache.enable_table(), which also
    #     preloads the RAM tier the first time). Decided once per cache table.
    def _table_decoder(self, h, act):
        if not (self.syncfree and self.decoding and self.nf4_fused and h.shape[0] == 1):
            return None
        cache = self.cache
        dec = self._table_dec
        if dec is False or (dec is not None and dec.table is cache.table):
            return dec or None
        if (cache.dequant is None or not nf4_kernel.AVAILABLE
                or not nf4_kernel.LayerDecoder.supports(cache.layout, cache.dev_buf, act, h)
                or not cache.enable_table()):
            self._table_dec = False
            return None
        self._table_dec = nf4_kernel.TableDecoder(cache.layout, cache.table, cache.dequant.levels)
        self._route_buffers()
        return self._table_dec

    # Function: _route_buffers
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     (Re)creates the sync-free GPU buffers for the current cache table, outside any graph
    #     capture: usage counters (float32, like the table), metrics [6] with their on/off flag,
    #     and guess_buf[layer] = the predictor's latest guess for that layer (-1 = none).
    def _route_buffers(self):
        t = self.cache.table
        self.counts = torch.zeros(t.shape, dtype=torch.float32, device=t.device)
        self.gstats = torch.zeros(6, dtype=torch.int64, device=t.device)
        self.stats_on = torch.zeros(1, dtype=torch.int32, device=t.device)
        self._stats_flag = 0
        n = self.ctx.top_k + getattr(self.predictor, "extra", 0)
        self.guess_buf = torch.full((t.shape[0], max(n, 1)), -1, dtype=torch.int64, device=t.device)
        self._counts_host = self._counts_ev = None
        self._tok = 0

    # Function: _set_stats_flag
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Before a layer's graph C: tells route_stats whether to count the metrics. 0 = no (the
    #     host reads the routing back and counts them), 1 = hits only (every expert in VRAM:
    #     the predictor is skipped), 2 = hits and guesses (demand on every decoded layer, as the
    #     readback path counts it). Written to the GPU only when it changes.
    def _set_stats_flag(self):
        if self.counts is None:
            return
        flag = 0 if not self._gpu_routing() else 1 if self.cache.all_on_device() else 2
        if flag != self._stats_flag:
            self.stats_on.fill_(flag)
            self._stats_flag = flag

    # Function: _gpu_routing
    # Params:
    #     none
    # Returns:
    #     bool: True if the host doesn't need each layer's routing: every expert is in VRAM,
    #     or the predictor is `none`, or a folded lookahead whose guesses the GPU stages itself.
    #     Then the GPU counts the metrics (route_stats) and the per-layer readback is skipped.
    def _gpu_routing(self) -> bool:
        from .predictors.base import NonePredictor
        return self.cache.all_on_device() or isinstance(self.predictor, NonePredictor) or bool(self._stager)

    # Function: _run_syncfree
    # Params:
    #     dec (TableDecoder), layer (int), h (Tensor [1, H]), topi / topw (Tensor [1, k], GPU),
    #     residual (Tensor | None): as in run_experts.
    # Returns:
    #     Tensor [1, H]: Σ_e w_e · expert_e(h), experts summed in ascending id order.
    # Description:
    #     No host sync: the predictor queues its GPU work, the experts run through the address
    #     table (resident ones from VRAM, the rest straight from pinned RAM), and the routing
    #     plus the predictor's guess are copied to pinned memory with an event. The CPU does the
    #     bookkeeping (_process_routing) for copies that have landed, usually a layer or so
    #     later; at most MAX_PENDING copies wait, then it blocks on the oldest.
    MAX_PENDING = 64

    def _run_syncfree(self, dec, layer, h, topi, topw, residual):
        with label(self, "moe.predictor_queue"):
            queued = self.syncfree_queue(layer, residual)
            self.stage_after(layer, queued)
        with label(self, "moe.expert_matmul"):
            self.stage_wait(layer)
            out = self.syncfree_experts(dec, layer, h, topi, topw)
        self.syncfree_finish(layer, topi, queued, residual)
        return out

    # Function: syncfree_queue
    # Params:
    #     layer (int), residual (Tensor | None): as in run_experts.
    # Returns:
    #     Tensor | None: the predictor's queued guess, or None when every expert is already in
    #     VRAM (nothing to prefetch: skip its kernels, staging and bookkeeping).
    def syncfree_queue(self, layer, residual):
        self._set_stats_flag()
        if self.cache.all_on_device():
            return None
        return self.queue_guess(layer, residual)

    # Function: queue_guess
    # Params:
    #     layer (int), residual (Tensor | None): as in run_experts.
    # Returns:
    #     Tensor | None: predictor.queue's guess; a folded lookahead's ids are also copied to
    #     guess_buf[next layers] (route_stats scores them). GPU work only for a folded
    #     lookahead, so DecodeStep can record it as a CUDA graph.
    def queue_guess(self, layer, residual):
        queued = self.predictor.queue(layer, residual, self.decoding)
        if queued is not None and self.guess_buf is not None and queued.dtype == torch.int64:
            nxts = self.ctx.next_layers(layer, queued.shape[0])  # folded lookahead: [depth, n] ids
            n = min(queued.shape[1], self.guess_buf.shape[1])
            for j, t in enumerate(nxts):
                self.guess_buf[t, :n].copy_(queued[j, :n])
        return queued

    # Function: syncfree_experts
    # Params:
    #     dec (TableDecoder), layer (int), h (Tensor [1, H]), topi / topw (Tensor [1, k], GPU).
    # Returns:
    #     Tensor [1, H]: the routed experts' weighted sum, in ascending expert id order.
    # Description:
    #     GPU work only, no host reads: DecodeStep records it into a CUDA graph.
    def syncfree_experts(self, dec, layer, h, topi, topw):
        st = self._stager  # the decoder sums in ascending id order: the synchronous path's order
        stage = st.set_for(layer) if st else None
        ids = topi.reshape(-1)
        out = dec.run(h, layer, ids, topw.reshape(-1).to(h.dtype), stage)  # the kernels take h's dtype
        if self.counts is not None and not self.cache.all_on_device():  # all in VRAM: hits counted on the host
            cache = self.cache
            lo = cache.dev_buf.data_ptr()
            guess = self.guess_buf[layer] if getattr(self.predictor, "folded", None) else None
            nf4_kernel.route_stats(cache.table, ids, layer * dec.E, lo,
                                   lo + cache.dev_buf.numel() * cache.dev_buf.element_size(),
                                   self.counts, self.gstats, self.stats_on, stage, guess)
        return out

    # Function: get_stager
    # Params:
    #     none
    # Returns:
    #     Stager | None: the GPU-side prefetcher, if this runtime can use one: sync-free mode
    #     (cache.table enabled) and a lookahead predictor with folded routers.
    # Description:
    #     Built once per (cache table, predictor); call it outside graph capture.
    def get_stager(self):
        st, cache, p = self._stager, self.cache, self.predictor
        if not self.gpu_stage or cache.table is None:
            self._stager = None  # off: stop using its slots
            return None
        if st and st.table is cache.table and st.predictor is p:
            return st
        if st is False and self._no_stage == (cache.table, p):
            return None
        from .predictors.lookahead_gate import LookaheadGatePredictor
        if not (isinstance(p, LookaheadGatePredictor) and p.folded):
            self._stager, self._no_stage = False, (cache.table, p)
            return None
        st = nf4_kernel.Stager(cache, self.ctx.top_k + p.extra, p.depth, self.ctx.moe_layers)
        st.table, st.predictor = cache.table, p
        self._stager = st
        return st

    # Function: stage_after
    # Params:
    #     layer (int): the layer about to run its experts.
    #     queued (Tensor | None): the lookahead's queued guess, [n_next, top_k + extra] expert
    #         ids for the next MoE layers in order.
    # Returns:
    #     None
    # Description:
    #     Copies the guess for the layer `depth` ahead into its staging set (the first MoE
    #     layer also stages the nearer ones, which no earlier layer of this token did).
    def stage_after(self, layer, queued) -> None:
        if queued is None or not self.decoding:
            return
        st = self.get_stager()
        if st is None:
            return
        nxts = self.ctx.next_layers(layer, st.depth)
        first = layer == self.ctx.moe_layers[0]
        for j, t in enumerate(nxts):
            if j == st.depth - 1 or first:
                st.stage(t, queued[j])

    # Function: stage_wait
    # Params:
    #     layer (int): the layer about to run its experts.
    # Returns:
    #     None
    # Description:
    #     The current stream waits for that layer's staging copy, if one is in flight.
    def stage_wait(self, layer) -> None:
        if self._stager:
            self._stager.wait(layer)

    # Function: syncfree_finish
    # Params:
    #     layer (int), topi (Tensor [1, k], GPU), queued (Tensor | None): the predictor's
    #         queued guess, residual (Tensor | None).
    # Returns:
    #     None
    # Description:
    #     Copies routing + guess into a pinned buffer (no wait) with an event, then does the
    #     bookkeeping (_process_routing) of every earlier copy that has landed; past
    #     MAX_PENDING waiting copies it blocks on the oldest.
    def syncfree_finish(self, layer, topi, queued, residual):
        if self._stats_flag:
            if self._stats_flag == 1:  # every expert in VRAM: route_stats isn't run, all hits
                self._host_hits += topi.numel()
            else:
                self._stats_dirty = True
            # The host doesn't need this layer's routing: the GPU counted usage and metrics
            # (route_stats), the VRAM set changes only in end_token, and guesses are staged on
            # the GPU. Skip the copy and the bookkeeping (Qwen NF4, all in VRAM: 8.34 -> 7.69
            # ms per token).
            while self._pending and self._pending[0][1].query():  # copies from an earlier mode
                self._process_routing(self._pending.popleft())
            return
        with label(self, "moe.readback"):
            parts = [topi.reshape(-1)]
            qinfo = None
            if queued is not None:
                parts.append(queued.reshape(-1))
                qinfo = (queued.shape, queued.dtype)
            st = self._stager
            if st:  # which experts were staged for this layer (global keys, -1 = none)
                parts.append(st.set_for(layer)[0])
            n_staged = st.k if st else 0
            if len(parts) == 1:
                src = parts[0]
            else:
                dt = topi.dtype if all(t.dtype == topi.dtype for t in parts) else torch.float32  # exact < 2^24
                src = torch.cat([t.to(dt) for t in parts])
            free = self._pinned.setdefault((src.numel(), src.dtype), [])
            host = free.pop() if free else torch.empty(src.shape, dtype=src.dtype, pin_memory=True)
            host.copy_(src, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            self._pending.append((layer, ev, host, topi.shape, topi.dtype, qinfo, residual, n_staged))
        with label(self, "moe.bookkeeping"):
            while self._pending and (len(self._pending) > self.MAX_PENDING or self._pending[0][1].query()):
                self._process_routing(self._pending.popleft())

    # Function: _process_routing
    # Params:
    #     entry (tuple): (layer, event, pinned host tensor, topi shape, topi dtype,
    #         (queued shape, dtype) or None, residual), from _run_syncfree. The residual is
    #         only passed on (predictors read the queued guess; with a queued guess they
    #         don't touch it, and it may already hold a later token in graph mode).
    # Returns:
    #     None
    # Description:
    #     The synchronous path's bookkeeping for a layer the GPU already ran: begin_layer,
    #     use_async (hits, LRU, promotions), prediction scoring, then the predictor's guesses
    #     for later layers are prefetched (RAM -> VRAM). In layer order, like the GPU ran them.
    def _process_routing(self, entry):
        layer, ev, host, ishape, idt, qinfo, residual, n_staged = entry
        ev.synchronize()
        n = ishape.numel()
        topi_cpu = host[:n].view(ishape).to(idt, copy=True)
        nq = qinfo[0].numel() if qinfo else 0
        queued = host[n:n + nq].view(qinfo[0]).to(qinfo[1], copy=True) if qinfo else None
        E = self.cache.layout.num_experts
        staged = {(layer, int(k) - layer * E) for k in host[n + nq:n + nq + n_staged].tolist()
                  if layer * E <= k < (layer + 1) * E}
        self._pinned[(host.numel(), host.dtype)].append(host)  # values copied out above
        cache = self.cache
        experts = torch.unique(topi_cpu).tolist()
        keys = [(layer, e) for e in experts]
        cache.begin_layer(layer, keys)
        cache.use_async(keys, staged)
        if cache.all_on_device():  # nothing to prefetch; the predictor would only cost time
            self.predicted.pop(layer, None)
            cache.unprotect()
            return
        if self.decoding:
            m = cache.metrics
            if staged:
                used = len(staged.intersection(keys))
                m.prefetch_issued += len(staged)
                m.prefetch_used += used
                m.prefetch_wasted += len(staged) - used
            m.pred_demand += len(experts)
            m.pred_hits += len(self.predicted.pop(layer, set()).intersection(experts))
        with label(self, "moe.predictor"):
            if queued is None:
                predicted = self.predictor.on_layer(layer, topi_cpu, residual, self.decoding)
            else:
                predicted = self.predictor.on_layer(layer, topi_cpu, residual, self.decoding, queued=queued)
            for l, e in predicted:
                self.predicted.setdefault(l, set()).add(e)
            if not self._stager:  # with GPU staging the guesses are already being copied
                self._prefetch_guesses(layer, predicted)
        cache.unprotect()

    # Function: drain_async
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Finishes the bookkeeping of every routing copy still pending (waits for them). Called
    #     before anything that needs the cache up to date: the synchronous path, a new request,
    #     the end of generation (so metrics are complete).
    # Usage:
    #     runtime.drain_async()
    def drain_async(self) -> None:
        while self._pending:
            self._process_routing(self._pending.popleft())
        if self._host_hits:
            self.cache.metrics.device_hits += self._host_hits
            self._host_hits = 0
        if self._stats_dirty:
            self._stats_dirty = False
            lookups, dev, staged, issued, demand, ghits = self.gstats.tolist()  # waits for the GPU
            if lookups:
                self.gstats.zero_()
                m = self.cache.metrics
                m.device_hits += dev
                m.host_hits += lookups - dev
                m.prefetch_issued += issued
                m.prefetch_used += staged
                m.prefetch_wasted += issued - staged
                m.pred_demand += demand
                m.pred_hits += ghits

    # Function: end_token
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Called after each decoded token (outside graph capture). In sync-free mode, every
    #     rebalance_period tokens: hands the counters snapshot taken one period ago to
    #     cache.rebalance (hot RAM experts in, cold VRAM experts out), takes a new snapshot
    #     (async copy to pinned RAM) and decays the counters. MOE_NO_REBALANCE=1 turns it off.
    # Usage:
    #     runtime.end_token()
    def end_token(self) -> None:
        if self.counts is None or not self.rebalance or self.cache.table is None:
            return
        self._tok += 1
        if self._tok % self.rebalance_period:
            return
        cache = self.cache
        if cache.all_on_device():
            return
        if self._counts_ev is not None:
            self._counts_ev.synchronize()  # one period old: long done
            cache.rebalance(self._counts_host, self.rebalance_swaps, self.rebalance_hyst,
                            self.rebalance_margin)
        if self._counts_host is None:
            self._counts_host = torch.empty(self.counts.shape, dtype=torch.float32, pin_memory=True)
            self._counts_ev = torch.cuda.Event()
        self._counts_host.copy_(self.counts, non_blocking=True)
        self._counts_ev.record()
        self.counts.mul_(self.rebalance_decay)

    # Function: _run_packed
    # Params:
    #     keys (list[(layer, expert)]): this layer's routed experts (one token).
    #     h (Tensor [1, H]): the token's hidden state.
    #     topi_cpu (Tensor [1, k]): its top-k experts.  topw (Tensor [1, k]): their weights.
    #     predict (callable): asks the predictor and prefetches; called after the ready batch.
    # Returns:
    #     Tensor [1, H]: Σ_e w_e · expert_e(h), equal to the unpacked path up to rounding.
    # Description:
    #     NF4 decode without unpacking: the experts already on the device go in one batch
    #     (nf4_kernel.LayerDecoder: 2 launches), so their compute overlaps the loading of the
    #     rest, which go in a second batch. Batches never hold more experts than there are
    #     device slots (tiny budgets would otherwise pin every slot). Within a batch the
    #     experts are summed in expert order, as the unpacked path does.
    # Usage:
    #     return self._run_packed(keys, h, topi_cpu, topw, predict)
    def _run_packed(self, keys, h, topi_cpu, topw, predict):
        cache = self.cache
        if self._decoder is None or self._decoder.buf is not cache.dev_buf:
            self._decoder = nf4_kernel.LayerDecoder(cache.layout, cache.dev_buf, cache.dequant.levels)
        row = topi_cpu[0].tolist()
        topw = topw.reshape(-1).contiguous()
        n = max(1, min(len(cache.dev_buf), nf4_kernel.MAX_EXPERTS))
        ready = sorted(k for k in keys if cache.on_device(k))
        rest = sorted(k for k in keys if not cache.on_device(k))
        out = None
        for group in (ready, rest):
            if group is rest:
                predict()  # overlaps the ready batch's compute; before any wait for a disk read
            for i in range(0, len(group), n):
                batch = group[i : i + n]
                with label(self, "moe.cache_get"):
                    slots = [cache.get_slot(k) for k in batch]
                with label(self, "moe.expert_matmul"):
                    out = self._decoder.run(h, slots, [row.index(k[1]) for k in batch], topw, out)
                for k in batch:
                    cache.release(k)
        cache.unprotect()
        return out



class _Router(nn.Module):
    """Holds just the router weight [E, H] so checkpoint names match (…gate.weight / …router.weight)."""

    # Function: __init__
    # Params:
    #     num_experts (int): E.
    #     hidden (int): H.
    # Returns:
    #     None
    # Description:
    #     Creates an uninitialized [E, H] parameter; real values come from resident.safetensors.
    # Usage:
    #     setattr(block, adapter.router_attr, _Router(E, H))
    def __init__(self, num_experts: int, hidden: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_experts, hidden))


class _MLP(nn.Module):
    """A dense SwiGLU MLP (used for Qwen2-MoE's always-on shared expert)."""

    # Function: __init__
    # Params:
    #     hidden (int): H.
    #     intermediate (int): the MLP width.
    #     act (callable): activation (e.g. SiLU).
    # Returns:
    #     None
    # Description:
    #     Three bias-free linear layers named like the checkpoint (gate_proj, up_proj, down_proj).
    # Usage:
    #     self.shared_expert = _MLP(H, config.shared_expert_intermediate_size, act)
    def __init__(self, hidden: int, intermediate: int, act):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)
        self.act = act

    # Function: forward
    # Params:
    #     x (Tensor [..., H]): input.
    # Returns:
    #     Tensor [..., H]: W_down @ ( act(W_gate @ x) * (W_up @ x) )
    # Description:
    #     SwiGLU MLP.
    # Usage:
    #     self.shared_expert(h)
    def forward(self, x):
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))  # W_d(act(W_g x) * W_u x)


class OffloadedExperts(nn.Module):
    """Replaces only the experts of a Hugging Face MoE block, which keeps its own routing and shared
    experts. For models whose block OffloadedMoEBlock doesn't reproduce exactly (see adapters.py)."""

    def __init__(self, layer: int, act, runtime: Runtime):
        super().__init__()
        self.layer, self.act, self.runtime = layer, act, runtime

    def forward(self, hidden_states, top_k_index, top_k_weights):
        with label(self.runtime, "moe.block"):
            return self.runtime.run_experts(self.layer, hidden_states, top_k_index, top_k_weights, self.act)


class OffloadedMoEBlock(nn.Module):
    """Replaces the model's MoE block: routes on the device, runs experts through the cache."""

    # Function: __init__
    # Params:
    #     layer (int): this block's decoder layer index.
    #     config: the HF model config.
    #     adapter (Adapter): architecture rules (router name, routing order, shared expert).
    #     runtime (Runtime): shared cache/predictor state.
    # Returns:
    #     None
    # Description:
    #     Creates only the resident parts (router, and the shared expert if the model has
    #     one); experts come from the cache at run time.
    # Usage:
    #     setattr(layers[i], adapter.moe_attr, OffloadedMoEBlock(i, config, adapter, runtime))
    def __init__(self, layer: int, config, adapter, runtime: Runtime):
        super().__init__()
        self.layer = layer
        self.runtime = runtime
        self.router_attr = adapter.router_attr
        self.routing = adapter.routing
        self.norm_topk_prob = adapter.norm_topk_prob
        self.top_k = adapter.top_k
        self.fp32_weights = adapter.fp32_weights
        self.act = ACT2FN[config.hidden_act]
        hidden = config.hidden_size
        setattr(self, adapter.router_attr, _Router(adapter.num_experts, hidden))
        self.has_shared = adapter.has_shared_expert
        if self.has_shared:
            self.shared_expert = _MLP(hidden, config.shared_expert_intermediate_size, self.act)
            self.shared_expert_gate = nn.Linear(hidden, 1, bias=False)

    # Function: route
    # Params:
    #     h (Tensor [T, H]): normalized hidden states.
    # Returns:
    #     (topi [T, k], topw [T, k]): chosen expert ids and their weights.
    # Description:
    #     logits z = W_r @ h   ([E] per token)
    #     "softmax_topk" (OLMoE, Qwen2-MoE, Mixtral):
    #         p = softmax(z) over all E;  keep the k largest p_i
    #         if norm_topk_prob:  w_i = p_i / sum_{j in topk} p_j   else  w_i = p_i
    #     "topk_softmax" (Granite):
    #         keep the k largest z_i;  w = softmax over just those k logits
    #     Softmax runs in float32, matching Hugging Face.
    # Usage:
    #     topi, topw = self.route(h)
    def route(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weight = getattr(self, self.router_attr).weight
        logits = F.linear(h, weight)  # z = h @ W_r^T
        if self.routing == "topk_softmax":
            # w = softmax(top-k logits)
            top_logits, topi = logits.float().topk(self.top_k, dim=-1)
            w = torch.softmax(top_logits, dim=-1)
            return topi, w if self.fp32_weights else w.type_as(h)
        if not self.fp32_weights and fused_ops.route_supported(logits, self.top_k, self.norm_topk_prob):
            return fused_ops.route_softmax_topk(logits, self.top_k, self.norm_topk_prob)  # one launch, bitwise equal
        # p = softmax(z) over all experts, then keep the top k
        probs = torch.softmax(logits.float(), dim=-1)
        topw, topi = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            topw = topw / topw.sum(dim=-1, keepdim=True)  # w_i = p_i / sum_{j in topk} p_j
        return topi, topw if self.fp32_weights else topw.to(logits.dtype)

    # Function: shared_out
    # Params:
    #     h (Tensor [T, H]): normalized hidden states.
    # Returns:
    #     Tensor [T, H]: sigmoid(w_sg . h) * shared_expert(h), the gated shared expert.
    # Description:
    #     Only for models with a shared expert (has_shared). Split out so the CUDA-graph decode
    #     step (decode_step.py) can run it inside a graph, before the routed experts.
    # Usage:
    #     out = out + block.shared_out(h)
    def shared_out(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.shared_expert_gate(h)) * self.shared_expert(h)

    # Function: forward
    # Params:
    #     hidden_states (Tensor [..., H]): input to the MoE block (already normalized).
    # Returns:
    #     Tensor [..., H]: y = sum_{i in topk} w_i * f_i(h)
    #         (+ sigmoid(w_sg . h) * shared_expert(h) for models with a shared expert)
    # Description:
    #     Routes, runs the chosen experts through the runtime, and adds the gated shared
    #     expert if there is one.
    # Usage:
    #     called by the HF decoder layer in place of its original MoE block
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shape = hidden_states.shape
        h = hidden_states.reshape(-1, shape[-1])
        with label(self.runtime, "moe.block"):
            with label(self.runtime, "moe.route"):
                topi, topw = self.route(h)
            out = self.runtime.run_experts(self.layer, h, topi, topw, self.act)
            if self.has_shared:
                with label(self.runtime, "moe.shared_expert"):
                    out = out + self.shared_out(h)
        return out.reshape(shape)
