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


# Names a part of the decode loop for bench/profile_decode.py. Off by default, so it costs nothing.
def label(runtime, name: str):
    return torch.profiler.record_function(name) if runtime.profile else _NO_LABEL


# Copy two tensors to the CPU in one transfer, so there is only one wait.
# Mixed dtypes go through float32, which holds every whole number below 2^24 (expert ids) exactly.
def _to_host(first: torch.Tensor, second: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = first.dtype if first.dtype == second.dtype else torch.float32
    both = torch.cat([first.reshape(-1).to(dtype), second.reshape(-1).to(dtype)]).cpu()
    split = first.numel()
    return both[:split].view(first.shape).to(first.dtype), both[split:].view(second.shape).to(second.dtype)


# State shared by all offloaded MoE blocks of one model
class Runtime:
    def __init__(self, cache: ExpertCache, predictor: Predictor, ctx: ModelContext):
        self.cache = cache
        self.predictor = predictor
        self.ctx = ctx

        # Request state
        self.decoding = False
        self.residuals: dict[int, torch.Tensor] = {}  # layer -> residual entering its MoE block
        self.predicted: dict[int, set[int]] = {}  # layer -> experts predicted before it ran

        self.profile = False  # True: name the parts of the decode loop for the profiler (see label)

        # NF4 decode straight from the packed weights (nf4_kernel.LayerDecoder), equal up to rounding.
        # MOE_NF4_EXACT=1 or nf4_fused = False unpacks each expert first instead (bitwise exact).
        self.nf4_fused = os.environ.get("MOE_NF4_EXACT", "") in ("", "0")
        self._decoder = None  # nf4_kernel.LayerDecoder, built on first use

        # The same for prompts (nf4_kernel.BatchDecoder). MOE_NO_FUSED_PREFILL=1 turns it off.
        self.nf4_batch = os.environ.get("MOE_NO_FUSED_PREFILL", "") in ("", "0")

        # Sync-free decode: when RAM holds every expert, the GPU finds each one through cache.table and
        # no layer waits for the CPU. The routing is copied back later for the bookkeeping.
        # MOE_NO_SYNCFREE=1 turns it off.
        self.syncfree = os.environ.get("MOE_NO_SYNCFREE", "") in ("", "0")
        self._syncfree_decoder = None  # nf4_kernel.TableDecoder; False = not possible with this cache
        self._pending: deque = deque()  # routing copies on their way to the CPU
        self._pinned: dict = {}  # free pinned buffers for them, by (numel, dtype)

        # In sync-free mode the GPU copies the lookahead guesses into VRAM itself (nf4_kernel.Stager).
        # MOE_NO_GPU_STAGE=1 turns it off: the CPU then prefetches them, about a layer late.
        self.gpu_stage = os.environ.get("MOE_NO_GPU_STAGE", "") in ("", "0")
        self._stager = None  # Stager; False = not possible with this predictor / cache
        self._no_stager_for = None  # the (table, predictor) that `_stager = False` was decided for

        # Every few tokens, move the most used experts into VRAM (end_token)
        self.rebalance = os.environ.get("MOE_NO_REBALANCE", "") in ("", "0")

        # Guesses two or more MoE layers ahead only go from disk to RAM (#7)
        self.host_stage = os.environ.get("MOE_NO_HOST_STAGE", "") in ("", "0")

        # How often (in tokens), and how fast old counts fade: they halve in about 12 tokens
        self.rebalance_period, self.rebalance_decay = 4, 0.8
        self.rebalance_swaps, self.rebalance_hysteresis, self.rebalance_margin = 16, 2.0, 2.0

        # Counters on the GPU (_route_buffers)
        self.counts = self.gpu_stats = self.stats_on = self.guess_buf = None
        self._stats_flag = 0  # stats_on as the CPU knows it
        self._stats_dirty = False  # the GPU counted something since the last drain
        self._host_hits = 0  # hits counted on the CPU while every expert is in VRAM
        self._token_count = 0
        self._counts_host = self._counts_copied = None

    # Start a new request, in prefill mode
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
        self._decoder = self._syncfree_decoder = self._stager = None

    # New conversation: the predictor forgets what it kept across requests
    def reset_session(self) -> None:
        self.predictor.reset_session()

    # Switch to decoding and prefetch the experts the predictor expects first
    def end_prefill(self) -> None:
        self.decoding = True
        predicted = self.predictor.on_prefill_end()
        for layer, expert in predicted:
            self.predicted.setdefault(layer, set()).add(expert)
        self.cache.prefetch(predicted)

    # Prefetch guesses: the next MoE layer's into VRAM, later layers' only from disk to RAM, so a
    # less certain guess never takes a VRAM slot. Without a RAM tier everything goes to VRAM.
    def _prefetch_guesses(self, layer: int, predicted) -> None:
        next_layers = self.ctx.next_layers(layer, 1)
        if not (self.host_stage and self.cache.host_slots and next_layers):
            self.cache.prefetch(predicted)
            return
        near = [key for key in predicted if key[0] == next_layers[0]]
        self.cache.prefetch(near)
        if len(near) < len(predicted):
            self.cache.prefetch([key for key in predicted if key[0] != next_layers[0]], host_only=True)

    # Run the routed experts of one layer and return their weighted sum.
    # Results are added in ascending expert order, which keeps them bitwise identical to Hugging Face.
    def run_experts(self, layer: int, hidden: torch.Tensor, expert_ids: torch.Tensor, expert_weights: torch.Tensor,
                    act) -> torch.Tensor:
        cache = self.cache
        residual = self.residuals.get(layer)
        decoder = self._table_decoder(hidden, act)
        if decoder:
            return self._run_syncfree(decoder, layer, hidden, expert_ids, expert_weights, residual)
        self.drain_async()  # the sync-free bookkeeping must be complete first

        # The predictor queues its GPU work first, so its answer comes back in the same copy as the
        # routing: one wait per layer, not two
        with label(self, "moe.predictor_queue"):
            queued = self.predictor.queue(layer, residual, self.decoding)

        # The only wait for the GPU in this layer: all indexing below uses the CPU copy
        with label(self, "moe.route_sync"):
            if queued is None:
                ids_cpu = expert_ids.cpu()
            else:
                ids_cpu, queued = _to_host(expert_ids, queued)

        experts = torch.unique(ids_cpu).tolist()
        if experts[-1] >= cache.layout.num_experts:  # would read another layer's expert
            raise IndexError(f"layer {layer} routed to expert {experts[-1]} of {cache.layout.num_experts}")

        keys = [(layer, expert) for expert in experts]
        cache.begin_layer(layer, keys)
        streaming = (not self.decoding and hidden.shape[0] > 1 and self.nf4_batch and self.nf4_fused
                     and self.streams_prompts() and nf4_kernel.BatchDecoder.supports(cache.layout, act, hidden))
        if not streaming:
            with label(self, "moe.prefetch_urgent"):
                cache.prefetch(keys, urgent=True)

        # Score the predictions made for this layer
        if self.decoding:
            metrics = cache.metrics
            metrics.pred_demand += len(experts)
            metrics.pred_hits += len(self.predicted.pop(layer, set()).intersection(experts))

        # Ask the predictor and prefetch its guesses. Runs after the experts that need no disk read
        # are launched: the wait above left the GPU idle, so Python work before that only adds delay.
        # Still before any wait for the disk, so the next layer's reads start early.
        def predict():
            with label(self, "moe.predictor"):
                if queued is None:
                    predicted = self.predictor.on_layer(layer, ids_cpu, residual, self.decoding)
                else:  # pure Python: the guess is already on the host
                    predicted = self.predictor.on_layer(layer, ids_cpu, residual, self.decoding,
                                                        queued=queued)
                for target_layer, expert in predicted:
                    self.predicted.setdefault(target_layer, set()).add(expert)
                self._prefetch_guesses(layer, predicted)

        single = hidden.shape[0] == 1  # one token: slices instead of index tensors

        # NF4 decode straight from the packed weights
        if (single and self.nf4_fused and cache.dequant is not None
                and nf4_kernel.LayerDecoder.supports(cache.layout, cache.dev_buf, act, hidden)):
            return self._run_packed(keys, hidden, ids_cpu, expert_weights.to(hidden.dtype), predict)

        # NF4 prompt: all of the layer's experts with a few kernels
        if not single and self.nf4_batch and self.nf4_fused and cache.dequant is not None:
            if nf4_kernel.BatchDecoder.supports(cache.layout, act, hidden):
                return self._run_batch(keys, hidden, ids_cpu, expert_weights.to(hidden.dtype), predict)

        # The tokens of each expert, and its place in their top-k. Sorted once for the whole layer.
        if not single:
            top_k = ids_cpu.shape[1]
            flat = ids_cpu.reshape(-1)
            order = flat.argsort(stable=True)
            counts = flat.bincount()
            ends = counts.cumsum(0).tolist()
            counts = counts.tolist()
            order = order.to(hidden.device)
            sorted_tokens = order // top_k
            sorted_hidden = hidden[sorted_tokens]
            sorted_weights = expert_weights.reshape(-1)[order, None]

        # Experts already in VRAM first, so the rest have time to arrive
        outputs = {}
        ordered = sorted(keys, key=lambda expert_key: not cache.on_device(expert_key))
        num_ready = sum(1 for expert_key in ordered if cache.on_device(expert_key))
        for i, key in enumerate(ordered):
            if i == num_ready:
                predict()  # before the first expert that still waits for a disk read
            with label(self, "moe.cache_get"):
                gate_up, down = cache.get(key)
            if single:
                rank = ids_cpu[0].tolist().index(key[1])
                tokens, x, weight = None, hidden[:1], expert_weights[:1, rank : rank + 1]
            else:
                part = slice(ends[key[1]] - counts[key[1]], ends[key[1]])
                tokens, x, weight = sorted_tokens[part], sorted_hidden[part], sorted_weights[part]
            with label(self, "moe.expert_matmul"):
                # Gate and up in one matmul, then split
                gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
                # weight * down(act(gate) * up)
                output = F.linear(act(gate) * up, down) * weight
            outputs[key[1]] = (tokens, output)
            cache.release(key)
        if num_ready == len(ordered):
            predict()
        cache.unprotect()

        # Add up in expert order, so results match the reference exactly
        out = torch.zeros_like(hidden)
        for expert in sorted(outputs):
            tokens, output = outputs[expert]
            if single:
                out += output.to(out.dtype)  # the same single add as index_add_
            else:
                out.index_add_(0, tokens, output.to(out.dtype))
        return out

    # The sync-free decoder, or None when this step can't use it. The first call loads every expert
    # into RAM (cache.enable_table). Decided once per cache table.
    def _table_decoder(self, hidden, act):
        if not (self.syncfree and self.decoding and self.nf4_fused and hidden.shape[0] == 1):
            return None
        cache = self.cache
        decoder = self._syncfree_decoder
        if decoder is False or (decoder is not None and decoder.table is cache.table):
            return decoder or None
        if (cache.dequant is None or not nf4_kernel.AVAILABLE
                or not nf4_kernel.LayerDecoder.supports(cache.layout, cache.dev_buf, act, hidden)
                or not cache.enable_table()):
            self._syncfree_decoder = False
            return None
        self._syncfree_decoder = nf4_kernel.TableDecoder(cache.layout, cache.table, cache.dequant.levels)
        self._route_buffers()
        return self._syncfree_decoder

    # GPU counters for sync-free decode. Must be made outside graph capture.
    def _route_buffers(self):
        table = self.cache.table
        self.counts = torch.zeros(table.shape, dtype=torch.float32, device=table.device)  # uses per expert
        self.gpu_stats = torch.zeros(6, dtype=torch.int64, device=table.device)  # metrics, see _route_stats
        self.stats_on = torch.zeros(1, dtype=torch.int32, device=table.device)
        self._stats_flag = 0

        # The latest guess for each layer (-1 = none)
        guess_size = self.ctx.top_k + getattr(self.predictor, "extra", 0)
        self.guess_buf = torch.full((table.shape[0], max(guess_size, 1)), -1, dtype=torch.int64, device=table.device)

        self._counts_host = self._counts_copied = None
        self._token_count = 0

    # Tell route_stats what to count: 0 = nothing (the CPU does), 1 = only hits (every expert is in
    # VRAM), 2 = hits and guesses. Written to the GPU only when it changes.
    def _set_stats_flag(self):
        if self.counts is None:
            return
        flag = 0 if not self._gpu_routing() else 1 if self.cache.all_on_device() else 2
        if flag != self._stats_flag:
            self.stats_on.fill_(flag)
            self._stats_flag = flag

    # Can the GPU count the metrics, so the routing needn't be copied back?
    def _gpu_routing(self) -> bool:
        from .predictors.base import NonePredictor
        return self.cache.all_on_device() or isinstance(self.predictor, NonePredictor) or bool(self._stager)

    MAX_PENDING = 64  # routing copies waiting before the CPU blocks on the oldest

    # Run a layer's experts without waiting for the GPU. The bookkeeping follows about a layer later.
    def _run_syncfree(self, decoder, layer, hidden, expert_ids, expert_weights, residual):
        with label(self, "moe.predictor_queue"):
            queued = self.syncfree_queue(layer, residual)
            self.stage_after(layer, queued)
        with label(self, "moe.expert_matmul"):
            self.stage_wait(layer)
            out = self.syncfree_experts(decoder, layer, hidden, expert_ids, expert_weights)
        self.syncfree_finish(layer, expert_ids, queued, residual)
        return out

    # Queue the predictor's guess, unless every expert is in VRAM anyway
    def syncfree_queue(self, layer, residual):
        self._set_stats_flag()
        if self.cache.all_on_device():
            return None
        return self.queue_guess(layer, residual)

    # Queue the predictor's GPU work and keep its guesses for route_stats
    def queue_guess(self, layer, residual):
        queued = self.predictor.queue(layer, residual, self.decoding)
        if queued is not None and self.guess_buf is not None and queued.dtype == torch.int64:
            next_layers = self.ctx.next_layers(layer, queued.shape[0])  # queued: (depth, guesses) expert ids
            count = min(queued.shape[1], self.guess_buf.shape[1])
            for depth, target_layer in enumerate(next_layers):
                self.guess_buf[target_layer, :count].copy_(queued[depth, :count])
        return queued

    # The GPU work of the experts. Never reads anything back, so DecodeStep can record it as a graph.
    def syncfree_experts(self, decoder, layer, hidden, expert_ids, expert_weights):
        stager = self._stager
        stage = stager.set_for(layer) if stager else None
        ids = expert_ids.reshape(-1)
        out = decoder.run(hidden, layer, ids, expert_weights.reshape(-1).to(hidden.dtype), stage)

        # Count uses and hits (with every expert in VRAM the CPU counts them)
        if self.counts is not None and not self.cache.all_on_device():
            cache = self.cache
            vram_start = cache.dev_buf.data_ptr()
            guess = self.guess_buf[layer] if getattr(self.predictor, "folded", None) else None
            nf4_kernel.route_stats(cache.table, ids, layer * decoder.E, vram_start,
                                   vram_start + cache.dev_buf.numel() * cache.dev_buf.element_size(),
                                   self.counts, self.gpu_stats, self.stats_on, stage, guess)
        return out

    # The stager for the current table and predictor, or None. Call it outside graph capture.
    def get_stager(self):
        stager, cache, predictor = self._stager, self.cache, self.predictor
        if not self.gpu_stage or cache.table is None:
            self._stager = None  # off: stop reading its slots
            return None

        # Already decided
        if stager and stager.table is cache.table and stager.predictor is predictor:
            return stager
        if stager is False and self._no_stager_for == (cache.table, predictor):
            return None

        from .predictors.lookahead_gate import LookaheadGatePredictor
        if not (isinstance(predictor, LookaheadGatePredictor) and predictor.folded):
            self._stager, self._no_stager_for = False, (cache.table, predictor)
            return None
        slots = self.ctx.top_k + predictor.extra
        if predictor.stage:  # only the best few guesses
            slots = min(slots, predictor.stage)
        stager = nf4_kernel.Stager(cache, slots, predictor.depth, self.ctx.moe_layers)
        stager.table, stager.predictor = cache.table, predictor
        self._stager = stager
        return stager

    # Copy the guess for the layer `depth` ahead into its staging slots. The first MoE layer also
    # copies the nearer ones, which no earlier layer of this token did.
    def stage_after(self, layer, queued) -> None:
        if queued is None or not self.decoding:
            return
        stager = self.get_stager()
        if stager is None:
            return
        next_layers = self.ctx.next_layers(layer, stager.depth)
        first = layer == self.ctx.moe_layers[0]
        for depth, target_layer in enumerate(next_layers):
            if depth == stager.depth - 1 or first:
                stager.stage(target_layer, queued[depth])

    # The current stream waits for this layer's staging copy, if there is one
    def stage_wait(self, layer) -> None:
        if self._stager:
            self._stager.wait(layer)

    # Copy routing and guess to the CPU without waiting, and do the bookkeeping of earlier copies
    # that have arrived
    def syncfree_finish(self, layer, expert_ids, queued, residual):
        # The GPU counts everything itself: no need to copy this layer's routing back
        if self._stats_flag:
            if self._stats_flag == 1:  # every expert in VRAM: all hits
                self._host_hits += expert_ids.numel()
            else:
                self._stats_dirty = True

            # Copies from before the GPU took over
            while self._pending and self._pending[0][1].query():
                self._process_routing(self._pending.popleft())
            return
        with label(self, "moe.readback"):
            parts = [expert_ids.reshape(-1)]
            queued_info = None
            if queued is not None:
                parts.append(queued.reshape(-1))
                queued_info = (queued.shape, queued.dtype)
            stager = self._stager
            if stager:  # which experts were staged for this layer (-1 = none)
                parts.append(stager.set_for(layer)[0])
            n_staged = stager.k if stager else 0

            if len(parts) == 1:
                flat = parts[0]
            else:
                # float32 holds the ids exactly (below 2^24)
                dtype = expert_ids.dtype if all(part.dtype == expert_ids.dtype for part in parts) else torch.float32
                flat = torch.cat([part.to(dtype) for part in parts])

            free_buffers = self._pinned.setdefault((flat.numel(), flat.dtype), [])
            host_copy = (free_buffers.pop() if free_buffers
                         else torch.empty(flat.shape, dtype=flat.dtype, pin_memory=True))
            host_copy.copy_(flat, non_blocking=True)
            copied_event = torch.cuda.Event()
            copied_event.record()
            self._pending.append((layer, copied_event, host_copy, expert_ids.shape, expert_ids.dtype, queued_info,
                                  residual, n_staged))
        with label(self, "moe.bookkeeping"):
            while self._pending and (len(self._pending) > self.MAX_PENDING or self._pending[0][1].query()):
                self._process_routing(self._pending.popleft())

    # The bookkeeping of run_experts, for a layer the GPU has already run
    def _process_routing(self, entry):
        layer, copied_event, host_copy, ids_shape, ids_dtype, queued_info, residual, n_staged = entry
        copied_event.synchronize()

        # Unpack: expert ids, the predictor's guess, the staged experts
        num_ids = ids_shape.numel()
        ids_cpu = host_copy[:num_ids].view(ids_shape).to(ids_dtype, copy=True)
        num_queued = queued_info[0].numel() if queued_info else 0
        queued = (host_copy[num_ids:num_ids + num_queued].view(queued_info[0]).to(queued_info[1], copy=True)
                  if queued_info else None)
        E = self.cache.layout.num_experts
        staged = {(layer, int(key) - layer * E)
                  for key in host_copy[num_ids + num_queued:num_ids + num_queued + n_staged].tolist()
                  if layer * E <= key < (layer + 1) * E}
        self._pinned[(host_copy.numel(), host_copy.dtype)].append(host_copy)  # its values are copied out
        cache = self.cache

        # Hits and eviction order
        experts = torch.unique(ids_cpu).tolist()
        keys = [(layer, expert) for expert in experts]
        cache.begin_layer(layer, keys)
        cache.use_async(keys, staged)
        if cache.all_on_device():  # nothing to prefetch
            self.predicted.pop(layer, None)
            cache.unprotect()
            return

        # Metrics
        if self.decoding:
            metrics = cache.metrics
            if staged:
                used = len(staged.intersection(keys))
                metrics.prefetch_issued += len(staged)
                metrics.prefetch_used += used
                metrics.prefetch_wasted += len(staged) - used
            metrics.pred_demand += len(experts)
            metrics.pred_hits += len(self.predicted.pop(layer, set()).intersection(experts))

        # Ask the predictor about later layers
        with label(self, "moe.predictor"):
            if queued is None:
                predicted = self.predictor.on_layer(layer, ids_cpu, residual, self.decoding)
            else:
                predicted = self.predictor.on_layer(layer, ids_cpu, residual, self.decoding, queued=queued)
            for target_layer, expert in predicted:
                self.predicted.setdefault(target_layer, set()).add(expert)
            if not self._stager:  # the stager already copies the guesses
                self._prefetch_guesses(layer, predicted)
        cache.unprotect()

    # Finish all pending bookkeeping (waits for the GPU). Call it before reading the cache or metrics.
    def drain_async(self) -> None:
        while self._pending:
            self._process_routing(self._pending.popleft())

        if self._host_hits:
            self.cache.metrics.device_hits += self._host_hits
            self._host_hits = 0

        # Metrics counted on the GPU
        if self._stats_dirty:
            self._stats_dirty = False
            lookups, in_vram, staged, issued, demand, guess_hits = self.gpu_stats.tolist()  # waits for the GPU
            if lookups:
                self.gpu_stats.zero_()
                metrics = self.cache.metrics
                metrics.device_hits += in_vram
                metrics.host_hits += lookups - in_vram
                metrics.prefetch_issued += issued
                metrics.prefetch_used += staged
                metrics.prefetch_wasted += issued - staged
                metrics.pred_demand += demand
                metrics.pred_hits += guess_hits

    # After each decoded token (outside graph capture): every few tokens, swap much used experts from
    # RAM into VRAM, using the counters copied one period ago
    def end_token(self) -> None:
        if self.counts is None or not self.rebalance or self.cache.table is None:
            return
        self._token_count += 1
        if self._token_count % self.rebalance_period:
            return
        cache = self.cache
        if cache.all_on_device():
            return

        if self._counts_copied is not None:
            self._counts_copied.synchronize()  # one period old, so long done
            cache.rebalance(self._counts_host, self.rebalance_swaps, self.rebalance_hysteresis,
                            self.rebalance_margin)

        # Copy the counters for the next period
        if self._counts_host is None:
            self._counts_host = torch.empty(self.counts.shape, dtype=torch.float32, pin_memory=True)
            self._counts_copied = torch.cuda.Event()
        self._counts_host.copy_(self.counts, non_blocking=True)
        self._counts_copied.record()
        self.counts.mul_(self.rebalance_decay)

    # Many tokens through a layer's NF4 experts
    def _run_batch(self, keys, hidden, ids_cpu, expert_weights, predict):
        cache = self.cache
        decoder = nf4_kernel.BatchDecoder(cache.layout, cache.dequant.levels)
        decoder.begin(hidden, ids_cpu, expert_weights)

        # RAM holds every expert: the ones in VRAM stay there, so a prompt doesn't push out the hot ones
        if self.streams_prompts():
            for batch in cache.stream_layer(keys[0][0], [expert for _, expert in keys]):
                decoder.run(batch)
            predict()
            cache.unprotect()
            return decoder.finish()

        # Otherwise through the VRAM tier, experts already there first
        batch_size = max(1, min(len(cache.dev_buf), nf4_kernel.MAX_EXPERTS))
        ready = [key for key in keys if cache.on_device(key)]
        rest = [key for key in keys if not cache.on_device(key)]
        for group in (ready, rest):
            if group is rest:
                predict()
            for start in range(0, len(group), batch_size):
                batch = group[start : start + batch_size]
                with label(self, "moe.cache_get"):
                    slots = [cache.get_slot(key) for key in batch]
                with label(self, "moe.expert_matmul"):
                    decoder.run([(key[1], cache.dev_buf[slot].data_ptr()) for key, slot in zip(batch, slots)])
                for key in batch:
                    cache.release(key)
        cache.unprotect()
        return decoder.finish()

    # Can prompts read experts straight from RAM, leaving the VRAM tier as it is?
    def streams_prompts(self) -> bool:
        return self.syncfree and self.cache.table is not None

    # NF4 decode straight from the packed weights: experts in VRAM as one batch, the rest as a second
    # one once they are loaded
    def _run_packed(self, keys, hidden, ids_cpu, expert_weights, predict):
        cache = self.cache
        if self._decoder is None or self._decoder.buf is not cache.dev_buf:
            self._decoder = nf4_kernel.LayerDecoder(cache.layout, cache.dev_buf, cache.dequant.levels)
        row = ids_cpu[0].tolist()
        expert_weights = expert_weights.reshape(-1).contiguous()
        # Never more experts at once than there are VRAM slots
        batch_size = max(1, min(len(cache.dev_buf), nf4_kernel.MAX_EXPERTS))
        ready = sorted(key for key in keys if cache.on_device(key))
        rest = sorted(key for key in keys if not cache.on_device(key))

        out = None
        for group in (ready, rest):
            if group is rest:
                predict()  # while the first batch computes, and before any wait for the disk
            for start in range(0, len(group), batch_size):
                batch = group[start : start + batch_size]
                with label(self, "moe.cache_get"):
                    slots = [cache.get_slot(key) for key in batch]
                with label(self, "moe.expert_matmul"):
                    out = self._decoder.run(hidden, slots, [row.index(key[1]) for key in batch], expert_weights, out)
                for key in batch:
                    cache.release(key)
        cache.unprotect()
        return out



# Only the router weight (E, H), named like in the checkpoint
class _Router(nn.Module):
    def __init__(self, num_experts: int, hidden: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_experts, hidden))


# A dense MLP, for the shared expert that always runs
class _MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int, act):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)
        self.act = act

    def forward(self, x):
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


# Replaces only the experts of a Hugging Face MoE block, which keeps its own routing and shared
# experts. For models that OffloadedMoEBlock doesn't reproduce exactly (see adapters.py).
class OffloadedExperts(nn.Module):
    def __init__(self, layer: int, act, runtime: Runtime):
        super().__init__()
        self.layer, self.act, self.runtime = layer, act, runtime

    def forward(self, hidden_states, top_k_index, top_k_weights):
        with label(self.runtime, "moe.block"):
            return self.runtime.run_experts(self.layer, hidden_states, top_k_index, top_k_weights, self.act)


# Replaces the whole MoE block: routes on the GPU and runs the experts through the cache
class OffloadedMoEBlock(nn.Module):
    def __init__(self, layer: int, config, adapter, runtime: Runtime):
        super().__init__()
        self.layer = layer
        self.runtime = runtime

        # Routing
        self.router_attr = adapter.router_attr
        self.routing = adapter.routing
        self.norm_topk_prob = adapter.norm_topk_prob
        self.top_k = adapter.top_k
        self.fp32_weights = adapter.fp32_weights
        self.act = ACT2FN[config.hidden_act]

        # Weights that stay in VRAM: the router and the shared expert
        hidden = config.hidden_size
        setattr(self, adapter.router_attr, _Router(adapter.num_experts, hidden))
        self.has_shared = adapter.has_shared_expert
        if self.has_shared:
            self.shared_expert = _MLP(hidden, config.shared_expert_intermediate_size, self.act)
            self.shared_expert_gate = nn.Linear(hidden, 1, bias=False)

    # Pick the top-k experts for each token, and their weights.
    # softmax_topk (OLMoE, Qwen, Mixtral): softmax over all experts, then keep the largest.
    # topk_softmax (Granite): keep the largest logits, then softmax over those.
    # The softmax runs in float32, like Hugging Face.
    def route(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weight = getattr(self, self.router_attr).weight
        logits = F.linear(hidden, weight)

        if self.routing == "topk_softmax":
            top_logits, expert_ids = logits.float().topk(self.top_k, dim=-1)
            weights = torch.softmax(top_logits, dim=-1)
            return expert_ids, weights if self.fp32_weights else weights.type_as(hidden)

        # One kernel, bitwise equal to the steps below
        if not self.fp32_weights and fused_ops.route_supported(logits, self.top_k, self.norm_topk_prob):
            return fused_ops.route_softmax_topk(logits, self.top_k, self.norm_topk_prob)
        probs = torch.softmax(logits.float(), dim=-1)
        expert_weights, expert_ids = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            expert_weights = expert_weights / expert_weights.sum(dim=-1, keepdim=True)
        return expert_ids, expert_weights if self.fp32_weights else expert_weights.to(logits.dtype)

    # The shared expert's output. Separate, so DecodeStep can record it in a graph before the experts.
    def shared_out(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.shared_expert_gate(hidden)) * self.shared_expert(hidden)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shape = hidden_states.shape
        hidden = hidden_states.reshape(-1, shape[-1])
        with label(self.runtime, "moe.block"):
            with label(self.runtime, "moe.route"):
                expert_ids, expert_weights = self.route(hidden)
            out = self.runtime.run_experts(self.layer, hidden, expert_ids, expert_weights, self.act)
            if self.has_shared:
                with label(self.runtime, "moe.shared_expert"):
                    out = out + self.shared_out(hidden)
        return out.reshape(shape)
