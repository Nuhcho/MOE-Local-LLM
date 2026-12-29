from __future__ import annotations

import ctypes
import gc
import os
import sys
from contextlib import contextmanager

import torch
from transformers.masking_utils import create_causal_mask

from . import decode_attn, fused_ops
from .kv import StreamingKVCache
from .moe_block import OffloadedExperts, label

SUPPORTED = {"olmoe", "qwen2_moe", "mixtral", "granitemoe"}

# Why this model can't use DecodeStep, or None if it can
def supported(model, config) -> str | None:
    if config.model_type not in SUPPORTED:
        return f"model type {config.model_type}"
    if any(isinstance(module, OffloadedExperts) for module in model.modules()):
        return "the model's own MoE block"
    if getattr(config, "sliding_window", None) is not None and getattr(config, "use_sliding_window", True):
        return "sliding-window attention"
    if any(kind != "full_attention" for kind in (getattr(config, "layer_types", None) or [])):
        return "sliding-window layers"
    return None


# Graphs need CUDA. MOE_NO_GRAPHS=1 turns them off.
def graphs_enabled(device: torch.device) -> bool:
    return device.type == "cuda" and os.environ.get("MOE_NO_GRAPHS", "") in ("", "0")


# A layer's MLP or MoE block
def _mlp(layer):
    return layer.mlp if hasattr(layer, "mlp") else layer.block_sparse_moe


# Record a graph with automatic garbage collection paused.
# Freeing another model's old graphs during a recording makes CUDA abort it.
@contextmanager
def _recording(graph, pool, side_stream=None):
    was_enabled = gc.isenabled()
    gc.disable()
    stream = torch.cuda.current_stream()
    started = False
    try:
        with torch.cuda.graph(graph, pool=pool, capture_error_mode="thread_local"):
            started = True
            try:
                yield
            except BaseException:
                _join(side_stream)
                raise
    except BaseException:
        # Out of VRAM before recording began: PyTorch would crash the process when it frees
        # this graph, so one reference is never given back
        if not started:
            ctypes.pythonapi.Py_IncRef(ctypes.py_object(graph))
        torch.cuda.set_stream(stream)  # a failed recording can leave its own stream selected
        raise
    finally:
        if was_enabled:
            gc.enable()


# A recording can't end while another stream still takes part in it
def _join(side_stream):
    if side_stream is None:
        return
    with torch.cuda.stream(side_stream):
        joined_in = torch.cuda.is_current_stream_capturing()
    if joined_in:
        torch.cuda.current_stream().wait_stream(side_stream)


# A function whose inputs stay at fixed addresses: recorded on first use, replayed afterwards
class _Graph:
    def __init__(self, fn, owner, pool=None):
        self.fn, self.owner, self.pool = fn, owner, pool
        self.graph = self.out = None

    def __call__(self):
        owner = self.owner

        # Eager mode
        if not owner.graphs:
            return self.fn()

        if self.graph is None:
            runtime, was_profiling = owner.runtime, owner.runtime.profile
            runtime.profile = False  # no labels while recording
            try:
                # Run it once on another stream first: cuBLAS and Triton set themselves up on first use,
                # which must not happen during a recording
                warmup_stream = torch.cuda.Stream()
                warmup_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warmup_stream):
                    self.fn()
                torch.cuda.current_stream().wait_stream(warmup_stream)

                graph = torch.cuda.CUDAGraph()
                with _recording(graph, self.pool or owner.pool):
                    self.out = self.fn()
                self.graph = graph
            finally:
                runtime.profile = was_profiling

        self.graph.replay()
        return self.out


# Runs one token through the model: the parts with fixed shapes as CUDA graphs, the rest eager.
# Per layer: `pre` graph, attention, `post` graph, then the experts.
class DecodeStep:
    def __init__(self, model, runtime, config, graphs: bool):
        reason = supported(model, config)
        if reason:
            raise ValueError(f"DecodeStep doesn't support {reason}")

        # Model
        self.model, self.runtime, self.config = model, runtime, config
        inner = model.model
        self.layers = list(inner.layers[: config.num_hidden_layers])
        param = next(model.parameters())
        self.device, self.dtype = param.device, param.dtype
        self.graphs = graphs and self.device.type == "cuda"
        self.pool = torch.cuda.graph_pool_handle() if self.graphs else None
        self.granite = config.model_type == "granitemoe"  # scales embeddings, residuals and logits

        # Inputs at fixed addresses, since graphs always read the same memory
        H = config.hidden_size
        self.token_id = torch.zeros(1, 1, dtype=torch.long, device=self.device)
        self.position = torch.zeros(1, 1, dtype=torch.long, device=self.device)
        self.moe_out: dict[int, torch.Tensor] = {}  # each MoE layer's expert output
        self.blocks: dict[int, object] = {}
        from .moe_block import OffloadedMoEBlock
        for index, layer in enumerate(self.layers):
            if isinstance(_mlp(layer), OffloadedMoEBlock):
                self.blocks[index] = _mlp(layer)
                self.moe_out[index] = torch.zeros(1, H, dtype=self.dtype, device=self.device)

        # The model's own RoPE and attention functions
        modeling = sys.modules[type(self.layers[0].self_attn).__module__]
        self.rope = modeling.apply_rotary_pos_emb
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        attn_name = self.layers[0].self_attn.config._attn_implementation
        self.attention = ALL_ATTENTION_FUNCTIONS.get_interface(attn_name, modeling.eager_attention_forward)

        # Graphs, one per layer
        self.pre = [_Graph(lambda index=index: self._pre(index), self) for index in range(len(self.layers))]
        self.post = [_Graph(lambda index=index: self._post(index), self) for index in range(len(self.layers))]
        self.head = _Graph(self._head, self)

        # What they pass on
        self.cos_sin = None  # RoPE values of the current position
        self.post_out: list = [None] * len(self.layers)  # outputs of `post`
        self.attn_out: list = [None] * len(self.layers)  # attention output, read by `post`
        self.layer_in: list = [None] * len(self.layers)  # residual stream entering each layer
        self.checked = False  # attention mask checked

        # Sync-free experts: what their graphs were recorded for, and the graphs
        self.experts_decoder = self.experts_stager = self.experts_pool = self.experts_all_in_vram = None
        self.expert_graphs: list = []  # the experts
        self.guess_graphs: list = []  # the lookahead guess, before the experts
        self.stage_graphs: dict = {}  # (layer, depth) -> staging copy, replayed on the Stager's stream

        # Token graph (#32): the whole token as one graph, once every layer ran sync-free
        self.token = self.graphs and decode_attn.TOKEN_GRAPH and self.dtype == torch.bfloat16
        self.token_graph = self.token_key = self.token_logits = None
        self.token_routing: dict = {}  # MoE layer -> (expert ids, guess, residual) at fixed addresses
        self.all_syncfree = False  # every MoE layer of the last token ran sync-free
        self.token_captures = 0

    # Free the recorded graphs and their VRAM. The step can't be used afterwards.
    def close(self) -> None:
        # The GPU may still be running them
        if self.graphs:
            torch.cuda.synchronize()

        # Graphs
        self.pre = self.post = self.expert_graphs = self.guess_graphs = []
        self.stage_graphs = {}
        self.head = self.token_graph = None

        # Their outputs
        self.post_out = self.attn_out = self.layer_in = []
        self.token_routing = {}
        self.cos_sin = self.token_logits = None

    def _residual_add(self, layer, residual, hidden):
        if self.granite:
            return residual + hidden * layer.residual_multiplier
        return residual + hidden

    # The input of a layer: the embedding for layer 0, else the previous layer's residual + MLP output
    def _layer_input(self, index):
        if index == 0:
            inner = self.model.model
            x = inner.embed_tokens(self.token_id)
            if self.granite:
                x = x * inner.embedding_multiplier
            self.cos_sin = inner.rotary_emb(x, self.position)

            return x

        previous = self.layers[index - 1]
        residual, hidden = self.post_out[index - 1][0], self.post_out[index - 1][1]
        if index - 1 in self.blocks:
            out = self.moe_out[index - 1]
            if self.blocks[index - 1].has_shared:
                out = out + self.post_out[index - 1][4]  # the shared expert
            mlp_out = out.reshape(residual.shape)
        else:
            mlp_out = self.post_out[index - 1][1]
        return self._residual_add(previous, residual, mlp_out)

    # Everything before attention: norm, q/k/v and RoPE. Same ops and order as Hugging Face.
    def _pre(self, index):
        layer = self.layers[index]
        attn = layer.self_attn
        x = self._layer_input(index)
        self.layer_in[index] = x

        normed = layer.input_layernorm(x)
        shape = (*normed.shape[:-1], -1, attn.head_dim)

        # OLMoE: norms over the whole projection, before the reshape
        if hasattr(attn, "q_norm"):
            q, k = attn.q_norm(attn.q_proj(normed)), attn.k_norm(attn.k_proj(normed))
        else:
            q, k = attn.q_proj(normed), attn.k_proj(normed)
        v = attn.v_proj(normed)

        clip = getattr(attn.config, "clip_qkv", None)
        if clip is not None:
            q.clamp_(min=-clip, max=clip)
            k.clamp_(min=-clip, max=clip)
            v.clamp_(min=-clip, max=clip)

        q, k, v = (states.view(*shape).transpose(1, 2) for states in (q, k, v))

        cos, sin = self.cos_sin
        if fused_ops.rope_supported(q, k, cos, sin):  # one kernel, bitwise equal
            q, k = fused_ops.rope_qk(q, k, cos, sin)
        else:
            q, k = self.rope(q, k, cos, sin)
        return q, k, v

    # Everything after attention up to the experts: the dense MLP, or the routing and shared expert.
    # The norm's hook also stores the residual for lookahead.
    def _post(self, index):
        layer = self.layers[index]
        attn_result = self.attn_out[index]
        projected = layer.self_attn.o_proj(attn_result.reshape(*attn_result.shape[:2], -1).contiguous())
        residual = self._residual_add(layer, self.layer_in[index], projected)
        normed = layer.post_attention_layernorm(residual)

        # Dense layer
        if index not in self.blocks:
            return residual, _mlp(layer)(normed)

        block = self.blocks[index]
        hidden = normed.reshape(-1, normed.shape[-1])
        expert_ids, expert_weights = block.route(hidden)
        return residual, hidden, expert_ids, expert_weights, (block.shared_out(hidden) if block.has_shared else None)

    # The routed experts of a sync-free layer
    def _experts(self, index):
        _, hidden, expert_ids, expert_weights, _ = self.post_out[index]
        out = self.runtime.syncfree_experts(self.experts_decoder, index, hidden, expert_ids, expert_weights)
        return self.moe_out[index].copy_(out)

    # Runtime.stage_after with recorded copies: copy the guessed experts on the Stager's stream, while
    # the main stream goes on. The graphs have their own pool because they run at the same time as the
    # main stream's graphs.
    def _stage(self, index, stager, queued):
        runtime = self.runtime
        next_layers = runtime.ctx.next_layers(index, stager.depth)
        first = index == runtime.ctx.moe_layers[0]
        jobs = [(depth, target) for depth, target in enumerate(next_layers) if depth == stager.depth - 1 or first]
        if not jobs:
            return

        # The copy may start once the guess is there
        guess_done = self.guess_done[index]
        guess_done.record()
        with torch.cuda.stream(stager.stream):
            stager.stream.wait_event(guess_done)
            for depth, target in jobs:
                graph = self.stage_graphs.get((index, depth))
                if graph is None:
                    graph = self.stage_graphs[(index, depth)] = _Graph(
                        lambda target=target, depth=depth: stager.copy(target, queued[depth]), self, self.stage_pool)
                graph()
                self.stage_done[target].record(stager.stream)
                stager.ready[target] = self.stage_done[target]

    # Everything after the last layer: norm and lm_head
    def _head(self):
        x = self._layer_input(len(self.layers))
        logits = self.model.lm_head(self.model.model.norm(x))
        if self.granite:
            logits = logits / self.config.logits_scaling
        return logits[:, -1]

    # Attention runs without a mask here. Check once that Hugging Face does the same for this step.
    def _check_mask(self, kv):
        x = torch.zeros(1, 1, self.config.hidden_size, dtype=self.dtype, device=self.device)
        mask = create_causal_mask(config=self.config, inputs_embeds=x, attention_mask=None,
                                  past_key_values=kv, position_ids=self.position)
        if mask is not None:
            raise RuntimeError("DecodeStep: HF builds an attention mask for this decode step")
        self.checked = True

    # Logits for the next token. Returns a buffer that the next call overwrites.
    def __call__(self, token, kv):
        self.token_id.copy_(token.view(1, 1))
        self.position.fill_(kv.get_seq_length())
        if not self.checked:
            self._check_mask(kv)

        # The whole token as one graph
        if self.token and self._token_ok(kv):
            return self._token_step(kv)

        runtime = self.runtime
        num_syncfree = 0
        for index, layer in enumerate(self.layers):
            # Attention
            attn = layer.self_attn
            q, k, v = self.pre[index]()
            k, v = kv.update(k, v, attn.layer_idx)
            attn_result, _ = self.attention(attn, q, k, v, None, dropout=0.0, scaling=attn.scaling)
            if self.attn_out[index] is None or not self.graphs:
                self.attn_out[index] = attn_result.clone() if self.graphs else attn_result
            else:
                self.attn_out[index].copy_(attn_result)

            # Residual, norm and routing
            self.post_out[index] = self.post[index]()
            if index in self.blocks:
                residual, hidden, expert_ids, expert_weights, _ = self.post_out[index]
                runtime.residuals[index] = residual.reshape(-1, residual.shape[-1])
                decoder = runtime._table_decoder(hidden, self.blocks[index].act)

                # Sync-free: the experts are a graph too
                if decoder and self.graphs:
                    stager, all_in_vram = runtime.get_stager(), runtime.cache.all_on_device()
                    # Something the graphs were recorded for has changed: make new ones
                    if (decoder is not self.experts_decoder or stager is not self.experts_stager
                            or all_in_vram != self.experts_all_in_vram):
                        self.experts_decoder, self.experts_stager = decoder, stager
                        self.experts_pool = torch.cuda.graph_pool_handle()
                        self.experts_all_in_vram = all_in_vram
                        num_layers = len(self.layers)
                        self.expert_graphs = [
                            _Graph(lambda index=index: self._experts(index), self, self.experts_pool)
                            for index in range(num_layers)]
                        self.guess_graphs = [
                            _Graph(lambda index=index: runtime.queue_guess(index, runtime.residuals[index]),
                                   self, self.experts_pool)
                            for index in range(num_layers)]
                        self.stage_pool, self.stage_graphs = torch.cuda.graph_pool_handle(), {}
                        self.guess_done = [torch.cuda.Event() for _ in range(num_layers)]
                        self.stage_done = [torch.cuda.Event() for _ in range(num_layers)]

                    with label(runtime, "moe.block"):
                        # Guess and staging as graphs
                        if stager and not all_in_vram and runtime.decoding and runtime.ctx.next_layers(index, 1):
                            runtime._set_stats_flag()
                            queued = self.guess_graphs[index]()
                            self._stage(index, stager, queued)
                        else:
                            queued = runtime.syncfree_queue(index, runtime.residuals[index])
                            runtime.stage_after(index, queued)
                        runtime.stage_wait(index)
                        self.expert_graphs[index]()
                        runtime.syncfree_finish(index, expert_ids, queued, runtime.residuals[index])
                    num_syncfree += 1
                    continue

                # The normal way (routing and shared expert already ran in `post`)
                with label(runtime, "moe.block"):
                    out = runtime.run_experts(index, hidden, expert_ids, expert_weights, self.blocks[index].act)
                if self.graphs:
                    self.moe_out[index].copy_(out)
                else:
                    self.moe_out[index] = out

        self.all_syncfree = num_syncfree == len(self.blocks) > 0
        return self.head()

    # ---- token graph (#32) ------------------------------------------------------------------

    # Can this token run as one graph? Changes nothing.
    def _token_ok(self, kv) -> bool:
        runtime = self.runtime
        if not (self.all_syncfree and runtime.decoding and isinstance(kv, StreamingKVCache) and kv.dev[0] is not None
                and kv.n_gpu == kv.num_layers and not runtime._pending and runtime._gpu_routing()):
            return False
        if (runtime._syncfree_decoder is not self.experts_decoder
                or self.experts_decoder.table is not runtime.cache.table):
            return False
        attn_name = self.layers[0].self_attn.config._attn_implementation
        return attn_name == decode_attn.NAME and decode_attn.AVAILABLE

    # Run one token by replaying the token graph, recording it first if something changed
    def _token_step(self, kv):
        runtime = self.runtime
        kv.begin_step(1, None)  # makes room for the token
        stager, all_in_vram = runtime.get_stager(), runtime.cache.all_on_device()

        runtime._set_stats_flag()
        # kv.version, not the buffers' addresses: a new cache can get some of a freed cache's addresses,
        # and an old graph would then write into freed memory
        key = (id(self.experts_decoder), id(stager), all_in_vram, runtime._stats_flag, kv.version,
               id(runtime.cache.table))
        if key != self.token_key:
            self._token_capture(kv, stager, all_in_vram)
            self.token_key = key

        self.token_graph.replay()
        for index, (expert_ids, queued, residual) in self.token_routing.items():
            runtime.residuals[index] = residual
            runtime.syncfree_finish(index, expert_ids, queued, residual)  # only counters, no GPU work

        for layer_state in kv.layers:
            layer_state.length += 1
        return self.token_logits

    # Record one whole token as a graph
    def _token_capture(self, kv, stager, all_in_vram):
        runtime = self.runtime
        self.token_graph = self.token_logits = None  # free the old graph first, its KV buffers may be gone
        self.token_routing = {}

        # Compile the attention kernel and make its buffers now, not during the recording
        first_attn = self.layers[0].self_attn
        K, V = kv.dev[0]
        dummy_query = torch.zeros(1, first_attn.config.num_attention_heads, 1, K.shape[-1], dtype=K.dtype,
                                  device=K.device)
        decode_attn.decode_attention(dummy_query, K, V, first_attn.scaling, n_ptr=self.position, n_add=1)

        # The per-layer graphs' state must stay as it is
        saved = (self.post_out, self.attn_out, self.layer_in, self.cos_sin)
        num_layers = len(self.layers)
        self.post_out, self.attn_out, self.layer_in = [None] * num_layers, [None] * num_layers, [None] * num_layers

        was_profiling, runtime.profile = runtime.profile, False
        graph = torch.cuda.CUDAGraph()
        try:
            with _recording(graph, torch.cuda.graph_pool_handle(), stager.stream if stager else None):
                self.token_logits = self._token_body(kv, stager, all_in_vram)
        finally:
            runtime.profile = was_profiling
            self.post_out, self.attn_out, self.layer_in, self.cos_sin = saved

        self.token_graph = graph
        self.token_captures += 1

    # One whole token. Runs while recording, so it must not replay other graphs.
    def _token_body(self, kv, stager, all_in_vram):
        runtime = self.runtime
        position = self.position.view(1)
        for index, layer in enumerate(self.layers):
            attn = layer.self_attn
            q, k, v = self._pre(index)
            K, V = kv.dev[index]
            K.index_copy_(2, position, k)  # the token's place in the fixed buffers
            V.index_copy_(2, position, v)
            self.attn_out[index] = decode_attn.decode_attention(q, K, V, attn.scaling, n_ptr=self.position, n_add=1)
            self.post_out[index] = self._post(index)

            if index not in self.blocks:
                continue
            residual, hidden, expert_ids, expert_weights, _ = self.post_out[index]
            flat_residual = residual.reshape(-1, residual.shape[-1])
            runtime.residuals[index] = flat_residual

            if stager and not all_in_vram and runtime.ctx.next_layers(index, 1):
                queued = runtime.queue_guess(index, flat_residual)
                self._stage_raw(index, stager, queued)
            else:
                queued = runtime.syncfree_queue(index, flat_residual)
                runtime.stage_after(index, queued)
            runtime.stage_wait(index)
            self._experts(index)
            self.token_routing[index] = (expert_ids, queued, flat_residual)
        return self._head()

    # _stage without its own graphs, since a graph can't be replayed while recording another
    def _stage_raw(self, index, stager, queued):
        runtime = self.runtime
        next_layers = runtime.ctx.next_layers(index, stager.depth)
        first = index == runtime.ctx.moe_layers[0]
        jobs = [(depth, target) for depth, target in enumerate(next_layers) if depth == stager.depth - 1 or first]
        if not jobs:
            return

        guess_done = torch.cuda.Event()
        guess_done.record()
        with torch.cuda.stream(stager.stream):
            stager.stream.wait_event(guess_done)
            for depth, target in jobs:
                stager.copy(target, queued[depth])
                copied_event = torch.cuda.Event()
                copied_event.record(stager.stream)
                stager.ready[target] = copied_event
