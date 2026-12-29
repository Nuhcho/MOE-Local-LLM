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

# Check whether this model is supported.
def supported(model, config) -> str | None:
    if config.model_type not in SUPPORTED:
        return f"model type {config.model_type}"
    if any(isinstance(m, OffloadedExperts) for m in model.modules()):
        return "the model's own MoE block"
    if getattr(config, "sliding_window", None) is not None and getattr(config, "use_sliding_window", True):
        return "sliding-window attention"
    if any(t != "full_attention" for t in (getattr(config, "layer_types", None) or [])):
        return "sliding-window layers"
    return None


# Function: graphs_enabled
# Params:
#     device (torch.device): the compute device.
# Returns:
#     bool: True if decode should use CUDA graphs (CUDA device and MOE_NO_GRAPHS unset).
# Usage:
#     DecodeStep(model, runtime, config, graphs=graphs_enabled(device))
def graphs_enabled(device: torch.device) -> bool:
    return device.type == "cuda" and os.environ.get("MOE_NO_GRAPHS", "") in ("", "0")


# Function: _mlp
# Params:
#     layer: an HF decoder layer.
# Returns:
#     nn.Module: its MLP / MoE block (`mlp`, or `block_sparse_moe` for Granite).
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


class _Graph:
    """A function of fixed-address inputs, recorded on first use and replayed afterwards."""

    # Function: __init__
    # Params:
    #     fn (callable): () -> outputs; reads only tensors whose address never changes.
    #     owner (DecodeStep): gives the memory pool and whether to record at all.
    # Returns:
    #     None
    def __init__(self, fn, owner, pool=None):
        self.fn, self.owner, self.pool = fn, owner, pool
        self.graph = self.out = None

    # Function: __call__
    # Params:
    #     none
    # Returns:
    #     the outputs of fn (fixed-address tensors when recorded).
    # Description:
    #     Eager mode: calls fn. Graph mode: the first call warms fn up on a side stream (lazy
    #     cuBLAS/Triton setup must not happen during recording), records it, then replays;
    #     later calls only replay. Profiler labels are switched off while recording.
    # Usage:
    #     q, k, v = self.pre[l]()
    def __call__(self):
        o = self.owner
        if not o.graphs:
            return self.fn()
        if self.graph is None:
            rt, prof = o.runtime, o.runtime.profile
            rt.profile = False
            try:
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    self.fn()
                torch.cuda.current_stream().wait_stream(side)
                g = torch.cuda.CUDAGraph()
                with _recording(g, self.pool or o.pool):
                    self.out = self.fn()
                self.graph = g
            finally:
                rt.profile = prof
        self.graph.replay()
        return self.out


class DecodeStep:
    """Runs one decode token through the model: graphs for the fixed parts, eager for the rest."""

    # Function: __init__
    # Params:
    #     model: the offloaded HF causal LM (load_offloaded_model).
    #     runtime (Runtime): its runtime (run_experts, residuals, profile flag).
    #     config: the HF config.
    #     graphs (bool): record CUDA graphs (CUDA only); False runs the same split eagerly.
    # Returns:
    #     None
    # Description:
    #     Allocates the fixed-address inputs (token id, position, each MoE layer's expert
    #     output) and builds one _Graph per segment. Nothing is recorded until the first step.
    # Usage:
    #     step = DecodeStep(model, runtime, config, graphs=graphs_enabled(device))
    #     logits = step(next_token, kv)          # [1, vocab]
    def __init__(self, model, runtime, config, graphs: bool):
        why = supported(model, config)
        if why:
            raise ValueError(f"DecodeStep doesn't support {why}")
        self.model, self.runtime, self.config = model, runtime, config
        inner = model.model
        self.layers = list(inner.layers[: config.num_hidden_layers])
        p = next(model.parameters())
        self.device, self.dtype = p.device, p.dtype
        self.graphs = graphs and self.device.type == "cuda"
        self.pool = torch.cuda.graph_pool_handle() if self.graphs else None
        self.granite = config.model_type == "granitemoe"
        H = config.hidden_size
        self.tok = torch.zeros(1, 1, dtype=torch.long, device=self.device)
        self.pos = torch.zeros(1, 1, dtype=torch.long, device=self.device)
        self.moe_out: dict[int, torch.Tensor] = {}
        self.blocks: dict[int, object] = {}
        from .moe_block import OffloadedMoEBlock
        for l, layer in enumerate(self.layers):
            if isinstance(_mlp(layer), OffloadedMoEBlock):
                self.blocks[l] = _mlp(layer)
                self.moe_out[l] = torch.zeros(1, H, dtype=self.dtype, device=self.device)
        mod = sys.modules[type(self.layers[0].self_attn).__module__]
        self.rope = mod.apply_rotary_pos_emb
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        impl = self.layers[0].self_attn.config._attn_implementation
        self.attention = ALL_ATTENTION_FUNCTIONS.get_interface(impl, mod.eager_attention_forward)
        self.pre = [_Graph(lambda l=l: self._pre(l), self) for l in range(len(self.layers))]
        self.post = [_Graph(lambda l=l: self._post(l), self) for l in range(len(self.layers))]
        self.head = _Graph(self._head, self)
        self.cos_sin = None  # (cos, sin) of the current position, made in _pre(0)
        self.b_out: list = [None] * len(self.layers)  # graph B outputs per layer
        self.attn_in: list = [None] * len(self.layers)  # attention output (graph B input)
        self.x_in: list = [None] * len(self.layers)  # residual stream entering each layer
        self.checked = False
        self.c_dec = self.c_stage = self.c_pool = self.c_full = None  # sync-free graphs C: TableDecoder + Stager
        self.exp: list = []
        self.gss: list = []  # graphs G: the lookahead guess, before graph C (with GPU staging)
        self.stg: dict = {}  # (layer, j) -> graph S: staging copy, replayed on the Stager's stream
        # token graph (#32): one graph per token once the per-layer path ran sync-free everywhere
        self.token = self.graphs and decode_attn.TOKEN_GRAPH and self.dtype == torch.bfloat16
        self.tg = self.tg_key = self.tg_out = None
        self.tg_fin: dict = {}  # MoE layer -> (topi, queued, residual) static tensors of the token graph
        self.sf_all = False  # the last per-layer token ran every MoE layer sync-free (graph C)
        self.tg_captures = 0

    # Free the recorded graphs and their VRAM. The step can't be used afterwards.
    def close(self) -> None:
        # The GPU may still be running them
        if self.graphs:
            torch.cuda.synchronize()

        # Graphs
        self.pre = self.post = self.exp = self.gss = []
        self.stg = {}
        self.head = self.tg = None

        # Their outputs
        self.b_out = self.attn_in = self.x_in = []
        self.tg_fin = {}
        self.cos_sin = self.tg_out = None

    # Function: _residual_add
    # Params:
    #     residual (Tensor), h (Tensor): as in the HF decoder layer.
    # Returns:
    #     Tensor: residual + h  (Granite: residual + h * residual_multiplier).
    def _residual_add(self, layer, residual, h):
        if self.granite:
            return residual + h * layer.residual_multiplier
        return residual + h

    # Function: _layer_input
    # Params:
    #     l (int): layer index.
    # Returns:
    #     Tensor [1, 1, H]: the residual stream entering layer l.
    # Description:
    #     Layer 0: embedding (Granite: * embedding_multiplier) and the step's RoPE cos/sin.
    #     Later layers: x2_{l-1} + mlp_{l-1}, where mlp is the routed experts (+ shared expert)
    #     for MoE layers, or the dense MLP output graph B made.
    def _layer_input(self, l):
        if l == 0:
            inner = self.model.model
            x = inner.embed_tokens(self.tok)
            if self.granite:
                x = x * inner.embedding_multiplier
            self.cos_sin = inner.rotary_emb(x, self.pos)
            return x
        prev = self.layers[l - 1]
        x2, h = self.b_out[l - 1][0], self.b_out[l - 1][1]
        if l - 1 in self.blocks:
            out = self.moe_out[l - 1]
            if self.blocks[l - 1].has_shared:
                out = out + self.b_out[l - 1][4]  # out = out + sigmoid(gate(h)) * shared(h)
            mlp = out.reshape(x2.shape)
        else:
            mlp = self.b_out[l - 1][1]
        return self._residual_add(prev, x2, mlp)

    # Function: _pre
    # Params:
    #     l (int): layer index.
    # Returns:
    #     (q, k, v): [1, heads, 1, head_dim] after RoPE, ready for the KV update.
    # Description:
    #     Graph A_l: the layer input, input_layernorm, q/k/v projections (OLMoE: q/k norms,
    #     clip_qkv), reshape, RoPE. Same ops and order as the HF attention forward.
    def _pre(self, l):
        layer = self.layers[l]
        attn = layer.self_attn
        x = self._layer_input(l)
        self.x_in[l] = x
        hs = layer.input_layernorm(x)
        shape = (*hs.shape[:-1], -1, attn.head_dim)
        if hasattr(attn, "q_norm"):  # OLMoE: norms over the whole projection, before the reshape
            q, k = attn.q_norm(attn.q_proj(hs)), attn.k_norm(attn.k_proj(hs))
        else:
            q, k = attn.q_proj(hs), attn.k_proj(hs)
        v = attn.v_proj(hs)
        clip = getattr(attn.config, "clip_qkv", None)
        if clip is not None:
            q.clamp_(min=-clip, max=clip)
            k.clamp_(min=-clip, max=clip)
            v.clamp_(min=-clip, max=clip)
        q, k, v = (t.view(*shape).transpose(1, 2) for t in (q, k, v))
        cos, sin = self.cos_sin
        if fused_ops.rope_supported(q, k, cos, sin):  # one launch instead of ~10, bitwise equal
            q, k = fused_ops.rope_qk(q, k, cos, sin)
        else:
            q, k = self.rope(q, k, cos, sin)
        return q, k, v

    # Function: _post
    # Params:
    #     l (int): layer index.
    # Returns:
    #     MoE layer: (x2, h, topi, topw, shared or None); dense layer: (x2, mlp_out).
    # Description:
    #     Graph B_l: o_proj, residual add, post_attention_layernorm (its pre-hook stores the
    #     residual for lookahead), then routing and the gated shared expert (MoE) or the
    #     dense MLP.
    def _post(self, l):
        layer = self.layers[l]
        a = self.attn_in[l]
        o = layer.self_attn.o_proj(a.reshape(*a.shape[:2], -1).contiguous())
        x2 = self._residual_add(layer, self.x_in[l], o)
        hn = layer.post_attention_layernorm(x2)
        if l not in self.blocks:
            return x2, _mlp(layer)(hn)
        block = self.blocks[l]
        h = hn.reshape(-1, hn.shape[-1])
        topi, topw = block.route(h)
        return x2, h, topi, topw, (block.shared_out(h) if block.has_shared else None)

    # Function: _experts
    # Params:
    #     l (int): an MoE layer, in sync-free mode.
    # Returns:
    #     Tensor: moe_out[l], now holding the routed experts' sum (graph C, its own pool so
    #     it can be recorded later than graphs A/B).
    def _experts(self, l):
        _, h, topi, topw, _ = self.b_out[l]
        return self.moe_out[l].copy_(self.runtime.syncfree_experts(self.c_dec, l, h, topi, topw))

    # Function: _stage
    # Params:
    #     l (int): the MoE layer about to run its experts.  st (Stager).
    #     queued (Tensor [depth, k]): graph G_l's guess for the next MoE layers.
    # Returns:
    #     None
    # Description:
    #     Runtime.stage_after with recorded copies: after G_l, the Stager's side stream replays
    #     graph S (the staging copy for the layer `depth` ahead; the first MoE layer also the
    #     nearer ones) and records when it's done, so stage_wait makes that layer's graph C wait
    #     for it. The copy overlaps the next layers' dense work, as in eager mode. S graphs have
    #     their own pool: they run concurrently with the main stream's graphs.
    def _stage(self, l, st, queued):
        rt = self.runtime
        nxts = rt.ctx.next_layers(l, st.depth)
        first = l == rt.ctx.moe_layers[0]
        jobs = [(j, t) for j, t in enumerate(nxts) if j == st.depth - 1 or first]
        if not jobs:
            return
        ev = self.ev_g[l]
        ev.record()
        with torch.cuda.stream(st.stream):
            st.stream.wait_event(ev)
            for j, t in jobs:
                g = self.stg.get((l, j))
                if g is None:
                    g = self.stg[(l, j)] = _Graph(lambda t=t, j=j: st.copy(t, queued[j]), self, self.s_pool)
                g()
                self.ev_s[t].record(st.stream)
                st.ready[t] = self.ev_s[t]

    # Function: _head
    # Params:
    #     none
    # Returns:
    #     Tensor [1, vocab]: the next-token logits.
    # Description:
    #     Last graph: the last layer's output, final norm, lm_head (Granite: / logits_scaling).
    def _head(self):
        x = self._layer_input(len(self.layers))
        logits = self.model.lm_head(self.model.model.norm(x))
        if self.granite:
            logits = logits / self.config.logits_scaling
        return logits[:, -1]

    # Function: _check_mask
    # Params:
    #     kv: the KV cache, x (Tensor): any [1, 1, H] tensor (dtype/device).
    # Returns:
    #     None
    # Description:
    #     The split calls attention without a mask, which is what HF does for one new token
    #     with no padding. Checked once against HF's own mask builder.
    def _check_mask(self, kv):
        x = torch.zeros(1, 1, self.config.hidden_size, dtype=self.dtype, device=self.device)
        mask = create_causal_mask(config=self.config, inputs_embeds=x, attention_mask=None,
                                  past_key_values=kv, position_ids=self.pos)
        if mask is not None:
            raise RuntimeError("DecodeStep: HF builds an attention mask for this decode step")
        self.checked = True

    # Function: __call__
    # Params:
    #     token (Tensor [1, 1] long): the token to feed (on the device).
    #     kv: the request's KV cache (HF DynamicCache or StreamingKVCache), already prefilled.
    # Returns:
    #     Tensor [1, vocab]: logits for the next token, equal to
    #     model(input_ids=token, past_key_values=kv, use_cache=True).logits[:, -1].
    # Description:
    #     Writes the token id and position into their fixed buffers (no host sync), then per
    #     layer: graph A, KV update + attention (eager), graph B, run_experts (eager, writes the
    #     fixed expert-output buffer). Finally the head graph.
    # Usage:
    #     logits = step(nxt.view(1, 1), kv)
    def __call__(self, token, kv):
        self.tok.copy_(token.view(1, 1))
        self.pos.fill_(kv.get_seq_length())
        if not self.checked:
            self._check_mask(kv)
        if self.token and self._token_ok(kv):
            return self._token_step(kv)
        rt = self.runtime
        n_sf = 0
        for l, layer in enumerate(self.layers):
            attn = layer.self_attn
            q, k, v = self.pre[l]()
            k, v = kv.update(k, v, attn.layer_idx)
            a, _ = self.attention(attn, q, k, v, None, dropout=0.0, scaling=attn.scaling)
            if self.attn_in[l] is None or not self.graphs:
                self.attn_in[l] = a.clone() if self.graphs else a
            else:
                self.attn_in[l].copy_(a)
            self.b_out[l] = self.post[l]()
            if l in self.blocks:
                x2, h, topi, topw, _ = self.b_out[l]
                rt.residuals[l] = x2.reshape(-1, x2.shape[-1])
                dec = rt._table_decoder(h, self.blocks[l].act)
                if dec and self.graphs:  # sync-free: the routed experts are graph C
                    st, full = rt.get_stager(), rt.cache.all_on_device()  # full: no route_stats in C
                    if dec is not self.c_dec or st is not self.c_stage or full != self.c_full:
                        self.c_dec, self.c_stage, self.c_pool = dec, st, torch.cuda.graph_pool_handle()
                        self.c_full = full
                        n = len(self.layers)
                        self.exp = [_Graph(lambda l=l: self._experts(l), self, self.c_pool) for l in range(n)]
                        self.gss = [_Graph(lambda l=l: rt.queue_guess(l, rt.residuals[l]), self, self.c_pool)
                                    for l in range(n)]
                        self.s_pool, self.stg = torch.cuda.graph_pool_handle(), {}
                        self.ev_g = [torch.cuda.Event() for _ in range(n)]
                        self.ev_s = [torch.cuda.Event() for _ in range(n)]
                    with label(rt, "moe.block"):
                        if st and not full and rt.decoding and rt.ctx.next_layers(l, 1):  # guess + staging as graphs
                            rt._set_stats_flag()
                            queued = self.gss[l]()
                            self._stage(l, st, queued)
                        else:
                            queued = rt.syncfree_queue(l, rt.residuals[l])
                            rt.stage_after(l, queued)
                        rt.stage_wait(l)
                        self.exp[l]()
                        rt.syncfree_finish(l, topi, queued, rt.residuals[l])
                    n_sf += 1
                    continue
                with label(rt, "moe.block"):  # route + shared expert ran inside graph B
                    out = rt.run_experts(l, h, topi, topw, self.blocks[l].act)
                if self.graphs:
                    self.moe_out[l].copy_(out)
                else:
                    self.moe_out[l] = out
        self.sf_all = n_sf == len(self.blocks) > 0
        return self.head()

    # ---- token graph (#32) ------------------------------------------------------------------

    def _token_ok(self, kv) -> bool:
        """Can this token be the one-graph replay? (No side effects.)"""
        rt = self.runtime
        if not (self.sf_all and rt.decoding and isinstance(kv, StreamingKVCache) and kv.dev[0] is not None
                and kv.n_gpu == kv.num_layers and not rt._pending and rt._gpu_routing()):
            return False
        if rt._table_dec is not self.c_dec or self.c_dec.table is not rt.cache.table:
            return False
        impl = self.layers[0].self_attn.config._attn_implementation
        return impl == decode_attn.NAME and decode_attn.AVAILABLE

    def _token_step(self, kv):
        rt = self.runtime
        kv.begin_step(1, None)  # grows the buffers if this token doesn't fit, counts the step
        st, full = rt.get_stager(), rt.cache.all_on_device()
        rt._set_stats_flag()
        # kv.version: unique per buffer set (a new cache may reuse a freed cache's addresses for
        # some layers only, so pointers alone can't tell a recorded graph is still valid)
        key = (id(self.c_dec), id(st), full, rt._stats_flag, kv.version, id(rt.cache.table))
        if key != self.tg_key:
            self._token_capture(kv, st, full)
            self.tg_key = key
        self.tg.replay()
        for l, (topi, queued, res) in self.tg_fin.items():
            rt.residuals[l] = res
            rt.syncfree_finish(l, topi, queued, res)  # counters only (GPU routing): no GPU work
        for lay in kv.layers:
            lay.length += 1
        return self.tg_out

    def _token_capture(self, kv, st, full):
        rt = self.runtime
        self.tg = self.tg_out = None  # free the old graph (its KV buffers may be gone)
        self.tg_fin = {}
        attn0 = self.layers[0].self_attn
        K, V = kv.dev[0]
        q = torch.zeros(1, attn0.config.num_attention_heads, 1, K.shape[-1], dtype=K.dtype, device=K.device)
        decode_attn.decode_attention(q, K, V, attn0.scaling, n_ptr=self.pos, n_add=1)  # compile + scratch
        saved = (self.b_out, self.attn_in, self.x_in, self.cos_sin)
        n = len(self.layers)
        self.b_out, self.attn_in, self.x_in = [None] * n, [None] * n, [None] * n
        prof, rt.profile = rt.profile, False
        g = torch.cuda.CUDAGraph()
        try:
            with _recording(g, torch.cuda.graph_pool_handle(), st.stream if st else None):
                self.tg_out = self._token_body(kv, st, full)
        finally:
            rt.profile = prof
            self.b_out, self.attn_in, self.x_in, self.cos_sin = saved
        self.tg = g
        self.tg_captures += 1

    def _token_body(self, kv, st, full):
        rt = self.runtime
        idx = self.pos.view(1)
        for l, layer in enumerate(self.layers):
            attn = layer.self_attn
            q, k, v = self._pre(l)
            K, V = kv.dev[l]
            K.index_copy_(2, idx, k)  # row pos of the fixed-address buffers
            V.index_copy_(2, idx, v)
            self.attn_in[l] = decode_attn.decode_attention(q, K, V, attn.scaling, n_ptr=self.pos, n_add=1)
            self.b_out[l] = self._post(l)
            if l not in self.blocks:
                continue
            x2, h, topi, topw, _ = self.b_out[l]
            res = x2.reshape(-1, x2.shape[-1])
            rt.residuals[l] = res
            if st and not full and rt.ctx.next_layers(l, 1):
                queued = rt.queue_guess(l, res)
                self._stage_raw(l, st, queued)
            else:
                queued = rt.syncfree_queue(l, res)
                rt.stage_after(l, queued)
            rt.stage_wait(l)
            self._experts(l)
            self.tg_fin[l] = (topi, queued, res)
        return self._head()

    def _stage_raw(self, l, st, queued):
        """_stage without graph S (a graph can't be launched inside another graph's capture)."""
        rt = self.runtime
        nxts = rt.ctx.next_layers(l, st.depth)
        first = l == rt.ctx.moe_layers[0]
        jobs = [(j, t) for j, t in enumerate(nxts) if j == st.depth - 1 or first]
        if not jobs:
            return
        ev = torch.cuda.Event()
        ev.record()
        with torch.cuda.stream(st.stream):
            st.stream.wait_event(ev)
            for j, t in jobs:
                st.copy(t, queued[j])
                e = torch.cuda.Event()
                e.record(st.stream)
                st.ready[t] = e
