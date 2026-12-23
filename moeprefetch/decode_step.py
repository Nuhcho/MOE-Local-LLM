"""One batch-1 decode step with the fixed-shape parts replayed as CUDA graphs (#4).

Decode is CPU-bound: per token the CPU launches ~1,300 small kernels and runs HF's Python
around each one, while the GPU idles. Most of that work has the same shapes every token, so it
can be recorded once as a CUDA graph and replayed with a single launch. Two things can't be:

* attention: the KV cache grows every token (shapes change), and
* the routed experts: which ones run is only known after the host reads the routing, and the
  cache decides which slots they are in.

So each layer is cut into

    [graph A_l]  x = x2_{l-1} + mult * (moe_{l-1} (+ shared_{l-1}));  input norm; q/k/v; RoPE
    eager        k, v = kv.update(k, v);  attention (HF's attention function)
    [graph B_l]  o_proj; x2 = x + mult * o; post-attention norm; router + top-k; shared expert
    eager        Runtime.run_experts (the one sync, cache lookups, expert kernels)

plus a first graph (embedding, RoPE cos/sin) folded into A_0 and a last graph (final norm,
lm_head, logit scaling). Graphs replay exactly the kernels they recorded, so logits stay
bitwise equal to `model(...)` (tests/test_decode_step.py). Every op mirrors the HF modeling
code of the four supported architectures in the same order.

Used by Engine.generate_ids for decode on CUDA; prefill, other devices, batch > 1, sliding
windows and MOE_NO_GRAPHS=1 use the plain HF forward. `graphs=False` runs the same split eagerly
(for tests on CPU).
"""

from __future__ import annotations

import os
import sys

import torch
from transformers.masking_utils import create_causal_mask

from . import fused_ops
from .moe_block import label

SUPPORTED = {"olmoe", "qwen2_moe", "mixtral", "granitemoe"}


# Function: supported
# Params:
#     model: the offloaded HF causal LM.  config: its HF config.
# Returns:
#     str | None: None if DecodeStep can run this model, else the reason it can't.
# Description:
#     The split mirrors the four supported architectures with full (non-sliding) attention.
# Usage:
#     if supported(model, config) is None: step = DecodeStep(model, runtime, config)
def supported(model, config) -> str | None:
    if config.model_type not in SUPPORTED:
        return f"model type {config.model_type}"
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
                with torch.cuda.graph(g, pool=self.pool or o.pool, capture_error_mode="thread_local"):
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
        rt = self.runtime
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
                    continue
                with label(rt, "moe.block"):  # route + shared expert ran inside graph B
                    out = rt.run_experts(l, h, topi, topw, self.blocks[l].act)
                if self.graphs:
                    self.moe_out[l].copy_(out)
                else:
                    self.moe_out[l] = out
        return self.head()
