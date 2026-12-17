"""Drop-in replacement for a model's MoE block that pulls experts from the cache.

The math of one MoE block, for a token x [H] with router W_r [E, H]:
    routing weights   w_i  for the top-k experts i (see OffloadedMoEBlock.route)
    expert output     f_i(x) = W_down_i @ ( act(W_gate_i @ x) * (W_up_i @ x) )
    block output      y = sum_{i in topk} w_i * f_i(x)
                          (+ sigmoid(w_sg . x) * shared_expert(x)   for Qwen2-MoE)
"""

from __future__ import annotations

import os

from contextlib import nullcontext

import threading
import time

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN

from . import nf4_kernel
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
        self.pred_by_layer: dict[int, list[int]] = {}  # layer -> [hits, demand] over decode (recall per layer)
        self.profile = False  # True: label hot-path spans for torch.profiler (see label())
        # NF4 decode: multiply straight from the packed weights, all of a layer's experts in two
        # launches (nf4_kernel.LayerDecoder; equal up to rounding) instead of unpacking each
        # expert then F.linear (bitwise exact).
        # MOE_NF4_EXACT=1 or nf4_fused = False keeps the exact path.
        self.nf4_fused = os.environ.get("MOE_NF4_EXACT", "") in ("", "0")
        self._decoder = None  # nf4_kernel.LayerDecoder, built on first use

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
        self.idle_wait_s = self.wait_idle()  # > 0 only if the user answered faster than idle work
        self.decoding = False
        self.predicted.clear()
        self.predictor.begin_request(prompt)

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
        self.wait_idle()
        self.predictor.reset_session()

    # Function: idle
    # Params:
    #     background (bool): run on a thread and return at once (default), or run inline.
    # Returns:
    #     None
    # Description:
    #     Lets the predictor do deferred work while no request is running (Predictor.idle),
    #     e.g. while the user reads the reply and types the next message. The next
    #     begin_request / reset_session waits for it first (wait_idle), so the predictor's
    #     state is never touched by two threads at once. Its duration is kept in self.idle_s.
    # Usage:
    #     runtime.idle()   # after a reply is shown
    def idle(self, background: bool = True) -> None:
        self.wait_idle()

        def work():
            t = time.perf_counter()
            try:
                self.predictor.idle()
            except Exception as e:  # never lose the next request to a diagnostics bug
                self.idle_error = e
            self.idle_s = time.perf_counter() - t

        if background:
            self._idle_thread = threading.Thread(target=work, name="predictor-idle", daemon=True)
            self._idle_thread.start()
        else:
            work()

    # Function: wait_idle
    # Params:
    #     none
    # Returns:
    #     float: seconds spent waiting (0 if the idle work had already finished).
    # Usage:
    #     runtime.wait_idle()
    def wait_idle(self) -> float:
        t = getattr(self, "_idle_thread", None)
        if t is None:
            return 0.0
        start = time.perf_counter()
        t.join()
        self._idle_thread = None
        return time.perf_counter() - start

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
    #     1. Copies the routing to the host (the one sync per layer), protects and urgently
    #        loads this layer's experts.
    #     2. While decoding, scores the earlier predictions for this layer (pred_recall) and
    #        asks the predictor about later layers.
    #     3. Computes experts already on the device first, so the rest have time to arrive.
    #     4. Sums the results in ascending expert order, which keeps them bitwise identical to
    #        the Hugging Face implementation.
    # Usage:
    #     out = self.runtime.run_experts(self.layer, h, topi, topw, self.act)   # from the block
    def run_experts(self, layer: int, h: torch.Tensor, topi: torch.Tensor, topw: torch.Tensor,
                    act) -> torch.Tensor:
        cache = self.cache
        # The one device->host sync per layer: everything below indexes with host-side routing,
        # so queuing expert compute never waits for the GPU.
        with label(self, "moe.route_sync"):
            topi_cpu = topi.cpu()
        experts = torch.unique(topi_cpu).tolist()
        keys = [(layer, e) for e in experts]
        cache.begin_layer(layer, keys)
        with label(self, "moe.prefetch_urgent"):
            cache.prefetch(keys, urgent=True)  # this layer's experts are known now: most urgent
        if self.decoding:  # score the predictions made for this layer, independent of cache size
            m = cache.metrics
            hits = len(self.predicted.pop(layer, set()).intersection(experts))  # |predicted ∩ needed|
            m.pred_demand += len(experts)  # |needed|
            m.pred_hits += hits
            if layer == self.ctx.moe_layers[0]:
                m.pred_demand_l0 += len(experts)
                m.pred_hits_l0 += hits
            tally = self.pred_by_layer.setdefault(layer, [0, 0])
            tally[0] += hits
            tally[1] += len(experts)
        with label(self, "moe.predictor"):
            predicted = self.predictor.on_layer(layer, topi_cpu, self.residuals.get(layer), self.decoding)
            for l, e in predicted:
                self.predicted.setdefault(l, set()).add(e)
            cache.prefetch(predicted)

        # Compute experts that are already resident first, giving the rest time to arrive.
        single = h.shape[0] == 1  # decode: slicing replaces gathers, no index tensors needed
        if (single and self.nf4_fused and cache.dequant is not None
                and nf4_kernel.LayerDecoder.supports(cache.layout, cache.dev_buf, act, h)):
            return self._run_packed(keys, h, topi_cpu, topw)
        outputs = {}
        for key in sorted(keys, key=lambda k: not cache.on_device(k)):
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

    # Function: _run_packed
    # Params:
    #     keys (list[(layer, expert)]): this layer's routed experts (one token).
    #     h (Tensor [1, H]): the token's hidden state.
    #     topi_cpu (Tensor [1, k]): its top-k experts.  topw (Tensor [1, k]): their weights.
    # Returns:
    #     Tensor [1, H]: Σ_e w_e · expert_e(h), equal to the unpacked path up to rounding.
    # Description:
    #     NF4 decode without unpacking: the experts already on the device go in one batch
    #     (nf4_kernel.LayerDecoder: 2 launches), so their compute overlaps the loading of the
    #     rest, which go in a second batch. Batches never hold more experts than there are
    #     device slots (tiny budgets would otherwise pin every slot). Within a batch the
    #     experts are summed in expert order, as the unpacked path does.
    # Usage:
    #     return self._run_packed(keys, h, topi_cpu, topw)
    def _run_packed(self, keys, h, topi_cpu, topw):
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
        self.norm_topk_prob = adapter.norm_topk_prob(config)
        self.top_k = config.num_experts_per_tok
        self.act = ACT2FN[config.hidden_act]
        hidden = config.hidden_size
        setattr(self, adapter.router_attr, _Router(adapter.num_experts(config), hidden))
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
            return topi, torch.softmax(top_logits, dim=-1).type_as(h)
        # p = softmax(z) over all experts, then keep the top k
        probs = torch.softmax(logits.float(), dim=-1)
        topw, topi = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            topw = topw / topw.sum(dim=-1, keepdim=True)  # w_i = p_i / sum_{j in topk} p_j
        return topi, topw.to(logits.dtype)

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
                    # y += sigmoid(w_sg . h) * shared_expert(h)
                    out = out + torch.sigmoid(self.shared_expert_gate(h)) * self.shared_expert(h)
        return out.reshape(shape)
