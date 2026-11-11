"""Drop-in replacement for a model's MoE block that pulls experts from the cache."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN

from .cache import ExpertCache
from .predictors import ModelContext, Predictor


class Runtime:
    """Shared state for all offloaded MoE blocks of one model."""

    def __init__(self, cache: ExpertCache, predictor: Predictor, ctx: ModelContext):
        self.cache = cache
        self.predictor = predictor
        self.ctx = ctx
        self.decoding = False
        self.residuals: dict[int, torch.Tensor] = {}  # layer -> residual entering its MoE block
        self.predicted: dict[int, set[int]] = {}  # layer -> experts predicted before it ran

    def begin_request(self) -> None:
        self.decoding = False
        self.predicted.clear()
        self.predictor.begin_request()

    def end_prefill(self) -> None:
        self.decoding = True
        predicted = self.predictor.on_prefill_end()
        for l, e in predicted:
            self.predicted.setdefault(l, set()).add(e)
        self.cache.prefetch(predicted)

    def run_experts(self, layer: int, h: torch.Tensor, topi: torch.Tensor, topw: torch.Tensor,
                    act) -> torch.Tensor:
        cache = self.cache
        # The one device->host sync per layer: everything below indexes with host-side routing,
        # so queuing expert compute never waits for the GPU.
        topi_cpu = topi.cpu()
        experts = torch.unique(topi_cpu).tolist()
        keys = [(layer, e) for e in experts]
        cache.begin_layer(layer, keys)
        cache.prefetch(keys, urgent=True)  # this layer's experts are known now: most urgent
        if self.decoding:  # score the predictions made for this layer, independent of cache size
            m = cache.metrics
            m.pred_demand += len(experts)
            m.pred_hits += len(self.predicted.pop(layer, set()).intersection(experts))
        predicted = self.predictor.on_layer(layer, topi_cpu, self.residuals.get(layer), self.decoding)
        for l, e in predicted:
            self.predicted.setdefault(l, set()).add(e)
        cache.prefetch(predicted)

        # Compute experts that are already resident first, giving the rest time to arrive.
        single = h.shape[0] == 1  # decode: slicing replaces gathers, no index tensors needed
        outputs = {}
        for key in sorted(keys, key=lambda k: not cache.on_device(k)):
            gate_up, down = cache.get(key)
            tok, pos = torch.where(topi_cpu == key[1])
            if single:
                p = int(pos[0])
                x, w = h[:1], topw[:1, p : p + 1]
            else:
                tok, pos = tok.to(h.device), pos.to(h.device)
                x, w = h[tok], topw[tok, pos, None]
            gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
            y = F.linear(act(gate) * up, down) * w
            outputs[key[1]] = (tok, y)
            cache.release(key)
        cache.unprotect()

        # Accumulate in expert order so results match the reference implementation exactly.
        out = torch.zeros_like(h)
        for e in sorted(outputs):
            tok, y = outputs[e]
            if single:
                out += y.to(out.dtype)  # same single add per element as index_add_
            else:
                out.index_add_(0, tok, y.to(out.dtype))
        return out


class _Router(nn.Module):
    def __init__(self, num_experts: int, hidden: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_experts, hidden))


class _MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int, act):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)
        self.act = act

    def forward(self, x):
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


class OffloadedMoEBlock(nn.Module):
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

    def route(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weight = getattr(self, self.router_attr).weight
        logits = F.linear(h, weight)
        if self.routing == "topk_softmax":
            top_logits, topi = logits.float().topk(self.top_k, dim=-1)
            return topi, torch.softmax(top_logits, dim=-1).type_as(h)
        probs = torch.softmax(logits.float(), dim=-1)
        topw, topi = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            topw = topw / topw.sum(dim=-1, keepdim=True)
        return topi, topw.to(logits.dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shape = hidden_states.shape
        h = hidden_states.reshape(-1, shape[-1])
        topi, topw = self.route(h)
        out = self.runtime.run_experts(self.layer, h, topi, topw, self.act)
        if self.has_shared:
            out = out + torch.sigmoid(self.shared_expert_gate(h)) * self.shared_expert(h)
        return out.reshape(shape)
