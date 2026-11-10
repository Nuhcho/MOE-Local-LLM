"""Per-request profile: the prompt's own routing predicts the answer's routing.

During prefill every prompt token is routed, which gives a picture of which
experts this particular request leans on (code, math, a language...). During
decoding we keep updating the profile with recent tokens, weighted more
heavily, and prefetch the top experts of the next layers.
"""

from __future__ import annotations

import torch

from .base import Predictor


class PromptProfilePredictor(Predictor):
    name = "prompt_profile"

    def __init__(self, width: int | None = None, depth: int = 2, decay: float = 0.9,
                 warm_layers: int = 4):
        self.width = width
        self.depth = depth
        self.decay = decay  # weight kept by older decode tokens each step
        self.warm_layers = warm_layers

    def bind(self, ctx) -> None:
        super().bind(ctx)
        self.begin_request()

    def begin_request(self) -> None:
        self.profile = {l: torch.zeros(self.ctx.num_experts) for l in self.ctx.moe_layers}

    def on_layer(self, layer, routing, residual, decoding):
        counts = torch.bincount(routing.flatten().cpu(), minlength=self.ctx.num_experts).float()
        p = self.profile[layer]
        if not decoding:
            p += counts
            return []
        # exponential moving average over normalized usage
        p.copy_(self.decay * p / p.sum().clamp(min=1e-9) + (1 - self.decay) * counts / counts.sum())
        return self.top(layer, range(1, self.depth + 1))

    def top(self, layer, aheads) -> list:
        n = self.width or self.ctx.top_k
        keys = []
        for ahead in aheads:
            nxt = self.ctx.next_layer(layer, ahead)
            if nxt is None:
                break
            keys += [(nxt, e) for e in self.profile[nxt].topk(n).indices.tolist()]
        return keys

    def on_prefill_end(self):
        # The first decode step starts at the first layer: warm its experts now.
        n = self.width or self.ctx.top_k
        keys = []
        for layer in self.ctx.moe_layers[: self.warm_layers]:
            keys += [(layer, e) for e in self.profile[layer].topk(n).indices.tolist()]
        return keys
