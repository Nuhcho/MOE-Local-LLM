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
        self.width = width  # experts per layer to prefetch; default top_k
        self.depth = depth
        self.decay = decay  # weight kept by older decode tokens each step
        self.warm_layers = warm_layers

    def bind(self, ctx) -> None:
        super().bind(ctx)
        self.begin_request()

    # Each request starts with an empty profile
    def begin_request(self, prompt=None) -> None:
        self.profile = {layer: torch.zeros(self.ctx.num_experts) for layer in self.ctx.moe_layers}

    def on_layer(self, layer, routing, residual, decoding):
        counts = torch.bincount(routing.flatten().cpu(), minlength=self.ctx.num_experts).float()
        profile = self.profile[layer]
        if not decoding:
            profile += counts
            return []
        # Moving average of the share of tokens each expert gets
        share = counts / counts.sum()
        profile.copy_(self.decay * profile / profile.sum().clamp(min=1e-9) + (1 - self.decay) * share)
        return self.top(layer, range(1, self.depth + 1))

    # The most used experts of the layers `aheads` places further on
    def top(self, layer, aheads) -> list:
        count = self.width or self.ctx.top_k
        keys = []
        for ahead in aheads:
            next_layer = self.ctx.next_layer(layer, ahead)
            if next_layer is None:
                break
            keys += [(next_layer, expert) for expert in self.profile[next_layer].topk(count).indices.tolist()]
        return keys

    # The first decoded token starts at the first layer, which no on_layer call has predicted
    def on_prefill_end(self):
        count = self.width or self.ctx.top_k
        keys = []
        for layer in self.ctx.moe_layers[: self.warm_layers]:
            keys += [(layer, expert) for expert in self.profile[layer].topk(count).indices.tolist()]
        return keys
