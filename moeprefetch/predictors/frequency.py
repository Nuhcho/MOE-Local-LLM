"""Global popularity: prefetch the next layer's historically most-used experts."""

from __future__ import annotations

import torch

from .base import Predictor


class FrequencyPredictor(Predictor):
    name = "frequency"

    def __init__(self, width: int | None = None):
        self.width = width  # experts per layer to prefetch; default top_k

    def bind(self, ctx) -> None:
        super().bind(ctx)
        self.counts = {l: torch.zeros(ctx.num_experts) for l in ctx.moe_layers}

    def on_layer(self, layer, routing, residual, decoding):
        self.counts[layer] += torch.bincount(routing.flatten().cpu(), minlength=self.ctx.num_experts)
        nxt = self.ctx.next_layer(layer)
        if not decoding or nxt is None:
            return []
        n = self.width or self.ctx.top_k
        return [(nxt, e) for e in self.counts[nxt].topk(n).indices.tolist()]
