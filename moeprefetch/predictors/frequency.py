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
        self.counts = {layer: torch.zeros(ctx.num_experts) for layer in ctx.moe_layers}  # uses per expert

    def on_layer(self, layer, routing, residual, decoding):
        self.counts[layer] += torch.bincount(routing.flatten().cpu(), minlength=self.ctx.num_experts)
        next_layer = self.ctx.next_layer(layer)

        if not decoding or next_layer is None:
            return []
        count = self.width or self.ctx.top_k
        return [(next_layer, expert) for expert in self.counts[next_layer].topk(count).indices.tolist()]
