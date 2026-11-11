"""Predictor interface.

A predictor sees every MoE layer as it runs and returns expert keys
(layer, expert) to prefetch, highest priority first. The runtime has
already queued the current layer's own experts before asking, so
predictors only need to look ahead (later layers, later tokens).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

Key = tuple[int, int]


@dataclass
class ModelContext:
    moe_layers: list[int]
    num_experts: int
    top_k: int
    routing: str  # "softmax_topk" | "topk_softmax"
    routers: dict[int, torch.Tensor]  # layer -> router weight [E, H]
    norms: dict[int, nn.Module]  # layer -> norm applied to the residual before that layer's router

    def next_layer(self, layer: int, ahead: int = 1) -> int | None:
        i = self.moe_layers.index(layer) + ahead
        return self.moe_layers[i] if i < len(self.moe_layers) else None

    def next_layers(self, layer: int, depth: int) -> list[int]:
        """Up to `depth` MoE layers following `layer`."""
        i = self.moe_layers.index(layer) + 1
        return self.moe_layers[i : i + depth]

    def router_scores(self, layer: int, residual: torch.Tensor) -> torch.Tensor:
        """Approximate router probabilities of `layer` from a residual-stream state [H]."""
        x = self.norms[layer](residual.unsqueeze(0))
        logits = torch.nn.functional.linear(x, self.routers[layer]).float()[0]
        return torch.softmax(logits, dim=-1)


class Predictor:
    name = "none"

    def bind(self, ctx: ModelContext) -> None:
        self.ctx = ctx

    def begin_request(self) -> None:
        """Called before each prompt's prefill."""

    def on_layer(self, layer: int, routing: torch.Tensor, residual: torch.Tensor | None,
                 decoding: bool) -> list[Key]:
        """routing: [tokens, top_k] expert ids chosen at `layer` (CPU tensor).
        residual: [tokens, H] residual stream entering this layer's MoE block (pre-norm)."""
        return []

    def on_prefill_end(self) -> list[Key]:
        return []


class NonePredictor(Predictor):
    """Baseline: no lookahead; experts load when the router picks them."""
