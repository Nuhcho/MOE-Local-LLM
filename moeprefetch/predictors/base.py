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


# What a predictor may know about a request's text.
# Chat programs send the whole conversation every turn, so `text` is only the newest message, and
# n_user_tokens is roughly how many of the last tokens it covers.
@dataclass
class PromptInfo:
    n_tokens: int  # prompt length in tokens (the whole prefill)
    text: str | None = None  # the newest user message, if the caller knows it
    n_user_tokens: int | None = None  # tokens of `text`, i.e. the tail of the prompt


# What predictors may know about the model
@dataclass
class ModelContext:
    moe_layers: list[int]
    num_experts: int
    top_k: int
    routing: str  # "softmax_topk" or "topk_softmax"
    routers: dict[int, torch.Tensor]  # router weight per layer (E, H)
    norms: dict[int, nn.Module]  # the norm before each layer's router

    # The MoE layer `ahead` places further on (dense layers don't count), or None past the end
    def next_layer(self, layer: int, ahead: int = 1) -> int | None:
        position = self.moe_layers.index(layer)
        return self.moe_layers[position + ahead] if position + ahead < len(self.moe_layers) else None

    # The next `depth` MoE layers (fewer near the end)
    def next_layers(self, layer: int, depth: int) -> list[int]:
        position = self.moe_layers.index(layer)
        return self.moe_layers[position + 1: position + 1 + depth]

    # Guess a layer's routing from an earlier layer's residual (H): a probability per expert.
    # Works because the residual stream changes slowly between layers.
    def router_scores(self, layer: int, residual: torch.Tensor) -> torch.Tensor:
        # Normalize for this layer
        x = self.norms[layer](residual.unsqueeze(0))

        # One score per expert, in float32
        logits = torch.nn.functional.linear(x, self.routers[layer])
        logits = logits.float()[0]  # (E)
        return torch.softmax(logits, dim=-1)

    # The router with its norm multiplied in, or None if the norm isn't an RMSNorm.
    # The norm's division is the same for every expert and softmax keeps the order, so this picks the
    # same top experts as router_scores.
    def folded_router(self, layer: int) -> torch.Tensor | None:
        norm, W = self.norms[layer], self.routers[layer]
        norm_weight = getattr(norm, "weight", None)
        if not type(norm).__name__.endswith("RMSNorm") or norm_weight is None or norm_weight.shape != W.shape[1:]:
            return None
        return (W.float() * norm_weight.float()).to(W.dtype)


# Base class: override the hooks you need, and register it in predictors/__init__.py
class Predictor:
    name = "none"

    # Called once after the model is loaded. Make per-layer state here, after super().bind(ctx).
    def bind(self, ctx: ModelContext) -> None:
        self.ctx = ctx

    # Called before each prompt
    def begin_request(self, prompt: PromptInfo | None = None) -> None:
        pass

    # New conversation: forget what was kept across requests
    def reset_session(self) -> None:
        pass

    # Queue GPU work before the runtime's one wait per layer, and return the result without reading it.
    # The runtime copies it to the CPU along with the routing and passes it to on_layer as `queued`.
    def queue(self, layer: int, residual: torch.Tensor | None, decoding: bool) -> torch.Tensor | None:
        return None

    # Called for every MoE layer: return the experts to prefetch for later layers, best first
    def on_layer(self, layer: int, routing: torch.Tensor, residual: torch.Tensor | None,
                 decoding: bool) -> list[Key]:
        return []

    # Called after the prompt: return the experts to have ready for the first decoded token
    def on_prefill_end(self) -> list[Key]:
        return []


# No predictions: experts load when the router picks them
class NonePredictor(Predictor):
    pass
