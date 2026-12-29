"""Lookahead gating, blended with the request's routing profile."""

from __future__ import annotations

import torch

from .base import Predictor
from .lookahead_gate import LookaheadGatePredictor
from .prompt_profile import PromptProfilePredictor


class CombinedPredictor(Predictor):
    name = "combined"

    # Adds two things up: the lookahead's probabilities and the experts this request used so far
    def __init__(self, extra: int = 0, depth: int = 1, profile_weight: float = 0.5,
                 min_prob: float = 0.0):
        self.lookahead = LookaheadGatePredictor(extra=extra, depth=depth)
        self.profile = PromptProfilePredictor(depth=depth)
        self.profile_weight = profile_weight
        self.extra = extra
        self.depth = depth
        self.min_prob = min_prob  # skip candidates whose blended score is below this

    def bind(self, ctx) -> None:
        super().bind(ctx)
        self.lookahead.bind(ctx)
        self.profile.bind(ctx)

    def begin_request(self, prompt=None) -> None:
        self.profile.begin_request(prompt)

    def on_prefill_end(self):
        return self.profile.on_prefill_end()

    # The lookahead's probabilities for each upcoming layer
    def queue(self, layer, residual, decoding):
        next_layers = self.ctx.next_layers(layer, self.depth)
        if not decoding or residual is None or not next_layers:
            return None
        return torch.stack([self.ctx.router_scores(next_layer, residual[-1]) for next_layer in next_layers])

    def on_layer(self, layer, routing, residual, decoding, queued=None):
        self.profile.on_layer(layer, routing, residual, decoding)
        if not decoding or residual is None:
            return []
        keys = []
        next_layers = self.ctx.next_layers(layer, self.depth)
        if not next_layers:
            return []

        gates = queued if queued is not None else self.queue(layer, residual, decoding).cpu()
        for index, next_layer in enumerate(next_layers):
            ahead = index + 1
            lookahead = gates[index]
            profile = self.profile.profile[next_layer]
            profile = profile / profile.sum().clamp(min=1e-9)
            score = lookahead + self.profile_weight * profile
            count = self.ctx.top_k + (self.extra if ahead == 1 else 0)
            values, experts = torch.topk(score, count)
            keys += [(next_layer, expert) for expert, value in zip(experts.tolist(), values.tolist())
                     if value >= self.min_prob]
        return keys
