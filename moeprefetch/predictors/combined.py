"""Lookahead gating, blended with the request's routing profile."""

from __future__ import annotations

import torch

from .base import Predictor
from .lookahead_gate import LookaheadGatePredictor
from .prompt_profile import PromptProfilePredictor


class CombinedPredictor(Predictor):
    name = "combined"

    def __init__(self, extra: int = 2, depth: int = 2, profile_weight: float = 0.5):
        self.lookahead = LookaheadGatePredictor(extra=extra, depth=depth)
        self.profile = PromptProfilePredictor(depth=depth)
        self.profile_weight = profile_weight
        self.extra = extra
        self.depth = depth

    def bind(self, ctx) -> None:
        super().bind(ctx)
        self.lookahead.bind(ctx)
        self.profile.bind(ctx)

    def begin_request(self) -> None:
        self.profile.begin_request()

    def on_prefill_end(self):
        return self.profile.on_prefill_end()

    def on_layer(self, layer, routing, residual, decoding):
        self.profile.on_layer(layer, routing, residual, decoding)
        if not decoding or residual is None:
            return []
        keys = []
        for ahead in range(1, self.depth + 1):
            nxt = self.ctx.next_layer(layer, ahead)
            if nxt is None:
                break
            gate = self.ctx.router_scores(nxt, residual[-1]).cpu()
            prof = self.profile.profile[nxt]
            prof = prof / prof.sum().clamp(min=1e-9)
            score = gate + self.profile_weight * prof
            n = self.ctx.top_k + (self.extra if ahead == 1 else 0)
            keys += [(nxt, e) for e in torch.topk(score, n).indices.tolist()]
        return keys
