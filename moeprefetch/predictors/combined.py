"""Lookahead gating, blended with the request's routing profile."""

from __future__ import annotations

import torch

from .base import Predictor
from .lookahead_gate import LookaheadGatePredictor
from .prompt_profile import PromptProfilePredictor


class CombinedPredictor(Predictor):
    name = "combined"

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

    def begin_request(self) -> None:
        self.profile.begin_request()

    def on_prefill_end(self):
        return self.profile.on_prefill_end()

    def on_layer(self, layer, routing, residual, decoding):
        self.profile.on_layer(layer, routing, residual, decoding)
        if not decoding or residual is None:
            return []
        keys = []
        nxts = self.ctx.next_layers(layer, self.depth)
        if not nxts:
            return []
        gates = torch.stack([self.ctx.router_scores(l, residual[-1]) for l in nxts]).cpu()  # one sync
        for i, nxt in enumerate(nxts):
            ahead = i + 1
            gate = gates[i]
            prof = self.profile.profile[nxt]
            prof = prof / prof.sum().clamp(min=1e-9)
            score = gate + self.profile_weight * prof
            n = self.ctx.top_k + (self.extra if ahead == 1 else 0)
            vals, idx = torch.topk(score, n)
            keys += [(nxt, e) for e, v in zip(idx.tolist(), vals.tolist()) if v >= self.min_prob]
        return keys
