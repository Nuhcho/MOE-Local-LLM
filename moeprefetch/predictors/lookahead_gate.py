"""Lookahead gating: run the *next* layers' routers on the current hidden state.

Transformer residual streams change slowly from one layer to the next, so
feeding layer L's residual into layer L+1's router predicts L+1's experts
well. We do this before layer L's experts compute, so the reads overlap
with that compute.
"""

from __future__ import annotations

import torch

from .base import Predictor


class LookaheadGatePredictor(Predictor):
    name = "lookahead"

    # Defaults favour precision: every wrong guess costs a read (see CLAUDE.md benchmarks).
    def __init__(self, extra: int = 0, depth: int = 2, min_prob: float = 0.05):
        self.extra = extra  # prefetch top_k + extra for the very next layer
        self.depth = depth  # how many layers ahead to look
        self.min_prob = min_prob  # skip candidates the (approximate) router gives less than this

    def on_layer(self, layer, routing, residual, decoding):
        if not decoding or residual is None:
            return []
        return [k for k, _ in self.scored(layer, residual[-1])]

    def scored(self, layer, r) -> list:
        nxts = self.ctx.next_layers(layer, self.depth)
        if not nxts:
            return []
        probs = torch.stack([self.ctx.router_scores(l, r) for l in nxts])
        vals, idx = probs.topk(self.ctx.top_k + self.extra, dim=-1)
        vals, idx = torch.stack([vals, idx.float()]).cpu().tolist()  # one device->host sync
        out = []
        for i, nxt in enumerate(nxts):
            ahead = i + 1
            n = self.ctx.top_k + (self.extra if ahead == 1 else 0)
            out += [((nxt, int(e)), v / ahead) for e, v in zip(idx[i][:n], vals[i][:n])
                    if v >= self.min_prob]
        return out
