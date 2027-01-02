"""Lookahead gating: run the *next* layers' routers on the current hidden state.

Transformer residual streams change slowly from one layer to the next, so
feeding layer L's residual into layer L+1's router predicts L+1's experts
well. We do this before layer L's experts compute, so the reads overlap
with that compute.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import Predictor


class LookaheadGatePredictor(Predictor):
    name = "lookahead"

    # The defaults favour precision, since every wrong guess costs a read
    def __init__(self, extra: int = 0, depth: int = 2, min_prob: float = 0.05, stage: int = 0):
        self.extra = extra  # prefetch top_k + extra for the very next layer
        self.depth = depth  # how many layers ahead to look
        self.min_prob = min_prob  # skip candidates the (approximate) router gives less than this
        self.stage = stage  # GPU staging copies only the best this many guesses (0 = all of them)

    # With min_prob = 0 only the order matters, so stack the folded routers of the next layers into one
    # matrix: a guess is then one multiplication and one top-k
    def bind(self, ctx) -> None:
        super().bind(ctx)
        self.folded = {}  # layer -> folded routers of the layers after it (depth * E, H)
        if self.min_prob > 0:
            return  # the filter needs real probabilities
        for layer in ctx.moe_layers:
            routers = [ctx.folded_router(next_layer) for next_layer in ctx.next_layers(layer, self.depth)]
            if routers and all(router is not None for router in routers):
                self.folded[layer] = torch.cat(routers)

    # The best experts for each upcoming layer, from the current token's residual
    def queue(self, layer, residual, decoding):
        if not decoding or residual is None:
            return None
        count = self.ctx.top_k + self.extra

        # Folded routers: only the order
        folded = self.folded.get(layer)
        if folded is not None:
            scores = F.linear(residual[-1], folded).view(-1, self.ctx.num_experts)  # (depth, E)
            return scores.topk(count, dim=-1).indices

        # Full routers: with probabilities
        next_layers = self.ctx.next_layers(layer, self.depth)
        if not next_layers:
            return None
        probs = torch.stack([self.ctx.router_scores(next_layer, residual[-1])
                             for next_layer in next_layers])  # (depth, E)
        values, experts = probs.topk(count, dim=-1)
        return torch.stack([values, experts.float()])

    def on_layer(self, layer, routing, residual, decoding, queued=None):
        if queued is None:
            queued = self.queue(layer, residual, decoding)
            if queued is None:
                return []
            queued = queued.cpu()
        return [key for key, _ in self._read(layer, queued)]

    # Guesses with their probability, divided by how many layers ahead they are. Waits for the GPU.
    def scored(self, layer, residual) -> list:
        next_layers = self.ctx.next_layers(layer, self.depth)
        if not next_layers:
            return []
        probs = torch.stack([self.ctx.router_scores(next_layer, residual)
                             for next_layer in next_layers])  # (depth, E)
        values, experts = probs.topk(self.ctx.top_k + self.extra, dim=-1)
        return self._read(layer, torch.stack([values, experts.float()]).cpu())

    # Turn a guess on the CPU into (key, score) pairs. The folded guess has no scores.
    def _read(self, layer, queued) -> list:
        if queued.dim() == 2:
            experts, values = queued.tolist(), None
        else:
            values, experts = queued.tolist()
        out = []

        for index, next_layer in enumerate(self.ctx.next_layers(layer, self.depth)):
            ahead = index + 1
            count = self.ctx.top_k + (self.extra if ahead == 1 else 0)
            for rank in range(count):
                if values is None:
                    out.append(((next_layer, int(experts[index][rank])), None))
                elif values[index][rank] >= self.min_prob:
                    # Layers further ahead are less certain
                    out.append(((next_layer, int(experts[index][rank])), values[index][rank] / ahead))
        return out
