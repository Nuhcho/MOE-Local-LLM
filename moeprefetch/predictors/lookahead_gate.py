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
    # Function: __init__
    #
    # Params:
    #     extra (int): prefetch top_k + extra experts for the very next layer (more recall,
    #         more reads). Deeper layers always get top_k.
    #     depth (int): how many upcoming MoE layers to predict.
    #     min_prob (float): drop candidates whose depth-discounted score is below this.
    #
    # Returns:
    #     None
    #
    # Description:
    #     Predicts upcoming layers by running their routers on the current residual
    #     (see ModelContext.router_scores).
    #
    # Usage:
    #     make_predictor("lookahead:depth=2,extra=1,min_prob=0.05")
    #     CLI: --predictor "lookahead:extra=0,depth=2,min_prob=0.05"
    def __init__(self, extra: int = 0, depth: int = 2, min_prob: float = 0.05):
        self.extra = extra  # prefetch top_k + extra for the very next layer
        self.depth = depth  # how many layers ahead to look
        self.min_prob = min_prob  # skip candidates the (approximate) router gives less than this

    # Function: on_layer
    #
    # Params:
    #     layer (int): current MoE layer.
    #     routing: unused.
    #     residual (Tensor [tokens, H] | None): residual entering this layer's MoE block.
    #     decoding (bool): predictions are only made while decoding.
    #
    # Returns:
    #     list[(layer, expert)]: predicted experts for the next `depth` layers, nearest first.
    #
    # Description:
    #     Uses the last token's residual (the token being decoded) and drops the scores
    #     returned by `scored`.
    #
    # Usage:
    #     Called by Runtime.run_experts().
    def on_layer(self, layer, routing, residual, decoding):
        if not decoding or residual is None:
            return []
        return [k for k, _ in self.scored(layer, residual[-1])]

    # Function: scored
    #
    # Params:
    #     layer (int): current MoE layer.
    #     r (Tensor [H]): one residual-stream vector.
    #
    # Returns:
    #     list[((layer, expert), score)]: candidates, nearest layer first, each layer's
    #     experts in descending probability.
    #
    # Description:
    #     For each upcoming layer d = 1..depth (d = "ahead"):
    #         p^(d)  = softmax(W_router(L+d) @ RMSNorm_(L+d)(r))
    #         keep the top n experts, n = top_k + extra if d == 1 else top_k
    #         score  = p^(d)_e / d       (farther layers are less certain)
    #         keep only candidates with p^(d)_e >= min_prob   (the filter uses the raw p)
    #     All depths are scored in one batch with a single device->host sync.
    #
    # Usage:
    #     keys_and_scores = predictor.scored(layer, residual[-1])
    #     (used by CombinedPredictor-style callers that need the scores)
    def scored(self, layer, r) -> list:
        nxts = self.ctx.next_layers(layer, self.depth)
        if not nxts:
            return []
        probs = torch.stack([self.ctx.router_scores(l, r) for l in nxts])  # [depth, E]
        vals, idx = probs.topk(self.ctx.top_k + self.extra, dim=-1)
        vals, idx = torch.stack([vals, idx.float()]).cpu().tolist()  # one device->host sync
        out = []
        for i, nxt in enumerate(nxts):
            ahead = i + 1
            n = self.ctx.top_k + (self.extra if ahead == 1 else 0)
            # score = p / ahead: discount predictions for layers farther away
            out += [((nxt, int(e)), v / ahead) for e, v in zip(idx[i][:n], vals[i][:n])
                    if v >= self.min_prob]
        return out
