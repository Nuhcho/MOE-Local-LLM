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

    # Defaults favour precision: every wrong guess costs a read (see CLAUDE.md benchmarks).
    # Function: __init__
    # Params:
    #     extra (int): prefetch top_k + extra experts for the very next layer (more recall,
    #         more reads). Deeper layers always get top_k.
    #     depth (int): how many upcoming MoE layers to predict.
    #     min_prob (float): drop candidates whose router probability is below this.
    # Returns:
    #     None
    # Description:
    #     Predicts upcoming layers by running their routers on the current residual
    #     (see ModelContext.router_scores).
    # Usage:
    #     make_predictor("lookahead:depth=2,extra=1,min_prob=0.05")
    #     CLI: --predictor "lookahead:extra=0,depth=2,min_prob=0.05"
    def __init__(self, extra: int = 0, depth: int = 2, min_prob: float = 0.05):
        self.extra = extra  # prefetch top_k + extra for the very next layer
        self.depth = depth  # how many layers ahead to look
        self.min_prob = min_prob  # skip candidates the (approximate) router gives less than this

    # Function: bind
    # Params:
    #     ctx (ModelContext): the model's layers, routers and norms (weights already loaded).
    # Returns:
    #     None
    # Description:
    #     With min_prob = 0 only the ranking matters, so for every layer it stacks the folded
    #     routers W' = W · diag(g) of the next `depth` layers into one [depth·E, H] matrix
    #     (ModelContext.folded_router): a guess is then one matmul and one top-k. A layer
    #     whose norms can't be folded keeps the full router_scores path.
    # Usage:
    #     Done for you by load_offloaded_model.
    def bind(self, ctx) -> None:
        super().bind(ctx)
        self.folded = {}  # layer -> [depth·E, H] folded routers of the layers after it
        if self.min_prob > 0:
            return  # the filter needs real probabilities
        for layer in ctx.moe_layers:
            ws = [ctx.folded_router(n) for n in ctx.next_layers(layer, self.depth)]
            if ws and all(w is not None for w in ws):
                self.folded[layer] = torch.cat(ws)

    # Function: queue
    # Params:
    #     layer (int): current MoE layer.
    #     residual (Tensor [tokens, H] | None): residual entering this layer's MoE block.
    #     decoding (bool): predictions are only made while decoding.
    # Returns:
    #     Tensor | None, still on the device (no sync):
    #         folded path:  int64 [depth, n]     expert ids, best first
    #         full path:    float32 [2, depth, n]  (probabilities, expert ids)
    #     with n = top_k + extra; None when there's nothing to predict.
    # Description:
    #     Uses the last token's residual r (the token being decoded):
    #         folded:  top-n of W' @ r, per upcoming layer        (2 launches)
    #         full:    top-n of softmax(W_router @ RMSNorm(r))    (the exact probabilities)
    #     Both rank experts the same way. The runtime copies the result to the host together
    #     with the layer's routing, in its one sync.
    # Usage:
    #     Called by Runtime.run_experts() before the routing sync.
    def queue(self, layer, residual, decoding):
        if not decoding or residual is None:
            return None
        n = self.ctx.top_k + self.extra
        W = self.folded.get(layer)
        if W is not None:
            scores = F.linear(residual[-1], W).view(-1, self.ctx.num_experts)  # [depth, E] = W' @ r
            return scores.topk(n, dim=-1).indices
        nxts = self.ctx.next_layers(layer, self.depth)
        if not nxts:
            return None
        probs = torch.stack([self.ctx.router_scores(l, residual[-1]) for l in nxts])  # [depth, E]
        vals, idx = probs.topk(n, dim=-1)
        return torch.stack([vals, idx.float()])

    # Function: on_layer
    # Params:
    #     layer (int): current MoE layer.
    #     routing: unused.
    #     residual (Tensor [tokens, H] | None): residual entering this layer's MoE block.
    #     decoding (bool): predictions are only made while decoding.
    #     queued (Tensor | None): host copy of queue()'s result; None means run queue() here
    #         and sync for it (callers outside the runtime, tests).
    # Returns:
    #     list[(layer, expert)]: predicted experts for the next `depth` layers, nearest first.
    # Description:
    #     Pure Python once `queued` is given: reads the guess, keeps top_k + extra for the
    #     next layer and top_k for deeper ones, and drops candidates below min_prob.
    # Usage:
    #     Called by Runtime.run_experts().
    def on_layer(self, layer, routing, residual, decoding, queued=None):
        if queued is None:
            queued = self.queue(layer, residual, decoding)
            if queued is None:
                return []
            queued = queued.cpu()
        return [k for k, _ in self._read(layer, queued)]

    # Function: scored
    # Params:
    #     layer (int): current MoE layer.
    #     r (Tensor [H]): one residual-stream vector.
    # Returns:
    #     list[((layer, expert), score)]: candidates, nearest layer first, each layer's
    #     experts in descending probability.
    # Description:
    #     For each upcoming layer d = 1..depth (d = "ahead"):
    #         p^(d)  = softmax(W_router(L+d) @ RMSNorm_(L+d)(r))
    #         keep the top n experts, n = top_k + extra if d == 1 else top_k
    #         score  = p^(d)_e / d       (farther layers are less certain)
    #         keep only candidates with p^(d)_e >= min_prob   (the filter uses the raw p)
    #     Always the full path (real probabilities), with its own device->host sync.
    # Usage:
    #     keys_and_scores = predictor.scored(layer, residual[-1])
    def scored(self, layer, r) -> list:
        nxts = self.ctx.next_layers(layer, self.depth)
        if not nxts:
            return []
        probs = torch.stack([self.ctx.router_scores(l, r) for l in nxts])  # [depth, E]
        vals, idx = probs.topk(self.ctx.top_k + self.extra, dim=-1)
        return self._read(layer, torch.stack([vals, idx.float()]).cpu())

    # Function: _read
    # Params:
    #     layer (int): current MoE layer.
    #     q (Tensor, CPU): int64 [depth, n] ids, or float32 [2, depth, n] (probabilities, ids).
    # Returns:
    #     list[((layer, expert), score | None)]: score = p / ahead, None for the folded path.
    # Description:
    #     Turns a guess into keys: n = top_k + extra for the next layer, top_k beyond, and
    #     p >= min_prob when probabilities are known (the folded path only runs at min_prob 0).
    # Usage:
    #     self._read(layer, queued)
    def _read(self, layer, q) -> list:
        if q.dim() == 2:
            idx, vals = q.tolist(), None
        else:
            vals, idx = q.tolist()
        out = []
        for i, nxt in enumerate(self.ctx.next_layers(layer, self.depth)):
            ahead = i + 1
            n = self.ctx.top_k + (self.extra if ahead == 1 else 0)
            for j in range(n):
                if vals is None:
                    out.append(((nxt, int(idx[i][j])), None))
                elif vals[i][j] >= self.min_prob:
                    out.append(((nxt, int(idx[i][j])), vals[i][j] / ahead))  # discount farther layers
        return out
