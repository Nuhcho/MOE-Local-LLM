"""Lookahead gating, blended with the request's routing profile."""

from __future__ import annotations

import torch

from .base import Predictor
from .lookahead_gate import LookaheadGatePredictor
from .prompt_profile import PromptProfilePredictor


class CombinedPredictor(Predictor):
    name = "combined"

    # Function: __init__
    # Params:
    #     extra (int): prefetch top_k + extra experts for the very next layer.
    #     depth (int): how many upcoming MoE layers to predict.
    #     profile_weight (float): weight w of the request profile in the blended score.
    #     min_prob (float): drop candidates whose blended score is below this.
    # Returns:
    #     None
    # Description:
    #     Combines lookahead router probabilities (what the hidden state says now) with
    #     the request's routing profile (what this request has used so far).
    # Usage:
    #     make_predictor("combined:depth=2,profile_weight=0.3")
    #     CLI: --predictor combined   (the default for `generate`)
    def __init__(self, extra: int = 0, depth: int = 1, profile_weight: float = 0.5,
                 min_prob: float = 0.0):
        self.lookahead = LookaheadGatePredictor(extra=extra, depth=depth)
        self.profile = PromptProfilePredictor(depth=depth)
        self.profile_weight = profile_weight
        self.extra = extra
        self.depth = depth
        self.min_prob = min_prob  # skip candidates whose blended score is below this

    # Function: bind
    # Params:
    #     ctx (ModelContext): model info.
    # Returns:
    #     None
    # Description:
    #     Binds this predictor and both of its parts to the model.
    # Usage:
    #     Called by load_offloaded_model.
    def bind(self, ctx) -> None:
        super().bind(ctx)
        self.lookahead.bind(ctx)
        self.profile.bind(ctx)

    # Function: begin_request
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Resets the request profile.
    # Usage:
    #     Called by Runtime.begin_request().
    def begin_request(self, prompt=None) -> None:
        self.profile.begin_request(prompt)

    # Function: on_prefill_end
    # Params:
    #     none
    # Returns:
    #     list[(layer, expert)]: the profile's warm-up for the first layers.
    # Description:
    #     Same as PromptProfilePredictor.on_prefill_end.
    # Usage:
    #     Called by Runtime.end_prefill().
    def on_prefill_end(self):
        return self.profile.on_prefill_end()

    # Function: queue
    # Params:
    #     layer (int): current MoE layer.  residual (Tensor [tokens, H] | None).  decoding (bool).
    # Returns:
    #     Tensor [depth, E] float32 | None: lookahead probabilities of the next `depth` layers,
    #     still on the device; the runtime brings them to the host with the routing (one sync).
    # Description:
    #     g_n = softmax(W_router(n) @ RMSNorm_n(r)) for each upcoming layer n, r = last token.
    # Usage:
    #     Called by Runtime.run_experts() before the routing sync.
    def queue(self, layer, residual, decoding):
        nxts = self.ctx.next_layers(layer, self.depth)
        if not decoding or residual is None or not nxts:
            return None
        return torch.stack([self.ctx.router_scores(l, residual[-1]) for l in nxts])

    # Function: on_layer
    # Params:
    #     layer (int): current MoE layer.
    #     routing (Tensor [tokens, top_k]): experts chosen at this layer (updates the profile).
    #     residual (Tensor [tokens, H] | None): residual entering this layer's MoE block.
    #     decoding (bool): predictions are only made while decoding.
    #     queued (Tensor [depth, E] | None): host copy of queue()'s result (None: compute it here).
    # Returns:
    #     list[(layer, expert)]: predicted experts for the next `depth` layers, nearest first.
    # Description:
    #     For each upcoming layer n:
    #         g      = softmax(W_router(n) @ RMSNorm_n(r))      lookahead probabilities [E]
    #         prof   = P[n] / sum(P[n])                          normalized request profile [E]
    #         score  = g + w * prof                              (w = profile_weight)
    #         keep the top k experts by score (k = top_k + extra for the next layer, else
    #         top_k), dropping those with score < min_prob.
    #     The router scores arrive with the routing, in the runtime's one sync per layer.
    # Usage:
    #     Called by Runtime.run_experts().
    def on_layer(self, layer, routing, residual, decoding, queued=None):
        self.profile.on_layer(layer, routing, residual, decoding)
        if not decoding or residual is None:
            return []
        keys = []
        nxts = self.ctx.next_layers(layer, self.depth)
        if not nxts:
            return []
        gates = queued if queued is not None else self.queue(layer, residual, decoding).cpu()
        for i, nxt in enumerate(nxts):
            ahead = i + 1
            gate = gates[i]
            prof = self.profile.profile[nxt]
            prof = prof / prof.sum().clamp(min=1e-9)  # prof = P / sum(P)
            score = gate + self.profile_weight * prof  # score = g + w * prof
            n = self.ctx.top_k + (self.extra if ahead == 1 else 0)
            vals, idx = torch.topk(score, n)
            keys += [(nxt, e) for e, v in zip(idx.tolist(), vals.tolist()) if v >= self.min_prob]
        return keys
