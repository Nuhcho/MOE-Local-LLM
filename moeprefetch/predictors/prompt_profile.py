"""Per-request profile: the prompt's own routing predicts the answer's routing.

During prefill every prompt token is routed, which gives a picture of which
experts this particular request leans on (code, math, a language...). During
decoding we keep updating the profile with recent tokens, weighted more
heavily, and prefetch the top experts of the next layers.
"""

from __future__ import annotations

import torch

from .base import Predictor


class PromptProfilePredictor(Predictor):
    name = "prompt_profile"

    # Function: __init__
    #
    # Params:
    #     width (int | None): experts to prefetch per layer; None = the model's top_k.
    #     depth (int): how many upcoming MoE layers to predict.
    #     decay (float): weight kept by the existing profile at each decode step (0..1);
    #         lower = adapts faster to the tokens being generated.
    #     warm_layers (int): how many of the first MoE layers to prefetch after prefill.
    #
    # Returns:
    #     None
    #
    # Description:
    #     Builds a per-request usage profile of every layer's experts and predicts each
    #     layer's most-used experts.
    #
    # Usage:
    #     make_predictor("prompt_profile:depth=1,decay=0.8")
    #     CLI: --predictor "prompt_profile:width=6"
    def __init__(self, width: int | None = None, depth: int = 2, decay: float = 0.9,
                 warm_layers: int = 4):
        self.width = width
        self.depth = depth
        self.decay = decay  # weight kept by older decode tokens each step
        self.warm_layers = warm_layers

    # Function: bind
    #
    # Params:
    #     ctx (ModelContext): model info.
    #
    # Returns:
    #     None
    #
    # Description:
    #     Stores the context and allocates an empty profile.
    #
    # Usage:
    #     Called by load_offloaded_model.
    def bind(self, ctx) -> None:
        super().bind(ctx)
        self.begin_request()

    # Function: begin_request
    #
    # Params:
    #     none
    #
    # Returns:
    #     None
    #
    # Description:
    #     Resets the profile to zeros for every MoE layer: each request gets its own.
    #
    # Usage:
    #     Called by Runtime.begin_request() before each prompt.
    def begin_request(self) -> None:
        self.profile = {l: torch.zeros(self.ctx.num_experts) for l in self.ctx.moe_layers}

    # Function: on_layer
    #
    # Params:
    #     layer (int): current MoE layer.
    #     routing (Tensor [tokens, top_k]): experts chosen at this layer.
    #     residual: unused.
    #     decoding (bool): prefill only accumulates; decode updates and predicts.
    #
    # Returns:
    #     list[(layer, expert)]: the top `width` experts of each of the next `depth` layers.
    #
    # Description:
    #     Prefill:  P[layer][e] += c_e      (c_e = tokens routed to e at this layer)
    #     Decode (exponential moving average of normalized usage, decay = d):
    #         P[layer] = d * P / sum(P) + (1 - d) * c / sum(c)
    #     then predict argtop_width P[next] for each upcoming layer.
    #
    # Usage:
    #     Called by Runtime.run_experts().
    def on_layer(self, layer, routing, residual, decoding):
        counts = torch.bincount(routing.flatten().cpu(), minlength=self.ctx.num_experts).float()
        p = self.profile[layer]
        if not decoding:
            p += counts  # P += c
            return []
        # exponential moving average over normalized usage:
        #   P = decay * P / sum(P) + (1 - decay) * c / sum(c)
        p.copy_(self.decay * p / p.sum().clamp(min=1e-9) + (1 - self.decay) * counts / counts.sum())
        return self.top(layer, range(1, self.depth + 1))

    # Function: top
    #
    # Params:
    #     layer (int): current MoE layer.
    #     aheads (iterable[int]): offsets to predict, e.g. range(1, depth + 1).
    #
    # Returns:
    #     list[(layer, expert)]: for each offset, that layer's `width` highest-profile experts.
    #
    # Description:
    #     Stops at the last MoE layer.
    #
    # Usage:
    #     self.top(layer, range(1, 3))   # next two layers
    def top(self, layer, aheads) -> list:
        n = self.width or self.ctx.top_k
        keys = []
        for ahead in aheads:
            nxt = self.ctx.next_layer(layer, ahead)
            if nxt is None:
                break
            keys += [(nxt, e) for e in self.profile[nxt].topk(n).indices.tolist()]
        return keys

    # Function: on_prefill_end
    #
    # Params:
    #     none
    #
    # Returns:
    #     list[(layer, expert)]: the top experts of the first `warm_layers` MoE layers.
    #
    # Description:
    #     The first decode step starts at layer 0, which no on_layer call has predicted,
    #     so the prompt's profile is used to warm the first layers.
    #
    # Usage:
    #     Called by Runtime.end_prefill().
    def on_prefill_end(self):
        # The first decode step starts at the first layer: warm its experts now.
        n = self.width or self.ctx.top_k
        keys = []
        for layer in self.ctx.moe_layers[: self.warm_layers]:
            keys += [(layer, e) for e in self.profile[layer].topk(n).indices.tolist()]
        return keys
