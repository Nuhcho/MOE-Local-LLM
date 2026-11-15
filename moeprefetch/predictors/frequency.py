"""Global popularity: prefetch the next layer's historically most-used experts."""

from __future__ import annotations

import torch

from .base import Predictor


class FrequencyPredictor(Predictor):
    name = "frequency"

    # Function: __init__
    #
    # Params:
    #     width (int | None): experts to prefetch per layer; None = the model's top_k.
    #
    # Returns:
    #     None
    #
    # Description:
    #     Predicts that the next layer will use the experts it has used most often so far
    #     (over all requests, prefill included).
    #
    # Usage:
    #     make_predictor("frequency")  or  make_predictor("frequency:width=6")
    #     CLI: --predictor frequency:width=6
    def __init__(self, width: int | None = None):
        self.width = width  # experts per layer to prefetch; default top_k

    # Function: bind
    #
    # Params:
    #     ctx (ModelContext): model info.
    #
    # Returns:
    #     None
    #
    # Description:
    #     Allocates one usage counter per expert per MoE layer, all starting at zero.
    #
    # Usage:
    #     Called by load_offloaded_model.
    def bind(self, ctx) -> None:
        super().bind(ctx)
        self.counts = {l: torch.zeros(ctx.num_experts) for l in ctx.moe_layers}

    # Function: on_layer
    #
    # Params:
    #     layer (int): current MoE layer.
    #     routing (Tensor [tokens, top_k]): experts chosen at this layer.
    #     residual: unused.
    #     decoding (bool): predictions are only made while decoding.
    #
    # Returns:
    #     list[(layer, expert)]: the next layer's `width` most-used experts.
    #
    # Description:
    #     count[layer][e] += number of tokens routed to e at this layer, then
    #     prediction = argtop_width_e count[next_layer][e].
    #
    # Usage:
    #     Called by Runtime.run_experts().
    def on_layer(self, layer, routing, residual, decoding):
        # count[layer][e] += #tokens routed to expert e
        self.counts[layer] += torch.bincount(routing.flatten().cpu(), minlength=self.ctx.num_experts)
        nxt = self.ctx.next_layer(layer)
        if not decoding or nxt is None:
            return []
        n = self.width or self.ctx.top_k
        return [(nxt, e) for e in self.counts[nxt].topk(n).indices.tolist()]
