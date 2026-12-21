"""Predictor interface.

A predictor sees every MoE layer as it runs and returns expert keys
(layer, expert) to prefetch, highest priority first. The runtime has
already queued the current layer's own experts before asking, so
predictors only need to look ahead (later layers, later tokens).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

Key = tuple[int, int]


@dataclass
class PromptInfo:
    """What a predictor may know about a request's text, given to Predictor.begin_request.

    Predictors otherwise only see routing. Chat front-ends re-send the whole conversation
    each turn, so `text` is just the newest user message and `n_user_tokens` says how many
    of the prompt's last tokens it covers (roughly; chat templates add a few tokens).
    """

    n_tokens: int  # prompt length in tokens (the whole prefill)
    text: str | None = None  # the newest user message, if the caller knows it
    n_user_tokens: int | None = None  # tokens of `text`, i.e. the tail of the prompt


@dataclass
class ModelContext:
    """What predictors may know about the model: layer order, expert counts, routers and norms.

    Built once by `load_offloaded_model` and handed to every predictor through `Predictor.bind`.
    """

    moe_layers: list[int]
    num_experts: int
    top_k: int
    routing: str  # "softmax_topk" | "topk_softmax"
    routers: dict[int, torch.Tensor]  # layer -> router weight [E, H]
    norms: dict[int, nn.Module]  # layer -> norm applied to the residual before that layer's router

    # Function: next_layer
    # Params:
    #     layer (int): the current MoE layer index (must be in `moe_layers`).
    #     ahead (int): how many MoE layers to skip forward; 1 = the very next MoE layer.
    # Returns:
    #     int | None: the MoE layer `ahead` steps after `layer`, or None past the last layer.
    # Description:
    #     Steps through `moe_layers`, not raw layer numbers, so dense layers in between
    #     (e.g. Qwen2-MoE's `mlp_only_layers`) are skipped automatically.
    #     With i = position of `layer` in moe_layers: result = moe_layers[i + ahead].
    # Usage:
    #     ctx.next_layer(5)      # -> 6 when every layer is MoE
    #     ctx.next_layer(5, 2)   # -> 7
    def next_layer(self, layer: int, ahead: int = 1) -> int | None:
        i = self.moe_layers.index(layer)
        return self.moe_layers[i + ahead] if i + ahead < len(self.moe_layers) else None

    # Function: next_layers
    # Params:
    #     layer (int): the current MoE layer index.
    #     depth (int): how many upcoming MoE layers to return.
    # Returns:
    #     list[int]: up to `depth` MoE layers after `layer` (fewer near the end of the model),
    #     i.e. [next_layer(layer, 1), ..., next_layer(layer, depth)].
    # Description:
    #     With i = position of `layer` in moe_layers: result = moe_layers[i+1 : i+1+depth].
    # Usage:
    #     for ahead, nxt in enumerate(ctx.next_layers(layer, self.depth), start=1): ...
    def next_layers(self, layer: int, depth: int) -> list[int]:
        i = self.moe_layers.index(layer)
        return self.moe_layers[i + 1: i + 1 + depth]

    # Function: router_scores
    # Params:
    #     layer (int): the MoE layer whose router to run.
    #     residual (Tensor [H]): a residual-stream state, normally from an *earlier* layer.
    # Returns:
    #     Tensor [E] float32: approximate router probabilities of `layer` for that state.
    # Description:
    #     Runs `layer`'s norm and router on a residual it wasn't computed for. Because the
    #     residual stream changes slowly between layers, this predicts the layer's routing.
    #         x      = RMSNorm_layer(r)              = r / sqrt(mean(r^2) + eps) * g
    #         logits = W_router @ x                  (W_router: [E, H])
    #         p_e    = exp(logits_e) / sum_j exp(logits_j)    (softmax)
    #     Always a full softmax, even for "topk_softmax" models: only the ranking and a rough
    #     confidence are needed.
    # Usage:
    #     probs = ctx.router_scores(nxt, residual[-1])   # last token's residual
    #     vals, idx = probs.topk(ctx.top_k)
    def router_scores(self, layer: int, residual: torch.Tensor) -> torch.Tensor:
        # Add a batch dimension: [H] -> [1, H], then normalize for this layer.
        x = self.norms[layer](residual.unsqueeze(0))
        # The router maps [1, H] -> [1, E]: one raw score per expert.  logits = x @ W^T
        logits = torch.nn.functional.linear(x, self.routers[layer])
        # Use float32 for softmax and remove the single-token batch dimension.
        logits = logits.float()[0]  # [E]
        # p_e = exp(logits_e) / sum_j exp(logits_j)
        return torch.softmax(logits, dim=-1)

    # Function: folded_router
    # Params:
    #     layer (int): the MoE layer whose router to fold.
    # Returns:
    #     Tensor [E, H] | None: W' = W_router · diag(g), in the router's dtype and device;
    #     None if the layer's norm isn't a plain RMSNorm (x / rms(x) * g).
    # Description:
    #     For ranking experts the norm reduces to its weight g:
    #         W_router @ RMSNorm(r) = (1 / rms(r)) · (W' @ r)
    #     1 / rms(r) is one positive number for every expert, and softmax keeps the order,
    #     so top-k(W' @ r) picks the same experts as top-k(router_scores(layer, r)), up to
    #     rounding of near-ties. W'[e, j] = W[e, j] · g[j], computed in float32.
    # Usage:
    #     W = ctx.folded_router(nxt)   # once, at bind;  then  (W @ r).topk(k)
    def folded_router(self, layer: int) -> torch.Tensor | None:
        norm, W = self.norms[layer], self.routers[layer]
        g = getattr(norm, "weight", None)
        if not type(norm).__name__.endswith("RMSNorm") or g is None or g.shape != W.shape[1:]:
            return None
        return (W.float() * g.float()).to(W.dtype)  # g broadcasts over the rows


class Predictor:
    """Base class: subclass it, override the hooks you need, register it in predictors/__init__.py."""

    name = "none"

    # Function: bind
    # Params:
    #     ctx (ModelContext): the model's layer list, expert count, routers and norms.
    # Returns:
    #     None
    # Description:
    #     Called once after the model is loaded. Subclasses that keep per-layer state
    #     (counts, profiles) allocate it here; call super().bind(ctx) first.
    # Usage:
    #     Done for you by load_offloaded_model; call it yourself only in tests.
    def bind(self, ctx: ModelContext) -> None:
        self.ctx = ctx

    # Function: begin_request
    # Params:
    #     prompt (PromptInfo | None): the request's length and newest user message, if known.
    # Returns:
    #     None
    # Description:
    #     Called before each prompt's prefill. Reset any per-request state here.
    # Usage:
    #     Called by Runtime.begin_request(); don't call directly.
    def begin_request(self, prompt: PromptInfo | None = None) -> None:
        pass

    # Function: reset_session
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     A new conversation (or user) starts: forget state kept across requests. Most
    #     predictors keep none; SemanticPredictor forgets the user's topic-drift estimate.
    # Usage:
    #     Called by Runtime.reset_session() (Engine.reset_session, ChatSession.clear).
    def reset_session(self) -> None:
        pass

    # Function: queue
    # Params:
    #     layer (int): the MoE layer that is running now.
    #     residual (Tensor [tokens, H] | None): residual stream entering this layer's MoE block.
    #     decoding (bool): False during prefill, True while generating tokens.
    # Returns:
    #     Tensor | None: GPU work whose result on_layer needs, or None for no GPU work.
    # Description:
    #     Called before the runtime's one device->host sync per layer. Queue device work here
    #     and return its result tensor WITHOUT reading it on the host: the runtime copies it
    #     together with the layer's routing in one copy, and passes the host copy (same shape
    #     and dtype) to on_layer as `queued`. That saves a second sync per layer.
    # Usage:
    #     Called by Runtime.run_experts(); override it in a subclass.
    def queue(self, layer: int, residual: torch.Tensor | None, decoding: bool) -> torch.Tensor | None:
        return None

    # Function: on_layer
    # Params:
    #     layer (int): the MoE layer that is running now.
    #     routing (Tensor [tokens, top_k], CPU): expert ids the router chose at `layer`.
    #     residual (Tensor [tokens, H] | None): residual stream entering this layer's MoE
    #         block (before the norm); None if the hook didn't capture it.
    #     decoding (bool): False during prefill, True while generating tokens.
    #     queued (Tensor, CPU, keyword): the host copy of what queue() returned. Passed only
    #         when queue() returned a tensor, so subclasses that don't override queue() can
    #         leave it out of their signature.
    # Returns:
    #     list[(layer, expert)]: experts to prefetch, highest priority first.
    # Description:
    #     The main hook, called once per MoE layer per forward pass, after the current
    #     layer's experts are already queued. Return predictions for *later* layers.
    # Usage:
    #     Called by Runtime.run_experts(); override it in a subclass.
    def on_layer(self, layer: int, routing: torch.Tensor, residual: torch.Tensor | None,
                 decoding: bool) -> list[Key]:
        return []

    # Function: on_prefill_end
    # Params:
    #     none
    # Returns:
    #     list[(layer, expert)]: experts to prefetch before the first decode step.
    # Description:
    #     Called once after the prompt has been processed. The first decode token starts
    #     at layer 0 again, so this is the chance to warm the first layers.
    # Usage:
    #     Called by Runtime.end_prefill(); override it in a subclass.
    def on_prefill_end(self) -> list[Key]:
        return []


class NonePredictor(Predictor):
    """Baseline: no lookahead; experts load when the router picks them."""
