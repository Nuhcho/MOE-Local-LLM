"""Style-aware ("semantic") predictor: adapt how much to trust history to how the user writes.

`combined` trusts the request's routing history the same amount for everyone. But a user who stays
on one topic keeps using the same experts, and one who jumps between topics doesn't. This predictor
estimates that per user and adapts:
  drift   how much the user switches topics (0 = never, 1 = every message)
  d       profile memory while decoding: d_min + (d_max - d_min) * (1 - drift)
  lam     weight of the profile against lookahead: lam_max * (1 - drift)

The drift is measured, without any extra model, from:
  * routing: Jensen-Shannon divergence between the expert distributions of the new user
    message and the previous one (or, for a first message, between chunks of the prompt).
    When the topic changes, the experts change.
  * text: word overlap and writing-style change between messages (style.py), plus a first
    guess from the first message's style before any routing is seen.
and averaged across the conversation, so one odd message doesn't flip the behaviour.

State kept across requests (a "session"): the drift, the previous message's style and routing, and
the previous request's final profile (carried into the next one, weighted by 1 - drift).
Engine.reset_session() / ChatSession.clear() start over.

Math with worked examples: the vault note "Predictor Math", section 11.
"""

from __future__ import annotations

import math

import torch

from .base import Predictor
from .style import style_of, style_prior, text_drift

LN2 = math.log(2.0)


# How different two expert distributions are (Jensen-Shannon): 0 = the same, 1 = nothing in common
def js_drift(a: torch.Tensor, b: torch.Tensor) -> float:
    average = (a + b) / 2

    def kl(x):
        mask = x > 0
        return float((x[mask] * (x[mask] / average[mask]).log()).sum())

    return min(1.0, max(0.0, (0.5 * kl(a) + 0.5 * kl(b)) / LN2))


# Scale to a sum of 1
def _norm(values: torch.Tensor) -> torch.Tensor:
    return values / values.sum().clamp(min=1e-9)


class SemanticPredictor(Predictor):
    name = "semantic"

    # The defaults put a user with drift 0.5 close to `combined`
    def __init__(self, depth: int = 1, extra: int = 0, min_prob: float = 0.0, chunk: int = 32,
                 d_min: float = 0.8, d_max: float = 0.97, lam_max: float = 1.0,
                 w_text: float = 0.25, ema: float = 0.5, carry: float = 0.5,
                 prior: float = 0.5, warm_layers: int = 4):
        # What to prefetch
        self.depth, self.extra, self.min_prob, self.chunk = depth, extra, min_prob, chunk

        # Range of the profile's memory (d) and of its weight (lam)
        self.d_min, self.d_max, self.lam_max = d_min, d_max, lam_max

        # How the drift is estimated
        self.w_text, self.ema, self.carry, self.prior = w_text, ema, carry, prior
        self.warm_layers = warm_layers

    def bind(self, ctx) -> None:
        super().bind(ctx)
        self.reset_session()

    # Forget the user: the next request counts as a new user's first message
    def reset_session(self) -> None:
        self.drift: float | None = None  # how much this user switches topics; None before any request
        self.prev_style = None
        self.prev_tail: dict[int, torch.Tensor] = {}  # previous user message's routing
        self.session: dict[int, torch.Tensor] = {}  # previous request's final profile
        self.active = False  # a request has started since the last snapshot
        self.last: dict = {}  # what the last request measured (for reports and tests)
        self._start_request(None)

    # Memory and weight of the profile: long and strong for a user who stays on one topic
    def params(self, drift: float) -> tuple[float, float]:
        memory = self.d_min + (self.d_max - self.d_min) * (1 - drift)
        weight = self.lam_max * (1 - drift)
        return memory, weight

    # Reset what belongs to one request
    def _start_request(self, prompt) -> None:
        self.prompt = prompt
        text = prompt.text if prompt is not None else None
        self.style = style_of(text) if text else None
        self.text_change = (text_drift(self.prev_style, self.style)
                            if self.style is not None and self.prev_style is not None else None)

        if self.drift is not None:
            self.start_drift = self.drift
        else:  # new user: guess from how the first message is written
            self.start_drift = style_prior(self.style, self.prior) if self.style else self.prior
        self.d, self.lam = self.params(self.start_drift)

        E = self.ctx.num_experts
        self.profile = {layer: torch.zeros(E) for layer in self.ctx.moe_layers}
        self.tail: dict[int, torch.Tensor] = {}
        self.prompt_drifts: list[float] = []  # per layer: drift between prompt chunks
        self.turn_drifts: list[float] = []  # per layer: drift from the previous user message

    # Keep the last request's profile and routing, then start a new one
    def begin_request(self, prompt=None) -> None:
        if self.active:
            self.session = {layer: _norm(profile) for layer, profile in self.profile.items() if profile.sum() > 0}
            self.prev_tail = dict(self.tail) or self.prev_tail
        self.active = True
        self._start_request(prompt)

    # The lookahead's probabilities for each upcoming layer
    def queue(self, layer, residual, decoding):
        next_layers = self.ctx.next_layers(layer, self.depth)
        if not decoding or residual is None or not next_layers:
            return None
        return torch.stack([self.ctx.router_scores(next_layer, residual[-1]) for next_layer in next_layers])

    # Prefill: build the profile and measure drift. Decode: like `combined`, with this user's settings.
    def on_layer(self, layer, routing, residual, decoding, queued=None):
        E = self.ctx.num_experts
        if not decoding:
            self._prefill_layer(layer, routing.long().view(routing.shape[0], -1), E)
            return []
        counts = torch.bincount(routing.flatten(), minlength=E).float()
        profile = self.profile[layer]
        profile.copy_(self.d * _norm(profile) + (1 - self.d) * _norm(counts))
        if residual is None:
            return []

        next_layers = self.ctx.next_layers(layer, self.depth)
        if not next_layers:
            return []

        gates = queued if queued is not None else self.queue(layer, residual, decoding).cpu()
        keys = []
        for index, next_layer in enumerate(next_layers):
            score = gates[index] + self.lam * _norm(self.profile[next_layer])
            num_guesses = self.ctx.top_k + (self.extra if index == 0 else 0)
            values, experts = torch.topk(score, num_guesses)
            keys += [(next_layer, expert) for expert, value in zip(experts.tolist(), values.tolist())
                     if value >= self.min_prob]
        return keys

    # Build one layer's profile from the prompt, and measure how much the topic changed
    def _prefill_layer(self, layer: int, routing: torch.Tensor, E: int) -> None:
        num_tokens = routing.shape[0]
        onehot = torch.zeros(num_tokens, E).scatter_(1, routing, 1.0)  # (tokens, E)

        # Which experts each part of the prompt used, and how much that changes
        chunks = [_norm(onehot[start:start + self.chunk].sum(0)) for start in range(0, num_tokens, self.chunk)]
        if len(chunks) > 1:
            changes = [js_drift(before, after) for before, after in zip(chunks, chunks[1:])]
            self.prompt_drifts.append(sum(changes) / (len(chunks) - 1))

        # Newer chunks count more
        keep = 1.0 - self.start_drift
        num_chunks = len(chunks)
        weights = [keep ** (num_chunks - 1 - index) for index in range(num_chunks)]
        profile = _norm(sum(weight * chunk for weight, chunk in zip(weights, chunks)))

        # Compare the newest message with the one before
        num_user_tokens = (self.prompt.n_user_tokens if self.prompt is not None else None) or self.chunk
        tail = _norm(onehot[-min(num_tokens, num_user_tokens):].sum(0))
        drift = self.start_drift
        if layer in self.prev_tail:
            drift = js_drift(self.prev_tail[layer], tail)
            self.turn_drifts.append(drift)

        # Carry over some of the last request's profile
        if layer in self.session:
            profile = _norm(profile + self.carry * (1 - drift) * self.session[layer])

        self.profile[layer] = profile
        self.tail[layer] = tail

    # Update the user's drift with what this prompt showed, and set the decode settings from it
    def on_prefill_end(self):
        drifts = self.turn_drifts or self.prompt_drifts
        route_drift = sum(drifts) / len(drifts) if drifts else None

        # Average of the routing and text drift, if there are any
        parts = [(1 - self.w_text, route_drift), (self.w_text, self.text_change)]
        parts = [(weight, value) for weight, value in parts if value is not None]
        observed = (sum(weight * value for weight, value in parts) / sum(weight for weight, _ in parts)
                    if parts else None)

        if observed is None:
            self.drift = self.start_drift
        elif self.drift is None:
            self.drift = 0.5 * self.start_drift + 0.5 * observed
        else:
            self.drift = (1 - self.ema) * self.drift + self.ema * observed
        self.d, self.lam = self.params(self.drift)
        self.last = {"route_drift": route_drift, "text_drift": self.text_change, "observed": observed,
                     "drift": self.drift, "d": self.d, "lam": self.lam}

        if self.style is not None:
            self.prev_style = self.style
        top_k = self.ctx.top_k
        return [(layer, expert) for layer in self.ctx.moe_layers[: self.warm_layers]
                for expert in self.profile[layer].topk(top_k).indices.tolist() if self.profile[layer].sum() > 0]
