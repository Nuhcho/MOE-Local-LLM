"""Style-aware ("semantic") predictor: adapt how much to trust history to how the user writes.

`combined` trusts the request's routing history the same amount for everyone (profile decay
d = 0.9, weight λ = 0.5). But a user who stays on one topic keeps using the same experts, and
one who jumps between topics doesn't. This predictor estimates that per user and adapts:

  drift δ ∈ [0, 1]      how much the user switches topics (0 = never, 1 = every message)
  d = d_min + (d_max - d_min)(1 - δ)       profile memory while decoding
  λ = λ_max (1 - δ)                         weight of the profile against lookahead

δ is measured, without any extra model, from:
  * routing: Jensen-Shannon divergence between the expert distributions of the new user
    message and the previous one (or, for a first message, between chunks of the prompt).
    When the topic changes, the experts change.
  * text: word overlap and writing-style change between messages (style.py), plus a first
    guess from the first message's style before any routing is seen.
and averaged across the conversation, so one odd message doesn't flip the behaviour.

State kept across requests (a "session"): δ, the previous message's style and routing, and
the previous request's final profile (carried into the next one, weighted by 1 - drift).
Engine.reset_session() / ChatSession.clear() start over.

Math with worked examples: the vault note "Predictor Math", section 11.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .base import Predictor
from .style import char_drift, style_of, style_prior, text_drift

LN2 = math.log(2.0)


# Function: js_drift
# Params:
#     a (Tensor [E]), b (Tensor [E]): two expert distributions (each sums to 1).
# Returns:
#     float in [0, 1]: Jensen-Shannon divergence divided by ln 2.
# Description:
#     m = (a + b) / 2;  JS = ½ KL(a‖m) + ½ KL(b‖m);  KL(x‖m) = Σ_e x_e ln(x_e / m_e)
#     0 = identical distributions, 1 = no expert in common.
# Usage:
#     js_drift(torch.tensor([1., 0.]), torch.tensor([0., 1.]))   # 1.0
def js_drift(a: torch.Tensor, b: torch.Tensor) -> float:
    m = (a + b) / 2

    def kl(x):
        mask = x > 0
        return float((x[mask] * (x[mask] / m[mask]).log()).sum())

    return min(1.0, max(0.0, (0.5 * kl(a) + 0.5 * kl(b)) / LN2))


def _norm(v: torch.Tensor) -> torch.Tensor:
    return v / v.sum().clamp(min=1e-9)  # v / sum(v)


class SemanticPredictor(Predictor):
    name = "semantic"

    # Function: __init__
    # Params:
    #     depth (int): MoE layers ahead to predict.
    #     extra (int): extra candidates for the next layer (top_k + extra).
    #     min_prob (float): skip blended scores below this.
    #     chunk (int): prompt tokens per chunk when measuring drift inside one prompt.
    #     d_min, d_max (float): range of the decode profile decay d.
    #     lam_max (float): profile weight λ for a user who never switches topics.
    #     w_text (float): weight of text drift against routing drift (0 = routing only).
    #     ema (float): weight of each new drift observation in the running average.
    #     carry (float): weight of the previous request's profile in the next one.
    #     prior (float): drift assumed for a new user before any signal.
    #     warm_layers (int): MoE layers warmed from the profile after prefill.
    # Returns:
    #     None
    # Description:
    #     Defaults put a user with drift 0.5 near combined's fixed d = 0.9 and λ = 0.5.
    # Usage:
    #     make_predictor("semantic:w_text=0,lam_max=0.8")
    def __init__(self, depth: int = 1, extra: int = 0, min_prob: float = 0.0, chunk: int = 32,
                 d_min: float = 0.8, d_max: float = 0.97, lam_max: float = 1.0,
                 w_text: float = 0.25, ema: float = 0.5, carry: float = 0.5,
                 prior: float = 0.5, warm_layers: int = 4, fixed_drift: float = -1.0):
        self.depth, self.extra, self.min_prob, self.chunk = depth, extra, min_prob, chunk
        self.d_min, self.d_max, self.lam_max = d_min, d_max, lam_max
        self.w_text, self.ema, self.carry, self.prior = w_text, ema, carry, prior
        self.warm_layers = warm_layers
        self.fixed_drift = fixed_drift  # >= 0: use this δ everywhere (oracle / ablation runs)

    def bind(self, ctx) -> None:
        super().bind(ctx)
        self.reset_session()

    # Function: reset_session
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Forgets the user: drift estimate, previous message's style and routing, and the
    #     session profile. The next request is treated as a new user's first message.
    # Usage:
    #     engine.reset_session()
    def reset_session(self) -> None:
        self.drift: float | None = None  # running δ for this user; None before any request
        self.prev_style = None
        self.prev_tail: dict[int, torch.Tensor] = {}  # previous user message's routing
        self.prev_floor: dict[int, float] = {}  # its routing noise floor, per layer
        self.prev_emb: dict[int, torch.Tensor] = {}  # its mean hidden state at the probe layers
        self.prev_text: str | None = None
        self.session: dict[int, torch.Tensor] = {}  # previous request's final profile
        self.active = False  # a request has started since the last snapshot
        self.last: dict = {}  # what the last request measured (for reports and tests)
        self._start_request(None)

    # Function: params
    # Params:
    #     drift (float): topic drift δ in [0, 1].
    # Returns:
    #     (float, float): (d, λ) = (d_min + (d_max - d_min)(1 - δ), λ_max (1 - δ)).
    # Description:
    #     A focused user (δ near 0) gets a long profile memory and a strong profile weight;
    #     a topic-switcher (δ near 1) gets a short memory and mostly lookahead.
    # Usage:
    #     d, lam = pred.params(0.3)
    def params(self, drift: float) -> tuple[float, float]:
        return (self.d_min + (self.d_max - self.d_min) * (1 - drift),  # d
                self.lam_max * (1 - drift))  # λ

    def _start_request(self, prompt) -> None:
        self.prompt = prompt
        text = prompt.text if prompt is not None else None
        self.style = style_of(text) if text else None
        self.text_d = (text_drift(self.prev_style, self.style)
                       if self.style is not None and self.prev_style is not None else None)
        if self.fixed_drift >= 0:
            self.start_drift = self.fixed_drift
        elif self.drift is not None:
            self.start_drift = self.drift
        else:  # a new user: first guess from how the first message is written
            self.start_drift = style_prior(self.style, self.prior) if self.style else self.prior
        self.d, self.lam = self.params(self.start_drift)
        E = self.ctx.num_experts
        self.P = {l: torch.zeros(E) for l in self.ctx.moe_layers}
        self.tail: dict[int, torch.Tensor] = {}
        self.prompt_drifts: list[float] = []  # per layer: drift between prompt chunks
        self.turn_drifts: list[float] = []  # per layer: drift from the previous user message
        self.floor: dict[int, float] = {}  # per layer: JS between the message's even and odd tokens
        self.emb: dict[int, torch.Tensor] = {}  # probe layer -> mean hidden state of the message
        self.emb_floor: dict[int, float] = {}  # probe layer -> cosine distance, even vs odd tokens
        self.sig: dict[int, dict] = {}  # per layer: raw / session drifts (for the report)
        L = self.ctx.moe_layers
        self.probes = sorted({L[len(L) // 2], L[(3 * len(L)) // 4]})  # middle and 3/4 depth

    # Function: begin_request
    # Params:
    #     prompt (PromptInfo | None): prompt length, newest user message and its token count.
    # Returns:
    #     None
    # Description:
    #     Saves the previous request's final profile and message routing into the session,
    #     then starts a new request (text drift and the starting d, λ are set here).
    # Usage:
    #     Called by Runtime.begin_request().
    def begin_request(self, prompt=None) -> None:
        if self.active:
            self.session = {l: _norm(p) for l, p in self.P.items() if p.sum() > 0}
            self.prev_tail = dict(self.tail) or self.prev_tail
            self.prev_floor = dict(self.floor) or self.prev_floor
            self.prev_emb = dict(self.emb) or self.prev_emb
            if self.prompt is not None and self.prompt.text:
                self.prev_text = self.prompt.text
        self.active = True
        self._start_request(prompt)

    # Function: on_layer
    # Params:
    #     layer (int): current MoE layer.
    #     routing (Tensor [tokens, top_k], CPU): experts chosen at this layer.
    #     residual (Tensor [tokens, H] | None): residual entering this layer's MoE block.
    #     decoding (bool): False during prefill.
    # Returns:
    #     list[(layer, expert)]: predictions for the next `depth` MoE layers (decode only).
    # Description:
    #     Prefill: builds this layer's profile from the prompt and measures drift:
    #         q_j      = expert distribution of prompt chunk j (chunk tokens each), j = 1..m
    #         P_prompt = Σ_j ρ^(m-j) q_j / Σ_j ρ^(m-j),   ρ = 1 - δ_start   (recent chunks count more)
    #         tail     = expert distribution of the newest user message (last n_user tokens)
    #         prompt drift = mean_j js(q_j, q_j+1);  turn drift = js(previous tail, tail)
    #         P = P_prompt + carry (1 - drift) P_session          (then normalized)
    #     Decode: same as combined, with the adapted d and λ:
    #         P ← d P/ΣP + (1 - d) c/Σc;   s_e = p̂_e + λ P_e/ΣP;   prefetch the top k of s
    # Usage:
    #     Called by Runtime.run_experts().
    def on_layer(self, layer, routing, residual, decoding):
        E = self.ctx.num_experts
        if not decoding:
            self._prefill_layer(layer, routing.long().view(routing.shape[0], -1), E, residual)
            return []
        c = torch.bincount(routing.flatten(), minlength=E).float()
        P = self.P[layer]
        P.copy_(self.d * _norm(P) + (1 - self.d) * _norm(c))  # P ← d P/ΣP + (1 - d) c/Σc
        if residual is None:
            return []
        nxts = self.ctx.next_layers(layer, self.depth)
        if not nxts:
            return []
        gates = torch.stack([self.ctx.router_scores(l, residual[-1]) for l in nxts]).cpu()  # one sync
        keys = []
        for i, nxt in enumerate(nxts):
            score = gates[i] + self.lam * _norm(self.P[nxt])  # s = p̂ + λ P/ΣP
            n = self.ctx.top_k + (self.extra if i == 0 else 0)
            vals, idx = torch.topk(score, n)
            keys += [(nxt, e) for e, v in zip(idx.tolist(), vals.tolist()) if v >= self.min_prob]
        return keys

    def _prefill_layer(self, layer: int, routing: torch.Tensor, E: int, residual=None) -> None:
        n = routing.shape[0]
        onehot = torch.zeros(n, E).scatter_(1, routing, 1.0)  # [tokens, E] picks per token
        qs = [_norm(onehot[s:s + self.chunk].sum(0)) for s in range(0, n, self.chunk)]
        if len(qs) > 1:
            self.prompt_drifts.append(sum(js_drift(a, b) for a, b in zip(qs, qs[1:])) / (len(qs) - 1))
        rho = 1.0 - self.start_drift
        m = len(qs)
        weights = [rho ** (m - 1 - j) for j in range(m)]  # newest chunk has weight 1
        P = _norm(sum(w * q for w, q in zip(weights, qs)))
        s, e = self.prompt.span(n, self.chunk) if self.prompt is not None else (n - min(n, self.chunk), n)
        user = onehot[s:e]
        tail = _norm(user.sum(0))
        if e - s >= 4:  # sampling noise: two halves of the same message (even / odd tokens)
            self.floor[layer] = js_drift(_norm(user[0::2].sum(0)), _norm(user[1::2].sum(0)))
        if layer in self.probes and residual is not None and residual.shape[0] == n:
            h = residual[s:e].float()
            self.emb[layer] = h.mean(0).cpu()
            if e - s >= 4:
                self.emb_floor[layer] = 1 - float(F.cosine_similarity(h[0::2].mean(0), h[1::2].mean(0), dim=0))
        drift = self.start_drift
        if layer in self.prev_tail:
            drift = js_drift(self.prev_tail[layer], tail)
            self.turn_drifts.append(drift)
            self.sig[layer] = {"raw": drift, "floor": self.floor.get(layer),
                               "floor_prev": self.prev_floor.get(layer),
                               "sess": js_drift(self.session[layer], tail) if layer in self.session else None}
        if layer in self.session:
            same = 1 - (self.fixed_drift if self.fixed_drift >= 0 else drift)
            P = _norm(P + self.carry * same * self.session[layer])
        self.P[layer] = P
        self.tail[layer] = tail

    # Function: on_prefill_end
    # Params:
    #     none
    # Returns:
    #     list[(layer, expert)]: top-k profile experts of the first `warm_layers` MoE layers.
    # Description:
    #     Turns this prompt's measurements into one observation and updates the user's drift:
    #         route = mean turn drift (or mean prompt drift for a first message)
    #         obs   = (1 - w_text) route + w_text text_drift      (whichever exist)
    #         δ     ← (1 - ema) δ + ema obs        (first request: average of prior and obs)
    #     then sets the decode-time d and λ from δ.
    # Usage:
    #     Called by Runtime.end_prefill().
    # Function: _signals
    # Params:
    #     none
    # Returns:
    #     dict: every candidate drift signal of this request (None when not measurable), for
    #         bench/conversations.py's turns.csv:
    #           sig_route_raw / _deep     mean JS(previous message, this one), all / deep layers
    #           sig_floor / sig_floor_prev mean noise floor of this / the previous message
    #           sig_route_sess / _deep    mean JS(session profile, this message)
    #           sig_hid_<layer>           1 - cos(mean hidden state, previous message's)
    #           sig_hid_floor_<layer>     the same between this message's even and odd tokens
    #           sig_char                  character 3-gram drift of the texts
    #           sig_text_jacc             the word-overlap + style drift (text_drift)
    #           n_user                    tokens in this message
    # Usage:
    #     self.last.update(self._signals())
    def _signals(self) -> dict:
        def mean(vals):
            vals = [v for v in vals if v is not None]
            return sum(vals) / len(vals) if vals else None
        L = self.ctx.moe_layers
        deep = set(L[len(L) // 2 :])
        sig = self.sig
        out = {"sig_route_raw": mean(v["raw"] for v in sig.values()),
               "sig_route_raw_deep": mean(v["raw"] for l, v in sig.items() if l in deep),
               "sig_floor": mean(self.floor.values()) if self.floor else None,
               "sig_floor_prev": mean(v["floor_prev"] for v in sig.values()),
               "sig_route_sess": mean(v["sess"] for v in sig.values()),
               "sig_route_sess_deep": mean(v["sess"] for l, v in sig.items() if l in deep),
               "sig_text_jacc": self.text_d,
               "sig_char": (char_drift(self.prev_text, self.prompt.text)
                            if self.prev_text and self.prompt is not None and self.prompt.text else None)}
        for l in self.probes:
            out[f"sig_hid_{l}"] = (1 - float(F.cosine_similarity(self.prev_emb[l], self.emb[l], dim=0))
                                   if l in self.prev_emb and l in self.emb else None)
            out[f"sig_hid_floor_{l}"] = self.emb_floor.get(l)
        if self.prompt is not None:
            s, e = self.prompt.span(self.prompt.n_tokens, self.chunk)
            out["n_user"] = e - s
        return out

    def on_prefill_end(self):
        drifts = self.turn_drifts or self.prompt_drifts
        route = sum(drifts) / len(drifts) if drifts else None
        parts = [(1 - self.w_text, route), (self.w_text, self.text_d)]
        parts = [(w, v) for w, v in parts if v is not None]
        obs = sum(w * v for w, v in parts) / sum(w for w, _ in parts) if parts else None
        if self.fixed_drift >= 0 or obs is None:
            self.drift = self.start_drift
        elif self.drift is None:
            self.drift = 0.5 * self.start_drift + 0.5 * obs
        else:
            self.drift = (1 - self.ema) * self.drift + self.ema * obs  # δ ← (1 - ema) δ + ema obs
        self.d, self.lam = self.params(self.drift)
        self.last = {"route_drift": route, "text_drift": self.text_d, "observed": obs,
                     "drift": self.drift, "d": self.d, "lam": self.lam}
        self.last.update(self._signals())
        if self.style is not None:
            self.prev_style = self.style
        n = self.ctx.top_k
        return [(l, e) for l in self.ctx.moe_layers[: self.warm_layers]
                for e in self.P[l].topk(n).indices.tolist() if self.P[l].sum() > 0]
