"""SemanticPredictor: drift math, style features, session behaviour, and the Engine hook."""

import pytest
import torch

from moeprefetch.predictors import ModelContext, PromptInfo, make_predictor
from moeprefetch.predictors.semantic import SemanticPredictor, js_drift
from moeprefetch.predictors.style import style_of, style_prior, text_drift

from .test_smoke import add_tokenizer
from .conftest import make_tiny

E, K, LAYERS = 8, 2, [0, 1, 2]


def test_js_drift_bounds():
    a, b = torch.tensor([0.5, 0.5, 0, 0]), torch.tensor([0, 0, 0.5, 0.5])
    assert js_drift(a, a) == pytest.approx(0.0)
    assert js_drift(a, b) == pytest.approx(1.0)
    c = torch.tensor([0.25, 0.25, 0.25, 0.25])
    assert 0 < js_drift(a, c) < 1 and js_drift(a, c) == pytest.approx(js_drift(c, a))


def test_style_features():
    code = style_of("```python\ndef f(x):\n    return x * 2\n```")
    assert code.code == 1.0 and code.question == 0.0
    q = style_of("What is a cache? Why is it fast? How big is it?")
    assert q.question == 1.0 and q.code == 0.0
    assert "cache" in q.words and "what" not in q.words  # stopwords dropped
    assert style_of("¿Cuál es el río más largo?").non_ascii > 0
    assert style_of("").length == 0.0


def test_text_drift_and_prior():
    question = style_of("How do I sort a list of numbers in Python quickly?")
    same = style_of("How do I sort a list of numbers in Python quickly?")
    near = style_of("Can Python sort that list of numbers in reverse order?")
    unrelated = style_of("Write me a short poem about autumn leaves falling.")
    assert text_drift(question, same) == pytest.approx(0.0)
    assert text_drift(question, near) < text_drift(question, unrelated)
    assert style_prior(style_of("def f():\n    return 1")) < 0.5 < style_prior(style_of("Why? How? Really?"))
    assert 0.2 <= style_prior(style_of("x")) <= 0.8


def test_params_range():
    predictor = SemanticPredictor(d_min=0.8, d_max=0.97, lam_max=1.0)
    assert predictor.params(0.0) == pytest.approx((0.97, 1.0))
    assert predictor.params(1.0) == pytest.approx((0.8, 0.0))
    assert predictor.params(0.5) == pytest.approx((0.885, 0.5))  # close to combined's d=0.9, λ=0.5


def ctx():
    return ModelContext(LAYERS, E, K, "softmax_topk", routers={}, norms={})


def turn(predictor, experts, text, n_tokens=40):
    """One request whose prompt routes every token of every layer to `experts`."""
    predictor.begin_request(PromptInfo(n_tokens, text, n_tokens))
    routing = torch.tensor([experts] * n_tokens)
    for layer in LAYERS:
        assert predictor.on_layer(layer, routing, None, decoding=False) == []
    return predictor.on_prefill_end()


def run_user(experts_per_turn, texts):
    predictor = SemanticPredictor()
    predictor.bind(ctx())
    for experts, text in zip(experts_per_turn, texts):
        warmup = turn(predictor, experts, text)
    return predictor, warmup


FOCUSED_TEXT = ["How do I sort a list in Python?", "Can I sort that Python list in reverse?",
                "How do I sort a Python list of tuples by the second item?"]
SWITCH_TEXT = ["How do I sort a list in Python?", "Write a poem about the ocean at night.",
               "¿Cuál es la capital de Australia?"]


def test_focused_user_gets_long_memory_switcher_short():
    focused, warmup = run_user([[0, 1]] * 3, FOCUSED_TEXT)
    switcher, _ = run_user([[0, 1], [2, 3], [4, 5]], SWITCH_TEXT)
    assert focused.last["route_drift"] == pytest.approx(0.0)
    assert switcher.last["route_drift"] == pytest.approx(1.0)
    assert focused.drift < 0.35 < 0.65 < switcher.drift
    assert focused.d > switcher.d and focused.lam > switcher.lam
    assert {expert for _, expert in warmup} == {0, 1}  # warm-up comes from the profile


def test_session_profile_carries_over_and_reset_forgets():
    predictor, _ = run_user([[0, 1]], FOCUSED_TEXT[:1])
    turn(predictor, [0, 1], FOCUSED_TEXT[1])
    assert set(predictor.session) == set(LAYERS)  # previous request's profile kept
    assert predictor.session[0][0] == pytest.approx(0.5)
    predictor.reset_session()
    assert predictor.drift is None and predictor.session == {} and predictor.prev_style is None
    turn(predictor, [2, 3], "Hello there")
    assert predictor.last["route_drift"] is None or predictor.last["route_drift"] == pytest.approx(0.0)


def test_prompt_chunks_measure_drift_inside_one_prompt():
    predictor = SemanticPredictor(chunk=8)
    predictor.bind(ctx())
    predictor.begin_request(PromptInfo(32, None, None))
    routing = torch.tensor([[0, 1]] * 16 + [[2, 3]] * 16)  # topic switch half way
    for layer in LAYERS:
        predictor.on_layer(layer, routing, None, decoding=False)
    predictor.on_prefill_end()
    assert predictor.last["route_drift"] == pytest.approx(1 / 3)  # 1 switch among 3 chunk pairs
    assert predictor.profile[0][2] > predictor.profile[0][0]  # recent chunks weigh more


def test_engine_passes_user_text_and_resets(tmp_path):
    from moeprefetch.generate import Engine

    _, store = make_tiny("qwen2_moe", tmp_path)
    add_tokenizer(store)
    engine = Engine(store, device="cpu", predictor="semantic", workers=2)
    try:
        predictor = engine.runtime.predictor
        engine.generate_ids(engine.encode("w10 w11 w12 w13", chat=False), 3, user_text="w12 w13")
        assert predictor.prompt.text == "w12 w13" and predictor.prompt.n_user_tokens == 2
        assert predictor.prompt.n_tokens == engine.encode("w10 w11 w12 w13", chat=False).shape[1]
        assert predictor.drift is not None
        engine.reset_session()
        assert predictor.drift is None
    finally:
        engine.close()


def test_make_predictor_params():
    predictor = make_predictor("semantic:w_text=0.0,lam_max=0.8,chunk=16")
    assert isinstance(predictor, SemanticPredictor)
    assert predictor.w_text == 0.0
    assert predictor.lam_max == 0.8
    assert predictor.chunk == 16
