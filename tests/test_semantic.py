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
    a = style_of("How do I sort a list of numbers in Python quickly?")
    same = style_of("How do I sort a list of numbers in Python quickly?")
    near = style_of("Can Python sort that list of numbers in reverse order?")
    far = style_of("Write me a short poem about autumn leaves falling.")
    assert text_drift(a, same) == pytest.approx(0.0)
    assert text_drift(a, near) < text_drift(a, far)
    assert style_prior(style_of("def f():\n    return 1")) < 0.5 < style_prior(style_of("Why? How? Really?"))
    assert 0.2 <= style_prior(style_of("x")) <= 0.8


def test_params_range():
    p = SemanticPredictor(d_min=0.8, d_max=0.97, lam_max=1.0)
    assert p.params(0.0) == pytest.approx((0.97, 1.0))
    assert p.params(1.0) == pytest.approx((0.8, 0.0))
    assert p.params(0.5) == pytest.approx((0.885, 0.5))  # close to combined's d=0.9, λ=0.5


def ctx():
    return ModelContext(LAYERS, E, K, "softmax_topk", routers={}, norms={})


def turn(pred, experts, text, n_tokens=40):
    """One request whose prompt routes every token of every layer to `experts`."""
    pred.begin_request(PromptInfo(n_tokens, text, n_tokens))
    routing = torch.tensor([experts] * n_tokens)
    for layer in LAYERS:
        assert pred.on_layer(layer, routing, None, decoding=False) == []
    return pred.on_prefill_end()


def run_user(experts_per_turn, texts):
    pred = SemanticPredictor()
    pred.bind(ctx())
    for experts, text in zip(experts_per_turn, texts):
        warm = turn(pred, experts, text)
    return pred, warm


FOCUSED_TEXT = ["How do I sort a list in Python?", "Can I sort that Python list in reverse?",
                "How do I sort a Python list of tuples by the second item?"]
SWITCH_TEXT = ["How do I sort a list in Python?", "Write a poem about the ocean at night.",
               "¿Cuál es la capital de Australia?"]


def test_focused_user_gets_long_memory_switcher_short():
    focused, warm = run_user([[0, 1]] * 3, FOCUSED_TEXT)
    switcher, _ = run_user([[0, 1], [2, 3], [4, 5]], SWITCH_TEXT)
    assert focused.last["route_drift"] == pytest.approx(0.0)
    assert switcher.last["route_drift"] == pytest.approx(1.0)
    assert focused.drift < 0.35 < 0.65 < switcher.drift
    assert focused.d > switcher.d and focused.lam > switcher.lam
    assert {e for _, e in warm} == {0, 1}  # warm-up comes from the profile


def test_session_profile_carries_over_and_reset_forgets():
    pred, _ = run_user([[0, 1]], FOCUSED_TEXT[:1])
    turn(pred, [0, 1], FOCUSED_TEXT[1])
    assert set(pred.session) == set(LAYERS)  # previous request's profile kept
    assert pred.session[0][0] == pytest.approx(0.5)
    pred.reset_session()
    assert pred.drift is None and pred.session == {} and pred.prev_style is None
    turn(pred, [2, 3], "Hello there")
    assert pred.last["route_drift"] is None or pred.last["route_drift"] == pytest.approx(0.0)


def test_prompt_chunks_measure_drift_inside_one_prompt():
    pred = SemanticPredictor(chunk=8)
    pred.bind(ctx())
    pred.begin_request(PromptInfo(32, None, None))
    routing = torch.tensor([[0, 1]] * 16 + [[2, 3]] * 16)  # topic switch half way
    for layer in LAYERS:
        pred.on_layer(layer, routing, None, decoding=False)
    pred.on_prefill_end()
    assert pred.last["route_drift"] == pytest.approx(1 / 3)  # 1 switch among 3 chunk pairs
    assert pred.P[0][2] > pred.P[0][0]  # recent chunks weigh more


def test_engine_passes_user_text_and_resets(tmp_path):
    from moeprefetch.generate import Engine

    _, store = make_tiny("qwen2_moe", tmp_path)
    add_tokenizer(store)
    engine = Engine(store, device="cpu", predictor="semantic", workers=2)
    try:
        pred = engine.runtime.predictor
        engine.generate_ids(engine.encode("w10 w11 w12 w13", chat=False), 3, user_text="w12 w13")
        assert pred.prompt.text == "w12 w13" and pred.prompt.n_user_tokens == 2
        assert pred.prompt.n_tokens == engine.encode("w10 w11 w12 w13", chat=False).shape[1]
        assert pred.drift is not None
        engine.reset_session()
        assert pred.drift is None
    finally:
        engine.close()


def test_make_predictor_params():
    p = make_predictor("semantic:w_text=0.0,lam_max=0.8,chunk=16")
    assert isinstance(p, SemanticPredictor) and p.w_text == 0.0 and p.lam_max == 0.8 and p.chunk == 16


def test_prompt_span_prefers_exact_user_span():
    p = PromptInfo(42, "Can I sort it in reverse order?", 8, (32, 40))
    assert p.span(42, 32) == (32, 40)
    assert PromptInfo(42, "x", 8).span(42, 32) == (34, 42)  # fallback: last n_user tokens
    assert PromptInfo(10, None, None).span(10, 32) == (0, 10)
    assert PromptInfo(42, "x", 8, (40, 99)).span(42, 32) == (40, 42)  # clipped to the prompt


def test_user_token_span_finds_the_newest_message():
    from transformers import AutoTokenizer

    from moeprefetch.chat import user_token_span

    try:
        tok = AutoTokenizer.from_pretrained("gpt2")
    except Exception:
        pytest.skip("gpt2 tokenizer not cached")
    text = "User: sort a list\nAssistant: use sorted\nUser: sort a list\nAssistant:"
    ids = tok(text).input_ids
    s, e = user_token_span(tok, text, ids, "sort a list")
    assert tok.decode(ids[s:e]).strip().startswith("sort a list") and tok.decode(ids[e:]).strip() == "Assistant:"
    assert s > len(tok("User: sort a list\nAssistant: use sorted\n").input_ids) - 2  # the last occurrence
    assert user_token_span(tok, text, ids, "not in the prompt") is None
    assert user_token_span(tok, text, ids[:-1], "sort a list") is None  # ids don't match the text


def test_signals_logged_and_fixed_drift():
    pred = SemanticPredictor(fixed_drift=1.0)
    pred.bind(ctx())
    turn(pred, [0, 1], "How do I sort a list in Python?")
    turn(pred, [0, 1], "Can I sort that Python list in reverse?")
    assert pred.drift == 1.0 and pred.lam == 0.0  # pinned, whatever was measured
    assert "sig_route_raw" not in pred.last  # diagnostics wait for idle (off the critical path)
    pred.idle()
    last = pred.last
    assert last["sig_route_raw"] == pytest.approx(0.0) and last["sig_char"] is not None
    assert {"sig_floor", "sig_route_sess", "n_user"} <= set(last)


def test_drift_analysis_auc():
    from bench.drift_analysis import analyse, auc

    assert auc([0.9, 0.8], [0.1, 0.85]) == 0.75 and auc([], [1.0]) is None
    rows = [{"switch": s, "set": st, "sig_route_raw": v, "sig_floor": "0.1", "sig_floor_prev": "0.1"}
            for s, st, v in [("True", "tune", "0.9"), ("False", "tune", "0.2"),
                             ("True", "holdout", "0.7"), ("False", "holdout", "0.8")]]
    table = {d["signal"]: d for d in analyse(rows)}
    assert table["route_raw"]["auc_tune"] == 1.0 and table["route_raw"]["auc_holdout"] == 0.0
    assert table["route_minus_floor"]["auc_all"] == table["route_raw"]["auc_all"]


def test_stem_unifies_word_forms():
    from moeprefetch.predictors.style import content_terms, stem

    assert stem("making") == stem("makes") == stem("make") == stem("made")
    assert stem("berries") == stem("berry") and stem("running") == stem("run") and stem("boxes") == "box"
    assert [t[0] for t in content_terms("How do I cook the rice?")] == ["cook", stem("rice")]


def test_term_drift_soft_overlap():
    from moeprefetch.predictors.semantic import term_drift, term_vectors

    torch.manual_seed(0)
    h = torch.randn(10, 16)
    h[6] = h[1] + 0.01 * torch.randn(16)  # token 6 means almost the same as token 1
    a = term_vectors(h, (("rice", (1,)), ("cook", (2, 3))))
    b = term_vectors(h, (("risotto", (6,)), ("cook", (8,))))
    c = term_vectors(h, (("tax", (4,)), ("file", (5,))))
    assert a[0] == ["rice", "cook"] and a[1].shape == (2, 16)
    assert float(term_drift(a, a)) == pytest.approx(0.0, abs=1e-6)
    assert float(term_drift(a, b)) < 0.05  # equal stem + near-identical vector
    assert float(term_drift(a, b)) < float(term_drift(a, c))
    assert term_drift(a, term_vectors(h, ())) is None


def test_user_tokens_maps_terms_to_tokens():
    from transformers import AutoTokenizer

    from moeprefetch.chat import user_tokens

    try:
        tok = AutoTokenizer.from_pretrained("gpt2")
    except Exception:
        pytest.skip("gpt2 tokenizer not cached")
    text = "User: hi\nAssistant: hello\nUser: Cooking mushrooms with rice\nAssistant:"
    ids = tok(text).input_ids
    (s, e), terms = user_tokens(tok, text, ids, "Cooking mushrooms with rice")
    assert [t for t, _ in terms] == ["cook", "mushroom", "ric"]
    for st, pos in terms:
        assert all(s <= p < e for p in pos)
    assert tok.decode([ids[p] for p in dict(terms)["mushroom"]]).strip() == "mushrooms"


def test_signal_option_and_background_idle():
    from moeprefetch.moe_block import Runtime

    pred = make_predictor("semantic:signal=terms,lo=0.1,hi=0.3")
    assert pred.signal == "terms" and pred.lo == 0.1
    with pytest.raises(ValueError):
        SemanticPredictor(signal="vibes")
    pred.bind(ctx())
    turn(pred, [0, 1], "first message about rice")
    rt = Runtime.__new__(Runtime)  # only the idle machinery
    rt.predictor = pred
    rt.idle()  # background thread
    assert rt.wait_idle() >= 0 and pred.active is False and pred.session
    rt.idle(background=False)  # nothing left to do: no-op
