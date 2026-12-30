"""Qwen4's decode step: one CUDA graph per token, with the same logits as the plain forward.

On the real model the logits can differ from a forward with a growing cache by rounding, because
PyTorch's attention sums in another order when the KV buffer has unused space at the end. With
the same buffer they are equal, which is what test_same_logits_with_the_same_buffer checks.
"""

import random

import pytest
import torch

from moeprefetch import qwen4_step
from moeprefetch.convert import convert
from moeprefetch.generate import Engine
from moeprefetch.qwen4_step import FixedState, NGramLookup, Qwen4Step

from . import conftest
from .faults import check_cache, interrupt_at, limit_vram
from .test_quant import NEEDS_FUSED
from .test_smoke import add_tokenizer

LOOKAHEAD = "lookahead:depth=1,min_prob=0,extra=0"
DEEP = "lookahead:depth=2,min_prob=0,extra=1"


# Two layers of each attention type, and an indexer that drops text after 64 tokens
def _config():
    config = conftest._qwen4_config()
    config.layer_types = ["linear_attention"] * 2 + ["indexed_attention"] * 2
    config.indexer_budget = 64
    return config


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    root = tmp_path_factory.mktemp("qwen4")
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(conftest.EXTRA_CONFIGS, "qwen4_moe", _config)
        _, fp32 = conftest.make_tiny("qwen4_moe", root)
    convert(str(root / "hf"), root / "nf4", dtype="bfloat16", quant="nf4", log=lambda *_: None)
    add_tokenizer(fp32)
    add_tokenizer(root / "nf4")
    return {"fp32": fp32, "nf4": root / "nf4"}


def _ids(length):
    return torch.randint(3, 128, (1, length), generator=torch.Generator().manual_seed(length))


def _engine(store, **kwargs):
    options = dict(device="cuda", predictor="none", device_slots=5, host_slots=10_000, workers=2)
    return Engine(store, **{**options, **kwargs})


def _run(engine, length, steps=20):
    kept, original = [], engine.decode_logits

    def keep(*args):
        out = original(*args)
        kept.append(out.clone())  # the graph reuses its output buffer
        return out

    engine.decode_logits = keep
    try:
        tokens = engine.generate_ids(_ids(length).to(engine.device), steps, stop_at_eos=False)
    finally:
        engine.decode_logits = original
    return tokens, torch.cat(kept)


# Lengths: the shortest prompts, around the indexer's limit, and across a growth of the buffers
@NEEDS_FUSED
@pytest.mark.parametrize("predictor", ["none", LOOKAHEAD, DEEP, "combined", LOOKAHEAD + ",stage=3"])
@pytest.mark.parametrize("name,host_slots", [("nf4", 10_000), ("nf4", 0), ("fp32", 0)])
def test_same_logits_as_the_plain_forward(stores, name, host_slots, predictor, monkeypatch):
    monkeypatch.setattr(qwen4_step, "CHUNK", 128)
    step = _engine(stores[name], predictor=predictor, host_slots=host_slots)
    plain = _engine(stores[name], predictor=predictor, host_slots=host_slots)
    plain._step = False
    for length in (1, 2, 5, 63, 120, 300, 30):
        got, want = _run(step, length, 12), _run(plain, length, 12)
        assert got[0] == want[0] and torch.equal(got[1], want[1]), length
    assert isinstance(step._step, Qwen4Step)
    one_graph = host_slots > 0 and predictor != "combined"
    assert (step._step.captures > 0) == one_graph
    # The layer before the n-gram layer is its own graph, so the CPU can read the rows meanwhile
    assert (step._step.front_graph is not None) == one_graph and step._step.split == 1
    check_cache(step.cache)
    step.close()
    plain.close()


@NEEDS_FUSED
def test_every_expert_in_vram(stores):
    step, plain = _engine(stores["nf4"], device_slots=32), _engine(stores["nf4"], device_slots=32)
    plain._step = False
    got, want = _run(step, 20), _run(plain, 20)
    assert step.cache.all_on_device() and step._step.captures == 1
    assert got[0] == want[0] and torch.equal(got[1], want[1])
    step.close()
    plain.close()


# The graph is kept between requests, and only made again when the buffers grow
@NEEDS_FUSED
def test_graph_survives_new_requests(stores, monkeypatch):
    monkeypatch.setattr(qwen4_step, "CHUNK", 128)
    engine = _engine(stores["nf4"])
    first = _run(engine, 20)
    for _ in range(3):
        _run(engine, 40)
    again = _run(engine, 20)
    assert engine._step.captures == 1
    assert first[0] == again[0] and torch.equal(first[1], again[1])
    _run(engine, 200)
    assert engine._step.captures == 2
    engine.close()


# The model's own forward can go on with a cache the step has taken over
@NEEDS_FUSED
@torch.inference_mode()
def test_same_logits_with_the_same_buffer(stores):
    engine = _engine(stores["nf4"])
    ids = _ids(90).cuda()
    results = []
    for use_step in (True, False):
        kv = engine.new_kv()
        engine.runtime.begin_request()
        engine.model(input_ids=ids[:, :70], past_key_values=kv, use_cache=True)
        engine.runtime.end_prefill()
        if not use_step:
            FixedState(engine.config).adopt(kv)
        logits = []
        for t in range(70, 90):
            if use_step:
                out = engine.decode_logits(ids[:, t], kv)
            else:
                out = engine.model(input_ids=ids[:, t : t + 1], past_key_values=kv, use_cache=True).logits[:, -1]
            logits.append(out.clone())
        results.append(torch.cat(logits))
    assert torch.equal(*results)
    engine.close()


def test_ngram_lookup_matches_transformers(stores):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding

    config = _config()
    config.vocab_size = 248_320  # big ids, so the 64-bit math wraps around
    config.ngram_vocab_size_base = 10_007
    embedding = Qwen4MoeTextNGramEmbedding(config, config.ple_embed_dim, 1, 0)
    embedding.ngram_embedding = torch.nn.Identity()
    embedding.ngram_embedding.weight = torch.empty(0)
    lookup = NGramLookup.__new__(NGramLookup)
    lookup.eos, lookup.heads = embedding.eos_token_id, embedding.heads_per_ngram
    lookup.multipliers = embedding.layer_multipliers.tolist()
    lookup.sizes, lookup.offsets = embedding.head_vocab_sizes, embedding.head_offsets

    rng = random.Random(0)
    for _ in range(300):
        tokens = [lookup.eos if rng.random() < 0.3 else rng.randrange(config.vocab_size) for _ in range(3)]
        shifted = [embedding._shift_right_ignore_eos(torch.tensor([tokens]), s) for s in range(3)]
        want, mixed = [], shifted[0] * embedding.layer_multipliers[0]
        for s in (1, 2):
            mixed = mixed ^ (shifted[s] * embedding.layer_multipliers[s])
            heads = slice((s - 1) * lookup.heads, s * lookup.heads)
            sizes, offsets = embedding.ngram_heads_vocab_sizes[heads], embedding.ngram_heads_offsets[heads]
            want += (torch.remainder(mixed[0, -1], sizes) + offsets).tolist()
        assert lookup.row_ids(tokens[:2], tokens[2]) == want


@NEEDS_FUSED
@pytest.mark.parametrize("switch", ["MOE_NO_QWEN4_STEP", "MOE_NO_GRAPHS"])
def test_can_be_turned_off(stores, switch, monkeypatch):
    engine = _engine(stores["nf4"])
    want = _run(engine, 20)[0]
    engine.close()
    monkeypatch.setenv(switch, "1")
    engine = _engine(stores["nf4"])
    assert _run(engine, 20)[0] == want
    assert engine._step is False
    engine.close()


# ---- things going wrong ----

@NEEDS_FUSED
@pytest.mark.parametrize("predictor", ["none", LOOKAHEAD])
def test_ctrl_c_on_any_line(stores, predictor):
    files = ("cache.py", "moe_block.py", "decode_step.py", "qwen4_step.py")
    engine = _engine(stores["nf4"], predictor=predictor)
    want = _run(engine, 20)
    engine._step.close()
    engine._step = None  # count the recording too
    with interrupt_at(-1, files) as state:
        _run(engine, 20)
    total = state["lines"]

    rng = random.Random(0)
    for _ in range(12):
        with interrupt_at(rng.randrange(1, total), files) as state:
            try:
                _run(engine, 20)
            except KeyboardInterrupt:
                pass
        if state["hit"]:
            check_cache(engine.cache)
        got = _run(engine, 20)
        assert got[0] == want[0] and torch.equal(got[1], want[1]), state
    engine.close()


@NEEDS_FUSED
@pytest.mark.parametrize("after", [1, 2])  # the first token runs without a graph, the second records it
def test_out_of_vram_while_decoding(stores, after):
    engine = _engine(stores["nf4"])
    want = _run(engine, 20)
    engine.close()
    engine = _engine(stores["nf4"])
    count = 0

    def on_token(_):
        nonlocal count
        count += 1
        if count == after:
            limit_vram()

    try:
        with pytest.raises(torch.OutOfMemoryError):
            engine.generate_ids(_ids(20).cuda(), 20, stop_at_eos=False, on_token=on_token)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    check_cache(engine.cache)
    got = _run(engine, 20)
    assert got[0] == want[0] and torch.equal(got[1], want[1])
    engine.close()
