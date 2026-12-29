"""Reading a prompt: all experts of a layer in a few kernels, through a small staging area."""

import random

import pytest
import torch
import torch.nn.functional as F
from transformers.activations import ACT2FN

from moeprefetch import cache as cache_module
from moeprefetch import generate, nf4_kernel
from moeprefetch.convert import convert
from moeprefetch.generate import Engine
from moeprefetch.quant import NF4, nf4_quantize
from moeprefetch.store import StoreLayout

from . import conftest
from .conftest import CONFIGS, make_tiny
from .faults import check_cache, check_table, interrupt_at, limit_vram, slow_copies, slow_reads
from .test_equivalence import DEVICES
from .test_kv_reuse import _ask, _words
from .test_quant import NEEDS_FUSED
from .test_qwen4_step import _config as qwen4_config
from .test_smoke import add_tokenizer

NAMES = sorted(CONFIGS) + ["qwen4_moe"]
LOOKAHEAD = "lookahead:depth=1,min_prob=0,extra=0"


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    out = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(conftest.EXTRA_CONFIGS, "qwen4_moe", qwen4_config)
        for name in NAMES:
            root = tmp_path_factory.mktemp(name)
            _, out[name, "fp32"] = make_tiny(name, root)
            out[name, "nf4"] = root / "nf4"
            convert(str(root / "hf"), root / "nf4", dtype="bfloat16", quant="nf4", log=lambda *_: None)
            add_tokenizer(out[name, "fp32"])
            add_tokenizer(out[name, "nf4"])
    return out


def _engine(store, **kwargs):
    options = dict(device="cuda", device_slots=5, host_slots=10_000, workers=2, predictor="none")
    return Engine(store, **{**options, **kwargs})


# ---- the kernels ----

# Against unpacking each expert and F.linear. Expert 0 gets exactly `busy` tokens, to hit the job sizes.
@NEEDS_FUSED
@pytest.mark.parametrize("H,I,group", [(32, 16, 64), (32, 48, 32), (96, 34, 32), (128, 64, 64), (2048, 512, 64), (2048, 1408, 64)])
@pytest.mark.parametrize("num_tokens,busy", [(2, 1), (16, 16), (64, 64), (65, 65), (300, 129)])
def test_matches_the_unpacked_path(H, I, group, num_tokens, busy):
    torch.manual_seed(num_tokens)
    num_experts, top_k = 8, 3
    layout = StoreLayout(model_type="qwen2_moe", record_bytes=0, hidden=H, intermediate=I, num_experts=num_experts,
                         moe_layers=[0], dtype="bfloat16", quant="nf4", group_size=group)
    weights = [torch.randn(3 * I * H) * 0.05 for _ in range(num_experts)]
    records = []
    for weight in weights:
        codes, absmax = nf4_quantize(weight, group)
        records.append(torch.cat([codes.view(torch.uint8).flatten(), absmax.view(torch.uint8).flatten()]).cuda())
    levels = NF4.cuda()

    scores = torch.rand(num_tokens, num_experts)
    scores[:, 0] = (torch.arange(num_tokens) < busy) * 2.0
    scores[:, 7] = -1  # never used
    ids = scores.topk(top_k).indices
    routing = torch.rand(num_tokens, top_k, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(num_tokens, H, device="cuda", dtype=torch.bfloat16)

    decoder = nf4_kernel.BatchDecoder(layout, levels)
    assert decoder.supports(layout, ACT2FN["silu"], x)
    decoder.begin(x, ids, routing)
    order = ids.unique().tolist()
    random.Random(0).shuffle(order)  # the order they arrive in must not matter
    for expert in order:
        decoder.run([(expert, records[expert].data_ptr())])
    got = decoder.finish()

    want = torch.zeros_like(x)
    for expert in range(num_experts):
        tokens, ranks = torch.where(ids.cuda() == expert)
        if not len(tokens):
            continue
        half = 3 * I * H // 2
        weight = torch.empty(3 * I * H, device="cuda", dtype=torch.bfloat16)
        nf4_kernel.dequantize_into(records[expert][:half], records[expert][half:].view(torch.float32), levels,
                                   weight, group)
        gate, up = F.linear(x[tokens], weight[: 2 * I * H].view(2 * I, H)).chunk(2, -1)
        y = F.linear(F.silu(gate) * up, weight[2 * I * H :].view(H, I)) * routing[tokens, ranks, None]
        want.index_add_(0, tokens, y)
    assert (got.float() - want.float()).abs().max() <= 0.02 * want.float().abs().max()


# ---- in the model ----

@NEEDS_FUSED
@pytest.mark.parametrize("name", NAMES)
def test_close_to_the_exact_path(stores, name):
    fused, exact = _engine(stores[name, "nf4"]), _engine(stores[name, "nf4"])
    exact.runtime.nf4_batch = False
    for length in (2, 3, 17, 60, 200):
        got = _ask(fused, _words(length, length), 1, reuse=False)[1]
        want = _ask(exact, _words(length, length), 1, reuse=False)[1]
        assert (got - want).abs().max() < 0.05 * want.abs().max(), length
    fused.close()
    exact.close()


# Where the experts come from must not change a single bit: disk, RAM or VRAM, however tight
@NEEDS_FUSED
@pytest.mark.parametrize("predictor", ["none", LOOKAHEAD, "combined"])
@pytest.mark.parametrize("name", ["qwen2_moe", "qwen4_moe"])
def test_same_bits_for_every_budget(stores, name, predictor, monkeypatch):
    prompts = [_words(50, 1), _words(3, 2), _words(200, 3)]
    results = []
    for device_slots, host_slots, staging in [(2, 0, None), (5, 0, None), (5, 10_000, None), (5, 10_000, 1),
                                              (3, 10_000, 4000), (1000, 10_000, None)]:
        monkeypatch.setattr(cache_module, "STAGING_BYTES", staging or 128 * 2**20)
        engine = _engine(stores[name, "nf4"], device_slots=device_slots, host_slots=host_slots, predictor=predictor)
        results.append([_ask(engine, prompt, 1, reuse=False)[1] for prompt in prompts + prompts])
        # Once decoding has filled the RAM tier, prompts go through the staging area
        _ask(engine, prompts[0], 4, reuse=False)
        results.append([_ask(engine, prompt, 1, reuse=False)[1] for prompt in prompts + prompts])
        assert (engine.cache.staging is not None) == (host_slots > 0 and device_slots < 1000)
        check_cache(engine.cache)
        engine.close()
    for other in results[1:]:
        assert all(torch.equal(a, b) for a, b in zip(results[0], other))


# A prompt leaves the experts in VRAM alone
@NEEDS_FUSED
def test_prompt_keeps_the_vram_tier(stores):
    engine = _engine(stores["qwen2_moe", "nf4"])
    _ask(engine, _words(20, 0), 6, reuse=False)
    before = dict(engine.cache.dev_lru)
    copies = engine.metrics.host_hits
    _ask(engine, _words(200, 1), 1, reuse=False)
    assert dict(engine.cache.dev_lru) == before
    assert engine.metrics.host_hits > copies
    check_table(engine.cache)
    engine.close()


# ---- long prompts in pieces ----

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("piece", [1, 7, 64])
def test_pieces_give_the_same_answer(stores, name, device, piece, monkeypatch):
    engine = _engine(stores[name, "fp32"], device=device)
    ids = torch.tensor([_words(65, 0)], device=engine.device)
    want = engine.generate_ids(ids, 8, stop_at_eos=False)
    monkeypatch.setattr(generate, "PROMPT_PIECE", piece)
    assert engine.generate_ids(ids, 8, stop_at_eos=False) == want
    assert engine.generate_ids(ids, 8, stop_at_eos=False, reuse=True) == want
    longer = torch.tensor([ids[0].tolist() + want + _words(20, 1)], device=engine.device)
    fresh = engine.generate_ids(longer, 8, stop_at_eos=False, reuse=True)
    assert engine.reused_tokens == 72
    assert fresh == engine.generate_ids(longer, 8, stop_at_eos=False)
    engine.close()


# ---- races and failures ----

@NEEDS_FUSED
@pytest.mark.parametrize("name", ["qwen2_moe", "qwen4_moe"])
@pytest.mark.parametrize("seed", range(4))
def test_slow_copies_and_reads(stores, name, seed, monkeypatch):
    monkeypatch.setattr(cache_module, "STAGING_BYTES", 8000)  # a few experts at a time
    engine = _engine(stores[name, "nf4"], predictor=LOOKAHEAD)
    prompts = [_words(90, 1), _words(40, 2)]
    want = [_ask(engine, prompt, 8, reuse=False) for prompt in prompts]
    engine.close()

    engine = _engine(stores[name, "nf4"], predictor=LOOKAHEAD)
    slow_reads(engine.cache, seed)
    slow_copies(engine.cache, seed)
    for _ in range(2):
        for prompt, expected in zip(prompts, want):
            got = _ask(engine, prompt, 8, reuse=False)
            assert got[0] == expected[0] and torch.equal(got[1], expected[1])
    check_table(engine.cache)
    engine.close()


@NEEDS_FUSED
@pytest.mark.parametrize("name", ["qwen2_moe", "qwen4_moe"])
def test_ctrl_c_while_reading(stores, name):
    files = ("cache.py", "moe_block.py", "nf4_kernel.py")
    engine = _engine(stores[name, "nf4"])
    prompt = _words(120, 0)
    _ask(engine, prompt, 4, reuse=False)
    want = _ask(engine, prompt, 1, reuse=False)
    with interrupt_at(-1, files) as state:
        _ask(engine, prompt, 1, reuse=False)
    total = state["lines"]
    rng = random.Random(0)
    for _ in range(15):
        with interrupt_at(rng.randrange(1, total), files) as state:
            with pytest.raises(KeyboardInterrupt):
                _ask(engine, prompt, 1, reuse=False)
        check_cache(engine.cache)
        assert torch.equal(_ask(engine, prompt, 1, reuse=False)[1], want[1]), state
    engine.close()


@NEEDS_FUSED
def test_no_vram_for_the_staging_area(stores):
    engine = _engine(stores["qwen2_moe", "nf4"])
    prompt = _words(700, 0)
    _ask(engine, prompt[:20], 4, reuse=False)
    want = _ask(engine, prompt, 1, reuse=False)
    engine.cache.staging = None
    try:
        limit_vram()
        with pytest.raises(torch.OutOfMemoryError):
            _ask(engine, prompt, 1, reuse=False)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    check_cache(engine.cache)
    assert torch.equal(_ask(engine, prompt, 1, reuse=False)[1], want[1])
    engine.close()


# The staging area alone, with the GPU kept busy so that every wait matters
@NEEDS_FUSED
@pytest.mark.parametrize("slow", ["copies", "compute"])
def test_staging_waits_for_both_sides(stores, slow, monkeypatch):
    engine = _engine(stores["qwen2_moe", "nf4"], device_slots=2)
    _ask(engine, _words(20, 0), 4, reuse=False)
    cache = engine.cache
    payload = cache.layout.payload_bytes
    monkeypatch.setattr(cache_module, "STAGING_BYTES", 4 * payload)  # two halves of two experts
    if slow == "copies":
        slow_copies(cache, 0, chance=1.0)
    busy = torch.rand(3000, 3000, device="cuda")

    experts = list(range(cache.layout.num_experts))
    for layer in cache.layout.moe_layers:
        seen = {}
        for batch in cache.stream_layer(layer, experts):
            if slow == "compute":
                for _ in range(4):
                    torch.mm(busy, busy)
            for expert, address in batch:
                if (layer, expert) in cache.dev_lru:
                    record = cache.dev_buf[cache.dev_lru[layer, expert]]
                else:
                    side_and_place = (address - cache.staging.data_ptr()) // cache.staging.stride(1)
                    record = cache.staging.view(-1, cache.staging.shape[-1])[side_and_place]
                seen[expert] = record.view(torch.uint8)[:payload].clone()
        for expert in experts:
            row = cache.host_buf[cache.host_lru[layer, expert]][:payload]
            assert torch.equal(seen[expert].cpu(), row), (layer, expert)
    engine.close()
