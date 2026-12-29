"""Unlucky timing: slow or failing reads, late copies, and stopping at any moment."""

import random
import time

import pytest
import torch

from moeprefetch.cache import ExpertCache
from moeprefetch.generate import Engine
from moeprefetch.store import ExpertStore

from .conftest import make_tiny
from .faults import check_cache, interrupt_at, slow_copies, slow_reads
from .test_quant import NEEDS_FUSED
from .test_smoke import add_tokenizer
from .test_syncfree import _store

IDS = torch.randint(3, 128, (1, 10), generator=torch.Generator().manual_seed(0))
LOOKAHEAD = "lookahead:depth=1,min_prob=0,extra=0"
DEEP = "lookahead:depth=2,min_prob=0,extra=1"
STEPS = 24


@pytest.fixture(scope="module")
def nf4(tmp_path_factory):
    return _store("qwen2_moe", tmp_path_factory.mktemp("nf4"))


# fp32 is exact in any order, so timing can't change a single bit
@pytest.fixture(scope="module")
def fp32(tmp_path_factory):
    _, store = make_tiny("qwen2_moe", tmp_path_factory.mktemp("fp32"))
    add_tokenizer(store)
    return store


def _run(engine, steps=STEPS, on_token=None):
    return engine.generate_ids(IDS.to(engine.device), steps, stop_at_eos=False, on_token=on_token)


# Tokens and logits of one request
def _logits(engine):
    kept, original = [], engine.decode_logits

    def keep(*args):
        out = original(*args)
        kept.append(out.clone())  # the graph reuses its output buffer
        return out

    engine.decode_logits = keep
    try:
        tokens = _run(engine)
    finally:
        engine.decode_logits = original
    return tokens, torch.cat(kept)


# ---- slow reads and copies ----

@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("predictor", ["none", LOOKAHEAD, DEEP, "combined"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=NEEDS_FUSED)])
def test_slow_disk_never_changes_the_logits(fp32, device, predictor, seed):
    options = dict(device=device, predictor=predictor, device_slots=4, workers=3)
    calm = Engine(fp32, host_slots=0, **options)
    want = _logits(calm)
    calm.close()

    engine = Engine(fp32, host_slots=0, **options)
    slow_reads(engine.cache, seed)
    if device == "cuda":
        slow_copies(engine.cache, seed)
    got = _logits(engine)
    assert got[0] == want[0] and torch.equal(got[1], want[1])
    check_cache(engine.cache)
    engine.close()


# Experts move between VRAM and RAM all the time while the GPU looks them up on its own
@NEEDS_FUSED
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("predictor", ["none", LOOKAHEAD, DEEP, "combined"])
def test_late_copies_never_change_the_logits(nf4, predictor, seed):
    results = []
    for slow in (False, True):
        engine = Engine(nf4, device="cuda", predictor=predictor, device_slots=5, host_slots=10_000, workers=2)
        runtime = engine.runtime
        runtime.rebalance_period = 1  # swap experts after every token
        runtime.rebalance_margin = 0.0
        if slow:
            slow_reads(engine.cache, seed)
            slow_copies(engine.cache, seed)
        results.append(_logits(engine))
        results.append(_logits(engine))
        assert engine.cache.table is not None
        check_cache(engine.cache)
        engine.close()
    for tokens, logits in results[1:]:
        assert tokens == results[0][0] and torch.equal(logits, results[0][1])


# With two RAM slots, nearly every read wants a slot whose copy to VRAM hasn't started yet
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_reads_wait_for_the_copy_out_of_their_ram_slot(fp32):
    store = ExpertStore(fp32)
    cache = ExpertCache(store, torch.device("cuda"), device_slots=24, workers=1, max_inflight=1)
    assert cache.host_slots == 2
    slow_copies(cache, 0, chance=1.0)
    keys = [(layer, e) for layer in store.layout.moe_layers for e in range(8)]
    for key in keys:
        cache.get(key)
        cache.release(key)
    cache.streams.synchronize()
    for key in keys:
        gate_up, down = cache.get(key)
        want_gate_up, want_down = store.read(*key)
        assert torch.equal(gate_up.cpu(), want_gate_up) and torch.equal(down.cpu(), want_down)
        cache.release(key)
    cache.close()


# ---- failing reads ----

@pytest.fixture
def small_cache(tmp_path):
    _, store_dir = make_tiny("olmoe", tmp_path)
    store = ExpertStore(store_dir)
    cache = ExpertCache(store, torch.device("cpu"), device_slots=4, host_slots=0, workers=2, max_inflight=4)
    yield cache
    if cache.host_buf is not None:
        cache.close()


def test_failed_reads_give_their_slots_back(small_cache):
    cache = small_cache
    original = cache.store.read_into
    slow_reads(cache, 0, fail=1.0)
    for i in range(3 * cache.host_slots):  # more failures than there are slots
        with pytest.raises(OSError, match="injected"):
            cache.get((0, i % 8))
    check_cache(cache)

    cache.store.read_into = original
    gate_up, down = cache.get((0, 3))
    want_gate_up, want_down = cache.store.read(0, 3)
    assert torch.equal(gate_up, want_gate_up) and torch.equal(down, want_down)
    cache.release((0, 3))


# A guess that couldn't be read is only a wrong guess, until the expert is really needed
def test_failed_guess_does_not_stop_the_model(small_cache):
    cache = small_cache
    original = cache.store.read_into
    slow_reads(cache, 0, fail=1.0)
    cache.prefetch([(1, 0), (1, 1)])
    cache.prefetch([(2, 0)], host_only=True)
    cache.drain()
    check_cache(cache)
    assert not cache.on_device((1, 0)) and not cache.want_device and not cache.prefetched

    cache.store.read_into = original
    gate_up, _ = cache.get((1, 0))
    assert torch.equal(gate_up, cache.store.read(1, 0)[0])
    cache.release((1, 0))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=NEEDS_FUSED)])
@pytest.mark.parametrize("predictor", ["none", LOOKAHEAD, "combined"])
def test_flaky_disk_gives_the_right_tokens_or_an_error(fp32, device, predictor):
    options = dict(device=device, predictor=predictor, device_slots=4, host_slots=0, workers=3)
    engine = Engine(fp32, **options)
    want = _run(engine)
    original = engine.cache.store.read_into
    errors = 0
    for seed in range(8):
        engine.cache.store.read_into = original
        failed = slow_reads(engine.cache, seed, max_ms=0.3, fail=0.1)
        try:
            assert _run(engine) == want
        except OSError as error:
            assert failed and "injected" in str(error)
            errors += 1
        check_cache(engine.cache)
    engine.cache.store.read_into = original
    assert errors
    assert _run(engine) == want
    engine.close()


# Filling the RAM tier for the fast path hits a read error
@NEEDS_FUSED
def test_read_error_while_filling_ram(nf4):
    engine = Engine(nf4, device="cuda", device_slots=3, host_slots=10_000, workers=2)
    original = engine.cache.store.read_into
    slow_reads(engine.cache, 1, fail=1.0)
    with pytest.raises(OSError, match="injected"):
        engine.cache.enable_table()
    assert engine.cache.table is None
    engine.cache.store.read_into = original
    check_cache(engine.cache)
    tokens = _run(engine)
    assert engine.cache.table is not None
    engine.close()

    fresh = Engine(nf4, device="cuda", device_slots=3, host_slots=10_000, workers=2)
    assert _run(fresh) == tokens
    fresh.close()


# ---- closing and stopping early ----

def test_close_while_reads_are_queued(small_cache):
    slow_reads(small_cache, 0, max_ms=200)
    small_cache.prefetch([(0, e) for e in range(4)])
    start = time.perf_counter()
    small_cache.close()
    assert time.perf_counter() - start < 0.5  # finishes the running reads, drops the rest
    small_cache.close()  # closing twice is fine


@NEEDS_FUSED
def test_close_waits_for_copies(nf4):
    engine = Engine(nf4, device="cuda", device_slots=6, host_slots=10_000, workers=2)
    cache = engine.cache
    cache.enable_table()
    slow_copies(cache, 0, chance=1.0)
    for e in range(6):
        cache.rebalance(torch.rand(cache.table.shape), 4, 0.0, 0.0)
    done = cache.streams.record_on_copy()
    engine.close()
    assert done.query()  # its VRAM may be handed out again from here on


@pytest.mark.parametrize("stop_after", [1, 2, 3, 9])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=NEEDS_FUSED)])
def test_ctrl_c_between_tokens(fp32, device, stop_after):
    engine = Engine(fp32, device=device, predictor=LOOKAHEAD, device_slots=4, host_slots=0, workers=2)
    want = _run(engine)
    count = 0

    def on_token(_):
        nonlocal count
        count += 1
        if count == stop_after:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _run(engine, on_token=on_token)
    check_cache(engine.cache)
    assert _run(engine) == want
    engine.close()


# Ctrl+C can land on any line, also halfway through the bookkeeping
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("predictor", ["none", LOOKAHEAD, "combined"])
@pytest.mark.parametrize("path", ["cpu", pytest.param("cuda", marks=NEEDS_FUSED),
                                  pytest.param("syncfree", marks=NEEDS_FUSED)])
def test_ctrl_c_on_any_line(request, path, predictor, seed):
    if path == "syncfree":
        store, options = request.getfixturevalue("nf4"), dict(device="cuda", device_slots=5, host_slots=10_000)
    else:
        store, options = request.getfixturevalue("fp32"), dict(device=path, device_slots=4, host_slots=0)
    engine = Engine(store, predictor=predictor, workers=2, **options)
    engine.runtime.rebalance_period = 2
    want = _logits(engine)
    with interrupt_at(-1) as state:
        _run(engine)
    total = state["lines"]

    rng = random.Random(seed)
    for _ in range(8):
        with interrupt_at(rng.randrange(1, total)) as state:
            try:
                _run(engine)
            except KeyboardInterrupt:
                pass
        if state["hit"]:
            check_cache(engine.cache)
        got = _logits(engine)
        assert got[0] == want[0] and torch.equal(got[1], want[1]), state
    engine.close()
