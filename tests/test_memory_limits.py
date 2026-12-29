"""Nearly full VRAM or RAM: a clear error, no leak, and the same tokens afterwards."""

import gc

import pytest
import torch

from moeprefetch import model as model_module
from moeprefetch.cache import ExpertCache
from moeprefetch.decode_step import _recording
from moeprefetch.generate import Engine
from moeprefetch.store import ExpertStore

from .conftest import CONFIGS, make_tiny
from .faults import check_cache, limit_vram, no_more_vram
from .test_quant import NEEDS_FUSED
from .test_smoke import add_tokenizer
from .test_syncfree import _store

IDS = torch.randint(3, 128, (1, 10), generator=torch.Generator().manual_seed(0))
LOOKAHEAD = "lookahead:depth=1,min_prob=0,extra=0"


@pytest.fixture(scope="module")
def nf4(tmp_path_factory):
    return _store("qwen2_moe", tmp_path_factory.mktemp("memory"))


def _engine(store, **kwargs):
    options = dict(device="cuda", predictor="none", device_slots=3, host_slots=10_000, workers=2)
    return Engine(store, **{**options, **kwargs})


def _tokens(engine, steps=24, on_token=None):
    return engine.generate_ids(IDS.to(engine.device), steps, stop_at_eos=False, on_token=on_token)


# ---- VRAM runs out ----

@NEEDS_FUSED
def test_out_of_vram_while_loading(nf4):
    engine = _engine(nf4)
    want = _tokens(engine)
    engine.close()
    del engine
    gc.collect()
    before = torch.cuda.memory_allocated()

    with no_more_vram(extra_mb=8):
        with pytest.raises(torch.OutOfMemoryError):
            _engine(nf4, device_slots=200_000)
    gc.collect()
    assert torch.cuda.memory_allocated() <= before + 2**20  # nothing left behind

    engine = _engine(nf4)
    assert _tokens(engine) == want
    engine.close()


@NEEDS_FUSED
@pytest.mark.parametrize("predictor", ["none", LOOKAHEAD])
@pytest.mark.parametrize("when", ["prompt", "layer graphs", "token graph", "kv growth"])
def test_out_of_vram_while_generating(nf4, when, predictor):
    engine = _engine(nf4, predictor=predictor, kv_chunk=16)
    count = 0

    # The first decode step records the layer graphs, the second the token graph
    def on_token(_):
        nonlocal count
        count += 1
        if when == "layer graphs" and count == 1:
            limit_vram()
        if when == "token graph" and count == 2:
            limit_vram()
        if when == "kv growth" and count == 4:
            engine.kv.chunk = 2**22  # the next growth asks for far more than there is
            limit_vram()

    try:
        if when == "prompt":
            engine.kv_chunk = 2**22
            limit_vram()
        with pytest.raises(torch.OutOfMemoryError):
            _tokens(engine, on_token=on_token)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
        engine.kv_chunk = 16

    check_cache(engine.cache)
    fresh = _engine(nf4, predictor=predictor, kv_chunk=16)
    want = _tokens(fresh)
    fresh.close()
    assert _tokens(engine) == want
    engine.close()


# The graph couldn't even start recording. Freeing it must not crash the process,
# and later work must not land on the recording's stream.
@NEEDS_FUSED
def test_out_of_vram_before_a_recording_starts():
    stream = torch.cuda.current_stream()
    torch.cuda.empty_cache()

    def no_vram(*args, **kwargs):
        raise torch.OutOfMemoryError("injected")

    graph = torch.cuda.CUDAGraph()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda.CUDAGraph, "capture_begin", no_vram)
        with pytest.raises(torch.OutOfMemoryError, match="injected"):
            with _recording(graph, torch.cuda.graph_pool_handle()):
                pass
    assert torch.cuda.current_stream() == stream
    del graph
    gc.collect()


# Failing again and again must not eat memory
@NEEDS_FUSED
def test_repeated_failures_do_not_leak(nf4):
    engine = _engine(nf4, kv_chunk=16)
    _tokens(engine)
    used = []
    for _ in range(5):
        engine.kv_chunk = 2**22
        with no_more_vram():
            with pytest.raises(torch.OutOfMemoryError):
                _tokens(engine)
        engine.kv_chunk = 16
        _tokens(engine)
        gc.collect()
        used.append(torch.cuda.memory_allocated())
    assert used[1:] == [used[1]] * 4  # the first round may still build something lasting
    engine.close()


# ---- the smallest budgets ----

@pytest.mark.parametrize("slots", [0, 1])
def test_too_few_device_slots_is_a_clear_error(tmp_path, slots):
    _, store = make_tiny("olmoe", tmp_path)
    expert_store = ExpertStore(store)
    with pytest.raises(ValueError, match="need at least 2"):
        ExpertCache(expert_store, torch.device("cpu"), device_slots=slots)
    expert_store.close()


@pytest.mark.parametrize("gb", [0.0, 1e-9, -1.0])
def test_tiny_or_negative_gpu_budget_is_a_clear_error(tmp_path, gb):
    _, store = make_tiny("olmoe", tmp_path)
    add_tokenizer(store)
    with pytest.raises(ValueError, match="need at least 2"):
        Engine(store, device="cpu", gpu_expert_gb=gb, host_expert_gb=0)


# Two slots, fewer than the experts of one layer, and almost no RAM
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=NEEDS_FUSED)])
@pytest.mark.parametrize("predictor", ["none", LOOKAHEAD, "combined"])
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_smallest_budget_gives_the_same_tokens(tmp_path, arch, predictor, device):
    reference, store = make_tiny(arch, tmp_path)
    add_tokenizer(store)
    engine = Engine(store, device=device, predictor=predictor, device_slots=2, host_slots=0, workers=1)
    got = _tokens(engine, 8)
    want = reference.generate(IDS, max_new_tokens=8, do_sample=False, eos_token_id=None, pad_token_id=0)
    assert got == want[0, IDS.shape[1]:].tolist()
    check_cache(engine.cache)
    engine.close()


@NEEDS_FUSED
@pytest.mark.parametrize("predictor", ["none", LOOKAHEAD])
def test_two_slots_without_waiting_for_the_cpu(nf4, predictor):
    small, big = _engine(nf4, predictor=predictor, device_slots=2), _engine(nf4, predictor=predictor, device_slots=24)
    assert _tokens(small) == _tokens(big)
    check_cache(small.cache)
    small.close()
    big.close()


# One expert short of the full RAM tier: the fast path must stay off, not read a missing row
@NEEDS_FUSED
def test_ram_tier_one_expert_short(nf4):
    engine = _engine(nf4, host_slots=23)
    assert len(_tokens(engine)) == 24
    assert engine.cache.table is None
    check_cache(engine.cache)
    engine.close()


# ---- too little RAM ----

@pytest.mark.parametrize("free_gb,want", [(0.0, 0.0), (1.0, 0.0), (6.6, 0.0), (10.0, 2.0), (200.0, 20.0)])
def test_ram_budget_with_little_free_ram(monkeypatch, free_gb, want):
    psutil = pytest.importorskip("psutil")

    class Memory:
        available = int(free_gb * 2**30)

    monkeypatch.setattr(psutil, "virtual_memory", lambda: Memory)
    assert model_module.auto_host_gb(20.0) == want


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_failed_pinned_allocation_falls_back(monkeypatch):
    from moeprefetch import store as store_module

    store_module.exact_pinned(1 << 20)  # loads the library
    monkeypatch.setattr(store_module._cudart, "cudaHostAlloc", lambda *_: 2, raising=False)
    assert store_module.exact_pinned(1 << 30) is None
    assert store_module.aligned_empty(4, 5000, pin=True).shape == (4, 8192)
