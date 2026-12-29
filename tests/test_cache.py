import pytest
import torch

from moeprefetch.cache import ExpertCache
from moeprefetch.store import ExpertStore

from .conftest import make_tiny


@pytest.fixture
def store(tmp_path):
    _, store_dir = make_tiny("olmoe", tmp_path)
    expert_store = ExpertStore(store_dir)
    yield expert_store
    expert_store.close()


def test_get_returns_correct_weights_under_eviction(store):
    cache = ExpertCache(store, torch.device("cpu"), device_slots=2, host_slots=0, workers=2)
    for layer in (0, 1, 2, 0):
        for expert in range(8):
            gate_up, down = cache.get((layer, expert))
            ref_gate_up, ref_down = store.read(layer, expert)
            assert torch.equal(gate_up, ref_gate_up) and torch.equal(down, ref_down)
            cache.release((layer, expert))
    assert len(cache.dev_lru) <= 2
    assert cache.metrics.lookups == 32
    cache.close()


def test_prefetch_turns_misses_into_hits(store):
    cache = ExpertCache(store, torch.device("cpu"), device_slots=8, host_slots=0, workers=2)
    keys = [(1, expert) for expert in range(4)]
    cache.prefetch(keys)
    cache.drain()
    for key in keys:
        cache.get(key)
        cache.release(key)
    metrics = cache.metrics
    assert metrics.device_hits == 4 and metrics.misses == 0
    assert metrics.prefetch_issued == 4 and metrics.prefetch_used == 4
    cache.close()


def test_pinned_experts_are_never_evicted(store):
    cache = ExpertCache(store, torch.device("cpu"), device_slots=2, host_slots=0, workers=1)
    weights, _ = cache.get((0, 0))
    snapshot = weights.clone()
    cache.get((0, 1))
    cache.prefetch([(0, 2), (0, 3)])  # nothing evictable: must not clobber pinned slots
    cache.drain()
    assert torch.equal(weights, snapshot)
    with pytest.raises(RuntimeError):
        cache.get((0, 4))
    cache.close()


def test_prefetch_only_evicts_stale_experts(store):
    cache = ExpertCache(store, torch.device("cpu"), device_slots=2, host_slots=0, workers=1)

    def run_layer(layer, experts):
        keys = [(layer, expert) for expert in experts]
        cache.begin_layer(layer, keys)
        for key in keys:
            cache.get(key)
            cache.release(key)
        cache.unprotect()

    run_layer(0, [0])
    run_layer(1, [0])  # both slots now hold experts used at their layer's latest visit
    cache.prefetch([(2, 5)])
    cache.drain()
    assert not cache.on_device((2, 5)) and cache.on_device((0, 0)) and cache.on_device((1, 0))
    run_layer(0, [])  # layer 0 ran again without picking (0, 0): now stale
    cache.prefetch([(2, 5)])
    cache.drain()
    assert cache.on_device((2, 5)) and not cache.on_device((0, 0))
    cache.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm GPU")
def test_cuda_copy_stream_under_churn(store):
    """Prefetches race demand loads and evictions; every computed result must use the right weights."""
    device = torch.device("cuda")
    cache = ExpertCache(store, device, device_slots=4, host_slots=6, workers=3, max_inflight=3)
    assert cache.host_buf.is_pinned()
    references = {(layer, expert): [tensor.to(device) for tensor in store.read(layer, expert)]
                  for layer in range(3) for expert in range(8)}
    x = torch.randn(1 << 16, store.layout.hidden, device=device)  # slow enough to race the copies
    generator = torch.Generator().manual_seed(0)
    for step in range(300):
        key = (int(torch.randint(3, (1,), generator=generator)), int(torch.randint(8, (1,), generator=generator)))
        cache.begin_layer(key[0], [key])  # advances visits so old prefetches go stale
        cache.prefetch([(key[0], (key[1] + offset) % 8) for offset in (1, 2, 3)])
        gate_up, down = cache.get(key)
        got = (x @ gate_up.T)[:, : down.shape[1]] @ down.T  # computed on the compute stream
        cache.release(key)
        cache.prefetch([((key[0] + 1) % 3, expert) for expert in range(8)])  # churn: overwrite free slots
        ref_gate_up, ref_down = references[key]
        torch.testing.assert_close(got, (x @ ref_gate_up.T)[:, : ref_down.shape[1]] @ ref_down.T,
                                   rtol=0, atol=0)
    cache.close()


def test_host_tier_serves_evicted_experts(store):
    cache = ExpertCache(store, torch.device("cpu"), device_slots=2, host_slots=64, workers=1)
    for expert in range(4):
        cache.get((0, expert))
        cache.release((0, expert))
    cache.get((0, 0))
    cache.release((0, 0))
    metrics = cache.metrics
    assert metrics.misses == 4 and metrics.host_hits == 1
    # the runtime's urgent prefetch installs before get(): still a host hit, not a device hit
    cache.begin_layer(0, [(0, 1)])
    cache.prefetch([(0, 1)], urgent=True)
    cache.get((0, 1))
    assert metrics.host_hits == 2 and metrics.device_hits == 0 and metrics.prefetch_issued == 0
    cache.close()


# The victim choice before #8: scan dev_lru from least to most recently used.
def _scan_victim(cache, demand):
    victim = fresh = last_resort = None
    for key in cache.dev_lru:
        if key in cache.pinned:
            continue
        if key in cache.protected:
            if last_resort is None:
                last_resort = key
            continue
        if cache._stale(key):
            victim = key
            break
        if fresh is None:
            fresh = key
    if victim is None and demand:
        victim = fresh or last_resort
    return victim


def _check_every_eviction(cache):
    """Wrap _pick_victim so each call is compared with the old scan; returns the call log."""
    pick_victim, log = cache._pick_victim, []

    def checked(demand):
        expected = _scan_victim(cache, demand)
        got = pick_victim(demand)
        assert got == expected, (demand, got, expected)
        log.append((demand, got))
        return got

    cache._pick_victim = checked
    return log


# The stale heap (#8) must evict exactly the expert the old LRU scan picked, in every state:
# random routing, random guesses (some right, some wrong), reads landing at random times.
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("slots", [3, 6, 12])
def test_stale_heap_matches_lru_scan(store, seed, slots):
    import random
    rng = random.Random(seed)
    cache = ExpertCache(store, torch.device("cpu"), device_slots=slots, host_slots=rng.choice([0, 10]),
                        workers=2)
    log = _check_every_eviction(cache)
    layers = store.layout.moe_layers
    for token in range(40):
        for layer in layers:
            keys = [(layer, expert) for expert in sorted(rng.sample(range(8), 2))]
            cache.begin_layer(layer, keys)
            cache.prefetch(keys, urgent=True)
            next_layer = layers[(layers.index(layer) + 1) % len(layers)]
            cache.prefetch([(next_layer, expert) for expert in rng.sample(range(8), rng.randint(0, 4))])
            if rng.random() < 0.3:
                cache.drain()
            for key in keys:
                cache.get(key)
                cache.release(key)
            cache.unprotect()
    assert sum(1 for demand, victim in log if victim is not None) > 20  # evictions really happened
    if slots <= 6:  # tight budgets: some prefetches found nothing stale
        assert any(not demand and victim is None for demand, victim in log)
    cache.close()


# ---- #7: guesses >= 2 layers ahead go disk -> RAM only ------------------------------------------

def test_host_only_prefetch_takes_no_device_slot_and_promotes(store):
    cache = ExpertCache(store, torch.device("cpu"), device_slots=2, host_slots=4, workers=2)
    for key in [(0, 0), (0, 1)]:  # fill both device slots
        cache.prefetch([key], urgent=True)
    cache.drain()
    on_device = set(cache.dev_lru)
    cache.prefetch([(2, 3), (2, 4), (0, 0)], host_only=True)
    cache.drain()
    assert set(cache.dev_lru) == on_device and cache.metrics.evictions == 0  # nothing touched VRAM
    assert {(2, 3), (2, 4)} <= set(cache.host_lru) and cache.metrics.host_prefetch == 2
    cache.prefetch([(2, 3)], host_only=True)  # already in RAM: no second read
    assert cache.metrics.host_prefetch == 2
    cache.begin_layer(2, [(2, 3)])
    gate_up, down = cache.get((2, 3))  # promoted from RAM: a host hit, counted as a used RAM guess
    ref_gate_up, ref_down = store.read(2, 3)
    assert torch.equal(gate_up, ref_gate_up) and torch.equal(down, ref_down)
    assert cache.metrics.host_hits == 1 and cache.metrics.misses == 0
    assert cache.metrics.host_prefetch_used == 1
    cache.close()


@torch.inference_mode()
@pytest.mark.parametrize("host_stage", [True, False])
def test_host_stage_never_changes_outputs(tmp_path, host_stage):
    from transformers import DynamicCache

    from moeprefetch.model import load_offloaded_model

    from .test_equivalence import greedy

    reference, store_dir = make_tiny("qwen2_moe", tmp_path)
    ids = torch.randint(3, 128, (1, 12), generator=torch.Generator().manual_seed(1))
    expected = greedy(reference, ids, 6, DynamicCache(config=reference.config))
    model, runtime, config = load_offloaded_model(store_dir, device="cpu", predictor="lookahead:depth=2,min_prob=0,extra=1",
                                                  device_slots=3, host_slots=8, workers=2)
    runtime.host_stage = host_stage
    runtime.begin_request()
    kv = DynamicCache(config=config)
    out = model(input_ids=ids, past_key_values=kv, use_cache=True)
    runtime.end_prefill()
    got = [out.logits[:, -1]]
    for _ in range(5):
        out = model(input_ids=got[-1].argmax(-1).view(1, 1), past_key_values=kv, use_cache=True)
        got.append(out.logits[:, -1])
    torch.testing.assert_close(torch.stack(got), expected, rtol=1e-5, atol=1e-5)
    assert (runtime.cache.metrics.host_prefetch > 0) == host_stage
    runtime.cache.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_big_pinned_buffers_are_exact_size_and_gpu_readable():
    """Large RAM tiers skip torch's power-of-two rounding (17 GiB used to commit 32 GiB)."""
    from moeprefetch import store as store_mod

    buffer = store_mod.aligned_empty(20, 4 << 20, pin=True)  # 80 MiB: above EXACT_PIN_MIN
    if store_mod._cudart is False:
        pytest.skip("no CUDA runtime library found: torch's allocator is used")
    assert buffer.is_pinned() and buffer.data_ptr() % store_mod.ALIGN == 0 and buffer.shape == (20, 4 << 20)
    buffer.copy_(torch.randint(0, 255, buffer.shape, dtype=torch.uint8))
    gpu_copy = buffer.to("cuda", non_blocking=True)
    assert torch.equal(gpu_copy.cpu(), buffer)
    small = store_mod.aligned_empty(2, 4096, pin=True)  # below the threshold: torch's allocator
    assert small.is_pinned()
