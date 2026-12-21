import pytest
import torch

from moeprefetch.cache import ExpertCache
from moeprefetch.store import ExpertStore

from .conftest import make_tiny


@pytest.fixture
def store(tmp_path):
    _, store_dir = make_tiny("olmoe", tmp_path)
    s = ExpertStore(store_dir)
    yield s
    s.close()


def test_get_returns_correct_weights_under_eviction(store):
    cache = ExpertCache(store, torch.device("cpu"), device_slots=2, host_slots=0, workers=2)
    for layer in (0, 1, 2, 0):
        for e in range(8):
            gate_up, down = cache.get((layer, e))
            ref_gu, ref_down = store.read(layer, e)
            assert torch.equal(gate_up, ref_gu) and torch.equal(down, ref_down)
            cache.release((layer, e))
    assert len(cache.dev_lru) <= 2
    assert cache.metrics.lookups == 32
    cache.close()


def test_prefetch_turns_misses_into_hits(store):
    cache = ExpertCache(store, torch.device("cpu"), device_slots=8, host_slots=0, workers=2)
    keys = [(1, e) for e in range(4)]
    cache.prefetch(keys)
    cache.drain()
    for k in keys:
        cache.get(k)
        cache.release(k)
    m = cache.metrics
    assert m.device_hits == 4 and m.misses == 0
    assert m.prefetch_issued == 4 and m.prefetch_used == 4
    cache.close()


def test_pinned_experts_are_never_evicted(store):
    cache = ExpertCache(store, torch.device("cpu"), device_slots=2, host_slots=0, workers=1)
    a, _ = cache.get((0, 0))
    snapshot = a.clone()
    cache.get((0, 1))
    cache.prefetch([(0, 2), (0, 3)])  # nothing evictable: must not clobber pinned slots
    cache.drain()
    assert torch.equal(a, snapshot)
    with pytest.raises(RuntimeError):
        cache.get((0, 4))
    cache.close()


def test_prefetch_only_evicts_stale_experts(store):
    cache = ExpertCache(store, torch.device("cpu"), device_slots=2, host_slots=0, workers=1)

    def run_layer(layer, experts):
        keys = [(layer, e) for e in experts]
        cache.begin_layer(layer, keys)
        for k in keys:
            cache.get(k)
            cache.release(k)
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
    dev = torch.device("cuda")
    cache = ExpertCache(store, dev, device_slots=4, host_slots=6, workers=3, max_inflight=3)
    assert cache.host_buf.is_pinned()
    refs = {(l, e): [t.to(dev) for t in store.read(l, e)] for l in range(3) for e in range(8)}
    x = torch.randn(1 << 16, store.layout.hidden, device=dev)  # slow enough to race the copies
    g = torch.Generator().manual_seed(0)
    for step in range(300):
        key = (int(torch.randint(3, (1,), generator=g)), int(torch.randint(8, (1,), generator=g)))
        cache.begin_layer(key[0], [key])  # advances visits so old prefetches go stale
        cache.prefetch([(key[0], (key[1] + d) % 8) for d in (1, 2, 3)])
        gate_up, down = cache.get(key)
        got = (x @ gate_up.T)[:, : down.shape[1]] @ down.T  # computed on the compute stream
        cache.release(key)
        cache.prefetch([((key[0] + 1) % 3, e) for e in range(8)])  # churn: overwrite free slots
        ref_gu, ref_down = refs[key]
        torch.testing.assert_close(got, (x @ ref_gu.T)[:, : ref_down.shape[1]] @ ref_down.T,
                                   rtol=0, atol=0)
    cache.close()


def test_host_tier_serves_evicted_experts(store):
    cache = ExpertCache(store, torch.device("cpu"), device_slots=2, host_slots=64, workers=1)
    for e in range(4):
        cache.get((0, e))
        cache.release((0, e))
    cache.get((0, 0))
    cache.release((0, 0))
    m = cache.metrics
    assert m.misses == 4 and m.host_hits == 1
    # the runtime's urgent prefetch installs before get(): still a host hit, not a device hit
    cache.begin_layer(0, [(0, 1)])
    cache.prefetch([(0, 1)], urgent=True)
    cache.get((0, 1))
    assert m.host_hits == 2 and m.device_hits == 0 and m.prefetch_issued == 0
    cache.close()


# The victim choice before #8: scan dev_lru from least to most recently used.
def _scan_victim(cache, demand):
    victim = fresh = last_resort = None
    for k in cache.dev_lru:
        if k in cache.pinned:
            continue
        if k in cache.protected:
            if last_resort is None:
                last_resort = k
            continue
        if cache._stale(k):
            victim = k
            break
        if fresh is None:
            fresh = k
    if victim is None and demand:
        victim = fresh or last_resort
    return victim


def _check_every_eviction(cache):
    """Wrap _pick_victim so each call is compared with the old scan; returns the call log."""
    pick, log = cache._pick_victim, []

    def checked(demand):
        expected = _scan_victim(cache, demand)
        got = pick(demand)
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
            keys = [(layer, e) for e in sorted(rng.sample(range(8), 2))]
            cache.begin_layer(layer, keys)
            cache.prefetch(keys, urgent=True)
            nxt = layers[(layers.index(layer) + 1) % len(layers)]
            cache.prefetch([(nxt, e) for e in rng.sample(range(8), rng.randint(0, 4))])
            if rng.random() < 0.3:
                cache.drain()
            for k in keys:
                cache.get(k)
                cache.release(k)
            cache.unprotect()
    assert sum(1 for d, v in log if v is not None) > 20  # evictions really happened
    if slots <= 6:  # tight budgets: some prefetches found nothing stale
        assert any(not d and v is None for d, v in log)
    cache.close()
