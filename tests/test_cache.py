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


def test_host_tier_serves_evicted_experts(store):
    cache = ExpertCache(store, torch.device("cpu"), device_slots=2, host_slots=64, workers=1)
    for e in range(4):
        cache.get((0, e))
        cache.release((0, e))
    cache.get((0, 0))
    m = cache.metrics
    assert m.misses == 4 and m.host_hits == 1
    cache.close()
