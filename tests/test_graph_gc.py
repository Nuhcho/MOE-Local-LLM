"""An old engine's graphs must never be freed while a new engine records its own."""

import gc
import weakref

import pytest
import torch

from moeprefetch.decode_step import DecodeStep, _recording
from moeprefetch.generate import Engine

from .test_quant import NEEDS_FUSED
from .test_syncfree import _store

pytestmark = NEEDS_FUSED

IDS = torch.randint(3, 128, (1, 10), generator=torch.Generator().manual_seed(0))


def _engine(store):
    return Engine(store, device="cuda", predictor="none", device_slots=3, host_slots=10_000, workers=2)


def _tokens(engine):
    return engine.generate_ids(IDS.cuda(), 12, stop_at_eos=False)


# Let automatic garbage collection run now, as if enough objects had just been created
def _trigger_gc():
    gc.set_threshold(1)
    try:
        [[] for _ in range(100)]
    finally:
        gc.set_threshold(10**9)


# _pre is recorded by the per-layer graphs, _token_body by the token graph
@pytest.mark.parametrize("recorded", ["_pre", "_token_body"])
def test_old_graphs_are_not_freed_while_recording(recorded, tmp_path, monkeypatch):
    store = _store("qwen2_moe", tmp_path)
    original = getattr(DecodeStep, recorded)
    hits = []

    def with_gc(self, *args):
        if torch.cuda.is_current_stream_capturing() and not hits:
            hits.append(1)
            _trigger_gc()
        return original(self, *args)

    threshold = gc.get_threshold()
    gc.collect()
    gc.set_threshold(10**9)  # keep the old engine's garbage until the recording starts
    try:
        old_engine = _engine(store)
        expected = _tokens(old_engine)
        assert old_engine._step.token_captures
        old_engine.close_kv()
        old_engine.cache.close()  # not Engine.close(), which would free the graphs
        del old_engine

        monkeypatch.setattr(DecodeStep, recorded, with_gc)
        new_engine = _engine(store)
        got = _tokens(new_engine)
        new_engine.close()
    finally:
        gc.set_threshold(*threshold)

    assert hits
    assert got == expected


def test_recording_restores_garbage_collection():
    def fail_while_recording():
        with _recording(torch.cuda.CUDAGraph(), torch.cuda.graph_pool_handle()):
            assert not gc.isenabled()
            raise ValueError

    with pytest.raises(ValueError):
        fail_while_recording()
    assert gc.isenabled()

    # Stays off if the caller had turned it off
    gc.disable()
    try:
        with pytest.raises(ValueError):
            fail_while_recording()
        assert not gc.isenabled()
    finally:
        gc.enable()


def test_close_frees_the_graphs_without_garbage_collection(tmp_path):
    engine = _engine(_store("qwen2_moe", tmp_path))
    _tokens(engine)
    step = engine._step
    graphs = [step.token_graph, step.head.graph] + [graph.graph for graph in step.pre + step.post + step.expert_graphs]
    weak_refs = [weakref.ref(graph) for graph in graphs if graph is not None]
    assert len(weak_refs) > 3
    del step, graphs

    gc.disable()
    try:
        engine.close()
        assert not any(weak_ref() for weak_ref in weak_refs)
    finally:
        gc.enable()
