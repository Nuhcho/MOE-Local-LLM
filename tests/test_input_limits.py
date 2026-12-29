"""The shortest prompts, and lengths right around where the code switches behaviour."""

import pytest
import torch

from moeprefetch.generate import Engine

from .conftest import CONFIGS, make_tiny
from .test_equivalence import DEVICES
from .test_quant import NEEDS_FUSED
from .test_smoke import add_tokenizer
from .test_syncfree import _store


def _ids(n, seed=0):
    return torch.randint(3, 128, (1, n), generator=torch.Generator().manual_seed(seed))


@pytest.fixture(scope="module", params=sorted(CONFIGS) + ["qwen4_moe"])
def tiny(request, tmp_path_factory):
    reference, store = make_tiny(request.param, tmp_path_factory.mktemp(request.param))
    add_tokenizer(store)
    return reference, store


@pytest.mark.parametrize("device", DEVICES)
def test_empty_prompt_is_a_clear_error(tiny, device):
    engine = Engine(tiny[1], device=device, device_slots=4, host_slots=0)
    with pytest.raises(ValueError, match="prompt is empty"):
        engine.generate_ids(torch.zeros(1, 0, dtype=torch.long, device=engine.device), 4)
    with pytest.raises(ValueError, match="prompt is empty"):
        engine.generate("", 4, chat=False)
    assert len(engine.generate_ids(_ids(3).to(engine.device), 4, stop_at_eos=False)) == 4
    engine.close()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("length", [1, 2])
def test_shortest_prompts(tiny, device, length):
    reference, store = tiny
    ids = _ids(length)
    want = reference.generate(ids, max_new_tokens=6, do_sample=False, eos_token_id=None, pad_token_id=0)
    engine = Engine(store, device=device, predictor="combined", device_slots=4, host_slots=0)
    assert engine.generate_ids(ids.to(engine.device), 6, stop_at_eos=False) == want[0, length:].tolist()
    engine.close()


@pytest.mark.parametrize("device", DEVICES)
def test_stopping_at_the_first_token(tiny, device):
    engine = Engine(tiny[1], device=device, device_slots=4, host_slots=0)
    ids = _ids(5).to(engine.device)
    full = engine.generate_ids(ids, 6, stop_at_eos=False)

    assert engine.generate_ids(ids, 0) == []
    assert engine.generate_ids(ids, 1, stop_at_eos=False) == full[:1]
    assert engine.generate_ids(ids, 6, stop_at_eos=False, on_token=lambda _: True) == full[:1]
    engine.config.eos_token_id = full[0]  # the model ends its reply right away
    assert engine.generate_ids(ids, 6) == full[:1]
    engine.config.eos_token_id = [127, full[0]]
    assert engine.generate_ids(ids, 6) == full[:1]
    assert engine.generate_ids(ids, 6, stop_at_eos=False) == full
    engine.close()


# KV buffers grow at multiples of 256, and attention switches kernels at 768
@NEEDS_FUSED
@pytest.mark.parametrize("token_graph", [True, False])
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_lengths_around_the_switches(arch, token_graph, tmp_path, monkeypatch):
    from moeprefetch import decode_attn

    if not token_graph:
        monkeypatch.setattr(decode_attn, "TOKEN_GRAPH", False)
        monkeypatch.setattr(decode_attn, "MIN_TOKENS", 768)
    store = _store(arch, tmp_path)
    results = []
    for graphs in (True, False):
        engine = Engine(store, device="cuda", device_slots=3, host_slots=10_000, workers=2)
        if not graphs:
            engine._step = False  # the plain forward
        kept, original = [], engine.decode_logits

        def keep(*args):
            out = original(*args)
            kept.append(out.clone())
            return out

        engine.decode_logits = keep
        for length in (253, 255, 256, 257, 765, 767, 768, 769):
            engine.generate_ids(_ids(length).cuda(), 6, stop_at_eos=False)
        results.append(torch.cat(kept))
        engine.close()
    assert torch.equal(*results)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("length", [255, 256, 257])
def test_growing_past_a_chunk_matches_transformers(device, length, tmp_path):
    reference, store = make_tiny("olmoe", tmp_path)
    add_tokenizer(store)
    ids = _ids(length)
    want = reference.generate(ids, max_new_tokens=6, do_sample=False, eos_token_id=None, pad_token_id=0)
    engine = Engine(store, device=device, device_slots=4, host_slots=0, kv_gpu_gb=1.0)
    assert engine.generate_ids(ids.to(engine.device), 6, stop_at_eos=False) == want[0, length:].tolist()
    engine.close()
