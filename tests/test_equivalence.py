"""Offloading must never change the model's outputs, whatever the budget or predictor."""

import pytest
import torch
from transformers import DynamicCache

from moeprefetch.model import load_offloaded_model
from moeprefetch.predictors import PREDICTORS


def greedy(model, ids, steps, kv):
    logits_seq = []
    out = model(input_ids=ids, past_key_values=kv, use_cache=True)
    for _ in range(steps):
        logits = out.logits[:, -1]
        logits_seq.append(logits)
        next_token = logits.argmax(-1).view(1, 1)
        out = model(input_ids=next_token, past_key_values=kv, use_cache=True)
    return torch.stack(logits_seq)


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA/ROCm GPU"))]


@torch.inference_mode()
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("predictor", sorted(PREDICTORS))
def test_offloaded_matches_reference(tiny, predictor, device):
    model_type, reference, store_dir = tiny
    reference.to(device)
    ids = torch.randint(3, 128, (1, 12), generator=torch.Generator().manual_seed(1)).to(device)
    expected = greedy(reference, ids, 6, DynamicCache(config=reference.config))

    model, runtime, config = load_offloaded_model(
        store_dir, device=device, predictor=predictor, device_slots=3, host_slots=0, workers=2)
    runtime.begin_request()
    kv = DynamicCache(config=config)
    out = model(input_ids=ids, past_key_values=kv, use_cache=True)
    runtime.end_prefill()
    got = [out.logits[:, -1]]
    for _ in range(5):
        out = model(input_ids=got[-1].argmax(-1).view(1, 1), past_key_values=kv, use_cache=True)
        got.append(out.logits[:, -1])
    torch.testing.assert_close(torch.stack(got), expected, rtol=1e-5, atol=1e-5)
    assert runtime.cache.metrics.lookups > 0
    runtime.cache.close()
