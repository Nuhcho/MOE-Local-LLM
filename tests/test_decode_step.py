"""DecodeStep (#4: CUDA graphs for the fixed-shape parts of decode) must not change any logit."""

import pytest
import torch
from transformers import DynamicCache

from moeprefetch.decode_step import DecodeStep, supported
from moeprefetch.kv import StreamingKVCache
from moeprefetch.model import load_offloaded_model
from moeprefetch.predictors import PREDICTORS

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm GPU")


def _load(store, device, predictor):
    return load_offloaded_model(store, device=device, predictor=predictor, device_slots=3,
                                host_slots=0, workers=2)


def _new_kv(config, device, kind):
    if kind == "dynamic":
        return DynamicCache(config=config)
    # budget 0: every layer lives in pinned RAM and streams in (the hardest KV path)
    return StreamingKVCache(config.num_hidden_layers, torch.device(device), budget_gb=0.0, chunk=4)


# Function: _decode
# Params:
#     use_step (bool): decode with DecodeStep (graphs as given) instead of model(...).
# Returns:
#     Tensor [steps + 1, vocab]: the prefill logits, then each decode step's logits.
def _decode(store, device, predictor, use_step, graphs=False, kv_kind="dynamic", steps=6):
    model, runtime, config = _load(store, device, predictor)
    ids = torch.randint(3, 128, (1, 12), generator=torch.Generator().manual_seed(1)).to(device)
    kv = _new_kv(config, device, kv_kind)
    runtime.begin_request()
    logits = model(input_ids=ids, past_key_values=kv, use_cache=True).logits[:, -1]
    runtime.end_prefill()
    step = DecodeStep(model, runtime, config, graphs=graphs) if use_step else None
    got = [logits]
    for _ in range(steps):
        nxt = got[-1].argmax(-1).view(1, 1)
        if step:
            got.append(step(nxt, kv).clone())
        else:
            got.append(model(input_ids=nxt, past_key_values=kv, use_cache=True).logits[:, -1])
    if step and graphs:
        assert all(g.graph is not None for g in step.pre + step.post) and step.head.graph is not None
    runtime.cache.close()
    return torch.stack(got)


def test_all_tiny_models_supported(tiny):
    model_type, _, store = tiny
    model, runtime, config = _load(store, "cpu", "none")
    assert supported(model, config) is None
    runtime.cache.close()


@torch.inference_mode()
@pytest.mark.parametrize("predictor", ["none", "lookahead:depth=1,min_prob=0,extra=0"])
def test_eager_split_matches_forward(tiny, predictor):
    """The split itself (no graphs) mirrors HF's forward op for op, on CPU."""
    _, _, store = tiny
    expected = _decode(store, "cpu", predictor, use_step=False)
    got = _decode(store, "cpu", predictor, use_step=True, graphs=False)
    assert torch.equal(got, expected)


@CUDA
@torch.inference_mode()
@pytest.mark.parametrize("predictor", sorted(PREDICTORS))
def test_graph_step_matches_forward(tiny, predictor):
    _, _, store = tiny
    expected = _decode(store, "cuda", predictor, use_step=False)
    got = _decode(store, "cuda", predictor, use_step=True, graphs=True)
    assert torch.equal(got, expected)


@CUDA
@torch.inference_mode()
def test_graph_step_matches_forward_bf16(tiny, tmp_path):
    """bf16 takes the fused paths (fused_ops.rope_qk); they must stay bitwise equal too."""
    from moeprefetch import fused_ops
    from moeprefetch.convert import convert

    model_type, _, _ = tiny
    store = tmp_path / "bf16"
    convert(str(tmp_path / "hf"), store, dtype="bfloat16", log=lambda *_: None)
    calls = []
    real = fused_ops.rope_qk
    fused_ops.rope_qk = lambda *a: calls.append(1) or real(*a)
    try:
        expected = _decode(store, "cuda", "none", use_step=False, steps=8)
        got = _decode(store, "cuda", "none", use_step=True, graphs=True, steps=8)
    finally:
        fused_ops.rope_qk = real
    assert torch.equal(got, expected)
    assert calls or not fused_ops.ROPE  # the fused RoPE really ran (at graph capture)


@CUDA
@torch.inference_mode()
def test_graph_step_with_streamed_kv(tiny):
    """KV in pinned RAM, buffers growing every 4 tokens: attention stays eager, so graphs still match."""
    _, _, store = tiny
    expected = _decode(store, "cuda", "none", use_step=False, kv_kind="stream", steps=10)
    got = _decode(store, "cuda", "none", use_step=True, graphs=True, kv_kind="stream", steps=10)
    assert torch.equal(got, expected)


@CUDA
@torch.inference_mode()
def test_engine_uses_graphs_and_env_turns_them_off(tiny, monkeypatch):
    from moeprefetch.generate import Engine

    _, _, store = tiny
    outs = []
    for env in ("", "1"):
        monkeypatch.setenv("MOE_NO_GRAPHS", env)
        e = Engine.__new__(Engine)  # no tokenizer in the tiny store: build the parts by hand
        e.kv_gpu_gb, e.kv_chunk, e.kv, e._step = None, 256, None, None
        e.model, e.runtime, e.config = _load(store, "cuda", "none")
        e.cache, e.metrics, e.device = e.runtime.cache, e.runtime.cache.metrics, e.runtime.cache.device
        ids = torch.randint(3, 128, (1, 12), generator=torch.Generator().manual_seed(1)).cuda()
        outs.append(e.generate_ids(ids, 8, stop_at_eos=False))
        assert bool(e._step) == (env == "")
        e.cache.close()
    assert outs[0] == outs[1]
