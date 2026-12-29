"""StreamingKVCache: KV kept within a VRAM budget, spilled layers streamed back from pinned RAM.

Spilling must never change outputs: streamed and resident layers read buffers with identical
strides, so logits must be bitwise equal across budgets, and match HF's DynamicCache like the
other equivalence tests.
"""

import math

import pytest
import torch
from transformers import DynamicCache

from moeprefetch.kv import StreamingKVCache, plan_gpu_layers
from moeprefetch.metrics import Metrics
from moeprefetch.model import load_offloaded_model

from .conftest import CONFIGS, make_tiny
from .test_equivalence import DEVICES, greedy
from .test_smoke import PROMPT, add_tokenizer

B, H, D = 1, 2, 8


@pytest.fixture(scope="module")
def tiny_stores(tmp_path_factory):
    """Per architecture: (fp32 HF reference model, store with tokenizer)."""
    out = {}
    for name in sorted(CONFIGS):
        reference, store = make_tiny(name, tmp_path_factory.mktemp(name))
        add_tokenizer(store)
        out[name] = (reference, store)
    return out


def per_layer(cap, dtype=torch.float32):
    return 2 * B * H * cap * D * torch.empty((), dtype=dtype).element_size()


def run_layers(kv, steps, layers, device="cpu", seed=0):
    """Feed random K/V through every layer for each step size; return what was written per layer."""
    generator = torch.Generator().manual_seed(seed)
    written = [([], []) for _ in range(layers)]
    outputs = []
    for num_tokens in steps:
        step = []
        for layer in range(layers):
            k = torch.randn(B, H, num_tokens, D, generator=generator).to(device)
            v = torch.randn(B, H, num_tokens, D, generator=generator).to(device)
            written[layer][0].append(k)
            written[layer][1].append(v)
            K, V = kv.layers[layer].update(k, v)
            step.append((K.clone(), V.clone()))  # clone: views are only valid until later writes
        outputs.append(step)
    return written, outputs


# ---- placement -----------------------------------------------------------------------

def test_plan_gpu_layers():
    layer_bytes = per_layer(256)
    assert plan_gpu_layers(4, layer_bytes, math.inf) == 4
    assert plan_gpu_layers(4, layer_bytes, 4 * layer_bytes) == 4  # exactly fits: no staging needed
    assert plan_gpu_layers(4, layer_bytes, 0) == 0
    assert plan_gpu_layers(4, layer_bytes, 3 * layer_bytes) == 1  # 1 resident + 2 staging buffers
    assert plan_gpu_layers(4, layer_bytes, 2.5 * layer_bytes) == 0
    assert plan_gpu_layers(4, 0, 0) == 4  # nothing allocated yet


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("budget_layers", [math.inf, 3, 2.5, 0])
def test_layers_return_everything_written(device, budget_layers):
    layers, chunk = 4, 8
    budget = None if budget_layers == math.inf else budget_layers * per_layer(chunk) / 2**30
    metrics = Metrics()
    kv = StreamingKVCache(layers, torch.device(device), budget, chunk=chunk, metrics=metrics)
    steps = [5] + [1] * 6  # prefill 5, then decode across the 8-token chunk boundary
    written, outputs = run_layers(kv, steps, layers, device)
    num_written = 0
    for index, num_tokens in enumerate(steps):
        num_written += num_tokens
        for layer in range(layers):
            K, V = outputs[index][layer]
            assert torch.equal(K, torch.cat(written[layer][0][: index + 1], dim=-2))
            assert torch.equal(V, torch.cat(written[layer][1][: index + 1], dim=-2))
            assert K.shape == (B, H, num_written, D)
    assert kv.get_seq_length() == num_written == 11 and kv.cap == 16
    assert kv.layers[0].get_mask_sizes(1) == (12, 0)  # kv_length = n + query, offset 0
    assert metrics.kv_steps == len(steps)
    if budget_layers == math.inf:
        assert kv.n_gpu == layers and metrics.kv_bytes_h2d == 0 and metrics.kv_spilled_layers == 0
    else:
        assert kv.n_gpu < layers and metrics.kv_bytes_h2d > 0 and metrics.kv_bytes_d2h > 0
        assert kv.n_gpu == plan_gpu_layers(layers, per_layer(kv.cap), budget * 2**30)
    kv.close()


@pytest.mark.parametrize("device", DEVICES)
def test_spill_grows_with_context_and_keeps_values(device):
    """A budget that holds every layer at cap 8 but only some at cap 16: layers spill mid-request."""
    layers, chunk = 4, 8
    budget = 4 * per_layer(chunk) / 2**30
    kv = StreamingKVCache(layers, torch.device(device), budget, chunk=chunk)
    history = []
    generator = torch.Generator().manual_seed(5)
    written = [[] for _ in range(layers)]
    for step in range(20):
        for layer in range(layers):
            k = torch.randn(B, H, 1, D, generator=generator).to(device)
            written[layer].append(k)
            K, _ = kv.layers[layer].update(k, k)
            assert torch.equal(K, torch.cat(written[layer], dim=-2))
        history.append(kv.n_gpu)
    assert history[0] == layers and history[-1] < layers  # spilled once the context outgrew the budget
    assert all(before >= after for before, after in zip(history, history[1:]))  # never moves back
    assert kv.layers[0].get_seq_length() == 20
    kv.close()
    assert kv.dev == [None] * layers and kv.staging == [None, None]


def test_unsupported_crop():
    kv = StreamingKVCache(2, torch.device("cpu"))
    with pytest.raises(NotImplementedError):
        kv.layers[0].crop(-1)


# ---- the model --------------------------------------------------------------------------

def decode_logits(store, device, kv_factory, steps=12, device_slots=4, predictor="none"):
    model, runtime, config = load_offloaded_model(store, device=device, predictor=predictor,
                                                  device_slots=device_slots, host_slots=0, workers=2)
    ids = torch.randint(3, 128, (1, 12), generator=torch.Generator().manual_seed(1)).to(device)
    kv = kv_factory(config)
    runtime.begin_request()
    out = model(input_ids=ids, past_key_values=kv, use_cache=True)
    runtime.end_prefill()
    got = [out.logits[:, -1]]
    for _ in range(steps - 1):
        out = model(input_ids=got[-1].argmax(-1).view(1, 1), past_key_values=kv, use_cache=True)
        got.append(out.logits[:, -1])
    if isinstance(kv, StreamingKVCache):
        kv.close()
    runtime.cache.close()
    return torch.stack(got), runtime.cache.metrics


# GiB. Tiny models: 3 layers, K/V of [1, 2, cap, 8] fp32 = 128·cap bytes per layer.
# 6144 B holds all 3 layers at cap 16 (the 12-token prompt) but none at cap 24, so every layer
# spills in the middle of decoding; 0 streams every layer from the first step.
BUDGETS = [None, 6144 / 2**30, 0.0]


@torch.inference_mode()
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_streaming_kv_matches_reference_and_is_exact(tiny_stores, arch, device):
    reference, store = tiny_stores[arch]
    reference.to(device)
    ids = torch.randint(3, 128, (1, 12), generator=torch.Generator().manual_seed(1)).to(device)
    expected = greedy(reference, ids, 12, DynamicCache(config=reference.config))
    results = {}
    for budget in BUDGETS:
        factory = lambda config, budget_gb=budget: StreamingKVCache(  # noqa: E731
            config.num_hidden_layers, torch.device(device), budget_gb, chunk=8, metrics=Metrics())
        logits, _ = decode_logits(store, device, factory)
        torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-5)
        results[budget] = logits
    for budget in BUDGETS[1:]:
        assert torch.equal(results[budget], results[None]), budget  # spilling is bitwise exact


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm GPU")
@torch.inference_mode()
def test_cuda_streaming_under_expert_churn(tiny_stores):
    """All layers streamed, buffers regrown every 4 tokens, 2 expert slots, a predictor prefetching."""
    _, store = tiny_stores["qwen2_moe"]
    make_factory = lambda chunk, budget: (lambda config: StreamingKVCache(  # noqa: E731
        config.num_hidden_layers, torch.device("cuda"), budget, chunk=chunk))
    resident, _ = decode_logits(store, "cuda", make_factory(4, None), steps=40, device_slots=2, predictor="combined")
    for _ in range(3):
        streamed, _ = decode_logits(store, "cuda", make_factory(4, 0.0), steps=40, device_slots=2, predictor="combined")
        assert torch.equal(streamed, resident)


# ---- entry points ----------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
def test_engine_kv_budget(tiny_stores, device):
    from moeprefetch.generate import Engine

    _, store = tiny_stores["olmoe"]
    outputs = {}
    for budget in (None, 0.0):
        engine = Engine(store, device=device, predictor="combined", device_slots=4, host_slots=0,
                        workers=2, kv_gpu_gb=budget, kv_chunk=8)
        outputs[budget] = engine.generate_ids(engine.encode(PROMPT, chat=False), 10, stop_at_eos=False)
        metrics = engine.metrics
        if budget is None and device == "cuda":  # unlimited StreamingKVCache: nothing spills
            assert isinstance(engine.kv, StreamingKVCache)
            assert metrics.kv_spilled_layers == 0
            assert metrics.kv_bytes_h2d == 0
        elif budget is None:
            assert isinstance(engine.kv, DynamicCache) and metrics.kv_steps == 0
        else:
            assert metrics.kv_spilled_layers == 3 and metrics.kv_bytes_h2d > 0  # all 3 tiny layers streamed
            assert engine.metrics.summary()["kv_spilled_layers"] == 3
        engine.close()
        assert engine.kv is None
    assert outputs[None] == outputs[0.0]


def test_cli_flags(tiny_stores, tmp_path, capsys):
    import main
    from bench.run_bench import main as bench_main

    _, store = tiny_stores["granitemoe"]
    main.main(["generate", "--store", str(store), "-p", PROMPT, "--no-chat", "--device", "cpu",
               "--max-new-tokens", "4", "--gpu-expert-gb", "0.0001", "--workers", "2", "--stats",
               "--kv-gpu-gb", "0"])
    stderr = capsys.readouterr().err
    assert '"kv_spilled_layers": 3' in stderr and "kv=0.0 GB" in stderr

    prompts = tmp_path / "p.jsonl"
    prompts.write_text('{"prompt": "w10 w11 w12"}\n')
    out = tmp_path / "res.csv"
    bench_main(["--store", str(store), "--predictors", "none", "--budgets", "0.3", "--prompts", str(prompts),
                "--max-new-tokens", "4", "--device", "cpu", "--workers", "2", "--kv-gpu-gb", "0",
                "--out", str(out)])
    header, row = out.read_text().splitlines()
    columns = dict(zip(header.split(","), row.split(",")))
    assert columns["kv_gpu_gb"] == "0.0" and float(columns["kv_spilled_layers"]) == 3


@pytest.mark.parametrize("device", DEVICES)
def test_mid_request_spill_in_model(tiny_stores, device):
    _, store = tiny_stores["mixtral"]
    seen = []

    class Spy(StreamingKVCache):
        def begin_step(self, new_tokens, key_states):
            super().begin_step(new_tokens, key_states)
            seen.append(self.n_gpu)

    with torch.inference_mode():
        decode_logits(store, device, lambda config: Spy(config.num_hidden_layers, torch.device(device),
                                                        BUDGETS[1], chunk=8))
    assert seen[0] == 3 and seen[-1] == 0  # all resident for the prompt, all streamed later


def test_compare_and_chat_accept_kv_budget(tiny_stores, tmp_path, monkeypatch, capsys):
    from moeprefetch import chat, compare

    _, store = tiny_stores["olmoe"]
    monkeypatch.setattr(compare, "SESSIONS", tmp_path / "sessions")
    lines = iter(["w10 w11 w12", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _="": next(lines))
    compare.main(["--store", str(store), "--device", "cpu", "--gpu-gb", "0.001", "--host-gb", "0.001",
                  "--max-new-tokens", "5", "--first", "model", "--kv-gpu-gb", "0"])
    out = capsys.readouterr().out
    assert "0.0 GB VRAM for KV" in out and "KV layers in RAM (avg)" in out
    assert "outputs identical: 1/1" in out

    lines = iter(["w10 w11", "/stats", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _="": next(lines))
    chat.main(["--store", str(store), "--device", "cpu", "--gpu-gb", "0.001", "--host-gb", "0",
               "--max-new-tokens", "3", "--kv-gpu-gb", "0", "--mode", "raw"])
    assert '"kv_spilled_layers": 3' in capsys.readouterr().out
