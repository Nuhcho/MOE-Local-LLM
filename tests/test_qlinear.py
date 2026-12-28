"""Quantized resident weights (moeprefetch/qlinear.py): attention, shared experts, lm_head, embedding.

Exactness means: with the exact path (nf4_fused = False), the offloaded model matches the HF model
whose quantized weights were replaced by their dequantized values w'. The fused decode GEMVs only
change the fp32 sum order: within tolerance and the same greedy tokens.
"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, DynamicCache

from moeprefetch import nf4_kernel, qlinear
from moeprefetch.generate import Engine
from moeprefetch.model import default_budgets, load_offloaded_model
from moeprefetch.qlinear import PinnedEmbedding, QuantLinear, check_spec, parse_spec, quant_targets
from moeprefetch.store import ExpertStore

from .conftest import CONFIGS, make_tiny
from .test_equivalence import DEVICES, greedy
from .test_quant import NEEDS_FUSED
from .test_smoke import add_tokenizer

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm GPU")


@pytest.fixture(scope="module")
def tiny_stores(tmp_path_factory):
    """Per architecture: (HF checkpoint dir, fp32 store with tokenizer)."""
    out = {}
    for name in sorted(CONFIGS):
        root = tmp_path_factory.mktemp(name)
        _, store = make_tiny(name, root)
        add_tokenizer(store)
        out[name] = (root / "hf", store)
    return out


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("mode", ["nf4", "int8"])
@pytest.mark.parametrize("device", DEVICES)
def test_exact_path_is_f_linear_of_dequantized(mode, device, bias):
    g = torch.Generator().manual_seed(0)
    w, b = torch.randn(96, 128, generator=g) * 0.05, torch.randn(96, generator=g) if bias else None
    q = QuantLinear(128, 96, mode).load(w, b, device)
    q.runtime = type("R", (), {"nf4_fused": False})()
    x = torch.randn(5, 128, generator=g).to(device)
    deq = q.dequantized()
    assert deq.shape == (96, 128) and deq.dtype == torch.float32
    assert torch.equal(q(x), F.linear(x, deq, q.bias))
    assert (deq - w.to(device)).abs().max() < (0.2 if mode == "nf4" else 0.01) * w.abs().max()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("device", DEVICES)
def test_int8_in_blocks_equals_all_at_once(device, dtype, monkeypatch):
    monkeypatch.setattr(qlinear, "INT8_BLOCK", 7 * 64)  # 7 rows at a time: the last block is short
    w = (torch.randn(100, 64, generator=torch.Generator().manual_seed(0)) * 0.05).to(dtype)
    w[3] = 0  # an all-zero row
    q = QuantLinear(64, 100, "int8").load(w, None, device)

    wf = w.to(device).float()
    scale = wf.abs().amax(dim=1) / 127.0
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    assert torch.equal(q.scales, scale)
    assert torch.equal(q.codes, torch.round(wf / scale[:, None]).clamp_(-127, 127).to(torch.int8))


@CUDA
def test_int8_load_needs_little_extra_vram():
    w = torch.randn(65536, 2048).to(torch.bfloat16)  # 0.5 GB in fp32
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    q = QuantLinear(2048, 65536, "int8").load(w, None, torch.device("cuda"))
    final = q.codes.numel() + 4 * q.scales.numel()
    assert torch.cuda.max_memory_allocated() - before - final < 300 * 2**20  # was 1.6 GB


@NEEDS_FUSED
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("mode", ["nf4", "int8"])
@pytest.mark.parametrize("N,K", [(2048, 2048), (5632, 2048), (96, 128), (40000, 256), (64, 100)])
def test_fused_gemv_matches_exact(mode, dtype, N, K):
    g = torch.Generator().manual_seed(N)
    w = (torch.randn(N, K, generator=g) * 0.05).to(dtype)
    b = torch.randn(N, generator=g).to(dtype)
    q = QuantLinear(K, N, mode).load(w, b, "cuda")
    x = torch.randn(1, 1, K, generator=g).to(dtype).cuda()
    got = q(x)
    want = F.linear(x, q.dequantized(), q.bias)
    tol = {torch.float32: (1e-5, 1e-6), torch.bfloat16: (3e-2, 1e-2)}[dtype]
    assert got.shape == (1, 1, N) and got.dtype == dtype
    torch.testing.assert_close(got.float(), want.float(), rtol=tol[0], atol=tol[1] * want.abs().max().item())


@CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_pinned_embedding_is_exact(dtype):
    w = torch.randn(1000, 96).to(dtype)
    emb = PinnedEmbedding(1000, 96).load(w)
    assert emb.table.is_pinned()
    ids = torch.tensor([[5, 999, 0, 5, 17]], device="cuda")
    assert torch.equal(emb(ids).cpu(), F.embedding(ids.cpu(), w))
    assert torch.equal(emb(ids.cpu()), F.embedding(ids.cpu(), w))


def _reference(hf_dir, model):
    """The HF model with every quantized weight replaced by the offloaded model's w'."""
    ref = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float32).eval()
    n = 0
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, QuantLinear):
                deq = mod.dequantized().cpu().float()
                if name == "lm_head":  # untie: the embedding stays unquantized
                    ref.lm_head.weight = nn.Parameter(deq.clone())
                else:
                    ref.get_submodule(name).weight.copy_(deq)
                n += 1
    return ref, n


def _decode(model, runtime, config, ids, steps=6):
    runtime.begin_request()
    kv = DynamicCache(config=config)
    out = model(input_ids=ids, past_key_values=kv, use_cache=True)
    runtime.end_prefill()
    got = [out.logits[:, -1]]
    for _ in range(steps - 1):
        out = model(input_ids=got[-1].argmax(-1).view(1, 1), past_key_values=kv, use_cache=True)
        got.append(out.logits[:, -1])
    return torch.stack(got)


@torch.inference_mode()
@pytest.mark.parametrize("mode", ["nf4", "int8", "int8,shared=nf4", "nf4,attn=int8,mlp=none"])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_resident_quant_matches_dequantized_reference(tiny_stores, arch, device, mode):
    hf, store = tiny_stores[arch]
    model, runtime, config = load_offloaded_model(store, device=device, predictor="none", device_slots=3,
                                                  host_slots=0, workers=2, resident_quant=mode)
    runtime.nf4_fused = False  # the exact path
    assert isinstance(model.model.embed_tokens, PinnedEmbedding)
    ref, n = _reference(hf, model)
    assert n >= 1 + 4 * config.num_hidden_layers  # lm_head + q/k/v/o per layer at least
    ids = torch.randint(3, 128, (1, 12), generator=torch.Generator().manual_seed(1)).to(device)
    expected = greedy(ref.to(device), ids, 6, DynamicCache(config=ref.config))
    torch.testing.assert_close(_decode(model, runtime, config, ids), expected, rtol=1e-5, atol=1e-5)
    runtime.cache.close()


@NEEDS_FUSED
@torch.inference_mode()
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_fused_resident_decode_same_tokens(tiny_stores, arch):
    _, store = tiny_stores[arch]
    runs = {}
    for fused in (True, False):
        model, runtime, config = load_offloaded_model(store, device="cuda", predictor="none", device_slots=3,
                                                      host_slots=0, workers=2, resident_quant="nf4")
        runtime.nf4_fused = fused
        ids = torch.randint(3, 128, (1, 10), generator=torch.Generator().manual_seed(0)).cuda()
        logits = _decode(model, runtime, config, ids, steps=8)
        runs[fused] = (logits.argmax(-1).flatten().tolist(), logits)
        runtime.cache.close()
    assert runs[True][0] == runs[False][0]
    torch.testing.assert_close(runs[True][1], runs[False][1], rtol=1e-4, atol=1e-4)


@NEEDS_FUSED
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_engine_graphs_with_resident_quant(tiny_stores, arch, monkeypatch):
    _, store = tiny_stores[arch]
    outs = {}
    for graphs in (True, False):
        if graphs:
            monkeypatch.delenv("MOE_NO_GRAPHS", raising=False)
        else:
            monkeypatch.setenv("MOE_NO_GRAPHS", "1")
        e = Engine(store, device="cuda", predictor="none", device_slots=3, host_slots=0, workers=2,
                   resident_quant="nf4")
        ids = torch.randint(3, 128, (1, 10), generator=torch.Generator().manual_seed(3)).cuda()
        outs[graphs] = e.generate_ids(ids, 12, stop_at_eos=False)
        if graphs:
            assert e._step  # graphs recorded with QuantLinear / PinnedEmbedding inside
        e.cache.close()
    assert outs[True] == outs[False]


@CUDA
def test_budget_counts_the_smaller_resident_weights(tiny_stores):
    _, store = tiny_stores["qwen2_moe"]
    s = ExpertStore(store)
    full = (store / "resident.safetensors").stat().st_size / 2**30
    d0, _ = default_budgets(torch.device("cuda"), s)
    d1, _ = default_budgets(torch.device("cuda"), s, resident_gb=full / 4)
    assert d1 >= d0
    s.close()


def test_parse_spec_groups_and_overrides():
    assert parse_spec("int8") == {"attn": "int8", "shared": "int8", "mlp": "int8"}
    assert parse_spec("int8,shared=nf4") == {"attn": "int8", "shared": "nf4", "mlp": "int8"}
    assert parse_spec("shared=nf4") == {"attn": "none", "shared": "nf4", "mlp": "none"}
    assert parse_spec("none") is None and parse_spec(None) is None and parse_spec("int8,attn=none,shared=none,mlp=none") is None
    for bad in ("int4", "int8,expert=nf4", "attn=fp8"):
        with pytest.raises(ValueError):
            check_spec(bad)


def test_quant_targets_follow_the_groups(tiny_stores):
    _, store = tiny_stores["qwen2_moe"]
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(store)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    moe = list(range(config.num_hidden_layers))
    t = quant_targets(model, moe, "mlp", "int8,shared=nf4")
    assert t and all((m == "nf4") == (".shared_expert." in n) for n, m in t.items())
    assert not any(".shared_expert_gate" in n or n.endswith(".gate") for n in t)  # gates stay
    t = quant_targets(model, moe, "mlp", "attn=nf4")
    assert t and all(".self_attn." in n and m == "nf4" for n, m in t.items())
