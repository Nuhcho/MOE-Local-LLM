"""NF4 expert stores: the format, the converter, the cache's dequant path and exactness.

Exactness for a quantized store means: the offloaded NF4 model must match the Hugging Face
model whose expert weights were replaced by the *dequantized* NF4 weights. (It can't match
the original fp32 model; the quality test only bounds that difference.)
"""

import json

import pytest
import torch
from transformers import AutoModelForCausalLM, DynamicCache

from moeprefetch.adapters import ExpertTensor, get_adapter
from moeprefetch.cache import ExpertCache, slots_for_budget
from moeprefetch.convert import convert
from moeprefetch.model import load_offloaded_model
from moeprefetch import nf4_kernel
from moeprefetch.quant import (NF4, Dequantizer, dequantize, nf4_quantize, pack_nibbles,
                               split_quant_record, unpack_nibbles)
from moeprefetch.store import ExpertStore, StoreLayout

from .conftest import CONFIGS, make_tiny
from .test_equivalence import DEVICES, greedy
from .test_smoke import PROMPT, add_tokenizer

SILENT = dict(log=lambda *_: None)


@pytest.fixture(scope="module")
def tiny_nf4(tmp_path_factory):
    """Per architecture: (HF checkpoint dir, fp32 store, NF4 store)."""
    out = {}
    for name in sorted(CONFIGS):
        root = tmp_path_factory.mktemp(name)
        _, fp32 = make_tiny(name, root)
        nf4 = root / "nf4"
        convert(str(root / "hf"), nf4, dtype="float32", quant="nf4", **SILENT)
        add_tokenizer(nf4)
        out[name] = (root / "hf", fp32, nf4)
    return out


def dequantized_reference(hf_dir, nf4_store):
    """The HF model with every expert weight replaced by its dequantized NF4 value."""
    ref = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float32).eval()
    adapter = get_adapter(ref.config)
    store = ExpertStore(nf4_store)
    I = store.layout.intermediate
    filled = set()

    def part(layer, e, name):
        gu, down = store.read(layer, e)
        return {"gate": gu[:I], "up": gu[I:], "gate_up": gu, "down": down}[name]

    with torch.no_grad():
        for key, param in ref.state_dict().items():
            et = adapter.locate(key)
            if not isinstance(et, ExpertTensor):
                continue
            experts = range(param.shape[0]) if et.expert is None else [et.expert]
            for e in experts:
                dst = param[e] if et.expert is None else param
                dst.copy_(part(et.layer, e, et.part).reshape(dst.shape))
                filled.update({(et.layer, e, p) for p in (("gate", "up") if et.part == "gate_up" else (et.part,))})
    layout = store.layout
    assert len(filled) == len(layout.moe_layers) * layout.num_experts * 3  # every expert part replaced
    store.close()
    return ref


# ---- the NF4 format ---------------------------------------------------------------

def test_nf4_levels():
    assert NF4.numel() == 16 and torch.all(NF4[1:] > NF4[:-1])
    assert NF4[0] == -1 and NF4[-1] == 1 and (NF4 == 0).sum() == 1


def test_nibbles_roundtrip_and_order():
    codes = torch.arange(16, dtype=torch.uint8).repeat(32)
    assert torch.equal(unpack_nibbles(pack_nibbles(codes)), codes)
    assert pack_nibbles(torch.tensor([3, 12], dtype=torch.uint8)).item() == 3 | (12 << 4)  # even = low nibble
    every_byte = torch.arange(256, dtype=torch.uint8)
    assert torch.equal(pack_nibbles(unpack_nibbles(every_byte)), every_byte)
    with pytest.raises(ValueError):
        pack_nibbles(torch.zeros(3, dtype=torch.uint8))


def _roundtrip(w, G=64, dtype=torch.float32):
    codes, absmax = nf4_quantize(w, G)
    record = torch.cat([codes, absmax.view(torch.uint8)])
    return dequantize(record, w.numel(), G, dtype)


def test_levels_times_scale_roundtrip_exactly():
    scales = torch.tensor([0.5, 3.0, 1e-3, 7.25])
    w = (NF4.repeat(4, 4) * scales[:, None]).reshape(-1)  # 4 groups of 64 exact levels
    assert torch.equal(_roundtrip(w), w)


def test_quantization_error_bound_and_special_groups():
    torch.manual_seed(0)
    w = torch.randn(64 * 50) * 0.02
    w[:64] = 0  # an all-zero group
    deq = _roundtrip(w)
    assert torch.equal(deq[:64], torch.zeros(64))
    groups, dgroups = w.view(-1, 64), deq.view(-1, 64)
    absmax = groups.abs().amax(1)
    max_gap = (NF4[1:] - NF4[:-1]).max()
    assert torch.all((groups - dgroups).abs() <= absmax[:, None] * max_gap / 2 + 1e-12)
    peak = groups.abs().argmax(1)  # the largest-magnitude weight of each group is exact
    rows = torch.arange(len(groups))
    assert torch.equal(dgroups[rows, peak], groups[rows, peak])
    with pytest.raises(ValueError):
        nf4_quantize(torch.zeros(100), 64)


def test_groups_never_cross_parts():
    """Quantizing gate and up separately == quantizing fused gate_up (per-expert vs fused checkpoints)."""
    torch.manual_seed(1)
    gate, up = torch.randn(16, 32), torch.randn(16, 32)
    c_fused, a_fused = nf4_quantize(torch.cat([gate, up]))
    (cg, ag), (cu, au) = nf4_quantize(gate), nf4_quantize(up)
    assert torch.equal(c_fused, torch.cat([cg, cu])) and torch.equal(a_fused, torch.cat([ag, au]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_dequantizer_matches_dequantize(dtype):
    w = torch.randn(64 * 12, generator=torch.Generator().manual_seed(2))
    codes, absmax = nf4_quantize(w)
    record = torch.cat([codes, absmax.view(torch.uint8)])
    out = torch.empty(w.numel(), dtype=dtype)
    Dequantizer(w.numel(), 64, "cpu").dequantize_into(record, out)
    assert torch.equal(out, dequantize(record, w.numel(), 64, dtype))
    got_codes, got_absmax = split_quant_record(record, w.numel(), 64)
    assert torch.equal(got_codes, codes) and torch.equal(got_absmax, absmax)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_dequant_bitwise_equals_cpu(dtype):
    w = torch.randn(64 * 3 * 32, generator=torch.Generator().manual_seed(3)) * 0.05
    codes, absmax = nf4_quantize(w)
    record = torch.cat([codes, absmax.view(torch.uint8)])
    cpu = dequantize(record, w.numel(), 64, dtype)
    gpu = dequantize(record.cuda(), w.numel(), 64, dtype)
    assert torch.equal(gpu.cpu(), cpu)
    gpu_codes, _ = nf4_quantize(w.cuda())  # quantizing on the GPU gives the same codes
    assert torch.equal(gpu_codes.cpu(), codes)



@pytest.mark.skipif(not (torch.cuda.is_available() and nf4_kernel.AVAILABLE), reason="needs a GPU and Triton")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("n_groups,group", [(1, 64), (3 * 37, 64), (4096 * 3 // 64 + 5, 64), (50, 128)])
def test_fused_kernel_bitwise_equals_torch_path(dtype, n_groups, group):
    g = torch.Generator().manual_seed(n_groups)
    w = torch.randn(n_groups * group, generator=g)
    w[:group] = 0  # an all-zero group
    if n_groups > 2:
        w[group:2 * group] *= 3e4  # huge scale: bf16/fp16 rounding (and fp16 overflow) paths
        w[2 * group:3 * group] *= 1e-6  # tiny scale
    codes, absmax = nf4_quantize(w, group)
    pad = torch.full((4096,), 0xAB, dtype=torch.uint8)  # device slots are padded records
    record = torch.cat([codes, absmax.view(torch.uint8), pad]).cuda()
    fused = torch.full((w.numel(),), 7.0, dtype=dtype, device="cuda")
    plain = torch.empty_like(fused)
    Dequantizer(w.numel(), group, "cuda").dequantize_into(record, fused)
    Dequantizer(w.numel(), group, "cuda", fused=False).dequantize_into(record, plain)
    assert torch.equal(fused.cpu().view(torch.uint8), plain.cpu().view(torch.uint8))  # bit patterns


def test_fused_kernel_off_on_cpu_and_by_flag():
    out = torch.empty(64)
    assert not nf4_kernel.usable(out)  # CPU tensors keep the torch path
    assert Dequantizer(64, 64, "cpu", fused=False).fused is False


# ---- layout and converter -----------------------------------------------------------

def test_layout_sizes_and_backward_compat(tiny_nf4, tmp_path):
    _, fp32, nf4 = tiny_nf4["olmoe"]
    q = StoreLayout.load(nf4 / "index.json")
    numel = q.numel
    assert q.quant == "nf4" and q.group_size == 64 and q.dtype == "float32"
    assert q.payload_bytes == numel // 2 + 4 * numel // 64
    assert q.record_bytes % 4096 == 0 and q.record_bytes >= q.payload_bytes
    assert (q.slot_dtype, q.slot_numel) == (torch.uint8, q.payload_bytes)
    assert q.quant_part_offsets(0) == (0, numel // 2)
    assert q.quant_part_offsets(2 * q.intermediate * q.hidden) == (numel // 3, numel // 2 + 4 * (2 * numel // 3) // 64)
    with pytest.raises(ValueError):
        q.quant_part_offsets(10)

    # an index.json written before NF4 existed (no quant/group_size keys) loads as a plain store
    old = json.loads((fp32 / "index.json").read_text())
    old.pop("quant"), old.pop("group_size")
    (tmp_path / "index.json").write_text(json.dumps(old))
    plain = StoreLayout.load(tmp_path / "index.json")
    assert plain.quant is None and (plain.slot_dtype, plain.slot_numel) == (torch.float32, plain.numel)
    assert plain.payload_bytes == plain.numel * 4


def test_store_read_returns_dequantized_weights(tiny_nf4):
    _, fp32, nf4 = tiny_nf4["mixtral"]
    a, b = ExpertStore(fp32), ExpertStore(nf4)
    for layer in a.layout.moe_layers:
        for e in (0, 5):
            orig, deq = a.read(layer, e), b.read(layer, e)
            for o, d in zip(orig, deq):
                codes, absmax = nf4_quantize(o)
                expected = dequantize(torch.cat([codes, absmax.view(torch.uint8)]), o.numel(), 64, o.dtype)
                assert torch.equal(d.reshape(-1), expected) and d.shape == o.shape
                assert not torch.equal(d, o)  # really quantized
    a.close(), b.close()


def test_convert_rejects_bad_options(tiny_nf4, tmp_path):
    hf, _, _ = tiny_nf4["olmoe"]
    with pytest.raises(ValueError, match="unknown quant"):
        convert(str(hf), tmp_path / "x", quant="int3", **SILENT)
    with pytest.raises(ValueError, match="group size"):
        convert(str(hf), tmp_path / "y", quant="nf4", group_size=48, **SILENT)  # I*H = 512


# ---- the cache and the model ----------------------------------------------------------

def test_cache_holds_packed_experts(tiny_nf4):
    _, fp32, nf4 = tiny_nf4["qwen2_moe"]
    a, b = ExpertStore(fp32), ExpertStore(nf4)
    gb = 64 * a.layout.payload_bytes / 2**30
    assert slots_for_budget(gb, b) >= 3 * slots_for_budget(gb, a)  # fp32 -> ~7x, bf16 -> ~3.5x
    cache = ExpertCache(b, torch.device("cpu"), device_slots=4, host_slots=0, workers=1)
    assert cache.dev_buf.dtype == torch.uint8 and cache.dev_buf.shape[1] == b.layout.payload_bytes
    gu, down = cache.get((b.layout.moe_layers[0], 3))
    ref_gu, ref_down = b.read(b.layout.moe_layers[0], 3)
    assert torch.equal(gu, ref_gu) and torch.equal(down, ref_down)
    cache.release((b.layout.moe_layers[0], 3))
    cache.close()
    assert cache.scratch is None
    a.close()


@torch.inference_mode()
@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("predictor", ["none", "combined"])
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_nf4_matches_dequantized_reference(tiny_nf4, arch, predictor, device, fused):
    # fused: decode multiplies straight from packed weights on CUDA (equal up to rounding,
    # within this fp32 tolerance); not fused: unpack then F.linear (the exact path)
    if fused and device == "cpu":
        pytest.skip("the fused path is GPU-only; CPU always unpacks")
    hf, _, nf4 = tiny_nf4[arch]
    reference = dequantized_reference(hf, nf4).to(device)
    ids = torch.randint(3, 128, (1, 12), generator=torch.Generator().manual_seed(1)).to(device)
    expected = greedy(reference, ids, 6, DynamicCache(config=reference.config))

    for slots in (2, 5):  # 2 = constant churn through the device tier
        model, runtime, config = load_offloaded_model(nf4, device=device, predictor=predictor,
                                                      device_slots=slots, host_slots=0, workers=2)
        runtime.nf4_fused = fused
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
        assert (runtime._decoder is not None) == (fused and nf4_kernel.AVAILABLE)  # the path we meant
        runtime.cache.close()


@torch.inference_mode()
def test_nf4_quality_close_to_original(tiny_nf4):
    """NF4 changes outputs a little, never a lot: bound KL and require top-1 agreement."""
    from bench.quant_quality import compare_logprobs

    for arch in sorted(CONFIGS):
        hf, _, nf4 = tiny_nf4[arch]
        original = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32).eval()
        quantized = dequantized_reference(hf, nf4)
        ids = torch.randint(3, 128, (1, 32), generator=torch.Generator().manual_seed(4))
        lp = [torch.log_softmax(m(input_ids=ids).logits[0, :-1].float(), -1) for m in (original, quantized)]
        stats = compare_logprobs(lp[0], lp[1], ids[0, 1:])
        assert stats["kl"] < 1e-3, (arch, stats)
        assert stats["top1"] >= 0.9, (arch, stats)


# ---- entry points -------------------------------------------------------------------

def test_convert_cli_and_generate(tiny_nf4, tmp_path, capsys):
    import main

    hf, _, _ = tiny_nf4["granitemoe"]
    out = tmp_path / "cli-nf4"
    main.main(["convert", str(hf), "--out", str(out), "--dtype", "float32", "--quant", "nf4"])
    assert StoreLayout.load(out / "index.json").quant == "nf4"
    add_tokenizer(out)
    main.main(["generate", "--store", str(out), "-p", PROMPT, "--no-chat", "--device", "cpu",
               "--max-new-tokens", "4", "--gpu-expert-gb", "0.0001", "--workers", "2", "--stats"])
    assert '"tokens": 4' in capsys.readouterr().err


def test_bench_and_quality_on_nf4(tiny_nf4, tmp_path, capsys):
    from bench.run_bench import main as bench_main

    _, fp32, nf4 = tiny_nf4["olmoe"]
    add_tokenizer(fp32)
    prompts = tmp_path / "p.jsonl"
    prompts.write_text('{"prompt": "w10 w11 w12"}\n{"prompt": "w20 w21"}\n')
    bench_main(["--store", str(nf4), "--predictors", "none", "combined", "--budgets", "0.3",
                "--prompts", str(prompts), "--max-new-tokens", "4", "--device", "cpu",
                "--workers", "2", "--out", str(tmp_path / "b.csv")])
    assert len((tmp_path / "b.csv").read_text().splitlines()) == 3

    import main

    res_file = tmp_path / "q.json"
    main.main(["quality", "--store", str(fp32), "--store-b", str(nf4), "--prompts", str(prompts),
               "--gen-tokens", "6", "--device", "cpu", "--out", str(res_file)])
    summary = json.loads(res_file.read_text())["summary"]
    assert summary["positions"] == 12 and 0 <= summary["kl"] < 1e-2 and summary["top1"] >= 0.5
    assert "top-1 agreement" in capsys.readouterr().out
    capsys.readouterr()
    main.main(["quality", "--store", str(fp32), "--store-b", str(fp32), "--prompts", str(prompts),
               "--gen-tokens", "6", "--device", "cpu"])
    assert "top-1 agreement 100.0%" in capsys.readouterr().out  # a store compared with itself


# ---- fused NF4 decode (nf4_kernel.LayerDecoder) ---------------------------------------------

NEEDS_FUSED = pytest.mark.skipif(not (torch.cuda.is_available() and nf4_kernel.AVAILABLE),
                                 reason="needs a GPU and Triton")


class _Layout:
    def __init__(self, H, I, G=64):
        self.hidden, self.intermediate, self.group_size = H, I, G
        self.gate_up_numel, self.numel = 2 * I * H, 3 * I * H


def _unpacked_layer(layout, dev_buf, slots, positions, topw, x):
    """The exact path: unpack each expert, F.linear, then out += w * y in the given order."""
    import torch.nn.functional as F
    from moeprefetch.store import split_record

    dq = Dequantizer(layout.numel, layout.group_size, x.device, fused=False)
    out = torch.zeros_like(x)
    for slot, p in zip(slots, positions):
        gu, down = split_record(dq.dequantize_into(dev_buf[slot], torch.empty(layout.numel, dtype=x.dtype,
                                                                               device=x.device)), layout)
        gate, up = F.linear(x, gu).chunk(2, dim=-1)
        out += (F.linear(F.silu(gate) * up, down) * topw[:1, p : p + 1]).to(out.dtype)
    return out


@NEEDS_FUSED
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("H,I", [(256, 128), (2048, 1408), (32, 16), (96, 40)])
def test_layer_decoder_matches_unpacked_path(dtype, H, I):
    g = torch.Generator().manual_seed(H + I)
    layout = _Layout(H, I)
    n_slots, payload = 10, layout.numel // 2 + 4 * layout.numel // 64
    dev_buf = torch.zeros((n_slots, payload + 64), dtype=torch.uint8)  # padded rows, like the cache
    for s in range(n_slots):
        codes, absmax = nf4_quantize(torch.randn(layout.numel, generator=g) * 0.05)
        dev_buf[s, :payload] = torch.cat([codes, absmax.view(torch.uint8)])
    dev_buf = dev_buf.cuda()
    x = (torch.randn(1, H, generator=g)).to(dtype).cuda()
    topw = torch.rand(1, 8, generator=g).cuda()
    slots, positions = [7, 2, 9, 0, 4, 5, 1, 3], [3, 0, 6, 1, 7, 2, 5, 4]
    dec = nf4_kernel.LayerDecoder(layout, dev_buf, NF4.cuda())
    want = _unpacked_layer(layout, dev_buf, slots, positions, topw, x)
    got = dec.run(x, slots, positions, topw)
    two = dec.run(x, slots[5:], positions[5:], topw, dec.run(x, slots[:5], positions[:5], topw))  # 2 batches
    tol = {torch.float32: (1e-5, 1e-6), torch.float16: (4e-3, 1e-3), torch.bfloat16: (3e-2, 1e-2)}[dtype]
    scale = want.abs().max().item()
    for y in (got, two):
        assert y.dtype == dtype and y.shape == (1, H)
        torch.testing.assert_close(y.float(), want.float(), rtol=tol[0], atol=tol[1] * scale)


def test_layer_decoder_falls_back_where_it_cannot_run():
    from transformers.activations import ACT2FN

    layout, buf = _Layout(32, 16), torch.zeros((2, 1024), dtype=torch.uint8)
    silu, gelu = ACT2FN["silu"], ACT2FN["gelu"]
    assert not nf4_kernel.LayerDecoder.supports(layout, buf, silu, torch.zeros(1, 32))  # CPU
    if torch.cuda.is_available():
        gpu = buf.cuda()
        assert not nf4_kernel.LayerDecoder.supports(layout, gpu, silu, torch.zeros(2, 32, device="cuda"))  # prefill
        assert not nf4_kernel.LayerDecoder.supports(layout, gpu, gelu, torch.zeros(1, 32, device="cuda"))
        assert nf4_kernel.LayerDecoder.supports(layout, gpu, silu, torch.zeros(1, 32, device="cuda")) == \
            nf4_kernel.AVAILABLE


@NEEDS_FUSED
@torch.inference_mode()
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_fused_decode_same_tokens_bf16(arch, tmp_path):
    from transformers import DynamicCache

    make_tiny(arch, tmp_path)
    convert(str(tmp_path / "hf"), tmp_path / "nf4", dtype="bfloat16", quant="nf4", **SILENT)
    runs = {}
    for fused in (True, False):
        model, runtime, config = load_offloaded_model(tmp_path / "nf4", device="cuda", predictor="combined",
                                                      device_slots=3, host_slots=0, workers=2)
        runtime.nf4_fused = fused
        ids = torch.randint(3, 128, (1, 10), generator=torch.Generator().manual_seed(0)).cuda()
        runtime.begin_request()
        kv = DynamicCache(config=config)
        out = model(input_ids=ids, past_key_values=kv, use_cache=True)
        runtime.end_prefill()
        logits, toks = [out.logits[:, -1]], []
        for _ in range(8):
            t = logits[-1].argmax(-1)
            toks.append(int(t))
            out = model(input_ids=t.view(1, 1), past_key_values=kv, use_cache=True)
            logits.append(out.logits[:, -1])
        runs[fused] = (toks, torch.stack(logits).float())
        runtime.cache.close()
    assert runs[True][0] == runs[False][0]  # same greedy text
    torch.testing.assert_close(runs[True][1], runs[False][1], rtol=3e-2, atol=3e-2)
