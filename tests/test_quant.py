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
    reference = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float32).eval()
    adapter = get_adapter(reference.config)
    store = ExpertStore(nf4_store)
    I = store.layout.intermediate
    filled = set()

    def part(layer, expert, name):
        gate_up, down = store.read(layer, expert)
        return {"gate": gate_up[:I], "up": gate_up[I:], "gate_up": gate_up, "down": down}[name]

    with torch.no_grad():
        for key, param in reference.state_dict().items():
            target = adapter.locate(key)
            if not isinstance(target, ExpertTensor):
                continue
            experts = range(param.shape[0]) if target.expert is None else [target.expert]
            for expert in experts:
                destination = param[expert] if target.expert is None else param
                destination.copy_(part(target.layer, expert, target.part).reshape(destination.shape))
                filled.update({(target.layer, expert, part_name)
                               for part_name in (("gate", "up") if target.part == "gate_up" else (target.part,))})
    layout = store.layout
    assert len(filled) == len(layout.moe_layers) * layout.num_experts * 3  # every expert part replaced
    store.close()
    return reference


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


def _roundtrip(weights, G=64, dtype=torch.float32):
    codes, absmax = nf4_quantize(weights, G)
    record = torch.cat([codes, absmax.view(torch.uint8)])
    return dequantize(record, weights.numel(), G, dtype)


def test_levels_times_scale_roundtrip_exactly():
    scales = torch.tensor([0.5, 3.0, 1e-3, 7.25])
    weights = (NF4.repeat(4, 4) * scales[:, None]).reshape(-1)  # 4 groups of 64 exact levels
    assert torch.equal(_roundtrip(weights), weights)


def test_quantization_error_bound_and_special_groups():
    torch.manual_seed(0)
    weights = torch.randn(64 * 50) * 0.02
    weights[:64] = 0  # an all-zero group
    dequantized = _roundtrip(weights)
    assert torch.equal(dequantized[:64], torch.zeros(64))
    groups, dgroups = weights.view(-1, 64), dequantized.view(-1, 64)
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
    (gate_codes, gate_absmax), (up_codes, up_absmax) = nf4_quantize(gate), nf4_quantize(up)
    assert torch.equal(c_fused, torch.cat([gate_codes, up_codes]))
    assert torch.equal(a_fused, torch.cat([gate_absmax, up_absmax]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_dequantizer_matches_dequantize(dtype):
    weights = torch.randn(64 * 12, generator=torch.Generator().manual_seed(2))
    codes, absmax = nf4_quantize(weights)
    record = torch.cat([codes, absmax.view(torch.uint8)])
    out = torch.empty(weights.numel(), dtype=dtype)
    Dequantizer(weights.numel(), 64, "cpu").dequantize_into(record, out)
    assert torch.equal(out, dequantize(record, weights.numel(), 64, dtype))
    got_codes, got_absmax = split_quant_record(record, weights.numel(), 64)
    assert torch.equal(got_codes, codes) and torch.equal(got_absmax, absmax)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_dequant_bitwise_equals_cpu(dtype):
    weights = torch.randn(64 * 3 * 32, generator=torch.Generator().manual_seed(3)) * 0.05
    codes, absmax = nf4_quantize(weights)
    record = torch.cat([codes, absmax.view(torch.uint8)])
    on_cpu = dequantize(record, weights.numel(), 64, dtype)
    on_gpu = dequantize(record.cuda(), weights.numel(), 64, dtype)
    assert torch.equal(on_gpu.cpu(), on_cpu)
    gpu_codes, _ = nf4_quantize(weights.cuda())  # quantizing on the GPU gives the same codes
    assert torch.equal(gpu_codes.cpu(), codes)



@pytest.mark.skipif(not (torch.cuda.is_available() and nf4_kernel.AVAILABLE), reason="needs a GPU and Triton")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("n_groups,group", [(1, 64), (3 * 37, 64), (4096 * 3 // 64 + 5, 64), (50, 128)])
def test_fused_kernel_bitwise_equals_torch_path(dtype, n_groups, group):
    generator = torch.Generator().manual_seed(n_groups)
    weights = torch.randn(n_groups * group, generator=generator)
    weights[:group] = 0  # an all-zero group
    if n_groups > 2:
        weights[group:2 * group] *= 3e4  # huge scale: bf16/fp16 rounding (and fp16 overflow) paths
        weights[2 * group:3 * group] *= 1e-6  # tiny scale
    codes, absmax = nf4_quantize(weights, group)
    padding = torch.full((4096,), 0xAB, dtype=torch.uint8)  # device slots are padded records
    record = torch.cat([codes, absmax.view(torch.uint8), padding]).cuda()
    fused = torch.full((weights.numel(),), 7.0, dtype=dtype, device="cuda")
    plain = torch.empty_like(fused)
    Dequantizer(weights.numel(), group, "cuda").dequantize_into(record, fused)
    Dequantizer(weights.numel(), group, "cuda", fused=False).dequantize_into(record, plain)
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
    old_index = json.loads((fp32 / "index.json").read_text())
    old_index.pop("quant"), old_index.pop("group_size")
    (tmp_path / "index.json").write_text(json.dumps(old_index))
    plain = StoreLayout.load(tmp_path / "index.json")
    assert plain.quant is None and (plain.slot_dtype, plain.slot_numel) == (torch.float32, plain.numel)
    assert plain.payload_bytes == plain.numel * 4


def test_store_read_returns_dequantized_weights(tiny_nf4):
    _, fp32, nf4 = tiny_nf4["mixtral"]
    fp32_store, nf4_store = ExpertStore(fp32), ExpertStore(nf4)
    for layer in fp32_store.layout.moe_layers:
        for expert in (0, 5):
            original, dequantized = fp32_store.read(layer, expert), nf4_store.read(layer, expert)
            for original_part, dequantized_part in zip(original, dequantized):
                codes, absmax = nf4_quantize(original_part)
                expected = dequantize(torch.cat([codes, absmax.view(torch.uint8)]), original_part.numel(), 64,
                                      original_part.dtype)
                assert torch.equal(dequantized_part.reshape(-1), expected)
                assert dequantized_part.shape == original_part.shape
                assert not torch.equal(dequantized_part, original_part)  # really quantized
    fp32_store.close(), nf4_store.close()


def test_convert_rejects_bad_options(tiny_nf4, tmp_path):
    hf_dir, _, _ = tiny_nf4["olmoe"]
    with pytest.raises(ValueError, match="unknown quant"):
        convert(str(hf_dir), tmp_path / "x", quant="int3", **SILENT)
    with pytest.raises(ValueError, match="group size"):
        convert(str(hf_dir), tmp_path / "y", quant="nf4", group_size=48, **SILENT)  # I*H = 512


# ---- the cache and the model ----------------------------------------------------------

def test_cache_holds_packed_experts(tiny_nf4):
    _, fp32, nf4 = tiny_nf4["qwen2_moe"]
    fp32_store, nf4_store = ExpertStore(fp32), ExpertStore(nf4)
    budget_gb = 64 * fp32_store.layout.payload_bytes / 2**30
    # fp32 -> ~7x, bf16 -> ~3.5x
    assert slots_for_budget(budget_gb, nf4_store) >= 3 * slots_for_budget(budget_gb, fp32_store)
    cache = ExpertCache(nf4_store, torch.device("cpu"), device_slots=4, host_slots=0, workers=1)
    assert cache.dev_buf.dtype == torch.uint8 and cache.dev_buf.shape[1] == nf4_store.layout.payload_bytes
    gate_up, down = cache.get((nf4_store.layout.moe_layers[0], 3))
    ref_gu, ref_down = nf4_store.read(nf4_store.layout.moe_layers[0], 3)
    assert torch.equal(gate_up, ref_gu) and torch.equal(down, ref_down)
    cache.release((nf4_store.layout.moe_layers[0], 3))
    cache.close()
    assert cache.scratch is None
    fp32_store.close()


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
    hf_dir, _, nf4 = tiny_nf4[arch]
    reference = dequantized_reference(hf_dir, nf4).to(device)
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
        hf_dir, _, nf4 = tiny_nf4[arch]
        original = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float32).eval()
        quantized = dequantized_reference(hf_dir, nf4)
        ids = torch.randint(3, 128, (1, 32), generator=torch.Generator().manual_seed(4))
        logprobs = [torch.log_softmax(model(input_ids=ids).logits[0, :-1].float(), -1)
                    for model in (original, quantized)]
        stats = compare_logprobs(logprobs[0], logprobs[1], ids[0, 1:])
        assert stats["kl"] < 1e-3, (arch, stats)
        assert stats["top1"] >= 0.9, (arch, stats)


# ---- entry points -------------------------------------------------------------------

def test_convert_cli_and_generate(tiny_nf4, tmp_path, capsys):
    import main

    hf_dir, _, _ = tiny_nf4["granitemoe"]
    out = tmp_path / "cli-nf4"
    main.main(["convert", str(hf_dir), "--out", str(out), "--dtype", "float32", "--quant", "nf4"])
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


def _unpacked_layer(layout, dev_buf, slots, positions, expert_weights, x):
    """The exact path: unpack each expert, F.linear, then out += w * y in the given order."""
    import torch.nn.functional as F
    from moeprefetch.store import split_record

    dequantizer = Dequantizer(layout.numel, layout.group_size, x.device, fused=False)
    out = torch.zeros_like(x)
    for slot, position in zip(slots, positions):
        gate_up, down = split_record(dequantizer.dequantize_into(dev_buf[slot], torch.empty(layout.numel, dtype=x.dtype,
                                                                               device=x.device)), layout)
        gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
        out += (F.linear(F.silu(gate) * up, down) * expert_weights[:1, position : position + 1]).to(out.dtype)
    return out


@NEEDS_FUSED
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("H,I", [(256, 128), (2048, 1408), (32, 16), (96, 40)])
def test_layer_decoder_matches_unpacked_path(dtype, H, I):
    generator = torch.Generator().manual_seed(H + I)
    layout = _Layout(H, I)
    n_slots, payload = 10, layout.numel // 2 + 4 * layout.numel // 64
    dev_buf = torch.zeros((n_slots, payload + 64), dtype=torch.uint8)  # padded rows, like the cache
    for slot in range(n_slots):
        codes, absmax = nf4_quantize(torch.randn(layout.numel, generator=generator) * 0.05)
        dev_buf[slot, :payload] = torch.cat([codes, absmax.view(torch.uint8)])
    dev_buf = dev_buf.cuda()
    x = (torch.randn(1, H, generator=generator)).to(dtype).cuda()
    expert_weights = torch.rand(1, 8, generator=generator).cuda()
    slots, positions = [7, 2, 9, 0, 4, 5, 1, 3], [3, 0, 6, 1, 7, 2, 5, 4]
    decoder = nf4_kernel.LayerDecoder(layout, dev_buf, NF4.cuda())
    expected = _unpacked_layer(layout, dev_buf, slots, positions, expert_weights, x)
    got = decoder.run(x, slots, positions, expert_weights)
    # 2 batches
    two_batches = decoder.run(x, slots[5:], positions[5:], expert_weights,
                              decoder.run(x, slots[:5], positions[:5], expert_weights))
    tolerance = {torch.float32: (1e-5, 1e-6), torch.float16: (4e-3, 1e-3), torch.bfloat16: (3e-2, 1e-2)}[dtype]
    scale = expected.abs().max().item()
    for output in (got, two_batches):
        assert output.dtype == dtype and output.shape == (1, H)
        torch.testing.assert_close(output.float(), expected.float(), rtol=tolerance[0], atol=tolerance[1] * scale)


def test_layer_decoder_falls_back_where_it_cannot_run():
    from transformers.activations import ACT2FN

    layout, buffer = _Layout(32, 16), torch.zeros((2, 1024), dtype=torch.uint8)
    silu, gelu = ACT2FN["silu"], ACT2FN["gelu"]
    assert not nf4_kernel.LayerDecoder.supports(layout, buffer, silu, torch.zeros(1, 32))  # CPU
    if torch.cuda.is_available():
        gpu_buffer = buffer.cuda()
        # prefill
        assert not nf4_kernel.LayerDecoder.supports(layout, gpu_buffer, silu, torch.zeros(2, 32, device="cuda"))
        assert not nf4_kernel.LayerDecoder.supports(layout, gpu_buffer, gelu, torch.zeros(1, 32, device="cuda"))
        assert nf4_kernel.LayerDecoder.supports(layout, gpu_buffer, silu, torch.zeros(1, 32, device="cuda")) == \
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
        logits, tokens = [out.logits[:, -1]], []
        for _ in range(8):
            token = logits[-1].argmax(-1)
            tokens.append(int(token))
            out = model(input_ids=token.view(1, 1), past_key_values=kv, use_cache=True)
            logits.append(out.logits[:, -1])
        runs[fused] = (tokens, torch.stack(logits).float())
        runtime.cache.close()
    assert runs[True][0] == runs[False][0]  # same greedy text
    torch.testing.assert_close(runs[True][1], runs[False][1], rtol=3e-2, atol=3e-2)
