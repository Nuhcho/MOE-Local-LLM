"""Adapters are worked out from the model itself: architectures nobody wrote an entry for must still
give Hugging Face's exact output, and models we can't run must be refused, not run wrong."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from moeprefetch import adapters
from moeprefetch.adapters import UnsupportedModel, get_adapter
from moeprefetch.convert import convert
from moeprefetch.model import load_offloaded_model

from .conftest import COMMON, CONFIGS, _qwen4_config
from .test_equivalence import DEVICES, greedy

SILENT = dict(log=lambda *_: None)
MOE = dict(moe_intermediate_size=16, intermediate_size=48)
DEEPSEEK = dict(first_k_dense_replace=1, n_shared_experts=1, n_group=2, topk_group=1, routed_scaling_factor=1.5,
                norm_topk_prob=True)

# model type -> (config fields, runs on OffloadedMoEBlock)
NEW = {
    "qwen3_moe": (dict(num_experts=8, head_dim=8, norm_topk_prob=True, **MOE), True),
    "qwen3_next": (dict(num_experts=8, head_dim=8, norm_topk_prob=True, shared_expert_intermediate_size=24,
                        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
                        linear_num_value_heads=4,
                        layer_types=["linear_attention", "linear_attention", "full_attention"], **MOE), True),
    "flex_olmo": (dict(num_experts=8, intermediate_size=16), True),
    "glm4_moe": (dict(n_routed_experts=8, head_dim=8, **DEEPSEEK, **MOE), False),
    "deepseek_v3": (dict(n_routed_experts=8, num_key_value_heads=4, q_lora_rank=16, kv_lora_rank=16, qk_rope_head_dim=8, v_head_dim=12,
                         qk_nope_head_dim=8, **DEEPSEEK, **MOE), False),
    "minimax_m2": (dict(num_local_experts=8, head_dim=8, intermediate_size=16), False),
    "ernie4_5_moe": (dict(moe_num_experts=8, moe_k=2, moe_layer_start_index=1, moe_num_shared_experts=1, **MOE),
                     False),
    "phimoe": (dict(num_local_experts=8, intermediate_size=16, lm_head_bias=True), False),
}


def tiny_config(model_type):
    return CONFIG_MAPPING[model_type](**{**COMMON, **NEW[model_type][0]})


@pytest.fixture(scope="module", params=sorted(NEW))
def new_model(request, tmp_path_factory):
    """(model type, HF checkpoint folder) of a random tiny model; float buffers (router biases) random too."""
    root = tmp_path_factory.mktemp(request.param)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(tiny_config(request.param)).eval()
    with torch.no_grad():
        for name, buffer in model.named_buffers():
            if "bias" in name:
                buffer.normal_(0, 0.1)
    model.save_pretrained(root / "hf")
    return request.param, root


@pytest.mark.parametrize("model_type", sorted(NEW))
def test_which_block_is_used(model_type):
    adapter = get_adapter(tiny_config(model_type))
    assert adapter.native == NEW[model_type][1]
    assert (adapter.num_experts, adapter.intermediate, adapter.top_k) == (8, 16, 2)


@pytest.mark.parametrize("model_type", sorted(CONFIGS) + ["qwen4_moe_text"])
def test_first_models_keep_the_fast_block(model_type):
    config = CONFIGS[model_type]() if model_type in CONFIGS else _qwen4_config()
    adapter = get_adapter(config)
    expected = {"olmoe": ("softmax_topk", False, False), "qwen2_moe": ("softmax_topk", False, True),
                "mixtral": ("softmax_topk", True, False), "granitemoe": ("topk_softmax", False, False),
                "qwen4_moe_text": ("softmax_topk", bool(config.to_dict().get("norm_topk_prob")), True)}[model_type]
    assert adapter.native and (adapter.routing, adapter.norm_topk_prob, adapter.has_shared_expert) == expected
    assert adapter.fp32_weights == (model_type == "mixtral")
    assert adapter.norm_attr == (None if "qwen4" in model_type else "post_attention_layernorm")


def _offloaded(store, device, predictor, ids, steps, **options):
    model, runtime, config = load_offloaded_model(store, device=device, predictor=predictor, device_slots=3,
                                                  host_slots=0, workers=2, **options)
    runtime.begin_request()
    kv = DynamicCache(config=config)
    got = [model(input_ids=ids, past_key_values=kv, use_cache=True).logits[:, -1]]
    runtime.end_prefill()
    for _ in range(steps - 1):
        got.append(model(input_ids=got[-1].argmax(-1).view(1, 1), past_key_values=kv, use_cache=True).logits[:, -1])
    runtime.drain_async()
    assert runtime.cache.metrics.lookups > 0
    runtime.cache.close()
    return torch.stack(got)


@torch.inference_mode()
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("device", DEVICES)
def test_new_models_match_hf(new_model, device, dtype):
    model_type, root = new_model
    store = root / dtype
    if not store.exists():
        convert(str(root / "hf"), store, dtype=dtype, **SILENT)
    # the plain expert loop: transformers' batched one rounds bf16 differently
    reference = AutoModelForCausalLM.from_pretrained(root / "hf", dtype=getattr(torch, dtype),
                                                     experts_implementation="eager").eval().to(device)
    ids = torch.randint(3, 128, (1, 12), generator=torch.Generator().manual_seed(1)).to(device)
    expected = greedy(reference, ids, 6, DynamicCache(config=reference.config))
    for predictor in ("none", "lookahead:depth=2,min_prob=0,extra=1", "combined"):
        got = _offloaded(store, device, predictor, ids, 6)
        if dtype == "float32":
            torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
        else:
            assert torch.equal(got, expected), predictor


@torch.inference_mode()
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("model_type", sorted(CONFIGS))
def test_first_models_match_hf_in_bf16(model_type, device, tmp_path):
    """Mixtral's routing weights stay fp32 in a bf16 model: the fp32 tests couldn't see them being rounded."""
    from .conftest import make_tiny

    _, store = make_tiny(model_type, tmp_path, dtype="bfloat16")
    reference = AutoModelForCausalLM.from_pretrained(tmp_path / "hf", dtype=torch.bfloat16,
                                                     experts_implementation="eager").eval().to(device)
    ids = torch.randint(3, 128, (1, 12), generator=torch.Generator().manual_seed(1)).to(device)
    # CUDA decodes with our split-K attention kernel, which sums in another order: compare the prefill
    steps = 1 if device == "cuda" else 6
    expected = greedy(reference, ids, steps, DynamicCache(config=reference.config))
    assert torch.equal(_offloaded(store, device, "none", ids, steps), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm GPU")
def test_new_models_generate_with_nf4_and_int8(new_model):
    from moeprefetch.generate import Engine

    from .test_smoke import add_tokenizer

    model_type, root = new_model
    store = root / "nf4"
    convert(str(root / "hf"), store, dtype="bfloat16", quant="nf4", **SILENT)
    add_tokenizer(store)
    ids = torch.randint(3, 128, (1, 9), generator=torch.Generator().manual_seed(2)).cuda()
    for resident_quant in (None, "int8"):
        engine = Engine(store, device="cuda", resident_quant=resident_quant,
                        predictor="lookahead:depth=1,min_prob=0,extra=0")
        tokens = engine.generate_ids(ids, 10, stop_at_eos=False)
        assert len(tokens) == 10 and tokens == engine.generate_ids(ids, 10, stop_at_eos=False)
        engine.close()


# ---- refusing ---------------------------------------------------------------------------------

def test_unsupported_models_say_why():
    from transformers import LlamaConfig

    with pytest.raises(UnsupportedModel, match="no MoE layers"):
        get_adapter(LlamaConfig(**{name: value for name, value in COMMON.items() if name != "num_experts_per_tok"}))
    gpt_config = CONFIG_MAPPING["gpt_oss"](**{**COMMON, "num_local_experts": 8, "intermediate_size": 16, "head_dim": 8})
    with pytest.raises(UnsupportedModel, match="SwiGLU"):  # its experts have biases
        get_adapter(gpt_config)


def test_different_expert_math_is_refused(monkeypatch):
    from transformers.models.olmoe import modeling_olmoe

    real_forward = modeling_olmoe.OlmoeExperts.forward
    monkeypatch.setattr(modeling_olmoe.OlmoeExperts, "forward", lambda self, *args: 1.01 * real_forward(self, *args))
    with pytest.raises(UnsupportedModel, match="other than a SwiGLU"):
        adapters.build_adapter(CONFIGS["olmoe"]())


def test_different_routing_keeps_the_models_own_block(monkeypatch):
    from transformers.models.olmoe import modeling_olmoe

    real_forward = modeling_olmoe.OlmoeTopKRouter.forward

    def scaled(self, hidden):
        logits, weights, ids = real_forward(self, hidden)
        return logits, weights * 1.01, ids

    monkeypatch.setattr(modeling_olmoe.OlmoeTopKRouter, "forward", scaled)
    assert not adapters.build_adapter(CONFIGS["olmoe"]()).native


@pytest.mark.parametrize("change,match", [("extra", "isn't part of the model"), ("missing", "has no model.norm")])
def test_bad_checkpoints_fail_before_converting(tmp_path, change, match):
    hf_dir = tmp_path / "hf"
    AutoModelForCausalLM.from_config(CONFIGS["olmoe"]()).save_pretrained(hf_dir)
    state = load_file(hf_dir / "model.safetensors")
    if change == "extra":
        state["model.layers.0.surprise.weight"] = torch.zeros(2)
    else:
        del state["model.norm.weight"]
    save_file(state, hf_dir / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(UnsupportedModel, match=match):
        convert(str(hf_dir), tmp_path / "out", dtype="float32", **SILENT)
    assert not (tmp_path / "out" / "experts.bin").exists()


def test_cache_and_random_state(tmp_path):
    before = torch.get_rng_state()
    first, second = get_adapter(CONFIGS["mixtral"]()), get_adapter(CONFIGS["mixtral"]())
    assert first.renamings is second.renamings  # built once
    assert torch.equal(before, torch.get_rng_state())
    CONFIGS["mixtral"]().save_pretrained(tmp_path)
    assert json.loads((tmp_path / "config.json").read_text())["model_type"] == "mixtral"
    assert get_adapter(AutoConfig.from_pretrained(tmp_path)).moe_layers == first.moe_layers
