"""Build a Hugging Face MoE model whose experts live in the expert cache."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM

from .adapters import get_adapter
from .cache import ExpertCache, slots_for_budget
from .device import pick_device
from .metrics import Metrics
from .moe_block import OffloadedMoEBlock, Runtime
from .predictors import ModelContext, Predictor, make_predictor
from .store import ExpertStore


def default_budgets(device: torch.device, store: ExpertStore) -> tuple[float, float]:
    """(device GB, host GB) for expert caching when the user doesn't specify."""
    total = store.layout.total_bytes / 2**30
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        # leave room for resident weights, KV cache and activations
        dev = max(0.5, free / 2**30 * 0.8 - 1.5)
        return min(total, dev), min(total, 8.0)
    # Unified memory (MPS) or CPU: host and device share RAM, keep the host tier small.
    return min(total, 4.0), min(total, 1.0)


def load_offloaded_model(
    store_dir: str | Path,
    device: torch.device | str | None = None,
    predictor: Predictor | str = "none",
    gpu_expert_gb: float | None = None,
    host_expert_gb: float | None = None,
    device_slots: int | None = None,
    host_slots: int | None = None,
    workers: int = 4,
    bypass_page_cache: bool = False,
):
    store_dir = Path(store_dir)
    device = device if isinstance(device, torch.device) else pick_device(device)
    store = ExpertStore(store_dir, bypass_page_cache=bypass_page_cache)
    layout = store.layout
    config = AutoConfig.from_pretrained(store_dir)
    adapter = get_adapter(config)
    dtype = layout.torch_dtype

    dev_gb, host_gb = default_budgets(device, store)
    dev_gb = gpu_expert_gb if gpu_expert_gb is not None else dev_gb
    host_gb = host_expert_gb if host_expert_gb is not None else host_gb
    metrics = Metrics()
    cache = ExpertCache(
        store, device,
        device_slots=device_slots or slots_for_budget(dev_gb, store),
        host_slots=host_slots if host_slots is not None else slots_for_budget(host_gb, store),
        workers=workers, metrics=metrics,
    )

    # Build the skeleton without allocating any expert weights.
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    if isinstance(predictor, str):
        predictor = make_predictor(predictor)
    ctx = ModelContext(layout.moe_layers, layout.num_experts, config.num_experts_per_tok,
                       adapter.routing, routers={}, norms={})
    runtime = Runtime(cache, predictor, ctx)
    layers = model.model.layers
    with torch.device("meta"):
        for i in layout.moe_layers:
            setattr(layers[i], adapter.moe_attr, OffloadedMoEBlock(i, config, adapter, runtime))
    model.to_empty(device=device)
    model.to(dtype)

    state = load_file(str(store_dir / "resident.safetensors"))
    expected = model.state_dict().keys()
    missing = set(expected) - state.keys()
    unexpected = state.keys() - set(expected)
    tied = getattr(config, "tie_word_embeddings", False)
    if tied:
        missing.discard("lm_head.weight")
    if missing or unexpected:
        raise ValueError(f"resident weights mismatch: missing={sorted(missing)[:5]} "
                         f"unexpected={sorted(unexpected)[:5]}")
    model.load_state_dict(state, strict=False)
    if tied:
        model.lm_head.weight = model.model.embed_tokens.weight
    # Non-persistent buffers (RoPE frequencies) aren't in the checkpoint: rebuild them.
    with torch.device(device):
        model.model.rotary_emb = type(model.model.rotary_emb)(config=config)
    model.eval()

    for i in layout.moe_layers:
        block = getattr(layers[i], adapter.moe_attr)
        ctx.routers[i] = getattr(block, adapter.router_attr).weight
        ctx.norms[i] = layers[i].post_attention_layernorm
        layers[i].post_attention_layernorm.register_forward_pre_hook(_residual_hook(runtime, i))
    predictor.bind(ctx)
    return model, runtime, config


def _residual_hook(runtime: Runtime, layer: int):
    def hook(module, args):
        runtime.residuals[layer] = args[0].reshape(-1, args[0].shape[-1])
    return hook
