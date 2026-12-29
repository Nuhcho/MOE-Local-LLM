"""Build a Hugging Face MoE model whose experts live in the expert cache."""

from __future__ import annotations

import warnings
from pathlib import Path

import torch
from torch import nn
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM

from . import decode_attn
from .adapters import get_adapter
from .cache import ExpertCache, slots_for_budget
from .decode_step import SUPPORTED as DECODE_STEP_MODELS
from .device import pick_device
from .metrics import Metrics
from .qlinear import PinnedEmbedding, QuantLinear, parse_spec, quant_targets, quantized_bytes
from .moe_block import OffloadedExperts, OffloadedMoEBlock, Runtime
from .predictors import ModelContext, Predictor, make_predictor
from .store import ExpertStore, StoreError
from .tables import load_tables


# VRAM kept free besides experts and resident weights: prefill, HF's KV cache, cuBLAS, Triton.
# Too little and Windows spills into shared memory, which makes decoding about 3x slower.
VRAM_RESERVE_GB = 2.5
VRAM_WARN_GB = 1.0  # warn when loading leaves less than this
HOST_SPARE_GB = 8.0  # RAM left free when every expert is kept in RAM
HOST_FALLBACK_GB = 8.0  # RAM for experts when free RAM can't be measured (no psutil)


# RAM for experts: 60% of what's free minus 4 GB, or None without psutil
def auto_host_gb(total_gb: float) -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    available = psutil.virtual_memory().available / 2**30
    # Having every expert in RAM turns on the fast decode path
    if total_gb <= available - HOST_SPARE_GB:
        return total_gb
    # Round first, so "all experts" stays exact
    return min(total_gb, round(max(0.0, 0.6 * available - 4), 1))


# Default VRAM and RAM for experts, in GB. Call it before the resident weights are loaded.
def default_budgets(device: torch.device, store: ExpertStore,
                    kv_gpu_gb: float | None = None, resident_gb: float | None = None) -> tuple[float, float]:
    total = store.layout.total_bytes / 2**30
    if device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if resident_gb is not None:
            resident = resident_gb
        else:
            resident = (store.root / "resident.safetensors").stat().st_size / 2**30
        device_gb = max(0.5, free_bytes / 2**30 - resident - VRAM_RESERVE_GB - (kv_gpu_gb or 0.0))
        host_gb = auto_host_gb(total)
        return min(total, device_gb), min(total, HOST_FALLBACK_GB if host_gb is None else host_gb)

    # MPS and CPU share their memory with the rest of the system: keep both small
    return min(total, 4.0), min(total, 1.0)


# VRAM this process can use, in GB: free now plus what PyTorch already holds.
# Ask before loading: past ~7.5 GB, Windows reports ~2.5 GB less free VRAM than there is.
def _vram_room_gb(device: torch.device) -> float:
    free_bytes, _ = torch.cuda.mem_get_info(device)
    return (free_bytes + torch.cuda.memory_reserved(device)) / 2**30


# Warn if VRAM is nearly full. Windows doesn't fail then, it silently uses slow system RAM.
def _warn_if_vram_full(room_gb: float, used_gb: float) -> None:
    if room_gb - used_gb < VRAM_WARN_GB:
        warnings.warn(f"VRAM is nearly full: the model uses {used_gb:.1f} of the {room_gb:.1f} GB available. "
                      "Decoding may be very slow. Lower --gpu-expert-gb or close other apps that use the GPU.",
                      stacklevel=3)


# Reads only the header, which is enough to notice a cut-off file before loading anything
def _check_resident_file(path: Path) -> None:
    if not path.exists():
        raise StoreError(f"{path} is missing")
    try:
        with safe_open(path, framework="pt"):
            pass
    except (SafetensorError, OSError, ValueError) as error:
        raise StoreError(f"{path} is damaged: {error}") from error


# index.json and config.json must describe the same model
def _check_layout(layout, config, adapter) -> None:
    pairs = {"hidden": (layout.hidden, config.hidden_size),
             "intermediate": (layout.intermediate, adapter.intermediate),
             "num_experts": (layout.num_experts, adapter.num_experts),
             "moe_layers": (list(layout.moe_layers), list(adapter.moe_layers))}
    for name, (stored, expected) in pairs.items():
        if stored != expected:
            raise StoreError(f"index.json and config.json don't match: {name} is {stored} in one and {expected} in the other")


# Take a weight out of the loaded state, checking that it's there and has the right shape
def _take(state: dict, name: str, shape: tuple) -> torch.Tensor:
    if name not in state:
        raise StoreError(f"resident.safetensors: {name} is missing")
    weight = state.pop(name)
    if tuple(weight.shape) != shape:
        raise StoreError(f"resident.safetensors: {name} has shape {tuple(weight.shape)}, expected {shape}")
    return weight


# Build the model with its experts offloaded. Returns (model, runtime, config).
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
    kv_gpu_gb: float | None = None,
    resident_quant: str | None = None,
):
    store_dir = Path(store_dir)
    resident_quant = parse_spec(resident_quant)  # mode per group, or None
    device = device if isinstance(device, torch.device) else pick_device(device)
    room_gb = _vram_room_gb(device) if device.type == "cuda" else None
    store = ExpertStore(store_dir, bypass_page_cache=bypass_page_cache)
    layout = store.layout
    _check_resident_file(store_dir / "resident.safetensors")
    config = AutoConfig.from_pretrained(store_dir)
    adapter = get_adapter(config)
    _check_layout(layout, config, adapter)
    dtype = layout.torch_dtype

    # The model without any memory allocated
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    tied = getattr(config, "tie_word_embeddings", False)

    # Which resident weights get quantized
    targets, resident_gb = [], None
    if resident_quant:
        targets = {name: mode
                   for name, mode in quant_targets(model, layout.moe_layers, adapter.moe_attr, resident_quant).items()
                   if adapter.weight_dtype(f"{name}.weight", dtype) == dtype}
        # Only a plain embedding and lm_head can be swapped (no scaling, no bias)
        plain_head = (type(model.model.embed_tokens) is nn.Embedding and type(model.lm_head) is nn.Linear
                      and model.lm_head.bias is None
                      and all(adapter.weight_dtype(name, dtype) == dtype
                              for name in ("model.embed_tokens.weight", "lm_head.weight")))
        resident_gb = _quantized_resident_gb(store_dir, model, targets, dtype, tied, plain_head)

    # Budgets and the expert cache
    device_gb, host_gb = default_budgets(device, store, kv_gpu_gb, resident_gb)
    device_gb = gpu_expert_gb if gpu_expert_gb is not None else device_gb
    host_gb = host_expert_gb if host_expert_gb is not None else host_gb
    metrics = Metrics()
    cache = ExpertCache(
        store, device,
        device_slots=device_slots or slots_for_budget(device_gb, store),
        host_slots=host_slots if host_slots is not None else slots_for_budget(host_gb, store),
        workers=workers, metrics=metrics,
    )

    # Predictor and runtime
    if isinstance(predictor, str):
        predictor = make_predictor(predictor)
    ctx = ModelContext(layout.moe_layers, layout.num_experts, adapter.top_k,
                       adapter.routing, routers={}, norms={})
    runtime = Runtime(cache, predictor, ctx)
    runtime.adapter = adapter

    # Swap in the offloaded parts, still without memory
    layers = model.model.layers
    with torch.device("meta"):
        for index in layout.moe_layers:
            if adapter.native:
                setattr(layers[index], adapter.moe_attr, OffloadedMoEBlock(index, config, adapter, runtime))
            else:  # the model's own block, with only its experts offloaded
                block = getattr(layers[index], adapter.moe_attr)
                block.experts = OffloadedExperts(index, block.experts.act_fn, runtime)
        if resident_quant:  # empty for now, so the full weights never land on the GPU
            for name, mode in targets.items():
                linear = model.get_submodule(name)
                _set_submodule(model, name, QuantLinear(linear.in_features, linear.out_features, mode, runtime))
            if plain_head:
                embedding = model.model.embed_tokens
                model.model.embed_tokens = PinnedEmbedding(embedding.num_embeddings, embedding.embedding_dim)
                lm_head = model.lm_head
                model.lm_head = QuantLinear(lm_head.in_features, lm_head.out_features, "int8", runtime)
        for name, table in load_tables(store_dir).items():  # these stay on disk
            placeholder = model.get_submodule(name)
            if (placeholder.num_embeddings, placeholder.embedding_dim) != (table.num_embeddings, table.embedding_dim):
                raise ValueError(f"table {name}: store has {table.num_embeddings}x{table.embedding_dim}, "
                                 f"model expects {placeholder.num_embeddings}x{placeholder.embedding_dim}")
            _set_submodule(model, name, table)

    # Cast before allocating: our routers and shared experts start as fp32, and casting them later
    # left ~1.8 GB of freed memory reserved, enough to fill a 12 GB card
    model.to(dtype)
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.is_floating_point() and adapter.weight_dtype(name, dtype) != dtype:
            tensor.data = tensor.data.float()  # transformers keeps these in fp32
    model.to_empty(device=device)

    # Load the resident weights
    state = load_file(str(store_dir / "resident.safetensors"))
    if resident_quant:
        for name in targets:
            lin = model.get_submodule(name)
            weight = _take(state, name + ".weight", (lin.out_features, lin.in_features))
            lin.load(weight, state.pop(name + ".bias", None), device)
        if plain_head:
            shape = (config.vocab_size, config.hidden_size)
            embed_weight = _take(state, "model.embed_tokens.weight", shape)
            head_weight = _take(state, "lm_head.weight", shape) if "lm_head.weight" in state or not tied else None
            model.lm_head.load(embed_weight if tied or head_weight is None else head_weight, None, device)
            model.model.embed_tokens.load(embed_weight.to(dtype))
            del embed_weight, head_weight

    # Every weight must be there, and nothing else
    expected = model.state_dict().keys()
    missing = set(expected) - state.keys()
    unexpected = state.keys() - set(expected)
    if tied:
        missing.discard("lm_head.weight")
    if missing or unexpected:
        raise ValueError(f"resident weights mismatch: missing={sorted(missing)[:5]} "
                         f"unexpected={sorted(unexpected)[:5]}")

    model.load_state_dict(state, strict=False)
    if tied and not (resident_quant and plain_head):
        model.lm_head.weight = model.model.embed_tokens.weight

    # RoPE frequencies aren't in the checkpoint: make them again
    if hasattr(model.model, "rotary_emb"):
        with torch.device(device):
            model.model.rotary_emb = type(model.model.rotary_emb)(config=config)
    model.eval()

    # Split-K attention for decoding
    only_full_attention = all(kind == "full_attention"
                              for kind in (getattr(config, "layer_types", None) or ["full_attention"]))
    if (device.type == "cuda" and only_full_attention and config.model_type in DECODE_STEP_MODELS
            and decode_attn.register()):
        model.config._attn_implementation = decode_attn.NAME

    # Give the predictor each layer's router and norm, and let it see the residual stream
    for index in layout.moe_layers:
        block = getattr(layers[index], adapter.moe_attr)
        ctx.routers[index] = block.get_parameter(adapter.router).to(dtype)  # some models keep it in fp32
        if adapter.norm_attr is None:  # the block's input is already normalized (Qwen4)
            ctx.norms[index] = UnitRMSNorm(config.hidden_size, device, dtype)
            block.register_forward_pre_hook(_residual_hook(runtime, index))
        else:
            ctx.norms[index] = getattr(layers[index], adapter.norm_attr)
            ctx.norms[index].register_forward_pre_hook(_residual_hook(runtime, index))
    predictor.bind(ctx)

    if device.type == "cuda":
        torch.cuda.empty_cache()  # give back what loading left over
        _warn_if_vram_full(room_gb, torch.cuda.memory_reserved(device) / 2**30)
    return model, runtime, config


# Does nothing. Stands in for the norm of models whose MoE input is already normalized (Qwen4).
# Named *RMSNorm with a weight of ones so folded_router accepts it.
class UnitRMSNorm(nn.Module):
    def __init__(self, hidden: int, device, dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden, device=device, dtype=dtype), requires_grad=False)

    def forward(self, x):
        return x


# Replace a module by its full name
def _set_submodule(model, name: str, module) -> None:
    parent, _, attr = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, attr, module)


# Resident weights left in VRAM after quantizing, in GB
def _quantized_resident_gb(store_dir, model, targets, dtype, tied, plain_head=True) -> float:
    size = (store_dir / "resident.safetensors").stat().st_size
    bytes_per_weight = torch.empty((), dtype=dtype).element_size()
    for name, mode in targets.items():
        weight = model.get_submodule(name).weight
        size += quantized_bytes(tuple(weight.shape), mode) - weight.numel() * bytes_per_weight

    # Embedding and lm_head stay as they are
    if not plain_head:
        return size / 2**30

    embedding, lm_head = model.model.embed_tokens.weight, model.lm_head.weight
    size -= embedding.numel() * bytes_per_weight  # moves to pinned RAM
    size += quantized_bytes(tuple(lm_head.shape), "int8") - (0 if tied else lm_head.numel() * bytes_per_weight)
    return size / 2**30


# Stores the residual stream entering a MoE block, for the lookahead predictors
def _residual_hook(runtime: Runtime, layer: int):
    def hook(module, args):
        runtime.residuals[layer] = args[0].reshape(-1, args[0].shape[-1])  # (tokens, H)
    return hook
