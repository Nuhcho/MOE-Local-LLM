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


# VRAM kept free beyond the experts and resident weights: prefill activations, HF's KV cache,
# allocator slack, cuBLAS/Triton. Measured on Qwen1.5-MoE NF4 (2026-12-21): peak 1.6 GB allocated
# beyond experts + resident and ~0.25 GB outside PyTorch (cuBLAS, Triton). 2.0 left almost no margin
# on a 12 GB card; going over spills into shared memory on Windows (3x slower decode).
VRAM_RESERVE_GB = 2.5
VRAM_WARN_GB = 1.0  # warn when loading leaves less than this (measured: ~1 GB before reads slow down 10x)
HOST_SPARE_GB = 8.0  # RAM left free when every expert is kept in RAM
HOST_FALLBACK_GB = 8.0  # host tier when free RAM can't be measured (no psutil)


# Function: auto_host_gb
# Params:
#     total_gb (float): size of all experts in GiB.
# Returns:
#     float | None: RAM to use for the expert host tier, or None if psutil isn't installed.
# Description:
#     All experts if that leaves HOST_SPARE_GB free, else
#     host_gb = min(total_gb, max(0, 0.6 * available_RAM_GB - 4))
#     i.e. at most 60% of the RAM that is free right now, keeping 4 GB spare. The more
#     experts sit in RAM, the fewer slow disk reads.
# Usage:
#     host_gb = auto_host_gb(store.layout.total_bytes / 2**30)
def auto_host_gb(total_gb: float) -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    avail = psutil.virtual_memory().available / 2**30
    # Everything fits with room to spare: having every expert in RAM turns on the fast decode path
    if total_gb <= avail - HOST_SPARE_GB:
        return total_gb
    # min(total, 0.6 * avail - 4); round before the cap, so "all experts" stays exact
    return min(total_gb, round(max(0.0, 0.6 * avail - 4), 1))


# Function: default_budgets
# Params:
#     device (torch.device): the compute device.
#     store (ExpertStore): the expert store (gives the expert and resident sizes).
#     kv_gpu_gb (float | None): VRAM budget of a StreamingKVCache, if one is used.
# Returns:
#     (float, float): (device GB, host GB) for expert caching when the user doesn't specify.
# Description:
#     Called before the resident weights are loaded, so free VRAM still includes them.
#     CUDA/ROCm:
#         device = max(0.5, free_VRAM - resident - VRAM_RESERVE_GB - kv_gpu_gb)
#         host   = auto_host_gb(total)   (HOST_FALLBACK_GB without psutil)
#     MPS/CPU (memory shared with the host): device = 4 GB, host = 1 GB.
#     Both are capped at the total expert size.
# Usage:
#     dev_gb, host_gb = default_budgets(device, store)
def default_budgets(device: torch.device, store: ExpertStore,
                    kv_gpu_gb: float | None = None, resident_gb: float | None = None) -> tuple[float, float]:
    total = store.layout.total_bytes / 2**30
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        resident = resident_gb if resident_gb is not None else \
            (store.root / "resident.safetensors").stat().st_size / 2**30
        # free - resident - reserve - kv
        dev = max(0.5, free / 2**30 - resident - VRAM_RESERVE_GB - (kv_gpu_gb or 0.0))
        host = auto_host_gb(total)
        return min(total, dev), min(total, HOST_FALLBACK_GB if host is None else host)
    # Unified memory (MPS) or CPU: host and device share RAM, keep the host tier small.
    return min(total, 4.0), min(total, 1.0)


# VRAM this process can use, in GB: free now plus what PyTorch already holds.
# Ask before loading: past ~7.5 GB, Windows reports ~2.5 GB less free VRAM than there is.
def _vram_room_gb(device: torch.device) -> float:
    free, _ = torch.cuda.mem_get_info(device)
    return (free + torch.cuda.memory_reserved(device)) / 2**30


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


# Function: load_offloaded_model
# Params:
#     store_dir (str | Path): a store made by `convert`.
#     device (torch.device | str | None): "auto"/None, "cuda", "mps", "cpu", ...
#     predictor (Predictor | str): instance or spec string like "lookahead:depth=2".
#     gpu_expert_gb (float | None): device memory for cached experts (None = default_budgets).
#     host_expert_gb (float | None): system RAM tier for experts (None = default_budgets).
#     device_slots (int | None): exact device slot count; overrides gpu_expert_gb.
#     host_slots (int | None): exact host slot count; overrides host_expert_gb.
#     workers (int): disk reader threads.
#     bypass_page_cache (bool): skip the OS file cache (benchmarks).
#     kv_gpu_gb (float | None): VRAM of a StreamingKVCache; taken off the default device budget.
# Returns:
#     (model, runtime, config): the HF causal LM (experts offloaded), the shared Runtime
#     (holds the cache and predictor), and the HF config.
# Description:
#     1. Builds the HF model on the meta device (no memory) and replaces each MoE block
#        with an OffloadedMoEBlock.
#     2. Allocates the real non-expert weights on `device` and loads resident.safetensors,
#        checking that no weight is missing or unexpected.
#     3. Rebuilds RoPE buffers (not stored in the checkpoint).
#     4. Gives the predictor each layer's router and norm, and hooks post_attention_layernorm
#        to capture the residual stream for lookahead.
# Usage:
#     model, runtime, config = load_offloaded_model("store/granite", predictor="combined",
#                                                   gpu_expert_gb=3)
#     runtime.begin_request(); model(ids, ...); runtime.end_prefill(); ...
#     (or use generate.Engine, which does all of this)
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
    resident_quant = parse_spec(resident_quant)  # group -> mode, or None (raises on a bad value)
    device = device if isinstance(device, torch.device) else pick_device(device)
    room_gb = _vram_room_gb(device) if device.type == "cuda" else None
    store = ExpertStore(store_dir, bypass_page_cache=bypass_page_cache)
    layout = store.layout
    _check_resident_file(store_dir / "resident.safetensors")
    config = AutoConfig.from_pretrained(store_dir)
    adapter = get_adapter(config)
    _check_layout(layout, config, adapter)
    dtype = layout.torch_dtype

    # Build the skeleton first, without allocating anything (experts included).
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    tied = getattr(config, "tie_word_embeddings", False)
    targets, resident_gb = [], None
    if resident_quant:
        targets = {n: m for n, m in quant_targets(model, layout.moe_layers, adapter.moe_attr, resident_quant).items()
                   if adapter.weight_dtype(f"{n}.weight", dtype) == dtype}
        # only a plain embedding / lm_head can be swapped (not a scaled embedding or one with a bias)
        plain_head = (type(model.model.embed_tokens) is nn.Embedding and type(model.lm_head) is nn.Linear
                      and model.lm_head.bias is None
                      and all(adapter.weight_dtype(n, dtype) == dtype
                              for n in ("model.embed_tokens.weight", "lm_head.weight")))
        resident_gb = _quantized_resident_gb(store_dir, model, targets, dtype, tied, plain_head)
    dev_gb, host_gb = default_budgets(device, store, kv_gpu_gb, resident_gb)
    dev_gb = gpu_expert_gb if gpu_expert_gb is not None else dev_gb
    host_gb = host_expert_gb if host_expert_gb is not None else host_gb
    metrics = Metrics()
    cache = ExpertCache(
        store, device,
        device_slots=device_slots or slots_for_budget(dev_gb, store),
        host_slots=host_slots if host_slots is not None else slots_for_budget(host_gb, store),
        workers=workers, metrics=metrics,
    )

    if isinstance(predictor, str):
        predictor = make_predictor(predictor)
    ctx = ModelContext(layout.moe_layers, layout.num_experts, adapter.top_k,
                       adapter.routing, routers={}, norms={})
    runtime = Runtime(cache, predictor, ctx)
    runtime.adapter = adapter
    layers = model.model.layers
    with torch.device("meta"):
        for i in layout.moe_layers:
            if adapter.native:
                setattr(layers[i], adapter.moe_attr, OffloadedMoEBlock(i, config, adapter, runtime))
            else:  # the model's own block, with only its experts offloaded
                block = getattr(layers[i], adapter.moe_attr)
                block.experts = OffloadedExperts(i, block.experts.act_fn, runtime)
        if resident_quant:  # empty shells now, so the bf16 weights are never allocated on the GPU
            for name, mode in targets.items():
                lin = model.get_submodule(name)
                _set_submodule(model, name, QuantLinear(lin.in_features, lin.out_features, mode, runtime))
            if plain_head:
                emb = model.model.embed_tokens
                model.model.embed_tokens = PinnedEmbedding(emb.num_embeddings, emb.embedding_dim)
                lm = model.lm_head
                model.lm_head = QuantLinear(lm.in_features, lm.out_features, "int8", runtime)
        for name, table in load_tables(store_dir).items():  # e.g. Qwen4's n-gram table: stays on disk
            want = model.get_submodule(name)
            if (want.num_embeddings, want.embedding_dim) != (table.num_embeddings, table.embedding_dim):
                raise ValueError(f"table {name}: store has {table.num_embeddings}x{table.embedding_dim}, "
                                 f"model expects {want.num_embeddings}x{want.embedding_dim}")
            _set_submodule(model, name, table)
    # Cast on the meta device first: the offloaded blocks' routers / shared experts are created
    # in float32, and casting after to_empty left ~1.8 GB of freed fp32 memory reserved by the
    # allocator on Qwen, enough to push a 12 GB card into shared memory.
    model.to(dtype)
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if t.is_floating_point() and adapter.weight_dtype(name, dtype) != dtype:
            t.data = t.data.float()  # transformers keeps these in fp32 (e.g. a router's bias)
    model.to_empty(device=device)

    state = load_file(str(store_dir / "resident.safetensors"))
    if resident_quant:
        for name in targets:
            lin = model.get_submodule(name)
            weight = _take(state, name + ".weight", (lin.out_features, lin.in_features))
            lin.load(weight, state.pop(name + ".bias", None), device)
        if plain_head:
            shape = (config.vocab_size, config.hidden_size)
            emb_w = _take(state, "model.embed_tokens.weight", shape)
            lm_w = _take(state, "lm_head.weight", shape) if "lm_head.weight" in state or not tied else None
            model.lm_head.load(emb_w if tied or lm_w is None else lm_w, None, device)
            model.model.embed_tokens.load(emb_w.to(dtype))
            del emb_w, lm_w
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
    # Non-persistent buffers (RoPE frequencies) aren't in the checkpoint: rebuild them.
    if hasattr(model.model, "rotary_emb"):
        with torch.device(device):
            model.model.rotary_emb = type(model.model.rotary_emb)(config=config)
    model.eval()
    full_attn = all(t == "full_attention" for t in (getattr(config, "layer_types", None) or ["full_attention"]))
    if device.type == "cuda" and full_attn and config.model_type in DECODE_STEP_MODELS and decode_attn.register():  # split-K kernel for one-token bf16 decode
        model.config._attn_implementation = decode_attn.NAME

    for i in layout.moe_layers:
        block = getattr(layers[i], adapter.moe_attr)
        ctx.routers[i] = block.get_parameter(adapter.router).to(dtype)  # some models keep it in fp32
        if adapter.norm_attr is None:  # the block's input is already its router input (Qwen4)
            ctx.norms[i] = UnitRMSNorm(config.hidden_size, device, dtype)
            block.register_forward_pre_hook(_residual_hook(runtime, i))
        else:
            ctx.norms[i] = getattr(layers[i], adapter.norm_attr)
            ctx.norms[i].register_forward_pre_hook(_residual_hook(runtime, i))
    predictor.bind(ctx)

    if device.type == "cuda":
        torch.cuda.empty_cache()  # give back what loading left over
        _warn_if_vram_full(room_gb, torch.cuda.memory_reserved(device) / 2**30)
    return model, runtime, config


class UnitRMSNorm(nn.Module):
    """Identity with an all-ones `weight` (named *RMSNorm so folded_router accepts it), standing in for the post-attention RMSNorm of models
    whose MoE input is already normalized (Qwen4): lookahead's folded router W·diag(g) is then W."""

    def __init__(self, hidden: int, device, dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden, device=device, dtype=dtype), requires_grad=False)

    def forward(self, x):
        return x


# Function: _set_submodule
# Params:
#     model (nn.Module), name (str): dotted path of a submodule; new (nn.Module): replacement.
# Returns:
#     None
def _set_submodule(model, name: str, new) -> None:
    parent, _, leaf = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, leaf, new)


# Function: _quantized_resident_gb
# Params:
#     store_dir (Path), model (meta HF model), targets (dict name -> "nf4" / "int8"), dtype, tied (bool).
# Returns:
#     float: GiB the resident weights take on the GPU once quantized: resident.safetensors
#     minus the quantized weights' original size, plus their codes + scales; the embedding
#     table moves to pinned RAM, lm_head becomes int8.
def _quantized_resident_gb(store_dir, model, targets, dtype, tied, plain_head=True) -> float:
    size = (store_dir / "resident.safetensors").stat().st_size
    el = torch.empty((), dtype=dtype).element_size()
    for name, mode in targets.items():
        w = model.get_submodule(name).weight
        size += quantized_bytes(tuple(w.shape), mode) - w.numel() * el
    if not plain_head:  # embedding and lm_head stay as they are
        return size / 2**30
    emb, lm = model.model.embed_tokens.weight, model.lm_head.weight
    size -= emb.numel() * el  # to pinned RAM
    size += quantized_bytes(tuple(lm.shape), "int8") - (0 if tied else lm.numel() * el)
    return size / 2**30


# Function: _residual_hook
# Params:
#     runtime (Runtime): where to store the captured residual.
#     layer (int): the MoE layer this hook belongs to.
# Returns:
#     callable: a forward pre-hook for that layer's post_attention_layernorm.
# Description:
#     The input to post_attention_layernorm is the residual stream entering the MoE block.
#     The hook stores it, flattened to [tokens, H], in runtime.residuals[layer] for the
#     lookahead predictors.
# Usage:
#     norm.register_forward_pre_hook(_residual_hook(runtime, i))
def _residual_hook(runtime: Runtime, layer: int):
    # Function: hook
    # Params:
    #     module: the norm module (unused).
    #     args (tuple): the norm's positional inputs; args[0] is the residual [..., H].
    # Returns:
    #     None (inputs are left unchanged).
    # Description:
    #     Saves the residual as [tokens, H].
    # Usage:
    #     called by PyTorch before the norm runs.
    def hook(module, args):
        runtime.residuals[layer] = args[0].reshape(-1, args[0].shape[-1])
    return hook
