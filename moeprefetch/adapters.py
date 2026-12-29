"""Works out how to offload any MoE model by inspecting it, instead of a hand-written entry per model.

get_adapter(config) builds the Hugging Face model without weights (meta device) and reads off where
the MoE block, its router and its experts are, which layers have one, and every size. Checkpoint
names come from transformers' own conversion table. Nothing about the math is assumed:
  * experts must be SwiGLU, W_down @ (act(W_gate @ x) * (W_up @ x)), stored as gate_up_proj
    [E, 2I, H] and down_proj [E, H, I]. Tiny random experts are run and compared to check it.
  * the model's block is run on random inputs next to OffloadedMoEBlock. If the results are bitwise
    equal, OffloadedMoEBlock replaces it (`native`: fast routing kernels, CUDA graphs). If not
    (sigmoid scores, expert groups, bias terms, ...), Hugging Face's block stays and only its
    experts are offloaded.

A model that fails a check raises UnsupportedModel with the reason, never wrong text.
"""

from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import dataclass, field, replace

import torch
import torch.nn.functional as F
from torch import nn


# This model can't be offloaded. The message says why.
class UnsupportedModel(ValueError):
    pass


# Which expert weight a checkpoint tensor holds
@dataclass(frozen=True)
class ExpertTensor:
    layer: int
    expert: int | None  # None for fused [E, ...] tensors
    part: str  # gate | up | gate_up | down


# One piece of an embedding table that stays on disk (tables.DiskEmbedding)
@dataclass(frozen=True)
class TableShard:
    name: str  # module path
    index: int


# What can't be read from the model: how a few checkpoints are packaged. Keyed by the text model's type.
#   tables: regex (module path, shard index) of embedding tables kept on disk
#   tokenizer_dir: subfolder holding the tokenizer files
QUIRKS = {
    "qwen4_moe_text": dict(
        tables=r"^(model\.layers\.\d+\.ple\.ple_embedding\.ngram_embedding)\.shard_(\d+)\.weight$",
        tokenizer_dir="tokenizer-compat",
    ),
}

# Norms that can sit right before the MoE block, by the names transformers uses
_PRE_NORMS = ("pre_mlp_layernorm", "pre_feedforward_layernorm", "pre_ff_layernorm")
_POST_NORMS = ("post_mlp_layernorm", "post_feedforward_layernorm")


# How to offload one model. Made by build_adapter, cached in ADAPTERS.
@dataclass
class Adapter:
    model_type: str
    moe_attr: str  # attribute of the decoder layer holding the MoE block
    router: str  # router weight [E, H] inside the block, e.g. "gate.weight"
    moe_layers: list[int]
    num_experts: int  # E
    intermediate: int  # I
    top_k: int = 0
    native: bool = False  # OffloadedMoEBlock replaces the block (else only its experts are replaced)
    routing: str = "softmax_topk"  # native blocks: "softmax_topk" or "topk_softmax"
    norm_topk_prob: bool = False  # native blocks: top-k weights renormalized to sum to 1
    fp32_weights: bool = False  # native blocks: routing weights stay fp32 in a bf16 model (Mixtral)
    has_shared_expert: bool = False  # native blocks: sigmoid-gated shared expert
    # norm right before the MoE block (lookahead reads the residual stream there); None: read the
    # block's own input. Only affects how good predictions are, never the output.
    norm_attr: str | None = None
    plain_kv: bool = False  # attention caches plain [B, heads, n, D] keys and values (StreamingKVCache)
    text_config: bool = False  # the checkpoint is multimodal: only its text model is used
    tables: str | None = None
    tokenizer_dir: str | None = None
    tied: bool = False  # lm_head shares the embedding table
    weights: frozenset = frozenset()  # every non-expert weight the model needs
    ignore: list[str] = field(default_factory=list)  # regexes of checkpoint tensors the model doesn't use
    fp32: list[str] = field(default_factory=list)  # weights kept in fp32 in a bf16 / fp16 model
    fp32_half: list[str] = field(default_factory=list)  # more of them, for fp16 only
    renamings: list = field(default_factory=list, repr=False)  # transformers' WeightRenaming
    converters: list = field(default_factory=list, repr=False)  # transformers' WeightConverter

    @property
    def router_attr(self) -> str:
        return self.router.split(".")[0]

    # Where a checkpoint tensor goes: an ExpertTensor, a TableShard, the name of a resident weight,
    # or None if the model doesn't use it. Raises UnsupportedModel for a name nothing explains.
    def locate(self, raw_key: str) -> ExpertTensor | TableShard | str | None:
        key = raw_key
        for renaming in self.renamings:
            key, _ = renaming.rename_source_key(key)
        if self.tables and (match := re.match(self.tables, key)):
            return TableShard(match.group(1), int(match.group(2)))
        target, source, converter = key, None, None
        for converter in self.converters:
            target, source = converter.rename_source_key(key)
            if source is not None:
                break
        if target not in self.weights and f"model.{target}" in self.weights:
            target = f"model.{target}"
        match = re.search(rf"^model\.layers\.(\d+)\.{self.moe_attr}\.experts\.(gate_up_proj|down_proj)$", target)
        if match and int(match.group(1)) in self.moe_layers:
            part = match.group(2).removesuffix("_proj")
            if source is None:
                return ExpertTensor(int(match.group(1)), None, part)
            return self._per_expert(raw_key, key, int(match.group(1)), part, source, converter)
        if source is None and target in self.weights:
            return target
        if any(re.search(pattern, name) for pattern in self.ignore for name in (raw_key, key, target)):
            return None
        reason = "needs a conversion this project doesn't do" if source else "isn't part of the model"
        raise UnsupportedModel(f"checkpoint tensor {raw_key!r} {reason}")

    # One expert's tensor. transformers stacks the experts (MergeModulelist) and, for gate + up,
    # concatenates the sources in order: the source's position says which half it is.
    def _per_expert(self, raw_key, key, layer, fused_part, source, converter) -> ExpertTensor:
        operations = [(type(operation).__name__, getattr(operation, "dim", None)) for operation in converter.operations]
        num_sources = len(converter.source_patterns)
        known = operations == [("MergeModulelist", 0)] and num_sources == 1
        known |= (operations == [("MergeModulelist", 0), ("Concatenate", 1)] and num_sources == 2
                  and fused_part == "gate_up")
        match = re.search(r"\.experts\.(\d+)\.", key)
        if not known or match is None:
            raise UnsupportedModel(f"expert tensor {raw_key!r} is packed in an unknown way ({operations})")
        part = fused_part if num_sources == 1 else ("gate", "up")[converter.source_patterns.index(source)]
        return ExpertTensor(layer, int(match.group(1)), part)

    # Where every tensor of a checkpoint goes. Checks the names both ways before anything is
    # converted: no unexplained tensors, no missing weights.
    def plan(self, raw_keys) -> dict:
        out, unknown = {}, []
        for raw_key in raw_keys:
            try:
                out[raw_key] = self.locate(raw_key)
            except UnsupportedModel as error:
                unknown.append(str(error))
        if unknown:
            raise UnsupportedModel(f"{len(unknown)} tensors can't be converted, e.g. {'; '.join(unknown[:3])}")
        found = {target if isinstance(target, str) else f"{target.name}.weight" for target in out.values()
                 if isinstance(target, (str, TableShard))}
        missing = self.weights - found - ({"lm_head.weight"} if self.tied else set())
        if missing:
            raise UnsupportedModel(f"the checkpoint has no {', '.join(sorted(missing)[:3])}"
                                   + (f" and {len(missing) - 3} more" if len(missing) > 3 else ""))
        return out

    # The dtype a resident weight is stored and used in: `dtype`, or fp32 where transformers insists.
    def weight_dtype(self, name: str, dtype: torch.dtype) -> torch.dtype:
        patterns = {torch.bfloat16: self.fp32, torch.float16: self.fp32 + self.fp32_half}.get(dtype, [])
        keep_fp32 = any(re.search(pattern.replace("*", ".*"), name) for pattern in patterns)
        return torch.float32 if keep_fp32 else dtype


ADAPTERS: dict[str, Adapter] = {}  # filled by get_adapter: one per distinct config


# The text model's config (the config itself unless the checkpoint is multimodal).
def text_config(config):
    return getattr(config, "text_config", None) or config


# The adapter for a model config: built on first use, then reused. Raises UnsupportedModel.
def get_adapter(config) -> Adapter:
    text = text_config(config)
    key = f"{text.model_type}-{hashlib.sha1(text.to_json_string().encode()).hexdigest()}"
    if key not in ADAPTERS:
        ADAPTERS[key] = build_adapter(text)
    return replace(ADAPTERS[key], text_config=text is not config)


# Inspect a model and work out its adapter
def build_adapter(config) -> Adapter:
    from transformers import AutoModelForCausalLM
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import WeightConverter

    name = config.model_type
    try:
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(copy.deepcopy(config)).eval()
    except Exception as error:
        raise UnsupportedModel(f"transformers can't build a {name!r} text model: {error}") from error
    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None)
    if layers is None or not hasattr(inner, "embed_tokens") or not hasattr(model, "lm_head"):
        raise UnsupportedModel(f"{name!r} doesn't have the usual model.layers / embed_tokens / lm_head layout")

    # The MoE block is the layer's child that has `experts`
    found = {}
    for index, layer in enumerate(layers):
        for attr, child in layer.named_children():
            if isinstance(getattr(child, "experts", None), nn.Module):
                found[index] = attr
    if not found:
        raise UnsupportedModel(f"{name!r} has no MoE layers this project recognizes")
    if len(set(found.values())) != 1:
        raise UnsupportedModel(f"{name!r} has MoE blocks under several names: {sorted(set(found.values()))}")
    moe_layers, moe_attr = list(found), next(iter(found.values()))
    blocks = [getattr(layers[index], moe_attr) for index in moe_layers]
    shapes = [{key: tuple(tensor.shape) for key, tensor in moe_block.state_dict().items()} for moe_block in blocks]
    if any(shape != shapes[0] for shape in shapes):
        raise UnsupportedModel(f"{name!r} has MoE layers of different shapes")

    # Expert sizes
    H = config.hidden_size
    block = blocks[0]
    expert_shapes = {key: tuple(tensor.shape) for key, tensor in block.experts.state_dict().items()}
    gate_up, down = expert_shapes.get("gate_up_proj", ()), expert_shapes.get("down_proj", ())
    if set(expert_shapes) != {"gate_up_proj", "down_proj"} or len(gate_up) != 3 or gate_up[1] % 2 or gate_up[2] != H \
            or down != (gate_up[0], H, gate_up[1] // 2):
        raise UnsupportedModel(f"{name!r} experts aren't plain SwiGLU MLPs: {expert_shapes}")
    E, I = gate_up[0], gate_up[1] // 2
    routers = [key for key, shape in shapes[0].items()
               if shape == (E, H) and not key.startswith(("experts.", "shared_expert"))]
    if len(routers) != 1:
        raise UnsupportedModel(f"{name!r} has no single [experts, hidden] router weight: {routers}")

    # Buffers computed by the model's own code would be left uninitialized
    state = set(model.state_dict())
    unsaved = [key for key, _ in model.named_buffers()
               if key not in state and not key.startswith("model.rotary_emb.")]
    if unsaved:
        raise UnsupportedModel(f"{name!r} has buffers that aren't in the checkpoint: {unsaved[:3]}")

    experts = {f"model.layers.{index}.{moe_attr}.experts.{part}" for index in moe_layers for part in expert_shapes}
    transforms = get_model_conversion_mapping(model)

    # The norm right before the MoE block
    first = layers[moe_layers[0]]
    norms = [norm for norm in _PRE_NORMS if hasattr(first, norm)]
    if (not norms and hasattr(first, "post_attention_layernorm")
            and not any(hasattr(first, norm) for norm in _POST_NORMS)):
        norms = ["post_attention_layernorm"]

    quirks = QUIRKS.get(name, {})
    adapter = Adapter(
        model_type=name, moe_attr=moe_attr, router=routers[0], moe_layers=moe_layers, num_experts=E,
        intermediate=I, norm_attr=norms[0] if norms else None, plain_kv=_plain_kv(layers),
        tied=bool(getattr(config, "tie_word_embeddings", False)), weights=frozenset(state - experts),
        ignore=sorted(model._keys_to_ignore_on_load_unexpected or []) + [r"rotary_emb\.inv_freq"],
        fp32=sorted(model._keep_in_fp32_modules_strict or []),
        fp32_half=sorted(model._keep_in_fp32_modules or []),
        renamings=[transform for transform in transforms if not isinstance(transform, WeightConverter)],
        converters=[transform for transform in transforms if isinstance(transform, WeightConverter)], **quirks,
    )

    # Check the math. The caller's random state stays as it was.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(0)
        _check_experts(name, block.experts)
        return _check_block(adapter, config, block)


# Every layer's attention caches plain keys and values of one shape. (Not: latent attention, whose
# keys and values differ in size, or linear attention, which keeps other state.)
def _plain_kv(layers) -> bool:
    def width(attn, name):
        return getattr(getattr(attn, name, None), "out_features", None)

    attentions = [getattr(layer, "self_attn", None) for layer in layers]
    return all(width(attention, "k_proj") and width(attention, "k_proj") == width(attention, "v_proj")
               for attention in attentions)


# Runs the model's expert class with tiny random weights next to the formula the runtime computes.
def _check_experts(name: str, experts: nn.Module) -> None:
    E, double_i, H = experts.gate_up_proj.shape
    small_h, small_i, num_tokens = 8, 4, 6
    try:
        small_experts = copy.deepcopy(experts)
        small_experts.gate_up_proj = nn.Parameter(torch.randn(E, 2 * small_i, small_h))
        small_experts.down_proj = nn.Parameter(torch.randn(E, small_h, small_i))
        for attr, value in list(vars(small_experts).items()):  # sizes the class remembers
            if type(value) is int and "expert" not in attr and value in (H, double_i // 2):
                setattr(small_experts, attr, small_i if "intermediate" in attr or value != H else small_h)
        top_k = min(2, E)
        x, weights = torch.randn(num_tokens, small_h), torch.rand(num_tokens, top_k)
        ids = torch.stack([torch.randperm(E)[:top_k] for _ in range(num_tokens)])

        # Compare the class with the formula
        output = small_experts(x, ids, weights)
        expected = torch.zeros(num_tokens, small_h)
        for token in range(num_tokens):
            for rank, expert in enumerate(ids[token].tolist()):
                gate, up = (small_experts.gate_up_proj[expert] @ x[token]).chunk(2)
                gated = experts.act_fn(gate) * up
                expected[token] += weights[token, rank] * (small_experts.down_proj[expert] @ gated)
    except Exception as error:
        raise UnsupportedModel(f"{name!r} experts couldn't be checked: {error}") from error
    if output.shape != expected.shape or not torch.allclose(output, expected, rtol=1e-4, atol=1e-5):
        raise UnsupportedModel(f"{name!r} experts compute something other than a SwiGLU MLP")


# Stands in for the experts while a block is checked: a cheap function of its inputs
class _StubExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, hidden, ids, weights):
        self.calls.append((hidden, ids, weights))
        return ((ids + 1).to(weights.dtype) * weights).sum(-1, keepdim=True).to(hidden.dtype) * hidden


class _StubRuntime:
    profile = False

    def __init__(self):
        self.experts = _StubExperts()

    def run_experts(self, layer, hidden, ids, weights, act):
        return self.experts(hidden, ids, weights)


# Runs the model's own block (random weights, stub experts) to see how it calls its experts, and
# whether OffloadedMoEBlock gives bitwise the same result.
def _check_block(adapter: Adapter, config, block: nn.Module) -> Adapter:
    name, E, H = adapter.model_type, adapter.num_experts, config.hidden_size
    runs = []
    try:
        for dtype in (torch.float32, torch.bfloat16):
            # A copy of the block with small random weights
            reference = copy.deepcopy(block)
            reference.experts = _StubExperts()
            reference.to_empty(device="cpu")
            for key, tensor in reference.state_dict().items():
                if not tensor.is_floating_point():
                    raise UnsupportedModel(f"{name!r} MoE block has a non-float weight: {key}")
                tensor.normal_(0, 2 / H ** 0.5)
            for key, tensor in list(reference.named_parameters()) + list(reference.named_buffers()):
                tensor.data = tensor.data.to(adapter.weight_dtype(f"model.layers.0.{adapter.moe_attr}.{key}", dtype))

            # Run it and see how it calls its experts
            x = torch.randn(1, 16, H, dtype=dtype)
            out = reference(x.clone())
            if len(reference.experts.calls) != 1:
                raise UnsupportedModel(
                    f"{name!r} MoE block runs its experts {len(reference.experts.calls)} times per call")
            hidden, ids, weights = reference.experts.calls[0]
            understood = (hidden.shape == (16, H) and ids.dim() == 2 and ids.shape == weights.shape
                          and ids.shape[0] == 16 and not ids.is_floating_point()
                          and int(ids.min()) >= 0 and int(ids.max()) < E
                          and all(len(set(token_ids)) == len(token_ids) for token_ids in ids.tolist()))
            if not understood:
                raise UnsupportedModel(f"{name!r} MoE block calls its experts in an unknown way")
            runs.append((reference, x, out, ids, weights))
    except UnsupportedModel:
        raise
    except Exception as error:
        raise UnsupportedModel(f"{name!r} MoE block couldn't be checked: {error}") from error

    # Try each kind of routing OffloadedMoEBlock knows
    adapter = replace(adapter, top_k=runs[0][3].shape[1])
    for routing, norm_topk in (("softmax_topk", False), ("softmax_topk", True), ("topk_softmax", False)):
        for fp32 in (False, True):
            candidate = replace(adapter, native=True, routing=routing, norm_topk_prob=norm_topk, fp32_weights=fp32,
                                has_shared_expert=hasattr(block, "shared_expert"))
            if _matches(candidate, config, runs):
                return candidate
    return adapter


# Does OffloadedMoEBlock with this adapter give bitwise the same results as the model's own block?
def _matches(adapter: Adapter, config, runs) -> bool:
    from .moe_block import OffloadedMoEBlock

    for reference, x, out, ids, weights in runs:
        runtime = _StubRuntime()
        try:
            ours = OffloadedMoEBlock(0, config, adapter, runtime).to(x.dtype)
            ours.load_state_dict(reference.state_dict())
            if any(our_weight.dtype != its_weight.dtype
                   for our_weight, its_weight in zip(ours.state_dict().values(), reference.state_dict().values())):
                return False  # transformers keeps some of its weights in fp32
            our_out = ours(x.clone())
        except (AttributeError, KeyError, RuntimeError, TypeError):  # other weights or config fields
            return False
        _, our_ids, our_weights = runtime.experts.calls[0]
        if not (isinstance(out, torch.Tensor) and torch.equal(ids, our_ids) and weights.dtype == our_weights.dtype
                and torch.equal(weights, our_weights) and torch.equal(out, our_out)):
            return False
    return True
