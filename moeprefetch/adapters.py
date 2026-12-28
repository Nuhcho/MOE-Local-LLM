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


class UnsupportedModel(ValueError):
    """This model can't be offloaded; the message says why."""


@dataclass(frozen=True)
class ExpertTensor:
    """Which expert weight a checkpoint tensor holds."""

    layer: int
    expert: int | None  # None for fused [E, ...] tensors
    part: str  # gate | up | gate_up | down


@dataclass(frozen=True)
class TableShard:
    """One shard of an embedding table that stays on disk (tables.DiskEmbedding)."""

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


@dataclass
class Adapter:
    """How to offload one model: made by build_adapter, cached in ADAPTERS."""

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
    def locate(self, raw: str) -> ExpertTensor | TableShard | str | None:
        key = raw
        for r in self.renamings:
            key, _ = r.rename_source_key(key)
        if self.tables and (m := re.match(self.tables, key)):
            return TableShard(m.group(1), int(m.group(2)))
        target, source, conv = key, None, None
        for conv in self.converters:
            target, source = conv.rename_source_key(key)
            if source is not None:
                break
        if target not in self.weights and f"model.{target}" in self.weights:
            target = f"model.{target}"
        m = re.search(rf"^model\.layers\.(\d+)\.{self.moe_attr}\.experts\.(gate_up_proj|down_proj)$", target)
        if m and int(m.group(1)) in self.moe_layers:
            fused = m.group(2).removesuffix("_proj")
            if source is None:
                return ExpertTensor(int(m.group(1)), None, fused)
            return self._per_expert(raw, key, int(m.group(1)), fused, source, conv)
        if source is None and target in self.weights:
            return target
        if any(re.search(p, k) for p in self.ignore for k in (raw, key, target)):
            return None
        why = "needs a conversion this project doesn't do" if source else "isn't part of the model"
        raise UnsupportedModel(f"checkpoint tensor {raw!r} {why}")

    # One expert's tensor. transformers stacks the experts (MergeModulelist) and, for gate + up,
    # concatenates the sources in order: the source's position says which half it is.
    def _per_expert(self, raw, key, layer, fused, source, conv) -> ExpertTensor:
        ops = [(type(op).__name__, getattr(op, "dim", None)) for op in conv.operations]
        n = len(conv.source_patterns)
        ok = ops == [("MergeModulelist", 0)] and n == 1
        ok |= ops == [("MergeModulelist", 0), ("Concatenate", 1)] and n == 2 and fused == "gate_up"
        m = re.search(r"\.experts\.(\d+)\.", key)
        if not ok or m is None:
            raise UnsupportedModel(f"expert tensor {raw!r} is packed in an unknown way ({ops})")
        part = fused if n == 1 else ("gate", "up")[conv.source_patterns.index(source)]
        return ExpertTensor(layer, int(m.group(1)), part)

    # Where every tensor of a checkpoint goes. Checks the names both ways before anything is
    # converted: no unexplained tensors, no missing weights.
    def plan(self, raw_keys) -> dict:
        out, unknown = {}, []
        for k in raw_keys:
            try:
                out[k] = self.locate(k)
            except UnsupportedModel as e:
                unknown.append(str(e))
        if unknown:
            raise UnsupportedModel(f"{len(unknown)} tensors can't be converted, e.g. {'; '.join(unknown[:3])}")
        have = {v if isinstance(v, str) else f"{v.name}.weight" for v in out.values()
                if isinstance(v, (str, TableShard))}
        missing = self.weights - have - ({"lm_head.weight"} if self.tied else set())
        if missing:
            raise UnsupportedModel(f"the checkpoint has no {', '.join(sorted(missing)[:3])}"
                                   + (f" and {len(missing) - 3} more" if len(missing) > 3 else ""))
        return out

    # The dtype a resident weight is stored and used in: `dtype`, or fp32 where transformers insists.
    def weight_dtype(self, name: str, dtype: torch.dtype) -> torch.dtype:
        pats = {torch.bfloat16: self.fp32, torch.float16: self.fp32 + self.fp32_half}.get(dtype, [])
        return torch.float32 if any(re.search(p.replace("*", ".*"), name) for p in pats) else dtype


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


def build_adapter(config) -> Adapter:
    from transformers import AutoModelForCausalLM
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import WeightConverter

    name = config.model_type
    try:
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(copy.deepcopy(config)).eval()
    except Exception as e:
        raise UnsupportedModel(f"transformers can't build a {name!r} text model: {e}") from e
    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None)
    if layers is None or not hasattr(inner, "embed_tokens") or not hasattr(model, "lm_head"):
        raise UnsupportedModel(f"{name!r} doesn't have the usual model.layers / embed_tokens / lm_head layout")

    # The MoE block is the layer's child that has `experts`
    found = {}
    for i, layer in enumerate(layers):
        for attr, child in layer.named_children():
            if isinstance(getattr(child, "experts", None), nn.Module):
                found[i] = attr
    if not found:
        raise UnsupportedModel(f"{name!r} has no MoE layers this project recognizes")
    if len(set(found.values())) != 1:
        raise UnsupportedModel(f"{name!r} has MoE blocks under several names: {sorted(set(found.values()))}")
    moe_layers, moe_attr = list(found), next(iter(found.values()))
    blocks = [getattr(layers[i], moe_attr) for i in moe_layers]
    shapes = [{k: tuple(v.shape) for k, v in b.state_dict().items()} for b in blocks]
    if any(s != shapes[0] for s in shapes):
        raise UnsupportedModel(f"{name!r} has MoE layers of different shapes")

    H = config.hidden_size
    block = blocks[0]
    ex = {k: tuple(v.shape) for k, v in block.experts.state_dict().items()}
    gu, down = ex.get("gate_up_proj", ()), ex.get("down_proj", ())
    if set(ex) != {"gate_up_proj", "down_proj"} or len(gu) != 3 or gu[1] % 2 or gu[2] != H \
            or down != (gu[0], H, gu[1] // 2):
        raise UnsupportedModel(f"{name!r} experts aren't plain SwiGLU MLPs: {ex}")
    E, I = gu[0], gu[1] // 2
    routers = [k for k, s in shapes[0].items() if s == (E, H) and not k.startswith(("experts.", "shared_expert"))]
    if len(routers) != 1:
        raise UnsupportedModel(f"{name!r} has no single [experts, hidden] router weight: {routers}")

    state = set(model.state_dict())
    stray = [k for k, _ in model.named_buffers() if k not in state and not k.startswith("model.rotary_emb.")]
    if stray:  # computed at load time by the model's own code: we would leave them uninitialized
        raise UnsupportedModel(f"{name!r} has buffers that aren't in the checkpoint: {stray[:3]}")
    experts = {f"model.layers.{i}.{moe_attr}.experts.{p}" for i in moe_layers for p in ex}
    transforms = get_model_conversion_mapping(model)
    first = layers[moe_layers[0]]
    norms = [n for n in _PRE_NORMS if hasattr(first, n)]
    if not norms and hasattr(first, "post_attention_layernorm") and not any(hasattr(first, n) for n in _POST_NORMS):
        norms = ["post_attention_layernorm"]
    quirks = QUIRKS.get(name, {})
    adapter = Adapter(
        model_type=name, moe_attr=moe_attr, router=routers[0], moe_layers=moe_layers, num_experts=E,
        intermediate=I, norm_attr=norms[0] if norms else None, plain_kv=_plain_kv(layers),
        tied=bool(getattr(config, "tie_word_embeddings", False)), weights=frozenset(state - experts),
        ignore=sorted(model._keys_to_ignore_on_load_unexpected or []) + [r"rotary_emb\.inv_freq"],
        fp32=sorted(model._keep_in_fp32_modules_strict or []), fp32_half=sorted(model._keep_in_fp32_modules or []),
        renamings=[t for t in transforms if not isinstance(t, WeightConverter)],
        converters=[t for t in transforms if isinstance(t, WeightConverter)], **quirks,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():  # the caller's random state stays as it was
        torch.manual_seed(0)
        _check_experts(name, block.experts)
        return _check_block(adapter, config, block)


# Every layer's attention caches plain keys and values of one shape. (Not: latent attention, whose
# keys and values differ in size, or linear attention, which keeps other state.)
def _plain_kv(layers) -> bool:
    def width(attn, name):
        return getattr(getattr(attn, name, None), "out_features", None)

    attns = [getattr(l, "self_attn", None) for l in layers]
    return all(width(a, "k_proj") and width(a, "k_proj") == width(a, "v_proj") for a in attns)


# Runs the model's expert class with tiny random weights next to the formula the runtime computes.
def _check_experts(name: str, experts: nn.Module) -> None:
    E, two_i, H = experts.gate_up_proj.shape
    h, i, T = 8, 4, 6
    try:
        ex = copy.deepcopy(experts)
        ex.gate_up_proj = nn.Parameter(torch.randn(E, 2 * i, h))
        ex.down_proj = nn.Parameter(torch.randn(E, h, i))
        for k, v in list(vars(ex).items()):  # sizes the class remembers
            if type(v) is int and "expert" not in k and v in (H, two_i // 2):
                setattr(ex, k, i if "intermediate" in k or v != H else h)
        k = min(2, E)
        x, w = torch.randn(T, h), torch.rand(T, k)
        ids = torch.stack([torch.randperm(E)[:k] for _ in range(T)])
        got = ex(x, ids, w)
        want = torch.zeros(T, h)
        for t in range(T):
            for j, e in enumerate(ids[t].tolist()):
                gate, up = (ex.gate_up_proj[e] @ x[t]).chunk(2)
                want[t] += w[t, j] * (ex.down_proj[e] @ (experts.act_fn(gate) * up))
    except Exception as err:
        raise UnsupportedModel(f"{name!r} experts couldn't be checked: {err}") from err
    if got.shape != want.shape or not torch.allclose(got, want, rtol=1e-4, atol=1e-5):
        raise UnsupportedModel(f"{name!r} experts compute something other than a SwiGLU MLP")


class _StubExperts(nn.Module):
    """Stands in for the experts while a block is checked: a cheap function of (h, ids, weights)."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, h, ids, w):
        self.calls.append((h, ids, w))
        return ((ids + 1).to(w.dtype) * w).sum(-1, keepdim=True).to(h.dtype) * h


class _StubRuntime:
    profile = False

    def __init__(self):
        self.experts = _StubExperts()

    def run_experts(self, layer, h, ids, w, act):
        return self.experts(h, ids, w)


# Runs the model's own block (random weights, stub experts) to see how it calls its experts, and
# whether OffloadedMoEBlock gives bitwise the same result.
def _check_block(adapter: Adapter, config, block: nn.Module) -> Adapter:
    name, E, H = adapter.model_type, adapter.num_experts, config.hidden_size
    runs = []
    try:
        for dtype in (torch.float32, torch.bfloat16):
            ref = copy.deepcopy(block)
            ref.experts = _StubExperts()
            ref.to_empty(device="cpu")
            for k, t in ref.state_dict().items():
                if not t.is_floating_point():
                    raise UnsupportedModel(f"{name!r} MoE block has a non-float weight: {k}")
                t.normal_(0, 2 / H ** 0.5)
            for k, t in list(ref.named_parameters()) + list(ref.named_buffers()):
                t.data = t.data.to(adapter.weight_dtype(f"model.layers.0.{adapter.moe_attr}.{k}", dtype))
            x = torch.randn(1, 16, H, dtype=dtype)
            out = ref(x.clone())
            if len(ref.experts.calls) != 1:
                raise UnsupportedModel(f"{name!r} MoE block runs its experts {len(ref.experts.calls)} times per call")
            h, ids, w = ref.experts.calls[0]
            ok = (h.shape == (16, H) and ids.dim() == 2 and ids.shape == w.shape and ids.shape[0] == 16
                  and not ids.is_floating_point() and int(ids.min()) >= 0 and int(ids.max()) < E
                  and all(len(set(r)) == len(r) for r in ids.tolist()))
            if not ok:
                raise UnsupportedModel(f"{name!r} MoE block calls its experts in an unknown way")
            runs.append((ref, x, out, ids, w))
    except UnsupportedModel:
        raise
    except Exception as err:
        raise UnsupportedModel(f"{name!r} MoE block couldn't be checked: {err}") from err
    adapter = replace(adapter, top_k=runs[0][3].shape[1])
    for routing, norm in (("softmax_topk", False), ("softmax_topk", True), ("topk_softmax", False)):
        for fp32 in (False, True):
            cand = replace(adapter, native=True, routing=routing, norm_topk_prob=norm, fp32_weights=fp32,
                           has_shared_expert=hasattr(block, "shared_expert"))
            if _matches(cand, config, runs):
                return cand
    return adapter


def _matches(adapter: Adapter, config, runs) -> bool:
    from .moe_block import OffloadedMoEBlock

    for ref, x, out, ids, w in runs:
        rt = _StubRuntime()
        try:
            ours = OffloadedMoEBlock(0, config, adapter, rt).to(x.dtype)
            ours.load_state_dict(ref.state_dict())
            if any(a.dtype != b.dtype for a, b in zip(ours.state_dict().values(), ref.state_dict().values())):
                return False  # transformers keeps some of its weights in fp32
            got = ours(x.clone())
        except (AttributeError, KeyError, RuntimeError, TypeError):  # other weights or config fields
            return False
        _, ids2, w2 = rt.experts.calls[0]
        if not (isinstance(out, torch.Tensor) and torch.equal(ids, ids2) and w.dtype == w2.dtype
                and torch.equal(w, w2) and torch.equal(out, got)):
            return False
    return True
