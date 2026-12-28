"""Per-architecture knowledge: where the MoE block lives, how routing works,
and how checkpoint tensor names map onto experts and resident weights.

All supported models share the same expert shape: a SwiGLU MLP with a
gate/up projection (stored fused as [2*I, H], gate rows first) and a down
projection [H, I]:
    expert(x) = W_down @ ( act(W_gate @ x) * (W_up @ x) )      (* = elementwise)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Per-expert checkpoint tensors: model.layers.{L}.<moe>.experts.{E}.<part>.weight
_PER_EXPERT = re.compile(
    r"^model\.layers\.(\d+)\.(?:mlp|block_sparse_moe)\.experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj|w1|w3|w2)\.weight$"
)
# Fused checkpoint tensors holding every expert of a layer: [E, ...]
_FUSED = re.compile(
    r"^model\.layers\.(\d+)\.(?:mlp|block_sparse_moe)\."
    r"(experts\.gate_up_proj|experts\.down_proj|input_linear\.weight|output_linear\.weight)$"
)
_PART = {
    "gate_proj": "gate", "w1": "gate",
    "up_proj": "up", "w3": "up",
    "down_proj": "down", "w2": "down",
    "experts.gate_up_proj": "gate_up", "input_linear.weight": "gate_up",
    "experts.down_proj": "down", "output_linear.weight": "down",
}


@dataclass(frozen=True)
class ExpertTensor:
    """Which expert weight a checkpoint tensor holds (result of Adapter.parse_expert_key)."""

    layer: int
    expert: int | None  # None for fused [E, ...] tensors
    part: str  # gate | up | gate_up | down


@dataclass
class Adapter:
    """Architecture-specific names and rules. One instance per model_type in ADAPTERS."""

    model_type: str
    moe_attr: str  # attribute of the decoder layer holding the MoE block
    router_attr: str  # attribute of the MoE block holding the router weight
    routing: str  # "softmax_topk" or "topk_softmax"
    renames: list[tuple[str, str]] = field(default_factory=list)  # checkpoint -> module names
    has_shared_expert: bool = False
    # applied to every checkpoint key before anything else (e.g. Qwen4's `model.language_model.`)
    source_renames: list[tuple[str, str]] = field(default_factory=list)
    skip: list[str] = field(default_factory=list)  # regexes of checkpoint keys to drop (vision, MTP)
    text_config: bool = False  # the checkpoint is multimodal: the store keeps config.text_config
    # residual-stream norm in front of the MoE block (lookahead hook); None: the block's input is
    # already its router input (Qwen4's hyper-connection mix), hooked on the block itself
    norm_attr: str | None = "post_attention_layernorm"
    # big embedding tables kept on disk (memory-mapped): regex with groups (module path, shard index)
    tables: str | None = None
    tokenizer_dir: str | None = None  # subfolder with the tokenizer files to copy, if not the root

    # Function: normalize_key
    # Params:
    #     key (str): a raw checkpoint tensor name.
    # Returns:
    #     str | None: the key after source_renames, or None if it matches `skip`.
    def normalize_key(self, key: str) -> str | None:
        for pattern, repl in self.source_renames:
            key = re.sub(pattern, repl, key)
        return None if any(re.search(p, key) for p in self.skip) else key

    # Function: parse_table_key
    # Params:
    #     key (str): a normalized checkpoint tensor name.
    # Returns:
    #     (str, int) | None: (module path of the disk table, shard index) if the tensor is a shard
    #     of one, else None.
    def parse_table_key(self, key: str) -> tuple[str, int] | None:
        m = re.match(self.tables, key) if self.tables else None
        return (m.group(1), int(m.group(2))) if m else None

    # Function: parse_expert_key
    # Params:
    #     key (str): a tensor name from a safetensors checkpoint.
    # Returns:
    #     ExpertTensor | None: (layer, expert, part) if the tensor is expert weight,
    #     None for resident (non-expert) weights. `expert` is None for fused tensors
    #     that hold all experts of a layer as [E, ...].
    # Description:
    #     Matches both the per-expert naming (experts.3.gate_proj / w1 ...) and the fused
    #     naming (experts.gate_up_proj, input_linear ...).
    # Usage:
    #     et = adapter.parse_expert_key("model.layers.2.mlp.experts.5.up_proj.weight")
    #     # -> ExpertTensor(layer=2, expert=5, part="up")
    def parse_expert_key(self, key: str) -> ExpertTensor | None:
        m = _PER_EXPERT.match(key)
        if m:
            return ExpertTensor(int(m.group(1)), int(m.group(2)), _PART[m.group(3)])
        m = _FUSED.match(key)
        if m:
            return ExpertTensor(int(m.group(1)), None, _PART[m.group(2)])
        return None

    # Function: rename_resident
    # Params:
    #     key (str): checkpoint name of a resident (non-expert) tensor.
    # Returns:
    #     str: the name the module tree built by transformers expects.
    # Description:
    #     Applies this architecture's regex renames in order (e.g. Mixtral's
    #     `.block_sparse_moe.` -> `.mlp.`).
    # Usage:
    #     resident[adapter.rename_resident(key)] = tensor
    def rename_resident(self, key: str) -> str:
        for pattern, repl in self.renames:
            key = re.sub(pattern, repl, key)
        return key

    # Function: moe_layers
    # Params:
    #     config: the Hugging Face model config.
    # Returns:
    #     list[int]: indices of decoder layers that have an MoE block.
    # Description:
    #     Every layer for most models. Qwen2-MoE can mix in dense layers: layer i is MoE iff
    #     i is not in mlp_only_layers and (i + 1) % decoder_sparse_step == 0.
    # Usage:
    #     layers = adapter.moe_layers(config)
    def moe_layers(self, config) -> list[int]:
        n = config.num_hidden_layers
        if self.model_type == "qwen2_moe":
            step = getattr(config, "decoder_sparse_step", 1)
            dense = set(getattr(config, "mlp_only_layers", []) or [])
            # MoE iff i not dense and (i + 1) mod step == 0
            return [i for i in range(n) if i not in dense and (i + 1) % step == 0]
        return list(range(n))

    # Function: num_experts
    # Params:
    #     config: the Hugging Face model config.
    # Returns:
    #     int: experts per MoE layer (E).
    # Description:
    #     Reads `num_experts` or `num_local_experts`, whichever the config uses.
    #     Raises ValueError if neither is present.
    # Usage:
    #     E = adapter.num_experts(config)
    def num_experts(self, config) -> int:
        for name in ("num_experts", "num_local_experts"):
            if getattr(config, name, None):
                return getattr(config, name)
        raise ValueError("config has no expert count")

    # Function: expert_intermediate
    # Params:
    #     config: the Hugging Face model config.
    # Returns:
    #     int: an expert's hidden width I (rows of W_gate / W_up).
    # Description:
    #     `moe_intermediate_size` when the model has one (Qwen2-MoE, where intermediate_size
    #     belongs to dense/shared MLPs), otherwise `intermediate_size`.
    # Usage:
    #     I = adapter.expert_intermediate(config)
    def expert_intermediate(self, config) -> int:
        return getattr(config, "moe_intermediate_size", None) or config.intermediate_size

    # Function: norm_topk_prob
    # Params:
    #     config: the Hugging Face model config.
    # Returns:
    #     bool: whether the top-k routing weights are renormalized to sum to 1.
    # Description:
    #     If True: w_i = p_i / sum_{j in topk} p_j. Mixtral always renormalizes;
    #     the others follow config.norm_topk_prob (default False).
    # Usage:
    #     self.norm_topk_prob = adapter.norm_topk_prob(config)
    def norm_topk_prob(self, config) -> bool:
        if self.model_type == "mixtral":
            return True
        return bool(getattr(config, "norm_topk_prob", False))


ADAPTERS = {
    "olmoe": Adapter("olmoe", moe_attr="mlp", router_attr="gate", routing="softmax_topk"),
    "qwen2_moe": Adapter(
        "qwen2_moe", moe_attr="mlp", router_attr="gate", routing="softmax_topk", has_shared_expert=True
    ),
    "mixtral": Adapter(
        "mixtral", moe_attr="mlp", router_attr="gate", routing="softmax_topk",
        renames=[(r"\.block_sparse_moe\.", ".mlp.")],
    ),
    # Qwen4-MoE (text part): MoE block like Qwen2-MoE (softmax -> top-k, shared expert with a
    # sigmoid gate, fused 3D experts); hyper-connections instead of a post-attention norm, a
    # hybrid linear/full attention stack and a 38 GB hashed n-gram table (kept on disk)
    "qwen4_moe": (_qwen4 := Adapter(
        "qwen4_moe", moe_attr="mlp", router_attr="gate", routing="softmax_topk", has_shared_expert=True,
        source_renames=[(r"^model\.language_model\.", "model.")],
        skip=[r"^model\.visual\.", r"^mtp\."], text_config=True, norm_attr=None,
        tables=r"^(model\.layers\.\d+\.ple\.ple_embedding\.ngram_embedding)\.shard_(\d+)\.weight$",
        tokenizer_dir="tokenizer-compat",
    )),
    "qwen4_moe_text": _qwen4,
    "granitemoe": Adapter(
        "granitemoe", moe_attr="block_sparse_moe", router_attr="router", routing="topk_softmax",
        renames=[(r"\.router\.layer\.weight$", ".router.weight")],
    ),
}


# Function: get_adapter
# Params:
#     config: a Hugging Face model config (anything with `.model_type`).
# Returns:
#     Adapter: the adapter for that architecture.
# Description:
#     Raises ValueError listing the supported types if the architecture is unknown.
#     To support a new architecture, add an entry to ADAPTERS.
# Usage:
#     adapter = get_adapter(AutoConfig.from_pretrained(path))
def get_adapter(config) -> Adapter:
    try:
        return ADAPTERS[config.model_type]
    except KeyError:
        raise ValueError(
            f"unsupported model type {config.model_type!r}; supported: {sorted(ADAPTERS)}"
        ) from None
