"""Per-architecture knowledge: where the MoE block lives, how routing works,
and how checkpoint tensor names map onto experts and resident weights.

All supported models share the same expert shape: a SwiGLU MLP with a
gate/up projection (stored fused as [2*I, H], gate rows first) and a down
projection [H, I].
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
    layer: int
    expert: int | None  # None for fused [E, ...] tensors
    part: str  # gate | up | gate_up | down


@dataclass
class Adapter:
    model_type: str
    moe_attr: str  # attribute of the decoder layer holding the MoE block
    router_attr: str  # attribute of the MoE block holding the router weight
    routing: str  # "softmax_topk" or "topk_softmax"
    renames: list[tuple[str, str]] = field(default_factory=list)  # checkpoint -> module names
    has_shared_expert: bool = False

    def parse_expert_key(self, key: str) -> ExpertTensor | None:
        m = _PER_EXPERT.match(key)
        if m:
            return ExpertTensor(int(m.group(1)), int(m.group(2)), _PART[m.group(3)])
        m = _FUSED.match(key)
        if m:
            return ExpertTensor(int(m.group(1)), None, _PART[m.group(2)])
        return None

    def rename_resident(self, key: str) -> str:
        for pattern, repl in self.renames:
            key = re.sub(pattern, repl, key)
        return key

    def moe_layers(self, config) -> list[int]:
        n = config.num_hidden_layers
        if self.model_type == "qwen2_moe":
            step = getattr(config, "decoder_sparse_step", 1)
            dense = set(getattr(config, "mlp_only_layers", []) or [])
            return [i for i in range(n) if i not in dense and (i + 1) % step == 0]
        return list(range(n))

    def num_experts(self, config) -> int:
        for name in ("num_experts", "num_local_experts"):
            if getattr(config, name, None):
                return getattr(config, name)
        raise ValueError("config has no expert count")

    def expert_intermediate(self, config) -> int:
        return getattr(config, "moe_intermediate_size", None) or config.intermediate_size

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
    "granitemoe": Adapter(
        "granitemoe", moe_attr="block_sparse_moe", router_attr="router", routing="topk_softmax",
        renames=[(r"\.router\.layer\.weight$", ".router.weight")],
    ),
}


def get_adapter(config) -> Adapter:
    try:
        return ADAPTERS[config.model_type]
    except KeyError:
        raise ValueError(
            f"unsupported model type {config.model_type!r}; supported: {sorted(ADAPTERS)}"
        ) from None
