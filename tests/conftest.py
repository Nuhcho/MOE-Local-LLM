import pytest
import torch
from transformers import (AutoModelForCausalLM, GraniteMoeConfig, MixtralConfig, OlmoeConfig,
                          Qwen2MoeConfig)

from moeprefetch.convert import convert

COMMON = dict(vocab_size=128, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
              num_key_value_heads=2, num_experts_per_tok=2, max_position_embeddings=64,
              bos_token_id=1, eos_token_id=2, pad_token_id=0)

CONFIGS = {
    "olmoe": lambda: OlmoeConfig(intermediate_size=16, num_experts=8, **COMMON),
    "qwen2_moe": lambda: Qwen2MoeConfig(intermediate_size=48, moe_intermediate_size=16,
                                        shared_expert_intermediate_size=24, num_experts=8,
                                        norm_topk_prob=False, **COMMON),
    "mixtral": lambda: MixtralConfig(intermediate_size=16, num_local_experts=8, **COMMON),
    "granitemoe": lambda: GraniteMoeConfig(intermediate_size=16, num_local_experts=8,
                                           embedding_multiplier=2.0, residual_multiplier=0.5,
                                           logits_scaling=4.0, **COMMON),
}


def make_tiny(model_type: str, root, seed: int = 0):
    """Save a random tiny model, convert it, and return (reference model, store dir)."""
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(CONFIGS[model_type]()).eval()
    src, store = root / "hf", root / "store"
    model.save_pretrained(src)
    convert(str(src), store, dtype="float32", log=lambda *_: None)
    reference = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32).eval()
    return reference, store


@pytest.fixture(params=sorted(CONFIGS))
def tiny(request, tmp_path):
    return (request.param, *make_tiny(request.param, tmp_path))
