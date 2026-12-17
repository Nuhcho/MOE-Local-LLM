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


# ---- dashboard database (bench/db.py, PostgreSQL) ---------------------------------------------

import os
import uuid

PG_URL = os.environ.get("MOE_TEST_DB_URL", "postgresql://moe:moe@127.0.0.1:5434/moe")
NO_DB = "postgresql://nobody:x@127.0.0.1:1/none?connect_timeout=1"  # refuses at once


@pytest.fixture(autouse=True)
def _never_the_real_dashboard_db(monkeypatch):
    """Tests must not write into the real dashboard database (the suite's default)."""
    import bench.db

    monkeypatch.setattr(bench.db, "DEFAULT_DB", NO_DB)


# Function: new_db
# Returns:
#     callable () -> str: each call creates an empty schema and returns a URL whose
#         search_path is that schema; all of them are dropped after the test.
# Description:
#     Uses the compose Postgres (or $MOE_TEST_DB_URL); skips the test if it isn't running.
# Usage:
#     def test_x(new_db): url = new_db()
@pytest.fixture
def new_db():
    psycopg = pytest.importorskip("psycopg")
    try:
        admin = psycopg.connect(PG_URL, connect_timeout=3, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("Postgres not running: docker compose -f grafana/docker-compose.yml up -d")
    made = []

    def make():
        schema = f"test_{uuid.uuid4().hex[:12]}"
        admin.execute(f"CREATE SCHEMA {schema}")
        made.append(schema)
        sep = "&" if "?" in PG_URL else "?"
        return f"{PG_URL}{sep}options=-csearch_path%3D{schema}"

    yield make
    for schema in made:
        admin.execute(f"DROP SCHEMA {schema} CASCADE")
    admin.close()
