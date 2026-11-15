"""Convert a Hugging Face MoE checkpoint into a packed expert store."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig

from .adapters import get_adapter
from .store import DTYPES, StoreLayout

_COPY_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "tokenizer.model", "vocab.json", "merges.txt",
               "chat_template.jinja", "added_tokens.json")


# Function: resolve_source
#
# Params:
#     source (str): a local checkpoint directory or a Hugging Face repo id.
#
# Returns:
#     Path: a local directory containing the checkpoint.
#
# Description:
#     Uses the directory if it exists; otherwise downloads the repo's weights, configs and
#     tokenizer files (safetensors/json/model/txt/jinja only) into the HF cache.
#
# Usage:
#     src = resolve_source("allenai/OLMoE-1B-7B-0924")
def resolve_source(source: str) -> Path:
    path = Path(source)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        source, allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja"]
    ))


# Function: convert
#
# Params:
#     source (str): local checkpoint directory or Hugging Face repo id.
#     out (str | Path): store directory to create (or overwrite).
#     dtype (str | None): "bfloat16" | "float16" | "float32"; None = the checkpoint's dtype
#         (bfloat16 if unknown).
#     log (callable): progress printer; pass `lambda *_: None` to silence.
#
# Returns:
#     StoreLayout: the layout written to out/index.json.
#
# Description:
#     Streams every checkpoint shard once:
#       * expert tensors are written into experts.bin at
#             offset(layer, expert) + part_offset
#         where each record is [gate (I*H) | up (I*H) | down (H*I)] elements, i.e.
#             part_offset(gate) = 0, part_offset(up) = I*H*s, part_offset(down) = 2*I*H*s
#         (s = bytes per element), and record_bytes = round_up(3*I*H*s, 4096).
#       * every other tensor goes to resident.safetensors (renamed per the adapter).
#     Then checks that every expert got all three parts, copies config/tokenizer files, and
#     writes source.json (where the store was converted from).
#
# Usage:
#     python main.py convert D:/Qwen1.5-MoE-A2.7B --out D:/store/qwen15moe --dtype bfloat16
#     convert("ibm-granite/granite-3.1-1b-a400m-instruct", "store/granite")
def convert(source: str, out: str | Path, dtype: str | None = None, log=print) -> StoreLayout:
    src = resolve_source(source)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config = AutoConfig.from_pretrained(src)
    adapter = get_adapter(config)

    if dtype is None:
        cfg_dtype = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
        dtype = str(cfg_dtype).replace("torch.", "") if cfg_dtype else "bfloat16"
        if dtype not in DTYPES:
            dtype = "bfloat16"
    tdtype = DTYPES[dtype]
    es = torch.empty((), dtype=tdtype).element_size()  # s = bytes per element

    H = config.hidden_size
    I = adapter.expert_intermediate(config)
    E = adapter.num_experts(config)
    layout = StoreLayout(
        model_type=config.model_type, dtype=dtype, hidden=H, intermediate=I, num_experts=E,
        moe_layers=adapter.moe_layers(config),
        record_bytes=StoreLayout.padded(3 * I * H * es),  # round_up(3*I*H*s, 4096)
    )
    # byte offset / size of each part inside a record: [gate | up | down], each I*H elements
    part_offset = {"gate": 0, "up": I * H * es, "gate_up": 0, "down": 2 * I * H * es}
    part_bytes = {"gate": I * H * es, "up": I * H * es, "gate_up": 2 * I * H * es, "down": I * H * es}

    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no .safetensors files in {src}")

    written: dict[tuple[int, int], set[str]] = {}
    resident: dict[str, torch.Tensor] = {}
    bin_path = out / "experts.bin"
    with open(bin_path, "wb") as f:
        f.truncate(layout.total_bytes)
    with open(bin_path, "r+b") as f:
        for shard in shards:
            log(f"  reading {shard.name}")
            with safe_open(shard, framework="pt") as st:
                for key in st.keys():
                    et = adapter.parse_expert_key(key)
                    if et is None:
                        t = st.get_tensor(key)
                        if t.is_floating_point():
                            t = t.to(tdtype)
                        resident[adapter.rename_resident(key)] = t.contiguous()
                        continue
                    t = st.get_tensor(key).to(tdtype)
                    experts = [(et.expert, t)] if et.expert is not None else list(enumerate(t))
                    for e, w in experts:
                        data = w.contiguous().view(torch.uint8).numpy()
                        assert data.nbytes == part_bytes[et.part], (key, w.shape)
                        f.seek(layout.offset(et.layer, e) + part_offset[et.part])
                        f.write(memoryview(data).cast("B"))
                        parts = written.setdefault((et.layer, e), set())
                        parts.update(("gate", "up") if et.part == "gate_up" else (et.part,))

    expected = {(l, e) for l in layout.moe_layers for e in range(E)}
    incomplete = [k for k in expected if written.get(k) != {"gate", "up", "down"}]
    if incomplete:
        raise ValueError(f"{len(incomplete)} experts incomplete in checkpoint, e.g. {incomplete[:3]}")

    save_file(resident, str(out / "resident.safetensors"))
    layout.save(out / "index.json")
    # remember where the store came from (chat.py uses it to link checkpoints to stores)
    (out / "source.json").write_text(json.dumps({"source": source, "path": str(src.resolve())}, indent=2))
    for name in _COPY_FILES:
        if (src / name).exists():
            shutil.copy(src / name, out / name)

    res_bytes = sum(t.numel() * t.element_size() for t in resident.values())
    log(f"  {len(expected)} experts x {layout.record_bytes / 2**20:.1f} MiB = "
        f"{layout.total_bytes / 2**30:.2f} GiB in experts.bin; resident weights {res_bytes / 2**30:.2f} GiB")
    return layout
