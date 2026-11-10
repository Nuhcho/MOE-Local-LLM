"""Convert a Hugging Face MoE checkpoint into a packed expert store."""

from __future__ import annotations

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


def resolve_source(source: str) -> Path:
    path = Path(source)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        source, allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja"]
    ))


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
    es = torch.empty((), dtype=tdtype).element_size()

    H = config.hidden_size
    I = adapter.expert_intermediate(config)
    E = adapter.num_experts(config)
    layout = StoreLayout(
        model_type=config.model_type, dtype=dtype, hidden=H, intermediate=I, num_experts=E,
        moe_layers=adapter.moe_layers(config),
        record_bytes=StoreLayout.padded(3 * I * H * es),
    )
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
    for name in _COPY_FILES:
        if (src / name).exists():
            shutil.copy(src / name, out / name)

    res_bytes = sum(t.numel() * t.element_size() for t in resident.values())
    log(f"  {len(expected)} experts x {layout.record_bytes / 2**20:.1f} MiB = "
        f"{layout.total_bytes / 2**30:.2f} GiB in experts.bin; resident weights {res_bytes / 2**30:.2f} GiB")
    return layout
