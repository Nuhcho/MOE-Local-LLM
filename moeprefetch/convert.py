"""Convert a Hugging Face MoE checkpoint into a packed expert store."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig

from .adapters import ExpertTensor, TableShard, get_adapter, text_config
from .quant import QUANT_FORMATS, nf4_quantize
from .store import CHECKSUMS, DTYPES, StoreLayout, load_checksums, store_checksums

_COPY_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "tokenizer.model", "vocab.json", "merges.txt",
               "chat_template.jinja", "added_tokens.json")


# The checkpoint folder, downloaded from Hugging Face if it isn't a local one
def resolve_source(source: str) -> Path:
    path = Path(source)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        source, allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja"]
    ))


# Convert a checkpoint into a store: experts go into experts.bin, everything else into
# resident.safetensors, and tables that are too big for memory into tables/
def convert(source: str, out: str | Path, dtype: str | None = None, log=print,
            quant: str | None = None, group_size: int = 64,
            tables_from: str | Path | None = None) -> StoreLayout:
    # Check the options and find the model
    if quant is not None and quant not in QUANT_FORMATS:
        raise ValueError(f"unknown quant format {quant!r}; choose from {QUANT_FORMATS}")
    source_dir = resolve_source(source)
    out = Path(out)
    if tables_from is not None and Path(tables_from).resolve() == out.resolve():
        raise ValueError("tables_from is the output store itself: linking would delete its tables")
    out.mkdir(parents=True, exist_ok=True)
    config = AutoConfig.from_pretrained(source_dir)
    adapter = get_adapter(config)
    config = text_config(config)  # multimodal checkpoint: keep the text model

    # The dtype to store
    if dtype is None:
        config_dtype = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
        dtype = str(config_dtype).replace("torch.", "") if config_dtype else "bfloat16"
        if dtype not in DTYPES:
            dtype = "bfloat16"
    torch_dtype = DTYPES[dtype]
    elem_size = torch.empty((), dtype=torch_dtype).element_size()  # s = bytes per element

    # Layout of an expert record
    H = config.hidden_size
    I, E = adapter.intermediate, adapter.num_experts
    if quant and (I * H) % group_size:
        raise ValueError(f"expert parts have {I * H} weights, not a multiple of group size {group_size}")
    layout = StoreLayout(
        model_type=config.model_type, dtype=dtype, hidden=H, intermediate=I, num_experts=E,
        moe_layers=adapter.moe_layers, record_bytes=0,
        quant=quant, group_size=group_size,
    )
    layout.record_bytes = StoreLayout.padded(layout.payload_bytes)  # round_up(payload, 4096)
    part_shapes = {"gate": (I, H), "up": (I, H), "gate_up": (2 * I, H), "down": (H, I)}
    # Where each part starts in a record and its size, in weights
    part_elems = {"gate": (0, I * H), "up": (I * H, I * H), "gate_up": (0, 2 * I * H), "down": (2 * I * H, I * H)}

    shards = sorted(source_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no .safetensors files in {source_dir}")

    # Read only the names first, so problems show up now and not after hours of converting
    raw_keys = []
    for shard in shards:
        with safe_open(shard, framework="pt") as checkpoint:
            raw_keys += checkpoint.keys()
    plan = adapter.plan(raw_keys)

    written: dict[tuple[int, int], set[str]] = {}  # parts written so far, per expert
    resident: dict[str, torch.Tensor] = {}
    tables: dict[str, dict] = {}  # sizes and shards seen, per table
    table_dir = out / "tables"
    bin_path = out / "experts.bin"

    # An older store ends here. Without index.json nothing takes the half-written files for a store.
    for name in ("index.json", CHECKSUMS):
        (out / name).unlink(missing_ok=True)

    # Write in place, in whatever order the tensors come
    with open(bin_path, "wb") as file:
        file.truncate(layout.total_bytes)
    with open(bin_path, "r+b") as file:
        for shard in shards:
            log(f"  reading {shard.name}")
            with safe_open(shard, framework="pt") as checkpoint:
                for raw_key in checkpoint.keys():
                    target = plan[raw_key]

                    # The model doesn't use it
                    if target is None:
                        continue

                    # Part of a table on disk
                    if isinstance(target, TableShard):
                        if tables_from is None:
                            tensor = checkpoint.get_tensor(raw_key).to(torch_dtype)
                            _check_finite(raw_key, tensor)
                            _write_table_shard(table_dir, tables, (target.name, target.index), tensor)
                        continue

                    # A resident weight: `target` is its name
                    if not isinstance(target, ExpertTensor):
                        tensor = checkpoint.get_tensor(raw_key)
                        if tensor.is_floating_point():
                            tensor = tensor.to(adapter.weight_dtype(target, torch_dtype))
                            _check_finite(raw_key, tensor)
                        # clone: a view would keep the whole shard mapped, and on Windows that counts
                        # as used memory (Qwen4 nearly ran out)
                        resident[target] = tensor.contiguous().clone()
                        continue

                    # One expert, or all of them stacked
                    tensor = checkpoint.get_tensor(raw_key)
                    tensor = tensor.float() if quant else tensor.to(torch_dtype)  # quantize the original values
                    _check_finite(raw_key, tensor)
                    experts = [(target.expert, tensor)] if target.expert is not None else list(enumerate(tensor))
                    elem_offset, _ = part_elems[target.part]
                    for expert, weight in experts:
                        if tuple(weight.shape) != part_shapes[target.part]:
                            raise ValueError(f"{raw_key} has shape {tuple(weight.shape)}, "
                                             f"expected {part_shapes[target.part]}")
                        base = layout.offset(target.layer, expert)
                        if quant:
                            codes, absmax = nf4_quantize(weight, group_size)
                            codes_offset, scales_offset = layout.quant_part_offsets(elem_offset)
                            _write(file, base + codes_offset, codes)
                            _write(file, base + scales_offset, absmax)
                        else:
                            _write(file, base + elem_offset * elem_size, weight)
                        parts = written.setdefault((target.layer, expert), set())
                        parts.update(("gate", "up") if target.part == "gate_up" else (target.part,))

    # Every expert needs all its parts
    expected = {(layer, expert) for layer in layout.moe_layers for expert in range(E)}
    incomplete = [key for key in expected if written.get(key) != {"gate", "up", "down"}]
    if incomplete:
        raise ValueError(f"{len(incomplete)} experts incomplete in checkpoint, e.g. {incomplete[:3]}")

    # Tables
    if tables_from is not None:
        _link_tables(Path(tables_from), out)
    elif tables:
        meta = {}
        for name, table in tables.items():
            num_shards = len(table["shards"])
            if sorted(table["shards"]) != list(range(num_shards)):
                raise ValueError(f"table {name}: shards missing, got {sorted(table['shards'])[:5]}...")
            meta[name] = {"rows": num_shards * table["rows"], "dim": table["dim"], "dtype": dtype,
                          "file": f"{name}.bin"}
        (table_dir / "tables.json").write_text(json.dumps(meta, indent=2))

    # Everything else
    save_file(resident, str(out / "resident.safetensors"))
    # chat.py uses this to link checkpoints to stores
    (out / "source.json").write_text(json.dumps({"source": source, "path": str(source_dir.resolve())}, indent=2))
    tokenizer_dir = source_dir / adapter.tokenizer_dir if adapter.tokenizer_dir else source_dir
    for name in _COPY_FILES:
        if name == "config.json" and adapter.text_config:
            config.save_pretrained(out)  # only the text model's config
        elif (tokenizer_dir / name).exists():
            shutil.copy(tokenizer_dir / name, out / name)
        elif (source_dir / name).exists():
            shutil.copy(source_dir / name, out / name)

    log("  computing checksums")
    (out / CHECKSUMS).write_text(json.dumps(_checksums(out, layout, tables_from)))
    layout.save(out / "index.json")  # last: from here on it's a finished store

    # Summary
    res_bytes = sum(tensor.numel() * tensor.element_size() for tensor in resident.values())
    log(f"  {len(expected)} {quant or dtype} experts x {layout.record_bytes / 2**20:.2f} MiB = "
        f"{layout.total_bytes / 2**30:.2f} GiB in experts.bin; resident weights {res_bytes / 2**30:.2f} GiB")
    return layout


# NaN or infinity would come out as wrong text later
def _check_finite(name: str, t: torch.Tensor) -> None:
    if t.numel() and not torch.stack(torch.aminmax(t)).isfinite().all():
        raise ValueError(f"{name} contains NaN or infinity: the checkpoint is damaged")


# Checksums for the new store. Linked tables keep the ones from the store they came from.
def _checksums(out: Path, layout: StoreLayout, tables_from) -> dict[str, list[int]]:
    known = {}
    if tables_from is not None and (Path(tables_from) / CHECKSUMS).exists():
        known = {k: v for k, v in load_checksums(Path(tables_from)).items() if k.startswith("tables/")}
    return store_checksums(out, layout, known)


# Write a tensor's bytes at a position in the file
def _write(file, position: int, tensor: torch.Tensor) -> None:
    file.seek(position)
    file.write(memoryview(tensor.contiguous().view(torch.uint8).numpy()).cast("B"))


# Write one shard of a table, so that all shards end up one after another in one file
def _write_table_shard(table_dir: Path, tables: dict, shard_key, tensor: torch.Tensor) -> None:
    name, index = shard_key
    path = table_dir / f"{name}.bin"
    # An old file may be shared with another store: never write into it
    if name not in tables:
        path.unlink(missing_ok=True)
    table = tables.setdefault(name, {"rows": tensor.shape[0], "dim": tensor.shape[1], "shards": set()})
    if tuple(tensor.shape) != (table["rows"], table["dim"]):
        raise ValueError(f"table {name}: shard {index} has shape {tuple(tensor.shape)}, "
                         f"expected {(table['rows'], table['dim'])}")
    table_dir.mkdir(exist_ok=True)
    with open(path, "r+b" if path.exists() else "wb") as file:
        _write(file, index * tensor.numel() * tensor.element_size(), tensor)
    table["shards"].add(index)


# Reuse another store's tables: hard links, or copies if that fails
def _link_tables(src_store: Path, out: Path) -> None:
    import os

    src_dir, dst_dir = src_store / "tables", out / "tables"
    meta = json.loads((src_dir / "tables.json").read_text())
    dst_dir.mkdir(exist_ok=True)
    for name in ["tables.json"] + [table["file"] for table in meta.values()]:
        target = dst_dir / name
        if target.exists():
            target.unlink()
        try:
            os.link(src_dir / name, target)
        except OSError:
            shutil.copy(src_dir / name, target)
