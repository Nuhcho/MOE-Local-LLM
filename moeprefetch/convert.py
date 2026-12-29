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


# Function: resolve_source
# Params:
#     source (str): a local checkpoint directory or a Hugging Face repo id.
# Returns:
#     Path: a local directory containing the checkpoint.
# Description:
#     Uses the directory if it exists; otherwise downloads the repo's weights, configs and
#     tokenizer files (safetensors/json/model/txt/jinja only) into the HF cache.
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
# Params:
#     source (str): local checkpoint directory or Hugging Face repo id.
#     out (str | Path): store directory to create (or overwrite).
#     dtype (str | None): "bfloat16" | "float16" | "float32"; None = the checkpoint's dtype
#         (bfloat16 if unknown).
#     log (callable): progress printer; pass `lambda *_: None` to silence.
#     quant (str | None): None = store experts in `dtype`; "nf4" = 4-bit NormalFloat records
#         (see moeprefetch/quant.py). Resident weights always stay in `dtype`, which is also
#         the compute dtype experts are dequantized to.
#     group_size (int): weights per NF4 scale (G); every part's size I*H must divide by it.
#     tables_from (str | Path | None): a store converted from the same checkpoint whose disk
#         tables (tables/*.bin, e.g. Qwen4's 38 GB n-gram table) are hard-linked instead of
#         written again (copied if the link fails).
# Returns:
#     StoreLayout: the layout written to out/index.json.
# Description:
#     Streams every checkpoint shard once:
#       * expert tensors are written into experts.bin at
#             offset(layer, expert) + part_offset
#         where each record is [gate (I*H) | up (I*H) | down (H*I)] elements, i.e.
#             part_offset(gate) = 0, part_offset(up) = I*H*s, part_offset(down) = 2*I*H*s
#         (s = bytes per element), and record_bytes = round_up(3*I*H*s, 4096).
#       * every other tensor goes to resident.safetensors (renamed per the adapter), except
#         keys the adapter skips (vision tower, MTP head) and shards of disk tables, which are
#         concatenated in shard order into tables/<module path>.bin (raw rows, `dtype`) and
#         described in tables.json; the model memory-maps them (tables.DiskEmbedding).
#       * with quant="nf4" each part is quantized on its own (in float32 from the checkpoint
#         values) and written as codes at  offset + elem_offset / 2  and scales at
#             offset + numel / 2 + 4 * elem_offset / G
#         with record_bytes = round_up(numel / 2 + 4 * numel / G, 4096).
#     Then checks that every expert got all three parts, copies config/tokenizer files, and
#     writes source.json (where the store was converted from).
# Usage:
#     python main.py convert D:/Qwen1.5-MoE-A2.7B --out D:/store/qwen15moe --dtype bfloat16
#     convert("ibm-granite/granite-3.1-1b-a400m-instruct", "store/granite")
#     convert("D:/Qwen1.5-MoE-A2.7B", "D:/store/qwen15moe-nf4", quant="nf4")
def convert(source: str, out: str | Path, dtype: str | None = None, log=print,
            quant: str | None = None, group_size: int = 64,
            tables_from: str | Path | None = None) -> StoreLayout:
    if quant is not None and quant not in QUANT_FORMATS:
        raise ValueError(f"unknown quant format {quant!r}; choose from {QUANT_FORMATS}")
    src = resolve_source(source)
    out = Path(out)
    if tables_from is not None and Path(tables_from).resolve() == out.resolve():
        raise ValueError("tables_from is the output store itself: linking would delete its tables")
    out.mkdir(parents=True, exist_ok=True)
    config = AutoConfig.from_pretrained(src)
    adapter = get_adapter(config)
    config = text_config(config)  # multimodal checkpoint: keep the text model

    if dtype is None:
        cfg_dtype = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
        dtype = str(cfg_dtype).replace("torch.", "") if cfg_dtype else "bfloat16"
        if dtype not in DTYPES:
            dtype = "bfloat16"
    tdtype = DTYPES[dtype]
    es = torch.empty((), dtype=tdtype).element_size()  # s = bytes per element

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
    # element offset / count of each part inside a record: [gate | up | down], each I*H elements
    part_shapes = {"gate": (I, H), "up": (I, H), "gate_up": (2 * I, H), "down": (H, I)}
    part_elems = {"gate": (0, I * H), "up": (I * H, I * H), "gate_up": (0, 2 * I * H), "down": (2 * I * H, I * H)}

    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no .safetensors files in {src}")
    raw_keys = []
    for shard in shards:  # names only: a problem shows up now, not after hours of converting
        with safe_open(shard, framework="pt") as st:
            raw_keys += st.keys()
    plan = adapter.plan(raw_keys)

    written: dict[tuple[int, int], set[str]] = {}
    resident: dict[str, torch.Tensor] = {}
    tables: dict[str, dict] = {}  # module path -> {rows_per_shard, dim, shards seen}
    table_dir = out / "tables"
    bin_path = out / "experts.bin"
    # An older store ends here. Without index.json nothing takes the half-written files for a store.
    for name in ("index.json", CHECKSUMS):
        (out / name).unlink(missing_ok=True)
    with open(bin_path, "wb") as f:
        f.truncate(layout.total_bytes)
    with open(bin_path, "r+b") as f:
        for shard in shards:
            log(f"  reading {shard.name}")
            with safe_open(shard, framework="pt") as st:
                for raw_key in st.keys():
                    et = plan[raw_key]
                    if et is None:  # the model doesn't use it (vision tower, MTP head, ...)
                        continue
                    if isinstance(et, TableShard):
                        if tables_from is None:
                            t = st.get_tensor(raw_key).to(tdtype)
                            _check_finite(raw_key, t)
                            _write_table_shard(table_dir, tables, (et.name, et.index), t)
                        continue
                    if not isinstance(et, ExpertTensor):  # a resident weight: `et` is its name
                        t = st.get_tensor(raw_key)
                        if t.is_floating_point():
                            t = t.to(adapter.weight_dtype(et, tdtype))
                            _check_finite(raw_key, t)
                        # clone: get_tensor can return a view of the shard's memory map, and
                        # keeping it would keep the whole shard mapped (on Windows a copy-on-
                        # write map counts against committed memory: Qwen4 hit 70 of 73 GB)
                        resident[et] = t.contiguous().clone()
                        continue
                    t = st.get_tensor(raw_key)
                    t = t.float() if quant else t.to(tdtype)  # quantize from the checkpoint values
                    _check_finite(raw_key, t)
                    experts = [(et.expert, t)] if et.expert is not None else list(enumerate(t))
                    elem_off, _ = part_elems[et.part]
                    for e, w in experts:
                        if tuple(w.shape) != part_shapes[et.part]:
                            raise ValueError(f"{raw_key} has shape {tuple(w.shape)}, expected {part_shapes[et.part]}")
                        base = layout.offset(et.layer, e)
                        if quant:
                            codes, absmax = nf4_quantize(w, group_size)
                            c_off, s_off = layout.quant_part_offsets(elem_off)
                            _write(f, base + c_off, codes)
                            _write(f, base + s_off, absmax)
                        else:
                            _write(f, base + elem_off * es, w)  # byte offset = elements * s
                        parts = written.setdefault((et.layer, e), set())
                        parts.update(("gate", "up") if et.part == "gate_up" else (et.part,))

    expected = {(l, e) for l in layout.moe_layers for e in range(E)}
    incomplete = [k for k in expected if written.get(k) != {"gate", "up", "down"}]
    if incomplete:
        raise ValueError(f"{len(incomplete)} experts incomplete in checkpoint, e.g. {incomplete[:3]}")

    if tables_from is not None:
        _link_tables(Path(tables_from), out)
    elif tables:
        meta = {}
        for name, tb in tables.items():
            n = len(tb["shards"])
            if sorted(tb["shards"]) != list(range(n)):
                raise ValueError(f"table {name}: shards missing, got {sorted(tb['shards'])[:5]}...")
            meta[name] = {"rows": n * tb["rows"], "dim": tb["dim"], "dtype": dtype, "file": f"{name}.bin"}
        (table_dir / "tables.json").write_text(json.dumps(meta, indent=2))

    save_file(resident, str(out / "resident.safetensors"))
    # remember where the store came from (chat.py uses it to link checkpoints to stores)
    (out / "source.json").write_text(json.dumps({"source": source, "path": str(src.resolve())}, indent=2))
    tok = src / adapter.tokenizer_dir if adapter.tokenizer_dir else src
    for name in _COPY_FILES:
        if name == "config.json" and adapter.text_config:
            config.save_pretrained(out)  # the text config (model_type e.g. qwen4_moe_text)
        elif (tok / name).exists():
            shutil.copy(tok / name, out / name)
        elif (src / name).exists():
            shutil.copy(src / name, out / name)

    log("  computing checksums")
    (out / CHECKSUMS).write_text(json.dumps(_checksums(out, layout, tables_from)))
    layout.save(out / "index.json")  # last: from here on it's a finished store

    res_bytes = sum(t.numel() * t.element_size() for t in resident.values())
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


# Function: _write
# Params:
#     f (file): experts.bin opened "r+b".
#     pos (int): byte offset.
#     t (Tensor): data to write (its raw bytes, in memory order).
# Returns:
#     None
# Description:
#     Writes a tensor's bytes at a file position.
# Usage:
#     _write(f, layout.offset(l, e) + part_offset, weight)
def _write(f, pos: int, t: torch.Tensor) -> None:
    f.seek(pos)
    f.write(memoryview(t.contiguous().view(torch.uint8).numpy()).cast("B"))


# Function: _write_table_shard
# Params:
#     table_dir (Path): out/tables.  tables (dict): per-table state, updated.
#     tk ((str, int)): (module path, shard index).  t (Tensor [rows, dim]): the shard.
# Returns:
#     None
# Description:
#     Shard i lands at byte offset i * rows * dim * s of tables/<module path>.bin, so the file
#     is the tables' rows concatenated in shard order (what transformers' Concatenate(dim=0)
#     builds). All shards of a table must have the same shape.
def _write_table_shard(table_dir: Path, tables: dict, tk, t: torch.Tensor) -> None:
    name, idx = tk
    path = table_dir / f"{name}.bin"
    if name not in tables:  # an old file may be hard-linked to another store: never write into it
        path.unlink(missing_ok=True)
    tb = tables.setdefault(name, {"rows": t.shape[0], "dim": t.shape[1], "shards": set()})
    if tuple(t.shape) != (tb["rows"], tb["dim"]):
        raise ValueError(f"table {name}: shard {idx} has shape {tuple(t.shape)}, expected {(tb['rows'], tb['dim'])}")
    table_dir.mkdir(exist_ok=True)
    with open(path, "r+b" if path.exists() else "wb") as f:
        _write(f, idx * t.numel() * t.element_size(), t)
    tb["shards"].add(idx)


# Function: _link_tables
# Params:
#     src_store (Path): a store with tables/ (converted from the same checkpoint and dtype).
#     out (Path): the store being written.
# Returns:
#     None
# Description:
#     Hard-links (or copies, if linking fails) tables.json and every table file.
def _link_tables(src_store: Path, out: Path) -> None:
    import os

    src_dir, dst_dir = src_store / "tables", out / "tables"
    meta = json.loads((src_dir / "tables.json").read_text())
    dst_dir.mkdir(exist_ok=True)
    for name in ["tables.json"] + [m["file"] for m in meta.values()]:
        dst = dst_dir / name
        if dst.exists():
            dst.unlink()
        try:
            os.link(src_dir / name, dst)
        except OSError:
            shutil.copy(src_dir / name, dst)
