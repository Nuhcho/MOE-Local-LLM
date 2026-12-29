"""Benchmark suite: one prompt set, every way of running the model, one report.

  python main.py suite --store D:/store/qwen15moe --store-nf4 D:/store/qwen15moe-nf4
  python main.py suite --variant "bf16:store=D:/store/qwen15moe" \
                       --variant "nf4-kv0:store=D:/store/qwen15moe-nf4,kv=0" \
                       --variant "hf:hf=D:/Qwen1.5-MoE-A2.7B"

Each variant is a way of running the model:
  store=DIR   offloaded with moeprefetch (bf16 or nf4 store); options predictor=, kv=, gpu=, host=
  hf=DIR      out of the box: plain transformers, device_map="auto" (GPU first, the rest in RAM,
              moved to the GPU layer by layer by accelerate); option gpu=

Every variant generates greedily from the same token ids. The first variant is the reference.
Quality, measured on the reference's continuations (teacher forcing, see bench/quant_quality.py):
    KL(ref || v), top-1 agreement, perplexity of v on the reference text
plus, on each variant's own output:
    match    = tokens identical to the reference's output before the first difference / tokens
    accuracy = prompts whose answer contains an expected string / prompts with an "expect" list
Speed and memory: decode tok/s, prefill tok/s, time to first token, load time, peak VRAM,
expert-cache hit rate, GB read from disk, KV layers streamed.

Writes to bench/results/suite-<time>/ (rewritten after every variant, so partial runs survive):
  summary.csv   one row per variant
  prompts.csv   one row per (variant, prompt), including the generated text
  outputs.md    every variant's text side by side, per prompt, for reading
  report.txt    the summary table and accuracy per category
and into the dashboard's PostgreSQL database (--db URL / --no-db), which Grafana reads
(bench/db.py, grafana/).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
import traceback
from pathlib import Path

from moeprefetch.predictors import DEFAULT_PREDICTOR
from moeprefetch.qlinear import DEFAULT_RESIDENT_QUANT, check_spec, resident_quant

HERE = Path(__file__).parent

# Options of a variant and their types
VARIANT_KEYS = {"store": str, "hf": str, "predictor": str, "kv": float, "gpu": float, "host": float,
                "exact": int, "rq": str}

SUMMARY_COLS = ["variant", "kind", "format", "predictor", "kv_gpu_gb", "gpu_budget", "error",
                "load_s", "peak_vram_gb", "ram_gb", "prompts", "prompt_tokens", "new_tokens",
                "decode_tok_s", "prefill_tok_s", "ttft_s", "gen_s", "accuracy", "scored",
                "kl", "top1", "ppl", "match", "hit_rate", "pred_recall", "gb_read", "stall_s",
                "kv_spilled_layers", "kv_gb_h2d", "source"]
PROMPT_COLS = ["variant", "prompt_id", "category", "prompt_tokens", "new_tokens", "ttft_s",
               "decode_s", "decode_tok_s", "correct", "kl", "top1", "nll", "match", "hit_rate",
               "misses", "host_hits", "gb_read", "stall_s", "kv_spilled_layers", "kv_gb_h2d", "text"]
REPORT_COLS = ["variant", "format", "decode_tok_s", "prefill_tok_s", "ttft_s", "peak_vram_gb",
               "accuracy", "kl", "top1", "ppl", "match", "hit_rate", "pred_recall", "gb_read"]


# Read a variant such as "nf4:store=D:/store/x,kv=0". Only the first ":" ends the name, so Windows
# paths work.
def parse_variant(spec: str) -> dict:
    name, colon, rest = spec.partition(":")
    if not colon or not name.strip():
        raise ValueError(f"variant {spec!r}: expected 'name:key=value,...'")
    variant = {"name": name.strip()}
    for part in filter(None, (option.strip() for option in rest.split(","))):
        key, equals, value = part.partition("=")
        key = key.strip()
        if not equals or key not in VARIANT_KEYS:
            raise ValueError(f"variant {spec!r}: bad option {part!r} (keys: {', '.join(VARIANT_KEYS)})")
        variant[key] = VARIANT_KEYS[key](value.strip())
    if ("store" in variant) == ("hf" in variant):
        raise ValueError(f"variant {spec!r}: needs exactly one of store= or hf=")
    if "hf" in variant and {"predictor", "kv", "host", "exact", "rq"} & variant.keys():
        raise ValueError(f"variant {spec!r}: hf variants only take gpu=")
    variant["kind"] = "hf" if "hf" in variant else "offload"
    return variant


# The checkpoint a store was made from, if it's still there
def source_checkpoint(stores) -> str | None:
    for store in filter(None, stores):
        file = Path(store) / "source.json"
        if file.exists():
            source = json.loads(file.read_text()).get("source")
            if source and Path(source).exists():
                return source
    return None


# The variants to run when none are given. Plain transformers goes last, it's the slowest.
def default_variants(store, store_nf4, hf) -> list[str]:
    out = []
    if store:
        out += [f"bf16:store={store}", f"bf16-noprefetch:store={store},predictor=none"]
    if store_nf4:
        out += [f"nf4:store={store_nf4}", f"nf4-kvstream:store={store_nf4},kv=0"]
    if hf:
        out.append(f"hf-out-of-box:hf={hf}")
    return out


# Load the prompts
def load_items(path: Path, limit=None, categories=None) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    items = [json.loads(line) for line in lines if line.strip()]
    for index, item in enumerate(items):
        item.setdefault("id", f"p{index}")
        item.setdefault("category", "misc")
    if categories:
        items = [item for item in items if item["category"] in categories]
    return items[:limit] if limit else items


# The first answer. Base models go on with more questions of their own.
def answer_region(text: str) -> str:
    ends = [position for position in (text.find("\n\n"), text.find("\nQ:")) if position >= 0]
    return text[: min(ends)] if ends else text


# 1 if the answer contains an expected string, 0 if not, None without expectations
def score(text: str, expect) -> int | None:
    if not expect:
        return None
    region = answer_region(text).lower()
    return int(any(answer.lower() in region for answer in expect))


# Same as Engine.encode, so every variant gets the same ids
def encode(tokenizer, prompt: str, chat: bool):
    import torch

    if chat and tokenizer.chat_template:
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                            add_generation_prompt=True, return_dict=False)
    else:
        ids = tokenizer(prompt).input_ids
    return torch.tensor([ids])


# Wait for the GPU, so times are real
def _sync(device) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


# Runs a variant with moeprefetch
class OffloadRunner:
    def __init__(self, variant: dict, args):
        from moeprefetch.generate import Engine

        quant = resident_quant(variant.get("rq", getattr(args, "resident_quant", DEFAULT_RESIDENT_QUANT)))
        self.engine = Engine(variant["store"], device=args.device,
                             predictor=variant.get("predictor", DEFAULT_PREDICTOR),
                             gpu_expert_gb=variant.get("gpu", args.gpu_gb),
                             host_expert_gb=variant.get("host", args.host_gb), workers=args.workers,
                             bypass_page_cache=not args.page_cache, kv_gpu_gb=variant.get("kv"),
                             resident_quant=quant)
        self.device = self.engine.device
        cache = self.engine.cache
        layout = cache.layout
        if variant.get("exact"):
            self.engine.runtime.nf4_fused = False

        # What the report says about it
        format_name = layout.quant or layout.dtype
        if quant:
            format_name += f"+res-{quant}"
        if layout.quant and not self.engine.runtime.nf4_fused:
            format_name += "-exact"
        self.info = {"format": format_name,
                     "predictor": variant.get("predictor", DEFAULT_PREDICTOR), "kv_gpu_gb": variant.get("kv"),
                     "gpu_budget": f"{cache.device_slots} of "
                                   f"{len(layout.moe_layers) * layout.num_experts} experts "
                                   f"({cache.device_slots * layout.payload_bytes / 2**30:.2f} GB)"}

    # Generate, and return the tokens and what was counted
    def generate(self, ids, max_tokens: int):
        metrics = self.engine.metrics
        metrics.reset()
        out = self.engine.generate_ids(ids.to(self.device), max_tokens, stop_at_eos=False)
        return out, {"prefill_s": metrics.prefill_s, "decode_s": metrics.decode_s, "lookups": metrics.lookups,
                     "device_hits": metrics.device_hits, "misses": metrics.misses, "host_hits": metrics.host_hits,
                     "bytes_read": metrics.bytes_read, "stall_s": metrics.stall_s, "kv_steps": metrics.kv_steps,
                     "kv_spilled_layer_steps": metrics.kv_spilled_layer_steps, "kv_bytes_h2d": metrics.kv_bytes_h2d,
                     "pred_hits": metrics.pred_hits, "pred_demand": metrics.pred_demand}

    # Log probabilities of every token from `start` on, with this variant's KV cache
    def logprobs(self, full, start: int):
        import torch

        engine = self.engine
        with torch.inference_mode():
            engine.runtime.begin_request()
            logits = engine.model(input_ids=full.to(self.device), past_key_values=engine.new_kv(), use_cache=True,
                                  logits_to_keep=full.shape[1] - start).logits[0, :-1]
            engine.cache.streams.synchronize()
            result = torch.log_softmax(logits.float(), dim=-1).cpu()
        engine.close_kv()
        return result

    def close(self) -> None:
        self.engine.close()
        self.engine = None


# Runs a variant with plain transformers
class HfRunner:
    # On a GPU, layers that don't fit stay in RAM and are copied over for every pass
    def __init__(self, variant: dict, args):
        import torch
        from transformers import AutoModelForCausalLM

        from moeprefetch.device import pick_device

        self.device = pick_device(args.device)
        load_options = {}
        if self.device.type == "cuda":
            import psutil

            gpu_index = self.device.index or 0
            free_bytes, _ = torch.cuda.mem_get_info(gpu_index)
            gpu_gb = variant.get("gpu", max(1.0, free_bytes / 2**30 * 0.8 - 1.5))
            ram_gb = psutil.virtual_memory().available / 2**30 * 0.9
            self.gpu_limit = f"{gpu_gb:.2f}GiB"
            load_options = {"device_map": "auto",
                            "max_memory": {gpu_index: self.gpu_limit, "cpu": f"{ram_gb:.0f}GiB"}}
            self.device = torch.device("cuda", gpu_index)
        self.model = AutoModelForCausalLM.from_pretrained(variant["hf"], dtype="auto", **load_options).eval()
        if not load_options:
            self.model.to(self.device)
        device_map = getattr(self.model, "hf_device_map", None) or {}
        on_cpu = sum(1 for place in device_map.values() if place in ("cpu", "disk"))
        self.info = {"format": f"{str(self.model.dtype).removeprefix('torch.')} (transformers)",
                     "predictor": "", "kv_gpu_gb": None,
                     "gpu_budget": (f"{self.gpu_limit} VRAM, {on_cpu} of {len(device_map)} modules in RAM"
                                    if load_options else "whole model on device")}

    # The same loop as Engine.generate_ids
    def generate(self, ids, max_tokens: int):
        import torch
        from transformers import DynamicCache

        with torch.inference_mode():
            kv = DynamicCache(config=self.model.config)
            _sync(self.device)
            start_time = time.perf_counter()
            logits = self.model(input_ids=ids.to(self.device), past_key_values=kv, use_cache=True,
                                logits_to_keep=1).logits[:, -1]
            _sync(self.device)
            prefill_s = time.perf_counter() - start_time
            out = []
            start_time = time.perf_counter()
            for _ in range(max_tokens):
                next_token = logits.argmax(-1)
                out.append(int(next_token))
                if len(out) == max_tokens:
                    break
                logits = self.model(input_ids=next_token.view(1, 1).to(self.device), past_key_values=kv,
                                    use_cache=True).logits[:, -1]
            _sync(self.device)
            return out, {"prefill_s": prefill_s, "decode_s": time.perf_counter() - start_time}

    def logprobs(self, full, start: int):
        import torch

        with torch.inference_mode():
            logits = self.model(input_ids=full.to(self.device), use_cache=False,
                                logits_to_keep=full.shape[1] - start).logits[0, :-1]
            return torch.log_softmax(logits.float(), dim=-1).cpu()

    def close(self) -> None:
        self.model = None


# How much of the reference the output repeats before the first difference
def match_fraction(out, ref) -> float:
    same = 0
    while same < min(len(out), len(ref)) and out[same] == ref[same]:
        same += 1
    return same / len(ref) if ref else 1.0


# One row for a variant from its prompts
def summarize(name, variant, info, rows) -> dict:
    total = lambda key: sum(row["_raw"].get(key, 0) for row in rows)  # noqa: E731
    new_tokens = sum(row["new_tokens"] for row in rows)
    prompt_tokens = sum(row["prompt_tokens"] for row in rows)

    # Averages weighted by tokens
    positions = sum(row["new_tokens"] for row in rows if row["kl"] is not None)
    token_mean = lambda key: (  # noqa: E731
        sum(row[key] * row["new_tokens"] for row in rows if row[key] is not None) / positions
        if positions else None)
    scored = [row["correct"] for row in rows if row["correct"] is not None]
    nll = token_mean("nll")
    lookups = total("lookups")
    return {
        "variant": name, "kind": variant["kind"], "source": variant.get("store") or variant.get("hf"), "error": "",
        **{key: info.get(key) for key in ("format", "predictor", "kv_gpu_gb", "gpu_budget", "load_s",
                                          "peak_vram_gb", "ram_gb")},
        "prompts": len(rows), "prompt_tokens": prompt_tokens, "new_tokens": new_tokens,
        "decode_tok_s": _r(new_tokens / total("decode_s")) if total("decode_s") else None,
        "prefill_tok_s": _r(prompt_tokens / total("prefill_s")) if total("prefill_s") else None,
        "ttft_s": _r(total("prefill_s") / len(rows), 3) if rows else None,
        "gen_s": _r(total("prefill_s") + total("decode_s")),
        "accuracy": _r(sum(scored) / len(scored), 3) if scored else None, "scored": len(scored),
        "kl": _sig(token_mean("kl")), "top1": _r(token_mean("top1"), 4),
        "ppl": _r(math.exp(nll), 3) if nll is not None else None,
        "match": _r(sum(row["match"] for row in rows) / len(rows), 3) if rows else None,
        "hit_rate": _r(total("device_hits") / lookups, 4) if lookups else None,
        "pred_recall": _r(total("pred_hits") / total("pred_demand"), 4) if total("pred_demand") else None,
        "gb_read": _r(total("bytes_read") / 1e9, 3) if variant["kind"] == "offload" else None,
        "stall_s": _r(total("stall_s"), 2) if variant["kind"] == "offload" else None,
        "kv_spilled_layers": _r(total("kv_spilled_layer_steps") / total("kv_steps"), 2) if total("kv_steps") else 0.0,
        "kv_gb_h2d": _r(total("kv_bytes_h2d") / 1e9, 3),
    }


# Round, but leave None alone
def _r(value, digits: int = 2):
    return None if value is None else round(value, digits)


# Round to significant digits, for KL (from about 1e-9 to 1)
def _sig(value, digits: int = 4):
    return None if value is None else float(f"{value:.{digits}g}")


# Run every prompt with one variant and compare it with the reference. The reference itself
# (reference=None) fills reference_out.
def run_variant(variant, items, reference, args, reference_out, log):
    import psutil
    import torch

    from bench.quant_quality import compare_logprobs
    from bench.run_bench import _free_memory

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start_time = time.perf_counter()
    runner = (HfRunner if variant["kind"] == "hf" else OffloadRunner)(variant, args)
    info = dict(runner.info, load_s=_r(time.perf_counter() - start_time, 1),
                ram_gb=_r(psutil.Process().memory_info().rss / 2**30, 2))
    log(f"  loaded in {info['load_s']} s: {info['format']}, {info['gpu_budget']}")

    try:
        if args.warmup_tokens and items:
            runner.generate(items[0]["ids"], args.warmup_tokens)
        rows = []

        for item in items:
            out, stats = runner.generate(item["ids"], item["n"])
            text = args.tokenizer.decode(out, skip_special_tokens=True)
            start = item["ids"].shape[1] - 1

            # This is the reference
            if reference is None:
                full = torch.cat([item["ids"], torch.tensor([out])], dim=1)
                logprobs = runner.logprobs(full, start)
                reference_out[item["id"]] = {"out": out, "full": full, "start": start, "lp": logprobs}
                nll = -logprobs.gather(1, full[0, start + 1:].view(-1, 1)).mean().item()
                quality = {"kl": 0.0, "top1": 1.0, "nll": nll}
                match = 1.0
            else:
                expected = reference[item["id"]]
                compared = compare_logprobs(expected["lp"], runner.logprobs(expected["full"], expected["start"]),
                                            expected["full"][0, expected["start"] + 1:])
                quality = {"kl": compared["kl"], "top1": compared["top1"], "nll": compared["nll_b"]}
                match = match_fraction(out, expected["out"])

            lookups = stats.get("lookups", 0)
            row = {"variant": variant["name"], "prompt_id": item["id"], "category": item["category"],
                   "prompt_tokens": item["ids"].shape[1], "new_tokens": len(out),
                   "ttft_s": _r(stats["prefill_s"], 3), "decode_s": _r(stats["decode_s"], 3),
                   "decode_tok_s": _r(len(out) / stats["decode_s"]) if stats["decode_s"] else None,
                   "correct": score(text, item.get("expect")), "kl": _sig(quality["kl"]),
                   "top1": _r(quality["top1"], 4),
                   "nll": _r(quality["nll"], 4), "match": _r(match, 3),
                   "hit_rate": _r(stats["device_hits"] / lookups, 4) if lookups else None,
                   "misses": stats.get("misses"), "host_hits": stats.get("host_hits"),
                   "gb_read": _r(stats["bytes_read"] / 1e9, 3) if "bytes_read" in stats else None,
                   "stall_s": _r(stats.get("stall_s"), 3) if "stall_s" in stats else None,
                   "kv_spilled_layers": (_r(stats["kv_spilled_layer_steps"] / stats["kv_steps"], 2)
                                         if stats.get("kv_steps") else 0.0),
                   "kv_gb_h2d": _r(stats.get("kv_bytes_h2d", 0) / 1e9, 3), "text": text, "_raw": stats}
            rows.append(row)
            mark = {None: "", 1: " correct", 0: " WRONG"}[row["correct"]]
            log(f"  {item['id']:<22} {row['decode_tok_s'] or 0:>7.2f} tok/s  KL {row['kl']:.3g}  "
                f"match {row['match']:.0%}{mark}")
        if cuda:
            info["peak_vram_gb"] = _r(torch.cuda.max_memory_allocated() / 2**30, 2)
        return info, rows
    finally:
        runner.close()
        del runner
        _free_memory()


# Write all result files and the database. Called after every variant.
def write_results(out: Path, summary, prompt_rows, items, meta, db=None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, columns, rows in (("summary.csv", SUMMARY_COLS, summary), ("prompts.csv", PROMPT_COLS, prompt_rows)):
        with open(out / name, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    (out / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "report.txt").write_text(report(summary, prompt_rows, meta), encoding="utf-8")

    # Every variant's text, per prompt
    by_prompt = {}
    for row in prompt_rows:
        by_prompt.setdefault(row["prompt_id"], []).append(row)
    md = [f"# Suite outputs ({meta['started']})", "", f"Reference: `{meta['reference']}`", ""]
    for item in items:
        prompt = item["prompt"]
        shown = prompt
        if len(prompt) > 600:
            shown = f"{prompt[:300]} [... {len(prompt) - 500} characters ...] {prompt[-200:]}"
        md += [f"## {item['id']} ({item['category']})", "", "Prompt:", "", "```text", shown, "```", ""]
        if item.get("expect"):
            md += [f"Expected answer contains: {', '.join(item['expect'])}", ""]
        for row in by_prompt.get(item["id"], []):
            verdict = {None: "", 1: ", correct", 0: ", wrong"}[row["correct"]]
            md += [f"**{row['variant']}** ({row['decode_tok_s']} tok/s, KL {row['kl']}, "
                   f"match {row['match']:.0%}{verdict})", "", "```text", row["text"], "```", ""]
    (out / "outputs.md").write_text("\n".join(md), encoding="utf-8")

    # Database
    if db:
        from bench.db import record_run

        try:
            record_run(db, out.name, meta, summary, prompt_rows)
        except Exception as error:  # Postgres isn't running, or psycopg isn't installed
            print(f"  (dashboard database not written: {type(error).__name__}: {str(error).strip()[:160]}; "
                  f"start it with docker compose -f grafana/docker-compose.yml up -d, then "
                  f"python main.py dashboard import {out})", flush=True)


# The results as text
def report(summary, prompt_rows, meta) -> str:
    lines = [f"Suite started {meta['started']}  |  prompts: {meta['prompts']}  |  device: {meta['device']}",
             f"Reference for KL / top-1 / match: {meta['reference']}", ""]
    finished = [variant for variant in summary if not variant.get("error")]
    lines += _table(finished, REPORT_COLS)
    for variant in summary:
        if variant.get("error"):
            lines.append(f"\nFAILED {variant['variant']}: {variant['error']}")
    categories = sorted({row["category"] for row in prompt_rows if row["correct"] is not None})
    if categories:
        accuracy = []
        for variant in finished:
            table_row = {"variant": variant["variant"]}
            for category in categories:
                scores = [row["correct"] for row in prompt_rows
                          if row["variant"] == variant["variant"] and row["category"] == category
                          and row["correct"] is not None]
                table_row[category] = f"{sum(scores)}/{len(scores)}" if scores else ""
            accuracy.append(table_row)
        lines += ["", "Accuracy by category (correct / scored):"] + _table(accuracy, ["variant", *categories])
    lines += ["", "Columns: decode_tok_s = generated tokens / decode time; ttft_s = mean prompt "
              "processing time; kl / top1 / ppl = on the reference's text; match = share of the "
              "reference's tokens reproduced before the first difference."]
    return "\n".join(lines) + "\n"


# Text table with aligned columns
def _table(rows, columns) -> list[str]:
    cells = [["-" if record.get(column) is None else str(record.get(column)) for column in columns]
             for record in rows]
    width = [max([len(column)] + [len(row[index]) for row in cells]) for index, column in enumerate(columns)]
    format_row = lambda values: "  ".join(  # noqa: E731
        value.ljust(column_width) if index == 0 else value.rjust(column_width)
        for index, (value, column_width) in enumerate(zip(values, width)))
    return [format_row(columns), "  ".join("-" * column_width for column_width in width)] + \
           [format_row(row) for row in cells]


# Run all variants, the reference first. If another variant fails, note the error and go on.
def run(args, log=print):
    import torch
    from transformers import AutoTokenizer

    from moeprefetch.chat import guess_mode
    from moeprefetch.device import describe, pick_device

    # Which variants
    if args.variant:
        specs = args.variant
    else:
        hf = None if args.no_hf else (args.hf or source_checkpoint([args.store, args.store_nf4]))
        specs = default_variants(args.store, args.store_nf4, hf)
    if not specs:
        raise SystemExit("nothing to run: give --store / --store-nf4 / --hf or --variant")
    variants = [parse_variant(spec) for spec in specs]
    if args.only:
        keep = set(args.only)
        variants = [variant for index, variant in enumerate(variants) if index == 0 or variant["name"] in keep]
    names = [variant["name"] for variant in variants]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate variant names: {names}")

    # Prompts, the same token ids for every variant
    first = variants[0].get("store") or variants[0]["hf"]
    tokenizer = AutoTokenizer.from_pretrained(first)
    args.tokenizer = tokenizer
    chat = {"on": True, "off": False}.get(args.chat)
    if chat is None:
        sources = [first, *(variant.get("store") or variant.get("hf") for variant in variants)]
        chat = guess_mode(sources, tokenizer) == "chat"
    items = load_items(Path(args.prompts), args.limit, args.categories)
    for item in items:
        item["ids"] = encode(tokenizer, item["prompt"], chat)
        item["n"] = args.max_new_tokens or item.get("max_tokens", 64)

    # What the results say about this run
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    out = Path(args.out or HERE / "results" / f"suite-{time.strftime('%Y%m%d-%H%M%S')}")
    from bench.db import DEFAULT_DB

    db = None if args.no_db else (args.db or DEFAULT_DB)
    meta = {"started": started, "reference": names[0], "variants": specs, "prompts": len(items),
            "prompts_file": str(args.prompts), "chat_template": chat,
            "device": describe(pick_device(args.device)), "warmup_tokens": args.warmup_tokens,
            "page_cache": args.page_cache, "torch": torch.__version__}
    num_tokens = sum(item["n"] for item in items)
    log(f"{len(variants)} variants x {len(items)} prompts ({num_tokens} tokens each), "
        f"chat template {'on' if chat else 'off'} -> {out}")

    # Run them
    summary, prompt_rows, reference = [], [], {}
    for index, variant in enumerate(variants):
        log(f"\n[{index + 1}/{len(variants)}] {variant['name']}" + (" (reference)" if index == 0 else ""))
        start_time = time.perf_counter()
        try:
            info, rows = run_variant(variant, items, reference if index else None, args,
                                     reference if index == 0 else None, log)
            summary.append(summarize(variant["name"], variant, info, rows))
            prompt_rows += rows
        except Exception as error:
            if index == 0:
                raise
            log(traceback.format_exc())
            summary.append({"variant": variant["name"], "kind": variant["kind"],
                            "source": variant.get("store") or variant.get("hf"),
                            "error": f"{type(error).__name__}: {error}"[:300]})
        log(f"  done in {time.perf_counter() - start_time:.0f} s")
        write_results(out, summary, prompt_rows, items, meta, db=db)

    log("\n" + report(summary, prompt_rows, meta))
    log(f"wrote {out}" + (f" and {db}" if db else ""))
    return out, summary, prompt_rows


def main(argv=None):
    parser = argparse.ArgumentParser(prog="suite", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", help="full-precision store (bf16): adds variants bf16, bf16-noprefetch")
    parser.add_argument("--store-nf4", help="NF4 store: adds variants nf4, nf4-kvstream")
    parser.add_argument("--hf", help="original checkpoint for the out-of-the-box transformers run "
                                "(default: the stores' source.json, if it exists)")
    parser.add_argument("--no-hf", action="store_true", help="skip the out-of-the-box transformers run")
    parser.add_argument("--variant", action="append",
                        help="'name:store=DIR[,predictor=P][,kv=GB][,gpu=GB][,host=GB]' or 'name:hf=DIR[,gpu=GB]'; "
                        "repeatable, replaces the defaults; the first is the reference")
    parser.add_argument("--only", nargs="+", help="run only these variant names (plus the reference)")
    parser.add_argument("--prompts", default=str(HERE / "suite_prompts.jsonl"))
    parser.add_argument("--categories", nargs="+", help="only prompts in these categories")
    parser.add_argument("--limit", type=int, help="only the first N prompts")
    parser.add_argument("--max-new-tokens", type=int, help="override every prompt's max_tokens")
    parser.add_argument("--chat", choices=["auto", "on", "off"], default="auto", help="use the chat template")
    parser.add_argument("--warmup-tokens", type=int, default=8, help="untimed warm-up generation (0 = none)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--gpu-gb", type=float, help="default expert VRAM budget for offloaded variants")
    parser.add_argument("--host-gb", type=float, help="default expert RAM tier for offloaded variants")
    parser.add_argument("--page-cache", action="store_true", help="allow the OS page cache (disk reads look free)")
    parser.add_argument("--resident-quant", type=check_spec, default=DEFAULT_RESIDENT_QUANT,
                        help="non-expert weights of offloaded variants without their own rq= "
                             "(default int8; none = bf16)")
    parser.add_argument("--out", help="results directory (default bench/results/suite-<time>)")
    parser.add_argument("--db", help="dashboard database URL (default: $MOE_DB_URL or the compose Postgres)")
    parser.add_argument("--no-db", action="store_true", help="don't write the dashboard database")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
