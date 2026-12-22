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
from moeprefetch.qlinear import DEFAULT_RESIDENT_QUANT, resident_quant

HERE = Path(__file__).parent

# variant option -> parser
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


# Function: parse_variant
# Params:
#     spec (str): "name:key=value,key=value", e.g. "nf4-kv0:store=D:/store/q-nf4,kv=0".
# Returns:
#     dict: {"name": ..., "kind": "offload" | "hf", plus the parsed options}.
# Description:
#     Keys: store (offloaded store dir) or hf (checkpoint dir for plain transformers) -
#     exactly one of them - and predictor, kv (KV VRAM budget GB), gpu (expert / model
#     VRAM GB), host (expert RAM tier GB), exact (1 = NF4 decode via the bitwise-exact unpack
#     path instead of nf4_kernel.LayerDecoder). hf variants only take gpu. Only the first ':'
#     separates the name, so Windows paths like D:/x work.
# Usage:
#     parse_variant("bf16:store=D:/store/qwen15moe,predictor=none")
def parse_variant(spec: str) -> dict:
    name, sep, rest = spec.partition(":")
    if not sep or not name.strip():
        raise ValueError(f"variant {spec!r}: expected 'name:key=value,...'")
    v = {"name": name.strip()}
    for part in filter(None, (s.strip() for s in rest.split(","))):
        key, eq, val = part.partition("=")
        key = key.strip()
        if not eq or key not in VARIANT_KEYS:
            raise ValueError(f"variant {spec!r}: bad option {part!r} (keys: {', '.join(VARIANT_KEYS)})")
        v[key] = VARIANT_KEYS[key](val.strip())
    if ("store" in v) == ("hf" in v):
        raise ValueError(f"variant {spec!r}: needs exactly one of store= or hf=")
    if "hf" in v and {"predictor", "kv", "host", "exact", "rq"} & v.keys():
        raise ValueError(f"variant {spec!r}: hf variants only take gpu=")
    v["kind"] = "hf" if "hf" in v else "offload"
    return v


# Function: source_checkpoint
# Params:
#     stores (list[str | None]): store directories (None entries are skipped).
# Returns:
#     str | None: the first recorded source checkpoint (source.json "source") that exists.
# Description:
#     Finds the original HF checkpoint for the "out of the box" variant.
# Usage:
#     hf = source_checkpoint([args.store, args.store_nf4])
def source_checkpoint(stores) -> str | None:
    for s in filter(None, stores):
        f = Path(s) / "source.json"
        if f.exists():
            src = json.loads(f.read_text()).get("source")
            if src and Path(src).exists():
                return src
    return None


# Function: default_variants
# Params:
#     store (str | None): bf16 (or any full-precision) store.
#     store_nf4 (str | None): NF4 store.
#     hf (str | None): original checkpoint for the out-of-the-box run.
# Returns:
#     list[str]: variant specs; the first one is the reference.
# Description:
#     bf16 + combined (reference), bf16 without prefetching, nf4 + combined, nf4 with the
#     whole KV cache streamed from RAM, and plain transformers last (slowest).
# Usage:
#     specs = default_variants("D:/store/q", "D:/store/q-nf4", "D:/Qwen1.5-MoE-A2.7B")
def default_variants(store, store_nf4, hf) -> list[str]:
    out = []
    if store:
        out += [f"bf16:store={store}", f"bf16-noprefetch:store={store},predictor=none"]
    if store_nf4:
        out += [f"nf4:store={store_nf4}", f"nf4-kvstream:store={store_nf4},kv=0"]
    if hf:
        out.append(f"hf-out-of-box:hf={hf}")
    return out


# Function: load_items
# Params:
#     path (Path): JSONL, one {"id", "category", "prompt", "expect"?, "max_tokens"?} per line.
#     limit (int | None): keep the first N (None/0 = all).
#     categories (list[str] | None): keep only these categories.
# Returns:
#     list[dict]: the prompts (missing ids become "p<i>", missing categories "misc").
# Description:
#     Loads the suite prompts.
# Usage:
#     items = load_items(HERE / "suite_prompts.jsonl", None, ["math"])
def load_items(path: Path, limit=None, categories=None) -> list[dict]:
    items = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for i, it in enumerate(items):
        it.setdefault("id", f"p{i}")
        it.setdefault("category", "misc")
    if categories:
        items = [it for it in items if it["category"] in categories]
    return items[:limit] if limit else items


# Function: answer_region
# Params:
#     text (str): generated text.
# Returns:
#     str: the text up to the first blank line or new "Q:" line (the model's answer, before
#         it starts inventing more questions).
# Description:
#     Base models continue a Q/A pattern; only the first answer is scored.
# Usage:
#     answer_region(" Canberra.\n\nQ: ...")  -> " Canberra."
def answer_region(text: str) -> str:
    ends = [i for i in (text.find("\n\n"), text.find("\nQ:")) if i >= 0]
    return text[: min(ends)] if ends else text


# Function: score
# Params:
#     text (str): generated text.
#     expect (list[str] | None): accepted answers.
# Returns:
#     int | None: 1 if any expected string occurs (case-insensitive) in answer_region(text),
#         0 if none does, None if the prompt isn't scored.
# Description:
#     Simple exact-substring accuracy.
# Usage:
#     score(" 391.", ["391"])  -> 1
def score(text: str, expect) -> int | None:
    if not expect:
        return None
    region = answer_region(text).lower()
    return int(any(e.lower() in region for e in expect))


# Function: encode
# Params:
#     tokenizer: the model's tokenizer.
#     prompt (str): the prompt text.
#     chat (bool): wrap it as one user message with the chat template.
# Returns:
#     Tensor [1, n] (CPU): token ids.
# Description:
#     Same as Engine.encode, without a device; every variant gets identical ids.
# Usage:
#     ids = encode(tok, "Q: ...\nA:", chat=False)
def encode(tokenizer, prompt: str, chat: bool):
    import torch

    if chat and tokenizer.chat_template:
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                            add_generation_prompt=True, return_dict=False)
    else:
        ids = tokenizer(prompt).input_ids
    return torch.tensor([ids])


# Function: _sync
# Params:
#     device (torch.device): the compute device.
# Returns:
#     None
# Description:
#     Waits for queued GPU work so wall-clock timings are real.
# Usage:
#     _sync(device); t = time.perf_counter()
def _sync(device) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class OffloadRunner:
    """A moeprefetch Engine behind the suite's runner interface."""

    # Function: __init__
    # Params:
    #     v (dict): parsed variant (store, predictor, kv, gpu, host).
    #     args (argparse.Namespace): device, workers, gpu_gb, host_gb, page_cache.
    # Returns:
    #     None
    # Description:
    #     Loads the store. Variant options override the suite-wide budgets; the default
    #     predictor is DEFAULT_PREDICTOR (plain lookahead). The OS page cache is bypassed unless --page-cache.
    # Usage:
    #     runner = OffloadRunner(parse_variant("nf4:store=D:/store/q-nf4"), args)
    def __init__(self, v: dict, args):
        from moeprefetch.generate import Engine

        self.engine = Engine(v["store"], device=args.device, predictor=v.get("predictor", DEFAULT_PREDICTOR),
                             gpu_expert_gb=v.get("gpu", args.gpu_gb),
                             host_expert_gb=v.get("host", args.host_gb), workers=args.workers,
                             bypass_page_cache=not args.page_cache, kv_gpu_gb=v.get("kv"),
                             resident_quant=resident_quant(v.get("rq", getattr(args, "resident_quant", DEFAULT_RESIDENT_QUANT))))
        self.device = self.engine.device
        cache = self.engine.cache
        layout = cache.layout
        if v.get("exact"):
            self.engine.runtime.nf4_fused = False  # NF4: unpack + F.linear (bitwise exact)
        fmt = layout.quant or layout.dtype
        rq = resident_quant(v.get("rq", getattr(args, "resident_quant", DEFAULT_RESIDENT_QUANT)))
        if rq:
            fmt += f"+res-{rq}"
        if layout.quant and not self.engine.runtime.nf4_fused:
            fmt += "-exact"
        self.info = {"format": fmt,
                     "predictor": v.get("predictor", DEFAULT_PREDICTOR), "kv_gpu_gb": v.get("kv"),
                     "gpu_budget": f"{cache.device_slots} of "
                                   f"{len(layout.moe_layers) * layout.num_experts} experts "
                                   f"({cache.device_slots * layout.payload_bytes / 2**30:.2f} GB)"}

    # Function: generate
    # Params:
    #     ids (Tensor [1, n]): prompt ids (any device).
    #     n (int): tokens to generate (never stops early at EOS, so variants are comparable).
    # Returns:
    #     (list[int], dict): generated ids and this prompt's stats (prefill_s, decode_s and
    #         the raw cache/KV counters).
    # Description:
    #     Resets the metrics, runs Engine.generate_ids, and snapshots the counters.
    # Usage:
    #     out, st = runner.generate(ids, 64)
    def generate(self, ids, n: int):
        m = self.engine.metrics
        m.reset()
        out = self.engine.generate_ids(ids.to(self.device), n, stop_at_eos=False)
        return out, {"prefill_s": m.prefill_s, "decode_s": m.decode_s, "lookups": m.lookups,
                     "device_hits": m.device_hits, "misses": m.misses, "host_hits": m.host_hits,
                     "bytes_read": m.bytes_read, "stall_s": m.stall_s, "kv_steps": m.kv_steps,
                     "kv_spilled_layer_steps": m.kv_spilled_layer_steps, "kv_bytes_h2d": m.kv_bytes_h2d,
                     "pred_hits": m.pred_hits, "pred_demand": m.pred_demand}

    # Function: logprobs
    # Params:
    #     full (Tensor [1, n]): prompt + continuation.
    #     start (int): first scored position (= prompt length - 1).
    # Returns:
    #     Tensor float32 [n - 1 - start, V] (CPU): log p(. | x_<=t) for t = start .. n-2.
    # Description:
    #     One teacher-forced pass with this variant's KV cache; only the needed positions'
    #     logits are computed (logits_to_keep = n - start). log_softmax in float32.
    # Usage:
    #     lp = runner.logprobs(full, len(prompt) - 1)
    def logprobs(self, full, start: int):
        import torch

        e = self.engine
        with torch.inference_mode():
            e.runtime.begin_request()
            logits = e.model(input_ids=full.to(self.device), past_key_values=e.new_kv(), use_cache=True,
                             logits_to_keep=full.shape[1] - start).logits[0, :-1]
            e.cache.streams.synchronize()
            lp = torch.log_softmax(logits.float(), dim=-1).cpu()  # log p = z - logsumexp(z)
        e.close_kv()
        return lp

    # Function: close
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Frees the engine (reader threads, expert and KV buffers).
    # Usage:
    #     runner.close()
    def close(self) -> None:
        self.engine.close()
        self.engine = None


class HfRunner:
    """Plain transformers, as you'd run it out of the box (device_map="auto" on a GPU)."""

    # Function: __init__
    # Params:
    #     v (dict): parsed variant (hf checkpoint dir, optional gpu = VRAM GB for weights).
    #     args (argparse.Namespace): device.
    # Returns:
    #     None
    # Description:
    #     On CUDA: from_pretrained(dtype="auto", device_map="auto", max_memory) - layers
    #     that don't fit in `gpu` GB stay in RAM and accelerate copies them to the GPU for
    #     every forward pass. Default gpu = max(1, 0.8 * free VRAM - 1.5) GB (the same headroom
    #     rule as the offloaded engine); RAM limit = 0.9 * available RAM. Elsewhere the whole
    #     model is moved to the device.
    # Usage:
    #     runner = HfRunner(parse_variant("hf:hf=D:/Qwen1.5-MoE-A2.7B"), args)
    def __init__(self, v: dict, args):
        import torch
        from transformers import AutoModelForCausalLM

        from moeprefetch.device import pick_device

        self.device = pick_device(args.device)
        kw = {}
        if self.device.type == "cuda":
            import psutil

            idx = self.device.index or 0
            free, _ = torch.cuda.mem_get_info(idx)
            gpu = v.get("gpu", max(1.0, free / 2**30 * 0.8 - 1.5))  # max(1, 0.8 * free_GB - 1.5)
            ram = psutil.virtual_memory().available / 2**30 * 0.9
            self.gpu_limit = f"{gpu:.2f}GiB"
            kw = {"device_map": "auto", "max_memory": {idx: self.gpu_limit, "cpu": f"{ram:.0f}GiB"}}
            self.device = torch.device("cuda", idx)
        self.model = AutoModelForCausalLM.from_pretrained(v["hf"], dtype="auto", **kw).eval()
        if not kw:
            self.model.to(self.device)
        dmap = getattr(self.model, "hf_device_map", None) or {}
        on_cpu = sum(1 for d in dmap.values() if d in ("cpu", "disk"))
        self.info = {"format": f"{str(self.model.dtype).removeprefix('torch.')} (transformers)",
                     "predictor": "", "kv_gpu_gb": None,
                     "gpu_budget": (f"{self.gpu_limit} VRAM, {on_cpu} of {len(dmap)} modules in RAM"
                                    if kw else "whole model on device")}

    # Function: generate
    # Params:
    #     ids (Tensor [1, n]): prompt ids.
    #     n (int): tokens to generate (no EOS stop).
    # Returns:
    #     (list[int], dict): generated ids and {"prefill_s", "decode_s"}.
    # Description:
    #     The same greedy loop as Engine.generate_ids, with HF's DynamicCache.
    # Usage:
    #     out, st = runner.generate(ids, 64)
    def generate(self, ids, n: int):
        import torch
        from transformers import DynamicCache

        with torch.inference_mode():
            kv = DynamicCache(config=self.model.config)
            _sync(self.device)
            t0 = time.perf_counter()
            logits = self.model(input_ids=ids.to(self.device), past_key_values=kv, use_cache=True,
                                logits_to_keep=1).logits[:, -1]
            _sync(self.device)
            prefill = time.perf_counter() - t0
            out = []
            t0 = time.perf_counter()
            for _ in range(n):
                nxt = logits.argmax(-1)  # greedy
                out.append(int(nxt))
                if len(out) == n:
                    break
                logits = self.model(input_ids=nxt.view(1, 1).to(self.device), past_key_values=kv,
                                    use_cache=True).logits[:, -1]
            _sync(self.device)
            return out, {"prefill_s": prefill, "decode_s": time.perf_counter() - t0}

    # Function: logprobs
    # Params:
    #     full (Tensor [1, n]): prompt + continuation.
    #     start (int): first scored position.
    # Returns:
    #     Tensor float32 [n - 1 - start, V] (CPU).
    # Description:
    #     See OffloadRunner.logprobs.
    # Usage:
    #     lp = runner.logprobs(full, start)
    def logprobs(self, full, start: int):
        import torch

        with torch.inference_mode():
            logits = self.model(input_ids=full.to(self.device), use_cache=False,
                                logits_to_keep=full.shape[1] - start).logits[0, :-1]
            return torch.log_softmax(logits.float(), dim=-1).cpu()

    # Function: close
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Drops the model so the next variant can use the memory.
    # Usage:
    #     runner.close()
    def close(self) -> None:
        self.model = None


# Function: match_fraction
# Params:
#     out (list[int]): a variant's generated ids.
#     ref (list[int]): the reference's generated ids.
# Returns:
#     float: (tokens before the first difference) / len(ref).
# Description:
#     1.0 = the variant wrote exactly the reference's text.
# Usage:
#     match_fraction([5, 6, 9], [5, 6, 7])  -> 0.667
def match_fraction(out, ref) -> float:
    k = 0
    while k < min(len(out), len(ref)) and out[k] == ref[k]:
        k += 1
    return k / len(ref) if ref else 1.0


# Function: summarize
# Params:
#     name (str): variant name.
#     v (dict): parsed variant.
#     info (dict): runner info (format, predictor, kv_gpu_gb, gpu_budget) plus load_s,
#         peak_vram_gb, ram_gb.
#     rows (list[dict]): this variant's per-prompt rows (with raw counters under "_raw").
# Returns:
#     dict: one summary row (SUMMARY_COLS). Rates are totals over all prompts:
#         decode_tok_s = sum tokens / sum decode_s,  prefill_tok_s = sum prompt tokens / sum prefill_s
#         hit_rate = sum device_hits / sum lookups,  kv_spilled_layers = sum spilled steps / sum steps
#         kl, top1 = position-weighted means,  ppl = exp(position-weighted mean nll)
#         accuracy = correct / scored prompts
# Description:
#     Aggregates a variant's prompts into its summary row.
# Usage:
#     summary.append(summarize("nf4", v, info, rows))
def summarize(name, v, info, rows) -> dict:
    tot = lambda k: sum(r["_raw"].get(k, 0) for r in rows)  # noqa: E731
    new, ptok = sum(r["new_tokens"] for r in rows), sum(r["prompt_tokens"] for r in rows)
    pos = sum(r["new_tokens"] for r in rows if r["kl"] is not None)
    wmean = lambda k: (sum(r[k] * r["new_tokens"] for r in rows if r[k] is not None) / pos  # noqa: E731
                       if pos else None)
    scored = [r["correct"] for r in rows if r["correct"] is not None]
    nll = wmean("nll")
    lookups = tot("lookups")
    return {
        "variant": name, "kind": v["kind"], "source": v.get("store") or v.get("hf"), "error": "",
        **{k: info.get(k) for k in ("format", "predictor", "kv_gpu_gb", "gpu_budget", "load_s",
                                    "peak_vram_gb", "ram_gb")},
        "prompts": len(rows), "prompt_tokens": ptok, "new_tokens": new,
        "decode_tok_s": _r(new / tot("decode_s")) if tot("decode_s") else None,
        "prefill_tok_s": _r(ptok / tot("prefill_s")) if tot("prefill_s") else None,
        "ttft_s": _r(tot("prefill_s") / len(rows), 3) if rows else None,
        "gen_s": _r(tot("prefill_s") + tot("decode_s")),
        "accuracy": _r(sum(scored) / len(scored), 3) if scored else None, "scored": len(scored),
        "kl": _sig(wmean("kl")), "top1": _r(wmean("top1"), 4),
        "ppl": _r(math.exp(nll), 3) if nll is not None else None,
        "match": _r(sum(r["match"] for r in rows) / len(rows), 3) if rows else None,
        "hit_rate": _r(tot("device_hits") / lookups, 4) if lookups else None,
        "pred_recall": _r(tot("pred_hits") / tot("pred_demand"), 4) if tot("pred_demand") else None,
        "gb_read": _r(tot("bytes_read") / 1e9, 3) if v["kind"] == "offload" else None,
        "stall_s": _r(tot("stall_s"), 2) if v["kind"] == "offload" else None,
        "kv_spilled_layers": _r(tot("kv_spilled_layer_steps") / tot("kv_steps"), 2) if tot("kv_steps") else 0.0,
        "kv_gb_h2d": _r(tot("kv_bytes_h2d") / 1e9, 3),
    }


# Function: _r
# Params:
#     x (float | None): a value.
#     d (int): decimals.
# Returns:
#     float | None: round(x, d), or None for None.
# Description:
#     Rounding that passes None through.
# Usage:
#     _r(3.14159, 2)  -> 3.14
def _r(x, d: int = 2):
    return None if x is None else round(x, d)


# Function: _sig
# Params:
#     x (float | None): a value.
#     digits (int): significant digits.
# Returns:
#     float | None: x rounded to `digits` significant digits (None passes through).
# Description:
#     For KL, which ranges from ~1e-9 (rounding noise) to ~1 (a different model).
# Usage:
#     _sig(0.000012345)  -> 1.234e-05
def _sig(x, digits: int = 4):
    return None if x is None else float(f"{x:.{digits}g}")


# Function: run_variant
# Params:
#     v (dict): parsed variant.
#     items (list[dict]): prompts (with "ids" and "n" filled in).
#     ref (dict | None): reference results by prompt id: {"out", "full", "start", "lp"};
#         None while running the reference itself (it fills `ref_out`).
#     args (argparse.Namespace): suite options.
#     ref_out (dict | None): filled with the reference results when ref is None.
#     log (callable): progress printer.
# Returns:
#     (info dict, list of per-prompt rows)
# Description:
#     Loads the variant, optionally warms it up (args.warmup_tokens on the first prompt,
#     untimed), then for each prompt: generate, score, compare with the reference
#     (match, teacher-forced KL / top-1 / nll on the reference text), and frees the model.
#     The reference's own KL/top-1 are 0/1 by definition; its nll comes from its own pass.
# Usage:
#     info, rows = run_variant(v, items, ref, args, None, print)
def run_variant(v, items, ref, args, ref_out, log):
    import psutil
    import torch

    from bench.quant_quality import compare_logprobs
    from bench.run_bench import _free_memory

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    runner = (HfRunner if v["kind"] == "hf" else OffloadRunner)(v, args)
    info = dict(runner.info, load_s=_r(time.perf_counter() - t0, 1),
                ram_gb=_r(psutil.Process().memory_info().rss / 2**30, 2))
    log(f"  loaded in {info['load_s']} s: {info['format']}, {info['gpu_budget']}")
    try:
        if args.warmup_tokens and items:
            runner.generate(items[0]["ids"], args.warmup_tokens)
        rows = []
        for it in items:
            out, st = runner.generate(it["ids"], it["n"])
            text = args.tokenizer.decode(out, skip_special_tokens=True)
            start = it["ids"].shape[1] - 1
            if ref is None:  # this is the reference
                full = torch.cat([it["ids"], torch.tensor([out])], dim=1)
                lp = runner.logprobs(full, start)
                ref_out[it["id"]] = {"out": out, "full": full, "start": start, "lp": lp}
                q = {"kl": 0.0, "top1": 1.0, "nll": -lp.gather(1, full[0, start + 1:].view(-1, 1)).mean().item()}
                match = 1.0
            else:
                r = ref[it["id"]]
                c = compare_logprobs(r["lp"], runner.logprobs(r["full"], r["start"]), r["full"][0, r["start"] + 1:])
                q = {"kl": c["kl"], "top1": c["top1"], "nll": c["nll_b"]}
                match = match_fraction(out, r["out"])
            lookups = st.get("lookups", 0)
            row = {"variant": v["name"], "prompt_id": it["id"], "category": it["category"],
                   "prompt_tokens": it["ids"].shape[1], "new_tokens": len(out),
                   "ttft_s": _r(st["prefill_s"], 3), "decode_s": _r(st["decode_s"], 3),
                   "decode_tok_s": _r(len(out) / st["decode_s"]) if st["decode_s"] else None,
                   "correct": score(text, it.get("expect")), "kl": _sig(q["kl"]), "top1": _r(q["top1"], 4),
                   "nll": _r(q["nll"], 4), "match": _r(match, 3),
                   "hit_rate": _r(st["device_hits"] / lookups, 4) if lookups else None,
                   "misses": st.get("misses"), "host_hits": st.get("host_hits"),
                   "gb_read": _r(st["bytes_read"] / 1e9, 3) if "bytes_read" in st else None,
                   "stall_s": _r(st.get("stall_s"), 3) if "stall_s" in st else None,
                   "kv_spilled_layers": (_r(st["kv_spilled_layer_steps"] / st["kv_steps"], 2)
                                         if st.get("kv_steps") else 0.0),
                   "kv_gb_h2d": _r(st.get("kv_bytes_h2d", 0) / 1e9, 3), "text": text, "_raw": st}
            rows.append(row)
            mark = {None: "", 1: " correct", 0: " WRONG"}[row["correct"]]
            log(f"  {it['id']:<22} {row['decode_tok_s'] or 0:>7.2f} tok/s  KL {row['kl']:.3g}  "
                f"match {row['match']:.0%}{mark}")
        if cuda:
            info["peak_vram_gb"] = _r(torch.cuda.max_memory_allocated() / 2**30, 2)
        return info, rows
    finally:
        runner.close()
        del runner
        _free_memory()


# Function: write_results
# Params:
#     out (Path): results directory.
#     summary (list[dict]): summary rows so far.
#     prompt_rows (list[dict]): per-prompt rows so far.
#     items (list[dict]): the prompts (for outputs.md).
#     meta (dict): run settings, written to config.json.
#     db (str | None): dashboard database URL (bench/db.py); None = don't write. If it can't
#         be reached (Postgres not started), a warning is printed and the files are still written.
# Returns:
#     None
# Description:
#     (Re)writes summary.csv, prompts.csv, outputs.md, report.txt and config.json, and
#     replaces this run's rows in the dashboard database (run id = the folder name).
# Usage:
#     write_results(Path("bench/results/suite-x"), summary, rows, items, meta, db=DEFAULT_DB)
def write_results(out: Path, summary, prompt_rows, items, meta, db=None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, cols, rows in (("summary.csv", SUMMARY_COLS, summary), ("prompts.csv", PROMPT_COLS, prompt_rows)):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    (out / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "report.txt").write_text(report(summary, prompt_rows, meta), encoding="utf-8")

    by_prompt = {}
    for r in prompt_rows:
        by_prompt.setdefault(r["prompt_id"], []).append(r)
    md = [f"# Suite outputs ({meta['started']})", "", f"Reference: `{meta['reference']}`", ""]
    for it in items:
        p = it["prompt"]
        shown = p if len(p) <= 600 else f"{p[:300]} [... {len(p) - 500} characters ...] {p[-200:]}"
        md += [f"## {it['id']} ({it['category']})", "", "Prompt:", "", "```text", shown, "```", ""]
        if it.get("expect"):
            md += [f"Expected answer contains: {', '.join(it['expect'])}", ""]
        for r in by_prompt.get(it["id"], []):
            verdict = {None: "", 1: ", correct", 0: ", wrong"}[r["correct"]]
            md += [f"**{r['variant']}** ({r['decode_tok_s']} tok/s, KL {r['kl']}, "
                   f"match {r['match']:.0%}{verdict})", "", "```text", r["text"], "```", ""]
    (out / "outputs.md").write_text("\n".join(md), encoding="utf-8")
    if db:
        from bench.db import record_run

        try:
            record_run(db, out.name, meta, summary, prompt_rows)
        except Exception as e:  # psycopg.OperationalError, or psycopg not installed
            print(f"  (dashboard database not written: {type(e).__name__}: {str(e).strip()[:160]}; "
                  f"start it with docker compose -f grafana/docker-compose.yml up -d, then "
                  f"python main.py dashboard import {out})", flush=True)


# Function: report
# Params:
#     summary (list[dict]): summary rows.
#     prompt_rows (list[dict]): per-prompt rows.
#     meta (dict): run settings.
# Returns:
#     str: a plain-text report: settings, the summary table (REPORT_COLS), failed variants,
#         and accuracy per category per variant.
# Description:
#     The human-readable version of summary.csv.
# Usage:
#     print(report(summary, rows, meta))
def report(summary, prompt_rows, meta) -> str:
    lines = [f"Suite started {meta['started']}  |  prompts: {meta['prompts']}  |  device: {meta['device']}",
             f"Reference for KL / top-1 / match: {meta['reference']}", ""]
    ok = [s for s in summary if not s.get("error")]
    lines += _table(ok, REPORT_COLS)
    for s in summary:
        if s.get("error"):
            lines.append(f"\nFAILED {s['variant']}: {s['error']}")
    cats = sorted({r["category"] for r in prompt_rows if r["correct"] is not None})
    if cats:
        acc = []
        for s in ok:
            row = {"variant": s["variant"]}
            for c in cats:
                vals = [r["correct"] for r in prompt_rows
                        if r["variant"] == s["variant"] and r["category"] == c and r["correct"] is not None]
                row[c] = f"{sum(vals)}/{len(vals)}" if vals else ""
            acc.append(row)
        lines += ["", "Accuracy by category (correct / scored):"] + _table(acc, ["variant", *cats])
    lines += ["", "Columns: decode_tok_s = generated tokens / decode time; ttft_s = mean prompt "
              "processing time; kl / top1 / ppl = on the reference's text; match = share of the "
              "reference's tokens reproduced before the first difference."]
    return "\n".join(lines) + "\n"


# Function: _table
# Params:
#     rows (list[dict]): table rows.
#     cols (list[str]): columns to show.
# Returns:
#     list[str]: aligned text lines (header, rule, rows); None shows as "-".
# Description:
#     Fixed-width text table.
# Usage:
#     print("\n".join(_table(rows, ["variant", "kl"])))
def _table(rows, cols) -> list[str]:
    cells = [[("-" if r.get(c) is None else str(r.get(c))) for c in cols] for r in rows]
    width = [max([len(c)] + [len(row[i]) for row in cells]) for i, c in enumerate(cols)]
    fmt = lambda vals: "  ".join(v.ljust(w) if i == 0 else v.rjust(w)  # noqa: E731
                                 for i, (v, w) in enumerate(zip(vals, width)))
    return [fmt(cols), "  ".join("-" * w for w in width)] + [fmt(row) for row in cells]


# Function: run
# Params:
#     args (argparse.Namespace): parsed suite options.
#     log (callable): progress printer.
# Returns:
#     (Path, list[dict], list[dict]): results directory, summary rows, per-prompt rows.
# Description:
#     Resolves the variants (explicit --variant specs, or the defaults from --store,
#     --store-nf4 and the source checkpoint), loads the tokenizer from the first variant,
#     encodes every prompt once (chat template when --chat on, or auto and the model looks
#     like a chat model), runs the reference first, then every other variant. A variant
#     that fails (e.g. out of memory) is recorded with its error and the suite continues;
#     if the reference fails the suite stops. Results are rewritten after each variant, and
#     go into the dashboard database args.db (default: bench.db.DEFAULT_DB, Postgres;
#     --no-db: none).
# Usage:
#     out, summary, rows = run(parser.parse_args([...]))
def run(args, log=print):
    import torch
    from transformers import AutoTokenizer

    from moeprefetch.chat import guess_mode
    from moeprefetch.device import describe, pick_device

    if args.variant:
        specs = args.variant
    else:
        hf = None if args.no_hf else (args.hf or source_checkpoint([args.store, args.store_nf4]))
        specs = default_variants(args.store, args.store_nf4, hf)
    if not specs:
        raise SystemExit("nothing to run: give --store / --store-nf4 / --hf or --variant")
    variants = [parse_variant(s) for s in specs]
    if args.only:
        keep = set(args.only)
        variants = [v for i, v in enumerate(variants) if i == 0 or v["name"] in keep]  # keep the reference
    names = [v["name"] for v in variants]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate variant names: {names}")

    first = variants[0].get("store") or variants[0]["hf"]
    tok = AutoTokenizer.from_pretrained(first)
    args.tokenizer = tok
    chat = {"on": True, "off": False}.get(args.chat)
    if chat is None:
        chat = guess_mode([first, *(v.get("store") or v.get("hf") for v in variants)], tok) == "chat"
    items = load_items(Path(args.prompts), args.limit, args.categories)
    for it in items:
        it["ids"] = encode(tok, it["prompt"], chat)
        it["n"] = args.max_new_tokens or it.get("max_tokens", 64)

    started = time.strftime("%Y-%m-%d %H:%M:%S")
    out = Path(args.out or HERE / "results" / f"suite-{time.strftime('%Y%m%d-%H%M%S')}")
    from bench.db import DEFAULT_DB

    db = None if args.no_db else (args.db or DEFAULT_DB)
    meta = {"started": started, "reference": names[0], "variants": specs, "prompts": len(items),
            "prompts_file": str(args.prompts), "chat_template": chat,
            "device": describe(pick_device(args.device)), "warmup_tokens": args.warmup_tokens,
            "page_cache": args.page_cache, "torch": torch.__version__}
    log(f"{len(variants)} variants x {len(items)} prompts ({sum(it['n'] for it in items)} tokens each), "
        f"chat template {'on' if chat else 'off'} -> {out}")

    summary, prompt_rows, ref = [], [], {}
    for i, v in enumerate(variants):
        log(f"\n[{i + 1}/{len(variants)}] {v['name']}" + (" (reference)" if i == 0 else ""))
        t0 = time.perf_counter()
        try:
            info, rows = run_variant(v, items, ref if i else None, args, ref if i == 0 else None, log)
            summary.append(summarize(v["name"], v, info, rows))
            prompt_rows += rows
        except Exception as e:  # noqa: BLE001  record and keep going
            if i == 0:
                raise
            log(traceback.format_exc())
            summary.append({"variant": v["name"], "kind": v["kind"], "source": v.get("store") or v.get("hf"),
                            "error": f"{type(e).__name__}: {e}"[:300]})
        log(f"  done in {time.perf_counter() - t0:.0f} s")
        write_results(out, summary, prompt_rows, items, meta, db=db)

    log("\n" + report(summary, prompt_rows, meta))
    log(f"wrote {out}" + (f" and {db}" if db else ""))
    return out, summary, prompt_rows


# Function: main
# Params:
#     argv (list[str] | None): command-line arguments (None = sys.argv[1:]).
# Returns:
#     (Path, list[dict], list[dict]): see run().
# Description:
#     Parses the suite options and runs it.
# Usage:
#     python main.py suite --store D:/store/qwen15moe --store-nf4 D:/store/qwen15moe-nf4 --limit 4
def main(argv=None):
    p = argparse.ArgumentParser(prog="suite", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", help="full-precision store (bf16): adds variants bf16, bf16-noprefetch")
    p.add_argument("--store-nf4", help="NF4 store: adds variants nf4, nf4-kvstream")
    p.add_argument("--hf", help="original checkpoint for the out-of-the-box transformers run "
                                "(default: the stores' source.json, if it exists)")
    p.add_argument("--no-hf", action="store_true", help="skip the out-of-the-box transformers run")
    p.add_argument("--variant", action="append",
                   help="'name:store=DIR[,predictor=P][,kv=GB][,gpu=GB][,host=GB]' or 'name:hf=DIR[,gpu=GB]'; "
                        "repeatable, replaces the defaults; the first is the reference")
    p.add_argument("--only", nargs="+", help="run only these variant names (plus the reference)")
    p.add_argument("--prompts", default=str(HERE / "suite_prompts.jsonl"))
    p.add_argument("--categories", nargs="+", help="only prompts in these categories")
    p.add_argument("--limit", type=int, help="only the first N prompts")
    p.add_argument("--max-new-tokens", type=int, help="override every prompt's max_tokens")
    p.add_argument("--chat", choices=["auto", "on", "off"], default="auto", help="use the chat template")
    p.add_argument("--warmup-tokens", type=int, default=8, help="untimed warm-up generation (0 = none)")
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--gpu-gb", type=float, help="default expert VRAM budget for offloaded variants")
    p.add_argument("--host-gb", type=float, help="default expert RAM tier for offloaded variants")
    p.add_argument("--page-cache", action="store_true", help="allow the OS page cache (disk reads look free)")
    p.add_argument("--resident-quant", choices=["int8", "nf4", "none"], default=DEFAULT_RESIDENT_QUANT,
                   help="non-expert weights of offloaded variants without their own rq= (default int8; none = bf16)")
    p.add_argument("--out", help="results directory (default bench/results/suite-<time>)")
    p.add_argument("--db", help="dashboard database URL (default: $MOE_DB_URL or the compose Postgres)")
    p.add_argument("--no-db", action="store_true", help="don't write the dashboard database")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    main()
