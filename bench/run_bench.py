"""Compare predictors across expert-cache budgets.

  python main.py bench --store store/granite --budgets 0.1 0.25 0.5 --max-new-tokens 64

Budgets are fractions of the full expert set kept on the device. The OS page
cache is bypassed so misses are real disk reads.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from moeprefetch.qlinear import DEFAULT_RESIDENT_QUANT, resident_quant

HERE = Path(__file__).parent


# Function: load_prompts
# Params:
#     path (Path): a JSONL file, one {"prompt": ..., ...} object per line.
#     limit (int | None): keep only the first `limit` prompts (None/0 = all).
# Returns:
#     list[dict]: the parsed prompt objects (blank lines skipped).
# Description:
#     Loads the benchmark prompts.
# Usage:
#     prompts = load_prompts(HERE / "prompts.jsonl", 4)
def load_prompts(path: Path, limit: int | None) -> list[dict]:
    prompts = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return prompts[:limit] if limit else prompts


# Function: run_config
# Params:
#     store (str): store directory.
#     predictor (str): predictor spec, e.g. "lookahead" or "combined:depth=2".
#     fraction (float): device budget as a fraction of all experts.
#     prompts (list[dict]): prompts to generate from (each needs a "prompt" key).
#     args (argparse.Namespace): needs device, workers, host_gb, page_cache, max_new_tokens,
#         kv_gpu_gb (None = KV all on the device).
# Returns:
#     dict: predictor, budget, device_slots, budget_gb and every Metrics.summary() field.
# Description:
#     Builds a fresh engine for one (predictor, budget) pair, generates max_new_tokens for
#     each prompt (never stopping early at EOS), then frees everything. Slot counts:
#         device_slots = max(E / 4, floor(total_experts * fraction))
#         host_slots   = floor(host_gb * 2^30 / payload_bytes)
#         budget_gb    = device_slots * payload_bytes / 2^30
# Usage:
#     row = run_config("store/granite", "combined", 0.25, prompts, args)
def run_config(store, predictor, fraction, prompts, args) -> dict:
    from moeprefetch.generate import Engine
    from moeprefetch.store import StoreLayout

    layout = StoreLayout.load(Path(store) / "index.json")
    total = len(layout.moe_layers) * layout.num_experts
    slots = max(layout.num_experts // 4, int(total * fraction))  # max(E/4, total * fraction)
    host_slots = int(args.host_gb * 2**30 // layout.payload_bytes)  # host_gb * 2^30 / expert bytes
    engine = Engine(store, device=args.device, predictor=predictor, device_slots=slots,
                    host_slots=host_slots, workers=args.workers, bypass_page_cache=not args.page_cache,
                    kv_gpu_gb=getattr(args, "kv_gpu_gb", None),
                    resident_quant=resident_quant(getattr(args, "resident_quant", "none")))
    for item in prompts:
        engine.generate_ids(engine.encode(item["prompt"]), args.max_new_tokens, stop_at_eos=False)
    row = {"predictor": predictor, "budget": fraction, "device_slots": slots,
           "budget_gb": round(slots * layout.payload_bytes / 2**30, 2),
           "kv_gpu_gb": getattr(args, "kv_gpu_gb", None), **engine.metrics.summary()}
    engine.close()
    del engine
    _free_memory()
    return row


# Function: _free_memory
# Params:
#     none
# Returns:
#     None
# Description:
#     Release the previous config's buffers before the next one allocates its own.
#     PyTorch caches freed pinned host blocks, and two multi-GB host tiers don't fit at once.
#     Runs the garbage collector (the model, runtime and cache reference each other), then
#     empties PyTorch's device and pinned-host caches.
# Usage:
#     engine.close(); del engine; _free_memory()
def _free_memory() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch._C._host_emptyCache()


# Function: main
# Params:
#     argv (list[str] | None): command-line arguments (None = sys.argv[1:]).
# Returns:
#     None
# Description:
#     Runs every (budget, predictor) combination, prints a table row after each one, and
#     writes all rows to a CSV (default bench/results/bench-<time>.csv).
# Usage:
#     python main.py bench --store store/granite --predictors none combined --budgets 0.15 0.3 \
#         --limit 4 --host-gb 1.2 --out results.csv
def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="bench")
    p.add_argument("--store", required=True)
    p.add_argument("--predictors", nargs="+", default=["none", "frequency", "prompt_profile",
                                                       "lookahead", "combined"])
    p.add_argument("--budgets", nargs="+", type=float, default=[0.15, 0.3, 0.5])
    p.add_argument("--prompts", default=str(HERE / "prompts.jsonl"))
    p.add_argument("--limit", type=int, help="use only the first N prompts")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--host-gb", type=float, default=0.0, help="host RAM tier for experts (0 = staging only)")
    p.add_argument("--page-cache", action="store_true", help="allow the OS page cache (not a fair test)")
    p.add_argument("--kv-gpu-gb", type=float, help="VRAM budget for the KV cache (default: no limit)")
    p.add_argument("--resident-quant", choices=["int8", "nf4", "none"], default=DEFAULT_RESIDENT_QUANT,
                   help="non-expert weights: attention / shared experts int8 (default, no measurable quality loss) or nf4 (3x the KL), lm_head int8, embedding in RAM; none = bf16")
    p.add_argument("--out", default=str(HERE / "results" / f"bench-{time.strftime('%Y%m%d-%H%M%S')}.csv"))
    args = p.parse_args(argv)

    prompts = load_prompts(Path(args.prompts), args.limit)
    rows = []
    cols = ["budget", "budget_gb", "predictor", "decode_tok_s", "hit_rate", "pred_recall",
            "prefetch_precision", "misses", "host_hits", "late_prefetch", "stall_s", "gb_read"]
    print(" | ".join(f"{c:>18}" if i > 2 else f"{c:>10}" for i, c in enumerate(cols)))
    for fraction in args.budgets:
        for predictor in args.predictors:
            row = run_config(args.store, predictor, fraction, prompts, args)
            rows.append(row)
            print(" | ".join(f"{row[c]!s:>18}" if i > 2 else f"{row[c]!s:>10}" for i, c in enumerate(cols)),
                  flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
