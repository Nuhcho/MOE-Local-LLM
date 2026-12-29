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

from moeprefetch.qlinear import DEFAULT_RESIDENT_QUANT, check_spec, resident_quant

HERE = Path(__file__).parent


def load_prompts(path: Path, limit: int | None) -> list[dict]:
    prompts = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return prompts[:limit] if limit else prompts


# Run all prompts with one predictor and one budget (a share of all experts)
def run_config(store, predictor, fraction, prompts, args) -> dict:
    from moeprefetch.generate import Engine
    from moeprefetch.store import StoreLayout

    layout = StoreLayout.load(Path(store) / "index.json")
    total = len(layout.moe_layers) * layout.num_experts
    slots = max(layout.num_experts // 4, int(total * fraction))
    host_slots = int(args.host_gb * 2**30 // layout.payload_bytes)  # GB to experts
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


# Give memory back before the next engine is loaded. The model, runtime and cache reference each
# other, so only the garbage collector frees them, and two big RAM tiers don't fit at once.
def _free_memory() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch._C._host_emptyCache()


# Run every combination of budget and predictor
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="bench")
    parser.add_argument("--store", required=True)
    parser.add_argument("--predictors", nargs="+", default=["none", "frequency", "prompt_profile",
                                                            "lookahead", "combined"])
    parser.add_argument("--budgets", nargs="+", type=float, default=[0.15, 0.3, 0.5])
    parser.add_argument("--prompts", default=str(HERE / "prompts.jsonl"))
    parser.add_argument("--limit", type=int, help="use only the first N prompts")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--host-gb", type=float, default=0.0, help="host RAM tier for experts (0 = staging only)")
    parser.add_argument("--page-cache", action="store_true", help="allow the OS page cache (not a fair test)")
    parser.add_argument("--kv-gpu-gb", type=float, help="VRAM budget for the KV cache (default: no limit)")
    parser.add_argument("--resident-quant", type=check_spec, default=DEFAULT_RESIDENT_QUANT,
                        help="non-expert weights: attention / shared experts int8 (default, no measurable "
                             "quality loss) or nf4 (3x the KL), lm_head int8, embedding in RAM; none = bf16")
    parser.add_argument("--out", default=str(HERE / "results" / f"bench-{time.strftime('%Y%m%d-%H%M%S')}.csv"))
    args = parser.parse_args(argv)

    prompts = load_prompts(Path(args.prompts), args.limit)
    rows = []
    columns = ["budget", "budget_gb", "predictor", "decode_tok_s", "hit_rate", "pred_recall",
               "prefetch_precision", "misses", "host_hits", "late_prefetch", "stall_s", "gb_read"]
    print(" | ".join(f"{column:>18}" if index > 2 else f"{column:>10}" for index, column in enumerate(columns)))
    for fraction in args.budgets:
        for predictor in args.predictors:
            row = run_config(args.store, predictor, fraction, prompts, args)
            rows.append(row)
            print(" | ".join(f"{row[column]!s:>18}" if index > 2 else f"{row[column]!s:>10}"
                             for index, column in enumerate(columns)),
                  flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
