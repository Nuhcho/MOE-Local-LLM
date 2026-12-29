"""Replay scripted multi-turn conversations through each predictor and compare.

  python main.py convo --store D:/store/qwen15moe --host-expert-gb 12
  python main.py convo --store D:/store/qwen15moe --predictors none combined semantic --max-new-tokens 48

Each conversation (bench/conversations.jsonl) is one simulated user: some stay on one topic
("focused"), some jump between topics ("switcher"), one does both ("mixed"), each with its
own writing style. Turns go through ChatSession exactly as in chat.py (the whole history is
re-sent every turn, greedy decoding), so every predictor generates the same text and only
the expert loading differs. The page cache is bypassed and in-flight reads are drained after
every turn, so typing time gives no free prefetch.

Prediction only pays off when some experts come from disk, so give the RAM tier less than
all experts (e.g. --host-expert-gb 12 for Qwen bf16, about half).

Writes bench/results/convo-<time>/: turns.csv (one row per predictor x turn, including the
semantic predictor's drift estimates), summary.csv and report.txt (printed too).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from moeprefetch.predictors import DEFAULT_PREDICTOR

HERE = Path(__file__).parent
COUNTERS = ["tokens", "decode_s", "prefill_s", "pred_hits", "pred_demand", "device_hits",
            "late_prefetch", "host_hits", "misses", "bytes_read", "stall_s"]
TURN_COLS = ["predictor", "conversation", "persona", "turn", "tokens", "tok_s", "prefill_s",
             "recall", "hit_rate", "misses", "gb_read", "stall_s",
             "route_drift", "text_drift", "drift", "d", "lam"]


def load_conversations(path: Path, limit: int | None) -> list[dict]:
    conversations = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return conversations[:limit] if limit else conversations


# The counters at this moment
def _snap(metrics) -> dict:
    return {name: getattr(metrics, name) for name in COUNTERS}


# Run every conversation with one predictor. Returns a row per turn.
def run_predictor(args, predictor: str, convos: list[dict]) -> list[dict]:
    from moeprefetch.chat import ChatSession
    from moeprefetch.generate import Engine

    engine = Engine(args.store, device=args.device, predictor=predictor,
                    gpu_expert_gb=args.gpu_expert_gb, host_expert_gb=args.host_expert_gb,
                    workers=args.workers, bypass_page_cache=not args.page_cache)
    rows = []
    try:
        session = ChatSession(engine, args.mode, args.max_new_tokens, 0.0, reuse=False)
        metrics, active = engine.metrics, engine.runtime.predictor
        for convo in convos:
            session.clear()
            for index, text in enumerate(convo["turns"]):
                before = _snap(metrics)
                session.send(text, lambda _text: None)
                engine.cache.drain()

                # What this turn added
                change = {name: value - before[name] for name, value in _snap(metrics).items()}
                lookups = change["device_hits"] + change["late_prefetch"] + change["host_hits"] + change["misses"]
                last = getattr(active, "last", {}) if predictor.startswith("semantic") else {}
                rows.append({
                    "predictor": predictor, "conversation": convo["id"],
                    "persona": convo["persona"], "turn": index + 1, "tokens": change["tokens"],
                    "tok_s": change["tokens"] / change["decode_s"] if change["decode_s"] else 0.0,
                    "decode_s": change["decode_s"], "prefill_s": change["prefill_s"],
                    "pred_hits": change["pred_hits"], "pred_demand": change["pred_demand"],
                    "recall": change["pred_hits"] / change["pred_demand"] if change["pred_demand"] else 0.0,
                    "device_hits": change["device_hits"], "lookups": lookups,
                    "hit_rate": change["device_hits"] / lookups if lookups else 0.0,
                    "misses": change["misses"], "gb_read": change["bytes_read"] / 1e9, "stall_s": change["stall_s"],
                    **{name: last.get(name) for name in ("route_drift", "text_drift", "drift", "d", "lam")},
                })
    finally:
        engine.close()
    return rows


# Totals per predictor and persona. Rates come from the totals, not from averaging the turns.
def summarize(rows: list[dict]) -> list[dict]:
    out = []
    predictors = list(dict.fromkeys(row["predictor"] for row in rows))
    personas = list(dict.fromkeys(row["persona"] for row in rows)) + ["all"]
    for predictor in predictors:
        for persona in personas:
            group = [row for row in rows
                     if row["predictor"] == predictor and (persona == "all" or row["persona"] == persona)]
            total = lambda name: sum(row[name] for row in group)
            out.append({
                "predictor": predictor, "persona": persona, "turns": len(group), "tokens": total("tokens"),
                "tok_s": total("tokens") / total("decode_s") if total("decode_s") else 0.0,
                "recall": total("pred_hits") / total("pred_demand") if total("pred_demand") else 0.0,
                "hit_rate": total("device_hits") / total("lookups") if total("lookups") else 0.0,
                "gb_read": total("gb_read"), "stall_s": total("stall_s"),
            })
    return out


# Correlation of two lists, or None with fewer than 3 points
def _pearson(xs, ys):
    count = len(xs)
    if count < 3:
        return None
    mean_x, mean_y = sum(xs) / count, sum(ys) / count
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    spread_x = sum((x - mean_x) ** 2 for x in xs) ** 0.5
    spread_y = sum((y - mean_y) ** 2 for y in ys) ** 0.5
    return covariance / (spread_x * spread_y) if spread_x and spread_y else None


# The summary as text, plus each turn's drift. If text drift doesn't follow routing drift, w_text
# should go down.
def format_report(rows: list[dict], summary: list[dict], header: str) -> str:
    number = lambda value, digits=3: "-" if value is None else f"{value:.{digits}f}"
    out = [header, "", f"{'predictor':28} {'persona':9} {'turns':>5} {'tok/s':>7} {'recall':>7} "
                       f"{'hit':>6} {'GB read':>8} {'stall s':>8}"]
    for row in summary:
        out.append(f"{row['predictor'][:28]:28} {row['persona']:9} {row['turns']:5d} {row['tok_s']:7.2f} "
                   f"{row['recall']:7.3f} {row['hit_rate']:6.3f} {row['gb_read']:8.1f} {row['stall_s']:8.1f}")
    semantic = [turn for turn in rows if turn["predictor"].startswith("semantic")]
    if semantic:
        out += ["", "semantic predictor, per turn: route drift / text drift -> running drift (d, lam)"]
        for convo in dict.fromkeys(turn["conversation"] for turn in semantic):
            turns = [turn for turn in semantic if turn["conversation"] == convo]
            cells = [f"{number(turn['route_drift'], 2)}/{number(turn['text_drift'], 2)}->{number(turn['drift'], 2)}"
                     for turn in turns]
            out.append(f"  {convo:24} {turns[0]['persona']:9} " + "  ".join(cells) +
                       f"   final d={number(turns[-1]['d'])} lam={number(turns[-1]['lam'], 2)}")
        both = [(turn["text_drift"], turn["route_drift"]) for turn in semantic
                if turn["text_drift"] is not None and turn["route_drift"] is not None]
        correlation = _pearson([text_drift for text_drift, _ in both], [route_drift for _, route_drift in both])
        out += [f"  text drift vs routing drift: Pearson r = {number(correlation, 2)} over {len(both)} turns"]
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", required=True)
    parser.add_argument("--predictors", nargs="+", default=["none", DEFAULT_PREDICTOR, "combined", "semantic"])
    parser.add_argument("--conversations", default=str(HERE / "conversations.jsonl"))
    parser.add_argument("--limit", type=int, help="use only the first N conversations")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--mode", choices=["raw", "chat"], default="raw",
                        help="raw User:/Assistant: transcript (base models) or the chat template")
    parser.add_argument("--gpu-expert-gb", type=float, help="VRAM for experts (default: default_budgets)")
    parser.add_argument("--host-expert-gb", type=float, help="RAM for experts (default: default_budgets)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--page-cache", action="store_true", help="allow the OS page cache (not fair)")
    parser.add_argument("--out", help="results folder (default: bench/results/convo-<time>)")
    args = parser.parse_args(argv)

    from bench.run_bench import _free_memory

    conversations = load_conversations(Path(args.conversations), args.limit)
    out_dir = Path(args.out) if args.out else HERE / "results" / time.strftime("convo-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Run
    rows = []
    for predictor in args.predictors:
        start_time = time.perf_counter()
        rows += run_predictor(args, predictor, conversations)
        _free_memory()
        print(f"  {predictor}: done in {time.perf_counter() - start_time:.0f} s", flush=True)

    summary = summarize(rows)
    header = (f"convo {time.strftime('%Y-%m-%d %H:%M')}  store={args.store}  "
              f"conversations={len(conversations)}  max_new_tokens={args.max_new_tokens}  mode={args.mode}  "
              f"gpu={args.gpu_expert_gb or 'default'}  host={args.host_expert_gb or 'default'}")
    report = format_report(rows, summary, header)

    # Write the results
    with open(out_dir / "turns.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, TURN_COLS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (out_dir / "report.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"written to {out_dir}")
    return rows


if __name__ == "__main__":
    main()
