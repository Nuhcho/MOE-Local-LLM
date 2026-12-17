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

HERE = Path(__file__).parent
COUNTERS = ["tokens", "decode_s", "prefill_s", "pred_hits", "pred_demand", "pred_hits_l0",
            "pred_demand_l0", "device_hits", "late_prefetch", "host_hits", "misses", "bytes_read",
            "stall_s"]
TURN_COLS = ["predictor", "conversation", "persona", "set", "turn", "switch", "tokens", "tok_s", "prefill_s",
             "recall", "recall_x0", "hit_rate", "misses", "gb_read", "stall_s",
             "route_drift", "text_drift", "drift", "d", "lam"]  # + any other key of predictor.last


# Function: load_conversations
# Params:
#     path (Path): JSONL, one {"id", "persona", "style", "turns": [...]} per line.
#     limit (int | None): keep only the first `limit` conversations.
# Returns:
#     list[dict]: the conversations.
# Description:
#     Blank lines are skipped.
# Usage:
#     convos = load_conversations(HERE / "conversations.jsonl", None)
def load_conversations(path: Path, limit: int | None) -> list[dict]:
    convos = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return convos[:limit] if limit else convos


def _snap(m) -> dict:
    return {k: getattr(m, k) for k in COUNTERS}


# Function: run_predictor
# Params:
#     args (argparse.Namespace): store, budgets, device, workers, mode, max_new_tokens, page_cache.
#     predictor (str): predictor spec.
#     convos (list[dict]): conversations to replay.
# Returns:
#     list[dict]: one row per turn (TURN_COLS).
# Description:
#     Loads a fresh Engine, then replays every conversation in a ChatSession, clearing the
#     session (and the predictor's session state) between conversations. The expert cache
#     stays warm across conversations, as it would for one person using chat.py.
# Usage:
#     rows = run_predictor(args, "semantic", convos)
def run_predictor(args, predictor: str, convos: list[dict]) -> list[dict]:
    from moeprefetch.chat import ChatSession
    from moeprefetch.generate import Engine

    engine = Engine(args.store, device=args.device, predictor=predictor,
                    gpu_expert_gb=args.gpu_expert_gb, host_expert_gb=args.host_expert_gb,
                    workers=args.workers, bypass_page_cache=not args.page_cache)
    rows = []
    try:
        session = ChatSession(engine, args.mode, args.max_new_tokens, 0.0)
        m, pred = engine.metrics, engine.runtime.predictor
        for convo in convos:
            session.clear()
            for i, text in enumerate(convo["turns"]):
                before = _snap(m)
                session.send(text, lambda _s: None)
                engine.cache.drain()
                d = {k: v - before[k] for k, v in _snap(m).items()}
                lookups = d["device_hits"] + d["late_prefetch"] + d["host_hits"] + d["misses"]
                engine.runtime.wait_idle()  # the predictor's idle work fills pred.last
                last = getattr(pred, "last", {}) if predictor.startswith("semantic") else {}
                hx, dx = d["pred_hits"] - d["pred_hits_l0"], d["pred_demand"] - d["pred_demand_l0"]
                switch = convo.get("switch", [None] * len(convo["turns"]))[i]
                rows.append({
                    **last,
                    "predictor": predictor, "conversation": convo["id"],
                    "persona": convo["persona"], "set": convo.get("set"), "turn": i + 1, "switch": switch, "tokens": d["tokens"],
                    "tok_s": d["tokens"] / d["decode_s"] if d["decode_s"] else 0.0,
                    "decode_s": d["decode_s"], "prefill_s": d["prefill_s"],
                    "pred_hits": d["pred_hits"], "pred_demand": d["pred_demand"],
                    "recall": d["pred_hits"] / d["pred_demand"] if d["pred_demand"] else 0.0,
                    "pred_hits_x0": hx, "pred_demand_x0": dx, "recall_x0": hx / dx if dx else 0.0,
                    "device_hits": d["device_hits"], "lookups": lookups,
                    "hit_rate": d["device_hits"] / lookups if lookups else 0.0,
                    "misses": d["misses"], "gb_read": d["bytes_read"] / 1e9, "stall_s": d["stall_s"],
                })
    finally:
        engine.close()
    return rows


# Function: summarize
# Params:
#     rows (list[dict]): run_predictor rows of all predictors.
# Returns:
#     list[dict]: per predictor x persona group (plus "all"): tokens, tok/s, recall,
#         hit rate, GB read, stall.
# Description:
#     Rates are pooled, not averaged per turn:
#         tok_s = Σ tokens / Σ decode_s;  recall = Σ pred_hits / Σ pred_demand;
#         hit_rate = Σ device_hits / Σ lookups
# Usage:
#     table = summarize(rows)
def summarize(rows: list[dict]) -> list[dict]:
    out = []
    preds = list(dict.fromkeys(r["predictor"] for r in rows))
    groups = list(dict.fromkeys(r["persona"] for r in rows)) + ["all"]
    for p in preds:
        for g in groups:
            rs = [r for r in rows if r["predictor"] == p and (g == "all" or r["persona"] == g)]
            s = lambda k: sum(r[k] for r in rs)
            out.append({
                "predictor": p, "persona": g, "turns": len(rs), "tokens": s("tokens"),
                "tok_s": s("tokens") / s("decode_s") if s("decode_s") else 0.0,
                "recall": s("pred_hits") / s("pred_demand") if s("pred_demand") else 0.0,
                "recall_x0": s("pred_hits_x0") / s("pred_demand_x0") if s("pred_demand_x0") else 0.0,
                "hit_rate": s("device_hits") / s("lookups") if s("lookups") else 0.0,
                "gb_read": s("gb_read"), "stall_s": s("stall_s"),
            })
    return out


def _pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    return sxy / (sx * sy) if sx and sy else None


# Function: format_report
# Params:
#     rows (list[dict]): turn rows.  summary (list[dict]): summarize(rows).  header (str).
# Returns:
#     str: summary table, the semantic predictor's drift per conversation, and how well
#         text drift tracks routing drift (Pearson r over turns that have both).
# Description:
#     The drift table is the check on the style features: if text drift doesn't follow
#     routing drift, w_text should go down.
# Usage:
#     print(format_report(rows, summarize(rows), "..."))
def format_report(rows: list[dict], summary: list[dict], header: str) -> str:
    f = lambda v, n=3: "-" if v is None else f"{v:.{n}f}"
    out = [header, "", "recall-L0 = recall without the first layer, which nothing predicts", "",
           f"{'predictor':28} {'persona':9} {'turns':>5} {'tok/s':>7} {'recall':>7} {'rec-L0':>7} "
           f"{'hit':>6} {'GB read':>8} {'stall s':>8}"]
    for s in summary:
        out.append(f"{s['predictor'][:28]:28} {s['persona']:9} {s['turns']:5d} {s['tok_s']:7.2f} "
                   f"{s['recall']:7.3f} {s['recall_x0']:7.3f} {s['hit_rate']:6.3f} {s['gb_read']:8.1f} "
                   f"{s['stall_s']:8.1f}")
    sem = [r for r in rows if r["predictor"].startswith("semantic")]
    if sem:
        out += ["", "semantic predictor, per turn: route drift / text drift -> running drift (d, lam)"]
        for convo in dict.fromkeys(r["conversation"] for r in sem):
            rs = [r for r in sem if r["conversation"] == convo]
            cells = [f"{f(r['route_drift'], 2)}/{f(r['text_drift'], 2)}->{f(r['drift'], 2)}" for r in rs]
            out.append(f"  {convo:24} {rs[0]['persona']:9} " + "  ".join(cells) +
                       f"   final d={f(rs[-1]['d'])} lam={f(rs[-1]['lam'], 2)}")
        both = [(r["text_drift"], r["route_drift"]) for r in sem
                if r["text_drift"] is not None and r["route_drift"] is not None]
        r = _pearson([a for a, _ in both], [b for _, b in both])
        out += [f"  text drift vs routing drift: Pearson r = {f(r, 2)} over {len(both)} turns"]
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", required=True)
    p.add_argument("--predictors", nargs="+", default=["none", "combined", "semantic"])
    p.add_argument("--conversations", default=str(HERE / "conversations.jsonl"))
    p.add_argument("--limit", type=int, help="use only the first N conversations")
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--mode", choices=["raw", "chat"], default="raw",
                   help="raw User:/Assistant: transcript (base models) or the chat template")
    p.add_argument("--gpu-expert-gb", type=float, help="VRAM for experts (default: default_budgets)")
    p.add_argument("--host-expert-gb", type=float, help="RAM for experts (default: default_budgets)")
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--page-cache", action="store_true", help="allow the OS page cache (not fair)")
    p.add_argument("--out", help="results folder (default: bench/results/convo-<time>)")
    args = p.parse_args(argv)

    from bench.run_bench import _free_memory

    convos = load_conversations(Path(args.conversations), args.limit)
    out_dir = Path(args.out) if args.out else HERE / "results" / time.strftime("convo-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for pred in args.predictors:
        t0 = time.perf_counter()
        rows += run_predictor(args, pred, convos)
        _free_memory()
        print(f"  {pred}: done in {time.perf_counter() - t0:.0f} s", flush=True)
    summary = summarize(rows)
    header = (f"convo {time.strftime('%Y-%m-%d %H:%M')}  store={args.store}  "
              f"conversations={len(convos)}  max_new_tokens={args.max_new_tokens}  mode={args.mode}  "
              f"gpu={args.gpu_expert_gb or 'default'}  host={args.host_expert_gb or 'default'}")
    report = format_report(rows, summary, header)
    with open(out_dir / "turns.csv", "w", newline="", encoding="utf-8") as f:
        extra = sorted({k for r in rows for k in r} - set(TURN_COLS) - {"decode_s", "pred_hits", "pred_demand",
                       "pred_hits_x0", "pred_demand_x0", "device_hits", "lookups"})
        w = csv.DictWriter(f, TURN_COLS + extra, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    (out_dir / "report.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"written to {out_dir}")
    return rows


if __name__ == "__main__":
    main()
