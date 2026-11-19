"""Record-and-replay comparison: chat with one variant, then replay your exact prompts on the other.

  python compare.py                             # pick a model and which variant to chat with first
  python compare.py --store D:/store/qwen15moe --first model --predictor combined
  python compare.py --replay sessions/20261112-153000.jsonl   # rerun a saved session on both

Variants:  "model"     = the model alone (no prefetch prediction, predictor "none")
           "predictor" = the model + a prefetch predictor (default "combined")

Phase 1: you chat with the first variant. Every prompt (plus /clear points and settings) is
         appended to sessions/<time>.jsonl as soon as its turn finishes.
Phase 2: on /exit the first model is unloaded completely, the other variant is loaded, and
         the same prompts run in the same order. Then both are compared turn by turn.

Only one model is ever loaded, so the two never compete for the GPU, RAM or disk. To keep
everything else equal:
  * both phases use identical VRAM/RAM budgets, fixed before phase 1;
  * the OS page cache is bypassed (otherwise phase 2 would read phase 1's data for free);
  * decoding is greedy, so the replies must be identical (prefetching never changes output);
  * after every turn both phases wait for background reads to finish, so time spent typing in
    phase 1 doesn't let prefetches complete for free;
  * each replayed reply is capped at the length the original reply reached (e.g. Ctrl+C).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from dataclasses import fields
from pathlib import Path

import torch

from .chat import ChatSession, _Colors, auto_host_gb, guess_mode, read_message, select_model
from .metrics import Metrics

SESSIONS = Path(__file__).resolve().parents[1] / "sessions"

# (label, value(m: Metrics), format, higher_is_better (None = neutral), predictor-only)
ROWS = [
    ("decode tok/s", lambda m: m.decode_tps, "{:.2f}", True, False),
    ("prompt (prefill) s", lambda m: m.prefill_s, "{:.2f}", False, False),
    ("decode s", lambda m: m.decode_s, "{:.2f}", False, False),
    ("tokens generated", lambda m: m.tokens, "{:d}", None, False),
    ("expert hit rate (VRAM)", lambda m: m.hit_rate, "{:.0%}", True, False),
    ("RAM hits (copy only)", lambda m: m.host_hits, "{:d}", None, False),
    ("disk misses", lambda m: m.misses, "{:d}", False, False),
    ("stall s (waiting on weights)", lambda m: m.stall_s, "{:.2f}", False, False),
    ("GB read from disk", lambda m: m.bytes_read / 1e9, "{:.2f}", False, False),
    ("prefetches issued", lambda m: m.prefetch_issued, "{:d}", None, True),
    ("late prefetches", lambda m: m.late_prefetch, "{:d}", None, True),
    ("prefetch precision", lambda m: m.prefetch_precision, "{:.0%}", True, True),
    ("predictor recall", lambda m: m.pred_recall, "{:.0%}", True, True),
    ("KV layers in RAM (avg)", lambda m: m.kv_spilled_layers, "{:.1f}", None, False),
    ("KV GB streamed to VRAM", lambda m: m.kv_bytes_h2d / 1e9, "{:.2f}", False, False),
]


# ---- small helpers ----------------------------------------------------------------------------

# Function: metrics_diff
#
# Params:
#     after (Metrics): counters now.
#     before (Metrics): a copy taken earlier.
#
# Returns:
#     Metrics: after - before, field by field, so rates (hit_rate, decode_tps, ...) describe
#     just that span.
#
# Description:
#     Turns cumulative counters into per-turn numbers.
#
# Usage:
#     before = copy.copy(engine.metrics); ...; turn = metrics_diff(engine.metrics, before)
def metrics_diff(after: Metrics, before: Metrics) -> Metrics:
    return Metrics(**{f.name: getattr(after, f.name) - getattr(before, f.name) for f in fields(Metrics)})


# Function: metrics_sum
#
# Params:
#     items (list[Metrics]): per-turn numbers.
#
# Returns:
#     Metrics: the field-by-field sum (totals over all turns).
#
# Description:
#     Rates computed on the sum are overall rates, e.g. total tokens / total decode seconds.
#
# Usage:
#     total = metrics_sum([r["metrics"] for r in results])
def metrics_sum(items: list[Metrics]) -> Metrics:
    total = Metrics()
    for m in items:
        for f in fields(Metrics):
            setattr(total, f.name, getattr(total, f.name) + getattr(m, f.name))
    return total


# Function: free_memory
#
# Params:
#     none
#
# Returns:
#     None
#
# Description:
#     After an engine is closed: runs the garbage collector (the model, runtime and cache
#     reference each other) and empties PyTorch's VRAM and pinned-RAM caches, so the next
#     model gets the same memory the first one had.
#
# Usage:
#     engine.close(); del engine; free_memory()
def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch._C._host_emptyCache()


# Function: variant_spec
#
# Params:
#     variant (str): "model" or "predictor".
#     predictor (str): the predictor spec used by the "predictor" variant.
#
# Returns:
#     (str, str): (predictor spec to load, display label), e.g. ("none", "model only").
#
# Description:
#     Maps the two variants onto predictor specs.
#
# Usage:
#     spec, label = variant_spec("predictor", "combined")
def variant_spec(variant: str, predictor: str) -> tuple[str, str]:
    return ("none", "model only") if variant == "model" else (predictor, f"model + {predictor}")


# ---- the session file -------------------------------------------------------------------------

class Recorder:
    """The recorded session: prompts, /clear points and settings, in order, mirrored to a file."""

    # Function: __init__
    #
    # Params:
    #     path (Path | None): JSONL file to append events to (None = keep in memory only).
    #     events (list[dict] | None): events to start with (when replaying a saved session).
    #
    # Returns:
    #     None
    #
    # Description:
    #     Events are {"type": "prompt", "text", "max_new_tokens", "mode", "system", "tokens",
    #     "interrupted"} or {"type": "clear"}. "tokens" is how many tokens the first run
    #     generated, which caps the replay.
    #
    # Usage:
    #     rec = Recorder(SESSIONS / "20261112-153000.jsonl")
    def __init__(self, path: Path | None, events: list[dict] | None = None):
        self.path = path
        self.events: list[dict] = list(events or [])
        if path is not None and events is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")

    # Function: add
    #
    # Params:
    #     event (dict): one event.
    #
    # Returns:
    #     None
    #
    # Description:
    #     Appends the event in memory and to the file (flushed right away, so a crash keeps it).
    #
    # Usage:
    #     rec.add({"type": "clear"})
    def add(self, event: dict) -> None:
        self.events.append(event)
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")

    # Function: prompts
    #
    # Params:
    #     none
    #
    # Returns:
    #     list[dict]: just the prompt events, in order.
    #
    # Description:
    #     Used for counting and for the report.
    #
    # Usage:
    #     len(rec.prompts())
    def prompts(self) -> list[dict]:
        return [e for e in self.events if e["type"] == "prompt"]

    # Function: load
    #
    # Params:
    #     path (Path): a session file written earlier.
    #
    # Returns:
    #     Recorder: holding that session's events (the file isn't modified).
    #
    # Description:
    #     For --replay.
    #
    # Usage:
    #     rec = Recorder.load(Path("sessions/20261112-153000.jsonl"))
    @classmethod
    def load(cls, path: Path) -> "Recorder":
        lines = path.read_text(encoding="utf-8").splitlines()
        return cls(None, [json.loads(l) for l in lines if l.strip()])


# ---- running prompts --------------------------------------------------------------------------

# Function: run_prompt
#
# Params:
#     session (ChatSession): the loaded variant's conversation.
#     event (dict): a prompt event (text and the settings to use).
#     emit (callable(str)): prints the reply as it streams.
#     cap (int | None): at most this many tokens (the first run's count, when replaying).
#
# Returns:
#     dict: {"reply", "metrics" (this turn only), "interrupted", "tokens"}.
#
# Description:
#     Applies the event's settings, sends the prompt greedily, then waits for every background
#     read to finish (cache.drain) so the next turn starts from the same state whether or not
#     there was a pause before it. The wait isn't counted in the statistics.
#
# Usage:
#     r = run_prompt(session, event, print_piece)
def run_prompt(session: ChatSession, event: dict, emit, cap: int | None = None) -> dict:
    session.mode = event["mode"]
    session.system = event.get("system")
    session.max_new_tokens = min(event["max_new_tokens"], cap) if cap else event["max_new_tokens"]
    session.temperature = 0.0
    metrics = session.engine.metrics
    before = copy.copy(metrics)
    reply = session.send(event["text"], emit)
    turn = metrics_diff(metrics, before)
    session.engine.cache.drain()
    return {"reply": reply, "metrics": turn, "interrupted": session.interrupted, "tokens": turn.tokens}


# Function: load_variant
#
# Params:
#     store (Path): the store directory.
#     spec (str): predictor spec ("none" for the model alone).
#     device (str): "auto", "cuda", ...
#     gpu_gb (float): VRAM for experts.
#     host_gb (float): RAM for experts.
#     page_cache (bool): allow the OS page cache (unfair: off by default).
#     kv_gpu_gb (float | None): VRAM budget for the KV cache (None = no limit).
#
# Returns:
#     Engine: the loaded model.
#
# Description:
#     Both phases call this with the same budgets; only `spec` differs.
#
# Usage:
#     engine = load_variant(store, "combined", "auto", 6.0, 10.0, False)
def load_variant(store: Path, spec: str, device: str, gpu_gb: float, host_gb: float,
                 page_cache: bool, kv_gpu_gb: float | None = None):
    from .generate import Engine

    return Engine(store, device=device, predictor=spec, gpu_expert_gb=gpu_gb,
                  host_expert_gb=host_gb, bypass_page_cache=not page_cache, kv_gpu_gb=kv_gpu_gb)


# Function: plan_budgets
#
# Params:
#     store (Path): the store directory.
#     device (torch.device): where the model runs.
#     gpu_gb (float | None): VRAM for experts (None = from free VRAM, as chat.py does).
#     host_gb (float | None): RAM for experts (None = from free RAM, as chat.py does).
#
# Returns:
#     (float, float): (VRAM GB, RAM GB) for experts, used for BOTH phases.
#
# Description:
#     Fixed once before phase 1 so phase 2 can't end up with a different budget.
#
# Usage:
#     gpu_gb, host_gb = plan_budgets(store, device, None, None)
def plan_budgets(store: Path, device: torch.device, gpu_gb: float | None,
                 host_gb: float | None) -> tuple[float, float]:
    from .model import default_budgets
    from .store import ExpertStore

    s = ExpertStore(store)
    dev_default, host_default = default_budgets(device, s)
    s.close()
    if host_gb is None:
        host_gb = auto_host_gb(store)
    return (gpu_gb if gpu_gb is not None else dev_default,
            host_gb if host_gb is not None else host_default)


# Function: replay
#
# Params:
#     session (ChatSession): the loaded variant.
#     rec (Recorder): the recorded session.
#     C (_Colors): output styling.
#     first (list[dict] | None): the first run's results, to cap lengths and compare progress.
#
# Returns:
#     list[dict]: one result per prompt (see run_prompt), in order. Stops early on Ctrl+C.
#
# Description:
#     Re-applies every event in order: /clear resets the conversation, prompts run with the
#     settings they were recorded with. Prints one progress line per prompt.
#
# Usage:
#     results = replay(session, rec, C, first_results)
def replay(session: ChatSession, rec: Recorder, C: _Colors, first: list[dict] | None = None) -> list[dict]:
    results = []
    prompts = rec.prompts()
    for event in rec.events:
        if event["type"] == "clear":
            session.clear()
            continue
        i = len(results)
        if first is not None and i >= len(first):
            break  # the first run stopped early: only compare what both ran
        cap = first[i]["tokens"] if first else event.get("tokens")
        r = run_prompt(session, event, lambda _: None, cap)
        results.append(r)
        m = r["metrics"]
        line = f"  [{i + 1}/{len(prompts)}] {m.tokens} tok, {m.decode_tps:.1f} tok/s"
        if first:
            same = r["reply"] == first[i]["reply"]
            line += f" (first run {first[i]['metrics'].decode_tps:.1f})  " + \
                    ("identical" if same else C.yellow("OUTPUT DIFFERS"))
        print(line + C.dim(f"   {event['text'][:50]!r}"))
        if r["interrupted"]:
            print(C.yellow("  replay interrupted"))
            break
    return results


# ---- recording (phase 1) ----------------------------------------------------------------------

HELP = """commands:
  /help            show this
  /exit            stop recording and replay your prompts on the other variant
  /discard         quit without replaying
  /list            show the prompts recorded so far
  /clear           start a new conversation (recorded, replayed at the same point)
  /max N           max tokens per reply (recorded with each prompt)
  /mode chat|raw   chat template or plain User/Assistant transcript (recorded)
  /system TEXT     system prompt for chat mode (recorded)
  /stats           this variant's statistics so far
Decoding is greedy (temperature 0) so both variants must produce identical replies.
Ctrl+C stops a reply early; the replay stops at the same length."""


# Function: record
#
# Params:
#     session (ChatSession): the first variant's conversation.
#     rec (Recorder): where prompts are recorded.
#     C (_Colors): output styling.
#     label (str): the first variant's name, for the prompt line.
#
# Returns:
#     (list[dict], bool): the per-prompt results, and whether to replay (False after /discard).
#
# Description:
#     The interactive chat. Each prompt is recorded (with the settings in force and how many
#     tokens the reply had) once its turn finishes. End of input or Ctrl+C at the prompt
#     counts as /exit.
#
# Usage:
#     results, go = record(session, rec, C, "model only")
def record(session: ChatSession, rec: Recorder, C: _Colors, label: str) -> tuple[list[dict], bool]:
    results: list[dict] = []
    while True:
        try:
            text = read_message("\n" + C.cyan("you > "))
        except (EOFError, KeyboardInterrupt):
            print()
            return results, True
        if not text.strip():
            continue
        if text.startswith("/"):
            name, _, arg = text.strip().partition(" ")
            name, arg = name.lower(), arg.strip()
            if name in ("/exit", "/quit", "/q"):
                return results, True
            if name == "/discard":
                return results, False
            if name == "/help":
                print(HELP)
            elif name == "/list":
                for i, e in enumerate(rec.prompts(), 1):
                    print(f"  {i}. {e['text']}")
                print(C.dim(f"({len(rec.prompts())} prompt(s) recorded in {rec.path})"))
            elif name == "/clear":
                session.clear()
                rec.add({"type": "clear"})
                print(C.dim("(new conversation - recorded)"))
            elif name == "/max" and arg.isdigit() and int(arg) > 0:
                session.max_new_tokens = int(arg)
                print(C.dim(f"(max tokens per reply: {arg})"))
            elif name == "/mode" and arg in ("chat", "raw"):
                if arg == "chat" and not session.tokenizer.chat_template:
                    print(C.yellow("this tokenizer has no chat template"))
                else:
                    session.mode = arg
                    print(C.dim(f"(mode: {arg})"))
            elif name == "/system":
                session.system = arg or None
                print(C.dim("(system prompt " + ("set" if arg else "cleared") + ")"))
            elif name == "/stats":
                print(json.dumps(session.engine.metrics.summary(), indent=2))
            else:
                print(f"unknown command or bad value {text!r}; /help lists commands")
            continue
        event = {"type": "prompt", "text": text, "max_new_tokens": session.max_new_tokens,
                 "mode": session.mode, "system": session.system}
        print(C.green(f"{label} > "), end="", flush=True)
        r = run_prompt(session, event, lambda piece: print(piece, end="", flush=True))
        results.append(r)
        rec.add({**event, "tokens": r["tokens"], "interrupted": r["interrupted"]})
        m = r["metrics"]
        note = C.yellow("  [interrupted - replay stops at the same length]") if r["interrupted"] else ""
        print(note + "\n" + C.dim(f"[{m.tokens} tok | {m.decode_tps:.1f} tok/s | expert hit rate "
                                  f"{m.hit_rate:.0%} | recorded #{len(results)}]"))


# ---- the report -------------------------------------------------------------------------------

# Function: table
#
# Params:
#     base (Metrics): the model-only numbers.
#     pred (Metrics): the model + predictor numbers.
#     labels ((str, str)): column names for (base, pred).
#     C (_Colors): output styling.
#
# Returns:
#     str: one row per ROWS entry with a difference column
#         diff = (predictor - model only) / model only * 100%
#     green when the predictor is better, yellow when worse; "-" for predictor-only rows on
#     the model-only side.
#
# Description:
#     Used for the totals.
#
# Usage:
#     print(table(base_total, pred_total, ("model only", "model + combined"), C))
def table(base: Metrics, pred: Metrics, labels: tuple[str, str], C: _Colors) -> str:
    w = 30
    lines = [C.dim(f"  {'':{w}s}{labels[0]:>18s}{labels[1]:>22s}{'difference':>12s}")]
    for label, value, fmt, higher, pred_only in ROWS:
        b_cell = "-" if pred_only else fmt.format(value(base))
        p_cell = fmt.format(value(pred))
        vb, vp = value(base), value(pred)
        diff = ""
        if not pred_only and vb:
            pct = (vp - vb) / vb * 100  # (predictor - model only) / model only
            diff = f"{pct:+.1f}%"
            if higher is not None and abs(pct) >= 0.05:
                diff = (C.green if (pct > 0) == higher else C.yellow)(f"{diff:>12s}")
        width = 0 if "\033" in diff else 12
        lines.append(f"  {label:{w}s}{b_cell:>18s}{p_cell:>22s}{diff:>{width}s}")
    return "\n".join(lines)


# Function: report
#
# Params:
#     rec (Recorder): the session (for the prompt texts).
#     base (list[dict]): model-only results, one per prompt.
#     pred (list[dict]): model + predictor results, one per prompt.
#     labels ((str, str)): names for (base, pred).
#     first (str): label of the variant that ran first.
#     C (_Colors): output styling.
#
# Returns:
#     dict: the totals and verdict (also printed), for the results file.
#
# Description:
#     Prints a per-prompt table (tok/s for both and the speedup = predictor tok/s / model-only
#     tok/s, hit rates, whether the replies matched), then the totals table and a verdict.
#     Only prompts that ran on both variants are compared.
#
# Usage:
#     summary = report(rec, base_results, pred_results, labels, "model only", C)
def report(rec: Recorder, base: list[dict], pred: list[dict], labels: tuple[str, str],
           first: str, C: _Colors) -> dict:
    n = min(len(base), len(pred))
    prompts = rec.prompts()[:n]
    print(C.bold(f"\nComparison over {n} prompt(s)") + C.dim(f"  ({first} ran first)"))
    print(C.dim(f"  {'#':>3s} {'prompt':32s} {'tokens':>7s} {'tok/s':>14s} {'speedup':>8s} "
                f"{'hit rate':>11s}  output"))
    identical = 0
    for i in range(n):
        mb, mp = base[i]["metrics"], pred[i]["metrics"]
        same = base[i]["reply"] == pred[i]["reply"]
        identical += same
        speed = mp.decode_tps / mb.decode_tps if mb.decode_tps else 0.0
        text = prompts[i]["text"].replace("\n", " ")
        text = text if len(text) <= 32 else text[:29] + "..."
        print(f"  {i + 1:>3d} {text:32s} {mp.tokens:>7d} {mb.decode_tps:>6.1f}/{mp.decode_tps:<6.1f} "
              f"{speed:>7.2f}x {mb.hit_rate:>4.0%}/{mp.hit_rate:<5.0%}  "
              + ("same" if same else C.yellow("DIFFERENT")))
    tb = metrics_sum([r["metrics"] for r in base[:n]])
    tp = metrics_sum([r["metrics"] for r in pred[:n]])
    print(C.dim(f"  (tok/s and hit rate columns: {labels[0]} / {labels[1]})"))
    print(C.bold("\nTotals:"))
    print(table(tb, tp, labels, C))
    speedup = tp.decode_tps / tb.decode_tps if tb.decode_tps else 0.0
    verdict = ("faster" if speedup > 1.02 else "slower" if speedup < 0.98 else "about the same")
    color = C.green if verdict == "faster" else C.yellow if verdict == "slower" else (lambda s: s)
    print(f"\n  outputs identical: {identical}/{n}"
          + ("" if identical == n else C.yellow("  <- prefetching must not change output: please report")))
    print(f"  {labels[1]} decodes at {speedup:.2f}x the speed of {labels[0]} " + color(f"({verdict})"))
    return {"prompts": n, "identical": identical, "speedup": round(speedup, 4), "verdict": verdict,
            "totals": {labels[0]: tb.summary(), labels[1]: tp.summary()}}


# Function: save_results
#
# Params:
#     path (Path): where to write the JSON.
#     store (Path): the store used.
#     rec (Recorder): the session.
#     runs (dict): label -> list of results.
#     summary (dict): from report().
#
# Returns:
#     None
#
# Description:
#     Writes every prompt with both variants' statistics and replies, plus the totals.
#
# Usage:
#     save_results(rec.path.with_suffix(".results.json"), store, rec, runs, summary)
def save_results(path: Path, store: Path, rec: Recorder, runs: dict, summary: dict) -> None:
    turns = []
    for i, e in enumerate(rec.prompts()):
        row = {"prompt": e["text"]}
        for label, results in runs.items():
            if i < len(results):
                row[label] = {**results[i]["metrics"].summary(), "reply": results[i]["reply"]}
        turns.append(row)
    path.write_text(json.dumps({"store": str(store), "session": str(rec.path), "summary": summary,
                                "turns": turns}, indent=2), encoding="utf-8")


# ---- main -------------------------------------------------------------------------------------

# Function: choose_first
#
# Params:
#     predictor (str): the predictor spec, for the menu text.
#
# Returns:
#     str | None: "model" or "predictor", or None if the user quits.
#
# Description:
#     Asks which variant to chat with first (Enter = model only).
#
# Usage:
#     first = choose_first("combined")
def choose_first(predictor: str) -> str | None:
    print("\nWhich variant do you want to chat with first? The other replays your prompts afterwards.")
    print(f"  1) model only (no prefetch prediction)\n  2) model + {predictor}")
    while True:
        try:
            ans = input("Choose [1/2, Enter = 1, q = quit]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if ans in ("", "1"):
            return "model"
        if ans == "2":
            return "predictor"
        if ans in ("q", "quit"):
            return None


# Function: main
#
# Params:
#     argv (list[str] | None): command-line arguments (None = sys.argv[1:]).
#
# Returns:
#     None
#
# Description:
#     Picks the model and the first variant, fixes the budgets, records a chat (or loads
#     --replay), unloads, replays on the other variant, and prints and saves the comparison.
#
# Usage:
#     python compare.py
#     python compare.py --store D:/store/qwen15moe --first predictor --predictor lookahead
#     python compare.py --replay sessions/20261112-153000.jsonl --store D:/store/qwen15moe
def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="compare", description="Chat with one variant, then replay the "
                                                            "same prompts on the other and compare.")
    p.add_argument("--store", help="store or checkpoint directory (skips the drive search)")
    p.add_argument("--root", action="append", help="search only here (repeatable); default: all drives")
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--list", action="store_true", help="list MoE models found and exit")
    p.add_argument("--first", choices=["model", "predictor"], help="variant to run first (default: ask)")
    p.add_argument("--predictor", default="combined", help="predictor for the 'predictor' variant")
    p.add_argument("--replay", help="a saved session file: run it on both variants, no typing")
    p.add_argument("--gpu-gb", type=float, help="VRAM for experts (same for both variants)")
    p.add_argument("--host-gb", type=float, help="RAM for experts (same for both variants)")
    p.add_argument("--kv-gpu-gb", type=float, help="VRAM for the KV cache (same for both; default: no limit)")
    p.add_argument("--device", default="auto")
    p.add_argument("--mode", choices=["auto", "chat", "raw"], default="auto")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--system", help="system prompt (chat mode)")
    p.add_argument("--page-cache", action="store_true", help="allow the OS page cache (unfair)")
    p.add_argument("-y", "--yes", action="store_true", help="convert without asking")
    args = p.parse_args(argv)
    C = _Colors(sys.stdout.isatty())

    picked = select_model(args, C)
    if picked is None:
        return
    found, store = picked
    first = args.first or ("model" if args.replay else choose_first(args.predictor))
    if first is None:
        return
    second = "predictor" if first == "model" else "model"

    from .device import describe, pick_device

    device = pick_device(args.device)
    gpu_gb, host_gb = plan_budgets(store, device, args.gpu_gb, args.host_gb)
    names = [store.name, found.source or "", str(found.path)]
    spec1, label1 = variant_spec(first, args.predictor)
    spec2, label2 = variant_spec(second, args.predictor)
    budget = (f"{gpu_gb:.1f} GB VRAM + {host_gb:.1f} GB RAM for experts, "
              + ("" if args.kv_gpu_gb is None else f"{args.kv_gpu_gb} GB VRAM for KV, ") + "page cache "
              + ("ON (unfair)" if args.page_cache else "bypassed"))

    # ---- phase 1
    if args.replay:
        rec = Recorder.load(Path(args.replay))
        rec.path = Path(args.replay)
        if not rec.prompts():
            sys.exit(f"{args.replay} has no prompts")
    else:
        rec = Recorder(SESSIONS / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    print(C.dim(f"loading {store.name} as '{label1}' ({budget}) ..."))
    engine = load_variant(store, spec1, str(device), gpu_gb, host_gb, args.page_cache, args.kv_gpu_gb)
    mode = guess_mode(names, engine.tokenizer) if args.mode == "auto" else args.mode
    session = ChatSession(engine, mode, args.max_new_tokens, 0.0, args.system)
    try:
        if args.replay:
            print(C.bold(f"\nPhase 1: '{label1}' runs {len(rec.prompts())} recorded prompt(s)"))
            results1, go = replay(session, rec, C), True
        else:
            print(f"{C.bold(store.name)} on {describe(engine.device)} | chatting with " + C.bold(label1)
                  + C.dim(f" | mode {mode} | greedy\nprompts are recorded to {rec.path}; /exit replays "
                          f"them on '{label2}', /discard quits, /help for commands"))
            results1, go = record(session, rec, C, label1)
    finally:
        engine.close()
        del engine, session
        free_memory()
    if not go or not results1:
        if not args.replay and not results1 and rec.path.exists():
            rec.path.unlink()  # don't leave empty session files behind
        print(C.dim("nothing to replay." if go else f"discarded; no replay. (prompts kept in {rec.path})"
                    if results1 else "discarded; no replay."))
        return

    # ---- phase 2
    print(C.bold(f"\nPhase 2: replaying {len(results1)} prompt(s) on '{label2}'")
          + C.dim(f" (same budgets: {budget}; Ctrl+C stops)"))
    engine = load_variant(store, spec2, str(device), gpu_gb, host_gb, args.page_cache, args.kv_gpu_gb)
    session = ChatSession(engine, mode, args.max_new_tokens, 0.0, args.system)
    try:
        results2 = replay(session, rec, C, results1)
    finally:
        engine.close()
        del engine, session
        free_memory()

    runs = {label1: results1, label2: results2}
    base_label, pred_label = variant_spec("model", args.predictor)[1], variant_spec("predictor", args.predictor)[1]
    summary = report(rec, runs[base_label], runs[pred_label], (base_label, pred_label), label1, C)
    out = rec.path.with_suffix(".results.json")
    save_results(out, store, rec, runs, summary)
    print(C.dim(f"\nsaved: prompts {rec.path}\n       results {out}\n"
                f"rerun later: python compare.py --store {store} --replay {rec.path}"))


if __name__ == "__main__":
    main()
