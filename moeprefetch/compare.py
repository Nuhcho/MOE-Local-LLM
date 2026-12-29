"""Record-and-replay comparison: chat with one variant, then replay your exact prompts on the other.

  python compare.py                             # pick a model and which variant to chat with first
  python compare.py --store D:/store/qwen15moe --first model --predictor combined
  python compare.py --replay sessions/20261112-153000.jsonl   # rerun a saved session on both

Variants:  "model"     = the model alone (no prefetch prediction, predictor "none")
           "predictor" = the model + a prefetch predictor (default: plain lookahead)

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
from .predictors import DEFAULT_PREDICTOR

SESSIONS = Path(__file__).resolve().parents[1] / "sessions"

# Label, value, format, whether higher is better (None = neutral), only for the predictor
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

# What was counted between two moments
def metrics_diff(after: Metrics, before: Metrics) -> Metrics:
    return Metrics(**{field.name: getattr(after, field.name) - getattr(before, field.name)
                      for field in fields(Metrics)})


# Several turns added up. Its rates are overall rates.
def metrics_sum(items: list[Metrics]) -> Metrics:
    total = Metrics()
    for metrics in items:
        for field in fields(Metrics):
            setattr(total, field.name, getattr(total, field.name) + getattr(metrics, field.name))
    return total


# Give memory back after closing an engine. The model, runtime and cache reference each other, so
# only the garbage collector frees them.
def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch._C._host_emptyCache()


# Predictor and label of a variant
def variant_spec(variant: str, predictor: str) -> tuple[str, str]:
    return ("none", "model only") if variant == "model" else (predictor, f"model + {predictor.partition(':')[0]}")


# ---- the session file -------------------------------------------------------------------------

# The recorded prompts, /clear points and settings, in order. Also written to a file.
class Recorder:
    def __init__(self, path: Path | None, events: list[dict] | None = None):
        self.path = path
        self.events: list[dict] = list(events or [])
        if path is not None and events is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")

    # Written right away, so a crash keeps it
    def add(self, event: dict) -> None:
        self.events.append(event)
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as file:
                file.write(json.dumps(event) + "\n")

    def prompts(self) -> list[dict]:
        return [event for event in self.events if event["type"] == "prompt"]

    # For --replay
    @classmethod
    def load(cls, path: Path) -> "Recorder":
        lines = path.read_text(encoding="utf-8").splitlines()
        return cls(None, [json.loads(line) for line in lines if line.strip()])


# ---- running prompts --------------------------------------------------------------------------

# Run one recorded prompt with its settings. Waits for background reads at the end, so a pause before
# the next prompt makes no difference.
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


# Load the model with one predictor. Both variants get the same budgets.
def load_variant(store: Path, predictor: str, device: str, gpu_gb: float, host_gb: float,
                 page_cache: bool, kv_gpu_gb: float | None = None):
    from .generate import Engine

    return Engine(store, device=device, predictor=predictor, gpu_expert_gb=gpu_gb,
                  host_expert_gb=host_gb, bypass_page_cache=not page_cache, kv_gpu_gb=kv_gpu_gb)


# Choose the budgets once, so both variants get the same
def plan_budgets(store: Path, device: torch.device, gpu_gb: float | None,
                 host_gb: float | None) -> tuple[float, float]:
    from .model import default_budgets
    from .store import ExpertStore

    expert_store = ExpertStore(store)
    gpu_default, host_default = default_budgets(device, expert_store)
    expert_store.close()
    if host_gb is None:
        host_gb = auto_host_gb(store)
    return (gpu_gb if gpu_gb is not None else gpu_default,
            host_gb if host_gb is not None else host_default)


# Run the recorded events again, with one line of output per prompt
def replay(session: ChatSession, recorder: Recorder, C: _Colors, first: list[dict] | None = None) -> list[dict]:
    results = []
    prompts = recorder.prompts()
    for event in recorder.events:
        if event["type"] == "clear":
            session.clear()
            continue
        index = len(results)
        if first is not None and index >= len(first):
            break  # the first run stopped early

        cap = first[index]["tokens"] if first else event.get("tokens")
        result = run_prompt(session, event, lambda _: None, cap)
        results.append(result)
        metrics = result["metrics"]

        # Progress
        line = f"  [{index + 1}/{len(prompts)}] {metrics.tokens} tok, {metrics.decode_tps:.1f} tok/s"
        if first:
            identical = result["reply"] == first[index]["reply"]
            line += f" (first run {first[index]['metrics'].decode_tps:.1f})  " + \
                    ("identical" if identical else C.yellow("OUTPUT DIFFERS"))
        print(line + C.dim(f"   {event['text'][:50]!r}"))
        if result["interrupted"]:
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


# Phase 1: chat and record every prompt. Returns the results and whether to replay them.
def record(session: ChatSession, recorder: Recorder, C: _Colors, label: str) -> tuple[list[dict], bool]:
    results: list[dict] = []
    while True:
        try:
            text = read_message("\n" + C.cyan("you > "))
        except (EOFError, KeyboardInterrupt):
            print()
            return results, True
        if not text.strip():
            continue

        # Commands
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
                for number, recorded in enumerate(recorder.prompts(), 1):
                    print(f"  {number}. {recorded['text']}")
                print(C.dim(f"({len(recorder.prompts())} prompt(s) recorded in {recorder.path})"))
            elif name == "/clear":
                session.clear()
                recorder.add({"type": "clear"})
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

        # Prompt
        event = {"type": "prompt", "text": text, "max_new_tokens": session.max_new_tokens,
                 "mode": session.mode, "system": session.system}
        print(C.green(f"{label} > "), end="", flush=True)
        result = run_prompt(session, event, lambda piece: print(piece, end="", flush=True))
        results.append(result)
        recorder.add({**event, "tokens": result["tokens"], "interrupted": result["interrupted"]})
        metrics = result["metrics"]
        note = C.yellow("  [interrupted - replay stops at the same length]") if result["interrupted"] else ""
        print(note + "\n" + C.dim(f"[{metrics.tokens} tok | {metrics.decode_tps:.1f} tok/s | expert hit rate "
                                  f"{metrics.hit_rate:.0%} | recorded #{len(results)}]"))


# ---- the report -------------------------------------------------------------------------------

# The totals of both variants side by side
def table(base: Metrics, pred: Metrics, labels: tuple[str, str], C: _Colors) -> str:
    label_width = 30
    lines = [C.dim(f"  {'':{label_width}s}{labels[0]:>18s}{labels[1]:>22s}{'difference':>12s}")]
    for label, value, number_format, higher, predictor_only in ROWS:
        base_cell = "-" if predictor_only else number_format.format(value(base))
        pred_cell = number_format.format(value(pred))
        base_value, pred_value = value(base), value(pred)

        # Difference, green when it's better
        diff = ""
        if not predictor_only and base_value:
            percent = (pred_value - base_value) / base_value * 100
            diff = f"{percent:+.1f}%"
            if higher is not None and abs(percent) >= 0.05:
                diff = (C.green if (percent > 0) == higher else C.yellow)(f"{diff:>12s}")
        width = 0 if "\033" in diff else 12  # color codes would count as width
        lines.append(f"  {label:{label_width}s}{base_cell:>18s}{pred_cell:>22s}{diff:>{width}s}")
    return "\n".join(lines)


# Compare the prompts that ran on both variants: one line each, then the totals
def report(recorder: Recorder, base: list[dict], pred: list[dict], labels: tuple[str, str],
           first: str, C: _Colors) -> dict:
    count = min(len(base), len(pred))
    prompts = recorder.prompts()[:count]

    # Per prompt
    print(C.bold(f"\nComparison over {count} prompt(s)") + C.dim(f"  ({first} ran first)"))
    print(C.dim(f"  {'#':>3s} {'prompt':32s} {'tokens':>7s} {'tok/s':>14s} {'speedup':>8s} "
                f"{'hit rate':>11s}  output"))
    identical = 0
    for index in range(count):
        base_metrics, pred_metrics = base[index]["metrics"], pred[index]["metrics"]
        is_same = base[index]["reply"] == pred[index]["reply"]
        identical += is_same
        ratio = pred_metrics.decode_tps / base_metrics.decode_tps if base_metrics.decode_tps else 0.0
        text = prompts[index]["text"].replace("\n", " ")
        text = text if len(text) <= 32 else text[:29] + "..."
        print(f"  {index + 1:>3d} {text:32s} {pred_metrics.tokens:>7d} "
              f"{base_metrics.decode_tps:>6.1f}/{pred_metrics.decode_tps:<6.1f} {ratio:>7.2f}x "
              f"{base_metrics.hit_rate:>4.0%}/{pred_metrics.hit_rate:<5.0%}  "
              + ("same" if is_same else C.yellow("DIFFERENT")))

    # Totals
    base_total = metrics_sum([result["metrics"] for result in base[:count]])
    pred_total = metrics_sum([result["metrics"] for result in pred[:count]])
    print(C.dim(f"  (tok/s and hit rate columns: {labels[0]} / {labels[1]})"))
    print(C.bold("\nTotals:"))
    print(table(base_total, pred_total, labels, C))
    speedup = pred_total.decode_tps / base_total.decode_tps if base_total.decode_tps else 0.0
    verdict = ("faster" if speedup > 1.02 else "slower" if speedup < 0.98 else "about the same")
    if verdict == "faster":
        color = C.green
    elif verdict == "slower":
        color = C.yellow
    else:
        color = str
    print(f"\n  outputs identical: {identical}/{count}"
          + ("" if identical == count else C.yellow("  <- prefetching must not change output: please report")))
    print(f"  {labels[1]} decodes at {speedup:.2f}x the speed of {labels[0]} " + color(f"({verdict})"))
    return {"prompts": count, "identical": identical, "speedup": round(speedup, 4), "verdict": verdict,
            "totals": {labels[0]: base_total.summary(), labels[1]: pred_total.summary()}}


# Write every prompt with both variants' numbers and replies
def save_results(path: Path, store: Path, recorder: Recorder, runs: dict, summary: dict) -> None:
    turns = []
    for index, event in enumerate(recorder.prompts()):
        row = {"prompt": event["text"]}
        for label, results in runs.items():
            if index < len(results):
                row[label] = {**results[index]["metrics"].summary(), "reply": results[index]["reply"]}
        turns.append(row)
    path.write_text(json.dumps({"store": str(store), "session": str(recorder.path), "summary": summary,
                                "turns": turns}, indent=2), encoding="utf-8")


# ---- main -------------------------------------------------------------------------------------

# Ask which variant to chat with first
def choose_first(predictor: str) -> str | None:
    print("\nWhich variant do you want to chat with first? The other replays your prompts afterwards.")
    print(f"  1) model only (no prefetch prediction)\n  2) model + {predictor}")
    while True:
        try:
            answer = input("Choose [1/2, Enter = 1, q = quit]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if answer in ("", "1"):
            return "model"
        if answer == "2":
            return "predictor"
        if answer in ("q", "quit"):
            return None


# Pick a model, record a chat, replay it on the other variant and compare
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="compare", description="Chat with one variant, then replay the "
                                                            "same prompts on the other and compare.")
    parser.add_argument("--store", help="store or checkpoint directory (skips the drive search)")
    parser.add_argument("--root", action="append", help="search only here (repeatable); default: all drives")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--list", action="store_true", help="list MoE models found and exit")
    parser.add_argument("--first", choices=["model", "predictor"], help="variant to run first (default: ask)")
    parser.add_argument("--predictor", default=DEFAULT_PREDICTOR, help="predictor for the 'predictor' variant")
    parser.add_argument("--replay", help="a saved session file: run it on both variants, no typing")
    parser.add_argument("--gpu-gb", type=float, help="VRAM for experts (same for both variants)")
    parser.add_argument("--host-gb", type=float, help="RAM for experts (same for both variants)")
    parser.add_argument("--kv-gpu-gb", type=float, help="VRAM for the KV cache (same for both; default: no limit)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mode", choices=["auto", "chat", "raw"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--system", help="system prompt (chat mode)")
    parser.add_argument("--page-cache", action="store_true", help="allow the OS page cache (unfair)")
    parser.add_argument("-y", "--yes", action="store_true", help="convert without asking")
    args = parser.parse_args(argv)
    C = _Colors(sys.stdout.isatty())

    # Model and which variant goes first
    picked = select_model(args, C)
    if picked is None:
        return
    found, store = picked
    first = args.first or ("model" if args.replay else choose_first(args.predictor))
    if first is None:
        return
    second = "predictor" if first == "model" else "model"

    from .device import describe, pick_device

    # Same budgets for both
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
        recorder = Recorder.load(Path(args.replay))
        recorder.path = Path(args.replay)
        if not recorder.prompts():
            sys.exit(f"{args.replay} has no prompts")
    else:
        recorder = Recorder(SESSIONS / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    print(C.dim(f"loading {store.name} as '{label1}' ({budget}) ..."))
    engine = load_variant(store, spec1, str(device), gpu_gb, host_gb, args.page_cache, args.kv_gpu_gb)
    mode = guess_mode(names, engine.tokenizer) if args.mode == "auto" else args.mode
    session = ChatSession(engine, mode, args.max_new_tokens, 0.0, args.system)
    try:
        if args.replay:
            print(C.bold(f"\nPhase 1: '{label1}' runs {len(recorder.prompts())} recorded prompt(s)"))
            results1, wants_replay = replay(session, recorder, C), True
        else:
            print(f"{C.bold(store.name)} on {describe(engine.device)} | chatting with " + C.bold(label1)
                  + C.dim(f" | mode {mode} | greedy\nprompts are recorded to {recorder.path}; /exit replays "
                          f"them on '{label2}', /discard quits, /help for commands"))
            results1, wants_replay = record(session, recorder, C, label1)
    finally:
        engine.close()
        del engine, session
        free_memory()
    if not wants_replay or not results1:
        if not args.replay and not results1 and recorder.path.exists():
            recorder.path.unlink()  # don't leave empty session files behind
        print(C.dim("nothing to replay." if wants_replay else f"discarded; no replay. (prompts kept in {recorder.path})"
                    if results1 else "discarded; no replay."))
        return

    # ---- phase 2
    print(C.bold(f"\nPhase 2: replaying {len(results1)} prompt(s) on '{label2}'")
          + C.dim(f" (same budgets: {budget}; Ctrl+C stops)"))
    engine = load_variant(store, spec2, str(device), gpu_gb, host_gb, args.page_cache, args.kv_gpu_gb)
    session = ChatSession(engine, mode, args.max_new_tokens, 0.0, args.system)
    try:
        results2 = replay(session, recorder, C, results1)
    finally:
        engine.close()
        del engine, session
        free_memory()

    runs = {label1: results1, label2: results2}
    base_label = variant_spec("model", args.predictor)[1]
    pred_label = variant_spec("predictor", args.predictor)[1]
    summary = report(recorder, runs[base_label], runs[pred_label], (base_label, pred_label), label1, C)
    out = recorder.path.with_suffix(".results.json")
    save_results(out, store, recorder, runs, summary)
    print(C.dim(f"\nsaved: prompts {recorder.path}\n       results {out}\n"
                f"rerun later: python compare.py --store {store} --replay {recorder.path}"))


if __name__ == "__main__":
    main()
