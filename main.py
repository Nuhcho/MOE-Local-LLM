"""moeprefetch command line.

  python main.py convert ibm-granite/granite-3.1-1b-a400m-instruct --out store/granite
  python main.py generate --store store/granite -p "Write a quicksort in Python" --predictor combined
  python main.py bench --store store/granite
"""

from __future__ import annotations

import argparse
import json
import sys


# Function: cmd_convert
#
# Params:
#     args (argparse.Namespace): parsed `convert` options (source, out, dtype).
#
# Returns:
#     None
#
# Description:
#     Packs a Hugging Face checkpoint into an expert store (see moeprefetch.convert.convert).
#
# Usage:
#     python main.py convert <hf-repo-or-dir> --out store/<name> [--dtype bfloat16]
def cmd_convert(args) -> None:
    from moeprefetch.convert import convert

    print(f"converting {args.source} -> {args.out}")
    convert(args.source, args.out, dtype=args.dtype)


# Function: cmd_generate
#
# Params:
#     args (argparse.Namespace): parsed `generate` options.
#
# Returns:
#     None
#
# Description:
#     Loads the store, prints the device and slot counts to stderr, streams the generated
#     text to stdout, and with --stats prints the metrics as JSON to stderr.
#
# Usage:
#     python main.py generate --store store/granite --predictor combined --gpu-expert-gb 3 \
#         --stats -p "Write a quicksort in Python"
def cmd_generate(args) -> None:
    from moeprefetch.device import describe
    from moeprefetch.generate import Engine

    engine = Engine(args.store, device=args.device, predictor=args.predictor,
                    gpu_expert_gb=args.gpu_expert_gb, host_expert_gb=args.host_expert_gb,
                    workers=args.workers)
    cache = engine.cache
    print(f"[{describe(engine.device)}] expert slots: device={cache.device_slots} "
          f"host={cache.host_slots} of {len(cache.layout.moe_layers) * cache.layout.num_experts}, "
          f"predictor={args.predictor}", file=sys.stderr)
    engine.generate(args.prompt, args.max_new_tokens, args.temperature, chat=not args.no_chat, stream=True)
    if args.stats:
        print(json.dumps(engine.metrics.summary(), indent=2), file=sys.stderr)
    engine.close()


# Function: main
#
# Params:
#     argv (list[str] | None): command-line arguments (None = sys.argv[1:]).
#
# Returns:
#     None
#
# Description:
#     Dispatches to the `convert`, `generate`, `bench`, `chat` or `compare` subcommand. The
#     last three are handed to bench.run_bench.main / moeprefetch.chat.main /
#     moeprefetch.compare.main, which have their own parsers.
#
# Usage:
#     python main.py <convert|generate|bench|chat|compare> --help
#     main(["generate", "--store", "store/granite", "-p", "hi"])   # from Python
def main(argv=None) -> None:
    from moeprefetch.predictors import PREDICTORS

    p = argparse.ArgumentParser(prog="moeprefetch")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert", help="pack a Hugging Face MoE checkpoint into an expert store")
    c.add_argument("source", help="Hugging Face repo id or local checkpoint directory")
    c.add_argument("--out", required=True)
    c.add_argument("--dtype", choices=["bfloat16", "float16", "float32"])
    c.set_defaults(fn=cmd_convert)

    g = sub.add_parser("generate", help="generate text with offloaded experts")
    g.add_argument("--store", required=True)
    g.add_argument("-p", "--prompt", required=True)
    g.add_argument("--predictor", default="combined",
                   help=f"one of {sorted(PREDICTORS)}, optionally with params: lookahead:extra=0,min_prob=0.05")
    g.add_argument("--gpu-expert-gb", type=float, help="device memory for cached experts")
    g.add_argument("--host-expert-gb", type=float, help="system RAM for cached experts")
    g.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    g.add_argument("--workers", type=int, default=4, help="disk reader threads")
    g.add_argument("--max-new-tokens", type=int, default=256)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--no-chat", action="store_true", help="don't apply the chat template")
    g.add_argument("--stats", action="store_true", help="print cache statistics")
    g.set_defaults(fn=cmd_generate)

    sub.add_parser("bench", help="compare predictors and memory budgets (see bench --help)")
    sub.add_parser("chat", help="chat in the terminal; finds MoE models on your drives (see chat --help)")
    sub.add_parser("compare", help="chat with one variant, replay the prompts on the other, compare")

    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["bench"]:  # bench has its own parser; REMAINDER can't capture leading --flags
        from bench.run_bench import main as bench_main

        return bench_main(argv[1:])
    if argv[:1] == ["chat"]:  # chat has its own parser too
        from moeprefetch.chat import main as chat_main

        return chat_main(argv[1:])
    if argv[:1] == ["compare"]:  # and so does compare
        from moeprefetch.compare import main as compare_main

        return compare_main(argv[1:])
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
