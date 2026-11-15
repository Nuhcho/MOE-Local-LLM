"""Chat with one variant of a model, then replay your exact prompts on the other and compare.

  python compare.py                             # pick a model and which variant goes first
  python compare.py --store D:/store/qwen15moe --first model --predictor combined
  python compare.py --store D:/store/qwen15moe --replay sessions/<time>.jsonl
  python compare.py --help

Variants: "model only" (no prefetch prediction) vs "model + <predictor>".
Same as `python main.py compare`. See moeprefetch/compare.py.
"""

from moeprefetch.compare import main

if __name__ == "__main__":
    main()
