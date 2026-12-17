"""Interactive terminal chat with an offloaded MoE model.

  python chat.py                              # find MoE models on your drives, pick one, chat
  python chat.py --store D:/store/qwen15moe   # skip the search
  python chat.py --list                       # just show what was found

The model is loaded once; then type messages until /exit. Type /help in the chat for commands.
Base (non-chat) models get a plain "User: / Assistant:" transcript instead of a chat template,
because base models don't follow chat templates (they loop on the system prompt).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import string
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .adapters import ADAPTERS

SKIP_DIRS = {"windows", "program files", "program files (x86)", "programdata", "$recycle.bin",
             "system volume information", "appdata", "node_modules", "site-packages", "__pycache__",
             "venv", "steamapps", "recovery", "perflogs"}
RAW_HEADER = "The following is a conversation between a helpful AI assistant and a user.\n\n"
# Raw mode stops when the model starts a new speaker line. Base models learned several
# transcript styles (User/Assistant, Human/Assistant), so any of them ends the reply.
RAW_STOPS = ("\nUser:", "\nUSER:", "\nuser:", "\nHuman:", "\nHUMAN:", "\nhuman:",
             "\nAssistant:", "\nASSISTANT:", "\nassistant:")
CHAT_HINT = re.compile(r"chat|instruct|-it\b|_it\b|sft|dpo|rlhf", re.I)
END_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "</s>", "<|end|>")


@dataclass
class Found:
    """One model directory found on disk."""

    path: Path
    kind: str  # "store" (ready to chat) | "checkpoint" (needs `convert`) | "unsupported"
    model_type: str
    size_gb: float
    experts: str  # e.g. "60 experts, top 4"
    source: str | None = None  # stores: the checkpoint it was converted from, if known
    quant: str | None = None  # stores: "nf4" if the experts are quantized


class _Colors:
    """ANSI colors, switched off when output isn't a terminal."""

    # Function: __init__
    # Params:
    #     enabled (bool): use colors.
    # Returns:
    #     None
    # Description:
    #     On Windows, os.system("") switches the console into ANSI mode.
    # Usage:
    #     C = _Colors(sys.stdout.isatty()); print(C.dim("..."))
    def __init__(self, enabled: bool):
        self.enabled = enabled
        if enabled and os.name == "nt":
            os.system("")

    # Function: _wrap
    # Params:
    #     code (str): ANSI color code.
    #     text (str): text to color.
    # Returns:
    #     str: colored text (or the text unchanged when colors are off).
    # Description:
    #     Shared helper for the color methods below.
    # Usage:
    #     internal
    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    # Function: dim
    # Params:
    #     text (str): text to style.
    # Returns:
    #     str: dimmed text.
    # Description:
    #     Used for status lines and statistics.
    # Usage:
    #     print(C.dim("(new conversation)"))
    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    # Function: cyan
    # Params:
    #     text (str): text to color.
    # Returns:
    #     str: cyan text.
    # Description:
    #     Used for the user prompt.
    # Usage:
    #     C.cyan("you")
    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    # Function: green
    # Params:
    #     text (str): text to color.
    # Returns:
    #     str: green text.
    # Description:
    #     Used for the assistant label.
    # Usage:
    #     C.green("assistant")
    def green(self, text: str) -> str:
        return self._wrap("32", text)

    # Function: yellow
    # Params:
    #     text (str): text to color.
    # Returns:
    #     str: yellow text.
    # Description:
    #     Used for warnings and notices.
    # Usage:
    #     C.yellow("interrupted")
    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    # Function: bold
    # Params:
    #     text (str): text to style.
    # Returns:
    #     str: bold text.
    # Description:
    #     Used for headings.
    # Usage:
    #     C.bold("Models found")
    def bold(self, text: str) -> str:
        return self._wrap("1", text)


# ---- finding models ---------------------------------------------------------------------------

# Function: _read_json
# Params:
#     path (Path): a JSON file.
# Returns:
#     dict: its contents, or {} if it can't be read.
# Description:
#     Tolerant JSON loader for scanning arbitrary folders.
# Usage:
#     cfg = _read_json(d / "config.json")
def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# Function: _expert_info
# Params:
#     cfg (dict): a Hugging Face config.json.
# Returns:
#     (int | None, int | None): (experts per layer, experts per token), None if not MoE.
# Description:
#     Looks at the top level and at a nested text_config (multimodal models).
# Usage:
#     n_exp, top_k = _expert_info(cfg)
def _expert_info(cfg: dict) -> tuple[int | None, int | None]:
    for c in (cfg, cfg.get("text_config") or {}):
        n = c.get("num_experts") or c.get("num_local_experts") or c.get("n_routed_experts")
        if n:
            return n, c.get("num_experts_per_tok")
    return None, None


# Function: _dir_size_gb
# Params:
#     d (Path): a directory.
#     pattern (str): glob for the files to count.
# Returns:
#     float: total size of the matching files in GiB.
# Description:
#     Used to show model sizes and check free space before converting.
# Usage:
#     _dir_size_gb(path, "*.safetensors")
def _dir_size_gb(d: Path, pattern: str) -> float:
    total = 0
    for f in d.glob(pattern):
        try:
            total += f.stat().st_size
        except OSError:
            pass
    return total / 2**30


# Function: classify
# Params:
#     d (Path): a directory.
#     names (set[str]): the names of the files in it.
# Returns:
#     Found | None: what kind of model the directory holds, or None if it isn't an MoE model.
# Description:
#     store       = index.json + experts.bin + config.json (made by `convert`, ready to chat;
#                   `quant` is read from index.json)
#     checkpoint  = config.json + *.safetensors of a supported MoE architecture
#     unsupported = an MoE checkpoint whose architecture has no adapter yet
#     Dense models (no experts in config.json) are ignored.
# Usage:
#     f = classify(path, {e.name for e in os.scandir(path)})
def classify(d: Path, names: set[str]) -> Found | None:
    if "config.json" not in names:
        return None
    if "index.json" in names and "experts.bin" in names:
        cfg = _read_json(d / "config.json")
        n, k = _expert_info(cfg)
        size = _dir_size_gb(d, "experts.bin") + _dir_size_gb(d, "resident.safetensors")
        source = _read_json(d / "source.json").get("path") if "source.json" in names else None
        quant = _read_json(d / "index.json").get("quant")
        return Found(d, "store", cfg.get("model_type", "?"), size, f"{n} experts, top {k}", source, quant)
    if not any(n.endswith(".safetensors") for n in names):
        return None
    cfg = _read_json(d / "config.json")
    n, k = _expert_info(cfg)
    if not n:
        return None
    mtype = cfg.get("model_type", "?")
    kind = "checkpoint" if mtype in ADAPTERS else "unsupported"
    return Found(d, kind, mtype, _dir_size_gb(d, "*.safetensors"), f"{n} experts, top {k}")


# Function: _walk
# Params:
#     root (Path): directory to search.
#     depth (int): how many levels below root to look (0 = only root itself).
#     out (list[Found]): results are appended here.
# Returns:
#     None
# Description:
#     Depth-limited directory walk. Stops descending into a directory once it is a model,
#     and skips system folders, hidden folders and folders it can't read.
# Usage:
#     _walk(Path("D:/"), 3, found)
def _walk(root: Path, depth: int, out: list[Found]) -> None:
    try:
        entries = list(os.scandir(root))
    except OSError:
        return
    found = classify(root, {e.name for e in entries})
    if found:
        out.append(found)
        return
    if depth <= 0:
        return
    for e in entries:
        try:
            is_dir = e.is_dir(follow_symlinks=False)
        except OSError:
            continue
        if is_dir and not e.name.startswith((".", "$")) and e.name.lower() not in SKIP_DIRS:
            _walk(Path(e.path), depth - 1, out)


# Function: default_roots
# Params:
#     none
# Returns:
#     list[(Path, int)]: (directory, search depth) pairs.
# Description:
#     Every drive root on Windows (depth 3, e.g. D:\models\qwen\...), your home folder elsewhere,
#     the Hugging Face hub cache (depth 4: models--*/snapshots/<hash>), and this repo's store/.
# Usage:
#     find_models(default_roots())
def default_roots() -> list[tuple[Path, int]]:
    roots: list[tuple[Path, int]] = []
    if os.name == "nt":
        roots += [(Path(f"{d}:/"), 3) for d in string.ascii_uppercase if os.path.exists(f"{d}:/")]
    else:
        roots.append((Path.home(), 4))
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME") or
                                                      Path.home() / ".cache" / "huggingface") / "hub")
    roots.append((hub, 4))
    roots.append((Path(__file__).resolve().parents[1] / "store", 1))
    return roots


# Function: _key
# Params:
#     path (Path | str): a path.
# Returns:
#     str: a normalized absolute path for comparisons (case-insensitive on Windows).
# Description:
#     Lets the same folder reached two ways compare equal.
# Usage:
#     _key(a) == _key(b)
def _key(path) -> str:
    return os.path.normcase(str(Path(path).resolve()))


# Function: link_stores
# Params:
#     models (list[Found]): search results (modified in place).
# Returns:
#     list[Found]: the models without checkpoints that already have a store.
# Description:
#     A checkpoint belongs to a store when the store's source.json points at it, or (for
#     stores made before source.json existed) when both have an identical config.json.
#     Such checkpoints are dropped from the list and remembered as the store's `source`,
#     so they aren't converted twice and their original name can guide chat vs raw mode.
#     One checkpoint can own several stores (e.g. a bf16 and an nf4 one); all get linked.
# Usage:
#     models = link_stores(models)
def link_stores(models: list[Found]) -> list[Found]:
    stores = [f for f in models if f.kind == "store"]
    configs = {id(s): (s.path / "config.json").read_bytes() for s in stores}
    keep = []
    for f in models:
        if f.kind == "checkpoint":
            cfg = (f.path / "config.json").read_bytes()
            owners = [s for s in stores if (_key(s.source) == _key(f.path) if s.source
                                            else configs[id(s)] == cfg)]
            for owner in owners:
                owner.source = str(f.path)
            if owners:
                continue
        keep.append(f)
    return keep


# Function: find_models
# Params:
#     roots (list[(Path, int)]): (directory, depth) pairs to search.
# Returns:
#     list[Found]: unique models, ready stores first, then checkpoints, then unsupported.
# Description:
#     Runs _walk on every root, removes duplicates (the same folder reached twice), and
#     folds already-converted checkpoints into their stores (link_stores).
# Usage:
#     models = find_models([(Path("D:/"), 3)])
def find_models(roots: list[tuple[Path, int]]) -> list[Found]:
    out: list[Found] = []
    for root, depth in roots:
        if root.is_dir():
            _walk(root, depth, out)
    seen, unique = set(), []
    for f in out:
        key = _key(f.path)
        if key not in seen:
            seen.add(key)
            unique.append(f)
    order = {"store": 0, "checkpoint": 1, "unsupported": 2}
    return sorted(link_stores(unique), key=lambda f: (order[f.kind], str(f.path).lower()))


# Function: display_name
# Params:
#     path (Path | str): a model folder.
# Returns:
#     str: a short name; Hugging Face cache folders (models--org--name/snapshots/<hash>)
#     become "org/name (HF cache)".
# Description:
#     Keeps the model table readable.
# Usage:
#     display_name(found.path)
def display_name(path) -> str:
    parts = Path(path).parts
    for p in parts:
        if p.startswith("models--"):
            return p[len("models--"):].replace("--", "/") + " (HF cache)"
    return str(path)


# ---- picking and preparing a model ----------------------------------------------------------

# Function: print_models
# Params:
#     models (list[Found]): search results.
#     C (_Colors): output styling.
# Returns:
#     None
# Description:
#     Prints a numbered table; unsupported models are listed without a number.
# Usage:
#     print_models(models, C)
def print_models(models: list[Found], C: _Colors) -> None:
    status = {"store": C.green("ready"), "checkpoint": C.yellow("needs convert"),
              "unsupported": C.dim("unsupported")}
    i = 0
    for f in models:
        if f.kind == "unsupported":
            label = "   "
        else:
            i += 1
            label = f"{i:>2})"
        src = C.dim(f"  from {display_name(f.source)}") if f.source else ""
        mtype = f"{f.model_type} {f.quant}" if f.quant else f.model_type
        print(f"  {label} {display_name(f.path):44s} {mtype:15s} {f.size_gb:5.1f} GB  "
              f"{f.experts:20s} {status[f.kind]}{src}")


# Function: choose_model
# Params:
#     models (list[Found]): search results.
#     C (_Colors): output styling.
# Returns:
#     Found | None: the chosen model, or None if there is nothing usable / the user quits.
# Description:
#     Asks for a number (Enter = 1). Exits early when nothing usable was found.
# Usage:
#     chosen = choose_model(models, C)
def choose_model(models: list[Found], C: _Colors) -> Found | None:
    usable = [f for f in models if f.kind != "unsupported"]
    if not usable:
        print(C.yellow("No supported MoE models found.") + " Supported architectures: "
              + ", ".join(sorted(ADAPTERS)) + ".\nDownload one (e.g. allenai/OLMoE-1B-7B-0924) or pass --store.")
        return None
    print(C.bold("\nMoE models found:"))
    print_models(models, C)
    while True:
        try:
            ans = input(f"\nPick a model [1-{len(usable)}, Enter = 1, q = quit]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if ans.lower() in ("q", "quit", "exit"):
            return None
        if not ans:
            return usable[0]
        if ans.isdigit() and 1 <= int(ans) <= len(usable):
            return usable[int(ans) - 1]
        print("Please enter a number from the list.")


# Function: ensure_store
# Params:
#     found (Found): the chosen model.
#     C (_Colors): output styling.
#     store_root (Path | None): where to put a converted store (None = D:/store if D: exists,
#         else this repo's store/).
#     assume_yes (bool): convert without asking.
# Returns:
#     Path | None: a ready store directory, or None if the user declined.
# Description:
#     Stores are returned as-is. A checkpoint is converted once (after checking free space,
#     about 1.05 x the checkpoint size) into <store_root>/<checkpoint folder name>; if that
#     store already exists it's reused.
# Usage:
#     store = ensure_store(chosen, C)
def ensure_store(found: Found, C: _Colors, store_root: Path | None = None,
                 assume_yes: bool = False) -> Path | None:
    if found.kind == "store":
        return found.path
    if store_root is None:
        d = Path("D:/store")
        store_root = d if os.name == "nt" and Path("D:/").exists() else \
            Path(__file__).resolve().parents[1] / "store"
    out = store_root / found.path.name.lower()
    if (out / "index.json").exists() and (out / "experts.bin").exists():
        print(f"Using existing store {out}")
        return out
    need = found.size_gb * 1.05
    store_root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(store_root).free / 2**30
    if free < need:
        print(C.yellow(f"Not enough space on {store_root.anchor}: need ~{need:.0f} GB, {free:.0f} GB free."))
        return None
    if not assume_yes:
        ans = input(f"{found.path.name} must be converted once (~{need:.0f} GB) to {out}. Convert now? [Y/n] ")
        if ans.strip().lower() not in ("", "y", "yes"):
            return None
    from .convert import convert

    print(f"converting {found.path} -> {out}")
    convert(str(found.path), out)
    return out


# Function: auto_host_gb
# Params:
#     store (Path): the store directory.
# Returns:
#     float | None: RAM to use for the expert host tier, or None to use the library default.
# Description:
#     host_gb = min(total expert size, max(0, 0.6 * available_RAM_GB - 4))
#     i.e. at most 60% of the RAM that is free right now, keeping 4 GB spare. The more
#     experts sit in RAM, the fewer slow disk reads (about 2x faster when all fit).
# Usage:
#     Engine(store, host_expert_gb=auto_host_gb(store))
def auto_host_gb(store: Path) -> float | None:
    from .model import auto_host_gb as _auto_host_gb

    return _auto_host_gb((store / "experts.bin").stat().st_size / 2**30)


# Function: guess_mode
# Params:
#     names (list[str]): names that may reveal the model variant: the store folder and the
#         checkpoint it came from (e.g. "granite-3.1-1b-a400m-instruct").
#     tokenizer: the model's tokenizer.
# Returns:
#     str: "chat" (use the chat template) or "raw" (plain User/Assistant transcript).
# Description:
#     "chat" only when the tokenizer has a chat template AND a name looks like a
#     chat/instruct model (chat, instruct, -it, sft, dpo, rlhf). Base models often ship a
#     chat template too, but don't follow it.
# Usage:
#     mode = guess_mode([store.name, found.source or ""], engine.tokenizer)
def guess_mode(names: list[str], tokenizer) -> str:
    hinted = any(CHAT_HINT.search(display_name(n)) for n in names if n)
    return "chat" if tokenizer.chat_template and hinted else "raw"


# ---- the chat itself --------------------------------------------------------------------------

class _Stream:
    """Turns generated token ids into printed text, handling stop strings and partial characters."""

    # Function: __init__
    # Params:
    #     tokenizer: decodes token ids.
    #     emit (callable(str)): prints a piece of text.
    #     stop_ids (set[int]): token ids that end the reply (not printed).
    #     stop_strings (tuple[str]): strings that end the reply (not printed), e.g. "\nUser:".
    # Returns:
    #     None
    # Description:
    #     Keeps the reply so far; prints only text that can no longer turn into a stop string.
    # Usage:
    #     s = _Stream(tok, print_piece, stop_ids, RAW_STOPS); engine.generate_ids(..., on_token=s.push)
    def __init__(self, tokenizer, emit, stop_ids: set[int], stop_strings: tuple[str, ...]):
        self.tokenizer, self.emit = tokenizer, emit
        self.stop_ids, self.stop_strings = stop_ids, stop_strings
        self.ids: list[int] = []
        self.text = ""
        self.printed = 0
        self.stopped = False

    # Function: push
    # Params:
    #     tok (int): the newly generated token id.
    # Returns:
    #     bool: True when the reply is finished (stop token or stop string).
    # Description:
    #     Re-decodes the whole reply (so multi-token characters come out right), cuts it at the
    #     first stop string, and prints everything except:
    #       * a tail that could still be the start of a stop string, e.g. "\nUs";
    #       * a trailing "\ufffd" (half of a character split across tokens).
    # Usage:
    #     passed as on_token
    def push(self, tok: int) -> bool:
        if tok in self.stop_ids:
            self.stopped = True
            self.flush()
            return True
        self.ids.append(tok)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False).lstrip()
        cuts = [text.find(s) for s in self.stop_strings if s in text]
        if cuts:
            text = text[: min(cuts)]
            self.stopped = True
        self.text = text
        safe = len(text)
        if not self.stopped:
            # hold back a tail that might be the beginning of a stop string
            hold = max((k for s in self.stop_strings for k in range(1, len(s)) if text.endswith(s[:k])),
                       default=0)
            safe -= hold
            while safe > self.printed and text[safe - 1] == "\ufffd":
                safe -= 1
        self._emit_to(safe)
        return self.stopped

    # Function: flush
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Prints whatever is still held back (when the reply ends without a stop string).
    # Usage:
    #     stream.flush()   # after generation
    def flush(self) -> None:
        self._emit_to(len(self.text))

    # Function: _emit_to
    # Params:
    #     end (int): print the reply text up to this index.
    # Returns:
    #     None
    # Description:
    #     Prints only the part not printed yet. Trailing whitespace is held back until more
    #     text follows, so a reply never ends with stray blank lines.
    # Usage:
    #     internal
    def _emit_to(self, end: int) -> None:
        end = min(end, len(self.text.rstrip()))
        if end > self.printed:
            self.emit(self.text[self.printed:end])
            self.printed = end


# Function: user_tokens
# Params:
#     tokenizer: the model's tokenizer (needs a fast tokenizer for offsets).
#     text (str): the rendered prompt.
#     ids (list[int]): the prompt's token ids (text tokenized, maybe with special tokens added).
#     user (str): the newest user message.
# Returns:
#     ((int, int), tuple) | None: the message's token span [start, end) in ids, and its content
#         words as PromptInfo.terms: ((stem, (token positions...)), ...), one entry per stem in
#         order of first use. None if the tokenizer has no offsets, the message isn't in the
#         text, or text doesn't tokenize back to ids.
# Description:
#     Finds the message's last occurrence in the text, then maps characters to tokens with the
#     offset mapping. Tokens that straddle an edge (e.g. " Hello" after "User:") count.
# Usage:
#     span, terms = user_tokens(tok, prompt_text, ids, "How do I sort a list?")
def user_tokens(tokenizer, text: str, ids, user: str):
    from .predictors.style import content_terms

    user = user.strip()
    c0 = text.rfind(user)
    if not user or c0 < 0 or not getattr(tokenizer, "is_fast", False):
        return None
    try:
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    except Exception:  # some tokenizers can't give offsets
        return None
    toks, offsets = list(enc["input_ids"]), enc["offset_mapping"]
    ids = list(ids)
    shift = len(ids) - len(toks)  # special tokens the tokenizer or template put in front
    if shift < 0 or ids[shift:] != toks:
        return None

    def covering(a, b):
        return [i + shift for i, (x, y) in enumerate(offsets) if y > a and x < b]

    hit = covering(c0, c0 + len(user))
    if not hit:
        return None
    groups: dict = {}
    for st, a, b in content_terms(user):
        groups.setdefault(st, []).extend(covering(c0 + a, c0 + b))
    terms = tuple((st, tuple(sorted(set(pos)))) for st, pos in groups.items() if pos)
    return (hit[0], hit[-1] + 1), terms


# Function: user_token_span
# Params / Returns:
#     as user_tokens, but only the span: (int, int) | None.
# Usage:
#     span = user_token_span(tok, prompt_text, ids, "How do I sort a list?")
def user_token_span(tokenizer, text: str, ids, user: str):
    found = user_tokens(tokenizer, text, ids, user)
    return found[0] if found else None


class ChatSession:
    """A multi-turn conversation on top of one loaded Engine."""

    # Function: __init__
    # Params:
    #     engine (Engine): the loaded model.
    #     mode (str): "chat" (chat template) or "raw" (User/Assistant transcript).
    #     max_new_tokens (int): reply length limit.
    #     temperature (float): 0 = greedy; > 0 samples from softmax(logits / T).
    #     system (str | None): system prompt (chat mode only).
    # Returns:
    #     None
    # Description:
    #     Collects every token id that should end a reply: the model's eos ids (config and
    #     generation_config.json) and common end-of-turn tokens such as <|im_end|>.
    # Usage:
    #     session = ChatSession(engine, "raw"); reply = session.send("hi", print_piece)
    def __init__(self, engine, mode: str = "raw", max_new_tokens: int = 512,
                 temperature: float = 0.7, system: str | None = None):
        self.engine = engine
        self.tokenizer = engine.tokenizer
        self.mode = mode
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.system = system
        self.history: list[dict] = []
        self.user_span: tuple[int, int] | None = None  # newest user message in the last prompt (build_ids)
        self.user_terms = None  # its content words and their token positions (PromptInfo.terms)
        self.interrupted = False
        self.last_stats: dict = {}
        self.stop_ids = self._stop_ids()
        self.max_context = getattr(engine.config, "max_position_embeddings", None) or 4096

    # Function: _stop_ids
    # Params:
    #     none
    # Returns:
    #     set[int]: token ids that end a reply.
    # Description:
    #     eos ids from config.json, generation_config.json and the tokenizer, plus END_TOKENS
    #     that exist in this tokenizer's vocabulary.
    # Usage:
    #     internal
    def _stop_ids(self) -> set[int]:
        ids: set[int] = set()
        sources = [getattr(self.engine.config, "eos_token_id", None), self.tokenizer.eos_token_id]
        gen = _read_json(Path(self.tokenizer.name_or_path) / "generation_config.json")
        sources.append(gen.get("eos_token_id"))
        for s in sources:
            ids.update(s if isinstance(s, list) else [s] if s is not None else [])
        vocab = self.tokenizer.get_vocab()
        ids.update(vocab[t] for t in END_TOKENS if t in vocab)
        return ids

    # Function: build_ids
    # Params:
    #     none (uses self.history, which already ends with the new user message)
    # Returns:
    #     Tensor [1, n]: prompt token ids on the model's device.
    # Description:
    #     chat mode: tokenizer.apply_chat_template(history, add_generation_prompt=True)
    #     raw mode:  RAW_HEADER + "User: ...\nAssistant: ...\n" ... + "Assistant:"
    #     Drops the oldest turns while  n + max_new_tokens > max_position_embeddings.
    # Usage:
    #     ids = session.build_ids()
    def build_ids(self) -> torch.Tensor:
        while True:
            if self.mode == "chat":
                msgs = ([{"role": "system", "content": self.system}] if self.system else []) + self.history
                ids = self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_dict=False)
                text = self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            else:
                text = RAW_HEADER + "".join(
                    ("User: " if m["role"] == "user" else "Assistant: ") + m["content"].strip() + "\n"
                    for m in self.history) + "Assistant:"
                ids = self.tokenizer(text).input_ids
            last_user = next((m["content"] for m in reversed(self.history) if m["role"] == "user"), None)
            found = user_tokens(self.tokenizer, text, ids, last_user) if last_user else None
            self.user_span, self.user_terms = found if found else (None, None)
            if len(ids) + self.max_new_tokens <= self.max_context or len(self.history) <= 1:
                return torch.tensor([ids], device=self.engine.device)
            self.history = self.history[2:]  # forget the oldest user/assistant pair

    # Function: send
    # Params:
    #     text (str): the user's message.
    #     emit (callable(str)): prints reply text as it arrives.
    # Returns:
    #     str: the assistant's full reply (also stored in the history).
    # Description:
    #     Builds the prompt from the whole conversation, generates with streaming, and stops at
    #     an end token, a stop string, max_new_tokens, or Ctrl+C (the partial reply is kept).
    #     Each turn re-reads the whole conversation (prefill); the KV cache isn't reused
    #     across turns. Fills self.last_stats with this turn's numbers:
    #         tok_s = new tokens / decode seconds,  hit_rate = device hits / expert lookups
    # Usage:
    #     reply = session.send("What is a mixture of experts?", lambda s: print(s, end=""))
    def send(self, text: str, emit) -> str:
        self.history.append({"role": "user", "content": text})
        ids = self.build_ids()
        stream = _Stream(self.tokenizer, emit, self.stop_ids, RAW_STOPS if self.mode == "raw" else ())
        m = self.engine.metrics
        before = (m.tokens, m.decode_s, m.prefill_s, m.device_hits, m.lookups)
        self.interrupted = False

        def on_token(tok):
            return stream.push(tok) or self.interrupted

        def on_sigint(*_):
            self.interrupted = True

        try:
            old = signal.signal(signal.SIGINT, on_sigint)
        except ValueError:  # not in the main thread
            old = None
        try:
            self.engine.generate_ids(ids, self.max_new_tokens, self.temperature,
                                     stop_at_eos=False, on_token=on_token, user_text=text,
                                     user_span=self.user_span, user_terms=self.user_terms)
        finally:
            if old is not None:
                signal.signal(signal.SIGINT, old)
        stream.flush()
        reply = stream.text.strip()
        self.engine.runtime.idle()  # the reply is out: predictor work runs while the user types
        self.history.append({"role": "assistant", "content": reply})
        toks, dec, pre, hits, looks = (a - b for a, b in zip(
            (m.tokens, m.decode_s, m.prefill_s, m.device_hits, m.lookups), before))
        self.last_stats = {"tokens": toks, "tok_s": toks / dec if dec else 0.0, "prefill_s": pre,
                           "prompt_tokens": ids.shape[1], "hit_rate": hits / looks if looks else 0.0}
        return reply

    # Function: clear
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Forgets the conversation (the model and its expert cache stay loaded).
    #     Also starts a new predictor session (Engine.reset_session).
    # Usage:
    #     session.clear()
    def clear(self) -> None:
        self.history.clear()
        self.engine.reset_session()  # predictors forget state kept across turns


HELP = """commands:
  /help            show this
  /exit, /quit     leave (Ctrl+D / Ctrl+Z+Enter also works)
  /clear           start a new conversation
  /stats           cache and prefetch statistics so far
  /mode chat|raw   chat template, or plain User/Assistant transcript (for base models)
  /temp X          sampling temperature (0 = greedy)
  /max N           max tokens per reply
  /system TEXT     system prompt (chat mode); /system alone clears it
Ctrl+C stops a reply early. End a line with \\ to continue typing on the next line."""


# Function: read_message
# Params:
#     prompt (str): the input prompt to show.
# Returns:
#     str: one message; lines ending in "\" are joined with the next line.
# Description:
#     Reads user input. Raises EOFError / KeyboardInterrupt like input().
# Usage:
#     text = read_message("you > ")
def read_message(prompt: str) -> str:
    lines = []
    line = input(prompt)
    while line.endswith("\\"):
        lines.append(line[:-1])
        line = input("... ")
    lines.append(line)
    return "\n".join(lines)


# Function: handle_command
# Params:
#     cmd (str): a line starting with "/".
#     session (ChatSession): the conversation.
#     C (_Colors): output styling.
# Returns:
#     bool: False when the user wants to quit, True otherwise.
# Description:
#     Runs one slash command (see HELP).
# Usage:
#     if not handle_command(text, session, C): break
def handle_command(cmd: str, session: ChatSession, C: _Colors) -> bool:
    name, _, arg = cmd.strip().partition(" ")
    name, arg = name.lower(), arg.strip()
    if name in ("/exit", "/quit", "/q"):
        return False
    if name == "/help":
        print(HELP)
    elif name == "/clear":
        session.clear()
        print(C.dim("(new conversation)"))
    elif name == "/stats":
        print(json.dumps(session.engine.metrics.summary(), indent=2))
    elif name == "/mode" and arg in ("chat", "raw"):
        if arg == "chat" and not session.tokenizer.chat_template:
            print(C.yellow("this tokenizer has no chat template"))
        else:
            session.mode = arg
            print(C.dim(f"(mode: {arg})"))
    elif name == "/temp":
        try:
            session.temperature = max(0.0, float(arg))
            print(C.dim(f"(temperature: {session.temperature})"))
        except ValueError:
            print("usage: /temp 0.7")
    elif name == "/max":
        if arg.isdigit() and int(arg) > 0:
            session.max_new_tokens = int(arg)
            print(C.dim(f"(max tokens per reply: {arg})"))
        else:
            print("usage: /max 512")
    elif name == "/system":
        session.system = arg or None
        print(C.dim("(system prompt " + ("set" if arg else "cleared") + ")"))
    else:
        print(f"unknown command {cmd!r}; /help lists commands")
    return True


# Function: repl
# Params:
#     session (ChatSession): the conversation to drive.
#     C (_Colors): output styling.
# Returns:
#     None
# Description:
#     The read-eval-print loop: read a message, stream the reply, print a one-line summary
#     (tokens, tok/s, expert hit rate), repeat until /exit or end of input.
# Usage:
#     repl(ChatSession(engine, mode), C)
def repl(session: ChatSession, C: _Colors) -> None:
    while True:
        try:
            text = read_message("\n" + C.cyan("you > "))
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text.strip():
            continue
        if text.startswith("/"):
            if not handle_command(text, session, C):
                return
            continue
        print(C.green("moe > "), end="", flush=True)
        session.send(text, lambda piece: print(piece, end="", flush=True))
        s = session.last_stats
        note = C.yellow("  [interrupted]") if session.interrupted else ""
        print(note + "\n" + C.dim(f"[{s['tokens']} tok | {s['tok_s']:.1f} tok/s | prompt {s['prompt_tokens']} tok "
                                  f"in {s['prefill_s']:.1f}s | expert hit rate {s['hit_rate']:.0%}]"))


# Function: select_model
# Params:
#     args (argparse.Namespace): needs store, root, depth, list, yes.
#     C (_Colors): output styling.
# Returns:
#     (Found, Path) | None: the chosen model and its ready store directory, or None when the
#     user quits, nothing usable was found, or --list only listed the models.
# Description:
#     --store: uses that folder (and looks up which checkpoint it came from, for the
#     chat/raw guess). Otherwise searches the drives (or --root folders), shows the list and
#     asks. A checkpoint is converted once (ensure_store). Exits with an error for a folder
#     that isn't a supported MoE model.
# Usage:
#     picked = select_model(args, C)   # shared by chat.py and abtest.py
def select_model(args, C: _Colors) -> tuple[Found, Path] | None:
    if args.store:
        path = Path(args.store)
        found = classify(path, {e.name for e in os.scandir(path)}) if path.is_dir() else None
        if found is None or found.kind == "unsupported":
            sys.exit(f"{path} is not a supported MoE store or checkpoint")
        if found.kind == "store" and not found.source:  # learn the original name (chat vs raw)
            match = [f for f in find_models(default_roots()) if _key(f.path) == _key(path)]
            found.source = match[0].source if match else None
    else:
        roots = [(Path(r), args.depth) for r in args.root] if args.root else default_roots()
        print(C.dim("searching " + ", ".join(str(r) for r, _ in roots if r.exists()) + " ..."))
        t0 = time.perf_counter()
        models = find_models(roots)
        print(C.dim(f"(searched in {time.perf_counter() - t0:.1f}s)"))
        if args.list:
            print_models(models, C) if models else print("no MoE models found")
            return None
        found = choose_model(models, C)
        if found is None:
            return None
    store = ensure_store(found, C, assume_yes=args.yes)
    return (found, store) if store is not None else None


# Function: main
# Params:
#     argv (list[str] | None): command-line arguments (None = sys.argv[1:]).
# Returns:
#     None
# Description:
#     Finds MoE models (or uses --store), converts a checkpoint if needed, loads the model
#     once with RAM/VRAM budgets sized to this machine, then runs the chat loop.
# Usage:
#     python chat.py
#     python chat.py --store D:/store/qwen15moe --predictor combined --temperature 0.5
#     python main.py chat --list
def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="chat", description="Chat with an offloaded MoE model in the terminal.")
    p.add_argument("--store", help="store or checkpoint directory (skips the drive search)")
    p.add_argument("--root", action="append", help="search only here (repeatable); default: all drives")
    p.add_argument("--depth", type=int, default=3, help="folder levels to search below each --root")
    p.add_argument("--list", action="store_true", help="list MoE models found and exit")
    p.add_argument("--predictor", default="combined")
    p.add_argument("--gpu-gb", type=float, help="VRAM for experts (default: from free VRAM)")
    p.add_argument("--host-gb", type=float, help="RAM for experts (default: from free RAM)")
    p.add_argument("--kv-gpu-gb", type=float,
                   help="VRAM for the KV cache; layers beyond it are streamed from RAM (default: no limit)")
    p.add_argument("--device", default="auto")
    p.add_argument("--mode", choices=["auto", "chat", "raw"], default="auto")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--system", help="system prompt (chat mode)")
    p.add_argument("-y", "--yes", action="store_true", help="convert without asking")
    args = p.parse_args(argv)
    C = _Colors(sys.stdout.isatty())

    picked = select_model(args, C)
    if picked is None:
        return
    found, store = picked

    from .device import describe
    from .generate import Engine

    host_gb = args.host_gb if args.host_gb is not None else auto_host_gb(store)
    print(C.dim(f"loading {store} ..."))
    t0 = time.perf_counter()
    engine = Engine(store, device=args.device, predictor=args.predictor,
                    gpu_expert_gb=args.gpu_gb, host_expert_gb=host_gb, kv_gpu_gb=args.kv_gpu_gb)
    cache = engine.cache
    names = [store.name, found.source or "", str(found.path)]
    mode = guess_mode(names, engine.tokenizer) if args.mode == "auto" else args.mode
    gb = cache.layout.payload_bytes / 2**30
    print(f"{C.bold(store.name)} on {describe(engine.device)} - loaded in {time.perf_counter() - t0:.0f}s\n"
          + C.dim(f"experts: {cache.device_slots * gb:.1f} GB in VRAM, {cache.host_slots * gb:.1f} GB in RAM, "
                  f"rest streamed from disk | predictor {args.predictor} | mode {mode}"
                  + (" (base model: plain transcript; /mode chat to switch)" if mode == "raw" else "")))
    print(C.dim("type /help for commands, /exit to quit"))
    session = ChatSession(engine, mode, args.max_new_tokens, args.temperature, args.system)
    try:
        repl(session, C)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
