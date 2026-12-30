"""Keeping the KV cache between requests: the same answers, but only the new tokens are read."""

import random

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from moeprefetch.chat import ChatSession
from moeprefetch.convert import convert
from moeprefetch.generate import SAVED_STATES, Engine
from moeprefetch.kv import StreamingKVCache

from . import conftest
from .conftest import CONFIGS, make_tiny
from .faults import check_cache, interrupt_at
from .test_equivalence import DEVICES
from .test_quant import NEEDS_FUSED
from .test_qwen4_step import _config as qwen4_config
from .test_smoke import add_tokenizer

LOOKAHEAD = "lookahead:depth=1,min_prob=0,extra=0"
NAMES = sorted(CONFIGS) + ["qwen4_moe"]


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    out = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(conftest.EXTRA_CONFIGS, "qwen4_moe", qwen4_config)
        for name in NAMES:
            root = tmp_path_factory.mktemp(name)
            _, out[name, "fp32"] = make_tiny(name, root)
            convert(str(root / "hf"), root / "nf4", dtype="bfloat16", quant="nf4", log=lambda *_: None)
            out[name, "nf4"] = root / "nf4"
            add_tokenizer(out[name, "fp32"])
            add_tokenizer(out[name, "nf4"])
    return out


def _engine(store, device, **kwargs):
    options = dict(device_slots=5, host_slots=10_000, workers=2, predictor=LOOKAHEAD)
    return Engine(store, device=device, **{**options, **kwargs})


def _words(count, seed):
    return torch.randint(3, 128, (count,), generator=torch.Generator().manual_seed(seed)).tolist()


# One request. Returns its tokens, the logits behind each of them, and how many tokens were read.
def _ask(engine, prompt, steps=6, reuse=True):
    logits, read, original = [], [], engine.decode_logits

    def keep(*args):
        out = original(*args)
        logits.append(out.float().cpu().clone())  # a graph reuses its output buffer
        return out

    def count(_module, args, kwargs):
        if not engine.runtime.decoding:
            read.append(kwargs["input_ids"].shape[1])

    def first(_module, _args, _kwargs, out):
        if not engine.runtime.decoding:
            logits.append(out.logits[:, -1].float().cpu().clone())

    hooks = [engine.model.register_forward_pre_hook(count, with_kwargs=True),
             engine.model.register_forward_hook(first, with_kwargs=True)]
    engine.decode_logits = keep
    try:
        ids = torch.tensor([prompt], device=engine.device)
        tokens = engine.generate_ids(ids, steps, stop_at_eos=False, reuse=reuse)
    finally:
        engine.decode_logits = original
        for hook in hooks:
            hook.remove()
    return tokens, torch.cat(logits) if logits else None, read[0] if read else 0


# ---- same answers as reading everything again ----

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_ten_turns_read_only_new_text(stores, name, device):
    engine, fresh = _engine(stores[name, "fp32"], device), _engine(stores[name, "fp32"], device)
    prompt = _words(20, 0)
    for turn in range(10):
        got, want = _ask(engine, prompt), _ask(fresh, prompt, reuse=False)
        assert got[0] == want[0]
        assert torch.allclose(got[1], want[1], atol=2e-4, rtol=1e-4), turn
        assert want[2] == len(prompt)
        # The reply's last token was never fed to the model, so it's read now
        assert got[2] == (len(prompt) if turn == 0 else 1 + 3 + turn)
        prompt = prompt + got[0] + _words(4 + turn, turn + 1)
    check_cache(engine.cache)
    engine.close()
    fresh.close()


# Prompts that share all, some or nothing with the one before
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_any_overlap(stores, name, device):
    engine, fresh = _engine(stores[name, "fp32"], device), _engine(stores[name, "fp32"], device)
    base = _words(40, 1)
    reply = _ask(engine, base)[0]
    prompts = {"same again": base, "one token shorter": base[:-1], "a short start": base[:3],
               "one token": base[:1], "back to all": base, "nothing shared": _words(30, 9),
               "edited in the middle": _words(30, 9)[:15] + _words(20, 5), "longer": base + reply + [7],
               "edited reply": base + reply[:2] + _words(6, 3), "edited end": base + reply[:2] + _words(6, 4)}
    for label, prompt in prompts.items():
        got, want = _ask(engine, prompt), _ask(fresh, prompt, reuse=False)
        assert got[0] == want[0], label
        # With the whole prompt known, there is no first forward to compare
        logits = want[1][-len(got[1]):]
        assert torch.allclose(got[1], logits, atol=2e-4, rtol=1e-4), label
    engine.close()
    fresh.close()


# Linear attention goes back to the end of a prompt, everything else to any token
@pytest.mark.parametrize("name,expected", [("qwen2_moe", 6), ("qwen4_moe", 8)])
def test_edited_reply_reads_from_the_last_possible_point(stores, name, expected):
    engine = _engine(stores[name, "fp32"], "cpu")
    base = _words(40, 1)
    reply = _ask(engine, base)[0]
    changed = [(token + 1) % 100 + 5 for token in reply[2:3]]
    edited = base + reply[:2] + changed + _words(5, 3)
    assert _ask(engine, edited)[2] == expected
    engine.close()


def test_going_back_several_messages(stores):
    engine = _engine(stores["qwen4_moe", "fp32"], "cpu")
    prompts = [_words(20, 0)]
    for turn in range(6):
        reply = _ask(engine, prompts[-1])[0]
        prompts.append(prompts[-1] + reply + _words(5, turn + 1))
    assert len(engine._saved) == SAVED_STATES
    # Same prompt as four messages ago: known, so nothing is read
    assert _ask(engine, prompts[2])[2] == 0
    assert len(engine._saved) == 1  # later messages are gone
    # Older than anything saved
    assert _ask(engine, prompts[0])[2] == len(prompts[0])
    engine.close()


# Going back to a point gives exactly the same bits as the first time
@NEEDS_FUSED
@pytest.mark.parametrize("predictor", ["none", LOOKAHEAD])
@pytest.mark.parametrize("name", ["qwen2_moe", "qwen4_moe"])
def test_nf4_answers_the_same_again(stores, name, predictor):
    engine = _engine(stores[name, "nf4"], "cuda", predictor=predictor)
    base = _words(70, 1)
    first = _ask(engine, base, 20)
    question = base + first[0][:3] + _words(9, 2)
    one = _ask(engine, question, 20)
    _ask(engine, base, 20)
    two = _ask(engine, question, 20)
    assert one[0] == two[0] and torch.equal(one[1], two[1])
    assert one[2] == two[2] < 20
    engine.close()


# Close to a full reread: only the rounding differs between decoding and reading a prompt
@NEEDS_FUSED
@pytest.mark.parametrize("name", NAMES)
def test_nf4_close_to_reading_everything(stores, name):
    engine, fresh = _engine(stores[name, "nf4"], "cuda"), _engine(stores[name, "nf4"], "cuda")
    prompt = _words(70, 0)
    for turn in range(4):
        got = _ask(engine, prompt, 12)
        want = _ask(fresh, prompt, 1, reuse=False)
        difference = (got[1][:1] - want[1]).abs().max() / want[1].abs().max()
        assert difference < 0.05, (turn, float(difference))
        prompt = prompt + got[0] + _words(5, turn + 1)
    engine.close()
    fresh.close()


# ---- the KV cache itself ----

# Layers in RAM must go back too, including what is waiting in the staging buffers
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("budget", [None, 0.0])
def test_streaming_cache_after_crop(device, budget):
    def tensors(count, seed):
        return [torch.randn(1, 2, count, 8, generator=torch.Generator().manual_seed(seed + i)).to(device)
                for i in range(8)]

    def feed(cache, tensors):
        return [[part.clone() for part in cache.update(tensors[2 * layer], tensors[2 * layer + 1], layer)]
                for layer in range(4)]

    cropped, clean = (StreamingKVCache(4, device, budget, chunk=16) for _ in range(2))
    start, wrong, right = tensors(10, 0), tensors(9, 100), tensors(12, 200)
    feed(cropped, start)
    feed(cropped, wrong)
    cropped.crop(-9)
    assert cropped.get_seq_length() == 10
    feed(clean, start)
    for a, b in zip(feed(cropped, right), feed(clean, right)):
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    with pytest.raises(ValueError):
        cropped.crop(3)


@pytest.mark.parametrize("device", DEVICES)
def test_turns_with_the_kv_cache_in_ram(stores, device):
    store = stores["qwen2_moe", "fp32"]
    engine, fresh = _engine(store, device, kv_gpu_gb=0.0), _engine(store, device)
    prompt = _words(20, 0)
    for turn in range(5):
        got, want = _ask(engine, prompt), _ask(fresh, prompt, reuse=False)
        assert got[0] == want[0] and torch.allclose(got[1], want[1], atol=2e-4, rtol=1e-4)
        prompt = prompt + got[0][:3] + _words(5, turn + 1)
    engine.close()
    fresh.close()


# ---- when nothing may be reused ----

@pytest.mark.parametrize("name", ["qwen2_moe", "qwen4_moe"])
def test_starts_over(stores, name):
    engine = _engine(stores[name, "fp32"], "cpu")
    prompt = _words(20, 0)
    longer = prompt + _ask(engine, prompt)[0] + [5]

    engine.reset_session()  # /clear
    assert _ask(engine, longer)[2] == len(longer)
    engine.new_kv()  # somebody else used the engine
    assert _ask(engine, longer)[2] == len(longer)
    _ask(engine, prompt, reuse=False)
    assert _ask(engine, longer)[2] == len(longer)
    with pytest.raises(RuntimeError, match="stop here"):
        engine.generate_ids(torch.tensor([longer]), 4, reuse=True, on_token=_fail)
    assert _ask(engine, longer)[2] == len(longer)
    engine.close()


def _fail(_token):
    raise RuntimeError("stop here")


@NEEDS_FUSED
@pytest.mark.parametrize("name", ["qwen2_moe", "qwen4_moe"])
def test_ctrl_c_on_any_line(stores, name):
    files = ("cache.py", "moe_block.py", "decode_step.py", "qwen4_step.py", "kv.py", "kv_reuse.py", "generate.py")
    engine = _engine(stores[name, "nf4"], "cuda")
    base = _words(30, 0)
    second = base + _words(8, 1)

    def both():
        engine.reset_session()
        return _ask(engine, base, 8), _ask(engine, second, 8)

    want = both()
    with interrupt_at(-1, files) as state:
        both()
    total = state["lines"]
    rng = random.Random(0)
    for _ in range(12):
        with interrupt_at(rng.randrange(1, total), files) as state:
            try:
                both()
            except KeyboardInterrupt:
                pass
        # Go on without clearing: whatever is left of the cache must still be right
        check_cache(engine.cache)
        assert _ask(engine, second, 8)[0] == want[1][0], state
        got = both()
        assert got[1][0] == want[1][0] and torch.equal(got[1][1], want[1][1]), state
    engine.close()


@NEEDS_FUSED
@pytest.mark.parametrize("name", ["qwen2_moe", "qwen4_moe"])
def test_out_of_vram_on_the_second_message(stores, name):
    engine = _engine(stores[name, "nf4"], "cuda")
    base = _words(30, 0)
    second = base + _words(900, 1)
    want = _ask(engine, second, 6, reuse=False)
    _ask(engine, base, 6)

    # Out of VRAM in the middle of the model, while it reads the new part of the message. A real limit
    # (limit_vram) depends on free space earlier tests left in PyTorch's cache, so raise it here.
    def out_of_vram(_module, _args):
        if not engine.runtime.decoding:
            raise torch.OutOfMemoryError("CUDA out of memory (test)")

    layers = engine.model.model.layers
    hook = layers[len(layers) // 2].register_forward_pre_hook(out_of_vram)
    try:
        with pytest.raises(torch.OutOfMemoryError):
            _ask(engine, second, 6)
    finally:
        hook.remove()
    check_cache(engine.cache)
    got = _ask(engine, second, 6)
    assert got[2] == len(second) and got[0] == want[0] and torch.equal(got[1], want[1])
    engine.close()


# ---- chat ----

TEMPLATE = ("{% for m in messages %}{{ m['role'] }} "
            "{% if m['role'] == 'assistant' %}<think> {{ m['reasoning_content'] or '' }} </think> {% endif %}"
            "{{ m['content'] }} </s> {% endfor %}{% if add_generation_prompt %}assistant <think> {% endif %}")


# A tokenizer whose chat template has a thinking part, as Qwen4's does
def _thinking_tokenizer():
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "<think>": 4, "</think>": 5, "user": 6, "assistant": 7}
    vocab.update({f"w{index}": index for index in range(8, 128)})
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", bos_token="<s>", eos_token="</s>",
                                   unk_token="<unk>", additional_special_tokens=["<think>", "</think>"])
    fast.chat_template = TEMPLATE
    return fast


@pytest.mark.parametrize("reply,message,read", [
    ([20, 21, 5, 22, 23, 2], {"reasoning_content": "w20 w21", "content": "w22 w23"}, 6),
    ([5, 22, 2], {"reasoning_content": "", "content": "w22"}, 6),
    ([20, 21, 22, 23], {"reasoning_content": "w20 w21 w22 w23", "content": ""}, 8),  # cut off while thinking
])
def test_chat_keeps_thinking_apart(stores, monkeypatch, reply, message, read):
    engine = _engine(stores["qwen4_moe", "fp32"], "cpu")
    engine.tokenizer = _thinking_tokenizer()
    engine._step = False  # so that decode_logits ends in the model's forward only once
    session = ChatSession(engine, "chat", max_new_tokens=len(reply), temperature=0.0)
    session.stop_ids = {2}
    with monkeypatch.context() as patch:
        original = engine.model.forward
        engine._script = iter(reply)

        def scripted(*args, **kwargs):
            out = original(*args, **kwargs)
            out.logits[...] = 0
            out.logits[..., next(engine._script)] = 1
            return out

        patch.setattr(engine.model, "forward", scripted)
        session.send("w30 w31", lambda _: None)
        assert session.history[1] == {"role": "assistant", **message}
        engine._script = iter(reply)
        session.send("w32", lambda _: None)
        stats = session.last_stats
    # New: the reply's end, "</s> user w32 </s> assistant <think>"
    assert stats["prompt_tokens"] - stats["reused_tokens"] == read
    engine.close()


def test_chat_without_thinking_is_unchanged(stores):
    engine = _engine(stores["qwen2_moe", "fp32"], "cpu")
    session = ChatSession(engine, "raw", max_new_tokens=4, temperature=0.0)
    reply = session.send("w10 w11", lambda _: None)
    assert session.history[1] == {"role": "assistant", "content": reply}
    session.send("w12", lambda _: None)
    assert session.last_stats["reused_tokens"] > 5
    session.clear()
    session.send("w12", lambda _: None)
    assert session.last_stats["reused_tokens"] == 0
    engine.close()
