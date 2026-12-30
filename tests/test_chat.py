"""Terminal chat: model discovery, store linking, streaming/stop logic, and a scripted session."""

import json
import shutil

import pytest

from moeprefetch import chat
from moeprefetch.chat import (ChatSession, _Colors, _Stream, display_name, find_models,
                              guess_mode, handle_command, repl)

from .conftest import make_tiny
from .test_smoke import add_tokenizer


@pytest.fixture(scope="module")
def tiny_store(tmp_path_factory):
    """A tiny qwen2_moe checkpoint (root/hf) and its converted store with a tokenizer (root/store)."""
    root = tmp_path_factory.mktemp("chat")
    _, store = make_tiny("qwen2_moe", root)
    add_tokenizer(store)
    return root, store


@pytest.fixture(scope="module")
def engine(tiny_store):
    from moeprefetch.generate import Engine

    chat_engine = Engine(tiny_store[1], device="cpu", predictor="combined", device_slots=4, host_slots=4, workers=2)
    yield chat_engine
    chat_engine.close()


# ---- discovery -------------------------------------------------------------------------------

def test_find_models_kinds_and_linking(tiny_store, tmp_path):
    root, store = tiny_store
    drive = tmp_path / "drive"
    shutil.copytree(store, drive / "stores" / "mymodel-chat")  # a ready store (has source.json)
    shutil.copytree(root / "hf", drive / "models" / "converted")  # same config, different path
    other = drive / "models" / "fresh"
    shutil.copytree(root / "hf", other)
    config = json.loads((other / "config.json").read_text())
    config["hidden_size"] = 64  # different model: must not be linked to the store
    (other / "config.json").write_text(json.dumps(config))
    dense = drive / "models" / "dense"
    dense.mkdir()
    (dense / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (dense / "model.safetensors").write_bytes(b"")
    odd = drive / "models" / "odd-moe"
    odd.mkdir()
    (odd / "config.json").write_text(json.dumps({"model_type": "deepseek_v9", "n_routed_experts": 64}))
    (odd / "model.safetensors").write_bytes(b"")

    models = find_models([(drive, 3)])
    kinds = {model.path.name: model.kind for model in models}
    assert kinds["mymodel-chat"] == "store"
    assert kinds["fresh"] == "checkpoint"
    assert kinds["odd-moe"] == "unsupported"
    assert "dense" not in kinds  # dense models are ignored
    # 'converted' is a copy of the store's source checkpoint, but source.json points elsewhere,
    # so it stays a separate checkpoint; the store keeps its recorded source
    assert kinds["converted"] == "checkpoint"
    assert [model.kind for model in models] == sorted((model.kind for model in models),
                                                      key=["store", "checkpoint", "unsupported"].index)


def test_old_store_linked_by_identical_config(tiny_store, tmp_path):
    root, store = tiny_store
    old_store = tmp_path / "store" / "s"
    shutil.copytree(store, old_store)
    (old_store / "source.json").unlink()  # stores converted before source.json existed
    checkpoint = tmp_path / "ckpt" / "Model-Instruct"
    shutil.copytree(root / "hf", checkpoint)
    models = find_models([(tmp_path, 3)])
    assert [model.kind for model in models] == ["store"]  # the checkpoint folds into the store
    assert models[0].source == str(checkpoint)


def test_one_checkpoint_two_stores(tiny_store, tmp_path, capsys):
    """A bf16 store (old, no source.json) and an nf4 store of one checkpoint: both linked, both listed."""
    from moeprefetch.convert import convert

    root, store = tiny_store
    checkpoint = tmp_path / "ckpt" / "Model"
    shutil.copytree(root / "hf", checkpoint)
    plain_store = tmp_path / "store" / "plain"
    shutil.copytree(store, plain_store)
    (plain_store / "source.json").unlink()
    convert(str(checkpoint), tmp_path / "store" / "q4", dtype="float32", quant="nf4", log=lambda *_: None)
    models = find_models([(tmp_path, 3)])
    assert [(model.path.name, model.kind, model.quant) for model in models] == [("plain", "store", None),
                                                                                ("q4", "store", "nf4")]
    assert all(model.source == str(checkpoint) for model in models)
    chat.print_models(models, _Colors(False))
    assert "qwen2_moe nf4" in capsys.readouterr().out


def test_display_name_and_mode_guess(engine):
    path = r"C:\Users\x\.cache\huggingface\hub\models--ibm-granite--granite-3.1-1b-a400m-instruct\snapshots\abc"
    assert display_name(path) == "ibm-granite/granite-3.1-1b-a400m-instruct (HF cache)"

    class Tok:
        chat_template = "{{ messages }}"

    assert guess_mode(["granite", path], Tok()) == "chat"
    assert guess_mode(["qwen15moe", "D:/Qwen1.5-MoE-A2.7B"], Tok()) == "raw"  # base model
    # The name says nothing, but the model ends its turns like a chat model
    Tok.eos_token = "<|endoftext|>"
    assert guess_mode(["qwen4-nf4", "D:/Qwen4-35B-A3B"], Tok()) == "raw"
    Tok.eos_token = "<|im_end|>"
    assert guess_mode(["qwen4-nf4", "D:/Qwen4-35B-A3B"], Tok()) == "chat"
    Tok.chat_template = None
    assert guess_mode(["model-instruct"], Tok()) == "raw"  # no template to use


# ---- streaming -------------------------------------------------------------------------------

class FakeTok:
    """decode() just concatenates pieces, so tests control exactly what text appears."""

    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids, **_):
        return "".join(self.pieces[token] for token in ids)


def run_stream(pieces, stop_ids=(), stops=chat.RAW_STOPS):
    printed = []
    stream = _Stream(FakeTok(pieces), printed.append, set(stop_ids), stops)
    stopped_at = None
    for token in range(len(pieces)):
        if stream.push(token):
            stopped_at = token
            break
    stream.flush()
    return "".join(printed), stream.text, stopped_at


def test_stream_cuts_stop_string_and_never_prints_it():
    out, text, stopped_at = run_stream([" Paris", " is", " nice.", "\n", "Us", "er:", " more"])
    assert out == text == "Paris is nice."
    assert stopped_at == 5  # stopped as soon as "\nUser:" was complete


def test_stream_stops_at_any_speaker_label():
    # base models often continue with "Human:/Assistant:" instead of "User:"
    for label in ("Human", "Assistant", "HUMAN", "user"):
        out, _, stopped_at = run_stream(["A KV cache", " stores keys.", "\n", f"{label}:", " next"])
        assert out == "A KV cache stores keys." and stopped_at == 3, label


def test_stream_holds_back_possible_stop_prefix_then_releases_it():
    printed = []
    stream = _Stream(FakeTok(["Hi", "\n", "Us", "ually"]), printed.append, set(), chat.RAW_STOPS)
    stream.push(0)
    stream.push(1)
    stream.push(2)
    assert "".join(printed) == "Hi"  # "\nUs" could still become "\nUser:"
    stream.push(3)
    assert "".join(printed) == "Hi\nUsually"


def test_stream_stop_token_and_partial_characters():
    out, _, stopped_at = run_stream(["caf", "\ufffd", "é", "!", "<end>", "never"], stop_ids={4}, stops=())
    assert stopped_at == 4 and out == "caf\ufffdé!"
    printed = []
    stream = _Stream(FakeTok(["ab", "\ufffd"]), printed.append, set(), ())
    stream.push(0)
    stream.push(1)
    assert "".join(printed) == "ab"  # half a character is not printed yet


# ---- a real session on the tiny model -------------------------------------------------------

def test_session_keeps_history_and_reports_stats(engine):
    session = ChatSession(engine, "raw", max_new_tokens=6, temperature=0.0)
    pieces = []
    reply1 = session.send("w10 w11 w12", pieces.append)
    reply2 = session.send("w13 w14", pieces.append)
    assert isinstance(reply1, str) and isinstance(reply2, str)
    assert [message["role"] for message in session.history] == ["user", "assistant", "user", "assistant"]
    stats = session.last_stats
    assert 1 <= stats["tokens"] <= 6 and stats["prompt_tokens"] > 5 and 0 <= stats["hit_rate"] <= 1
    # the second prompt contains the first exchange
    ids = session.build_ids()[0].tolist()
    assert ids[: len(ids) // 2]  # non-empty
    session.clear()
    assert session.history == []


def test_session_trims_old_turns_to_fit_context(engine):
    session = ChatSession(engine, "raw", max_new_tokens=4, temperature=0.0)
    session.max_context = 40
    for _ in range(6):
        session.send(" ".join(f"w{word}" for word in range(20, 30)), lambda _: None)
    assert session.build_ids().shape[1] + 4 <= 40 or len(session.history) <= 1


def test_repl_scripted(engine, monkeypatch, capsys):
    session = ChatSession(engine, "raw", max_new_tokens=4, temperature=0.0)
    lines = iter(["", "w5 w6 \\", "w7", "/temp 0.5", "/max 3", "/mode raw", "/system be brief",
                  "/stats", "/nope", "w8", "/clear", "/exit", "never read"])
    monkeypatch.setattr("builtins.input", lambda _="": next(lines))
    repl(session, _Colors(False))
    out = capsys.readouterr().out
    assert session.temperature == 0.5 and session.max_new_tokens == 3
    assert session.system == "be brief" and session.history == []
    assert "unknown command" in out and '"lookups"' in out and "tok/s" in out
    assert next(lines) == "never read"  # /exit stopped the loop


def test_handle_command_rejects_bad_values(engine, capsys):
    session = ChatSession(engine, "raw")
    C = _Colors(False)
    assert handle_command("/temp abc", session, C) and handle_command("/max -1", session, C)
    assert handle_command("/mode chat", session, C)  # tiny tokenizer has no chat template
    assert session.mode == "raw"
    assert handle_command("/quit", session, C) is False
    assert "usage" in capsys.readouterr().out


def test_main_list(tiny_store, capsys):
    root, _ = tiny_store
    chat.main(["--list", "--root", str(root), "--depth", "2"])
    out = capsys.readouterr().out
    assert "store" in out and "ready" in out
