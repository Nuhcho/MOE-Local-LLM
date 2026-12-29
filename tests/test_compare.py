"""Record-and-replay comparison (compare.py) on a tiny model: record, unload, replay, report."""

import json

import pytest

from moeprefetch import compare
from moeprefetch.compare import Recorder, metrics_diff, metrics_sum, table
from moeprefetch.chat import _Colors
from moeprefetch.metrics import Metrics

from .conftest import make_tiny
from .test_smoke import add_tokenizer


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    _, store_dir = make_tiny("olmoe", tmp_path_factory.mktemp("cmp"))
    add_tokenizer(store_dir)
    return store_dir


@pytest.fixture
def sessions(tmp_path, monkeypatch):
    folder = tmp_path / "sessions"
    monkeypatch.setattr(compare, "SESSIONS", folder)
    return folder


def feed(monkeypatch, lines):
    remaining = iter(lines)
    monkeypatch.setattr("builtins.input", lambda _="": next(remaining))
    return remaining


def run_main(store, *extra):
    compare.main(["--store", str(store), "--device", "cpu", "--gpu-gb", "0.001", "--host-gb", "0.001",
                  "--max-new-tokens", "5", *extra])


@pytest.mark.parametrize("first", ["model", "predictor"])
def test_record_then_replay(store, sessions, monkeypatch, capsys, first):
    left = feed(monkeypatch, ["w10 w11 w12", "/clear", "w13 \\", "w14", "/max 3", "/list", "w15 w16",
                              "/exit", "never read"])
    run_main(store, "--first", first)
    out = capsys.readouterr().out
    assert next(left) == "never read"

    files = sorted(sessions.iterdir())
    session_file = next(file for file in files if file.suffix == ".jsonl")
    events = [json.loads(line) for line in session_file.read_text().splitlines()]
    assert [event["type"] for event in events] == ["prompt", "clear", "prompt", "prompt"]
    assert events[1 + 1]["text"] == "w13 \nw14"  # continued line kept as one prompt
    assert events[3]["max_new_tokens"] == 3

    assert "Phase 2: replaying 3 prompt(s)" in out
    assert "outputs identical: 3/3" in out  # prefetching never changes greedy output
    results = json.loads(session_file.with_suffix(".results.json").read_text())
    assert results["summary"]["prompts"] == 3 and results["summary"]["identical"] == 3
    row = results["turns"][0]
    assert set(row) == {"prompt", "model only", "model + lookahead"}
    assert row["model only"]["reply"] == row["model + lookahead"]["reply"]


def test_replay_saved_session_on_both(store, sessions, monkeypatch, capsys):
    feed(monkeypatch, ["w20 w21", "w22", "/exit"])
    run_main(store, "--first", "predictor", "--predictor", "lookahead")
    session_file = next(sessions.glob("*.jsonl"))
    capsys.readouterr()

    feed(monkeypatch, [])  # --replay must not ask anything
    run_main(store, "--replay", str(session_file), "--predictor", "lookahead")
    out = capsys.readouterr().out
    assert "Phase 1: 'model only' runs 2 recorded prompt(s)" in out
    assert "outputs identical: 2/2" in out and "model + lookahead" in out


def test_discard_and_empty_sessions(store, sessions, monkeypatch, capsys):
    feed(monkeypatch, ["/exit"])
    run_main(store, "--first", "model")
    assert "nothing to replay" in capsys.readouterr().out
    assert not list(sessions.glob("*.jsonl"))  # empty session file removed

    feed(monkeypatch, ["w30", "/discard"])
    run_main(store, "--first", "model")
    out = capsys.readouterr().out
    assert "discarded" in out and "Phase 2" not in out
    assert len(list(sessions.glob("*.jsonl"))) == 1  # the prompt is kept on disk


@pytest.mark.parametrize("answers, label", [(["", "/discard"], "model only"),
                                             (["x", "2", "/discard"], "model + lookahead")])
def test_choose_first_menu(store, sessions, monkeypatch, capsys, answers, label):
    left = feed(monkeypatch, answers)  # Enter = model only; invalid input asks again
    run_main(store)
    assert f"chatting with {label}" in capsys.readouterr().out
    with pytest.raises(StopIteration):
        next(left)


def test_choose_first_quit(store, sessions, monkeypatch, capsys):
    feed(monkeypatch, ["q"])
    run_main(store)
    assert "chatting with" not in capsys.readouterr().out


def test_metrics_helpers_and_table():
    after = Metrics(tokens=10, decode_s=2.0, device_hits=3, misses=1, bytes_read=2_000_000_000)
    before = Metrics(tokens=4, decode_s=1.0, device_hits=1, misses=1)
    difference = metrics_diff(after, before)
    assert (difference.tokens, difference.decode_s, difference.device_hits, difference.misses) == (6, 1.0, 2, 0)
    total = metrics_sum([after, before])
    assert total.tokens == 14 and total.decode_tps == 14 / 3.0
    text = table(before, after, ("model only", "model + x"), _Colors(False))
    assert "+25.0%" in text  # decode tok/s 5.0 vs 4.0
    assert "predictor recall" in text and "-" in text


def test_recorder_roundtrip(tmp_path):
    path = tmp_path / "s.jsonl"
    recorder = Recorder(path)
    recorder.add({"type": "prompt", "text": "hi", "max_new_tokens": 5, "mode": "raw", "system": None,
                  "tokens": 3, "interrupted": False})
    recorder.add({"type": "clear"})
    loaded = Recorder.load(path)
    assert loaded.events == recorder.events and len(loaded.prompts()) == 1
    assert loaded.path is None  # loading never writes to the file
    assert len(path.read_text().splitlines()) == 2
