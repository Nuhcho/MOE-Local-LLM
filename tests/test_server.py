"""The local server: loading, streaming, stopping and stats, with the same tokens as the engine."""

import json
import shutil
import threading
import time

import pytest

pytest.importorskip("fastapi")
import httpx2 as httpx
import torch
import uvicorn

from moeprefetch.chat import ReplyParts, prompt_ids
from moeprefetch.generate import Engine
from moeprefetch.server import LoadRequest, create_app

from .conftest import make_tiny
from .test_equivalence import DEVICES
from .test_kv_reuse import _thinking_tokenizer
from .test_smoke import add_tokenizer

USER = [{"role": "user", "content": "w10 w11 w12"}]


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    out = {}
    for name in ("qwen2_moe", "olmoe"):
        _, out[name] = make_tiny(name, tmp_path_factory.mktemp(name))
        add_tokenizer(out[name])
    return out


# A real server on a free port, since stopping and disconnecting need real connections
class Running:
    def __init__(self, load):
        self.app = create_app(load)
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=0, log_level="error",
                                                    timeout_graceful_shutdown=2))
        self.thread = threading.Thread(target=self.server.run)

    def __enter__(self):
        self.thread.start()
        _until(lambda: self.server.started or not self.thread.is_alive())
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60)
        self.host = self.app.state.host
        return self

    def __exit__(self, *_):
        self.client.close()
        self.host.stop()
        self.server.should_exit = True
        self.thread.join(30)
        assert not self.thread.is_alive()

    def chat(self, **kwargs):
        return self.client.post("/v1/chat/completions", json={"messages": USER, "temperature": 0, **kwargs})

    # Slow the model down: every token takes this long
    def slow(self, seconds):
        engine = self.host.engine
        original = engine.decode_logits

        def slowly(*args):
            time.sleep(seconds)
            return original(*args)

        engine.decode_logits = slowly


def _until(condition, seconds=20):
    end = time.time() + seconds
    while not condition():
        assert time.time() < end, "waited too long"
        time.sleep(0.01)


def _load(store, device="cpu"):
    return LoadRequest(store=str(store), device=device, predictor="none")


@pytest.fixture
def server(stores):
    with Running(_load(stores["qwen2_moe"])) as running:
        yield running


def _events(lines):
    return [json.loads(line[6:]) for line in lines if line.startswith("data: ") and line != "data: [DONE]"]


# ---- chat ----

@pytest.mark.parametrize("device", DEVICES)
def test_same_tokens_as_the_engine(stores, device):
    engine = Engine(stores["qwen2_moe"], device=device, predictor="none")
    messages, want = list(USER), []
    for turn in range(3):
        ids = torch.tensor([prompt_ids(engine.tokenizer, messages, "raw")], device=engine.device)
        tokens = engine.generate_ids(ids, 8, stop_at_eos=False)
        text = engine.tokenizer.decode(tokens[: tokens.index(2)] if 2 in tokens else tokens,
                                       skip_special_tokens=True).strip()
        want.append(text)
        messages += [{"role": "assistant", "content": text}, {"role": "user", "content": f"w{20 + turn}"}]
    engine.close()

    with Running(_load(stores["qwen2_moe"], device)) as running:
        for stream in (False, True):
            messages = list(USER)
            for turn in range(3):
                response = running.chat(messages=messages, max_tokens=8, stream=stream)
                assert response.status_code == 200
                if stream:
                    assert response.text.endswith("data: [DONE]\n\n")
                    pieces = [event["choices"][0]["delta"].get("content", "")
                              for event in _events(response.text.splitlines())]
                    text = "".join(pieces)
                    assert len(pieces) > 3 or len(want[turn].split()) < 3
                else:
                    text = response.json()["choices"][0]["message"]["content"]
                assert text == want[turn]
                messages += [{"role": "assistant", "content": text}, {"role": "user", "content": f"w{20 + turn}"}]


def test_reply_format(server):
    body = server.chat(max_tokens=5).json()
    assert body["object"] == "chat.completion" and body["model"] == server.host.info["id"]
    choice, usage = body["choices"][0], body["usage"]
    assert choice["message"]["role"] == "assistant"
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert choice["finish_reason"] == ("length" if usage["completion_tokens"] == 5 else "stop")

    events = _events(server.chat(max_tokens=5, stream=True, stream_options={"include_usage": True}).text.splitlines())
    assert {event["id"] for event in events} == {events[0]["id"]}
    assert events[0]["choices"][0]["delta"]["role"] == "assistant"
    assert events[-2]["choices"][0]["finish_reason"] == choice["finish_reason"]
    assert events[-1]["choices"] == [] and events[-1]["usage"]["prompt_tokens"] == usage["prompt_tokens"]
    # The same prompt again: all but one token came from the KV cache
    assert events[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"] - 1


def test_stop_string(server):
    text = server.chat(max_tokens=12).json()["choices"][0]["message"]["content"].split()
    if len(text) < 3:
        pytest.skip("the tiny model stopped by itself")
    body = server.chat(max_tokens=12, stop=text[2]).json()["choices"][0]
    assert body["message"]["content"].split() == text[: text.index(text[2])] and body["finish_reason"] == "stop"


@pytest.mark.parametrize("opened", [True, False])
def test_reply_parts_split_the_thinking(opened):
    tokenizer, seen = _thinking_tokenizer(), []
    parts = ReplyParts(tokenizer, [6, 4] if opened else [6, 7], lambda *piece: seen.append(piece), {2}, ())
    for token in ([] if opened else [4]) + [20, 21, 5, 22, 23]:
        assert not parts.push(token)
    assert parts.push(2) and parts.stopped
    assert (parts.thinking, parts.content) == ("w20 w21", "w22 w23")
    for kind, text in (("reasoning_content", "w20 w21"), ("content", "w22 w23")):
        assert "".join(piece for name, piece in seen if name == kind) == text


# ---- stopping and waiting in line ----

def test_stop_and_disconnect(server):
    server.slow(0.03)
    for how in ("stop", "stop by id", "disconnect"):
        with server.client.stream("POST", "/v1/chat/completions",
                                  json={"messages": USER, "temperature": 5, "max_tokens": 2000, "stream": True}) as reply:
            lines = reply.iter_lines()
            first = _events([next(lines)])[0]
            _until(lambda: server.host.running is None or len(server.host.running.tokens) > 2)
            if server.host.running is None:
                continue  # the random reply ended by itself
            if how == "disconnect":
                pass
            else:
                body = {} if how == "stop" else {"id": first["id"]}
                assert server.client.post("/api/stop", json=body).json() == {"stopped": 1}
                assert _events(list(lines))[-1]["choices"][0]["finish_reason"] == "stop"
        _until(lambda: not server.host.jobs, 5)
    assert server.client.post("/api/stop", json={"id": "nope"}).json() == {"stopped": 0}
    assert server.chat(max_tokens=4).status_code == 200


def test_requests_wait_in_line(server):
    alone = [server.chat(messages=[{"role": "user", "content": f"w{n} w{n + 1}"}], max_tokens=8).json()
             for n in range(30, 36)]
    server.slow(0.01)
    together = [None] * 6

    def ask(index):
        with httpx.Client(base_url=server.client.base_url, timeout=60) as client:
            message = {"role": "user", "content": f"w{30 + index} w{31 + index}"}
            together[index] = client.post("/v1/chat/completions", json={
                "messages": [message], "temperature": 0, "max_tokens": 8, "stream": False}).json()

    threads = [threading.Thread(target=ask, args=(index,)) for index in range(6)]
    for thread in threads:
        thread.start()
    # The server keeps answering while the model works
    assert server.client.get("/health", timeout=2).json()["status"] == "ok"
    for thread in threads:
        thread.join()
    for a, b in zip(alone, together):
        assert a["choices"] == b["choices"]
    assert not server.host.jobs


# Stopped while waiting: it never runs
def test_stop_a_waiting_request(server):
    server.slow(0.05)
    results = {}

    def ask(name, tokens):
        with httpx.Client(base_url=server.client.base_url, timeout=60) as client:
            results[name] = client.post("/v1/chat/completions", json={
                "messages": USER, "temperature": 5, "max_tokens": tokens}).json()

    first = threading.Thread(target=ask, args=("first", 300))
    first.start()
    _until(lambda: server.host.running is not None)
    second = threading.Thread(target=ask, args=("second", 300))
    second.start()
    _until(lambda: len(server.host.jobs) == 2)
    assert server.client.get("/api/stats").json()["waiting"] == 1
    server.client.post("/api/stop", json={})
    first.join(20)
    second.join(20)
    assert results["second"]["usage"]["completion_tokens"] == 0


# ---- loading, stats and mistakes ----

def test_load_unload_and_stats(stores):
    with Running(None) as running:
        client = running.client
        assert client.get("/health").json()["model"] is None
        assert client.get("/v1/models").json()["data"] == []
        assert running.chat().status_code == 409
        for name in ("qwen2_moe", "olmoe"):  # the second replaces the first
            info = client.post("/api/load", json=_load(stores[name]).model_dump()).json()
            assert info["store"] == str(stores[name]) and info["experts"] == 24
            assert len(client.get("/v1/models").json()["data"]) == 1
            assert running.chat(max_tokens=4).status_code == 200
        stats = client.get("/api/stats").json()
        assert stats["running"] is None and stats["waiting"] == 0
        assert 1 <= stats["last"]["tokens"] <= 4 and stats["last"]["prompt_tokens"] > 3
        assert 0 <= stats["last"]["expert_hit_rate"] <= 1
        client.post("/api/unload")
        assert client.get("/api/stats").json()["model"] is None and running.host.engine is None
        assert running.chat().status_code == 409


# The store's folder name says nothing about the model, the name it was converted from does
@pytest.mark.parametrize("source,mode,want", [("org/some-model-instruct", "auto", "chat"), ("org/some-model", "auto", "raw"),
                                              ("org/some-model", "chat", "chat"), ("org/x-instruct", "raw", "raw")])
def test_chat_template_is_used(stores, tmp_path, source, mode, want):
    store = tmp_path / "plain"
    shutil.copytree(stores["qwen2_moe"], store)
    (store / "source.json").write_text(json.dumps({"source": source}))
    config = json.loads((store / "tokenizer_config.json").read_text())
    config["chat_template"] = "{% for m in messages %}{{ m['content'] }} {% endfor %}w60"
    (store / "tokenizer_config.json").write_text(json.dumps(config))
    with Running(_load(store).model_copy(update={"mode": mode})) as running:
        assert running.host.info["mode"] == want
        usage = running.chat(max_tokens=2).json()["usage"]
        assert (usage["prompt_tokens"] == 4) == (want == "chat")


def test_bad_model_folder(server, tmp_path):
    client = server.client
    response = client.post("/api/load", json={"store": str(tmp_path)})
    assert response.status_code == 400 and "not a converted model" in response.json()["error"]["message"]
    assert server.chat(max_tokens=2).status_code == 200  # the loaded model is still there
    (tmp_path / "index.json").write_text("{")
    response = client.post("/api/load", json={"store": str(tmp_path)})
    assert response.status_code == 400 and "could not load" in response.json()["error"]["message"]
    assert client.get("/health").json() == {"status": "ok", "model": None}


@pytest.mark.parametrize("body,words", [
    ({"messages": []}, "messages"),
    ({"max_tokens": 0}, "max_tokens"),
    ({"temperature": -1}, "temperature"),
    ({"n": 2}, "one reply"),
    ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]}, "only text"),
    ({"messages": [{"role": "user", "content": " ".join(["w9"] * 100)}]}, "only reads 64"),
])
def test_bad_requests_say_what_is_wrong(server, body, words):
    response = server.chat(**body)
    assert response.status_code == 400 and words in response.json()["error"]["message"]
    assert server.chat(max_tokens=2).status_code == 200


# An error in the middle of a reply ends that reply, not the server
@pytest.mark.parametrize("stream", [True, False])
def test_error_during_a_reply(server, stream):
    engine = server.host.engine
    want = server.chat(max_tokens=6).json()["choices"]
    original, engine.decode_logits = engine.decode_logits, None  # calling None fails
    response = server.chat(max_tokens=6, stream=stream)
    engine.decode_logits = original
    if stream:
        assert "error" in _events(response.text.splitlines())[-1]
    else:
        assert response.status_code == 500
    assert server.chat(max_tokens=6).json()["choices"] == want


# Pages from other sites can reach a local server through the user's browser
def test_other_websites_are_refused(server):
    client = server.client
    assert client.post("/api/unload", headers={"Origin": "https://example.com"}).status_code == 403
    assert client.get("/api/stats", headers={"Host": "example.com"}).status_code == 400
    own = str(client.base_url).rstrip("/")
    assert client.post("/api/stop", json={}, headers={"Origin": own}).status_code == 200
    assert server.host.info is not None
    assert "<title>moeprefetch</title>" in client.get("/").text


# Closing while a reply is running must not hang
def test_shut_down_during_a_reply(stores):
    with Running(_load(stores["qwen2_moe"])) as running:
        running.slow(0.05)

        def ask():
            try:
                running.chat(max_tokens=1000, temperature=5)
            except httpx.HTTPError:
                pass

        thread = threading.Thread(target=ask)
        thread.start()
        _until(lambda: running.host.running is not None)
    thread.join(10)
    assert running.host.engine is None
