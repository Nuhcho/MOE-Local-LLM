"""A local server for one model: OpenAI-style chat, loading and unloading, and live stats.

All model work happens on one worker thread, in the order it was asked for: the engine isn't made
for several threads, and this way requests wait in line by themselves. The web part only passes
messages back and forth.
"""

from __future__ import annotations

import asyncio
import gc
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import torch
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .chat import RAW_STOPS, ReplyParts, _read_json, auto_host_gb, guess_mode, prompt_ids, stop_token_ids
from .predictors import DEFAULT_PREDICTOR
from .qlinear import DEFAULT_RESIDENT_QUANT, resident_quant

LOCAL_NAMES = ["127.0.0.1", "localhost"]
PAGE = Path(__file__).parent / "web" / "index.html"
DEFAULT_MAX_TOKENS = 2048


# Something the caller did wrong, or can't be done right now
class RequestError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


# ---- what callers send ----

class Message(BaseModel):
    role: str
    content: str | list[dict] | None = None
    reasoning_content: str | None = None


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    model: str | None = None  # accepted, but there is only the loaded one
    stream: bool = False
    stream_options: dict | None = None
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    temperature: float | None = Field(None, ge=0, le=100)
    stop: str | list[str] | None = None
    n: int | None = None
    tools: list | None = None


class LoadRequest(BaseModel):
    store: str
    predictor: str = DEFAULT_PREDICTOR
    gpu_expert_gb: float | None = Field(None, gt=0)
    host_expert_gb: float | None = Field(None, ge=0)
    kv_gpu_gb: float | None = Field(None, ge=0)
    resident_quant: str = DEFAULT_RESIDENT_QUANT
    device: str = "auto"
    mode: Literal["auto", "chat", "raw"] = "auto"  # chat template, or a plain transcript for base models


class StopRequest(BaseModel):
    id: str | None = None  # None = everything


# ---- the model ----

# One chat request on its way through
class Job:
    def __init__(self, messages, max_tokens, temperature, stops, emit):
        self.id = "chatcmpl-" + uuid.uuid4().hex[:24]
        self.created = int(time.time())
        self.messages, self.max_tokens, self.temperature, self.stops = messages, max_tokens, temperature, stops
        self.emit = emit  # called on the worker thread with ("reasoning_content" or "content", text)
        self.stopped = threading.Event()
        self.tokens: list[int] = []
        self.started = None  # when its first token came


# The loaded model and the thread that runs it
class ModelHost:
    def __init__(self):
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="model")
        self.jobs: dict[str, Job] = {}  # waiting and running
        self.running: Job | None = None
        self.engine = None
        self.info: dict | None = None  # about the loaded model
        self.last: dict = {}  # stats of the last finished request

    # The methods below run on the worker thread

    def load(self, request: LoadRequest) -> dict:
        from .generate import Engine

        store = Path(request.store)
        if not (store / "index.json").is_file():
            raise RequestError(400, f"{store} is not a converted model (no index.json)")
        self.unload()  # there is only room for one

        start_time = time.perf_counter()
        try:
            host_gb = request.host_expert_gb if request.host_expert_gb is not None else auto_host_gb(store)
            engine = Engine(store, device=request.device, predictor=request.predictor,
                            gpu_expert_gb=request.gpu_expert_gb, host_expert_gb=host_gb,
                            kv_gpu_gb=request.kv_gpu_gb, resident_quant=resident_quant(request.resident_quant))
        except (ValueError, OSError) as error:
            raise RequestError(400, f"could not load {store}: {error}") from error
        self.engine = engine

        mode = request.mode
        if mode == "auto":
            source = _read_json(store / "source.json").get("source")  # the name it had before converting
            mode = guess_mode([store.name, source], engine.tokenizer)

        cache = engine.cache
        expert_gb = cache.layout.payload_bytes / 2**30
        self.info = {"id": store.name, "store": str(store), "device": str(engine.device),
                     "mode": mode,
                     "max_context": getattr(engine.config, "max_position_embeddings", None) or 4096,
                     "experts": len(cache.layout.moe_layers) * cache.layout.num_experts,
                     "experts_in_vram": cache.device_slots, "vram_expert_gb": round(cache.device_slots * expert_gb, 2),
                     "ram_expert_gb": round(cache.host_slots * expert_gb, 2),
                     "load_s": round(time.perf_counter() - start_time, 1), "loaded_at": int(time.time())}
        return self.info

    def unload(self) -> None:
        engine, self.engine, self.info, self.last = self.engine, None, None, {}
        if engine is not None:
            engine.close()
        del engine
        gc.collect()  # the model's parts point at each other, also after a load that failed
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def chat(self, job: Job) -> dict:
        try:
            self.running = job
            if job.stopped.is_set():  # while it was waiting
                return self._result(job, 0, "stop")
            if self.engine is None:
                raise RequestError(409, "no model is loaded")
            return self._generate(job)
        finally:
            self.running = None
            self.jobs.pop(job.id, None)

    def _generate(self, job: Job) -> dict:
        engine, mode = self.engine, self.info["mode"]
        try:
            ids = prompt_ids(engine.tokenizer, job.messages, mode)
        except Exception as error:  # the model's own template can refuse a conversation
            raise RequestError(400, f"the model's chat template doesn't accept these messages: {error}") from error
        room = self.info["max_context"] - len(ids)
        if room < 1:
            raise RequestError(400, f"the conversation has {len(ids)} tokens, but the model only reads "
                                    f"{self.info['max_context']}")
        limit = min(room, job.max_tokens or DEFAULT_MAX_TOKENS)

        stops = tuple(job.stops) + (RAW_STOPS if mode == "raw" else ())
        parts = ReplyParts(engine.tokenizer, ids, job.emit, stop_token_ids(engine), stops, split=mode == "chat")

        def on_token(token):
            if job.started is None:
                job.started = time.perf_counter()
            job.tokens.append(token)
            return parts.push(token) or job.stopped.is_set()

        metrics = engine.metrics
        before = (metrics.prefill_s, metrics.decode_s, metrics.device_hits, metrics.lookups)
        user_text = next((message["content"] for message in reversed(job.messages) if message["role"] == "user"), None)
        engine.generate_ids(torch.tensor([ids], device=engine.device), limit, job.temperature, stop_at_eos=False,
                            on_token=on_token, user_text=user_text, reuse=True)
        parts.flush()

        prefill_s, decode_s, hits, lookups = (after - start for after, start in zip(
            (metrics.prefill_s, metrics.decode_s, metrics.device_hits, metrics.lookups), before))
        self.last = {"prompt_tokens": len(ids), "reused_tokens": engine.reused_tokens, "tokens": len(job.tokens),
                     "prefill_s": round(prefill_s, 3), "decode_s": round(decode_s, 3),
                     "tok_s": round(len(job.tokens) / decode_s, 1) if decode_s else 0.0,
                     "expert_hit_rate": round(hits / lookups, 4) if lookups else 0.0,
                     "predictor_recall": round(metrics.pred_recall, 4)}
        finished = parts.stopped or job.stopped.is_set()
        return self._result(job, len(ids), "stop" if finished else "length", parts)

    def _result(self, job, prompt_tokens, reason, parts=None) -> dict:
        return {"finish_reason": reason,
                "content": parts.content if parts else "", "reasoning_content": parts.thinking if parts else "",
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(job.tokens),
                          "total_tokens": prompt_tokens + len(job.tokens),
                          "prompt_tokens_details": {"cached_tokens": self.last.get("reused_tokens", 0) if parts else 0}}}

    # The methods below can be called from any thread

    def stop(self, job_id: str | None = None) -> int:
        jobs = [job for job in list(self.jobs.values()) if job_id in (None, job.id)]
        for job in jobs:
            job.stopped.set()
        return len(jobs)

    def stats(self) -> dict:
        out = {"model": self.info, "waiting": max(0, len(self.jobs) - (self.running is not None)),
               "running": None, "last": self.last or None, "memory": {}}
        job = self.running
        if job is not None:
            seconds = time.perf_counter() - job.started if job.started else 0.0
            tokens = len(job.tokens)
            out["running"] = {"id": job.id, "tokens": tokens,
                              "tok_s": round((tokens - 1) / seconds, 1) if tokens > 1 and seconds > 0 else 0.0}
        if torch.cuda.is_available():
            out["memory"]["vram_used_gb"] = round(torch.cuda.memory_reserved() / 2**30, 2)
            out["memory"]["vram_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
        try:
            import psutil

            memory = psutil.virtual_memory()
            out["memory"]["ram_free_gb"] = round(memory.available / 2**30, 1)
            out["memory"]["ram_total_gb"] = round(memory.total / 2**30, 1)
        except ImportError:
            pass
        return out

    def close(self) -> None:
        self.stop()
        self.worker.submit(self.unload)
        self.worker.shutdown(wait=True)


# ---- the web part ----

# Messages as the chat template wants them: text only
def _plain_messages(messages: list[Message]) -> list[dict]:
    out = []
    for message in messages:
        content = message.content
        if isinstance(content, list):
            if any(part.get("type") != "text" for part in content):
                raise RequestError(400, "only text messages are supported")
            content = "".join(str(part.get("text", "")) for part in content)
        plain = {"role": message.role, "content": content or ""}
        if message.reasoning_content:
            plain["reasoning_content"] = message.reasoning_content
        out.append(plain)
    return out


def create_app(load: LoadRequest | None = None) -> FastAPI:
    host = ModelHost()

    @asynccontextmanager
    async def lifespan(_app):
        try:
            if load is not None:
                await on_worker(host.load, load)
            yield
        finally:
            host.close()

    # Only this computer may use the server. A web page the user visits could still send requests to
    # it through their browser, so refuse other host names and pages from other sites.
    app = FastAPI(title="moeprefetch", lifespan=lifespan, dependencies=[Depends(_same_site_only)])
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_NAMES)
    app.state.host = host

    @app.exception_handler(RequestError)
    async def request_error(_request, error):
        return _error(error.status, error.message)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request, error):
        first = error.errors()[0]
        return _error(400, f"{'.'.join(str(part) for part in first['loc'][1:])}: {first['msg']}")

    async def on_worker(function, *args):
        return await asyncio.get_running_loop().run_in_executor(host.worker, function, *args)

    @app.get("/", include_in_schema=False)
    async def page():
        return FileResponse(PAGE)

    @app.get("/health")
    async def health():
        return {"status": "ok", "model": host.info["id"] if host.info else None}

    @app.get("/api/stats")
    async def stats():
        return host.stats()

    @app.post("/api/load")
    async def load_model(request: LoadRequest):
        return await on_worker(_reporting(host.load), request)

    @app.post("/api/unload")
    async def unload_model():
        await on_worker(host.unload)
        return {"status": "ok"}

    @app.post("/api/stop")
    async def stop(request: StopRequest):
        return {"stopped": host.stop(request.id)}

    @app.get("/v1/models")
    async def models():
        info = host.info
        data = [{"id": info["id"], "object": "model", "created": info["loaded_at"], "owned_by": "local"}] if info else []
        return {"object": "list", "data": data}

    @app.post("/v1/chat/completions")
    async def chat(request: ChatRequest, connection: Request):
        if request.n not in (None, 1) or request.tools:
            raise RequestError(400, "only one reply at a time and no tools are supported")
        if host.info is None:
            raise RequestError(409, "no model is loaded")
        stops = [request.stop] if isinstance(request.stop, str) else request.stop or []
        model = host.info["id"]

        # The worker thread hands its text over to this thread's queue
        loop, queue = asyncio.get_running_loop(), asyncio.Queue()
        job = Job(_plain_messages(request.messages), request.max_completion_tokens or request.max_tokens,
                  0.7 if request.temperature is None else request.temperature, [stop for stop in stops if stop],
                  lambda kind, text: loop.call_soon_threadsafe(queue.put_nowait, (kind, text)))
        host.jobs[job.id] = job
        done = asyncio.ensure_future(on_worker(_reporting(host.chat), job))
        done.add_done_callback(lambda future: future.cancelled() or future.exception())  # seen, even if nobody waits

        if not request.stream:
            while not done.done():
                await asyncio.wait([done], timeout=0.5)
                if await connection.is_disconnected():  # nobody is waiting for the reply
                    job.stopped.set()
            result = done.result()
            message = {"role": "assistant", "content": result["content"]}
            if result["reasoning_content"]:
                message["reasoning_content"] = result["reasoning_content"]
            return {"id": job.id, "object": "chat.completion", "created": job.created, "model": model,
                    "choices": [{"index": 0, "message": message, "finish_reason": result["finish_reason"]}],
                    "usage": result["usage"]}

        done.add_done_callback(lambda _: queue.put_nowait(None))

        def chunk(delta=None, reason=None, **extra):
            choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": reason}]
            return _event({"id": job.id, "object": "chat.completion.chunk", "created": job.created, "model": model,
                           "choices": choices, **extra})

        async def events():
            try:
                yield chunk({"role": "assistant", "content": ""})
                while (piece := await queue.get()) is not None:
                    yield chunk({piece[0]: piece[1]})
                try:
                    result = done.result()
                except RequestError as error:
                    yield _event(_error_body(error.status, error.message))
                    return
                yield chunk({}, result["finish_reason"])
                if (request.stream_options or {}).get("include_usage"):
                    yield chunk(usage=result["usage"])
                yield "data: [DONE]\n\n"
            finally:
                job.stopped.set()  # finished, or the caller went away

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    return app


# Browsers name the page a request comes from. Other programs don't, and are fine.
def _same_site_only(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin is not None and urlsplit(origin).netloc != request.headers.get("host"):
        raise RequestError(403, "requests from other websites are not allowed")


# Turn whatever goes wrong with the model into an answer. The engine has already cleaned up.
def _reporting(function):
    def run(*args):
        try:
            return function(*args)
        except RequestError:
            raise
        except torch.OutOfMemoryError as error:
            raise RequestError(507, "out of VRAM: load the model with a smaller gpu_expert_gb") from error
        except Exception as error:
            raise RequestError(500, f"{type(error).__name__}: {error}") from error
    return run


def _event(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _error_body(status: int, message: str) -> dict:
    kind = "invalid_request_error" if status < 500 else "server_error"
    return {"error": {"message": message, "type": kind, "code": status}}


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(_error_body(status, message), status_code=status)


# ---- starting it ----

# Run the server until Ctrl+C
def serve(load: LoadRequest | None, port: int) -> None:
    import uvicorn

    uvicorn.run(create_app(load), host="127.0.0.1", port=port, log_level="info",
                timeout_graceful_shutdown=3)


# The page in a window of its own. Closing the window stops the server.
def open_window(load: LoadRequest | None) -> None:
    import uvicorn
    import webview

    app = create_app(load)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning",
                                           timeout_graceful_shutdown=3))
    thread = threading.Thread(target=server.run, name="server")
    thread.start()
    try:
        while not server.started:
            if not thread.is_alive():
                raise SystemExit("the server could not start")
            time.sleep(0.05)
        port = server.servers[0].sockets[0].getsockname()[1]
        webview.create_window("moeprefetch", f"http://127.0.0.1:{port}", width=1000, height=760)
        webview.start()
    finally:
        app.state.host.stop()
        server.should_exit = True
        thread.join()
