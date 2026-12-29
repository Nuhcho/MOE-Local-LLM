"""Text generation with offloaded experts."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, DynamicCache

from .kv import StreamingKVCache
from .model import load_offloaded_model
from .predictors import PromptInfo


# Model, tokenizer and cache in one object: the easiest way to generate text
class Engine:
    def __init__(self, store_dir: str | Path, kv_gpu_gb: float | None = None, kv_chunk: int = 256,
                 **kwargs):
        # Configs
        self.kv_gpu_gb, self.kv_chunk = kv_gpu_gb, kv_chunk

        # Model
        self.kv = None  # the current request's KV cache
        self.model, self.runtime, self.config = load_offloaded_model(store_dir, kv_gpu_gb=kv_gpu_gb, **kwargs)
        self.cache = self.runtime.cache
        self.metrics = self.cache.metrics
        self.device = self.cache.device
        self.tokenizer = AutoTokenizer.from_pretrained(store_dir)

        self._step = None  # DecodeStep, made at the first decoded token; False = can't be used

    # Prompt to token ids (as one user message with chat=True)
    def encode(self, prompt: str, chat: bool = True) -> torch.Tensor:
        tokenizer = self.tokenizer
        if chat and tokenizer.chat_template:
            ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                add_generation_prompt=True, return_dict=False)
        else:
            ids = tokenizer(prompt).input_ids
        return torch.tensor([ids], device=self.device)

    # Make the KV cache for a new request
    def new_kv(self):
        self.close_kv()
        hybrid = any(kind != "full_attention" for kind in (getattr(self.config, "layer_types", None) or []))
        # Recurrent states or latent keys only fit in HF's cache
        if hybrid or not self.runtime.adapter.plain_kv:
            self.kv = DynamicCache(config=self.config)
        elif self.kv_gpu_gb is None and self.device.type != "cuda":
            self.kv = DynamicCache(config=self.config)
        else:
            self.kv = StreamingKVCache(self.config.num_hidden_layers, self.device, self.kv_gpu_gb,
                                       chunk=self.kv_chunk, metrics=self.metrics)
        return self.kv

    # Free the current KV cache
    def close_kv(self) -> None:
        if isinstance(self.kv, StreamingKVCache):
            self.kv.close()
        self.kv = None

    # Generate token ids for a prompt. on_token(token) is called for each one and may return True to stop.
    @torch.inference_mode()
    def generate_ids(self, input_ids: torch.Tensor, max_new_tokens: int = 128,
                     temperature: float = 0.0, stop_at_eos: bool = True, on_token=None,
                     user_text: str | None = None) -> list[int]:
        if input_ids.shape[-1] == 0:
            raise ValueError("the prompt is empty: the model needs at least one token")
        try:
            return self._generate_ids(input_ids, max_new_tokens, temperature, stop_at_eos, on_token, user_text)
        except BaseException:  # also Ctrl+C
            self._recover()
            raise

    # After a request stopped halfway: drop its state, so the next one starts clean
    def _recover(self) -> None:
        if self._step:
            self._step.close()
        self._step = None
        self.close_kv()
        self.runtime.abort()

    def _generate_ids(self, input_ids, max_new_tokens, temperature, stop_at_eos, on_token,
                      user_text) -> list[int]:
        metrics = self.metrics

        # Tokens that end the reply
        eos_ids = self.config.eos_token_id
        eos_ids = (set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
                   if stop_at_eos and eos_ids is not None else set())
        kv = self.new_kv()
        num_user_tokens = (len(self.tokenizer(user_text, add_special_tokens=False).input_ids)
                           if user_text else None)

        self.runtime.begin_request(PromptInfo(input_ids.shape[-1], user_text, num_user_tokens))

        # Prefill
        start_time = time.perf_counter()
        logits = self.model(input_ids=input_ids, past_key_values=kv, use_cache=True,
                            logits_to_keep=1).logits[:, -1]
        self.cache.streams.synchronize()
        metrics.prefill_s += time.perf_counter() - start_time
        if logits.isnan().any():  # argmax would quietly turn this into wrong text
            raise RuntimeError("the model's output is NaN, so its store may be damaged. "
                               "Check it with: python main.py verify --store <store>")
        self.runtime.end_prefill()

        # Decode
        out: list[int] = []
        start_time = time.perf_counter()
        for _ in range(max_new_tokens):
            if temperature > 0:
                # Sample
                probs = torch.softmax(logits.float() / temperature, -1)
                next_token = torch.multinomial(probs, 1)[0]
            else:
                next_token = logits.argmax(-1)
            token = int(next_token)
            out.append(token)
            stop = bool(on_token(token)) if on_token else False
            if stop or token in eos_ids or len(out) == max_new_tokens:
                break
            logits = self.decode_logits(next_token, kv)
        self.runtime.drain_async()  # finish the sync-free bookkeeping
        self.cache.streams.synchronize()
        metrics.decode_s += time.perf_counter() - start_time

        metrics.tokens += len(out)
        return out

    # Logits after one more token. With CUDA graphs this returns a buffer that the next call overwrites,
    # so clone() it to keep it.
    def decode_logits(self, next_token: torch.Tensor, kv) -> torch.Tensor:
        if self._step is None:
            from .qwen4_step import make_step
            self._step = make_step(self.model, self.runtime, self.config) or False
        if self._step:
            logits = self._step(next_token.view(1, 1), kv)
        else:
            logits = self.model(input_ids=next_token.view(1, 1), past_key_values=kv, use_cache=True).logits[:, -1]
        self.runtime.end_token()
        return logits

    # Prompt text in, reply text out
    def generate(self, prompt: str, max_new_tokens: int = 128, temperature: float = 0.0,
                 chat: bool = True, stream: bool = False) -> str:
        ids = self.encode(prompt, chat)
        printed = ""
        out: list[int] = []

        # Decode everything again each time, so characters made of several tokens print correctly
        def on_token(token):
            nonlocal printed
            out.append(token)
            if stream:
                text = self.tokenizer.decode(out, skip_special_tokens=True)
                print(text[len(printed):], end="", flush=True)
                printed = text

        self.generate_ids(ids, max_new_tokens, temperature, on_token=on_token, user_text=prompt)
        if stream:
            print()
        return self.tokenizer.decode(out, skip_special_tokens=True)

    # New conversation: predictors forget what they kept across requests
    def reset_session(self) -> None:
        self.runtime.reset_session()

    # Free the graphs and buffers and stop the reader threads
    def close(self) -> None:
        if self._step:
            self._step.close()
        self._step = None
        self.close_kv()
        self.cache.close()
