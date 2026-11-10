"""Text generation with offloaded experts."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, DynamicCache

from .model import load_offloaded_model


class Engine:
    def __init__(self, store_dir: str | Path, **kwargs):
        self.model, self.runtime, self.config = load_offloaded_model(store_dir, **kwargs)
        self.cache = self.runtime.cache
        self.metrics = self.cache.metrics
        self.device = self.cache.device
        self.tokenizer = AutoTokenizer.from_pretrained(store_dir)

    def encode(self, prompt: str, chat: bool = True) -> torch.Tensor:
        tok = self.tokenizer
        if chat and tok.chat_template:
            ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                          add_generation_prompt=True, return_dict=False)
        else:
            ids = tok(prompt).input_ids
        return torch.tensor([ids], device=self.device)

    @torch.inference_mode()
    def generate_ids(self, input_ids: torch.Tensor, max_new_tokens: int = 128,
                     temperature: float = 0.0, stop_at_eos: bool = True, on_token=None) -> list[int]:
        m = self.metrics
        eos = self.config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos]) if stop_at_eos and eos is not None else set()
        kv = DynamicCache(config=self.config)
        self.runtime.begin_request()

        t0 = time.perf_counter()
        logits = self.model(input_ids=input_ids, past_key_values=kv, use_cache=True,
                            logits_to_keep=1).logits[:, -1]
        self.cache.streams.synchronize()
        m.prefill_s += time.perf_counter() - t0
        self.runtime.end_prefill()

        out: list[int] = []
        t0 = time.perf_counter()
        for _ in range(max_new_tokens):
            if temperature > 0:
                nxt = torch.multinomial(torch.softmax(logits.float() / temperature, -1), 1)[0]
            else:
                nxt = logits.argmax(-1)
            tok = int(nxt)
            out.append(tok)
            if on_token:
                on_token(tok)
            if tok in eos or len(out) == max_new_tokens:
                break
            logits = self.model(input_ids=nxt.view(1, 1), past_key_values=kv,
                                use_cache=True).logits[:, -1]
        self.cache.streams.synchronize()
        m.decode_s += time.perf_counter() - t0
        m.tokens += len(out)
        return out

    def generate(self, prompt: str, max_new_tokens: int = 128, temperature: float = 0.0,
                 chat: bool = True, stream: bool = False) -> str:
        ids = self.encode(prompt, chat)
        printed = ""
        out: list[int] = []

        def on_token(tok):
            nonlocal printed
            out.append(tok)
            if stream:
                text = self.tokenizer.decode(out, skip_special_tokens=True)
                print(text[len(printed):], end="", flush=True)
                printed = text

        self.generate_ids(ids, max_new_tokens, temperature, on_token=on_token)
        if stream:
            print()
        return self.tokenizer.decode(out, skip_special_tokens=True)

    def close(self) -> None:
        self.cache.close()
