"""Text generation with offloaded experts."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, DynamicCache

from . import kv_reuse
from .kv import StreamingKVCache
from .model import load_offloaded_model
from .predictors import PromptInfo
from .tables import DiskEmbedding


PROMPT_PIECE = 2048  # longer prompts are read in pieces of this many tokens, which caps the VRAM they need
SAVED_STATES = 4  # how many earlier messages a conversation with linear attention can go back to


# Model, tokenizer and cache in one object: the easiest way to generate text
class Engine:
    def __init__(self, store_dir: str | Path, kv_gpu_gb: float | None = None, kv_chunk: int = 256,
                 **kwargs):
        # Configs
        self.kv_gpu_gb, self.kv_chunk = kv_gpu_gb, kv_chunk

        # Model
        self.kv = None  # the current request's KV cache
        self._kv_tokens: list[int] = []  # the tokens it holds, if the next request may reuse it
        self._saved: list[kv_reuse.SavedState] = []  # see kv_reuse, oldest first
        self.reused_tokens = 0  # prompt tokens the last request didn't have to read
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

    # The KV cache for a prompt that may continue the last one.
    # Returns the cache, how many tokens it holds, and the next logits if the whole prompt is known.
    def _reuse_kv(self, prompt: list[int]):
        kv, tokens = self.kv, self._kv_tokens
        if kv is None or not tokens:
            return self.new_kv(), 0, None
        # Read at least one token, to get logits
        same = min(kv_reuse.common_prefix(tokens, prompt), len(prompt) - 1)

        if kv_reuse.can_crop(kv):
            if same == 0:
                return self.new_kv(), 0, None
            kv.crop(same - len(tokens))
            return kv, same, None

        if not kv_reuse.can_save(kv):
            return self.new_kv(), 0, None
        # Saved states that are still part of this conversation
        self._saved = [saved for saved in self._saved
                       if saved.tokens == prompt[: len(saved.tokens)]]
        if same == len(tokens):
            state = kv_reuse.save(kv, tokens, self.device)  # go on from the end
        elif self._saved:
            state = self._saved[-1]
        else:
            return self.new_kv(), 0, None
        self.kv = kv_reuse.restore(self.config, kv, state)
        length = len(state.tokens)
        return self.kv, length, state.logits if length == len(prompt) else None

    # Free the current KV cache
    def close_kv(self) -> None:
        if isinstance(self.kv, StreamingKVCache):
            self.kv.close()
        self.kv = None
        self._kv_tokens, self._saved = [], []

    # Generate token ids for a prompt. on_token(token) is called for each one and may return True to stop.
    # reuse=True keeps the KV cache for the next request, which then only reads the tokens that differ.
    @torch.inference_mode()
    def generate_ids(self, input_ids: torch.Tensor, max_new_tokens: int = 128,
                     temperature: float = 0.0, stop_at_eos: bool = True, on_token=None,
                     user_text: str | None = None, reuse: bool = False) -> list[int]:
        if input_ids.shape[-1] == 0:
            raise ValueError("the prompt is empty: the model needs at least one token")
        try:
            return self._generate_ids(input_ids, max_new_tokens, temperature, stop_at_eos, on_token,
                                      user_text, reuse)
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
                      user_text, reuse) -> list[int]:
        metrics = self.metrics

        # Tokens that end the reply
        eos_ids = self.config.eos_token_id
        eos_ids = (set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
                   if stop_at_eos and eos_ids is not None else set())
        # Start from the last request's cache if this prompt continues it
        prompt = input_ids[0].tolist()
        kv, start, logits = self._reuse_kv(prompt) if reuse else (self.new_kv(), 0, None)
        self._kv_tokens = []  # not known again until this request is done
        self.reused_tokens = start

        num_user_tokens = (len(self.tokenizer(user_text, add_special_tokens=False).input_ids)
                           if user_text else None)

        self.runtime.begin_request(PromptInfo(len(prompt) - start, user_text, num_user_tokens))

        # Prefill
        start_time = time.perf_counter()
        if logits is None:
            for piece in input_ids[:, start:].split(PROMPT_PIECE, dim=1):
                logits = self.model(input_ids=piece, past_key_values=kv, use_cache=True,
                                    logits_to_keep=1).logits[:, -1]
        self.cache.streams.synchronize()
        metrics.prefill_s += time.perf_counter() - start_time
        if logits.isnan().any():  # argmax would quietly turn this into wrong text
            raise RuntimeError("the model's output is NaN, so its store may be damaged. "
                               "Check it with: python main.py verify --store <store>")
        self.runtime.end_prefill()

        # Linear attention can't go back later, so save its state now
        if reuse and not kv_reuse.can_crop(kv) and kv_reuse.can_save(kv) and start < len(prompt):
            saved = kv_reuse.save(kv, prompt, "cpu")
            saved.logits = logits.clone()
            self._saved = (self._saved + [saved])[-SAVED_STATES:]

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
        if reuse:
            self._kv_tokens = prompt + out[:-1]  # the last token was never fed to the model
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

    # New conversation: drop the KV cache, and predictors forget what they kept across requests
    def reset_session(self) -> None:
        self.close_kv()
        self.runtime.reset_session()

    # Free the graphs and buffers and stop the reader threads
    def close(self) -> None:
        if self._step:
            self._step.close()
        self._step = None
        self.close_kv()
        self.cache.close()
        for module in self.model.modules():
            if isinstance(module, DiskEmbedding):
                module.close()
