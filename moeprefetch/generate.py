"""Text generation with offloaded experts."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, DynamicCache

from .kv import StreamingKVCache
from .model import load_offloaded_model
from .predictors import PromptInfo


class Engine:
    """Model + tokenizer + cache in one object: the easiest way to generate text."""

    # Function: __init__
    # Params:
    #     store_dir (str | Path): a store made by `convert` (must include tokenizer files).
    #     kv_gpu_gb (float | None): VRAM budget for the KV cache in GiB. None = all on the
    #         device (default): on CUDA a StreamingKVCache without a limit (preallocated, grows
    #         kv_chunk tokens at a time; HF's DynamicCache copies the whole cache every token),
    #         elsewhere HF's DynamicCache. A number = StreamingKVCache: layers beyond the budget
    #         live in pinned RAM and are streamed back one layer ahead.
    #     kv_chunk (int): StreamingKVCache capacity step in tokens.
    #     **kwargs: passed to load_offloaded_model (device, predictor, gpu_expert_gb,
    #         host_expert_gb, device_slots, host_slots, workers, bypass_page_cache).
    # Returns:
    #     None
    # Description:
    #     Loads the offloaded model and the tokenizer, and exposes the cache and metrics.
    # Usage:
    #     engine = Engine("store/granite", predictor="combined", gpu_expert_gb=3)
    #     engine = Engine("D:/store/qwen15moe-nf4", kv_gpu_gb=0.5)   # KV streamed past 0.5 GB
    def __init__(self, store_dir: str | Path, kv_gpu_gb: float | None = None, kv_chunk: int = 256,
                 **kwargs):
        self.kv_gpu_gb, self.kv_chunk = kv_gpu_gb, kv_chunk
        self.kv = None  # the current request's KV cache
        self.model, self.runtime, self.config = load_offloaded_model(store_dir, kv_gpu_gb=kv_gpu_gb, **kwargs)
        self.cache = self.runtime.cache
        self.metrics = self.cache.metrics
        self.device = self.cache.device
        self.tokenizer = AutoTokenizer.from_pretrained(store_dir)
        self._step = None  # DecodeStep (CUDA graphs), built on first decode; False = not usable

    # Function: encode
    # Params:
    #     prompt (str): user text.
    #     chat (bool): wrap it in the model's chat template if it has one.
    # Returns:
    #     Tensor [1, n]: token ids on the model's device.
    # Description:
    #     Tokenizes the prompt (as a single user message when chat=True).
    # Usage:
    #     ids = engine.encode("Write a haiku", chat=False)
    def encode(self, prompt: str, chat: bool = True) -> torch.Tensor:
        tok = self.tokenizer
        if chat and tok.chat_template:
            ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                          add_generation_prompt=True, return_dict=False)
        else:
            ids = tok(prompt).input_ids
        return torch.tensor([ids], device=self.device)

    # Function: new_kv
    # Params:
    #     none
    # Returns:
    #     Cache: an empty KV cache for one request (StreamingKVCache, or DynamicCache off CUDA
    #         without kv_gpu_gb). The previous request's cache is freed first. Both give the
    #         same logits bitwise (tests/test_kv.py).
    # Description:
    #     One place that decides how the KV cache is stored.
    # Usage:
    #     kv = engine.new_kv(); engine.model(input_ids=ids, past_key_values=kv, use_cache=True)
    def new_kv(self):
        self.close_kv()
        hybrid = any(t != "full_attention" for t in (getattr(self.config, "layer_types", None) or []))
        if hybrid or not self.runtime.adapter.plain_kv:  # recurrent states or latent keys: only HF's cache fits
            self.kv = DynamicCache(config=self.config)
        elif self.kv_gpu_gb is None and self.device.type != "cuda":
            self.kv = DynamicCache(config=self.config)
        else:
            self.kv = StreamingKVCache(self.config.num_hidden_layers, self.device, self.kv_gpu_gb,
                                       chunk=self.kv_chunk, metrics=self.metrics)
        return self.kv

    # Function: close_kv
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Frees the current KV cache (VRAM and pinned RAM) if there is one.
    # Usage:
    #     engine.close_kv()
    def close_kv(self) -> None:
        if isinstance(self.kv, StreamingKVCache):
            self.kv.close()
        self.kv = None

    # Function: generate_ids
    # Params:
    #     input_ids (Tensor [1, n]): the prompt's token ids.
    #     max_new_tokens (int): stop after this many generated tokens.
    #     temperature (float): 0 = greedy (argmax); > 0 = sample from
    #         p_i = exp(z_i / T) / sum_j exp(z_j / T)   (z = logits, T = temperature).
    #     stop_at_eos (bool): stop at an end-of-sequence token.
    #     on_token (callable | None): called with each new token id (for streaming); if it
    #         returns True, generation stops after that token.
    #     user_text (str | None): the newest user message, for predictors that read it
    #         (SemanticPredictor). Chat front-ends pass the latest turn, not the whole history.
    # Returns:
    #     list[int]: the generated token ids (including the EOS token if one was produced).
    # Description:
    #     Runs prefill on the whole prompt, then decodes one token at a time with a KV cache.
    #     Records prefill_s, decode_s and tokens in the metrics; decode_tok_s = tokens / decode_s.
    # Usage:
    #     out = engine.generate_ids(engine.encode(prompt), 64, stop_at_eos=False)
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
        m = self.metrics
        eos = self.config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos]) if stop_at_eos and eos is not None else set()
        kv = self.new_kv()
        n_user = (len(self.tokenizer(user_text, add_special_tokens=False).input_ids)
                  if user_text else None)
        self.runtime.begin_request(PromptInfo(input_ids.shape[-1], user_text, n_user))

        t0 = time.perf_counter()
        logits = self.model(input_ids=input_ids, past_key_values=kv, use_cache=True,
                            logits_to_keep=1).logits[:, -1]
        self.cache.streams.synchronize()
        m.prefill_s += time.perf_counter() - t0
        if logits.isnan().any():  # argmax would quietly turn this into wrong text
            raise RuntimeError("the model's output is NaN, so its store may be damaged. "
                               "Check it with: python main.py verify --store <store>")
        self.runtime.end_prefill()

        out: list[int] = []
        t0 = time.perf_counter()
        for _ in range(max_new_tokens):
            if temperature > 0:
                # sample from p = softmax(logits / T)
                nxt = torch.multinomial(torch.softmax(logits.float() / temperature, -1), 1)[0]
            else:
                nxt = logits.argmax(-1)  # greedy: argmax_i logits_i
            tok = int(nxt)
            out.append(tok)
            stop = bool(on_token(tok)) if on_token else False  # callback may ask to stop
            if stop or tok in eos or len(out) == max_new_tokens:
                break
            logits = self.decode_logits(nxt, kv)
        self.runtime.drain_async()  # sync-free decode: finish the cache bookkeeping
        self.cache.streams.synchronize()
        m.decode_s += time.perf_counter() - t0
        m.tokens += len(out)
        return out

    # Function: decode_logits
    # Params:
    #     nxt (Tensor [1] or [1, 1] long): the token just chosen (on the device).
    #     kv: the request's KV cache (prefilled).
    # Returns:
    #     Tensor [1, vocab]: logits for the token after it.
    # Description:
    #     On CUDA, runs decode_step.DecodeStep: the fixed-shape parts of each layer replay as
    #     CUDA graphs (bitwise equal to the plain forward, far fewer launches). Elsewhere, or
    #     with MOE_NO_GRAPHS=1 or an unsupported model, the plain HF forward.
    # Usage:
    #     logits = engine.decode_logits(logits.argmax(-1), kv)
    def decode_logits(self, nxt: torch.Tensor, kv) -> torch.Tensor:
        if self._step is None:
            from .decode_step import DecodeStep, graphs_enabled, supported
            ok = graphs_enabled(self.device) and supported(self.model, self.config) is None
            self._step = DecodeStep(self.model, self.runtime, self.config, graphs=True) if ok else False
        if self._step:
            logits = self._step(nxt.view(1, 1), kv)
        else:
            logits = self.model(input_ids=nxt.view(1, 1), past_key_values=kv, use_cache=True).logits[:, -1]
        self.runtime.end_token()  # sync-free: rebalance the VRAM set every few tokens
        return logits

    # Function: generate
    # Params:
    #     prompt (str): user text.
    #     max_new_tokens (int): stop after this many tokens.
    #     temperature (float): 0 = greedy, > 0 = sampling (see generate_ids).
    #     chat (bool): apply the chat template.
    #     stream (bool): print text as it is generated.
    # Returns:
    #     str: the generated text (special tokens removed).
    # Description:
    #     encode -> generate_ids -> decode. When streaming, re-decodes the whole output each
    #     step and prints only the new part, so multi-token characters print correctly.
    # Usage:
    #     print(engine.generate("The capital of France is", 20, chat=False))
    def generate(self, prompt: str, max_new_tokens: int = 128, temperature: float = 0.0,
                 chat: bool = True, stream: bool = False) -> str:
        ids = self.encode(prompt, chat)
        printed = ""
        out: list[int] = []

        # Function: on_token
        # Params:
        #     tok (int): the newly generated token id.
        # Returns:
        #     None
        # Description:
        #     Collects the token and, when streaming, prints the newly decoded text.
        # Usage:
        #     passed to generate_ids(on_token=on_token)
        def on_token(tok):
            nonlocal printed
            out.append(tok)
            if stream:
                text = self.tokenizer.decode(out, skip_special_tokens=True)
                print(text[len(printed):], end="", flush=True)
                printed = text

        self.generate_ids(ids, max_new_tokens, temperature, on_token=on_token, user_text=prompt)
        if stream:
            print()
        return self.tokenizer.decode(out, skip_special_tokens=True)

    # Function: reset_session
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     A new conversation starts: predictors forget what they kept across requests
    #     (SemanticPredictor's topic-drift estimate and session profile).
    # Usage:
    #     engine.reset_session()   # e.g. when a chat is cleared
    def reset_session(self) -> None:
        self.runtime.reset_session()

    # Function: close
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Frees the recorded graphs, the KV buffers and the expert buffers, and stops the
    #     reader threads (see ExpertCache.close).
    # Usage:
    #     engine.close()   # when done
    def close(self) -> None:
        if self._step:
            self._step.close()
        self._step = None
        self.close_kv()
        self.cache.close()
