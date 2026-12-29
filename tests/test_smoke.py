"""End-to-end smoke tests: the real entry points (Engine, bench, CLI) on tiny models.

The equivalence tests prove outputs are exact; these check that the pieces around them run
and that predictors actually predict (a predictor returning nothing still passes equivalence).
"""

import argparse

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import DynamicCache, PreTrainedTokenizerFast

from moeprefetch.model import load_offloaded_model
from moeprefetch.predictors import PREDICTORS, make_predictor

from .conftest import CONFIGS, make_tiny

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA/ROCm GPU"))]
# predictors that look at upcoming layers and must hit at least some of them
LOOKING = sorted(set(PREDICTORS) - {"none"})


def add_tokenizer(store_dir) -> None:
    """A word-level tokenizer over the tiny vocab, built offline (ids 0-2 are pad/bos/eos)."""
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    vocab.update({f"w{index}": index for index in range(4, 128)})
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", bos_token="<s>",
                            eos_token="</s>", unk_token="<unk>").save_pretrained(store_dir)


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    """One converted tiny store (with tokenizer) per architecture, shared by this module."""
    out = {}
    for name in sorted(CONFIGS):
        _, store = make_tiny(name, tmp_path_factory.mktemp(name))
        add_tokenizer(store)
        out[name] = store
    return out


PROMPT = " ".join(f"w{i}" for i in range(10, 30))


def decode_steps(store, predictor, device, steps=12, **options):
    model, runtime, config = load_offloaded_model(store, device=device, predictor=predictor,
                                                  workers=2, **options)
    # count the predictions made while decoding, outside the prefill warm-up
    pred = runtime.predictor
    runtime.decode_predictions = 0
    on_layer = pred.on_layer

    def counting(layer, routing, residual, decoding, **options):
        keys = on_layer(layer, routing, residual, decoding, **options)
        if decoding:
            runtime.decode_predictions += len(keys)
        return keys

    pred.on_layer = counting
    ids = torch.randint(4, 128, (1, 16), generator=torch.Generator().manual_seed(3)).to(runtime.cache.device)
    with torch.inference_mode():
        runtime.begin_request()
        kv = DynamicCache(config=config)
        out = model(input_ids=ids, past_key_values=kv, use_cache=True)
        runtime.end_prefill()
        for _ in range(steps):
            next_token = out.logits[:, -1].argmax(-1).view(1, 1)
            out = model(input_ids=next_token, past_key_values=kv, use_cache=True)
        runtime.cache.streams.synchronize()
    return runtime


@pytest.mark.parametrize("arch", sorted(CONFIGS))
@pytest.mark.parametrize("predictor", LOOKING)
def test_predictors_actually_predict(stores, arch, predictor):
    runtime = decode_steps(stores[arch], predictor, "cpu", device_slots=3, host_slots=0)
    metrics = runtime.cache.metrics
    assert metrics.pred_demand > 0
    assert metrics.pred_hits > 0, f"{predictor} never predicted an expert that was used"
    assert runtime.decode_predictions > 0, f"{predictor} made no predictions while decoding"
    runtime.cache.close()


def test_none_predictor_predicts_nothing(stores):
    runtime = decode_steps(stores["olmoe"], "none", "cpu", device_slots=3, host_slots=0)
    assert runtime.cache.metrics.pred_hits == 0
    assert runtime.cache.metrics.prefetch_issued == 0
    runtime.cache.close()


@pytest.mark.parametrize("spec", ["lookahead:depth=2", "lookahead:depth=2,extra=1,min_prob=0.0",
                                  "combined:depth=2", "prompt_profile:depth=1"])
def test_predictor_params_deeper_lookahead(stores, spec):
    runtime = decode_steps(stores["qwen2_moe"], spec, "cpu", device_slots=4, host_slots=4)
    assert runtime.cache.metrics.pred_hits > 0
    runtime.cache.close()


def test_make_predictor_parses_params():
    predictor = make_predictor("combined:depth=2,extra=1,min_prob=0.05")
    assert (predictor.depth, predictor.extra, predictor.min_prob) == (2, 1, 0.05)
    with pytest.raises(ValueError):
        make_predictor("nope")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_engine_generates(stores, arch, device):
    from moeprefetch.generate import Engine

    engine = Engine(stores[arch], device=device, predictor="combined", device_slots=3,
                    host_slots=6, workers=2, bypass_page_cache=True)
    ids = engine.encode(PROMPT, chat=False)
    out = engine.generate_ids(ids, 8, stop_at_eos=False)
    assert len(out) == 8 and all(0 <= token < 128 for token in out)
    # sampling path, and decoding back to text
    assert isinstance(engine.generate(PROMPT, 4, temperature=0.8, chat=False), str)
    stats = engine.metrics.summary()
    assert stats["tokens"] == 12 and stats["lookups"] > 0 and stats["decode_tok_s"] > 0
    engine.close()
    assert engine.cache.dev_buf is None and engine.cache.host_buf is None


@pytest.mark.parametrize("device", DEVICES)
def test_bench_runs_configs_back_to_back(stores, device):
    """Several configs in a row, each allocating (pinned) host tiers, like `main.py bench`."""
    from bench.run_bench import run_config

    args = argparse.Namespace(device=device, max_new_tokens=6, workers=2, page_cache=False,
                              host_gb=0.0)
    prompts = [{"prompt": PROMPT}, {"prompt": "w5 w6 w7"}]
    for host_gb in (0.0, 0.001):
        args.host_gb = host_gb
        for predictor in ("none", "lookahead", "combined"):
            for fraction in (0.15, 0.5):
                row = run_config(str(stores["mixtral"]), predictor, fraction, prompts, args)
                assert row["tokens"] == 12
                assert row["predictor"] == predictor and row["budget"] == fraction
                if predictor != "none":
                    assert row["pred_recall"] > 0


def test_bench_cli_writes_csv(stores, tmp_path, capsys):
    from bench.run_bench import main as bench_main

    prompts = tmp_path / "p.jsonl"
    prompts.write_text('{"prompt": "w10 w11 w12"}\n')
    out = tmp_path / "res.csv"
    bench_main(["--store", str(stores["olmoe"]), "--predictors", "none", "combined",
                "--budgets", "0.3", "--prompts", str(prompts), "--max-new-tokens", "4",
                "--device", "cpu", "--workers", "2", "--out", str(out)])
    lines = out.read_text().splitlines()
    assert len(lines) == 3 and "pred_recall" in lines[0]
    assert "combined" in capsys.readouterr().out


def test_generate_cli(stores, capsys):
    import main

    main.main(["generate", "--store", str(stores["granitemoe"]), "-p", PROMPT, "--no-chat",
               "--device", "cpu", "--predictor", "lookahead:depth=2", "--max-new-tokens", "5",
               "--gpu-expert-gb", "0.0001", "--workers", "2", "--stats"])
    stderr = capsys.readouterr().err
    assert "predictor=lookahead:depth=2" in stderr and '"tokens": 5' in stderr


def test_profile_decode_runs(stores, tmp_path):
    from bench.profile_decode import LABELS, main as profile_main

    rows = profile_main(["--store", str(stores["qwen2_moe"]), "--device", "cpu", "--workers", "2",
                         "--predictors", "none", "combined", "--steps", "2", "--warmup", "1",
                         "--prompt", PROMPT, "--out", str(tmp_path)])
    assert [row["predictor"] for row in rows] == ["none", "combined"]
    for row in rows:
        assert row["wall_ms"] > 0 and row["step_cpu_ms"] > 0
        assert {"moe.block", "moe.route_sync", "moe.cache_get", "moe.expert_matmul",
                "moe.shared_expert"} <= set(row["labels"]) <= set(LABELS)
        assert (tmp_path / row["trace"]).stat().st_size > 0
    assert "moe.predictor" in rows[1]["labels"]
    assert "predictor=combined" in (tmp_path / "report.txt").read_text(encoding="utf-8")


def test_convo_replay_runs(stores, tmp_path):
    import json

    from bench.conversations import main as convo_main

    convos = tmp_path / "c.jsonl"
    convos.write_text("\n".join(json.dumps(conversation) for conversation in [
        {"id": "a", "persona": "focused", "style": "x", "turns": ["w10 w11 w12", "w10 w11 w13", "w10 w12"]},
        {"id": "b", "persona": "switcher", "style": "y", "turns": ["w20 w21", "w40 w41 w42"]},
    ]))
    rows = convo_main(["--store", str(stores["olmoe"]), "--device", "cpu", "--workers", "2",
                       "--predictors", "none", "semantic", "--conversations", str(convos),
                       "--max-new-tokens", "3", "--out", str(tmp_path / "out")])
    assert len(rows) == 2 * 5
    by_pred = {predictor: [row["tokens"] for row in rows if row["predictor"] == predictor]
               for predictor in ("none", "semantic")}
    assert by_pred["none"] == by_pred["semantic"]  # same text, only loading differs
    semantic = [row for row in rows if row["predictor"] == "semantic"]
    assert all(row["drift"] is not None for row in semantic)
    assert semantic[0]["text_drift"] is None and semantic[1]["text_drift"] is not None  # 1st turn has no previous
    report = (tmp_path / "out" / "report.txt").read_text(encoding="utf-8")
    assert "semantic predictor, per turn" in report and "switcher" in report
