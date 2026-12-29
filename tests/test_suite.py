"""Benchmark suite (bench/suite.py): variant parsing, scoring, and a full run on a tiny model."""

import csv
import json

import pytest

from bench import suite
from bench.suite import answer_region, match_fraction, parse_variant, score

from .conftest import make_tiny
from .test_smoke import add_tokenizer


# ---- pure helpers -----------------------------------------------------------------------------

def test_parse_variant():
    v = parse_variant("nf4-kv0:store=D:/store/q-nf4,kv=0,predictor=lookahead:depth=2")
    # "lookahead:depth=2" keeps its own colon: only the first ':' separates the name
    assert v == {"name": "nf4-kv0", "kind": "offload", "store": "D:/store/q-nf4", "kv": 0.0,
                 "predictor": "lookahead:depth=2"}
    assert parse_variant("hf:hf=D:/Qwen,gpu=9.5") == {"name": "hf", "kind": "hf", "hf": "D:/Qwen", "gpu": 9.5}
    for bad in ("nostore", "x:predictor=none", "x:store=a,hf=b", "x:store=a,colour=red",
                "x:hf=a,kv=0", "x:store=a,kv=lots", ":store=a"):
        with pytest.raises(ValueError):
            parse_variant(bad)


def test_default_variants_and_source(tmp_path):
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    store = tmp_path / "s"
    store.mkdir()
    (store / "source.json").write_text(json.dumps({"source": str(checkpoint)}))
    assert suite.source_checkpoint([None, str(tmp_path / "missing"), str(store)]) == str(checkpoint)
    specs = suite.default_variants("A", "B", "H")
    assert [parse_variant(spec)["name"] for spec in specs] == [
        "bf16", "bf16-noprefetch", "nf4", "nf4-kvstream", "hf-out-of-box"]
    assert parse_variant(specs[3])["kv"] == 0.0 and parse_variant(specs[1])["predictor"] == "none"
    assert suite.default_variants(None, "B", None) == ["nf4:store=B", "nf4-kvstream:store=B,kv=0"]


def test_scoring():
    assert answer_region(" Canberra.\n\nQ: What is 2+2?\nA: 4") == " Canberra."
    assert answer_region(" 391\nQ: next") == " 391"
    assert score(" The answer is CANBERRA.", ["Canberra"]) == 1
    assert score(" Sydney.\n\nQ: capital?\nA: Canberra", ["Canberra"]) == 0  # only the first answer counts
    assert score(" carbon dioxide", ["CO2", "carbon dioxide"]) == 1
    assert score("anything", None) is None and score("anything", []) is None
    assert match_fraction([5, 6, 9], [5, 6, 7]) == pytest.approx(2 / 3)
    assert match_fraction([5, 6, 7], [5, 6, 7]) == 1.0 and match_fraction([1], [2, 3]) == 0.0


def test_load_items_filters(tmp_path):
    file = tmp_path / "p.jsonl"
    file.write_text('{"prompt": "a", "category": "math"}\n\n{"prompt": "b"}\n{"prompt": "c", "category": "math"}\n')
    items = suite.load_items(file)
    assert [item["id"] for item in items] == ["p0", "p1", "p2"] and items[1]["category"] == "misc"
    assert [item["prompt"] for item in suite.load_items(file, categories=["math"])] == ["a", "c"]
    assert len(suite.load_items(file, limit=2)) == 2


def test_bundled_prompts_are_valid():
    items = suite.load_items(suite.HERE / "suite_prompts.jsonl")
    assert len({item["id"] for item in items}) == len(items) >= 10
    assert {"facts", "math", "reasoning", "long-context", "open"} <= {item["category"] for item in items}
    assert all(isinstance(item.get("expect", []), list) for item in items)


# ---- a full run on the tiny model ----------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A tiny qwen2_moe checkpoint, its fp32 store and an NF4 store (both with tokenizers)."""
    from moeprefetch.convert import convert

    root = tmp_path_factory.mktemp("suite")
    _, store = make_tiny("qwen2_moe", root)
    add_tokenizer(store)
    nf4 = root / "nf4"
    convert(str(root / "hf"), nf4, dtype="float32", quant="nf4", log=lambda *_: None)
    add_tokenizer(nf4)
    prompts = root / "prompts.jsonl"
    prompts.write_text("\n".join(json.dumps(prompt) for prompt in [
        {"id": "a", "category": "facts", "prompt": " ".join(f"w{word}" for word in range(10, 30)),
         "expect": ["w"], "max_tokens": 10},
        {"id": "b", "category": "open", "prompt": " ".join(f"w{word}" for word in range(40, 52)), "max_tokens": 7},
    ]))
    return root, store, nf4, prompts


def run_suite(tiny, extra, out):
    root, store, nf4, prompts = tiny
    argv = ["--variant", f"ref:store={store}", "--variant", f"kv0:store={store},kv=0",
            "--variant", f"noprefetch:store={store},predictor=none", "--variant", f"nf4:store={nf4}",
            "--variant", f"hf:hf={root / 'hf'}", "--prompts", str(prompts), "--device", "cpu",
            "--workers", "2", "--out", str(out),
            "--resident-quant", "none",  # exactness vs plain HF needs bf16/fp32 resident weights
            *extra]
    return suite.main(argv)


def test_full_run(tiny, tmp_path):
    out, summary, rows = run_suite(tiny, [], tmp_path / "res")
    by_variant = {variant["variant"]: variant for variant in summary}
    assert list(by_variant) == ["ref", "kv0", "noprefetch", "nf4", "hf"]
    assert not any(variant["error"] for variant in summary)
    assert by_variant["ref"]["kl"] == 0.0 and by_variant["ref"]["top1"] == 1.0 and by_variant["ref"]["match"] == 1.0
    # KV streaming and the predictor never change the numbers: bitwise-equal logits -> KL exactly 0
    for name in ("kv0", "noprefetch"):
        assert by_variant[name]["kl"] == 0.0
        assert by_variant[name]["match"] == 1.0
        assert by_variant[name]["ppl"] == by_variant["ref"]["ppl"]
    assert by_variant["kv0"]["kv_spilled_layers"] == 3 and by_variant["kv0"]["kv_gb_h2d"] >= 0
    assert by_variant["ref"]["kv_spilled_layers"] == 0
    # plain transformers matches the offloaded fp32 model up to float rounding
    assert by_variant["hf"]["kl"] < 1e-6
    assert by_variant["hf"]["match"] == 1.0
    assert by_variant["hf"]["format"].startswith("float32")
    assert by_variant["hf"]["gb_read"] is None and by_variant["ref"]["gb_read"] >= 0
    # NF4 changes the weights, so it differs a little
    assert 0 < by_variant["nf4"]["kl"] < 0.5 and by_variant["nf4"]["format"] == "nf4"
    for variant in summary:
        assert variant["new_tokens"] == 17
        assert variant["prompts"] == 2
        assert variant["scored"] == 1
        assert variant["decode_tok_s"] > 0

    texts = {(row["variant"], row["prompt_id"]): row["text"] for row in rows}
    assert texts[("kv0", "a")] == texts[("ref", "a")] == texts[("hf", "a")]

    with open(out / "summary.csv", encoding="utf-8") as file:
        csv_rows = list(csv.DictReader(file))
    assert [row["variant"] for row in csv_rows] == list(by_variant) and set(suite.SUMMARY_COLS) == set(csv_rows[0])
    with open(out / "prompts.csv", encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 10
    outputs_text = (out / "outputs.md").read_text(encoding="utf-8")
    assert outputs_text.count("**ref**") == 2 and "Expected answer contains: w" in outputs_text
    report_text = (out / "report.txt").read_text(encoding="utf-8")
    assert "Accuracy by category" in report_text and "decode_tok_s" in report_text
    assert json.loads((out / "config.json").read_text())["reference"] == "ref"


def test_failed_variant_is_recorded_and_suite_continues(tiny, tmp_path):
    root, store, _, prompts = tiny
    out, summary, _ = suite.main(["--variant", f"ref:store={store}", "--variant", f"broken:store={tmp_path / 'nope'}",
                                  "--variant", f"again:store={store},kv=0", "--prompts", str(prompts),
                                  "--device", "cpu", "--workers", "2", "--limit", "1", "--out", str(tmp_path / "r")])
    by_variant = {variant["variant"]: variant for variant in summary}
    assert by_variant["broken"]["error"] and not by_variant["again"]["error"] and by_variant["again"]["kl"] == 0.0
    assert "FAILED broken" in (out / "report.txt").read_text(encoding="utf-8")


def test_only_and_overrides(tiny, tmp_path):
    out, summary, rows = run_suite(tiny, ["--only", "nf4", "--max-new-tokens", "3", "--categories", "open",
                                          "--warmup-tokens", "0", "--chat", "off"], tmp_path / "o")
    assert [variant["variant"] for variant in summary] == ["ref", "nf4"]  # the reference always runs
    assert all(row["new_tokens"] == 3 and row["prompt_id"] == "b" for row in rows)
    assert summary[0]["accuracy"] is None  # no scored prompts in "open"


def test_cli(tiny, tmp_path):
    from main import main

    root, store, _, prompts = tiny
    out, summary, _ = main(["suite", "--store", str(store), "--no-hf", "--prompts", str(prompts),
                            "--device", "cpu", "--workers", "2", "--limit", "1", "--out", str(tmp_path / "c")])
    assert [variant["variant"] for variant in summary] == ["bf16", "bf16-noprefetch"]
    assert (out / "summary.csv").exists()


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs CUDA")
def test_full_run_cuda(tiny, tmp_path):
    """On CUDA the transformers run goes through device_map="auto"; KV streaming stays exact."""
    root, store, _, prompts = tiny
    out, summary, _ = suite.main(["--variant", f"ref:store={store}", "--variant", f"kv0:store={store},kv=0",
                                  "--variant", f"hf:hf={root / 'hf'}", "--prompts", str(prompts),
                                  "--device", "cuda", "--workers", "2", "--out", str(tmp_path / "g")])
    by_variant = {variant["variant"]: variant for variant in summary}
    assert not any(variant["error"] for variant in summary)
    assert by_variant["kv0"]["kl"] == 0.0
    assert by_variant["kv0"]["match"] == 1.0
    assert by_variant["kv0"]["kv_spilled_layers"] == 3
    assert by_variant["hf"]["kl"] < 1e-4
    assert "VRAM" in by_variant["hf"]["gpu_budget"]
    assert by_variant["hf"]["peak_vram_gb"] > 0
