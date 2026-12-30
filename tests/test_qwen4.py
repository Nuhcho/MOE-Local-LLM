"""Qwen4-MoE (text): hybrid attention, hyper-connections and a disk-backed n-gram table."""

import json

import numpy as np
import pytest
import torch
from transformers import DynamicCache

from moeprefetch.model import load_offloaded_model
from moeprefetch.predictors import PREDICTORS
from moeprefetch.tables import DiskEmbedding

from .conftest import make_tiny
from .test_equivalence import DEVICES, greedy

NGRAM = "model.layers.1.ple.ple_embedding.ngram_embedding"


@pytest.fixture(scope="module")
def q4(tmp_path_factory):
    return make_tiny("qwen4_moe", tmp_path_factory.mktemp("q4"))


def _offloaded_greedy(store, device, predictor, ids, steps=6, **options):
    model, runtime, config = load_offloaded_model(store, device=device, predictor=predictor,
                                                  device_slots=3, host_slots=0, workers=2, **options)
    runtime.begin_request()
    kv = DynamicCache(config=config)
    out = model(input_ids=ids, past_key_values=kv, use_cache=True)
    runtime.end_prefill()
    got = [out.logits[:, -1]]
    for _ in range(steps - 1):
        out = model(input_ids=got[-1].argmax(-1).view(1, 1), past_key_values=kv, use_cache=True)
        got.append(out.logits[:, -1])
    runtime.drain_async()
    return torch.stack(got), model, runtime


def test_store_layout(q4):
    _, store = q4
    meta = json.loads((store / "tables" / "tables.json").read_text())
    assert list(meta) == [NGRAM] and meta[NGRAM]["rows"] == 4 * 552
    config = json.loads((store / "config.json").read_text())
    assert config["model_type"] == "qwen4_moe_text"


def test_disk_table_equals_the_embedding(q4):
    reference, store = q4
    meta = json.loads((store / "tables" / "tables.json").read_text())[NGRAM]
    table = DiskEmbedding(store / "tables" / meta["file"], meta["rows"], meta["dim"], meta["dtype"])
    expected = reference.get_submodule(NGRAM).weight
    ids = torch.tensor([[0, 5, 551, 552, 2207]])
    assert torch.equal(table(ids), expected[ids])
    assert torch.equal(table(torch.arange(meta["rows"])), expected)


@torch.inference_mode()
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("predictor", sorted(PREDICTORS))
def test_offloaded_matches_reference(q4, predictor, device):
    reference, store = q4
    reference.to(device)
    ids = torch.randint(3, 128, (1, 12), generator=torch.Generator().manual_seed(1)).to(device)
    expected = greedy(reference, ids, 6, DynamicCache(config=reference.config))
    got, model, runtime = _offloaded_greedy(store, device, predictor, ids)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
    assert runtime.cache.metrics.lookups > 0
    assert isinstance(model.get_submodule(NGRAM), DiskEmbedding)
    runtime.cache.close()
    reference.to("cpu")


@torch.inference_mode()
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm GPU")
def test_engine_generates_with_resident_quant(tmp_path):
    from moeprefetch.generate import Engine

    _, store = make_tiny("qwen4_moe", tmp_path, dtype="bfloat16", quant="nf4")
    for resident_quant in (None, "int8"):
        engine = Engine(store, device="cuda", predictor="lookahead:depth=1,min_prob=0,extra=0",
                        resident_quant=resident_quant)
        ids = torch.randint(3, 128, (1, 9), generator=torch.Generator().manual_seed(2)).cuda()
        first = engine.generate_ids(ids, 8, stop_at_eos=False)
        second = engine.generate_ids(ids, 8, stop_at_eos=False)
        assert len(first) == 8 and first == second  # deterministic, and the hybrid cache is reset per request
        engine.cache.close()


@torch.inference_mode()
@pytest.mark.parametrize("device", DEVICES)
def test_nf4_matches_dequantized_reference(tmp_path, device):
    """NF4 experts, exact path: equal to HF with the dequantized expert weights (fp32)."""
    from moeprefetch.convert import convert

    from .test_quant import dequantized_reference

    _, store = make_tiny("qwen4_moe", tmp_path)
    nf4 = tmp_path / "nf4"
    convert(str(tmp_path / "hf"), nf4, dtype="float32", quant="nf4", log=lambda *_: None)
    reference = dequantized_reference(tmp_path / "hf", nf4).to(device)
    ids = torch.randint(3, 128, (1, 12), generator=torch.Generator().manual_seed(3)).to(device)
    expected = greedy(reference, ids, 6, DynamicCache(config=reference.config))
    got, _, runtime = _offloaded_greedy(nf4, device, "none", ids)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
    runtime.cache.close()


def test_linked_tables_are_never_damaged(tmp_path):
    """Re-converting over a hard-linked table, or linking a store to itself, leaves the source intact."""
    from moeprefetch.convert import convert

    _, first_store = make_tiny("qwen4_moe", tmp_path)
    hf_dir, second_store = str(tmp_path / "hf"), tmp_path / "b"
    table = first_store / "tables" / f"{NGRAM}.bin"
    before = table.read_bytes()
    convert(hf_dir, second_store, dtype="float32", tables_from=first_store, log=lambda *_: None)
    assert (second_store / "tables" / table.name).read_bytes() == before
    convert(hf_dir, second_store, dtype="bfloat16", log=lambda *_: None)  # other dtype, over the link
    assert (second_store / "tables" / table.name).stat().st_size == len(before) // 2
    assert table.read_bytes() == before
    with pytest.raises(ValueError, match="output store itself"):
        convert(hf_dir, first_store, dtype="float32", tables_from=first_store, log=lambda *_: None)
    assert table.read_bytes() == before


# Rows read in parallel are the rows the memory map gives, and bad ids fail loudly
def test_parallel_row_reads(q4):
    _, store = q4
    meta = json.loads((store / "tables" / "tables.json").read_text())[NGRAM]
    table = DiskEmbedding(store / "tables" / meta["file"], meta["rows"], meta["dim"], meta["dtype"])
    for ids in ([0], [5, 551, 552, 2207, 5, 0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12], list(range(40))):
        out = np.empty((len(ids), table.row_bytes), np.uint8)
        table.read_rows(ids, out)
        want = table(torch.tensor(ids)).view(torch.uint8).numpy().reshape(len(ids), -1)
        assert np.array_equal(out, want)
    with pytest.raises(IndexError):
        table.read_rows([meta["rows"]], np.empty((1, table.row_bytes), np.uint8))
    table.close()
    assert not table._open
    table.read_rows([1], np.empty((1, table.row_bytes), np.uint8))  # opens again after close
    table.close()
