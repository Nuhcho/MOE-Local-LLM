"""Damaged checkpoints and stores must give a clear error, never wrong text."""

import json
import shutil
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

import main as cli
from moeprefetch.convert import convert
from moeprefetch.generate import Engine
from moeprefetch.model import load_offloaded_model
from moeprefetch.store import ExpertStore, StoreError, verify_store

from .conftest import make_tiny
from .test_smoke import add_tokenizer

SILENT = dict(log=lambda *_: None)
convert_module = sys.modules["moeprefetch.convert"]  # the package exports a function of the same name


@pytest.fixture(scope="module", params=["float32", "nf4"])
def good(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("good")
    quant = "nf4" if request.param == "nf4" else None
    _, store = make_tiny("olmoe", root, quant=quant)
    add_tokenizer(store)
    return store


@pytest.fixture
def store(good, tmp_path):
    return shutil.copytree(good, tmp_path / "copy")


@pytest.fixture
def checkpoint(tmp_path):
    make_tiny("olmoe", tmp_path)
    return tmp_path / "hf"


def _load(store):
    return load_offloaded_model(store, device="cpu", device_slots=4, host_slots=0)


def _flip_bit(path, offset):
    with open(path, "r+b") as f:
        f.seek(offset)
        byte = f.read(1)[0]
        f.seek(offset)
        f.write(bytes([byte ^ 0x10]))


def _edit_index(store, **changes):
    index = json.loads((store / "index.json").read_text())
    for key, value in changes.items():
        if value is None:
            del index[key]
        else:
            index[key] = value
    (store / "index.json").write_text(json.dumps(index))


# ---- a damaged store doesn't load ----

@pytest.mark.parametrize("name", ["index.json", "experts.bin", "resident.safetensors"])
def test_missing_file(store, name):
    (store / name).unlink()
    with pytest.raises(StoreError, match=name):
        _load(store)


@pytest.mark.parametrize("change", [-1, -4096, 4096])
def test_experts_file_with_the_wrong_size(store, change):
    path = store / "experts.bin"
    size = path.stat().st_size + change
    with open(path, "r+b") as f:
        f.truncate(size)
    with pytest.raises(StoreError, match="experts.bin"):
        _load(store)


@pytest.mark.parametrize("keep", [0, 4, 200, 0.5, 0.99])
def test_cut_off_resident_weights(store, keep):
    path = store / "resident.safetensors"
    size = path.stat().st_size
    with open(path, "r+b") as f:
        f.truncate(int(size * keep) if isinstance(keep, float) else keep)
    with pytest.raises(StoreError, match="resident.safetensors"):
        _load(store)


@pytest.mark.parametrize("text", ["", "{", "[]", "null", '{"hidden": 32}', "\x00\x00\x00"])
def test_unreadable_index(store, text):
    (store / "index.json").write_text(text)
    with pytest.raises(StoreError, match="index.json"):
        _load(store)


@pytest.mark.parametrize("changes", [
    {"hidden": 64}, {"intermediate": 8}, {"num_experts": 4}, {"num_experts": 0}, {"moe_layers": [0, 1]},
    {"moe_layers": []}, {"moe_layers": [0, 0, 1]}, {"record_bytes": 4000}, {"record_bytes": 0},
    {"record_bytes": "big"}, {"dtype": "int4"}, {"quant": "nf5"}, {"hidden": None}, {"surprise": 1},
], ids=str)
def test_index_that_does_not_fit_the_files(store, changes):
    _edit_index(store, **changes)
    with pytest.raises(StoreError, match="index.json|experts.bin"):
        _load(store)


# Same file size, but the records mean something else
def test_index_that_does_not_fit_the_model(store):
    index = json.loads((store / "index.json").read_text())
    _edit_index(store, hidden=index["intermediate"], intermediate=index["hidden"])
    with pytest.raises(StoreError, match="config.json"):
        _load(store)


def test_store_of_another_model(store):
    config = json.loads((store / "config.json").read_text())
    config["num_experts"] = 16
    (store / "config.json").write_text(json.dumps(config))
    with pytest.raises(StoreError, match="config.json"):
        _load(store)


@pytest.mark.parametrize("change", ["missing", "extra", "shape"])
def test_wrong_resident_tensors(store, change):
    path = store / "resident.safetensors"
    state = {k: v.clone() for k, v in load_file(path).items()}
    name = "model.layers.1.mlp.gate.weight"
    if change == "missing":
        del state[name]
    elif change == "extra":
        state["model.layers.9.mlp.gate.weight"] = state[name].clone()
    else:
        state[name] = state[name][:, :-1].clone()
    save_file(state, path)
    with pytest.raises((ValueError, RuntimeError), match="mlp.gate.weight"):
        _load(store)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name", ["lm_head.weight", "model.embed_tokens.weight",
                                  "model.layers.1.self_attn.q_proj.weight"])
def test_wrong_shape_of_a_quantized_resident_tensor(name, tmp_path):
    _, store = make_tiny("olmoe", tmp_path, dtype="bfloat16")
    path = store / "resident.safetensors"
    state = {k: v.clone() for k, v in load_file(path).items()}
    state[name] = state[name][:-2].clone()
    save_file(state, path)
    with pytest.raises((ValueError, RuntimeError), match=name.replace(".", r"\.")):
        load_offloaded_model(store, device="cuda", device_slots=4, host_slots=0, resident_quant="int8")


def test_damaged_disk_table(tmp_path):
    _, store = make_tiny("qwen4_moe", tmp_path)
    table = next((store / "tables").glob("*.bin"))
    with open(table, "r+b") as f:
        f.truncate(table.stat().st_size - 64)
    with pytest.raises(StoreError, match=r"tables"):
        _load(store)
    table.unlink()
    with pytest.raises(StoreError, match=r"tables"):
        _load(store)


# A file that shrinks while the model runs
def test_file_cut_off_after_loading(store):
    expert_store = ExpertStore(store)
    layout = expert_store.layout
    last = (layout.moe_layers[-1], layout.num_experts - 1)
    with open(store / "experts.bin", "r+b") as f:
        f.truncate(layout.offset(*last) + 100)
    buffer = torch.empty(layout.payload_bytes, dtype=torch.uint8)
    with pytest.raises(OSError, match="short read"):
        expert_store.read_into(*last, buffer)
    expert_store.close()


# ---- NaN ----

def test_nan_logits_are_an_error_not_text(store):
    path = store / "resident.safetensors"
    state = {k: v.clone() for k, v in load_file(path).items()}
    state["model.norm.weight"][0] = float("nan")
    save_file(state, path)
    engine = Engine(store, device="cpu", device_slots=4, host_slots=0)
    with pytest.raises(RuntimeError, match="NaN"):
        engine.generate_ids(torch.tensor([[5, 6, 7]]), 4)
    engine.close()


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("name", ["model.layers.1.mlp.experts.3.up_proj.weight", "model.norm.weight"])
@pytest.mark.parametrize("quant", [None, "nf4"])
def test_convert_refuses_nan_and_inf(checkpoint, tmp_path, name, value, quant):
    path = checkpoint / "model.safetensors"
    state = {k: v.clone() for k, v in load_file(path).items()}
    state[name].view(-1)[-1] = value
    save_file(state, path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match=name.replace(".", r"\.")):
        convert(str(checkpoint), tmp_path / "out", quant=quant, **SILENT)
    assert not (tmp_path / "out" / "index.json").exists()


# ---- damaged checkpoints and interrupted conversions ----

@pytest.mark.parametrize("shape", [(32, 16), (16, 31), (15, 32), (512,)])
def test_convert_refuses_a_wrong_expert_shape(checkpoint, tmp_path, shape):
    path = checkpoint / "model.safetensors"
    name = "model.layers.1.mlp.experts.3.up_proj.weight"  # (16, 32)
    state = {k: v.clone() for k, v in load_file(path).items()}
    state[name] = torch.zeros(shape)
    save_file(state, path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match=name.replace(".", r"\.")):
        convert(str(checkpoint), tmp_path / "out", **SILENT)


def test_convert_refuses_a_cut_off_checkpoint(checkpoint, tmp_path):
    path = checkpoint / "model.safetensors"
    with open(path, "r+b") as f:
        f.truncate(path.stat().st_size // 2)
    with pytest.raises(Exception, match="(?i)incomplete|header|safetensor"):
        convert(str(checkpoint), tmp_path / "out", **SILENT)
    assert not (tmp_path / "out" / "index.json").exists()


# Stopping halfway over an older store must not leave something that looks finished
@pytest.mark.parametrize("stop_in", ["_write", "save_file", "_checksums"])
@pytest.mark.parametrize("error", [KeyboardInterrupt, OSError("disk full")])
def test_interrupted_conversion_is_not_a_store(checkpoint, tmp_path, monkeypatch, stop_in, error):
    out = tmp_path / "store"  # converted by make_tiny already
    assert (out / "index.json").exists()

    def stop(*args, **kwargs):
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(convert_module, stop_in, stop)
        with pytest.raises(type(error) if isinstance(error, Exception) else error):
            convert(str(checkpoint), out, **SILENT)

    assert not (out / "index.json").exists()
    with pytest.raises(StoreError, match="index.json"):
        _load(out)

    convert(str(checkpoint), out, **SILENT)  # converting again repairs it
    assert verify_store(out) == []
    _load(out)


# ---- checksums ----

def test_verify_accepts_a_good_store(store):
    assert verify_store(store) == []
    cli.main(["verify", "--store", str(store)])


def test_verify_finds_a_flipped_bit_in_an_expert(store, capsys):
    layout = ExpertStore(store).layout
    _flip_bit(store / "experts.bin", layout.offset(1, 5) + 17)
    problems = verify_store(store)
    assert len(problems) == 1 and "layer 1" in problems[0] and "expert 5" in problems[0]

    with pytest.raises(SystemExit) as stop:
        cli.main(["verify", "--store", str(store)])
    assert stop.value.code == 1
    assert "expert 5" in capsys.readouterr().out


def test_verify_finds_a_flipped_bit_in_the_resident_weights(store):
    path = store / "resident.safetensors"
    _flip_bit(path, path.stat().st_size - 9)
    assert any("resident.safetensors" in p for p in verify_store(store))


def test_verify_finds_a_flipped_bit_in_a_table(tmp_path):
    _, store = make_tiny("qwen4_moe", tmp_path)
    assert verify_store(store) == []
    table = next((store / "tables").glob("*.bin"))
    _flip_bit(table, 1000)
    assert any(table.name in p for p in verify_store(store))


def test_linked_tables_keep_their_checksums(tmp_path):
    _, store = make_tiny("qwen4_moe", tmp_path)
    convert(str(tmp_path / "hf"), tmp_path / "second", dtype="float32", tables_from=store, **SILENT)
    assert verify_store(tmp_path / "second") == []
    _flip_bit(next((tmp_path / "second" / "tables").glob("*.bin")), 1000)
    assert verify_store(tmp_path / "second")


# Stores from before checksums existed still load, and verify says what it couldn't check
def test_store_without_checksums(store, capsys):
    (store / "checksums.json").unlink()
    _load(store)
    with pytest.raises(StoreError, match="convert"):
        verify_store(store)
    with pytest.raises(SystemExit) as stop:
        cli.main(["verify", "--store", str(store)])
    assert stop.value.code == 1


@pytest.mark.parametrize("text", ["", "[]", "{}"])
def test_damaged_checksums(store, text):
    (store / "checksums.json").write_text(text)
    with pytest.raises(StoreError, match="checksums.json"):
        verify_store(store)
