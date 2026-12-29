"""Default expert budgets (model.default_budgets / auto_host_gb), with VRAM and RAM faked."""

import builtins
import sys
from types import SimpleNamespace

import pytest
import torch

from moeprefetch import model
from moeprefetch.model import HOST_FALLBACK_GB, VRAM_RESERVE_GB, auto_host_gb, default_budgets

GiB = 2**30
CUDA = torch.device("cuda")


class FakeDir:
    """A folder whose files only report a size: `(d / name).stat().st_size` (no disk space used)."""

    def __init__(self, **sizes_gb):
        self.sizes = {name.replace("_", "."): size for name, size in sizes_gb.items()}

    def __truediv__(self, name):
        return SimpleNamespace(stat=lambda: SimpleNamespace(st_size=int(self.sizes[name] * GiB)))


# A stand-in for ExpertStore: default_budgets only reads layout.total_bytes and
# root/resident.safetensors.
def fake_store(total_gb, resident_gb):
    return SimpleNamespace(root=FakeDir(resident_safetensors=resident_gb),
                           layout=SimpleNamespace(total_bytes=int(total_gb * GiB)))


@pytest.fixture
def machine(monkeypatch):
    """Set free VRAM / available RAM in GiB: machine(vram=10.8, ram=50)."""
    def set_(vram=10.8, ram=50.0):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (int(vram * GiB), 12 * GiB))
        psutil = pytest.importorskip("psutil")
        monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=int(ram * GiB)))
    return set_


def test_device_budget_subtracts_resident_and_reserve(machine):
    # Qwen1.5-MoE bf16 on a 12 GB card: 10.8 GiB free, 3.46 GiB resident, 23.2 GiB of experts
    machine(vram=10.8, ram=50)
    device_gb, host_gb = default_budgets(CUDA, fake_store(total_gb=23.2, resident_gb=3.46))
    assert device_gb == pytest.approx(10.8 - 3.46 - VRAM_RESERVE_GB)
    assert host_gb == pytest.approx(23.2)  # 0.6 * 50 - 4 = 26, capped at the expert total


def test_kv_budget_comes_off_the_device_budget(machine):
    machine(vram=10.8)
    store = fake_store(total_gb=23.2, resident_gb=3.46)
    device_gb, _ = default_budgets(CUDA, store)
    device_gb_with_kv, _ = default_budgets(CUDA, store, kv_gpu_gb=1.5)
    assert device_gb - device_gb_with_kv == pytest.approx(1.5)


def test_device_budget_floor_and_cap(machine):
    machine(vram=4.0)  # less free than resident + reserve
    device_gb, _ = default_budgets(CUDA, fake_store(total_gb=23.2, resident_gb=3.46))
    assert device_gb == 0.5
    machine(vram=40.0)  # everything fits
    device_gb, host_gb = default_budgets(CUDA, fake_store(total_gb=2.25, resident_gb=0.24))
    assert device_gb == host_gb == pytest.approx(2.25)


def test_host_budget_follows_free_ram(machine):
    machine(ram=20)
    assert auto_host_gb(23.2) == pytest.approx(0.6 * 20 - 4)
    machine(ram=5)
    assert auto_host_gb(23.2) == 0.0
    _, host_gb = default_budgets(CUDA, fake_store(total_gb=23.2, resident_gb=3.46))
    assert host_gb == 0.0  # the cache still keeps its minimum staging slots


def test_host_budget_without_psutil(machine, monkeypatch):
    machine()
    monkeypatch.delitem(sys.modules, "psutil", raising=False)
    real_import = builtins.__import__

    def no_psutil(name, *args, **kwargs):
        if name == "psutil":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_psutil)
    assert auto_host_gb(23.2) is None
    _, host_gb = default_budgets(CUDA, fake_store(total_gb=23.2, resident_gb=3.46))
    assert host_gb == HOST_FALLBACK_GB


def test_warns_only_when_vram_is_nearly_full(recwarn):
    model._warn_if_vram_full(room_gb=10.8, used_gb=8.5)
    assert not recwarn
    with pytest.warns(UserWarning, match="nearly full"):
        model._warn_if_vram_full(room_gb=10.8, used_gb=10.2)


# Qwen4: 16.9 GB of experts. Keeping all of them in RAM turns on the fast decode path.
@pytest.mark.parametrize("ram,want", [(33.5, 16.9), (25.0, 16.9), (24.8, 0.6 * 24.8 - 4)])
def test_all_experts_go_to_ram_if_8_gb_stay_free(machine, ram, want):
    machine(ram=ram)
    assert auto_host_gb(16.9) == pytest.approx(want, abs=0.05)


def test_shared_memory_devices_unchanged():
    for device in (torch.device("cpu"), torch.device("mps")):
        assert default_budgets(device, fake_store(23.2, 3.46)) == (4.0, 1.0)


def test_chat_uses_the_same_host_formula(machine):
    from moeprefetch.chat import auto_host_gb as chat_auto_host_gb

    machine(ram=20)
    assert chat_auto_host_gb(FakeDir(experts_bin=23.2)) == model.auto_host_gb(23.2) == 8.0
