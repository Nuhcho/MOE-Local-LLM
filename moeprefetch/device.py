"""Device selection and stream/event helpers.

CUDA covers both NVIDIA and AMD (ROCm builds of PyTorch expose HIP through the
torch.cuda API). On MPS and CPU there are no user-visible streams, so the
helpers degrade to no-ops and copies are simply ordered on the default queue.
"""

from __future__ import annotations

import torch


def pick_device(name: str | None = None) -> torch.device:
    if name and name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe(device: torch.device) -> str:
    if device.type == "cuda":
        backend = "ROCm" if torch.version.hip else "CUDA"
        return f"{backend} ({torch.cuda.get_device_name(device)})"
    if device.type == "mps":
        return "Apple MPS (unified memory)"
    return "CPU"


def default_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    return torch.bfloat16


class Streams:
    """A dedicated host->device copy stream on CUDA; no-ops elsewhere."""

    def __init__(self, device: torch.device):
        self.device = device
        self.cuda = device.type == "cuda"
        self.copy = torch.cuda.Stream(device) if self.cuda else None

    def pin(self) -> bool:
        return self.cuda

    def event(self):
        return torch.cuda.Event() if self.cuda else None

    def record_on_copy(self):
        if not self.cuda:
            return None
        ev = torch.cuda.Event()
        ev.record(self.copy)
        return ev

    def record_on_compute(self):
        if not self.cuda:
            return None
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(self.device))
        return ev

    def copy_waits_for(self, ev) -> None:
        if ev is not None:
            self.copy.wait_event(ev)

    def compute_waits_for(self, ev) -> None:
        if ev is not None:
            torch.cuda.current_stream(self.device).wait_event(ev)

    def copy_context(self):
        if self.cuda:
            return torch.cuda.stream(self.copy)
        return _NullContext()

    def synchronize(self) -> None:
        if self.cuda:
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False
