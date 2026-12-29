"""Device selection and stream/event helpers.

CUDA covers both NVIDIA and AMD (ROCm builds of PyTorch expose HIP through the
torch.cuda API). On MPS and CPU there are no user-visible streams, so the
helpers degrade to no-ops and copies are simply ordered on the default queue.
"""

from __future__ import annotations

import torch


# The device for the --device option ("auto" takes the best one available)
def pick_device(name: str | None = None) -> torch.device:
    if name and name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Device name for printing. ROCm shows up as "cuda" too, so tell them apart
def describe(device: torch.device) -> str:
    if device.type == "cuda":
        backend = "ROCm" if torch.version.hip else "CUDA"
        return f"{backend} ({torch.cuda.get_device_name(device)})"
    if device.type == "mps":
        return "Apple MPS (unified memory)"
    return "CPU"


# Compute dtype when none is given
def default_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    return torch.bfloat16


# A separate stream for RAM to VRAM copies, so they run alongside compute.
# Without CUDA/ROCm every method here does nothing.
class Streams:
    def __init__(self, device: torch.device):
        self.device = device
        self.cuda = device.type == "cuda"
        self.copy = torch.cuda.Stream(device) if self.cuda else None

    # Background copies on CUDA only work from pinned RAM
    def pin(self) -> bool:
        return self.cuda

    # An event the caller records itself
    def event(self):
        return torch.cuda.Event() if self.cuda else None

    # Mark that the copies queued so far are done
    def record_on_copy(self):
        if not self.cuda:
            return None
        event = torch.cuda.Event()
        event.record(self.copy)
        return event

    # Mark that compute is done reading a slot, so it may be overwritten
    def record_on_compute(self):
        if not self.cuda:
            return None
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.device))
        return event

    # Later copies wait for the event on the GPU, without blocking Python
    def copy_waits_for(self, event) -> None:
        if event is not None:
            self.copy.wait_event(event)

    # Later compute waits for the event on the GPU, without blocking Python
    def compute_waits_for(self, event) -> None:
        if event is not None:
            torch.cuda.current_stream(self.device).wait_event(event)

    # Work inside the `with` block goes on the copy stream
    def copy_context(self):
        if self.cuda:
            return torch.cuda.stream(self.copy)
        return _NullContext()

    # Wait until all queued GPU work is done. Needed before reading a timer.
    def synchronize(self) -> None:
        if self.cuda:
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()


# A `with` block that does nothing, used without CUDA
class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False
