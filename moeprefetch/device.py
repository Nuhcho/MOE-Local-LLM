"""Device selection and stream/event helpers.

CUDA covers both NVIDIA and AMD (ROCm builds of PyTorch expose HIP through the
torch.cuda API). On MPS and CPU there are no user-visible streams, so the
helpers degrade to no-ops and copies are simply ordered on the default queue.
"""

from __future__ import annotations

import torch


# Function: pick_device
#
# Params:
#     name (str | None): "cuda", "mps", "cpu", "cuda:1", ... or "auto"/None to choose.
#
# Returns:
#     torch.device: the requested device, or the best available one (CUDA/ROCm > MPS > CPU).
#
# Description:
#     Resolves the --device CLI option.
#
# Usage:
#     device = pick_device("auto")
def pick_device(name: str | None = None) -> torch.device:
    if name and name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Function: describe
#
# Params:
#     device (torch.device): the device in use.
#
# Returns:
#     str: a human-readable name, e.g. "CUDA (NVIDIA GeForce RTX 4070 SUPER)".
#
# Description:
#     Tells ROCm and CUDA apart (both appear as device type "cuda").
#
# Usage:
#     print(describe(engine.device))
def describe(device: torch.device) -> str:
    if device.type == "cuda":
        backend = "ROCm" if torch.version.hip else "CUDA"
        return f"{backend} ({torch.cuda.get_device_name(device)})"
    if device.type == "mps":
        return "Apple MPS (unified memory)"
    return "CPU"


# Function: default_dtype
#
# Params:
#     device (torch.device): the target device.
#
# Returns:
#     torch.dtype: float32 on CPU, bfloat16 on GPUs.
#
# Description:
#     The compute dtype to use when none is specified.
#
# Usage:
#     dtype = default_dtype(device)
def default_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    return torch.bfloat16


class Streams:
    """A dedicated host->device copy stream on CUDA; no-ops elsewhere."""

    # Function: __init__
    #
    # Params:
    #     device (torch.device): the compute device.
    #
    # Returns:
    #     None
    #
    # Description:
    #     On CUDA/ROCm creates a separate stream for expert copies so they run in parallel
    #     with compute. On MPS/CPU everything below is a no-op.
    #
    # Usage:
    #     streams = Streams(device)
    def __init__(self, device: torch.device):
        self.device = device
        self.cuda = device.type == "cuda"
        self.copy = torch.cuda.Stream(device) if self.cuda else None

    # Function: pin
    #
    # Params:
    #     none
    #
    # Returns:
    #     bool: whether host buffers should be pinned (page-locked).
    #
    # Description:
    #     Pinned memory is required for asynchronous host->device copies on CUDA.
    #
    # Usage:
    #     aligned_empty(n, nbytes, pin=streams.pin())
    def pin(self) -> bool:
        return self.cuda

    # Function: event
    #
    # Params:
    #     none
    #
    # Returns:
    #     torch.cuda.Event | None: a new, unrecorded event (None off CUDA).
    #
    # Description:
    #     Helper for code that wants to record an event itself.
    #
    # Usage:
    #     ev = streams.event()
    def event(self):
        return torch.cuda.Event() if self.cuda else None

    # Function: record_on_copy
    #
    # Params:
    #     none
    #
    # Returns:
    #     torch.cuda.Event | None: an event that fires when the copies queued so far on the
    #     copy stream are done (None off CUDA).
    #
    # Description:
    #     Marks "this expert has arrived on the device".
    #
    # Usage:
    #     with streams.copy_context(): dst.copy_(src, non_blocking=True); ev = streams.record_on_copy()
    def record_on_copy(self):
        if not self.cuda:
            return None
        ev = torch.cuda.Event()
        ev.record(self.copy)
        return ev

    # Function: record_on_compute
    #
    # Params:
    #     none
    #
    # Returns:
    #     torch.cuda.Event | None: an event that fires when the compute queued so far is done.
    #
    # Description:
    #     Marks "compute has finished reading this device slot", so it may be overwritten.
    #
    # Usage:
    #     self.dev_used[slot] = streams.record_on_compute()
    def record_on_compute(self):
        if not self.cuda:
            return None
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(self.device))
        return ev

    # Function: copy_waits_for
    #
    # Params:
    #     ev (torch.cuda.Event | None): an event from record_on_compute.
    #
    # Returns:
    #     None
    #
    # Description:
    #     Makes later copies wait (on the GPU, without blocking Python) until `ev` fires.
    #
    # Usage:
    #     streams.copy_waits_for(self.dev_used[slot])   # before overwriting the slot
    def copy_waits_for(self, ev) -> None:
        if ev is not None:
            self.copy.wait_event(ev)

    # Function: compute_waits_for
    #
    # Params:
    #     ev (torch.cuda.Event | None): an event from record_on_copy.
    #
    # Returns:
    #     None
    #
    # Description:
    #     Makes later compute wait (on the GPU) until the expert's copy has finished.
    #
    # Usage:
    #     streams.compute_waits_for(self.dev_ready[slot])   # before using the slot
    def compute_waits_for(self, ev) -> None:
        if ev is not None:
            torch.cuda.current_stream(self.device).wait_event(ev)

    # Function: copy_context
    #
    # Params:
    #     none
    #
    # Returns:
    #     context manager: makes the copy stream current on CUDA; does nothing elsewhere.
    #
    # Description:
    #     Work issued inside the `with` block is queued on the copy stream.
    #
    # Usage:
    #     with streams.copy_context(): dst.copy_(src, non_blocking=True)
    def copy_context(self):
        if self.cuda:
            return torch.cuda.stream(self.copy)
        return _NullContext()

    # Function: synchronize
    #
    # Params:
    #     none
    #
    # Returns:
    #     None
    #
    # Description:
    #     Blocks until all queued GPU work (compute and copies) is done. Needed before
    #     reading a timer, otherwise asynchronous work isn't counted.
    #
    # Usage:
    #     streams.synchronize(); elapsed = time.perf_counter() - t0
    def synchronize(self) -> None:
        if self.cuda:
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()


class _NullContext:
    """A `with` block that does nothing (stands in for a CUDA stream context)."""

    # Function: __enter__
    #
    # Params:
    #     none
    #
    # Returns:
    #     _NullContext: itself.
    #
    # Description:
    #     Does nothing; lets `with streams.copy_context():` work off CUDA.
    #
    # Usage:
    #     with _NullContext(): ...
    def __enter__(self):
        return self

    # Function: __exit__
    #
    # Params:
    #     *exc: exception type, value and traceback (or Nones).
    #
    # Returns:
    #     bool: False, so exceptions inside the block are not swallowed.
    #
    # Description:
    #     Does nothing.
    #
    # Usage:
    #     called automatically at the end of a `with` block
    def __exit__(self, *exc):
        return False
