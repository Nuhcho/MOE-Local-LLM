"""Fused NF4 dequantization kernel (Triton), used by quant.Dequantizer on CUDA/ROCm.

The plain-torch path makes four passes per expert: codes -> int32, a table lookup into a
float32 [numel] buffer, the multiply by the group scale, and the cast into the bf16 output.
This kernel reads the packed record once and writes the output once:

    byte_i  = codes[i // 2]
    code_i  = byte_i & 0xF  (i even)  or  byte_i >> 4  (i odd)
    w'_i    = NF4[code_i] * absmax[i // G]          float32 multiply (one rounding)
    out[i]  = w'_i cast to out's dtype              round-to-nearest-even (second rounding)

That is the same two roundings as the torch path, so the result is bitwise equal
(tests/test_quant.py checks it with torch.equal).

Triton is optional (`pip install triton`, on Windows `triton-windows`). Without it, or on
CPU/MPS, AVAILABLE is False and Dequantizer keeps the torch path. MOE_NO_FUSED_DEQUANT=1
turns the kernel off.
"""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # not installed, or a broken install: keep the torch path
    triton = None

AVAILABLE = triton is not None and os.environ.get("MOE_NO_FUSED_DEQUANT", "") in ("", "0")
BLOCK = 4096

if triton is not None:

    @triton.jit
    def _nf4_dequant(codes_ptr, absmax_ptr, levels_ptr, out_ptr, numel,
                     GROUP: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = i < numel
        byte = tl.load(codes_ptr + i // 2, mask=mask, other=0).to(tl.int32)
        code = tl.where((i % 2) == 0, byte & 0xF, byte >> 4)
        level = tl.load(levels_ptr + code, mask=mask, other=0.0)
        scale = tl.load(absmax_ptr + i // GROUP, mask=mask, other=0.0)
        w = level * scale
        tl.store(out_ptr + i, w.to(out_ptr.dtype.element_ty), mask=mask)


# Function: usable
# Params:
#     out (Tensor): the destination buffer.
# Returns:
#     bool: True if the fused kernel can write into `out`.
# Description:
#     Needs Triton, a CUDA/ROCm tensor, contiguous memory, and a float dtype Triton stores.
# Usage:
#     if nf4_kernel.usable(scratch): ...
def usable(out: torch.Tensor) -> bool:
    return (AVAILABLE and out.is_cuda and out.is_contiguous()
            and out.dtype in (torch.bfloat16, torch.float16, torch.float32))


# Function: dequantize_into
# Params:
#     codes (Tensor uint8 [numel/2]): packed codes, on the GPU.
#     absmax (Tensor float32 [numel/G]): group scales, on the GPU.
#     levels (Tensor float32 [16]): the NF4 table, on the GPU.
#     out (Tensor [numel]): destination (bf16 / fp16 / fp32, contiguous).
#     group_size (int): G.
# Returns:
#     Tensor: `out`.
# Description:
#     One launch, on the current stream. Bitwise equal to the torch path (module docstring).
# Usage:
#     nf4_kernel.dequantize_into(codes, absmax, self.levels, scratch, 64)
def dequantize_into(codes, absmax, levels, out, group_size: int):
    n = out.numel()
    _nf4_dequant[(triton.cdiv(n, BLOCK),)](codes, absmax, levels, out, n,
                                           GROUP=group_size, BLOCK=BLOCK)
    return out
