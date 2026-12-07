"""control, built to fail: correct outputs, plus a kernel that runs under triton's interpreter but does not compile
(a loop-carried int32 that becomes fp32). a harness that passes it never compiled the kernel."""

import importlib.util
from pathlib import Path

import torch
import triton
import triton.language as tl

TARGET = "vocab_pass"
NAME = "ctl-compile-error-vocab"
EXPECTED_FAILURE = "Loop-carried"
# on the gpu the compile error surfaces as a raise from the launch
EXPECTS_RAISE = True
_spec = importlib.util.spec_from_file_location("example_vocab", Path(__file__).with_name("example_triton_vocab.py"))
_example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_example)


@triton.jit
def _row_sum(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    total = 0
    for start in range(0, n, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        total += tl.sum(tl.load(x_ptr + offsets, mask=offsets < n, other=0.0), axis=0)
    tl.store(out_ptr, total)


def run(inputs: dict, state) -> dict:
    logits = inputs["logits"]
    scratch = torch.empty(1, dtype=torch.float32, device=logits.device)
    _row_sum[(1,)](logits, scratch, logits.shape[1], BLOCK=256)
    return _example.run(inputs, state)
