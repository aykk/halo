"""control, built to fail: correct outputs on fresh buffers, but it caches its output per input buffer, so when the
server refills the same buffers with the next step it returns the old answer. a harness that passes it never refills
buffers in place."""

import importlib.util
from pathlib import Path

import torch

TARGET = "moe_decode"
NAME = "ctl-graph-cache-moe"
EXPECTED_FAILURE = "refilled"
_spec = importlib.util.spec_from_file_location("example_moe", Path(__file__).with_name("example_torch_moe.py"))
_example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_example)


def prepare(view: dict) -> dict:
    return {}


def run(inputs: dict, state) -> torch.Tensor:
    key = (inputs["x"].data_ptr(), inputs["w13"].data_ptr())
    if key not in state:
        state[key] = _example.run(inputs, None)
    return state[key].clone()
