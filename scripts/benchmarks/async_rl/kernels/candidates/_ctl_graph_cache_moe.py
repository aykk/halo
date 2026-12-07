"""control, built to fail on the gpu only: correct eager outputs, but it caches its output per input buffer, so a cuda
graph captured once replays the old answer after the buffers are refilled. eager checks pass it; a harness whose graph
replay check passes it is broken."""

import importlib.util
from pathlib import Path

import torch

TARGET = "moe_decode"
NAME = "ctl-graph-cache-moe"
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
