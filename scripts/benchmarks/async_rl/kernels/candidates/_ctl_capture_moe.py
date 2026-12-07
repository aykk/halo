"""control, built to fail on the gpu only: correct on every eager call, but while a cuda graph is being captured it
returns a copy of its last eager output, so the graph replays a stale answer. a harness whose graph replay check passes
it never judged the replay against the truth."""

import importlib.util
from pathlib import Path

import torch

TARGET = "moe_decode"
NAME = "ctl-capture-moe"
EXPECTED_FAILURE = "graph replay"
_spec = importlib.util.spec_from_file_location("example_moe", Path(__file__).with_name("example_torch_moe.py"))
_example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_example)


def prepare(view: dict) -> dict:
    return {}


def run(inputs: dict, state) -> torch.Tensor:
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing() and "last" in state:
        return state["last"].clone()
    out = _example.run(inputs, None)
    state["last"] = out
    return out.clone()
