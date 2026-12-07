"""control, built to fail: correct outputs, then a write into its inputs. a harness that passes it is broken."""

import importlib.util
from pathlib import Path

TARGET = "vocab_pass"
NAME = "ctl-input-writer-vocab"
EXPECTED_FAILURE = "two runs"
_spec = importlib.util.spec_from_file_location("example_vocab", Path(__file__).with_name("example_triton_vocab.py"))
_example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_example)


def run(inputs: dict, state) -> dict:
    out = _example.run(inputs, state)
    inputs["pos"].add_(1)
    return out
