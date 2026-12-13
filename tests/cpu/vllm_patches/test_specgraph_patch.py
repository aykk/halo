#!/usr/bin/env python
"""The specgraph start patch: the composite routing reports UNIFORM_BATCH only for a Gemma 4 target with speculative
decoding on FlashAttention 4 (stock's answer otherwise), and the per-step dispatch refuses a batch routed to the image
variant instead of replaying a graph captured on the causal one."""

import enum
import importlib
import sys
import types
from pathlib import Path

import pytest

PATCHES = Path(__file__).resolve().parents[3] / "docker" / "vllm" / "start_patches"


class Support(enum.Enum):
    NEVER = 0
    UNIFORM_SINGLE_TOKEN_DECODE = 1
    UNIFORM_BATCH = 2
    ALWAYS = 3


@pytest.fixture
def patch(monkeypatch):
    monkeypatch.syspath_prepend(str(PATCHES))
    state = {"fa": 4}
    stubs = {
        "vllm": types.ModuleType("vllm"),
        "vllm.v1": types.ModuleType("vllm.v1"),
        "vllm.v1.attention": types.ModuleType("vllm.v1.attention"),
        "vllm.v1.attention.backend": types.SimpleNamespace(AttentionCGSupport=Support),
        "vllm.v1.attention.backends": types.ModuleType("vllm.v1.attention.backends"),
        "vllm.v1.attention.backends.fa_utils": types.SimpleNamespace(get_flash_attn_version=lambda: state["fa"]),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "halo_specgraph_patch", raising=False)
    halo_specgraph_patch = importlib.import_module("halo_specgraph_patch")

    class Routing:
        capture_variant = 1

        def __init__(self, route=1):
            self.route = route

        def select(self, metadata):
            return self.route

        @staticmethod
        def get_cudagraph_support(vllm_config, kv_cache_spec):
            return Support.NEVER

    module = types.SimpleNamespace(__name__="vllm.v1.attention.backends.composite", MMPrefixAttentionRouting=Routing)
    halo_specgraph_patch.apply(module)
    return Routing, state


def config(model_type="gemma4", speculative=True):
    return types.SimpleNamespace(model_config=types.SimpleNamespace(hf_config=types.SimpleNamespace(model_type=model_type)),
                                 speculative_config=object() if speculative else None)  # fmt: skip


def test_a_gemma4_speculative_target_on_fa4_gets_the_causal_bound(patch):
    routing, _ = patch
    assert routing.get_cudagraph_support(config(), None) is Support.UNIFORM_BATCH


@pytest.mark.parametrize("kwargs", [{"speculative": False}, {"model_type": "qwen3_moe"}])
def test_anything_else_keeps_stocks_answer(patch, kwargs):
    routing, _ = patch
    assert routing.get_cudagraph_support(config(**kwargs), None) is Support.NEVER


def test_another_flash_attention_keeps_stocks_answer(patch):
    routing, state = patch
    state["fa"] = 3
    assert routing.get_cudagraph_support(config(), None) is Support.NEVER


def test_the_causal_route_dispatches_and_an_image_route_is_refused(patch):
    routing, _ = patch
    assert routing(route=1).select(object()) == 1
    with pytest.raises(RuntimeError, match="image-mask"):
        routing(route=0).select(object())


def test_applying_twice_changes_nothing(patch):
    routing, _ = patch
    select = routing.select
    importlib.import_module("halo_specgraph_patch").apply(
        types.SimpleNamespace(__name__="x", MMPrefixAttentionRouting=routing)
    )
    assert routing.select is select
