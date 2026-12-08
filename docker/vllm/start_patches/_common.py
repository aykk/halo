"""Shared Hopper SM90 Triton/TMA/PDL/shadow/custom-op helpers for docker/vllm/start_patches."""

from __future__ import annotations

import functools
import math
import os

import halo_start_patches
import torch
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor

    HAS_HOST_TD = True
except Exception:
    TensorDescriptor, HAS_HOST_TD = None, False


def env_flag(name: str, default: bool = False) -> bool:
    return default if (raw := os.environ.get(name)) is None else raw.strip().lower() in ("1", "true", "yes", "on")


INTERPRETED = tl.constexpr(env_flag("TRITON_INTERPRET"))
HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")
PDL_KWARGS, NO_KWARGS = {"launch_pdl": True}, {}
LOG2E = tl.constexpr(1.4426950408889634)
GELU_BETA, GELU_KAPPA = 0.7978845608028654, 0.044715
_TMA_CACHE: dict[tuple[int, int, int, int, int, int], object] = {}


@functools.lru_cache(maxsize=None)
def is_sm90_plus(dev: int = 0) -> bool:
    return not INTERPRETED.value and dev >= 0 and torch.cuda.is_available() and torch.cuda.get_device_capability(dev)[0] >= 9  # fmt: skip


@functools.lru_cache(maxsize=None)
def pdl_ready(dev: int = 0) -> bool:
    if not HAS_GDC or not is_sm90_plus(dev):
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        return "launch_pdl" in CUDAOptions.__dataclass_fields__
    except Exception:
        return False


def pdl_kwargs(dev=0, enabled: bool = True) -> dict[str, bool]:
    idx = ((dev.device.index or 0) if dev.is_cuda else -1) if isinstance(dev, torch.Tensor) else (((dev.index or 0) if dev.type == "cuda" else -1) if isinstance(dev, torch.device) else int(dev))  # fmt: skip
    return PDL_KWARGS if (enabled and pdl_ready(idx)) else NO_KWARGS


def tma_2d_aligned(t: torch.Tensor, k_align: int = 1) -> bool:
    return t.is_cuda and t.dtype == torch.bfloat16 and t.dim() == 2 and t.stride(1) == 1 and t.data_ptr() % 16 == 0 and t.stride(0) % 8 == 0 and t.shape[1] % k_align == 0  # fmt: skip


def get_tma_desc(t: torch.Tensor, block_shape, max_entries: int = 2048):
    b0, b1 = int(block_shape[0]), int(block_shape[1])
    key = (t.data_ptr(), t.shape[0], t.shape[1], t.stride(0), b0, b1)
    if (td := _TMA_CACHE.get(key)) is None:
        if len(_TMA_CACHE) >= max_entries:
            _TMA_CACHE.clear()
        td = _TMA_CACHE[key] = TensorDescriptor.from_tensor(t, block_shape=[b0, b1])
    return td


def is_plain_linear(layer) -> bool:
    return type(getattr(layer, "quant_method", None)).__name__ == "UnquantizedLinearMethod" and getattr(layer, "bias", None) is None  # fmt: skip


def custom_op(name: str, fake_fn, mutates_args: tuple[str, ...] = ()):
    def _wrap(fn):
        op = torch.library.custom_op(name, mutates_args=mutates_args)(fn)
        op.register_fake(fake_fn)
        return op

    return _wrap


@triton.jit
def gdc_launch(PDL: tl.constexpr):
    if PDL:
        if not INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def gdc_wait(PDL: tl.constexpr):
    if PDL:
        if not INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def rne_bf16(v):
    if INTERPRETED:
        bits = v.to(tl.int32, bitcast=True)
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) & -65536).to(tl.float32, bitcast=True).to(tl.bfloat16)
    return v.to(tl.bfloat16)


@triton.jit
def to_bf16_f32(v):
    return v.to(tl.bfloat16).to(tl.float32)


@triton.jit
def mma(a, b, acc):
    if INTERPRETED:
        return tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    return tl.dot(a, b, acc)


class Shadow:
    """Shadow-check accumulator/reporter matching server_ab.py's regexes (rel_l2 or vocab)."""

    def __init__(self, name, state, tol=2e-2, first=300, every=20, report_every=100, vocab=False, extra_fn=None):
        self.name, self.state, self.tol, self.vocab = name, state, tol, vocab
        self.first, self.every, self.report_every, self.extra_fn = first, every, report_every, extra_fn
        fields = {"ids_differ": 0, "ranks_differ": 0, "bad_gaps": 0, "max_gap": 0.0} if vocab else {"bad": 0, "max_rel_l2": 0.0}  # fmt: skip
        self.data: dict = {"checks": 0, **fields, "rows": set(), "on": False}

    def should_check(self, calls: int, capturing: bool = False) -> bool:
        d = self.data
        return not capturing and halo_start_patches.shadow_on(d, calls, self.report) and (d["checks"] < self.first or calls % self.every == 0)  # fmt: skip

    def record_rel_l2(self, rows: int, out: torch.Tensor, ref: torch.Tensor) -> None:
        rel = float((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30))
        bad, d = not math.isfinite(rel) or rel > self.tol, self.data
        d["checks"], d["bad"], d["max_rel_l2"] = d["checks"] + 1, d["bad"] + bad, (rel if not math.isfinite(rel) else max(d["max_rel_l2"], rel))  # fmt: skip
        d["rows"].add(rows)
        if bad or d["checks"] % self.report_every == 1:
            self.report()

    def record_vocab(self, rows: int, sampled, logprob, rank, ref_sampled, ref_logprob, ref_rank) -> None:
        ids_d, ranks_d, gap = int((ref_sampled != sampled).sum()), int((ref_rank != rank).sum()), float((ref_logprob - logprob).abs().max())  # fmt: skip
        bad, d = not math.isfinite(gap) or gap > self.tol, self.data
        d["checks"], d["ids_differ"], d["ranks_differ"], d["bad_gaps"] = d["checks"] + 1, d["ids_differ"] + ids_d, d["ranks_differ"] + ranks_d, d["bad_gaps"] + bad  # fmt: skip
        d["max_gap"], _ = (gap if not math.isfinite(gap) else max(d["max_gap"], gap)), d["rows"].add(rows)
        if ids_d or ranks_d or bad or d["checks"] % self.report_every == 1:
            self.report()

    def report(self) -> None:
        d, r = self.data, sorted(self.data["rows"]) or [0]
        body = f"ids_differ {d['ids_differ']} ranks_differ {d['ranks_differ']} bad_gaps {d['bad_gaps']} max_logprob_gap {d['max_gap']!r}" if self.vocab else f"bad {d['bad']} max_rel_l2 {d['max_rel_l2']!r}"  # fmt: skip
        halo_start_patches.say(f"{self.name} shadow checks {d['checks']} {body} rows {r[0]}-{r[-1]} fused {self.state['fused']}{self.extra_fn() if self.extra_fn else ''} stock {self.state['stock']}")  # fmt: skip
