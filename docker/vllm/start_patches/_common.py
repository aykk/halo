"""Shared Hopper SM90 CUDA/Triton/TMA/PDL/shadow/custom-op helpers for docker/vllm/start_patches."""

from __future__ import annotations

import functools
import math
import os
from pathlib import Path

import halo_start_patches
import torch
import triton
import triton.language as tl

try:
    import fcntl
except ImportError:
    fcntl = None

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
GELU_BETA, GELU_KAPPA = tl.constexpr(0.7978845608028654), tl.constexpr(0.044715)
_TMA_CACHE: dict[tuple[int, int, int, int, int, int], object] = {}
_CUDA_EXT_CACHE: dict[str, object] = {}
_CUDA_EXT_FAILED: set[str] = set()

CUDA_SM90_HDR = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#include <math.h>
#include <type_traits>
#include <unordered_map>

static constexpr float LOG2E_F = 1.4426950408889634f;
#define _BF(x) reinterpret_cast<const __nv_bfloat16*>((x).data_ptr())
#define _BFM(x) reinterpret_cast<__nv_bfloat16*>((x).data_ptr())

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
template <int ID, int CNT> __device__ __forceinline__ void bar_sync() { asm volatile("bar.sync %0, %1;\n" :: "n"(ID), "n"(CNT) : "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void mb_init(uint64_t* mb, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(mb)), "r"(cnt) : "memory"); }
__device__ __forceinline__ void mb_expect_tx(uint64_t* mb, int bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(mb)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mb_arrive(uint64_t* mb) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(mb)) : "memory"); }
__device__ __forceinline__ void mb_wait(uint64_t* mb, int phase) {
    uint32_t addr = smem_u32(mb);
    asm volatile("{\n.reg .pred P1;\nLW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra LW_%=;\n}\n" :: "r"(addr), "r"(phase) : "memory");
}
__device__ __forceinline__ void tma_load_2d_hint(void* dst, const CUtensorMap* tmap, int c0, int c1, uint64_t* mb, uint64_t hint) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
                 :: "r"(smem_u32(dst)), "l"(tmap), "r"(c0), "r"(c1), "r"(smem_u32(mb)), "l"(hint) : "memory");
}
__device__ __forceinline__ float fast_exp2f(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fast_log2f(float x) { float r; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float ld_cg_f32(const float* p) { float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v; }

struct TmapKey {
    uintptr_t ptr; uint64_t rows, cols, sb; uint32_t br, bc; int kind;
    bool operator==(const TmapKey& o) const { return ptr==o.ptr && rows==o.rows && cols==o.cols && sb==o.sb && br==o.br && bc==o.bc && kind==o.kind; }
};
struct TmapHash {
    size_t operator()(const TmapKey& k) const {
        return std::hash<uintptr_t>{}(k.ptr)^(k.rows<<1)^(k.cols<<17)^(k.sb<<33)^(k.br<<7)^(k.bc<<11)^(k.kind<<3);
    }
};
static std::unordered_map<TmapKey, CUtensorMap, TmapHash> g_tmap_cache;

static inline const CUtensorMap& get_cached_tmap_2d(
    const void* ptr, uint64_t rows, uint64_t cols, uint64_t sb, uint32_t br, uint32_t bc,
    CUtensorMapDataType dt, CUtensorMapSwizzle swz, CUtensorMapL2promotion l2p, int kind
) {
    TmapKey key{reinterpret_cast<uintptr_t>(ptr), rows, cols, sb, br, bc, kind};
    auto it = g_tmap_cache.find(key);
    if (it != g_tmap_cache.end()) return it->second;
    if (g_tmap_cache.size() >= 256) g_tmap_cache.clear();
    CUtensorMap tm{}; cuuint64_t gdim[2] = {cols, rows}, gstr[1] = {sb}; cuuint32_t bdim[2] = {bc, br}, estr[2] = {1, 1};
    CUresult r = cuTensorMapEncodeTiled(&tm, dt, 2, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swz, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r, " kind=", kind);
    return g_tmap_cache.emplace(key, tm).first->second;
}

template <typename K> void set_max_smem(K fn, size_t smem) {
    if (smem > 44 * 1024) cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
}
"""


@functools.lru_cache(maxsize=None)
def is_sm90_plus(dev: int = 0) -> bool:
    return not INTERPRETED.value and dev >= 0 and torch.cuda.is_available() and torch.cuda.get_device_capability(dev)[0] >= 9  # fmt: skip


def load_sm90_cuda_ext(
    name: str, cuda_src: str, *, disable_env: str, build_dir_env: str, default_build_dir: str,
    extra_cuda_cflags: tuple[str, ...] = ("-O3",), allow_compile: bool = True, init_fn: str = "warmup_smem",
):  # fmt: skip
    """Compile or load an SM90a inline CUDA extension once under a cross-worker file lock."""
    if name in _CUDA_EXT_CACHE:
        return _CUDA_EXT_CACHE[name]
    if name in _CUDA_EXT_FAILED or not allow_compile or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):  # fmt: skip
        return None
    if env_flag(disable_env) or not is_sm90_plus():
        _CUDA_EXT_FAILED.add(name)
        return None
    prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    try:
        from torch.utils import cpp_extension

        build_dir = Path(os.environ.get(build_dir_env, default_build_dir))
        build_dir.mkdir(parents=True, exist_ok=True)
        with open(build_dir / ".build.lock", "w") as lf:
            if fcntl is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                ext = cpp_extension.load_inline(
                    name=name, cpp_sources="", cuda_sources=cuda_src, build_directory=str(build_dir),
                    extra_cuda_cflags=list(extra_cuda_cflags), extra_ldflags=["-lcuda"], verbose=False,
                )  # fmt: skip
                if init_fn:
                    getattr(ext, init_fn)()
                _CUDA_EXT_CACHE[name] = ext
            finally:
                if fcntl is not None:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        return _CUDA_EXT_CACHE[name]
    except Exception:
        _CUDA_EXT_FAILED.add(name)
        return None
    finally:
        if prev_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch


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


def can_use_tma_2d(x: torch.Tensor, w: torch.Tensor, bk: int, max_m: int = 128) -> bool:
    return (
        not INTERPRETED.value and HAS_HOST_TD and 1 <= x.shape[0] <= max_m and x.shape[1] == w.shape[1]
        and tma_2d_aligned(x, bk) and tma_2d_aligned(w, bk) and is_sm90_plus(x.device.index or 0)
    )  # fmt: skip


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


def stock_dense_mlp(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
    gate_up = torch.nn.functional.linear(x, w13)
    if hasattr(torch.ops, "_C") and hasattr(torch.ops._C, "gelu_tanh_and_mul"):
        act = torch.empty((gate_up.shape[0], gate_up.shape[1] // 2), dtype=gate_up.dtype, device=gate_up.device)
        torch.ops._C.gelu_tanh_and_mul(act, gate_up)
    else:
        g, u = gate_up.chunk(2, dim=-1)
        act = (torch.nn.functional.gelu(g.float(), approximate="tanh").to(g.dtype) * u).to(gate_up.dtype)
    return torch.mm(act, w2.T, out=out) if out is not None else torch.nn.functional.linear(act, w2)


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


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
def gelu_tanh_f32(gate):
    inner = GELU_BETA * (gate + GELU_KAPPA * (gate * gate * gate))
    if not INTERPRETED:
        t = tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [inner], dtype=tl.float32, is_pure=True, pack=1)  # fmt: skip
        return to_bf16_f32(0.5 * gate * (1.0 + t))
    return to_bf16_f32(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))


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

    def record_gap(self, rows: int, rel: float) -> bool:
        bad, d = not math.isfinite(rel) or rel > self.tol, self.data
        d["checks"], d["bad"], d["max_rel_l2"] = d["checks"] + 1, d["bad"] + bad, (rel if not math.isfinite(rel) else max(d["max_rel_l2"], rel))  # fmt: skip
        d["rows"].add(rows)
        if bad or d["checks"] % self.report_every == 1:
            self.report()
        return bad

    def record_rel_l2(self, rows: int, out: torch.Tensor, ref: torch.Tensor) -> None:
        self.record_gap(rows, rel_l2(out, ref))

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
