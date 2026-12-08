"""Shared inline CUDA/PTX extension loader and Hopper TMA/WGMMA header boilerplate for Gemma 4 kernels."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import torch
from torch.utils import cpp_extension

from halo.env import env_flag
from halo.hardware import is_hopper_gpu

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

_ext_cache: dict[str, object] = {}
_ext_failed: set[str] = set()

CUDA_COMMON_HDR = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define _STRM at::cuda::getCurrentCUDAStream().stream()
#define _BF(x) reinterpret_cast<const __nv_bfloat16*>((x).data_ptr())
#define _BFM(x) reinterpret_cast<__nv_bfloat16*>((x).data_ptr())

__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v; asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 ld_ca_u4(const void* p) {
    uint4 v; asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(p), "r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w));
}
__device__ __forceinline__ float2 u1_to_f2(uint32_t u) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u)); }
__device__ __forceinline__ uint32_t f2_to_u1(float a, float b) { __nv_bfloat162 v = __floats2bfloat162_rn(a, b); return *reinterpret_cast<const uint32_t*>(&v); }
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}
"""

HOPPER_WGMMA_HDR = (
    CUDA_COMMON_HDR
    + r"""
#include <cuda.h>

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
template <uint64_t LBO = 8>
__device__ __forceinline__ uint64_t desc128(const void* p) {
    return (uint64_t)((smem_u32(p) >> 4) & 0x3FFF) | (LBO << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int R> __device__ __forceinline__ void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(R) : "memory"); }
template <int R> __device__ __forceinline__ void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(R) : "memory"); }
__device__ __forceinline__ void mbar_init(uint64_t* mb, int cnt) { asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(smem_u32(mb)), "r"(cnt)); }
__device__ __forceinline__ void mbar_arrive(uint64_t* mb) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(smem_u32(mb))); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* mb, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(smem_u32(mb)), "r"(bytes)); }
__device__ __forceinline__ void mbar_wait(uint64_t* mb, int phase) {
    uint32_t a = smem_u32(mb);
    asm volatile("{\n.reg .pred P1;\nL_W:\nmbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n@!P1 bra L_W;\n}\n" :: "r"(a), "r"(phase) : "memory");
}

__device__ __forceinline__ float shfl4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
}
__device__ __forceinline__ float shfl4_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v + __shfl_xor_sync(0xffffffff, v, 2);
}

#define _A0_15 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15"
#define _A0_31 _A0_15 ",%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
#define _A32_63 "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
#define _A64_95 "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95"
#define _A96_127 "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127"
#define _W16(x) "+f"(x[0]),"+f"(x[1]),"+f"(x[2]),"+f"(x[3]),"+f"(x[4]),"+f"(x[5]),"+f"(x[6]),"+f"(x[7]), \
                "+f"(x[8]),"+f"(x[9]),"+f"(x[10]),"+f"(x[11]),"+f"(x[12]),"+f"(x[13]),"+f"(x[14]),"+f"(x[15])
#define _W32(x) _W16(x),"+f"(x[16]),"+f"(x[17]),"+f"(x[18]),"+f"(x[19]),"+f"(x[20]),"+f"(x[21]),"+f"(x[22]),"+f"(x[23]), \
                "+f"(x[24]),"+f"(x[25]),"+f"(x[26]),"+f"(x[27]),"+f"(x[28]),"+f"(x[29]),"+f"(x[30]),"+f"(x[31])

static CUtensorMap make_tma_tiled(const void* ptr, uint32_t rank, const uint64_t* gdim, const uint64_t* gstr, const uint32_t* bdim) {
    CUtensorMap tm{};
    uint32_t estr[4] = {1, 1, 1, 1};
    CUresult err = cuTensorMapEncodeTiled(
        &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    TORCH_CHECK(err == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)err);
    return tm;
}
"""
)


def cuda_ext_failed(name: str) -> bool:
    return name in _ext_failed


def load_gemma4_cuda_ext(
    name: str,
    cuda_sources: str,
    *,
    hopper_only: bool = False,
    arch: str | None = None,
    extra_cuda_cflags: tuple[str, ...] | None = None,
    extra_ldflags: tuple[str, ...] | None = None,
    init_fn: str | None = None,
):
    if not env_flag("HALO_GEMMA4_KERNELS", True):
        return None
    if name in _ext_cache:
        return _ext_cache[name]
    if name in _ext_failed or not (is_hopper_gpu() if hopper_only else torch.cuda.is_available()):
        _ext_failed.add(name)
        return None
    cflags = (
        extra_cuda_cflags
        if extra_cuda_cflags is not None
        else (("-O3", "--use_fast_math", "--expt-relaxed-constexpr") if hopper_only else ("-O3",))
    )
    ldflags = extra_ldflags if extra_ldflags is not None else (("-lcuda",) if hopper_only else ())
    try:
        build_dir = Path(tempfile.gettempdir()) / name
        build_dir.mkdir(parents=True, exist_ok=True)
        prev = os.environ.get("TORCH_CUDA_ARCH_LIST")
        target_arch = "9.0a" if hopper_only else arch
        if target_arch == "auto":
            maj, mn = torch.cuda.get_device_capability()
            target_arch = f"{maj}.{mn}"
        with open(build_dir / ".build.lock", "w") as lf:
            if fcntl is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                if target_arch is not None:
                    os.environ["TORCH_CUDA_ARCH_LIST"] = target_arch
                ext = cpp_extension.load_inline(
                    name=name,
                    cpp_sources="",
                    cuda_sources=cuda_sources,
                    build_directory=str(build_dir),
                    extra_cuda_cflags=list(cflags),
                    extra_ldflags=list(ldflags),
                    verbose=False,
                )
                if init_fn is not None:
                    getattr(ext, init_fn)()
                _ext_cache[name] = ext
            finally:
                if target_arch is not None:
                    if prev is None:
                        os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
                    else:
                        os.environ["TORCH_CUDA_ARCH_LIST"] = prev
                if fcntl is not None:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        return _ext_cache[name]
    except Exception:
        _ext_failed.add(name)
        return None
