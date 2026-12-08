"""Hopper (SM90a) native 3-WG TMA+WGMMA varlen causal FlashAttention for 512-wide Gemma 4 ``k_eq_v`` heads.

Operates on ``w_k``-absorbed inputs whose ``Q`` and ``V`` use channel involution ``[64:128] <-> [256:320]`` and ``K``
carries only the 128 rotated channels, reading unpermuted ``dO`` directly on backward with zero intermediate copy and
sync-free GPU LPT-scheduled packed documents.
"""

from __future__ import annotations

import torch

from halo.env import env_flag
from halo.hardware import is_hopper_gpu
from halo.kernels._cuda_ext import HOPPER_WGMMA_HDR, cuda_ext_failed, load_gemma4_cuda_ext

HOPPER_D512_HEAD_DIM = 512
HOPPER_D512_ROT_DIM = 128
_GPU_LPT_MAX_BLOCKS = 2048
_D512_EXT_NAME = "halo_hopper_d512_wgmma_v9"
_bwd_streams: dict[int, torch.cuda.Stream] = {}

_WGMMA_CUDA_SRC = (
    HOPPER_WGMMA_HDR
    + r"""
__device__ __forceinline__ void math_sync() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
__device__ __forceinline__ void tma_4d(void* dst, const CUtensorMap* tm, uint64_t* mb, int c0, int c1, int c2, int c3) {
    asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2];\n"
        :: "r"(smem_u32(dst)), "l"(tm), "r"(smem_u32(mb)), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
__device__ __forceinline__ void st_swiz64(__nv_bfloat16* s, int r, int c, uint32_t v) {
    *reinterpret_cast<uint32_t*>(s + r * 64 + (((c >> 3) ^ (r & 7)) * 8 + (c & 7))) = v;
}

__device__ __forceinline__ void mma_ss_64x64(float d[32], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" _A0_31 "}, %32, %33, 1, 1, 1, 0, 0;\n" : _W32(d) : "l"(a), "l"(b));
}
__device__ __forceinline__ void mma_ss_64x64_tb(float d[32], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" _A0_31 "}, %32, %33, 1, 1, 1, 0, 1;\n" : _W32(d) : "l"(a), "l"(b));
}
__device__ __forceinline__ void mma_ss_64x32(float d[16], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {" _A0_15 "}, %16, %17, 1, 1, 1, 0, 0;\n" : _W16(d) : "l"(a), "l"(b));
}
__device__ __forceinline__ void mma_ss_64x128_tb(float d0[32], float d1[32], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {" _A0_31 "," _A32_63 "}, %64, %65, 1, 1, 1, 0, 1;\n" : _W32(d0), _W32(d1) : "l"(a), "l"(b));
}
__device__ __forceinline__ void mma_ss_64x192_tb(float d0[32], float d1[32], float d2[32], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {" _A0_31 "," _A32_63 "," _A64_95 "}, %96, %97, 1, 1, 1, 0, 1;\n" : _W32(d0), _W32(d1), _W32(d2) : "l"(a), "l"(b));
}
__device__ __forceinline__ void mma_rs_64x64(float d[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" _A0_31 "}, {%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n" : _W32(d) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
}
__device__ __forceinline__ void mma_rs_64x192(float d0[32], float d1[32], float d2[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {" _A0_31 "," _A32_63 "," _A64_95 "}, {%96,%97,%98,%99}, %100, 1, 1, 1, 1;\n"
        : _W32(d0), _W32(d1), _W32(d2) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
}
template <int SA, int SB, bool KEQV_B>
__device__ __forceinline__ void mma_ss_8x4(float acc[16], const __nv_bfloat16* sA, const __nv_bfloat16* sB) {
    wg_fence();
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        int tb = KEQV_B ? (t < 2 ? t : t + 2) : t;
        uint64_t dA = desc128<8>(sA + t * SA), dB = desc128<8>(sB + tb * SB);
        #pragma unroll
        for (int k = 0; k < 4; ++k) mma_ss_64x32(acc, dA + 2 * k, dB + 2 * k);
    }
    wg_commit(); wg_wait<0>();
}
template <bool BF16>
__device__ __forceinline__ void st_tile(float a[32], void* base, int64_t r0, int64_t r1, bool m0, bool m1, int off, int lane, float sc0, float sc1) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c = off + j * 8 + (lane & 3) * 2;
        if constexpr (BF16) {
            auto* p = reinterpret_cast<__nv_bfloat16*>(base);
            if (m0) *reinterpret_cast<__nv_bfloat162*>(p + r0 + c) = __floats2bfloat162_rn(a[4*j+0] * sc0, a[4*j+1] * sc0);
            if (m1) *reinterpret_cast<__nv_bfloat162*>(p + r1 + c) = __floats2bfloat162_rn(a[4*j+2] * sc1, a[4*j+3] * sc1);
        } else {
            auto* p = reinterpret_cast<float*>(base);
            if (m0) *reinterpret_cast<float2*>(p + r0 + c) = make_float2(a[4*j+0], a[4*j+1]);
            if (m1) *reinterpret_cast<float2*>(p + r1 + c) = make_float2(a[4*j+2], a[4*j+3]);
        }
    }
}
static CUtensorMap make_tma_4d(const torch::Tensor& t, int tiles, int box_rows) {
    uint64_t gdim[4] = {64, (uint64_t)t.size(0), (uint64_t)tiles, (uint64_t)t.size(1)};
    uint64_t gstr[3] = {(uint64_t)(t.stride(0) * 2), 128ULL, (uint64_t)(t.stride(1) * 2)};
    uint32_t bdim[4] = {64, (uint32_t)box_rows, 1, 1};
    return make_tma_tiled(t.data_ptr(), 4, gdim, gstr, bdim);
}

__global__ void build_lpt_gpu_kernel(
    const int32_t* __restrict__ cu, int num_docs, int max_blks,
    int32_t* __restrict__ qd, int32_t* __restrict__ ql, int32_t* __restrict__ kd, int32_t* __restrict__ kl
) {
    extern __shared__ uint64_t skeys[];
    int tid = threadIdx.x;
    __shared__ int s_total;
    __shared__ int32_t s_doc[2048], s_off[2048], s_dl[2048];
    if (tid == 0) {
        int tot = 0;
        for (int d = 0; d < num_docs; ++d) {
            int dl = cu[d + 1] - cu[d];
            for (int off = 0; off < dl; off += 64) { s_doc[tot] = d; s_off[tot] = off; s_dl[tot] = dl; ++tot; }
        }
        s_total = tot;
    }
    __syncthreads();
    int tot = s_total, p2 = 1;
    while (p2 < tot) p2 <<= 1;

    auto sort_write = [&](bool is_key, int32_t* out_d, int32_t* out_l) {
        for (int i = tid; i < p2; i += 256) {
            if (i < tot) {
                int w = is_key ? (s_dl[i] - s_off[i]) : min(s_dl[i], s_off[i] + 64);
                skeys[i] = ((uint64_t)(0x7FFFFFFFu - (uint32_t)w) << 32) | (uint32_t)i;
            } else {
                skeys[i] = 0xFFFFFFFFFFFFFFFFULL;
            }
        }
        __syncthreads();
        for (int k = 2; k <= p2; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < p2; i += 256) {
                    int ixj = i ^ j;
                    if (ixj > i) {
                        bool asc = ((i & k) == 0);
                        uint64_t a = skeys[i], b = skeys[ixj];
                        if ((a > b) == asc) { skeys[i] = b; skeys[ixj] = a; }
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < tot; i += 256) { int src = (int)(skeys[i] & 0xFFFFFFFFu); out_d[i] = s_doc[src]; out_l[i] = s_off[src]; }
        for (int i = tot + tid; i < max_blks; i += 256) { out_d[i] = -1; out_l[i] = 0; }
        __syncthreads();
    };
    sort_write(false, qd, ql);
    sort_write(true, kd, kl);
}

__global__ void d512_preproc_d_kernel(const __nv_bfloat16* __restrict__ O, const __nv_bfloat16* __restrict__ dO, float* __restrict__ D, int T, int Hq, int64_t sdot, int64_t sdoh) {
    int t = blockIdx.x * 4 + (threadIdx.x >> 5), hq = blockIdx.y, lane = threadIdx.x & 31;
    if (t >= T) return;
    const __nv_bfloat16 *op = O + ((int64_t)t * Hq + hq) * 512, *dp = dO + (int64_t)t * sdot + (int64_t)hq * sdoh;
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c = k * 64 + lane * 2;
        float2 ov = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(op + c)), dv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dp + c));
        s += ov.x * dv.x + ov.y * dv.y;
    }
    s = warp_sum(s);
    if (lane == 0) D[(int64_t)hq * T + t] = s;
}

__global__ void d512_reduce_splits_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n4, int splits) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const float4* sp = reinterpret_cast<const float4*>(src);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < splits; ++s) {
        float4 v = sp[(int64_t)s * n4 + idx];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    __nv_bfloat162 a = __floats2bfloat162_rn(acc.x, acc.y), b = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 out{*reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&b)};
    reinterpret_cast<uint2*>(dst)[idx] = out;
}

// Zero-SMEM prefix-tree KV span cursor: walks strict ancestor segments [anc_ofs[seg]..anc_ofs[seg+1]) then self.
struct TreeKvIter {
    const int32_t *tin, *mid, *anc_seg;
    int a_idx, a_end, ds, self_len, span_base, span_len, off;
    __device__ __forceinline__ void load_span() {
        if (a_idx < a_end) { int a = anc_seg[a_idx]; span_base = tin[a]; span_len = mid[a] - span_base; }
        else { span_base = ds; span_len = self_len; }
    }
    __device__ __forceinline__ void init(const int32_t* t, const int32_t* m, const int32_t* aseg, int ab, int ae, int d_s, int s_l) {
        tin = t; mid = m; anc_seg = aseg; a_idx = ab; a_end = ae; ds = d_s; self_len = s_l; off = 0;
        load_span();
        while (off >= span_len && a_idx < a_end) { ++a_idx; off = 0; load_span(); }
    }
    __device__ __forceinline__ bool valid() const { return a_idx <= a_end && off < span_len; }
    __device__ __forceinline__ bool is_self() const { return a_idx == a_end; }
    __device__ __forceinline__ void next(int step) {
        off += step;
        while (off >= span_len && a_idx < a_end) { ++a_idx; off = 0; load_span(); }
    }
};

// 3-WG Warp-Specialized TMA + 50/50 Split-WG Softmax + 2x m64n128 SS FWD (0 spills, 0 warnings).
template <bool IS_TREE>
__global__ __launch_bounds__(384, 1) void d512_keqv_fwd_kernel(
    const __grid_constant__ CUtensorMap tmQ, const __grid_constant__ CUtensorMap tmK, const __grid_constant__ CUtensorMap tmV,
    __nv_bfloat16* __restrict__ O, float* __restrict__ LSE,
    const int32_t* __restrict__ tin, const int32_t* __restrict__ mid,
    const int32_t* __restrict__ anc_ofs, const int32_t* __restrict__ anc_seg,
    const int32_t* __restrict__ qd, const int32_t* __restrict__ ql,
    int T, int Hq, int group, float scale
) {
    constexpr float LOG2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;
    int blk = blockIdx.x, hq = blockIdx.y, doc = qd[blk];
    if (doc < 0) return;
    int hk = hq / group, q0 = ql[blk], ds = tin[doc], dl = mid[doc] - ds;
    int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;

    extern __shared__ __align__(1024) uint8_t smem[];
    auto *sQ = reinterpret_cast<__nv_bfloat16*>(smem), *sK0 = sQ + 8 * 4096, *sK1 = sK0 + 8 * 4096, *sVrot = sK1 + 8 * 4096;
    auto *sTmpF = reinterpret_cast<float*>(sVrot + 2 * 4096);
    auto *sP = reinterpret_cast<__nv_bfloat16*>(sTmpF);
    float *sA = reinterpret_cast<float*>(sP + 4096);
    auto *mb = reinterpret_cast<uint64_t*>(sTmpF + 4096);
    uint64_t *mb_q = mb + 0, *mb_kf = mb + 1, *mb_ke = mb + 3, *mb_vf = mb + 5, *mb_ve = mb + 6;

    if (tid == 0) {
        mbar_init(mb_q, 1); mbar_init(mb_kf + 0, 1); mbar_init(mb_kf + 1, 1);
        mbar_init(mb_ke + 0, 2); mbar_init(mb_ke + 1, 2); mbar_init(mb_vf, 1); mbar_init(mb_ve, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    int kv_end = min(dl, q0 + 64), n_iters = (kv_end + 63) >> 6;
    int ab = IS_TREE ? anc_ofs[doc] : 0, ae = IS_TREE ? anc_ofs[doc + 1] : 0;
    if (wg == 2) {
        reg_dec<40>();
        if (lt == 0) {
            mbar_expect_tx(mb_q, 64 * 1024);
            #pragma unroll
            for (int t = 0; t < 8; ++t) tma_4d(sQ + t * 4096, &tmQ, mb_q, 0, ds + q0, t, hq);
            auto load_kv = [&](__nv_bfloat16* dst, uint64_t* m, int kv_pos) {
                mbar_expect_tx(m, 64 * 1024);
                tma_4d(dst + 0 * 4096, &tmK, m, 0, kv_pos, 0, hk);
                tma_4d(dst + 1 * 4096, &tmK, m, 0, kv_pos, 1, hk);
                #pragma unroll
                for (int t = 2; t < 8; ++t) tma_4d(dst + t * 4096, &tmV, m, 0, kv_pos, t, hk);
            };
            int ke_ph[2] = {0, 0}, ve_ph = 0;
            if constexpr (!IS_TREE) {
                if (n_iters > 0) load_kv(sK0, mb_kf + 0, ds);
                for (int it = 0; it < n_iters; ++it) {
                    int n0 = it * 64;
                    if (it > 0) { mbar_wait(mb_ve, ve_ph); ve_ph ^= 1; }
                    mbar_expect_tx(mb_vf, 16 * 1024);
                    tma_4d(sVrot + 0 * 4096, &tmV, mb_vf, 0, ds + n0, 0, hk);
                    tma_4d(sVrot + 1 * 4096, &tmV, mb_vf, 0, ds + n0, 1, hk);
                    int nx = it + 1;
                    if (nx < n_iters) {
                        int nst = nx & 1;
                        if (nx >= 2) { mbar_wait(mb_ke + nst, ke_ph[nst]); ke_ph[nst] ^= 1; }
                        load_kv(nst ? sK1 : sK0, mb_kf + nst, ds + nx * 64);
                    }
                }
            } else {
                TreeKvIter cur, nxt;
                cur.init(tin, mid, anc_seg, ab, ae, ds, kv_end);
                if (cur.valid()) load_kv(sK0, mb_kf + 0, cur.span_base + cur.off);
                nxt = cur; nxt.next(64);
                for (int it = 0; cur.valid(); ++it, cur.next(64)) {
                    if (it > 0) { mbar_wait(mb_ve, ve_ph); ve_ph ^= 1; }
                    mbar_expect_tx(mb_vf, 16 * 1024);
                    tma_4d(sVrot + 0 * 4096, &tmV, mb_vf, 0, cur.span_base + cur.off, 0, hk);
                    tma_4d(sVrot + 1 * 4096, &tmV, mb_vf, 0, cur.span_base + cur.off, 1, hk);
                    if (nxt.valid()) {
                        int nx = it + 1, nst = nx & 1;
                        if (nx >= 2) { mbar_wait(mb_ke + nst, ke_ph[nst]); ke_ph[nst] ^= 1; }
                        load_kv(nst ? sK1 : sK0, mb_kf + nst, nxt.span_base + nxt.off);
                        nxt.next(64);
                    }
                }
            }
        }
        return;
    }

    reg_inc<232>();
    int warp = lt >> 5, lane = lt & 31, r0 = warp * 16 + (lane >> 2), r1 = r0 + 8, gm0 = q0 + r0, gm1 = q0 + r1;
    int my_r = (wg == 0) ? r0 : r1, my_gm = q0 + my_r;

    mbar_wait(mb_q, 0);
    float a0[32] = {0}, a1[32] = {0}, a2[32] = {0}, a3[32] = {0}, m_my = -1e30f, l_my = 0.0f, sl2 = scale * LOG2E;
    int kf_ph[2] = {0, 0}, vf_ph = 0;

    TreeKvIter cur;
    if constexpr (IS_TREE) cur.init(tin, mid, anc_seg, ab, ae, ds, kv_end);
    for (int it = 0; IS_TREE ? cur.valid() : (it < n_iters); ++it) {
        int st = it & 1;
        int n0 = IS_TREE ? cur.off : (it * 64);
        int slen = IS_TREE ? cur.span_len : dl;
        bool is_s = IS_TREE ? cur.is_self() : true;
        if constexpr (IS_TREE) cur.next(64);
        auto *sKc = st ? sK1 : sK0;
        mbar_wait(mb_kf + st, kf_ph[st]); kf_ph[st] ^= 1;

        float s[32] = {0};
        wg_fence();
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint64_t dA = desc128<8>(sQ + (wg * 4 + t) * 4096), dB = desc128<8>(sKc + (wg * 4 + t) * 4096);
            #pragma unroll
            for (int k = 0; k < 4; ++k) mma_ss_64x64(s, dA + 2 * k, dB + 2 * k);
        }
        wg_commit(); wg_wait<0>();

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int b = (wg == 0 ? 0 : 2048) + (lt << 4) + 2 * j;
            if (wg == 0) { sTmpF[b] = s[4*j+2]; sTmpF[b+1] = s[4*j+3]; }
            else         { sTmpF[b] = s[4*j+0]; sTmpF[b+1] = s[4*j+1]; }
        }
        math_sync();

        bool ca = is_s ? (n0 + 64 > q0) : (n0 + 64 > slen);
        float rm = m_my;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int b = (wg == 0 ? 2048 : 0) + (lt << 4) + 2 * j, gn0 = n0 + j * 8 + (lane & 3) * 2, gn1 = gn0 + 1;
            float v0 = ((wg == 0 ? s[4*j+0] : s[4*j+2]) + sTmpF[b]) * sl2;
            float v1 = ((wg == 0 ? s[4*j+1] : s[4*j+3]) + sTmpF[b+1]) * sl2;
            if (ca) {
                if (is_s) { if (gn0 > my_gm || gn0 >= dl) v0 = -1e30f; if (gn1 > my_gm || gn1 >= dl) v1 = -1e30f; }
                else      { if (gn0 >= slen) v0 = -1e30f; if (gn1 >= slen) v1 = -1e30f; }
            }
            s[2*j+0] = v0; s[2*j+1] = v1; rm = fmaxf(rm, fmaxf(v0, v1));
        }
        rm = shfl4_max(rm);
        float al = exp2f(m_my - rm); m_my = rm;
        float sl = 0.0f; uint32_t pv[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float p0 = exp2f(s[2*j+0] - m_my), p1 = exp2f(s[2*j+1] - m_my);
            sl += p0 + p1; pv[j] = f2_to_u1(p0, p1);
        }
        l_my = l_my * al + shfl4_sum(sl);

        math_sync();
        #pragma unroll
        for (int j = 0; j < 8; ++j) st_swiz64(sP, my_r, j * 8 + (lane & 3) * 2, pv[j]);
        if ((lane & 3) == 0) sA[my_r] = al;
        math_sync();

        float al0 = sA[r0], al1 = sA[r1];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            a0[4*j+0]*=al0; a0[4*j+1]*=al0; a0[4*j+2]*=al1; a0[4*j+3]*=al1;
            a1[4*j+0]*=al0; a1[4*j+1]*=al0; a1[4*j+2]*=al1; a1[4*j+3]*=al1;
            a2[4*j+0]*=al0; a2[4*j+1]*=al0; a2[4*j+2]*=al1; a2[4*j+3]*=al1;
            a3[4*j+0]*=al0; a3[4*j+1]*=al0; a3[4*j+2]*=al1; a3[4*j+3]*=al1;
        }

        uint64_t dP = desc128<8>(sP);
        if (wg == 0) { mbar_wait(mb_vf, vf_ph); vf_ph ^= 1; }
        uint64_t dB0 = desc128<512>(wg == 0 ? sVrot : sKc + 4 * 4096);
        uint64_t dB1 = desc128<512>(sKc + (wg == 0 ? 2 : 6) * 4096);
        wg_fence();
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            mma_ss_64x128_tb(a0, a1, dP + 2 * k, dB0 + 128 * k);
            mma_ss_64x128_tb(a2, a3, dP + 2 * k, dB1 + 128 * k);
        }
        wg_commit(); wg_wait<0>();
        if (lt == 0) { mbar_arrive(mb_ke + st); if (wg == 0) mbar_arrive(mb_ve); }
    }

    if ((lane & 3) == 0) {
        sA[my_r] = 1.0f / l_my;
        if (my_gm < dl) LSE[(int64_t)hq * T + ds + my_gm] = m_my * LN2 + logf(l_my);
    }
    math_sync();
    float il0 = sA[r0], il1 = sA[r1];
    int64_t row0 = ((int64_t)(ds + gm0) * Hq + hq) * 512, row1 = ((int64_t)(ds + gm1) * Hq + hq) * 512;
    st_tile<true>(a0, O, row0, row1, gm0 < dl, gm1 < dl, wg ? 64 : 0, lane, il0, il1);
    st_tile<true>(a1, O, row0, row1, gm0 < dl, gm1 < dl, wg ? 320 : 256, lane, il0, il1);
    st_tile<true>(a2, O, row0, row1, gm0 < dl, gm1 < dl, wg ? 384 : 128, lane, il0, il1);
    st_tile<true>(a3, O, row0, row1, gm0 < dl, gm1 < dl, wg ? 448 : 192, lane, il0, il1);
}

// 3-WG Warp-Specialized (WG2 TMA producer, WG0/WG1 math) + BN=32 ST2 + mma_rs_64x64/192 BWD_DQ (0 spills).
template <bool IS_TREE>
__global__ __launch_bounds__(384, 1) void d512_keqv_bwd_dq_kernel(
    const __grid_constant__ CUtensorMap tmQ, const __grid_constant__ CUtensorMap tmDO,
    const __grid_constant__ CUtensorMap tmK32, const __grid_constant__ CUtensorMap tmV32,
    __nv_bfloat16* __restrict__ dQ, const float* __restrict__ LSE, const float* __restrict__ Dp,
    const int32_t* __restrict__ tin, const int32_t* __restrict__ mid,
    const int32_t* __restrict__ anc_ofs, const int32_t* __restrict__ anc_seg,
    const int32_t* __restrict__ qd, const int32_t* __restrict__ ql,
    int T, int Hq, int group, float scale
) {
    constexpr float LOG2E = 1.4426950408889634f;
    int blk = blockIdx.x, hq = blockIdx.y, doc = qd[blk];
    if (doc < 0) return;
    int hk = hq / group, q0 = ql[blk], ds = tin[doc], dl = mid[doc] - ds;
    int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;

    extern __shared__ __align__(1024) uint8_t smem[];
    auto *sQ = reinterpret_cast<__nv_bfloat16*>(smem), *sDO = sQ + 8 * 4096;
    auto *sKV0 = sDO + 8 * 4096, *sKV1 = sKV0 + 10 * 2048;
    auto *sTmpF = reinterpret_cast<float*>(sKV1 + 10 * 2048);
    auto *sDS = reinterpret_cast<uint32_t*>(sTmpF + 2048);
    auto *mb = reinterpret_cast<uint64_t*>(sDS + 1024);
    uint64_t *mb_q = mb + 0, *mb_kvf = mb + 1, *mb_kve = mb + 3;

    if (tid == 0) {
        mbar_init(mb_q, 1); mbar_init(mb_kvf + 0, 1); mbar_init(mb_kvf + 1, 1);
        mbar_init(mb_kve + 0, 2); mbar_init(mb_kve + 1, 2);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    int kv_end = min(dl, q0 + 64), n_iters = (kv_end + 31) >> 5;
    int ab = IS_TREE ? anc_ofs[doc] : 0, ae = IS_TREE ? anc_ofs[doc + 1] : 0;
    if (wg == 2) {
        reg_dec<40>();
        if (lt == 0) {
            mbar_expect_tx(mb_q, 128 * 1024);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                tma_4d(sQ + t * 4096, &tmQ, mb_q, 0, ds + q0, t, hq);
                tma_4d(sDO + t * 4096, &tmDO, mb_q, 0, ds + q0, (t == 1 ? 4 : (t == 4 ? 1 : t)), hq);
            }
            int kve_ph[2] = {0, 0};
            TreeKvIter cur;
            if constexpr (IS_TREE) cur.init(tin, mid, anc_seg, ab, ae, ds, kv_end);
            for (int it = 0; IS_TREE ? cur.valid() : (it < n_iters); ++it) {
                int st = it & 1;
                int kv_pos = IS_TREE ? (cur.span_base + cur.off) : (ds + it * 32);
                if constexpr (IS_TREE) cur.next(32);
                if (it >= 2) { mbar_wait(mb_kve + st, kve_ph[st]); kve_ph[st] ^= 1; }
                auto *dst = st ? sKV1 : sKV0;
                uint64_t *m = mb_kvf + st;
                mbar_expect_tx(m, 40 * 1024);
                tma_4d(dst + 0 * 2048, &tmK32, m, 0, kv_pos, 0, hk);
                tma_4d(dst + 1 * 2048, &tmK32, m, 0, kv_pos, 1, hk);
                #pragma unroll
                for (int t = 0; t < 8; ++t) tma_4d(dst + (2 + t) * 2048, &tmV32, m, 0, kv_pos, t, hk);
            }
        }
        return;
    }

    reg_inc<232>();
    int warp = lt >> 5, lane = lt & 31, r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    int gm0 = q0 + r0, gm1 = q0 + r1, my_gm = (wg == 0) ? gm0 : gm1;
    float my_lse = (my_gm < dl) ? LSE[(int64_t)hq * T + ds + my_gm] * LOG2E : 0.0f;
    float Di0 = (gm0 < dl) ? Dp[(int64_t)hq * T + ds + gm0] : 0.0f;
    float Di1 = (gm1 < dl) ? Dp[(int64_t)hq * T + ds + gm1] : 0.0f;
    float dq0[32] = {0}, dq1[32] = {0}, dq2[32] = {0}, dq3[32] = {0}, sl2 = scale * LOG2E;
    int kvf_ph[2] = {0, 0};

    mbar_wait(mb_q, 0);
    TreeKvIter cur;
    if constexpr (IS_TREE) cur.init(tin, mid, anc_seg, ab, ae, ds, kv_end);
    for (int it = 0; IS_TREE ? cur.valid() : (it < n_iters); ++it) {
        int st = it & 1;
        int n0 = IS_TREE ? cur.off : (it * 32);
        int slen = IS_TREE ? cur.span_len : dl;
        bool is_s = IS_TREE ? cur.is_self() : true;
        if constexpr (IS_TREE) cur.next(32);
        auto *sKc = st ? sKV1 : sKV0;
        mbar_wait(mb_kvf + st, kvf_ph[st]); kvf_ph[st] ^= 1;

        float acc[16] = {0};
        if (wg == 0) {
            mma_ss_8x4<4096, 2048, true>(acc, sQ, sKc);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sTmpF[(lt << 3) + 2*j + 0] = acc[4*j + 2];
                sTmpF[(lt << 3) + 2*j + 1] = acc[4*j + 3];
            }
        } else {
            mma_ss_8x4<4096, 2048, false>(acc, sDO, sKc + 2 * 2048);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sTmpF[1024 + (lt << 3) + 2*j + 0] = acc[4*j + 0] - Di0;
                sTmpF[1024 + (lt << 3) + 2*j + 1] = acc[4*j + 1] - Di0;
            }
        }
        math_sync();

        bool ca = is_s ? (n0 + 32 > q0) : (n0 + 32 > slen);
        uint32_t my_ds[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gn0 = n0 + j * 8 + (lane & 3) * 2, gn1 = gn0 + 1;
            int b = (wg == 0 ? 1024 : 0) + (lt << 3) + 2*j;
            float s0 = (wg == 0) ? acc[4*j + 0] : sTmpF[b + 0], s1 = (wg == 0) ? acc[4*j + 1] : sTmpF[b + 1];
            float dp0 = (wg == 0) ? sTmpF[b + 0] : (acc[4*j + 2] - Di1), dp1 = (wg == 0) ? sTmpF[b + 1] : (acc[4*j + 3] - Di1);
            float p0 = exp2f(s0 * sl2 - my_lse), p1 = exp2f(s1 * sl2 - my_lse);
            if (ca) {
                if (is_s) { if (gn0 > my_gm || gn0 >= dl) p0 = 0.0f; if (gn1 > my_gm || gn1 >= dl) p1 = 0.0f; }
                else      { if (gn0 >= slen) p0 = 0.0f; if (gn1 >= slen) p1 = 0.0f; }
            }
            my_ds[j] = f2_to_u1(p0 * dp0, p1 * dp1);
            sDS[wg * 512 + (lt << 2) + j] = my_ds[j];
        }
        math_sync();

        uint32_t dsr[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t oth = sDS[(wg ^ 1) * 512 + (lt << 2) + j];
            dsr[2 * j + 0] = (wg == 0) ? my_ds[j] : oth;
            dsr[2 * j + 1] = (wg == 0) ? oth : my_ds[j];
        }
        uint64_t b0 = desc128<8>(sKc + wg * 2048), b3 = desc128<256>(sKc + (wg == 0 ? 4 : 7) * 2048);
        wg_fence();
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            uint32_t a0 = dsr[4*k+0], a1 = dsr[4*k+1], a2 = dsr[4*k+2], a3 = dsr[4*k+3];
            mma_rs_64x64(dq0, a0, a1, a2, a3, b0 + 128 * k);
            mma_rs_64x192(dq1, dq2, dq3, a0, a1, a2, a3, b3 + 128 * k);
        }
        wg_commit(); wg_wait<0>();
        if (lt == 0) mbar_arrive(mb_kve + st);
    }
    int off_k = wg * 64, base_v = (wg == 0 ? 128 : 320);
    int64_t row0 = ((int64_t)(ds + gm0) * Hq + hq) * 512, row1 = ((int64_t)(ds + gm1) * Hq + hq) * 512;
    st_tile<true>(dq0, dQ, row0, row1, gm0 < dl, gm1 < dl, off_k, lane, scale, scale);
    st_tile<true>(dq1, dQ, row0, row1, gm0 < dl, gm1 < dl, base_v + 0, lane, scale, scale);
    st_tile<true>(dq2, dQ, row0, row1, gm0 < dl, gm1 < dl, base_v + 64, lane, scale, scale);
    st_tile<true>(dq3, dQ, row0, row1, gm0 < dl, gm1 < dl, base_v + 128, lane, scale, scale);
}

// 3-WG Warp-Specialized BM=64 TMA + m64n64/m64n192 SS BWD_DKV (50/50 balanced, 0 spills, 0 warnings).
template <bool OUT_BF16>
__global__ __launch_bounds__(384, 1) void d512_keqv_bwd_dkv_kernel(
    const __grid_constant__ CUtensorMap tmQ, const __grid_constant__ CUtensorMap tmK,
    const __grid_constant__ CUtensorMap tmV, const __grid_constant__ CUtensorMap tmDO,
    void* __restrict__ dKo, void* __restrict__ dVo,
    const float* __restrict__ LSE, const float* __restrict__ Dp,
    const int32_t* __restrict__ tin, const int32_t* __restrict__ mid, const int32_t* __restrict__ tout,
    const int32_t* __restrict__ kd, const int32_t* __restrict__ kl,
    int T, int Hk, int group, int splits, int hpc, float scale
) {
    constexpr float LOG2E = 1.4426950408889634f;
    int blk = blockIdx.x, hs = blockIdx.y, doc = kd[blk];
    if (doc < 0) return;
    int hk = hs / splits, sub = hs % splits, hq0 = hk * group + sub * hpc;
    int k0 = kl[blk], ds = tin[doc], k_lim = mid[doc] - ds, q_lim = tout[doc] - ds;
    int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;

    extern __shared__ __align__(1024) uint8_t smem[];
    auto *sKV = reinterpret_cast<__nv_bfloat16*>(smem), *sQ = sKV + 10 * 4096, *sDO = sQ + 8 * 4096;
    auto *sTmpF = reinterpret_cast<float*>(sDO + 8 * 4096);
    auto *sP = reinterpret_cast<__nv_bfloat16*>(sTmpF), *sDS = sP + 4096;
    float *sL0 = sTmpF + 4096, *sD0 = sL0 + 64, *sL1 = sD0 + 64, *sD1 = sL1 + 64;
    auto *mb = reinterpret_cast<uint64_t*>(sD1 + 64);
    uint64_t *mb_kv = mb + 0, *mb_qf = mb + 1, *mb_qe = mb + 2, *mb_dof = mb + 3, *mb_doe = mb + 4;

    if (tid == 0) {
        mbar_init(mb_kv, 1); mbar_init(mb_qf, 1); mbar_init(mb_qe, 2); mbar_init(mb_dof, 1); mbar_init(mb_doe, 2);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    int n_iters = (q_lim - k0 + 63) >> 6;
    if (wg == 2) {
        reg_dec<40>();
        if (lt == 0) {
            mbar_expect_tx(mb_kv, 80 * 1024);
            tma_4d(sKV + 0 * 4096, &tmK, mb_kv, 0, ds + k0, 0, hk);
            tma_4d(sKV + 1 * 4096, &tmK, mb_kv, 0, ds + k0, 1, hk);
            #pragma unroll
            for (int t = 0; t < 8; ++t) tma_4d(sKV + (2 + t) * 4096, &tmV, mb_kv, 0, ds + k0, t, hk);
            int qe_ph = 0, doe_ph = 0;
            bool first_q = true, first_do = true;
            for (int g = 0; g < hpc; ++g) {
                int hq = hq0 + g;
                for (int it = 0; it < n_iters; ++it) {
                    int m0 = k0 + it * 64;
                    if (!first_do) { mbar_wait(mb_doe, doe_ph); doe_ph ^= 1; }
                    first_do = false;
                    mbar_expect_tx(mb_dof, 64 * 1024);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) tma_4d(sDO + t * 4096, &tmDO, mb_dof, 0, ds + m0, (t == 1 ? 4 : (t == 4 ? 1 : t)), hq);
                    if (!first_q) { mbar_wait(mb_qe, qe_ph); qe_ph ^= 1; }
                    first_q = false;
                    mbar_expect_tx(mb_qf, 64 * 1024);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) tma_4d(sQ + t * 4096, &tmQ, mb_qf, 0, ds + m0, t, hq);
                }
            }
        }
        return;
    }

    reg_inc<232>();
    int warp = lt >> 5, lane = lt & 31, r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    int my_r = (wg == 0) ? r0 : r1, my_gn = k0 + my_r;

    mbar_wait(mb_kv, 0);
    float dk0[32] = {0}, dv0[32] = {0}, dv1[32] = {0}, dv2[32] = {0}, dv3[32] = {0}, sl2 = scale * LOG2E;
    int qf_ph = 0, dof_ph = 0, step_idx = 0;

    for (int g = 0; g < hpc; ++g) {
        int hq = hq0 + g;
        const float *lh = LSE + (int64_t)hq * T + ds, *dh = Dp + (int64_t)hq * T + ds;
        for (int it = 0; it < n_iters; ++it) {
            int m0 = k0 + it * 64, sb = step_idx & 1;
            float *sL = sb ? sL1 : sL0, *sD = sb ? sD1 : sD0;
            if (wg == 0 && lt < 64) { int gm = m0 + lt; sL[lt] = gm < q_lim ? lh[gm] * LOG2E : 0.0f; }
            if (wg == 1 && lt < 64) { int gm = m0 + lt; sD[lt] = gm < q_lim ? dh[gm] : 0.0f; }

            float acc[32] = {0};
            if (wg == 0) {
                mbar_wait(mb_qf, qf_ph); qf_ph ^= 1;
                wg_fence();
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    int tk = (t < 2 ? t : t + 2);
                    uint64_t dA = desc128<8>(sKV + tk * 4096), dB = desc128<8>(sQ + t * 4096);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) mma_ss_64x64(acc, dA + 2 * k, dB + 2 * k);
                }
                wg_commit(); wg_wait<0>();
                mbar_wait(mb_dof, dof_ph); dof_ph ^= 1;
            } else {
                mbar_wait(mb_dof, dof_ph); dof_ph ^= 1;
                wg_fence();
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    uint64_t dA = desc128<8>(sKV + (2 + t) * 4096), dB = desc128<8>(sDO + t * 4096);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) mma_ss_64x64(acc, dA + 2 * k, dB + 2 * k);
                }
                wg_commit(); wg_wait<0>();
                mbar_wait(mb_qf, qf_ph); qf_ph ^= 1;
            }

            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c0 = j * 8 + (lane & 3) * 2, b = (wg == 0 ? 0 : 2048) + (lt << 4) + 2 * j;
                if (wg == 0) { sTmpF[b] = acc[4*j+2]; sTmpF[b+1] = acc[4*j+3]; }
                else         { sTmpF[b] = acc[4*j+0] - sD[c0]; sTmpF[b+1] = acc[4*j+1] - sD[c0+1]; }
            }
            math_sync();

            bool ed = (m0 < k0 + 64) || (m0 + 64 > q_lim) || (k0 + 64 > k_lim);
            uint32_t pv[8], dsv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c0 = j * 8 + (lane & 3) * 2, gm0 = m0 + c0, gm1 = gm0 + 1, b = (wg == 0 ? 2048 : 0) + (lt << 4) + 2 * j;
                float s0 = (wg == 0) ? acc[4*j+0] : sTmpF[b], s1 = (wg == 0) ? acc[4*j+1] : sTmpF[b+1];
                float dp0 = (wg == 0) ? sTmpF[b] : (acc[4*j+2] - sD[c0]), dp1 = (wg == 0) ? sTmpF[b+1] : (acc[4*j+3] - sD[c0+1]);
                float p0 = exp2f(s0 * sl2 - sL[c0]), p1 = exp2f(s1 * sl2 - sL[c0+1]);
                if (ed) { if (my_gn > gm0 || gm0 >= q_lim || my_gn >= k_lim) p0 = 0.0f; if (my_gn > gm1 || gm1 >= q_lim || my_gn >= k_lim) p1 = 0.0f; }
                pv[j] = f2_to_u1(p0, p1);
                dsv[j] = f2_to_u1(p0 == 0.0f ? 0.0f : p0 * dp0 * scale, p1 == 0.0f ? 0.0f : p1 * dp1 * scale);
            }
            math_sync();
            #pragma unroll
            for (int j = 0; j < 8; ++j) { int c0 = j * 8 + (lane & 3) * 2; st_swiz64(sP, my_r, c0, pv[j]); st_swiz64(sDS, my_r, c0, dsv[j]); }
            math_sync();

            uint64_t dP = desc128<8>(sP), dDS = desc128<8>(sDS);
            int base_v = (wg == 0) ? 2 : 5;
            uint64_t b_do0 = desc128<512>(sDO + wg * 4096), b_do3 = desc128<512>(sDO + base_v * 4096);
            wg_fence();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                mma_ss_64x64_tb(dv0, dP + 2 * k, b_do0 + 128 * k);
                mma_ss_64x192_tb(dv1, dv2, dv3, dP + 2 * k, b_do3 + 128 * k);
            }
            wg_commit(); wg_wait<0>();
            if (lt == 0) mbar_arrive(mb_doe);

            uint64_t b_q0 = desc128<512>(sQ + wg * 4096), b_q3 = desc128<512>(sQ + base_v * 4096);
            wg_fence();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                mma_ss_64x64_tb(dk0, dDS + 2 * k, b_q0 + 128 * k);
                mma_ss_64x192_tb(dv1, dv2, dv3, dDS + 2 * k, b_q3 + 128 * k);
            }
            wg_commit(); wg_wait<0>();
            if (lt == 0) mbar_arrive(mb_qe);
            ++step_idx;
        }
    }

    int gn0 = k0 + r0, gn1 = k0 + r1, off_k = wg * 64, base_v = (wg == 0 ? 128 : 320);
    int64_t sl0 = ((int64_t)sub * T + ds + gn0) * Hk + hk, sl1 = ((int64_t)sub * T + ds + gn1) * Hk + hk;
    st_tile<OUT_BF16>(dk0, dKo, sl0 * 128, sl1 * 128, gn0 < k_lim, gn1 < k_lim, off_k, lane, 1.0f, 1.0f);
    st_tile<OUT_BF16>(dv0, dVo, sl0 * 512, sl1 * 512, gn0 < k_lim, gn1 < k_lim, off_k, lane, 1.0f, 1.0f);
    st_tile<OUT_BF16>(dv1, dVo, sl0 * 512, sl1 * 512, gn0 < k_lim, gn1 < k_lim, base_v + 0, lane, 1.0f, 1.0f);
    st_tile<OUT_BF16>(dv2, dVo, sl0 * 512, sl1 * 512, gn0 < k_lim, gn1 < k_lim, base_v + 64, lane, 1.0f, 1.0f);
    st_tile<OUT_BF16>(dv3, dVo, sl0 * 512, sl1 * 512, gn0 < k_lim, gn1 < k_lim, base_v + 128, lane, 1.0f, 1.0f);
}

constexpr int _FWD_SM = 26 * 8192 + 16384 + 1024, _DQ_SM = 224 * 1024, _DKV_SM = 26 * 8192 + 16384 + 2048;
#define _I32(x) (x).data_ptr<int32_t>()

void init_smem() {
    auto set = [](auto fn, int sm) { cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); };
    set(d512_keqv_fwd_kernel<false>, _FWD_SM); set(d512_keqv_fwd_kernel<true>, _FWD_SM);
    set(d512_keqv_bwd_dq_kernel<false>, _DQ_SM); set(d512_keqv_bwd_dq_kernel<true>, _DQ_SM);
    set(d512_keqv_bwd_dkv_kernel<true>, _DKV_SM); set(d512_keqv_bwd_dkv_kernel<false>, _DKV_SM);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void build_lpt_gpu(torch::Tensor cu, int max_blks, torch::Tensor qd, torch::Tensor ql, torch::Tensor kd, torch::Tensor kl) {
    int p2 = 1; while (p2 < max_blks) p2 <<= 1;
    build_lpt_gpu_kernel<<<1, 256, p2 * sizeof(uint64_t), _STRM>>>(_I32(cu), cu.size(0) - 1, max_blks, _I32(qd), _I32(ql), _I32(kd), _I32(kl));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void fwd_keqv(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor O, torch::Tensor LSE, torch::Tensor cu, torch::Tensor qd, torch::Tensor ql, double scale) {
    int T = Q.size(0), Hq = Q.size(1), Hk = K.size(1);
    d512_keqv_fwd_kernel<false><<<dim3(qd.size(0), Hq), 384, _FWD_SM, _STRM>>>(
        make_tma_4d(Q, 8, 64), make_tma_4d(K, 2, 64), make_tma_4d(V, 8, 64),
        _BFM(O), LSE.data_ptr<float>(), _I32(cu), _I32(cu) + 1, nullptr, nullptr, _I32(qd), _I32(ql), T, Hq, Hq / Hk, (float)scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void fwd_keqv_tree(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor O, torch::Tensor LSE,
                   torch::Tensor tin, torch::Tensor mid, torch::Tensor anc_ofs, torch::Tensor anc_seg,
                   torch::Tensor qd, torch::Tensor ql, double scale) {
    int T = Q.size(0), Hq = Q.size(1), Hk = K.size(1);
    d512_keqv_fwd_kernel<true><<<dim3(qd.size(0), Hq), 384, _FWD_SM, _STRM>>>(
        make_tma_4d(Q, 8, 64), make_tma_4d(K, 2, 64), make_tma_4d(V, 8, 64),
        _BFM(O), LSE.data_ptr<float>(), _I32(tin), _I32(mid), _I32(anc_ofs), _I32(anc_seg), _I32(qd), _I32(ql), T, Hq, Hq / Hk, (float)scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void preproc_d(torch::Tensor O, torch::Tensor dO, torch::Tensor D) {
    d512_preproc_d_kernel<<<dim3((O.size(0) + 3) / 4, O.size(1)), 128, 0, _STRM>>>(_BF(O), _BF(dO), D.data_ptr<float>(), O.size(0), O.size(1), dO.stride(0), dO.stride(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void bwd_dq_keqv(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor dO, torch::Tensor dQ, torch::Tensor LSE, torch::Tensor Dp, torch::Tensor cu, torch::Tensor qd, torch::Tensor ql, double scale) {
    int T = Q.size(0), Hq = Q.size(1), Hk = K.size(1);
    d512_keqv_bwd_dq_kernel<false><<<dim3(qd.size(0), Hq), 384, _DQ_SM, _STRM>>>(
        make_tma_4d(Q, 8, 64), make_tma_4d(dO, 8, 64), make_tma_4d(K, 2, 32), make_tma_4d(V, 8, 32),
        _BFM(dQ), LSE.data_ptr<float>(), Dp.data_ptr<float>(), _I32(cu), _I32(cu) + 1, nullptr, nullptr, _I32(qd), _I32(ql), T, Hq, Hq / Hk, (float)scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void bwd_dq_keqv_tree(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor dO, torch::Tensor dQ, torch::Tensor LSE, torch::Tensor Dp,
                      torch::Tensor tin, torch::Tensor mid, torch::Tensor anc_ofs, torch::Tensor anc_seg,
                      torch::Tensor qd, torch::Tensor ql, double scale) {
    int T = Q.size(0), Hq = Q.size(1), Hk = K.size(1);
    d512_keqv_bwd_dq_kernel<true><<<dim3(qd.size(0), Hq), 384, _DQ_SM, _STRM>>>(
        make_tma_4d(Q, 8, 64), make_tma_4d(dO, 8, 64), make_tma_4d(K, 2, 32), make_tma_4d(V, 8, 32),
        _BFM(dQ), LSE.data_ptr<float>(), Dp.data_ptr<float>(), _I32(tin), _I32(mid), _I32(anc_ofs), _I32(anc_seg), _I32(qd), _I32(ql), T, Hq, Hq / Hk, (float)scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void bwd_dkv_keqv(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor dO, torch::Tensor dK, torch::Tensor dV, torch::Tensor LSE, torch::Tensor Dp, torch::Tensor cu, torch::Tensor kd, torch::Tensor kl, int splits, double scale) {
    int T = Q.size(0), Hq = Q.size(1), Hk = K.size(1), group = Hq / Hk;
    auto launch = [&](auto bf16_tag) {
        d512_keqv_bwd_dkv_kernel<decltype(bf16_tag)::value><<<dim3(kd.size(0), Hk * splits), 384, _DKV_SM, _STRM>>>(
            make_tma_4d(Q, 8, 64), make_tma_4d(K, 2, 64), make_tma_4d(V, 8, 64), make_tma_4d(dO, 8, 64),
            dK.data_ptr(), dV.data_ptr(), LSE.data_ptr<float>(), Dp.data_ptr<float>(),
            _I32(cu), _I32(cu) + 1, _I32(cu) + 1, _I32(kd), _I32(kl), T, Hk, group, splits, group / splits, (float)scale);
    };
    (splits == 1) ? launch(std::true_type{}) : launch(std::false_type{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void bwd_dkv_keqv_tree(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor dO, torch::Tensor dK, torch::Tensor dV, torch::Tensor LSE, torch::Tensor Dp,
                       torch::Tensor tin, torch::Tensor mid, torch::Tensor tout, torch::Tensor kd, torch::Tensor kl, int splits, double scale) {
    int T = Q.size(0), Hq = Q.size(1), Hk = K.size(1), group = Hq / Hk;
    auto launch = [&](auto bf16_tag) {
        d512_keqv_bwd_dkv_kernel<decltype(bf16_tag)::value><<<dim3(kd.size(0), Hk * splits), 384, _DKV_SM, _STRM>>>(
            make_tma_4d(Q, 8, 64), make_tma_4d(K, 2, 64), make_tma_4d(V, 8, 64), make_tma_4d(dO, 8, 64),
            dK.data_ptr(), dV.data_ptr(), LSE.data_ptr<float>(), Dp.data_ptr<float>(),
            _I32(tin), _I32(mid), _I32(tout), _I32(kd), _I32(kl), T, Hk, group, splits, group / splits, (float)scale);
    };
    (splits == 1) ? launch(std::true_type{}) : launch(std::false_type{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
__global__ void fused_kv_gather_kernel(
    const uint4* __restrict__ K, const uint4* __restrict__ V,
    uint4* __restrict__ Ko, uint4* __restrict__ Vo,
    const int32_t* __restrict__ k_idx, int M, int row_u4
) {
    int j = blockIdx.x;
    if (j >= M) return;
    int src = k_idx[j];
    const uint4* ks = K + (int64_t)src * row_u4;
    const uint4* vs = V + (int64_t)src * row_u4;
    uint4* kd = Ko + (int64_t)j * row_u4;
    uint4* vd = Vo + (int64_t)j * row_u4;
    for (int i = threadIdx.x; i < row_u4; i += blockDim.x) {
        kd[i] = ks[i];
        vd[i] = vs[i];
    }
}

__global__ void fused_kv_reduce_csr_kernel(
    const uint4* __restrict__ dKg, const uint4* __restrict__ dVg,
    uint4* __restrict__ dK, uint4* __restrict__ dV,
    const int32_t* __restrict__ rev_ofs, const int32_t* __restrict__ rev_idx,
    int N, int row_u4
) {
    int s = blockIdx.x;
    if (s >= N) return;
    int lo = rev_ofs[s], hi = rev_ofs[s + 1];
    for (int i = threadIdx.x; i < row_u4; i += blockDim.x) {
        if (hi == lo) {
            uint4 z = make_uint4(0, 0, 0, 0);
            dK[(int64_t)s * row_u4 + i] = z;
            dV[(int64_t)s * row_u4 + i] = z;
            continue;
        }
        if (hi - lo == 1) {
            int j = rev_idx[lo];
            dK[(int64_t)s * row_u4 + i] = dKg[(int64_t)j * row_u4 + i];
            dV[(int64_t)s * row_u4 + i] = dVg[(int64_t)j * row_u4 + i];
            continue;
        }
        float ak[8] = {0}, av[8] = {0};
        for (int p = lo; p < hi; ++p) {
            int j = rev_idx[p];
            uint4 kv = dKg[(int64_t)j * row_u4 + i];
            uint4 vv = dVg[(int64_t)j * row_u4 + i];
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float2 kf = __bfloat1622float2(kp[c]);
                float2 vf = __bfloat1622float2(vp[c]);
                ak[2*c] += kf.x; ak[2*c+1] += kf.y;
                av[2*c] += vf.x; av[2*c+1] += vf.y;
            }
        }
        uint4 ok, ov;
        __nv_bfloat162* okp = reinterpret_cast<__nv_bfloat162*>(&ok);
        __nv_bfloat162* ovp = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            okp[c] = __floats2bfloat162_rn(ak[2*c], ak[2*c+1]);
            ovp[c] = __floats2bfloat162_rn(av[2*c], av[2*c+1]);
        }
        dK[(int64_t)s * row_u4 + i] = ok;
        dV[(int64_t)s * row_u4 + i] = ov;
    }
}

void reduce_splits(torch::Tensor PK, torch::Tensor PV, torch::Tensor OK, torch::Tensor OV) {
    int sp = PK.size(0);
    int64_t nk4 = OK.numel() / 4, nv4 = OV.numel() / 4;
    d512_reduce_splits_kernel<<<(nk4 + 255) / 256, 256, 0, _STRM>>>(PK.data_ptr<float>(), _BFM(OK), nk4, sp);
    d512_reduce_splits_kernel<<<(nv4 + 255) / 256, 256, 0, _STRM>>>(PV.data_ptr<float>(), _BFM(OV), nv4, sp);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void kv_gather_csr(torch::Tensor K, torch::Tensor V, torch::Tensor Ko, torch::Tensor Vo, torch::Tensor k_idx) {
    int M = k_idx.size(0);
    int row_u4 = (K.size(1) * K.size(2)) / 8;
    if (M > 0) {
        fused_kv_gather_kernel<<<M, 256, 0, _STRM>>>(
            (const uint4*)K.data_ptr(), (const uint4*)V.data_ptr(),
            (uint4*)Ko.data_ptr(), (uint4*)Vo.data_ptr(), _I32(k_idx), M, row_u4);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
void kv_reduce_csr(torch::Tensor dKg, torch::Tensor dVg, torch::Tensor dK, torch::Tensor dV, torch::Tensor rev_ofs, torch::Tensor rev_idx) {
    int N = dK.size(0);
    int row_u4 = (dK.size(1) * dK.size(2)) / 8;
    if (N > 0) {
        fused_kv_reduce_csr_kernel<<<N, 256, 0, _STRM>>>(
            (const uint4*)dKg.data_ptr(), (const uint4*)dVg.data_ptr(),
            (uint4*)dK.data_ptr(), (uint4*)dV.data_ptr(), _I32(rev_ofs), _I32(rev_idx), N, row_u4);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_smem", &init_smem); m.def("build_lpt_gpu", &build_lpt_gpu); m.def("fwd_keqv", &fwd_keqv);
    m.def("fwd_keqv_tree", &fwd_keqv_tree); m.def("preproc_d", &preproc_d); m.def("bwd_dq_keqv", &bwd_dq_keqv);
    m.def("bwd_dq_keqv_tree", &bwd_dq_keqv_tree); m.def("bwd_dkv_keqv", &bwd_dkv_keqv);
    m.def("bwd_dkv_keqv_tree", &bwd_dkv_keqv_tree); m.def("reduce_splits", &reduce_splits);
    m.def("kv_gather_csr", &kv_gather_csr); m.def("kv_reduce_csr", &kv_reduce_csr);
}
"""
)


def _get_wgmma_ext():
    return load_gemma4_cuda_ext(_D512_EXT_NAME, _WGMMA_CUDA_SRC, hopper_only=True, init_fn="init_smem")


def _cached_lpt_table(
    cu: torch.Tensor, *, is_key: bool, cache, total: int | None = None, ext=None
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (is_key, 64)
    if cache is not None and key in cache:
        return cache[key]
    num_docs = cu.numel() - 1
    if ext is not None and total is not None and total > 0 and num_docs > 0 and cu.is_cuda:
        max_blks = min(total, (total + 63 * num_docs) // 64)
        if max_blks <= _GPU_LPT_MAX_BLOCKS:
            qd, ql, kd, kl = (torch.empty(max_blks, device=cu.device, dtype=torch.int32) for _ in range(4))
            ext.build_lpt_gpu(cu.contiguous(), max_blks, qd, ql, kd, kl)
            if cache is not None:
                cache[(False, 64)] = (qd, ql)
                cache[(True, 64)] = (kd, kl)
            return (kd, kl) if is_key else (qd, ql)
    blocks = sorted(
        (
            ((dl - off) if is_key else min(dl, off + 64), doc, off)
            for doc, dl in enumerate((cu[1:] - cu[:-1]).tolist())
            for off in range(0, dl, 64)
        ),
        key=lambda x: -x[0],
    )
    table = tuple(torch.tensor([b[i] for b in blocks], device=cu.device, dtype=torch.int32) for i in (1, 2))
    if cache is not None:
        cache[key] = table
    return table


def _tma_ok(t: torch.Tensor) -> bool:
    return (
        t.stride(-1) == 1
        and t.stride(0) >= 8
        and t.stride(1) >= 8
        and t.stride(0) % 8 == 0
        and t.stride(1) % 8 == 0
        and t.data_ptr() % 16 == 0
    )


def _to_tf3(t: torch.Tensor) -> torch.Tensor:
    b, h, s, d = t.shape
    tf = t.transpose(1, 2)
    if b == 1:
        v = tf.squeeze(0)
        return v if _tma_ok(v) else v.contiguous()
    v = tf.view(b * s, h, d) if tf.is_contiguous() else tf.contiguous().view(b * s, h, d)
    return v if _tma_ok(v) else v.contiguous()


class _HopperD512KeqvAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, cu_seqlens, scale: float, lpt_cache) -> torch.Tensor:
        b, h, s, d = query.shape
        q3, k3, v3 = _to_tf3(query), _to_tf3(key), _to_tf3(value)
        total, out3 = q3.shape[0], torch.empty((q3.shape[0], h, d), device=query.device, dtype=torch.bfloat16)
        if total == 0:
            ctx.save_for_backward(q3, k3, v3, out3, out3, cu_seqlens)
            ctx.meta = (b, h, key.shape[1], s, scale, lpt_cache, None)
            return out3.view(b, s, h, d)
        ext = _get_wgmma_ext()
        lse = torch.empty((h, total), device=query.device, dtype=torch.float32)
        qd, ql = _cached_lpt_table(cu_seqlens, is_key=False, cache=lpt_cache, total=total, ext=ext)
        ext.fwd_keqv(q3, k3, v3, out3, lse, cu_seqlens, qd, ql, scale)
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(q3, k3, v3, out3, lse, cu_seqlens)
            ctx.meta = (b, h, key.shape[1], s, scale, lpt_cache, ext)
        return out3.view(b, s, h, d)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        q3, k3, v3, out3, lse, cu = ctx.saved_tensors
        b, h, hk, s, scale, lpt_cache, ext = ctx.meta
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        total = q3.shape[0]
        if total == 0:
            return (
                torch.empty((b, h, s, 512), device=q3.device, dtype=q3.dtype) if need_q else None,
                torch.empty((b, hk, s, 128), device=k3.device, dtype=k3.dtype) if need_k else None,
                torch.empty((b, hk, s, 512), device=v3.device, dtype=v3.dtype) if need_v else None,
                None,
                None,
                None,
            )
        do3 = grad_output.reshape(total, h, 512)
        if not _tma_ok(do3):
            do3 = do3.contiguous()
        delta = torch.empty((h, total), device=q3.device, dtype=torch.float32)
        ext.preproc_d(out3, do3, delta)
        gq = gk = gv = None
        need_kv = need_k or need_v
        qd_ql = _cached_lpt_table(cu, is_key=False, cache=lpt_cache, total=total, ext=ext) if need_q else None
        kd_kl = _cached_lpt_table(cu, is_key=True, cache=lpt_cache, total=total, ext=ext) if need_kv else None
        dev = q3.device
        overlap = need_q and need_kv and not torch.cuda.is_current_stream_capturing()
        aux_stream = None
        dq3 = None
        if need_q:
            dq3 = torch.empty((total, h, 512), device=dev, dtype=torch.bfloat16)
            if overlap:
                cur_stream = torch.cuda.current_stream(dev)
                if (aux_stream := _bwd_streams.get(dev.index)) is None:
                    aux_stream = _bwd_streams[dev.index] = torch.cuda.Stream(device=dev)
                aux_stream.wait_stream(cur_stream)
                with torch.cuda.stream(aux_stream):
                    ext.bwd_dq_keqv(q3, k3, v3, do3, dq3, lse, delta, cu, qd_ql[0], qd_ql[1], scale)
                for t in (q3, k3, v3, do3, lse, delta, cu, qd_ql[0], qd_ql[1], dq3):
                    t.record_stream(aux_stream)
            else:
                ext.bwd_dq_keqv(q3, k3, v3, do3, dq3, lse, delta, cu, qd_ql[0], qd_ql[1], scale)
        if need_kv:
            grp = h // hk
            sp = 4 if grp % 4 == 0 else (2 if grp % 2 == 0 else 1)
            bdt = torch.bfloat16 if sp == 1 else torch.float32
            dk_b = torch.empty((sp, total, hk, 128), device=k3.device, dtype=bdt)
            dv_b = torch.empty((sp, total, hk, 512), device=v3.device, dtype=bdt)
            ext.bwd_dkv_keqv(q3, k3, v3, do3, dk_b, dv_b, lse, delta, cu, kd_kl[0], kd_kl[1], sp, scale)
            if sp == 1:
                dk3, dv3 = dk_b[0], dv_b[0]
            else:
                dk3 = torch.empty((total, hk, 128), device=k3.device, dtype=torch.bfloat16)
                dv3 = torch.empty((total, hk, 512), device=v3.device, dtype=torch.bfloat16)
                ext.reduce_splits(dk_b, dv_b, dk3, dv3)
            gk = dk3.view(b, s, hk, 128).transpose(1, 2) if need_k else None
            gv = dv3.view(b, s, hk, 512).transpose(1, 2) if need_v else None
        if overlap:
            cur_stream.wait_stream(aux_stream)
            dq3.record_stream(cur_stream)
        if dq3 is not None:
            gq = dq3.view(b, s, h, 512).transpose(1, 2)
        return gq, gk, gv, None, None, None


def supports_hopper_d512_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *, keqv_perm: bool = False
) -> bool:
    return (
        keqv_perm
        and is_hopper_gpu()
        and env_flag("HALO_GEMMA4_KERNELS", True)
        and not cuda_ext_failed(_D512_EXT_NAME)
        and query.is_cuda
        and query.dtype == key.dtype == value.dtype == torch.bfloat16
        and query.shape[-1] == value.shape[-1] == HOPPER_D512_HEAD_DIM
        and key.shape[-1] == HOPPER_D512_ROT_DIM
        and key.shape[1] == value.shape[1]
        and query.shape[1] % key.shape[1] == 0
        and not torch.are_deterministic_algorithms_enabled()
        and _get_wgmma_ext() is not None
    )


def _cached_tree_lpt_table(tree_mask, *, is_key: bool) -> tuple[torch.Tensor, torch.Tensor]:
    key = ("d512_tree_lpt", is_key)
    if (cached := tree_mask.cache.get(key)) is not None:
        return cached
    tin = tree_mask.host_tin or tree_mask.seg_tin.tolist()
    mid = tree_mask.host_mid or tree_mask.seg_mid.tolist()
    tout = tree_mask.host_tout or tree_mask.seg_tout.tolist()
    depth = tree_mask.host_depth or tree_mask.seg_depth.tolist()
    blocks = sorted(
        (
            (((tout[s] - tin[s]) - off) if is_key else (depth[s] + min(mid[s] - tin[s], off + 64)), s, off)
            for s in range(len(tin))
            for off in range(0, mid[s] - tin[s], 64)
        ),
        key=lambda x: -x[0],
    )
    dev = tree_mask.seg_tin.device
    table = (
        torch.tensor([b[1] for b in blocks], device=dev, dtype=torch.int32),
        torch.tensor([b[2] for b in blocks], device=dev, dtype=torch.int32),
    )
    tree_mask.cache[key] = table
    return table


class _HopperD512TreeKeqvAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, tree_mask, scale: float) -> torch.Tensor:
        b, h, s, d = query.shape
        q3, k3, v3 = _to_tf3(query), _to_tf3(key), _to_tf3(value)
        total, out3 = q3.shape[0], torch.empty((q3.shape[0], h, d), device=query.device, dtype=torch.bfloat16)
        if total == 0:
            ctx.save_for_backward(q3, k3, v3, out3, out3)
            ctx.meta = (b, h, key.shape[1], s, scale, tree_mask, None)
            return out3.view(b, s, h, d)
        ext = _get_wgmma_ext()
        lse = torch.empty((h, total), device=query.device, dtype=torch.float32)
        qd, ql = _cached_tree_lpt_table(tree_mask, is_key=False)
        ext.fwd_keqv_tree(
            q3, k3, v3, out3, lse,
            tree_mask.seg_tin, tree_mask.seg_mid, tree_mask.anc_ofs, tree_mask.anc_seg,
            qd, ql, scale,
        )
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(q3, k3, v3, out3, lse)
            ctx.meta = (b, h, key.shape[1], s, scale, tree_mask, ext)
        return out3.view(b, s, h, d)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        q3, k3, v3, out3, lse = ctx.saved_tensors
        b, h, hk, s, scale, tree_mask, ext = ctx.meta
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        total = q3.shape[0]
        if total == 0:
            return (
                torch.empty((b, h, s, 512), device=q3.device, dtype=q3.dtype) if need_q else None,
                torch.empty((b, hk, s, 128), device=k3.device, dtype=k3.dtype) if need_k else None,
                torch.empty((b, hk, s, 512), device=v3.device, dtype=v3.dtype) if need_v else None,
                None,
                None,
            )
        do3 = grad_output.reshape(total, h, 512)
        if not _tma_ok(do3):
            do3 = do3.contiguous()
        delta = torch.empty((h, total), device=q3.device, dtype=torch.float32)
        ext.preproc_d(out3, do3, delta)
        gq = gk = gv = None
        need_kv = need_k or need_v
        qd_ql = _cached_tree_lpt_table(tree_mask, is_key=False) if need_q else None
        kd_kl = _cached_tree_lpt_table(tree_mask, is_key=True) if need_kv else None
        dev = q3.device
        overlap = need_q and need_kv and not torch.cuda.is_current_stream_capturing()
        aux_stream = None
        dq3 = None
        if need_q:
            dq3 = torch.empty((total, h, 512), device=dev, dtype=torch.bfloat16)
            if overlap:
                cur_stream = torch.cuda.current_stream(dev)
                if (aux_stream := _bwd_streams.get(dev.index)) is None:
                    aux_stream = _bwd_streams[dev.index] = torch.cuda.Stream(device=dev)
                aux_stream.wait_stream(cur_stream)
                with torch.cuda.stream(aux_stream):
                    ext.bwd_dq_keqv_tree(
                        q3, k3, v3, do3, dq3, lse, delta,
                        tree_mask.seg_tin, tree_mask.seg_mid, tree_mask.anc_ofs, tree_mask.anc_seg,
                        qd_ql[0], qd_ql[1], scale,
                    )
                for t in (
                    q3, k3, v3, do3, lse, delta,
                    tree_mask.seg_tin, tree_mask.seg_mid, tree_mask.anc_ofs, tree_mask.anc_seg,
                    qd_ql[0], qd_ql[1], dq3,
                ):
                    t.record_stream(aux_stream)
            else:
                ext.bwd_dq_keqv_tree(
                    q3, k3, v3, do3, dq3, lse, delta,
                    tree_mask.seg_tin, tree_mask.seg_mid, tree_mask.anc_ofs, tree_mask.anc_seg,
                    qd_ql[0], qd_ql[1], scale,
                )
        if need_kv:
            grp = h // hk
            sp = 4 if grp % 4 == 0 else (2 if grp % 2 == 0 else 1)
            bdt = torch.bfloat16 if sp == 1 else torch.float32
            dk_b = torch.empty((sp, total, hk, 128), device=k3.device, dtype=bdt)
            dv_b = torch.empty((sp, total, hk, 512), device=v3.device, dtype=bdt)
            ext.bwd_dkv_keqv_tree(
                q3, k3, v3, do3, dk_b, dv_b, lse, delta,
                tree_mask.seg_tin, tree_mask.seg_mid, tree_mask.seg_tout,
                kd_kl[0], kd_kl[1], sp, scale,
            )
            if sp == 1:
                dk3, dv3 = dk_b[0], dv_b[0]
            else:
                dk3 = torch.empty((total, hk, 128), device=k3.device, dtype=torch.bfloat16)
                dv3 = torch.empty((total, hk, 512), device=v3.device, dtype=torch.bfloat16)
                ext.reduce_splits(dk_b, dv_b, dk3, dv3)
            gk = dk3.view(b, s, hk, 128).transpose(1, 2) if need_k else None
            gv = dv3.view(b, s, hk, 512).transpose(1, 2) if need_v else None
        if overlap:
            cur_stream.wait_stream(aux_stream)
            dq3.record_stream(cur_stream)
        if dq3 is not None:
            gq = dq3.view(b, s, h, 512).transpose(1, 2)
        return gq, gk, gv, None, None


class _FusedTreeKVGather(torch.autograd.Function):
    """Fused vectorized BF16 KV gather forward with zero-atomic FP32 CSR reverse-reduce backward."""

    @staticmethod
    def forward(ctx, k3: torch.Tensor, v3: torch.Tensor, k_idx_i32: torch.Tensor, rev_ofs: torch.Tensor, rev_idx: torch.Tensor):
        m = k_idx_i32.shape[0]
        ko = torch.empty((m, k3.shape[1], k3.shape[2]), device=k3.device, dtype=k3.dtype)
        vo = torch.empty_like(ko)
        ext = _get_wgmma_ext()
        ext.kv_gather_csr(k3.contiguous(), v3.contiguous(), ko, vo, k_idx_i32)
        ctx.save_for_backward(rev_ofs, rev_idx)
        ctx.src_shape = k3.shape
        ctx.ext = ext
        return ko, vo

    @staticmethod
    def backward(ctx, grad_k: torch.Tensor, grad_v: torch.Tensor):
        rev_ofs, rev_idx = ctx.saved_tensors
        dk = torch.empty(ctx.src_shape, device=grad_k.device, dtype=grad_k.dtype)
        dv = torch.empty(ctx.src_shape, device=grad_v.device, dtype=grad_v.dtype)
        ctx.ext.kv_reduce_csr(grad_k.contiguous(), grad_v.contiguous(), dk, dv, rev_ofs, rev_idx)
        return dk, dv, None, None, None


def supports_fused_tree_kv_gather(k3: torch.Tensor, v3: torch.Tensor) -> bool:
    return (
        is_hopper_gpu()
        and env_flag("HALO_GEMMA4_KERNELS", True)
        and not cuda_ext_failed(_D512_EXT_NAME)
        and k3.is_cuda
        and k3.dtype == v3.dtype == torch.bfloat16
        and k3.shape == v3.shape
        and (k3.shape[1] * k3.shape[2]) % 8 == 0
        and _get_wgmma_ext() is not None
    )


def fused_tree_kv_gather(
    k3: torch.Tensor, v3: torch.Tensor, k_idx_i32: torch.Tensor, rev_ofs: torch.Tensor, rev_idx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return _FusedTreeKVGather.apply(k3, v3, k_idx_i32, rev_ofs, rev_idx)


def hopper_d512_tree_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    tree_mask,
    scaling: float,
) -> torch.Tensor:
    with torch.autocast(query.device.type, enabled=False):
        return _HopperD512TreeKeqvAttention.apply(query, key, value, tree_mask, float(scaling))


def hopper_d512_varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scaling: float,
    *,
    lpt_cache=None,
    keqv_perm: bool = True,
) -> torch.Tensor:
    with torch.autocast(query.device.type, enabled=False):
        return _HopperD512KeqvAttention.apply(query, key, value, cu_seqlens, float(scaling), lpt_cache)


def warm_hopper_d512_attention(
    heads: int, kv_heads: int, *, scaling: float, device: torch.device, keqv_perm: bool = True
) -> None:
    if not keqv_perm or _get_wgmma_ext() is None:
        return
    cu = torch.tensor([0, 128, 193], device=device, dtype=torch.int32)
    q = torch.zeros((1, heads, 193, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.zeros((1, kv_heads, 193, 128), device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.zeros((1, kv_heads, 193, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
    hopper_d512_varlen_causal_attention(q, k, v, cu, scaling).sum().backward()
