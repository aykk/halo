"""Hopper SM90a 1-launch Warp-Specialized TMA+WGMMA Fused `lm_head` + Sampling Phase 1 (`p9lm_head`).

For Gemma 4 26B-A4B TP=2 (`[M, 2816] @ [131072, 2816]^T`, 1 <= M <= 128):
- Primary SM90a CUDA path (`_p9lm_ws_fused_tma_kernel`, 8-WG = 1024t, 0 spills, 1 launch, chunk=1024)
  with optional TMA S2G `out_logits` store (`write_logits=False` skips it) and cooperative atomic-tail reduce.
- Fallback delegates `lm_head` GEMM to `p9g_hopper.run` + `p9v_tp_fused.run_tp_phase1`.
"""

from __future__ import annotations

import p9g_hopper
import p9v_tp_fused
import torch
from _common import (
    CUDA_SM90_HDR,
    INTERPRETED,
    can_use_tma_2d,
    is_sm90_plus,
    load_sm90_cuda_ext,
    tma_2d_aligned,
)

_DUMMY_OUT: dict[int, torch.Tensor] = {}

_P9LM_WS_CUDA_SRC = r"""
static constexpr float LN2_F = 0.6931471805599453f, INV_30_F = 1.0f / 30.0f;

__device__ __forceinline__ uint64_t desc128(const void* p) {
    return (uint64_t)((smem_u32(p) >> 4) & 0x3FFF) | ((uint64_t)8 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N)); }
template <int N> __device__ __forceinline__ void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N)); }
__device__ __forceinline__ uint64_t make_evict_last_policy() { uint64_t p; asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* tmap, int c0, int c1, uint64_t* mb) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(smem_u32(dst)), "l"(tmap), "r"(c0), "r"(c1), "r"(smem_u32(mb)) : "memory");
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* tmap, int c0, int c1, const void* src) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                 :: "l"(tmap), "r"(c0), "r"(c1), "r"(smem_u32(src)) : "memory");
}
__device__ __forceinline__ void tma_store_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void tma_store_wait_read() { asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ float ptx_tanh(float x)   { float r; asm("tanh.approx.f32 %0, %1;"    : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ int32_t ld_cg_i32(const int32_t* p) { int32_t v; asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }

#define _W8  "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
#define _W16 _W8, "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
#define _W32 _W16,"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]), \
                  "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
template <int MP> __device__ __forceinline__ void wgmma_ss_64xMP(float* d, uint64_t a, uint64_t b) {
    if constexpr (MP == 16)      asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;\n" : _W8 : "l"(a), "l"(b));
    else if constexpr (MP == 32) asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n" : _W16 : "l"(a), "l"(b));
    else                         asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n" : _W32 : "l"(a), "l"(b));
}

__device__ __forceinline__ uint32_t m3_rotl32(uint32_t v, int s) { return (v << s) | (v >> (32 - s)); }
__device__ __forceinline__ uint32_t m3_mix(uint32_t h, uint32_t k) {
    k = m3_rotl32(k * 0xCC9E2D51u, 15) * 0x1B873593u;
    return m3_rotl32(h ^ k, 13) * 5u + 0xE6546B64u;
}
__device__ __forceinline__ uint32_t m3_fmix32(uint32_t h) {
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu; h = (h ^ (h >> 13)) * 0xC2B2AE35u; return h ^ (h >> 16);
}
__device__ __forceinline__ uint32_t m3_prefix(int64_t seed, int64_t pos) {
    uint32_t h = m3_mix(0u, static_cast<uint32_t>(seed & 0xFFFFFFFFLL));
    h = m3_mix(h, static_cast<uint32_t>((static_cast<uint64_t>(seed) >> 32) & 0xFFFFFFFFULL));
    return m3_mix(h, static_cast<uint32_t>(pos & 0xFFFFFFFFLL));
}
__device__ __forceinline__ float gumbel_fast(uint32_t hp, int32_t key) {
    uint32_t r32 = m3_fmix32(m3_mix(hp, static_cast<uint32_t>(key)) ^ 16u);
    int32_t hi16 = static_cast<int32_t>(r32 >> 16), lo16 = static_cast<int32_t>(r32 & 0xFFFFu);
    float u = fmaf((float)hi16, 1.52587890625e-05f, ((float)lo16 + 0.5f) * 2.3283064365386963e-10f);
    float p = fmaf(u, 1.f/8.f, 1.f/7.f); p = fmaf(u, p, 1.f/6.f); p = fmaf(u, p, 1.f/5.f);
    p = fmaf(u, p, 1.f/4.f); p = fmaf(u, p, 1.f/3.f); p = fmaf(u, p, 1.f/2.f); p = fmaf(u, p, 1.f);
    float lp_hi = fast_log2f(fmaxf(1.f - u, 5.960464477539063e-08f)) * LN2_F;
    float lp = (u < 0.25f) ? (-u * p) : lp_hi;
    return -fast_log2f(-lp) * LN2_F;
}
template <bool HAS_FORCED>
__device__ __forceinline__ float proc_bf16_fast(__nv_bfloat16 raw, int32_t g_off, int32_t forced_id, float temp, bool scale_t, float soft_cap) {
    float x = __bfloat162float(raw);
    if (soft_cap > 0.0f) {
        float y = __bfloat162float(__float2bfloat16_rn((soft_cap == 30.0f) ? (x * INV_30_F) : __fdividef(x, soft_cap)));
        x = __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(ptx_tanh(y))) * soft_cap));
    }
    if constexpr (HAS_FORCED) { if (g_off == forced_id) x = 1.0e9f; }
    return scale_t ? __fdividef(x, temp) : x;
}

template <int MP, int STAGES, bool WRITE_LOGITS, bool HAS_FORCED>
__global__ void __launch_bounds__(1024, 1)
_p9lm_ws_fused_tma_kernel(
    const __grid_constant__ CUtensorMap w_tmap,
    const __grid_constant__ CUtensorMap x_tmap,
    const __grid_constant__ CUtensorMap out_tmap,
    const void* __restrict__ map_ptr, const void* __restrict__ temp_ptr,
    const void* __restrict__ seed_ptr, const void* __restrict__ pos_ptr, const void* __restrict__ forced_ptr,
    float* __restrict__ partials_f32, int32_t* __restrict__ partials_i32,
    float* __restrict__ summary_local, int32_t* __restrict__ done_cnt, float* __restrict__ rank_f32,
    int M, int K, int valid_vocab, int vocab_start, int pad_m, float soft_cap, uint32_t dtype_flags
) {
    constexpr int TILES_PER_CTA = 8, MMA_WGS = (MP == 128) ? 2 : 1, MMA_N = (MP == 128) ? 64 : MP;
    constexpr int EP_WGS = 7 - MMA_WGS, EP_THREADS = EP_WGS * 128, EP_WARPS = EP_WGS * 4, RED_WARPS = 28, J = MMA_N / 8;
    constexpr int W_ELEMS = 128 * 64, X_ELEMS = MP * 64, ST_ELEMS = W_ELEMS + X_ELEMS, TX_BYTES = ST_ELEMS * 2, EP_ELEMS = MP * 128;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    auto* s_ring = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    auto* s_ep   = s_ring + STAGES * ST_ELEMS;
    __shared__ __align__(8) uint64_t mb_k_full[STAGES], mb_k_empty[STAGES], mb_ep_full[2], mb_ep_empty[2];
    __shared__ uint32_t s_hp[MP];
    __shared__ float s_temp[MP], s_max[MP], s_sum[MP], s_best_sc[MP], s_best_held[MP];
    __shared__ int32_t s_forced[MP], s_best_loc[MP];
    __shared__ int s_is_last;

    const int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;
    const int chunk = blockIdx.x, chunks = gridDim.x, chunk_base = chunk * 1024, num_k = K >> 6;
    const int m_tile = blockIdx.y, row_base = m_tile * MP;
    const int m_loc = (M - row_base < MP) ? (M - row_base) : MP;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) { mb_init(&mb_k_full[s], 1); mb_init(&mb_k_empty[s], 4 * MMA_WGS); }
        mb_init(&mb_ep_full[0], 4 * MMA_WGS); mb_init(&mb_ep_empty[0], 1);
        mb_init(&mb_ep_full[1], 4 * MMA_WGS); mb_init(&mb_ep_empty[1], 1);
        fence_proxy_async();
    }
    if (tid < m_loc) {
        auto ld_i64 = [&](const void* p, int idx, uint32_t bit) -> int64_t {
            return (dtype_flags & bit) ? reinterpret_cast<const int64_t*>(p)[idx] : (int64_t)reinterpret_cast<const int32_t*>(p)[idx];
        };
        int g_row = row_base + tid;
        int64_t req = ld_i64(map_ptr, g_row, 1u), pv = ld_i64(pos_ptr, g_row, 2u), sv = ld_i64(seed_ptr, (int)req, 4u);
        uint32_t tk = (dtype_flags >> 4) & 3u;
        s_hp[tid] = m3_prefix(sv, pv);
        s_temp[tid] = (tk == 0u) ? reinterpret_cast<const float*>(temp_ptr)[req]
                    : (tk == 1u) ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(temp_ptr)[req])
                    : __half2float(reinterpret_cast<const __half*>(temp_ptr)[req]);
        int32_t fv = -1;
        if constexpr (HAS_FORCED) { fv = static_cast<int32_t>(ld_i64(forced_ptr, g_row, 8u)); }
        s_forced[tid] = fv;
        s_max[tid] = -INFINITY; s_sum[tid] = 0.0f;
        s_best_sc[tid] = -INFINITY; s_best_held[tid] = -INFINITY; s_best_loc[tid] = 0x7FFFFFFF;
    }
    __syncthreads();

    if (wg == 0) {
        if constexpr (MP == 64 || MP == 128) reg_dec<32>();
        if (lt == 0) {
            uint64_t h_x = make_evict_last_policy();
            int gstep = 0;
            for (int t = 0; t < TILES_PER_CTA; ++t) {
                int r0 = chunk_base + t * 128; if (r0 >= valid_vocab) break;
                for (int ks = 0; ks < num_k; ++ks) {
                    int s = gstep % STAGES, ph = (gstep / STAGES) & 1;
                    if (gstep >= STAGES) mb_wait(&mb_k_empty[s], ph ^ 1);
                    __nv_bfloat16* sW = s_ring + s * ST_ELEMS;
                    mb_expect_tx(&mb_k_full[s], TX_BYTES);
                    tma_load_2d(sW, &w_tmap, ks << 6, r0, &mb_k_full[s]);
                    tma_load_2d_hint(sW + W_ELEMS, &x_tmap, ks << 6, row_base, &mb_k_full[s], h_x);
                    if constexpr (MP == 128)
                        tma_load_2d_hint(sW + W_ELEMS + 4096, &x_tmap, ks << 6, row_base + 64, &mb_k_full[s], h_x);
                    ++gstep;
                }
            }
        }
    } else if (wg <= MMA_WGS) {
        if constexpr (MP == 64 || MP == 128) reg_inc<96>();
        const int mwg = wg - 1, my_m_off = mwg * 64;
        const int my_m_loc = (m_loc > my_m_off) ? ((m_loc - my_m_off < MMA_N) ? (m_loc - my_m_off) : MMA_N) : 0;
        const int w_in_wg = lt >> 5, lane = lt & 31, nr0 = w_in_wg * 16 + (lane >> 2), nr1 = nr0 + 8;
        int gstep = 0;
        for (int t = 0; t < TILES_PER_CTA; ++t) {
            int r0 = chunk_base + t * 128; if (r0 >= valid_vocab) break;
            float acc0[4 * J], acc1[4 * J];
            #pragma unroll
            for (int i = 0; i < 4 * J; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
            int prev_s = 0;
            for (int ks = 0; ks < num_k; ++ks) {
                int s = gstep % STAGES, ph = (gstep / STAGES) & 1;
                mb_wait(&mb_k_full[s], ph);
                const __nv_bfloat16* sW0 = s_ring + s * ST_ELEMS;
                uint64_t dA0 = desc128(sW0), dA1 = desc128(sW0 + 4096), dB = desc128(sW0 + W_ELEMS + mwg * 4096);
                wg_fence();
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    wgmma_ss_64xMP<MMA_N>(acc0, dA0 + 2 * k, dB + 2 * k);
                    wgmma_ss_64xMP<MMA_N>(acc1, dA1 + 2 * k, dB + 2 * k);
                }
                wg_commit();
                if (ks > 0) { wg_wait<1>(); if (lane == 0) mb_arrive(&mb_k_empty[prev_s]); }
                prev_s = s; ++gstep;
            }
            wg_wait<0>();
            if (lane == 0) mb_arrive(&mb_k_empty[prev_s]);
            int eslot = t & 1, eph = (t >> 1) & 1;
            if (t >= 2) mb_wait(&mb_ep_empty[eslot], eph ^ 1);
            __nv_bfloat16* ep = s_ep + eslot * EP_ELEMS + my_m_off * 128;
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                int m0 = j * 8 + (lane & 3) * 2, m1 = m0 + 1;
                if (m0 < my_m_loc) {
                    ep[m0 * 128 + nr0] = __float2bfloat16_rn(acc0[4*j+0]); ep[m0 * 128 + nr1] = __float2bfloat16_rn(acc0[4*j+2]);
                    ep[m0 * 128 + nr0 + 64] = __float2bfloat16_rn(acc1[4*j+0]); ep[m0 * 128 + nr1 + 64] = __float2bfloat16_rn(acc1[4*j+2]);
                }
                if (m1 < my_m_loc) {
                    ep[m1 * 128 + nr0] = __float2bfloat16_rn(acc0[4*j+1]); ep[m1 * 128 + nr1] = __float2bfloat16_rn(acc0[4*j+3]);
                    ep[m1 * 128 + nr0 + 64] = __float2bfloat16_rn(acc1[4*j+1]); ep[m1 * 128 + nr1 + 64] = __float2bfloat16_rn(acc1[4*j+3]);
                }
            }
            if constexpr (WRITE_LOGITS) fence_proxy_async();
            __syncwarp();
            if (lane == 0) mb_arrive(&mb_ep_full[eslot]);
        }
    } else {
        if constexpr (MP == 128) reg_dec<56>();
        const int etid = tid - (1 + MMA_WGS) * 128, ewarp = etid >> 5, lane = etid & 31;
        for (int t = 0; t < TILES_PER_CTA; ++t) {
            int r0 = chunk_base + t * 128; if (r0 >= valid_vocab) break;
            int eslot = t & 1, eph = (t >> 1) & 1;
            mb_wait(&mb_ep_full[eslot], eph);
            const __nv_bfloat16* ep = s_ep + eslot * EP_ELEMS;
            if constexpr (WRITE_LOGITS) {
                if (etid == 0) {
                    tma_store_2d(&out_tmap, r0, row_base, ep);
                    if constexpr (MP == 128) {
                        if (m_loc > 64) tma_store_2d(&out_tmap, r0, row_base + 64, ep + 64 * 128);
                    }
                    tma_store_commit();
                }
            }
            const bool full_tile = (r0 + 128 <= valid_vocab);
            for (int row = ewarp; row < m_loc; row += EP_WARPS) {
                int c0 = lane * 4;
                uint2 v4 = *reinterpret_cast<const uint2*>(ep + row * 128 + c0);
                const auto* vp = reinterpret_cast<const __nv_bfloat16*>(&v4);
                const float temp = s_temp[row];
                const bool scale_t = (temp != 0.0f) && (temp != 1.0f), do_noise = (temp != 0.0f);
                const uint32_t hp = s_hp[row];
                const int32_t fid = HAS_FORCED ? s_forced[row] : -1;
                float xv[4], gv[4];
                if (full_tile) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) xv[q] = proc_bf16_fast<HAS_FORCED>(vp[q], vocab_start + r0 + c0 + q, fid, temp, scale_t, soft_cap);
                    if (do_noise) {
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) gv[q] = gumbel_fast(hp, vocab_start + r0 + c0 + q);
                    } else {
                        gv[0] = gv[1] = gv[2] = gv[3] = 0.0f;
                    }
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        int loc = r0 + c0 + q; int32_t g = vocab_start + loc;
                        xv[q] = (loc < valid_vocab) ? proc_bf16_fast<HAS_FORCED>(vp[q], g, fid, temp, scale_t, soft_cap) : -INFINITY;
                        gv[q] = (do_noise && loc < valid_vocab) ? gumbel_fast(hp, g) : 0.0f;
                    }
                }
                float tmax = fmaxf(fmaxf(xv[0], xv[1]), fmaxf(xv[2], xv[3]));
                float l_bsc = -INFINITY, l_bx = -INFINITY; int32_t l_bloc = 0x7FFFFFFF;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int loc = r0 + c0 + q;
                    if (full_tile || loc < valid_vocab) { float sc = xv[q] + gv[q]; if (sc > l_bsc) { l_bsc = sc; l_bloc = loc; l_bx = xv[q]; } }
                }
                float wbsc = l_bsc;
                #pragma unroll
                for (int mask = 16; mask >= 1; mask >>= 1) {
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, mask));
                    wbsc = fmaxf(wbsc, __shfl_xor_sync(0xffffffffu, wbsc, mask));
                }
                int win_lane = __ffs(__ballot_sync(0xffffffffu, l_bsc == wbsc && l_bloc < 0x7FFFFFFF)) - 1;
                int32_t wbloc = (win_lane >= 0) ? __shfl_sync(0xffffffffu, l_bloc, win_lane) : 0x7FFFFFFF;
                float wbheld  = (win_lane >= 0) ? __shfl_sync(0xffffffffu, l_bx,   win_lane) : -INFINITY;
                float tsum = 0.0f;
                if (tmax > -INFINITY) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) if (xv[q] > -INFINITY) tsum += fast_exp2f((xv[q] - tmax) * LOG2E_F);
                    #pragma unroll
                    for (int mask = 16; mask >= 1; mask >>= 1) tsum += __shfl_xor_sync(0xffffffffu, tsum, mask);
                }
                if (lane == 0 && tmax > -INFINITY) {
                    float om = s_max[row], os = s_sum[row], nm = fmaxf(om, tmax);
                    s_sum[row] = (om > -INFINITY ? os * fast_exp2f((om - nm) * LOG2E_F) : 0.0f) + tsum * fast_exp2f((tmax - nm) * LOG2E_F);
                    s_max[row] = nm;
                    if (wbsc > s_best_sc[row] || (wbsc == s_best_sc[row] && wbloc < s_best_loc[row])) {
                        s_best_sc[row] = wbsc; s_best_loc[row] = wbloc; s_best_held[row] = wbheld;
                    }
                }
            }
            bar_sync<2, EP_THREADS>();
            if (etid == 0) { if constexpr (WRITE_LOGITS) tma_store_wait_read<0>(); mb_arrive(&mb_ep_empty[eslot]); }
        }
        const int plane = M * chunks;
        if (etid < m_loc) {
            int slot = (row_base + etid) * chunks + chunk;
            partials_f32[slot] = s_max[etid]; partials_f32[plane + slot] = s_sum[etid];
            partials_f32[2 * plane + slot] = s_best_sc[etid]; partials_f32[3 * plane + slot] = s_best_held[etid];
            partials_i32[slot] = (s_best_loc[etid] < valid_vocab) ? (vocab_start + s_best_loc[etid]) : (vocab_start + 0x7FFFFFFF);
        }
        if (chunk == 0 && m_tile == 0 && etid < pad_m) rank_f32[etid] = 0.0f;
    }

    __threadfence(); __syncthreads();
    if (tid == 0) s_is_last = (atomicAdd(&done_cnt[m_tile], 1) + 1 == chunks);
    __syncthreads();
    if (!s_is_last || wg == 0) return;
    if (tid == 128) done_cnt[m_tile] = 0;

    const int gwarp = (tid - 128) >> 5, lane = tid & 31, plane = M * chunks;
    for (int r = gwarp; r < m_loc; r += RED_WARPS) {
        int row = row_base + r;
        int first = row * chunks; float rmax = -INFINITY, rsum = 0.0f, rbest = -INFINITY; int32_t best_c = 0x7FFFFFFF;
        for (int c0 = 0; c0 < chunks; c0 += 32) {
            int c = c0 + lane;
            float cm = (c < chunks) ? ld_cg_f32(&partials_f32[first + c]) : -INFINITY;
            float cs = (c < chunks) ? ld_cg_f32(&partials_f32[plane + first + c]) : 0.0f;
            float cb = (c < chunks) ? ld_cg_f32(&partials_f32[2 * plane + first + c]) : -INFINITY;
            float wmax = cm;
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, mask));
            float nmax = fmaxf(rmax, wmax);
            float res = (rmax > -INFINITY) ? (rsum * fast_exp2f((rmax - nmax) * LOG2E_F)) : 0.0f;
            float part = (cm > -INFINITY) ? (cs * fast_exp2f((cm - nmax) * LOG2E_F)) : 0.0f;
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) part += __shfl_xor_sync(0xffffffffu, part, mask);
            rsum = res + part; rmax = nmax;
            float wcb = cb;
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) wcb = fmaxf(wcb, __shfl_xor_sync(0xffffffffu, wcb, mask));
            if (wcb > -INFINITY) {
                int32_t wc = c0 + __ffs(__ballot_sync(0xffffffffu, cb == wcb && c < chunks)) - 1;
                if (wcb > rbest || (wcb == rbest && wc < best_c)) { rbest = wcb; best_c = wc; }
            }
        }
        if (lane == 0) {
            float* sb = summary_local + row * 8;
            sb[0] = rmax; sb[1] = rsum; sb[2] = rbest;
            sb[3] = static_cast<float>((best_c < chunks) ? ld_cg_i32(&partials_i32[first + best_c]) : 0);
            sb[4] = (best_c < chunks) ? ld_cg_f32(&partials_f32[3 * plane + first + best_c]) : -INFINITY;
            sb[5] = sb[6] = sb[7] = 0.0f;
        }
    }
}

template <int MP, int STAGES, bool WL, bool HF>
void run_p9lm_ws_impl(
    const torch::Tensor& X, const torch::Tensor& W, const torch::Tensor& out,
    const torch::Tensor& map_t, const torch::Tensor& temp, const torch::Tensor& seed,
    const torch::Tensor& pos, const torch::Tensor& forced,
    torch::Tensor& pf32, torch::Tensor& pi32, torch::Tensor& sum_loc,
    torch::Tensor& dc, torch::Tensor& rf32, int vv, int vstart, int pad_m, float sc
) {
    int M = X.size(0), N = W.size(0), K = X.size(1), chunks = (vv + 1023) / 1024;
    constexpr uint32_t BOX_M = (MP == 128) ? 64 : MP;
    const CUtensorMap& wm = get_cached_tmap_2d(W.data_ptr(), N, K, (uint64_t)W.stride(0) * 2, 128, 64, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, 0);
    const CUtensorMap& xm = get_cached_tmap_2d(X.data_ptr(), M, K, (uint64_t)X.stride(0) * 2, BOX_M, 64, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, 2);
    CUtensorMap om{};
    if constexpr (WL)
        om = get_cached_tmap_2d(out.data_ptr(), M, N, (uint64_t)out.stride(0) * 2, BOX_M, 128, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, 1);
    auto int_flag = [](const torch::Tensor& t, uint32_t bit) -> uint32_t {
        if (t.scalar_type() == torch::kInt64) return bit;
        TORCH_CHECK(t.scalar_type() == torch::kInt32, "expected int32/int64, got ", t.scalar_type());
        return 0u;
    };
    uint32_t fl = int_flag(map_t, 1u) | int_flag(pos, 2u) | int_flag(seed, 4u) | int_flag(forced, 8u);
    if (temp.scalar_type() == torch::kBFloat16) fl |= (1u << 4);
    else if (temp.scalar_type() == torch::kFloat16) fl |= (2u << 4);
    else TORCH_CHECK(temp.scalar_type() == torch::kFloat32, "unsupported temp dtype: ", temp.scalar_type());
    constexpr size_t smem = (size_t)(STAGES * (128 * 64 + MP * 64) + 2 * MP * 128) * 2;
    int m_tiles = (M + MP - 1) / MP;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    _p9lm_ws_fused_tma_kernel<MP, STAGES, WL, HF><<<dim3(chunks, m_tiles), 1024, smem, stream>>>(
        wm, xm, om, map_t.data_ptr(), temp.data_ptr(), seed.data_ptr(), pos.data_ptr(), forced.data_ptr(),
        pf32.data_ptr<float>(), pi32.data_ptr<int32_t>(), sum_loc.data_ptr<float>(), dc.data_ptr<int32_t>(), rf32.data_ptr<float>(),
        M, K, vv, vstart, pad_m, sc, fl
    );
}

void launch_p9lm_ws(
    torch::Tensor X, torch::Tensor W, torch::Tensor out, torch::Tensor map_t, torch::Tensor temp,
    torch::Tensor seed, torch::Tensor pos, torch::Tensor forced, torch::Tensor pf32, torch::Tensor pi32,
    torch::Tensor sum_loc, torch::Tensor dc, torch::Tensor rf32, int vv, int vstart, int pad_m, float sc, bool wl, bool hf
) {
    int M = X.size(0);
    #define DISP(MP_, ST_) \
        if (wl) (hf ? run_p9lm_ws_impl<MP_, ST_, true,  true> : run_p9lm_ws_impl<MP_, ST_, true,  false>)(X,W,out,map_t,temp,seed,pos,forced,pf32,pi32,sum_loc,dc,rf32,vv,vstart,pad_m,sc); \
        else    (hf ? run_p9lm_ws_impl<MP_, ST_, false, true> : run_p9lm_ws_impl<MP_, ST_, false, false>)(X,W,out,map_t,temp,seed,pos,forced,pf32,pi32,sum_loc,dc,rf32,vv,vstart,pad_m,sc);
    if (M <= 16)      { DISP(16, 8); }
    else if (M <= 32) { DISP(32, 8); }
    else if (M <= 64) { DISP(64, 7); }
    else              { DISP(128, 4); }
    #undef DISP
}

void warmup_smem() {
    auto sm = [](int mp, int st) -> size_t { return (size_t)(st * (128 * 64 + mp * 64) + 2 * mp * 128) * 2; };
    #define REG(MP_, ST_) \
        set_max_smem(_p9lm_ws_fused_tma_kernel<MP_, ST_, true,  false>, sm(MP_, ST_)); \
        set_max_smem(_p9lm_ws_fused_tma_kernel<MP_, ST_, true,  true>,  sm(MP_, ST_)); \
        set_max_smem(_p9lm_ws_fused_tma_kernel<MP_, ST_, false, false>, sm(MP_, ST_)); \
        set_max_smem(_p9lm_ws_fused_tma_kernel<MP_, ST_, false, true>,  sm(MP_, ST_));
    REG(16, 8); REG(32, 8); REG(64, 7); REG(128, 4);
    #undef REG
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_p9lm_ws", &launch_p9lm_ws);
    m.def("warmup_smem", &warmup_smem);
}
"""


def get_cuda_ext(*, allow_compile: bool = True):
    return load_sm90_cuda_ext(
        "halo_p9lm_v11_ext", CUDA_SM90_HDR + _P9LM_WS_CUDA_SRC,
        disable_env="HALO_P9LM_DISABLE_CUDA_EXT", build_dir_env="HALO_P9LM_CUDA_BUILD_DIR",
        default_build_dir="/tmp/halo_p9lm_v11_ext",
        extra_cuda_cflags=("-O3", "--use_fast_math"), allow_compile=allow_compile,
    )  # fmt: skip


def warmup_cuda_ext() -> bool:
    return get_cuda_ext(allow_compile=True) is not None


def _get_dummy_out(device: torch.device) -> torch.Tensor:
    idx = device.index or 0
    if (buf := _DUMMY_OUT.get(idx)) is None:
        buf = _DUMMY_OUT[idx] = torch.empty((1, 8), dtype=torch.bfloat16, device=device)
    return buf


can_use_p9lm = can_use_tma_2d


def can_use_p9lm_ws(
    x: torch.Tensor, w: torch.Tensor, valid_vocab: int, chunk: int, ws: p9v_tp_fused.TPWorkspace,
    *, out: torch.Tensor | None = None, write_logits: bool = True,
) -> bool:  # fmt: skip
    ok = (
        not INTERPRETED.value and is_sm90_plus(x.device.index or 0) and tma_2d_aligned(x, 64) and tma_2d_aligned(w, 64)
        and x.shape[1] == w.shape[1] and 1 <= x.shape[0] <= 128 and 1 <= valid_vocab <= w.shape[0]
        and w.shape[0] % 8 == 0 and chunk == 1024 and (valid_vocab + 1023) // 1024 <= ws.max_chunks
    )  # fmt: skip
    if not ok or not write_logits or out is None:
        return ok
    return tma_2d_aligned(out) and out.shape[0] >= x.shape[0] and out.shape[1] >= w.shape[0]


def run_lm_head(x: torch.Tensor, w: torch.Tensor, *, out: torch.Tensor | None = None, **_unused) -> torch.Tensor:
    if x.shape[0] > 64:
        if out is not None:
            return torch.matmul(x, w.T, out=out)
        return torch.nn.functional.linear(x, w)
    return p9g_hopper.run({"x": x, "w": w}, out=out)


def run_lm_head_and_tp_phase1(
    x: torch.Tensor, w: torch.Tensor, idx_mapping: torch.Tensor, temperature: torch.Tensor,
    seed: torch.Tensor, pos: torch.Tensor, ws: p9v_tp_fused.TPWorkspace, *,
    out: torch.Tensor | None = None, vocab_start: int = 0, valid_vocab: int | None = None,
    forced_ids: torch.Tensor | None = None, soft_cap: float = 30.0, use_ptx_tanh: bool = True,
    chunk: int = 2048, warps: int = 4, pre_gumbel: bool = True, write_logits: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor, tuple]:  # fmt: skip
    """Run 1-launch SM90a warp-specialized fused lm_head + Phase 1 (or Triton fallback)."""
    del pre_gumbel
    if x.stride(1) != 1:
        x = x.contiguous()
    rows, v_valid = x.shape[0], w.shape[0] if valid_vocab is None else valid_vocab
    lay = p9v_tp_fused.get_tp_layout(rows, v_valid, chunk)

    if (
        use_ptx_tanh and can_use_p9lm_ws(x, w, v_valid, chunk, ws, out=out, write_logits=write_logits)
        and (ext := get_cuda_ext(allow_compile=True)) is not None
    ):  # fmt: skip
        local_logits = (torch.empty((rows, w.shape[0]), dtype=torch.bfloat16, device=x.device) if out is None else out) if write_logits else None  # fmt: skip
        out_arg = local_logits if write_logits else _get_dummy_out(x.device)
        idx_c, temp_c, seed_c, pos_c, f_c = (
            t if t.stride(0) == 1 else t.contiguous()
            for t in (idx_mapping, temperature, seed, pos, forced_ids if forced_ids is not None else ws.dummy_forced)
        )
        ext.launch_p9lm_ws(
            x, w, out_arg, idx_c, temp_c, seed_c, pos_c, f_c,
            ws.partials_f32, ws.partials_i32, ws.summary_local, ws.done_counter, ws.rank_f32,
            int(v_valid), int(vocab_start), int(lay[4]), float(soft_cap), bool(write_logits), forced_ids is not None,
        )  # fmt: skip
        return local_logits, ws.summary_local[:rows], lay

    local_logits = run_lm_head(x, w, out=out, evict_last_out=True, pdl_early=False)
    summary, lay = p9v_tp_fused.run_tp_phase1(
        local_logits, idx_mapping, temperature, seed, pos, ws, vocab_start=vocab_start, valid_vocab=v_valid,
        forced_ids=forced_ids, soft_cap=soft_cap, use_ptx_tanh=use_ptx_tanh, chunk=chunk, warps=warps,
    )  # fmt: skip
    return local_logits, summary, lay
