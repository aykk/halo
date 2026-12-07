"""moe_decode on plain fp32 fma, no tensor cores, with a 16-token loop for crowded experts: three launches.

the same kernels as s7_fma_gemv (gate/up gemv, down gemv, slot sum; see its notes), with one more copy of the loop. in
s7_fma_gemv an expert with more than 8 routes repeats the 8-token loop per group of 8 and so reads its weights again
(at m = 64 about one hit expert in seven holds 9 to 28 routes). here routes 9 to 16 run in one pass of a 16-token loop:
its weight and activation tiles are [*, rows, k / 8, 4] (64-bit loads, 4 values per thread per row) and it walks one
weight tile at a time, so the [16, rows, k / 8, 4] activation tile costs no more registers than the 8-token one. only
experts with more than 16 routes read their weights twice.

every product is one fp32 fma of a widened bf16 weight and a widened bf16 activation (exact in fp32); sums are fp32 in a
fixed order. roundings follow stock (fused_moe_kernel, gelu_tanh_and_mul, moe_sum): gemm1 accumulates in fp32 and
rounds gate and up to bf16; the gelu (tanh form) of the bf16 gate is rounded to bf16, multiplied by up in fp32 and
rounded to bf16; gemm2 accumulates in fp32, multiplies the fp32 sum by the routed weight and rounds to bf16 per (token,
slot); the slots are summed in fp32 in slot order and rounded to bf16 once. every rounding is round-to-nearest-even
written on the fp32 bits (the cpu interpreter's own fp32 -> bf16 cast truncates). the gelu is g / (1 + exp(-2 u)),
u = sqrt(2 / pi) * (g + 0.044715 g^3), which equals 0.5 g (1 + tanh u) in real arithmetic without the cancellation of
1 + tanh u.
"""

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "s7-fma-wide"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): per-expert gemm with fp32 "
    "accumulation, bf16 stores, the routed weight applied to the second gemm's fp32 accumulator",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu): the gelu of the gate rounded to bf16, times up, "
    "rounded to bf16",
    "vLLM v0.32.0 moe_sum (csrc/moe/moe_align_sum_kernels.cu): the top-k slots of each token summed in slot order",
    "kernel swarm pass 1, s5_nosort_scan: each program scans topk_ids for its own expert's routes, no sorting launch",
]

# CONFIGS[0] is the first timed. gemm1: br rows per sub-tile (a program owns 2 * br gate rows and as many up rows), bk
# its k step; gemm2: bo rows of w2 per sub-tile (a program owns 4 * bo output columns), bn its step over n; tbmax: the
# crowded-expert token loop (4 values per thread, half steps); depth: weight prefetch distance in steps; bc: slot-sum
# width. br = 2 * warps1 at bk 128 (4 * warps1 at bk 64) and bo = 8 * warps2 at bn 32 give one row per thread.
CONFIGS: list[dict] = [
    {"br": 8, "bk": 128, "warps1": 4, "bo": 32, "bn": 32, "warps2": 4, "tbmax": 16, "depth": 1, "bc": 512},
    {"br": 8, "bk": 128, "warps1": 4, "bo": 32, "bn": 32, "warps2": 4, "tbmax": 16, "depth": 2, "bc": 512},
    {"br": 16, "bk": 64, "warps1": 4, "bo": 32, "bn": 32, "warps2": 4, "tbmax": 16, "depth": 2, "bc": 512},
]  # fmt: skip

# sqrt(2 / pi), the constant stock writes as M_SQRT2 * M_2_SQRTPI * 0.5f, and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# rows of the routing tile: one load covers every decode batch the server sends here (m <= 64)
TOKENS = 64


@triton.jit
def _bf16_rne(v):
    """fp32 to the nearest bf16, ties to even, returned as fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _route_scan(ids_ptr, rows, top_k, expert, TOKENS: tl.constexpr, TOPK: tl.constexpr):
    """per token: whether it routes to this expert (at most once, a row's ids are distinct), through which slot, and
    its rank among the expert's routes in token order; and the expert's route count."""
    offs_t = tl.arange(0, TOKENS)
    slots = tl.arange(0, TOPK)
    ok = (offs_t[:, None] < rows) & (slots[None, :] < top_k)
    ids = tl.load(ids_ptr + offs_t[:, None] * top_k + slots[None, :], mask=ok, other=-1)
    eq = (ids == expert).to(tl.int32)
    hit = tl.sum(eq, axis=1)
    hit_slot = tl.sum(eq * slots[None, :], axis=1)
    rank = tl.cumsum(hit, axis=0) - 1
    count = tl.sum(hit, axis=0)
    return hit, hit_slot, rank, count


@triton.jit
def _route_pick(hit, hit_slot, rank, count, r0, TB: tl.constexpr, TOKENS: tl.constexpr):
    """the expert's routes of rank r0 .. r0 + TB - 1: token, slot and whether the rank exists."""
    want = r0 + tl.arange(0, TB)
    offs_t = tl.arange(0, TOKENS)
    pick = (hit[None, :] > 0) & (rank[None, :] == want[:, None])
    token = tl.sum(tl.where(pick, offs_t[None, :], 0), axis=1)
    slot = tl.sum(tl.where(pick, hit_slot[None, :], 0), axis=1)
    return token, slot, want < count


@triton.jit
def _split8(v, A: tl.constexpr, B: tl.constexpr, C: tl.constexpr):
    """the 8 values of the last axis of an [A, B, C, 8] tile, which one thread holds, as 8 [A, B, C] tensors."""
    e, o = tl.split(tl.reshape(v, (A, B, C, 4, 2)))
    e0, e1 = tl.split(tl.reshape(e, (A, B, C, 2, 2)))
    o0, o1 = tl.split(tl.reshape(o, (A, B, C, 2, 2)))
    v0, v4 = tl.split(e0)
    v2, v6 = tl.split(e1)
    v1, v5 = tl.split(o0)
    v3, v7 = tl.split(o1)
    return v0, v1, v2, v3, v4, v5, v6, v7


@triton.jit
def _split4(v, A: tl.constexpr, B: tl.constexpr, C: tl.constexpr):
    """the 4 values of the last axis of an [A, B, C, 4] tile, which one thread holds, as 4 [A, B, C] tensors."""
    e, o = tl.split(tl.reshape(v, (A, B, C, 2, 2)))
    v0, v2 = tl.split(e)
    v1, v3 = tl.split(o)
    return v0, v1, v2, v3


@triton.jit
def _fma8(xt, wt, acc, A: tl.constexpr, B: tl.constexpr, C: tl.constexpr):
    """acc plus the sum over the last axis of xt [A, B, C, 8] (fp32) times the bf16 weight tile wt [1, B, C, 8]: one
    fp32 fma per product, j = 0 .. 7 in order. a product of two bf16 values is exact in fp32; only the sums round."""
    x0, x1, x2, x3, x4, x5, x6, x7 = _split8(xt, A, B, C)
    w0, w1, w2, w3, w4, w5, w6, w7 = _split8(tl.broadcast_to(wt, (A, B, C, 8)), A, B, C)
    acc = tl.fma(x0, w0.to(tl.float32), acc)
    acc = tl.fma(x1, w1.to(tl.float32), acc)
    acc = tl.fma(x2, w2.to(tl.float32), acc)
    acc = tl.fma(x3, w3.to(tl.float32), acc)
    acc = tl.fma(x4, w4.to(tl.float32), acc)
    acc = tl.fma(x5, w5.to(tl.float32), acc)
    acc = tl.fma(x6, w6.to(tl.float32), acc)
    acc = tl.fma(x7, w7.to(tl.float32), acc)
    return acc


@triton.jit
def _fma4(xt, wt, acc, A: tl.constexpr, B: tl.constexpr, C: tl.constexpr):
    """_fma8 for [A, B, C, 4] tiles."""
    x0, x1, x2, x3 = _split4(xt, A, B, C)
    w0, w1, w2, w3 = _split4(tl.broadcast_to(wt, (A, B, C, 4)), A, B, C)
    acc = tl.fma(x0, w0.to(tl.float32), acc)
    acc = tl.fma(x1, w1.to(tl.float32), acc)
    acc = tl.fma(x2, w2.to(tl.float32), acc)
    acc = tl.fma(x3, w3.to(tl.float32), acc)
    return acc


@triton.jit
def _wload(ptrs, ok):
    """a weight tile: read once per call, so it is cached in l2 only and leaves l1 to the activations."""
    return tl.load(ptrs, mask=ok, other=0.0, cache_modifier=".cg")


@triton.jit
def _stream4(xs_ptrs, xs_ok, pa, pb, pc, pd, ma, mb, mc, md, kk4, L, A: tl.constexpr, B: tl.constexpr,
             BK: tl.constexpr, DEPTH: tl.constexpr):  # fmt: skip
    """four [A, B] dot products over a reduction of length L in steps of BK: the activation tile xs [A, B, BK/8, 8]
    against four weight tiles [1, B, BK/8, 8], whose loads run DEPTH steps ahead."""
    acc_a = tl.zeros((A, B, BK // 8), dtype=tl.float32)
    acc_b = tl.zeros((A, B, BK // 8), dtype=tl.float32)
    acc_c = tl.zeros((A, B, BK // 8), dtype=tl.float32)
    acc_d = tl.zeros((A, B, BK // 8), dtype=tl.float32)
    wa = _wload(pa, ma & (kk4 < L))
    wb = _wload(pb, mb & (kk4 < L))
    wc = _wload(pc, mc & (kk4 < L))
    wd = _wload(pd, md & (kk4 < L))
    if DEPTH == 2:
        wa1 = _wload(pa + BK, ma & (kk4 < L - BK))
        wb1 = _wload(pb + BK, mb & (kk4 < L - BK))
        wc1 = _wload(pc + BK, mc & (kk4 < L - BK))
        wd1 = _wload(pd + BK, md & (kk4 < L - BK))
    for k0 in range(0, L, BK):
        ahead = kk4 < L - k0 - DEPTH * BK
        wa_n = _wload(pa + (k0 + DEPTH * BK), ma & ahead)
        wb_n = _wload(pb + (k0 + DEPTH * BK), mb & ahead)
        wc_n = _wload(pc + (k0 + DEPTH * BK), mc & ahead)
        wd_n = _wload(pd + (k0 + DEPTH * BK), md & ahead)
        xt = tl.load(xs_ptrs + k0, mask=xs_ok & (kk4 < L - k0), other=0.0).to(tl.float32)
        acc_a = _fma8(xt, wa, acc_a, A, B, BK // 8)
        acc_b = _fma8(xt, wb, acc_b, A, B, BK // 8)
        acc_c = _fma8(xt, wc, acc_c, A, B, BK // 8)
        acc_d = _fma8(xt, wd, acc_d, A, B, BK // 8)
        if DEPTH == 2:
            wa = wa1
            wb = wb1
            wc = wc1
            wd = wd1
            wa1 = wa_n
            wb1 = wb_n
            wc1 = wc_n
            wd1 = wd_n
        else:
            wa = wa_n
            wb = wb_n
            wc = wc_n
            wd = wd_n
    return acc_a, acc_b, acc_c, acc_d


@triton.jit
def _stream2(xs_ptrs, xs_ok, pa, pb, ma, mb, kk4, L, A: tl.constexpr, B: tl.constexpr, BK: tl.constexpr,
             DEPTH: tl.constexpr):  # fmt: skip
    """_stream4 with two weight tiles, for the 8-token loop."""
    acc_a = tl.zeros((A, B, BK // 8), dtype=tl.float32)
    acc_b = tl.zeros((A, B, BK // 8), dtype=tl.float32)
    wa = _wload(pa, ma & (kk4 < L))
    wb = _wload(pb, mb & (kk4 < L))
    if DEPTH == 2:
        wa1 = _wload(pa + BK, ma & (kk4 < L - BK))
        wb1 = _wload(pb + BK, mb & (kk4 < L - BK))
    for k0 in range(0, L, BK):
        ahead = kk4 < L - k0 - DEPTH * BK
        wa_n = _wload(pa + (k0 + DEPTH * BK), ma & ahead)
        wb_n = _wload(pb + (k0 + DEPTH * BK), mb & ahead)
        xt = tl.load(xs_ptrs + k0, mask=xs_ok & (kk4 < L - k0), other=0.0).to(tl.float32)
        acc_a = _fma8(xt, wa, acc_a, A, B, BK // 8)
        acc_b = _fma8(xt, wb, acc_b, A, B, BK // 8)
        if DEPTH == 2:
            wa = wa1
            wb = wb1
            wa1 = wa_n
            wb1 = wb_n
        else:
            wa = wa_n
            wb = wb_n
    return acc_a, acc_b


@triton.jit
def _stream1(xs_base, xs_off, xs_ok, pa, ma, kq4, L, A: tl.constexpr, B: tl.constexpr, C: tl.constexpr):
    """one [A, B] dot product over a reduction of length L in steps of 4 C: the activation tile [A, B, C, 4] at
    xs_base + xs_off (int32 offsets: half the registers of a pointer tile) against one weight tile [1, B, C, 4]
    (64-bit loads) loaded one step ahead."""
    S: tl.constexpr = 4 * C
    acc = tl.zeros((A, B, C), dtype=tl.float32)
    wa = _wload(pa, ma & (kq4 < L))
    for k0 in range(0, L, S):
        wa_n = _wload(pa + (k0 + S), ma & (kq4 < L - k0 - S))
        xt = tl.load(xs_base + (xs_off + k0), mask=xs_ok & (kq4 < L - k0), other=0.0).to(tl.float32)
        acc = _fma4(xt, wa, acc, A, B, C)
        wa = wa_n
    return acc


@triton.jit
def _act_store(acc_g, acc_u, offs_r, flat, live, act_ptr, N, stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr):
    """gate and up rounded to bf16, the gelu of the gate rounded to bf16, times up, rounded to bf16 and stored."""
    gate = _bf16_rne(tl.sum(acc_g, axis=2))
    up = _bf16_rne(tl.sum(acc_u, axis=2))
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _bf16_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _bf16_rne(gelu * up).to(tl.bfloat16)
    ptrs = act_ptr + flat[:, None].to(tl.int64) * stride_am + offs_r[None, :]
    tl.store(ptrs, act, mask=live[:, None] & (offs_r[None, :] < N))


@triton.jit
def _gate_up_rows(x_ptr, act_ptr, w_base, hit, hit_slot, rank, count, r_first, top_k, N, K, stride_xm, stride_wn,
                  stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr,
                  TB: tl.constexpr, TOKENS: tl.constexpr, DEPTH: tl.constexpr, TILES: tl.constexpr):  # fmt: skip
    """gate and up rows r_first .. r_first + (TILES / 2) BR - 1 of one expert for all its routes, TB per k loop."""
    ra = r_first + tl.arange(0, BR)
    ra4 = ra[None, :, None, None]
    rb = ra + BR
    rb4 = rb[None, :, None, None]
    kk4 = (tl.arange(0, BK // 8)[:, None] * 8 + tl.arange(0, 8)[None, :])[None, None, :, :]
    ga_ptrs = w_base + ra4.to(tl.int64) * stride_wn + kk4
    ua_ptrs = w_base + (ra4 + N).to(tl.int64) * stride_wn + kk4
    gb_ptrs = w_base + rb4.to(tl.int64) * stride_wn + kk4
    ub_ptrs = w_base + (rb4 + N).to(tl.int64) * stride_wn + kk4
    a_ok = ra4 < N
    b_ok = rb4 < N
    for r0 in range(0, count, TB):
        token, slot, live = _route_pick(hit, hit_slot, rank, count, r0, TB, TOKENS)
        flat = token * top_k + slot
        x_ptrs = x_ptr + token[:, None, None, None].to(tl.int64) * stride_xm + (ra4 * 0 + kk4)
        live4 = live[:, None, None, None] & (ra4 >= 0)
        if TILES == 4:
            acc_ga, acc_gb, acc_ua, acc_ub = _stream4(x_ptrs, live4, ga_ptrs, gb_ptrs, ua_ptrs, ub_ptrs, a_ok, b_ok,
                                                      a_ok, b_ok, kk4, K, TB, BR, BK, DEPTH)  # fmt: skip
            _act_store(acc_ga, acc_ua, ra, flat, live, act_ptr, N, stride_am, BETA, KAPPA)
            _act_store(acc_gb, acc_ub, rb, flat, live, act_ptr, N, stride_am, BETA, KAPPA)
        else:
            acc_ga, acc_ua = _stream2(x_ptrs, live4, ga_ptrs, ua_ptrs, a_ok, a_ok, kk4, K, TB, BR, BK, DEPTH)
            _act_store(acc_ga, acc_ua, ra, flat, live, act_ptr, N, stride_am, BETA, KAPPA)


@triton.jit
def _gate_up_crowded(x_ptr, act_ptr, w_base, hit, hit_slot, rank, count, r_first, top_k, N, K, stride_xm, stride_wn,
                     stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr,
                     TB: tl.constexpr, TOKENS: tl.constexpr, DEPTH: tl.constexpr):  # fmt: skip
    """gate and up rows r_first .. r_first + 2 BR - 1 for an expert with many routes: TB routes per pass, one weight
    tile at a time, 4 values per thread per row (steps of BK / 2), weights one step ahead whatever DEPTH says."""
    kq4 = (tl.arange(0, BK // 8)[:, None] * 4 + tl.arange(0, 4)[None, :])[None, None, :, :]
    for r0 in range(0, count, TB):
        token, slot, live = _route_pick(hit, hit_slot, rank, count, r0, TB, TOKENS)
        flat = token * top_k + slot
        for half in range(0, 2):
            rows = r_first + half * BR + tl.arange(0, BR)
            rows4 = rows[None, :, None, None]
            ok = rows4 < N
            x_off = token[:, None, None, None] * stride_xm + (rows4 * 0 + kq4)
            live4 = live[:, None, None, None] & (rows4 >= 0)
            g_ptrs = w_base + rows4.to(tl.int64) * stride_wn + kq4
            u_ptrs = w_base + (rows4 + N).to(tl.int64) * stride_wn + kq4
            acc_g = _stream1(x_ptr, x_off, live4, g_ptrs, ok, kq4, K, TB, BR, BK // 8)
            acc_u = _stream1(x_ptr, x_off, live4, u_ptrs, ok, kq4, K, TB, BR, BK // 8)
            _act_store(acc_g, acc_u, rows, flat, live, act_ptr, N, stride_am, BETA, KAPPA)


@triton.jit
def _gate_up_fma_kernel(x_ptr, w13_ptr, ids_ptr, act_ptr, rows, top_k, N, K, stride_xm, stride_we, stride_wn,
                        stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr,
                        TBMAX: tl.constexpr, TOKENS: tl.constexpr, TOPK: tl.constexpr, DEPTH: tl.constexpr):  # fmt: skip
    expert = tl.program_id(0)
    r_first = tl.program_id(1) * (2 * BR)
    hit, hit_slot, rank, count = _route_scan(ids_ptr, rows, top_k, expert, TOKENS, TOPK)
    w_base = w13_ptr + expert.to(tl.int64) * stride_we
    # the loop compiled for the fewest token slots that hold this expert's routes; an idle expert takes the first
    # branch and runs no iteration
    if count <= 1:
        _gate_up_rows(x_ptr, act_ptr, w_base, hit, hit_slot, rank, count, r_first, top_k, N, K, stride_xm, stride_wn,
                      stride_am, BETA, KAPPA, BR, BK, 1, TOKENS, DEPTH, 4)  # fmt: skip
    elif count <= 2:
        _gate_up_rows(x_ptr, act_ptr, w_base, hit, hit_slot, rank, count, r_first, top_k, N, K, stride_xm, stride_wn,
                      stride_am, BETA, KAPPA, BR, BK, 2, TOKENS, DEPTH, 4)  # fmt: skip
    elif count <= 4:
        _gate_up_rows(x_ptr, act_ptr, w_base, hit, hit_slot, rank, count, r_first, top_k, N, K, stride_xm, stride_wn,
                      stride_am, BETA, KAPPA, BR, BK, 4, TOKENS, DEPTH, 4)  # fmt: skip
    elif count <= 8:
        _gate_up_rows(x_ptr, act_ptr, w_base, hit, hit_slot, rank, count, r_first, top_k, N, K, stride_xm, stride_wn,
                      stride_am, BETA, KAPPA, BR, BK, 8, TOKENS, DEPTH, 2)  # fmt: skip
        _gate_up_rows(x_ptr, act_ptr, w_base, hit, hit_slot, rank, count, r_first + BR, top_k, N, K, stride_xm,
                      stride_wn, stride_am, BETA, KAPPA, BR, BK, 8, TOKENS, DEPTH, 2)  # fmt: skip
    else:
        _gate_up_crowded(x_ptr, act_ptr, w_base, hit, hit_slot, rank, count, r_first, top_k, N, K, stride_xm,
                         stride_wn, stride_am, BETA, KAPPA, BR, BK, TBMAX, TOKENS, DEPTH)  # fmt: skip


@triton.jit
def _y_store(acc, offs_o, flat, routed, live, y_ptr, K, stride_ym):
    """the fp32 sum times the routed weight, rounded to bf16, stored at the route's (token, slot) row."""
    y = _bf16_rne(tl.sum(acc, axis=2) * routed[:, None]).to(tl.bfloat16)
    ptrs = y_ptr + flat[:, None].to(tl.int64) * stride_ym + offs_o[None, :]
    tl.store(ptrs, y, mask=live[:, None] & (offs_o[None, :] < K))


@triton.jit
def _down_rows(act_ptr, w_base, weights_ptr, y_ptr, hit, hit_slot, rank, count, o_first, top_k, N, K, stride_am,
               stride_wk, stride_ym, stride_tm, BO: tl.constexpr, BN: tl.constexpr, TB: tl.constexpr,
               TOKENS: tl.constexpr, DEPTH: tl.constexpr, TILES: tl.constexpr):  # fmt: skip
    """w2 rows (output columns) o_first .. o_first + TILES BO - 1 of one expert for all its routes, TB per n loop."""
    oa = o_first + tl.arange(0, BO)
    ob = oa + BO
    oc = ob + BO
    od = oc + BO
    oa4 = oa[None, :, None, None]
    ob4 = ob[None, :, None, None]
    oc4 = oc[None, :, None, None]
    od4 = od[None, :, None, None]
    nn4 = (tl.arange(0, BN // 8)[:, None] * 8 + tl.arange(0, 8)[None, :])[None, None, :, :]
    wa_ptrs = w_base + oa4.to(tl.int64) * stride_wk + nn4
    wb_ptrs = w_base + ob4.to(tl.int64) * stride_wk + nn4
    wc_ptrs = w_base + oc4.to(tl.int64) * stride_wk + nn4
    wd_ptrs = w_base + od4.to(tl.int64) * stride_wk + nn4
    for r0 in range(0, count, TB):
        token, slot, live = _route_pick(hit, hit_slot, rank, count, r0, TB, TOKENS)
        flat = token * top_k + slot
        a_ptrs = act_ptr + flat[:, None, None, None].to(tl.int64) * stride_am + (oa4 * 0 + nn4)
        live4 = live[:, None, None, None] & (oa4 >= 0)
        routed = tl.load(weights_ptr + token.to(tl.int64) * stride_tm + slot, mask=live, other=0.0)
        if TILES == 4:
            acc_a, acc_b, acc_c, acc_d = _stream4(a_ptrs, live4, wa_ptrs, wb_ptrs, wc_ptrs, wd_ptrs, oa4 < K, ob4 < K,
                                                  oc4 < K, od4 < K, nn4, N, TB, BO, BN, DEPTH)  # fmt: skip
            _y_store(acc_a, oa, flat, routed, live, y_ptr, K, stride_ym)
            _y_store(acc_b, ob, flat, routed, live, y_ptr, K, stride_ym)
            _y_store(acc_c, oc, flat, routed, live, y_ptr, K, stride_ym)
            _y_store(acc_d, od, flat, routed, live, y_ptr, K, stride_ym)
        else:
            acc_a, acc_b = _stream2(a_ptrs, live4, wa_ptrs, wb_ptrs, oa4 < K, ob4 < K, nn4, N, TB, BO, BN, DEPTH)
            _y_store(acc_a, oa, flat, routed, live, y_ptr, K, stride_ym)
            _y_store(acc_b, ob, flat, routed, live, y_ptr, K, stride_ym)


@triton.jit
def _down_crowded(act_ptr, w_base, weights_ptr, y_ptr, hit, hit_slot, rank, count, o_first, top_k, N, K, stride_am,
                  stride_wk, stride_ym, stride_tm, BO: tl.constexpr, BN: tl.constexpr, TB: tl.constexpr,
                  TOKENS: tl.constexpr, DEPTH: tl.constexpr):  # fmt: skip
    """w2 rows o_first .. o_first + 4 BO - 1 for an expert with many routes: TB routes per pass, one BO-row tile at a
    time, 4 values per thread per row (steps of BN / 2), weights one step ahead whatever DEPTH says."""
    nq4 = (tl.arange(0, BN // 8)[:, None] * 4 + tl.arange(0, 4)[None, :])[None, None, :, :]
    for r0 in range(0, count, TB):
        token, slot, live = _route_pick(hit, hit_slot, rank, count, r0, TB, TOKENS)
        flat = token * top_k + slot
        routed = tl.load(weights_ptr + token.to(tl.int64) * stride_tm + slot, mask=live, other=0.0)
        for part in range(0, 4):
            outs = o_first + part * BO + tl.arange(0, BO)
            outs4 = outs[None, :, None, None]
            a_off = flat[:, None, None, None] * stride_am + (outs4 * 0 + nq4)
            live4 = live[:, None, None, None] & (outs4 >= 0)
            w_ptrs = w_base + outs4.to(tl.int64) * stride_wk + nq4
            acc = _stream1(act_ptr, a_off, live4, w_ptrs, outs4 < K, nq4, N, TB, BO, BN // 8)
            _y_store(acc, outs, flat, routed, live, y_ptr, K, stride_ym)


@triton.jit
def _down_fma_kernel(act_ptr, w2_ptr, ids_ptr, weights_ptr, y_ptr, rows, top_k, N, K, stride_am, stride_we,
                     stride_wk, stride_ym, stride_tm, BO: tl.constexpr, BN: tl.constexpr, TBMAX: tl.constexpr,
                     TOKENS: tl.constexpr, TOPK: tl.constexpr, DEPTH: tl.constexpr):  # fmt: skip
    expert = tl.program_id(0)
    o_first = tl.program_id(1) * (4 * BO)
    hit, hit_slot, rank, count = _route_scan(ids_ptr, rows, top_k, expert, TOKENS, TOPK)
    w_base = w2_ptr + expert.to(tl.int64) * stride_we
    if count <= 1:
        _down_rows(act_ptr, w_base, weights_ptr, y_ptr, hit, hit_slot, rank, count, o_first, top_k, N, K, stride_am,
                   stride_wk, stride_ym, stride_tm, BO, BN, 1, TOKENS, DEPTH, 4)  # fmt: skip
    elif count <= 2:
        _down_rows(act_ptr, w_base, weights_ptr, y_ptr, hit, hit_slot, rank, count, o_first, top_k, N, K, stride_am,
                   stride_wk, stride_ym, stride_tm, BO, BN, 2, TOKENS, DEPTH, 4)  # fmt: skip
    elif count <= 4:
        _down_rows(act_ptr, w_base, weights_ptr, y_ptr, hit, hit_slot, rank, count, o_first, top_k, N, K, stride_am,
                   stride_wk, stride_ym, stride_tm, BO, BN, 4, TOKENS, DEPTH, 4)  # fmt: skip
    elif count <= 8:
        _down_rows(act_ptr, w_base, weights_ptr, y_ptr, hit, hit_slot, rank, count, o_first, top_k, N, K, stride_am,
                   stride_wk, stride_ym, stride_tm, BO, BN, 8, TOKENS, DEPTH, 2)  # fmt: skip
        _down_rows(act_ptr, w_base, weights_ptr, y_ptr, hit, hit_slot, rank, count, o_first + 2 * BO, top_k, N, K,
                   stride_am, stride_wk, stride_ym, stride_tm, BO, BN, 8, TOKENS, DEPTH, 2)  # fmt: skip
    else:
        _down_crowded(act_ptr, w_base, weights_ptr, y_ptr, hit, hit_slot, rank, count, o_first, top_k, N, K, stride_am,
                      stride_wk, stride_ym, stride_tm, BO, BN, TBMAX, TOKENS, DEPTH)  # fmt: skip


@triton.jit
def _slot_sum_kernel(y_ptr, out_ptr, top_k, K, stride_ym, stride_om, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    row = token.to(tl.int64) * top_k
    for slot in range(0, top_k):
        acc += tl.load(y_ptr + (row + slot) * stride_ym + offs, mask=ok, other=0.0).to(tl.float32)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _bf16_rne(acc).to(tl.bfloat16), mask=ok)


def run(inputs: dict, state, br: int = 8, bk: int = 128, warps1: int = 4, bo: int = 32, bn: int = 32, warps2: int = 4,
        tbmax: int = 16, depth: int = 2, bc: int = 512) -> torch.Tensor:  # fmt: skip
    x = inputs["x"].contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    ids = inputs["topk_ids"].contiguous()
    weights = inputs["topk_weights"].contiguous()
    rows, k = x.shape
    experts, n = w13.shape[0], w2.shape[2]
    top_k = ids.shape[1]
    assert rows <= TOKENS, "decode batches only (m <= 64)"
    assert w13.stride(2) == 1 and w2.stride(2) == 1, "the weights' last dimension is contiguous"
    topk_block = triton.next_power_of_2(top_k)
    pairs = rows * top_k
    act = torch.empty(pairs, n, dtype=torch.bfloat16, device=x.device)
    y = torch.empty(pairs, k, dtype=torch.bfloat16, device=x.device)
    out = torch.empty(rows, k, dtype=torch.bfloat16, device=x.device)
    _gate_up_fma_kernel[(experts, triton.cdiv(n, 2 * br))](
        x, w13, ids, act, rows, top_k, n, k, x.stride(0), w13.stride(0), w13.stride(1), act.stride(0),
        BETA=GELU_BETA, KAPPA=GELU_KAPPA, BR=br, BK=bk, TBMAX=tbmax, TOKENS=TOKENS, TOPK=topk_block, DEPTH=depth,
        num_warps=warps1, num_stages=1,
    )  # fmt: skip
    _down_fma_kernel[(experts, triton.cdiv(k, 4 * bo))](
        act, w2, ids, weights, y, rows, top_k, n, k, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0),
        weights.stride(0), BO=bo, BN=bn, TBMAX=tbmax, TOKENS=TOKENS, TOPK=topk_block, DEPTH=depth,
        num_warps=warps2, num_stages=1,
    )  # fmt: skip
    _slot_sum_kernel[(rows, triton.cdiv(k, bc))](y, out, top_k, k, y.stride(0), out.stride(0), BLOCK=bc, num_warps=4)
    return out
