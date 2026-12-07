"""moe_decode without a token-sorting step: s5_swapscan_pdl's three launches (gate/up, down, slot sum) under
programmatic dependent launch, with tiles picked from the batch size and three changes to the kernels.

tiles from m. run() reads the batch size m from x's shape and takes one of two tile sets, both listed in every config:
the "lo" keys for m <= m_split (the 29 to 32 sequences an engine holds at prefetch depth 1) and the "_hi" keys above it
(about 64 sequences at prefetch depth 2). each set names both gemms' tiles, stages and warps, so a round that times m <= 32
and m > 32 times the two sets separately: any lo set joins any hi set without a new measurement. the cpu fixtures run
m = 1, 8, 31 and the breaker cases m = 17, 33, 40, 63, 64, so the check compiles both sets of every config.

changes to the kernels (s5_swapscan_pdl.py is the base; see notes/p3a_scan.md for the data flow):
- route count over BM: one pass, not a loop of BM-route passes. an expert with more routes than BM (two or three at
  m = 64 with the bench's trained routing, 17 to 32 routes each) took s5_swapscan_pdl's down kernel through its w2 rows
  once per 16 routes in one program, the straggler behind its 0.948 at m = 64. here both gemms send it to a branch of
  BM_L = 32 route columns that streams the weights once (a loop over 32-route passes is left only for counts above 32,
  which only a contrived routing sends); the branch's tiles keep its shared memory under the main branch's, so it costs no
  occupancy.
- the down kernel's first w2 tile is loaded before griddepcontrol.wait (pre = 1). w2 is not written in this call, and
  the expert, its routes and its routed weights come from the inputs, so a program that launch 2 places on an sm during
  launch 1's tail streams its first tile while launch 1 drains; only the activation load waits.
- the slot sum unrolls its top-k loads over a constexpr slot count, so a token's eight y rows are in flight together
  (the runtime loop issued them one after another); the sum keeps slot order, and a slot past top_k adds nothing.
- the k mask is always applied (no EVEN_K constexpr), so no constexpr depends on k: the compile check builds the same
  specialization the bench runs for every tile set. the mask is constant over 16 elements when k is a multiple of 16,
  so the loads keep their 16-byte width.

pdl, as in s5_swapscan_pdl: launch 1 runs in plain stream order and calls griddepcontrol.launch_dependents at its start;
launches 2 and 3 carry the programmatic-serialization attribute (launch_pdl), call launch_dependents at their start and
griddepcontrol.wait before their first read of a buffer the launch before them writes (act, y). the wait returns once
the prior grid has completed and its writes are visible. without launch_pdl in the installed triton the launches run in
stream order; under triton's cpu interpreter neither instruction is emitted.
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "p3a-scan-pdl-mtiles"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): per-expert weight tile stream, "
    "bf16 dot with an fp32 accumulator, the routed weight applied to the second gemm's fp32 accumulator before the bf16 "
    "store, and its SWAP_AB orientation (weight rows as the mma's m side)",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu): the gelu of the gate rounded to bf16, times up, "
    "rounded to bf16; moe_sum (csrc/moe): the top-k slots of each token summed in fp32",
    "kernel swarm pass 2, s5_swapscan_pdl / s5_swapscan (S5): the three kernels this file changes (expert-indexed grid "
    "with the in-program route scan, stacked [gate; up] swap-ab tile, full-row w2 tiles split at na + nb, slot sum), the "
    "route-count branch, and the programmatic dependent launch with its readiness probe",
    "kernel swarm pass 2, s4_swapab (S4): the bf16 mma compiled and the tf32-widened dot under the interpreter "
    "(TRITON_INTERPRET switch); its measured tiles (3-stage gate/up, 32-row 2-stage down) as the hi set of config 4",
    "kernel swarm pass 1, s5_nosort_stream (S5): the rne-on-bits rounding and the gelu form",
    "Triton tl.range(num_stages=...), tl.static_range and triton.language.extra.cuda gdc_wait / gdc_launch_dependents "
    "with the launch_pdl launch option (CUDA programmatic dependent launch, PTX griddepcontrol)",
]

# lo keys (m <= m_split): bh gate rows (and as many up rows) per gate/up program, bk its k step, s1 its pipeline depth,
# warps1; bo w2 rows per down step, tiles2 steps per down program, s2 its depth, warps2. the _hi keys: the same for
# m > m_split. shared: bm route columns of the main branches; bm_l, bk_l, s1l the gate/up wide branch; bo_l, s2l the
# down wide branch (bm_l columns too); na + nb >= n the down reduction split; bc the slot-sum width; pre = 1 loads the
# first w2 tile before the wait.
CONFIGS: list[dict] = [
    # 0: s5_swapscan_pdl config 2's tiles at every m (lo is that measured winner), with this file's changes; its m > 32
    # rows against s5_swapscan_pdl config 2's 0.948 at m = 64 measure the one-pass wide branch
    {"bh": 32, "bk": 128, "s1": 5, "warps1": 4, "bo": 64, "tiles2": 4, "s2": 2, "warps2": 4,
     "bh_hi": 32, "bk_hi": 128, "s1_hi": 5, "warps1_hi": 4, "bo_hi": 64, "tiles2_hi": 4, "s2_hi": 2, "warps2_hi": 4,
     "m_split": 32, "bm": 16, "bm_l": 32, "bk_l": 128, "s1l": 4, "bo_l": 32, "s2l": 3, "na": 256, "nb": 128,
     "bc": 512, "pdl": True, "pre": 1},
    # 1: gate/up at 3 stages, 3 programs per sm (stock's tuned table and s4's best run this tile at 3 stages)
    {"bh": 32, "bk": 128, "s1": 3, "warps1": 4, "bo": 64, "tiles2": 4, "s2": 2, "warps2": 4,
     "bh_hi": 32, "bk_hi": 128, "s1_hi": 3, "warps1_hi": 4, "bo_hi": 64, "tiles2_hi": 4, "s2_hi": 2, "warps2_hi": 4,
     "m_split": 32, "bm": 16, "bm_l": 32, "bk_l": 128, "s1l": 3, "bo_l": 32, "s2l": 3, "na": 256, "nb": 128,
     "bc": 512, "pdl": True, "pre": 1},
    # 2: 512-byte row segments (bk 256) with 16 gate + 16 up rows a program (22 programs an expert), 4 programs per sm
    {"bh": 16, "bk": 256, "s1": 3, "warps1": 4, "bo": 64, "tiles2": 4, "s2": 2, "warps2": 4,
     "bh_hi": 16, "bk_hi": 256, "s1_hi": 3, "warps1_hi": 4, "bo_hi": 64, "tiles2_hi": 4, "s2_hi": 2, "warps2_hi": 4,
     "m_split": 32, "bm": 16, "bm_l": 32, "bk_l": 128, "s1l": 4, "bo_l": 32, "s2l": 3, "na": 256, "nb": 128,
     "bc": 512, "pdl": True, "pre": 1},
    # 3: half-length down programs (2 steps of 64 rows, 22 programs an expert): a shorter launch-2 tail, and the
    # prefetched tile is half of a first-wave program's bytes
    {"bh": 32, "bk": 128, "s1": 3, "warps1": 4, "bo": 64, "tiles2": 2, "s2": 2, "warps2": 4,
     "bh_hi": 32, "bk_hi": 128, "s1_hi": 3, "warps1_hi": 4, "bo_hi": 64, "tiles2_hi": 2, "s2_hi": 2, "warps2_hi": 4,
     "m_split": 32, "bm": 16, "bm_l": 32, "bk_l": 128, "s1l": 3, "bo_l": 32, "s2l": 3, "na": 256, "nb": 128,
     "bc": 512, "pdl": True, "pre": 1},
    # 4: s4_swapab config 2's tiles (3-stage gate/up, 32-row 2-stage down, 8 steps), the set that held 0.990 at m = 64
    {"bh": 32, "bk": 128, "s1": 3, "warps1": 4, "bo": 32, "tiles2": 8, "s2": 2, "warps2": 4,
     "bh_hi": 32, "bk_hi": 128, "s1_hi": 3, "warps1_hi": 4, "bo_hi": 32, "tiles2_hi": 8, "s2_hi": 2, "warps2_hi": 4,
     "m_split": 32, "bm": 16, "bm_l": 32, "bk_l": 128, "s1l": 3, "bo_l": 32, "s2l": 3, "na": 256, "nb": 128,
     "bc": 512, "pdl": True, "pre": 1},
    # 5: config 2's program shape at 256-byte segments (bh 16, bk 128, 4 stages, 4 programs per sm): with configs 1 and
    # 2 it separates segment length from program size and occupancy
    {"bh": 16, "bk": 128, "s1": 4, "warps1": 4, "bo": 64, "tiles2": 4, "s2": 2, "warps2": 4,
     "bh_hi": 16, "bk_hi": 128, "s1_hi": 4, "warps1_hi": 4, "bo_hi": 64, "tiles2_hi": 4, "s2_hi": 2, "warps2_hi": 4,
     "m_split": 32, "bm": 16, "bm_l": 32, "bk_l": 128, "s1l": 4, "bo_l": 32, "s2l": 3, "na": 256, "nb": 128,
     "bc": 512, "pdl": True, "pre": 1},
]  # fmt: skip

# sqrt(2 / pi) (stock: M_SQRT2 * M_2_SQRTPI * 0.5f) and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# tokens per scan step: one step covers every decode batch sent here (m <= 64)
TOKEN_BLOCK = 64
MAX_TOKENS = 64
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers and which has no grid
# dependency control
_P3A_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
# the installed triton exposes the griddepcontrol instructions
_P3A_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _launch_pdl_ready(device_index: int) -> bool:
    """the installed triton takes the launch_pdl option and the gpu has grid dependency control (sm_90 and up)."""
    if _P3A_INTERPRETED.value or not _P3A_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _p3a_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P3A_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p3a_wait(PDL: tl.constexpr):
    if PDL:
        if not _P3A_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p3a_rne(v):
    """fp32 to the nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p3a_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a and b: exact products, fp32 sums."""
    if _P3A_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p3a_routes(ids_ptr, rows, top_k, expert, r0, BM: tl.constexpr, TB: tl.constexpr, TOPK: tl.constexpr):
    """this expert's routes of rank r0 .. r0 + BM - 1 in token order: token and slot per route column, which columns hold
    a route, and the expert's route count. a row's top-k ids are distinct, so a token routes here at most once."""
    want = r0 + tl.arange(0, BM)
    slots = tl.arange(0, TOPK)
    token = tl.zeros([BM], dtype=tl.int32)
    slot = tl.zeros([BM], dtype=tl.int32)
    found = tl.zeros([BM], dtype=tl.int32)
    total = expert * 0
    for t0 in range(0, rows, TB):
        offs_t = t0 + tl.arange(0, TB)
        ok = (offs_t[:, None] < rows) & (slots[None, :] < top_k)
        ids = tl.load(ids_ptr + offs_t[:, None] * top_k + slots[None, :], mask=ok, other=-1)
        eq = (ids == expert).to(tl.int32)
        hit = tl.sum(eq, axis=1)
        hit_slot = tl.sum(eq * slots[None, :], axis=1)
        rank = tl.cumsum(hit, axis=0) - 1 + total
        pick = (hit[None, :] > 0) & (rank[None, :] == want[:, None])
        token += tl.sum(tl.where(pick, offs_t[None, :], 0), axis=1)
        slot += tl.sum(tl.where(pick, hit_slot[None, :], 0), axis=1)
        found += tl.sum(pick.to(tl.int32), axis=1)
        total += tl.sum(hit, axis=0)
    return token, slot, found > 0, total


@triton.jit
def _p3a_gate_up_tile(x_ptr, w_base, row, r_ok, act_ptr, token, slot, live, t, top_k, N, K, stride_xm, stride_wn,
                      stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr,
                      BM: tl.constexpr, STAGES: tl.constexpr):  # fmt: skip
    """the [2 BH, BM] gate/up sums of one route tile over the whole of k, then stock's roundings and the activation."""
    offs_k = tl.arange(0, BK)
    w_ptrs = w_base + (row[:, None] * stride_wn + offs_k[None, :])
    x_ptrs = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
    acc = tl.zeros([2 * BH, BM], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, num_stages=STAGES):
        k_ok = offs_k < K - k0
        w = tl.load(w_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0)
        xt = tl.load(x_ptrs + k0, mask=k_ok[:, None] & live[None, :], other=0.0)
        acc = _p3a_mma(w, xt, acc)
    gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, BM]), (1, 2, 0)))
    gate = _p3a_rne(gate)
    up = _p3a_rne(up)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _p3a_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _p3a_rne(gelu * up).to(tl.bfloat16)
    offs_c = t * BH + tl.arange(0, BH)
    flat = token * top_k + slot
    act_ptrs = act_ptr + flat[None, :].to(tl.int64) * stride_am + offs_c[:, None]
    tl.store(act_ptrs, act, mask=(offs_c[:, None] < N) & live[None, :])


@triton.jit
def _p3a_gate_up_kernel(x_ptr, w13_ptr, ids_ptr, act_ptr, rows, top_k, N, K, stride_xm, stride_we, stride_wn, stride_am,
                        BETA: tl.constexpr, KAPPA: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr,
                        STAGES: tl.constexpr, BM_L: tl.constexpr, BK_L: tl.constexpr, STAGES_L: tl.constexpr,
                        TB: tl.constexpr, TOPK: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    # launch 2 may be scheduled once every program of this grid has started
    _p3a_launch_dependents(PDL)
    t = tl.program_id(0)
    expert = tl.program_id(1)
    token, slot, live, count = _p3a_routes(ids_ptr, rows, top_k, expert, 0, BM, TB, TOPK)
    # stacked weight rows: [0, BH) are gate rows t*BH + i, [BH, 2BH) the matching up rows N + t*BH + i
    offs_r = tl.arange(0, 2 * BH)
    col = t * BH + (offs_r % BH)
    row = tl.where(offs_r < BH, col, col + N)
    r_ok = col < N
    # the expert's base in int64; offsets inside one expert (< 2n * k, asserted on the host) stay int32
    w_base = w13_ptr + expert.to(tl.int64) * stride_we
    # an idle expert runs neither branch: the program ends after the scan
    if count > 0:
        if count <= BM:
            _p3a_gate_up_tile(x_ptr, w_base, row, r_ok, act_ptr, token, slot, live, t, top_k, N, K, stride_xm,
                              stride_wn, stride_am, BETA, KAPPA, BH, BK, BM, STAGES)  # fmt: skip
        else:
            # one pass for up to BM_L routes; a loop only past that
            for r0 in range(0, count, BM_L):
                token_l, slot_l, live_l, unused = _p3a_routes(ids_ptr, rows, top_k, expert, r0, BM_L, TB, TOPK)
                _p3a_gate_up_tile(x_ptr, w_base, row, r_ok, act_ptr, token_l, slot_l, live_l, t, top_k, N, K,
                                  stride_xm, stride_wn, stride_am, BETA, KAPPA, BH, BK_L, BM_L, STAGES_L)  # fmt: skip


@triton.jit
def _p3a_down_tiles(act_ptr, w_base, weights_ptr, y_ptr, token, slot, live, o_first, top_k, N, K, stride_am, stride_wk,
                    stride_ym, stride_tm, BO: tl.constexpr, NA: tl.constexpr, NB: tl.constexpr, TILES: tl.constexpr,
                    BM: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr, PRE: tl.constexpr):  # fmt: skip
    """TILES steps of BO whole rows of w2[expert] (rows o_first ..) against one route tile's activation columns; each
    step's fp32 sums take the routed weight, are rounded to bf16 and stored as the routes' slot rows of y."""
    offs_a = tl.arange(0, NA)
    offs_h = NA + tl.arange(0, NB)
    a_ok = offs_a < N
    h_ok = offs_h < N
    offs_b = tl.arange(0, BO)
    flat = token * top_k + slot
    # topk_ids and topk_weights were written before launch 1 began: readable before the wait
    routed = tl.load(weights_ptr + token.to(tl.int64) * stride_tm + slot, mask=live, other=0.0)
    a_rows = act_ptr + flat[None, :].to(tl.int64) * stride_am
    y_cols = y_ptr + flat[None, :].to(tl.int64) * stride_ym
    if PRE:
        # w2 is not written in this call: the first step's rows load before the wait
        offs_o = o_first + offs_b
        o_ok = offs_o < K
        w_rows = w_base + offs_o[:, None] * stride_wk
        w_lo = tl.load(w_rows + offs_a[None, :], mask=o_ok[:, None] & a_ok[None, :], other=0.0)
        w_hi = tl.load(w_rows + offs_h[None, :], mask=o_ok[:, None] & h_ok[None, :], other=0.0)
    # launch 1 writes the activation: every read of it follows the end of launch 1
    _p3a_wait(PDL)
    at_lo = tl.load(a_rows + offs_a[:, None], mask=a_ok[:, None] & live[None, :], other=0.0)
    at_hi = tl.load(a_rows + offs_h[:, None], mask=h_ok[:, None] & live[None, :], other=0.0)
    if PRE:
        acc = _p3a_mma(w_lo, at_lo, tl.zeros([BO, BM], dtype=tl.float32))
        acc = _p3a_mma(w_hi, at_hi, acc)
        y = _p3a_rne(acc * routed[None, :]).to(tl.bfloat16)
        tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])
    # one step: BO whole rows of w2[expert], one contiguous run, against every activation column at once
    for tile in tl.range(PRE, TILES, num_stages=STAGES):
        offs_o = o_first + tile * BO + offs_b
        o_ok = offs_o < K
        w_rows = w_base + offs_o[:, None] * stride_wk
        w_lo = tl.load(w_rows + offs_a[None, :], mask=o_ok[:, None] & a_ok[None, :], other=0.0)
        w_hi = tl.load(w_rows + offs_h[None, :], mask=o_ok[:, None] & h_ok[None, :], other=0.0)
        acc = _p3a_mma(w_lo, at_lo, tl.zeros([BO, BM], dtype=tl.float32))
        acc = _p3a_mma(w_hi, at_hi, acc)
        y = _p3a_rne(acc * routed[None, :]).to(tl.bfloat16)
        tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])


@triton.jit
def _p3a_down_kernel(act_ptr, w2_ptr, ids_ptr, weights_ptr, y_ptr, rows, top_k, N, K, stride_am, stride_we, stride_wk,
                     stride_ym, stride_tm, BO: tl.constexpr, NA: tl.constexpr, NB: tl.constexpr, TILES: tl.constexpr,
                     BM: tl.constexpr, STAGES: tl.constexpr, BO_L: tl.constexpr, BM_L: tl.constexpr,
                     STAGES_L: tl.constexpr, TB: tl.constexpr, TOPK: tl.constexpr, PDL: tl.constexpr,
                     PRE: tl.constexpr):  # fmt: skip
    # launch 3 may be scheduled once every program of this grid has started
    _p3a_launch_dependents(PDL)
    g = tl.program_id(0)
    expert = tl.program_id(1)
    token, slot, live, count = _p3a_routes(ids_ptr, rows, top_k, expert, 0, BM, TB, TOPK)
    w_base = w2_ptr + expert.to(tl.int64) * stride_we
    o_first = g * (TILES * BO)
    # an idle expert runs neither branch: the program ends after the scan, without waiting
    if count > 0:
        if count <= BM:
            _p3a_down_tiles(act_ptr, w_base, weights_ptr, y_ptr, token, slot, live, o_first, top_k, N, K, stride_am,
                            stride_wk, stride_ym, stride_tm, BO, NA, NB, TILES, BM, STAGES, PDL, PRE)  # fmt: skip
        else:
            # one pass over the program's rows for up to BM_L routes, in steps of BO_L rows; a loop only past that
            for r0 in range(0, count, BM_L):
                token_l, slot_l, live_l, unused = _p3a_routes(ids_ptr, rows, top_k, expert, r0, BM_L, TB, TOPK)
                _p3a_down_tiles(act_ptr, w_base, weights_ptr, y_ptr, token_l, slot_l, live_l, o_first, top_k, N, K,
                                stride_am, stride_wk, stride_ym, stride_tm, BO_L, NA, NB, TILES * BO // BO_L, BM_L,
                                STAGES_L, PDL, 0)  # fmt: skip


@triton.jit
def _p3a_slot_sum_kernel(y_ptr, out_ptr, top_k, K, stride_ym, stride_om, BLOCK: tl.constexpr, TOPK: tl.constexpr,
                         PDL: tl.constexpr):  # fmt: skip
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    row = token.to(tl.int64) * top_k
    # launch 2 writes y: every read of it follows the end of launch 2
    _p3a_wait(PDL)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    # unrolled: the loads do not depend on the sum, so they are all in flight before the first add; the adds keep slot
    # order, and a slot at or past top_k leaves the sum as it is
    for slot in tl.static_range(TOPK):
        slot_ok = (tl.zeros([BLOCK], dtype=tl.int32) + slot) < top_k
        part = tl.load(y_ptr + (row + slot) * stride_ym + offs, mask=ok & slot_ok, other=0.0)
        acc = tl.where(slot_ok, acc + part.to(tl.float32), acc)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _p3a_rne(acc).to(tl.bfloat16), mask=ok)


def run(inputs: dict, state, bh: int = 32, bk: int = 128, s1: int = 5, warps1: int = 4, bo: int = 64, tiles2: int = 4,
        s2: int = 2, warps2: int = 4, bh_hi: int = 32, bk_hi: int = 128, s1_hi: int = 5, warps1_hi: int = 4,
        bo_hi: int = 64, tiles2_hi: int = 4, s2_hi: int = 2, warps2_hi: int = 4, m_split: int = 32, bm: int = 16,
        bm_l: int = 32, bk_l: int = 128, s1l: int = 2, bo_l: int = 16, s2l: int = 2, na: int = 256, nb: int = 128,
        bc: int = 512, pdl: bool = True, pre: int = 1) -> torch.Tensor:  # fmt: skip
    x = inputs["x"]
    if x.stride(1) != 1:
        x = x.contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    ids = inputs["topk_ids"].contiguous()
    weights = inputs["topk_weights"].contiguous()
    rows, k = x.shape
    experts, n = w13.shape[0], w2.shape[2]
    top_k = ids.shape[1]
    assert rows <= MAX_TOKENS, "decode batches above 64 tokens stay on stock"
    assert w13.stride(2) == 1 and w2.stride(2) == 1, "the weights' last dimension is contiguous"
    assert n <= na + nb, "launch 2 takes the whole intermediate width in one step: na + nb must cover n"
    assert w13.stride(1) * 2 * n < 2**31 and w2.stride(1) * k < 2**31, "offsets inside one expert fit int32"
    # the tile set from the batch size alone: lo up to m_split tokens, hi above
    lo = (bh, bk, s1, warps1, bo, tiles2, s2, warps2)
    hi = (bh_hi, bk_hi, s1_hi, warps1_hi, bo_hi, tiles2_hi, s2_hi, warps2_hi)
    bh, bk, s1, warps1, bo, tiles2, s2, warps2 = lo if rows <= m_split else hi
    assert (tiles2 * bo) % bo_l == 0, "the down wide branch covers a program's rows in whole steps of bo_l"
    # the instructions are compiled whenever the installed triton has them; the launch attribute only on a gpu that
    # takes it
    use_gdc = bool(pdl) and _P3A_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _launch_pdl_ready(x.device.index or 0) else {}
    topk_block = triton.next_power_of_2(top_k)
    n_slots = rows * top_k
    act = torch.empty(n_slots, n, dtype=torch.bfloat16, device=x.device)
    y = torch.empty(n_slots, k, dtype=torch.bfloat16, device=x.device)
    out = torch.empty(rows, k, dtype=torch.bfloat16, device=x.device)
    _p3a_gate_up_kernel[(triton.cdiv(n, bh), experts)](
        x, w13, ids, act, rows, top_k, n, k, x.stride(0), w13.stride(0), w13.stride(1), act.stride(0),
        BETA=GELU_BETA, KAPPA=GELU_KAPPA, BH=bh, BK=bk, BM=bm, STAGES=s1, BM_L=bm_l, BK_L=bk_l, STAGES_L=s1l,
        TB=TOKEN_BLOCK, TOPK=topk_block, PDL=use_gdc, num_warps=warps1, num_stages=s1,
    )  # fmt: skip
    _p3a_down_kernel[(triton.cdiv(k, bo * tiles2), experts)](
        act, w2, ids, weights, y, rows, top_k, n, k, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0),
        weights.stride(0), BO=bo, NA=na, NB=nb, TILES=tiles2, BM=bm, STAGES=s2, BO_L=bo_l, BM_L=bm_l, STAGES_L=s2l,
        TB=TOKEN_BLOCK, TOPK=topk_block, PDL=use_gdc, PRE=1 if pre else 0, num_warps=warps2, num_stages=max(s2, 1),
        **dependent,
    )  # fmt: skip
    _p3a_slot_sum_kernel[(rows, triton.cdiv(k, bc))](
        y, out, top_k, k, y.stride(0), out.stride(0), BLOCK=bc, TOPK=topk_block, PDL=use_gdc, num_warps=4,
        **dependent,
    )  # fmt: skip
    return out
