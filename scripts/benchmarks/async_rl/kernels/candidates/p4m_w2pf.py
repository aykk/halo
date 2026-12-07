"""moe_decode as p4m_lean (p3a_padpdl's padded swap-ab blocks with a sort-free align, one table round trip before the
first weight load and tiles from three bands of m), plus w2 moved into l2 under the gate/up launch's tail.

the gate/up launch's last wave runs on a shrinking set of programs: as they finish, fewer weight loads are in flight
and hbm idles until the down launch passes its griddepcontrol.wait and its programs load their tables and activation
columns. here the gate/up programs of the last pf blocks, once their own w13 stream is done, ask l2 for their block's
w2[expert] (prefetch.global.L2, a hint that nothing waits on), program t of the block for rows [t R, t R + R) with
R = cdiv(k, number of gate/up tiles), so the block's 11 programs cover its whole w2[expert]. the down launch then runs
those pf blocks first: the align writes its table for the down launch in rotated order (the last pf blocks, then the
rest), so the prefetched rows are read from l2 by the down launch's first programs, before later streams evict them.
weight loads carry evict_first so the w13 and w2 streams do not push the prefetched rows out. this ports the dense_mlp
winner's mechanism (p3c_splitk_bands, pf 3: each launch-1 program prefetches a share of w2 after its k loop) to the
expert block, where only the launch's tail has idle hbm, so only the tail's blocks prefetch.

launches, in order:
1. align, one program (plain stream order): the hit matrix of the ids, ranks by column cumsum, the forward table
   (expert and pairs per block, -1 past the count) for gate/up, the rotated table (expert, pairs, routed weights) for
   down, and the block count.
2. gate/up, launch_pdl, grid (gate tile, padded block): table, block count and pairs in one round trip after its wait;
   the stacked [gate; up] swap-ab k loop; the w2 prefetch when its block is among the last pf; the epilogue (stock's
   roundings, gelu-tanh times up, bf16 store).
3. down, launch_pdl, grid (row group, rotated block): after its wait, the rotated table in one round trip, activation
   columns once, BO whole w2 rows a step, the routed weight on the fp32 sums, bf16 slot rows of y.
4. slot sum, launch_pdl: each token's top-k slot rows in fp32 in slot order, rounded once.

ordering: every read of the table, the block count, act or y follows the reader's own griddepcontrol.wait; the
prefetch reads w2 only, which the call never writes. the prefetch changes where bytes come from, never a value.

roundings follow stock (fused_moe_kernel, gelu_tanh_and_mul, moe_sum), as in p3a_padpdl: gemm1 in fp32, gate and up
rounded to bf16, the gelu (tanh form) rounded, times up rounded; gemm2 in fp32 times the routed weight, rounded per
(token, slot); the slot sum in fp32, rounded once; round-to-nearest-even on the fp32 bits. compiled, the dot takes the
bf16 tiles (stock's mma); under the interpreter they are widened to fp32 at tf32, exact for bf16 values, and neither the
prefetch nor the grid dependency control is emitted.
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "p4m-padded-swapab-w2-tail-prefetch"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): expert-sorted BLOCK_SIZE_M "
    "blocks, one weight tile stream per block, fp32 accumulation, the routed weight applied to the second gemm's fp32 "
    "accumulator before the bf16 store, and its SWAP_AB orientation (weight rows as the mma's m side)",
    "vLLM v0.32.0 moe_align_block_size (csrc/moe/moe_align_sum_kernels.cu): per-expert counts padded to whole blocks "
    "and laid out by an exclusive prefix sum",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu): the gelu of the gate rounded to bf16, times up, "
    "rounded to bf16; moe_sum (csrc/moe): the top-k slots of each token summed in fp32",
    "kernel swarm pass 3, p3a_padpdl (P3A): the align / gate/up / down / slot-sum launches with programmatic dependent "
    "launch inside the call, its readiness probe and its measured tiles (CONFIGS[1])",
    "kernel swarm pass 3, p3c_splitk_bands (P3C) and pass 2, d2_splitk3 (D2): w2 asked into l2 by prefetch.global.L2 "
    "from the gate/up launch after its k loop (pf 3), the prefetch helper, evict_first on the streamed weights",
    "kernel swarm pass 3, p3b_balpre (P3B): its measured m = 8 rows, where a 5-stage gate/up beat a 3-stage one",
    "kernel swarm pass 2, s4_swapab (S4): the padded layout, the bf16 mma compiled and the tf32-widened dot under the "
    "interpreter; s5_swapscan_pdl / s5_swapscan (S5): griddepcontrol inside one call, int32 offsets inside an expert",
    "kernel swarm pass 1, s5_nosort_scan / s5_nosort_stream: the gelu written as g / (1 + exp(-2u)) with an ieee "
    "division and the rne-on-bits rounding",
    "PTX ISA prefetch.global.L2 and prefetch.global.L2::evict_last, griddepcontrol (NVIDIA); CUDA programming guide: "
    "programmatic dependent launch",
    "Triton tl.range(num_stages=...), tl.static_range, tl.cumsum, tl.inline_asm_elementwise, eviction_policy and "
    "triton.language.extra.cuda gdc_wait / gdc_launch_dependents with the launch_pdl launch option",
]

# bands: [small, mid] batch-size bounds (m <= bands[0] small, m <= bands[1] mid, above large). gu: per band [bh, bk,
# gate/up depth, warps]. dn: per band [bo, steps per down program, down depth, warps]. pf: per band, how many trailing
# blocks prefetch their w2 (0: none; each block is 1.98 mb of w2 at the bench's sizes, against h200's 50 mb of l2).
# keep: the prefetch marks its lines evict_last. na + nb >= n the down split; bm pairs per block; bc slot-sum width.
CONFIGS: list[dict] = [
    # 0: 16 trailing blocks (31.7 mb) on p4m_lean CONFIGS[0]'s tiles
    {"bands": [16, 40], "gu": [[32, 128, 5, 4], [32, 128, 3, 4], [32, 128, 3, 4]],
     "dn": [[64, 4, 2, 4], [64, 4, 2, 4], [64, 4, 2, 4]], "pf": [16, 16, 16], "keep": False, "na": 256, "nb": 128,
     "bm": 16, "bc": 512, "pdl": True},
    # 1: 8 trailing blocks (15.9 mb): the tail's last programs only
    {"bands": [16, 40], "gu": [[32, 128, 5, 4], [32, 128, 3, 4], [32, 128, 3, 4]],
     "dn": [[64, 4, 2, 4], [64, 4, 2, 4], [64, 4, 2, 4]], "pf": [8, 8, 8], "keep": False, "na": 256, "nb": 128,
     "bm": 16, "bc": 512, "pdl": True},
    # 2: 24 trailing blocks (47.6 mb): about l2's size, the down launch's whole first wave
    {"bands": [16, 40], "gu": [[32, 128, 5, 4], [32, 128, 3, 4], [32, 128, 3, 4]],
     "dn": [[64, 4, 2, 4], [64, 4, 2, 4], [64, 4, 2, 4]], "pf": [24, 24, 24], "keep": False, "na": 256, "nb": 128,
     "bm": 16, "bc": 512, "pdl": True},
    # 3: config 0 with the prefetched lines marked evict_last
    {"bands": [16, 40], "gu": [[32, 128, 5, 4], [32, 128, 3, 4], [32, 128, 3, 4]],
     "dn": [[64, 4, 2, 4], [64, 4, 2, 4], [64, 4, 2, 4]], "pf": [16, 16, 16], "keep": True, "na": 256, "nb": 128,
     "bm": 16, "bc": 512, "pdl": True},
    # 4: config 0 on 4-step down programs of 32 rows at 3 stages (p4m_lean CONFIGS[3]'s down)
    {"bands": [16, 40], "gu": [[32, 128, 5, 4], [32, 128, 3, 4], [32, 128, 3, 4]],
     "dn": [[32, 4, 3, 4], [32, 4, 3, 4], [32, 4, 3, 4]], "pf": [16, 16, 16], "keep": False, "na": 256, "nb": 128,
     "bm": 16, "bc": 512, "pdl": True},
    # 5: config 0 on a 4-stage gate/up in every band (p4m_lean CONFIGS[1]'s gate/up)
    {"bands": [16, 40], "gu": [[32, 128, 4, 4], [32, 128, 4, 4], [32, 128, 4, 4]],
     "dn": [[64, 4, 2, 4], [64, 4, 2, 4], [64, 4, 2, 4]], "pf": [16, 16, 16], "keep": False, "na": 256, "nb": 128,
     "bm": 16, "bc": 512, "pdl": True},
]  # fmt: skip

# sqrt(2 / pi) (stock: M_SQRT2 * M_2_SQRTPI * 0.5f) and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# tokens one hit matrix covers and flat (token, slot) pairs: every decode batch sent here (m <= 64, top-8)
TOKENS = 64
PAIRS = 512
# narrowest expert axis: one width for every e <= 128, so one compiled specialization serves them
EXPERT_BINS = 128
# prefetches issued per program per loop step (one per 128-byte line, 64 bf16 values)
PREFETCH_BLOCK = 128
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers and which has no prefetch or
# grid dependency control
_P4W_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
# the installed triton exposes the griddepcontrol instructions
_P4W_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p4w_launch_pdl_ready(device_index: int) -> bool:
    """the installed triton takes the launch_pdl option and the gpu has grid dependency control (sm_90 and up)."""
    if _P4W_INTERPRETED.value or not _P4W_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _p4w_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P4W_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p4w_wait(PDL: tl.constexpr):
    if PDL:
        if not _P4W_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p4w_rne(v):
    """fp32 to the nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p4w_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a and b: exact products, fp32 sums."""
    if _P4W_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p4w_prefetch_l2(base_ptr, count, BLOCK: tl.constexpr, KEEP: tl.constexpr):
    """ask l2 for the bf16 values [0, count) from base_ptr: one prefetch every 64 values (128 bytes), the last address
    clamped inside the range. a hint only: nothing waits on it and no value depends on it."""
    if not _P4W_INTERPRETED:
        for e0 in range(0, count, 64 * BLOCK):
            ptrs = base_ptr + tl.minimum(e0 + tl.arange(0, BLOCK) * 64, count - 1)
            if KEEP:
                tl.inline_asm_elementwise("prefetch.global.L2::evict_last [$1];\n\tmov.u32 $0, 0;", "=r,l", [ptrs],
                                          dtype=tl.int32, is_pure=False, pack=1)  # fmt: skip
            else:
                tl.inline_asm_elementwise("prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;", "=r,l", [ptrs],
                                          dtype=tl.int32, is_pure=False, pack=1)  # fmt: skip


@triton.jit
def _p4w_rotate(blk, cut, pfe):
    """a forward block's place in the down launch's order: the last pfe blocks first, then the others in order."""
    return tl.where(blk >= cut, blk - cut, blk + pfe)


@triton.jit
def _p4w_align_kernel(ids_ptr, routed_ptr, meta_ptr, bexp_ptr, bpair_ptr, dexp_ptr, dpair_ptr, drw_ptr, rows, top_k,
                      max_blocks, pf, BM: tl.constexpr, TB: tl.constexpr, TOPK: tl.constexpr, EB: tl.constexpr,
                      BPE: tl.constexpr, BB: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    """moe_align_block_size in one program, without a sort (p4m_lean's align), written twice: in forward block order
    for the gate/up launch (expert, pairs) and rotated for the down launch (expert, pairs, routed weights), the last
    min(pf, count) blocks first. unused slots hold pair -1 and weight 0; blocks past the count hold expert -1. every
    store is disjoint."""
    # launch 2 may be scheduled at once; its programs wait for this one to complete before reading the tables
    _p4w_launch_dependents(PDL)
    offs_t = tl.arange(0, TB)
    t_ok = offs_t < rows
    experts = tl.arange(0, EB)
    hit = tl.zeros([TB, EB], dtype=tl.int32)
    slot_of = tl.zeros([TB, EB], dtype=tl.int32)
    # eight loads with no dependence between them, all in flight together
    for s in tl.static_range(TOPK):
        s_ok = (offs_t * 0 + s) < top_k
        ids = tl.load(ids_ptr + offs_t * top_k + s, mask=t_ok & s_ok, other=-1)
        eq = ids[:, None] == experts[None, :]
        hit += eq.to(tl.int32)
        slot_of += tl.where(eq, s, 0)
    counts = tl.sum(hit, axis=0)
    blocks = (counts + (BM - 1)) // BM
    starts = tl.cumsum(blocks, axis=0) - blocks
    nblocks = tl.sum(blocks, axis=0)
    tl.store(meta_ptr, nblocks)
    pfe = tl.minimum(pf, nblocks)
    cut = nblocks - pfe
    rank = tl.cumsum(hit, axis=0) - hit
    routed_on = hit > 0
    pair = offs_t[:, None] * top_k + slot_of
    weight = tl.load(routed_ptr + pair, mask=routed_on, other=0.0)
    tl.store(bpair_ptr + starts[None, :] * BM + rank, pair, mask=routed_on)
    rotated = _p4w_rotate(starts[None, :] + rank // BM, cut, pfe) * BM + rank % BM
    tl.store(dpair_ptr + rotated, pair, mask=routed_on)
    tl.store(drw_ptr + rotated, weight, mask=routed_on)
    # the unused slots of each expert's last block
    slot = tl.arange(0, BM)
    pad_ok = slot[None, :] < (blocks * BM - counts)[:, None]
    in_last = (counts - (blocks - 1) * BM)[:, None] + slot[None, :]
    last = starts + blocks - 1
    none = tl.full([EB, BM], -1, tl.int32)
    tl.store(bpair_ptr + last[:, None] * BM + in_last, none, mask=pad_ok)
    rotated_pad = _p4w_rotate(last, cut, pfe)[:, None] * BM + in_last
    tl.store(dpair_ptr + rotated_pad, none, mask=pad_ok)
    tl.store(drw_ptr + rotated_pad, tl.zeros([EB, BM], dtype=tl.float32), mask=pad_ok)
    # every block's expert, and -1 for the blocks past the count
    q = tl.arange(0, BPE)
    owner = tl.zeros([EB, BPE], dtype=tl.int32) + experts[:, None]
    own_ok = q[None, :] < blocks[:, None]
    forward = starts[:, None] + q[None, :]
    tl.store(bexp_ptr + forward, owner, mask=own_ok)
    tl.store(dexp_ptr + _p4w_rotate(forward, cut, pfe), owner, mask=own_ok)
    offs_b = tl.arange(0, BB)
    dead = (offs_b >= nblocks) & (offs_b < max_blocks)
    tl.store(bexp_ptr + offs_b, tl.full([BB], -1, tl.int32), mask=dead)
    tl.store(dexp_ptr + offs_b, tl.full([BB], -1, tl.int32), mask=dead)


@triton.jit
def _p4w_gate_up_kernel(x_ptr, w13_ptr, w2_ptr, act_ptr, meta_ptr, bexp_ptr, bpair_ptr, N, K, top_k, pf, pf_rows,
                        stride_xm, stride_we, stride_wn, stride_am, stride_w2e, stride_w2k, BETA: tl.constexpr,
                        KAPPA: tl.constexpr, BM: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr,
                        STAGES: tl.constexpr, PFON: tl.constexpr, KEEP: tl.constexpr, PF_BLOCK: tl.constexpr,
                        PDL: tl.constexpr):  # fmt: skip
    # launch 3 may be scheduled once every program of this grid has started
    _p4w_launch_dependents(PDL)
    t = tl.program_id(0)
    b = tl.program_id(1)
    # launch 1 writes the table and the block count: every read of them follows the end of launch 1
    _p4w_wait(PDL)
    # one round trip: block count, expert and pairs are loaded together, before the exit test
    nblocks = tl.load(meta_ptr)
    expert = tl.load(bexp_ptr + b)
    pair = tl.load(bpair_ptr + b * BM + tl.arange(0, BM))
    if expert < 0:
        return
    live = pair >= 0
    pair = tl.where(live, pair, 0)
    # stacked weight rows: [0, BH) are gate rows t*BH + i, [BH, 2BH) the matching up rows N + t*BH + i
    offs_r = tl.arange(0, 2 * BH)
    col = t * BH + (offs_r % BH)
    row = tl.where(offs_r < BH, col, col + N)
    r_ok = col < N
    offs_k = tl.arange(0, BK)
    token = pair // top_k
    # the expert's base in int64; offsets inside one expert (< 2n * k, asserted on the host) stay int32
    w_ptrs = (w13_ptr + expert.to(tl.int64) * stride_we) + (row[:, None] * stride_wn + offs_k[None, :])
    x_ptrs = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
    acc = tl.zeros([2 * BH, BM], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, num_stages=STAGES):
        k_ok = offs_k < K - k0
        w = tl.load(w_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0, eviction_policy="evict_first")
        xt = tl.load(x_ptrs + k0, mask=k_ok[:, None] & live[None, :], other=0.0)
        acc = _p4w_mma(w, xt, acc)
    if PFON:
        # this program's w13 stream is done; a block among the last pf asks l2 for its share of w2[expert]
        if b >= nblocks - pf:
            r0 = t * pf_rows
            share = tl.minimum(pf_rows, K - r0)
            if share > 0:
                base = w2_ptr + expert.to(tl.int64) * stride_w2e + r0.to(tl.int64) * stride_w2k
                _p4w_prefetch_l2(base, (share - 1) * stride_w2k + N, PF_BLOCK, KEEP)
    gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, BM]), (1, 2, 0)))
    gate = _p4w_rne(gate)
    up = _p4w_rne(up)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _p4w_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _p4w_rne(gelu * up).to(tl.bfloat16)
    offs_c = t * BH + tl.arange(0, BH)
    act_ptrs = act_ptr + pair[None, :].to(tl.int64) * stride_am + offs_c[:, None]
    tl.store(act_ptrs, act, mask=(offs_c[:, None] < N) & live[None, :])


@triton.jit
def _p4w_down_kernel(act_ptr, w2_ptr, y_ptr, dexp_ptr, dpair_ptr, drw_ptr, N, K, stride_am, stride_we, stride_wk,
                     stride_ym, BM: tl.constexpr, BO: tl.constexpr, NA: tl.constexpr, NB: tl.constexpr,
                     TILES: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    # launch 4 may be scheduled once every program of this grid has started
    _p4w_launch_dependents(PDL)
    g = tl.program_id(0)
    j = tl.program_id(1)
    # launch 2 writes the activation (and launch 1, which completed before launch 2 could, the tables): every read of
    # either follows the end of launch 2
    _p4w_wait(PDL)
    offs_m = j * BM + tl.arange(0, BM)
    # one round trip: the rotated table's expert, pairs and routed weights together, before the exit test
    expert = tl.load(dexp_ptr + j)
    pair = tl.load(dpair_ptr + offs_m)
    routed = tl.load(drw_ptr + offs_m)
    if expert < 0:
        return
    live = pair >= 0
    safe = tl.where(live, pair, 0)
    # the block's activation columns over the whole reduction, loaded once, in two chunks covering n
    offs_a = tl.arange(0, NA)
    offs_h = NA + tl.arange(0, NB)
    a_ok = offs_a < N
    h_ok = offs_h < N
    a_rows = act_ptr + safe[None, :].to(tl.int64) * stride_am
    at_lo = tl.load(a_rows + offs_a[:, None], mask=a_ok[:, None] & live[None, :], other=0.0)
    at_hi = tl.load(a_rows + offs_h[:, None], mask=h_ok[:, None] & live[None, :], other=0.0)
    offs_b = tl.arange(0, BO)
    w_base = w2_ptr + expert.to(tl.int64) * stride_we
    y_cols = y_ptr + safe[None, :].to(tl.int64) * stride_ym
    o_first = g * (TILES * BO)
    # one step: BO whole rows of w2[expert], one contiguous run, against every activation column at once
    for tile in tl.range(0, TILES, num_stages=STAGES):
        offs_o = o_first + tile * BO + offs_b
        o_ok = offs_o < K
        w_rows = w_base + offs_o[:, None] * stride_wk
        w_lo = tl.load(w_rows + offs_a[None, :], mask=o_ok[:, None] & a_ok[None, :], other=0.0,
                       eviction_policy="evict_first")  # fmt: skip
        w_hi = tl.load(w_rows + offs_h[None, :], mask=o_ok[:, None] & h_ok[None, :], other=0.0,
                       eviction_policy="evict_first")  # fmt: skip
        acc = _p4w_mma(w_lo, at_lo, tl.zeros([BO, BM], dtype=tl.float32))
        acc = _p4w_mma(w_hi, at_hi, acc)
        y = _p4w_rne(acc * routed[None, :]).to(tl.bfloat16)
        tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])


@triton.jit
def _p4w_slot_sum_kernel(y_ptr, out_ptr, top_k, K, stride_ym, stride_om, BLOCK: tl.constexpr, TOPK: tl.constexpr,
                         PDL: tl.constexpr):  # fmt: skip
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    row = token.to(tl.int64) * top_k
    # launch 3 writes y: every read of it follows the end of launch 3
    _p4w_wait(PDL)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    # unrolled: the loads do not depend on the sum, so they are all in flight before the first add; the adds keep slot
    # order, and a slot at or past top_k leaves the sum as it is
    for slot in tl.static_range(TOPK):
        slot_ok = (tl.zeros([BLOCK], dtype=tl.int32) + slot) < top_k
        part = tl.load(y_ptr + (row + slot) * stride_ym + offs, mask=ok & slot_ok, other=0.0)
        acc = tl.where(slot_ok, acc + part.to(tl.float32), acc)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _p4w_rne(acc).to(tl.bfloat16), mask=ok)


def run(inputs: dict, state, bands=(16, 40), gu=((32, 128, 5, 4), (32, 128, 3, 4), (32, 128, 3, 4)),
        dn=((64, 4, 2, 4), (64, 4, 2, 4), (64, 4, 2, 4)), pf=(16, 16, 16), keep: bool = False, na: int = 256,
        nb: int = 128, bm: int = 16, bc: int = 512, pdl: bool = True) -> torch.Tensor:  # fmt: skip
    x = inputs["x"]
    if x.stride(1) != 1:
        x = x.contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    ids = inputs["topk_ids"].contiguous()
    routed = inputs["topk_weights"].contiguous()
    rows, k = x.shape
    experts, n = w13.shape[0], w2.shape[2]
    top_k = ids.shape[1]
    pairs = rows * top_k
    assert rows <= TOKENS and pairs <= PAIRS, "decode batches above 64 tokens stay on stock"
    assert w13.stride(2) == 1 and w2.stride(2) == 1, "the weights' last dimension is contiguous"
    assert n <= na + nb, "launch 3 takes the whole intermediate width in one step: na + nb must cover n"
    assert w13.stride(1) * 2 * n < 2**31 and w2.stride(1) * k < 2**31, "offsets inside one expert fit int32"
    # the tile set and the prefetch depth from the batch size alone
    band = 0 if rows <= bands[0] else (1 if rows <= bands[1] else 2)
    bh, bk, s1, warps1 = gu[band]
    bo, tiles2, s2, warps2 = dn[band]
    pf_blocks = int(pf[band])
    assert pf_blocks >= 0
    tiles1 = triton.cdiv(n, bh)
    bins = max(EXPERT_BINS, triton.next_power_of_2(experts))
    # padded blocks: sum over experts of cdiv(count, bm) < pairs / bm + experts hit, and never more than the pairs
    max_blocks = min(pairs, triton.cdiv(pairs, bm) + min(experts, pairs))
    # an expert takes at most one pair per token, so at most cdiv(64, bm) blocks
    per_expert = triton.next_power_of_2(triton.cdiv(TOKENS, bm))
    topk_block = triton.next_power_of_2(top_k)
    # the instructions are compiled whenever the installed triton has them; the launch attribute only on a gpu that
    # takes it
    use_gdc = bool(pdl) and _P4W_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p4w_launch_pdl_ready(x.device.index or 0) else {}
    device = x.device
    act = torch.empty((pairs, n), dtype=torch.bfloat16, device=device)
    y = torch.empty((pairs, k), dtype=torch.bfloat16, device=device)
    out = torch.empty((rows, k), dtype=torch.bfloat16, device=device)
    meta = torch.empty(1, dtype=torch.int32, device=device)
    bexp = torch.empty(max_blocks, dtype=torch.int32, device=device)
    bpair = torch.empty(max_blocks * bm, dtype=torch.int32, device=device)
    dexp = torch.empty(max_blocks, dtype=torch.int32, device=device)
    dpair = torch.empty(max_blocks * bm, dtype=torch.int32, device=device)
    drw = torch.empty(max_blocks * bm, dtype=torch.float32, device=device)
    _p4w_align_kernel[(1,)](ids, routed, meta, bexp, bpair, dexp, dpair, drw, rows, top_k, max_blocks, pf_blocks, BM=bm,
                            TB=TOKENS, TOPK=topk_block, EB=bins, BPE=per_expert, BB=PAIRS, PDL=use_gdc,
                            num_warps=16)  # fmt: skip
    _p4w_gate_up_kernel[(tiles1, max_blocks)](
        x, w13, w2, act, meta, bexp, bpair, n, k, top_k, pf_blocks, triton.cdiv(k, tiles1), x.stride(0), w13.stride(0),
        w13.stride(1), act.stride(0), w2.stride(0), w2.stride(1), BETA=GELU_BETA, KAPPA=GELU_KAPPA, BM=bm, BH=bh,
        BK=bk, STAGES=s1, PFON=pf_blocks > 0, KEEP=bool(keep), PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc,
        num_warps=warps1, num_stages=s1, **dependent,
    )  # fmt: skip
    _p4w_down_kernel[(triton.cdiv(k, bo * tiles2), max_blocks)](
        act, w2, y, dexp, dpair, drw, n, k, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0), BM=bm, BO=bo,
        NA=na, NB=nb, TILES=tiles2, STAGES=s2, PDL=use_gdc, num_warps=warps2, num_stages=s2, **dependent,
    )  # fmt: skip
    _p4w_slot_sum_kernel[(rows, triton.cdiv(k, bc))](
        y, out, top_k, k, y.stride(0), out.stride(0), BLOCK=bc, TOPK=topk_block, PDL=use_gdc, num_warps=4,
        **dependent,
    )  # fmt: skip
    return out
