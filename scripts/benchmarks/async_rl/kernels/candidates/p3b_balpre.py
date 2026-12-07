"""moe_decode in three launches: expert blocks of at most 16 (token, slot) routes found in every program from the ids
(no sort launch), swap-ab bf16 tiles, and the down gemm's first weight tile loaded before it waits on launch 1.

work balance. s5_swapscan_pdl gives each expert one program per weight slab, and a program whose expert drew more than
16 routes runs its slab once per 16 routes (down) or takes a 64-wide branch with fewer stages (gate/up). at m = 64 the
bench's popular experts draw 17 to 29 routes, so 1 to 5 experts' programs run up to twice as long as the rest, and a
long program that starts late is the launch's tail. here every program carries the same work: each program rebuilds
moe_align_block_size's padded layout in registers (histogram of the flat ids, whole 16-route blocks per expert, prefix
sums; s4_swapab's fused align) and takes block b. an expert with 17 to 32 routes owns two adjacent blocks, whose
programs run side by side and share the slab through l2. blocks past the count end after the histogram; they sit at the
end of the grid, after every live program.

launch 1, grid (gate/up slab of BH intermediate columns, block): one [2 BH, BK] tile per k step stacks the slab's gate
rows and up rows (the mma's m side) against the [BK, 16] gathered token columns; the epilogue splits the fp32
accumulator, applies stock's roundings and the gelu (tanh form) and stores the bf16 activation of each (token, slot).

launch 2, grid (group of TILES x BO hidden rows, block), programmatic dependent launch: the program rebuilds the same
layout from the ids (written before launch 1 began), loads its first [BO, NA + NB] tile of w2[expert] into registers,
finds its routes and routed weights, and only then waits for launch 1 to complete (griddepcontrol.wait). launch 2's
programs are scheduled once every launch-1 program has started, into the slots launch 1's last programs free, so that
first tile streams during launch 1's tail instead of after it. after the wait it loads the activation columns once,
runs the register tile, then streams the remaining tiles through the software pipeline. each tile is BO whole rows of
w2 (one contiguous run) against the whole reduction; the fp32 sum takes the routed weight and is rounded to bf16 per
(token, slot).

launch 3, programmatic dependent launch: each token's top-k slot rows summed in fp32 in slot order, rounded once. it
waits for launch 2 before it reads y.

launch 1 runs in plain stream order. the dependent-launch attribute is set only on a gpu and triton that take it; the
griddepcontrol instructions are compiled out under triton's cpu interpreter, which has no grid dependency control and
multiplies bf16 dot operands as raw integers, so the interpreter widens the same bf16 tiles to fp32 at tf32 (exact
products, fp32 sums).
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "p3b-balanced-blocks-prewait"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): expert-sorted BLOCK_SIZE_M "
    "blocks, one weight tile stream per block, bf16 dot with an fp32 accumulator, the routed weight applied to the "
    "second gemm's fp32 accumulator before the bf16 store, and its SWAP_AB orientation (weight rows as the mma's m side)",
    "vLLM v0.32.0 moe_align_block_size (csrc/moe/moe_align_sum_kernels.cu): per-expert counts padded to whole blocks "
    "and laid out by a prefix sum",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu): the gelu of the gate rounded to bf16, times up, "
    "rounded to bf16; moe_sum (csrc/moe): the top-k slots of each token summed in fp32",
    "kernel swarm pass 2, s4_swapab (S4): the padded layout rebuilt in every program from a histogram of the ids "
    "(fused align), the bf16 mma compiled and the tf32-widened dot under the interpreter, the stacked [gate; up] tile",
    "kernel swarm pass 2, s5_swapscan_pdl (S5): the gate/up and down kernels and tiles (bo 64 x 4 tiles, full-row w2 "
    "steps in a 256 + 128 split), the in-program route scan in token order, the rne-on-bits rounding and gelu form, "
    "griddepcontrol launch_dependents / wait with the launch_pdl option",
    "Triton tl.range(num_stages=...) and triton.language.extra.cuda gdc_wait / gdc_launch_dependents (CUDA "
    "programmatic dependent launch, PTX griddepcontrol)",
]

# keys: bh gate rows per launch-1 program (2 bh is the mma's m side), bk launch-1 k step, s1 launch-1 stages, warps1;
# bo hidden rows per launch-2 step, na + nb >= n the launch-2 reduction split, tiles2 steps per launch-2 program, s2
# launch-2 stages, warps2; bm routes per block; pre: launch 2's first w2 tile loaded before the wait (1) or inside the
# pipeline (0); bc slot-sum width; pdl: programmatic dependent launch for launches 2 and 3. s1_big and bm_big replace s1
# and bm when m > split (shapes only). sm_90 builds with the real 16-divisibility: gate/up 100 kb at s1 5, 80 kb at
# s1 4 (2 per sm), 60 kb at s1 3 (3 per sm), 64 registers; down 110 kb (2 per sm), 138 registers with pre 1 and 72
# without, no spills (bm 32 would take the down kernel to 122 kb, 1 per sm, so every config keeps bm 16).
CONFIGS: list[dict] = [
    {"bh": 32, "bk": 128, "s1": 5, "s1_big": 5, "warps1": 4, "bo": 64, "na": 256, "nb": 128, "tiles2": 4, "s2": 2,
     "warps2": 4, "bm": 16, "bm_big": 16, "split": 32, "pre": 1, "bc": 512, "pdl": True},
    {"bh": 32, "bk": 128, "s1": 3, "s1_big": 3, "warps1": 4, "bo": 64, "na": 256, "nb": 128, "tiles2": 4, "s2": 2,
     "warps2": 4, "bm": 16, "bm_big": 16, "split": 32, "pre": 1, "bc": 512, "pdl": True},
    {"bh": 32, "bk": 128, "s1": 5, "s1_big": 5, "warps1": 4, "bo": 64, "na": 256, "nb": 128, "tiles2": 4, "s2": 2,
     "warps2": 4, "bm": 16, "bm_big": 16, "split": 32, "pre": 0, "bc": 512, "pdl": True},
    {"bh": 32, "bk": 128, "s1": 5, "s1_big": 3, "warps1": 4, "bo": 64, "na": 256, "nb": 128, "tiles2": 4, "s2": 2,
     "warps2": 4, "bm": 16, "bm_big": 16, "split": 32, "pre": 1, "bc": 256, "pdl": True},
    {"bh": 32, "bk": 128, "s1": 3, "s1_big": 5, "warps1": 4, "bo": 64, "na": 256, "nb": 128, "tiles2": 4, "s2": 2,
     "warps2": 4, "bm": 16, "bm_big": 16, "split": 32, "pre": 1, "bc": 512, "pdl": True},
    {"bh": 32, "bk": 128, "s1": 5, "s1_big": 5, "warps1": 4, "bo": 64, "na": 256, "nb": 128, "tiles2": 3, "s2": 2,
     "warps2": 4, "bm": 16, "bm_big": 16, "split": 32, "pre": 1, "bc": 512, "pdl": True},
]  # fmt: skip

# sqrt(2 / pi) (stock: M_SQRT2 * M_2_SQRTPI * 0.5f) and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# tokens one route scan covers and flat (token, slot) ids one histogram load covers: every batch sent here (m <= 64)
TOKENS = 64
PAIRS = 512
# narrowest expert histogram: one width for every e <= 128, so one compiled specialization serves them
EXPERT_BINS = 128
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers and which has no grid
# dependency control
_P3B_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
# the installed triton exposes the griddepcontrol instructions
_P3B_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p3b_launch_pdl_ready(device_index: int) -> bool:
    """the installed triton takes the launch_pdl option and the gpu has grid dependency control (sm_90 and up)."""
    if _P3B_INTERPRETED.value or not _P3B_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _p3b_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P3B_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p3b_wait(PDL: tl.constexpr):
    if PDL:
        if not _P3B_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p3b_rne(v):
    """fp32 to the nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p3b_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a and b: exact products, fp32 sums."""
    if _P3B_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p3b_block(ids_ptr, P, b, BM: tl.constexpr, PP: tl.constexpr, EB: tl.constexpr):
    """moe_align_block_size's padded layout of the flat ids in registers: the block count, block b's expert and the
    rank of the block's first route among the expert's routes. for b past the count the expert is meaningless."""
    offs_p = tl.arange(0, PP)
    p_ok = offs_p < P
    ids = tl.load(ids_ptr + offs_p, mask=p_ok, other=0)
    counts = tl.histogram(ids, EB, mask=p_ok)
    blocks = (counts + (BM - 1)) // BM
    ends = tl.cumsum(blocks, axis=0)
    nblocks = tl.sum(blocks, axis=0)
    # the block's expert is the first whose blocks end past b
    expert = tl.sum((ends <= b).to(tl.int32), axis=0)
    first = tl.sum(tl.where(tl.arange(0, EB) == expert, ends - blocks, 0), axis=0)
    return nblocks, expert, (b - first) * BM


@triton.jit
def _p3b_routes(ids_ptr, rows, top_k, expert, r0, BM: tl.constexpr, TB: tl.constexpr, TOPK: tl.constexpr):
    """the expert's routes of rank r0 .. r0 + BM - 1 in token order: token and slot per route column and which columns
    hold a route. a row's top-k ids are distinct, so a token routes to an expert at most once."""
    want = r0 + tl.arange(0, BM)
    slots = tl.arange(0, TOPK)
    offs_t = tl.arange(0, TB)
    ok = (offs_t[:, None] < rows) & (slots[None, :] < top_k)
    ids = tl.load(ids_ptr + offs_t[:, None] * top_k + slots[None, :], mask=ok, other=-1)
    eq = (ids == expert).to(tl.int32)
    hit = tl.sum(eq, axis=1)
    hit_slot = tl.sum(eq * slots[None, :], axis=1)
    rank = tl.cumsum(hit, axis=0) - 1
    pick = (hit[None, :] > 0) & (rank[None, :] == want[:, None])
    token = tl.sum(tl.where(pick, offs_t[None, :], 0), axis=1)
    slot = tl.sum(tl.where(pick, hit_slot[None, :], 0), axis=1)
    found = tl.sum(pick.to(tl.int32), axis=1)
    return token, slot, found > 0


@triton.jit
def _p3b_gate_up_kernel(x_ptr, w13_ptr, ids_ptr, act_ptr, P, rows, top_k, N, K, stride_xm, stride_we, stride_wn,
                        stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr,
                        BM: tl.constexpr, STAGES: tl.constexpr, PP: tl.constexpr, EB: tl.constexpr, TB: tl.constexpr,
                        TOPK: tl.constexpr, EVEN_K: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    # launch 2 may be scheduled once every program of this grid has started
    _p3b_launch_dependents(PDL)
    t = tl.program_id(0)
    b = tl.program_id(1)
    nblocks, expert, r0 = _p3b_block(ids_ptr, P, b, BM, PP, EB)
    # a block past the count ends here: those sit at the end of the grid
    if b < nblocks:
        token, slot, live = _p3b_routes(ids_ptr, rows, top_k, expert, r0, BM, TB, TOPK)
        # stacked weight rows: [0, BH) are gate rows t*BH + i, [BH, 2BH) the matching up rows N + t*BH + i
        offs_r = tl.arange(0, 2 * BH)
        col = t * BH + (offs_r % BH)
        row = tl.where(offs_r < BH, col, col + N)
        r_ok = col < N
        offs_k = tl.arange(0, BK)
        # the expert's base in int64; offsets inside one expert (< 2n * k, asserted on the host) stay int32
        w_ptrs = (w13_ptr + expert.to(tl.int64) * stride_we) + (row[:, None] * stride_wn + offs_k[None, :])
        x_ptrs = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
        acc = tl.zeros([2 * BH, BM], dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            if EVEN_K:
                w = tl.load(w_ptrs + k0, mask=r_ok[:, None], other=0.0)
                xt = tl.load(x_ptrs + k0, mask=live[None, :], other=0.0)
            else:
                k_ok = offs_k < K - k0
                w = tl.load(w_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0)
                xt = tl.load(x_ptrs + k0, mask=k_ok[:, None] & live[None, :], other=0.0)
            acc = _p3b_mma(w, xt, acc)
        gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, BM]), (1, 2, 0)))
        gate = _p3b_rne(gate)
        up = _p3b_rne(up)
        inner = BETA * (gate + KAPPA * (gate * gate * gate))
        gelu = _p3b_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
        act = _p3b_rne(gelu * up).to(tl.bfloat16)
        offs_c = t * BH + tl.arange(0, BH)
        flat = token * top_k + slot
        act_ptrs = act_ptr + flat[None, :].to(tl.int64) * stride_am + offs_c[:, None]
        tl.store(act_ptrs, act, mask=(offs_c[:, None] < N) & live[None, :])


@triton.jit
def _p3b_down_kernel(act_ptr, w2_ptr, ids_ptr, weights_ptr, y_ptr, P, rows, top_k, N, K, stride_am, stride_we,
                     stride_wk, stride_ym, stride_tm, BO: tl.constexpr, NA: tl.constexpr, NB: tl.constexpr,
                     TILES: tl.constexpr, BM: tl.constexpr, STAGES: tl.constexpr, PP: tl.constexpr, EB: tl.constexpr,
                     TB: tl.constexpr, TOPK: tl.constexpr, PRE: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    # launch 3 may be scheduled once every program of this grid has started
    _p3b_launch_dependents(PDL)
    g = tl.program_id(0)
    b = tl.program_id(1)
    # topk_ids, topk_weights and w2 were written before launch 1 began: readable before the wait
    nblocks, expert, r0 = _p3b_block(ids_ptr, P, b, BM, PP, EB)
    if b < nblocks:
        offs_a = tl.arange(0, NA)
        offs_h = NA + tl.arange(0, NB)
        a_ok = offs_a < N
        h_ok = offs_h < N
        offs_b = tl.arange(0, BO)
        w_base = w2_ptr + expert.to(tl.int64) * stride_we
        o_first = g * (TILES * BO)
        offs_o0 = o_first + offs_b
        o_ok0 = offs_o0 < K
        w_rows0 = w_base + offs_o0[:, None] * stride_wk
        if PRE == 1:
            # the first tile streams while this program finds its routes and, in launch 1's tail, while it waits
            w_lo0 = tl.load(w_rows0 + offs_a[None, :], mask=o_ok0[:, None] & a_ok[None, :], other=0.0)
            w_hi0 = tl.load(w_rows0 + offs_h[None, :], mask=o_ok0[:, None] & h_ok[None, :], other=0.0)
        token, slot, live = _p3b_routes(ids_ptr, rows, top_k, expert, r0, BM, TB, TOPK)
        flat = token * top_k + slot
        routed = tl.load(weights_ptr + token.to(tl.int64) * stride_tm + slot, mask=live, other=0.0)
        a_rows = act_ptr + flat[None, :].to(tl.int64) * stride_am
        y_cols = y_ptr + flat[None, :].to(tl.int64) * stride_ym
        # launch 1 writes the activation: every read of it follows the end of launch 1
        _p3b_wait(PDL)
        at_lo = tl.load(a_rows + offs_a[:, None], mask=a_ok[:, None] & live[None, :], other=0.0)
        at_hi = tl.load(a_rows + offs_h[:, None], mask=h_ok[:, None] & live[None, :], other=0.0)
        if PRE == 1:
            acc0 = _p3b_mma(w_lo0, at_lo, tl.zeros([BO, BM], dtype=tl.float32))
            acc0 = _p3b_mma(w_hi0, at_hi, acc0)
            y0 = _p3b_rne(acc0 * routed[None, :]).to(tl.bfloat16)
            tl.store(y_cols + offs_o0[:, None], y0, mask=o_ok0[:, None] & live[None, :])
        # one step: BO whole rows of w2[expert], one contiguous run, against every activation column at once
        for tile in tl.range(PRE, TILES, num_stages=STAGES):
            offs_o = o_first + tile * BO + offs_b
            o_ok = offs_o < K
            w_rows = w_base + offs_o[:, None] * stride_wk
            w_lo = tl.load(w_rows + offs_a[None, :], mask=o_ok[:, None] & a_ok[None, :], other=0.0)
            w_hi = tl.load(w_rows + offs_h[None, :], mask=o_ok[:, None] & h_ok[None, :], other=0.0)
            acc = _p3b_mma(w_lo, at_lo, tl.zeros([BO, BM], dtype=tl.float32))
            acc = _p3b_mma(w_hi, at_hi, acc)
            y = _p3b_rne(acc * routed[None, :]).to(tl.bfloat16)
            tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])


@triton.jit
def _p3b_slot_sum_kernel(y_ptr, out_ptr, top_k, K, stride_ym, stride_om, BLOCK: tl.constexpr, PDL: tl.constexpr):
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    row = token.to(tl.int64) * top_k
    # launch 2 writes y: every read of it follows the end of launch 2
    _p3b_wait(PDL)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for slot in range(0, top_k):
        acc += tl.load(y_ptr + (row + slot) * stride_ym + offs, mask=ok, other=0.0).to(tl.float32)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _p3b_rne(acc).to(tl.bfloat16), mask=ok)


def run(inputs: dict, state, bh: int = 32, bk: int = 128, s1: int = 5, s1_big: int = 5, warps1: int = 4, bo: int = 64,
        na: int = 256, nb: int = 128, tiles2: int = 4, s2: int = 2, warps2: int = 4, bm: int = 16, bm_big: int = 16,
        split: int = 32, pre: int = 1, bc: int = 512, pdl: bool = True) -> torch.Tensor:  # fmt: skip
    x = inputs["x"]
    if x.stride(1) != 1:
        x = x.contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    ids = inputs["topk_ids"].contiguous()
    weights = inputs["topk_weights"].contiguous()
    rows, k = x.shape
    experts, n = w13.shape[0], w2.shape[2]
    top_k = ids.shape[1]
    pairs = rows * top_k
    assert rows <= TOKENS and pairs <= PAIRS, "decode batches above 64 tokens stay on stock"
    assert w13.stride(2) == 1 and w2.stride(2) == 1, "the weights' last dimension is contiguous"
    assert n <= na + nb, "launch 2 takes the whole intermediate width in one step: na + nb must cover n"
    assert w13.stride(1) * 2 * n < 2**31 and w2.stride(1) * k < 2**31, "offsets inside one expert fit int32"
    assert pre in (0, 1)
    # tiles from the batch size alone
    big = rows > split
    stages1 = s1_big if big else s1
    block = bm_big if big else bm
    bins = max(EXPERT_BINS, triton.next_power_of_2(experts))
    # padded blocks: sum over experts of cdiv(count, block) < pairs / block + experts hit, and never more than pairs
    max_blocks = min(pairs, triton.cdiv(pairs, block) + min(experts, pairs))
    use_gdc = bool(pdl) and _P3B_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p3b_launch_pdl_ready(x.device.index or 0) else {}
    topk_block = triton.next_power_of_2(top_k)
    act = torch.empty(pairs, n, dtype=torch.bfloat16, device=x.device)
    y = torch.empty(pairs, k, dtype=torch.bfloat16, device=x.device)
    out = torch.empty(rows, k, dtype=torch.bfloat16, device=x.device)
    _p3b_gate_up_kernel[(triton.cdiv(n, bh), max_blocks)](
        x, w13, ids, act, pairs, rows, top_k, n, k, x.stride(0), w13.stride(0), w13.stride(1), act.stride(0),
        BETA=GELU_BETA, KAPPA=GELU_KAPPA, BH=bh, BK=bk, BM=block, STAGES=stages1, PP=PAIRS, EB=bins, TB=TOKENS,
        TOPK=topk_block, EVEN_K=k % bk == 0, PDL=use_gdc, num_warps=warps1, num_stages=stages1,
    )  # fmt: skip
    _p3b_down_kernel[(triton.cdiv(k, bo * tiles2), max_blocks)](
        act, w2, ids, weights, y, pairs, rows, top_k, n, k, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0),
        weights.stride(0), BO=bo, NA=na, NB=nb, TILES=tiles2, BM=block, STAGES=s2, PP=PAIRS, EB=bins, TB=TOKENS,
        TOPK=topk_block, PRE=pre, PDL=use_gdc, num_warps=warps2, num_stages=s2, **dependent,
    )  # fmt: skip
    _p3b_slot_sum_kernel[(rows, triton.cdiv(k, bc))](
        y, out, top_k, k, y.stride(0), out.stride(0), BLOCK=bc, PDL=use_gdc, num_warps=4, **dependent,
    )  # fmt: skip
    return out
