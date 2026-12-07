"""moe_decode in three launches whose two gemm launches are persistent: as many programs as the sms hold at once (sm
count x programs per sm, read from the compiled kernel and capped by the config), each walking its share of the step's
work in one software-pipelined loop, so the next work item's first weight tiles load while the current item's last
tiles and epilogue run, and no program starts, ramps up or scans the ids more than once.

the work list. every program rebuilds moe_align_block_size's padded layout of the flat top-k ids in registers once
(histogram, whole 16-route blocks per expert, prefix sums; s4_swapab's fused align) and keeps the [64, top_k] id tile
in registers; per item it finds its block's expert and routes from those registers (no global load). a block holds at
most 16 routes, so every item carries the same weight bytes: an expert with 17 to 32 routes owns two blocks rather
than one long program. the schedule is a function of the ids alone, fixed before any program runs: no program waits on
another.
- gate/up, item (block, slab of BH intermediate columns), dealt round-robin: item j goes to program j mod nprog, so the
  programs' item counts differ by at most one and the slabs of one block (which share their token columns) and the two
  blocks of one heavy expert (which share their weights) run in the same round. one [2 BH, BK] tile per k step stacks
  the slab's gate rows and up rows (the mma's m side) against the [BK, 16] gathered token columns; the epilogue splits
  the fp32 accumulator, applies stock's roundings and the gelu (tanh form) and stores the bf16 activation of each
  (token, slot). tl.range(flatten=True) fuses the item loop and the k loop into one pipeline; flat: false keeps the
  two loops (each item's k loop pipelined on its own) as the control.
- down, item (block, BO hidden rows): the tiles share no sum, so program p takes the contiguous range
  [p T / nprog, (p + 1) T / nprog) of the T tiles in block order. programs differ by at most one 44 kb tile, and each
  streams consecutive rows of one or two experts. per tile: the routes' activation columns (l2) and BO whole rows of
  w2[expert] (one contiguous run, the reduction in 256 + 64 + 32 columns) in one step; the fp32 sum takes the routed
  weight and is rounded to bf16 per (token, slot).

launch 2 and launch 3 use programmatic dependent launch: a down program builds its layout while launch 1 drains and
waits (griddepcontrol.wait) before its first activation read; the slot sum waits before it reads y. launch 1 runs in
plain stream order. launch 3 sums each token's top-k slot rows in fp32 in slot order and rounds once.

triton's cpu interpreter has no grid dependency control and multiplies bf16 dot operands as raw integers: there the
griddepcontrol instructions are compiled out and the same bf16 tiles are widened to fp32 at tf32 (exact products,
fp32 sums). off the gpu the program count is small, so every program walks several items.
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "p3b-persistent-flat-pipeline"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): expert-sorted BLOCK_SIZE_M "
    "blocks, one weight tile stream per block, bf16 dot with an fp32 accumulator, the routed weight applied to the "
    "second gemm's fp32 accumulator before the bf16 store, and its SWAP_AB orientation (weight rows as the mma's m side)",
    "vLLM v0.32.0 moe_align_block_size (csrc/moe/moe_align_sum_kernels.cu): per-expert counts padded to whole blocks "
    "and laid out by a prefix sum",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu): the gelu of the gate rounded to bf16, times up, "
    "rounded to bf16; moe_sum (csrc/moe): the top-k slots of each token summed in fp32",
    "Triton tutorial 09-persistent-matmul (triton-lang/triton python/tutorials): persistent programs striding over the "
    "tile list by the program count, with tl.range(..., flatten=True) fusing the tile and k loops into one pipeline",
    "kernel swarm pass 2, s4_swapab (S4): the padded layout rebuilt in every program from a histogram of the ids "
    "(fused align), the bf16 mma compiled and the tf32-widened dot under the interpreter, the stacked [gate; up] tile",
    "kernel swarm pass 2, s5_swapscan_pdl (S5): the gate/up and down tile shapes (bo 64 full-row w2 steps against the "
    "whole reduction), the route scan in token order, the rne-on-bits rounding and gelu form, griddepcontrol "
    "launch_dependents / wait with the launch_pdl option",
    "Triton triton.language.extra.cuda gdc_wait / gdc_launch_dependents (CUDA programmatic dependent launch, PTX "
    "griddepcontrol)",
]

# keys: bh gate rows per gate/up item (2 bh is the mma's m side), bk k step, s1 gate/up stages, occ1 the most gate/up
# programs per sm, warps1; bo hidden rows per down tile, na + nb + nc >= n the down reduction's column pieces, s2 down
# stages, occ2 the most down programs per sm, warps2; flat: gate/up's item and k loops fused (true) or nested (false);
# bc slot-sum width; pdl: programmatic dependent launch for launches 2 and 3. s1_big / occ1_big replace s1 / occ1 when
# m > split (shapes only). sm_90 builds with the real 16-divisibility: gate/up flat 104 kb and 206 registers at s1 5,
# 64 kb and 161 registers at s1 3 (3 per sm); down 112 kb and 118 registers (2 per sm). run() lowers occ to what the
# compiled kernel allows.
CONFIGS: list[dict] = [
    {"bh": 32, "bk": 128, "s1": 5, "occ1": 2, "s1_big": 5, "occ1_big": 2, "warps1": 4, "bo": 64, "na": 256, "nb": 64,
     "nc": 32, "s2": 2, "occ2": 2, "warps2": 4, "split": 32, "flat": True, "bc": 512, "pdl": True},
    {"bh": 32, "bk": 128, "s1": 3, "occ1": 3, "s1_big": 3, "occ1_big": 3, "warps1": 4, "bo": 64, "na": 256, "nb": 64,
     "nc": 32, "s2": 2, "occ2": 2, "warps2": 4, "split": 32, "flat": True, "bc": 512, "pdl": True},
    {"bh": 32, "bk": 128, "s1": 5, "occ1": 2, "s1_big": 5, "occ1_big": 2, "warps1": 4, "bo": 64, "na": 256, "nb": 64,
     "nc": 32, "s2": 2, "occ2": 2, "warps2": 4, "split": 32, "flat": False, "bc": 512, "pdl": True},
    {"bh": 32, "bk": 128, "s1": 5, "occ1": 2, "s1_big": 3, "occ1_big": 3, "warps1": 4, "bo": 64, "na": 256, "nb": 64,
     "nc": 32, "s2": 2, "occ2": 2, "warps2": 4, "split": 32, "flat": True, "bc": 512, "pdl": True},
    {"bh": 32, "bk": 128, "s1": 4, "occ1": 2, "s1_big": 4, "occ1_big": 2, "warps1": 4, "bo": 64, "na": 256, "nb": 64,
     "nc": 32, "s2": 2, "occ2": 2, "warps2": 4, "split": 32, "flat": True, "bc": 256, "pdl": True},
    {"bh": 32, "bk": 128, "s1": 3, "occ1": 3, "s1_big": 5, "occ1_big": 2, "warps1": 4, "bo": 64, "na": 256, "nb": 64,
     "nc": 32, "s2": 2, "occ2": 2, "warps2": 4, "split": 32, "flat": True, "bc": 512, "pdl": True},
]  # fmt: skip

# sqrt(2 / pi) (stock: M_SQRT2 * M_2_SQRTPI * 0.5f) and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# routes per block (the mma's n side), tokens one route scan covers, flat ids one histogram load covers (m <= 64)
BLOCK_ROUTES = 16
TOKENS = 64
PAIRS = 512
# narrowest expert histogram: one width for every e <= 128, so one compiled specialization serves them
EXPERT_BINS = 128
# programs per program-per-sm unit off the gpu: few, so the interpreter walks several items per program
CPU_UNITS = 3
# programs per sm each compiled specialization can keep resident (ints, filled by _p3p_resident)
_P3P_RESIDENT: dict = {}
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers and which has no grid
# dependency control
_P3P_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
# the installed triton exposes the griddepcontrol instructions
_P3P_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p3p_launch_pdl_ready(device_index: int) -> bool:
    """the installed triton takes the launch_pdl option and the gpu has grid dependency control (sm_90 and up)."""
    if _P3P_INTERPRETED.value or not _P3P_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@functools.lru_cache(maxsize=None)
def _p3p_sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@triton.jit
def _p3p_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P3P_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p3p_wait(PDL: tl.constexpr):
    if PDL:
        if not _P3P_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p3p_rne(v):
    """fp32 to the nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p3p_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a and b: exact products, fp32 sums."""
    if _P3P_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p3p_layout(ids_ptr, P, BM: tl.constexpr, PP: tl.constexpr, EB: tl.constexpr):
    """moe_align_block_size's padded layout of the flat ids: blocks per expert, their running ends, the block count."""
    offs_p = tl.arange(0, PP)
    p_ok = offs_p < P
    ids = tl.load(ids_ptr + offs_p, mask=p_ok, other=0)
    counts = tl.histogram(ids, EB, mask=p_ok)
    blocks = (counts + (BM - 1)) // BM
    return blocks, tl.cumsum(blocks, axis=0), tl.sum(blocks, axis=0)


@triton.jit
def _p3p_ids_tile(ids_ptr, rows, top_k, TB: tl.constexpr, TOPK: tl.constexpr):
    """the [TB, TOPK] top-k id tile, -1 past the rows and the top-k."""
    offs_t = tl.arange(0, TB)
    slots = tl.arange(0, TOPK)
    ok = (offs_t[:, None] < rows) & (slots[None, :] < top_k)
    return tl.load(ids_ptr + offs_t[:, None] * top_k + slots[None, :], mask=ok, other=-1)


@triton.jit
def _p3p_block_routes(blocks, ends, ids, b, BM: tl.constexpr, EB: tl.constexpr, TB: tl.constexpr,
                      TOPK: tl.constexpr):  # fmt: skip
    """block b's expert, and its routes (ranks (b - first block) * BM .. + BM - 1 among the expert's routes in token
    order) as token, slot and which columns hold a route. a row's top-k ids are distinct, so a token routes to an
    expert at most once."""
    expert = tl.sum((ends <= b).to(tl.int32), axis=0)
    first = tl.sum(tl.where(tl.arange(0, EB) == expert, ends - blocks, 0), axis=0)
    want = (b - first) * BM + tl.arange(0, BM)
    slots = tl.arange(0, TOPK)
    offs_t = tl.arange(0, TB)
    eq = (ids == expert).to(tl.int32)
    hit = tl.sum(eq, axis=1)
    hit_slot = tl.sum(eq * slots[None, :], axis=1)
    rank = tl.cumsum(hit, axis=0) - 1
    pick = (hit[None, :] > 0) & (rank[None, :] == want[:, None])
    token = tl.sum(tl.where(pick, offs_t[None, :], 0), axis=1)
    slot = tl.sum(tl.where(pick, hit_slot[None, :], 0), axis=1)
    found = tl.sum(pick.to(tl.int32), axis=1)
    return expert, token, slot, found > 0


@triton.jit
def _p3p_gate_up_kernel(x_ptr, w13_ptr, ids_ptr, act_ptr, P, rows, top_k, N, K, stride_xm, stride_we, stride_wn,
                        stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr,
                        BM: tl.constexpr, STAGES: tl.constexpr, PP: tl.constexpr, EB: tl.constexpr, TB: tl.constexpr,
                        TOPK: tl.constexpr, EVEN_K: tl.constexpr, FLAT: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    # launch 2 may be scheduled once every program of this grid has started
    _p3p_launch_dependents(PDL)
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    blocks, ends, nblocks = _p3p_layout(ids_ptr, P, BM, PP, EB)
    ids = _p3p_ids_tile(ids_ptr, rows, top_k, TB, TOPK)
    slabs = tl.cdiv(N, BH)
    offs_r = tl.arange(0, 2 * BH)
    offs_k = tl.arange(0, BK)
    for item in tl.range(pid, nblocks * slabs, nprog, num_stages=STAGES, flatten=FLAT):
        b = item // slabs
        t = item - b * slabs
        expert, token, slot, live = _p3p_block_routes(blocks, ends, ids, b, BM, EB, TB, TOPK)
        # stacked weight rows: [0, BH) are gate rows t*BH + i, [BH, 2BH) the matching up rows N + t*BH + i
        col = t * BH + (offs_r % BH)
        row = tl.where(offs_r < BH, col, col + N)
        r_ok = col < N
        # the expert's base in int64; offsets inside one expert (< 2n * k, asserted on the host) stay int32
        w_ptrs = (w13_ptr + expert.to(tl.int64) * stride_we) + (row[:, None] * stride_wn + offs_k[None, :])
        x_ptrs = x_ptr + token[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
        acc = tl.zeros([2 * BH, BM], dtype=tl.float32)
        for k0 in range(0, K, BK):
            if EVEN_K:
                w = tl.load(w_ptrs + k0, mask=r_ok[:, None], other=0.0)
                xt = tl.load(x_ptrs + k0, mask=live[None, :], other=0.0)
            else:
                k_ok = offs_k < K - k0
                w = tl.load(w_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0)
                xt = tl.load(x_ptrs + k0, mask=k_ok[:, None] & live[None, :], other=0.0)
            acc = _p3p_mma(w, xt, acc)
        gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, BM]), (1, 2, 0)))
        gate = _p3p_rne(gate)
        up = _p3p_rne(up)
        inner = BETA * (gate + KAPPA * (gate * gate * gate))
        gelu = _p3p_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
        act = _p3p_rne(gelu * up).to(tl.bfloat16)
        offs_c = t * BH + tl.arange(0, BH)
        flat = token * top_k + slot
        act_ptrs = act_ptr + flat[None, :].to(tl.int64) * stride_am + offs_c[:, None]
        tl.store(act_ptrs, act, mask=(offs_c[:, None] < N) & live[None, :])


@triton.jit
def _p3p_down_kernel(act_ptr, w2_ptr, ids_ptr, weights_ptr, y_ptr, P, rows, top_k, N, K, stride_am, stride_we,
                     stride_wk, stride_ym, stride_tm, BO: tl.constexpr, NA: tl.constexpr, NB: tl.constexpr,
                     NC: tl.constexpr, BM: tl.constexpr, STAGES: tl.constexpr, PP: tl.constexpr, EB: tl.constexpr,
                     TB: tl.constexpr, TOPK: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    # launch 3 may be scheduled once every program of this grid has started
    _p3p_launch_dependents(PDL)
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    # topk_ids were written before launch 1 began: the layout is built while launch 1 drains
    blocks, ends, nblocks = _p3p_layout(ids_ptr, P, BM, PP, EB)
    ids = _p3p_ids_tile(ids_ptr, rows, top_k, TB, TOPK)
    # the down gemm's work is (block, BO hidden rows) tiles with no sum across tiles: program p takes the contiguous
    # range [p T / nprog, (p + 1) T / nprog) of the T tiles in block order, so programs differ by at most one tile and
    # each streams consecutive rows of one or two experts
    per_block = tl.cdiv(K, BO)
    total = nblocks * per_block
    start = (pid * total) // nprog
    stop = ((pid + 1) * total) // nprog
    # the reduction in three column pieces, [0, NA), [NA, NA + NB), [NA + NB, NA + NB + NC): 256 + 64 + 32 is n = 352
    # with no masked column, so a stage holds BO x 352 weights rather than BO x 384
    offs_a = tl.arange(0, NA)
    offs_h = NA + tl.arange(0, NB)
    offs_c = NA + NB + tl.arange(0, NC)
    a_ok = offs_a < N
    h_ok = offs_h < N
    c_ok = offs_c < N
    offs_b = tl.arange(0, BO)
    # launch 1 writes the activation: every read of it follows the end of launch 1
    _p3p_wait(PDL)
    for i in tl.range(start, stop, num_stages=STAGES):
        b = i // per_block
        offs_o = (i - b * per_block) * BO + offs_b
        o_ok = offs_o < K
        expert, token, slot, live = _p3p_block_routes(blocks, ends, ids, b, BM, EB, TB, TOPK)
        flat = token * top_k + slot
        routed = tl.load(weights_ptr + token.to(tl.int64) * stride_tm + slot, mask=live, other=0.0)
        # the block's activation columns (l2) and BO whole rows of w2[expert], one contiguous run
        a_rows = act_ptr + flat[None, :].to(tl.int64) * stride_am
        at_lo = tl.load(a_rows + offs_a[:, None], mask=a_ok[:, None] & live[None, :], other=0.0)
        at_hi = tl.load(a_rows + offs_h[:, None], mask=h_ok[:, None] & live[None, :], other=0.0)
        at_c = tl.load(a_rows + offs_c[:, None], mask=c_ok[:, None] & live[None, :], other=0.0)
        w_rows = (w2_ptr + expert.to(tl.int64) * stride_we) + offs_o[:, None] * stride_wk
        w_lo = tl.load(w_rows + offs_a[None, :], mask=o_ok[:, None] & a_ok[None, :], other=0.0)
        w_hi = tl.load(w_rows + offs_h[None, :], mask=o_ok[:, None] & h_ok[None, :], other=0.0)
        w_c = tl.load(w_rows + offs_c[None, :], mask=o_ok[:, None] & c_ok[None, :], other=0.0)
        acc = _p3p_mma(w_lo, at_lo, tl.zeros([BO, BM], dtype=tl.float32))
        acc = _p3p_mma(w_hi, at_hi, acc)
        acc = _p3p_mma(w_c, at_c, acc)
        y = _p3p_rne(acc * routed[None, :]).to(tl.bfloat16)
        y_ptrs = y_ptr + flat[None, :].to(tl.int64) * stride_ym + offs_o[:, None]
        tl.store(y_ptrs, y, mask=o_ok[:, None] & live[None, :])


@triton.jit
def _p3p_slot_sum_kernel(y_ptr, out_ptr, top_k, K, stride_ym, stride_om, BLOCK: tl.constexpr, PDL: tl.constexpr):
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    row = token.to(tl.int64) * top_k
    # launch 2 writes y: every read of it follows the end of launch 2
    _p3p_wait(PDL)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for slot in range(0, top_k):
        acc += tl.load(y_ptr + (row + slot) * stride_ym + offs, mask=ok, other=0.0).to(tl.float32)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _p3p_rne(acc).to(tl.bfloat16), mask=ok)


def _p3p_resident(kernel, args: tuple, options: dict, cap: int, device_index: int) -> int:
    """how many programs of this compiled specialization one sm holds at once (shared memory with the 1 kb each block
    reserves, registers, threads), at most cap. it is read from the binary the installed toolchain built, so a build
    that comes out larger gets fewer persistent programs rather than programs that wait for a second wave; with no
    binary to read it is cap. cached per specialization (ints only)."""
    ints = tuple((a == 1, a % 16 == 0) for a in args if isinstance(a, int) and not isinstance(a, bool))
    aligned = tuple(a.data_ptr() % 16 == 0 for a in args if torch.is_tensor(a))
    key = (getattr(kernel, "__name__", repr(kernel)), device_index, ints, aligned, tuple(sorted(options.items())), cap)
    if key not in _P3P_RESIDENT:
        resident = cap
        try:
            compiled = kernel.warmup(*args, grid=(1,), **options)
            compiled._init_handles()
            props = torch.cuda.get_device_properties(device_index)
            warps = compiled.metadata.num_warps
            limits = [cap, getattr(props, "max_threads_per_multi_processor", 2048) // (32 * warps),
                      getattr(props, "shared_memory_per_multiprocessor", 233472) // (compiled.metadata.shared + 1024)]
            if compiled.n_regs > 0:
                per_warp = -(-compiled.n_regs * 32 // 256) * 256
                limits.append(getattr(props, "regs_per_multiprocessor", 65536) // (per_warp * warps))
            resident = max(1, min(limits))
        except Exception:
            resident = cap
        _P3P_RESIDENT[key] = resident
    return _P3P_RESIDENT[key]


def run(inputs: dict, state, bh: int = 32, bk: int = 128, s1: int = 5, occ1: int = 2, s1_big: int = 5,
        occ1_big: int = 2, warps1: int = 4, bo: int = 64, na: int = 256, nb: int = 64, nc: int = 32, s2: int = 2,
        occ2: int = 2, warps2: int = 4, split: int = 32, flat: bool = True, bc: int = 512,
        pdl: bool = True) -> torch.Tensor:  # fmt: skip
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
    assert n <= na + nb + nc, "the down gemm takes the whole intermediate width in one step: na + nb + nc must cover n"
    assert w13.stride(1) * 2 * n < 2**31 and w2.stride(1) * k < 2**31, "offsets inside one expert fit int32"
    # tiles from the batch size; program counts from the device and the compiled kernels
    big = rows > split
    stages1, per_sm1 = (s1_big, occ1_big) if big else (s1, occ1)
    device_index = x.device.index or 0
    units = _p3p_sm_count(device_index) if x.is_cuda else CPU_UNITS
    bins = max(EXPERT_BINS, triton.next_power_of_2(experts))
    # padded blocks: sum over experts of cdiv(count, 16) < pairs / 16 + experts hit, and never more than the pairs
    max_blocks = min(pairs, triton.cdiv(pairs, BLOCK_ROUTES) + min(experts, pairs))
    use_gdc = bool(pdl) and _P3P_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p3p_launch_pdl_ready(device_index) else {}
    topk_block = triton.next_power_of_2(top_k)
    act = torch.empty(pairs, n, dtype=torch.bfloat16, device=x.device)
    y = torch.empty(pairs, k, dtype=torch.bfloat16, device=x.device)
    out = torch.empty(rows, k, dtype=torch.bfloat16, device=x.device)
    args1 = (x, w13, ids, act, pairs, rows, top_k, n, k, x.stride(0), w13.stride(0), w13.stride(1), act.stride(0))
    options1 = dict(BETA=GELU_BETA, KAPPA=GELU_KAPPA, BH=bh, BK=bk, BM=BLOCK_ROUTES, STAGES=stages1, PP=PAIRS, EB=bins,
                    TB=TOKENS, TOPK=topk_block, EVEN_K=k % bk == 0, FLAT=bool(flat), PDL=use_gdc, num_warps=warps1,
                    num_stages=stages1)  # fmt: skip
    args2 = (act, w2, ids, weights, y, pairs, rows, top_k, n, k, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0),
             weights.stride(0))  # fmt: skip
    options2 = dict(BO=bo, NA=na, NB=nb, NC=nc, BM=BLOCK_ROUTES, STAGES=s2, PP=PAIRS, EB=bins, TB=TOKENS,
                    TOPK=topk_block, PDL=use_gdc, num_warps=warps2, num_stages=s2, **dependent)  # fmt: skip
    if x.is_cuda:
        per_sm1 = _p3p_resident(_p3p_gate_up_kernel, args1, options1, per_sm1, device_index)
        occ2 = _p3p_resident(_p3p_down_kernel, args2, options2, occ2, device_index)
    programs1 = min(max_blocks * triton.cdiv(n, bh), units * per_sm1)
    programs2 = min(max_blocks * triton.cdiv(k, bo), units * occ2)
    _p3p_gate_up_kernel[(programs1,)](*args1, **options1)
    _p3p_down_kernel[(programs2,)](*args2, **options2)
    _p3p_slot_sum_kernel[(rows, triton.cdiv(k, bc))](
        y, out, top_k, k, y.stride(0), out.stride(0), BLOCK=bc, PDL=use_gdc, num_warps=4, **dependent,
    )  # fmt: skip
    return out
