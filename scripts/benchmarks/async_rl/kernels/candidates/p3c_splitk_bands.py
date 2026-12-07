"""dense_mlp in three launches (split-k gate/up, fixed-order combine with the activation, down) with token tiles picked
from m, the combine's split sums loaded all at once, and w2's hbm stream moved out of the gate/up launch's window.

out [m, k] = w2 @ (gelu_tanh(w13[:n] @ x) * (w13[n:] @ x)) at decode m (1 to 64), k = 2816 and n = 1056 per rank.

this is d2_splitk3's three-launch split-k design (kernel swarm pass 2) with four changes:
1. token tiles from m: BT = 16 at m <= 16, 32 up to big_from - 1, 64 from big_from (33 by default). at m = 64 one token
   tile replaces two: launch 1 runs 132 programs instead of 264 (w13 and x stream through l2 once, not w13 twice), and
   launch 3 runs 88 programs instead of 176 (w2 read once). launch 3's pipeline depth at BT = 64 is s3_big, so its
   shared memory stays beside launch 1's on one sm, and its output columns per program bo_big.
2. launch 2's split count is a constexpr and its split loop is unrolled: the 2 S partial loads of a program are issued
   together, one l2 round trip, where a runtime loop waits for each load before the next.
3. where w2 comes from hbm (pf): 2, each launch-3 program asks l2 for its own rows before its griddepcontrol.wait (d2's
   way: under launch 1's stream when launch 3's programs are resident during launch 1); 3, each launch-1 program asks
   for a 1 / (slabs S) share of w2 after its k loop, under launch 1's tail; 4, each launch-2 program asks for a share of
   w2 right after its wait, so the w2 stream starts when launch 1 ends and runs under launch 2 and the launch 2 -> 3
   gap; 0, no prefetch. measured in pass 2 (round-pass-2d.json), prefetching w2 at launch 1's start cost about 1.5 us a
   call against no prefetch at all (d2_splitk3 configs 1 and 5): launch 1 is bound by hbm, and w2's 5.9 mb in its window
   lengthens it.
4. late (launch 2's griddepcontrol.launch_dependents after its wait, not at its start): launch 3's programs then take
   their slots only once launch 1 has ended, so with pf = 2 their w2 prefetch runs after launch 1's stream.

launch 1, grid (cdiv(n, BH), S, cdiv(m, BT)): program (p, s) stacks gate rows [p BH, p BH + BH) and the matching up rows
into one [2 BH, BK] tile, streams it over the k blocks [s B, s B + B) (B = cdiv(cdiv(k, BK), S)) for all BT tokens
(weight rows on the mma's wide side, swap-ab) and stores the fp32 sums as partial s, part [S, m, 2n].
launch 2, grid (cdiv(n, BA), m): adds the S partials of each gate and up value in split order in fp32, then stock's
roundings and the activation; writes the bf16 activation [m, n].
launch 3, grid (cdiv(k, BO), cdiv(m, BT)): program o streams w2 rows [o BO, o BO + BO) over n against the activation
and stores its bf16 output columns once.
every sum has one fixed order; no atomics; kernel boundaries order the partials and the activation before their reads.

pdl: launch 1 and (early) launch 2 call griddepcontrol.launch_dependents at their start; launches 2 and 3 carry the
programmatic-serialization attribute and call griddepcontrol.wait before their first read of what the launch before them
writes and before any write. the wait returns once that launch has completed and its writes are visible. a dependent
program takes a slot only after every program of the launch before it has called launch_dependents or exited, so no
waiting program holds a slot a running launch needs. a call's first launch never carries the attribute.

roundings follow stock (F.linear, gelu_tanh_and_mul, F.linear): gate and up are fp32 sums rounded to bf16 (cublas's
store; the k splits group the same fp32 products differently, as cublas's own split-k does); the gelu (tanh form) of the
bf16 gate is rounded to bf16, multiplied by up in fp32 and rounded to bf16 (csrc/activation_kernels.cu); the down product
is an fp32 sum rounded to bf16 once. every rounding is round-to-nearest-even on the fp32 bits. the gelu is
g / (1 + exp(-2 u)), u = sqrt(2 / pi) (g + 0.044715 g^3): 0.5 g (1 + tanh(u)) in real arithmetic.

products: compiled, tl.dot takes the bf16 tiles as loaded (bf16 mma, fp32 accumulator). triton's cpu interpreter
multiplies bf16 dot operands as raw 16-bit integers, so under the interpreter only the tiles are widened to fp32 and
multiplied at tf32, where a bf16 value enters unchanged. the interpreter has no prefetch or grid dependency control, so
neither is emitted there; harness.py's sm_90 compile check builds both.
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "dense_mlp"
NAME = "p3c-split-k-m-bands-w2-gap"
BUILDS_ON = [
    "kernel swarm pass 2, candidates/d2_splitk3.py (D2): the three-launch split-k dense mlp this file copies (stacked "
    "gate/up tile, fp32 partials summed in split order with the activation in launch 2, swap-ab down, w2 prefetch "
    "into l2, within-call pdl) and its round-pass-2d timings",
    "vLLM v0.32.0 Gemma4MLP decode path: MergedColumnParallelLinear gate_up (F.linear, cuBLASLt: fp32 accumulation, "
    "one bf16 store), GeluAndMul(approximate='tanh') (csrc/activation_kernels.cu gelu_tanh_and_mul: the gelu of the "
    "gate rounded to bf16, times up, rounded to bf16), down F.linear",
    "split-K GEMM with fp32 partials and a separate fixed-order reduction (CUTLASS parallel split-K, NVIDIA; cuBLAS's "
    "split-k for skinny gemms); kernel swarm pass 1, candidates/s2_splitk.py (S2)",
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): the swap-ab orientation (weight "
    "rows on the mma's m side) and the weight stream with fp32 accumulation",
    "kernel swarm pass 2, candidates/s4_swapab.py (S4) and s5_swapscan.py (S5): the bf16 mma compiled and the "
    "tf32-widened dot under the interpreter only (TRITON_INTERPRET switch)",
    "kernel swarm pass 2, candidates/s5_swapscan_pdl.py (S5): triton.language.extra.cuda gdc_launch_dependents / "
    "gdc_wait with the launch_pdl launch option (CUDA programmatic dependent launch) and its readiness probe",
    "kernel swarm pass 1, candidates/s5_nosort_stream.py (S5): the rne-on-bits rounding and the g / (1 + exp(-2u)) "
    "form of the tanh gelu",
    "PTX ISA prefetch.global.L2 and griddepcontrol (NVIDIA), CUDA programming guide: programmatic dependent launch",
    "Triton tutorial 03-matrix-multiplication: the pipelined k loop of masked tile loads into tl.dot",
]

# CONFIGS[0] is the first timed. bh: intermediate columns per launch-1 program (2 bh weight rows); bk: launch-1 k step;
# split: k splits S; s1: launch-1 pipeline depth; ba / ba_small: activation columns per launch-2 program (ba_small at
# m <= 16, so launch 2 keeps about a hundred programs to spread a pf = 4 prefetch over); bo / bo_big: output columns per
# launch-3 program at BT <= 32 / at BT = 64; br: launch-3 step over n; s3 / s3_big: launch-3 depth at BT <= 32 / at
# BT = 64; big_from: the m from which one 64-token tile is used; pf: where w2 is prefetched (0 none, 2 launch 3 before
# its wait, 3 launch 1 after its k loop, 4 launch 2 after its wait); late: launch 2 releases launch 3 after its wait;
# pdl: launches 2 and 3 with programmatic dependent launch
CONFIGS: list[dict] = [
    # w2's stream starts when launch 1 ends, issued by launch 2's programs right after their wait
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "bo": 32, "bo_big": 32,
     "br": 128, "s3": 6, "s3_big": 4, "warps3": 4, "big_from": 33, "pf": 4, "late": False, "pdl": True},
    # w2's stream starts as each launch-1 program finishes its k loop, under launch 1's tail
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "bo": 32, "bo_big": 32,
     "br": 128, "s3": 6, "s3_big": 4, "warps3": 4, "big_from": 33, "pf": 3, "late": False, "pdl": True},
    # launch 3's programs take slots after launch 1 ends and prefetch their own rows then
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "bo": 32, "bo_big": 32,
     "br": 128, "s3": 6, "s3_big": 4, "warps3": 4, "big_from": 33, "pf": 2, "late": True, "pdl": True},
    # d2_splitk3's measured best (its config 3: w2 prefetched under launch 1) with only changes 1 and 2
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "bo": 32, "bo_big": 32,
     "br": 128, "s3": 6, "s3_big": 4, "warps3": 4, "big_from": 33, "pf": 2, "late": False, "pdl": True},
    # config 0 with one 64-token tile from m = 17: at m = 30 / 32 the mma runs 64 token columns for 30 / 32 tokens
    # (masked x rows are never fetched); at m = 64 it repeats config 0 (the spread); under the check's m = 31 fixture
    # this compiles the BT = 64 kernels
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "bo": 32, "bo_big": 32,
     "br": 128, "s3": 6, "s3_big": 4, "warps3": 4, "big_from": 17, "pf": 4, "late": False, "pdl": True},
    # config 4 with 64 output columns a launch-3 program at BT = 64: 44 programs read the activation (135 kb at m = 64)
    # half as often, 5.9 mb of l2 reads where 88 programs make 11.9 mb, at twice the bytes per program; depth 3 keeps
    # its 96 kb of shared memory beside launch 1's 96 kb
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "bo": 32, "bo_big": 64,
     "br": 128, "s3": 6, "s3_big": 3, "warps3": 4, "big_from": 17, "pf": 4, "late": False, "pdl": True},
]  # fmt: skip

# sqrt(2 / pi) (stock: M_SQRT2 * M_2_SQRTPI * 0.5f) and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# prefetches issued per program per loop step (one per 128-byte line, 64 bf16 values)
PREFETCH_BLOCK = 128
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers and which has no prefetch or
# grid dependency control
_P3B_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
# the installed triton exposes the griddepcontrol instructions
_P3B_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p3b_pdl_ready(device_index: int) -> bool:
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
def _p3b_prefetch_l2(base_ptr, start, count, BLOCK: tl.constexpr):
    """ask l2 for the bf16 values [start, start + count) of a weight: one prefetch every 64 values (128 bytes), the last
    address clamped inside the range. a hint only: nothing waits on it and no value depends on it."""
    if not _P3B_INTERPRETED:
        for e0 in range(0, count, 64 * BLOCK):
            offs = tl.minimum(e0 + tl.arange(0, BLOCK) * 64, count - 1)
            ptrs = base_ptr + (start + offs)
            tl.inline_asm_elementwise(
                "prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;", "=r,l", [ptrs], dtype=tl.int32, is_pure=False, pack=1
            )


@triton.jit
def _p3b_gate_up_split_kernel(x_ptr, w13_ptr, w2_ptr, part_ptr, M, N, K, S, blocks, stride_xm, stride_wn, pf_share,
                              pf_total, BH: tl.constexpr, BK: tl.constexpr, BT: tl.constexpr, STAGES: tl.constexpr,
                              PF: tl.constexpr, PF_BLOCK: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    # launch 2 may take its slots once every program of this grid has started; it waits for this grid's end
    _p3b_launch_dependents(PDL)
    pid = tl.program_id(0)
    s = tl.program_id(1)
    tid = tl.program_id(2)
    # stacked weight rows: [0, BH) are gate rows pid * BH + i, [BH, 2 BH) the matching up rows N + pid * BH + i; a
    # partial keeps the row's index, so part[s, t, :N] holds gate sums and part[s, t, N:] up sums
    offs_r = tl.arange(0, 2 * BH)
    col = pid * BH + (offs_r % BH)
    row = tl.where(offs_r < BH, col, col + N)
    r_ok = col < N
    offs_k = tl.arange(0, BK)
    offs_t = tid * BT + tl.arange(0, BT)
    t_ok = offs_t < M
    # offsets fit int32: 2n * k, m * k and S * m * 2n are below 2**31 (asserted on the host)
    w_ptrs = w13_ptr + row[:, None] * stride_wn + offs_k[None, :]
    x_ptrs = x_ptr + offs_t[None, :] * stride_xm + offs_k[:, None]
    # this split's k range: blocks [s * blocks, (s + 1) * blocks) of BK, cut at K; a split past K adds nothing and
    # stores zeros
    k_lo = s * blocks * BK
    k_hi = tl.minimum(k_lo + blocks * BK, K)
    acc = tl.zeros([2 * BH, BT], dtype=tl.float32)
    for k0 in tl.range(k_lo, k_hi, BK, num_stages=STAGES):
        k_ok = offs_k < K - k0
        w = tl.load(w_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0, eviction_policy="evict_first")
        xt = tl.load(x_ptrs + k0, mask=k_ok[:, None] & t_ok[None, :], other=0.0)
        acc = _p3b_mma(w, xt, acc)
    p_ptrs = part_ptr + (s * M + offs_t[None, :]) * (2 * N) + row[:, None]
    tl.store(p_ptrs, acc, mask=r_ok[:, None] & t_ok[None, :])
    if PF == 3:
        if tid == 0:
            # share pid * S + s of w2, asked for once this program's w13 stream is done
            pf_start = (pid * S + s) * pf_share
            _p3b_prefetch_l2(w2_ptr, pf_start, tl.minimum(pf_share, pf_total - pf_start), PF_BLOCK)


@triton.jit
def _p3b_act_kernel(part_ptr, act_ptr, w2_ptr, M, N, stride_am, pf_share, pf_total, S: tl.constexpr,
                    BETA: tl.constexpr, KAPPA: tl.constexpr, BA: tl.constexpr, PF: tl.constexpr,
                    PF_BLOCK: tl.constexpr, LATE: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    if not LATE:
        # launch 3 may take its slots once every program of this grid has started
        _p3b_launch_dependents(PDL)
    q = tl.program_id(0)
    t = tl.program_id(1)
    offs = q * BA + tl.arange(0, BA)
    ok = offs < N
    # launch 1 writes the partials: every read of them, and every write here, follows the end of launch 1
    _p3b_wait(PDL)
    if LATE:
        # launch 3 takes its slots only after launch 1 has ended
        _p3b_launch_dependents(PDL)
    # the S partials of each value, loaded together (S is a constexpr, the loop unrolled), summed in split order
    base = part_ptr + t * (2 * N)
    gate = tl.load(base + offs, mask=ok, other=0.0)
    up = tl.load(base + N + offs, mask=ok, other=0.0)
    for s in tl.static_range(1, S):
        gate += tl.load(base + s * M * (2 * N) + offs, mask=ok, other=0.0)
        up += tl.load(base + s * M * (2 * N) + N + offs, mask=ok, other=0.0)
    if PF == 4:
        # share t * cdiv(N, BA) + q of w2: its hbm stream starts once launch 1 has ended
        pf_start = (t * tl.num_programs(0) + q) * pf_share
        _p3b_prefetch_l2(w2_ptr, pf_start, tl.minimum(pf_share, pf_total - pf_start), PF_BLOCK)
    gate = _p3b_rne(gate)
    up = _p3b_rne(up)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _p3b_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _p3b_rne(gelu * up).to(tl.bfloat16)
    tl.store(act_ptr + t * stride_am + offs, act, mask=ok)


@triton.jit
def _p3b_down_kernel(act_ptr, w2_ptr, out_ptr, M, N, K, stride_am, stride_wk, stride_om, BO: tl.constexpr,
                     BR: tl.constexpr, BT: tl.constexpr, STAGES: tl.constexpr, PF: tl.constexpr,
                     PF_BLOCK: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    pid = tl.program_id(0)
    tid = tl.program_id(1)
    offs_o = pid * BO + tl.arange(0, BO)
    o_ok = offs_o < K
    if PF == 2:
        if tid == 0:
            # this program's own w2 rows [pid * BO, pid * BO + BO), contiguous in the contiguous w2 (row stride N)
            pf_start = pid * BO * N
            _p3b_prefetch_l2(w2_ptr, pf_start, tl.minimum(BO, K - pid * BO) * N, PF_BLOCK)
    offs_r = tl.arange(0, BR)
    offs_t = tid * BT + tl.arange(0, BT)
    t_ok = offs_t < M
    w_ptrs = w2_ptr + offs_o[:, None] * stride_wk + offs_r[None, :]
    a_ptrs = act_ptr + offs_t[None, :] * stride_am + offs_r[:, None]
    # launch 2 writes the activation: every read of it, and every write here, follows the end of launch 2
    _p3b_wait(PDL)
    acc = tl.zeros([BO, BT], dtype=tl.float32)
    for n0 in tl.range(0, N, BR, num_stages=STAGES):
        r_ok = offs_r < N - n0
        w = tl.load(w_ptrs + n0, mask=o_ok[:, None] & r_ok[None, :], other=0.0, eviction_policy="evict_first")
        a = tl.load(a_ptrs + n0, mask=r_ok[:, None] & t_ok[None, :], other=0.0)
        acc = _p3b_mma(w, a, acc)
    out = _p3b_rne(acc).to(tl.bfloat16)
    tl.store(out_ptr + offs_t[None, :] * stride_om + offs_o[:, None], out, mask=o_ok[:, None] & t_ok[None, :])


def token_tile(m: int, big_from: int) -> int:
    """tokens per program from the batch: 16 up to 16 tokens, 32 below big_from, 64 from big_from."""
    if m <= 16:
        return 16
    return 32 if m < big_from else 64


def run(inputs: dict, state, bh: int = 32, bk: int = 64, split: int = 4, s1: int = 6, warps1: int = 4, ba: int = 256,
        ba_small: int = 64, bo: int = 32, bo_big: int = 32, br: int = 128, s3: int = 6, s3_big: int = 4,
        warps3: int = 4, big_from: int = 33, pf: int = 4, late: bool = False, pdl: bool = True) -> torch.Tensor:  # fmt: skip
    x = inputs["x"]
    if x.stride(1) != 1:
        x = x.contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    m, k = x.shape
    n = w2.shape[1]
    assert w13.shape == (2 * n, k) and w2.shape == (k, n), "w13 [2n, k], w2 [k, n]"
    assert w13.stride(1) == 1 and w2.stride(1) == 1, "the weights' last dimension is contiguous"
    blocks_total = triton.cdiv(k, bk)
    s = max(1, min(split, blocks_total))
    blocks = triton.cdiv(blocks_total, s)
    assert 2 * n * w13.stride(0) < 2**31 and k * w2.stride(0) < 2**31, "int32 weight offsets"
    assert m * max(k, n) < 2**31 and s * m * 2 * n < 2**31, "int32 activation and partial offsets"
    # the prefetch walks w2 as one contiguous run of k * n values; another layout runs without it
    pf = pf if w2.is_contiguous() else 0
    # the instructions are compiled whenever the installed triton has them; the launch attribute only on a gpu that
    # takes it, and never on the call's first launch
    use_gdc = bool(pdl) and _P3B_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p3b_pdl_ready(x.device.index or 0) else {}
    bt = token_tile(m, big_from)
    act_cols = ba_small if m <= 16 else ba
    stages3 = s3_big if bt > 32 else s3
    out_cols = bo_big if bt > 32 else bo
    slabs = triton.cdiv(n, bh)
    token_tiles = triton.cdiv(m, bt)
    act_grid = (triton.cdiv(n, act_cols), m)
    total = w2.numel()
    lines = triton.cdiv(total, 64)
    share1 = triton.cdiv(lines, slabs * s) * 64
    share2 = triton.cdiv(lines, act_grid[0] * act_grid[1]) * 64
    part = torch.empty((s, m, 2 * n), dtype=torch.float32, device=x.device)
    act = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((m, k), dtype=torch.bfloat16, device=x.device)
    _p3b_gate_up_split_kernel[(slabs, s, token_tiles)](
        x, w13, w2, part, m, n, k, s, blocks, x.stride(0), w13.stride(0), share1, total, BH=bh, BK=bk, BT=bt,
        STAGES=s1, PF=pf, PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc, num_warps=warps1, num_stages=s1,
    )  # fmt: skip
    _p3b_act_kernel[act_grid](
        part, act, w2, m, n, act.stride(0), share2, total, S=s, BETA=GELU_BETA, KAPPA=GELU_KAPPA, BA=act_cols, PF=pf,
        PF_BLOCK=PREFETCH_BLOCK, LATE=bool(late), PDL=use_gdc, num_warps=4, **dependent,
    )  # fmt: skip
    _p3b_down_kernel[(triton.cdiv(k, out_cols), token_tiles)](
        act, w2, out, m, n, k, act.stride(0), w2.stride(0), out.stride(0), BO=out_cols, BR=br, BT=bt, STAGES=stages3, PF=pf,
        PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc, num_warps=warps3, num_stages=stages3, **dependent,
    )  # fmt: skip
    return out
