"""dense_mlp as a one-expert moe without routing, gate/up split over k: three launches, partials summed in a fixed order.

out [m, k] = w2 @ (gelu_tanh(w13[:n] @ x) * (w13[n:] @ x)) at decode m (1 to 64), k = 2816 and n = 1056 per rank.

a gate/up grid of cdiv(n, BH) column slabs alone either leaves sms idle (BH = 32: 33 programs) or makes every program
read all of x from l2 (BH = 8: 132 x 169 kb = 22 mb of x beside 11.9 mb of w13 at m = 30). here the slabs are split over
k as well, so a program reads x over its k range only:
launch 1, grid (cdiv(n, BH), S, cdiv(m, BT)): program (p, s) stacks the gate rows of columns [p BH, p BH + BH) and the
matching up rows into one [2 BH, BK] tile (rows [0, BH) gate, [BH, 2 BH) up), streams it over the k blocks [s B, s B + B)
(B = cdiv(cdiv(k, BK), S)) for all BT tokens (weight rows on the mma's wide side, swap-ab) and stores the fp32 sums as
partial s, part [S, m, 2n]. at BH = 32 and S = 4: 33 x 4 = 132 programs, 64 rows x 704 = 90 kb of w13 and 45 kb of x
each, x's l2 bytes 5.6 mb; the partials are 1 mb (l2).
launch 2, grid (cdiv(n, BA), m): adds the S partials of each gate and up value in split order, part[0] + part[1] + ...,
in fp32, then stock's roundings and the activation; writes the bf16 activation [m, n] (63 kb).
launch 3, grid (cdiv(k, BO), cdiv(m, BT)): program o streams w2 rows [o BO, o BO + BO) over the whole of n against the
activation from l2 and stores its bf16 output columns once.
every sum has one fixed order; no atomics; kernel boundaries order the partials and the activation before their reads.

w2 prefetch: pf = 1 has launch 1's token-tile-0 programs ask l2 for a 1 / (cdiv(n, BH) S) share of w2 each at their
start (prefetch.global.L2, one per 128-byte line); pf = 2 has each launch-3 program ask for its own w2 rows at its start,
which with pdl runs before its griddepcontrol.wait, under launches 1 and 2. the w13 and w2 tiles load evict_first. a
prefetch is a hint: dropping one changes only the time, never a value.

pdl (programmatic dependent launch): launch 1 and launch 2 call griddepcontrol.launch_dependents at their start; launches
2 and 3 carry the programmatic-serialization attribute and call griddepcontrol.wait before their first read of what the
launch before them writes (the partials, the activation) and before any write. the wait returns once that launch has
completed and its writes are visible. a dependent program takes a slot only after every program of the launch before
it has started, so no waiting program holds a slot a running launch needs. without the attribute both are no-ops.

roundings follow stock (F.linear, gelu_tanh_and_mul, F.linear): gate and up are fp32 sums rounded to bf16 (cublas's
store; the k splits group the same fp32 products differently, as cublas's own split-k does); the gelu (tanh form) of the
bf16 gate is rounded to bf16, multiplied by up in fp32 and rounded to bf16 (csrc/activation_kernels.cu); the down product
is an fp32 sum rounded to bf16 once. every rounding is round-to-nearest-even on the fp32 bits (cvt.rn.bf16.f32's
result). the gelu is g / (1 + exp(-2 u)), u = sqrt(2 / pi) (g + 0.044715 g^3): 0.5 g (1 + tanh(u)) in real arithmetic.

products: compiled, tl.dot takes the bf16 tiles as loaded, a bf16 mma with an fp32 accumulator (cublas's product).
triton's cpu interpreter multiplies bf16 dot operands as their raw 16-bit integers, so under the interpreter only
(TRITON_INTERPRET, read once at import) the tiles are widened to fp32 and multiplied at tf32, where a bf16 value enters
unchanged: in both paths every product is exact and every sum fp32. the interpreter has no prefetch or grid dependency
control, so neither is emitted there; harness.py's sm_90 compile check builds both.
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "dense_mlp"
NAME = "d2-split-k-three-launch"
BUILDS_ON = [
    "vLLM v0.32.0 Gemma4MLP decode path: MergedColumnParallelLinear gate_up (F.linear, cuBLASLt: fp32 accumulation, "
    "one bf16 store), GeluAndMul(approximate='tanh') (csrc/activation_kernels.cu gelu_tanh_and_mul: the gelu of the "
    "gate rounded to bf16, times up, rounded to bf16), down F.linear",
    "split-K GEMM with fp32 partials and a separate fixed-order reduction (CUTLASS parallel split-K, NVIDIA; cuBLAS's "
    "split-k for skinny gemms); kernel swarm pass 1, candidates/s2_splitk.py (S2): the split sums added in split order "
    "with the activation in the combine launch",
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): the swap-ab orientation (weight "
    "rows on the mma's m side) and the weight stream with fp32 accumulation",
    "kernel swarm pass 2, candidates/s4_swapab.py (S4) and s5_swapscan.py (S5): the bf16 mma compiled and the "
    "tf32-widened dot under the interpreter only (TRITON_INTERPRET switch), the stacked [gate; up] weight tile",
    "kernel swarm pass 2, candidates/s5_swapscan_pdl.py (S5): triton.language.extra.cuda gdc_launch_dependents / "
    "gdc_wait with the launch_pdl launch option (CUDA programmatic dependent launch) and its readiness probe",
    "kernel swarm pass 1, candidates/s5_nosort_stream.py (S5): the rne-on-bits rounding and the g / (1 + exp(-2u)) "
    "form of the tanh gelu",
    "PTX ISA prefetch.global.L2 (NVIDIA), issued through triton.language.inline_asm_elementwise",
    "Triton tutorial 03-matrix-multiplication: the pipelined k loop of masked tile loads into tl.dot",
]

# CONFIGS[0] is the first timed. bh: intermediate columns per launch-1 program (2 bh weight rows); bk: launch-1 k step;
# split: k splits S; bt: tokens per program (more tokens take another grid row); s1 / s3: pipeline depths; ba:
# activation columns per launch-2 program; bo: output columns per launch-3 program; br: launch-3 reduction step over n;
# pf: w2 prefetch (0 none, 1 by launch 1's programs, 2 by each launch-3 program for its own rows); pdl: launches 2 and
# 3 with programmatic dependent launch
CONFIGS: list[dict] = [
    {"bh": 32, "bk": 64, "split": 4, "bt": 32, "s1": 6, "warps1": 4, "ba": 256, "bo": 16, "br": 256, "s3": 4,
     "warps3": 4, "pf": 2, "pdl": True},
    {"bh": 32, "bk": 64, "split": 4, "bt": 32, "s1": 6, "warps1": 4, "ba": 256, "bo": 16, "br": 256, "s3": 4,
     "warps3": 4, "pf": 1, "pdl": False},
    {"bh": 16, "bk": 128, "split": 2, "bt": 32, "s1": 6, "warps1": 4, "ba": 256, "bo": 16, "br": 256, "s3": 4,
     "warps3": 4, "pf": 2, "pdl": True},
    {"bh": 32, "bk": 64, "split": 4, "bt": 32, "s1": 6, "warps1": 4, "ba": 256, "bo": 32, "br": 128, "s3": 6,
     "warps3": 4, "pf": 2, "pdl": True},
    {"bh": 16, "bk": 64, "split": 4, "bt": 32, "s1": 6, "warps1": 4, "ba": 256, "bo": 16, "br": 256, "s3": 4,
     "warps3": 4, "pf": 2, "pdl": True},
    {"bh": 32, "bk": 64, "split": 4, "bt": 32, "s1": 6, "warps1": 4, "ba": 256, "bo": 16, "br": 256, "s3": 4,
     "warps3": 4, "pf": 0, "pdl": False},
]  # fmt: skip

# sqrt(2 / pi) (stock: M_SQRT2 * M_2_SQRTPI * 0.5f) and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# prefetches issued per program per loop step (one per 128-byte line, 64 bf16 values)
PREFETCH_BLOCK = 128
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers and which has no prefetch or
# grid dependency control
_D2S_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
# the installed triton exposes the griddepcontrol instructions
_D2S_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _d2s_pdl_ready(device_index: int) -> bool:
    """the installed triton takes the launch_pdl option and the gpu has grid dependency control (sm_90 and up)."""
    if _D2S_INTERPRETED.value or not _D2S_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _d2s_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _D2S_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _d2s_wait(PDL: tl.constexpr):
    if PDL:
        if not _D2S_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _d2s_rne(v):
    """fp32 to the nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _d2s_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a and b: exact products, fp32 sums."""
    if _D2S_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _d2s_prefetch_l2(base_ptr, start, count, BLOCK: tl.constexpr):
    """ask l2 for the bf16 values [start, start + count) of a weight: one prefetch every 64 values (128 bytes), the last
    address clamped inside the range. a hint only: nothing waits on it and no value depends on it."""
    if not _D2S_INTERPRETED:
        for e0 in range(0, count, 64 * BLOCK):
            offs = tl.minimum(e0 + tl.arange(0, BLOCK) * 64, count - 1)
            ptrs = base_ptr + (start + offs)
            tl.inline_asm_elementwise(
                "prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;", "=r,l", [ptrs], dtype=tl.int32, is_pure=False, pack=1
            )


@triton.jit
def _d2s_gate_up_split_kernel(x_ptr, w13_ptr, w2_ptr, part_ptr, M, N, K, S, blocks, stride_xm, stride_wn, pf_share,
                              pf_total, BH: tl.constexpr, BK: tl.constexpr, BT: tl.constexpr, STAGES: tl.constexpr,
                              PF: tl.constexpr, PF_BLOCK: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    # launch 2 may be scheduled once every program of this grid has started; it waits for this grid's end
    _d2s_launch_dependents(PDL)
    pid = tl.program_id(0)
    s = tl.program_id(1)
    tid = tl.program_id(2)
    if PF == 1:
        if tid == 0:
            # share pid * S + s of w2, for launch 3
            pf_start = (pid * S + s) * pf_share
            _d2s_prefetch_l2(w2_ptr, pf_start, tl.minimum(pf_share, pf_total - pf_start), PF_BLOCK)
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
        acc = _d2s_mma(w, xt, acc)
    p_ptrs = part_ptr + (s * M + offs_t[None, :]) * (2 * N) + row[:, None]
    tl.store(p_ptrs, acc, mask=r_ok[:, None] & t_ok[None, :])


@triton.jit
def _d2s_act_kernel(part_ptr, act_ptr, M, N, S, stride_am, BETA: tl.constexpr, KAPPA: tl.constexpr, BA: tl.constexpr,
                    PDL: tl.constexpr):  # fmt: skip
    # launch 3 may be scheduled once every program of this grid has started; it waits for this grid's end
    _d2s_launch_dependents(PDL)
    q = tl.program_id(0)
    t = tl.program_id(1)
    offs = q * BA + tl.arange(0, BA)
    ok = offs < N
    # launch 1 writes the partials: every read of them, and every write here, follows the end of launch 1
    _d2s_wait(PDL)
    gate = tl.zeros([BA], dtype=tl.float32)
    up = tl.zeros([BA], dtype=tl.float32)
    for s in range(0, S):
        base = part_ptr + (s * M + t) * (2 * N)
        gate += tl.load(base + offs, mask=ok, other=0.0)
        up += tl.load(base + N + offs, mask=ok, other=0.0)
    gate = _d2s_rne(gate)
    up = _d2s_rne(up)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _d2s_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _d2s_rne(gelu * up).to(tl.bfloat16)
    tl.store(act_ptr + t * stride_am + offs, act, mask=ok)


@triton.jit
def _d2s_down_kernel(act_ptr, w2_ptr, out_ptr, M, N, K, stride_am, stride_wk, stride_om, BO: tl.constexpr,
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
            _d2s_prefetch_l2(w2_ptr, pf_start, tl.minimum(BO, K - pid * BO) * N, PF_BLOCK)
    offs_r = tl.arange(0, BR)
    offs_t = tid * BT + tl.arange(0, BT)
    t_ok = offs_t < M
    w_ptrs = w2_ptr + offs_o[:, None] * stride_wk + offs_r[None, :]
    a_ptrs = act_ptr + offs_t[None, :] * stride_am + offs_r[:, None]
    # launch 2 writes the activation: every read of it, and every write here, follows the end of launch 2
    _d2s_wait(PDL)
    acc = tl.zeros([BO, BT], dtype=tl.float32)
    for n0 in tl.range(0, N, BR, num_stages=STAGES):
        r_ok = offs_r < N - n0
        w = tl.load(w_ptrs + n0, mask=o_ok[:, None] & r_ok[None, :], other=0.0, eviction_policy="evict_first")
        a = tl.load(a_ptrs + n0, mask=r_ok[:, None] & t_ok[None, :], other=0.0)
        acc = _d2s_mma(w, a, acc)
    out = _d2s_rne(acc).to(tl.bfloat16)
    tl.store(out_ptr + offs_t[None, :] * stride_om + offs_o[:, None], out, mask=o_ok[:, None] & t_ok[None, :])


def run(inputs: dict, state, bh: int = 32, bk: int = 64, split: int = 4, bt: int = 32, s1: int = 4, warps1: int = 4,
        ba: int = 256, bo: int = 16, br: int = 256, s3: int = 4, warps3: int = 4, pf: int = 2,
        pdl: bool = True) -> torch.Tensor:  # fmt: skip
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
    # takes it
    use_gdc = bool(pdl) and _D2S_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _d2s_pdl_ready(x.device.index or 0) else {}
    slabs = triton.cdiv(n, bh)
    token_tiles = triton.cdiv(m, bt)
    total = w2.numel()
    share = triton.cdiv(triton.cdiv(total, 64), slabs * s) * 64
    part = torch.empty((s, m, 2 * n), dtype=torch.float32, device=x.device)
    act = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((m, k), dtype=torch.bfloat16, device=x.device)
    _d2s_gate_up_split_kernel[(slabs, s, token_tiles)](
        x, w13, w2, part, m, n, k, s, blocks, x.stride(0), w13.stride(0), share, total, BH=bh, BK=bk, BT=bt,
        STAGES=s1, PF=pf, PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc, num_warps=warps1, num_stages=s1,
    )  # fmt: skip
    _d2s_act_kernel[(triton.cdiv(n, ba), m)](
        part, act, m, n, s, act.stride(0), BETA=GELU_BETA, KAPPA=GELU_KAPPA, BA=ba, PDL=use_gdc, num_warps=4,
        **dependent,
    )  # fmt: skip
    _d2s_down_kernel[(triton.cdiv(k, bo), token_tiles)](
        act, w2, out, m, n, k, act.stride(0), w2.stride(0), out.stride(0), BO=bo, BR=br, BT=bt, STAGES=s3, PF=pf,
        PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc, num_warps=warps3, num_stages=s3, **dependent,
    )  # fmt: skip
    return out
