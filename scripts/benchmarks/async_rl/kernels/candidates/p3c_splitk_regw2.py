"""dense_mlp in three launches (split-k gate/up, fixed-order combine with the activation, down) where each down program
holds its w2 rows in registers, loaded before its griddepcontrol.wait, so after the wait it reads only the activation.

out [m, k] = w2 @ (gelu_tanh(w13[:n] @ x) * (w13[n:] @ x)) at decode m (1 to 64), k = 2816 and n = 1056 per rank.

launches 1 and 2 are p3c_splitk_bands.py's (d2_splitk3's split-k gate/up with token tiles from m, and the combine with
its S partial loads issued together), without a w2 prefetch. launch 3 differs:
launch 3, grid (cdiv(k, BO),): program o loads w2 rows [o BO, o BO + BO) over n in [0, NP + NT) into registers (one
[BO, NP] and one [BO, NT] tile, 67.6 kb at BO 32 and n 1056), then waits for launch 2. after the wait it loops over
token tiles of BT3 (16 at m <= 16, else 32): one [NP, BT3] and one [NT, BT3] load of the activation, two bf16 mma into
an fp32 accumulator, any columns past NP + NT streamed in a pipelined loop (none at n 1056), one rne bf16 store. the
w2 rows serve every token tile, so at m = 64 w2 is read once and each program reads the activation once (135 kb).
late (launch 2's griddepcontrol.launch_dependents after its wait): launch 3's programs take their slots once launch 1
has ended, so their w2 loads (5.9 mb from hbm) run under launch 2 and the launch 2 -> 3 gap instead of beside launch 1's
w13 stream. without late they take their slots during launch 1 and load w2 beside it.

pdl: launch 1 and (early) launch 2 call griddepcontrol.launch_dependents at their start; launches 2 and 3 carry the
programmatic-serialization attribute and call griddepcontrol.wait before their first read of what the launch before them
writes and before any write; launch 3's w2 loads read only the weight, which no launch of the call writes. a dependent
program takes a slot only after every program of the launch before it has called launch_dependents or exited, so no
waiting program holds a slot a running launch needs. a call's first launch never carries the attribute.

roundings follow stock (F.linear, gelu_tanh_and_mul, F.linear): gate and up are fp32 sums rounded to bf16 (the k splits
group the same fp32 products differently, as cublas's own split-k does); the gelu (tanh form) of the bf16 gate is
rounded to bf16, multiplied by up in fp32 and rounded to bf16 (csrc/activation_kernels.cu); the down product is an fp32
sum rounded to bf16 once. every rounding is round-to-nearest-even on the fp32 bits. the gelu is g / (1 + exp(-2 u)),
u = sqrt(2 / pi) (g + 0.044715 g^3): 0.5 g (1 + tanh(u)) in real arithmetic.

products: compiled, tl.dot takes the bf16 tiles as loaded (bf16 mma, fp32 accumulator). triton's cpu interpreter
multiplies bf16 dot operands as raw 16-bit integers, so under the interpreter only the tiles are widened to fp32 and
multiplied at tf32, where a bf16 value enters unchanged. the interpreter has no grid dependency control, so none is
emitted there; harness.py's sm_90 compile check builds it.
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "dense_mlp"
NAME = "p3c-split-k-w2-in-registers"
BUILDS_ON = [
    "kernel swarm pass 2, candidates/d2_splitk3.py (D2): the three-launch split-k dense mlp (stacked gate/up tile, fp32 "
    "partials summed in split order with the activation in launch 2, swap-ab down, within-call pdl) and its "
    "round-pass-2d timings",
    "kernel swarm pass 3, candidates/p3c_splitk_bands.py (P3C): token tiles from m and the unrolled split loads",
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
    "PTX ISA griddepcontrol (NVIDIA), CUDA programming guide: programmatic dependent launch",
    "Triton tutorial 03-matrix-multiplication: the pipelined k loop of masked tile loads into tl.dot",
]

# CONFIGS[0] is the first timed. bh: intermediate columns per launch-1 program (2 bh weight rows); bk: launch-1 k step;
# split: k splits S; s1: launch-1 pipeline depth; ba / ba_small: activation columns per launch-2 program (ba_small at
# m <= 16); big_from: the m from which launch 1 takes one 64-token tile; bo: output columns per launch-3 program; np /
# nt: the w2 columns launch 3 holds in registers ([bo, np] and [bo, nt]; np + nt >= n keeps every w2 byte on chip);
# br / s3: step and depth of the loop over any columns past np + nt; warps3: launch-3 warps; late: launch 2 releases
# launch 3 after its wait; pdl: launches 2 and 3 with programmatic dependent launch
CONFIGS: list[dict] = [
    # w2 into registers after launch 1 ends, 8 warps hold the 67.6 kb (66 registers a thread)
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "big_from": 33, "bo": 32,
     "np": 1024, "nt": 64, "br": 64, "s3": 3, "warps3": 8, "late": True, "pdl": True},
    # w2 into registers beside launch 1's w13 stream (launch 3 resident from launch 1's start)
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "big_from": 33, "bo": 32,
     "np": 1024, "nt": 64, "br": 64, "s3": 3, "warps3": 8, "late": False, "pdl": True},
    # half the rows a program (176 programs, 33.8 kb of w2 each, two programs on some sms)
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "big_from": 33, "bo": 16,
     "np": 1024, "nt": 64, "br": 64, "s3": 3, "warps3": 8, "late": True, "pdl": True},
    # 4 warps hold the 67.6 kb (194 registers a thread in all, no spills in the sm_90 build)
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "big_from": 33, "bo": 32,
     "np": 1024, "nt": 64, "br": 64, "s3": 3, "warps3": 4, "late": True, "pdl": True},
    # config 0 with launch 1's 64-token tile from m = 17; under the check's m = 31 fixture this compiles it
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "big_from": 17, "bo": 32,
     "np": 1024, "nt": 64, "br": 64, "s3": 3, "warps3": 8, "late": True, "pdl": True},
    # half of w2's columns in registers, the other half streamed after the wait: register pressure against l2 reads
    {"bh": 32, "bk": 64, "split": 4, "s1": 6, "warps1": 4, "ba": 256, "ba_small": 64, "big_from": 33, "bo": 32,
     "np": 512, "nt": 32, "br": 128, "s3": 4, "warps3": 8, "late": True, "pdl": True},
]  # fmt: skip

# sqrt(2 / pi) (stock: M_SQRT2 * M_2_SQRTPI * 0.5f) and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers and which has no grid
# dependency control
_P3R_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
# the installed triton exposes the griddepcontrol instructions
_P3R_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _p3r_pdl_ready(device_index: int) -> bool:
    """the installed triton takes the launch_pdl option and the gpu has grid dependency control (sm_90 and up)."""
    if _P3R_INTERPRETED.value or not _P3R_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _p3r_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _P3R_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _p3r_wait(PDL: tl.constexpr):
    if PDL:
        if not _P3R_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _p3r_rne(v):
    """fp32 to the nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _p3r_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a and b: exact products, fp32 sums."""
    if _P3R_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _p3r_gate_up_split_kernel(x_ptr, w13_ptr, part_ptr, M, N, K, blocks, stride_xm, stride_wn, BH: tl.constexpr,
                              BK: tl.constexpr, BT: tl.constexpr, STAGES: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    # launch 2 may take its slots once every program of this grid has started; it waits for this grid's end
    _p3r_launch_dependents(PDL)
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
        acc = _p3r_mma(w, xt, acc)
    p_ptrs = part_ptr + (s * M + offs_t[None, :]) * (2 * N) + row[:, None]
    tl.store(p_ptrs, acc, mask=r_ok[:, None] & t_ok[None, :])


@triton.jit
def _p3r_act_kernel(part_ptr, act_ptr, M, N, stride_am, S: tl.constexpr, BETA: tl.constexpr, KAPPA: tl.constexpr,
                    BA: tl.constexpr, LATE: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    if not LATE:
        # launch 3 may take its slots once every program of this grid has started
        _p3r_launch_dependents(PDL)
    q = tl.program_id(0)
    t = tl.program_id(1)
    offs = q * BA + tl.arange(0, BA)
    ok = offs < N
    # launch 1 writes the partials: every read of them, and every write here, follows the end of launch 1
    _p3r_wait(PDL)
    if LATE:
        # launch 3 takes its slots only after launch 1 has ended
        _p3r_launch_dependents(PDL)
    # the S partials of each value, loaded together (S is a constexpr, the loop unrolled), summed in split order
    base = part_ptr + t * (2 * N)
    gate = tl.load(base + offs, mask=ok, other=0.0)
    up = tl.load(base + N + offs, mask=ok, other=0.0)
    for s in tl.static_range(1, S):
        gate += tl.load(base + s * M * (2 * N) + offs, mask=ok, other=0.0)
        up += tl.load(base + s * M * (2 * N) + N + offs, mask=ok, other=0.0)
    gate = _p3r_rne(gate)
    up = _p3r_rne(up)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _p3r_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _p3r_rne(gelu * up).to(tl.bfloat16)
    tl.store(act_ptr + t * stride_am + offs, act, mask=ok)


@triton.jit
def _p3r_down_kernel(act_ptr, w2_ptr, out_ptr, M, N, K, stride_am, stride_wk, stride_om, BO: tl.constexpr,
                     NP: tl.constexpr, NT: tl.constexpr, BR: tl.constexpr, BT: tl.constexpr, STAGES: tl.constexpr,
                     PDL: tl.constexpr):  # fmt: skip
    pid = tl.program_id(0)
    offs_o = pid * BO + tl.arange(0, BO)
    o_ok = offs_o < K
    offs_p = tl.arange(0, NP)
    p_ok = offs_p < N
    offs_q = NP + tl.arange(0, NT)
    q_ok = offs_q < N
    w_rows = w2_ptr + offs_o[:, None] * stride_wk
    # this program's w2 rows over n in [0, NP + NT), into registers before the wait: no launch of the call writes w2
    w_main = tl.load(w_rows + offs_p[None, :], mask=o_ok[:, None] & p_ok[None, :], other=0.0)
    w_tail = tl.load(w_rows + offs_q[None, :], mask=o_ok[:, None] & q_ok[None, :], other=0.0)
    offs_r = tl.arange(0, BR)
    # launch 2 writes the activation: every read of it, and every write here, follows the end of launch 2
    _p3r_wait(PDL)
    for t0 in tl.range(0, M, BT, num_stages=1):
        offs_t = t0 + tl.arange(0, BT)
        t_ok = offs_t < M
        a_rows = act_ptr + offs_t[None, :] * stride_am
        a_main = tl.load(a_rows + offs_p[:, None], mask=p_ok[:, None] & t_ok[None, :], other=0.0)
        a_tail = tl.load(a_rows + offs_q[:, None], mask=q_ok[:, None] & t_ok[None, :], other=0.0)
        acc = _p3r_mma(w_main, a_main, tl.zeros([BO, BT], dtype=tl.float32))
        acc = _p3r_mma(w_tail, a_tail, acc)
        # columns past NP + NT (none when NP + NT >= N), streamed in order after the held ones
        for n0 in tl.range(NP + NT, N, BR, num_stages=STAGES):
            r_ok = offs_r < N - n0
            w = tl.load(w_rows + n0 + offs_r[None, :], mask=o_ok[:, None] & r_ok[None, :], other=0.0)
            a = tl.load(a_rows + n0 + offs_r[:, None], mask=r_ok[:, None] & t_ok[None, :], other=0.0)
            acc = _p3r_mma(w, a, acc)
        out = _p3r_rne(acc).to(tl.bfloat16)
        tl.store(out_ptr + offs_t[None, :] * stride_om + offs_o[:, None], out, mask=o_ok[:, None] & t_ok[None, :])


def token_tile(m: int, big_from: int) -> int:
    """launch 1's tokens per program from the batch: 16 up to 16 tokens, 32 below big_from, 64 from big_from."""
    if m <= 16:
        return 16
    return 32 if m < big_from else 64


def run(inputs: dict, state, bh: int = 32, bk: int = 64, split: int = 4, s1: int = 6, warps1: int = 4, ba: int = 256,
        ba_small: int = 64, big_from: int = 33, bo: int = 32, np: int = 1024, nt: int = 64, br: int = 64, s3: int = 3,
        warps3: int = 8, late: bool = True, pdl: bool = True) -> torch.Tensor:  # fmt: skip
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
    # the instructions are compiled whenever the installed triton has them; the launch attribute only on a gpu that
    # takes it, and never on the call's first launch
    use_gdc = bool(pdl) and _P3R_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _p3r_pdl_ready(x.device.index or 0) else {}
    bt = token_tile(m, big_from)
    bt3 = 16 if m <= 16 else 32
    act_cols = ba_small if m <= 16 else ba
    part = torch.empty((s, m, 2 * n), dtype=torch.float32, device=x.device)
    act = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((m, k), dtype=torch.bfloat16, device=x.device)
    _p3r_gate_up_split_kernel[(triton.cdiv(n, bh), s, triton.cdiv(m, bt))](
        x, w13, part, m, n, k, blocks, x.stride(0), w13.stride(0), BH=bh, BK=bk, BT=bt, STAGES=s1, PDL=use_gdc,
        num_warps=warps1, num_stages=s1,
    )  # fmt: skip
    _p3r_act_kernel[(triton.cdiv(n, act_cols), m)](
        part, act, m, n, act.stride(0), S=s, BETA=GELU_BETA, KAPPA=GELU_KAPPA, BA=act_cols, LATE=bool(late),
        PDL=use_gdc, num_warps=4, **dependent,
    )  # fmt: skip
    _p3r_down_kernel[(triton.cdiv(k, bo),)](
        act, w2, out, m, n, k, act.stride(0), w2.stride(0), out.stride(0), BO=bo, NP=np, NT=nt, BR=br, BT=bt3,
        STAGES=s3, PDL=use_gdc, num_warps=warps3, num_stages=s3, **dependent,
    )  # fmt: skip
    return out
