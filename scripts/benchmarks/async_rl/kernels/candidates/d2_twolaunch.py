"""dense_mlp as a one-expert moe without routing, in two launches: gate/up with the activation in its epilogue, then down.

out [m, k] = w2 @ (gelu_tanh(w13[:n] @ x) * (w13[n:] @ x)) at decode m (1 to 64), k = 2816 and n = 1056 per rank.

launch 1, grid (cdiv(n, BH), cdiv(m, BT)): program p owns intermediate columns [p BH, p BH + BH). it stacks the gate rows
of those columns and the matching up rows into one [2 BH, BK] weight tile (rows [0, BH) gate, [BH, 2 BH) up), streams it
over the whole of k once for all BT tokens (weight rows on the mma's wide side, swap-ab; x^T as [BK, BT] from l2), and
splits the [2 BH, BT] fp32 sums into gate and up in its epilogue. at BH = 8, n = 1056 gives 132 programs, one per sm of
an h200, each streaming 16 rows x 2816 = 90 kb of w13. the activation [m, n] (63 kb at m = 30) is the only thing written.
launch 2, grid (cdiv(k, BO), cdiv(m, BT)): program o owns BO output columns, streams w2 rows [o BO, o BO + BO) over the
whole of n against the activation from l2, and stores its bf16 output columns once. no partials, no atomics: every sum
has one fixed order inside one program.

w2 prefetch (pf = 1): while launch 1 streams w13, each of its token-tile-0 programs asks l2 for a 1 / cdiv(n, BH) share
of w2 (prefetch.global.L2, one per 128-byte line; nothing waits on it and nothing reads it in launch 1), so launch 2's
weight reads come from l2 and its hbm time moves under launch 1's stream. the w13 tiles load evict_first, since each of
their bytes is read once a call. pf = 2 instead has each launch-2 program ask for its own w2 rows at its start; with pdl
that runs before the program's griddepcontrol.wait, under launch 1's tail. prefetches are hints: dropping one changes
only the time, never a value.

pdl (programmatic dependent launch): launch 1 calls griddepcontrol.launch_dependents at its start, launch 2 is launched
with the programmatic-serialization attribute and calls griddepcontrol.wait before its first read of the activation.
the wait returns once launch 1 has completed and its writes are visible, so every read of the activation follows launch
1's end; launch-2 programs only take slots after every launch-1 program has started, so a waiting program never holds a
slot a launch-1 program needs. launch 2 writes only after its wait. without the attribute both instructions are no-ops.

roundings follow stock (F.linear, gelu_tanh_and_mul, F.linear): gate and up are fp32 sums rounded to bf16 (cublas's
store); the gelu (tanh form) of the bf16 gate is rounded to bf16, multiplied by up in fp32 and rounded to bf16
(csrc/activation_kernels.cu); the down product is an fp32 sum rounded to bf16 once. every rounding is round-to-nearest
-even written on the fp32 bits (cvt.rn.bf16.f32's result; the interpreter's own cast truncates). the gelu is evaluated
as g / (1 + exp(-2 u)), u = sqrt(2 / pi) (g + 0.044715 g^3): 0.5 g (1 + tanh(u)) in real arithmetic, without the
cancellation 1 + tanh(u) has for negative u.

products: compiled, tl.dot takes the bf16 tiles as loaded, a bf16 mma with an fp32 accumulator (cublas's product).
triton's cpu interpreter multiplies bf16 dot operands as their raw 16-bit integers, so under the interpreter only
(TRITON_INTERPRET, read once at import) the tiles are widened to fp32 and multiplied at tf32, where a bf16 value enters
unchanged: in both paths every product is exact and every sum fp32. the interpreter has no prefetch or grid dependency
control, so neither is emitted there; harness.py's sm_90 compile check builds the module without TRITON_INTERPRET and
compiles both.
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "dense_mlp"
NAME = "d2-two-launch-w2-prefetch"
BUILDS_ON = [
    "vLLM v0.32.0 Gemma4MLP decode path: MergedColumnParallelLinear gate_up (F.linear, cuBLASLt: fp32 accumulation, "
    "one bf16 store), GeluAndMul(approximate='tanh') (csrc/activation_kernels.cu gelu_tanh_and_mul: the gelu of the "
    "gate rounded to bf16, times up, rounded to bf16), down F.linear",
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): the swap-ab orientation (weight "
    "rows on the mma's m side) and the per-expert weight stream with fp32 accumulation",
    "kernel swarm pass 2, candidates/s4_swapab.py (S4) and s5_swapscan.py (S5): the bf16 mma compiled and the "
    "tf32-widened dot under the interpreter only (TRITON_INTERPRET switch), the stacked [gate; up] weight tile split "
    "in the epilogue with reshape / permute / split",
    "kernel swarm pass 2, candidates/s5_swapscan_pdl.py (S5): triton.language.extra.cuda gdc_launch_dependents / "
    "gdc_wait with the launch_pdl launch option (CUDA programmatic dependent launch) and its readiness probe",
    "kernel swarm pass 1, candidates/s5_nosort_stream.py (S5): the rne-on-bits rounding and the g / (1 + exp(-2u)) "
    "form of the tanh gelu",
    "PTX ISA prefetch.global.L2 (NVIDIA), issued through triton.language.inline_asm_elementwise",
    "Triton tutorial 03-matrix-multiplication: the pipelined k loop of masked tile loads into tl.dot",
]

# CONFIGS[0] is the first timed. bh: intermediate columns per launch-1 program (its tile has 2 bh weight rows); bk:
# launch-1 k step; bt: tokens per program (more tokens take a second grid row); s1 / s2: pipeline depths; bo: output
# columns per launch-2 program; br: launch-2 reduction step over n; pf: w2 prefetch (0 none, 1 by launch 1's programs at
# their start, 2 by each launch-2 program for its own rows); pdl: launch 2 with programmatic dependent launch
CONFIGS: list[dict] = [
    {"bh": 8, "bk": 256, "bt": 32, "s1": 6, "warps1": 4, "bo": 16, "br": 256, "s2": 4, "warps2": 4, "pf": 1,
     "pdl": False},
    {"bh": 8, "bk": 256, "bt": 32, "s1": 6, "warps1": 4, "bo": 32, "br": 128, "s2": 6, "warps2": 4, "pf": 1,
     "pdl": False},
    {"bh": 16, "bk": 128, "bt": 32, "s1": 6, "warps1": 4, "bo": 16, "br": 256, "s2": 4, "warps2": 4, "pf": 1,
     "pdl": False},
    {"bh": 8, "bk": 256, "bt": 32, "s1": 6, "warps1": 4, "bo": 16, "br": 256, "s2": 4, "warps2": 4, "pf": 0,
     "pdl": False},
    {"bh": 8, "bk": 256, "bt": 32, "s1": 6, "warps1": 4, "bo": 16, "br": 256, "s2": 4, "warps2": 4, "pf": 2,
     "pdl": True},
    {"bh": 8, "bk": 256, "bt": 32, "s1": 6, "warps1": 4, "bo": 16, "br": 256, "s2": 4, "warps2": 4, "pf": 1,
     "pdl": True},
]  # fmt: skip

# sqrt(2 / pi) (stock: M_SQRT2 * M_2_SQRTPI * 0.5f) and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# prefetches issued per program per loop step (one per 128-byte line, 64 bf16 values)
PREFETCH_BLOCK = 128
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers and which has no prefetch or
# grid dependency control
_D2T_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
# the installed triton exposes the griddepcontrol instructions
_D2T_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _d2t_pdl_ready(device_index: int) -> bool:
    """the installed triton takes the launch_pdl option and the gpu has grid dependency control (sm_90 and up)."""
    if _D2T_INTERPRETED.value or not _D2T_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _d2t_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _D2T_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _d2t_wait(PDL: tl.constexpr):
    if PDL:
        if not _D2T_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _d2t_rne(v):
    """fp32 to the nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _d2t_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a and b: exact products, fp32 sums."""
    if _D2T_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _d2t_prefetch_l2(base_ptr, start, count, BLOCK: tl.constexpr):
    """ask l2 for the bf16 values [start, start + count) of a weight: one prefetch every 64 values (128 bytes), the last
    address clamped inside the range. a hint only: nothing waits on it and no value depends on it."""
    if not _D2T_INTERPRETED:
        for e0 in range(0, count, 64 * BLOCK):
            offs = tl.minimum(e0 + tl.arange(0, BLOCK) * 64, count - 1)
            ptrs = base_ptr + (start + offs)
            tl.inline_asm_elementwise(
                "prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;", "=r,l", [ptrs], dtype=tl.int32, is_pure=False, pack=1
            )


@triton.jit
def _d2t_gate_up_kernel(x_ptr, w13_ptr, w2_ptr, act_ptr, M, N, K, stride_xm, stride_wn, stride_am, pf_share, pf_total,
                        BETA: tl.constexpr, KAPPA: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr,
                        BT: tl.constexpr, STAGES: tl.constexpr, PF: tl.constexpr, PF_BLOCK: tl.constexpr,
                        PDL: tl.constexpr):  # fmt: skip
    # launch 2 may be scheduled once every program of this grid has started; it waits for this grid's end
    _d2t_launch_dependents(PDL)
    pid = tl.program_id(0)
    tid = tl.program_id(1)
    if PF == 1:
        if tid == 0:
            # this program's share of w2, for launch 2: values [pid * share, (pid + 1) * share) of the contiguous w2
            pf_start = pid * pf_share
            _d2t_prefetch_l2(w2_ptr, pf_start, tl.minimum(pf_share, pf_total - pf_start), PF_BLOCK)
    # stacked weight rows: [0, BH) are gate rows pid * BH + i, [BH, 2 BH) the matching up rows N + pid * BH + i
    offs_r = tl.arange(0, 2 * BH)
    col = pid * BH + (offs_r % BH)
    row = tl.where(offs_r < BH, col, col + N)
    r_ok = col < N
    offs_k = tl.arange(0, BK)
    offs_t = tid * BT + tl.arange(0, BT)
    t_ok = offs_t < M
    # offsets fit int32: 2n * k and m * k are below 2**31 (asserted on the host)
    w_ptrs = w13_ptr + row[:, None] * stride_wn + offs_k[None, :]
    x_ptrs = x_ptr + offs_t[None, :] * stride_xm + offs_k[:, None]
    acc = tl.zeros([2 * BH, BT], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, num_stages=STAGES):
        k_ok = offs_k < K - k0
        w = tl.load(w_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0, eviction_policy="evict_first")
        xt = tl.load(x_ptrs + k0, mask=k_ok[:, None] & t_ok[None, :], other=0.0)
        acc = _d2t_mma(w, xt, acc)
    gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, BT]), (1, 2, 0)))
    gate = _d2t_rne(gate)
    up = _d2t_rne(up)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _d2t_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _d2t_rne(gelu * up).to(tl.bfloat16)
    offs_c = pid * BH + tl.arange(0, BH)
    act_ptrs = act_ptr + offs_t[None, :] * stride_am + offs_c[:, None]
    tl.store(act_ptrs, act, mask=(offs_c[:, None] < N) & t_ok[None, :])


@triton.jit
def _d2t_down_kernel(act_ptr, w2_ptr, out_ptr, M, N, K, stride_am, stride_wk, stride_om, BO: tl.constexpr,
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
            _d2t_prefetch_l2(w2_ptr, pf_start, tl.minimum(BO, K - pid * BO) * N, PF_BLOCK)
    offs_r = tl.arange(0, BR)
    offs_t = tid * BT + tl.arange(0, BT)
    t_ok = offs_t < M
    w_ptrs = w2_ptr + offs_o[:, None] * stride_wk + offs_r[None, :]
    a_ptrs = act_ptr + offs_t[None, :] * stride_am + offs_r[:, None]
    # launch 1 writes the activation: every read of it, and every write here, follows the end of launch 1
    _d2t_wait(PDL)
    acc = tl.zeros([BO, BT], dtype=tl.float32)
    for n0 in tl.range(0, N, BR, num_stages=STAGES):
        r_ok = offs_r < N - n0
        w = tl.load(w_ptrs + n0, mask=o_ok[:, None] & r_ok[None, :], other=0.0, eviction_policy="evict_first")
        a = tl.load(a_ptrs + n0, mask=r_ok[:, None] & t_ok[None, :], other=0.0)
        acc = _d2t_mma(w, a, acc)
    out = _d2t_rne(acc).to(tl.bfloat16)
    tl.store(out_ptr + offs_t[None, :] * stride_om + offs_o[:, None], out, mask=o_ok[:, None] & t_ok[None, :])


def run(inputs: dict, state, bh: int = 8, bk: int = 256, bt: int = 32, s1: int = 4, warps1: int = 4, bo: int = 16,
        br: int = 256, s2: int = 4, warps2: int = 4, pf: int = 1, pdl: bool = False) -> torch.Tensor:  # fmt: skip
    x = inputs["x"]
    if x.stride(1) != 1:
        x = x.contiguous()
    w13, w2 = inputs["w13"], inputs["w2"]
    m, k = x.shape
    n = w2.shape[1]
    assert w13.shape == (2 * n, k) and w2.shape == (k, n), "w13 [2n, k], w2 [k, n]"
    assert w13.stride(1) == 1 and w2.stride(1) == 1, "the weights' last dimension is contiguous"
    assert 2 * n * w13.stride(0) < 2**31 and k * w2.stride(0) < 2**31 and m * max(k, n) < 2**31, "int32 offsets"
    # the prefetch walks w2 as one contiguous run of k * n values; another layout runs without it
    pf = pf if w2.is_contiguous() else 0
    # the instructions are compiled whenever the installed triton has them; the launch attribute only on a gpu that
    # takes it
    use_gdc = bool(pdl) and _D2T_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _d2t_pdl_ready(x.device.index or 0) else {}
    programs1 = triton.cdiv(n, bh)
    token_tiles = triton.cdiv(m, bt)
    total = w2.numel()
    share = triton.cdiv(triton.cdiv(total, 64), programs1) * 64
    act = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((m, k), dtype=torch.bfloat16, device=x.device)
    _d2t_gate_up_kernel[(programs1, token_tiles)](
        x, w13, w2, act, m, n, k, x.stride(0), w13.stride(0), act.stride(0), share, total,
        BETA=GELU_BETA, KAPPA=GELU_KAPPA, BH=bh, BK=bk, BT=bt, STAGES=s1, PF=pf, PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc,
        num_warps=warps1, num_stages=s1,
    )  # fmt: skip
    _d2t_down_kernel[(triton.cdiv(k, bo), token_tiles)](
        act, w2, out, m, n, k, act.stride(0), w2.stride(0), out.stride(0), BO=bo, BR=br, BT=bt, STAGES=s2, PF=pf,
        PF_BLOCK=PREFETCH_BLOCK, PDL=use_gdc, num_warps=warps2, num_stages=s2, **dependent,
    )  # fmt: skip
    return out
