"""moe_decode without a token-sorting step (s5_swapscan's three launches), with programmatic dependent launch between
them: launch 2 and launch 3 start while the launch before them drains, so the launch gap and launch 2's route scan
leave the critical path.

the kernels are s5_swapscan's (see that file for the data flow, the roundings and the bf16/interpreter switch); what
this file adds is the grid dependency control of sm_90:
- launch 1 (gate/up) runs in stream order as before and calls griddepcontrol.launch_dependents at its start, so launch
  2 may be scheduled once every launch-1 program has started;
- launch 2 (down), launched with the programmatic-serialization attribute, calls launch_dependents at its start, scans
  the route ids and loads its routed weights (both written before launch 1 began, which ran only after its own
  predecessors completed), and calls griddepcontrol.wait before its first read of the activation launch 1 writes. a
  program whose expert drew no route ends after the scan without waiting;
- launch 3 (slot sum), launched the same way, calls griddepcontrol.wait before it reads y.
griddepcontrol.wait returns once the whole prior grid has completed and its writes are visible, so every read of a
buffer another launch writes still happens after that launch ends; the dependent programs only take slots that the
prior grid, all of whose programs have already started, no longer needs.

without launch_pdl in the installed triton the launches run in plain stream order (the wait and launch_dependents
instructions are defined to be harmless then); under triton's cpu interpreter, which has no grid dependency control,
neither instruction is emitted.
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "moe_decode"
NAME = "s5-nosort-swapab-pdl"
BUILDS_ON = [
    "vLLM v0.32.0 fused_moe_kernel (vllm/model_executor/layers/fused_moe/fused_moe.py): per-expert weight tile stream, "
    "bf16 dot with an fp32 accumulator, the routed weight applied to the second gemm's fp32 accumulator before the bf16 "
    "store, and its SWAP_AB orientation (weight rows as the mma's m side)",
    "vLLM v0.32.0 gelu_tanh_and_mul (csrc/activation_kernels.cu): the gelu of the gate rounded to bf16, times up, "
    "rounded to bf16; moe_sum (csrc/moe): the top-k slots of each token summed in fp32",
    "kernel swarm pass 2, s4_swapab (S4): the bf16 mma compiled and the tf32-widened dot under the interpreter "
    "(TRITON_INTERPRET switch), the stacked [gate; up] weight tile split in the epilogue, full-row w2 tiles with the "
    "whole reduction in one step",
    "kernel swarm pass 2, s7_fma_gemv (S7): the loop chosen on the device by the expert's route count",
    "kernel swarm pass 1, s5_nosort_stream (S5): the expert-indexed grid with the in-program route scan, the rne-on-bits "
    "rounding and the gelu form",
    "Triton tl.range(num_stages=...) and triton.language.extra.cuda gdc_wait / gdc_launch_dependents with the "
    "launch_pdl launch option (CUDA programmatic dependent launch, PTX griddepcontrol)",
]

# s5_swapscan's tile keys, plus pdl: programmatic dependent launch for launches 2 and 3 (config 3 is config 0 without
# it, the same kernels in plain stream order)
CONFIGS: list[dict] = [
    {"bh": 32, "bk": 128, "s1": 5, "s1l": 3, "warps1": 4,
     "bo": 32, "na": 256, "nb": 128, "tiles2": 8, "s2": 5, "warps2": 4, "bm_s": 16, "bm_l": 64, "bc": 512, "pdl": True},
    {"bh": 32, "bk": 64, "s1": 6, "s1l": 3, "warps1": 4,
     "bo": 32, "na": 256, "nb": 128, "tiles2": 8, "s2": 5, "warps2": 4, "bm_s": 16, "bm_l": 64, "bc": 512, "pdl": True},
    {"bh": 32, "bk": 128, "s1": 5, "s1l": 3, "warps1": 4,
     "bo": 64, "na": 256, "nb": 128, "tiles2": 4, "s2": 2, "warps2": 4, "bm_s": 16, "bm_l": 64, "bc": 512, "pdl": True},
    {"bh": 32, "bk": 128, "s1": 5, "s1l": 3, "warps1": 4,
     "bo": 32, "na": 256, "nb": 128, "tiles2": 8, "s2": 5, "warps2": 4, "bm_s": 16, "bm_l": 64, "bc": 512,
     "pdl": False},
]  # fmt: skip

# sqrt(2 / pi) (stock: M_SQRT2 * M_2_SQRTPI * 0.5f) and the cubic coefficient
GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715
# tokens per scan step: one step covers every decode batch sent here (m <= 64)
TOKEN_BLOCK = 64
MAX_TOKENS = 64
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers and which has no grid
# dependency control
_S5_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
# the installed triton exposes the griddepcontrol instructions
_S5_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _launch_pdl_ready(device_index: int) -> bool:
    """the installed triton takes the launch_pdl option and the gpu has grid dependency control (sm_90 and up)."""
    if _S5_INTERPRETED.value or not _S5_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _s5p_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _S5_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _s5p_wait(PDL: tl.constexpr):
    if PDL:
        if not _S5_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _s5_rne(v):
    """fp32 to the nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _s5_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a and b: exact products, fp32 sums."""
    if _S5_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _s5_routes(ids_ptr, rows, top_k, expert, r0, BM: tl.constexpr, TB: tl.constexpr, TOPK: tl.constexpr):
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
def _s5_gate_up_tile(x_ptr, w_ptrs, r_ok, act_ptr, token, slot, live, t, top_k, N, K, stride_xm, stride_am,
                     BETA: tl.constexpr, KAPPA: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr,
                     STAGES: tl.constexpr, EVEN_K: tl.constexpr):  # fmt: skip
    """the [2 BH, BM] gate/up sums of one route tile over the whole of k, then stock's roundings and the activation."""
    offs_k = tl.arange(0, BK)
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
        acc = _s5_mma(w, xt, acc)
    gate, up = tl.split(tl.permute(tl.reshape(acc, [2, BH, BM]), (1, 2, 0)))
    gate = _s5_rne(gate)
    up = _s5_rne(up)
    inner = BETA * (gate + KAPPA * (gate * gate * gate))
    gelu = _s5_rne(tl.math.div_rn(gate, 1.0 + tl.exp(-2.0 * inner)))
    act = _s5_rne(gelu * up).to(tl.bfloat16)
    offs_c = t * BH + tl.arange(0, BH)
    flat = token * top_k + slot
    act_ptrs = act_ptr + flat[None, :].to(tl.int64) * stride_am + offs_c[:, None]
    tl.store(act_ptrs, act, mask=(offs_c[:, None] < N) & live[None, :])


@triton.jit
def _s5_gate_up_kernel(x_ptr, w13_ptr, ids_ptr, act_ptr, rows, top_k, N, K, stride_xm, stride_we, stride_wn, stride_am,
                       BETA: tl.constexpr, KAPPA: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr,
                       BM_S: tl.constexpr, BM_L: tl.constexpr, S_SMALL: tl.constexpr, S_LARGE: tl.constexpr,
                       TB: tl.constexpr, TOPK: tl.constexpr, EVEN_K: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    # launch 2 may be scheduled once every program of this grid has started
    _s5p_launch_dependents(PDL)
    t = tl.program_id(0)
    expert = tl.program_id(1)
    token, slot, live, count = _s5_routes(ids_ptr, rows, top_k, expert, 0, BM_S, TB, TOPK)
    # stacked weight rows: [0, BH) are gate rows t*BH + i, [BH, 2BH) the matching up rows N + t*BH + i
    offs_r = tl.arange(0, 2 * BH)
    col = t * BH + (offs_r % BH)
    row = tl.where(offs_r < BH, col, col + N)
    r_ok = col < N
    offs_k = tl.arange(0, BK)
    # the expert's base in int64; offsets inside one expert (< 2n * k, asserted on the host) stay int32
    w_ptrs = (w13_ptr + expert.to(tl.int64) * stride_we) + (row[:, None] * stride_wn + offs_k[None, :])
    # an idle expert runs neither branch: the program ends after the scan
    if count > 0:
        if count <= BM_S:
            _s5_gate_up_tile(x_ptr, w_ptrs, r_ok, act_ptr, token, slot, live, t, top_k, N, K, stride_xm, stride_am,
                             BETA, KAPPA, BH, BK, BM_S, S_SMALL, EVEN_K)  # fmt: skip
        else:
            for r0 in range(0, count, BM_L):
                token_l, slot_l, live_l, unused = _s5_routes(ids_ptr, rows, top_k, expert, r0, BM_L, TB, TOPK)
                _s5_gate_up_tile(x_ptr, w_ptrs, r_ok, act_ptr, token_l, slot_l, live_l, t, top_k, N, K, stride_xm,
                                 stride_am, BETA, KAPPA, BH, BK, BM_L, S_LARGE, EVEN_K)  # fmt: skip


@triton.jit
def _s5_down_kernel(act_ptr, w2_ptr, ids_ptr, weights_ptr, y_ptr, rows, top_k, N, K, stride_am, stride_we, stride_wk,
                    stride_ym, stride_tm, BO: tl.constexpr, NA: tl.constexpr, NB: tl.constexpr, TILES: tl.constexpr,
                    BM: tl.constexpr, STAGES: tl.constexpr, TB: tl.constexpr, TOPK: tl.constexpr,
                    PDL: tl.constexpr):  # fmt: skip
    # launch 3 may be scheduled once every program of this grid has started
    _s5p_launch_dependents(PDL)
    g = tl.program_id(0)
    expert = tl.program_id(1)
    # topk_ids and topk_weights were written before launch 1 began: readable before the wait
    token, slot, live, count = _s5_routes(ids_ptr, rows, top_k, expert, 0, BM, TB, TOPK)
    offs_a = tl.arange(0, NA)
    offs_h = NA + tl.arange(0, NB)
    a_ok = offs_a < N
    h_ok = offs_h < N
    offs_b = tl.arange(0, BO)
    w_base = w2_ptr + expert.to(tl.int64) * stride_we
    o_first = g * (TILES * BO)
    # an idle expert runs no iteration: the program ends after the scan, without waiting
    for r0 in range(0, count, BM):
        if r0 > 0:
            token, slot, live, unused = _s5_routes(ids_ptr, rows, top_k, expert, r0, BM, TB, TOPK)
        flat = token * top_k + slot
        routed = tl.load(weights_ptr + token.to(tl.int64) * stride_tm + slot, mask=live, other=0.0)
        a_rows = act_ptr + flat[None, :].to(tl.int64) * stride_am
        # launch 1 writes the activation: every read of it follows the end of launch 1
        _s5p_wait(PDL)
        at_lo = tl.load(a_rows + offs_a[:, None], mask=a_ok[:, None] & live[None, :], other=0.0)
        at_hi = tl.load(a_rows + offs_h[:, None], mask=h_ok[:, None] & live[None, :], other=0.0)
        y_cols = y_ptr + flat[None, :].to(tl.int64) * stride_ym
        # one step: BO whole rows of w2[expert], one contiguous run, against every activation column at once
        for tile in tl.range(0, TILES, num_stages=STAGES):
            offs_o = o_first + tile * BO + offs_b
            o_ok = offs_o < K
            w_rows = w_base + offs_o[:, None] * stride_wk
            w_lo = tl.load(w_rows + offs_a[None, :], mask=o_ok[:, None] & a_ok[None, :], other=0.0)
            w_hi = tl.load(w_rows + offs_h[None, :], mask=o_ok[:, None] & h_ok[None, :], other=0.0)
            acc = _s5_mma(w_lo, at_lo, tl.zeros([BO, BM], dtype=tl.float32))
            acc = _s5_mma(w_hi, at_hi, acc)
            y = _s5_rne(acc * routed[None, :]).to(tl.bfloat16)
            tl.store(y_cols + offs_o[:, None], y, mask=o_ok[:, None] & live[None, :])


@triton.jit
def _s5_slot_sum_kernel(y_ptr, out_ptr, top_k, K, stride_ym, stride_om, BLOCK: tl.constexpr, PDL: tl.constexpr):
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < K
    row = token.to(tl.int64) * top_k
    # launch 2 writes y: every read of it follows the end of launch 2
    _s5p_wait(PDL)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for slot in range(0, top_k):
        acc += tl.load(y_ptr + (row + slot) * stride_ym + offs, mask=ok, other=0.0).to(tl.float32)
    tl.store(out_ptr + token.to(tl.int64) * stride_om + offs, _s5_rne(acc).to(tl.bfloat16), mask=ok)


def run(inputs: dict, state, bh: int = 32, bk: int = 128, s1: int = 4, s1l: int = 2, warps1: int = 4, bo: int = 32,
        na: int = 256, nb: int = 128, tiles2: int = 8, s2: int = 4, warps2: int = 4, bm_s: int = 16, bm_l: int = 64,
        bc: int = 512, pdl: bool = True) -> torch.Tensor:  # fmt: skip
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
    # the instructions are compiled whenever the installed triton has them; the launch attribute only on a gpu that
    # takes it
    use_gdc = bool(pdl) and _S5_HAS_GDC
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _launch_pdl_ready(x.device.index or 0) else {}
    topk_block = triton.next_power_of_2(top_k)
    n_slots = rows * top_k
    act = torch.empty(n_slots, n, dtype=torch.bfloat16, device=x.device)
    y = torch.empty(n_slots, k, dtype=torch.bfloat16, device=x.device)
    out = torch.empty(rows, k, dtype=torch.bfloat16, device=x.device)
    _s5_gate_up_kernel[(triton.cdiv(n, bh), experts)](
        x, w13, ids, act, rows, top_k, n, k, x.stride(0), w13.stride(0), w13.stride(1), act.stride(0),
        BETA=GELU_BETA, KAPPA=GELU_KAPPA, BH=bh, BK=bk, BM_S=bm_s, BM_L=bm_l, S_SMALL=s1, S_LARGE=s1l,
        TB=TOKEN_BLOCK, TOPK=topk_block, EVEN_K=k % bk == 0, PDL=use_gdc, num_warps=warps1, num_stages=s1,
    )  # fmt: skip
    _s5_down_kernel[(triton.cdiv(k, bo * tiles2), experts)](
        act, w2, ids, weights, y, rows, top_k, n, k, act.stride(0), w2.stride(0), w2.stride(1), y.stride(0),
        weights.stride(0), BO=bo, NA=na, NB=nb, TILES=tiles2, BM=bm_s, STAGES=s2, TB=TOKEN_BLOCK, TOPK=topk_block,
        PDL=use_gdc, num_warps=warps2, num_stages=s2, **dependent,
    )  # fmt: skip
    _s5_slot_sum_kernel[(rows, triton.cdiv(k, bc))](
        y, out, top_k, k, y.stride(0), out.stride(0), BLOCK=bc, PDL=use_gdc, num_warps=4, **dependent,
    )  # fmt: skip
    return out
