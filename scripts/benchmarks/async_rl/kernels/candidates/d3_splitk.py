"""dense_decode as split-k: row slabs times k splits fill the sms, fp32 partials, a fixed-order sum in a second launch.

out [m, n] = x [m, k] @ w [n, k]^T at decode m (1 to 64) streams a 6 to 26 mb weight. a one-launch grid of row slabs
(candidates/d1_slab.py) needs one slab per sm to keep every sm streaming, and every slab reads all of x: the l2 serves
slabs * m * k * 2 bytes of x per call beside the weight, 0.86 to 1.88 times the weight's own bytes at m = 30. here the
grid is R row slabs times S k splits, R * S = the sm count: program (r, s) streams the slab's weight rows over the k
blocks [s kb / S, (s + 1) kb / S) only (kb = k blocks of BK), so it reads x over that k range only, and x's l2 traffic
falls to R * m * k * 2 = 1 / S of the one-launch grid's at the same program count. the slabs are taller (S * n / sms
rows: one mma tile of 64 to 128 weight rows), so each k step moves one larger weight tile.

each program adds w_tile @ x_tile^T into a [BN, MP] fp32 accumulator over its k range (weight rows on the mma's wide
side, swap-ab; the tokens on the narrow side, MP = 16, 32 or 64; rows past the slab and tokens past m are masked, not
fetched, not stored) and stores it as fp32 partial s of its columns, part [S, m, n]. the second launch sums the S
partials of each output element in split order, part[0] + part[1] + ... + part[S - 1], in fp32, rounds once to bf16 and
stores it: every element's sum has one fixed order, with no atomics and no program waiting on another; the kernel
boundary orders the partials before the sum. with pdl the sum's programs are scheduled once every split program has
started and wait in griddepcontrol.wait, which returns only when the split launch has completed and its writes are
visible, so the second launch's start-up overlaps the first one's drain.

S is picked per shape inside run() from the shape and the config: the fewest splits that bring x's l2 bytes under
x_cap times the weight's (x_cap 0: S = split), at most split, at most k // min_k, at most the k block count, lowered
while R * S would pass the sm count with slabs of at most bn_max rows. where S = 1 (small m, where x is small beside the
weight) the same kernel stores the rounded output itself: one launch, no partials.

products: compiled, tl.dot takes the bf16 tiles as loaded, a bf16 mma with an fp32 accumulator; the k splits add the
same fp32 products in a different fixed grouping, which is cublas's own split-k math for skinny bf16 gemms (fp32
partials in a workspace, an fp32 reduction, one bf16 store). triton's cpu interpreter multiplies bf16 dot operands as
their raw 16-bit integers, so under the interpreter only (TRITON_INTERPRET, read once at import) the tiles are widened
to fp32 and multiplied at tf32, where a bf16 value enters unchanged: in both paths every product is exact and every sum
fp32. the output is rounded to bf16 once, round-to-nearest-even written on the fp32 bits (cvt.rn.bf16.f32's result; the
interpreter's own cast truncates).
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "dense_decode"
NAME = "d3-split-k"
BUILDS_ON = [
    "torch.nn.functional.linear (vLLM v0.32.0 UnquantizedLinearMethod, cuBLASLt): the math, fp32 accumulation and one "
    "bf16 rounding of the [m, n] output; cuBLAS's split-k (fp32 partials in a workspace, then an fp32 reduction)",
    "kernel swarm pass 2, candidates/d1_slab.py (D1): equal row slabs sized to the sm count, swap-ab with the token "
    "tile from m, the shared-memory budget that sets the pipeline depth, the bf16 mma compiled and the tf32-widened dot "
    "under triton's cpu interpreter only, rne to bf16 on the fp32 bits",
    "kernel swarm pass 2, candidates/s5_swapscan_pdl.py (S5): triton.language.extra.cuda gdc_launch_dependents / "
    "gdc_wait with the launch_pdl launch option (CUDA programmatic dependent launch), and its readiness probe",
    "kernel swarm pass 1, candidates/s2_splitk.py (S2): split-k with fp32 partials summed in a fixed order in a later "
    "launch",
    "Triton tutorial 03-matrix-multiplication: the pipelined k loop of masked tile loads into tl.dot",
]

# CONFIGS[0] is the first timed. split: the most k splits; x_cap > 0 takes the fewest splits that bring x's l2 bytes
# (R * m * k * 2) to at most x_cap times the weight's (x_cap 0: always split); min_k > 0: at least min_k of k per split
# (k // min_k splits at most). bn_max: the tallest slab's mma tile; bk: k block; stages: pipeline depth, lowered in
# run() where (BN + MP) * bk * 2 * stages would pass SMEM_BUDGET; warps per split program; evict: the weight tiles
# loaded evict_first (each weight byte is read once a step); pdl: the sum launch with programmatic dependent launch
CONFIGS: list[dict] = [
    {"split": 4, "x_cap": 0.5, "min_k": 0, "bn_max": 128, "bk": 64, "stages": 10, "warps": 4, "evict": True,
     "pdl": True},
    {"split": 2, "x_cap": 0.0, "min_k": 0, "bn_max": 128, "bk": 64, "stages": 10, "warps": 4, "evict": True,
     "pdl": True},
    {"split": 4, "x_cap": 0.0, "min_k": 0, "bn_max": 128, "bk": 64, "stages": 10, "warps": 4, "evict": True,
     "pdl": True},
    {"split": 4, "x_cap": 0.5, "min_k": 1024, "bn_max": 128, "bk": 64, "stages": 10, "warps": 4, "evict": True,
     "pdl": True},
    {"split": 4, "x_cap": 0.5, "min_k": 0, "bn_max": 128, "bk": 64, "stages": 10, "warps": 4, "evict": True,
     "pdl": False},
    {"split": 6, "x_cap": 0.3, "min_k": 0, "bn_max": 128, "bk": 128, "stages": 6, "warps": 4, "evict": True,
     "pdl": True},
]  # fmt: skip

# h200 sxm; read from the device when there is one
DEFAULT_SMS = 132
# pipeline shared memory per program, below sm_90's 227 kb with room for the epilogue's layout conversion
SMEM_BUDGET = 200 * 1024
# the shortest row slab
MIN_ROWS = 16
# output elements per program of the sum launch
SUM_BLOCK = 1024
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers and which has no grid
# dependency control
_D3_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
# the installed triton exposes the griddepcontrol instructions
_D3_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


@functools.lru_cache(maxsize=None)
def _d3_pdl_ready(device_index: int) -> bool:
    """the installed triton takes the launch_pdl option and the gpu has grid dependency control (sm_90 and up)."""
    if _D3_INTERPRETED.value or not _D3_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _d3_rne(v):
    """fp32 to the nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _d3_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a [R, BK] and b [BK, C]: exact products, fp32 sums."""
    if _D3_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _d3_wload(ptrs, mask, EVICT: tl.constexpr):
    """a weight tile; with EVICT it is marked first to leave the l2 (no weight byte is read twice in a step)."""
    if EVICT:
        v = tl.load(ptrs, mask=mask, other=0.0, eviction_policy="evict_first")
    else:
        v = tl.load(ptrs, mask=mask, other=0.0)
    return v


@triton.jit
def _d3_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _D3_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _d3_wait(PDL: tl.constexpr):
    if PDL:
        if not _D3_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _d3_split_kernel(x_ptr, w_ptr, out_ptr, part_ptr, M, N, K, R, S, KB, stride_xm, stride_wn, BN: tl.constexpr,
                     BK: tl.constexpr, MP: tl.constexpr, SPLIT: tl.constexpr, EVICT: tl.constexpr,
                     PDL: tl.constexpr):  # fmt: skip
    # the sum launch may be scheduled once every program of this grid has started; it waits for this grid's end
    _d3_launch_dependents(PDL)
    r = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)
    # this program's slab, weight rows [r0, r0 + rows) (at most BN of them), and its k blocks [kb_lo, kb_hi)
    r0 = r * N // R
    rows = (r + 1) * N // R - r0
    kb_lo = s * KB // S
    kb_hi = (s + 1) * KB // S
    offs_r = tl.arange(0, BN)
    offs_m = tl.arange(0, MP)
    offs_k = tl.arange(0, BK)
    r_ok = offs_r < rows
    m_ok = offs_m < M
    # both operands in the orientation the mma takes them: weight rows on its wide side, tokens on its narrow side
    a_ptrs = w_ptr + (r0 + offs_r)[:, None] * stride_wn + offs_k[None, :]
    b_ptrs = x_ptr + offs_m[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
    acc = tl.zeros([BN, MP], dtype=tl.float32)
    for kb in range(kb_lo, kb_hi):
        k0 = kb * BK
        k_ok = offs_k < K - k0
        a = _d3_wload(a_ptrs + k0, r_ok[:, None] & k_ok[None, :], EVICT)
        b = tl.load(b_ptrs + k0, mask=k_ok[:, None] & m_ok[None, :], other=0.0)
        acc = _d3_mma(a, b, acc)
    cols = offs_m[None, :].to(tl.int64) * N + (r0 + offs_r)[:, None]
    keep = r_ok[:, None] & m_ok[None, :]
    if SPLIT:
        # fp32 partial s of the slab's columns: part [S, M, N]
        tl.store(part_ptr + (s * M).to(tl.int64) * N + cols, acc, mask=keep)
    else:
        tl.store(out_ptr + cols, _d3_rne(acc).to(tl.bfloat16), mask=keep)


@triton.jit
def _d3_sum_kernel(part_ptr, out_ptr, total, S, BLOCK: tl.constexpr, PDL: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < total
    # the split launch writes the partials: every read of them follows its end
    _d3_wait(PDL)
    acc = tl.load(part_ptr + offs, mask=ok, other=0.0)
    for s in range(1, S):
        acc += tl.load(part_ptr + s * total + offs, mask=ok, other=0.0)
    tl.store(out_ptr + offs, _d3_rne(acc).to(tl.bfloat16), mask=ok)


def _sm_count(device: torch.device) -> int:
    if device.type == "cuda":
        return torch.cuda.get_device_properties(device).multi_processor_count
    return DEFAULT_SMS


def _plan(n: int, k: int, m: int, sms: int, split: int, x_cap: float, min_k: int, bn_max: int,
          bk: int) -> tuple[int, int, int, int]:  # fmt: skip
    """(row slabs R, k splits S, the slab tile BN, k blocks KB) for one shape, from the shape and the config only."""
    kb = triton.cdiv(k, bk)

    def slabs(splits: int) -> int:
        # equal slabs filling the sms with the k splits, at least MIN_ROWS rows, at most bn_max
        return max(1, min(sms // splits, triton.cdiv(n, MIN_ROWS)), triton.cdiv(n, bn_max))

    cap = max(1, min(split, kb, k // min_k if min_k > 0 else split))
    splits = cap
    if x_cap > 0:
        splits = next((s for s in range(1, cap + 1) if slabs(s) * m <= x_cap * n), cap)
    while splits > 1 and slabs(splits) * splits > sms:
        splits -= 1
    r = slabs(splits)
    return r, splits, max(16, triton.next_power_of_2(triton.cdiv(n, r))), kb


def run(inputs: dict, state, split: int = 4, x_cap: float = 0.5, min_k: int = 0, bn_max: int = 128, bk: int = 64,
        stages: int = 10, warps: int = 4, evict: bool = True, pdl: bool = True) -> torch.Tensor:  # fmt: skip
    x, w = inputs["x"], inputs["w"]
    if x.stride(1) != 1:
        x = x.contiguous()
    m, k = x.shape
    n = w.shape[0]
    assert 1 <= m <= 64, "decode batches only (m <= 64); larger batches stay on stock"
    assert w.stride(1) == 1 and w.shape[1] == k, "w [n, k] with a contiguous last dimension"
    r, s, bn, kb = _plan(n, k, m, _sm_count(x.device), split, x_cap, min_k, bn_max, bk)
    mp = 16 if m <= 16 else 32 if m <= 32 else 64
    depth = max(2, min(stages, SMEM_BUDGET // ((bn + mp) * bk * 2)))
    # the instructions are compiled whenever the installed triton has them; the launch attribute only on a gpu that
    # takes it
    use_gdc = bool(pdl) and _D3_HAS_GDC and s > 1
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _d3_pdl_ready(x.device.index or 0) else {}
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    part = torch.empty((s, m, n), dtype=torch.float32, device=x.device) if s > 1 else out
    _d3_split_kernel[(r, s)](
        x, w, out, part, m, n, k, r, s, kb, x.stride(0), w.stride(0), BN=bn, BK=bk, MP=mp, SPLIT=s > 1, EVICT=evict,
        PDL=use_gdc, num_warps=warps, num_stages=depth,
    )  # fmt: skip
    if s > 1:
        _d3_sum_kernel[(triton.cdiv(m * n, SUM_BLOCK),)](
            part, out, m * n, s, BLOCK=SUM_BLOCK, PDL=use_gdc, num_warps=4, **dependent,
        )  # fmt: skip
    return out
