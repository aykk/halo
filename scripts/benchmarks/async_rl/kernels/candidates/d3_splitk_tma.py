"""dense_decode as split-k with the weight and x tiles moved by tma boxes: d3_splitk's grid, bulk tensor copies.

the grid, the split choice and the math are candidates/d3_splitk.py's: R row slabs times S k splits fill the sms,
program (r, s) streams its slab's weight rows over k blocks [s kb / S, (s + 1) kb / S) only, so x's l2 traffic is
R * m * k * 2, 1 / S of a one-launch row-slab grid's; it stores an fp32 partial, and a second launch (with programmatic
dependent launch where the gpu takes it) sums the S partials of every output element in split order and rounds once to
bf16. where S = 1 the split kernel stores the rounded output itself.

what changes is how the tiles reach shared memory (candidates/d1_tma.py's descriptors): each program builds a
device-side tensor descriptor over its own slab, shape [rows, k], so a [BN, BK] box's rows past the slab are out of
bounds (zero-filled by the hardware, never fetched, never another slab's rows), and one over x, shape [m, k], rows
past m likewise. each k step is one bulk copy of a weight box and one of an x box, issued by one thread and completed
on an mbarrier, num_stages deep: no per-thread addresses or masks in the k loop.

a descriptor is used only where it is exact on hopper: 16-byte aligned bases and row strides (k % 8 == 0) and whole
boxes (k a multiple of BK; a descriptor feeding tl.dot on a partial box is known to miscompile, vllm fused_moe.py).
BK is the config's bk, or half or a quarter of it (at least 32) where that divides k, with the pipeline depth scaled
up to keep the same bytes in flight: down (k = 1056 = 33 x 32) streams 32-wide boxes. any other shape takes the same
kernel with masked pointer loads.

products: compiled, tl.dot takes the bf16 tiles, a bf16 mma with an fp32 accumulator; the k splits add the same fp32
products in another fixed grouping, cublas's own split-k math (fp32 partials, an fp32 reduction, one bf16 store).
under triton's cpu interpreter only (TRITON_INTERPRET, read at import) the tiles are widened to fp32 at tf32, where a
bf16 value enters unchanged: exact products and fp32 sums in both paths. the output is rounded to bf16 once,
round-to-nearest-even written on the fp32 bits.
"""

import functools
import os

import torch
import triton
import triton.language as tl

TARGET = "dense_decode"
NAME = "d3-split-k-tma"
BUILDS_ON = [
    "torch.nn.functional.linear (vLLM v0.32.0 UnquantizedLinearMethod, cuBLASLt): the math, fp32 accumulation and one "
    "bf16 rounding of the [m, n] output; cuBLAS's split-k (fp32 partials in a workspace, then an fp32 reduction)",
    "kernel swarm pass 2, candidates/d1_slab.py and candidates/d1_tma.py (D1): equal row slabs sized to the sm count, "
    "swap-ab with the token tile from m, the per-slab device-side descriptor ([rows, k], so a box never fetches another "
    "slab's rows) and the x descriptor, the shared-memory budget, the bf16 mma compiled and the tf32-widened dot under "
    "triton's cpu interpreter only, rne to bf16 on the fp32 bits",
    "kernel swarm pass 2, candidates/s6_tma_stream.py (S6): device-side tl.make_tensor_descriptor tiles in a pipelined "
    "k loop, the exactness gate (aligned strides, whole boxes) and the per-launch torch scratch allocator",
    "vLLM v0.32.0 fused_moe.py USE_TD path and vllm/triton_utils/allocation.py set_triton_allocator: descriptors dropped "
    "when K is not a multiple of BLOCK_SIZE_K; the torch-backed scratch a device-side descriptor needs",
    "kernel swarm pass 2, candidates/s5_swapscan_pdl.py (S5): gdc_launch_dependents / gdc_wait with the launch_pdl "
    "launch option (CUDA programmatic dependent launch), and its readiness probe",
    "kernel swarm pass 1, candidates/s2_splitk.py (S2): split-k with fp32 partials summed in a fixed order in a later "
    "launch",
]

# CONFIGS[0] is the first timed; the keys are d3_splitk's (without evict: a bulk tensor copy takes no eviction hint).
# split: the most k splits; x_cap > 0 takes the fewest splits that bring x's l2 bytes (R * m * k * 2) to at most x_cap
# times the weight's (x_cap 0: always split); min_k > 0: at least min_k of k per split. bn_max: the tallest slab's
# box; bk: k box (halved where k needs it); stages: pipeline depth at bk, lowered in run() where (BN + MP) * BK * 2 *
# depth would pass SMEM_BUDGET; warps per split program; pdl: the sum launch with programmatic dependent launch
CONFIGS: list[dict] = [
    {"split": 4, "x_cap": 0.5, "min_k": 0, "bn_max": 128, "bk": 64, "stages": 10, "warps": 4, "pdl": True},
    {"split": 2, "x_cap": 0.0, "min_k": 0, "bn_max": 128, "bk": 64, "stages": 10, "warps": 4, "pdl": True},
    {"split": 4, "x_cap": 0.0, "min_k": 0, "bn_max": 128, "bk": 64, "stages": 10, "warps": 4, "pdl": True},
    {"split": 4, "x_cap": 0.5, "min_k": 1024, "bn_max": 128, "bk": 64, "stages": 10, "warps": 4, "pdl": True},
    {"split": 4, "x_cap": 0.5, "min_k": 0, "bn_max": 128, "bk": 64, "stages": 10, "warps": 4, "pdl": False},
    {"split": 6, "x_cap": 0.3, "min_k": 0, "bn_max": 128, "bk": 128, "stages": 6, "warps": 4, "pdl": True},
]  # fmt: skip

# h200 sxm; read from the device when there is one
DEFAULT_SMS = 132
# pipeline shared memory per program, below sm_90's 227 kb with room for the epilogue's layout conversion
SMEM_BUDGET = 200 * 1024
# the shortest row slab
MIN_ROWS = 16
# the narrowest k box
MIN_BK = 32
# output elements per program of the sum launch
SUM_BLOCK = 1024
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers and which has no grid
# dependency control
_D3T_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))
# the installed triton exposes the griddepcontrol instructions
_D3T_HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")


def _d3t_alloc(size: int, alignment: int, stream):
    """scratch for the device-side descriptors (128 bytes each, two per program), allocated per launch through torch,
    so a cuda graph capture takes it from the graph's pool."""
    return torch.empty(size, device="cuda", dtype=torch.int8)


@functools.lru_cache(maxsize=None)
def _d3t_pdl_ready(device_index: int) -> bool:
    """the installed triton takes the launch_pdl option and the gpu has grid dependency control (sm_90 and up)."""
    if _D3T_INTERPRETED.value or not _D3T_HAS_GDC:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
            return False
    except Exception:
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@triton.jit
def _d3t_rne(v):
    """fp32 to the nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _d3t_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a [R, BK] and b [BK, C]: exact products, fp32 sums."""
    if _D3T_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _d3t_launch_dependents(PDL: tl.constexpr):
    if PDL:
        if not _D3T_INTERPRETED:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _d3t_wait(PDL: tl.constexpr):
    if PDL:
        if not _D3T_INTERPRETED:
            tl.extra.cuda.gdc_wait()


@triton.jit
def _d3t_split_kernel(x_ptr, w_ptr, out_ptr, part_ptr, M, N, K, R, S, KB, stride_xm, stride_wn, BN: tl.constexpr,
                      BK: tl.constexpr, MP: tl.constexpr, SPLIT: tl.constexpr, USE_TD: tl.constexpr,
                      PDL: tl.constexpr):  # fmt: skip
    # the sum launch may be scheduled once every program of this grid has started; it waits for this grid's end
    _d3t_launch_dependents(PDL)
    r = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)
    # this program's slab, weight rows [r0, r0 + rows) (at most BN of them), and its k blocks [kb_lo, kb_hi)
    r0 = r * N // R
    rows = (r + 1) * N // R - r0
    kb_lo = s * KB // S
    kb_hi = (s + 1) * KB // S
    offs_r = tl.arange(0, BN)
    offs_m = tl.arange(0, MP)
    r_ok = offs_r < rows
    m_ok = offs_m < M
    acc = tl.zeros([BN, MP], dtype=tl.float32)
    if USE_TD:
        # the slab's own rows bound its descriptor, so a box never reaches the next slab's rows
        w_desc = tl.make_tensor_descriptor(w_ptr + r0 * stride_wn, shape=[rows.to(tl.int32), K], strides=[stride_wn, 1],
                                           block_shape=[BN, BK])  # fmt: skip
        x_desc = tl.make_tensor_descriptor(x_ptr, shape=[M, K], strides=[stride_xm, 1], block_shape=[MP, BK])
        for kb in range(kb_lo, kb_hi):
            a = w_desc.load([0, kb * BK])
            b = x_desc.load([0, kb * BK])
            acc = _d3t_mma(a, tl.trans(b), acc)
    else:
        offs_k = tl.arange(0, BK)
        a_ptrs = w_ptr + (r0 + offs_r)[:, None] * stride_wn + offs_k[None, :]
        b_ptrs = x_ptr + offs_m[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
        for kb in range(kb_lo, kb_hi):
            k0 = kb * BK
            k_ok = offs_k < K - k0
            a = tl.load(a_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0)
            b = tl.load(b_ptrs + k0, mask=k_ok[:, None] & m_ok[None, :], other=0.0)
            acc = _d3t_mma(a, b, acc)
    cols = offs_m[None, :].to(tl.int64) * N + (r0 + offs_r)[:, None]
    keep = r_ok[:, None] & m_ok[None, :]
    if SPLIT:
        # fp32 partial s of the slab's columns: part [S, M, N]
        tl.store(part_ptr + (s * M).to(tl.int64) * N + cols, acc, mask=keep)
    else:
        tl.store(out_ptr + cols, _d3t_rne(acc).to(tl.bfloat16), mask=keep)


@triton.jit
def _d3t_sum_kernel(part_ptr, out_ptr, total, S, BLOCK: tl.constexpr, PDL: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < total
    # the split launch writes the partials: every read of them follows its end
    _d3t_wait(PDL)
    acc = tl.load(part_ptr + offs, mask=ok, other=0.0)
    for s in range(1, S):
        acc += tl.load(part_ptr + s * total + offs, mask=ok, other=0.0)
    tl.store(out_ptr + offs, _d3t_rne(acc).to(tl.bfloat16), mask=ok)


def _sm_count(device: torch.device) -> int:
    if device.type == "cuda":
        return torch.cuda.get_device_properties(device).multi_processor_count
    return DEFAULT_SMS


def _plan(n: int, k: int, m: int, sms: int, split: int, x_cap: float, min_k: int, bn_max: int,
          bk: int) -> tuple[int, int, int, int]:  # fmt: skip
    """(row slabs R, k splits S, the slab box BN, k blocks KB) for one shape, from the shape and the config only."""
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


def _box_k(t: torch.Tensor, k: int, bk: int) -> int:
    """the widest k box from bk down to MIN_BK that a descriptor over t moves exactly (16-byte aligned base and rows,
    whole boxes), or 0."""
    if t.data_ptr() % 16 or t.stride(0) % 8 or k % 8:
        return 0
    return next((b for b in (bk, bk // 2, bk // 4) if b >= MIN_BK and k % b == 0), 0)


def run(inputs: dict, state, split: int = 4, x_cap: float = 0.5, min_k: int = 0, bn_max: int = 128, bk: int = 64,
        stages: int = 10, warps: int = 4, pdl: bool = True) -> torch.Tensor:  # fmt: skip
    x, w = inputs["x"], inputs["w"]
    if x.stride(1) != 1:
        x = x.contiguous()
    m, k = x.shape
    n = w.shape[0]
    assert 1 <= m <= 64, "decode batches only (m <= 64); larger batches stay on stock"
    assert w.stride(1) == 1 and w.shape[1] == k, "w [n, k] with a contiguous last dimension"
    box = min(_box_k(w, k, bk), _box_k(x, k, bk))
    use_td = box > 0
    bk_run = box if use_td else bk
    r, s, bn, kb = _plan(n, k, m, _sm_count(x.device), split, x_cap, min_k, bn_max, bk_run)
    mp = 16 if m <= 16 else 32 if m <= 32 else 64
    depth = max(2, min(stages * (bk // bk_run), SMEM_BUDGET // ((bn + mp) * bk_run * 2)))
    if use_td and x.is_cuda:
        triton.set_allocator(_d3t_alloc)
    # the instructions are compiled whenever the installed triton has them; the launch attribute only on a gpu that
    # takes it
    use_gdc = bool(pdl) and _D3T_HAS_GDC and s > 1
    dependent = {"launch_pdl": True} if use_gdc and x.is_cuda and _d3t_pdl_ready(x.device.index or 0) else {}
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    part = torch.empty((s, m, n), dtype=torch.float32, device=x.device) if s > 1 else out
    _d3t_split_kernel[(r, s)](
        x, w, out, part, m, n, k, r, s, kb, x.stride(0), w.stride(0), BN=bn, BK=bk_run, MP=mp, SPLIT=s > 1,
        USE_TD=use_td, PDL=use_gdc, num_warps=warps, num_stages=depth,
    )  # fmt: skip
    if s > 1:
        _d3t_sum_kernel[(triton.cdiv(m * n, SUM_BLOCK),)](
            part, out, m * n, s, BLOCK=SUM_BLOCK, PDL=use_gdc, num_warps=4, **dependent,
        )  # fmt: skip
    return out
