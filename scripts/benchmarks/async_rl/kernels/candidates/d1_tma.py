"""dense_decode as one launch of equal row slabs whose weight and x tiles are moved by tma boxes.

the grid and the math are candidates/d1_slab.py's: P programs (the sm count), program p owns weight rows
[p n / P, (p + 1) n / P), one contiguous run of rows * k * 2 bytes, walks the full k and finishes its output columns,
with one bf16 mma per k step into a [BN, MP] fp32 accumulator (weight rows on the mma's wide side) and one
round-to-nearest-even bf16 store. what changes is how the tiles reach shared memory: each program builds two device-side
tensor descriptors, one over its own slab ([rows, k], so the box's rows past the slab are out of bounds: zero-filled by
the hardware and never fetched) and one over x ([m, k], rows past m likewise), and each k step is one bulk tensor copy
of a [BN, BK] weight box and one of an [MP, BK] x box, issued by one thread, completed on an mbarrier, num_stages deep.
no per-thread addresses or masks, and the copies run while the warps do the mma.

a descriptor is used only where it is exact on hopper: 16-byte aligned bases and row strides (k % 8 == 0) and the k
loop a whole number of boxes (k % BK == 0): a descriptor feeding tl.dot is known to miscompile on a partial box
(vllm fused_moe.py). at the bench shapes every k but down's (1056 = 4.125 x 256) is a multiple of BK = 256, so five of
the six shapes stream through tma; down, and any other shape, takes the same kernel with masked cp.async pointer loads
(USE_TD false).

products: compiled, tl.dot takes the bf16 tiles, a bf16 mma with an fp32 accumulator (cublas's math for a bf16 linear).
triton's cpu interpreter multiplies bf16 dot operands as raw 16-bit integers, so under the interpreter only
(TRITON_INTERPRET, read at import) the tiles are widened to fp32 at tf32: exact products, fp32 sums in both paths.
"""

import os

import torch
import triton
import triton.language as tl

TARGET = "dense_decode"
NAME = "d1-row-slab-tma"
BUILDS_ON = [
    "torch.nn.functional.linear (vLLM v0.32.0 UnquantizedLinearMethod, cuBLASLt): the math, fp32 accumulation and one "
    "bf16 rounding of the [m, n] output",
    "kernel swarm pass 2, candidates/d1_slab.py (D1): the equal row slabs, one per sm, full k, one launch",
    "kernel swarm pass 2, candidates/s6_tma_stream.py (S6): device-side tl.make_tensor_descriptor tiles in a pipelined k "
    "loop, the exactness gate (aligned strides, whole boxes) and the per-launch torch scratch allocator",
    "vLLM v0.32.0 fused_moe.py USE_TD path and vllm/triton_utils/allocation.py set_triton_allocator: descriptors dropped "
    "when K is not a multiple of BLOCK_SIZE_K; the torch-backed scratch a device-side descriptor needs",
    "kernel swarm pass 2, candidates/s4_swapab.py (S4): swap-ab, and the bf16 mma compiled with the operands widened "
    "under triton's cpu interpreter only; pass 1 s5_nosort_stream (S5): rne to bf16 on the fp32 bits",
]

# CONFIGS[0] is the first timed. per_sm: slabs per sm, each at least min_rows rows; x_ratio > 0 lowers the slab count
# (to min_programs at least) until the x the l2 serves is at most x_ratio times the weight. bk: k box; stages: pipeline
# depth, lowered in run() where (BN + MP) * bk * 2 * stages would pass SMEM_BUDGET; warps per program
CONFIGS: list[dict] = [
    {"per_sm": 1, "min_rows": 16, "x_ratio": 0.0, "min_programs": 64, "bk": 256, "stages": 8, "warps": 4},
    {"per_sm": 1, "min_rows": 16, "x_ratio": 0.0, "min_programs": 64, "bk": 128, "stages": 10, "warps": 4},
    {"per_sm": 1, "min_rows": 16, "x_ratio": 1.0, "min_programs": 64, "bk": 256, "stages": 8, "warps": 4},
]  # fmt: skip

# h200 sxm; read from the device when there is one
DEFAULT_SMS = 132
# pipeline shared memory per sm, below sm_90's 227 kb with room for the epilogue's layout conversion
SMEM_BUDGET = 200 * 1024
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers
_D1T_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))


def _d1t_alloc(size: int, alignment: int, stream):
    """scratch for the device-side descriptors (128 bytes each, two per program), allocated per launch through torch,
    so a cuda graph capture takes it from the graph's pool."""
    return torch.empty(size, device="cuda", dtype=torch.int8)


@triton.jit
def _d1t_rne(v):
    """fp32 to the nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _d1t_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a [R, BK] and b [BK, C]: exact products, fp32 sums."""
    if _D1T_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _d1t_slab_kernel(x_ptr, w_ptr, out_ptr, M, N, K, P, stride_xm, stride_wn, stride_om, BN: tl.constexpr,
                     BK: tl.constexpr, MP: tl.constexpr, USE_TD: tl.constexpr):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    # this program's slab: weight rows [r0, r0 + rows), at most BN of them
    r0 = pid * N // P
    rows = (pid + 1) * N // P - r0
    offs_r = tl.arange(0, BN)
    offs_m = tl.arange(0, MP)
    offs_k = tl.arange(0, BK)
    r_ok = offs_r < rows
    m_ok = offs_m < M
    acc = tl.zeros([BN, MP], dtype=tl.float32)
    if USE_TD:
        # the slab's own rows bound its descriptor, so a box never reaches the next slab's rows
        w_desc = tl.make_tensor_descriptor(w_ptr + r0 * stride_wn, shape=[rows.to(tl.int32), K], strides=[stride_wn, 1],
                                           block_shape=[BN, BK])  # fmt: skip
        x_desc = tl.make_tensor_descriptor(x_ptr, shape=[M, K], strides=[stride_xm, 1], block_shape=[MP, BK])
        for k0 in range(0, K, BK):
            a = w_desc.load([0, k0])
            b = x_desc.load([0, k0])
            acc = _d1t_mma(a, tl.trans(b), acc)
    else:
        a_ptrs = w_ptr + (r0 + offs_r)[:, None] * stride_wn + offs_k[None, :]
        b_ptrs = x_ptr + offs_m[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
        for k0 in range(0, K, BK):
            k_ok = offs_k < K - k0
            a = tl.load(a_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0)
            b = tl.load(b_ptrs + k0, mask=k_ok[:, None] & m_ok[None, :], other=0.0)
            acc = _d1t_mma(a, b, acc)
    out = _d1t_rne(acc).to(tl.bfloat16)
    o_ptrs = out_ptr + offs_m[None, :].to(tl.int64) * stride_om + (r0 + offs_r)[:, None]
    tl.store(o_ptrs, out, mask=r_ok[:, None] & m_ok[None, :])


def _sm_count(device: torch.device) -> int:
    if device.type == "cuda":
        return torch.cuda.get_device_properties(device).multi_processor_count
    return DEFAULT_SMS


def _programs(n: int, m: int, sms: int, per_sm: int, min_rows: int, x_ratio: float, min_programs: int) -> int:
    """the slab count: per_sm per sm, or fewer where x_ratio caps the x the l2 serves (programs * m * k) at x_ratio
    times the weight (n * k), never below min_programs; slabs of at least min_rows rows."""
    programs = per_sm * sms
    if x_ratio > 0:
        programs = min(programs, max(min_programs, int(n * x_ratio) // m))
    return max(1, min(programs, triton.cdiv(n, min_rows)))


def _descriptor_ok(t: torch.Tensor, k: int, bk: int) -> bool:
    """a descriptor is exact here: 16-byte aligned base and rows, a whole number of k boxes."""
    return t.data_ptr() % 16 == 0 and t.stride(0) % 8 == 0 and k % 8 == 0 and k % bk == 0


def run(inputs: dict, state, per_sm: int = 1, min_rows: int = 16, x_ratio: float = 0.0, min_programs: int = 64,
        bk: int = 256, stages: int = 8, warps: int = 4) -> torch.Tensor:  # fmt: skip
    x, w = inputs["x"], inputs["w"]
    if x.stride(1) != 1:
        x = x.contiguous()
    m, k = x.shape
    n = w.shape[0]
    assert 1 <= m <= 64, "decode batches only (m <= 64); larger batches stay on stock"
    assert w.stride(1) == 1 and w.shape[1] == k, "w [n, k] with a contiguous last dimension"
    programs = _programs(n, m, _sm_count(x.device), per_sm, min_rows, x_ratio, min_programs)
    bn = max(16, triton.next_power_of_2(triton.cdiv(n, programs)))
    mp = 16 if m <= 16 else 32 if m <= 32 else 64
    use_td = _descriptor_ok(w, k, bk) and _descriptor_ok(x, k, bk)
    if use_td and x.is_cuda:
        triton.set_allocator(_d1t_alloc)
    depth = max(2, min(stages, SMEM_BUDGET // per_sm // ((bn + mp) * bk * 2)))
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _d1t_slab_kernel[(programs,)](
        x, w, out, m, n, k, programs, x.stride(0), w.stride(0), out.stride(0), BN=bn, BK=bk, MP=mp, USE_TD=use_td,
        num_warps=warps, num_stages=depth,
    )  # fmt: skip
    return out
