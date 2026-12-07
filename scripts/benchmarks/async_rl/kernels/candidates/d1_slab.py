"""dense_decode as one launch of equal row slabs: every sm streams one contiguous slab of weight rows over the full k.

out [m, n] = x [m, k] @ w [n, k]^T at decode m (1 to 64) is a weight stream: the [n, k] bf16 weight is 6 to 26 mb and
x is 0.06 to 0.25 mb. so the grid is sized to the sms, not to a tile. program p of P owns weight rows
[p n / P, (p + 1) n / P) (floor division, so the slabs differ by at most one row) and walks the full k in BK steps: one
slab is one contiguous run of rows * k * 2 bytes, read once, and its output columns are finished in the same program,
so there is no split-k partial, no second launch and no reduction across programs. with P = the sm count (132 on an
h200) every sm streams the same number of bytes at every shape of the step: qkv_sliding 31-32 rows per slab, o_sliding
and down 21-22, qk_global 34-35, gate_up 16. a fixed tile height would leave sms idle or doubly loaded at these n (2816
rows in 32-row tiles is 88 programs; in 16-row tiles 176, 1.33 per sm).

each k step loads the slab's [BN, BK] weight tile (BN = the next power of two above the slab's rows; rows past the slab
are masked, so they are neither fetched nor stored) and the [MP, BK] tile of x (MP = 16, 32 or 64 rows, the masked rows
past m not fetched), and one mma adds w_tile @ x_tile^T into a [BN, MP] fp32 accumulator: the weight rows are the
mma's wide side (swap-ab), the few tokens its narrow side (a config puts the tokens on the m side instead, MP = 64, for
sm_90's warpgroup mma). both tiles are loaded in the orientation the mma takes them, so both go straight into the
software pipeline's shared-memory ring: num_stages keeps num_stages - 1 tiles in flight per program (cp.async on
sm_90). x is read once per program, so the l2 serves P * m * k * 2 bytes of x per call beside the weight: the fewest
any full-k design with every sm busy can read. configs trade that against sms: fewer slabs where x would pass a set
share of the weight's bytes, fixed 32-row slabs, or two programs per sm that share x's tiles through l1.

products: compiled, tl.dot takes the bf16 tiles as loaded, a bf16 mma with an fp32 accumulator, which is cublas's math
for a bf16 linear (fp32 accumulation, one bf16 store). triton's cpu interpreter multiplies bf16 dot operands as their
raw 16-bit integers, so under the interpreter only (TRITON_INTERPRET, read once at import) the same tiles are widened
to fp32 and multiplied at tf32, where a bf16 value enters unchanged: in both paths every product is exact and every sum
fp32. harness.py's sm_90 compile check builds the module in a process without TRITON_INTERPRET, so it compiles the bf16
path the gpu runs. the output is rounded to bf16 once, round-to-nearest-even written on the fp32 bits, which is what
cvt.rn.bf16.f32 does (the interpreter's own cast truncates).
"""

import os

import torch
import triton
import triton.language as tl

TARGET = "dense_decode"
NAME = "d1-row-slab"
BUILDS_ON = [
    "torch.nn.functional.linear (vLLM v0.32.0 UnquantizedLinearMethod, cuBLASLt): the math, fp32 accumulation and one "
    "bf16 rounding of the [m, n] output",
    "kernel swarm pass 2, candidates/s4_swapab.py (S4): the weight rows as the mma's wide side (swap-ab), and the bf16 "
    "mma compiled for the gpu with the operands widened to fp32 under triton's cpu interpreter only",
    "kernel swarm pass 1, candidates/s5_nosort_stream.py (S5): round-to-nearest-even to bf16 written on the fp32 bits",
    "Triton tutorial 03-matrix-multiplication: the pipelined k loop of masked tile loads into tl.dot",
]

# CONFIGS[0] is the first timed. per_sm: slabs per sm, each at least min_rows rows; x_ratio > 0 lowers the slab count
# (to min_programs at least) until the x the l2 serves is at most x_ratio times the weight; rows > 0: fixed slabs of
# that many rows (P = n / rows), the tile-per-program grid for comparison. swap: weight rows on the mma's wide side
# (true) or tokens on its m side; mp_min: the narrowest token tile (64 with swap false gives sm_90's warpgroup mma at
# every m). bk: k step; stages: pipeline depth, lowered in run() where (BN + MP) * bk * 2 * stages would pass
# SMEM_BUDGET; warps per program; x_l1: x tiles cached in l1, so the two programs per sm of per_sm 2 share them
CONFIGS: list[dict] = [
    {"per_sm": 1, "min_rows": 16, "x_ratio": 0.0, "min_programs": 64, "rows": 0, "swap": True, "mp_min": 16,
     "bk": 256, "stages": 8, "warps": 4, "x_l1": False},
    {"per_sm": 1, "min_rows": 16, "x_ratio": 1.0, "min_programs": 64, "rows": 0, "swap": True, "mp_min": 16,
     "bk": 256, "stages": 8, "warps": 4, "x_l1": False},
    {"per_sm": 2, "min_rows": 8, "x_ratio": 0.0, "min_programs": 64, "rows": 0, "swap": True, "mp_min": 16,
     "bk": 256, "stages": 4, "warps": 4, "x_l1": True},
    {"per_sm": 1, "min_rows": 16, "x_ratio": 0.0, "min_programs": 64, "rows": 0, "swap": False, "mp_min": 64,
     "bk": 128, "stages": 8, "warps": 4, "x_l1": False},
    {"per_sm": 1, "min_rows": 16, "x_ratio": 0.0, "min_programs": 64, "rows": 32, "swap": True, "mp_min": 16,
     "bk": 256, "stages": 8, "warps": 4, "x_l1": False},
    {"per_sm": 1, "min_rows": 16, "x_ratio": 0.0, "min_programs": 64, "rows": 0, "swap": True, "mp_min": 16,
     "bk": 128, "stages": 12, "warps": 4, "x_l1": False},
]  # fmt: skip

# h200 sxm; read from the device when there is one
DEFAULT_SMS = 132
# pipeline shared memory per program, below sm_90's 227 kb with room for the epilogue's layout conversion
SMEM_BUDGET = 200 * 1024
# true only under triton's cpu interpreter, whose dot reads bf16 operands as raw integers
_D1_INTERPRETED = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip().lower() in ("1", "true", "yes", "on"))


@triton.jit
def _d1_rne(v):
    """fp32 to the nearest bf16, ties to even, kept in fp32."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _d1_mma(a, b, acc):
    """acc + a @ b for bf16 tiles a [R, BK] and b [BK, C]: exact products, fp32 sums."""
    if _D1_INTERPRETED:
        acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _d1_xload(ptrs, mask, X_L1: tl.constexpr):
    """an x tile; with X_L1 the copy is cached in l1 (cp.async.ca), so programs sharing an sm can hit it there."""
    if X_L1:
        v = tl.load(ptrs, mask=mask, other=0.0, cache_modifier=".ca")
    else:
        v = tl.load(ptrs, mask=mask, other=0.0)
    return v


@triton.jit
def _d1_slab_kernel(x_ptr, w_ptr, out_ptr, M, N, K, P, stride_xm, stride_wn, stride_om, BN: tl.constexpr,
                    BK: tl.constexpr, MP: tl.constexpr, SWAP: tl.constexpr, X_L1: tl.constexpr):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    # this program's slab: weight rows [r0, r0 + rows), at most BN of them
    r0 = pid * N // P
    rows = (pid + 1) * N // P - r0
    offs_r = tl.arange(0, BN)
    offs_m = tl.arange(0, MP)
    offs_k = tl.arange(0, BK)
    r_ok = offs_r < rows
    m_ok = offs_m < M
    # each operand is loaded in the orientation the mma takes it (k along the inner axis of a, the outer axis of b),
    # so both loads go straight into the software pipeline's shared-memory buffers with no transpose in registers
    if SWAP:
        # weight rows on the mma's wide side, tokens on its narrow side: [BN, BK] @ [BK, MP]
        a_ptrs = w_ptr + (r0 + offs_r)[:, None] * stride_wn + offs_k[None, :]
        b_ptrs = x_ptr + offs_m[None, :].to(tl.int64) * stride_xm + offs_k[:, None]
        acc = tl.zeros([BN, MP], dtype=tl.float32)
    else:
        # tokens on the mma's m side (MP = 64 gives sm_90's warpgroup mma), weight rows on its n side
        a_ptrs = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :]
        b_ptrs = w_ptr + (r0 + offs_r)[None, :] * stride_wn + offs_k[:, None]
        acc = tl.zeros([MP, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_ok = offs_k < K - k0
        if SWAP:
            a = tl.load(a_ptrs + k0, mask=r_ok[:, None] & k_ok[None, :], other=0.0)
            b = _d1_xload(b_ptrs + k0, k_ok[:, None] & m_ok[None, :], X_L1)
        else:
            a = _d1_xload(a_ptrs + k0, m_ok[:, None] & k_ok[None, :], X_L1)
            b = tl.load(b_ptrs + k0, mask=k_ok[:, None] & r_ok[None, :], other=0.0)
        acc = _d1_mma(a, b, acc)
    out = _d1_rne(acc).to(tl.bfloat16)
    if SWAP:
        o_ptrs = out_ptr + offs_m[None, :].to(tl.int64) * stride_om + (r0 + offs_r)[:, None]
        tl.store(o_ptrs, out, mask=r_ok[:, None] & m_ok[None, :])
    else:
        o_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + (r0 + offs_r)[None, :]
        tl.store(o_ptrs, out, mask=m_ok[:, None] & r_ok[None, :])


def _sm_count(device: torch.device) -> int:
    if device.type == "cuda":
        return torch.cuda.get_device_properties(device).multi_processor_count
    return DEFAULT_SMS


def _programs(n: int, m: int, sms: int, per_sm: int, min_rows: int, x_ratio: float, min_programs: int,
              rows: int) -> int:  # fmt: skip
    """the slab count: per_sm per sm, or fewer where x_ratio caps the x the l2 serves (programs * m * k) at x_ratio
    times the weight (n * k), never below min_programs; slabs of at least min_rows rows. rows > 0: fixed slabs."""
    if rows:
        return triton.cdiv(n, rows)
    programs = per_sm * sms
    if x_ratio > 0:
        programs = min(programs, max(min_programs, int(n * x_ratio) // m))
    return max(1, min(programs, triton.cdiv(n, min_rows)))


def run(inputs: dict, state, per_sm: int = 1, min_rows: int = 16, x_ratio: float = 0.0, min_programs: int = 64,
        rows: int = 0, swap: bool = True, mp_min: int = 16, bk: int = 256, stages: int = 8, warps: int = 4,
        x_l1: bool = False) -> torch.Tensor:  # fmt: skip
    x, w = inputs["x"], inputs["w"]
    if x.stride(1) != 1:
        x = x.contiguous()
    m, k = x.shape
    n = w.shape[0]
    assert 1 <= m <= 64, "decode batches only (m <= 64); larger batches stay on stock"
    assert w.stride(1) == 1 and w.shape[1] == k, "w [n, k] with a contiguous last dimension"
    programs = _programs(n, m, _sm_count(x.device), per_sm, min_rows, x_ratio, min_programs, rows)
    bn = max(16, triton.next_power_of_2(triton.cdiv(n, programs)))
    mp = max(mp_min, 16 if m <= 16 else 32 if m <= 32 else 64)
    # the pipeline's buffers within SMEM_BUDGET per sm, shared by the per_sm programs an sm holds
    depth = max(2, min(stages, SMEM_BUDGET // per_sm // ((bn + mp) * bk * 2)))
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _d1_slab_kernel[(programs,)](
        x, w, out, m, n, k, programs, x.stride(0), w.stride(0), out.stride(0), BN=bn, BK=bk, MP=mp, SWAP=swap,
        X_L1=x_l1, num_warps=warps, num_stages=depth,
    )  # fmt: skip
    return out
