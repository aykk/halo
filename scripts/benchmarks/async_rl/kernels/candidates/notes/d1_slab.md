# d1_slab: dense_decode as one launch of equal row slabs (D1 dense-skinny, run 20261206-224230 pass 2)

Key: `dense_decode|row-slab|one-launch-bf16-mma`. File `candidates/d1_slab.py`, NAME `d1-row-slab`.

## Data flow at M = 30 (CONFIGS[0])

out [m, n] = x [m, k] @ w [n, k]^T. One launch of P programs, P = the sm count (132), capped at n / 16 slabs. Program p
owns weight rows [p n / P, (p + 1) n / P): one contiguous run of rows * k * 2 bytes. It walks k in 256-wide steps; each
step cp.async-copies the slab's [BN, 256] weight tile and x's [MP, 256] tile (MP = 32 at m = 30; rows past m and past
the slab are masked: not fetched, not stored) into the software pipeline's shared-memory ring, and one bf16 mma adds
w_tile @ x_tile^T into a [BN, MP] fp32 accumulator. After the last step the accumulator is rounded to bf16 once (rne on
the fp32 bits) and stored as out[:, slab]. No partials, no second launch, no reduction across programs.

| shape (count) | n x k | P | rows per slab | BN | weight bytes per program | depth | mma | regs |
|---|---|---|---|---|---|---|---|---|
| qkv_sliding (25) | 4096 x 2816 | 132 | 31-32 | 32 | 180 KB | 6 | mma.sync m16n8k16 | 119 |
| o_sliding (25) | 2816 x 2048 | 132 | 21-22 | 32 | 90 KB | 6 | mma.sync | 119 |
| qk_global (5) | 4608 x 2816 | 132 | 34-35 | 64 | 197 KB | 4 | wgmma | 113 |
| o_global (5) | 2816 x 4096 | 132 | 21-22 | 32 | 180 KB | 6 | mma.sync | 119 |
| gate_up (30) | 2112 x 2816 | 132 | 16 | 16 | 90 KB | 8 | mma.sync | 96 |
| down (30) | 2816 x 1056 | 132 | 21-22 | 32 | 46 KB | 6 | mma.sync | 119 |

A fixed tile height cannot fill the sms at these n: 32-row tiles give 88 programs at n = 2816 and 66 at n = 2112;
16-row tiles give 176 at n = 2816 (1.33 per sm). Equal slabs give every sm the same bytes at every shape.

Bytes in flight per sm: (depth - 1) weight tiles of rows x 512 B: 44-80 KB (qkv 5 x 16 KB, down 5 x 11 KB, gate_up
7 x 8 KB), against about 33 GB/s x ~1 us of hbm latency = ~33 KB needed per sm at 4.3 TB/s. down (k = 1056) has 5 k
steps, so its whole slab is requested in the prologue.

## Arithmetic

- Bytes a step (moved_bytes): weights 1,645,445,120 B + x and out 37,804,800 B = 1,683,249,920 B; 350.7 us at
  4.8 TB/s. Stock (F.linear, cuBLAS) 902 us at m = 30 cold = 38.9% of hbm.
- Launches: 1 per call, 120 a step (stock: 1 per call too).
- Model: t = sum over calls of (t0 + bytes / (0.85 x 4.8 TB/s)), t0 = 2 us per launch for launch latency, first-load
  latency and drain (the round-1 tuned-stock moe fit gives ~18 us over 5 kernels): 240 + 412.6 = 653 us = 1.38x stock,
  52% of hbm by moved bytes.
- The l2 also serves x once per program: P x m x k x 2 bytes a call, 2,156,774,400 B a step at P = 132 (x / weight
  0.86 at qk_global, 0.97 at qkv_sliding, 1.41 at o_* and down, 1.88 at gate_up). That is the fewest any full-k
  one-launch design reads with every sm busy (each sm needs all of x). If the l2 delivers ~7 TB/s in all, weights plus
  x take 543 us: 783 us = 1.15x. CONFIGS[1] caps x at the weight's bytes (P = 70 at gate_up, 93 at n = 2816), CONFIGS[4]
  uses fixed 32-row slabs (x / w 0.94), CONFIGS[2] puts two programs on each sm reading x through l1 (cp.async.ca).
- Expected: 1.15x to 1.38x at m = 30 and 32; Gate 3's 1.10x holds at both ends.

## Configs (all pass check; every specialization of the sweep m = 1, 8, 16, 24, 30, 32, 48, 64 at the six bench shapes
## compiled for sm_90 by hand with the bench's 16-divisibility: 27 specializations, at most 204,800 B shared, both
## loads cp.async-pipelined in every one, spills at most 12 B in four m <= 16 or m = 64 specializations)

0. balanced, P = 132, bk 256, stages 8 (capped by the 200 KB budget), swap-ab, 4 warps.
1. as 0, P lowered so x <= weight bytes (min 64 programs).
2. two programs per sm (slabs of 8+ rows), x tiles cached in l1 so the pair shares them, depth within 100 KB each.
3. tokens on the mma's m side, MP = 64 at every m (sm_90 wgmma for every slab height), bk 128.
4. fixed 32-row slabs (88 / 66 / 128 / 144 programs): the tile-per-program grid.
5. as 0 with bk 128 and up to 12 stages.

## Exactness

bf16 mma, fp32 accumulation over k, one rne rounding to bf16: cuBLAS's math for a bf16 linear. Under the cpu
interpreter only (TRITON_INTERPRET at import) the dot widens the bf16 tiles to fp32 at tf32: exact products, fp32 sums.
At the six real shapes and m = 1, 17, 30 and 64, run under the interpreter, every config's rel_l2 to fp32 truth equals
the rne-rounded exact product's (0.00164-0.00170) to 2e-5. Deterministic: one program owns each output element and
its k order is fixed. prepare(): none. Graph-safe: shapes and the sm count only; one torch.empty per call.

## Risks

- The l2 traffic for x (1.3x the weight bytes over a step at P = 132) may cap the stream below 85% of hbm.
- t0 per launch is a fit from moe rows, not measured for this kernel.
- The interpreter checks the widened path; the gpu runs the bf16 mma path (compiled by the harness's sm_90 check).
- Two-per-sm (config 2) needs the scheduler to co-locate them; at m = 64 its depth drops to 2.
