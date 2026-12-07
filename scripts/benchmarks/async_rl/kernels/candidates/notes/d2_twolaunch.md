# d2_twolaunch: dense MLP in two launches, activation fused into gate/up, w2 prefetched into L2

Key: `dense_mlp|row-slab-stream|two-launch-w2-prefetch`. File: `candidates/d2_twolaunch.py`. Agent: D2 `dense-mlp`,
pass 2 of run 20261206-224230.

## Data flow at M = 30 (K = 2816, N = 1056 per rank)

Bytes the work must move (harness `moved_bytes`): w13 11,894,784 + w2 5,947,392 + x and out 2 x 168,960 =
18,180,096 B. Stock: 590 us a step / 30 = 19.7 us a call, 0.92 TB/s, 19% of HBM.

1. `_d2t_gate_up_kernel`, grid (cdiv(1056, 8), cdiv(30, 32)) = (132, 1): one program per SM.
   - Program p stacks gate rows 8p..8p+7 and up rows 1056+8p..1056+8p+7 into a [16, 256] bf16 tile and streams it over
     K in 11 steps: 90,112 B of w13 per program, each byte read once. The tile loads evict_first.
   - x^T comes from L2 as [256, 32] tiles (rows 30 and 31 masked, never fetched): 168,960 B per program, 22.3 MB of L2
     reads in total. This is the design's cost; d2_splitk3 is the split-k answer to it.
   - bf16 mma (mma.sync m16n8k16 on sm_90; M = 16 is below wgmma's 64), fp32 accumulator [16, 32].
   - Epilogue: reshape/permute/split into gate [8, 32] and up [8, 32], rne, gelu, rne, x up, rne, bf16 store into
     act [30, 1056] (63,360 B in total, L2).
   - pf = 1: before its k loop each program issues 352 `prefetch.global.L2` (one per 128 B line) over a 45,056 B share
     of w2, so all of w2 (5.95 MB) is requested from HBM while w13 streams. Nothing waits on the prefetches.
2. `_d2t_down_kernel`, grid (cdiv(2816, 16), 1) = 176 programs (88 at bo = 32).
   - Program o streams w2 rows 16o..16o+15 over N in 5 steps of [16, 256] (33,792 B, from L2 after the prefetch),
     against act^T tiles [256, 32] from L2 (63,360 B per program, 11.2 MB in total; 5.6 MB at bo = 32).
   - One fp32 sum per output, rne, bf16 store of out [30, 2816].

Launches: 2 (stock: 3, gate_up GEMM, gelu_tanh_and_mul, down GEMM). No partials, no atomics. Every output has one fixed
summation order.

sm_90 build with the real launch's divisibility specialization (my own compile, CPU only, ptxas -v):
- Config 0 launch 1: 120 KB shared (5 buffers x 24 KB, 4 tiles in flight), 78 registers, no spills.
- Config 0 launch 2: 72 KB, 64 registers.
- Config 1 launch 2 (bo 32, br 128, 6 stages): 80 KB, 56 registers.
- Config 2 launch 1 (bh 16, bk 128, 6 stages): 80 KB, 50 registers.
- Without the divisibility hints (the harness's compile check) Triton emits no cp.async. The GPU's JIT gets them,
  since K, N, the strides, the prefetch share and the prefetch total are all multiples of 16 at the bench shape.

## Arithmetic

- HBM: 18.18 MB, each weight byte read once. L2 reads beside it: x 22.3 MB plus act 11.2 MB.
- Launch 1: about 4.5-5.5 us, bound by HBM (17.8 MB with the prefetch, at 80-85%) or by L2 (34 MB). Launch 2 from
  L2: about 2 us. Plus about 1.5 us of fill and launch gap for each launch.
- Expected: 9-10 us a call, 270-300 us a step against stock's 590, so 2.0-2.2x. That is 40-45% of HBM against
  stock's 19%.
- What the configs isolate:
  - 0: base;
  - 1: bo 32 (half the act reads, 88 programs);
  - 2: bh 16 (half the x reads, 66 programs);
  - 3: no prefetch;
  - 4: pdl with each launch-2 program prefetching its own rows before its griddepcontrol.wait;
  - 5: pdl with launch 1's prefetch.

## Exactness and breakage

- Products: on the GPU, bf16 x bf16 into fp32 (cublas's product). Under the interpreter the same tiles are widened to
  tf32, where a bf16 value enters unchanged. Sums are fp32 either way.
- Roundings: stock's three. Gate and up are each rounded to bf16 (the gate_up store). gelu(bf16 gate) is rounded to
  bf16, times bf16 up in fp32, rounded to bf16 (gelu_tanh_and_mul). Down is an fp32 sum rounded once. All of them use
  rne on the fp32 bits.
- The gelu is g / (1 + exp(-2u)). It equals 0.5 g (1 + tanh u) in real arithmetic. Large |g| gives g or -0, with no
  NaN.
- CPU: rel_l2 and max_rel equal the stock-roundings stand-in's on every fixture. Outside the harness I also ran the
  interpreter at m 64 / 40 / 33 / 2 (two token tiles), ragged k 184 and n 36, and the real k 2816 and n 1056 at m 33.
  Errors match the stand-in's to 1e-7 relative.
- Ragged N, K and M are masked, never fetched and never stored. M > 32 takes a second grid row: the second token tile
  re-reads its weight slab from L2.
- Offsets: int32, with 2n·k, k·n and m·max(k, n) < 2^31 asserted on the host. Prefetch addresses are clamped inside
  w2, and a non-contiguous w2 runs without the prefetch.
- Graph safety: grids and allocations come from shapes. There is no host sync, no prepare() (0 state bytes), no
  atomics and no data-dependent branch. pdl's wait precedes every read of the activation and every write in launch 2.
  A launch-2 program only takes a slot after every launch-1 program has started, so no wait can deadlock.

## Risks

- x's L2 traffic (22.3 MB at bh 8) may bound launch 1 above its HBM time. Config 2 halves it with 66 programs.
- The prefetch is a hint: hardware may drop part of it, which only moves time. It competes with w13 for HBM at the
  start of launch 1.
- pdl inside a CUDA graph capture is untested on this GPU stack. Configs 0-3 do not use it.
