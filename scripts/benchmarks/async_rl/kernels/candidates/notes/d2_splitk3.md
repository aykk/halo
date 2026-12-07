# d2_splitk3: dense MLP with gate/up split over k, fixed-order combine with the activation, down; three launches

Key: `dense_mlp|split-k|three-launch-pdl`. File: `candidates/d2_splitk3.py`. Agent: D2 `dense-mlp`, pass 2 of run
20261206-224230.

## Why split k here

A gate/up grid of column slabs alone must split N 132 ways to fill the SMs. That makes every program read all of x
from L2: 132 x 168,960 B = 22.3 MB beside 11.9 MB of w13 at M = 30 (d2_twolaunch). With S k splits, the same 132
programs read x over their k range only, so x's L2 bytes drop by S. The price is fp32 partials (1 MB, L2) and one more
launch, which pdl hides.

## Data flow at M = 30 (K = 2816, N = 1056)

1. `_d2s_gate_up_split_kernel`, grid (cdiv(1056, 32), 4, 1) = 132 programs.
   - Program (p, s) stacks gate rows 32p..32p+31 and the matching up rows into a [64, 64] tile. It streams k blocks
     11s..11s+10 (704 columns): 90,112 B of w13 and 42,240 B of x (5.6 MB of x in total).
   - bf16 wgmma m64n32k16 (64 weight rows), 5 tiles in flight (6 stages, 72 KB shared, 48 registers).
   - It stores the fp32 sums as partial s: part [4, 30, 2112], 1,013,760 B in total.
2. `_d2s_act_kernel`, grid (cdiv(1056, 256), 30) = 150 programs.
   - Each adds the 4 partials of 256 gate and 256 up values in split order, in fp32 (8 KB read, L2).
   - Then rne, gelu, rne, x up, rne, and a bf16 store into act [30, 1056] (63,360 B in total).
3. `_d2s_down_kernel`, grid (176, 1): d2_twolaunch's down kernel. w2 rows 16o..16o+15 over N against act from L2,
   with one bf16 store per output.

Launches: 3. With pdl (configs 0, 2, 3, 4), launches 2 and 3 get the programmatic-serialization attribute:
- Launches 1 and 2 call griddepcontrol.launch_dependents at their start.
- Launch 2 waits before it reads the partials.
- Launch 3 first prefetches its own w2 rows into L2 (pf = 2, 264 lines a program), then waits before it reads act.
- So launch 3's w2 fetch and both launch gaps overlap launch 1's stream.

With pf = 1 and no pdl (config 1), launch 1's programs prefetch w2 in 132 shares instead.

## Arithmetic

- HBM: 18.18 MB (harness moved_bytes), each weight byte read once.
- L2 beside it:
  - x: 5.6 MB at S = 4 (11.2 MB at bh 16, S = 2);
  - partials: 1 MB written, then read;
  - act: 11.2 MB read by launch 3 (5.6 MB at bo 32).
- Without pdl: launch 1 takes about 3.5-4.5 us (HBM, 80-85%), launch 2 about 1 us, launch 3 from L2 about 2 us. Add
  about 1.5 us of fill and gap per launch: 11-12 us a call, 1.6-1.8x stock's 19.7 us.
- With pdl the two gaps and launch 3's w2 fetch leave the critical path: about 8-9 us a call, 2.2-2.4x. That is 42-47%
  of HBM against stock's 19%.
- What the configs isolate:
  - 0: base with pdl;
  - 1: no pdl, with launch 1's prefetch;
  - 2: S = 2 at bh 16 (mma.sync tiles of 32 rows, 0.5 MB of partials);
  - 3: bo 32;
  - 4: bh 16 at S = 4 (264 programs);
  - 5: plain (no prefetch, no pdl).

## Exactness and breakage

- Products: bf16 x bf16 into fp32 on the GPU, widened to tf32 under the interpreter, so they are exact either way.
- The k splits group the same fp32 products differently, as cublas's own split-k does. The split sums are added in
  split order 0..S-1, a fixed order for every element.
- Roundings follow stock (gate and up, gelu, product, down), with rne on the fp32 bits. The gelu is g / (1 + exp(-2u)).
- CPU: rel_l2 and max_rel equal the stock-roundings stand-in's on every fixture. Outside the harness I ran m 64 / 40 /
  33 / 2, ragged k 184 and n 36, and the real k 2816 and n 1056 at m 33. Errors match the stand-in's to 1e-7 relative.
- A split past K (k 352 at bk 64 and S 4: blocks 2 each, the last split starts at 384) runs no step and stores
  zeros, so the sum stays exact.
- Offsets: int32, with weights, activations and S·m·2n < 2^31 asserted. Prefetch addresses are clamped inside w2.
- Graph safety: shapes alone set the grids and allocations. There is no host sync, no prepare(), no atomics.
  - Every write in launches 2 and 3 comes after their wait, which follows the previous launch's completion.
  - Launch 1 runs in plain stream order, so the graph pool's reuse of a previous call's buffers is ordered.
  - A dependent program takes a slot only after every program of the launch before it has started, so no wait can
    deadlock.

## Risks

- Three launches: if pdl does not take effect in the server's graph, the extra launch costs about 1.5 us against
  d2_twolaunch.
- pdl in a CUDA graph capture is untested on this GPU stack. Configs 1 and 5 do not use it.
- The partials are 1 MB of fp32 per call, written and read in L2.
