# p3b_balpre: balanced 16-route blocks, PDL, the down gemm's first w2 tile loaded before the wait

Key: `moe_decode|padded-swap-ab|pdl-prewait-balanced`. File: `candidates/p3b_balpre.py`. Agent: P3B (moe-bandwidth),
pass 3 of run 20261206-224230. Starts from s5_swapscan_pdl config 2 (1.021 / 1.029 / 1.047 / 0.948 at M = 30 / 32 /
8 / 64) and keeps its kernels and tiles (bf16 wgmma, swap-ab, stacked [gate; up] tile, bk 128, bo 64 x 4 tiles, s2 2,
PDL on launches 2 and 3).

## What changes, and why it should move the number

1. **Work balanced by block, not by expert (the M = 64 loss).** s5_swapscan_pdl gives each expert one program per
   slab. An expert with more than 16 routes runs its down slab once per 16 routes inside one program (twice the
   program's length) and its gate/up slab through a 64-wide branch with 3 stages and 165 registers. At M = 64 the
   bench's routing gives 1 to 5 such experts (counts 17 to 29, from inputs.py's trained routing over six seeds), and a
   long program dispatched late is the launch's tail. Fit through s5_swapscan_pdl's M = 8 and M = 30 rows (11.5 us +
   bytes / 3.94 TB/s) predicts 164.0 us at M = 64; it measured 178.6. The 14.6 us excess is that tail. Here every
   program rebuilds moe_align_block_size's padded layout (s4_swapab's fused align: histogram of the flat ids, whole
   16-route blocks per expert, prefix sums) and takes one block of at most 16 routes, so every program carries the same
   weight bytes; a heavy expert's two blocks are adjacent (programs b*11 + t and (b+1)*11 + t) and stream the same
   slab side by side through L2. s4_swapab, which balances this way, measured 171.1 us at M = 64 against s5_swapscan's
   180.4 with the same three launches.
2. **Launch 2 loads its first w2 tile before griddepcontrol.wait (`pre`).** Under PDL a launch-2 program is scheduled
   once every launch-1 program has started, into a slot that one of launch 1's last programs freed. In
   s5_swapscan_pdl it scans the ids and then idles at the wait; its weight stream starts only when launch 1 has
   completed, behind the activation load (an l2 round trip) and the first tile's hbm latency. Here the program builds
   its layout from topk_ids (written before launch 1 began), loads its first [64, 384] tile of w2[expert] (45 KB of
   live bytes) into registers, finds its routes and routed weights, and only then waits. The resident programs' first
   tiles stream during launch 1's tail, and at release each program multiplies a tile it already holds while the
   activation loads.
3. **Idle blocks at the end of the grid.** Blocks past the count end after the histogram; they sit after every live
   program in launch order (s5 interleaves its 440 idle expert programs with the live ones).

What it does not change: the gate/up and down tile shapes, the roundings, the slot sum, the launch count.

## Data flow at M = 30 (K = 2816, N = 352, E = 128, top-8, 240 routes; 85 experts hit in the pass-2 round's set)

1. Gate/up, grid (11 slabs, max_blocks = min(240, 15 + 128) = 143) = 1573 programs. Every program: one 512-wide masked
   load of the flat ids (2 KB, l2), tl.histogram into 128 bins, blocks = cdiv(count, 16), cumsum, block count; at
   M = 30 every expert has at most 16 routes, so 85 blocks: 935 live programs, 638 end after the histogram (all after
   the live ones). A live program finds its expert (the number of block ends <= b) and its routes (a [64, 8] id tile,
   per-token hit and slot, cumsum, a [16, 64] select), then streams 32 gate + 32 up rows of w13[e]: 64 x 2816 x 2 =
   360,448 B in 22 steps of a [64, 128] tile (16 KB) against the [128, 16] gathered x columns (4 KB, l2), one wgmma
   m64 n16 per step, 4 tiles ahead at s1 5. Epilogue: split, rne, gelu rne, times up rne, bf16 store of act[token * 8
   + slot, 32 columns].
2. Down, grid (11 groups of 256 rows, 143) with launch_pdl: the same layout and routes; tile 0 of w2 into registers
   before the wait (pre 1); after the wait, act [256 + 128, 16] (11 KB live, l2) once, then 4 tiles of [64, 384] (45 KB
   live each, one contiguous run of 64 whole rows), one 2-dot wgmma per tile, routed weight x fp32 sum, rne, bf16 y
   store. 935 live programs x 180,224 B.
3. Slot sum, grid (30, 6) (bc 512) or (30, 11) (bc 256) with launch_pdl: waits, then each token's 8 slot rows of y summed
   in fp32 in slot order, rounded once.

Programs on 132 SMs: gate/up 100 KB shared at s1 5 (2 per SM, 264 resident, 935 live = 3.5 rounds), 60 KB at s1 3
(3 per SM, 396 resident, 2.4 rounds); down 110 KB (2 per SM, 264 resident). Registers (sm_90 build with the real
16-divisibility, TRITON_DUMP_PTXAS_LOG): gate/up 64 (the 64-wide branch is gone; s5 needed 165), down 138 with pre 1
and 72 without, no spills.

## Arithmetic

Bytes: weights once per hit expert, 5,947,392 B each (w13 3,964,928 + w2 1,982,464): M = 30 85 experts = 505.5 MB;
M = 32 92 = 547.2 MB; M = 64 101 = 600.7 MB (the pass-2 round's pct_hbm of s5_swapscan_pdl back-computed). At M = 64 the
second blocks of the 1 to 5 heavy experts re-read their slabs side by side: up to 5 x 5.95 = 30 MB from l2, under 18 MB
from hbm in the worst case. Extra hbm traffic: act 0.17 MB and y 1.35 MB written and read, out 0.17 MB at M = 30
(3.0 MB, 0.6%); at M = 64 act 0.36 MB, y 2.9 MB (6.3 MB, 1.0%).

Launches: 3 (launch 1 in plain stream order; 2 and 3 with launch_pdl).

Expected time, on s5_swapscan_pdl config 2's measured fit (11.5 us + bytes / 3.94 TB/s, 82% marginal):
- M = 30: 139.9 us measured for the base; pre removes the w2 ramp at the 1 -> 2 boundary and moves up to 264 x 48 KB =
  12.7 MB into launch 1's tail: 1 to 2.5 us. The histogram adds an ids round trip per program that the 64-register
  gate/up program hides behind its co-resident program (s4_swapab config 2 with the same fused align matched
  s5_swapscan config 2 at M = 30: 142.3 against 142.6 us). Central 138 us = 1.035x tuned stock (142.8), 76.4% of hbm;
  1.05x needs 136.0 us.
- M = 32: 148.6 measured base, central 146.5 us = 1.044x (152.9).
- M = 64: the fit's 164.0 us plus up to 4.5 us of heavy-expert re-reads, minus the prefetch: 163 to 168 us =
  1.01x to 1.04x tuned stock (169.3), against 0.948x for the base. This is the change the M = 64 steer asks for.
- M = 8: 44 experts, no heavy expert; about the base's 82.4 us = 1.05x (86.3).

## Configs (6) and why each is there

| # | s1 (m <= 32 / m > 32) | pre | other | question it answers |
|---|---|---|---|---|
| 0 | 5 / 5 | 1 | | central: s5_swapscan_pdl config 2's tiles plus balance plus prefetch |
| 1 | 3 / 3 | 1 | | gate/up at 3 per SM (60 KB): s4_swapab's stages1 3 won over stages1 4 by 3% |
| 2 | 5 / 5 | 0 | | the prefetch's worth: same kernels, tile 0 inside the pipeline |
| 3 | 5 / 3 | 1 | bc 256 | occupancy chosen by m (deep pipeline at 30/32, 3 per SM at 64) and a 330-program slot sum |
| 4 | 3 / 5 | 1 | | the reverse m switch, so configs 0, 1, 3, 4 cover both occupancies at both batch regimes |
| 5 | 5 / 5 | 1 | tiles2 3 | 192-row down programs (15 groups, 1275 at M = 30, 135 KB each): a shorter launch-2 tail |

## Exactness

Same products, sums and roundings as s5_swapscan_pdl: bf16 x bf16 into fp32 (the tf32-widened dot under the
interpreter, exact for bf16), gate/up summed over k in ascending 128-wide steps, the down reduction over columns [0, 256)
then [256, 352) in one accumulator, rne at stock's four points, the slot sum in fp32 in slot order. A block's routes are
ranked in token order; a token routes to an expert at most once, so every (token, slot) lands in exactly one block and
every act row, y row and output element is written each call. The register tile of pre 1 covers rows o_first .. +63
only, and the pipelined loop starts at tile 1, so no row is computed twice or skipped; the tiles are independent output
rows, so the order in which they run changes no sum.

## Server fit

- Graph-safe: grids, allocations and the tile choice come from shapes (rows > split picks s1_big); the block search,
  the idle exit and the wait are device control flow. No host sync, no atomics (tl.histogram counts are integers).
- PDL rule: launch 1 has no launch_pdl attribute, so it starts after the previous kernel completes; it only executes
  launch_dependents, which allows launch 2 to be scheduled. Every read of a buffer another launch of this call writes
  (act, y) follows griddepcontrol.wait, which returns once the prior grid has completed and its writes are visible. The
  reads before the wait are topk_ids, topk_weights and w2, all written before launch 1 began.
- prepare() is absent; state 0 bytes. Deterministic: one program per output element, fixed sum orders.
- M = 1 to 64 (asserted <= 64 and pairs <= 512), any k and n <= na + nb, e <= 128 in one histogram width (bins grows to
  the next power of two past 128).

## Risks

- The prefetch only pays where launch 1's tail leaves hbm idle; if the hardware already keeps it busy, config 2 (pre 0)
  will measure the same as config 0.
- A down program holds its 45 KB register tile through the route search and the wait (138 registers, 2 per SM still
  fit: 2 x 128 x 144 < 65536).
- Every program pays a histogram before its first weight load; at M = 30 1573 gate/up programs do it, 638 of them for
  nothing (they end in the tail, where slots free up anyway).
- The bf16 path runs only on the GPU; CPU parity runs the widened path. GPU-only behaviour (PDL, register tile across
  the wait) is checked only by the round's parity and graph replay.
