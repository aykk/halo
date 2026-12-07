# p3b_persist: persistent gate/up and down launches, one pipeline across work items, balanced to one item / one tile

Key: `moe_decode|persistent-balanced|flat-pipeline-pdl`. File: `candidates/p3b_persist.py`. Agent: P3B
(moe-bandwidth), pass 3 of run 20261206-224230. Same math, tile shapes and launch count as s5_swapscan_pdl config 2
(bf16 wgmma, swap-ab, stacked [gate; up] tile, bk 128, bo 64 full-row w2 steps, PDL on launches 2 and 3); the change is
who runs which work, and how long a program lives.

## Where hbm idles in s5_swapscan_pdl config 2

Against the measured read ceiling (91% of 4.8 TB/s = 4.37 TB/s): M = 8 279.6 MB, 64.0 us ideal, 82.4 measured
(+18.4); M = 30 505.5 MB, 115.7 ideal, 139.9 measured (+24.2); M = 32 547.2 MB, 125.2, 148.6 (+23.4); M = 64
600.7 MB, 137.5, 178.6 (+41.1). Fit through M = 8 and 30: 11.5 us fixed + bytes / 3.94 TB/s. So two thirds of the
M = 30 gap scale with the bytes (82% marginal against 91%) and the rest is fixed; M = 64 adds a tail (heavy experts'
programs run twice as long, see notes/p3b_balpre.md).

What scales with the bytes is per program: 935 gate/up programs (360 KB, ~22 us each at 2 per SM) and 935 down programs
(180 KB, ~11 us) each start cold. Before its first weight byte arrives a program is dispatched, loads the ids (an l2
round trip), scans them and waits one hbm latency for its first tile; after its last tile it runs the epilogue with no
load in flight. That is about 2 to 3 us per program with nothing of its own in flight, 10 to 25% of a down program's
life, covered only by the one other program on the SM (s5's down kernel keeps one 48 KB tile ahead). Plus 440 idle
expert programs per launch that each hold a slot through a scan.

## The change

1. **Persistent programs.** Each gemm launch starts as many programs as the sms hold at once: sm count x programs per
   sm, the per-sm count read from the compiled kernel (shared memory + the 1 KB each block reserves, registers in
   256-register warp units, threads) and capped by the config's occ. A toolchain whose build comes out larger gets
   fewer programs, never a second wave. Each program builds the padded layout (histogram of the flat ids, whole
   16-route blocks per expert, prefix sums; s4_swapab's fused align) and loads the [64, 8] id tile once, then finds each
   item's expert and routes from registers.
2. **One pipeline across items.** Gate/up: tl.range(flatten=True) fuses the item loop and the k loop (Triton's
   persistent-matmul pattern). The sm_90 build shows one fused scf.for with the prologue's cp.async of 4 tiles and the
   epilogue under an scf.if inside the loop: the next item's first tiles (and its token columns) are in flight while
   the current item's last steps and gelu epilogue run. Down: a single loop over (block, 64-row tile) tiles, each step
   loading its activation columns (l2), its routed weights and one 64 x 352 w2 tile: no item boundary at all.
3. **Balanced by work.** Gate/up items (block, slab) are dealt round-robin (item j to program j mod nprog): item counts
   differ by at most one, and the 11 slabs of one block (shared x columns) and the two blocks of a heavy expert (shared
   weights) run in the same round. Down tiles share no sum, so program p takes the contiguous tile range
   [p T / nprog, (p + 1) T / nprog): programs differ by at most one 44 KB tile, each streams consecutive rows of one or
   two experts (about 630 KB contiguous at M = 30). A block holds at most 16 routes, so a heavy expert is two items,
   never one long program.
4. **Down reduction in 256 + 64 + 32 columns** (n = 352 exactly; s5 used 256 + 128 with 32 masked): a stage holds
   44 KB of weights instead of 48, which keeps the down kernel at 112 KB with its activation pipelined (2 per SM).
5. PDL as in s5_swapscan_pdl: launch 1 plain stream order; a down program builds its layout while launch 1 drains and
   waits before its first activation read; the slot sum waits before it reads y.

## Data flow at M = 30 (85 experts hit, 85 blocks)

- Gate/up: 264 programs (2 per SM at s1 5: 104 KB, 206 registers) or 396 (3 per SM at s1 3: 64 KB, 161 registers).
  935 items of 360,448 B: 3 or 4 items per program at 264 (4 rounds, the last 54% full, one program per SM), 2 or 3 at
  396. Per item: 22 steps of [64, 128] w13 tile (16 KB) + [128, 16] x columns (4 KB, l2), one wgmma m64 n16 each; the
  epilogue stores act[token * 8 + slot, 32 columns] bf16.
- Down: 264 programs (112 KB, 111 registers). T = 85 blocks x 44 tiles = 3740 tiles of 45,056 B; 14 or 15 per
  program. Per tile: act columns [256 + 64 + 32, 16] (11 KB, l2), w2 [64, 352] (one contiguous 45 KB run), three
  wgmma, routed weight x fp32 sum, rne, bf16 y store.
- Slot sum: (30, 6) programs, fp32 over the 8 slots in slot order, one rounding.

## Arithmetic

- Bytes from hbm: M = 30 505.5 MB of weights + 3.0 MB act / y / out (0.6%); M = 32 547.2 + 3.2 MB; M = 64 600.7 MB +
  6.3 MB, with heavy experts' second blocks reading their slabs in the same round (l2).
- L2 to SM: x columns 935 x 22 x 4 KB = 84 MB; act columns 3740 x 11 KB = 41 MB (the down kernel reloads a block's
  activation per tile: 25% of its weight bytes, from l2).
- Programs: 264 + 264 + 180 at M = 30, against s5_swapscan_pdl's 1408 + 1408 + 180.
- Launches: 3.
- Expected: removing the per-program cold start and the idle programs takes the marginal rate from 82% toward the
  read ceiling; at 87% marginal and the same 11.5 us fixed part: M = 30 11.5 + 505.5 / 4.18 = 132.5 us (1.078x tuned
  stock 142.8, 79.5% of hbm); M = 32 142.4 us (1.074x of 152.9); M = 64 155.2 us (1.091x of 169.3; no long programs);
  M = 8 78.4 us (1.10x of 86.3). At 85% marginal: 135.4 / 145.6 / 158.7 us = 1.055 / 1.050 / 1.067x.

## Configs (6) and why each is there

| # | gate/up s1, occ (m <= 32 / m > 32) | flat | other | question it answers |
|---|---|---|---|---|
| 0 | 5, 2 / 5, 2 | true | | central: s5 config 2's depth, persistent and fused |
| 1 | 3, 3 / 3, 3 | true | | three gate/up programs per SM (195 resident KB of 228) at two tiles ahead each |
| 2 | 5, 2 / 5, 2 | false | | control: persistent but each item's k loop pipelined on its own (what the fused pipeline adds) |
| 3 | 5, 2 / 3, 3 | true | | depth at 30/32, occupancy at 64 (more items per round when the list is longer) |
| 4 | 4, 2 / 4, 2 | true | bc 256 | three tiles ahead at 84 KB (176 registers), a 330-program slot sum |
| 5 | 3, 3 / 5, 2 | true | | the reverse m switch; with 0, 1, 3 it covers both occupancies at both batch regimes |

## Exactness

Same products, sums and roundings as s5_swapscan_pdl: bf16 products into fp32 (the tf32-widened dot under the
interpreter), gate/up summed over k in ascending 128-wide steps, the down reduction over columns [0, 256), [256, 320),
[320, 352) in one fp32 accumulator (another fixed order of the same terms), rne at stock's four points, the slot sum in
fp32 in slot order. Every (token, slot) lands in exactly one block; every gate/up item and every down tile is assigned
to exactly one program (round-robin and contiguous ranges both partition the list), so every act row, y row and output
element is written once per call. Results do not depend on the program count: which program computes a tile never
changes how it is computed. Off the gpu the program count is 3 x occ, so the CPU check runs every program over several
items (both loop forms).

## Server fit

- Graph-safe: grid sizes come from shapes, the sm count and the compiled kernel's resources (read once per
  specialization on the host, ints cached in a module dict; the harness's eager runs fill it before any capture). Item
  counts, block search and ranges are device values. No host sync, no atomics, no program waits on another (rule 7):
  the schedule is fixed by the ids before any program runs.
- PDL rule as in s5_swapscan_pdl (launch 1 plain stream order; every read of act and y follows griddepcontrol.wait).
  Persistent launch 1 occupies every slot, so launch-2 programs only take slots its finished programs leave; no
  launch-1 program ever needs a slot a waiting launch-2 program holds.
- prepare() absent; state 0 bytes. M = 1 to 64, any k, n <= na + nb + nc, e <= 128 per histogram width.

## Risks

- The fused gate/up loop is Triton's flatten pass plus its pipeliner on a body with an id scan in the item prologue; it
  builds for sm_90 and runs exactly under the interpreter, but only the GPU round shows the compiled path's parity.
  Config 2 runs the nested form.
- Occupancy is computed from the compiled kernel; if the server's toolchain builds the down kernel above 113 KB, 1 per
  SM results (correct, slower).
- 206 registers in the fused gate/up at s1 5 (2 per SM fit with room); 161 at s1 3 is the edge of 3 per SM.
- The down kernel recomputes the block's routes from registers and reloads the 11 KB activation per tile (l2).
- The last gate/up round at M = 30 runs 143 of 264 programs (one per SM): if one program per SM cannot pull its share
  of hbm, that round runs below the rest. Config 1 (3 per SM, 2.4 rounds) is the counterweight.
