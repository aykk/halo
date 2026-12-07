# p4m_w2pf: p4m_lean plus w2 asked into L2 under the gate/up launch's tail, the down launch running those blocks first

Key: `moe_decode|padded-swap-ab|w2-tail-prefetch`. File: `candidates/p4m_w2pf.py`. Agent: P4M (moe-climb-2), pass 4
of run 20261206-224230. Base: `p4m_lean.py` (this pass; its kernels, tables and bands), itself `p3a_padpdl.py`
(frozen, CONFIRMED on CONFIGS[1]) with a sort-free align and one-round-trip prologues.

Echo: the dense_mlp key `dense_mlp|split-k|m-bands-w2-gap-prefetch` (p3c_splitk_bands, CONFIRMED, 1.64x) won by asking
L2 for w2 from launch 1 after its k loop (`pf` 3): 361.4 us against its control's 383.5 at M = 30. SWARM.md's echo
rule sends a confirmed technique to the other target; this file is that technique on the expert block.

## What changes against p4m_lean, and why it should move the number

1. **Tail prefetch** (`p4m_w2pf.py:280-287`). The gate/up launch's last wave runs on a shrinking set of programs; as
   they finish, fewer weight loads are in flight, HBM idles, and the down launch cannot start its w2 stream before the
   whole gate/up grid has completed (its `griddepcontrol.wait`), then each down program still needs a table round trip
   and an activation load before its first w2 request. Here a gate/up program whose block is among the last `pf` live
   blocks (`b >= nblocks - pf`), once its own k loop is done, issues `prefetch.global.L2` over its share of w2[expert]:
   program t of the block takes rows [t R, t R + R), R = cdiv(k, cdiv(n, bh)) = 256, one 128-byte line per lane step
   (11 steps of 128 lanes, about 0.1 us of issue), so the block's 11 programs cover its 1.98 MB w2[expert]. Nothing
   waits on a prefetch and no value depends on it.
2. **The down launch runs the prefetched blocks first** (`_p4w_rotate`, `:178-181`, and the align's second table,
   `:184-241`). The align writes the down launch's table rotated: the last min(pf, count) blocks first, then the rest in
   order. The down grid dispatches in program order, so its first programs read the rows still in L2 and later programs
   stream the rest from HBM. The gate/up launch keeps the forward table and the block count (`meta`), loaded in the same
   round trip as its table row.
3. **evict_first on the streamed weights** (as in p4m_lean and p3c_splitk_bands): the w13 and w2 streams do not push
   the prefetched rows out. `keep` (CONFIGS[3]) also marks the prefetched lines evict_last
   (`prefetch.global.L2::evict_last`).

Values: the prefetch reads w2 only, which the call never writes; it changes where bytes come from, never a product, a
sum or a rounding. The rotated table holds the same blocks (expert, pairs, routed weights) as the forward one, each once.

## Data flow at M = 30 (88 experts hit, 523.7 MB moved)

- Align, 1 program, 16 warps: p4m_lean's hit matrix and ranks; stores the forward table (`bexp`, `bpair`), the rotated
  table (`dexp`, `dpair`, `drw`) and the block count.
- Gate/up, grid (11, 143) = 1573 programs, about 968 live, mid band 3 stages (3 per SM, 396 resident, 2.4 waves): one
  round trip (count, expert, pairs), 22 k steps of [64, 128] w13 tiles, then, for the last 16 blocks (176 programs), the
  prefetch of 180,224 B of w2 each: 31.7 MB, issued as those programs finish, under the tail.
- Down, grid (11, 143), 2 per SM (264 resident): the first 176 live programs read the prefetched w2 from L2 (L2 runs
  at several times HBM's rate), the other 792 stream from HBM.
- Slot sum, grid (30, 6).

HBM bytes are unchanged (each hit expert's w13 and w2 once, 523.7 MB); up to 31.7 MB of them move from the down
launch's window into the gate/up launch's tail.

## Arithmetic

At 4.37 TB/s (the measured read ceiling), 31.7 MB is 7.3 us of HBM time. The tail's idle HBM is what it can fill:
p4m_lean's arithmetic puts the gate/up tail plus the down launch's start at about 4 to 6 us of under-used HBM at
M = 30 (3 per SM, 32 KB in flight a program: fewer than about 200 programs no longer cover the latency). Central:
2 to 4 us off p4m_lean CONFIGS[0] at M = 30 and 32, 2 to 3 us at M = 64, 3 to 5 us at M = 8 (where the tail is a larger
share of 43 blocks).

- M = 30: 133.5 to 135.5 (p4m_lean CONFIGS[0], expected) - 2 to 4 = 129.5 to 133.5 us = 1.085 to 1.12x tuned stock
  (144.89), 82 to 85% of HBM.
- M = 32: 134 to 138 us = 1.09 to 1.12x (150.32).
- M = 64: 161 to 163.5 us = 1.06 to 1.08x (173.47).
- M = 8: 69 to 72.5 us = 1.10 to 1.16x (79.84).

Launches: 4 (align plain; gate/up, down, slot sum with launch_pdl). L2 budget: H200 has 50 MB; pf 8 / 16 / 24 blocks
are 15.9 / 31.7 / 47.6 MB of w2.

## Configs

| # | pf (blocks, every band) | keep | tiles | question |
|---|---|---|---|---|
| 0 | 16 | no | p4m_lean CONFIGS[0] | central: 31.7 MB under the tail |
| 1 | 8 | no | same | only the last programs' blocks: less contention with the gate/up stragglers |
| 2 | 24 | no | same | the down launch's whole first wave (264 programs = 24 blocks), at L2's size |
| 3 | 16 | yes | same | evict_last on the prefetched lines |
| 4 | 16 | no | down 32 x 4 at 3 stages | the prefetch with p4m_lean CONFIGS[3]'s down |
| 5 | 16 | no | gate/up 4 stages everywhere | the prefetch with p4m_lean CONFIGS[1]'s gate/up |

p4m_lean CONFIGS[0] (same tiles, no prefetch, forward down order) is the control for configs 0 to 3.

## Exactness and server fit

- Products, sums, roundings and layout are p4m_lean's (and p3a_padpdl's): see notes/p4m_lean.md.
- Ordering: every read of the forward table, the block count, the rotated table, act or y follows the reader's own
  `griddepcontrol.wait`; the prefetch's addresses come from the expert, read after the wait, and point into w2 only.
- Graph-safe: pf and the band are host values from the config and `x.shape[0]`; the prefetch test is device control
  flow. No atomics, no host sync, no waiting between programs; deterministic (the prefetch never feeds a value).
- prepare() is absent (0 state bytes). The call's first launch carries no launch_pdl.

## Risks

- If the gate/up stragglers share HBM with the prefetch, the gate/up grid ends later and the down launch starts later:
  pf 8 (CONFIGS[1]) bounds that.
- L2 eviction before the down launch reads the rows makes the prefetch an extra read (pf 24 tests the edge); H200's
  L2 is two partitions, so a far-partition hit is slower than a near one.
- The prefetch and the cache hints run only on the GPU; the CPU check runs the same kernels without them, and the
  sm_90 compile check builds them.
