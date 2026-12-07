# g1_ostat_grp: output-stationary down gemm with the combine folded in, at a thousand programs

Key: `moe_decode|out-stationary-combine|grouped-items-bf16`. File: `candidates/g1_ostat_grp.py`. Agent: G1 (moe-seam),
pass 2 of run 20261206-224230. This is the echo slot known.md assigns to G1: g1_ostat's output-stationary launch 2,
rebuilt at s5's program counts (968 or more). It is changed from `out-stationary-combine|two-launch-tf32` (g1_ostat,
176 down programs, 344.4 us) as follows.

seam: S5+S4+S6+S1
- Launch 1 is g1_tmabf16's gate/up: S6 descriptor boxes, S4 bf16 swap-ab, S5 per-expert scan. It also writes the
  item table.
- Launch 2 is G1's output-stationary combine (S1's deterministic combine folded into the second gemm), split over G
  interleaved item groups.

## What changed against g1_ostat and why it should change the number

| | g1_ostat (measured 344.4 us at M = 30) | g1_ostat_grp |
|---|---|---|
| down programs at k = 2816 | 176, one per 16 output rows, every item | 176 x G = 1,056 (config 0, 1), 1,408 (config 2) |
| w2 per down program | ~991 KB | ~165 KB (config 0) |
| combine | in launch 2, expert order, bf16 out | in launch 2 per group, then G fp32 partials added in group order in launch 3 |
| operands | fp32-widened tf32 | bf16 mma (gemm1 and gemm2) |
| gate/up weight path | pointer tiles | descriptor boxes [1, 2, 32, 64] |
| launches | 2 | 3 |

The pass-1 rows put program count first: 176 programs left most SMs with one program and too few bytes in flight.

## Data flow at M = 30 (K = 2816, N = 352, 240 pairs, 88 hit experts)

1. `_g1g_gate_up_kernel`, grid (128, 11): as g1_tmabf16. 968 live programs x 360 KB of w13 in 8 KB boxes, and bf16
   act [240, 352] (169 KB).
   - After its gemm, the gate-tile-0 program of each hit expert (and expert 0) writes the expert's items. It counts
     every expert's routes with 4 x [32, 512] compares over the flat ids and takes the 16-route blocks of the lower
     experts as its first item index. It stores its expert id and the 16 flat pair ids of each block (padded with
     -1), and expert 0 stores the item count.
   - Items at M = 30: about 88-92 (one per hit expert, two for an expert with more than 16 routes).
2. `_g1g_down_kernel`, grid (176, 6) for config 0 = 1,056 programs.
   - Program (t, g) owns hidden rows [16 t, 16 t + 16) for all tokens: an fp32 [16, 64] accumulator.
   - It walks items g, g + 6, ... (about 15) as one flattened (item, n-step) loop of 3 steps per item (128, 128, 96).
   - Per step: a [16, 128] tile of w2[expert] (16 rows x 256 B, 4 KB) and the item's [128, 16] act columns. Only
     live columns are fetched, about 2.7 x 256 B from L2. One bf16 mma.
   - On an item's last step: the routed weight, rne to bf16 per (token, slot), then a [16, 16] x [16, 64] ieee dot
     with the 0/1 token-selection matrix. That is one exact fp32 addition per output.
   - It stores part[g, token, rows] in fp32 for the 30 tokens.
3. `_g1g_combine_kernel`, grid (30, 6): out = (((P0 + P1) + P2) ...) in fp32, rounded to bf16 once.

Bytes:
- Weights: w13 348.9 MB + w2 174.5 MB = 523.4 MB, each byte read once from HBM.
- Extra: act 0.17 MB written and read, partials 6 x 30 x 2816 x 4 B = 2.03 MB written and read, out 0.17 MB. About
  4.4 MB (0.8%), mostly L2. There is no y buffer of [240, 2816].
- L2 to SM: act 176 x 240 x 704 B = 29.7 MB.

Shared memory, launch 2, config 0: 6 stages x (4 KB w2 + 4 KB act) = 48 KB, so 4 programs per SM and about 80 KB of
w2 in flight per SM.

Selection dots: 1,056 programs x ~15 items x 16 x 16 x 64 = 260 M fp32 fma at M = 30. That is about 8 us of the
whole GPU's fma issue, spread over a ~40 us down phase.

## Arithmetic

Launch 1 is g1_tmabf16's, so the pair is an A/B of the down launch: expert-stationary y + slot sum against
output-stationary grouped partials, at equal program counts (968 against 1,056).
- Fixed part: 3 launches. Estimate about 13 us.
- At stock's marginal 84.5%: 13 + 128.9 = 142 us, 1.055x.
- At 87%: 138 us, 1.08x.
- At 91.1%: 133 us, 1.13x.

## Check

`harness.py check --candidates g1_ostat_grp --config-index i`, one process per config:
- `PASS | g1-ostat-grouped | moe_decode | {"tb": 16, "bh": 32, "bk1": 64, "warps1": 4, "stages1": 5, "bo": 16, "groups": 6, "br": 128, "warps2": 4, "stages2": 6, "bc": 512} | rel_l2=0.004619`
- `PASS | g1-ostat-grouped | moe_decode | {"tb": 16, "bh": 32, "bk1": 64, "warps1": 4, "stages1": 5, "bo": 32, "groups": 12, "br": 128, "warps2": 4, "stages2": 5, "bc": 512} | rel_l2=0.004619`
- `PASS | g1-ostat-grouped | moe_decode | {"tb": 16, "bh": 32, "bk1": 64, "warps1": 4, "stages1": 5, "bo": 16, "groups": 8, "br": 64, "warps2": 4, "stages2": 8, "bc": 512} | rel_l2=0.004619`

Inline, on (m 8, k 256, n 64, e 16) and (m 1, k 176, n 44, e 16) trained routing, config 0's output equals
`reference.moe_decode_stock_roundings` bit for bit (max difference 0.0).

## Exactness and breakage

- Products: bf16 x bf16 into fp32 on the GPU. Under the interpreter, widened to tf32, where a bf16 value enters
  unchanged.
- Roundings: stock's four, rne on the fp32 bits.
- Combine: the same bf16 per-(token, slot) values as stock's moe_sum input, added in fp32. Within a group they go in
  expert order, then the groups in order. A fixed order, so precision does not drop. The selection dot adds exactly
  one nonzero product per output; non-live columns are zeroed before it.
- Items: every pair lands in exactly one item. The table is written in launch 1 and read after the kernel boundary,
  and rebuilt every call, so refilled buffers and in-place pushes see nothing stale. prepare() is absent: 0 state
  bytes.
- Groups past the item count still store their partial (zeros), so launch 3 never reads stale memory.
- Ragged: w2 rows past K, columns past N and act columns of dead pairs are masked. The descriptor is used only when
  k % BK == 0. M = 1 to 64, top-k pairs <= 512, E <= 128, asserted. The table counts in 4 fixed chunks of 32
  experts.
- Offsets: expert, pair, token and partial row bases are widened to int64.
- Graph safety: allocations and grids come from shapes. The item count and loop bounds are read on the device. No
  atomics, deterministic.

## Risks

- Launch 2's addresses come through two loads (item, then expert and pairs). If the pipeliner does not pipeline that
  chain, each step waits a full latency and launch 2 falls toward g1_ostat's rates.
- G x m x k partials grow with G: 4.1 MB at config 1 (G = 12).
- A live (token, slot) value of inf (an output above the bf16 range, where stock is non-finite too) would turn the
  other tokens' zero products in that column into NaN.
