# d3_splitk: dense_decode as split-k with fp32 partials and a fixed-order sum launch (D3 dense-splitk, run 20261206-224230 pass 2)

Key: `dense_decode|split-k|fp32-partials-pdl-sum`. File `candidates/d3_splitk.py`, NAME `d3-split-k`. Mechanism label
`split-k` is the ledger's (moe_decode `split-k|*`, S2).

## Data flow at M = 30 (CONFIGS[0])

out [m, n] = x [m, k] @ w [n, k]^T. Launch 1 runs R x S programs, R row slabs times S k splits with R * S <= 132.
Program (r, s) owns weight rows [r n / R, (r + 1) n / R) (equal slabs, floor division) and k blocks
[s KB / S, (s + 1) KB / S) of BK = 64 (KB = ceil(k / 64)). Each k step cp.async-copies the slab's [BN, 64] weight tile
(evict_first: each weight byte is read once a step) and x's [MP, 64] tile into a 10-deep shared-memory ring, and one
bf16 wgmma adds w_tile @ x_tile^T into a [BN, MP] fp32 accumulator (weight rows on the wide side, MP = 32 at m = 30).
The accumulator goes to part[s, :, slab] in fp32. Launch 2 (cdiv(m n, 1024) programs) sums part[0] + ... + part[S - 1]
per element in that order, rounds once to bf16 (rne on the fp32 bits) and stores out. With pdl, launch 1 calls
griddepcontrol.launch_dependents at its start and launch 2, launched with programmatic serialization, calls
griddepcontrol.wait before its first load: launch 2's programs sit resident while launch 1 drains, and every partial read
follows launch 1's end. Where S = 1 the split kernel stores the rounded output itself (one launch, no partials).

S per shape (inside run(), from n, k, m and the config): the fewest splits with R * m <= x_cap * n (x's l2 bytes at most
x_cap times the weight's), capped by `split`, k // min_k and KB, lowered while R * S > 132 with slabs of at most bn_max
rows.

| shape (count) | n x k | R | S | rows | BN | k blocks per split | weight / program | x / program (d1_slab) | depth | regs | shared |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qkv_sliding (25) | 4096 x 2816 | 66 | 2 | 62-63 | 64 | 22 | 177 KB | 84 KB (169) | 10 | 56 | 122,880 |
| o_sliding (25) | 2816 x 2048 | 44 | 3 | 64 | 64 | 10-11 | 82-90 KB | 41 KB (123) | 10 | 56 | 122,880 |
| qk_global (5) | 4608 x 2816 | 66 | 2 | 69-70 | 128 | 22 | 197 KB | 84 KB (169) | 10 | 92 | 204,800 |
| o_global (5) | 2816 x 4096 | 44 | 3 | 64 | 64 | 21-22 | 172-180 KB | 82 KB (246) | 10 | 56 | 122,880 |
| gate_up (30) | 2112 x 2816 | 33 | 4 | 64 | 64 | 11 | 90 KB | 42 KB (169) | 10 | 56 | 122,880 |
| down (30) | 2816 x 1056 | 44 | 3 | 64 | 64 | 5-6 | 41-45 KB | 21 KB (63) | 10 | 56 | 122,880 |

Sum launch at m = 30: 120 / 83 / 135 / 83 / 62 / 83 programs, each reading S x 4 KB of partials from l2.
At m = 8 every shape takes S = 1 (x is at most 0.5 of the weight), so m = 8 is one launch per call. At m = 32: qkv S = 3
(R 44, BN 128), the rest as m = 30. At m = 64: S = 4 (qk_global 3), BN 128 (gate_up 64), MP 64, depth 8.

## Arithmetic (step at m = 30, CONFIGS[0])

- moved_bytes: 1,683,249,920 B a step (weights 1,645,445,120), 350.7 us at 4.8 TB/s. Stock F.linear: 902 us cold
  (38.8% of hbm).
- x served by l2: R m k 2 a call, 774.8 MB a step, against d1_slab's 2,156.8 MB (P = 132 slabs, full k).
- fp32 partials: S m n 4 a call written and read back, 121.3 MB a step each way (7.4% of the weights): 0.98-1.11 MB a
  call, written then read at once, so mostly l2; at worst written back to hbm once.
- l2 to sm traffic: 1,645 + 775 + 2 x 121 = 2,662 MB a step against d1_slab's 3,802 MB (-30%).
- Launches: 240 a step at m = 30 and 32 (120 split + 120 sum; the sum's start-up hidden by pdl), 120 at m = 8.
- Model: hbm-bound at 85%: 412.6 us + up to 29.7 us of partial write-back; l2-bound at ~7 TB/s: 380 us (d1_slab 543 us).
  With D1's 2 us per split launch and 0.5 us per pdl sum: 713-742 us = 1.22x-1.27x stock, 47-49% of hbm, against
  d1_slab's 783 us under the same model. If the sum launch costs a full 2 us: 893-922 us = 0.98x-1.01x. Expected 1.0x
  to 1.25x; the round's us_by_shape against d1_slab's shows the per-launch cost and whether l2 or hbm binds.

## Configs (all six pass check; every specialization of m = 1, 8, 16, 24, 30, 32, 48, 64 at the six bench shapes compiled
## for sm_90 by hand with the bench's 16-divisibility: 64 kernels, 0 errors, 0 spills, at most 204,800 B shared, both
## operands cp.async-pipelined, wgmma at BN >= 64)

0. auto split (x_cap 0.5, at most 4), bk 64, 10 stages, evict_first weights, pdl sum.
1. split 2 at every shape.
2. split 4 at every shape (qk_global 3: 33 slabs would need BN 256).
3. as 0 with min_k 1024: down (k 1056) unsplit, at most 2 splits at k 2048 and 2816.
4. as 0 without pdl (plain stream order): measures what pdl hides.
5. x_cap 0.3, at most 6 splits, bk 128, 6 stages: deeper split, larger tiles.

## Exactness

bf16 mma, fp32 accumulation, fp32 partials summed in split order, one rne rounding: cuBLAS's split-k math for a bf16
linear. Under the cpu interpreter only the dot widens the tiles to fp32 at tf32 (exact products). At the six real shapes,
m = 1, 30 and 64, configs 0 and 5 under the interpreter: rel_l2 to fp32 truth equals the rne-rounded fp32 product's
(0.001614-0.001699) to 1e-6, and 99.96-100% of elements equal it bit for bit. Deterministic: each partial element has one
owner and a fixed k order, each output one fixed sum order; no atomics. prepare(): none. Graph-safe: shapes and the sm
count only; two torch.empty per call (out, part).

## Risks

- The sum launch's real cost in a graph replay decides the sign at down and gate_up (1 MB of partials a call).
- Partials may be written back to hbm (+7.4% bytes) if the weight stream evicts them before the next call reuses them.
- launch_pdl inside cuda graph capture needs the image's CUDA and Triton to keep the programmatic edge; config 4 is the
  same kernels without it.
