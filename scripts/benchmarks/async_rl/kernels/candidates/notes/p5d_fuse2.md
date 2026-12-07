# p5d_fuse2: 2-launch split-K dense_mlp with fused combine + GELU + WGMMA down

Key: `dense_mlp|split-k|two-launch-fused-act-down`. File: `candidates/p5d_fuse2.py`, NAME `p5d-fuse2-splitk-wgmma`.

## Motivation from pass-3 measurements

In pass 3 (`round-pass-3c.json`), the fastest `dense_mlp` candidate `p3c_splitk_bands c1` ran `361.42 us` cold (`300.57 us` hot) at M = 30 (31.4% of HBM, 1.643x stock `593.74 us`) and `356.75 us` at M = 32 (1.657x stock `591.00 us`). With weights completely resident in L2 (`us_graph_hot = 300.57 us` = `10.02 us/call`), 83% of wall time is the 3-launch chain (90 launches and 60 full-grid `gdc_wait` barriers per step), plus masked interior K/N loads (`M = 30` lost `4.67 us` vs `M = 32`).

For `M <= fuse_max_m` (32), `p5d_fuse2` eliminates Launch 2 (`_act_kernel`) and the second full-grid `gdc_wait` barrier completely, cutting 30 launches and 30 full-grid barriers per step.

## Data flow

`K = 2816`, `N = 1056`. Minimum moved bytes per call: `18.18 MB` at M = 30 (`w13 = 11.89 MB`, `w2 = 5.95 MB`).

### Two-launch path (`M <= fuse_max_m = 32`)

- **Launch 1** (`_p5f_gate_up_split_kernel`), grid `(cdiv(N, BH), S, 1)` = **132 CTAs** (exact 1 wave on H200):
  - `c0` (`S = 2, BH = 16, BK = 128, s1 = 4`): 66 slabs x 2 splits = 132 CTAs, 11 exact `BK = 128` blocks/split (256 B row bursts), `49,152 B` smem, `0` spills. Writes `part [2, M, 2 * N]` = **`0.507 MB`** at M = 30 (`0.135 MB` at M = 8) directly into L2.
  - `c1` (`S = 4, BH = 32, BK = 64, s1 = 4`): 33 slabs x 4 splits = 132 CTAs, WGMMA `m64n32k16`, 11 exact `BK = 64` blocks/split, `49,152 B` smem, half the `x` L2 reads of `c0` (`5.58 MB` vs `11.15 MB`). Writes `part [4, M, 2 * N]` = `1.014 MB` into L2.
  - Unmasked interior K-loop: `safe_t = min(offs_t, M - 1)`, `safe_col = min(col, N - 1)`, peeled full-K loop `[k_full_lo, k_full_hi)` emits pure unmasked 16 B `cp.async.cg`; only a ragged `K % BK` tail is masked.
  - Issues `w2` L2 prefetches (`pf = 3` post-store, or `pf = 5` interleaved across the final two full K-steps before `tl.store(part)`). Calls `gdc_launch_dependents()` at start; never carries `launch_pdl`.
- **Launch 2 (PDL)** (`_p5f_fused_down_kernel`), grid `(cdiv(K, BO), 1)`:
  - `BO = 64` -> **44 CTAs** using Hopper WGMMA (`m64n32k16` at M = 30/32, `m64n16k16` at M = 8).
  - Waits once in `gdc_wait()`. In each unmasked `BR` step over `0..(N // BR) * BR` (plus one masked 32-element tail for `N = 1056`): streams `w2 [BO, BR]` (`evict_first`) and loads all `S` fp32 `gate` and `up` partial chunks `[BR, BT]` from L2 via unrolled `tl.static_range(1, S)`, sums partials in split order `0..S-1`, computes exact RNE + tanh-GELU + RNE + mul + RNE directly in registers to form bf16 `act [BR, BT]`, and runs `_p5f_mma(w2, act, acc)`.
  - `sm_90` compile (with 16-divisibility): `c0` uses `106,496 B` smem (`49 KB + 106 KB = 155 KB < 227 KB`, co-resident with Launch 1 during PDL, `cp.async.cg`, `wgmma`, `0` spills); `c2` (`BR = 64, s2 = 3`) uses `94,208 B` (`2 CTAs/SM`); `c3` (`S = 4, BR = 64, s2 = 2`) uses `86,016 B` (`2 CTAs/SM`).

### Three-launch fallback (`M > fuse_max_m`, e.g. M = 64)

At M = 64 (`BT = 64`), `part` grows to `1.08–2.16 MB`, so reading it 44 times would consume `48–95 MB` of L2 bandwidth. Static dispatch on `m > fuse_max_m` runs:
1. Launch 1: `BH = 32, BK = 64, S = 4, BT = 64, s1 = 6` (`132` CTAs, `98,304 B` smem, unmasked full-K).
2. Launch 2 (PDL): exact 1-wave `_p5f_act_1wave_kernel` (`BA = 32, TM = 16`, `33 * 4 = 132` CTAs, `0` smem).
3. Launch 3 (PDL): WGMMA `_p5f_down_kernel` (`BO = 64, BR = 128, BT = 64, s3 = 3`, `44` CTAs, `98,304 B` smem, unmasked full-N).

## Arithmetic (H200, 30 layers/step)

Calibrated against `p3c_splitk_bands c1` (`361.42 us` = `12.05 us/call` at M = 30, `328.74 us` = `10.96 us/call` at M = 8, `412.80 us` = `13.76 us/call` at M = 64):
- Eliminating Launch 2 + 2nd `gdc_wait` barrier saves ~`2.2–3.0 us/call` (`66–90 us/step`).
- Removing interior `m_ok`/`r_ok`/`k_ok` masking saves ~`0.15–0.30 us/call` (`5–9 us/step`).
- Cost of fused L2 partial reads in Launch 2 (`BO = 64`, 44 CTAs, `S = 2`):
  - M = 30: `44 * 0.507 MB = 22.3 MB` L2 reads (~`1.8–2.2 us` at ~10–12 TB/s L2, overlapped with `w2` streaming & WGMMA) minus saved `act` writes/reads (`2.86 MB`) -> net gain ~`1.2–2.2 us/call` -> **`~9.8–10.8 us/call` = `295–325 us/step` = `1.83–2.01x` stock** (`35–38%` HBM).
  - M = 8: `44 * 0.135 MB = 5.95 MB` L2 reads (~`0.5 us`) -> net gain ~`2.2–2.8 us/call` -> **`~8.2–8.8 us/call` = `245–265 us/step` = `2.13–2.30x` stock**.
  - M = 64 (3-launch WGMMA fallback with 1-wave Launch 2 + `bo_big = 64` + `pf = 3`): `p3c c5` already achieved `1.534x` (`400.2 us`) with 320-CTA Launch 2, masked loops, and `pf = 4`; upgraded path targets **`~365–385 us/step` = `1.59–1.68x` stock**.

## Configs (6)

| Index | Launch 1 (`BH, BK, S, s1`) | Fused L2 (`BO, BR, s2`) | `pf` | Purpose |
|---|---|---|---|---|
| c0 | `16, 128, 2, 4` (132 CTAs, 49 KB) | `64, 128, 2` (44 CTAs WGMMA, 106 KB) | 3 | Predicted best: 0.50 MB part, 256 B bursts, co-resident PDL |
| c1 | `32, 64, 4, 4` (132 CTAs WGMMA, 49 KB) | `64, 128, 2` (44 CTAs WGMMA, 172 KB) | 3 | A/B: WGMMA L1 & half `x` L2 reads vs 2x partial L2 reads |
| c2 | `16, 128, 2, 4` (49 KB) | `64, 64, 3` (44 CTAs WGMMA, 94 KB) | 3 | A/B: `BR = 64` 3-stage pipeline & 2 CTAs/SM occupancy |
| c3 | `32, 64, 4, 6` (73 KB) | `64, 64, 2` (44 CTAs WGMMA, 86 KB) | 3 | A/B: `S = 4` WGMMA L1 with low-smem `BR = 64` fused L2 |
| c4 | `16, 128, 2, 4` (49 KB) | `32, 128, 3` (88 CTAs, 147 KB) | 3 | A/B: `BO = 32` (88 CTAs) vs `BO = 64` (44 CTAs WGMMA) |
| c5 | `16, 128, 2, 4` (49 KB) | `64, 128, 2` (44 CTAs WGMMA, 106 KB) | 5 | A/B: late-K interleaved `w2` prefetch vs `pf = 3` |

## Verification and exactness

- `harness.py check --candidates p5d_fuse2`: **6/6 PASS** (`rel_l2 = 0.004486588`, exact match to `stock_rel_l2`, `state_bytes = 0`, 32 `sm_90` kernels per config).
- Full real-shape `sm_90` compile audit across all 6 configs x `M in (1, 8, 16, 24, 30, 32, 48, 64)`: `max_smem = 172,032 B <= 232,448 B`, `0` register spills.
- Exact stock math & RNE roundings (`gate`, `up`, `gelu`, `gelu * up`, `out`); bf16 MMA on GPU with `TRITON_INTERPRET` tf32 switch; deterministic, CUDA-graph safe, zero host syncs, Launch 1 never carries `launch_pdl`.

## Risks

- At M = 30/32, if 44x L2 re-reads of `part` (`22.3 MB` for `S = 2`, `44.6 MB` for `S = 4`) plus per-CTA GELU compute exceed the saved Launch 2 + barrier latency, `p5d_wgmma3` (3-launch upgraded baseline) covers that regime cleanly.
- `pf = 5` peels the final two K-steps out of the pipelined loop; if those two unpipelined loads stall longer than the saved post-store prefetch drain, `c0` (`pf = 3`) is the clean control.
