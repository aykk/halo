# p5d_wgmma3: upgraded 3-launch WGMMA dense_mlp with 1-wave Launch 2, unmasked loops, and late-K prefetch

Key: `dense_mlp|split-k|wgmma3-1wave-unmasked`. File: `candidates/p5d_wgmma3.py`, NAME `p5d-wgmma3-1wave`.

## Motivation from pass-3 measurements

In pass 3 (`round-pass-3c.json`), `p3c_splitk_bands c1` achieved `361.42 us` at M = 30 (1.643x stock), `356.75 us` at M = 32 (1.657x), `328.74 us` at M = 8 (1.717x), and `412.80 us` at M = 64 (1.487x). Four specific inefficiencies remained:
1. Masked interior K/N loads (`m_ok`, `r_ok`, `k_ok`) inside the pipelined loops caused a `4.67 us` regression at M = 30 vs M = 32.
2. Launch 2 (`_act_kernel`) used `BA = 256` with grid `(5, M)`: `150` CTAs at M = 30, `160` at M = 32, and `320` at M = 64 (2–3 waves on 132 SMs!), with tile `q = 4` only 12.5% active (`32` of `256` elements).
3. Launch 3 ran `BO = 32` (`mma.sync m16n8k16`, 88 CTAs) at `BT <= 32`; pass 3 showed `BO = 64` (Hopper WGMMA `m64n32k16`/`m64n64k16`, 44 CTAs) saved `33.95 us/step` on `c5 vs c4` at `BT = 64`, but `BO = 64` was never tested at `BT = 32` with `pf = 3`.
4. `pf = 3` issued `w2` L2 prefetches after `tl.store(part)`, keeping Launch 1 CTAs alive until prefetch issue completed.

## Data flow

`K = 2816`, `N = 1056`.

- **Launch 1** (`_p5w_gate_up_split_kernel`), grid `(cdiv(N, BH), S, cdiv(M, BT))` = **132 CTAs**:
  - `safe_t = min(offs_t, M - 1)`, `safe_col = min(col, N - 1)` + peeled full-K loop `[k_full_lo, k_full_hi)` removes all masks from interior `cp.async.cg` weight and `x` loads; only a ragged `K % BK` tail is masked.
  - `BH = 32, BK = 64, S = 4, s1 = 6` (`73,728 B` smem at `BT = 32`, `98,304 B` at `BT = 64`, WGMMA, `0` spills) or `BH = 16, BK = 128, S = 2, s1 = 4` (`49,152 B` smem, 256 B bursts, half partial bytes in `c5`).
  - Supports `pf = 3` (post-store `w2` L2 prefetch) and `pf = 5` (interleaved late-K `w2` L2 prefetch on the final two full K-steps before `tl.store(part)`). Calls `gdc_launch_dependents()` at start; never carries `launch_pdl`.
- **Launch 2 (PDL)** (`_p5w_act_1wave_kernel`), grid `(cdiv(N, 32), cdiv(M, TM))`:
  - `BA = 32` divides `N = 1056` cleanly (`33` tiles, zero wasted lanes, 128 B exact coalesced row loads).
  - `TM = 8` for `M <= 32` -> **`33 * 4 = 132` CTAs** (exact 1 wave at M = 30 and M = 32; 33 CTAs at M = 8).
  - `TM = 16` for `M > 32` -> **`33 * 4 = 132` CTAs** (exact 1 wave at M = 64 vs `p3c`'s 320 CTAs!).
  - Unrolled `tl.static_range(1, S)` partial loads issue in 1 L2 round-trip, `0` smem, `0` spills.
- **Launch 3 (PDL)** (`_p5w_down_kernel`), unmasked interior N-loop `[0, (N // BR) * BR)` + single 32-element tail:
  - `BO = 64, BR = 128, s3 = 4` (`BT <= 32`, `98,304 B` smem, 44 CTAs WGMMA, co-resident with Launch 1's `73.7 KB`: `172 KB < 227 KB`!) and `s3_big = 3` (`BT = 64`, `98,304 B` smem, `196.6 KB < 227 KB`).
  - Also A/B-tests `BO = 32, BR = 128` (88 CTAs, `81,920 B`), `BO = 32, BR = 256` (5 steps over `N = 1056`: 4 unmasked + 1 tail, `98,304 B`), and 132-CTA equal-slab down (`P = 132`, 21–22 rows/CTA, `BO = 32`, `81,920 B`, 100% SM fill).

## Arithmetic (H200, 30 layers/step)

Starting from `p3c_splitk_bands c1` (`361.42 us` M = 30, `356.75 us` M = 32, `328.74 us` M = 8, `412.80 us` M = 64):
- Unmasked `safe_t`/full-K/full-N peel: `-5 to -10 us/step` at M = 30 (closes the M = 30 vs M = 32 gap and trims interior predicate/mask overhead).
- 1-wave Launch 2 (`132` vs `150/160/320` CTAs, zero 87.5%-idle tail CTAs): `-10 to -18 us/step` at M = 30/32, `-20 to -30 us/step` at M = 64.
- Launch 3 WGMMA `BO = 64` at `BT = 32` + `BT = 64` (halving `act` L2 reads to `2.79 MB` at M = 30 and `5.95 MB` at M = 64, switching `mma.sync` to Hopper WGMMA): `-15 to -30 us/step`.
- Total expected at M = 30/32: **`~310–335 us/step` = `1.77–1.92x` stock** (`34–37%` HBM); M = 64: **`~355–380 us/step` = `1.62–1.73x` stock**; M = 8: **`~295–315 us/step` = `1.79–1.91x` stock**.

## Configs (6)

| Index | Launch 1 (`BH, BK, S, s1`) | Launch 3 (`BO/BO_big, BR/BR_big, s3/s3_big`) | `pf` | `equal_slab` | A/B Lever |
|---|---|---|---|---|---|
| c0 | `32, 64, 4, 6` | `64/64, 128/128, 4/3` (44 CTAs WGMMA) | 3 | False | WGMMA `BO = 64` at all M + 1-wave L2 + unmasked |
| c1 | `32, 64, 4, 6` | `64/64, 128/128, 4/3` | 5 | False | A/B: late-K interleaved `w2` prefetch vs c0 |
| c2 | `32, 64, 4, 6` | `32/64, 128/128, 6/3` (88 CTAs / 44 big) | 3 | False | A/B: `BO = 32` vs `BO = 64` at `BT <= 32` (direct `p3c c1` upgrade) |
| c3 | `32, 64, 4, 6` | `32/64, 256/128, 4/3` (5-step down) | 3 | False | A/B: `BR = 256` (4 full + 1 tail) vs `BR = 128` (c2) |
| c4 | `32, 64, 4, 6` | `32/32, 128/128, 6/4` (132 CTAs equal-slab) | 3 | True | A/B: 132-CTA equal-slab down vs 88 (c2) and 44 (c0) |
| c5 | `16, 128, 2, 4` | `64/64, 128/128, 4/3` | 3 | False | A/B: `S = 2, BH = 16, BK = 128` (half partials, 256 B bursts) vs c0 |

## Verification and exactness

- `harness.py check --candidates p5d_wgmma3`: **6/6 PASS** (`rel_l2 = 0.004486588`, exact match to `stock_rel_l2`, `state_bytes = 0`, 48 `sm_90` kernels per config).
- Full real-shape `sm_90` compile audit across all 6 configs x `M in (1, 8, 16, 24, 30, 32, 48, 64)`: `max_smem = 98,304 B <= 232,448 B` (co-resident L1+L3 on every config!), `0` register spills.
- Exact stock math & RNE roundings; bf16 MMA on GPU with `TRITON_INTERPRET` tf32 switch; deterministic, CUDA-graph safe, zero host syncs, Launch 1 never carries `launch_pdl`.

## Risks

- `BO = 64` uses 44 of 132 SMs in Launch 3; if `w2` is not fully resident in L2 when Launch 3 starts, 88 CTAs (`c2`) or 132 equal-slab CTAs (`c4`) may stream remaining HBM misses faster. All three CTA counts are directly A/B-tested.
- `pf = 5` (`c1`) peels two K-iterations out of the pipelined loop; `c0` (`pf = 3`) provides the clean control.
