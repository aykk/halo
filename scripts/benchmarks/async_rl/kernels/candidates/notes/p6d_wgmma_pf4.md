# p6d_wgmma_pf4: dense_mlp grafting unmasked WGMMA L1/L3 onto pf=4 and vectorized 1D Launch 2

Key: `dense_mlp|split-k|wgmma-pf4-vec-act`. File: `candidates/p6d_wgmma_pf4.py`, NAME `p6d-wgmma-pf4`.

## Grounding in Wave-1 H200 measurements (`round5d`)

In `round5d`:
- `p3c_splitk_bands` ran `300.8 us` at M = 8 (`pf = 3`), `334.4 us` at M = 30 (`pf = 4`), `334.3 us` at M = 32 (`pf = 3/4`), and `389.1 us` at M = 64 (`bo_big = 64, pf = 4`, hot `358.3 us`, flush `1391 us`).
- `p5d`'s unmasked `safe_t` + peeled full-K/full-N loops + WGMMA `bo_big = 64` beat `p3c` at M = 64 by **`-15 us` hot (`343.5 vs 358.3 us`)** and **`-300 us` flush (`944–1111 vs 1391 us`)**, losing only `3 us` in cold `us_graph` (`392.2 vs 389.1 us`) because it lacked `pf = 4`.
- At M <= 32, `p5d_wgmma3` lost to `p3c` (`339.6 vs 334.4 us` at M = 30, `344.6 vs 300.8 us` at M = 8) because `ba = 32` in Launch 2 broke 128-bit vectorization and reduced M = 8 Launch 2 parallelism, and it lacked `pf = 4`.

## Design

`p6d_wgmma_pf4` keeps everything that made `p3c_splitk_bands` fast and grafts every proven `p5d` improvement onto it:
1. **`pf = 4` primary `w2` L2 prefetch** (issued inside Launch 2 right after `gdc_wait`), with direct A/B configs for `pf = 3` (`c2`, `p3c`'s M = 8 winner) and `pf = 0` (`c5`).
2. **Vectorized 1D Launch 2 (`_p6d_act_kernel`) with unmasked fast path**:
   - Grid `(cdiv(N, act_cols), M)` with `ba_small = 64` at `M <= 16` (`136` CTAs at M = 8) and `ba = 256` (or `128`) at `M > 16`.
   - When `col0 + BA <= N` (80% of CTAs at `BA = 256`, 89% at `BA = 128`, 94% at `BA = 64`), runs an unmasked fast path; at `BA = 256, warps2 = 2` (64 threads), `sm_90` ptxas emits **16x 128-bit `ld.global.v4.b32`**, `0` smem, `0` spills!
3. **Unmasked interior K/N loops in Launches 1 & 3**: `safe_t = min(offs_t, M - 1)`, `safe_col = min(col, N - 1)`, `safe_o = min(offs_o, K - 1)` + peeled `[k_full_lo, k_full_hi)` and `[0, n_full)` loops keep 100% unmasked `cp.async.cg` on interior tiles.
4. **Hopper WGMMA `bo_big = 64, s3_big = 3` at `M = 64`** on every config (`98,304 B` smem, co-resident with Launch 1's `98,304 B`: `196.6 KB < 227 KB`), and sweeps `bo = 64` (44 CTAs WGMMA, `s3 = 4`) vs `bo = 32` (88 CTAs, `s3 = 6`) at `BT <= 32` WITH `pf = 4` + vectorized Launch 2.
5. **Additional clean A/B levers**: end-of-L1 PDL (`pdl_late1 = True` calling `gdc_launch_dependents()` after Launch 1's K-loop, `c3`), `BR = 64` (`s3 = 6, s3_big = 4`, compact `65–73 KB` smem) + `evict3 = False` (`c4`), and `warps2 = 2 vs 4`.

## Arithmetic (H200, 30 layers/step)

Starting from `round5d`'s `p3c_splitk_bands` baseline (`300.8 / 334.4 / 334.3 / 389.1 us` at M = 8 / 30 / 32 / 64):
- M = 64: `p5d` unmasked WGMMA (`-15 us` hot, `-300 us` flush) + `pf = 4` + 128-bit unmasked Launch 2 -> **`~365–378 us/step` (`~1.62–1.68x` stock, `-11 to -24 us` vs `p3c`'s `389.1 us`)**.
- M = 30 / 32: unmasked L1/L3 (`-5 to -8 us`) + 128-bit unmasked Launch 2 (`-3 to -6 us`) + `pf = 4` + WGMMA `bo = 64` (or `bo = 32` `c1`) -> **`~315–326 us/step` (`~1.82–1.88x` stock, `-8 to -19 us` vs `p3c`'s `334.4 us`)**.
- M = 8: vectorized `ba_small = 64` + unmasked L1/L3 + `pf = 3/4` -> **`~288–298 us/step` (`~1.89–1.96x` stock)**.

## Configs (6)

| Index | `ba / ba_small` | `warps2` | `bo / bo_big` | `br` | `s3 / s3_big` | `pf` | `pdl_late1` | `evict3` | A/B Lever |
|---|---|---|---|---|---|---|---|---|---|
| c0 | `256 / 64` | 2 | `64 / 64` | 128 | `4 / 3` | 4 | False | True | Predicted best: WGMMA `BO=64` all M + `pf=4` + 128-bit L2 + unmasked |
| c1 | `256 / 64` | 2 | `32 / 64` | 128 | `6 / 3` | 4 | False | True | Clean 1-knob A/B: `BO=32` (88 CTAs) vs `BO=64` (`c0`) at `BT<=32` |
| c2 | `128 / 64` | 4 | `32 / 64` | 128 | `6 / 3` | 3 | False | True | A/B: `pf=3` (M=8 winner) + `ba=128 warps2=4` vs `c1` |
| c3 | `256 / 64` | 2 | `64 / 64` | 128 | `4 / 3` | 4 | True | True | Clean 1-knob A/B: end-of-L1 PDL (`pdl_late1=True`) vs `c0` |
| c4 | `256 / 64` | 2 | `64 / 64` | 64 | `6 / 4` | 4 | False | False | A/B: `BR=64` (compact 65–73 KB smem) + `evict3=False` vs `c0` |
| c5 | `256 / 64` | 4 | `32 / 64` | 128 | `6 / 3` | 0 | False | True | A/B: `pf=0` (no prefetch) + `warps2=4` vs `c1` |

## Verification and exactness

- `harness.py check --candidates p6d_wgmma_pf4`: **6/6 PASS** (`rel_l2 = 0.004486588 == stock_rel_l2`, `state_bytes = 0`, 48 `sm_90` kernels/config).
- Full real-shape `sm_90` compile audit across all 6 configs x 8 batch sizes: `max_smem = 98,304 B <= 232,448 B` (co-resident L1+L3 on every config), `0` register spills, verified 16x `ld.global.v4` in Launch 2 at `BA = 256, warps2 = 2`.
- Standalone real-shape CPU parity across `M = 1..64` (including `K = 2816, N = 1056` at M = 30 and M = 64): 100% PASS.
- Exact stock math & RNE roundings; bf16 MMA on GPU with `TRITON_INTERPRET` tf32 switch; deterministic, CUDA-graph safe, Launch 1 never carries `launch_pdl`.

## Risks

- At `M <= 32`, `bo = 64` (44 CTAs, `c0`) vs `bo = 32` (88 CTAs, `c1`) trades half `act` L2 reads + WGMMA against half as many SMs streaming any `w2` HBM misses left after `pf = 4`; `c0` and `c1` directly A/B-test that exact trade-off.
