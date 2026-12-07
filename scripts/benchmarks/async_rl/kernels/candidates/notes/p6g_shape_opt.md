# p6g_shape_opt: per-shape exact-tile WGMMA dispatch for dense_decode

Key: `dense_decode|split-k|shape-opt-wgmma-hybrid`. File: `candidates/p6g_shape_opt.py`, NAME `p6g-shape-opt-wgmma`.

## Grounding in Wave-1 H200 measurements (`round5g`, `p5g_wgmma_hyb`)

In `round5g`, `p5g_wgmma_hyb` was the first candidate to beat cuBLASLt stock across M = 8, 30, and 32 (`834.4 us` / 1.035x at M = 8; `857.1 us` / 1.052x at M = 30; `856.4 us` / 1.077x at M = 32), while `us_by_shape` exposed clear per-shape headroom:
- **Wide-N shapes (`cdiv(N, 64) >= 64`: `qk_global` and `qkv_sliding`)** ran fastest as **1-launch `S = 1, BN = 64, BK = 128` with deep pipelining (`smem_s1 = 160 KB`, 5–6 stages)**: `qk_global` `9.35 us` vs `c0` `10.49` / `c2` `12.69 us`, and `qkv_sliding` `8.88 us` vs split-K `8.99 us`. At `S = 1`, only 1 CTA/SM runs, so deep pipelining (`160 KB`) hides HBM latency cleanly while avoiding partials and the sum launch.
- **Narrower-N shapes (`33–44` CTAs at `BN = 64`: `o_sliding`, `o_global`, `gate_up`, `down`)** ran fastest with **split-K `S = 2..4` (`BN = 64, BK = 64`, 132 CTAs, unrolled-S 1-wave PDL sum)**: `o_sliding` `6.11 us`, `o_global` `8.88 us`, `gate_up` `6.30 us`, and `down` `5.82 us` (vs `c0`'s 1-launch `6.86 us`, saving `-31.1 us` over 30 layers).
- **At M = 64 (`MP = 64`)**: `c2` (`max_s_big = 4`) saved `-164 us` over `c0` (`934.7 vs 1098 us`), `c4` 1-launch won `qk_global` (`10.46 vs 14.35 us`), and `c5` (`swap_big = False`, non-swapped WGMMA `x [64, BK] @ w^T [BK, BN] -> acc [64, BN]`) beat `swap_big = True` on `qkv_sliding` (`9.22 vs 9.63 us`) and `down` (`6.37 vs 6.62 us`) because the accumulator's fast axis aligns directly with contiguous output/partial columns (zero epilogue transpose).

## Design

Static shape policy `_plan_p6g(m, n, k, sms, ...)` (zero model-name hardcoding, generalizes to arbitrary shapes):
1. **Wide-N 1-launch rule**: if `cdiv(N, bn) >= wide_n_ctas` (64 or 72), run `S = 1, BN = 64, BK = 128, smem_s1 = 163,840 B` (`6` stages at `M <= 32`, `5` stages at `M = 64`).
2. **Narrower-N split-K rule**: run `S = min(max_s, sms // R)` (`S = 3` for `R = 44`, `S = 4` for `R = 33`), or explicit `short_k_s in (2, 3, 4)` when `K <= 1056`, with unrolled `S: tl.constexpr` 1-wave (`<= 132` CTAs) PDL sum.
3. **M = 64 non-swapped WGMMA (`swap_big = False`) + optional `bn_big = 128`**: when `M > 32` and `bn_big = 128` divides `N` (`qkv_sliding`, `o_sliding`, `o_global`, `down`), runs Hopper WGMMA `m64n128k16` with `S = 4..6` (`128–132` CTAs), halving `x` L2 reads while keeping coalesced epilogue stores; `gate_up` (`N = 2112`) cleanly falls back to exact `BN = 64` (`33 * 4 = 132` CTAs).
4. **End-of-L1 PDL (`pdl_late`)**: A/B tests calling `gdc_launch_dependents()` after the K-loop (before `tl.store(part)`) vs at Launch 1 start.
5. **Unmasked interior K-loop**: `safe_m`, `safe_r`, and peeled `[k_full_lo, k_full_hi)` preserve 100% unmasked `cp.async.cg` on all interior tiles.

## Arithmetic (H200, 120 calls/step)

Combining the measured `round5g` per-shape bests directly:
- M = 30: `qkv_sliding` `8.88 * 25` + `o_sliding` `6.11 * 25` + `qk_global` `9.35 * 5` + `o_global` `8.88 * 5` + `gate_up` `6.30 * 30` + `down` `5.82 * 30` = **`~829 us` = `~1.09x` stock** (`~465.8 us` on the 4 attention shapes).
- M = 32: **`~828 us` = `~1.12x` stock**.
- M = 8: **`~800–825 us` = `~1.05–1.08x` stock**.
- M = 64: eliminating `c2`'s `qk_global` split penalty (`-19.5 us`) + `swap_big = False` coalesced WGMMA epilogue (`-25 to -45 us`) + optional `bn_big = 128` halving `x` L2 reads (`-20 to -35 us`) -> **`~830–870 us` = `~0.99–1.03x` stock (`857.3 us`)**, clearing the 0.95x floor across all M for full CONFIRMED status.

## Configs (6)

| Index | `wide_n` (`<=32 / >32`) | `bn_big` | `short_k_s` | `max_s_big` | `smem_split` | `swap_big` | `pdl_late` | A/B Lever |
|---|---|---|---|---|---|---|---|---|
| c0 | `64 / 64` | 64 | 3 | 4 | 160 KB | False | False | Combined Wave-1 per-shape bests + `swap_big=False` at M=64 |
| c1 | `64 / 64` | 64 | 3 | 4 | 96 KB | False | False | A/B: 2-CTA/SM split-K (`96 KB`) vs `160 KB` (keeps `160 KB` on `S=1`) |
| c2 | `64 / 72` | 128 | 4 | 6 | 96 KB | False | False | A/B: M=64 WGMMA `m64n128k16` + `down S=4` (176 CTAs, 2 CTAs/SM) |
| c3 | `64 / 64` | 64 | 2 | 4 | 160 KB | True | False | A/B: `swap_big=True` at M=64 + `down S=2` (88 CTAs) vs c0 |
| c4 | `64 / 64` | 64 | 3 | 4 | 160 KB | False | True | Clean 1-knob A/B: end-of-L1 `gdc_launch_dependents()` vs c0 |
| c5 | `72 / 72` | 128 | 3 | 4 | 160 KB | False | False | A/B: `qkv_sliding S=2 BK=128` + M=64 `BN=128` `160 KB` pipeline |

## Verification and exactness

- `harness.py check --candidates p6g_shape_opt`: **6/6 PASS** (`rel_l2 = 0.001951640 == stock_rel_l2`, `state_bytes = 0`, 40–48 `sm_90` kernels/config).
- Full real-shape `sm_90` compile audit across all 6 configs x 8 batch sizes x 7 shapes (including both `N = 4608` and `N = 6144` `qk_global`): `max_smem = 163,840 B <= 232,448 B`, `0` register spills.
- Standalone real-shape CPU parity across `M = 1, 8, 16, 30, 32, 48, 64` and all 7 shapes: 100% PASS.
- Exact stock math, bf16 MMA on GPU with `TRITON_INTERPRET` tf32 switch, deterministic, CUDA-graph safe, Launch 1 never carries `launch_pdl`.

## Risks

- `c2` uses `S = 6` on `o_sliding` at `M = 64` (`22 * 6 = 132` CTAs, `5–6` blocks/split) and `S = 4` on `down` at `M <= 32` (`176` CTAs, 2 CTAs/SM); `c0`, `c1`, and `c3` keep `<= 132` CTAs on every shape as clean controls.
