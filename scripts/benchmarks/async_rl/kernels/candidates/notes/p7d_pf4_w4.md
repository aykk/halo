# p7d_pf4_w4: Wave-3 dense_mlp combining M=8 fast path, warps2=4 + pf=4, unmasked L1, and WGMMA bo_big=64

Key: `dense_mlp|split-k|pf4-w4-maskm-wgmma`. File: `candidates/p7d_pf4_w4.py`, NAME `p7d-pf4-w4`.

## Root-cause diagnosis of `p6d_wgmma_pf4` at M = 8 (`round6d`)

In `round6d`, `p6d_wgmma_pf4 c2` (`warps2 = 4, pf = 3, bo = 32, bo_big = 64`) beat `p3c_splitk_bands` at M = 30 (`334.24 vs 334.27 us`), M = 32 (`334.19 vs 334.26 us`), and crushed it at M = 64 (`383.90 vs 390.79 us` graph, **`333.9 vs 358.6 us` hot = `-24.7 us`**!), while regressing `+30.2 us` cold (`+41.4 us` hot: `288.6 vs 247.2 us`) at M = 8.

`ptxas-blackwell -arch=sm_90a -v` and kernel analysis identified three exact causes (zero register spills or smem differences):
1. **`safe_t = min(offs_t, M - 1)` L2 bank hotspot at M = 8 (`BT = 16`)**: 8 of 16 columns (`t = 8..15`) clamped onto **row 7**, doubling `x` and `act` L2 read transactions and hammering row 7's exact cache lines **8x per CTA across 132 + 88 CTAs** simultaneously (zero rows clamped at M = 32/64, only 2/32 at M = 30).
2. **Synchronous unpipelined 9th tile in Launch 3 (`N = 1056 = 8 * 128 + 32`)**: peeling `if n_full < N:` out of `tl.range(..., num_stages=STAGES)` drained the 6-stage `cp.async` pipeline completely after tile 7 before issuing tile 8 (`32` elements) synchronously, exposing latency on small-M latency-bound calls.
3. **Duplicated Launch 2 code path**: the `if col0 + BA <= N:` branch increased Launch 2 PTX from `468 -> 682` lines (`26 -> 32` regs at `BA = 64`). In addition, `warps2 = 2` hurt `p6d c0/c1/c3/c4` by `+22 us`, so `warps2 = 4 + pf = 4` was never measured together.

## Fixes in `p7d_pf4_w4`

1. **`MASK_M: tl.constexpr = (m % bt) != 0`**: masks `t_ok` on `x` and `act` loads when `m % bt != 0` (eliminating all OOB L2 traffic and the 8x row-7 hotspot at M = 8, plus the 2 OOB rows at M = 30), while staying 100% unmasked at M = 16, 32, and 64.
2. **`K_TAIL: tl.constexpr = (k % bk) != 0`**: at `K = 2816, BK = 64` (`K_TAIL = False`), Launch 1 runs a 100% unmasked weight loop with zero `k_ok` mask and zero tail branch.
3. **Pipelined Launch 3 (`peel_n_big` knob)**: keeps all 9 tiles of `N = 1056` inside `tl.range(0, N, BR, num_stages=STAGES)` (with `safe_o` removing `o_ok`), eliminating the synchronous tail drain at `M <= 32`; `c3` and `c5` A/B-test `peel_n_big = True` at `BT = 64` only.
4. **Lean single-path `warps2 = 4` Launch 2** (`26–32` regs, unrolled `tl.static_range(1, S)`), paired for the first time with `pf = 4` (`c0, c2, c4, c5`) and cleanly A/B-tested against `pf = 3` (`c1, c3`), `ba = 128 vs 256`, `evict3 = True vs False`, and `bo = 32 vs 64`.

## Expected H200 performance (`round6d` baseline: `p3c` 300.8 / 334.3 / 334.3 / 390.8 us)

- **M = 8**: restores `p3c`'s 300 us path (zero row-7 hotspot, zero L3 tail drain, 26-reg Launch 2) + unmasked L1 weight loop -> **`~295–300 us`** (`~1.68–1.70x` stock `502.4 us`).
- **M = 30 / 32**: `warps2 = 4 + pf = 4` + unmasked L1 + `safe_o` L3 -> **`~325–332 us`** (`~1.60–1.63x` stock `530.6 us`).
- **M = 64**: keeps `p6d c2`'s WGMMA `bo_big = 64, s3_big = 3` unmasked M = 64 win (`383.9 us` with `pf = 3`) + `pf = 4` -> **`~376–384 us`** (`~1.44–1.47x` stock `552.3 us`).

## Configs (6)

| Index | `pf` | `ba / small` | `warps2` | `bo / big` | `s3 / big` | `evict3` | `peel_n_big` | A/B Lever |
|---|---|---|---|---|---|---|---|---|
| c0 | 4 | `256 / 64` | 4 | `32 / 64` | `6 / 3` | True | False | Predicted best: `warps2=4 + pf=4` + M=8 fixes + WGMMA `bo_big=64` |
| c1 | 3 | `256 / 64` | 4 | `32 / 64` | `6 / 3` | True | False | 1-knob A/B: `pf=3` vs `c0` `pf=4` |
| c2 | 4 | `128 / 64` | 4 | `32 / 64` | `6 / 3` | True | False | 1-knob A/B: `ba=128` vs `c0` `ba=256` |
| c3 | 3 | `128 / 64` | 4 | `32 / 64` | `6 / 3` | True | True | Exact `p6d c2` M=64 peel + M=8 `MASK_M` fix & lean L2 |
| c4 | 4 | `256 / 64` | 4 | `32 / 64` | `6 / 3` | False | False | 1-knob A/B: `evict3=False` vs `c0` `evict3=True` |
| c5 | 4 | `256 / 64` | 4 | `64 / 64` | `4 / 3` | True | True | WGMMA `bo=64` at `BT<=32` WITH `warps2=4 + pf=4` |

## Verification

- `harness.py check --candidates p7d_pf4_w4`: **6/6 PASS** (`rel_l2 = 0.004486588 == stock_rel_l2`, `state_bytes = 0`, 48 `sm_90` kernels/config).
- `ptxas-blackwell -arch=sm_90a -v` audit across all 6 configs x 8 Ms: `max_smem = 98,304 B`, `max_regs = 96`, **`0` bytes spill stores / loads**.
- Exact stock math & RNE roundings, bf16 MMA on GPU with `TRITON_INTERPRET` tf32 switch, deterministic, CUDA-graph safe, Launch 1 never carries `launch_pdl`.
