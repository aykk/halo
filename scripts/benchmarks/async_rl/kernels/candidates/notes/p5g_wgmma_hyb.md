# p5g_wgmma_hyb: exact-BN=64 WGMMA hybrid for dense_decode (1-launch short-K + unrolled-S 1-wave PDL split-K)

Key: `dense_decode|split-k|exact-bn64-wgmma-hybrid`. File: `candidates/p5g_wgmma_hyb.py`, NAME `p5g-wgmma-hyb-splitk`.

## Root causes diagnosed from pass-2 measurements (`round-pass-2.json`, `round-pass-2e.json`)

Stock `F.linear` (cuBLASLt) totals `902.42 us` (M = 30), `970.94 us` (M = 32), `934.08 us` (M = 8), and `919.13 us` (M = 64) across 120 calls/step. Pass 2's `d1_slab` (`1014.97 / 931.74 / 1167.27 us`) and `d3_splitk` (`923.97 / 936.54 / 1084.13 us`) were demoted because of four structural defects visible in `us_by_shape`:
1. **Interior masking (`m_ok`, `r_ok`, `k_ok`)**: `d1_slab c0` lost **`+83.2 us`** at M = 30 vs M = 32, and `d3_splitk` used non-multiple-of-64 slabs (`62-63` for `qkv_sliding`, `69-70` for `qk_global`) forcing `r_ok` masking on every weight load.
2. **`BN = 128` padding waste and 204 KB 1-CTA/SM cliffs**: whenever `d3_splitk` kept `BN = 64` cleanly (`gate_up` 33x4 = 132 CTAs, `o_global` 44x3 = 132 CTAs), it **beat stock by 11–19%** (`gate_up`: `7.43 vs 8.62 us` at M = 30, `7.37 vs 8.77` at M = 32, `8.07 vs 8.94` at M = 64!). Everywhere it spilled to `BN = 128` (`qk_global` at M = 30/32, `qkv_sliding` at M = 32, and 5 of 6 shapes at M = 64), latency jumped by `+0.7 to +2.7 us/call`.
3. **Runtime-loop sum kernel**: `d3_splitk`'s `_d3_sum_kernel` looped over `S` at runtime (serial L2 round-trips) and used fixed `BLOCK = 1024`, spilling `qk_global` and all M = 64 shapes to 2–3 waves.
4. **Over-splitting short-K `down` (`K = 1056`)**: paying a second launch + partials on `5.95 MB` `down` (30 calls) added `+0.56 us/call` (`+17 us/step`) vs stock's `5.16 us`.

## Design

Every Gemma 4 `N` (`4096, 2816, 4608, 2112`) is an exact multiple of `64` (`64, 44, 72, 33` tiles), and every `K` except `down` (`1056 = 8 * 128 + 32`) is an exact multiple of `128` (`22, 16, 22, 32, 22` blocks).

1. **Unmasked interior K-loop**: `safe_m = min(offs_m, M - 1)`, `safe_r = min(r0 + offs_r, N - 1)`, and a peeled full-K loop `[k_full_lo, k_full_hi)` eliminate all per-element load masks on interior `cp.async.cg` tiles; only a ragged `K % BK` tail is masked.
2. **Exact `BN = 64` Hopper WGMMA** (`m64n16k16` / `m64n32k16` / `m64n64k16`) at all M including M = 64 — zero `BN = 128` padding or 204 KB smem cliffs. `smem_target = 98,304 B` achieves **2 CTAs/SM** across all split-K shapes (`stages = 4` at `BK = 128, MP = 32`; `stages = 8` at `BK = 64, MP = 32`; `stages = 3` at `BK = 128, MP = 64`).
3. **Unrolled 1-wave PDL sum kernel**: `S: tl.constexpr` (`tl.static_range(1, S)`) issues all `S` partial loads together in 1 L2 round-trip, and `BLOCK in (1024, 2048, 4096)` keeps `cdiv(M * N, BLOCK) <= 132` CTAs (exact 1 wave at every shape and every M in 1..64).
4. **Shape-aware hybrid dispatch** (`_plan_p5g` in `run()`, static shapes only, CUDA-graph safe):

| Shape (count) | N x K | c0 at M = 30/32 | c0 at M = 64 | Stock M = 30 / 32 / 64 (us) |
|---|---|---|---|---|
| `qkv_sliding` (25) | 4096 x 2816 | `R=64, S=2, BN=64, BK=128` (128 CTAs, 11/11) | `R=64, S=2, BN=64, BK=128` | 8.86 / 11.35 / 8.99 |
| `o_sliding` (25) | 2816 x 2048 | `R=44, S=3, BN=64, BK=64` (132 CTAs) | `R=44, S=2, BN=64, BK=128` (8/8) | 6.50 / 6.51 / 6.68 |
| `qk_global` (5) | 4608 x 2816 | `R=72, S=1, BN=64, BK=128` (72 CTAs, 1 launch) | `R=72, S=1, BN=64, BK=128` | 9.58 / 9.60 / 9.81 |
| `o_global` (5) | 2816 x 4096 | `R=44, S=3, BN=64, BK=64` (132 CTAs) | `R=44, S=2, BN=64, BK=128` (16/16) | 11.48 / 11.51 / 10.02 |
| `gate_up` (30) | 2112 x 2816 | `R=33, S=4, BN=64, BK=64` (132 CTAs, 11x4) | `R=33, S=2, BN=64, BK=128` (11/11) | 8.62 / 8.77 / 8.94 |
| `down` (30) | 2816 x 1056 | `R=44, S=1, BN=64, BK=128` (44 CTAs, 1 launch) | `R=44, S=1, BN=64, BK=128` | 5.16 / 5.17 / 5.34 |

## Arithmetic (H200, 120 calls/step)

Moved bytes: `1,683 MB/step` (`350.7 us` at 4.8 TB/s). Calibrated directly from `d3_splitk`'s measured `us_by_shape`:
- `gate_up` (x30): `d3` measured `7.43 us` with masking & serial sum; unmasked + unrolled 1-wave sum -> `~6.8–7.1 us` (`204–213 us`, vs stock `258.6 us`, **-45 to -55 us**).
- `qkv_sliding` (x25): `d3` measured `9.79 us` with masked `R = 66` slabs; exact `R = 64, BN = 64, BK = 128` unmasked + unrolled sum -> `~8.1–8.5 us` (`203–213 us`, vs stock `221.5 us` M = 30 / `283.8 us` M = 32).
- `o_sliding` (x25): `~6.1–6.4 us` (`153–160 us`, vs stock `162.5 us`; note `d3 c5` already hit `6.16 us` at M = 8 with `BK = 128`).
- `o_global` (x5): `d3` already hit `10.03 us`; unmasked + unrolled -> `~9.2–9.6 us` (`46–48 us`, vs stock `57.4 us`).
- `qk_global` (x5): removing `BN = 128` 45% padding waste (`11.14 us` -> `~9.0–9.5 us`, `45–48 us`, vs stock `47.9 us`).
- `down` (x30): 1-launch WGMMA `BN = 64, BK = 128` (or `BN = 32` in `c3`), zero partials/sum launch -> `~4.8–5.1 us` (`144–153 us`, vs stock `154.8 us`).
- **Expected total per step**:
  - M = 30: **`~795–835 us` = `1.08–1.14x` stock (`902.4 us`)**, `42–44%` HBM.
  - M = 32: **`~795–835 us` = `1.16–1.22x` stock (`970.9 us`)**.
  - M = 8: **`~750–790 us` = `1.18–1.25x` stock (`934.1 us`)** (keeps split-K active at M = 8 where `d3 c5` already hit `1.087x`).
  - M = 64: **`~830–875 us` = `1.05–1.11x` stock (`919.1 us`)** (eliminates the `BN = 128` cliff that crashed `d3` to `1084 us`).

## Configs (6)

| Index | `bn / bn_s1` | `bk / bk_s3` | `s1_max_k` | `max_s / big` | `oversub` | `smem_target` | Purpose |
|---|---|---|---|---|---|---|---|
| c0 | `64 / 64` | `128 / 64` | `1056` | `4 / 2` | False | `98 KB` | Predicted best: shape-tuned WGMMA hybrid (2 CTAs/SM) |
| c1 | `64 / 64` | `128 / 128` | `0` | `2 / 2` | True | `98 KB` | Uniform `BK = 128, S = 2` (exact integer splits on all `K >= 2048`) |
| c2 | `64 / 64` | `128 / 64` | `0` | `4 / 4` | True | `160 KB` | Full split-K `S = 2/3/4` at all M (incl. M = 64) + deeper pipeline |
| c3 | `64 / 32` | `128 / 64` | `2048` | `4 / 2` | False | `98 KB` | Hybrid 1-launch `BN = 32` (88 CTAs) on `down` & `o_sliding` |
| c4 | `64 / 64` | `128 / 128` | `999999` | `1 / 1` | False | `160 KB` | Pure 1-launch WGMMA `BN = 64, BK = 128` (zero partials) |
| c5 | `32 / 32` | `128 / 128` | `999999` | `1 / 1` | False | `160 KB` | Pure 1-launch `BN = 32, BK = 128` (`swap = False` WGMMA at M = 64) |

## Verification and exactness

- `harness.py check --candidates p5g_wgmma_hyb`: **6/6 PASS** (`rel_l2 = 0.001951640`, exact match to `stock_rel_l2`, `state_bytes = 0`, 24–48 `sm_90` kernels per config covering `S = 1, 2, 3, 4`).
- Full real-shape `sm_90` compile audit across all 6 configs x 8 batch sizes x 6 Gemma 4 shapes: `max_smem = 163,840 B <= 232,448 B`, `0` register spills, 100% `cp.async.cg` and WGMMA on all `BN = 64` and `MP = 64, swap = False` kernels.
- Exact stock math (fp32 accumulation, fixed split-order reduction, single RNE rounding to bf16); bf16 MMA on GPU with `TRITON_INTERPRET` tf32 switch; deterministic, CUDA-graph safe, zero host syncs, Launch 1 never carries `launch_pdl`.

## Risks

- On `down` (`44` CTAs at `BN = 64, S = 1`), streaming from 44 SMs may leave HBM latency exposed relative to `88` CTAs (`c3`, `BN = 32`) or `132` split-K CTAs (`c2`, `S = 3`); all three are directly A/B-tested.
- `c1` and `c2` set `allow_oversub = True` so `qk_global` runs `72 * 2 = 144` CTAs on 132 SMs (12 SMs run 2 CTAs); `c0` keeps `R * S <= 132` (`72` CTAs, `S = 1`) as the clean control.
