# p7g_shape_opt2: Wave-3 dense_decode polish with M=8 hotspot fix, pipelined K_TAIL, and 2-warpgroup M=64 WGMMA

Key: `dense_decode|split-k|shape-opt2-2wg-wgmma`. File: `candidates/p7g_shape_opt2.py`, NAME `p7g-shape-opt2-wgmma`.

## Grounding in Wave-2 H200 measurements (`round6g`)

In `round6g`, `p6g_shape_opt c1` (`smem_split = 98304, max_stages = 8, wide_n_ctas = 64`) achieved `817.89 us` (1.0579x) at M = 8, `833.42 us` (**1.0829x**, attn4 `465.7 us`) at M = 30, and `831.10 us` (**1.1126x**, attn4 `466.4 us`) at M = 32; `c5` (`wide_n_ctas = 72, bk_s2 = 128`) reached `813.00 us` (1.0642x, `qk_g = 8.84, down = 5.57 us`) at M = 8 and `643.3 us` hot at M = 32. At M = 64, `p6g` ran `925–933 us` vs cuBLASLt's `858.07 us`.

## Four surgical Wave-3 improvements

1. **`MASK_M: tl.constexpr = (m < mp)`**: fixes the M = 8 row-7 L2 bank hotspot (where `safe_m = min(offs_m, 7)` forced 8 of 16 columns to read row 7 simultaneously across 132 SMs on all 120 calls), while keeping M = 16, 32, and 64 100% unmasked.
2. **Pipelined `K_TAIL: tl.constexpr = (k % use_bk != 0)`**: for the 5 exact-K shapes (`qkv_sliding`, `o_sliding`, `qk_global`, `o_global`, `gate_up`), `K_TAIL = False` emits a 100% unmasked K-loop with zero tail branch; for `down` (`K = 1056 = 16 * 64 + 32`), `K_TAIL = True` keeps split 2's 32-element tail inside the pipelined `cp.async` loop instead of draining the 8-stage pipeline before a synchronous final load.
3. **Combined `smem_split = 98304` (2 CTAs/SM) + `wide_n_ctas = 72, bk_s2 = 128` (`c1, c4`) and wide-N `S = 1` pipeline tuning (`bk_s1 = 256` 512 B bursts in `c2`, `smem_s1 = 196608` 7–8 stages in `c3, c4`)**.
4. **M = 64 2-warpgroup WGMMA (`warps_big = 8, bn_big = 128, swap_big = False`)**: doubles WGMMA concurrency per CTA and halves per-thread accumulator registers for `[64, 128]` (`ptxas-blackwell -arch=sm_90a` verified **62–64 registers, 0 spills, `wgmma.mma_async`**, `98 KB` at 4 stages / `147 KB` at 6 stages / `196 KB` at `BK = 128` 4 stages!).

## Expected H200 performance (`round6g` stock: 860.5 / 868.8 / 907.7 / 858.1 us)

- **M = 8**: `MASK_M` removes 8x row-7 L2 hotspot + pipelined `down` tail -> **`~790–808 us` (`~1.065–1.09x`)**.
- **M = 30 / 32**: `p6g c1` (`833.4 / 831.1 us`) minus pipelined `down` tail (`-8 to -12 us`) and `S = 1` tuning -> **`~818–826 us` (`~1.09–1.10x` at M = 30, `~1.12–1.13x` at M = 32)**.
- **M = 64**: 2-warpgroup `warps_big = 8, bn_big = 128` (62–64 regs, coalesced stores, half `x` L2 reads, A/B `max_s_big = 2/4/6` and `bk_big = 64/128`) -> **`~845–885 us` (`~0.97–1.02x`, targeting >0.95x floor and cuBLASLt parity)**.

## Configs (6)

| Index | `wide_n` (`<=32 / >32`) | `bk_s1 / s2 / big` | `bn_big` | `max_s_big` | `smem` (`s1 / sp / big`) | `warps_big` | A/B Lever |
|---|---|---|---|---|---|---|---|
| c0 | `64 / 72` | `128 / 64 / 64` | 128 | 4 | `160 / 96 / 144 KB` | 8 | `p6g c1` + `MASK_M` + pipelined `K_TAIL` + M=64 2-WG WGMMA |
| c1 | `72 / 72` | `128 / 128 / 64` | 128 | 6 | `160 / 96 / 144 KB` | 8 | Combines `c1` (`96 KB`) + `c5` (`wide_n=72, bk_s2=128`) + 2-WG `S<=6` |
| c2 | `64 / 72` | `256 / 64 / 64` | 128 | 4 | `192 / 96 / 144 KB` | 8 | A/B: wide-N `S=1` `BK=256` (512 B bursts, 11 K steps) |
| c3 | `64 / 72` | `128 / 64 / 128` | 128 | 2 | `192 / 96 / 192 KB` | 8 | A/B: 7–8 stage `S=1` + low-partial M=64 (`max_s_big=2, BK=128, W=8`) |
| c4 | `72 / 72` | `128 / 128 / 64` | 128 | 4 | `192 / 96 / 96 KB` | 8 | A/B: 2-CTA/SM M=64 (`96 KB, 62-64 regs, W=8`) + `wide_n=72` |
| c5 | `64 / 64` | `128 / 64 / 64` | 64 | 4 | `160 / 96 / 96 KB` | 4 | Clean control isolating `MASK_M` + pipelined `K_TAIL` vs `p6g c1` |

## Verification

- `harness.py check --candidates p7g_shape_opt2`: **6/6 PASS** (`rel_l2 = 0.001951640 == stock_rel_l2`, `state_bytes = 0`, 40–48 `sm_90` kernels/config).
- `ptxas-blackwell -arch=sm_90a -v` audit across all 6 configs x 8 Ms x 7 shapes (incl. `N = 6144`): `max_smem = 196,608 B <= 232,448 B`, `max_regs = 112`, **`0` bytes spill stores / loads**.
- Exact stock math, bf16 MMA on GPU with `TRITON_INTERPRET` tf32 switch, deterministic, CUDA-graph safe, Launch 1 never carries `launch_pdl`.
