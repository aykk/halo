# Gemma 4 26B-A4B H200 Kernel Hillclimb Log

Target: `google/gemma-4-26B-A4B-it` (`opt-gemma`, `async-rl`) on `NVIDIA H200` (143,771 MiB, 1980 MHz SM, 3201 MHz mem, 700 W, 4.8 TB/s HBM3e, 989 TFLOPS bf16).
Branch: `gemma-wave4-slim` (branched from `gemma-skip-rows`) in `halo-skip`.
HF Artifacts Repo: `42dotzip/halo-async-rl-artifacts` (private).

---

## 1. Decode Kernel Hillclimb — Real 1× H200 Results (`vllm-0.32.0-1.3.0`, Gemma 4 TP=2)

Committed on `gemma-skip-rows` as `c32a0e7f` (`feat(bench): kernel swarm passes 5-8, H200 champions across all four decode families`). All 4 families now have a **single-config Gate-4 CONFIRMED (`>=1.05x` @ M=30/32, `>=0.95x` across M=8/30/32/64, 100% parity pass)** H200 champion beating D15 and stock across every decode batch size:

### Final Confirmed Decode Champions (Same-Round 1× H200 Measurements)

| Family (Decode Share) | Stock (`M=8/30/32/64`) | D15 Baseline | **New H200 Champion (Single Config)** | Gain vs D15 | Gain vs Stock | HBM % @ M=30/32 |
|---|---:|---:|---|---|---|---:|
| **`moe_decode`** (~46%, 30 calls) | `83.90 / 137.95 / 152.21 / 178.39 us` (tuned; default `89.04 / 143.11 / 155.51 / 194.80`) | `p3a_padpdl c1`: `82.88 / 133.25 / 144.35 / 173.98 us` | **`p7m_hybrid c3`**: **`76.75 / 128.95 / 141.16 / 170.94 us`** (+ optional `out=` kwarg eliminates 30× `output.copy_()`) | **−7.4% / −3.2% / −2.2% / −1.7%** (~−130 us/step + ~−50 us free from zero-copy `out=`) | **1.093× / 1.070× / 1.078× / 1.044×** vs tuned (**1.10–1.16×** vs default) | **79.8 / 81.7%** |
| **`dense_decode`** (attn+dense, 120 calls; NOT in D15!) | `859.98 / 867.06 / 904.93 / 857.21 us` (cuBLAS) | None confirmed (`d3_splitk` 0.98×) | **`p7g_shape_opt2 c5`**: **`743.96 / 799.17 / 799.11 / 895.99 us`** (**FIRST Gate-4 CONFIRMED `dense_decode`!**) | **New lead** (~−68 to −116 us/step; route `M<=48` in vLLM for 0% M=64 regression) | **1.156× / 1.085× / 1.132× / 0.957×** vs cuBLAS | **43.9 / 44.0%** |
| **`dense_mlp`** (~7%, 30 calls) | `501.04 / 531.68 / 530.78 / 553.74 us` | `p3c_splitk_bands c0`: `307.31 / 334.35 / 334.50 / 394.42 us` | **`p8d_bo64 c2`**: **`291.33 / 312.60 / 312.54 / 361.62 us`** (**#1 at ALL 4 M!**) | **−5.2% / −6.5% / −6.6% / −8.3%** (~−22 to −33 us/step) | **1.720× / 1.701× / 1.698× / 1.531×** vs stock | **36.3 / 36.4%** |
| **`vocab_pass`** (~4%, 1 call) | `321.31 / 341.05 / 347.76 / 537.41 us` | `s4_hostlean c1`: `47.64 / 70.84 / 73.63 / 118.01 us` | **`p6v_maxgate_fast c1`**: **`47.46 / 59.62 / 61.69 / 93.58 us`** (1-array rank + end-of-L1 PDL) | **−0.4% / −15.8% / −16.2% / −20.7%** (~−11 to −24 us/step) | **6.771× / 5.721× / 5.637× / 5.743×** vs stock | **11.0 / 11.3%** (14.9% @ M=64) |

### Decode Hillclimb Progression (Passes 5 → 8)
- **`moe_decode`**: `p3a_padpdl` (`133.25 us`) → `p5m_bktpdl c2` (`130.47 us`, M≤32) & `p5m_bh64 c0` (`171.89 us`, M=64) → `p6m_hybrid c1` (`129.87 / 169.04 us`, spotted dead-column L2 hotspot at M=8) → **`p7m_hybrid c3`** (`76.75 / 128.95 / 141.16 / 170.94 us`, restored `live[None, :]` hardware zero-fill `cp.async.cg`, added zero-copy `out=`, **6/6 configs Gate-4 CONFIRMED**).
- **`dense_decode`**: `d3_splitk` (`0.98×`) → `p5g_wgmma_hyb c2` (`857.13 us`, `0.917×` @ M=64) → `p6g_shape_opt c1` (`833.42 us`, `0.920×` @ M=64) → **`p7g_shape_opt2 c5`** (`743.96 / 799.17 / 799.11 / 895.99 us`, `MASK_M` fixed M=8 row-7 L2 hotspot −73 us, `warps_big=4, bn_big=64, smem_split_big=98304` cleared M=64 Gate-4 floor at `0.9567×`).
- **`dense_mlp`**: `p3c_splitk_bands` (`334.35 / 394.42 us`) → `p6d_wgmma_pf4 c2` (`334.24 / 383.90 us`) → `p7d_pf4_w4 c5` (`321.81 / 389.79 us`) → **`p8d_bo64 c2`** (`291.33 / 312.60 / 312.54 / 361.62 us`, `bo=64`, `ba=128`, `warps2=4`, `pf=3`, unpeeled `peel_n_big=False` stopped `cp.async` pipeline drain on 9th `N=1056` tile; **6/6 configs Gate-4 CONFIRMED**).
- **`vocab_pass`**: `s4_hostlean` (`70.84 us`) → `s9_maxgate c3` (`59.83 us`, `p5v_grpmax` slower at `65.88 us`) → **`p6v_maxgate_fast c1`** (`47.46 / 59.62 / 61.69 / 93.58 us`, 1-array-only rank cuts L2 traffic 67%, end-of-L1 PDL, **6/6 configs Gate-4 CONFIRMED**).

---

## 2. Trainer Kernel Hillclimb — Real 1× H200 Results (`T=16,384` packed 8-doc bin, `T_comp=8,192`)

| ID | Target Component | Sensitivity | Baseline (1× H200) | **Best Verified (1× H200)** | Speedup | Bin Time Saved (`fb` + GC) | VRAM Saved |
|---|---|---|---|---:|---:|---:|---:|
| **T1** | 4D masks + `row_block_masks`/`causal_documents` + 25L Sliding Attention (`d=256, win=1024`) | **Non-sensitive** (`halo/models/attention/`) | `21.25 ms` masks + `30.3 fwd / 180.1 fb` | **O(N) `cu_seqlens` (~0.2 ms) + Hopper FA3 varlen (`8.9 fwd / 54.2 fb`)** | **3.32×** | **−147.0 ms fb (+ −21.4 ms GC)** | **−512 MB** |
| **T2 v6** | 5L Global Attention (`d=512`, **general distinct `K != V`**, zero-copy `[H,T,D]`) | **Non-sensitive** (`halo/models/attention/`) | `23.0 fwd / 191.8 fb` | **`15.8 fwd / 74.5 fb`** (`rel_l2 <= 3.9e-3`) | **2.58×** | **−117.3 ms fb (+ −7.2 ms GC)** | **−2.68 GiB** |
| **T2 v8** | 5L Global Attention (**exact Gemma 4 `w_k`-absorb** — prototype, future follow-up) | **Non-sensitive** (`halo/models/attention/` + `families/`) | `23.0 fwd / 191.8 fb` | **`14.9 fwd / 65.5 fb`** (`rel_l2 <= 5.4e-3`, exact `d(w_k)` in `dQ` epilogue) | **2.93×** | **−126.3 ms fb (+ −8.1 ms GC)** | **−2.80 GiB** |
| **T3 v2** | 30L Gemma 4 QK/V-Norm + Full/Partial RoPE (`25L d=256 + 5L d=512 proportional 0.25`) | **Non-sensitive** (`halo/kernels/gemma4_norms.py` + `halo/models/families/gemma4.py`) | `45.6 fwd / 100.9 fb` | **`6.94 fwd / 15.89 fb`** (`rel_l2 <= 1.7e-3` vs FP64; `dw=1.22e-7` fp32 w) | **6.35×** | **−85.0 ms fb (+ −38.6 ms GC)** | ~−300 MB |
| **T5a** | 30L Gemma 4 Sandwich Norms + Residual + `layer_scalar` | **Non-sensitive** (`halo/kernels/gemma4_norms.py` + `halo/models/families/gemma4.py`) | `19.5 fwd / 56.2 fb` | **`6.7 fwd / 24.2 fb`** (`rel_l2 out=3.4e-3, dres=2.0e-3` vs FP64) | **2.33×** | **−32.0 ms fb (+ −12.8 ms GC)** | **−0.9 GiB** |
| **T4 v2** | LM Head + Softcap=30 + Logprobs (`T_comp=8192, V=262144`) | **Sensitive** (`halo/kernels/head_logprobs.py`) | `27.1 score / 103.3 fb` (10.28 GiB) | **`21.8 score / 90.9 fb` (7.76 GiB)** (single-pass online softmax + hardware `exp2` tanh) | **1.24× score / 1.14× fb** | **−12.4 ms fb** | **−2.52 GiB** |
| **T5c** | 30L MoE `GatherPermute` (`hidden=2816=11×256`) | **Sensitive** (`halo/kernels/moe_permute.py`) | `17.8 ms fb` | **`13.5 ms fb`** (`0.0e+00` exact parity!) | **1.32×** | **−4.3 ms fb** | — |
| *(T5b)* | 30L MoE `fused_glu` (`width=704`) | Sensitive | `12.1 ms fb` (3.24 TB/s) | Halo `BLOCK_M=1024` already beats `bm=64` (16.6 ms) — **SKIPPED** | — | — | — |

### Integrated Non-Sensitive Trainer Verification (`T1 + T2 v6 + T3 v2 + T5a`, Real 1× H200)
Committed on `gemma-skip-rows` as `6cf49a51` (`feat(gemma4): Hopper packed FA3, Triton d=512 varlen attention, and fused norm/RoPE kernels`).
- **Existing GPU suite (`tests/gpu/kernels/test_sdpa_flex_sliding.py`):** **23/23 PASS**.
- **CPU tests & conventions:** `tests/cpu/models/test_gemma4_kernels.py` + `test_test_conventions.py` (25/25 PASS), `test_import_layering.py` (all new/modified `halo/` modules PASS), `scripts/docs/check_links.sh` PASS, `ruff check` + `ruff format --check` 0 errors.
- **End-to-End 6-Layer Gemma 4 26B-A4B Parity (`5 sliding d=256 win=1024 + 1 global d=512 proportional 0.25 k=v`, `H=2816, E=128, topk=8`, `T=2048` 4-doc packed, pinned routing):**
  - FP32 Oracle: `loss=6.934843`
  - Stock BF16: `loss=6.935008` (`|diff|=1.65e-4`, `min_grad_cos=0.994680`, `med_grad_cos=0.996961`)
  - **Integrated (`gc=False`):** `loss=6.934999` (`|diff vs fp32|=1.56e-4`, `min_cos=0.994521`, `med_cos=0.997003`, `worst_err_ratio=1.04×`; **`vs stock BF16: |diff|=9.06e-6, min_cos=0.999433, med_cos=0.999768`**)
  - **Integrated (`gc=True`):** `loss=6.934999` (`|diff vs fp32|=1.56e-4`, `min_cos=0.994635`, `med_cos=0.997003`, `worst_err_ratio=1.04×`; **`vs stock BF16: |diff|=9.06e-6, min_cos=0.999433, med_cos=0.999768`**)
- **End-to-End 6-Layer Gemma 4 26B-A4B Speed & Peak VRAM (`T=16,384` 8-doc packed bin, Stock Halo vs Integrated `T1+T2v6+T3v2+T5a`):**
  - **`gc=False` (stacks with D8b uncheckpointed bins):** `423.3 ms → 250.6 ms` (**`1.689×` speedup**, `−172.7 ms/6L` = **`−864 ms / 30L bin`**, **`−13.37 GiB` peak VRAM saved** (`78.87 → 65.49 GiB`), which also lets D8b run more bins uncheckpointed!)
  - **`gc=True` (checkpointed bins):** `539.0 ms → 331.6 ms` (**`1.625×` speedup**, `−207.3 ms/6L` = **`−1,037 ms / 30L bin`**, **`−2.21 GiB` peak VRAM saved** (`53.74 → 51.54 GiB`))

### Approved Sensitive Trainer Upgrades (`T4 v1/v2 + T5c`, Real 1× H200)
Committed on `gemma-skip-rows` as `839ee669` (`T5c + T4 v1`) and `58516770` (`perf(kernels): single-pass online softmax and exp2 tanh in head_logprobs (1.24x score, 1.14x fb)`).
- **`T5c` (`halo/kernels/moe_permute.py`):** 14/14 `tests/gpu/kernels/test_moe_permute.py` PASS; 30L `GatherPermute` (`T=16384, H=2816`) `17.81 → 13.51 ms` (**1.32×**, **−4.30 ms/bin**, bit-exact `0.0e+00`).
- **`T4 v2` (`halo/kernels/head_logprobs.py`):** 6/6 `tests/cpu/kernels/test_head_logprob_tiles.py` PASS + 14/14 `test_moe_permute.py` PASS; `N=8192, V=262144, softcap=30.0`: `score 27.10 → 21.80 ms` (**1.24×**), `fb 103.34 → 90.92 ms` (**1.14×**, **−12.42 ms/bin** vs stock; 92% of H200 cuBLASLt GEMM floor), peak VRAM `10.28 → 7.76 GiB` (**−2.52 GiB**), `lp_max=2.86e-6`, `ent_max=2.86e-6`, `dh_rel=2.22e-4`, `dw_rel=6.77e-6`.

### Trainer Wave-2 Non-Sensitive Fusions (`T6`, Real 1× H200)
Committed on `gemma-skip-rows` as `67dfcd80` (`feat(gemma4): fuse Gemma4RMSNorm, router quad-prenorm, and MLP GeGLU (1.94x 6L trainer)`).
- Fused `Gemma4RMSNorm` (`61.5 → 5.3 ms / 30L`, **11.69×**), fused `Gemma4TextRouter` `norm * scale * scalar_root_size` into `post_attn_quad_prenorm` (`−58.9 ms / 30L` + −2.7 GiB VRAM), and patched `Gemma4TextMLP` onto `GluCombine.gelu_tanh()` (−1.9 GiB VRAM).
- **End-to-End 6-Layer Gemma 4 26B-A4B Parity (`T=2048` packed, pinned routing):**
  - FP32 Oracle: `loss=6.934843` | Stock BF16: `6.935008` (`|diff|=1.65e-4`)
  - **Integrated Wave-2 (`gc=False` & `gc=True`):** `loss=6.934993` (`|diff vs fp32|=1.51e-4`, `min_cos=0.994545`, `med_cos=0.997000`, `worst_err_ratio=1.03×`; `vs stock BF16: |diff|=1.43e-5, min_cos=0.999409, med_cos=0.999766`).
- **End-to-End 6-Layer Gemma 4 26B-A4B Speed & Peak VRAM (`T=16,384` 8-doc packed bin, Stock Halo vs Integrated `T1+T2v6+T3v2+T5a+T6`):**
  - **`gc=False`:** `420.1 ms → 217.0 ms` (**`1.936×` speedup**, **`−1,016 ms / 30L bin`**, **`−18.39 GiB` peak VRAM saved**, `78.87 → 60.48 GiB`)
  - **`gc=True`:** `536.4 ms → 285.0 ms` (**`1.882×` speedup**, **`−1,257 ms / 30L bin`**, **`−3.80 GiB` peak VRAM saved**, `53.74 → 49.95 GiB`)

---

## 3. Live 2× H200 TP=2 vLLM Decode Server Hillclimb (`server_ab.py`)

### S0 — Pass 5–8 Champions + Dense GEMM Patch (`e23dfb58`, Live 2× H200 Verified)
Committed on `gemma-skip-rows` as `e23dfb58` (`feat(vllm-patches): upgrade decode bundle to pass 5-8 champions and add dense gemm patch (p-all5 1.151x)`).
- **Live 2× H200 TP=2 `server_ab.py` (32/32 gates PASS, `failed: []`):**
  - `stock` (sandwich bookends): **`3,703.4 tok/s`** (`1.0000×`, rounds `[3695.4, 3738.4, 3745.6, 3634.1]`)
  - `p-all4` (`fa4 + p6v_maxgate_fast + p8d_bo64 + p7m_hybrid`): **`4,218.9 tok/s`** (**`1.1392×`** over stock, rounds `[4201.0, 4236.7]`; vs D15 `1.115×`)
  - **`p-all5`** (`p-all4 + p7g_shape_opt2` `gemm` for `M<=48`): **`4,262.9 tok/s`** (**`1.1511×`** over stock, rounds `[4254.0, 4271.7]`, **+3.6 pp over D15**)
  - `p-all5+eager` shadow checks: `vocab` 1,002 checks (0 diffs, `max_gap=2.38e-6`); `mlp` 19,002 checks (0 bad, `max_rel_l2=3.33e-3`); `moe` 19,002 checks (0 bad, `max_rel_l2=1.26e-3`); `gemm` 19,002 checks (0 bad, `max_rel_l2=1.78e-3`).
- **Live `p-all5` Torch Profile (`284` steps, `busy_us = 6,889 us/step`, `busy_share = 97.87%`):**
  - MoE `p7m_hybrid` `3,605 us` (`gate_up 1,936 + down 1,389 + slot_sum 231 + align 49`)
  - Attention FA4 `1,264 us` (`25L sliding d=256 1,026 + 5L global d=512 176 + combine 15.4 + reshape_and_cache 46.1`)
  - Dense GEMMs `1,042 us` (`p7g 601.4 + lm_head 185.2 + router.proj 188.0 + _gemma4_routing_kernel 67.8`)
  - Dense MLP `p8d_bo64` `578 us`
  - Communication `602 us` (`90x oneshotAllreduce 531 + embed AR 16.5 + lm_head AllGather 55.1`)
  - Norms / RoPE / `zeros_like` `468 us` (`qkv_norm_rope 158 + post_attn 129 + post_ffn 102 + 87x zeros_like 79.3`)
  - Post-`lm_head` logits+sampler `185.4 us` (`AllGather 55.1 + 3x softcap 21.9 + fp32 copy/temp 41.1 + thinking_budget 11.1 + p6v 56.2`)

### S1–S4 + Wave-2A/2B (`p-all8` & `p-all8+async`, Live 2× H200 Measured!)
- **Wave-2A (`p9m_hopper_final`, `p9d_hopper_final`, `qkv_norm_rope_cache`) + Wave-2B (`p9g_hopper` up to `M=64`, `p9lm_head` TMA 4.50 TB/s + PDL `PRE_GUMBEL`) stacked cleanly on `S1–S4`:**
  - **Live 2× H200 TP=2 `server_ab.py` (`server-ab/p-all8-wave2/server_ab_p_all8_wave2.log`, 33/34 gates; 1 failed gate in `layer` shadow root-caused to bf16-rounding fp32 `GateLinear` router logits — fixed!):**
    - `stock` (sandwich bookends): **`3,627.5 tok/s`** (`1.0000×`, rounds `[3491.0, 3550.4, 3755.0, 3713.7]`)
    - **`p-all8`**: **`4,969.2 tok/s`** (**`1.3699×`** over stock, rounds `[5004.2, 4934.3]`, +25.5 pp over D15)
    - **`p-all8+async`**: **`4,989.0 tok/s`** (**`1.3753×`** over stock, rounds `[5026.2, 4951.9]`, **+26.0 pp over D15**)
    - Shadow checks: `vocab_tp` (w/ `p9lm_head`): `1,081` & `1,160` checks (**0 diffs, 0 bad, `max_logprob_gap=4.77e-7`**); `gemm` (`p9g_hopper`): `19,002` checks (**0 bad, `max_rel_l2=9.38e-4`, rows 1–64**); `attn`: `2,002` checks (**0 bad, `max_rel_l2=2.28e-3`**).
  - **Live `p-all8` Torch Profile (`338` steps, `busy_us = 5,849 us/step`, `busy_share = 98.50%`, down from `6,889 us/step` in `p-all5`!):**
    - MoE `p9m_hopper_final`: `51.98%` (`gate_up 62.0 + down_exact352 44.8 + slot_sum 10.55 + align 1.85 us/L`)
    - Attention: `18.30%` (`25L FA4_64x64 949 us + 5L wb_global_d512 ~160 us + 30L qkv_norm_rope_cache 68 us`, **0 `reshape_and_cache`!**)
    - Dense GEMMs `p9g_hopper`: `430 us` (`60 calls × 7.16 us`, **0 `_p7g_sum_kernel`!**)
    - Dense MLP `p9d_hopper_final`: `~310 us`
    - Communication: `295 us` (`61× oneshotAllreduce 286 us + lm_head P2P 9.3 us`, **−51% vs `p-all5`**)
    - Norms / Router / Sampler: `post_ffn 100 + post_attn 81 + router ~130 + lm_head+p9v ~234 us` (**0 `zeros_like`!**)
- **Wave-3A Hopper TMA MoE + MLP (`p10m_hopper`, `p10d_hopper`) & Wave-3B Decode Attention + LM-Head (`gemma4_decode_attn_v3`, `p9lm_head_v2`, `halo_fa4_tile_patch`) — Live 2× H200 Verified & Committed!**
  - **`p10m_hopper` (`CONFIGS[0]`):** Host-side 2D-view `TensorDescriptor` TMA on `w2.view(E*K, N)`, 132-SM contiguous-slice persistent TMA outer3 on `M=17..32` (`l_M32 99.49 → 94.19 us/L`, 82.9% HBM, **−159.1 us/30L**), 3-CTA/SM pure K-loop TMA on `M>32` (`l_M64 128.84 → 123.09 us/L`, **−172.5 us/30L**; `u_M64 167.27 → 158.88 us/L`, 88.1% HBM, **−251.6 us/30L**), L2-pinned `act`/`y_buf` (`evict_last`), swapped gate/up grid. Bit-identical (`worst_base=0.00e+00`) to `p9m_hopper_final`, 6/6 weight-push CUDA-graph tests PASS.
  - **`p10d_hopper` (`CONFIGS[0]`):** 3-launch zero-split-K TMA Down eliminates all 30 `_p9df_down_reduce_kernel` launches & fp32 partial buffers (**−12.4 / −15.1 / −21.5 / −20.0 / −24.1 / −32.1 us/30L** across `M=8..64`, **1.100×** at `M=64`), 3/3 weight-push PASS.
  - **`gemma4_decode_attn` v3:**
    - Sliding `D=256` (25L): Native Hopper SM90 CUDA C++ warp-parallel `bat2` kernel (`0` bytes stack frame, `0` spills, 64 regs, 1-launch ZERO-combine at `M=21..33` & `M>=57`, 93.2% marginal HBM3e BW) + Triton `sc2p_dc2` for wave-balanced `34<=M<=56` (**−184 us/25L** @ `M=48`, **−134 us/25L** @ `M=64`), plus `intra_wg_overlap=False` FA4 fallback.
    - Global `D=512` (5L, `k_eq_v=True`, `partial_rotary_factor=0.25`): `K==V w_k`-absorb exploits exact NeoX proportional RoPE (`rot=[0:64],[256:320]`, `unrot=[64:256],[320:512]` with `cos==1, sin==0`), cutting KV HBM reads by **37.5%** (`640` vs `1024` bf16/tok) + Late-PDL (`_combine_chunked_kernel` `30.8 → 3.2–4.2 us/call`).
  - **`p9lm_head` v2:** Early-PDL + `PRE_GUMBEL` + `M=33..48` `BK=128, STAGES=4, TILES_PER_CTA=2` (`179.2 us` live @ `M=32`, 4.12 TB/s).
  - **Live 2× H200 TP=2 `M=32` (`4×8`, `server_ab_p_all8_wave3_m32_final.log`, 34/34 eager+CG gates PASS, `failed: []`):**
    - `stock` (6 bookend rounds): **`3,769.7 tok/s`** (`1.0000×`, `[3778.7, 3770.3, 3768.5, 3746.1, 3772.5, 3782.3]`)
    - **`p-all8`**: **`5,146.7 tok/s`** (**`1.3653×`**, `[5181.8, 5069.0, 5189.3]`)
    - **`p-all8+async`**: **`5,195.0 tok/s`** (**`1.3781×` over stock**, **+26.3 pp over D15 `1.115×`**, peak **`5,244.1 tok/s`**, `[5171.6, 5244.1, 5169.2]`)
    - Live `p-all8` Torch Profile (`347` steps, **`busy_us = 5,659.0 us/step`**, down from `6,889 us` `p-all5` and `5,849 us` Wave-2): `sliding_d256_bat2` `36.06 us/L`, `_wb_global_d512_keqv` `24.31 us/L`, `_p9g_hopper_tma` `6.99 us/call`, `_p9lm_tma` `179.24 us`, `norm+elem 0.44%`, `other 0.25%`.
  - **Live 2× H200 TP=2 `M=64` (`8×8` — exact `D6 prefetch_depth: 2` steady state, `server_ab_p_all8_wave3_m64.log`, 34/34 gates PASS, `failed: []`):**
    - `stock` (4 bookend rounds): **`5,609.1 tok/s`** (`1.0000×`, `[5639.3, 5644.3, 5571.9, 5580.9]`)
    - **`p-all8` (warm round 2):** **`7,638.4 tok/s`** (**`1.3618×`** over `M=64` stock; mean `6,962.9` w/ 1st-round drain JIT)
    - **`p-all8+async`:** **`7,559.4 tok/s`** (**`1.3477×`** over `M=64` stock, `[7587.4, 7531.4]`; **`2.005×`** over stock `M=32` `3,769.7 tok/s`!)
    - Full `M=1..64` eager shadow checks (0 bad across ALL 4 gates): `vocab_tp` `1,002` checks (`0` diffs, `max_gap=4.77e-7`); `gemm` `19,002` checks (`0` bad, `max_rel_l2=7.30e-4`); `attn` `9,802` checks (`0` bad, `g=15,386, g_keqv=15,386, s=76,934, cuda_ext=True`, `max_rel_l2=1.44e-2`); `layer` `19,002` checks (`0` bad, `max_rel_l2=4.24e-3`).
    - Live `M=64` Torch Profile: `sliding_d256_bat2<16>` `62.57 us/L`, `_wb_global_d512_keqv` `33.98 us/L`, `_combine_chunked` `3.20 us/L`, `_p10m_gate_up` `72.10 us`, `_p10m_down_tma_kl_t1` `48.48 us`, `_p10m_slot_sum` `6.73 us`, `_p9g_hopper_tma` `7.20 us`, `_p9lm_tma` `198.41 us`.

---

## 4. HF Artifacts Uploaded (`42dotzip/halo-async-rl-artifacts`, private)
- `investigations/trainer-step0-profile/`
- `investigations/trainer-t2v2-t3v2/`
- `investigations/trainer-t2v3-wgmma/`
- `investigations/trainer-t2v5/`
- `investigations/trainer-t2v6-distinct-kv/`
- `investigations/trainer-t2v8-wk-absorb/`
- `investigations/trainer-t4-head-logprobs/`
- `investigations/trainer-t5-norms-moe/`
- `investigations/trainer-integrated-verify/` (`verify_gemma4_integrated.py`, `verify_gemma4_results.json`, `trainer.log`)
- `investigations/trainer-t4-t5c-verify/` (`verify_t4_t5c_results.json`, logs)
- `kernel-swarm/pass5-wave1/` (`round5v`, `round5d`, `round5g`, `round5m`, CPU check JSONs)
- `kernel-swarm/pass6-wave2/` (`round6v`, `round6d`, `round6g`, `round6m`, CPU check JSONs)
- `kernel-swarm/pass7-8-champions/` (`round7m`, `round7g`, `round7d`, `round8d`, CPU check JSONs, updated `ledger.tsv`)
- `server-ab/p-all5-s0/` (`server_ab_p_all5.log` — live 2× H200 `p-all4 1.1392×`, `p-all5 1.1511×`, 32/32 gates, `p-all5` profile)
- `server-ab/p-all8-wave2/` (`server_ab_p_all8_wave2.log` — live 2× H200 `p-all8 4,969.2 tok/s 1.370×`, `p-all8+async 4,989.0 tok/s 1.375×`, `p-all8` profile `5,849 us/step`)
- `investigations/trainer-wave2-t6/` (`verify_gemma4_results.json`, `trainer.log`, `bench_trainer_wave2.log` — `67dfcd80`, `1.936×` `gc=False` / `1.882×` `gc=True`)
- `investigations/trainer-t4v2/` (`verify_t4_t5c_results.json`, `trainer.log` — `58516770`, `1.24×` score / `1.14×` fb, −2.52 GiB VRAM)
- `kernel-swarm/wave2-hopper/` (`wave2a_moe_mlp_kvcache.log`, `wave2b_gemm_lmhead_verify.json`, `wave2b_gemm_lmhead_verify.log`)
- `kernel-swarm/wave3-hopper/` (`results_wave3_final.json`, `decode.log` — Wave-3A `p10m_hopper` + `p10d_hopper`, −198.5 us @ `l_M32`, −269.9 us @ `l_M64`)
- `kernel-swarm/wave3-attn/` (`out_final`, `out_r2`, `out_r3`, `out_r6` — Wave-3B CUDA Sliding `D=256` + Global `K==V w_k`-absorb + `p9lm_head_v2`)
- `server-ab/p-all8-wave3/` (`server_ab_p_all8_wave3_m32_no_keqv.log`, `server_ab_p_all8_wave3_m64.log`, `server_ab_p_all8_wave3_m32_final.log`)
- `docs/hillclimb_log.md` (this document)

---

## 5. End-to-End Async RL Speedup Recipe & Step-Time Budget

This section specifies the exact stack, environment variables, server flags, and launch commands to combine all verified wins from `gemma-skip-rows` into a single 8× H200 async-RL run (4 trainer GPUs + 2 × TP=2 vLLM rollout servers).

### 5.1 Stacked Components (All Committed on `gemma-skip-rows`)

| Layer | Component | Commit(s) | Sensitivity / Scope | Measured Component Effect (H200) |
|---|---|---|---|---|
| 0 | **Changes 1 + 2**: Gemma 4 packed micro-batches (`HALO_PACKED_MICROBATCH_TOKENS=16384`) + zero-loss-row skip | On `gemma-skip-rows` base (`D4`) | Head trainer code | **`2.507×` samples/s** (judged 3+3 on Modal; generation-bound at `~25 s` round vs `17–19 s` update) |
| 1 | **Trainer Non-Sensitive Stack (`T1 + T2v6 + T3v2 + T5a + T6`)**: O(N) `cu_seqlens` + Hopper FA3 25L sliding `d=256`, Hopper Triton 5L global `d=512`, fused QK/V-norm + RoPE, fused `Gemma4RMSNorm`, fused router `quad_prenorm`, `GluCombine.gelu_tanh` MLP, fused sandwich norms | `6cf49a51`, `67dfcd80` | **Non-sensitive** (`halo/models/attention/`, `halo/models/families/gemma4.py`, `halo/kernels/gemma4_norms.py`) — on by default (`HALO_GEMMA4_KERNELS=1`) | 6L `T=16,384` bin: **`1.936×`** (`gc=False`, `−1,016 ms/30L bin`, **`−18.39 GiB` VRAM**); **`1.882×`** (`gc=True`, `−1,257 ms/30L bin`, `−3.80 GiB` VRAM) |
| 2 | **Trainer Approved Sensitive Kernels (`T4 v2 + T5c`)**: L2-resident single-pass online-softmax + hardware `exp2`-tanh `head_logprobs`; unmasked `BLOCK_H=256` `moe_permute` | `839ee669`, `58516770` | Approved sensitive (`halo/kernels/head_logprobs.py`, `halo/kernels/moe_permute.py`) — on by default | `T4 v2`: **`1.24×` score / `1.14×` fb** (`−12.4 ms/bin`, **`−2.52 GiB` VRAM**); `T5c`: **`1.32×`** (`−4.3 ms/bin`, bit-exact) |
| 3 | **D8b**: Uncheckpointed packed bins (`HALO_UNCHECKPOINTED_BIN_TOKENS`) | On `gemma-skip-rows` (`30f91919`, `fe46a63c`) | Head trainer env var (off when unset; both sides inherit env) | Removes GC recompute on bins under the token threshold; stacks with **~20.9 GiB** VRAM freed by Layers 1+2 (`−0.7 to −1.5 s+` update) |
| 4 | **Rollout Server Start-Time Patch Bundle (`p-all8` + `--async-scheduling`)**: FA4 split-KV fix (`fa4`) + `p9lm_head` TMA + `p9v_tp_fused` (`vocab,vocab_tp`) + `p9g_hopper` (`gemm`) + SM90 CUDA C++ Sliding `D=256` + Global `D=512 K==V w_k`-absorb (`attn`) + packed single-AllReduce `p10m_hopper` MoE + 3-launch `p10d_hopper` MLP + `qkv_norm_rope_cache` (`layer`) | `c32a0e7f`, `e23dfb58`, `353a95d1` | Approved sensitive (`docker/vllm/start_patches/**`), loaded at server start on the stock `halo:vllm-0.32.0-1.3.0` image | Live 2× H200 TP=2 `server_ab.py` (34/34 gates PASS): **`1.378×`** @ `M=32` (`5,195.0` vs `3,769.7 tok/s`, peak `5,244.1`); **`1.348×–1.362×`** @ `M=64` (`7,559.4` async / `7,638.4` peak vs `5,609.1 tok/s`) |
| 5 | **D6 (`prefetch_depth: 2`)**: Two rounds overlapped on the rollout servers (`M≈64` steady state per TP=2 engine instead of `M≈32`) | Config `gemma4-26b-codeforces-short-pd2.yaml` (`max_steps: 8`, `--from-step 5`) | Config on both sides | Doubles effective rollout throughput when combined with Layer 4 (`7,559–7,638 tok/s` vs `M=32` stock `3,769.7 tok/s` = **`2.005×–2.026×`**) |

### 5.2 Step-Time Budget & Estimated End-to-End Speedup (8× H200: 4 Trainer + 2 × TP=2 Servers)

*Measured components come from judged D4 (Modal 3+3), live 2× H200 `server_ab.py`, and 1× H200 6L/kernel trainer benchmarks. Combined 8× H200 end-to-end step numbers below are projections until verified in a full 8× H200 run.*

| Configuration | Rollout Round (Est. / Measured Basis) | Trainer Update (Est. / Measured Basis) | Limiting Bottleneck | Est. Speedup vs Base Halo (`samples/s/GPU`) |
|---|---:|---:|---|---:|
| **Base Halo (`db5cca3`, per-row)** | `~25 s` (`M=32` stock `3,770 tok/s`) | `~63 s` (per-row) | Trainer update | **`1.00×`** (judged baseline) |
| **Entry (`D4`: Changes 1 + 2)** | `~25 s` (`M=32` stock) | `17–19 s` (6–8 packed bins + sync) | Generation round | **`2.507×`** (judged 3+3) |
| **+ `p-all8+async` + Trainer Stack (`M=32`, no `D6`)** | `~18.1 s` (`25 s / 1.378×`, live `5,195 tok/s`) | `~10.5–12.5 s` (`1.88–1.94×` 6L bin + `T4v2` + `T5c`) | Generation round (`~5–7 s` trainer slack) | **`~3.45×`** (estimated) |
| **+ `D6` (`prefetch_depth: 2`) + `D8b` + `p-all8+async` + Trainer Stack (`M=64` steady state)** | **`~12.5–13.5 s`** (`2.005×–2.026×` server tok/s vs `M=32` stock) | **`~10.5–12.5 s`** (`~20.9 GiB` VRAM headroom lets D8b run bins uncheckpointed) | **Balanced** (generation ≈ trainer) | **`~4.6×–5.0×`** (estimated) |

### 5.3 Exact Recipe & Reproducible Commands

#### A. Rollout Server Flags & Environment (`halo:vllm-0.32.0-1.3.0`)
Pass the start-time patch bundle on every vLLM TP=2 rollout server:
```bash
export HALO_START_PATCHES="fa4,vocab,vocab_tp,gemm,attn,layer"
# Note: halo_start_plugin.py automatically sets VLLM_DISABLE_COMPILE_CACHE=1 and prepends start_patches/ to PYTHONPATH.

vllm serve google/gemma-4-26B-A4B-it \
  --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 \
  --dtype auto --tensor-parallel-size 2 \
  --weight-transfer-config '{"backend":"nccl"}' \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
  --enable-prefix-caching --moe-backend triton \
  --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice --tool-call-parser gemma4 \
  --reasoning-parser gemma4 \
  --reasoning-parser-plugin /path/to/docker/vllm/start_patches/halo_start_plugin.py \
  --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja \
  --async-scheduling
```
- **First-start note:** `gemma4_decode_attn.py` compiles the SM90 CUDA C++ sliding kernel (`halo_gemma4_attn_v3b_ext`) once per container under `/tmp/halo_gemma4_attn_v3b_ext` (file-locked across TP ranks; ~65–70 s on cold `/tmp`, <0.1 s on subsequent server restarts in the same container). Set `HALO_ATTN_DISABLE_CUDA_EXT=1` to force the pure-Triton fallback if `nvcc` is unavailable.
- **Eligibility reminder:** Per `HANDOFF.md`, confirm whether symmetric patched servers on both base and head (or stock servers for the headline + patched servers reported alongside) matches the final submission ruling before running the scored 3+3.

#### B. Trainer Environment Variables (`halo:hopper-1.3.0`)
```bash
export HALO_PACKED_MICROBATCH_TOKENS=16384        # Change 1: Gemma 4 packed micro-batches (default off on base)
export HALO_GEMMA4_KERNELS=1                      # Layers 1+2: Hopper FA3, d=512 Triton, fused norms/RoPE/MLP (default 1 on head)
export HALO_UNCHECKPOINTED_BIN_TOKENS=16384       # D8b: skip GC on packed bins <= budget (tune down to 8192/12288 if peak VRAM tight)
```
- Because `6cf49a51 + 67dfcd80 + 58516770` cut `gc=False` 6L peak VRAM by `18.39 GiB` plus `2.52 GiB` in `head_logprobs`, `HALO_UNCHECKPOINTED_BIN_TOKENS` can be set significantly higher than before (`8192`–`16384` tokens per bin; verify peak VRAM on a 1-launch smoke before a 3+3).

#### C. One-Node 8× H200 Comparison via `modal_aa.py` (Full Stacked Recipe w/ `D6`)
From `h:\wccompnew\halo-skip` (at commit `353a95d1`+ on `gemma-skip-rows`):
```bash
# 1. Stock-server check (trainer Changes 1+2 + Trainer Wave-1/Wave-2 + T4v2 + T5c + D8b, M=32):
python scripts/benchmarks/async_rl/hf_jobs/modal_aa.py gemma-trainer-stack \
  --model gemma --one-node h200x8 --ranks 4 \
  --config gemma4-26b-codeforces-short.yaml \
  --order "base head head base" --from-step 3 \
  --head-diff \
  --env HALO_PACKED_MICROBATCH_TOKENS=16384 \
  --env HALO_UNCHECKPOINTED_BIN_TOKENS=12288

# 2. Full E2E stack (D6 prefetch_depth: 2 + p-all8 + --async-scheduling + Trainer stack + D8b, M=64 steady state):
#    Scored from step 5 (--from-step 5) on max_steps: 8 per R1's occupancy rules.
python scripts/benchmarks/async_rl/hf_jobs/modal_aa.py gemma-e2e-pd2-pall8 \
  --model gemma --one-node h200x8 --ranks 4 \
  --config gemma4-26b-codeforces-short-pd2.yaml \
  --order "base head head base" --from-step 5 --timeout 80m \
  --head-diff \
  --server-patches fa4,vocab,vocab_tp,gemm,attn,layer \
  --server-flags "--async-scheduling" \
  --env HALO_PACKED_MICROBATCH_TOKENS=16384 \
  --env HALO_UNCHECKPOINTED_BIN_TOKENS=12288
```
*(For HF Jobs instead of Modal, replace `modal_aa.py` with `launch_aa.py` and keep the same flags.)*

#### D. Standalone 2× H200 Server Gate & Throughput Verification (`server_ab.py`)
```bash
# M=32 (4 prompts x 8 gens) with full eager shadow gates + profile:
python scripts/benchmarks/async_rl/server_ab/launch.py wave3-m32 \
  --variants stock,p-all8+eager,p-all8,p-all8+async,stock \
  --rounds 3 --parity 4 --profile p-all8 --confirm-spend

# M=64 (8 prompts x 8 gens, D6 steady state) via server_ab.py directly:
python3 server_ab.py \
  --variants stock,p-all8+eager,p-all8,p-all8+async,stock \
  --rounds 2 --parity 4 --prompts 8 --generations 8 --profile p-all8
```

### 5.4 Commit Inventory (`gemma-skip-rows`)
1. `c32a0e7f` — Pass 5–8 H200 decode kernel champions (`p7m_hybrid`, `p7g_shape_opt2`, `p8d_bo64`, `p6v_maxgate_fast`)
2. `6cf49a51` — Trainer Wave-1 non-sensitive (`T1` FA3 sliding, `T2 v6` Triton `d=512`, `T3 v2` norm+RoPE, `T5a` sandwich norms)
3. `839ee669` — Trainer `T4 v1` (`head_logprobs`) + `T5c` (`moe_permute`)
4. `e23dfb58` — Decode `p-all5` (`1.151×` live 2× H200, 32/32 gates PASS)
5. `67dfcd80` — Trainer Wave-2 non-sensitive (`T6`: fused `Gemma4RMSNorm`, router `quad_prenorm`, MLP `GluCombine.gelu_tanh`; `1.936×` 6L `gc=False` / `1.882×` `gc=True`)
6. `58516770` — Trainer `T4 v2` (`head_logprobs`: single-pass online softmax + hardware `exp2` tanh; `1.24×` score / `1.14×` fb, −2.52 GiB VRAM)
7. `353a95d1` — Decode Wave-2/Wave-3 full `p-all8` bundle (`p10m_hopper`, `p10d_hopper`, `p9g_hopper`, `p9lm_head`, `p9v_tp_fused`, `qkv_norm_rope_cache`, `gemma4_decode_attn` v3 CUDA sliding + Global `K==V w_k`-absorb; `1.378×` @ `M=32`, `1.348×–1.362×` @ `M=64`, 34/34 gates PASS)
8. `d824d1a8` — `competition/HILLCLIMB_LOG.md` + widened `launch_aa.py` `--server-patches` allowlist

---

## 6. Open Leads & Tested Dead Ends (Next Wave)

Profile-grounded leads ranked by expected payoff on top of `353a95d1` (`M=32` `5,659 µs/step` / `5,195 tok/s`; `M=64` `7,559–7,638 tok/s`) and `67dfcd80` + `58516770` (trainer).

### 6.1 Rollout Server Leads (2× H200 TP=2)

| ID | Lead | Profile / Evidence Basis | Est. Gain | Notes / Risk |
|---|---|---|---|---|
| **D-L1** | **Pre-warm intermediate decode batch sizes (`M=34..56`) during `warmup()`** | Live `M=64` round 1 hit a `3.69 s` drain JIT stall (`6,287.5 tok/s`), while warm round 2 ran `7,638.4 tok/s` (`+21.5%`). | Eliminates 1st-round JIT tax on `M=64` / `D6` | Very low risk; call `_sliding_sc2p_dc2_kernel` and `p10m`/`p10d` for captured batch sizes at worker init. |
| **D-L2** | **TMA Gate/Up on `w13` + Late-PDL in `_p10m_down_tma_out3_contig`** | MoE is `59.4%` of `M=32` (`62.5 µs/L` gate/up still `cp.async`, `45.3 µs/L` down, `33.2 µs/L` `slot_sum` spinning on early PDL) and `49.1%` of `M=64`. | **−80 to −150 µs/step** (`+1.5–2.7%` decode) | 2D-view `TensorDescriptor` on `w13.view(E*2*N, K)` + moving `gdc_launch_dependents()` after the Down loop to eliminate `slot_sum` SM contention at `M=32`. |
| **D-L3** | **Native SM90 CUDA C++ Global `D=512 K==V w_k`-Absorb** | Triton `_wb_global_d512_keqv_kernel` sits at `49.6%` HBM @ `M=32` (`24.3 µs/L`) and `62.1%` @ `M=64` (`34.0 µs/L`), vs `79–84%` HBM (`93.2%` marginal) on our SM90 CUDA C++ `sliding_d256_bat2`. | **−40 to −90 µs/step** | Port `K==V` `w_k`-absorb (`rot=[0:64,256:320]`, `unrot=[64:256,320:512]`) to packed `uint4` zero-spill CUDA C++ + 1-launch zero-combine for `M >= 24`. |
| **D-L4** | **Overlap / Pipeline `router_gemm_topk` with `p10d_hopper` Dense MLP** | `_router_splitk_gemm` + `_router_reduce_topk` take `192 µs/step` (`M=32`) / `222 µs/step` (`M=64`), serialized between `p10d` and `p10m`. | **−60 to −120 µs/step** | `h_mlp` and `h_router` are independent outputs of `post_attn_quad_norm`; launch `router` + `p10m_align` first with PDL or on a side stream/event inside the CUDA graph while `p10d` runs. |
| **D-L5** | **Tuned Prefill MoE Tiles (`M = 96..2048`) & `M=64` All-Reduce Threshold** | In the live `M=64` profile, turn-2 prefill stock `fused_moe_kernel` (`435.5 µs × 300 = 130.6 ms`) is `5.87%` of GPU time, and packed MLP+MoE `twoshotAllreduce` (`10.46 µs`) doubles `o_proj` `oneshotAllreduce` (`5.43 µs`, `314 µs/step`). | **+2–4%** full rollout wall time @ `M=64` | Ship tuned `M=96..2048` tiles via `VLLM_TUNED_CONFIG_FOLDER` (or extend `p10m_hopper` to `M=128`); test FlashInfer oneshot vs twoshot threshold for `720 KB` packed buffer and fuse `o_proj` AR + `post_attn_quad_norm` if custom AR exposes a residual epilogue. |

### 6.2 Trainer & System-Level Leads (4 Trainer GPUs / 8× H200 Node)

| ID | Lead | Evidence Basis | Est. Gain | Notes / Risk |
|---|---|---|---|---|
| **T-L1** | **Wire `T2 v8` (`w_k`-Absorb Global `d=512` Trainer Attention)** | Prototype verified on H200 (`investigations/trainer-t2v8-wk-absorb/`): `14.9 fwd / 65.5 fb` vs `T2 v6` `15.8 / 74.5 ms` (`2.93×` over stock Halo). | **−9 to −11 ms/bin** + `−0.12 GiB` VRAM | 100% non-sensitive (`halo/models/attention/hopper_d512_attention.py`, `halo/models/families/gemma4.py`). Must use Gemma 4's exact NeoX proportional RoPE indices (`rot=[0:64, 256:320]`, `unrot=[64:256, 320:512]`) and fuse `k_raw → (K_rot, V)` so `k_raw` is normalized once. |
| **T-L2** | **`head_logprobs` Direct-to-`bf16` `dW` when `N <= 8192`** | H200 `bench_t4v3.py` diagnostic: `8192×4096` / `8192×8192` single `torch.mm(gl.t(), h_chunk, out=grad_weight[v0:v1])` dropped backward `64.43 → 61.65 ms` (`dh_rel=0.0`, `dw_rel=2.38e-4`). | **−2.8 ms/bin** + `−88 MiB` VRAM | Approved sensitive (`halo/kernels/head_logprobs.py`); skips `dw_tile.zero_()`, fp32 `addmm`, and `copy_` when `n_rows <= SEQ_TILE`. |
| **T-L3** | **FSDP Reshard/Sync + D8b Threshold Sweep Leveraging Freed VRAM** | `6cf49a51 + 67dfcd80 + 58516770` freed **`~20.9 GiB`** (`gc=False`) / **`~6.3 GiB`** (`gc=True`). | **−1 to −3 s** trainer update | Test `HALO_UNCHECKPOINTED_BIN_TOKENS` at `8192 / 12288 / 16384`, plus `fsdp_reshard_after_forward: false` and `fsdp_defer_grad_sync: true` (existing config flags). |
| **T-L4** | **Asymmetric GPU Split (`L2`: 2 Trainer GPUs + 3 × TP=2 Servers)** | At `4+4`, trainer (`~10.5–12.5 s`) is now slightly faster than `D6 + p-all8` generation (`~12.5–13.5 s`); a `2+6` split gives `1.5×` rollout capacity (`~9 s` rounds). | **Up to `1.2–1.3×`** on top of `4+4` if 2-GPU ZeRO-3 fits | Check memory fit (141 GiB/GPU w/ GC + freed VRAM) and verify `L2` split eligibility against `PLAN.md` rule 13 before scoring. |

### 6.3 Tested Dead Ends (Do Not Repeat)

- **FA4 SM90 explicit `num_splits > 1` on Sliding `D=256` (`M >= 30`):** hurts monotonically (`36.97 → 44.55..60.16 µs`) because `FA4_64x64` uses 160 KB SMEM (1 CTA/SM). `tile=(64,128)` OOMs SMEM (`296 KB > 232 KB`).
- **`p9lm_head` `PDL_LAST_TILE` / `PDL_OFF`:** loses `4.5–6.8 µs` across `M=1..64` in both eager and CUDA graphs vs `PDL_EARLY=True, PRE_GUMBEL=True`.
- **MoE Down `maxnreg=64` and LPT/reverse-LPT expert sorting:** `maxnreg=64` causes severe register spills on Down; expert sorting regresses live skewed routing by `+1.8–2.0 µs/L` vs compact natural order.
- **Trainer `MoEWeightedUnpermute` `BLOCK_H=256` / 2D atomic & MoE `fused_glu` `bm=64`:** all slower than Halo's stock `BLOCK_H=1024` (`21.4 ms` vs `27.8–31.5 ms`) and `BLOCK_M=1024` (`12.1 ms` vs `16.6 ms`).
- **`tanh.approx.f32` in trainer `head_logprobs`:** yields `lp_max = 2.3e-4` (too loose for GRPO IS ratios); keep hardware `exp2`-based `_tanh_exp2_f32` (`lp_max = 2.86e-6`).
- **Rounding `Gemma4Router.proj` logits to `bf16` in decode:** vLLM's `Gemma4Router.proj` is `GateLinear(..., out_dtype=torch.float32)`; bf16 rounding flips rank-8/9 experts on ~8% of batches (`max_rel_l2 = 0.14`). Keep fp32 logits.

---

## 7. Wave-4 Speedup & Codebase Slimming (`5ce30fc2`..`b3814fc7`, Live 2× H200 Verified)

Wave-4 simultaneously pushed decode & trainer throughput past Wave-3 while cutting **88.9%** of the total repository diff vs `db5cca3` and **57.4%** of `docker/vllm/start_patches/*.py` LOC.

### 7.1 Codebase Slimming & Modularity Table (`795c23e6` → `b3814fc7`)

| Scope | Wave-3 Baseline (`795c23e6`) | Wave-4 (`b3814fc7`) | Delta |
|---|---:|---:|---:|
| **Total repo diff vs `db5cca3`** | `340 files, +156,878 / -121` | **`120 files, +17,475 / -124`** | **−139,403 (−88.9%)** |
| `competition/artifacts/` (archived on HF `@21ae5de8`) | `34 files, 47,164` | `0 files, 0` | −47,164 (−100%) |
| `scripts/benchmarks/async_rl/kernels/candidates/` (archived on HF `@21ae5de8`) | `172 files, 83,265` | `0 files, 0` | −83,265 (−100%) |
| Obsolete pass 1–4 swarm scripts (`calibrate_h100`, `local_round`, `launch_round`, docs) | `5 files, 2,209` | `0 files, 0` | −2,209 (−100%) |
| **`docker/vllm/start_patches/*.py` total** | `30 files, 11,746` | **`21 files, 5,003`** | **−6,743 (−57.4%)** |
| ├─ Shared `_common.py` + vocab/gemm/router (`5ce30fc2`, 10 superseded files deleted) | `19 files, 6,121` | `10 files, 1,578` | −4,543 (−74.2%) |
| ├─ MoE/MLP/layer fusion (`aab4075a`) | `6 files, 3,054` | `6 files, 1,960` | −1,094 (−35.8%) |
| └─ Attention/QKV/LM-head (`b3814fc7`) | `5 files, 2,571` | `5 files, 1,465` | −1,106 (−43.0%) |
| `halo/` owned 6 trainer files (`b7b17395`) | `6 files, 4,577` | `6 files, 4,570` | −7 (added T-L1, fused router, T4 v3, `_MultiLinear`) |
| `server_ab` payload (`launch.py --dry-run`) | `164,344 bytes` | **`87,868 bytes`** | **−46.5%** |

### 7.2 Trainer Wave-4 (`b7b17395`, Real 1× H200 Independent Verification)

Wired T-L1 exact `w_k`-absorb Global `d=512` (`rot=[0:64]∪[256:320]`, 5-accumulator `dKV`, fused `D+perm` preprocess), register-only zero-atomic `Gemma4TextRouter`, `_MultiLinear` in-place `addmm` `dx` for QKV/GateUp, T4 v3 direct-to-`bf16` `dW` when `N <= 8192`, and T5c L2 eviction hints (`evict_last`/`evict_first`).
- **Tests & Conventions:** `test_sdpa_flex_sliding.py`, `test_moe_permute.py`, `test_head_logprob_tiles.py`, `test_gemma4_kernels.py`, `test_import_layering.py` (all `halo/`), `test_mutable_module_state_names.py`, `test_class_forwards_through_helper.py`, `ruff check/format`, `scripts.docs.check_links` — **100% PASS**.
- **6L Gemma 4 26B-A4B FP32 Oracle Parity (`T=2048` packed, `gc=False` & `gc=True`):**
  - FP32 `6.934843` | Stock BF16 `6.935008` (`|diff|=1.65e-4`)
  - **Wave-4 (`gc=False` & `gc=True`):** `loss=6.935000` (`|diff vs fp32|=1.57e-4`, `min_cos=0.994574`, `med_cos=0.997008`, `worst_err_ratio=1.03×`; `vs stock BF16: |diff|=7.63e-6, min_cos=0.999415, med_cos=0.999770`; `layer5=('_PackedCausalMask', 512, 128, True)`).
- **Real Halo `EPGemma4MoELayer` (`grouped_mm=True`) 6L `T=16,384` Speed & VRAM:**
  - **`gc=False`:** `363.77 ms` (`92.01 GiB`) → **`150.36 ms`** (`72.86 GiB`) = **`2.419×`** (`−1,067.1 ms/30L`, **`−19.15 GiB` VRAM**).
  - **`gc=True`:** `466.33 ms` (`67.75 GiB`) → **`210.91 ms`** (`63.61 GiB`) = **`2.211×`** (`−1,277.1 ms/30L`, **`−4.14 GiB` VRAM**).
- **Components:** T-L1 Global `d=512` `14.02 ms/L` (`1.21–1.25×` over Wave-2 `T2 v6`); fused zero-atomic router `0.362 → 0.107 ms/L` (`3.38×`); T4 v3 (`N=8192, V=262k, sc=30.0`): `score 25.56 → 21.87 ms` (`1.17×`), `fb 105.49 → 86.70 ms` (`1.22×`, `−18.79 ms/bin`, `−2.42 GiB`, `lp_max=2.86e-6, dw_rel=1.62e-4`); T5c `GatherPermute`: `17.93 → 13.20 ms` (**`1.36×`**, bit-exact `0.0e+00`).

### 7.3 Live 2× H200 TP=2 Decode Server Wave-4 (`5ce30fc2` + `aab4075a` + `b3814fc7`)

Combined multi-stream CUDA-graph `p10d || (router + p10m)` overlap, unified 3-CTA/SM `p10m_down_tma_kl_t1` (`M=1..128`), `M=1..128` init pre-warmup, TP=2 `MNNVL_ONE_SHOT_THRESHOLD = 2 MiB` (eliminating decode `twoshotAllreduce` at `M=64`), H200 prefill MoE configs (`M>128`), native SM90 CUDA Global `D=512 K==V w_k`-absorb (`0` spills), and unified native SM90 CUDA Sliding `D=256` across all `M=1..64` (deleting all Triton attention kernels).
- **Live 2× H200 TP=2 `M=32` (`4×8`, `server-ab/p-all8-wave4/server_ab_wave4_m32.log`, 21/21 gates PASS, `failed: []`):**
  - `stock` (6 bookends): **`3,696.5 tok/s`** (`[3683.4, 3664.7, 3695.3, 3699.9, 3715.2, 3720.3]`)
  - **`p-all8`**: **`5,204.2 tok/s`** (**`1.4079×`** over stock, peak **`5,263.2 tok/s`**, `[5094.0, 5255.5, 5263.2]`; +4.26 pp over Wave-3 `1.3653×`)
  - **`p-all8+async`**: **`5,201.7 tok/s`** (**`1.4072×`** over stock, `[5227.5, 5146.5, 5231.1]`; +2.91 pp over Wave-3 `1.3781×`)
  - Profile (`357` steps): **`busy_us = 5,481.2 us/step`** (**−177.8 us/step** vs Wave-3 `5,659.0 us/step`), `kernel_us/busy_us = 1.280×` multi-stream overlap, `_p10m_slot_sum 33.2 → 6.75 us/L`, `global_d512_wb_keqv 23.47 us/L`.
- **Live 2× H200 TP=2 `M=64` (`8×8`, `server-ab/p-all8-wave4/server_ab_wave4_m64.log`, 34/34 eager+CG gates PASS, `failed: []`):**
  - `stock` (4 bookends): **`5,553.2 tok/s`** (`[5521.6, 5475.7, 5631.3, 5584.4]`)
  - **`p-all8`**: **`7,582.4 tok/s`** (**`1.3654×`**, `[7562.9, 7601.9]` — **zero round-1 drain JIT hitch**, +619.5 tok/s / +12.40 pp vs Wave-3 `[6287.5, 7638.4]` mean `6,962.9`)
  - **`p-all8+async`**: **`7,661.1 tok/s`** (**`1.3796×`** over `M=64` stock, peak **`7,677.3 tok/s`**, `[7645.0, 7677.3]`; +101.7 tok/s / +3.19 pp over Wave-3 `7,559.4`; **`2.073×`** over `M=32` stock!)
  - Full `M=1..64` eager shadows (0 bad): `vocab_tp` 0 diffs (`5.95e-7`), `gemm` 0 bad, `attn` 9,802 checks 0 bad (`1.46e-2`, `g_keqv=100%`), `layer` 19,002 checks 0 bad (`4.42e-3`).
  - Profile: `oneshotAllreduceFusionKernel` served all 61× decode ARs (`6.28 us` vs Wave-3 `10.46 us` twoshot), prefill `fused_moe_kernel 435.5 → 394.0 us` (−9.5%), `kernel_us/busy_us = 1.181×` overlap.

### 7.4 Wave-4 Commits & HF Uploads (`42dotzip/halo-async-rl-artifacts`, private)
- Commits on `gemma-wave4-slim` (unpushed): `5ce30fc2` (code-slimmer), `aab4075a` (decode-moe-fusion), `b7b17395` (trainer-rocket), `b3814fc7` (decode-attn-cuda).
- HF uploads: `archive/competition-artifacts/` & `archive/kernels-candidates-795c23e6/` (`@21ae5de8`), `wave4-verify/code-slimmer/` (`@d588766e`), `wave4-verify/decode-moe-fusion/` (`@9465f818`), `wave4-verify/trainer-rocket/` (`@c64f936d`), `wave4-verify/decode-attn-cuda/` (`@7b92dee4`), `server-ab/p-all8-wave4/server_ab_wave4_m64.log` (`@98a55b2e`), `server-ab/p-all8-wave4/server_ab_wave4_m32.log` (`@111b0d0c`).

---

## 8. Wave-5 Breakthroughs — SM90a WGMMA Trainer, TMA Prefill MoE, 24-Warp Sliding & −90.0% Total Diff (`0bcbd64f`..`3a937868`)

Wave-5 pushed live 2× H200 decode past **`1.458×` (`5,465.1 tok/s`, peak `5,511.2`) @ `M=32`** and **`1.389×` (`7,786.8 tok/s`, peak `7,820.8`) @ `M=64`**, pushed real Halo 6L trainer to **`2.565×` (`gc=False`) / `2.391×` (`gc=True`)**, cut `docker/vllm/start_patches/*.py` by **`−63.6%`** (`11,746 → 4,281` lines), and cut total repo diff vs `db5cca3` by **`−90.0%`** (`+156,878 → +15,694`, with **`0` upstream `db5cca3` files deleted**).

### 8.1 Cumulative Codebase Slimming (`795c23e6` → `3a937868`)

| Scope | Wave-3 (`795c23e6`) | Wave-4 (`b3814fc7`) | **Wave-5 (`3a937868`)** | Cumulative Delta |
|---|---:|---:|---:|---:|
| **Total repo diff vs `db5cca3`** | `340 files, +156,878` | `120 files, +17,475` | **`115 files, +15,694 / -124`** | **−141,184 (−90.0%)** (`0` upstream dels) |
| **`docker/vllm/start_patches/*.py`** | `30 files, 11,746` | `21 files, 5,003` | **`21 files, 4,281`** | **−7,465 (−63.6%)** |
| ├─ Shared `_common` + vocab/gemm/router | `19 files, 6,121` | `10 files, 1,578` | **`10 files, 1,250`** | −4,871 (−79.6%) |
| ├─ MoE/MLP/layer fusion | `6 files, 3,054` | `6 files, 1,960` | **`6 files, 1,461`** | −1,593 (−52.2%) |
| └─ Attention/QKV/LM-head | `5 files, 2,571` | `5 files, 1,465` | **`5 files, 1,570`** | −1,001 (−38.9%) |
| `halo/` owned 6 trainer files | `6 files, 4,577` | `6 files, 4,570` | **`6 files, 4,000`** | **−577 (−12.6% total / −17.4% added)** |
| `server_ab` payload (`launch.py --dry-run`) | `164,344 B` | `87,868 B` | **`83,776 B`** | **−49.0%** |

### 8.2 Trainer Wave-5 (`53ab63b5`, Real 1× H200 Independent Verification)

Replaced all 3 spilling Triton `d=512` kernels with native SM90a 2-WG WGMMA CUDA kernels (`0` spills, zero Triton imports, zero-copy unpermuted `dO` load), added 1-launch `w=1` token-major fused QKV Norm+RoPE (sliding & global `k_eq_v`), zero-barrier `w=1` Router Top-K, `T4 v4` split-recompute `head_logprobs` (`−2.54 GiB`), and cut `−570` LOC across the 6 `halo/` files.
- **Tests & Conventions:** All 4 repo suites (`test_sdpa_flex_sliding`, `test_moe_permute`, `test_head_logprob_tiles`, `test_gemma4_kernels`), `test_import_layering` (0 `halo/` fails), `test_env_var_catalogue` (0 `halo/` fails), `test_mutable_module_state_names`, `test_class_forwards_through_helper`, `ruff check/format` — **100% PASS**.
- **6L Gemma 4 26B-A4B FP32 Oracle Parity (`gc=False` & `gc=True`):** `loss=6.935011` (`vs_stock |diff|=3.81e-6, min_cos=0.999409, med_cos=0.999768`; `med_cos vs fp32 = 0.996977 > stock 0.996961`).
- **Real Halo `EPGemma4MoELayer` (`grouped_mm=True`) 6L `T=16,384` Speed & VRAM:**
  - **`gc=False`:** `362.05 ms` (`92.01 GiB`) → **`141.15 ms`** (`72.86 GiB`) = **`2.565×`** (`−1,104.5 ms/30L`, **`−19.14 GiB` VRAM**).
  - **`gc=True`:** `468.27 ms` (`67.75 GiB`) → **`195.89 ms`** (`63.74 GiB`) = **`2.391×`** (`−1,361.9 ms/30L`, **`−4.01 GiB` VRAM**).
- **Components:** Global `d=512` SM90a WGMMA + fused QKV: **`8.128 ms/L`** (`40.64 ms/5L`, **`1.66×`** vs Wave-4 `13.48 ms`); `T4 v4`: `fb 94.36 → 83.81 ms`, `−2.54 GiB` VRAM (`lp_max=2.86e-6, dw_rel=1.62e-4`); `T5c`: `1.35×` bit-exact.

### 8.3 Live 2× H200 TP=2 Decode Server Wave-5 (`0bcbd64f` + `92cf3ca2` + `3a937868`)

Combined SM90 24-warp (`80 regs, 0 spills`) `sliding_d256_bat2` (`84.2%` HBM3e), vectorized `float2`/`LDS.64`/SFU `global_d512_wb_keqv`, Hopper SM90 TMA+WGMMA fused prefill MoE (`M >= 128`, 14/14 wins up to `1.707×`), `p10d_side` stream-flip overlap (`router+p10m` on `main_s` with unbroken 8-kernel Hopper PDL chain, `p10d` `OVERLAP_CONFIG` on `side_s`), and `5-CTA/SM BO=64` decode Down.
- **Live 2× H200 TP=2 `M=32` (`4×8`, `server-ab/p-all8-wave5/server_ab_wave5_m32.log`, 21/21 gates PASS, `failed: []`):**
  - `stock` (6 bookends): **`3,747.9 tok/s`** (`[3737.6, 3711.9, 3769.8, 3759.0, 3757.5, 3751.7]`)
  - **`p-all8`**: **`5,465.1 tok/s`** (**`1.4582×`** over stock, peak **`5,511.2 tok/s`**, `[5416.2, 5467.8, 5511.2]` — **+260.9 tok/s / +5.03 pp over Wave-4**, **+9.29 pp over Wave-3**, **+34.3 pp over D15**!)
  - **`p-all8+async`**: **`5,442.3 tok/s`** (**`1.4521×`** over stock, `[5451.3, 5410.3, 5465.2]`)
  - Profile (`366` steps): **`busy_us = 5,397.5 us/step`** (`window = 5,484.0 us/step`, `busy_share = 98.42%`, **`overlap = 1.380×`** — `751.6 ms` overlapped!).
- **Live 2× H200 TP=2 `M=64` (`8×8`, `server-ab/p-all8-wave5/server_ab_wave5_m64.log`, 34/34 eager+CG gates PASS, `failed: []`):**
  - `stock` (4 bookends): **`5,604.4 tok/s`** (`[5628.7, 5578.5, 5573.6, 5636.8]`)
  - **`p-all8`**: **`7,786.8 tok/s`** (**`1.3894×`** over stock, `[7802.2, 7771.3]` — **+204.4 tok/s / +2.40 pp over Wave-4**, **+823.9 tok/s / +14.80 pp over Wave-3**!)
  - **`p-all8+async`**: **`7,781.5 tok/s`** (**`1.3885×`**, peak **`7,820.8 tok/s`**, `[7742.2, 7820.8]` — **`2.076×`** over `M=32` stock!)
  - Profile (`244` decode steps + 4 prefill chunks): `busy_share = 98.68%`, `overlap = 1.274×`, `sliding_d256_bat2 67.51 → 63.60 us/L`, `global_d512_wb_keqv 35.66 → 32.99 us/L`, `_p10m_slot_sum 6.80 → 5.27 us/L`, `0` stock `fused_moe_kernel` calls.

### 8.4 Wave-5 Commits & HF Uploads (`42dotzip/halo-async-rl-artifacts`, private)
- Commits on `gemma-wave4-slim` (unpushed): `eddf585b` (Wave-4 docs), `0bcbd64f` (code-slimmer + true Stock-vs-Head 8× H200 `--head-server-patches` harness), `53ab63b5` (trainer-rocket Wave-5), `92cf3ca2` (decode-attn-cuda Wave-5), `3a937868` (decode-moe-fusion Wave-5).
- HF uploads: `wave5-verify/code-slimmer/` (`@726748ec`), `wave5-verify/trainer-rocket/` (`@23f09e63`), `wave5-verify/decode-attn-cuda/` (`@9e71c4c9`), `wave5-verify/decode-moe-fusion/` (`@bdb4fe85`), `server-ab/p-all8-wave5/server_ab_wave5_m64.log` (`@2d9256b5`), `server-ab/p-all8-wave5/server_ab_wave5_m32.log` (`@b9dd07e1`).

---

## 9. Wave-6 Moonshots — 1-Launch SM90a TMA+WGMMA `lm_head`, 3-WG WGMMA Trainer & Live 2× H200 `M=64` Record (`7c1e6f90`..`1656c12a`)

Wave-6 pushed live 2× H200 `M=64` decode to a new record **`7,911.1 tok/s` (`1.4101×`, peak `7,925.1 tok/s`, +124.3 tok/s / +2.07 pp over Wave-5)** with **34/34 gates PASS**, pushed real Halo 6L trainer (`T=16,384`) to **`2.630×` (`gc=False`, `138.39 ms`, `SelfCUDA=134.23 ms`)**, and diagnosed a critical live-overlap insight at `M=32` (`p-all8+async 5,444.5 tok/s / 1.4571×`, `p-all8 5,361.4 tok/s / 1.4349×`) guiding Wave-7.

### 9.1 Trainer Wave-6 (`a22e9939`, Real 1× H200 Independent Verification)

Upgraded `hopper_d512_attention.py` to 3-WG warp-specialized SM90a TMA+WGMMA `fwd` (`2.020 → 1.623 ms`) + 3-WG balanced `bwd_dkv` (`2.615 ms`) + **Zero-Sync GPU LPT (`26.4 us`, bit-exact)** eliminating mid-fwd/bwd `cudaStreamSynchronize` stalls; added CUDA `build_inv_map` (`145.8 → 20.0 us`, **7.29×**) + L2-column-tiled `weighted_unpermute_bwd` (`511.6 → 427.6 us`, **1.20×**) in `moe_permute.py`; raised `_TRITON_BWD_DIRECT_SEQ` to `16384` in `head_logprobs.py` (`T4 v5`); and aligned `_PF_BWD_CTAS=264` (`2×132` SMs) in `gemma4_norms.py`.
- **Tests & Conventions:** All 4 repo suites (`test_moe_permute` 14/14, `test_sdpa_flex_sliding` 23/23, `test_head_logprob_tiles` 6/6, `test_gemma4_kernels` 9/9), CPU convention suites (`0` `halo/` failures), `ruff check/format`, `check_links`, `0` `db5cca3` deletions — **100% PASS**.
- **Parity (`T=2048` 6L + FP64):** `d512` 16/16 FP64 cases (`o<=1.82e-3, dq/dk/dv<=2.79e-3`), `moe_permute` bit-exact `build_inv_map` + `unperm_bwd` `<1e-4`, `T4 v5` 5/5 (`lp<=3.81e-6, dw<=2.71e-4`), 6L Gemma 4 (`gc=False` & `gc=True`): `out_vs_fp32 w6=1.75e-2 < stock 1.80e-2`, `min_cos vs_fp32=0.999126 > stock 0.998987`, `min_cos vs_stock=0.999103`.
- **Real Halo `EPGemma4MoELayer` (`grouped_mm=True`) 6L `T=16,384` Speed & VRAM:**
  - **`gc=False`:** `364.03 ms` (`50.57 GiB`) → **`138.39 ms`** (`31.42 GiB`, `SelfCUDA=134.23 ms`) = **`2.630×`** (`−1,128.2 ms/30L`, **`−19.14 GiB` VRAM**).
  - **`gc=True`:** `464.34 ms` (`26.31 GiB`) → **`196.76 ms`** (`22.30 GiB`, `SelfCUDA=182.16 ms`) = **`2.360×`** (`−1,337.9 ms/30L`, **`−4.01 GiB` VRAM**).
- **Components:** Global `d=512` **`6.637 ms/L`** (`33.19 ms/5L`, down from `8.13 ms` Wave-5); `T4 v5` `N=8192`: `score 25.02 → 22.02 ms`, `fb 108.20 → 80.03 ms` (`−2.54 GiB`); `N=16384`: `score 53.89 → 46.50 ms`, `fb 189.67 → 163.69 ms` (`−2.46 GiB`).

### 9.2 Live 2× H200 TP=2 Decode Server Wave-6 (`7c1e6f90` + `bbe5d5a0` + `1656c12a`)

Landed 1-launch 5-WG SM90a TMA+WGMMA fused `lm_head` + softcap + online-LSE + Gumbel-max epilogue (`halo_p9lm_v6c_ext`, multi-dtype `int32/int64` `idx_mapping/pos/seed/forced`, 12/12 instantiations `0` spills), `p9g_hopper` `M=33..64` `_plan` fix, native SM90a CUDA Dual-TMA+WGMMA `m3_gate_up_pdl_kernel` (`halo_p10m_v6_ext`), 2-launch `p10d_hopper` overlap (`_p10d_fused_gate_up_act_tma_kernel`), and `M=65..127` prefill TMA extension.
- **Live 2× H200 TP=2 `M=64` (`8×8`, `server-ab/p-all8-wave6/server_ab_wave6_m64.log`, 34/34 eager+CG gates PASS, `failed: []`):**
  - `stock` (4 bookends): **`5,610.2 tok/s`** (`[5593.0, 5611.3, 5629.8, 5606.7]`)
  - **`p-all8`**: **`7,911.1 tok/s`** (**`1.4101×`** over stock, peak **`7,925.1 tok/s`**, `[7925.1, 7897.0]` — **+124.3 tok/s / +2.07 pp over Wave-5**, **+328.7 tok/s / +4.47 pp over Wave-4**, **+948.2 tok/s / +16.87 pp over Wave-3**!)
  - **`p-all8+async`**: **`7,882.5 tok/s`** (**`1.4050×`**, `[7872.7, 7892.3]` — **`2.117×`** over `M=32` stock!)
  - Full `M=1..64` eager+CG shadows (`0` bad across all gates): `vocab_tp` (`p9lm_ws=True`, `halo_p9lm_v6c_ext`) 1,002+1,224+1,218 checks (`0` id/rank diffs, `max_lp_gap=9.54e-7`); `gemm` 19,002/0 bad (`8.40e-4`); `attn` 9,802/0 bad (`1.28e-2`, `g_keqv=100%`); `layer` (`m3_cuda=True`, `overlap=True`) 19,002/0 bad (`4.68e-3`).
  - Profile (`256` steps, `busy_share=98.67%`, `overlap=1.284×`): `_p9lm_ws_fused_tma_kernel` **`209.62 us/call`** (`2.14%`, 1 launch replacing 3 launches `~467 us` in Wave-5!), `m3_gate_up_pdl_kernel<3>` `82.23 us` (`24.89%`), `sliding_d256_bat2` `64.09 us` (`16.16%`), `_p10m_down_tma_kl_t1` `50.54 us` (`15.30%`), `_p10d_fused_gate_up_act` `18.51 us` + `_p10d_down` `12.09 us`, `oneshotAllreduce` `7.67 us` (`4.72%`), `_p9g_hopper_tma` `7.39 us` (`4.47%`).
- **Live 2× H200 TP=2 `M=32` (`4×8`, `server-ab/p-all8-wave6/server_ab_wave6_m32.log`, 21/21 gates PASS, `failed: []`):**
  - `stock` (6 bookends): **`3,736.4 tok/s`** (`[3720.7, 3763.1, 3766.8, 3722.3, 3724.2, 3721.2]`)
  - **`p-all8+async`**: **`5,444.5 tok/s`** (**`1.4571×`** over stock, peak **`5,473.4 tok/s`**, `[5425.7, 5473.4, 5434.3]` — **+0.50 pp over Wave-5 `p-all8+async` `1.4521×`**)
  - **`p-all8`**: **`5,361.4 tok/s`** (**`1.4349×`**, `[5369.6, 5331.8, 5382.9]`, `busy_us/step = 5,371.4 us`, `busy_share = 98.79%`, `overlap = 1.373×`)
  - **Live Overlap Diagnosis (Wave-7 Goldmine):** `_p9lm_ws_fused_tma_kernel` (`186.30 us`, 1 launch vs Wave-5 `182.3 + 214.6 + 1.8 = 398.8 us`) + `mnnvl_lamport_all_gather` (`12.79 → 3.29 us`) delivered **~220–255 us/step** pure speedup at BOTH `M=32` and `M=64`, but under live concurrent `side_s` overlap, `m3_gate_up_pdl_kernel` (`82.23 us` @ `M=64` vs Wave-5 Triton `79.23 us`; `70.60 us` @ `M=32` vs Wave-5 `69.10 us`) + 2-launch `_p10d_fused_gate_up_act` (`18.51+12.09 = 30.60 us` vs Wave-5 3-launch `24.96 us` @ `M=64`; `14.98+11.24 = 26.22 us` vs `20.12 us` @ `M=32`) added SMEM/HBM contention (`65–86 KB` SMEM + early `pdl_launch()` + `max_blocks*11` dead-CTA spin), costing `~100–200 us/step` that Wave-7 can reclaim on top of `7,911 tok/s`!

### 9.3 Wave-6 Commits & HF Uploads (`42dotzip/halo-async-rl-artifacts`, private)
- Commits on `gemma-wave4-slim` (unpushed): `215afe90` (Wave-5 docs), `7c1e6f90` (decode-attn-cuda Wave-6 A1+A2), `bbe5d5a0` (decode-moe-fusion Wave-6 B1+B2), `a22e9939` (trainer-rocket Wave-6 T1–T4), `1656c12a` (decode-attn-cuda `p9lm_head` multi-dtype fix).
- Current repo diff vs `db5cca3` (`1656c12a`): `115 files, +17,338 / -137` (`0` upstream `db5cca3` deletions; `start_patches/*.py` 21 files, `5,360` lines).
- HF uploads: `wave6-verify/decode-attn-cuda/` (`@1e7d187c`), `wave6-verify/decode-moe-fusion/` (`@ae592427`), `wave6-verify/trainer-rocket/` (`@19cbff5a`), `server-ab/p-all8-wave6/server_ab_wave6_m64.log` (`@c314565f`), `server-ab/p-all8-wave6/server_ab_wave6_m32.log` (`@ef4c4361`).

---

## 10. Wave-7 Breakthroughs — SM90a Ping-Pong `T4 v6`, 2D-TMA Global `D=512`, `LATE_PDL` Down & Live-Profile Forensics (`3fbce21e`..`89ef71af`)

Wave-7 pushed trainer `head_logprobs` (`T4 v6`) to **`1.54×` score / `1.32×` fb** (`N=8192`) and **`1.51×` / `1.28×`** (`N=16384`), pushed real Halo 6L trainer `gc=False` to **`2.637×` (`138.42 ms`, `IDLE = 2.33 ms`, `98.3%` GPU util)**, cut live 2× H200 `M=64` GPU step time by **`−183.3 us/step` (`7,718.0 → 7,534.7 us/step`)** with a new `p-all8+async` record **`7,909.3 tok/s`**, and uncovered two exact live-vLLM findings driving Wave-8.

### 10.1 Trainer Wave-7 (`89ef71af`, Real 1× H200 Independent Verification)

Added **T4 v6 SM90a 3-WG Warp-Specialized Ping-Pong `m64n256k16` `STAGES=5`** (`halo_head_logprobs_hopper_v1`, `168` regs, `0` spills, zero `raw_buf`), unified **`halo_gemma4_norms_cuda_v1`** CUDA extension (IEEE-754 `0.00e+00` bit-exact `fused_rotary_emb`, `extract_cu`, `post_attn_bwd_2816`, `router_bwd_cuda`, `rmsnorm_bwd_2816`, `geglu_sep_u4`), TMA `box_rows=32` 2-WG 50/50 split `d512_keqv_bwd_dq_kernel` (`halo_hopper_d512_wgmma_v5`), and Pre-Layer-0 packed-mask + rotary fast paths in `gemma4.py`.
- **Tests & Conventions:** All 4 repo suites (`test_moe_permute` 14/14, `test_sdpa_flex_sliding` 23/23, `test_head_logprob_tiles` 6/6, `test_gemma4_kernels` 9/9) + 4-ext `HALO_GEMMA4_KERNELS=0 → 1` non-poisoning guard, CPU conventions (`0` `halo/` fails), `ruff check/format`, `check_links`, `0` `db5cca3` deletions — **100% PASS**.
- **Parity (`T=2048` 6L + FP64):** `T4 v6` 8/8 edge cases (`lp<=3.81e-6, ent<=2.86e-6, dh<=2.20e-4, dw<=2.70e-4`), `fused_rotary_emb` **`0.00e+00`**, 6L Gemma 4 (`gc=False` & `gc=True` + `position_ids=None`): **Wave-7 closer to FP32 than Stock BF16** (`out_vs_fp32 w7=1.77e-2 < stock 1.81e-2`, `min_cos vs_fp32=0.999139 > stock 0.999060`, `min_cos vs_stock=0.999298`).
- **Components (`T=16,384`, independent 1× H200):**
  - **`head_logprobs` T4 v6 (`V=262,144, H=2816, sc=30.0`):**
    - `N=8,192`: Stock `29.98 / 101.91 ms` (`7.43 GiB`) | W6 `T4 v5` `22.42 / 81.31 ms` → **W7 `T4 v6` `19.50 / 76.96 ms` (`4.89 GiB`, `1.537×` score / `1.324×` fb vs Stock, `−4.35 ms` fb vs W6)**.
    - `N=16,384`: Stock `61.72 / 202.25 ms` (`7.65 GiB`) | W6 `T4 v5` `46.69 / 165.96 ms` → **W7 `T4 v6` `40.75 / 158.22 ms` (`5.31 GiB`, `1.515×` score / `1.278×` fb vs Stock, `−7.74 ms` fb vs W6)**.
  - Global `d=512`: `6.547 ms/L` (`dq=2.065 ms`); `post_attn_bwd` `342.4 → 268.4 us` (`1.28×`); `router_bwd_cuda` `101.8 → 51.3 us` (`1.99×`); `extract_cu` `46.1 us`; `rotary_emb(sl+gl)` `30.5 us`.
- **Real Halo `EPGemma4MoELayer` (`grouped_mm=True`) 6L `T=16,384`:**
  - **`gc=False`:** Stock `365.04 ms` (`50.58 GiB`) | W6 same-GPU `146.45 ms` → **W7 `138.42 ms`** (`31.44 GiB`, `Active=134.29 ms`, `IDLE=2.33 ms`) = **`2.637×` vs Stock (`−19.14 GiB`, `−8.02 ms / 1.058×` vs W6)**.
  - **`gc=True`:** Stock `465.91 ms` (`26.32 GiB`) → **W7 `197.61 ms`** (`22.31 GiB`, `GPU_span=187.11 ms`, `Active=184.73 ms`, `IDLE=2.38 ms`) = **`2.358×` vs Stock (`−4.01 GiB`)**.

### 10.2 Live 2× H200 TP=2 Decode Server Wave-7 (`3fbce21e` + `c23931c2`)

Landed 2D-TMA warp-specialized Global `D=512 K==V` (`global_d512_tma2d_ws_keqv_kernel`) + adaptive PDL combine (`halo_gemma4_attn_v7_ext`), `p9g_hopper` `33<=M<=56` fix, decoupled `m3_w4x2_ep_kernel` (`halo_p10m_v7_ext`), `BO=128 LATE_PDL` MoE Down, and `p10d` `OVERLAP_CONFIG["pdl"]=True`.
- **Live 2× H200 TP=2 `M=64` (`8×8`, `server-ab/p-all8-wave7/server_ab_wave7_m64.log`, 34/34 eager+CG gates PASS, `failed: []`):**
  - `stock` (4 bookends): **`5,647.6 tok/s`** (`[5660.2, 5636.6, 5626.5, 5666.9]`)
  - **`p-all8+async`**: **`7,909.3 tok/s`** (**`1.4005×`**, `[7903.0, 7915.6]` — new `p-all8+async` record vs W6 `7,882.5`!)
  - **`p-all8`**: **`7,821.0 tok/s`** (`1.3848×`, `[7718.8, 7923.1]` — warm round 2 `7,923.1 tok/s`, `16.54 s` for `131,072` tokens)
  - Profile (`263` steps in 2s vs `256` in W6): **`busy_us/step = 7,534.7 us` (`−183.3 us/step` vs W6 `7,718.0 us`!)**, `busy_share = 98.71%`, `_p10m_slot_sum 5.94 → 2.17 us/L` (`−113.1 us/30L`), `global_d512_tma2d_ws_keqv 32.62 → 28.76 us/L` (`−19.3 us/5L`), `oneshotAllreduce 7.67 → 6.41 us` (`−77 us/step`), prefill MoE `539.9+378.8 → 411.1+289.0 us`.
- **Live 2× H200 TP=2 `M=32` (`4×8`, `server-ab/p-all8-wave7/server_ab_wave7_m32.log`, 21/21 gates PASS, `failed: []`):**
  - `stock` (6 bookends): **`3,719.0 tok/s`** (`[3721.2, 3706.6, 3687.4, 3738.1, 3702.4, 3758.5]`)
  - **`p-all8`**: **`5,359.1 tok/s`** (**`1.4410×`**, `[5388.8, 5335.0, 5353.4]`, `busy_us/step = 5,489.6 us`)
  - **`p-all8+async`**: **`5,336.6 tok/s`** (`1.4350×`, `[5310.1, 5297.2, 5402.6]`)
  - Profile (`362` steps): `_p10m_slot_sum 5.81 → 1.76 us/L` (`−121.5 us/30L`), `global_d512_tma2d_ws_keqv 23.31 → 20.97 us/L` (`−11.7 us/5L`), `oneshotAllreduce 6.32 → 5.14 us` (`−72 us/step`).
- **Two Actionable Live-Profile Findings for Wave-8 (`M=64 > 8,200+`, `M=32 > 5,700+`):**
  1. **Live vLLM `NHD` KV Layout Missed `sliding_d256_tma_ws_kernel`:** vLLM's sliding KV cache (`H_kv=4`) has `kv_cache.stride(2) == 2048` (`H_kv * 512`), failing `_can_use_sliding_tma` (`stride(2) == 512`), so 100% of live sliding layers fell back to the slimmed 16-warp `bat2` (`38.09 us` @ `M=32` vs W5 24-warp `36.29 us` = `+45 us/25L`; `63.25 us` @ `M=64`, leaving `−61 to −101 us/25L` on the table).
  2. **Live `side_s` Contention Under `p10d` `pdl=True` + `m3_w4x2` + `BO=128` Down:** At `M=32`, `_p10d_down_tma` inflated from `6.94 us` (W5 3-launch) → `11.24 us` (W6) → `18.06 us` (W7, `34.34 us` total vs W5 `20.12 us`), `m3_w4x2` ran `71.69 us` (vs W5 Triton `69.10 us`, `84.27` vs `79.23 us` @ `M=64`), and `BO=128` Down ran `46.30 us` (vs W6 `BO=64` `44.74 us`). Combining Wave-7's massive `LATE_PDL` `slot_sum` win (`1.76 / 2.17 us`) with Wave-6 `BO=64` Down, Wave-5 3-launch `p10d` (`pdl=False`), and live-beating `gate_up` + `NHD` 2D-TMA sliding directly unlocks `~5,180 us/step` @ `M=32` and `~7,300 us/step` @ `M=64`.

### 10.3 Wave-7 Commits & HF Uploads (`42dotzip/halo-async-rl-artifacts`, private)
- Commits on `gemma-wave4-slim` (unpushed): `e6a79b89` (Wave-6 docs), `3fbce21e` (decode-attn-cuda Wave-7), `c23931c2` (decode-moe-fusion Wave-7), `89ef71af` (trainer-rocket Wave-7).
- Current repo diff vs `db5cca3` (`89ef71af`): `115 files, +19,366 / -137` (`0` upstream `db5cca3` deletions; `start_patches/*.py` 21 files, `5,909` lines).
- HF uploads: `wave7-verify/decode-attn-cuda/smoke_decode_attn_w7.log` (`@6a125b05`), `wave7-verify/decode-moe-fusion/smoke_decode_moe_w7.log` (`@3bdcc793`), `wave7-verify/trainer-rocket/trainer_w7_verify.log` (`@3832ed84`), `server-ab/p-all8-wave7/server_ab_wave7_m64.log` (`@1f52a947`), `server-ab/p-all8-wave7/server_ab_wave7_m32.log` (`@453f1f15`).

---

## 11. Wave-8 Breakthroughs — 8,006 tok/s Live M=64, 2.490× `gc=True` Trainer, Unified NHD 2D-TMA Sliding & −1,084 Net LOC (`3c606dac`..`ea139389`)

Wave-8 simultaneously broke **`8,000 tok/s`** live on 2× H200 `M=64` (**`8,006.0 tok/s`, `1.4262×`, peak `8,022.9 tok/s`, `7,257.0 us/step`**, 34/34 gates PASS, zero Round-1 hitch), set a new all-time **`gc=True`** 6L Gemma 4 trainer record (**`2.490×`, `185.76 ms` / min `178.65 ms`, `−11.85 ms` vs Wave-7**), pushed `T4 v7` `head_logprobs` to **`1.667×` score / `1.347×` fb (`650 TFLOPS`)**, and **deleted `−1,084` net lines of code** across all 3 kernel authors (`3c606dac` `−372`, `5da36c7d` `−327`, `ea139389` `−385`).

### 11.1 Trainer Wave-8 (`ea139389`, −385 Net LOC, Real 1× H200 Independent Verification)

Upgraded `head_logprobs.py` to **T4 v7 `PP-256-ST5`** (`halo_head_logprobs_hopper_v2`, branchless exact `tanh` + `DIRECT_BF162`, `168` regs, `0` spills), upgraded `hopper_d512_attention.py` to **3-WG warp-specialized `BN=32 ST2` `d512 bwd_dq`** + **2-stream `dq || dkv`** (`halo_hopper_d512_wgmma_v6`), and pruned superseded Triton fallbacks (`gemma4_norms.py −169` LOC, `head_logprobs.py −244` LOC).
- **Tests & Conventions:** All repo suites (`test_moe_permute` 14/14, `test_sdpa_flex_sliding` 23/23, `pytest` 40/40) + 4-ext `HALO_GEMMA4_KERNELS=0 → 1` non-poisoning guard, `gemma4_norms` 15/15, `d512` 6/6 FP64, `T4 v7` 9/9 edge cases, `ruff`, `check_links`, `0` `db5cca3` deletions — **100% PASS**.
- **6L FP32 Oracle Parity (`T=2048`, pinned + `position_ids=None` + unpinned):** `W8_6L_FINAL_ALL_OK` — Wave-8 remains closer to FP32 than Stock BF16 (`out_vs_fp32 w8=1.77e-2 < stock 1.81e-2`, `min_cos vs_fp32=0.999139`).
- **T4 v7 `head_logprobs` (`V=262,144, H=2816, sc=30.0`, independent 1× H200):**
  - `N=8,192`: **`18.65 ms` (`648 TFLOPS`, `1.646×` score)** / **`18.60 ms` (`650 TFLOPS`, `1.667×` score)** / **`75.07 ms` (`1.347×` fb, `−0.38 GiB`)** (vs W7 `19.50 / 76.96 ms`).
  - `N=16,384`: **`37.60 ms` (`643 TFLOPS`, `1.624×` score)** / **`39.21 ms` (`1.603×`)** / **`154.08 ms` (`1.317×` fb, `−0.38 GiB`)** (vs W7 `40.75 / 158.22 ms`).
- **Real Halo `EPGemma4MoELayer` (`grouped_mm=True`) 6L `T=16,384` (independent 1× H200):**
  - **`gc=False`:** Stock `362.63 ms` → **W8 `139.02 ms`** (`min 133.22 ms`, **`2.608×`**, **`−19.14 GiB`**).
  - **`gc=True`:** Stock `462.51 ms` → **W8 `185.76 ms`** (`min 178.65 ms`, **`2.490×` ALL-TIME RECORD**, **`−4.01 GiB`**, **`−11.85 ms/6L` vs W7 `197.61 ms`!**).

### 11.2 Live 2× H200 TP=2 Decode Server Wave-8 (`3c606dac` + `5da36c7d`, −699 Net LOC)

Landed unified **`NHD` + `HND` 2D-TMA `UINT64` Sliding `D=256`** (`sliding_d256_tma_ws_kernel` firing 100% on live vLLM `NHD` `stride(2)==2048`; deleted `bat2` `−211` LOC), SM90a CUDA `qkv_norm_rope_cache` (0 Triton JIT), persistent `TPWorkspace.get_logits_buf` + cached `out_tmap` (`p9lm_head.py −313` LOC), pure Triton 32KB SMEM (6 CTA/SM) `_p10m_gate_up` (deleted `_M3_CUDA_SRC` `−365` LOC, `−46 s` boot), `BO=64 GRID_SWAP=True LATE_PDL=True` MoE Down, `p10d OVERLAP_CONFIG["pdl"]=False`, Hopper WGMMA TMA `_router_splitk_tma_kernel`, and unified `_route_decode M=1..64`.
- **Live 2× H200 TP=2 `M=64` (`8×8`, `server-ab/p-all8-wave8/server_ab_wave8_m64.log`, 34/34 eager+CG gates PASS, `failed: []`):**
  - `stock` (4 bookends): **`5,613.5 tok/s`** (`[5623.4, 5628.9, 5589.9, 5612.0]`)
  - **`p-all8`**: **`8,006.0 tok/s`** (**`1.4262×`**, rounds `[7989.2, 8022.9]`, **0 Round-1 hitch, peak `8,022.9 tok/s`, boot `130 s`!**)
  - **`p-all8+async`**: **`7,962.0 tok/s`** (`1.4184×`, rounds `[7997.1, 7926.9]`, boot `130 s`)
  - Shadow verification: `s_tma = 76,934/76,934` (`100%` eager) and `267/267` (`100%` CG), `g_keqv = 100%`, `bad = 0`, `max_rel_l2 = 0.0` (CG) / `0.0124` (eager).
  - Profile (`272` steps in 2s): **`busy_us/step = 7,257.0 us`** (`win/step = 7,371.8 us`, `busy_share = 98.44%`, **`−192.7 us/step` vs W7 `7,449.7 us`**, **`−671.9 us/step` vs W5 `7,928.9 us`**).
    - Top kernels: `_p10m_gate_up 81.90 us` (vs W7 `m3 84.27`), `sliding_d256_tma_ws<2,false,4> 61.87 us` (vs W7 `bat2 63.25`), `_p10m_down_tma_kl_t1 46.35 us` (vs W7 `51.39`, `−151 us/step`!), `_p10d_fused_gate_up_act 25.08 us`, `_p10d_down_tma 11.72 us` (vs W7 `13.09`), `_p9g 7.53 us`, `oneshotAllreduce 6.18 us` (vs W7 `6.41`), `_p9lm_ws_fused_tma 239.91 us`, `_router_splitk_tma 4.63 us` (vs W7 `5.28`), `global_d512_tma2d_ws_keqv<3,3> 29.21 us`, `qkv_norm_rope_cache_cuda 2.82/2.85 us`, `_p10m_slot_sum 2.14 us`.
- **Live 2× H200 TP=2 `M=32` (`4×8`, `server-ab/p-all8-wave8/server_ab_wave8_m32.log`, 21/21 gates PASS, `failed: []`):**
  - `stock` (6 bookends): **`3,697.7 tok/s`** (`[3712.3, 3658.7, 3727.8, 3699.1, 3695.7, 3692.8]`)
  - **`p-all8+async`**: **`5,375.5 tok/s`** (**`1.4537×`**, `[5335.1, 5405.9, 5385.6]` — beats W7 `p-all8+async 5,336.6 / 1.4350×` and `p-all8 5,359.1 / 1.4410×`)
  - **`p-all8`**: `5,176.6 tok/s` (`1.3999×`, `[5181.2, 5239.5, 5109.1]`) — traced to shared-host CPU scheduling jitter during sync profiling (`busy_share = 89.91%`, `idle = 615.4 us/step` vs `66.6 us/step` in W7, inflating peer-wait `oneshotAllreduce 5.14 → 7.60 us` and `mnnvl_lamport_all_gather 3.29 → 10.45 us`), which `p-all8+async` recovered by `+198.9 tok/s`.
  - **Every Wave-8 GPU kernel set a new all-time best at `M=32`:** `_p10m_gate_up 68.40 us` (W7 `71.69`, W5 `69.10`), `_p10m_down_tma_kl_t1 44.13 us` (W7 `46.30`, W6 `44.74`), `sliding_d256_tma_ws<4,false,3> 36.83 us` (W7 `bat2 38.09`), `_p10d_down_tma 11.34 us` (W7 `18.06`, `−202 us/step`!), `_router_splitk_tma 4.18 us` (W7 `5.19`), `global_d512_tma2d_ws_keqv<3,3> 20.81 us` (W7 `20.97`), `_p10m_slot_sum 1.75 us` (W7 `1.76`), `qkv_norm_rope_cache_cuda 2.47/2.44 us`.
- **Live 2× H200 Progression (Waves 5 → 8, per `_p9lm` step):**

| Wave | M=64 `p-all8` / `+async` | M=64 `busy_us/step` | M=32 `p-all8` / `+async` | `start_patches/*.py` LOC |
|---|---|---|---|---:|
| Wave-5 (`215afe90`) | `7,786.8 (1.3894×)` / `7,781.5 (1.3885×)` | `7,928.9 us` (`98.68%`) | `5,465.1 (1.4582×)` / `5,442.3 (1.4521×)` | `4,281` |
| Wave-6 (`1656c12a`) | `7,911.1 (1.4101×)` / `7,882.5 (1.4050×)` | `7,718.0 us` | `5,361.4 (1.4349×)` / `5,444.5 (1.4571×)` | `5,360` |
| Wave-7 (`c23931c2`) | `7,821.0 (1.3848×)` / `7,909.3 (1.4005×)` | `7,449.7 us` (`98.71%`) | `5,359.1 (1.4410×)` / `5,336.6 (1.4350×)` | `5,909` |
| **Wave-8 (`5da36c7d`)** | **`8,006.0 (1.4262×)`** / **`7,962.0 (1.4184×)`** | **`7,257.0 us` (`98.44%`)** | `5,176.6 (1.3999×)` / **`5,375.5 (1.4537×)`** | **`5,210`** |

- **Two Actionable Wave-9 Micro-Targets (revealed by both live profiles):**
  1. `_p10d_fused_gate_up_act_tma_kernel` inflated at both `M=64` (`19.96 → 25.08 us`) and `M=32` (`16.28 → 21.50 us`, total `p10d 32.84 us` vs Wave-5 3-launch `20.12 us`).
  2. `_p9lm_ws_fused_tma_kernel` crept up at both `M=64` (`210.20 → 239.91 us`, `+29.7 us/step`) and `M=32` (`186.30 [W6] → 218.58 us`, `+32.3 us/step`).

### 11.3 Wave-8 Commits, LOC Totals & HF Uploads (`42dotzip/halo-async-rl-artifacts`, private)
- Commits on `gemma-wave4-slim` (unpushed): `06682ee6` (Wave-7 docs), `3c606dac` (decode-attn-cuda Wave-8, `−372` LOC), `5da36c7d` (decode-moe-fusion Wave-8, `−327` LOC), `ea139389` (trainer-rocket Wave-8, `−385` LOC).
- Exact LOC totals at `ea139389` vs `db5cca3`:
  - Total repo diff: **`115 files changed, +18,324 / -137`** (**`−88.3%`** vs Wave-4 baseline `+156,878`, **`0` upstream `db5cca3` deletions**).
  - `docker/vllm/start_patches/*.py`: **`21 files, 5,210 lines`** (**`−6,536` LOC / `−55.6%`** vs Wave-4 baseline `11,746` lines; **`−699` LOC** vs Wave-7 `5,909` lines).
  - `halo/` diff vs `db5cca3`: **`24 files changed, +5,168 / -95`** (`−385` net LOC vs Wave-7).
- HF uploads: `wave8-verify/decode-attn-cuda/smoke_decode_attn_w8.log` (`@043688c4`), `wave8-verify/decode-moe-fusion/smoke_decode_moe_w8.log` (`@aad00d35`), `wave8-verify/trainer-rocket/{trainer_w8_suites_t4v7.log, trainer_w8_6l_oracle_ab.log}` (`@cf185c39`), `server-ab/p-all8-wave8/server_ab_wave8_m64.log` (`@5d3e33a6`), `server-ab/p-all8-wave8/server_ab_wave8_m32.log` (`@ca5858b8`).

---

## 12. Wave-9 Final Polish & Modularity — Record GPU Step Times (`7,172 us` @ M=64, `5,329 us` @ M=32), `1.4629×` M=32, `−1,000` More LOC (`b261ac76`..`ab1254dc`)

Wave-9 closed both live Wave-8 decode micro-regressions (`_p10d_fused_gate_up_act` `−34.8%` via `BH=32 X_FIRST=True` WGMMA `m64n32k16`, `_p9lm_ws_fused_tma` via 8-WG + normal-L2 TMA + branchless `gumbel_fast`), set **new all-time lowest live 2× H200 GPU step times at BOTH `M=64` (`7,172.2 us/step`, `275` steps/2s) and `M=32` (`5,328.7 us/step`, `372` steps/2s, `p-all8+async 1.4629×` record!)**, preserved full trainer speed (`T4 v7` `1.706×` @ `N=16384`, 6L `gc=True` `185.41 ms / 2.482×`), and unified CUDA/TMA/shadow infrastructure across both `halo/kernels/_cuda_ext.py` (`−212` net LOC) and `docker/vllm/start_patches/_common.py` (`−814` LOC → **`4,432` total `start_patches/` LOC, `−62.3%` vs baseline `11,746`**).

### 12.1 Phase 9A Kernel Polish & Trainer Modularity (`b261ac76`, `310b2603`, `de52a0fd`)

- **Dense MLP & MoE (`b261ac76`, `+32/−22` LOC):** Upgraded `_p10d_fused_gate_up_act_tma_kernel` at `mp >= 64, n % 32 == 0` to `BH=32 X_FIRST=True` WGMMA `m64n32k16` (`33` exact CTAs, `128 KB` SMEM vs `196 KB`, row-major store with 0 `tl.trans`), cutting `_p10d_fused_gate_up_act` Self-CUDA `−39%` (`20.90 → 12.76 us/L` isolated; **`25.08 → 16.34 us/L` live @ M=64**, `−262 us/step`!), and pruned dead `LATE_PDL=False` branches in `_p10m_down_tma_kl_t1_kernel`. Independent Gate-2 `modal_smoke.py` (`ap-mL0p6dciC4dMS0cwn91oJr`, `181.6s`): `SMOKE_ALL_OK`, `NHD tma_ws_fired=True`, `M=1,16,32,64 max_diff=0.00e+00`.
- **8-WG `p9lm_head` Fix (`de52a0fd`, `+54/−28` LOC):** Diagnosed Wave-8's `+8` warp-divergent `BRA` instructions from `fast_log2f` inside ternary `?:` + Hopper HBM3e throttling (`4.13 → 3.90 TB/s`) from `L2::evict_first` on `W`. Upgraded `_p9lm_ws_fused_tma_kernel` (`halo_p9lm_v9_ext`) to 8-WG (`1024t`, `24` epilogue warps + `28`-warp atomic-tail reduce) with `setmaxnreg` (12/12 kernels 0B stack / 0 spills), normal-L2 `tma_load_2d`, branchless `lp_hi`, and cached `x_tmap`. Standalone P1→P2: `M=64 201.93 us` (`−8.75 us` vs W8), `M=32 193.73 us`, 15/15 parity `0` diffs (`max_lp_gap=0.00e+00`). Independent Gate-2 `modal_smoke.py` (`ap-UFh9HvFefmN292W9ccD2Ix`, `134.0s`): `SMOKE_ALL_OK`, `p9lm_head rel_l2=0.00e+00`, `M=1,16,32,64 max_diff=0.00e+00`.
- **Trainer `_cuda_ext.py` Refactor (`310b2603`, 7 files, `−212` net LOC):** Extracted shared `load_gemma4_cuda_ext`, `CUDA_COMMON_HDR`, and `HOPPER_WGMMA_HDR` into non-sensitive Layer-3 `halo/kernels/_cuda_ext.py` (`174` LOC), trimming duplicated CUDA/PTX/loader boilerplate across all 6 trainer modules (`halo/` diff vs `db5cca3`: `25 files, +4,959 / -98`; all 6 Halo CPU convention tests = `0` `halo/` failures / `1,083` subtests pass).
  - Independent consolidated 1× H200 Gate-2 (`ap-stUKqtQ5sAoyqhv8d5j4de`, `440.6s`, `W9_SLIM_GATE_ALL_OK`): 4-ext `HALO_GEMMA4_KERNELS=0 → 1` non-poisoning guard + `test_moe_permute` `14/14` + `test_sdpa_flex_sliding` `23/23` + `pytest` `40/40` + norms `15/15` + `d512` `7/7` + `T4 v7` `9/9` + 6L FP32 pinned oracle (`w9=1.77e-2 < stock 1.81e-2`, `min_cos=0.999139`) — **100% PASS**.
  - Zero-regression H200 speed: `T4 v7` `N=8,192` **`18.78 / 18.26 / 71.35 ms` (`662 TF`, `1.591× / 1.652× / 1.356×, −0.38 GiB`)**, `N=16,384` **`37.80 / 36.83 / 148.41 ms` (`657 TF`, `1.578× / 1.706× / 1.318×, −0.38 GiB`)**; Real Halo 6L `T=16,384` `gc=False` `363.24 → 142.70 ms` (`min 132.94 ms`, **`2.546×`**, `−19.14 GiB`), **`gc=True` `460.26 → 185.41 ms` (`min 179.36 ms`, `2.482×`, `−4.01 GiB`)**.

### 12.2 Phase 9B `start_patches/` Modularity (`ab1254dc`) & Final Live 2× H200 `server_ab`

Unified SM90a CUDA loader (`load_sm90_cuda_ext`), `CUDA_SM90_HDR` (preserving exact normal-L2 vs `evict_first` hints), `get_cached_tmap_2d`, `gelu_tanh_f32`, `can_use_tma_2d`, `stock_dense_mlp`, and `Shadow` across 14 `start_patches/` files (`+544/−1,358` = **`−814` LOC**, `5,246 → 4,432` total lines, `launch --dry-run` payload `96,016 B`), verified by independent Gate-2 `modal_smoke.py` (`ap-VqscTzzjB8El8bdxOnkkuE`, `223.9s`, `SMOKE_ALL_OK`, `NHD tma_ws_fired=True`, `M=1,16,32,64 max_diff=0.00e+00`).
- **Final Live 2× H200 TP=2 `M=64` (`8×8`, `ab1254dc`, `server-ab/p-all8-wave9/server_ab_wave9_m64.log`, 34/34 eager+CG gates PASS, `failed: []`):**
  - `stock` (4 bookends): `5,570.3 tok/s` (`[5614.7, 5562.0, 5542.0, 5562.6]`)
  - **`p-all8`**: **`7,912.4 tok/s`** (**`1.4204×`**, `[7875.2, 7949.5]`, `p-all8+eager` boot `220 s`, `p-all8` `135 s`) | **`p-all8+async`**: `7,858.6 tok/s` (`1.4108×`, `[7846.0, 7871.2]`)
  - **Profile (`275` steps in 2s — ALL-TIME RECORD vs `272` W8 / `266` W7 / `248` W5):** **`busy_us/step = 7,172.2 us`** (`win/step = 7,267.0 us`, `busy_share = 98.70%`, **`−84.8 us/step` vs W8 `7,257.0 us`**, **`−756.7 us/step` vs W5 `7,928.9 us`**).
    - Top kernels (`s_tma=100%`, `g_keqv=100%`, `bad=0`): `_p10m_gate_up 81.38 us`, `sliding_d256_tma_ws<2,false,4> 62.44 us`, `_p10m_down_tma_kl_t1 45.64 us`, **`_p10d_fused_gate_up_act 16.34 us`** (down from W8 `25.08 us`, `−34.8%`!), `_p9g 7.45 us`, **`oneshotAllreduce 5.97 us`**, `_p10d_down 11.73 us`, **`_p9lm_ws_fused_tma 230.10 us`** (down `−9.81 us` vs W8 `239.91 us`), `_router_splitk_tma 5.21 us`, `global_d512_tma2d_ws_keqv<3,3> 29.29 us`, `qkv_norm_rope_cache_cuda 2.80 us`, `_p10m_slot_sum 2.14 us`.
- **Final Live 2× H200 TP=2 `M=32` (`4×8`, `ab1254dc`, `server-ab/p-all8-wave9/server_ab_wave9_m32.log`, 21/21 gates PASS, `failed: []`):**
  - `stock` (6 bookends): `3,735.6 tok/s` (`[3735.5, 3751.5, 3715.3, 3735.1, 3742.7, 3733.5]`)
  - **`p-all8+async`**: **`5,464.8 tok/s`** (**`1.4629×` ALL-TIME RECORD `over_stock` at M=32!**, `[5471.1, 5467.1, 5456.2]`, boot `130 s`)
  - **`p-all8`**: **`5,444.1 tok/s`** (**`1.4574×`**, `[5380.1, 5486.7, 5465.5]`, peak `5,486.7`)
  - **Profile (`372` steps in 2s — ALL-TIME RECORD vs `370` W6 / `366` W5 / `362` W7 / `330` W8):** **`busy_us/step = 5,328.7 us`** (`win/step = 5,402.4 us`, `busy_share = 98.64%`, **`−154.0 us/step` vs W8 `5,482.7 us`**, **`−68.8 us/step` vs W5 `5,397.5 us`**).
    - Top kernels: `_p10m_gate_up 69.32 us`, `_p10m_down_tma_kl_t1 44.75 us`, `sliding_d256_tma_ws<4,false,3> 36.69 us`, **`_p10d_fused_gate_up_act 19.32 us`** (vs W8 `21.50`), `_p9g 7.03 us`, `_p10d_down 11.41 us`, **`oneshotAllreduce 4.73 us`** (all-time best!), **`_p9lm_ws_fused_tma 212.28 us`** (vs W8 `218.58`), `_router_splitk_tma 4.29 us`, `global_d512_tma2d_ws_keqv<3,3> 21.24 us`, `qkv_norm_rope_cache_cuda 2.44 us`, `_p10m_slot_sum 1.75 us`.
- **Complete Live 2× H200 Progression (Waves 5 → 9, per `_p9lm` step):**

| Wave | M=64 `p-all8` / `+async` | M=64 `busy_us/step` | M=32 `p-all8` / `+async` | M=32 `busy_us/step` | `start_patches/*.py` LOC |
|---|---|---|---|---|---:|
| Wave-5 (`215afe90`) | `7,786.8 (1.3894×)` / `7,781.5 (1.3885×)` | `7,928.9 us` | `5,465.1 (1.4582×)` / `5,442.3 (1.4521×)` | `5,397.5 us` | `4,281` |
| Wave-6 (`1656c12a`) | `7,911.1 (1.4101×)` / `7,882.5 (1.4050×)` | `7,718.0 us` | `5,361.4 (1.4349×)` / `5,444.5 (1.4571×)` | `5,371.4 us` | `5,360` |
| Wave-7 (`c23931c2`) | `7,821.0 (1.3848×)` / `7,909.3 (1.4005×)` | `7,449.7 us` | `5,359.1 (1.4410×)` / `5,336.6 (1.4350×)` | `5,489.6 us` | `5,909` |
| Wave-8 (`5da36c7d`) | **`8,006.0 (1.4262×)`** / `7,962.0 (1.4184×)` | `7,257.0 us` | `5,176.6 (1.3999×)` / `5,375.5 (1.4537×)` | `5,482.7 us` | `5,210` |
| **Wave-9 (`ab1254dc`)** | `7,912.4 (1.4204×)` / `7,858.6 (1.4108×)` | **`7,172.2 us`** | `5,444.1 (1.4574×)` / **`5,464.8 (1.4629×)`** | **`5,328.7 us`** | **`4,432`** |

### 12.3 Final Wave-9 Commits, LOC Reduction & HF Uploads (`42dotzip/halo-async-rl-artifacts`, private)
- Commits on `gemma-wave4-slim` (unpushed): `6e53268c` (Wave-8 docs), `b261ac76` (decode-moe-fusion Phase 9A), `310b2603` (trainer-rocket Phase 9A, `−212` LOC), `de52a0fd` (decode-attn-cuda Phase 9A), `ab1254dc` (code-slimmer Phase 9B, `−814` LOC).
- Exact LOC totals at `ab1254dc` vs `db5cca3` (and vs Wave-4 baseline `795c23e6`):
  - Total repo diff: **`116 files changed, +17,391 / -140`** (**`−88.9%`** vs Wave-4 baseline `+156,878`, **`0` upstream `db5cca3` deletions**, `launch --dry-run` payload `96,016` bytes).
  - `docker/vllm/start_patches/*.py`: **`21 files, 4,432 lines`** (**`−7,314` LOC / `−62.3%`** vs Wave-4 baseline `11,746` lines; **`−778` LOC** vs Wave-8 `5,210` lines).
  - `halo/` diff vs `db5cca3`: **`25 files changed, +4,959 / -98`** (`−209` net insertions vs Wave-8).
- HF uploads: `wave9-verify/decode-moe-fusion/smoke_decode_moe_w9a.log` (`@9c631587`), `wave9-verify/trainer-rocket/trainer_w9a_slim_gate.log` (`@e926dce5`), `wave9-verify/decode-attn-cuda/smoke_decode_attn_w9a.log` (`@a5d25826`), `wave9-verify/code-slimmer/smoke_phase9b.log` (`@cb97375c`), `server-ab/p-all8-wave9/server_ab_wave9_m64.log` (`@03b1cf8e`), `server-ab/p-all8-wave9/server_ab_wave9_m32.log` (`@70247c5f`).

---

## 13. Real 8× H200 End-to-End Async-RL (`2+2` Interleaved, `gemma4-26b-codeforces-short-pd2.yaml`)

Full one-node 8× H200 (4 FSDP2 trainer GPUs + 2× TP=2 vLLM rollout servers) interleaved `base head head base` comparison comparing untouched `db5cca3` + stock vLLM against `gemma-wave4-slim @ dac619ac` + all 6 Wave-9 vLLM patches (`fa4,vocab,vocab_tp,gemm,attn,layer`) + `--async-scheduling` + `HALO_PACKED_MICROBATCH_TOKENS=16384` + `HALO_UNCHECKPOINTED_BIN_TOKENS=6144` (`--from-step 5`, `8` steps × `96` multi-turn Codeforces episodes/step).

*(Note: an initial 1-launch `head` smoke at `HALO_UNCHECKPOINTED_BIN_TOKENS=12288` (`ap-cRB9g9kDAuhTmdDHFdVcZp`, HF `@914d1b77`) ran steps 1–3 cleanly at `~35s/step` with `is_ratio_mean=0.9998–1.0000` and hit a `7.75 MiB` OOM on step 4 (`22/30` unchecked layers). Lowering only the CLI env flag to `6144` (`11/30` unchecked layers) gave `17–18 GiB` VRAM headroom with zero code changes.)*

### 13.1 `2+2` E2E Scorecard (`ap-E4iExWJQ8CwdKp0splN8es`, `4,549.1 s`, Exit `0`)

| Launch | Side | `samples/s/GPU` | Cluster `samples/s` | Steady Step (5–8) | Engine `tok/s` | Reward (5–8) | Logprob Gap | Gen Len | Sync Med | Trainer Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1-base` | Stock `db5cca3` | `0.11116` | `0.8892` | `107.96 s` | `3,296` | `-0.5982` | `0.000904` | `2,990.7` | `2.412 s` | `79.8 GiB` |
| `4-base` | Stock `db5cca3` | `0.11183` | `0.8946` | `107.31 s` | `3,333` | `-0.6006` | `0.000966` | `2,955.0` | `2.360 s` | `79.8 GiB` |
| **`base` Median** | **Stock** | **`0.11149`** | **`0.8919`** | **`107.64 s`** | **`3,315`** | **`-0.5994`** | **`0.000935`** | **`2,972.9`** | **`2.386 s`** | **`79.8 GiB`** |
| `2-head` | Wave-9 `dac619ac` | `0.48859` | `3.9087` | `24.56 s` | `12,091` | `-0.5842` | `0.000943` | `2,969.5` | `2.504 s` | `122.8 GiB` |
| `3-head` | Wave-9 `dac619ac` | **`0.58569`** | **`4.6856`** | **`20.49 s`** | **`13,166`** | **`-0.5693`** | `0.000977` | `2,957.6` | `2.502 s` | `121.4 GiB` |
| **`head` Median** | **Wave-9** | **`0.53714`** | **`4.2971`** | **`22.53 s`** | **`12,629`** | **`-0.5767`** | **`0.000960`** | **`2,963.5`** | **`2.503 s`** | **`122.1 GiB`** |

- **Headline E2E Speedup (`head_median / base_median`):** **`4.8178×`** (**`+381.8%`**, `within_noise = False`, `noise_margin = 18.68%`; warm launch `3-head` reaches **`5.25×`** over `base` median and **`3.97×`** cluster vLLM engine `tok/s`!).
- **All 4/4 Reference Verification Checks (`rl_metrics.py`) PASS:**
  - `check_workload`: **PASS** (`repeats: {}`, identical config SHA `64e78006`, `96` samples/step, `8` steps, `from_step=5`, `8` GPUs).
  - `check_reward`: **PASS** (`head_median = -0.5767 >= lowest_allowed -0.6206`).
  - `check_logprob_gap`: **PASS** (`head_median = 0.000960 <= highest_allowed 0.001059`; `parity_probe_nats = 0.002` identical on all 4 launches; `is_ratio_mean = 1.0000`, `is_ess_frac = 0.9980–0.9981`, `is_masked_frac = 0.0000`, `update_skipped = 0` on every step).
  - `check_generation_length`: **PASS** (`head_median = 2,963.5 >= lowest_allowed 2,806.4`).
- **Strict Base/Head Isolation Verified:** `AA_SERVER_PATCH` logged exactly `4` patched API servers / `8` TP=2 worker initializations (`fa4` applied `2×`, `p9lm_ws=True`, `s_tma=1`, `overlap=True`), matching the `2` `head` launches only, while `1-base` and `4-base` ran untouched `/tmp/base/halo` and restored stock vLLM (`0.3%` variance between `1-base` and `4-base`).

### 13.2 Step 5–8 Phase-Time Breakdown (`base` vs `head`) & Next Bottlenecks

| Phase (Steps 5–8 Mean) | `1-base` / `4-base` | `2-head` / `3-head` | Speedup | Share of `3-head` (`20.49 s`) |
|---|---:|---:|---:|---:|
| `micro_step_s` (packed fwd+bwd) | `58.87 / 58.53 s` | `10.29 / 9.09 s` | **`6.06×`** | **`44.4%`** |
| `no_grad_s` (logprob scoring pass) | `23.67 / 23.69 s` | `4.73 / 4.75 s` | **`5.00×`** | **`23.2%`** |
| `loss_forward_s` (loss fwd pass) | `22.69 / 22.40 s` | `3.90 / 3.57 s` | **`6.03×`** | **`17.4%`** |
| `sync_s` (NCCL weight sync to vLLM) | `2.24 / 2.22 s` | `2.32 / 2.32 s` | `0.96×` | **`11.3%`** |
| `rollout_s` (vLLM prefetch wait) | `0.0004 / 0.0003 s` | `2.85 / 0.27 s` (`0.0003 s` med) | — | `1.3%` |
| `unaccounted` + `build` + `opt` + `misc` | `0.48 / 0.46 s` | `0.47 / 0.48 s` | `1.00×` | `2.3%` |

- **Top Actionable Next-Wave Targets Exposed by E2E Phase Times:**
  1. **`no_grad_s` (`4.74 s`, `23.2%` of step):** Under `num_iterations=1, beta=0.0`, `is_weights_from_loss_forward` is `0`, so the trainer runs a full separate `4.74 s` no-grad scoring pass before `loss_forward_s` (`3.74 s`).
  2. **`sync_s` (`2.32 s`, `11.3%` of step, up to `3.37 s` on steps 7–8):** Untouched NCCL weight sync is now the #1 non-forward/backward bottleneck.
  3. **Peak `M=65..96` Server Decode Queue (`running_max = 93–96`, `waiting_max = 36` on `2-head`):** Under `prefetch_depth=2`, concurrent episodes per server exceed `MAX_DECODE_M = 64`, causing occasional fallback at `M=65..96` (contributing to `2-head` step 5's `11.4 s` rollout wait).
  4. **Uncheckpointed Bin Headroom (`17–18 GiB` free at `6144`):** Raising `HALO_UNCHECKPOINTED_BIN_TOKENS` from `6144` to `8192–9216` still leaves `~10 GiB` VRAM safety margin while shaving `micro_step_s`.

### 13.3 HF Uploads (`42dotzip/halo-async-rl-artifacts`, private)
- Step-1 smoke log: `e2e-8xh200-wave9/smoke-pd2/e2e_wave9_smoke_pd2.log` (`@914d1b77`).
- Step-2 `2+2` full log: `e2e-8xh200-wave9/pd2-2x2-6144/e2e_wave9_pd2_2x2.log` (`@e9940584`).
- Step-2 `2+2` `rl_metrics.py` JSONs (`1-base.json`, `2-head.json`, `3-head.json`, `4-base.json`): `e2e-8xh200-wave9/pd2-2x2-6144/results/` (`@f0e29c0f`).

---

## 14. Post-Wave-9 Autonomous Optimization Sprint (`a1f73610` → `df7024a9`, Component-Verified; Full 8× H200 Checkpoint Pending User Approval)

All changes below preserve **0 upstream `db5cca3` deletions**, **strict exact math**, and **100% intact base behavior** (every sensitive-path change is strictly opt-in via `HALO_*` env vars defaulting OFF, or inside the opt-in `docker/vllm/start_patches/` plugin). All numbers below are **verified component / 1×–3× H200 / CPU test measurements** — no full 8× H200 `2+2` checkpoint has been run yet (held per user instruction).

### 14.1 Committed & Pushed Wins on `gemma-wave4-slim` (`origin`)

| Commit | Lead | Opt-in Flag / Surface | Verified Component Evidence (Exact Parity + Speedup) |
|---|---|---|---|
| `a1f73610` | **Bundle 1** (R1 + T1 + R2 + T2a) | `M=128` fast paths; `HALO_SKIP_ZERO_LOSS_NO_GRAD=1`; `HALO_WEIGHT_SYNC_TOPOLOGY`; `HALO_WEIGHT_SYNC_DENSE_GATHER_AHEAD`; `HALO_FSDP_PREFETCH_DEPTH=1` | Extends `p10m`/`p10d`/`attn`/`vocab_tp`/`layer` decode fast paths from `M=64 -> 128`; skips degenerate-group zero-loss rows from `no_grad` scoring; explicit FSDP2 prefetch depth; CPU unit tests pass (`test_bundle1_systems.py`). |
| `c1823644` | **T3 Prefix-Tree Packing** | `HALO_PREFIX_TREE_PACKING=1` | Automatic GRPO DFS pre-order prefix-tree packing + atomic-free SM90a D=512 `K=V` tree attention + zero-atomic FP32 CSR FA3 sliding gather. **1× H200 6L Gemma 4 (`ap-OnPfiJqrZCi3j3CnJBv5fn`):** realistic 3×8 multi-turn round `B=36 rows, N_flat=54,720 -> N_tree=12,480` (**`4.38×` dedup**), fits all 36 rows into **1 single bin** (`budget=16,384`); `NO_GRAD 53.7 ms`, `FWD_BWD gc=True 226.9 ms` / `gc=False 186.4 ms` (`+1.05 GiB/layer`); post-T3 CUDA profile confirms zero attention/gather bottlenecks (`d512` fwd `1.62 ms`, bwd `5.82 ms`, FA3 sliding fwd `1.47 ms`, `fused_kv_gather 0.47 ms`). |
| `6720e4d8` | **Lead 3b** (`p9lm_head` + `gemm`) | `docker/vllm/start_patches/p9lm_head.py`, `halo_dense_gemm_patch.py` | Single-pass `MP=128, STAGES=4` SM90a `p9lm_head` (`halo_p9lm_v11_ext`) + cuBLASLt dispatch for `M > 64` (`MAX_ROWS = 64`). **Live 2× H200 `server_ab.py`:** **30/30 gates PASS**, `M=96 9,231.7 tok/s (1.317×)`, `M=128 10,384.5 tok/s (1.299×)`. |
| `380bd30e` | **Lead 4** (Fast Weight Sync) | `HALO_WEIGHT_SYNC_ZERO_COPY=1`, `HALO_WEIGHT_SYNC_PACKED_BUFFER_MB`, `HALO_WEIGHT_SYNC_SKIP_UNCHANGED_MEDIA=1` + vLLM vectorized `RoutedExperts.load_weights` & in-place unquantized reload | **Live 3× H200 TP=2 benchmark:** **`484.2 ms`** vs `1,112.7 ms` stock = **`2.30×` faster**, bit-exact **`0.000e+00`** max abs diff across all parameters. |
| `3dc84383` | **Lead 5** (Early Round Scoring) | `HALO_EARLY_ROUND_SCORING=1` | Wires early round scoring cleanly with T3 prefix-tree bins and T1 zero-loss `no_grad` skip; CPU tests pass (`test_early_scoring_tree_t1.py`, `test_env_early_scoring.py`). |
| `0777630f` | **Lead 6b** (Early Prefetch + Parallel Warmup) | `HALO_EARLY_PREFETCH_SUBMIT=1` + TP-rank-staggered SM90a CUDA ext compile (`halo_attn_patch.py`) | Submits next steady-state prefetch round immediately before awaiting oldest round (preserving failure-marker accounting); TP0 compiles `decode_attn` while TP1 compiles `p9lm_head` (`~65 s` faster cold TP=2 server boot). CPU pytest (`ap-jTSQEj1vVZdt0OXGLUU4YC`): **134 passed, 856 subtests passed**. |
| `61c5f0f9` | **Lead 6a** (GRPO Prompt-Group Affinity) | `HALO_ROLLOUT_PROMPT_AFFINITY=1` (0 sensitive files touched) | Routes all `num_generations=8` siblings of a prompt to the same vLLM server instead of round-robin splitting across servers (default OFF preserves exact upstream `_play_leased` 4-arg call signature; 127 passed + 856 subtests across 10-file GRPO/env/conventions CPU suite, `ap-vS3pQROccwEC42ww6kjUiH`). **Live 2× H200 TP=2 (`ap-NYFHGl4st3M85LkHLNY4cm`):** realistic 96-req turn (`~2,299`-tok prompts, `max_tokens=256`): `24×4 split 2.957 s (apc_hit=74.1%, 8,312.3 tok/s)` -> **`12×8 group affinity 2.776 s (apc_hit=86.5%, 8,852.8 tok/s, +6.5% faster turn, +12.4pp APC hit, 2× fewer uncached prefills)`**. **Bonus 1× H200 L2 decode synergy (`ap-iuGySnL1tG1Ccrl29rotGq`):** sharing physical KV blocks across 8 concurrent siblings automatically cuts Sliding `D=256` decode attention by **30–36%** via H200 L2 hits (`M=64 63.45 -> 48.91 us`, `M=96 94.15 -> 63.46 us`, `M=128 124.42 -> 79.21 us`, saving `-767 to -1,130 us/step` across 25 layers!). |
| `b567b39a` | **T4 Single-Bin Fused Loss** | `HALO_SINGLE_BIN_FUSED_LOSS=1` | When `plan.num_bins == 1` (the exact steady-state regime unlocked by T3's `4.38×` dedup!), skips the entire `no_grad` pass (`Phase.NO_GRAD = 0.000 s`) and computes exact round-wide IS masks (`geo_band`, `veto`, `opsm`), token-mass balance, trust-region breaker, KL clamping, completion logs, and all metrics from `scored[0].detach()` inside `LossForwardSeamMixin.compute_loss` before TRL reads them; falls back seamlessly when `plan.num_bins > 1`. **CPU pytest (`ap-FN5ZIMDQQCgRJUA3GfCw64`):** **98 passed, 856 subtests passed** (exact loss, non-zero grads, `beta=0` & `beta=0.04`, breaker, fallback, default OFF). **1× H200 6L BF16 Gemma 4 + T3 (`ap-j397buhXt5dlW46CPYn95X`):** `2 -> 1` policy forwards, `build 151.0 -> 14.6 ms`, `total 323.3 -> 263.6 ms` (**`1.226×`** on 6L+head), **`0.000e+00`** max diff across all 32 metrics. |
| `df7024a9` | **Lead 7a** (Global `D=512` Wave Balance) | `docker/vllm/start_patches/gemma4_decode_attn.py` (`target_work = 396` for `M >= 89`) | Fixes 132-SM wave quantization in `global_d512_tma2d_ws_keqv_kernel` (`M=96`: `96×2 = 192` CTAs -> `96×4 = 384` CTAs; `M=128`: `128×2 = 256` -> `128×3 = 384`). **1× H200 (`ap-8HYdPo3841JZbadsCnEx1D`):** `M=96 APC8 93.23 -> 64.35 us` (**`1.449×`**, `-144.4 us/5L`), `M=96 UNSH 70.31 -> 68.07 us (1.033×)`, `M=128 APC8 93.33 -> 83.30 us` (**`1.120×`**, `-50.1 us/5L`). **Live 2× H200 TP=2 (`ap-AWXvMdopwN6BGauR4evnpK` vs `ap-2UXAToiTGAyX88o9JOiVpG`):** `M=96 global_d512 85.0 -> 52.4 us/layer` (**`1.622×`**, `-163.1 us/step`), 401/401 live shadow checks `bad=0`, `max_rel_l2=0.00157`. |

### 14.2 Rigorously Tested & Rejected Leads (Kept Out of Codebase)
- **Lead 7c — 2-Kernel Sibling-Coalesced Sliding `D=256` (`sib8_mma_split` + PDL tail merge):** Passed 9/9 edge-case parity tests + 3/3 dynamic CUDA-graph replays (`rel_l2 = 1.77–2.25e-3`) and reached `1.42–2.33×` on isolated 1× H200 CUDA-graph microbenches (`ap-my2exK5D8JNOyyhGhaHCHN`), **but regressed `-6.9% to -20.9%` on live 2× H200 TP=2 vLLM A/B (`ap-IgPORSr3r1my3t30hdgnNJ`)** because splitting sliding attention into two kernels serialized on live TP=2 (`31.8 + 32.2 us` + FP32 `out_partial` L2 traffic + PDL contention with `o_proj`/MNNVL) while the single-kernel `sliding_d256_tma_ws_kernel` already captures L2 sharing from Lead 6a. Reverted cleanly.
- **Lead 7a-L2 (`L2_NORMAL` vs `L2::evict_first` in decode attention, `ap-iuGySnL1tG1Ccrl29rotGq`):** `0.97–0.99×` slower across `M=64..128` (`evict_first` still hits L2 across concurrent siblings without polluting L2 with unique pages). Rejected.
- **FlashInfer `MNNVL_ONE_SHOT_THRESHOLD` raise (`2 -> 4 MiB`, `ap-LxKmfHfBCloguRcpe6LPTK`):** On live 2× H200 NVLink CUDA-graph sweep (`rows = 64..4096`), `TWOSHOT` actually beat `ONESHOT` at every size (`7.10` vs `8.43 us` at 192 rows, `8.80` vs `10.59 us` at 256 rows); the `43–72 us` times seen in `ap-2UXAToiTGAyX88o9JOiVpG` were CUPTI profiler rank skew. Rejected.
- **`p10m_hopper` `BH=64` / `BO=128` decode & prefill tile sweep (`ap-YCown4y3leTwWb68zT66oF`):** Existing `p10m_hopper` decode (`BH=32, BK=128, S=5` at `4.44 TB/s` = 93% HBM3e peak; `BO=64, S=4` at `4.35 TB/s` = 91% peak) and prefill schedules beat all alternative tile configs. Kept untouched.
- **Lead 6a artificial arrival stagger / 1-token prewarm (`ap-NYFHGl4st3M85LkHLNY4cm`):** Slower than simultaneous prompt-group affinity (`2.825 s` / `2.839 s` vs `2.776 s`) because vLLM V1 already does prefix-aware scheduling on simultaneous arrivals. Rejected.
- **Lead 8 `LocalSubprocessSandbox` single-bash + cached `_prepare` (`ap-csBIseApuqblI4cSJbGbqv`):** Only `1.04×` (`-1.0 ms/test`) on 50 Python tests. Rejected.

### 14.3 Post-Wave-9 Bottleneck Shift & Ready-to-Run 8× H200 Candidate Flags
- **Key Architectural Finding:** On Wave 9 (`20.49 s/step`), the trainer took `~19.7 s` (`micro_step 9.09 + no_grad 4.75 + loss_forward 3.57 + sync 2.32`). With **T1 + T2a + T3 (`4.38×` dedup → 1 bin) + T4 (`no_grad = 0.000 s`) + Lead 4 (`sync 2.30×` faster)**, the trainer side is projected to drop to **`~4.0–5.0 s/step`**, shifting 100% of the wall-clock bottleneck to the 2× TP=2 vLLM rollout servers generating `~284,496` tokens/step (accelerated by **Lead 3b + Lead 6a + Lead 6b + Lead 7a**).
- **Candidate Trainer Env Flags Ready for User-Approved 8× H200 `2+2` Checkpoint:**
  - `HALO_PACKED_MICROBATCH_TOKENS=16384`
  - `HALO_UNCHECKPOINTED_BIN_TOKENS=6144` *(or `12288` after T3's `4.38×` activation reduction)*
  - `HALO_PREFIX_TREE_PACKING=1` (T3)
  - `HALO_SINGLE_BIN_FUSED_LOSS=1` (T4)
  - `HALO_SKIP_ZERO_LOSS_NO_GRAD=1` (T1)
  - `HALO_FSDP_PREFETCH_DEPTH=1` (T2a)
  - `HALO_WEIGHT_SYNC_ZERO_COPY=1` (Lead 4)
  - `HALO_WEIGHT_SYNC_SKIP_UNCHANGED_MEDIA=1` (Lead 4)
  - `HALO_ROLLOUT_PROMPT_AFFINITY=1` (Lead 6a)
  - `HALO_EARLY_PREFETCH_SUBMIT=1` (Lead 6b)
  - Head vLLM patches: `fa4,vocab,vocab_tp,gemm,attn,layer` + `--async-scheduling` (includes Lead 3b + Lead 4 fast reload + Lead 6b parallel compile + Lead 7a `tw=396`)
