# H100 calibration: screening kernel candidates on one H100, predicting the H200

The judged run is on H200. Ted has about 100 free H100 GPU-hours, one GPU per machine at a time. This plan uses them to
screen the swarm's candidates on an H100 and predict their H200 numbers. A candidate still ships only after one H200
round confirms it.

Tools, in this directory:
- `local_round.py`: one round on one local GPU with Docker. It applies launch_round.py's gates, ships its payload
  (without the H200 tile table), runs its command sequence, and records the GPU, clocks, power, image digest, seed and
  every sha256 in `manifest.json`.
- `calibrate_h100.py`:
  - `fit` matches H100 rounds against the H200 rounds and scores three predictors;
  - `predict` turns a new H100 round into predicted H200 times and speedups, with error bands;
  - `selftest` checks the arithmetic.

## Why an H100 can predict an H200

- Both parts are the same GH100 die: 132 SMs, 50 MB of L2, sm_90 (PDL, TMA and wgmma all work), the same SM clock.
- They differ in memory: the H100 SXM has 80 GB of HBM3 at 3.35 TB/s, the H200 141 GB of HBM3e at 4.8 TB/s
  (`shapes.HBM_BYTES_PER_S`).
- The bench times one TP-2 rank's shapes on one GPU on either part, so no second GPU is needed.
- `calibrate_h100.py` models a kernel's time as a fixed part plus a bandwidth part:
  `t = fixed + bytes / (share x ceiling)`. The fixed part (launches, ramps, latency, compute) is the same on both
  parts. The bandwidth part scales with each GPU's measured read ceiling (`harness.py roofline`). So:

  `H200 us = fixed + (H100 us - fixed) x (H100 ceiling / H200 ceiling) x (H200 bytes / H100 bytes)`

  The last factor is 1 unless the two rows had different routings (seeds).
- Where the fixed part comes from:
  - for `moe_decode` and `vocab_pass`, whose bytes grow with M, it is the intercept of a line through each kernel's
    own H100 M sweep. On the H200 rows the same fit gives tuned stock 18.25 us, which matches
    `candidates/notes/s4_swapab.md:19` (18.2 us);
  - `dense_decode` and `dense_mlp` read their whole weights at every M, so the sweep cannot separate the two parts.
    Their fixed part is the family's fixed share of the H100 time, fitted on reference kernels timed on both GPUs.
- What this means for the swarm:
  - a candidate that cuts fixed cost (fewer launches, PDL) gains more on the H200 than on the H100, because on the
    faster memory the fixed part is a larger share of stock's time;
  - a candidate that streams the weights better gains about the same on both.

  That is why the plain speedup-transfer predictor (H100 speedup = H200 speedup) is scored beside the model, not
  assumed.

### Bytes and pct_hbm since 11959ce5

- Commit `11959ce5` changed `pct_hbm`: it now divides by the peak of the GPU the round runs on.
  `harness.peak_hbm()` reads `torch.cuda.get_device_name()` through `shapes.hbm_bytes_per_s` (H200 4.8e12, H100 NVL
  3.9e12, H100 PCIe 2.0e12, H100 SXM 3.35e12, the H200 figure for anything else), and `KERNEL_HBM_BYTES_PER_S`
  overrides it.
- So an H100 round's `pct_hbm` is a share of 3.35 TB/s, and every H200 round's (all of them before 11959ce5, and any
  H200 round after it) is a share of 4.8 TB/s.
- `calibrate_h100.py` never reads bytes back through one constant:
  - `dense_decode`, `dense_mlp` and `vocab_pass` rows take `harness.moved_bytes`' formula at the shapes the bench times
    (`shape_bytes`). Each row's `pct_hbm` must agree with it at the peak its file was divided by.
  - `moe_decode` bytes depend on which experts the routing hit, and only stock rows record that (`experts_hit`). So
    candidate rows recover their bytes from `pct_hbm` at the file's peak, and the result must be a whole number of
    experts.

  A wrong peak fails either check, and the file is refused (`row_bytes`).
- A file's peak comes from, in order: a `--h100-peak`/`--h200-peak` flag; the `manifest.json` beside it (local_round.py
  records the device name, the peak and its source); or the harness's `pct_hbm against ... bytes/s` line in the
  `round.log` beside it. H200 files fall back to 4.8e12.
- All 548 timed rows of the eleven H200 round files in `candidates/runs/20261206-224230/` pass these checks at
  4.8e12.

## Hardware

- **One H100 SXM, 80 GB HBM3**: nvidia-smi names it `NVIDIA H100 80GB HBM3`.
  - local_round.py refuses anything but an H100 SXM or an H200 unless `--allow-any-gpu` is passed.
  - It warns loudly on an H100 PCIe (114 SMs, 2.0 TB/s) or NVL (94 GB, 3.9 TB/s, 350-400 W). Neither is a good
    predictor.
  - It also warns on a power limit under 700 W or a max SM clock under 1980 MHz.
- **One GPU at a time**: every container gets `--gpus device=<i>`. local_round.py refuses to start while another
  `kernels-*` container runs or the GPU has a compute process.
- **Software**: Linux, `python3` 3.11 or newer, Docker, and the NVIDIA container toolkit. The image's ENTRYPOINT is
  `vllm serve` (`Dockerfile.vllm:149`), so the job runs with `--entrypoint bash`.
- **The image**: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, the H200 rounds' image.
  - public.ecr.aws rate-limits anonymous pulls, so pull it once and keep it (no `docker rmi`, no `docker system prune`
    on that box).
  - local_round.py runs with `--pull never` and records the image ID and digest.
- **Clocks and power**: leave clocks and power limits at their defaults, as the H200 jobs ran. `manifest.json` records
  `clocks.max.sm`, `clocks.max.memory`, `power.limit` and the driver, plus SM and memory clocks, temperature, power
  draw and pstate before and after each round.

## Step 0: setup and selftest on the H100

On the H100 box:

```bash
nvidia-smi --query-gpu=index,name,memory.total,clocks.max.sm,clocks.max.memory,power.limit,driver_version --format=csv
git clone --branch gemma-skip-rows https://github.com/aykk/halo-private halo-skip   # or: git -C halo-skip pull --rebase
cd halo-skip/scripts/benchmarks/async_rl/kernels
# git does not hold every H200 file (round0b-tune.json, roofline.json and check-pass-2d.json among them): copy the run
# directory from Ted's machine, e.g. scp -r <windows-host>:H:/wccompnew/halo-skip/scripts/benchmarks/async_rl/kernels/candidates/runs/20261206-224230 candidates/runs/
IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
docker pull $IMAGE
docker run --rm --gpus device=0 --entrypoint nvidia-smi $IMAGE
python3 calibrate_h100.py selftest
docker run --rm --gpus device=0 --ipc=host -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD":/k:ro -w /k --entrypoint python3 \
  $IMAGE harness.py selftest --device cuda
```

- Stop if the selftest fails. That is a harness problem, as in SWARM.md: report it to the Forge tab and do not retry.
- Every round also runs the selftest first and exits with status 3 if it fails.

## Step 1: round 0 on the H100

`candidates/runs/20261206-224230/check-round0.json` predates the current breaker cases. local_round.py refuses it with
"the breaker cases changed since the check". So check the examples and controls again, on CPU, in `halo-cpu-test` on
Ted's machine, then copy or commit the JSON:

```bat
docker exec -e OMP_NUM_THREADS=2 -w /w/scripts/benchmarks/async_rl/kernels halo-cpu-test python harness.py check --candidates example_torch_moe,example_triton_vocab,_ctl_silu_moe,_ctl_weight_copy_moe,_ctl_graph_cache_moe,_ctl_noise_free_vocab,_ctl_input_writer_vocab,_ctl_compile_error_vocab,_ctl_capture_moe --out /w/scripts/benchmarks/async_rl/kernels/candidates/runs/h100/check-round0.json
```

The check exits non-zero because the controls fail. That is expected; local_round.py checks each control's
`EXPECTED_FAILURE`.

Then, on the H100:

```bash
python3 local_round.py h100-round0 --candidates example_torch_moe,example_triton_vocab \
  --controls _ctl_silu_moe,_ctl_weight_copy_moe,_ctl_graph_cache_moe,_ctl_noise_free_vocab,_ctl_input_writer_vocab,_ctl_compile_error_vocab \
  --gpu-controls _ctl_capture_moe --check-json candidates/runs/h100/check-round0.json \
  --round0 --m 1,8,16,24,30,32,48,64 --timeout 3h
```

- It runs:
  - the cuda selftest;
  - the H100's own stock tile search, copied out as `stock_tuned_h100.json`;
  - the read ceiling at all eight M (`roofline.json`). The roofline has to run on the H100 itself, so the bandwidth term
    is measured, not taken from the vendor figure;
  - stock at default and H100-tuned tiles, the two examples and the seven controls.

  More M points fit the fixed part better.
- It passes if:
  - the selftest passes;
  - every control "failed as designed";
  - roofline rows land at all eight M.
- Record:
  - the H100 read ceiling and its ratio to the H200's (`calibrate_h100.py` uses the median at M = 30 and 32);
  - whether the H100's tuned tiles differ from `stock_tuned.json`'s (the H200's). If they do, tile choice is
    GPU-specific: one more reason to confirm on the H200.

## Step 2: the reference set

These are the kernels already measured on the H200, each at all its configs, timed on the H100 at the full M sweep.
There are four rounds, one per target, 68 configs in all. Each round is under the 72-config cap, keeps its stock bracket
short, and contains a crash to one target.

`--stock-tuned stock_tuned.json` ships the H200's table, so the H100's `stock-tuned` rows run the same tiles the H200's
did. The calibration compares the same code on both GPUs, and a prediction targets the stock row the H200 actually
runs. Only `moe_decode` reads the table. Every round runs `--roofline`, so each carries its own ceiling. `R` below is
`candidates/runs/20261206-224230`.

```bash
R=candidates/runs/20261206-224230
# moe_decode, 22 configs: s5_swapscan_pdl 4, s4_swapab 6, p3a_padpdl 6, p4m_lean 6; stock default and tuned
python3 local_round.py ref-moe --candidates s5_swapscan_pdl,s4_swapab,p3a_padpdl,p4m_lean \
  --check-json $R/check-pass-2.json,$R/check-pass-3m.json,$R/check-pass-4m.json --stock-tuned stock_tuned.json \
  --configs all --m 1,8,16,24,30,32,48,64 --roofline --candidate-timeout 1800 --timeout 3h
# dense_mlp, 24 configs: d2_splitk3 6, d2_twolaunch 6, p3c_splitk_bands 6, p3c_splitk_regw2 6
python3 local_round.py ref-dense-mlp --candidates d2_splitk3,d2_twolaunch,p3c_splitk_bands,p3c_splitk_regw2 \
  --check-json $R/check-pass-2d.json,$R/check-pass-3c.json \
  --configs all --m 1,8,16,24,30,32,48,64 --roofline --candidate-timeout 1800 --timeout 3h
# dense_decode, 12 configs: d1_slab 6, d3_splitk 6
python3 local_round.py ref-dense --candidates d1_slab,d3_splitk \
  --check-json $R/check-pass-2.json,$R/check-pass-2e.json \
  --configs all --m 1,8,16,24,30,32,48,64 --roofline --candidate-timeout 1800 --timeout 3h
# vocab_pass, 10 configs: s4_hostlean 4, s7_redundant 6
python3 local_round.py ref-vocab --candidates s4_hostlean,s7_redundant --check-json $R/check-pass-1.json \
  --configs all --m 1,8,16,24,30,32,48,64 --roofline --candidate-timeout 1800 --timeout 3h
```

- Each line passes the gates now; `--dry-run` prints the plan and the docker command without starting anything.
- Then repeat `ref-moe` and `ref-dense-mlp` with new names (`ref-moe-2`, `ref-dense-mlp-2`). The second run measures
  the H100's own round-to-round noise, which the band must cover.
- `--candidate-timeout 1800` is three times the default 600 s: each candidate process times twice the M values of an
  H200 round, and its bandwidth part runs up to 4.8 / 3.35 = 1.43x slower.
- Optional: the H200 rounds' seeds are in their HF jobs' commands (`hf jobs inspect <id>`, the bench's `--seed`).
  Passing one with `--seed` should rebuild the same routing: `inputs.py` draws every tensor from a seeded CUDA
  generator, and both parts have 132 SMs. Stock rows' `experts_hit` shows whether it did. Without it, calibrate_h100.py
  corrects for the different bytes.

## Step 3: the calibration

```bash
H100=$(ls candidates/runs/h100/ref-*/round.json | paste -sd, -)
H200=$(ls $R/round-pass-*.json $R/round0b-tune.json $R/roofline.json | paste -sd, -)
python3 calibrate_h100.py fit --h100 $H100 --h200 $H200 \
  --out candidates/runs/h100/calibration_fit.json --report candidates/runs/h100/calibration.md
```

- `round0.json` stays out of `--h200`: its tuned stock ran the interim m = 8 table (`67e99d0d`), not the current
  `stock_tuned.json` (`3ed742ea`).
- The H100 round 0 stays out of `--h100`: its tuned stock ran H100 tiles.
- The H200 read ceiling is the one recorded from the round-0 job (91.1% and 91.7% of 4.8 TB/s at M = 30 and 32,
  `known.md:38`) until an H200 roofline sweep is saved and passed with `--h200-roofline`.

The report gives, per family and per row:
- predicted and actual H200 us under three predictors:
  - the model;
  - ceiling ratio only (no fixed part);
  - the vendor ratio, 3.35 / 4.8 = 0.698;
- predicted and actual H200 speedups under the model and under speedup transfer (the vendor ratio leaves every speedup
  as it was on the H100, so it is the same predictor);
- MAPE, worst error and bias;
- Spearman rank correlation of the candidates' mean M = 30/32 speedups;
- each kernel's fixed part from its H100 sweep beside the one the H100/H200 pair implies (`joint`). Sweep and joint
  should agree if the fixed part really is shared.

**Acceptance, fixed before the H100 rounds run** (`ACCEPT` in `calibrate_h100.py:79`), per family, on the model's
speedups at M = 30 and 32:
- worst speedup error at most 3% and MAPE at most 1.5%;
- rank correlation at least 0.8 where the family has at least 4 ranked configs;
- no false promotion: no reference config predicted to pass gate 4 (the cut at M = 30 and 32, nothing below 0.95x)
  that did not pass it on the H200.

`predict`'s band for a family is its worst calibrated speedup error (at least 1%; 5% for a family with no fit).

**If a family misses:**
- its band is already its own worst error, so promotion from the H100 gets harder in that family;
- if its errors are one-signed (the report's `bias`), a per-family correction is justified: scale that family's
  predicted speedups by 1 / (1 + bias) in `calibrate_h100.py` and re-derive the band from the corrected residuals. Add
  it only after the reference rounds show the bias;
- otherwise, and always for `vocab_pass` if it misses, the H100 only ranks in that family, and every candidate whose
  central prediction clears the cut goes to an H200 round.

`vocab_pass` is timed by host wall clock around eager calls, so the H100 box's CPU and launch latency enter it, not
only the GPU.

## Step 4: operating procedure for new candidates

1. CPU gates as in SWARM.md: `harness.py check` on the current files, gates 1-3.
2. One H100 round, as a pass round (`--configs all`, at least `--m 8,30,32,64`, the full sweep when the slots allow):

   ```bash
   python3 local_round.py pass5-h100 --candidates <stems> --check-json <check.json> --configs all \
     --m 1,8,16,24,30,32,48,64 --roofline --stock-tuned stock_tuned.json --candidate-timeout 1800 --timeout 3h
   ```

   The model's fixed part for `moe_decode` needs at least 3 M values whose bytes differ by at least 1.25x. M = 8 against
   64 covers that.
3. Predict:

   ```bash
   python3 calibrate_h100.py predict --h100 candidates/runs/h100/pass5-h100-<stamp>/round.json \
     --fit candidates/runs/h100/calibration_fit.json --out <dir>/predicted.json --report <dir>/predicted.md
   ```

4. Promote only a config whose predicted lower bound clears `max(1.05, 1 + 2 x stock_spread)` at M = 30 and 32 (the
   larger of the H100 round's and the H200's recorded spread), with no M predicted below 0.95x. `predict` prints
   PROMOTE, HOLD, or "HOLD: the central prediction clears the cut, its lower bound does not". Batch the last kind into
   an H200 round only when the H200 budget allows.
5. Each promoted config goes to one H200 confirm round with `launch_round.py`, run by the Forge tab after Ted approves.
   That is about $1 (SWARM.md:243: $1 to $1.50 for a pass-1-sized round). Nothing ships on an H100 number.
6. Feed each H200 confirm back: add its round JSON to `--h200` and refit, so the calibration grows with every pass.

## GPU-hour budget

What is on record:
- `launch_round.py:17` caps an H200 round at 40 minutes ($3.33 at $5 an hour).
- SWARM.md:242-243 puts pass 1 at $1 to $1.50 (12 to 18 minutes) and passes 2 and 3 at up to the 40-minute cap.
- None of the H200 round JSONs has a row that timed out.
- The HF job ids in the commits are `6b1661c9` (pass 1, `393a24ec`) and `6b1681b4` (pass 2, `b9d405a1`). Their exact
  wall times, and those of the other rounds (named `kernels-<name>`, listed by `hf jobs ps -a`), come from
  `hf jobs inspect <id>`. No other duration is on record.

The budget below scales the 40-minute cap (bounds, not measurements):
- the reference rounds time 8 M values, not 4: at most 2x the rows;
- the bandwidth-bound parts run up to 1.43x slower on the H100: 40 min x 2 x 1.43 is about 115 min, so 2 h a round.

| Item | Rounds | Bound each | Total |
|---|---|---|---|
| Step 0, selftest (allowance) | 1 | 0.5 h | 0.5 h |
| Step 1, round 0 (8 M, tile search) | 1 | 2 h (cap 3 h) | 2 h |
| Step 2, reference rounds | 4 | 2 h (cap 3 h) | 8 h |
| Step 2, repeats of ref-moe and ref-dense-mlp | 2 | 2 h | 4 h |
| Reruns after a failure (allowance) | - | - | 4 h |
| Calibration total | | | 18.5 h |
| Optional TP 1 soak (allowance) | 1 | 4 h | 4 h |
| Step 4, candidate rounds (4 M: 40 min x 1.43, about 1 h; 8 M: 2 h) | 38 to 77 | 1 to 2 h | the remaining 77.5 h |

Every `manifest.json` records `duration_s`. local_round.py prints the running total of local GPU hours under
`candidates/runs/h100/` after each round and in each dry run. Replace these bounds with measured durations after
step 1.

## Caveats: what does not transfer

- **Trainer and end-to-end runs**: memory, batch sizes, KV cache and the whole training step differ.
- **TP 2 server A/Bs**: they need two GPUs, and this box gives one.
- **Anything near the 80 GB edge**: the H100 has 80 GB against the H200's 141 GB, so KV cache size, preemption and
  weight residency all differ.
- **`vocab_pass`**: host wall clock, so the host CPU is part of the number.
- **Tile tables**: `stock_tuned.json` holds H200 tiles and is never shipped by default. Step 1 shows whether the H100
  prefers others.
- **Read pct_hbm through the calibration script**: since `11959ce5` an H100 round's `pct_hbm` is a share of 3.35 TB/s
  and an H200 round's a share of 4.8 TB/s. Neither is the measured ceiling. SWARM.md's round-0 bound c / s is
  per GPU.
- **The H200's ceiling is known only at M = 30 and 32.** Other M use the same median until the rows are saved.
- **L2**: both parts have 50 MB, and the dense targets' cold timing cycles 256 MB of weight copies
  (`harness.py:97`), so it clears both.

## Optional later: a TP 1 single-GPU server soak, for correctness only

- One vLLM 0.32.0 server at TP 1 on the H100, with the start-time bundle (`docker/vllm/start_patches/`) in shadow mode:
  `HALO_START_SHADOW` names a flag file (`halo_start_patches.py:36-37`). While it exists, the MoE, dense-MLP and vocab
  patches run stock beside their fused paths and log `HALO_START_PATCH` lines with every mismatch.
- Run rollout-shaped traffic for a few hours and read the shadow reports: `bad 0`, `ids_differ 0`, `ranks_differ 0`.
- No timing from it transfers. At TP 1 an expert rank is 704 wide, not the 352 the kernels were tuned for, and the
  server is not the judged TP 2 pair.
