# Plan: opt-gemma, Async RL category, H200

Updated 2026-12-03. Line references are to Halo's `competition` branch at `2e91de0`.

## Context

- Entry: optimization track `opt-gemma` (model `google/gemma-4-26B-A4B-it`, full fine-tune), category `async-rl`,
  measured on NVIDIA H200. Cutoff Dec 10, 23:59 CET.
- `base_commit` is `db5cca3`. The tip `2e91de0` adds only `competition/relaxed_repeats.py` and doc lines; no kit file
  changed, so no merge is needed.
- Scoring: end-to-end train time decrease 35, uniqueness (first to suggest, implement and measure, from the logs of
  pushed private branches) 20, single step time 15, lines of code and modularity 15, writeup 15. Gain is the geometric
  mean of the speedups; a gain within noise counts as 0. Async RL measures trained samples per second and must keep the
  reward curve and the trainer-engine log-prob gap no worse than base.

## Working rules

- Every change is committed and pushed to `work` at once: uniqueness is read from the log of pushed branches, taken
  about every 30 minutes.
- This file is updated in the same push as any change of plan, status or evidence.

## Rules the plan relies on

1. **Rerun budget.** The whole rerun has 30 minutes; the command runs at least twice on base and twice on head, model
   download included (`competition/submission.yaml:47-49`, `AGENTS.md:87-90`). Each launch starts a fresh server
   (`scripts/benchmarks/reference/rows.yaml:1656-1677`).
2. **Servers.** The command is identical on both sides and the server runs the public image with no Halo code mounted
   (`docker-compose.vllm.yml:85-91`), so a head-only server change has no route. Stock servers.
3. **Base compatibility.** The same command runs on unmodified base, with only config keys the base declares
   (`AGENTS.md:89`). A new behaviour is the default, or is switched on by a `HALO_` environment variable read through
   `halo/env.py` and set for both sides (`README.md:191`).
4. **No tokens, no installs.** No OpenRouter judge, no keyed search, no hosted sandbox in the scored run. Local
   TensorBoard is required by the scorer (`rl_metrics.py:82-95`).
5. **Imported code.** The Modal and HF Jobs recipes run the image's Halo 1.3.0, not the checkout (`AGENTS.md:154`).
   Every launch logs the imported `halo/__init__.py` and the commit of its tree.
6. **Rows.** No kit row covers Gemma async RL; a benchmark of our own is eligible (`README.md:114-145`). Harness files
   stay outside `scripts/benchmarks/reference/`.
7. **Code execution.** The `local` sandbox runs with no container rights and does not confine
   (`agent-docs/training-methods/async-grpo/environments/sandbox.md:36-38`). `bubblewrap` needs `--privileged` or
   `SYS_ADMIN` with unconfined seccomp (`sandbox.md:44-56`). `modal` and `baseten` need a token, which the rerun does
   not have. The backend is read from `HALO_SANDBOX_BACKEND`; `run.command` leaves it unset (`local`).
8. **Weight push.** Every full push pauses all servers, and in-flight episodes resume under the new weights
   (`agent-docs/training-methods/async-grpo/setup.md:144-146`).
9. **Judging.** Noise margin = max(1%, 4 x the repeats' deviation) (`scripts/benchmarks/reference/judging.py:35-36,67-69`).
   Gap check: head median <= base max + max(0.10 x base median, base spread) (`rl_metrics.py:275-280`). The rate counts
   configured samples, invalid ones included (`rl_metrics.py:163-190`).

## Workload

- **Coding, `codeforces` environment** (decided Dec 3). Tree packing gains from long shared conversations, and coding
  episodes run many turns: write, run, read the verdict, fix.
- **Data:** `4yk/code-contests-codeforces-verifiable-rl` (public, revision
  `875a02f28f6715d9c27f372b3aacd1d020655897`), built by Halo's
  `scripts/environments/preparation/prepare_code_dataset.py` at `db5cca3` from `open-r1/codeforces` config `verifiable`
  (CC-BY-4.0, revision `fbe3f6e903ee854eec2e69e9d96d0306cde59baf`). Config `r800-1400` (2,214 train problems) for
  Qwen3-4B development, `r1500-2600` (3,539 train problems, the pool Halo's docs build) for Gemma.
- **Fallback: `react_math`** on `open-r1/DAPO-Math-17k-Processed:en` (revision
  `31dd309567e3da778038cc87d868b6097a3ccf68`), in-process tools only. On Qwen3-4B its episodes ran 1 to 2 turns, which
  leaves little prefix to share.
- **`dataset_reason`:** async RL is measured on an environment workload, which FineWeb's raw text cannot replace.

## Where it can run

| Platform | Two public images on one node? | Use |
|---|---|---|
| NVIDIA Brev VM ($100 per participant in competition credits) | Yes: a Docker host, the judges' layout | Gate 0 and the scored runs |
| HF Jobs | No: one image per job; two jobs in a network group work | Qwen development (running today) |
| Modal | No: one image per container, no Docker with GPUs | Trainer-only work: replay benchmarks, tree-packing tests; hosted sandboxes |
| Baseten | No | Hosted sandboxes; training jobs with a custom image |

## Evidence

Logs are under `competition/artifacts/async_rl/`.

**Serial baseline, Qwen3-4B, `react_math`** (unmodified `db5cca3`, 2 trainer H200 + 1 server H200 on separate HF
machines, 48 episodes a step, no prefetch, no episode cap; three identical launches, steps 3 to 12):

| | Launch 2 | Launch 4 | Launch 3 |
|---|---|---|---|
| Trained samples/s (3 GPUs) | 0.640 | 0.513 | 0.397 |
| Step time, mean | 75.0 s | 93.5 s | 120.8 s |
| Round (slowest GPU's episodes) | 48.3 s | 66.0 s | 85.5 s |

- Kit noise margin from these three: 95%.
- One episode of 81,920 tokens (10 turns at the 8,192 cap) took 54% of launch 3's window.
- All four launches imported the cloned base, not the image's copy.

**A/A, Qwen3-4B, `react_math`** (prefetch on, 2,048 tokens a turn, 4,096 an episode; base and head interleaved on one
pair of machines, fresh server per launch, 10 steps, learning rate 5e-6):

| Launch | Samples/s (3 GPUs) | Step mean | Tokens per episode | Reward |
|---|---|---|---|---|
| 1 base | 1.21 | 39.6 s | 868 | 0.15 |
| 2 head | 1.86 | 25.9 s | 1,750 | 0.54 |
| 3 head | 1.64 | 29.3 s | 2,346 | 0.44 |
| 4 base | 1.83 | 26.3 s | 1,732 | 0.29 |
| 5 base | 1.61 | 29.9 s | 2,488 | 0.55 |
| 6 head | 1.93 | 24.9 s | 1,682 | 0.55 |

- Kit verdict: noise margin 50%, all four checks pass.
- Steps stay within 19 to 34 s inside a launch (52 to 647 s without the caps).
- Launch 1's policy collapsed (3.9 turns, reward 0.15) and the others drifted to different episode lengths: 5e-6 moves
  the policy inside ten steps. The Gemma recipe uses 2e-7; the benchmark configs now do too.
- Halo has no seed for rollout sampling, so identical launches never generate identical episodes.
- Small-model timing does not transfer to Gemma: in the team's earlier runs the bottleneck flipped between a small
  model and the 31B, and again with the GPU split.

**Precedent, the team's earlier Gemma 31B runs** (own stack, LoRA): prefix-tree packing trained 3.6x the tokens per
update in the same update time, with log-probs equal to one forward per call to 1e-9 in float64.

## Pre-registered layouts (fixed before any timing)

- **L1:** the recipe split: 4 trainer GPUs (`ep1`, ZeRO-3), 2 vLLM servers on the other 4.
- **L2:** trainer-lean: the fewest trainer GPUs that fit Gemma's full fine-tune with its activations, judged on memory
  alone, servers on the rest.
- Both are measured and reported. Neither is picked after seeing which one wins.

## Track A: measurement

| # | Work | Status |
|---|---|---|
| 0 | `base_commit` holds the kit; the competition GitHub App is installed | Done |
| A1 | Workload readiness: pinned model and dataset revisions, fetched anonymously; the same config on both sides | Done for math and coding |
| A2 | Harness outside the kit: base and head in counterbalanced order, fresh server per launch, offline after one fetch, imported file and commit logged per launch, each launch scored by the base's `rl_metrics.py` and judged by the base's `judge_rl_point` | Done on HF Jobs (`scripts/benchmarks/async_rl/`); replay-fixture capture and per-round timestamps not built |
| A2b | A/A on the coding workload, Qwen3-4B, learning rate 2e-7 | One-launch smoke test running |
| A3 | Gate 0: Gemma A/A from an empty cache on a Docker host, 2+2 launches inside 30 minutes, at L1 and L2. Record the noise margin, turns per episode and the reusable-prefix share. Capture a Gemma replay fixture | Not started |
| A4 | Gate 1: is the trainer on the critical path, and which part; how many tokens are reusable. The projected gain must exceed the A/A margin | Not started |

## Track B: tree-packed rounds

| # | Work | Status |
|---|---|---|
| B1 | RL-round trees on Qwen3 (a family tree attention admits): built from per-turn engine prompt and completion IDs; only identical causal histories shared; every target keeps its parent state, behaviour log-prob, mask, advantage and denominator; no-grad recompute and loss forward both covered; unsupported modes refused loudly; behind a `HALO_` switch. Push the first working commit immediately | Not started |
| B2 | Gemma tree path: sliding layers on Flex with non-contiguous ancestor keys, global 512-wide layers within or beside the saved-score budget (`halo/models/attention/sdpa_flex_sliding.py`, `agent-docs/models/gemma4.md:86-100`); Halo's family admission tests | Not started |
| B3 | Update seconds on the replay fixtures, base vs tree, at the micro-batch shapes of L1 and L2 | Not started |

Every build: a CPU test that fails when the behaviour breaks, the replay parity test, `ruff`,
`pytest -m cpu tests/cpu/conventions`, a doc update, loud failures, and a check of the other families on the code path.

## What gets submitted (decided at A4)

- **Tree packing**, if model scoring or the update is on the critical path at the pre-registered layouts, the reusable
  share is large, B1 and B2 pass parity, and the projected gain exceeds the A/A margin.
- **Otherwise** what the Gate 1 table supports. Tree packing still ships only if it slows no measured point.

| Critical path shows | Build |
|---|---|
| Model scoring or update on the critical path, large reusable prefix | Tree-packed rounds |
| Trainer on the critical path, serial CPU build after acquisition | Incremental build: per-episode rows produced as results arrive, reassembled by original index |
| A queue exists while eligible servers idle | Longest-predicted-first dispatch; group membership, server affinity and result order preserved |
| Generation alone holds the step | No exact trainer-side lever: change the workload or the track |

Ruled out: the streaming update (never faster than prefetch: it cannot finish before the last episode nor start before
the first group), straggler drain, head-only server changes, moving GPUs between roles mid-run.

## Final measurement and submission

| # | Work |
|---|---|
| F1 | On the Docker host: 3+3 counterbalanced, same seed and data, fresh output directories, every repeat reported; then `run.command` from fresh clones on base and head |
| F2 | Manifest, `competition/SUBMISSION.md`, writeup on an HF Space, trajectories scrubbed (`trufflehog`), `builds_on`, `partner_tracks`. `final_review: true` and the public push only on the participant's word |

## Benchmark config

Model, parallelism and loss keys from `examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-code-contests-full-ep1.yaml`.

| Key | Gemma recipe | Benchmark | Why |
|---|---|---|---|
| `dataset` | placeholder `your-org/...` | `4yk/code-contests-codeforces-verifiable-rl:r1500-2600` | Public, token-free |
| Audit judge (`rewards`) | OpenRouter | Removed; `source: environment` only | The rerun has no tokens |
| `max_turns`, `rollout_max_tokens`, `rollout_max_episode_tokens`, `gradient_accumulation_steps`, `max_steps` | 16, 30000, 131072, 24, 300 | Set at Gate 0 | Rerun budget; the episode cap bounds stragglers |
| `learning_rate` | 2e-7 | 2e-7 | A moving policy makes identical launches diverge |
| `eval_on_start`, `eval_strategy`, `save_steps` | On | Off | The scorer refuses eval values |
| `report_to` | wandb | `[tensorboard]` | The scorer reads local event files |
| `enable_prefetch` | true | true | Halo's overlap is part of the base |
| Sandbox backend | recipe default | `HALO_SANDBOX_BACKEND` unset (`local`) | No token, no container rights |

Development configs: `scripts/benchmarks/async_rl/configs/`.

## Fallback order

1. `opt-hf`: a single-node Qwen environmental benchmark on the same workload.
2. `opt-gpt-oss` (`gpt-oss-20b-online-grpo-ep2`), only for a change that hits its one-server online path.

## Credits

| Credit | Use | Spent |
|---|---|---|
| HF $150 | Qwen development, two jobs per comparison at $15/h | About $32 |
| Modal $460 | Trainer-only Gemma work and hosted sandboxes | $0 |
| Baseten $400 | Hosted sandboxes | $0 |
| NVIDIA Brev $100 per participant | Docker host for Gate 0 and the scored runs | Not redeemed |
