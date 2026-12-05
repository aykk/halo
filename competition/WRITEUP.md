# Packed rounds for Gemma 4 in async GRPO

<!-- Facts for the public writeup, drawn from competition/PLAN.md on branch `work` and the logs it names. aykk and
Ted put them in their own words before publishing. Every number says where it was measured. Lines marked OPEN are
not settled. -->

Team lead: @aykk. Team: @aykk, @Ungter. Track `opt-gemma`, category `async-rl`, measured on H200.

## What changed and why

Halo's environmental GRPO trainer runs each row of a training round as its own backbone call, three times: the loss
forward, its checkpoint recompute and the no-grad recompute. Halo can pack a round's rows into bins of up to a token
budget and run one flattened call per bin (`packed_microbatch_tokens`), but it refused Gemma 4, whose attention builds
a dense mask and reads no document boundaries off a varlen kernel.

Three changes: 10 files and 220 added lines under `halo/`, and 21 in the entry script. The judged comparison below ran
the first two, 8 files and 97 added lines. The third came after it and was never judged.

1. Gemma 4 packs. Its forward hands the restarting `position_ids` of a flattened row to the mask builders, and the
   mask keeps every query inside its own document. A family-spec flag (`mask_isolates_packed_rows`) admits it on
   `sdpa` and `sdpa_flex_sliding`; rounds that can carry images are refused; the warm-up adds a call at the budget.
   `HALO_PACKED_MICROBATCH_TOKENS` gives the budget to a config that sets none, so one command runs per row on the
   base commit and packed on ours.
2. Rows with no loss token leave the loss bins. Such a row adds nothing to the loss or its gradient. The scoring
   passes keep every row, since the importance-sampling metrics read them all.
3. The environment actors start while the model loads. The entry script starts each rank's Ray actors right after
   the process group, and the trainer adopts the pool it would have built.

## Workload

- Model `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, full fine-tune.
- 8 H200 on one node: the trainer on 4 (FSDP2), two vLLM servers at tensor-parallel 2 on the other 4, the split of
  Halo's recipe `examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-code-contests-full-ep1.yaml`.
- Config `scripts/benchmarks/async_rl/configs/gemma4-26b-codeforces-rerun.yaml`, sized so four launches fit the
  rerun: 1,024 tokens a turn, 3,072 an episode, 5 turns, 64 episodes a step, 2 steps, seed 42, no eval. Its model,
  parallelism, environment and loss keys are the recipe's. The recipe itself runs 30,000 tokens a turn, 131,072 an
  episode, 16 turns and 96 episodes a step.
- Dataset `4yk/code-contests-codeforces-verifiable-rl`, config `r1500-2600`, built by Halo's own
  `prepare_code_dataset.py` at the base commit from `open-r1/codeforces` (`hf_jobs/build_dataset.sh`). Not FineWeb:
  the category is RL on an environment, and Halo's Gemma recipe trains on code contests.
- Both sides run with `HALO_PACKED_MICROBATCH_TOKENS=16384`. The base ignores a variable it does not read.
- Scored by the base commit's own kit on both sides: `rl_metrics.py grpo-environmental` reads samples per second per
  GPU from step 2, and `judge_rl_point` judges the gain against the noise between launches and checks the workload,
  reward, generation length and the trainer-engine log-prob gap.

## Result

Measured on Modal, 8 H200 in one container, Dec 4, three launches a side in the order base head head base base head,
changes 1 and 2 against the base. Plan row D4, log `judged-modal/`.

| | Launch 1 | Launch 2 | Launch 3 |
|---|---|---|---|
| Base, samples/s per GPU | 0.110 | 0.113 | 0.113 |
| Ours, samples/s per GPU | 0.289 | 0.283 | 0.268 |
| Base, step 2 in seconds | 70.8 | 68.8 | 69.1 |
| Ours, step 2 in seconds | 25.8 | 26.2 | 27.9 |

Gain 2.507x, outside the noise margin of 9.4%. All four checks passed: workload, reward median -0.644 (lowest allowed
-0.703), log-prob gap 0.00118 (highest allowed 0.00131), generation length 3,014 (lowest allowed 2,810).

What the number is: one interval after the first step, per launch. It is not job wall time, not sustained throughput
and not a reward curve. The step rows are the trainer's own step time; the scorer reads the interval between step
events, about 2 s longer.

Other measurements, none judged, by their row in `competition/PLAN.md`:

- A3b, change 1 at twice these token caps and 96 episodes a step, on two machines with a weight push of 23 to 26 s,
  one launch a side. 1.60x.
- The rehearsal, change 1 at these token caps and 96 episodes a step on one node, two launches a side, read at step
  3. 2.97x.
- D2, change 2 alone, one step a launch on HF Jobs. The update took 22.8 and 26.1 s against 30.5 and 32.0 s with
  packing only. The step did not move, because generation sets it.
- D9b, change 3, one cold launch on Modal. Training start to first prefetch took 6 s against 66 s, and the launch
  316 s against 364 s.
- D9a, where our step goes, two launches. 5.1 and 6.9 s waiting on generation, 4.1 and 3.2 s loss forward, 12.9 and
  10.0 s backward micro-steps, 4.7 and 5.0 s re-scoring. These add up to the trainer's step time. The weight push,
  1.8 and 1.7 s, falls outside it and inside the scorer's interval. The base's second step did not wait on
  generation.

Tried and dropped, each with its log:

- D7, one server at tensor-parallel 4. It did not start in the one-node harness, 3 times of 3.
- D3, four servers at tensor-parallel 1. Episodes took 35.2 to 36.5 s against 31.0 to 34.4 s.
- D9b and D9d, the trainer and its prestarted actors started beside the servers. It crashed 2 of 3 cold starts.
- D10, Gemma 4's draft model for speculative decoding. 1.165x over the mean plain round and 1.04x over the warm one,
  with the two plain rounds 27% apart, and up to 140 s more per server start.
- D11, servers on their own CPU cores under a synthetic load. Inconclusive by its terms: the load took decode to
  0.943 of the unloaded rounds, and pinning recovered nothing.
- D12, cheaper log-probs. On one probe the rollouts' request fields cost 7.8% of one server's decode throughput. No
  patch written.
- D9d and D9e, a CUDA-graph cap of 32 with `--skip-mm-profiling` on the servers. Together they took 81 s off the part
  of a cold server start after the weights load and 47 s off a warm one, measured once each, and the whole start
  did not get shorter in those runs. The scorer's step interval was 29.0 to 30.6 s with them against 27.0 to 29.9 s
  without.

## How to reproduce

OPEN: `run.command` waits on the organizers' answer about server start and the 30-minute rerun. The harness is
`scripts/benchmarks/async_rl/` (`hf_jobs/modal_aa.py`, `job/one_node.sh`, `job/aa.sh`).

## Limits

- The judged comparison is one model, one config, one node. No other family was measured with these changes.
- The gain is on a step that generation bounds on our side: a faster server would widen it, a slower one narrow it.
- At the benchmark's token caps the model solves nothing. In the judged run 98 to 100% of episodes ended at a cap, the
  solve rate was 0 and every group failed. 88 to 93% of rows were negative-only, and 35 to 59% of those still reached
  the loss, so 36 to 61% of all rows carried no loss token, a lower bound. Change 2's saving rests on that share. The
  caps were set before change 2 existed.
- The gain moves with the workload's size. The two other sizes read, neither judged, are in the list above.
- The rerun's 2 + 2 launches with fresh servers took 32.6 min with the trainer started beside the servers, the
  container's own start of about a minute left out. With the servers started first they are estimated, not measured,
  at 35.5 to 36 min, against 30. Plan rows D9a and D9e.
- The judged comparison ran in one container holding both images' files. Earlier profiles ran as two HF jobs, one per
  image. Nothing ran through `docker-compose.vllm.yml`.

## What it builds on

- Halo's packed micro-batches, already in Halo for families on varlen attention. Change 1 admits one more family.
- Third-party: `google/gemma-4-26B-A4B-it`, `open-r1/codeforces`, vLLM 0.32.0 inside Halo's public images
  `halo:hopper-1.3.0` and `halo:vllm-0.32.0-1.3.0`.

## Platforms used

- Modal: every Gemma comparison from Dec 4 on, in one container of 8 H200 (`hf_jobs/modal_aa.py`), and the server
  screens on 2 H200 (`hf_jobs/modal_spec_bench.py`). $178.21 metered by Dec 5.
- Hugging Face Jobs: the Qwen3-4B development runs, the CPU and GPU test gates, and the Gemma profiles and rehearsal
  on `h200x4` and `h200x8`, before the move to Modal. About $147 of 150 credits (estimate from balances read).
- Hugging Face Hub: the dataset above.
- OPEN, for the manifest: `agents` (Claude Code on one side; Empryo with Claude Mythos 5.2 and GPT 6.2 Astra on the
  other, by that side's own account), `builds_on`, `run.gpus`, `final_review`, and the second acknowledgment line in
  `competition/SUBMISSION.md`.
