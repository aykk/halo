# Packed rounds and fused Hopper kernels for Gemma 4 in async GRPO

<!-- Facts for the public writeup, drawn from competition/PLAN.md, competition/HANDOFF.md and
competition/HILLCLIMB_LOG.md on branches `work` and `gemma-wave4-slim` and the logs they name. aykk and Ted put them in their own words before
publishing. Every number says where it was measured. Lines marked OPEN are not settled. -->

Team lead: @aykk. Team: @aykk, @Ungter. Track `opt-gemma`, category `async-rl`, measured on H200.

## What changed and why

Halo's environmental GRPO trainer runs each row of a training round as its own backbone call, three times: the loss
forward, its checkpoint recompute and the no-grad recompute. Halo can pack a round's rows into bins of up to a token
budget and run one flattened call per bin (`packed_microbatch_tokens`), but it refused Gemma 4, whose attention builds
a dense mask and reads no document boundaries off a varlen kernel.

The head on `gemma-wave4-slim` changes 26 files under `halo/` and `scripts/training` (4,980 lines added, 100 removed)
against the base commit. The judged comparison below ran changes 1 and 2 at an earlier commit; nothing after it has
been judged.

1. Gemma 4 packs. Its forward hands the restarting `position_ids` of a flattened row to the mask builders, and the
   mask keeps every query inside its own document. A family-spec flag (`mask_isolates_packed_rows`) admits it on
   `sdpa` and `sdpa_flex_sliding`; rounds that can carry images are refused; the warm-up adds a call at the budget.
   `HALO_PACKED_MICROBATCH_TOKENS` offers the budget to a config that declares none, and the trainer takes it only
   where every packing refusal passes (`30035a38`, after the judged run): the kit's own online GRPO rows set
   `per_device_train_batch_size: 4`, which packing refuses, and the earlier version raised there instead of running
   per row.
2. Rows with no loss token leave the loss bins. Such a row adds nothing to the loss or its gradient. The scoring
   passes keep every row, since the importance-sampling metrics read them all.
3. Hopper kernels for the trainer, on by default, added Dec 7 and 8 from `6cf49a51` through Wave 9's `310b2603`:
   - packed causal and sliding attention on FlashAttention 3's varlen kernel, its document boundaries read off the
     mask in O(N), and the head-dim-512 global layers on a native TMA and WGMMA CUDA kernel that
     `torch.utils.cpp_extension` compiles at model load;
   - fused RMSNorm, QK/V-norm with RoPE, sandwich norms with the residual and `layer_scalar`, router pre-norm and
     top-k, and GeGLU for Gemma 4, in Triton and CUDA, which `HALO_GEMMA4_KERNELS=0` turns off;
   - head log-probs straight from the hidden states, never materializing the logits;
   - one kernel for the MoE token gather.
4. OPEN, proposed for dropping from the scored fork: the environment actors start while the model loads. It only
   shortened start-up, which falls before the scorer's interval.
5. OPEN, whether to keep: two trainer changes behind variables, off when unset and not run on a GPU.
   `HALO_UNCHECKPOINTED_BIN_TOKENS` skips activation checkpointing on packed bins up to a size;
   `HALO_EARLY_ROUND_SCORING` scores a prefetched round's finished episodes during the wait.
6. OPEN, whether it may count: a start-time patch bundle for the rollout servers (`docker/vllm/start_patches/`,
   loaded through `--reasoning-parser-plugin` on the public server image), with exact-math decode kernels for the
   experts, dense MLP and GEMMs, attention, lm_head and sampler, and flash-attention#198's split-KV fix. Rule 2 of
   `PLAN.md` reads the compose as running the public image with no Halo code mounted; the Discord FAQ allows patches
   applied at start. Undecided: symmetric patched servers on both sides, or stock servers for the headline with
   patched numbers reported beside it.

## Workload

- Model `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, full fine-tune.
- 8 H200 on one node: the trainer on 4 (FSDP2), two vLLM servers at tensor-parallel 2 on the other 4, the split of
  Halo's recipe `examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-code-contests-full-ep1.yaml`.
- Config `scripts/benchmarks/async_rl/configs/gemma4-26b-codeforces-rerun.yaml`, sized for the rerun's 30
  minutes: 1,024 tokens a turn, 3,072 an episode, 5 turns, 64 episodes a step, 2 steps, seed 42, no eval. Its model,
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

Measured Dec 6 and 7 on parts of the step, on one or two H200, none judged and none end to end (`HILLCLIMB_LOG.md`
sections 2 and 3, plan rows D6, D14, D15):

- Trainer kernels (change 3), six Gemma 4 layers on one 16,384-token packed bin of 8 documents: 420.1 ms to 217.0 ms
  (1.936x) and peak memory 78.87 to 60.48 GiB without activation checkpointing; 536.4 ms to 285.0 ms (1.882x) with
  it. Loss against stock bf16 on a 2,048-token packed batch: 1.43e-5 apart, smallest gradient cosine 0.999409.
- Head log-probs alone, 8,192 rows over the 262,144-token vocabulary with Gemma's softcap of 30: scoring 27.10 to
  21.80 ms (1.24x), forward and backward 103.34 to 90.92 ms (1.14x), peak 10.28 to 7.76 GiB, log-probs at most
  2.86e-6 from the previous kernel. On CPU through Triton's interpreter, with and without softcap and on ragged
  vocabulary tiles, log-probs sit within 3.8e-6 of the previous kernel and gradients at bf16 precision.
- MoE token gather alone, 30 layers of one bin: 17.81 to 13.51 ms (1.32x), bit-identical.
- Rollout server with the start-time bundle (item 6), one server at tensor-parallel 2, decode tokens per second against
  stock in the same job, every parity gate passed: at 32 sequences 5,195.0 against 3,769.7 (1.378x) with
  `--async-scheduling` and 5,146.7 (1.365x) without; at 64 sequences 7,559.4 against 5,609.1 (1.348x) with it, and
  without it 7,638.4 (1.362x) in the second of two rounds and 6,287.5 (1.121x) in the first, which stalled 3.69 s on
  kernels compiling mid-round. flash-attention#198's fix alone, Dec 6: 1.046x.
- D6, `prefetch_depth: 2`, head only, 8 steps, servers and trainer in two jobs: steps 5 to 8 took 62.1 s against
  53.1 s at depth 1, and the two job pairs' weight pushes differed by 10.6 s; at equal pushes it is about 1.03x. Not
  measured on one node, where the push takes about 2 s.
- OPEN, not yet written up: Waves 4 to 9 on `gemma-wave4-slim`, Dec 7 and 8, replaced the trainer kernels measured
  above and the server bundle's kernels; `HILLCLIMB_LOG.md` sections 7 to 12 hold them. Ted's Wave 9 numbers, none
  judged and none end to end: six layers with activation checkpointing 2.482x at 185.41 ms; one server with
  `--async-scheduling` at 32 sequences 5,464.8 decode tokens per second, 1.4629x; without it at 64 sequences 7,912.4,
  1.4204x.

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

The server lines and the trainer's launch line are in `competition/SUBMISSION.md`; the trainer line is `run.command`.
The organizers answered the budget question (Dec 6): the rerun runs the command once a side, with launch time left out
of its 30 minutes where possible. Our two launches spend about 4.4 min in steps (plan row D9a), and 18.4 to about 20
min with one cold and one warm start-up counted. The harness is `scripts/benchmarks/async_rl/` (`hf_jobs/modal_aa.py`,
`job/one_node.sh`, `job/aa.sh`).

OPEN:
- The step count and depth. The scorer's default window starts at step 3 and refuses a window past the last step, so
  the 2-step config scores only with `--from-step 2`; `--max_steps=4` puts the default window on steps 3 and 4.
  `prefetch_depth: 2` shows only from step 5 of 8 or more.
- At `prefetch_depth: 2` the 96-episode config (`gemma4-26b-codeforces-short-pd2.yaml`) puts up to 96 sequences on
  an engine, past the 64 every server patch handles; the 64-episode rerun config stays within it.
- How the judges run our config on the base side, which does not hold `scripts/benchmarks/async_rl/configs/`.
- The command has not run from a fresh clone on either side.

## Limits

- The judged comparison is one model, one config, one node. No other family was measured with these changes.
- The gain is on a step that generation bounds on our side: a faster server would widen it, a slower one narrow it.
- At the benchmark's token caps the model solves nothing. In the judged run 98 to 100% of episodes ended at a cap, the
  solve rate was 0 and every group failed. 88 to 93% of rows were negative-only, and 35 to 59% of those still reached
  the loss, so 36 to 61% of all rows carried no loss token, a lower bound. Change 2's saving rests on that share. The
  caps were set before change 2 existed.
- The gain moves with the workload's size. The two other sizes read, neither judged, are in the list above.
- The judged comparison ran in one container holding both images' files. Earlier profiles ran as two HF jobs, one per
  image. Nothing ran through `docker-compose.vllm.yml`.
- The packed attention kernels run on Hopper only. The head log-prob kernel runs on Hopper for a bf16 head with one
  target a row and no bias, logit scale or LoRA; it was measured on an H200 on Gemma 4's softcapped head only.

## What it builds on

- Halo's packed micro-batches, already in Halo for families on varlen attention. Change 1 admits one more family.
- FlashAttention 3's varlen kernel, for the packed attention of change 3.
- Milakov and Gimelshein, "Online normalizer calculation for softmax" (arXiv:1805.02867), for the head log-prob
  kernel's single-pass softmax.
- OPEN, with item 6: vLLM 0.32.0's own kernels, whose math the server patches reimplement (`fused_moe_kernel`,
  `moe_align_block_size`, `gelu_tanh_and_mul`, `moe_sum`, the V2 sampler's `gumbel_sample` and log-prob kernels), and
  flash-attention#198 (vLLM #59362). The kernel files the final bundle loads (`p9*`, `p10*`, `gemma4_decode_*`,
  `qkv_norm_rope_cache.py`) declare no sources.
- Third-party: `google/gemma-4-26B-A4B-it`, `open-r1/codeforces`, vLLM 0.32.0 inside Halo's public images
  `halo:hopper-1.3.0` and `halo:vllm-0.32.0-1.3.0`.

## Platforms used

- Modal: every Gemma comparison from Dec 4 on, in one container of 8 H200 (`hf_jobs/modal_aa.py`), and the server
  screens on 2 H200 (`hf_jobs/modal_spec_bench.py`). $177.71 metered by Dec 6, 20:30 ET (`modal billing summary`).
  On Dec 7 the kernel rounds, trainer kernel benchmarks and server comparisons of passes 5 to 8, about $22 to $25 by
  Ted's estimate.
- Hugging Face Jobs: the Qwen3-4B development runs, the CPU and GPU test gates, and the Gemma profiles and rehearsal
  on `h200x4` and `h200x8`, before the move to Modal, about $147 of one account's 150 credits (estimate from balances
  read); then, on a second account, the kernel rounds of passes 1 to 4, the server comparisons of Dec 6 and 7 and D6,
  about $60 by Ted's estimate.
- Hugging Face Hub: the dataset above, and the logs in `42dotzip/halo-async-rl-artifacts`.
- OPEN, for the manifest: confirm `agents` (drafted from the records: Claude Code on Claude Fable 5.2 and Claude Opus
  5.5 on one side; Empryo on Claude Opus 5.5, Claude Mythos 5.2 and GPT 6.2 Astra on the other; Gemini neon for the
  packing plan) and `builds_on`, `final_review`, `optimization.post`, and the second acknowledgment line in
  `competition/SUBMISSION.md`.
