# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): none. No row covers Gemma 4 async RL; this is a benchmark of our own.
- Best-use tracks: modal
- Team lead: @aykk
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Halo's on-policy GRPO trainers can pack a round's rows into bins of up to a token budget and run one backbone call
per bin (`packed_microbatch_tokens`). They refused Gemma 4, whose attention builds a dense mask. Gemma 4's mask keeps
every query of a flattened row inside its own document, so a family-spec flag admits it
(`halo/models/moe/family_specs.py`, `halo/trainers/grpo/rounds/`), held by a packed-row test.
`HALO_PACKED_MICROBATCH_TOKENS` offers a budget to a config that declares none. The trainer takes it where every
packing refusal passes and otherwise stays per row, as the base runs, so the base commit runs per row and ours
packed under one command. Rows with no loss token leave the loss bins and stay in the scoring passes
(`halo/trainers/grpo/environmental/step_batch.py`).

On Hopper the packed backbone runs its causal and sliding attention on FlashAttention 3's varlen kernel, with document
boundaries read off the mask. Its head-dim-512 global layers run on a native CUDA kernel compiled at model load
(`halo/models/attention/sdpa_flex_sliding.py`, `hopper_d512_attention.py`). Gemma 4's RMSNorms, QK/V-norm with RoPE,
sandwich norms, router pre-norm and GeGLU run fused (`halo/kernels/gemma4_norms.py`, `halo/models/families/gemma4.py`;
`HALO_GEMMA4_KERNELS=0` leaves them stock). The head's log-probs come straight from the hidden states, never
materializing the logits (`halo/kernels/head_logprobs.py`), and the MoE token gather is one kernel
(`halo/kernels/moe_permute.py`).

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

One node of 8 H200. Two rollout servers in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, tensor-parallel 2,
on GPUs 4 to 7:

```bash
for i in 0 1; do
  CUDA_VISIBLE_DEVICES=$((4 + 2 * i)),$((5 + 2 * i)) VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  VLLM_SERVER_DEV_MODE=1 NCCL_P2P_LEVEL=NVL vllm serve google/gemma-4-26B-A4B-it \
    --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --dtype auto --tensor-parallel-size 2 --port $((8000 + i)) \
    --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
    --enable-prefix-caching --moe-backend triton --gpu-memory-utilization 0.85 --enable-auto-tool-choice \
    --tool-call-parser gemma4 --reasoning-parser gemma4 \
    --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja &
done
```

Then the trainer in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, on GPUs 0 to 3, from the checkout's root
(`run.command`):

```bash
HALO_PACKED_MICROBATCH_TOKENS=16384 CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \
  scripts/training/grpo/environmental.py scripts/benchmarks/async_rl/configs/gemma4-26b-codeforces-rerun.yaml \
  --output_dir=/tmp/halo-rerun
```

The base commit ignores `HALO_PACKED_MICROBATCH_TOKENS`. The base commit's scorer scores both sides' launches:
`python scripts/benchmarks/reference/rl_metrics.py grpo-environmental /tmp/halo-rerun --config <config> --gpus 8
--from-step 2 --out <result.json>`, run from the base checkout with `--tree` naming the measured checkout.

## What it builds on

- Halo's own packed micro-batches, which the base commit runs for families on varlen attention. This submission
  admits Gemma 4 to them.
- FlashAttention 3: its varlen kernel runs the packed causal and sliding attention on Hopper.
- The single-pass softmax of the head log-prob kernel follows Milakov and Gimelshein, "Online normalizer calculation
  for softmax" (arXiv:1805.02867).

## Limits

- One model, one config and one node measured. No other family was measured with these changes.
- Generation bounds our step, so the gain moves with the rollout servers' speed.
- Rounds that can carry images are refused under packing for Gemma 4: the mask is held on text rows alone.
- The packed attention kernels run on Hopper only; elsewhere the model keeps Halo's existing attention.
- The head log-prob kernel runs on Hopper for a bf16 head with one target a row and no bias, logit scale or LoRA;
  other heads keep the chunked path. Its parity was measured on Gemma 4's softcapped head on an H200 only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @aykk, 2026-12-02
