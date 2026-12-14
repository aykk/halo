# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): none. No row covers Gemma 4 async RL; this is a benchmark of our own.
- Best-use tracks: modal
- Team lead: @aykk
- Branch of the public fork that holds the final code: submission

## What changed and why

The base's steady step takes 107 s on one node of 8 H200 and is bound by its update. Ours takes 9.7 to 10.9 s and is
bound by generation. Three groups of change get it there.

**Trainer** (switched on by `HALO_` variables in `run.command`; the base ignores those it does not read). Gemma 4
enters Halo's packed micro-batches: bins of 131,072 tokens, a 2,048-token slot left out of activation checkpointing,
and prefix-tree packing, so a group's shared prompt is computed once. The no-grad and loss passes run as one fused bin,
and rows with no loss token are skipped. On Hopper the packed attention runs on FlashAttention 3's varlen kernel and a
CUDA head-dim-512 kernel. Gemma 4's norms, RoPE and GeGLU run fused, the head's log-probs come straight from the hidden
states, and the MoE token gather is one kernel (`halo/kernels/`, `halo/models/attention/`,
`halo/models/families/gemma4.py`, `halo/trainers/grpo/`).

**Rollouts and weight push.** The next round is submitted early, a group's episodes go to one server for prefix-cache
hits, grading runs 8 tests at once, and each distinct dataset row is decoded once. Each rank compares its own FSDP2
shard with what the servers hold and sends only the changed elements over vLLM 0.32's `sparse_nccl` transfer
(`halo/trainers/grpo/rollout/sparse_push.py`, `halo/weight_sync/sparse_delta.py`): 0.43 s a push against the base's 1.89
s.

**Servers, ours only.** Start-time patches load as a vLLM reasoning-parser plugin from `docker/vllm/start_patches/`:
Hopper decode kernels for attention, MoE, dense GEMM and the vocabulary head, full CUDA graphs on speculative verify
batches, and an applier for sparse updates. MTP speculative decoding drafts 3 tokens with Google's public Gemma 4
assistant model. Async scheduling is on.

## Result

10.813x samples per second per GPU: 0.112267 on the base, 1.213936 on ours (medians; per launch, base 0.112267, 0.112774
and 0.112038, ours 1.213936, 1.102527 and 1.235132). One node of 8 H200 on Modal, trainer on GPUs 0-3, two vLLM 0.32.0
servers at tensor-parallel 2 on GPUs 4-7. Config `gemma4-26b-codeforces-rerun.yaml`: 96 episodes a step, 8 steps,
3,072-token episodes, prefetch depth 2, seed 42. One job, order head base base head head base, fresh servers before
every launch, steps 5 to 8 scored by the base commit's `rl_metrics.py`. The base kit's `judge_rl_point`, at its own
floor of 3 repeats, puts the noise margin at 4.4%, and the workload, reward, logprob-gap and generation-length checks
pass. An earlier 2+2 job on the same commit, judged with the floor at 2, measured 9.634x. Logs, traces and both
verdicts: [wave18 on Hugging Face](https://huggingface.co/datasets/42dotzip/halo-async-rl-artifacts/tree/main/wave18).

## How to reproduce

One node of 8 H200, each side in fresh containers (the `fa4` patch rewrites a file of the installed vLLM). Pre-fetch
`google/gemma-4-26B-A4B-it` (revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`), `google/gemma-4-26B-A4B-it-assistant`
(ours only; we ran revision `6e5aaaf4c42b98394530b8fda2e95cadd65c151c`) and `4yk/code-contests-codeforces-verifiable-rl`.
The base commit has no `scripts/benchmarks/async_rl/`: copy `scripts/benchmarks/async_rl/configs/gemma4-26b-codeforces-rerun.yaml`
from this branch to the same path in the base checkout, as the judged run did.

Two servers in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, from the measured checkout's root. On the base,
the block marked "ours only" is left out:

```bash
set -f   # the json flags below hold glob characters
BACKEND=nccl PATCHES= HEAD_FLAGS=
# ours only, from here
BACKEND=sparse_nccl
PATCHES="HALO_START_PATCHES=fa4,vocab,vocab_tp,gemm,attn,layer,specgraph,sparse"
HEAD_FLAGS="--reasoning-parser-plugin $PWD/docker/vllm/start_patches/halo_start_plugin.py --async-scheduling \
  --api-server-count 4 --max-num-seqs 128 \
  --compilation-config {\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"cudagraph_capture_sizes\":[1,2,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,96,104,112,120,128,144,160,176,192,208,224,240,256,272,288,304,320,336,352,368,384,416,448,480,512,640,768,1024,1280,1536,2048]} \
  --speculative-config {\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":3}"
# ours only, to here
for i in 0 1; do
  env $PATCHES CUDA_VISIBLE_DEVICES=$((4 + 2 * i)),$((5 + 2 * i)) VLLM_USE_V2_MODEL_RUNNER=1 \
  VLLM_ENFORCE_STRICT_TOOL_CALLING=0 VLLM_SERVER_DEV_MODE=1 NCCL_P2P_LEVEL=NVL vllm serve google/gemma-4-26B-A4B-it \
    --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --dtype auto --tensor-parallel-size 2 --port $((8000 + i)) \
    --weight-transfer-config "{\"backend\":\"$BACKEND\"}" --return-tokens-as-token-ids \
    --logprobs-mode processed_logprobs --enable-prefix-caching --moe-backend triton --gpu-memory-utilization 0.85 \
    --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
    --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja $HEAD_FLAGS &
done
```

vLLM logs and goes on when a plugin fails to load: a patched server prints `HALO_START_PATCH` lines on stderr, and one
without them runs stock. A patched server's first start takes 424 s to healthy against the base's 317 s.

Then the trainer in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on GPUs 0-3, from the checkout's root:
`run.command` in `competition/submission.yaml`, the same on both sides. A launch takes about 1,090 to 1,120 s on the base
and 280 to 290 s warm (550 s cold) on ours, server start excluded. Score each launch from the base checkout:

```bash
python scripts/benchmarks/reference/rl_metrics.py grpo-environmental /tmp/halo-rerun \
  --config scripts/benchmarks/async_rl/configs/gemma4-26b-codeforces-rerun.yaml --gpus 8 \
  --log /tmp/halo-rerun.log --tree <measured checkout> --from-step 5 --out <launch>.json
```

## What it builds on

- FlashAttention 3: its varlen kernel runs the packed causal and sliding attention on Hopper.
- FlashAttention 4 as bundled in vLLM 0.32.0: the `fa4` start patch changes the tiling of its Hopper forward kernel.
- vLLM 0.32.0: MTP speculative decoding, the `sparse_nccl` weight transfer engine, async scheduling.
- Google's `google/gemma-4-26B-A4B-it-assistant`: the MTP drafter.
- Milakov and Gimelshein, "Online normalizer calculation for softmax" (arXiv:1805.02867): the single-pass softmax of the
  head log-prob kernel.

## Limits

- One model, one config and one node of 8 H200 measured, 8 steps a launch. A longer run's memory is not shown (peak
  about 118 of 144 GB on the worst trainer rank).
- Our step is bound by generation, so the gain moves with the servers' speed.
- The server patches target Hopper, Gemma 4's text path and the vLLM 0.32.0 image. MTP needs the public drafter.
- The per-shard sparse push covers FSDP2 Shard(0) with expert parallel size 1, fused experts and no PEFT or fp8, and
  keeps a full copy of each rank's shard (about 12 GiB at 4 ranks). Outside that scope it refuses on every rank and
  the dense push runs.
- Rounds that can carry images are refused under packing for Gemma 4.
- The trainer's attention and log-prob kernels run on Hopper only; elsewhere the model keeps Halo's existing paths.

## Acknowledgment

- Rules read and accepted by: @aykk, 2026-12-02
