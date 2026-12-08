"""TP-shard-local fused post-lm_head sampling patch of halo_start_patches (S4).

Patches GPUModelRunner.sample to bypass the full-vocab bf16 NCCL AllGather, 3-kernel softcap,
33 MB fp32 copy, temperature scaling, and 2-kernel thinking-budget pass by running p9v_tp_fused
directly on each TP rank's local bf16 lm_head output [M, V_local], exchanging only a 1 KB
[M, 8] fp32 shard summary via NVLink P2P custom_all_gather and a 128 B [pad_m] fp32 rank sum
via NVLink P2P all-reduce. Bit-exact (0/65,536 bf16 softcap diffs, 0 ids/ranks diffs, <3e-6 gap).
"""

from __future__ import annotations

import math

import halo_start_patches
import numpy as np
import p9lm_head
import p9v_tp_fused
import torch

_COLD_SCAN_BLOCK = 1024
GAP_TOLERANCE = 2e-5
SHADOW_FIRST, SHADOW_EVERY, SHADOW_REPORT = 300, 10, 100
STATE: dict = {"fused": 0, "stock": 0}
SHADOW: dict = {
    "checks": 0,
    "ids_differ": 0,
    "ranks_differ": 0,
    "bad_gaps": 0,
    "max_gap": 0.0,
    "rows": set(),
    "on": False,
}


def report() -> None:
    rows = sorted(SHADOW["rows"]) or [0]
    halo_start_patches.say(
        f"vocab_tp shadow checks {SHADOW['checks']} ids_differ {SHADOW['ids_differ']} ranks_differ "
        f"{SHADOW['ranks_differ']} bad_gaps {SHADOW['bad_gaps']} max_logprob_gap {SHADOW['max_gap']!r} "
        f"rows {rows[0]}-{rows[-1]} fused {STATE['fused']} stock {STATE['stock']}"
    )


def _resolve_head(model):
    lm_head = getattr(model, "lm_head", None)
    lp = getattr(model, "logits_processor", None)
    if lm_head is not None and lp is not None:
        return lm_head, lp
    inner = getattr(model, "language_model", None)
    if inner is not None:
        return getattr(inner, "lm_head", None), getattr(inner, "logits_processor", None)
    return None, None


def _can_use_tp_fused(runner, hidden_states: torch.Tensor, input_batch, grammar_output):
    if (
        runner.batch_sharder is not None
        or grammar_output is not None
        or input_batch.num_reqs <= 0
        or (input_batch.num_draft_tokens != 0 and runner.rejection_sampler is not None)
    ):
        return False, False, None, None, None, "batch_or_grammar_or_draft"

    sampler = runner.sampler
    if sampler is None or type(sampler).__name__ != "Sampler":
        return False, False, None, None, None, f"sampler={type(sampler).__name__}"
    if (
        sampler.compute_nans
        or sampler.trace_replay_state is not None
        or sampler.return_sampling_mask
        or sampler.use_fp64_gumbel
    ):
        return False, False, None, None, None, "sampler_flags"

    idx_np = input_batch.idx_mapping_np
    rows = int(idx_np.shape[0])
    if not (1 <= rows <= p9v_tp_fused.MAX_ROWS) or input_batch.logits_indices.shape[0] != rows:
        return False, False, None, None, None, f"rows={rows},li={input_batch.logits_indices.shape[0]}"

    logprobs_dims = sampler.get_logprobs_dims(idx_np)
    if logprobs_dims is not None and (logprobs_dims != (0, 0) or sampler.logprobs_mode != "processed_logprobs"):
        return False, False, None, None, None, f"lp_dims={logprobs_dims},mode={sampler.logprobs_mode}"

    if getattr(runner.model, "_suppress_token_ids", None):
        return False, False, None, None, None, "suppress_token_ids"

    lm_head, lp = _resolve_head(runner.model)
    if lm_head is None or lp is None:
        return False, False, None, None, None, f"no_head_on_{type(runner.model).__name__}"
    if (
        lp.logits_as_input
        or lp.scale != 1.0
        or lp.head_dtype not in (None, hidden_states.dtype)
        or getattr(lm_head, "bias", None) is not None
        or lm_head.shard_indices.num_added_elements != 0
        or lp.org_vocab_size > (1 << 24)
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_cuda
    ):
        return (
            False,
            False,
            None,
            None,
            None,
            f"lp(as_in={lp.logits_as_input},sc={lp.scale},hd={lp.head_dtype},bias={getattr(lm_head, 'bias', None) is not None},add={lm_head.shard_indices.num_added_elements},dt={hidden_states.dtype})",
        )

    ss = sampler.sampling_states
    if (
        np.any(ss.min_p.np[idx_np] != 0.0)
        or np.any(ss.top_k.np[idx_np] != ss.vocab_size)
        or np.any(ss.top_p.np[idx_np] != 1.0)
    ):
        return False, False, None, None, None, "minp_topk_topp"

    if len(sampler.logits_processors) != 3:
        return False, False, None, None, None, f"lprocs={len(sampler.logits_processors)}"
    logit_bias_state, penalties_state, bad_words_state = sampler.logits_processors
    if (
        np.any(logit_bias_state.use_logit_bias[idx_np])
        or np.any(penalties_state.use_penalty[idx_np])
        or np.any(bad_words_state.num_bad_words.np[idx_np] > 0)
    ):
        return False, False, None, None, None, "native_lproc"

    tb = sampler.thinking_budget_state
    use_tb = bool(tb.enabled and np.any(tb.use_thinking_budget[idx_np]))
    if use_tb and getattr(tb, "_halo_inner_end_length", 0) != 0:
        return False, False, None, None, None, "tb_inner_end"

    return True, use_tb, logprobs_dims, lm_head, lp, ""


def _run_thinking_budget_forced_ids(tb, idx_mapping: torch.Tensor, ws) -> torch.Tensor:
    rows = idx_mapping.shape[0]
    forced_ids = ws.forced_ids[:rows]
    start_len = tb.reasoning_start_token_ids.shape[0]
    nat_end_len = tb.natural_reasoning_end_token_ids.shape[0]
    end_len = tb.reasoning_end_token_ids.shape[0]
    p9v_tp_fused._thinking_budget_update_and_force_kernel.run(
        forced_ids,
        idx_mapping,
        tb.thinking_token_budget.gpu,
        tb.req_states.all_token_ids.gpu,
        tb.req_states.all_token_ids.gpu.stride(0),
        tb.req_states.total_len.gpu,
        tb.cached_last_start,
        tb.cached_last_end,
        tb.cached_scan_pos,
        tb.reasoning_start_token_ids,
        tb.natural_reasoning_end_token_ids,
        tb.reasoning_end_token_ids,
        START_LEN=start_len,
        NATURAL_END_LEN=nat_end_len,
        END_LEN=end_len,
        MAX_LEN=max(start_len, nat_end_len),
        BLOCK=_COLD_SCAN_BLOCK,
        num_warps=4,
        grid=(rows,),
        warmup=False,
    )
    return forced_ids


def _pick_sampled_from_gathered(gathered: torch.Tensor, tp_size: int, rows: int) -> torch.Tensor:
    view = gathered.view(tp_size, rows, 8)
    win_r = view[:, :, 2].argmax(dim=0)
    row_idx = torch.arange(rows, device=gathered.device)
    return view[win_r, row_idx, 3].to(torch.int64)


def apply(module) -> None:
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce  # noqa: PLC0415
    from vllm.v1.outputs import LogprobsTensors  # noqa: PLC0415
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected  # noqa: PLC0415
    from vllm.v1.worker.gpu.sample.output import SamplerOutput  # noqa: PLC0415

    stock_sample = module.GPUModelRunner.sample

    def sample(self, hidden_states, input_batch, grammar_output):
        eligible, use_tb, logprobs_dims, lm_head, lp, reason = _can_use_tp_fused(
            self, hidden_states, input_batch, grammar_output
        )
        if not eligible:
            STATE["stock"] += 1
            if STATE["stock"] <= 3:
                halo_start_patches.say(f"vocab_tp stock fallback #{STATE['stock']}: {reason}")
            return stock_sample(self, hidden_states, input_batch, grammar_output)

        sampler = self.sampler
        ss = sampler.sampling_states
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        if sample_hidden_states.stride(1) != 1:
            sample_hidden_states = sample_hidden_states.contiguous()

        rows = sample_hidden_states.shape[0]
        ws = p9v_tp_fused.get_tp_workspace(sample_hidden_states.device)
        idx_mapping = input_batch.expanded_idx_mapping.contiguous()
        pos = input_batch.positions[input_batch.logits_indices].contiguous()
        soft_cap = float(lp.soft_cap) if lp.soft_cap is not None else 0.0
        use_ptx_tanh = (soft_cap == 30.0) and ws.pdl_ready

        do_shadow = halo_start_patches.shadow_on(SHADOW, STATE["fused"] + 1, report) and (
            SHADOW["checks"] < SHADOW_FIRST or (STATE["fused"] + 1) % SHADOW_EVERY == 0
        )
        tb_snap = None
        if do_shadow and use_tb:
            tb = sampler.thinking_budget_state
            tb_snap = (
                tb.cached_last_start.clone(),
                tb.cached_last_end.clone(),
                tb.cached_scan_pos.clone(),
            )

        forced_ids = _run_thinking_budget_forced_ids(sampler.thinking_budget_state, idx_mapping, ws) if use_tb else None

        vocab_start = lm_head.shard_indices.org_vocab_start_index
        valid_vocab = lm_head.shard_indices.num_org_elements
        tp_size = lm_head.tp_size

        lm_w = getattr(lm_head, "weight", None)
        qm_name = type(getattr(lm_head, "quant_method", None)).__name__
        use_p9lm = (
            lm_w is not None
            and qm_name in ("UnquantizedLinearMethod", "UnquantizedEmbeddingMethod")
            and p9lm_head.can_use_p9lm(sample_hidden_states, lm_w, 64)
        )

        if tp_size == 1:
            if use_p9lm:
                local_logits = p9lm_head.run_lm_head(sample_hidden_states, lm_w)
            else:
                local_logits = lp._apply_head(lm_head, sample_hidden_states, None)
                if local_logits.dtype != torch.bfloat16 or local_logits.stride(1) != 1:
                    STATE["stock"] += 1
                    return stock_sample(self, hidden_states, input_batch, grammar_output)
            out = p9v_tp_fused.run_bf16_single_gpu(
                local_logits[:, :valid_vocab] if valid_vocab < local_logits.shape[1] else local_logits,
                idx_mapping,
                ss.temperature.gpu,
                ss.seeds.gpu,
                pos,
                ws,
                forced_ids=forced_ids,
                soft_cap=soft_cap,
                use_ptx_tanh=use_ptx_tanh,
                chunk=2048,
                block=2048,
                warps=4,
                warps2=2,
                pdl=True,
            )
            sampled, logprob, rank = out["sampled"], out["logprob"], out["rank"]
        else:
            if use_p9lm:
                local_logits, local_summary, lay = p9lm_head.run_lm_head_and_tp_phase1(
                    sample_hidden_states,
                    lm_w,
                    idx_mapping,
                    ss.temperature.gpu,
                    ss.seeds.gpu,
                    pos,
                    ws,
                    vocab_start=vocab_start,
                    valid_vocab=valid_vocab,
                    forced_ids=forced_ids,
                    soft_cap=soft_cap,
                    use_ptx_tanh=use_ptx_tanh,
                    chunk=2048,
                    warps=4,
                    pre_gumbel=True,
                )
            else:
                local_logits = lp._apply_head(lm_head, sample_hidden_states, None)
                if local_logits.dtype != torch.bfloat16 or local_logits.stride(1) != 1:
                    STATE["stock"] += 1
                    return stock_sample(self, hidden_states, input_batch, grammar_output)
                local_summary, lay = p9v_tp_fused.run_tp_phase1(
                    local_logits,
                    idx_mapping,
                    ss.temperature.gpu,
                    ss.seeds.gpu,
                    pos,
                    ws,
                    vocab_start=vocab_start,
                    valid_vocab=valid_vocab,
                    forced_ids=forced_ids,
                    soft_cap=soft_cap,
                    use_ptx_tanh=use_ptx_tanh,
                    chunk=2048,
                    block=2048,
                    warps=4,
                    atomic_reduce=True,
                    pdl=False,
                )
            tp_group = get_tp_group()
            comm = tp_group.device_communicator
            gathered = comm.custom_all_gather(local_summary) if hasattr(comm, "custom_all_gather") else None
            if gathered is None:
                gathered = tp_group.all_gather(local_summary, dim=0)

            if logprobs_dims is None:
                sampled = _pick_sampled_from_gathered(gathered, tp_size, rows)
                logprob = rank = None
            else:
                sampled, logprob, local_rank_f32 = p9v_tp_fused.run_tp_phase2(
                    local_logits,
                    idx_mapping,
                    ss.temperature.gpu,
                    gathered,
                    ws,
                    lay,
                    tp_size=tp_size,
                    vocab_start=vocab_start,
                    valid_vocab=valid_vocab,
                    forced_ids=forced_ids,
                    soft_cap=soft_cap,
                    use_ptx_tanh=use_ptx_tanh,
                    chunk=2048,
                    warps2=2,
                )
                global_rank_f32 = tensor_model_parallel_all_reduce(local_rank_f32)
                rank = global_rank_f32[:rows].to(torch.int64)

        STATE["fused"] += 1
        if STATE["fused"] == 1:
            halo_start_patches.say(
                f"vocab_tp fused path in use (first call: {rows} rows, tp={tp_size}, p9lm={use_p9lm}, qm={qm_name})"
            )

        if do_shadow and logprobs_dims is not None:
            if tb_snap is not None:
                tb = sampler.thinking_budget_state
                tb.cached_last_start.copy_(tb_snap[0])
                tb.cached_last_end.copy_(tb_snap[1])
                tb.cached_scan_pos.copy_(tb_snap[2])
            ref_out, _, _ = stock_sample(self, hidden_states, input_batch, grammar_output)
            ref_sampled = ref_out.sampled_token_ids.view(-1)
            ref_lp = ref_out.logprobs_tensors.logprobs[:, 0]
            ref_rank = ref_out.logprobs_tensors.selected_token_ranks
            ids_differ = int((ref_sampled != sampled).sum())
            ranks_differ = int((ref_rank != rank).sum())
            gap = float((ref_lp - logprob).abs().max())
            bad = not math.isfinite(gap) or gap > GAP_TOLERANCE
            SHADOW["checks"] += 1
            SHADOW["ids_differ"] += ids_differ
            SHADOW["ranks_differ"] += ranks_differ
            SHADOW["bad_gaps"] += bad
            SHADOW["rows"].add(rows)
            SHADOW["max_gap"] = gap if not math.isfinite(gap) else max(SHADOW["max_gap"], gap)
            if ids_differ or ranks_differ or bad or SHADOW["checks"] % SHADOW_REPORT == 1:
                report()

        if logprobs_dims is not None:
            logprobs_tensors = LogprobsTensors(
                logprob_token_ids=sampled.unsqueeze(-1),
                logprobs=logprob.unsqueeze(-1),
                selected_token_ranks=rank,
                cu_num_generated_tokens=None,
                cu_num_generated_tokens_tensor=None,
            )
        else:
            logprobs_tensors = None

        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(input_batch.num_reqs),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            sampler.req_states.prefill_len.gpu,
        )
        sampler_output = SamplerOutput(
            sampled_token_ids=sampled.view(-1, 1),
            logprobs_tensors=logprobs_tensors,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=None,
        )
        return sampler_output, num_sampled, num_rejected

    module.GPUModelRunner.sample = sample
