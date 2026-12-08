"""TP-shard-local fused post-lm_head sampling patch of halo_start_patches (S4).

Patches GPUModelRunner.sample to bypass full-vocab AllGather, 3-kernel softcap, fp32 copy, temp scaling,
and thinking-budget logits pass by running `p9lm_head` + `p9v_tp_fused` on each rank's local bf16 shard.
"""

from __future__ import annotations

import halo_start_patches
import numpy as np
import p9lm_head
import p9v_tp_fused
import torch
from _common import Shadow

_COLD_SCAN_BLOCK = 1024
STATE: dict = {"fused": 0, "stock": 0}
_SHADOW = Shadow("vocab_tp", STATE, tol=2e-5, first=300, every=10, report_every=100, vocab=True)
SHADOW, report = _SHADOW.data, _SHADOW.report


def _resolve_head(model):
    for obj in (model, getattr(model, "language_model", None)):
        if obj is not None and (lm := getattr(obj, "lm_head", None)) is not None and (lp := getattr(obj, "logits_processor", None)) is not None:  # fmt: skip
            return lm, lp
    return None, None


def _fail(reason: str):
    return False, False, None, None, None, reason


def _can_use_tp_fused(runner, hidden_states: torch.Tensor, input_batch, grammar_output):
    if (runner.batch_sharder is not None or grammar_output is not None or input_batch.num_reqs <= 0
            or (input_batch.num_draft_tokens != 0 and runner.rejection_sampler is not None)):  # fmt: skip
        return _fail("batch_or_grammar_or_draft")
    sampler = runner.sampler
    if sampler is None or type(sampler).__name__ != "Sampler":
        return _fail(f"sampler={type(sampler).__name__}")
    if sampler.compute_nans or sampler.trace_replay_state is not None or sampler.return_sampling_mask or sampler.use_fp64_gumbel:  # fmt: skip
        return _fail("sampler_flags")
    idx_np = input_batch.idx_mapping_np
    rows = int(idx_np.shape[0])
    if not (1 <= rows <= p9v_tp_fused.MAX_ROWS) or input_batch.logits_indices.shape[0] != rows:
        return _fail(f"rows={rows},li={input_batch.logits_indices.shape[0]}")
    logprobs_dims = sampler.get_logprobs_dims(idx_np)
    if logprobs_dims is not None and (logprobs_dims != (0, 0) or sampler.logprobs_mode != "processed_logprobs"):
        return _fail(f"lp_dims={logprobs_dims},mode={sampler.logprobs_mode}")
    if getattr(runner.model, "_suppress_token_ids", None):
        return _fail("suppress_token_ids")
    lm_head, lp = _resolve_head(runner.model)
    if lm_head is None or lp is None:
        return _fail(f"no_head_on_{type(runner.model).__name__}")
    if (lp.logits_as_input or lp.scale != 1.0 or lp.head_dtype not in (None, hidden_states.dtype)
            or getattr(lm_head, "bias", None) is not None or lm_head.shard_indices.num_added_elements != 0
            or lp.org_vocab_size > (1 << 24) or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda):  # fmt: skip
        return _fail(f"lp(as_in={lp.logits_as_input},sc={lp.scale},hd={lp.head_dtype},dt={hidden_states.dtype})")
    ss = sampler.sampling_states
    if np.any(ss.min_p.np[idx_np] != 0.0) or np.any(ss.top_k.np[idx_np] != ss.vocab_size) or np.any(ss.top_p.np[idx_np] != 1.0):  # fmt: skip
        return _fail("minp_topk_topp")
    if len(sampler.logits_processors) != 3:
        return _fail(f"lprocs={len(sampler.logits_processors)}")
    lb, pen, bw = sampler.logits_processors
    if np.any(lb.use_logit_bias[idx_np]) or np.any(pen.use_penalty[idx_np]) or np.any(bw.num_bad_words.np[idx_np] > 0):
        return _fail("native_lproc")
    tb = sampler.thinking_budget_state
    use_tb = bool(tb.enabled and np.any(tb.use_thinking_budget[idx_np]))
    if use_tb and getattr(tb, "_halo_inner_end_length", 0) != 0:
        return _fail("tb_inner_end")
    return True, use_tb, logprobs_dims, lm_head, lp, ""


def _run_thinking_budget_forced_ids(tb, idx_mapping: torch.Tensor, ws) -> torch.Tensor:
    rows = idx_mapping.shape[0]
    forced_ids = ws.forced_ids[:rows]
    s_len, ne_len, e_len = tb.reasoning_start_token_ids.shape[0], tb.natural_reasoning_end_token_ids.shape[0], tb.reasoning_end_token_ids.shape[0]  # fmt: skip
    p9v_tp_fused._thinking_budget_update_and_force_kernel.run(
        forced_ids, idx_mapping, tb.thinking_token_budget.gpu,
        tb.req_states.all_token_ids.gpu, tb.req_states.all_token_ids.gpu.stride(0), tb.req_states.total_len.gpu,
        tb.cached_last_start, tb.cached_last_end, tb.cached_scan_pos,
        tb.reasoning_start_token_ids, tb.natural_reasoning_end_token_ids, tb.reasoning_end_token_ids,
        START_LEN=s_len, NATURAL_END_LEN=ne_len, END_LEN=e_len, MAX_LEN=max(s_len, ne_len),
        BLOCK=_COLD_SCAN_BLOCK, num_warps=4, grid=(rows,), warmup=False,
    )  # fmt: skip
    return forced_ids


def _pick_sampled_from_gathered(gathered: torch.Tensor, tp_size: int, rows: int) -> torch.Tensor:
    view = gathered.view(tp_size, rows, 8)
    return view[view[:, :, 2].argmax(dim=0), torch.arange(rows, device=gathered.device), 3].to(torch.int64)


def apply(module) -> None:
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce  # noqa: PLC0415
    from vllm.v1.outputs import LogprobsTensors  # noqa: PLC0415
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected  # noqa: PLC0415
    from vllm.v1.worker.gpu.sample.output import SamplerOutput  # noqa: PLC0415

    stock_sample = module.GPUModelRunner.sample

    def sample(self, hidden_states, input_batch, grammar_output):
        eligible, use_tb, logprobs_dims, lm_head, lp, reason = _can_use_tp_fused(self, hidden_states, input_batch, grammar_output)  # fmt: skip
        if not eligible:
            STATE["stock"] += 1
            if STATE["stock"] <= 3:
                halo_start_patches.say(f"vocab_tp stock fallback #{STATE['stock']}: {reason}")
            return stock_sample(self, hidden_states, input_batch, grammar_output)

        sampler, ss = self.sampler, self.sampler.sampling_states
        h = hidden_states[input_batch.logits_indices]
        if h.stride(1) != 1:
            h = h.contiguous()
        rows = h.shape[0]
        ws = p9v_tp_fused.get_tp_workspace(h.device)
        idx_map = input_batch.expanded_idx_mapping.contiguous()
        pos = input_batch.positions[input_batch.logits_indices].contiguous()
        soft_cap = float(lp.soft_cap) if lp.soft_cap is not None else 0.0
        use_ptx_tanh = (soft_cap == 30.0) and ws.pdl_ready

        do_shadow = _SHADOW.should_check(STATE["fused"] + 1)
        tb = sampler.thinking_budget_state
        tb_snap = (tb.cached_last_start.clone(), tb.cached_last_end.clone(), tb.cached_scan_pos.clone()) if (do_shadow and use_tb) else None  # fmt: skip
        forced_ids = _run_thinking_budget_forced_ids(tb, idx_map, ws) if use_tb else None

        vocab_start, valid_vocab, tp_size = lm_head.shard_indices.org_vocab_start_index, lm_head.shard_indices.num_org_elements, lm_head.tp_size  # fmt: skip
        lm_w, qm_name = getattr(lm_head, "weight", None), type(getattr(lm_head, "quant_method", None)).__name__
        use_p9lm = lm_w is not None and qm_name in ("UnquantizedLinearMethod", "UnquantizedEmbeddingMethod") and p9lm_head.can_use_p9lm(h, lm_w, 64)  # fmt: skip
        need_logits = logprobs_dims is not None
        use_p9lm_ws = (
            use_p9lm
            and use_ptx_tanh
            and p9lm_head.can_use_p9lm_ws(h, lm_w, valid_vocab, 1024, ws, write_logits=need_logits)
            and p9lm_head.get_cuda_ext(allow_compile=not torch.cuda.is_current_stream_capturing()) is not None
        )
        chunk = 1024 if use_p9lm_ws else 2048
        common_kw = {"forced_ids": forced_ids, "soft_cap": soft_cap, "use_ptx_tanh": use_ptx_tanh, "chunk": chunk}

        if not use_p9lm:
            local_logits = lp._apply_head(lm_head, h, None)
            if local_logits.dtype != torch.bfloat16 or local_logits.stride(1) != 1:
                STATE["stock"] += 1
                return stock_sample(self, hidden_states, input_batch, grammar_output)
        if tp_size == 1:
            if use_p9lm_ws:
                logits_out = ws.get_logits_buf(rows, lm_w.shape[0]) if need_logits else None
                local_logits, local_summary, lay = p9lm_head.run_lm_head_and_tp_phase1(
                    h, lm_w, idx_map, ss.temperature.gpu, ss.seeds.gpu, pos, ws,
                    out=logits_out, vocab_start=0, valid_vocab=valid_vocab, write_logits=need_logits, **common_kw,
                )  # fmt: skip
                if not need_logits:
                    sampled, logprob, rank = local_summary[:, 3].to(torch.int64), None, None
                else:
                    sampled, logprob, rank_f32 = p9v_tp_fused.run_tp_phase2(
                        local_logits, idx_map, ss.temperature.gpu, local_summary, ws, lay,
                        tp_size=1, vocab_start=0, valid_vocab=valid_vocab, warps2=2, **common_kw,
                    )  # fmt: skip
                    rank = rank_f32[:rows].to(torch.int64)
            else:
                if use_p9lm:
                    local_logits = p9lm_head.run_lm_head(h, lm_w)
                logits_v = local_logits[:, :valid_vocab] if valid_vocab < local_logits.shape[1] else local_logits
                out = p9v_tp_fused.run_bf16_single_gpu(logits_v, idx_map, ss.temperature.gpu, ss.seeds.gpu, pos, ws, warps=4, warps2=2, pdl=True, **common_kw)  # fmt: skip
                sampled, logprob, rank = out["sampled"], out["logprob"], out["rank"]
        else:
            tp_kw = {"vocab_start": vocab_start, "valid_vocab": valid_vocab, **common_kw}
            if use_p9lm:
                logits_out = ws.get_logits_buf(rows, lm_w.shape[0]) if need_logits else None
                local_logits, local_summary, lay = p9lm_head.run_lm_head_and_tp_phase1(
                    h, lm_w, idx_map, ss.temperature.gpu, ss.seeds.gpu, pos, ws,
                    out=logits_out, warps=4, pre_gumbel=True, write_logits=need_logits, **tp_kw,
                )  # fmt: skip
            else:
                local_summary, lay = p9v_tp_fused.run_tp_phase1(local_logits, idx_map, ss.temperature.gpu, ss.seeds.gpu, pos, ws, warps=4, **tp_kw)  # fmt: skip
            tp_group = get_tp_group()
            comm = tp_group.device_communicator
            gathered = comm.custom_all_gather(local_summary) if hasattr(comm, "custom_all_gather") else None
            if gathered is None:
                gathered = tp_group.all_gather(local_summary, dim=0)
            if not need_logits:
                sampled, logprob, rank = _pick_sampled_from_gathered(gathered, tp_size, rows), None, None
            else:
                sampled, logprob, local_rank_f32 = p9v_tp_fused.run_tp_phase2(local_logits, idx_map, ss.temperature.gpu, gathered, ws, lay, tp_size=tp_size, warps2=2, **tp_kw)  # fmt: skip
                rank = tensor_model_parallel_all_reduce(local_rank_f32)[:rows].to(torch.int64)

        STATE["fused"] += 1
        if STATE["fused"] == 1:
            halo_start_patches.say(f"vocab_tp fused path in use (first call: {rows} rows, tp={tp_size}, p9lm={use_p9lm}, p9lm_ws={use_p9lm_ws}, qm={qm_name})")  # fmt: skip
        if do_shadow and logprobs_dims is not None:
            if tb_snap is not None:
                tb.cached_last_start.copy_(tb_snap[0])
                tb.cached_last_end.copy_(tb_snap[1])
                tb.cached_scan_pos.copy_(tb_snap[2])
            ref_out, _, _ = stock_sample(self, hidden_states, input_batch, grammar_output)
            _SHADOW.record_vocab(rows, sampled, logprob, rank, ref_out.sampled_token_ids.view(-1), ref_out.logprobs_tensors.logprobs[:, 0], ref_out.logprobs_tensors.selected_token_ranks)  # fmt: skip

        lp_tensors = (
            LogprobsTensors(logprob_token_ids=sampled.unsqueeze(-1), logprobs=logprob.unsqueeze(-1), selected_token_ranks=rank, cu_num_generated_tokens=None, cu_num_generated_tokens_tensor=None)
            if logprobs_dims is not None else None
        )  # fmt: skip
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(input_batch.num_reqs), input_batch.seq_lens,
            input_batch.cu_num_logits, input_batch.idx_mapping, sampler.req_states.prefill_len.gpu,
        )  # fmt: skip
        return (
            SamplerOutput(sampled_token_ids=sampled.view(-1, 1), logprobs_tensors=lp_tensors, num_nans=None, num_sampled=num_sampled, num_rejected=num_rejected, sampling_mask_tensors=None),
            num_sampled, num_rejected,
        )  # fmt: skip

    module.GPUModelRunner.sample = sample
