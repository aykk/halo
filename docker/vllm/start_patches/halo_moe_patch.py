"""MoE patch of halo_start_patches: routes unquantized bf16 gelu_tanh TritonExperts to p10m_hopper."""

from __future__ import annotations

import _common as C
import halo_start_patches
import p10m_hopper
import torch

CONFIG = p10m_hopper.CONFIGS[0]
MAX_ROWS, MAX_PAIRS = p10m_hopper.TOKENS - 1, p10m_hopper.PAIRS
MOE_TOLERANCE = 2e-2
STATE: dict = {"fused": 0, "stock": 0}
_SHADOW = C.Shadow("moe", STATE, tol=MOE_TOLERANCE, first=300, every=10, report_every=100)
SHADOW = _SHADOW.data
report = _SHADOW.report


def apply(module) -> None:
    experts_class = module.TritonExperts
    stock_apply = experts_class.apply
    gelu_tanh = module.MoEActivation.GELU_TANH

    def eligible_mode(self, x, w1, w2, tw, ti, act, global_e, emap, a1q, a2s, apply_w_on_in) -> str | None:
        if not (
            type(self) is experts_class and getattr(self, "_lora_context", None) is None
            and getattr(self, "quant_dtype", None) is None and a1q is None and a2s is None and emap is None
            and not apply_w_on_in and act == gelu_tanh
            and getattr(getattr(self, "activation_config", None), "clamp_limit", None) is None
            and x.dim() == 2 and x.is_contiguous() and x.is_cuda
            and x.dtype == w1.dtype == w2.dtype == torch.bfloat16
            and ti.dim() == 2 and ti.dtype == torch.int32 and tw.dtype == torch.float32
            and global_e in (-1, w1.shape[0])
        ):  # fmt: skip
            return None
        m = x.shape[0]
        if 1 <= m <= MAX_ROWS and ti.shape[0] * ti.shape[1] <= MAX_PAIRS:
            return "decode"
        return "prefill" if (m > MAX_ROWS and p10m_hopper.can_use_prefill_tma(x, w1, w2)) else None

    def patched(
        self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map,
        a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input,
    ):  # fmt: skip
        mode = eligible_mode(
            self, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts,
            expert_map, a1q_scale, a2_scale, apply_router_weight_on_input,
        )  # fmt: skip
        if mode is None:
            STATE["stock"] += 1
            return stock_apply(
                self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts,
                expert_map, a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input,
            )  # fmt: skip
        if mode == "decode":
            p10m_hopper.run({"x": hidden_states, "w13": w1, "w2": w2, "topk_weights": topk_weights, "topk_ids": topk_ids}, None, out=output, **CONFIG)  # fmt: skip
        else:
            p10m_hopper.run_prefill_tma(hidden_states, w1, w2, topk_weights, topk_ids, out=output)
        STATE["fused"] += 1
        if STATE["fused"] == 1:
            halo_start_patches.say(f"moe fused path in use (first call: {hidden_states.shape[0]} rows, {mode})")
        if _SHADOW.should_check(STATE["fused"], torch.cuda.is_current_stream_capturing()):
            ref = torch.empty_like(output)
            stock_apply(
                self, ref, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts,
                expert_map, a1q_scale, a2_scale, torch.empty_like(workspace13), torch.empty_like(workspace2),
                expert_tokens_meta, apply_router_weight_on_input,
            )  # fmt: skip
            _SHADOW.record_rel_l2(hidden_states.shape[0], output, ref)
        return None

    experts_class.apply = patched
