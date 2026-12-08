"""MoE patch of halo_start_patches: routes unquantized bf16 gelu_tanh TritonExperts (M=1..128) to p10m_hopper
and installs H200-tuned prefill FusedMoE configs (E=128, N=352) for M>128."""

from __future__ import annotations

import _common as C
import halo_start_patches
import p10m_hopper
import torch

CONFIG = p10m_hopper.CONFIGS[0]
MAX_ROWS, MAX_PAIRS = p10m_hopper.TOKENS, p10m_hopper.PAIRS
MOE_TOLERANCE = 2e-2
STATE: dict = {"fused": 0, "stock": 0}
_SHADOW = C.Shadow("moe", STATE, tol=MOE_TOLERANCE, first=300, every=10, report_every=100)
SHADOW = _SHADOW.data
report = _SHADOW.report


def apply(module) -> None:
    p10m_hopper.install_prefill_moe_configs()
    experts_class = module.TritonExperts
    stock_apply = experts_class.apply
    gelu_tanh = module.MoEActivation.GELU_TANH

    def eligible(self, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map,
                 a1q_scale, a2_scale, apply_router_weight_on_input) -> bool:  # fmt: skip
        return (
            type(self) is experts_class
            and getattr(self, "_lora_context", None) is None
            and getattr(self, "quant_dtype", None) is None
            and a1q_scale is None
            and a2_scale is None
            and expert_map is None
            and not apply_router_weight_on_input
            and activation == gelu_tanh
            and getattr(getattr(self, "activation_config", None), "clamp_limit", None) is None
            and hidden_states.dim() == 2
            and hidden_states.is_contiguous()
            and hidden_states.is_cuda
            and hidden_states.dtype == w1.dtype == w2.dtype == torch.bfloat16
            and 1 <= hidden_states.shape[0] <= MAX_ROWS
            and topk_ids.dim() == 2
            and topk_ids.shape[0] * topk_ids.shape[1] <= MAX_PAIRS
            and topk_ids.dtype == torch.int32
            and topk_weights.dtype == torch.float32
            and global_num_experts in (-1, w1.shape[0])
        )

    def patched(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map,
                a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):  # fmt: skip
        if not eligible(self, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts,
                        expert_map, a1q_scale, a2_scale, apply_router_weight_on_input):  # fmt: skip
            STATE["stock"] += 1
            return stock_apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
                               global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
                               expert_tokens_meta, apply_router_weight_on_input)  # fmt: skip
        p10m_hopper.run(
            {"x": hidden_states, "w13": w1, "w2": w2, "topk_weights": topk_weights, "topk_ids": topk_ids},
            None,
            out=output,
            **CONFIG,
        )
        STATE["fused"] += 1
        if STATE["fused"] == 1:
            halo_start_patches.say(f"moe fused path in use (first call: {hidden_states.shape[0]} rows)")
        if _SHADOW.should_check(STATE["fused"], torch.cuda.is_current_stream_capturing()):
            ref = torch.empty_like(output)
            stock_apply(self, ref, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts,
                        expert_map, a1q_scale, a2_scale, torch.empty_like(workspace13), torch.empty_like(workspace2),
                        expert_tokens_meta, apply_router_weight_on_input)  # fmt: skip
            _SHADOW.record_rel_l2(hidden_states.shape[0], output, ref)
        return None

    experts_class.apply = patched
