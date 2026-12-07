"""the moe patch of halo_start_patches: under --moe-backend triton, vllm 0.32.0's FusedMoE runs TritonExperts.apply
(vllm/model_executor/layers/fused_moe/experts/triton_moe.py:243-608): moe_align_block_size, the gate/up fused_moe
kernel, gelu_tanh_and_mul, the down fused_moe kernel with the routed weights, then moe_sum. p7m_hybrid.py
(kernels/candidates/, pass 7 of the kernel swarm, config 3: 1.070x / 1.078x / 1.093x / 1.044x tuned stock at
30 / 32 / 8 / 64 rows on one H200, up to 81.7% HBM, inside the harness's error bands against fp32 truth and after
in-place weight pushes) runs the same block with bucketed align, hybrid-BH gate/up, down, and zero-copy slot-sum
writing directly into stock's output tensor.

the fused path takes an unquantized bf16 call with gelu_tanh, no lora, no expert map, the routed weights applied in the
down gemm, int32 ids and fp32 weights, 1 to 64 tokens and at most 512 (token, slot) pairs; it writes the rank's partial
sum into stock's output tensor. everything else runs stock's apply. the output is rounded as p7m_hybrid rounds it, not
bit-equal to stock's.

the shadow flag (halo_start_patches.shadow_flag) also runs stock's apply on fresh workspaces beside the fused path and
reports the relative l2 gap and any check over MOE_TOLERANCE, in eager calls only, as the mlp patch does.
"""

import math

import halo_start_patches
import p7m_hybrid
import torch

CONFIG = p7m_hybrid.CONFIGS[3]
MAX_ROWS, MAX_PAIRS = 64, 512
MOE_TOLERANCE = 2e-2
SHADOW_FIRST, SHADOW_EVERY, SHADOW_REPORT = 300, 10, 100
STATE: dict = {"fused": 0, "stock": 0}
SHADOW: dict = {"checks": 0, "bad": 0, "max_rel_l2": 0.0, "rows": set(), "on": False}


def report() -> None:
    rows = sorted(SHADOW["rows"]) or [0]
    halo_start_patches.say(
        f"moe shadow checks {SHADOW['checks']} bad {SHADOW['bad']} max_rel_l2 {SHADOW['max_rel_l2']!r} "
        f"rows {rows[0]}-{rows[-1]} fused {STATE['fused']} stock {STATE['stock']}"
    )


def apply(module) -> None:
    experts_class = module.TritonExperts
    stock_apply = experts_class.apply
    gelu_tanh = module.MoEActivation.GELU_TANH

    def eligible(self, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map,
                 a1q_scale, a2_scale, apply_router_weight_on_input) -> bool:  # fmt: skip
        clamp = getattr(getattr(self, "activation_config", None), "clamp_limit", None)
        return (
            type(self) is experts_class
            and getattr(self, "_lora_context", None) is None
            and getattr(self, "quant_dtype", None) is None
            and a1q_scale is None
            and a2_scale is None
            and expert_map is None
            and not apply_router_weight_on_input
            and activation == gelu_tanh
            and clamp is None
            and hidden_states.dim() == 2
            and hidden_states.is_contiguous()
            and hidden_states.dtype == w1.dtype == w2.dtype == torch.bfloat16
            and 1 <= hidden_states.shape[0] <= MAX_ROWS
            and topk_ids.dim() == 2
            and topk_ids.shape[0] * topk_ids.shape[1] <= MAX_PAIRS
            and topk_ids.dtype == torch.int32
            and topk_weights.dtype == torch.float32
            and w2.shape[2] <= p7m_hybrid.NA + p7m_hybrid.NB
            and global_num_experts in (-1, w1.shape[0])
            and hidden_states.is_cuda
        )

    def patched(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map,
                a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):  # fmt: skip
        if not eligible(self, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts,
                        expert_map, a1q_scale, a2_scale, apply_router_weight_on_input):  # fmt: skip
            STATE["stock"] += 1
            return stock_apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
                               global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
                               expert_tokens_meta, apply_router_weight_on_input)  # fmt: skip
        inputs = {"x": hidden_states, "w13": w1, "w2": w2, "topk_weights": topk_weights, "topk_ids": topk_ids}
        p7m_hybrid.run(inputs, None, out=output, **CONFIG)
        STATE["fused"] += 1
        if STATE["fused"] == 1:
            halo_start_patches.say(f"moe fused path in use (first call: {hidden_states.shape[0]} rows)")
        capturing = torch.cuda.is_current_stream_capturing()
        if (
            not capturing
            and halo_start_patches.shadow_on(SHADOW, STATE["fused"], report)
            and (SHADOW["checks"] < SHADOW_FIRST or STATE["fused"] % SHADOW_EVERY == 0)
        ):
            reference = torch.empty_like(output)
            stock_apply(self, reference, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts,
                        expert_map, a1q_scale, a2_scale, torch.empty_like(workspace13), torch.empty_like(workspace2),
                        expert_tokens_meta, apply_router_weight_on_input)  # fmt: skip
            rel_l2 = float((output.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-30))
            bad = not math.isfinite(rel_l2) or rel_l2 > MOE_TOLERANCE
            SHADOW["checks"] += 1
            SHADOW["bad"] += bad
            SHADOW["rows"].add(hidden_states.shape[0])
            SHADOW["max_rel_l2"] = rel_l2 if not math.isfinite(rel_l2) else max(SHADOW["max_rel_l2"], rel_l2)
            if bad or SHADOW["checks"] % SHADOW_REPORT == 1:
                report()
        return None

    experts_class.apply = patched
