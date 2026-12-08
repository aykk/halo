"""Dense MLP patch of halo_start_patches: routes Gemma4MLP decode batches (M=1..64) to p10d_hopper via custom_op."""

from __future__ import annotations

import _common as C
import halo_start_patches
import p10d_hopper
import torch

CONFIG = p10d_hopper.CONFIGS[0]
MAX_ROWS = 64
MLP_TOLERANCE = 2e-2
STATE: dict = {"fused": 0, "stock": 0}
_SHADOW = C.Shadow("mlp", STATE, tol=MLP_TOLERANCE, first=300, every=10, report_every=100)
SHADOW = _SHADOW.data
report = _SHADOW.report


def stock_mlp(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    gate_up = torch.nn.functional.linear(x, w13)
    act = torch.empty(gate_up.shape[0], gate_up.shape[1] // 2, dtype=gate_up.dtype, device=gate_up.device)
    torch.ops._C.gelu_tanh_and_mul(act, gate_up)
    return torch.nn.functional.linear(act, w2)


@C.custom_op("halo::gemma4_dense_mlp", lambda x, w13, w2: x.new_empty(x.shape[0], w2.shape[0]))
def gemma4_dense_mlp(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    if not (
        1 <= x.shape[0] <= MAX_ROWS
        and x.dim() == 2
        and x.dtype == w13.dtype == w2.dtype == torch.bfloat16
        and x.is_cuda
    ):
        STATE["stock"] += 1
        return stock_mlp(x, w13, w2)
    out = p10d_hopper.run({"x": x, "w13": w13, "w2": w2}, None, **CONFIG)
    STATE["fused"] += 1
    if STATE["fused"] == 1:
        halo_start_patches.say(f"mlp fused path in use (first call: {x.shape[0]} rows)")
    if _SHADOW.should_check(STATE["fused"], x.is_cuda and torch.cuda.is_current_stream_capturing()):
        _SHADOW.record_rel_l2(x.shape[0], out, stock_mlp(x, w13, w2))
    return out


def apply(module) -> None:
    from vllm.distributed import tensor_model_parallel_all_reduce  # noqa: PLC0415

    stock_forward = module.Gemma4MLP.forward

    def forward(self, x):
        gate_up, down = self.gate_up_proj, self.down_proj
        if (
            not (C.is_plain_linear(gate_up) and C.is_plain_linear(down))
            or getattr(down, "input_is_parallel", True) is not True
        ):
            return stock_forward(self, x)
        out = torch.ops.halo.gemma4_dense_mlp(x, gate_up.weight, down.weight)
        return tensor_model_parallel_all_reduce(out) if (down.reduce_results and down.tp_size > 1) else out

    module.Gemma4MLP.forward = forward
