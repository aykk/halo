"""Dense MLP patch of halo_start_patches: routes Gemma4MLP decode batches (M=1..128) to p10d_hopper via custom_op."""

from __future__ import annotations

import _common as C
import halo_start_patches
import p10d_hopper
import torch

CONFIG, MAX_ROWS = p10d_hopper.CONFIGS[0], 128
STATE: dict = {"fused": 0, "stock": 0}
_SHADOW = C.Shadow("mlp", STATE, tol=2e-2, first=300, every=10, report_every=100)
SHADOW, report = _SHADOW.data, _SHADOW.report


@C.custom_op("halo::gemma4_dense_mlp", lambda x, _w13, w2: x.new_empty(x.shape[0], w2.shape[0]))
def gemma4_dense_mlp(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    if not (1 <= x.shape[0] <= MAX_ROWS and x.dim() == 2 and x.dtype == w13.dtype == w2.dtype == torch.bfloat16 and x.is_cuda):  # fmt: skip
        STATE["stock"] += 1
        return C.stock_dense_mlp(x, w13, w2)
    out = p10d_hopper.run({"x": x, "w13": w13, "w2": w2}, None, **CONFIG)
    STATE["fused"] += 1
    if STATE["fused"] == 1:
        halo_start_patches.say(f"mlp fused path in use (first call: {x.shape[0]} rows)")
    if _SHADOW.should_check(STATE["fused"], x.is_cuda and torch.cuda.is_current_stream_capturing()):
        _SHADOW.record_rel_l2(x.shape[0], out, C.stock_dense_mlp(x, w13, w2))
    return out


def apply(module) -> None:
    from vllm.distributed import tensor_model_parallel_all_reduce  # noqa: PLC0415

    stock_forward = module.Gemma4MLP.forward

    def forward(self, x):
        gate_up, down = self.gate_up_proj, self.down_proj
        if not (C.is_plain_linear(gate_up) and C.is_plain_linear(down)) or getattr(down, "input_is_parallel", True) is not True:  # fmt: skip
            return stock_forward(self, x)
        out = torch.ops.halo.gemma4_dense_mlp(x, gate_up.weight, down.weight)
        return tensor_model_parallel_all_reduce(out) if (down.reduce_results and down.tp_size > 1) else out

    module.Gemma4MLP.forward = forward
