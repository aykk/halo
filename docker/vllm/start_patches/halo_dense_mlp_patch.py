"""the mlp patch of halo_start_patches: vllm 0.32.0's Gemma4MLP (vllm/model_executor/models/gemma4.py:256-286) runs
gate_up (MergedColumnParallelLinear, F.linear), GeluAndMul("tanh") (torch.ops._C.gelu_tanh_and_mul) and down
(RowParallelLinear, F.linear, then the tp all-reduce). p3c_splitk_bands.py (kernels/candidates/, pass 3c of the kernel
swarm, climbed from pass 2d's d2_splitk3; HF job 6b168c68, config 1: 361.4 us a decode step against stock's 593.7 at 30
rows on one H200, 1.64x / 1.66x / 1.72x / 1.49x at 30 / 32 / 8 / 64 rows, inside the harness's error bands against fp32
truth) runs the three as one split-k gate/up, the activation and down, with token tiles picked from the batch.

the forward becomes one opaque custom op (halo::gemma4_dense_mlp, so torch.compile and the cuda graphs take it as a
whole) followed by down_proj's own all-reduce, kept where RowParallelLinear does it. inside the op, 1 to MAX_ROWS rows of
bf16 run the fused kernels and every other batch (prefill) runs stock's three calls; a quantized or biased layer keeps
stock's forward. the fused output is the rank's partial sum, rounded as p3c_splitk_bands rounds it: not bit-equal to stock's. the
first server measurement (bundle-d, HF 6b168d02) ran d2_splitk3's config 3 here.

the shadow flag (halo_start_patches.shadow_flag) also runs stock beside the fused path and reports the relative l2 gap
and any check over MLP_TOLERANCE, in eager calls only: a cuda graph replays without python, and a check cannot read a
gpu value while a graph is being captured.
"""

import math

import halo_start_patches
import p3c_splitk_bands
import torch

CONFIG = p3c_splitk_bands.CONFIGS[1]
MAX_ROWS = 64
# fused against stock: two sets of bf16 roundings, each within 1.25x of stock's own ~4e-3 against fp32 truth
MLP_TOLERANCE = 2e-2
SHADOW_FIRST, SHADOW_EVERY, SHADOW_REPORT = 300, 10, 100
STATE: dict = {"fused": 0, "stock": 0}
SHADOW: dict = {"checks": 0, "bad": 0, "max_rel_l2": 0.0, "rows": set(), "on": False}


def stock_mlp(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    gate_up = torch.nn.functional.linear(x, w13)
    act = torch.empty(gate_up.shape[0], gate_up.shape[1] // 2, dtype=gate_up.dtype, device=gate_up.device)
    torch.ops._C.gelu_tanh_and_mul(act, gate_up)
    return torch.nn.functional.linear(act, w2)


def shadow(x, w13, w2, out) -> None:
    reference = stock_mlp(x, w13, w2)
    rel_l2 = float((out.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-30))
    bad = not math.isfinite(rel_l2) or rel_l2 > MLP_TOLERANCE
    SHADOW["checks"] += 1
    SHADOW["bad"] += bad
    SHADOW["rows"].add(x.shape[0])
    SHADOW["max_rel_l2"] = rel_l2 if not math.isfinite(rel_l2) else max(SHADOW["max_rel_l2"], rel_l2)
    if bad or SHADOW["checks"] % SHADOW_REPORT == 1:
        report()


def report() -> None:
    rows = sorted(SHADOW["rows"]) or [0]
    halo_start_patches.say(
        f"mlp shadow checks {SHADOW['checks']} bad {SHADOW['bad']} max_rel_l2 {SHADOW['max_rel_l2']!r} "
        f"rows {rows[0]}-{rows[-1]} fused {STATE['fused']} stock {STATE['stock']}"
    )


@torch.library.custom_op("halo::gemma4_dense_mlp", mutates_args=())
def gemma4_dense_mlp(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    if not (1 <= x.shape[0] <= MAX_ROWS and x.dim() == 2 and x.dtype == w13.dtype == w2.dtype == torch.bfloat16
            and x.is_cuda):  # fmt: skip
        STATE["stock"] += 1
        return stock_mlp(x, w13, w2)
    out = p3c_splitk_bands.run({"x": x, "w13": w13, "w2": w2}, None, **CONFIG)
    STATE["fused"] += 1
    if STATE["fused"] == 1:
        halo_start_patches.say(f"mlp fused path in use (first call: {x.shape[0]} rows)")
    capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
    if (
        not capturing
        and halo_start_patches.shadow_on(SHADOW, STATE["fused"], report)
        and (SHADOW["checks"] < SHADOW_FIRST or STATE["fused"] % SHADOW_EVERY == 0)
    ):
        shadow(x, w13, w2, out)
    return out


@gemma4_dense_mlp.register_fake
def _(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    return x.new_empty(x.shape[0], w2.shape[0])


def apply(module) -> None:
    from vllm.distributed import tensor_model_parallel_all_reduce  # noqa: PLC0415 - a worker-side import

    stock_forward = module.Gemma4MLP.forward

    def forward(self, x):
        gate_up, down = self.gate_up_proj, self.down_proj
        plain = all(type(layer.quant_method).__name__ == "UnquantizedLinearMethod" and getattr(layer, "bias", None)
                    is None for layer in (gate_up, down))  # fmt: skip
        if not plain or getattr(down, "input_is_parallel", True) is not True:
            return stock_forward(self, x)
        out = torch.ops.halo.gemma4_dense_mlp(x, gate_up.weight, down.weight)
        if down.reduce_results and down.tp_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out

    module.Gemma4MLP.forward = forward
