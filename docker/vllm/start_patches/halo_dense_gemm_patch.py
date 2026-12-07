"""the dense gemm patch of halo_start_patches: replaces Gemma4Attention's qkv_proj / q_proj / o_proj linear calls with
p7g_shape_opt2 (config 5: 1.156x / 1.085x / 1.132x cuBLAS at M=8/30/32, Gate-4 confirmed) at decode batches 1..48,
leaving M > 48 and prefill on stock F.linear so there is zero regression at M=64.

each linear runs as one opaque custom op (halo::gemma4_decode_linear) so torch.compile and cuda graphs capture it whole,
while RowParallelLinear's tp all-reduce on o_proj stays right after it. shadow checks (HALO_START_SHADOW) compare
against stock F.linear in eager calls only.
"""

import math

import halo_start_patches
import p7g_shape_opt2
import torch

CONFIG = p7g_shape_opt2.CONFIGS[5]
MAX_ROWS = 48
GEMM_TOLERANCE = 2e-2
SHADOW_FIRST, SHADOW_EVERY, SHADOW_REPORT = 300, 20, 100
STATE: dict = {"fused": 0, "stock": 0}
SHADOW: dict = {"checks": 0, "bad": 0, "max_rel_l2": 0.0, "rows": set(), "on": False}


def report() -> None:
    rows = sorted(SHADOW["rows"]) or [0]
    halo_start_patches.say(
        f"gemm shadow checks {SHADOW['checks']} bad {SHADOW['bad']} max_rel_l2 {SHADOW['max_rel_l2']!r} "
        f"rows {rows[0]}-{rows[-1]} fused {STATE['fused']} stock {STATE['stock']}"
    )


def shadow(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    reference = torch.nn.functional.linear(x, w)
    rel_l2 = float((out.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-30))
    bad = not math.isfinite(rel_l2) or rel_l2 > GEMM_TOLERANCE
    SHADOW["checks"] += 1
    SHADOW["bad"] += bad
    SHADOW["rows"].add(x.shape[0])
    SHADOW["max_rel_l2"] = rel_l2 if not math.isfinite(rel_l2) else max(SHADOW["max_rel_l2"], rel_l2)
    if bad or SHADOW["checks"] % SHADOW_REPORT == 1:
        report()


@torch.library.custom_op("halo::gemma4_decode_linear", mutates_args=())
def gemma4_decode_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if not (
        1 <= x.shape[0] <= MAX_ROWS
        and x.dim() == 2
        and x.dtype == w.dtype == torch.bfloat16
        and x.is_cuda
        and w.stride(1) == 1
    ):
        STATE["stock"] += 1
        return torch.nn.functional.linear(x, w)
    out = p7g_shape_opt2.run({"x": x, "w": w}, None, **CONFIG)
    STATE["fused"] += 1
    if STATE["fused"] == 1:
        halo_start_patches.say(f"gemm fused path in use (first call: {x.shape[0]} rows, [{w.shape[0]}x{w.shape[1]}])")
    capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
    if (
        not capturing
        and halo_start_patches.shadow_on(SHADOW, STATE["fused"], report)
        and (SHADOW["checks"] < SHADOW_FIRST or STATE["fused"] % SHADOW_EVERY == 0)
    ):
        shadow(x, w, out)
    return out


@gemma4_decode_linear.register_fake
def _(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x.new_empty(x.shape[0], w.shape[0])


def _is_plain_linear(layer) -> bool:
    return (
        type(getattr(layer, "quant_method", None)).__name__ == "UnquantizedLinearMethod"
        and getattr(layer, "bias", None) is None
    )


def apply(module) -> None:
    from vllm.distributed import tensor_model_parallel_all_reduce  # noqa: PLC0415 - worker-side import

    stock_forward = module.Gemma4Attention.forward

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        if self.is_kv_shared_layer:
            if not (_is_plain_linear(self.q_proj) and _is_plain_linear(self.o_proj)):
                return stock_forward(self, positions, hidden_states, **kwargs)
            if getattr(self.o_proj, "input_is_parallel", True) is not True:
                return stock_forward(self, positions, hidden_states, **kwargs)
            q = torch.ops.halo.gemma4_decode_linear(hidden_states, self.q_proj.weight)
            q = q.unflatten(-1, (self.num_heads, self.head_dim))
            q = self.q_norm(q)
            q = q.flatten(-2, -1)
            q, _ = self.rotary_emb(positions, q, None)
            attn_output = self.attn(q, None, None)
        else:
            if not (_is_plain_linear(self.qkv_proj) and _is_plain_linear(self.o_proj)):
                return stock_forward(self, positions, hidden_states, **kwargs)
            if getattr(self.o_proj, "input_is_parallel", True) is not True:
                return stock_forward(self, positions, hidden_states, **kwargs)
            qkv = torch.ops.halo.gemma4_decode_linear(hidden_states, self.qkv_proj.weight)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

            q = q.unflatten(-1, (self.num_heads, self.head_dim))
            q = self.q_norm(q)
            q = q.flatten(-2, -1)

            k = k.unflatten(-1, (self.num_kv_heads, self.head_dim))
            k = self.k_norm(k)
            k = k.flatten(-2, -1)
            q, k = self.rotary_emb(positions, q, k)

            v = v.unflatten(-1, (self.num_kv_heads, self.head_dim))
            v = self.v_norm(v)
            v = v.flatten(-2, -1)
            attn_output = self.attn(q, k, v)

        output = torch.ops.halo.gemma4_decode_linear(attn_output, self.o_proj.weight)
        if self.o_proj.reduce_results and self.o_proj.tp_size > 1:
            output = tensor_model_parallel_all_reduce(output)
        return output

    module.Gemma4Attention.forward = forward
