"""Dense GEMM patch of halo_start_patches: replaces Gemma4Attention qkv_proj / q_proj / o_proj linear calls
with p9g_hopper via opaque custom op `halo::gemma4_decode_linear` at decode batches 1..64 (for M > 64 cuBLASLt
single-pass beats p9g_hopper's MP=64 2-tile schedule by 0.20-0.41 ms/step).
"""

from __future__ import annotations

import halo_start_patches
import p9g_hopper
import torch
from _common import Shadow, custom_op, is_plain_linear

CONFIG, MAX_ROWS = p9g_hopper.CONFIGS[0], 64
STATE: dict = {"fused": 0, "stock": 0}
_SHADOW = Shadow("gemm", STATE, tol=2e-2, first=300, every=20, report_every=100)
SHADOW, report = _SHADOW.data, _SHADOW.report


@custom_op("halo::gemma4_decode_linear", lambda x, w: x.new_empty(x.shape[0], w.shape[0]))
def gemma4_decode_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if not (1 <= x.shape[0] <= MAX_ROWS and x.dim() == 2 and x.dtype == w.dtype == torch.bfloat16 and x.is_cuda and w.stride(1) == 1):  # fmt: skip
        STATE["stock"] += 1
        return torch.nn.functional.linear(x, w)
    out = p9g_hopper.run({"x": x, "w": w}, None, **CONFIG)
    STATE["fused"] += 1
    if STATE["fused"] == 1:
        halo_start_patches.say(f"gemm fused path in use (first call: {x.shape[0]} rows, [{w.shape[0]}x{w.shape[1]}])")
    if _SHADOW.should_check(STATE["fused"], capturing=torch.cuda.is_current_stream_capturing()):
        _SHADOW.record_rel_l2(x.shape[0], out, torch.nn.functional.linear(x, w))
    return out


def apply(module) -> None:
    from vllm.distributed import tensor_model_parallel_all_reduce  # noqa: PLC0415

    stock_forward = module.Gemma4Attention.forward

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        proj = self.q_proj if self.is_kv_shared_layer else self.qkv_proj
        if not (is_plain_linear(proj) and is_plain_linear(self.o_proj)) or getattr(self.o_proj, "input_is_parallel", True) is not True:  # fmt: skip
            return stock_forward(self, positions, hidden_states, **kwargs)
        if self.is_kv_shared_layer:
            q = torch.ops.halo.gemma4_decode_linear(hidden_states, self.q_proj.weight)
            q, _ = self.rotary_emb(positions, self.q_norm(q.unflatten(-1, (self.num_heads, self.head_dim))).flatten(-2, -1), None)  # fmt: skip
            attn_output = self.attn(q, None, None)
        else:
            q, k, v = torch.ops.halo.gemma4_decode_linear(hidden_states, self.qkv_proj.weight).split([self.q_size, self.kv_size, self.kv_size], dim=-1)  # fmt: skip
            q = self.q_norm(q.unflatten(-1, (self.num_heads, self.head_dim))).flatten(-2, -1)
            k = self.k_norm(k.unflatten(-1, (self.num_kv_heads, self.head_dim))).flatten(-2, -1)
            q, k = self.rotary_emb(positions, q, k)
            v = self.v_norm(v.unflatten(-1, (self.num_kv_heads, self.head_dim))).flatten(-2, -1)
            attn_output = self.attn(q, k, v)
        output = torch.ops.halo.gemma4_decode_linear(attn_output, self.o_proj.weight)
        return tensor_model_parallel_all_reduce(output) if (self.o_proj.reduce_results and self.o_proj.tp_size > 1) else output  # fmt: skip

    module.Gemma4Attention.forward = forward
