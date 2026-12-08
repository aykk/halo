"""Gemma 4 fused forward patches: RMSNorm, QK/V-norm + RoPE (with Hopper global ``w_k``-absorb), GeGLU MLP,
zero-atomic router top-k, and MoE decoder-layer sandwich norms.

Idempotent; a moved upstream signature fails loud, and an input off CUDA, off bf16, under autocast, with KV sharing,
with a KV cache or with per-layer inputs runs upstream's own forward. ``HALO_GEMMA4_KERNELS=0`` leaves upstream's
classes untouched.
"""

from __future__ import annotations

import functools
import inspect
import logging
import threading

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.hardware import is_hopper_gpu
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, is_gelu_tanh_activation
from halo.kernels.gemma4_norms import (
    MAX_ROUTER_EXPERTS,
    MAX_SANDWICH_HIDDEN_SIZE,
    SUPPORTED_NORM_ROPE_HEAD_DIMS,
    SUPPORTED_ROUTER_TOPK,
    fused_gemma4_kv_eq_norm_rope,
    fused_gemma4_norm_rope,
    fused_gemma4_post_attn_dual_prenorm,
    fused_gemma4_post_attn_quad_prenorm,
    fused_gemma4_post_ffn_dual_norm_scale,
    fused_gemma4_q_norm_rope_wk,
    fused_gemma4_rmsnorm,
    fused_gemma4_router_topk_scale,
)
from halo.kernels.head_logprobs import chunked_head_logprobs
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.hopper_d512_attention import HOPPER_D512_HEAD_DIM
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING, _PackedCausalMask
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_gemma4_kernels"
_PRE_SCALED_ROUTER_INPUT = threading.local()
_GELU_TANH_COMBINE = GluCombine.gelu_tanh()
_mlp_gelu_tanh_cache: dict[type, bool] = {}
_SDPA_ONLY_KWARGS = ("s_aux", "softcap", "position_bias")


def _norm_eps(norm: torch.nn.Module) -> float:
    return float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))


def _has_scale(norm: torch.nn.Module) -> bool:
    return bool(getattr(norm, "with_scale", True)) and getattr(norm, "weight", None) is not None


def _is_bf16_cuda_no_autocast(x: torch.Tensor) -> bool:
    return x.is_cuda and x.dtype == torch.bfloat16 and not torch.is_autocast_enabled("cuda")


class _MultiLinear(torch.autograd.Function):
    """Shared-input biasless CUDA projections whose backward accumulates ``dx`` in place via cuBLAS ``addmm``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, *weights: torch.Tensor):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1]).contiguous()
        ctx.save_for_backward(x2, *weights)
        ctx.orig_shape = orig_shape
        return tuple(torch.mm(x2, w.t()).view(*orig_shape[:-1], w.shape[0]) for w in weights)

    @staticmethod
    def backward(ctx, *grad_ys: torch.Tensor | None):
        x2, *weights = ctx.saved_tensors
        need_x, dx, dws = ctx.needs_input_grad[0], None, []
        for i, (g, w) in enumerate(zip(grad_ys, weights, strict=True)):
            if g is None:
                dws.append(None)
                continue
            g2 = g.reshape(-1, w.shape[0]).contiguous()
            if need_x:
                dx = torch.mm(g2, w) if dx is None else torch.addmm(dx, g2, w, out=dx)
            dws.append(torch.mm(g2.t(), x2) if ctx.needs_input_grad[i + 1] else None)
        return (dx.view(ctx.orig_shape) if dx is not None else None, *dws)


def _multi_linear(x: torch.Tensor, *projs: torch.nn.Module) -> tuple[torch.Tensor, ...]:
    if (
        x.is_cuda
        and not torch.is_autocast_enabled("cuda")
        and all(
            type(p) is torch.nn.Linear
            and p.bias is None
            and type(p.weight.data) is torch.Tensor
            and p.weight.dtype == x.dtype
            and not (p._forward_hooks or p._forward_pre_hooks or p._backward_hooks or p._backward_pre_hooks)
            for p in projs
        )
    ):
        return _MultiLinear.apply(x, *(p.weight for p in projs))
    return tuple(p(x) for p in projs)


def _can_run_fused_attention(self, hidden_states: torch.Tensor, cache) -> bool:
    return (
        _is_bf16_cuda_no_autocast(hidden_states)
        and cache is None
        and not self.is_kv_shared_layer
        and self.head_dim in SUPPORTED_NORM_ROPE_HEAD_DIMS
        and _has_scale(self.q_norm)
        and _has_scale(self.k_norm)
        and not getattr(self.v_norm, "with_scale", True)
    )


def _can_run_wk_absorb_attention(self, q_raw: torch.Tensor, k_raw: torch.Tensor, attention_mask, kwargs: dict) -> bool:
    rope_params = getattr(self.config, "rope_parameters", None) or {}
    full_rope = rope_params.get(getattr(self, "layer_type", "full_attention"), rope_params)
    return (
        self.head_dim == HOPPER_D512_HEAD_DIM
        and self.v_proj is None
        and not getattr(self, "is_sliding", False)
        and self.sliding_window is None
        and getattr(self, "is_causal", False)
        and not getattr(self.config, "num_kv_shared_layers", 0)
        and isinstance(attention_mask, _PackedCausalMask)
        and attention_mask.local_size is None
        and self.config._attn_implementation == SDPA_FLEX_SLIDING
        and is_hopper_gpu()
        and not torch.are_deterministic_algorithms_enabled()
        and not (self.attention_dropout if self.training else 0.0)
        and not kwargs.get("output_attentions", False)
        and all(kwargs.get(name) is None for name in _SDPA_ONLY_KWARGS)
        and _norm_eps(self.k_norm) == _norm_eps(self.v_norm)
        and self.q_norm.weight.shape == (HOPPER_D512_HEAD_DIM,)
        and self.k_norm.weight.shape == (HOPPER_D512_HEAD_DIM,)
        and isinstance(full_rope, dict)
        and full_rope.get("rope_type") == "proportional"
        and float(full_rope.get("partial_rotary_factor", 0.0)) == 0.25
        and sdpa_flex_sliding.supports_hopper_d512_attention(
            q_raw.transpose(1, 2), k_raw.transpose(1, 2), k_raw.transpose(1, 2)
        )
    )


def _can_run_fused_decoder_layer(self, hidden_states: torch.Tensor) -> bool:
    if not (
        _is_bf16_cuda_no_autocast(hidden_states)
        and self.enable_moe_block
        and not self.hidden_size_per_layer_input
        and hidden_states.shape[-1] <= MAX_SANDWICH_HIDDEN_SIZE
    ):
        return False
    norms = (
        self.post_attention_layernorm,
        self.pre_feedforward_layernorm,
        self.pre_feedforward_layernorm_2,
        self.post_feedforward_layernorm_1,
        self.post_feedforward_layernorm_2,
        self.post_feedforward_layernorm,
    )
    eps0 = _norm_eps(norms[0])
    return all(_has_scale(n) and _norm_eps(n) == eps0 for n in norms)


def _can_run_fused_rmsnorm(self, x: torch.Tensor) -> bool:
    if not (_is_bf16_cuda_no_autocast(x) and x.shape[-1] <= MAX_SANDWICH_HIDDEN_SIZE):
        return False
    if not getattr(self, "with_scale", True):
        return True
    w = getattr(self, "weight", None)
    return w is not None and w.shape == (x.shape[-1],) and w.device == x.device


def _can_run_fused_mlp(self, x: torch.Tensor) -> bool:
    if not (_is_bf16_cuda_no_autocast(x) and fused_glu_enabled()):
        return False
    act = getattr(self, "act_fn", None)
    if act is None:
        return False
    key = type(act)
    cached = _mlp_gelu_tanh_cache.get(key)
    if cached is None:
        cached = _mlp_gelu_tanh_cache[key] = is_gelu_tanh_activation(act)
    return cached


def _can_run_fused_router(self, hidden_states: torch.Tensor) -> bool:
    pre_scaled = getattr(_PRE_SCALED_ROUTER_INPUT, "tensor", None)
    return (pre_scaled is not None and hidden_states is pre_scaled) or _is_bf16_cuda_no_autocast(hidden_states)


def _can_run_fused_router_topk(self, scores: torch.Tensor) -> bool:
    n_exp, top_k, scale = scores.shape[-1], self.config.top_k_experts, getattr(self, "per_expert_scale", None)
    return (
        _is_bf16_cuda_no_autocast(scores)
        and 0 < n_exp <= MAX_ROUTER_EXPERTS
        and top_k in SUPPORTED_ROUTER_TOPK
        and top_k <= n_exp
        and scale is not None
        and scale.shape == (n_exp,)
        and scale.device == scores.device
    )


def _can_fuse_router_prenorm(self, hidden_states: torch.Tensor, eps: float) -> bool:
    router = getattr(self, "router", None)
    if router is None or not getattr(type(router).forward, _PATCHED_ATTR, False):
        return False
    scale, root, norm = (
        getattr(router, "scale", None),
        getattr(router, "scalar_root_size", None),
        getattr(router, "norm", None),
    )
    return (
        scale is not None
        and root is not None
        and norm is not None
        and not getattr(norm, "with_scale", True)
        and _norm_eps(norm) == eps
        and scale.shape == (hidden_states.shape[-1],)
        and scale.device == hidden_states.device
        and (not isinstance(root, torch.Tensor) or root.numel() == 1)
    )


@takes_legacy_cache_names
def _gemma4_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: torch.Tensor,
    attention_mask: torch.Tensor | None,
    shared_kv_states,
    cache=None,
    **kwargs,
):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings
    if self.v_proj is not None:
        q_lin, k_lin, v_lin = _multi_linear(hidden_states, self.q_proj, self.k_proj, self.v_proj)
        q_raw, k_raw, v_raw = q_lin.view(hidden_shape), k_lin.view(hidden_shape), v_lin.view(hidden_shape)
    else:
        q_lin, k_lin = _multi_linear(hidden_states, self.q_proj, self.k_proj)
        q_raw, k_raw = q_lin.view(hidden_shape), k_lin.view(hidden_shape)
        v_raw = k_raw

    attn_kwargs = kwargs
    if _can_run_wk_absorb_attention(self, q_raw, k_raw, attention_mask, kwargs):
        query_states = fused_gemma4_q_norm_rope_wk(
            q_raw, self.q_norm.weight, self.k_norm.weight, cos, sin, _norm_eps(self.q_norm)
        ).transpose(1, 2)
        k_rot, v_perm = fused_gemma4_kv_eq_norm_rope(k_raw, self.k_norm.weight, cos, sin, _norm_eps(self.k_norm))
        key_states, value_states = k_rot.transpose(1, 2), v_perm.transpose(1, 2)
        attn_kwargs = {**kwargs, "_gemma4_keqv_perm": True}
    else:
        query_states = fused_gemma4_norm_rope(q_raw, self.q_norm.weight, cos, sin, _norm_eps(self.q_norm)).transpose(
            1, 2
        )
        key_states = fused_gemma4_norm_rope(k_raw, self.k_norm.weight, cos, sin, _norm_eps(self.k_norm)).transpose(
            1, 2
        )
        value_states = fused_gemma4_norm_rope(v_raw, None, None, None, _norm_eps(self.v_norm)).transpose(1, 2)
        if self.store_full_length_kv and shared_kv_states is not None:
            shared_kv_states[self.layer_type] = (key_states, value_states)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, gemma4_modeling.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **attn_kwargs,
    )
    return self.o_proj(attn_output.reshape(*input_shape, -1).contiguous()), attn_weights


def _gemma4_rmsnorm_forward(self, x: torch.Tensor) -> torch.Tensor:
    return fused_gemma4_rmsnorm(x, self.weight if getattr(self, "with_scale", True) else None, _norm_eps(self))


def _gemma4_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    gate, up = _multi_linear(x, self.gate_proj, self.up_proj)
    return self.down_proj(_GELU_TANH_COMBINE(gate, up))


def _gemma4_router_forward(self, hidden_states: torch.Tensor):
    pre_scaled = getattr(_PRE_SCALED_ROUTER_INPUT, "tensor", None)
    if pre_scaled is None or hidden_states is not pre_scaled:
        hidden_states = self.norm(hidden_states) * self.scale * self.scalar_root_size
    expert_scores = self.proj(hidden_states)
    if _can_run_fused_router_topk(self, expert_scores):
        return fused_gemma4_router_topk_scale(expert_scores, self.per_expert_scale, self.config.top_k_experts)
    probs = torch.nn.functional.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(probs, k=self.config.top_k_experts, dim=-1)
    top_k_weights = (top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)) * self.per_expert_scale[top_k_index]
    return probs, top_k_weights, top_k_index


@takes_legacy_cache_names
def _gemma4_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    per_layer_input: torch.Tensor | None = None,
    shared_kv_states=None,
    position_embeddings: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    eps, residual = _norm_eps(self.post_attention_layernorm), hidden_states
    attn_out, _ = self.self_attn(
        hidden_states=self.input_layernorm(hidden_states),
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        shared_kv_states=shared_kv_states,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    if _can_fuse_router_prenorm(self, hidden_states, eps):
        root = self.router.scalar_root_size
        h, h_mlp, h_moe, h_router = fused_gemma4_post_attn_quad_prenorm(
            residual,
            attn_out,
            self.post_attention_layernorm.weight,
            self.pre_feedforward_layernorm.weight,
            self.pre_feedforward_layernorm_2.weight,
            self.router.scale,
            float(root.item()) if isinstance(root, torch.Tensor) else float(root),
            eps,
        )
        mlp_out = self.mlp(h_mlp)
        h_router_flat = h_router.reshape(-1, h_router.shape[-1])
        prev = getattr(_PRE_SCALED_ROUTER_INPUT, "tensor", None)
        _PRE_SCALED_ROUTER_INPUT.tensor = h_router_flat
        try:
            _, top_k_weights, top_k_index = self.router(h_router_flat)
        finally:
            _PRE_SCALED_ROUTER_INPUT.tensor = prev
    else:
        h, h_mlp, h_moe = fused_gemma4_post_attn_dual_prenorm(
            residual,
            attn_out,
            self.post_attention_layernorm.weight,
            self.pre_feedforward_layernorm.weight,
            self.pre_feedforward_layernorm_2.weight,
            eps,
        )
        mlp_out = self.mlp(h_mlp)
        _, top_k_weights, top_k_index = self.router(h.reshape(-1, h.shape[-1]))
    moe_out = self.experts(h_moe.reshape(-1, h_moe.shape[-1]), top_k_index, top_k_weights).reshape(h.shape)
    return fused_gemma4_post_ffn_dual_norm_scale(
        h,
        mlp_out,
        moe_out,
        self.post_feedforward_layernorm_1.weight,
        self.post_feedforward_layernorm_2.weight,
        self.post_feedforward_layernorm.weight,
        self.layer_scalar,
        eps,
    )


def _patch_forward(owner: type, expected_params: tuple[str, ...], fast_fn, predicate, msg: str) -> None:
    stock = owner.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(stock, expected_params, "apply_gemma4_patches")

    @functools.wraps(stock)
    def forward(self, *args, **kwargs):
        return fast_fn(self, *args, **kwargs) if predicate(self, args, kwargs) else stock(self, *args, **kwargs)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(owner, forward)
    if is_global_main_process():
        logger.info(msg)


def _warm_gemma4_kernels(model: torch.nn.Module) -> None:
    """Compile every Gemma 4 fused Triton kernel once at load so no rank compiles mid-run."""
    config = getattr(model, "config", None)
    if config is None or not model_type_matches(config, "gemma4") or not torch.cuda.is_available():
        return
    text = text_config(config)
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    eps = float(getattr(text, "rms_norm_eps", 1e-6))

    def _bf(fn, *shape, grad: bool = True) -> torch.Tensor:
        return fn(shape, device=device, dtype=torch.bfloat16, requires_grad=grad)

    head_dims = {
        m.head_dim
        for m in model.modules()
        if isinstance(getattr(m, "head_dim", None), int) and m.head_dim in SUPPORTED_NORM_ROPE_HEAD_DIMS
    }
    for dim in sorted(head_dims):
        cos, sin = _bf(torch.ones, 1, 8, dim, grad=False), _bf(torch.zeros, 1, 8, dim, grad=False)
        fused_gemma4_norm_rope(_bf(torch.zeros, 1, 8, 2, dim), _bf(torch.ones, dim), cos, sin, eps).sum().backward()
        fused_gemma4_norm_rope(_bf(torch.zeros, 1, 8, 2, dim), None, None, None, eps).sum().backward()
        if dim == HOPPER_D512_HEAD_DIM and getattr(text, "attention_k_eq_v", False):
            fused_gemma4_q_norm_rope_wk(
                _bf(torch.zeros, 1, 8, 2, dim), _bf(torch.ones, dim), _bf(torch.ones, dim), cos, sin, eps
            ).sum().backward()
            kr, vp = fused_gemma4_kv_eq_norm_rope(_bf(torch.zeros, 1, 8, 2, dim), _bf(torch.ones, dim), cos, sin, eps)
            (kr.sum() + vp.sum()).backward()

    h_dim = getattr(text, "hidden_size", 0)
    if 0 < h_dim <= MAX_SANDWICH_HIDDEN_SIZE:
        fused_gemma4_rmsnorm(_bf(torch.zeros, 8, h_dim), _bf(torch.ones, h_dim), eps).sum().backward()
        fused_gemma4_rmsnorm(_bf(torch.zeros, 8, h_dim), None, eps).sum().backward()

    inter = getattr(text, "intermediate_size", 0)
    if inter > 0 and fused_glu_enabled():
        _GELU_TANH_COMBINE(_bf(torch.zeros, 8, inter), _bf(torch.zeros, 8, inter)).sum().backward()

    if (
        getattr(text, "enable_moe_block", False)
        and not getattr(text, "hidden_size_per_layer_input", 0)
        and 0 < h_dim <= MAX_SANDWICH_HIDDEN_SIZE
    ):
        res, x1, x2 = (_bf(torch.zeros, 8, h_dim) for _ in range(3))
        w1, w2, w3, w4 = (_bf(torch.ones, h_dim) for _ in range(4))
        h, h1, h2 = fused_gemma4_post_attn_dual_prenorm(res, x1, w1, w2, w3, eps)
        (h.sum() + h1.sum() + h2.sum()).backward()
        hq, hq1, hq2, hqr = fused_gemma4_post_attn_quad_prenorm(res, x1, w1, w2, w3, w4, h_dim**-0.5, eps)
        (hq.sum() + hq1.sum() + hq2.sum() + hqr.sum()).backward()
        fused_gemma4_post_ffn_dual_norm_scale(res, x1, x2, w1, w2, w3, _bf(torch.ones, 1), eps).sum().backward()

        n_exp, top_k = getattr(text, "num_experts", 0), getattr(text, "top_k_experts", 0)
        if 0 < n_exp <= MAX_ROUTER_EXPERTS and top_k in SUPPORTED_ROUTER_TOPK and top_k <= n_exp:
            _, rw, _ = fused_gemma4_router_topk_scale(_bf(torch.zeros, 8, n_exp), _bf(torch.ones, n_exp), top_k)
            rw.sum().backward()
            rp, rw2, _ = fused_gemma4_router_topk_scale(_bf(torch.zeros, 8, n_exp), _bf(torch.ones, n_exp), top_k)
            (rp.sum() + rw2.sum()).backward()

    if h_dim > 0 and getattr(text, "vocab_size", 0) >= 8192:
        softcap = getattr(text, "final_logit_softcapping", None)
        h_lm, w_lm = _bf(torch.zeros, 8, h_dim), _bf(torch.zeros, 8192, h_dim)
        t_lm = torch.zeros((8,), device=device, dtype=torch.long)
        for compute_entropy in (False, True):
            lp, _ = chunked_head_logprobs(
                h_lm, w_lm, t_lm, None, 1.0, softcap=softcap, compute_entropy=compute_entropy
            )
            if not compute_entropy:
                lp.sum().backward()


def gemma4_kernels_enabled() -> bool:
    return env_flag("HALO_GEMMA4_KERNELS", True)


def apply_gemma4_patches() -> None:
    """Install Gemma 4's fused RMSNorm, attention, MLP GeGLU, router, and MoE sandwich-norm forwards."""
    if not gemma4_kernels_enabled():
        return
    for owner, params, fast_fn, pred, msg in (
        (
            gemma4_modeling.Gemma4RMSNorm,
            ("self", "hidden_states"),
            _gemma4_rmsnorm_forward,
            lambda self, a, kw: _can_run_fused_rmsnorm(self, a[0] if a else kw["hidden_states"]),
            "Patched Gemma4RMSNorm.forward onto fused Triton RMSNorm kernel",
        ),
        (
            gemma4_modeling.Gemma4TextAttention,
            tuple(inspect.signature(_gemma4_attention_forward).parameters),
            _gemma4_attention_forward,
            lambda self, a, kw: _can_run_fused_attention(
                self,
                a[0] if a else kw["hidden_states"],
                (a[4] if len(a) > 4 else kw.get("cache"))
                if (len(a) > 4 or kw.get("cache") is not None)
                else kw.get("past_key_values"),
            ),
            "Patched Gemma4TextAttention.forward onto fused QK/V-norm + RoPE kernels",
        ),
        (
            gemma4_modeling.Gemma4TextMLP,
            ("self", "x"),
            _gemma4_mlp_forward,
            lambda self, a, kw: _can_run_fused_mlp(self, a[0] if a else kw["x"]),
            "Patched Gemma4TextMLP.forward onto fused GeGLU kernel",
        ),
        (
            gemma4_modeling.Gemma4TextRouter,
            ("self", "hidden_states"),
            _gemma4_router_forward,
            lambda self, a, kw: _can_run_fused_router(self, a[0] if a else kw["hidden_states"]),
            "Patched Gemma4TextRouter.forward onto fused quad-prenorm + top-k kernels",
        ),
        (
            gemma4_modeling.Gemma4TextDecoderLayer,
            tuple(inspect.signature(_gemma4_decoder_layer_forward).parameters),
            _gemma4_decoder_layer_forward,
            lambda self, a, kw: _can_run_fused_decoder_layer(self, a[0] if a else kw["hidden_states"]),
            "Patched Gemma4TextDecoderLayer.forward onto fused sandwich-norm kernels",
        ),
    ):
        _patch_forward(owner, params, fast_fn, pred, msg)
    register_kernel_warmup(_warm_gemma4_kernels)
