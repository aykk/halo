"""Gemma 4 fused forward patches: single-load QK/V-norm + RoPE and fused MoE decoder-layer sandwich norms.

Idempotent; a moved upstream signature fails loud, and an input off CUDA, off bf16, under autocast, with KV sharing,
with a KV cache or with per-layer inputs runs upstream's own forward. ``HALO_GEMMA4_KERNELS=0`` leaves upstream's
classes untouched.
"""

from __future__ import annotations

import functools
import inspect
import logging

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.kernels.gemma4_norms import (
    MAX_SANDWICH_HIDDEN_SIZE,
    SUPPORTED_NORM_ROPE_HEAD_DIMS,
    fused_gemma4_norm_rope,
    fused_gemma4_post_attn_dual_prenorm,
    fused_gemma4_post_ffn_dual_norm_scale,
)
from halo.kernels.head_logprobs import chunked_head_logprobs
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_gemma4_kernels"


def _norm_eps(norm: torch.nn.Module) -> float:
    return float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))


def _has_scale(norm: torch.nn.Module) -> bool:
    return bool(getattr(norm, "with_scale", True)) and getattr(norm, "weight", None) is not None


def _can_run_fused_attention(self, hidden_states: torch.Tensor, cache) -> bool:
    return (
        hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and not torch.is_autocast_enabled("cuda")
        and cache is None
        and not self.is_kv_shared_layer
        and not self.store_full_length_kv
        and self.head_dim in SUPPORTED_NORM_ROPE_HEAD_DIMS
        and _has_scale(self.q_norm)
        and _has_scale(self.k_norm)
        and not getattr(self.v_norm, "with_scale", True)
    )


def _can_run_fused_decoder_layer(self, hidden_states: torch.Tensor) -> bool:
    if not (
        hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and not torch.is_autocast_enabled("cuda")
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
    if not all(_has_scale(norm) for norm in norms):
        return False
    eps0 = _norm_eps(norms[0])
    return all(_norm_eps(norm) == eps0 for norm in norms[1:])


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

    q_raw = self.q_proj(hidden_states).view(hidden_shape)
    query_states = fused_gemma4_norm_rope(q_raw, self.q_norm.weight, cos, sin, _norm_eps(self.q_norm)).transpose(1, 2)

    k_raw = self.k_proj(hidden_states).view(hidden_shape)
    v_raw = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else k_raw
    key_states = fused_gemma4_norm_rope(k_raw, self.k_norm.weight, cos, sin, _norm_eps(self.k_norm)).transpose(1, 2)
    value_states = fused_gemma4_norm_rope(v_raw, None, None, None, _norm_eps(self.v_norm)).transpose(1, 2)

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
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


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
    eps = _norm_eps(self.post_attention_layernorm)
    residual = hidden_states
    attn_in = self.input_layernorm(hidden_states)
    attn_out, _ = self.self_attn(
        hidden_states=attn_in,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        shared_kv_states=shared_kv_states,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    h, h_mlp, h_moe = fused_gemma4_post_attn_dual_prenorm(
        residual,
        attn_out,
        self.post_attention_layernorm.weight,
        self.pre_feedforward_layernorm.weight,
        self.pre_feedforward_layernorm_2.weight,
        eps,
    )
    mlp_out = self.mlp(h_mlp)
    h_flat = h.reshape(-1, h.shape[-1])
    _, top_k_weights, top_k_index = self.router(h_flat)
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


def _install_attention_patch() -> None:
    owner = gemma4_modeling.Gemma4TextAttention
    stock = owner.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(
        stock, tuple(inspect.signature(_gemma4_attention_forward).parameters), "apply_gemma4_patches"
    )

    @functools.wraps(stock)
    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        shared_kv_states,
        cache=None,
        **kwargs,
    ):
        effective_cache = cache if cache is not None else kwargs.get("past_key_values")
        if _can_run_fused_attention(self, hidden_states, effective_cache):
            return _gemma4_attention_forward(
                self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs
            )
        return stock(self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(owner, forward)
    if is_global_main_process():
        logger.info("Patched Gemma4TextAttention.forward onto fused QK/V-norm + RoPE kernels")


def _install_decoder_layer_patch() -> None:
    owner = gemma4_modeling.Gemma4TextDecoderLayer
    stock = owner.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(
        stock, tuple(inspect.signature(_gemma4_decoder_layer_forward).parameters), "apply_gemma4_patches"
    )

    @functools.wraps(stock)
    def forward(
        self,
        hidden_states,
        per_layer_input=None,
        shared_kv_states=None,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        **kwargs,
    ):
        if _can_run_fused_decoder_layer(self, hidden_states):
            return _gemma4_decoder_layer_forward(
                self,
                hidden_states,
                per_layer_input=per_layer_input,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
        return stock(
            self,
            hidden_states,
            per_layer_input=per_layer_input,
            shared_kv_states=shared_kv_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(owner, forward)
    if is_global_main_process():
        logger.info("Patched Gemma4TextDecoderLayer.forward onto fused sandwich-norm kernels")


def _warm_gemma4_kernels(model: torch.nn.Module) -> None:
    """Compile every Gemma 4 fused Triton kernel once at load so no rank compiles mid-run."""
    config = getattr(model, "config", None)
    if config is None or not model_type_matches(config, "gemma4") or not torch.cuda.is_available():
        return
    text = text_config(config)
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    eps = float(getattr(text, "rms_norm_eps", 1e-6))

    head_dims = {
        module.head_dim
        for module in model.modules()
        if isinstance(getattr(module, "head_dim", None), int) and module.head_dim in SUPPORTED_NORM_ROPE_HEAD_DIMS
    }
    for dim in sorted(head_dims):
        x = torch.zeros((1, 8, 2, dim), device=device, dtype=torch.bfloat16, requires_grad=True)
        w = torch.ones(dim, device=device, dtype=torch.bfloat16, requires_grad=True)
        cos = torch.ones((1, 8, dim), device=device, dtype=torch.bfloat16)
        sin = torch.zeros((1, 8, dim), device=device, dtype=torch.bfloat16)
        fused_gemma4_norm_rope(x, w, cos, sin, eps).sum().backward()
        xv = torch.zeros((1, 8, 2, dim), device=device, dtype=torch.bfloat16, requires_grad=True)
        fused_gemma4_norm_rope(xv, None, None, None, eps).sum().backward()

    hidden_size = getattr(text, "hidden_size", 0)
    if (
        getattr(text, "enable_moe_block", False)
        and not getattr(text, "hidden_size_per_layer_input", 0)
        and 0 < hidden_size <= MAX_SANDWICH_HIDDEN_SIZE
    ):
        res = torch.zeros((8, hidden_size), device=device, dtype=torch.bfloat16, requires_grad=True)
        x1 = torch.zeros((8, hidden_size), device=device, dtype=torch.bfloat16, requires_grad=True)
        x2 = torch.zeros((8, hidden_size), device=device, dtype=torch.bfloat16, requires_grad=True)
        w1 = torch.ones(hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
        w2 = torch.ones(hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
        w3 = torch.ones(hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
        scalar = torch.ones(1, device=device, dtype=torch.bfloat16, requires_grad=True)
        h, h1, h2 = fused_gemma4_post_attn_dual_prenorm(res, x1, w1, w2, w3, eps)
        (h.sum() + h1.sum() + h2.sum()).backward()
        out = fused_gemma4_post_ffn_dual_norm_scale(res, x1, x2, w1, w2, w3, scalar, eps)
        out.sum().backward()

    vocab_size = getattr(text, "vocab_size", 0)
    if hidden_size > 0 and vocab_size >= 8192:
        softcap = getattr(text, "final_logit_softcapping", None)
        h_lm = torch.zeros((8, hidden_size), device=device, dtype=torch.bfloat16, requires_grad=True)
        w_lm = torch.zeros((8192, hidden_size), device=device, dtype=torch.bfloat16, requires_grad=True)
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
    """Install Gemma 4's fused QK/V-norm + RoPE and MoE sandwich-norm forwards and register their load-time warm-up."""
    if not gemma4_kernels_enabled():
        return
    _install_attention_patch()
    _install_decoder_layer_patch()
    register_kernel_warmup(_warm_gemma4_kernels)
