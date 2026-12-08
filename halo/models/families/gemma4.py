"""Gemma 4 fused forward patches: RMSNorm, token-major QKV norm+RoPE (with Hopper global ``w_k``-absorb), GeGLU MLP,
zero-barrier router top-k, MoE sandwich norms, and fast Hopper packed-mask / RoPE entry. ``HALO_GEMMA4_KERNELS=0``
disables patching.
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
from halo.kernels.fused_glu import fused_glu_enabled, is_gelu_tanh_activation
from halo.kernels.gemma4_norms import (
    MAX_ROUTER_EXPERTS,
    MAX_SANDWICH_HIDDEN_SIZE,
    SUPPORTED_NORM_ROPE_HEAD_DIMS,
    SUPPORTED_ROUTER_TOPK,
    _get_norms_cuda_ext,
    extract_packed_cu_seqlens_cuda,
    fused_gemma4_geglu,
    fused_gemma4_keqv_qkv_norm_rope,
    fused_gemma4_post_attn_dual_prenorm,
    fused_gemma4_post_attn_quad_prenorm,
    fused_gemma4_post_ffn_dual_norm_scale,
    fused_gemma4_qkv_norm_rope,
    fused_gemma4_rmsnorm,
    fused_gemma4_rotary_emb,
    fused_gemma4_router_topk_scale,
)
from halo.kernels.head_logprobs import chunked_head_logprobs
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.hopper_d512_attention import HOPPER_D512_HEAD_DIM, HOPPER_D512_ROT_DIM
from halo.models.attention.layout import resolve_head_dim
from halo.models.attention.prefix_tree import TreeCausalMask, get_active_tree_attention_mask
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING, _PackedCausalMask
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_gemma4_kernels"
_PRE_SCALED_ROUTER_INPUT = threading.local()
_mlp_gelu_tanh_cache: dict[type, bool] = {}
_SDPA_ONLY_KWARGS = ("s_aux", "softcap", "position_bias")


def _norm_eps(norm: torch.nn.Module) -> float:
    return float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))


def _has_scale(norm: torch.nn.Module) -> bool:
    return bool(getattr(norm, "with_scale", True)) and getattr(norm, "weight", None) is not None


def _bf16_cuda(x: torch.Tensor) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and not torch.is_autocast_enabled("cuda")
    )


class _MultiLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, *weights: torch.Tensor):
        sh = x.shape
        x2 = x.reshape(-1, sh[-1]).contiguous()
        ctx.save_for_backward(x2, *weights)
        ctx.sh = sh
        return tuple(torch.mm(x2, w.t()).view(*sh[:-1], w.shape[0]) for w in weights)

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
        return (dx.view(ctx.sh) if dx is not None else None, *dws)


def _is_plain_linear(p: torch.nn.Module, dtype: torch.dtype) -> bool:
    return (
        type(p) is torch.nn.Linear
        and p.bias is None
        and type(p.weight.data) is torch.Tensor
        and p.weight.dtype == dtype
        and not (p._forward_hooks or p._forward_pre_hooks or p._backward_hooks or p._backward_pre_hooks)
    )


def _multi_linear(x: torch.Tensor, *projs: torch.nn.Module) -> tuple[torch.Tensor, ...]:
    ok = x.is_cuda and not torch.is_autocast_enabled("cuda") and all(_is_plain_linear(p, x.dtype) for p in projs)
    return _MultiLinear.apply(x, *(p.weight for p in projs)) if ok else tuple(p(x) for p in projs)


class _FusedGemma4DenseMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
        sh = x.shape
        x2 = x.reshape(-1, sh[-1]).contiguous()
        gate, up = torch.mm(x2, w_gate.t()), torch.mm(x2, w_up.t())
        h = torch.empty_like(gate)
        if gate.numel() > 0:
            _get_norms_cuda_ext().geglu_sep_fwd_u4(gate, up, h)
        out = torch.mm(h, w_down.t())
        if any(ctx.needs_input_grad[:4]):
            ctx.save_for_backward(x2, gate, up, h, w_gate, w_up, w_down)
            ctx.sh = sh
        return out.view(*sh[:-1], w_down.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x2, gate, up, h, w_gate, w_up, w_down = ctx.saved_tensors
        need_x, need_wg, need_wu, need_wd = ctx.needs_input_grad[:4]
        do2 = grad_output.reshape(-1, w_down.shape[0]).contiguous()
        dw_down = torch.mm(do2.t(), h) if need_wd else None
        if not (need_x or need_wg or need_wu):
            return None, None, None, dw_down
        dh = torch.mm(do2, w_down)
        dg, du = torch.empty_like(gate), torch.empty_like(up)
        if gate.numel() > 0:
            _get_norms_cuda_ext().geglu_sep_bwd_u4(gate, up, dh, dg, du)
        dx = torch.addmm(torch.mm(dg, w_gate), du, w_up) if need_x else None
        dw_gate = torch.mm(dg.t(), x2) if need_wg else None
        dw_up = torch.mm(du.t(), x2) if need_wu else None
        return dx.view(ctx.sh) if dx is not None else None, dw_gate, dw_up, dw_down


def _can_run_fused_attention(self, x: torch.Tensor, cache) -> bool:
    return (
        _bf16_cuda(x)
        and cache is None
        and not self.is_kv_shared_layer
        and self.head_dim in SUPPORTED_NORM_ROPE_HEAD_DIMS
        and _has_scale(self.q_norm)
        and _has_scale(self.k_norm)
        and not getattr(self.v_norm, "with_scale", True)
    )


def _can_run_wk_absorb(self, q_raw: torch.Tensor, k_raw: torch.Tensor, mask, kwargs: dict) -> bool:
    rope = (getattr(self.config, "rope_parameters", None) or {}).get(getattr(self, "layer_type", "full_attention"), {})
    return (
        self.head_dim == HOPPER_D512_HEAD_DIM
        and self.v_proj is None
        and not getattr(self, "is_sliding", False)
        and self.sliding_window is None
        and getattr(self, "is_causal", False)
        and not getattr(self.config, "num_kv_shared_layers", 0)
        and isinstance(mask, (_PackedCausalMask, TreeCausalMask))
        and mask.local_size is None
        and self.config._attn_implementation == SDPA_FLEX_SLIDING
        and is_hopper_gpu()
        and not torch.are_deterministic_algorithms_enabled()
        and not (self.attention_dropout if self.training else 0.0)
        and not kwargs.get("output_attentions", False)
        and all(kwargs.get(n) is None for n in _SDPA_ONLY_KWARGS)
        and _norm_eps(self.k_norm) == _norm_eps(self.v_norm)
        and self.q_norm.weight.shape == self.k_norm.weight.shape == (HOPPER_D512_HEAD_DIM,)
        and isinstance(rope, dict)
        and rope.get("rope_type") == "proportional"
        and float(rope.get("partial_rotary_factor", 0.0)) == 0.25
        and sdpa_flex_sliding.supports_hopper_d512_attention(
            q_raw.transpose(1, 2),
            k_raw[..., :HOPPER_D512_ROT_DIM].transpose(1, 2),
            k_raw.transpose(1, 2),
            keqv_perm=True,
        )
    )


def _can_run_fused_decoder_layer(self, x: torch.Tensor) -> bool:
    if not (
        _bf16_cuda(x)
        and self.enable_moe_block
        and not self.hidden_size_per_layer_input
        and x.shape[-1] <= MAX_SANDWICH_HIDDEN_SIZE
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
    return all(_has_scale(n) and _norm_eps(n) == _norm_eps(norms[0]) for n in norms)


def _can_run_fused_rmsnorm(self, x: torch.Tensor) -> bool:
    w = getattr(self, "weight", None)
    return (
        _bf16_cuda(x)
        and x.shape[-1] <= MAX_SANDWICH_HIDDEN_SIZE
        and (
            not getattr(self, "with_scale", True)
            or (w is not None and w.shape == (x.shape[-1],) and w.device == x.device)
        )
    )


def _can_run_fused_mlp(self, x: torch.Tensor) -> bool:
    act = getattr(self, "act_fn", None)
    if not (_bf16_cuda(x) and fused_glu_enabled()) or act is None:
        return False
    if type(act) not in _mlp_gelu_tanh_cache:
        _mlp_gelu_tanh_cache[type(act)] = is_gelu_tanh_activation(act)
    return _mlp_gelu_tanh_cache[type(act)]


def _can_run_fused_router(self, x: torch.Tensor) -> bool:
    return (x is not None and x is getattr(_PRE_SCALED_ROUTER_INPUT, "tensor", None)) or _bf16_cuda(x)


def _can_fuse_router_prenorm(self, x: torch.Tensor, eps: float) -> bool:
    rtr = getattr(self, "router", None)
    if rtr is None or not getattr(type(rtr).forward, _PATCHED_ATTR, False):
        return False
    sc, root, nm = getattr(rtr, "scale", None), getattr(rtr, "scalar_root_size", None), getattr(rtr, "norm", None)
    return (
        sc is not None
        and root is not None
        and nm is not None
        and not getattr(nm, "with_scale", True)
        and _norm_eps(nm) == eps
        and sc.shape == (x.shape[-1],)
        and sc.device == x.device
        and (not isinstance(root, torch.Tensor) or root.numel() == 1)
    )


@takes_legacy_cache_names
def _gemma4_attention_forward(
    self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=None, **kwargs
):
    in_sh = hidden_states.shape[:-1]
    h_sh, (cos, sin) = (*in_sh, -1, self.head_dim), position_embeddings
    if self.v_proj is not None:
        q_r, k_r, v_r = (t.view(h_sh) for t in _multi_linear(hidden_states, self.q_proj, self.k_proj, self.v_proj))
    else:
        q_r, k_r = (t.view(h_sh) for t in _multi_linear(hidden_states, self.q_proj, self.k_proj))
        v_r = k_r

    attn_kw, eq, ek = kwargs, _norm_eps(self.q_norm), _norm_eps(self.k_norm)
    if _can_run_wk_absorb(self, q_r, k_r, attention_mask, kwargs):
        qo, ko, vo = fused_gemma4_keqv_qkv_norm_rope(
            q_r, k_r, self.q_norm.weight, self.k_norm.weight, cos, sin, eq, ek
        )
        attn_kw = {**kwargs, "_gemma4_keqv_perm": True}
    else:
        qo, ko, vo = fused_gemma4_qkv_norm_rope(
            q_r, k_r, v_r, self.q_norm.weight, self.k_norm.weight, cos, sin, eq, ek, _norm_eps(self.v_norm)
        )
    qs, ks, vs = qo.transpose(1, 2), ko.transpose(1, 2), vo.transpose(1, 2)
    if not attn_kw.get("_gemma4_keqv_perm") and self.store_full_length_kv and shared_kv_states is not None:
        shared_kv_states[self.layer_type] = (ks, vs)
    attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, gemma4_modeling.eager_attention_forward
    )
    out, w = attn_fn(
        self,
        qs,
        ks,
        vs,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **attn_kw,
    )
    return self.o_proj(out.reshape(*in_sh, -1).contiguous()), w


def _gemma4_rmsnorm_forward(self, x: torch.Tensor) -> torch.Tensor:
    return fused_gemma4_rmsnorm(x, self.weight if getattr(self, "with_scale", True) else None, _norm_eps(self))


def _gemma4_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if (
        _is_plain_linear(self.gate_proj, x.dtype)
        and _is_plain_linear(self.up_proj, x.dtype)
        and _is_plain_linear(self.down_proj, x.dtype)
        and (x.numel() // x.shape[-1] * self.gate_proj.out_features) % 8 == 0
        and _get_norms_cuda_ext() is not None
    ):
        return _FusedGemma4DenseMLP.apply(x, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight)
    return self.down_proj(fused_gemma4_geglu(*_multi_linear(x, self.gate_proj, self.up_proj)))


def _can_run_fused_rotary(self, x: torch.Tensor, position_ids, layer_type: str) -> bool:
    if not (
        _bf16_cuda(x) and isinstance(position_ids, torch.Tensor) and position_ids.is_cuda and position_ids.dim() == 2
    ):
        return False
    rope = (getattr(self.config, "rope_parameters", None) or {}).get(layer_type, {})
    return (
        isinstance(rope, dict)
        and rope.get("rope_type", "default") in ("default", "proportional")
        and hasattr(self, f"{layer_type}_inv_freq")
        and hasattr(self, f"{layer_type}_attention_scaling")
    )


def _gemma4_rotary_forward(self, x: torch.Tensor, position_ids: torch.Tensor, layer_type: str):
    inv_freq = getattr(self, f"{layer_type}_inv_freq")
    attn_scale = getattr(self, f"{layer_type}_attention_scaling")
    out = fused_gemma4_rotary_emb(position_ids, inv_freq, float(attn_scale))
    if out is not None:
        return out
    freqs = position_ids[..., None].float() * inv_freq.to(device=x.device, dtype=torch.float)
    emb = torch.cat((freqs, freqs), dim=-1)
    return (emb.cos() * attn_scale).to(dtype=x.dtype), (emb.sin() * attn_scale).to(dtype=x.dtype)


def _gemma4_router_forward(self, hidden_states: torch.Tensor):
    if hidden_states is not getattr(_PRE_SCALED_ROUTER_INPUT, "tensor", None):
        hidden_states = self.norm(hidden_states) * self.scale * self.scalar_root_size
    scores = self.proj(hidden_states)
    n_exp, top_k, sc = scores.shape[-1], self.config.top_k_experts, getattr(self, "per_expert_scale", None)
    if (
        _bf16_cuda(scores)
        and 0 < n_exp <= MAX_ROUTER_EXPERTS
        and top_k in SUPPORTED_ROUTER_TOPK
        and top_k <= n_exp
        and sc is not None
        and sc.shape == (n_exp,)
        and sc.device == scores.device
    ):
        return fused_gemma4_router_topk_scale(scores, sc, top_k)
    probs = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32)
    tw, ti = torch.topk(probs, k=top_k, dim=-1)
    return probs, (tw / tw.sum(dim=-1, keepdim=True)) * self.per_expert_scale[ti], ti


@takes_legacy_cache_names
def _gemma4_decoder_layer_forward(
    self,
    hidden_states,
    per_layer_input=None,
    shared_kv_states=None,
    position_embeddings=None,
    attention_mask=None,
    position_ids=None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    eps, res = _norm_eps(self.post_attention_layernorm), hidden_states
    attn_out, _ = self.self_attn(
        hidden_states=self.input_layernorm(hidden_states),
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        shared_kv_states=shared_kv_states,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    wp, w1, w2 = (
        self.post_attention_layernorm.weight,
        self.pre_feedforward_layernorm.weight,
        self.pre_feedforward_layernorm_2.weight,
    )
    if _can_fuse_router_prenorm(self, hidden_states, eps):
        rt = self.router.scalar_root_size
        h, h_mlp, h_moe, h_r = fused_gemma4_post_attn_quad_prenorm(
            res,
            attn_out,
            wp,
            w1,
            w2,
            self.router.scale,
            float(rt.item()) if isinstance(rt, torch.Tensor) else float(rt),
            eps,
        )
        mlp_out, hr_f, prev = (
            self.mlp(h_mlp),
            h_r.reshape(-1, h_r.shape[-1]),
            getattr(_PRE_SCALED_ROUTER_INPUT, "tensor", None),
        )
        _PRE_SCALED_ROUTER_INPUT.tensor = hr_f
        try:
            _, top_w, top_i = self.router(hr_f)
        finally:
            _PRE_SCALED_ROUTER_INPUT.tensor = prev
    else:
        h, h_mlp, h_moe = fused_gemma4_post_attn_dual_prenorm(res, attn_out, wp, w1, w2, eps)
        mlp_out = self.mlp(h_mlp)
        _, top_w, top_i = self.router(h.reshape(-1, h.shape[-1]))
    moe_out = self.experts(h_moe.reshape(-1, h_moe.shape[-1]), top_i, top_w).reshape(h.shape)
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


def _patch_text_model_packed_masks() -> None:
    owner = gemma4_modeling.Gemma4TextModel
    stock = owner.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return

    def _packed_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        per_layer_inputs=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        active_tree = get_active_tree_attention_mask()
        if (
            active_tree is not None
            and cache is None
            and kwargs.get("past_key_values") is None
            and not (use_cache if use_cache is not None else getattr(self.config, "use_cache", False))
            and self.config._attn_implementation == SDPA_FLEX_SLIDING
            and not getattr(self.config, "num_kv_shared_layers", 0)
            and not torch.are_deterministic_algorithms_enabled()
        ):
            src = inputs_embeds if inputs_embeds is not None else input_ids
            if (
                isinstance(src, torch.Tensor)
                and src.dim() >= 2
                and src.shape[0] == 1
                and isinstance(active_tree, dict)
                and "full_attention" in active_tree
                and active_tree["full_attention"].seq_len == src.shape[1]
            ):
                attention_mask = active_tree
        if (
            attention_mask is None
            and cache is None
            and kwargs.get("past_key_values") is None
            and not (use_cache if use_cache is not None else getattr(self.config, "use_cache", False))
            and self.config._attn_implementation == SDPA_FLEX_SLIDING
            and not getattr(self.config, "num_kv_shared_layers", 0)
            and resolve_head_dim(self.config) >= sdpa_flex_sliding._HOPPER_VARLEN_MIN_HEAD_DIM
            and is_hopper_gpu()
            and not torch.are_deterministic_algorithms_enabled()
        ):
            src = inputs_embeds if inputs_embeds is not None else input_ids
            dtype = inputs_embeds.dtype if inputs_embeds is not None else self.embed_tokens.weight.dtype
            half_ok = dtype in (torch.bfloat16, torch.float16) or (
                torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") in (torch.bfloat16, torch.float16)
            )
            if half_ok and isinstance(src, torch.Tensor) and src.is_cuda and src.dim() >= 2 and src.shape[1] > 0:
                b, s = src.shape[0], src.shape[1]
                if position_ids is None:
                    extracted = (torch.arange(0, (b + 1) * s, s, device=src.device, dtype=torch.int32), s)
                elif isinstance(position_ids, torch.Tensor) and position_ids.is_cuda and position_ids.shape == (b, s):
                    extracted = extract_packed_cu_seqlens_cuda(position_ids, from_position_ids=True)
                else:
                    extracted = None
                if extracted is not None:
                    cu, max_len = extracted
                    win = getattr(self.config, "sliding_window", None)
                    attention_mask = {
                        "full_attention": _PackedCausalMask(cu, max_len, b, s, None),
                        "sliding_attention": _PackedCausalMask(cu, max_len, b, s, win),
                    }
        return stock(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )

    verify_upstream_parameters(stock, tuple(inspect.signature(_packed_forward).parameters), "apply_gemma4_patches")
    forward = functools.wraps(stock)(_packed_forward)
    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(owner, forward)
    if is_global_main_process():
        logger.info("Patched Gemma4TextModel.forward packed mask fast path")


def _warm_gemma4_kernels(model: torch.nn.Module) -> None:
    cfg = getattr(model, "config", None)
    if cfg is None or not model_type_matches(cfg, "gemma4") or not torch.cuda.is_available():
        return
    text, dev = text_config(cfg), torch.device(f"cuda:{torch.cuda.current_device()}")
    eps = float(getattr(text, "rms_norm_eps", 1e-6))

    def bf(fn, *s, g: bool = True) -> torch.Tensor:
        return fn(s, device=dev, dtype=torch.bfloat16, requires_grad=g)

    dims = {
        m.head_dim
        for m in model.modules()
        if isinstance(getattr(m, "head_dim", None), int) and m.head_dim in SUPPORTED_NORM_ROPE_HEAD_DIMS
    }
    for d in sorted(dims):
        cos, sin = bf(torch.ones, 1, 8, d, g=False), bf(torch.zeros, 1, 8, d, g=False)
        z, o = (bf(torch.zeros, 1, 8, 2, d) for _ in range(3)), (bf(torch.ones, d), bf(torch.ones, d))
        sum(fused_gemma4_qkv_norm_rope(*z, *o, cos, sin, eps, eps, eps)).sum().backward()
        if d == HOPPER_D512_HEAD_DIM and getattr(text, "attention_k_eq_v", False):
            qw, kr, vp = fused_gemma4_keqv_qkv_norm_rope(
                bf(torch.zeros, 1, 8, 2, d),
                bf(torch.zeros, 1, 8, 2, d),
                bf(torch.ones, d),
                bf(torch.ones, d),
                cos,
                sin,
                eps,
                eps,
            )
            (qw.sum() + kr.sum() + vp.sum()).backward()

    h_dim = getattr(text, "hidden_size", 0)
    if 0 < h_dim <= MAX_SANDWICH_HIDDEN_SIZE:
        for w in (bf(torch.ones, h_dim), None):
            fused_gemma4_rmsnorm(bf(torch.zeros, 8, h_dim), w, eps).sum().backward()
    if getattr(text, "intermediate_size", 0) > 0 and fused_glu_enabled():
        fused_gemma4_geglu(
            bf(torch.zeros, 8, text.intermediate_size), bf(torch.zeros, 8, text.intermediate_size)
        ).sum().backward()
    pos_w = torch.arange(8, device=dev, dtype=torch.long).unsqueeze(0)
    extract_packed_cu_seqlens_cuda(pos_w, from_position_ids=True)
    fused_gemma4_rotary_emb(pos_w, torch.ones(128, device=dev, dtype=torch.float32), 1.0)
    if (
        getattr(text, "enable_moe_block", False)
        and not getattr(text, "hidden_size_per_layer_input", 0)
        and 0 < h_dim <= MAX_SANDWICH_HIDDEN_SIZE
    ):
        r, x1, x2 = (bf(torch.zeros, 8, h_dim) for _ in range(3))
        w1, w2, w3, w4 = (bf(torch.ones, h_dim) for _ in range(4))
        sum(fused_gemma4_post_attn_dual_prenorm(r, x1, w1, w2, w3, eps)).sum().backward()
        sum(fused_gemma4_post_attn_quad_prenorm(r, x1, w1, w2, w3, w4, h_dim**-0.5, eps)).sum().backward()
        fused_gemma4_post_ffn_dual_norm_scale(r, x1, x2, w1, w2, w3, bf(torch.ones, 1), eps).sum().backward()
        n_exp, top_k = getattr(text, "num_experts", 0), getattr(text, "top_k_experts", 0)
        if 0 < n_exp <= MAX_ROUTER_EXPERTS and top_k in SUPPORTED_ROUTER_TOPK and top_k <= n_exp:
            _, rw, _ = fused_gemma4_router_topk_scale(bf(torch.zeros, 8, n_exp), bf(torch.ones, n_exp), top_k)
            rw.sum().backward()
            rp, rw2, _ = fused_gemma4_router_topk_scale(bf(torch.zeros, 8, n_exp), bf(torch.ones, n_exp), top_k)
            (rp.sum() + rw2.sum()).backward()
    if h_dim > 0 and getattr(text, "vocab_size", 0) >= 8192:
        sc, h_lm, w_lm = (
            getattr(text, "final_logit_softcapping", None),
            bf(torch.zeros, 8, h_dim),
            bf(torch.zeros, 8192, h_dim),
        )
        t_lm = torch.zeros((8,), device=dev, dtype=torch.long)
        for ent in (False, True):
            lp, _ = chunked_head_logprobs(h_lm, w_lm, t_lm, None, 1.0, softcap=sc, compute_entropy=ent)
            if not ent:
                lp.sum().backward()


def gemma4_kernels_enabled() -> bool:
    return env_flag("HALO_GEMMA4_KERNELS", True)


def _arg(args: tuple, kwargs: dict, idx: int, name: str):
    return args[idx] if len(args) > idx else kwargs.get(name)


def apply_gemma4_patches() -> None:
    if not gemma4_kernels_enabled():
        return
    attn_p = tuple(inspect.signature(_gemma4_attention_forward).parameters)
    dec_p = tuple(inspect.signature(_gemma4_decoder_layer_forward).parameters)
    patches = (
        (
            gemma4_modeling.Gemma4RMSNorm,
            ("self", "hidden_states"),
            _gemma4_rmsnorm_forward,
            lambda s, a, kw: _can_run_fused_rmsnorm(s, _arg(a, kw, 0, "hidden_states")),
            "Patched Gemma4RMSNorm.forward",
        ),
        (
            gemma4_modeling.Gemma4TextAttention,
            attn_p,
            _gemma4_attention_forward,
            lambda s, a, kw: _can_run_fused_attention(
                s,
                _arg(a, kw, 0, "hidden_states"),
                _arg(a, kw, 4, "cache") if (len(a) > 4 or kw.get("cache") is not None) else kw.get("past_key_values"),
            ),
            "Patched Gemma4TextAttention.forward",
        ),
        (
            gemma4_modeling.Gemma4TextMLP,
            ("self", "x"),
            _gemma4_mlp_forward,
            lambda s, a, kw: _can_run_fused_mlp(s, _arg(a, kw, 0, "x")),
            "Patched Gemma4TextMLP.forward",
        ),
        (
            gemma4_modeling.Gemma4TextRouter,
            ("self", "hidden_states"),
            _gemma4_router_forward,
            lambda s, a, kw: _can_run_fused_router(s, _arg(a, kw, 0, "hidden_states")),
            "Patched Gemma4TextRouter.forward",
        ),
        (
            gemma4_modeling.Gemma4TextDecoderLayer,
            dec_p,
            _gemma4_decoder_layer_forward,
            lambda s, a, kw: _can_run_fused_decoder_layer(s, _arg(a, kw, 0, "hidden_states")),
            "Patched Gemma4TextDecoderLayer.forward",
        ),
        (
            gemma4_modeling.Gemma4TextRotaryEmbedding,
            ("self", "x", "position_ids", "layer_type"),
            _gemma4_rotary_forward,
            lambda s, a, kw: _can_run_fused_rotary(
                s, _arg(a, kw, 0, "x"), _arg(a, kw, 1, "position_ids"), _arg(a, kw, 2, "layer_type")
            ),
            "Patched Gemma4TextRotaryEmbedding.forward",
        ),
    )
    for args in patches:
        _patch_forward(*args)
    _patch_text_model_packed_masks()
    register_kernel_warmup(_warm_gemma4_kernels)
