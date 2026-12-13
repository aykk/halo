"""Fused Gemma 4 decode & prefill layer + single-AllReduce + multi-stream overlap patch (layer)."""

from __future__ import annotations

import os

import _common as C
import gemma4_decode_fusion as gf
import halo_start_patches
import p10d_hopper
import p10m_hopper
import qkv_norm_rope_cache  # noqa: F401 - registers halo::gemma4_qkv_norm_rope_cache
import torch

MAX_DECODE_M = 128
P10D_CONFIG, P10D_OVERLAP_CONFIG, P10M_CONFIG = p10d_hopper.CONFIGS[0], p10d_hopper.OVERLAP_CONFIG, p10m_hopper.CONFIGS[0]  # fmt: skip
LAYER_TOLERANCE = 2e-2
_DISABLE_OVERLAP = C.env_flag("HALO_DISABLE_MOE_OVERLAP")
_DISABLE_FAST_RELOAD = C.env_flag("HALO_DISABLE_FAST_RELOAD")
# Bisect switches for the layer's numerics, each keeping the patch's reload, instance-id pin, /server_info cache and
# all-reduce setup: the stock Gemma4DecoderLayer.forward (no fused norms, packed MLP+MoE or next-norm fusion) and the
# stock Gemma4Attention.forward (no fused qkv norm/rope/cache write).
_STOCK_LAYER = C.env_flag("HALO_LAYER_STOCK_LAYER")
_STOCK_ATTN = C.env_flag("HALO_LAYER_STOCK_ATTN")
_FAST_RELOAD_APPLIED = False
STATE: dict = {"fused": 0, "attn_fused": 0, "stock": 0}
_SHADOW = C.Shadow("layer", STATE, tol=LAYER_TOLERANCE, first=300, every=20, report_every=100, extra_fn=lambda: f" attn {STATE['attn_fused']}")  # fmt: skip
SHADOW, report = _SHADOW.data, _SHADOW.report
_LAYER_REGISTRY: dict[int, tuple] = {}
_SIDE_CTX: dict[int, tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]] = {}


def _get_side_ctx(device: torch.device):
    if _DISABLE_OVERLAP or device.type != "cuda":
        return None
    idx = device.index or 0
    if (ctx := _SIDE_CTX.get(idx)) is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        ctx = _SIDE_CTX[idx] = (torch.cuda.Stream(device=device), torch.cuda.Event(), torch.cuda.Event())
    return ctx


def _stock_moe_local(layer_idx: int, h_moe: torch.Tensor, h_router: torch.Tensor, out: torch.Tensor) -> None:
    router, experts = _LAYER_REGISTRY[layer_idx]
    router_logits, _ = router.proj(h_router)
    res = experts._forward_impl(h_moe, router_logits, None)
    out.copy_(res[1] if isinstance(res, tuple) else res)


def _prefill_moe_local(
    layer_idx: int, h_moe: torch.Tensor, h_router: torch.Tensor, moe_w13: torch.Tensor, moe_w2: torch.Tensor,
    per_expert_scale: torch.Tensor, topk: int, out: torch.Tensor,
) -> None:  # fmt: skip
    if layer_idx in _LAYER_REGISTRY and p10m_hopper.can_use_prefill_tma(h_moe, moe_w13, moe_w2):
        from vllm.model_executor.models.gemma4 import gemma4_fused_routing_kernel_triton

        router_logits, _ = _LAYER_REGISTRY[layer_idx][0].proj(h_router)
        tw, ti = gemma4_fused_routing_kernel_triton(router_logits, topk, per_expert_scale)
        p10m_hopper.run_prefill_tma(h_moe, moe_w13, moe_w2, tw, ti, out=out)
        if not torch.compiler.is_compiling() and not torch.cuda.is_current_stream_capturing() and SHADOW["checks"] < _SHADOW.first:  # fmt: skip
            if (flag := halo_start_patches.shadow_flag()) and os.path.exists(flag):
                ref = torch.empty_like(out)
                _stock_moe_local(layer_idx, h_moe, h_router, ref)
                _SHADOW.record_rel_l2(h_moe.shape[0], out, ref)
        return
    _stock_moe_local(layer_idx, h_moe, h_router, out)


@C.custom_op("halo::gemma4_mlp_moe_packed", lambda h_mlp, *_: h_mlp.new_empty((2 * h_mlp.shape[0], h_mlp.shape[1])))
def op_gemma4_mlp_moe_packed(
    h_mlp: torch.Tensor, h_moe: torch.Tensor, h_router: torch.Tensor,
    mlp_w13: torch.Tensor, mlp_w2: torch.Tensor, router_w: torch.Tensor, per_expert_scale: torch.Tensor,
    moe_w13: torch.Tensor, moe_w2: torch.Tensor, topk: int, layer_idx: int,
) -> torch.Tensor:  # fmt: skip
    m, h = h_mlp.shape
    ar_buf = torch.empty((2 * m, h), dtype=h_mlp.dtype, device=h_mlp.device)
    if 1 <= m <= MAX_DECODE_M and m * topk <= p10m_hopper.PAIRS and h_mlp.dtype == torch.bfloat16 and h_mlp.is_cuda:

        def _run_moe():
            tw, ti = gf.gemma4_decode_router_gemm_topk(h_router, router_w, per_expert_scale, topk=topk)
            p10m_hopper.run({"x": h_moe, "w13": moe_w13, "w2": moe_w2, "topk_weights": tw, "topk_ids": ti}, None, **P10M_CONFIG, out=ar_buf[m:])  # fmt: skip

        if (ctx := _get_side_ctx(h_mlp.device)) is not None:
            main_s = torch.cuda.current_stream(h_mlp.device)
            side_s, ev_go, ev_done = ctx
            ev_go.record(main_s)
            side_s.wait_event(ev_go)
            _run_moe()
            with torch.cuda.stream(side_s):
                p10d_hopper.run(
                    {"x": h_mlp, "w13": mlp_w13, "w2": mlp_w2}, None, **P10D_OVERLAP_CONFIG, out=ar_buf[:m]
                )
                ev_done.record(side_s)
            main_s.wait_event(ev_done)
            if not torch.cuda.is_current_stream_capturing():
                h_mlp.record_stream(side_s)
                ar_buf.record_stream(side_s)
        else:
            p10d_hopper.run({"x": h_mlp, "w13": mlp_w13, "w2": mlp_w2}, None, **P10D_CONFIG, out=ar_buf[:m])
            _run_moe()
        STATE["fused"] += 1
        if STATE["fused"] == 1:
            halo_start_patches.say(f"layer fused path in use (first call: {m} rows, layer {layer_idx})")
    else:
        STATE["stock"] += 1
        C.stock_dense_mlp(h_mlp, mlp_w13, mlp_w2, out=ar_buf[:m])
        _prefill_moe_local(layer_idx, h_moe, h_router, moe_w13, moe_w2, per_expert_scale, topk, ar_buf[m:])
    return ar_buf


def _is_eligible_decoder_layer(layer) -> bool:
    if not getattr(layer, "enable_moe_block", False) or layer.per_layer_input_gate is not None:
        return False
    mlp, experts = layer.mlp, layer.experts
    re = getattr(experts, "routed_experts", None)
    cfg = getattr(experts, "moe_config", None)
    return (
        C.is_plain_linear(mlp.gate_up_proj) and C.is_plain_linear(mlp.down_proj)
        and getattr(mlp.down_proj, "input_is_parallel", True) is True
        and re is not None and hasattr(re, "w13_weight") and hasattr(re, "w2_weight")
        and type(getattr(re, "quant_method", None)).__name__ == "UnquantizedFusedMoEMethod"
        and getattr(experts, "shared_experts", None) is None
        and not getattr(experts, "_fused_output_is_reduced", False)
        and getattr(experts, "routed_scaling_factor", 1.0) == 1.0
        and getattr(layer.router.proj, "bias", None) is None
        and cfg is not None
        and not (cfg.use_ep or cfg.is_sequence_parallel or cfg.is_lora_enabled or cfg.has_bias or cfg.dp_size > 1)
        and not getattr(experts.router, "capture_routed_experts", False)
    )  # fmt: skip


def _warmup_decode_kernels(layer) -> None:
    """Pre-compile decode M-buckets (1..64), prefill TMA bands + routing, and side stream before CG capture."""
    if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return
    try:
        re = layer.experts.routed_experts
        w13_m, w2_m = re.w13_weight, re.w2_weight
        w13_d, w2_d = layer.mlp.gate_up_proj.weight, layer.mlp.down_proj.weight
        rw, rsc = layer.router.proj.weight, layer.router.per_expert_scale
        use_real = w13_m.is_cuda and w13_m.dtype == torch.bfloat16 and w13_d.is_cuda and w13_d.dtype == torch.bfloat16
        dev = w13_m.device if use_real else torch.device("cuda")
        _get_side_ctx(dev)
        h, mlp_n, (moe_e, _, moe_n), topk = *w2_d.shape, w2_m.shape, layer.experts.moe_config.experts_per_token
        z = lambda *s: torch.zeros(s, dtype=torch.bfloat16, device=dev)  # noqa: E731
        if not use_real:
            w13_d, w2_d, rw, rsc, w13_m, w2_m = (
                z(2 * mlp_n, h), z(h, mlp_n), z(moe_e, h), torch.ones(moe_e, dtype=torch.bfloat16, device=dev),
                z(moe_e, 2 * moe_n, h), z(moe_e, h, moe_n),
            )  # fmt: skip
        p10d_cfg = P10D_CONFIG if _DISABLE_OVERLAP else P10D_OVERLAP_CONFIG
        with torch.inference_mode():
            w1, sc1, x32, ar64 = torch.ones(h, dtype=torch.bfloat16, device=dev), torch.ones(1, dtype=torch.bfloat16, device=dev), z(32, h), z(64, h)  # fmt: skip
            gf.gemma4_decode_post_attn_quad_norm(x32, x32, w1, w1, w1, w1, h**-0.5, exact_rtr_round=True)
            for wn in (None, w1):
                gf.gemma4_decode_post_ffn_dual_norm_scale(x32, ar64, None, w1, w1, w1, sc1, w_next_norm=wn)
            for m in (16, 32, 64, 128):
                xm = z(m, h)
                p10d_hopper.run({"x": xm, "w13": w13_d, "w2": w2_d}, None, **p10d_cfg)
                gf.gemma4_decode_router_gemm_topk(xm, rw, rsc, topk=topk)
            for m in (8, 16, 32, 64, 128, 129, 1024, 1537, 3073):
                if m > MAX_DECODE_M and not p10m_hopper.can_use_prefill_tma(x32, w13_m, w2_m):
                    continue
                xm = z(m, h)
                ti = torch.arange(topk, dtype=torch.int32, device=dev).unsqueeze(0).expand(m, topk).contiguous()
                tw = torch.full((m, topk), 1.0 / topk, dtype=torch.float32, device=dev)
                if m <= MAX_DECODE_M:
                    p10m_hopper.run({"x": xm, "w13": w13_m, "w2": w2_m, "topk_weights": tw, "topk_ids": ti}, None, **P10M_CONFIG)  # fmt: skip
                else:
                    p10m_hopper.run_prefill_tma(xm, w13_m, w2_m, tw, ti)
            from vllm.model_executor.models.gemma4 import gemma4_fused_routing_kernel_triton

            gemma4_fused_routing_kernel_triton(z(129, moe_e), topk, rsc)
            torch.cuda.synchronize(dev)
        if not use_real:
            C._TMA_CACHE.clear()
        halo_start_patches.say(f"layer decode+prefill warmup done (dev={dev}, M=1..128+tma, overlap={not _DISABLE_OVERLAP})")  # fmt: skip
    except Exception as exc:
        halo_start_patches.say(f"layer decode warmup skipped: {exc}")


def _configure_tp2_allreduce() -> None:
    """Force FlashInfer MNNVL TWOSHOT on TP=2 (beats ONESHOT by 8-33 us/30L at M=64..128 on H200 NVLink)."""
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        if get_tensor_model_parallel_world_size() != 2:
            return
        import flashinfer.comm.trtllm_mnnvl_ar as mnnvl_ar

        if getattr(mnnvl_ar, "MNNVL_ONE_SHOT_THRESHOLD", 0) != 0:
            mnnvl_ar.MNNVL_ONE_SHOT_THRESHOLD = 0
            halo_start_patches.say("layer set FlashInfer MNNVL_ONE_SHOT_THRESHOLD=0 (TWOSHOT) for TP=2")
    except Exception:
        pass


def _install_fast_weight_reload() -> None:
    """Vectorize 3D fused expert loading (11,520 Python calls -> 60-90 GPU copies across 30 Gemma 4 layers) and skip
    meta-device roundtrips for unquantized layers during RL weight sync (opt-out: HALO_DISABLE_FAST_RELOAD=1)."""
    global _FAST_RELOAD_APPLIED
    if _DISABLE_FAST_RELOAD or _FAST_RELOAD_APPLIED:
        return
    _FAST_RELOAD_APPLIED = True
    try:
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

        orig_load = RoutedExperts.load_weights

        def fast_load_weights(self, weights):
            qm_name = type(getattr(self, "quant_method", None)).__name__
            cfg = self.moe_config
            if not (
                self.quant_config is None
                and qm_name == "UnquantizedFusedMoEMethod"
                and not cfg.use_ep
                and cfg.num_experts == cfg.num_logical_experts
                and self.expert_map_manager.num_fused_shared_experts == 0
                and cfg.is_act_and_mul
            ):
                yield from orig_load(self, weights)
                return
            tp_size, tp_rank = cfg.tp_size, cfg.tp_rank
            fallback = []
            for expert_name, loaded_weight in weights:
                if loaded_weight.dim() == 3:
                    w = self._orient_fused_weight(loaded_weight, self.is_fused_checkpoint_transposed)
                    if (expert_name == "gate_up_proj" or expert_name.endswith(".gate_up_proj")) and hasattr(self, "w13_weight"):  # fmt: skip
                        p = self.w13_weight
                        if (
                            not getattr(p, "is_transposed", False)
                            and w.dtype == p.dtype
                            and w.shape[0] == p.shape[0]
                            and w.shape[2] == p.shape[2]
                            and w.shape[1] == p.shape[1] * tp_size
                        ):
                            if tp_size == 1:
                                p.data.copy_(w)
                            else:
                                n_tp, n_full = p.shape[1] // 2, w.shape[1] // 2
                                off = tp_rank * n_tp
                                p.data[:, :n_tp, :].copy_(w[:, off : off + n_tp, :])
                                p.data[:, n_tp:, :].copy_(w[:, n_full + off : n_full + off + n_tp, :])
                            yield "w13_weight"
                            continue
                    elif (expert_name == "down_proj" or expert_name.endswith(".down_proj")) and hasattr(self, "w2_weight"):  # fmt: skip
                        p = self.w2_weight
                        if (
                            not getattr(p, "is_transposed", False)
                            and w.dtype == p.dtype
                            and w.shape[0] == p.shape[0]
                            and w.shape[1] == p.shape[1]
                            and w.shape[2] == p.shape[2] * tp_size
                        ):
                            if tp_size == 1:
                                p.data.copy_(w)
                            else:
                                n_tp = p.shape[2]
                                off = tp_rank * n_tp
                                p.data.copy_(w[:, :, off : off + n_tp])
                            yield "w2_weight"
                            continue
                fallback.append((expert_name, loaded_weight))
            if fallback:
                yield from orig_load(self, fallback)

        RoutedExperts.load_weights = fast_load_weights
        halo_start_patches.say("layer installed vectorized RoutedExperts.load_weights")
    except Exception as exc:
        halo_start_patches.say(f"layer vectorized RoutedExperts.load_weights skipped: {exc}")

    try:
        from vllm.model_executor.layers.attention import is_deferred_attention_layer
        from vllm.model_executor.model_loader.reload import layerwise

        unquant_qms = frozenset({"UnquantizedLinearMethod", "UnquantizedEmbeddingMethod", "UnquantizedFusedMoEMethod"})
        orig_restore = layerwise.restore_layer_on_meta
        orig_wrap = layerwise.initialize_online_processing

        def _is_inplace_unquant(layer) -> bool:
            if is_deferred_attention_layer(layer):
                return False
            qm = getattr(layer, "quant_method", None)
            return qm is None or type(qm).__name__ in unquant_qms

        def fast_restore(layer, info):
            if _is_inplace_unquant(layer):
                return
            return orig_restore(layer, info)

        def fast_wrap(layer):
            if _is_inplace_unquant(layer):
                return
            return orig_wrap(layer)

        layerwise.restore_layer_on_meta = fast_restore
        layerwise.initialize_online_processing = fast_wrap
        halo_start_patches.say("layer installed in-place unquantized layerwise reload")
    except Exception as exc:
        halo_start_patches.say(f"layer in-place unquantized layerwise reload skipped: {exc}")


def _patch_shared_instance_id(module) -> None:
    """Keep VllmConfig.instance_id identical across all --api-server-count workers of one server launch."""
    sid = os.environ.get("HALO_SHARED_INSTANCE_ID", "").strip()
    cls = getattr(module, "VllmConfig", None)
    if not sid or cls is None or getattr(cls, "_halo_shared_instance_id", False):
        return
    hook_name = "__post_init__" if hasattr(cls, "__post_init__") else ("model_post_init" if hasattr(cls, "model_post_init") else None)  # fmt: skip
    if hook_name is None:
        return
    orig = getattr(cls, hook_name)

    def patched_post_init(self, *args, **kwargs):
        res = orig(self, *args, **kwargs)
        self.instance_id = sid
        return res

    setattr(cls, hook_name, patched_post_init)
    cls._halo_shared_instance_id = True
    halo_start_patches.say(f"layer pinned shared VllmConfig.instance_id={sid}")


def _patch_fast_server_info(module) -> None:
    """Share and pre-warm /server_info's ~8s collect_env() across all --api-server-count workers."""
    if getattr(module, "_halo_fast_server_info", False):
        return
    import json
    import tempfile
    import threading
    from pathlib import Path

    try:
        import fcntl
    except ImportError:
        fcntl = None  # type: ignore[assignment]

    orig_fn = module._get_system_env_info_cached
    mem_lock = threading.Lock()
    mem_cache: dict[str, dict] = {}

    def _paths() -> tuple[Path, Path]:
        sid = os.environ.get("HALO_SHARED_INSTANCE_ID", "").strip() or "default"
        cache_path = Path(tempfile.gettempdir()) / f"halo_vllm_sysenv_{sid}.json"
        return cache_path, cache_path.with_suffix(".lock")

    def _read_disk(cache_path: Path) -> dict | None:
        try:
            if cache_path.is_file():
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data:
                    return data
        except Exception:
            pass
        return None

    def _write_disk(cache_path: Path, data: dict) -> None:
        try:
            tmp = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data, default=str), encoding="utf-8")
            os.replace(tmp, cache_path)
        except Exception:
            pass

    def fast_get_system_env_info() -> dict:
        if (hit := mem_cache.get("v")) is not None:
            return hit
        with mem_lock:
            if (hit := mem_cache.get("v")) is not None:
                return hit
            cache_path, lock_path = _paths()
            if (disk := _read_disk(cache_path)) is not None:
                mem_cache["v"] = disk
                return disk
            if fcntl is not None:
                with open(lock_path, "a+") as lock_f:
                    fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
                    try:
                        if (disk := _read_disk(cache_path)) is not None:
                            mem_cache["v"] = disk
                            return disk
                        data = orig_fn()
                        mem_cache["v"] = data
                        _write_disk(cache_path, data)
                        return data
                    finally:
                        fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
            data = orig_fn()
            mem_cache["v"] = data
            _write_disk(cache_path, data)
            return data

    module._get_system_env_info_cached = fast_get_system_env_info
    orig_attach = module.attach_router

    def prewarming_attach_router(app):
        res = orig_attach(app)
        threading.Thread(target=fast_get_system_env_info, daemon=True, name="halo-sysenv-warm").start()
        return res

    module.attach_router = prewarming_attach_router
    module._halo_fast_server_info = True
    halo_start_patches.say(f"layer installed shared pre-warming /server_info cache ({_paths()[0].name})")


def apply(module) -> None:
    mod_name = getattr(module, "__name__", "")
    if mod_name == "vllm.entrypoints.serve.dev.server_info.api_router":
        _patch_fast_server_info(module)
        return
    if mod_name == "vllm.config.vllm":
        _patch_shared_instance_id(module)
        return
    from vllm.distributed import tensor_model_parallel_all_reduce

    _install_fast_weight_reload()

    stock_model_init = module.Gemma4Model.__init__
    stock_attn_fwd = module.Gemma4Attention.forward
    stock_layer_fwd = module.Gemma4DecoderLayer.forward
    use_gemm = "gemm" in halo_start_patches.chosen()

    def patched_model_init(self, *args, **kwargs):
        stock_model_init(self, *args, **kwargs)
        keqv_wired, first_moe = 0, None
        for idx in range(self.start_layer, self.end_layer):
            layer = self.layers[idx]
            if getattr(layer, "enable_moe_block", False) and getattr(layer, "experts", None) is not None:
                _LAYER_REGISTRY[layer.layer_idx] = (layer.router, layer.experts)
                if first_moe is None and _is_eligible_decoder_layer(layer):
                    first_moe = layer
            nxt = self.layers[idx + 1] if idx + 1 < self.end_layer else None
            layer._halo_next_layer_ref = (nxt,) if (nxt is not None and _is_eligible_decoder_layer(nxt)) else None
            sa = getattr(layer, "self_attn", None)
            if (
                sa is not None and not getattr(sa, "is_sliding", True) and not getattr(sa, "is_kv_shared_layer", False)
                and bool(getattr(sa.config, "attention_k_eq_v", False)) and getattr(sa, "head_dim", 0) == 512
                and getattr(getattr(sa, "rotary_emb", None), "is_neox_style", False)
                and hasattr(sa, "k_norm") and hasattr(sa, "attn")
            ):  # fmt: skip
                cs = getattr(sa.rotary_emb, "cos_sin_cache", None)
                if (
                    isinstance(cs, torch.Tensor) and cs.ndim == 2 and cs.shape[0] > 1 and cs.shape[1] == 512
                    and bool((cs[1, 64:256] == 1.0).all().item()) and bool((cs[1, 320:512] == 0.0).all().item())
                ):  # fmt: skip
                    sa.attn._halo_k_norm_mod_ref = (sa.k_norm,)
                    if (impl := getattr(sa.attn, "impl", None)) is not None:
                        impl._halo_k_norm_mod_ref = (sa.k_norm,)
                    if "attn" in halo_start_patches.chosen():
                        import halo_attn_patch

                        if ln := getattr(sa.attn, "layer_name", None):
                            halo_attn_patch.K_NORM_BY_LAYER_NAME[ln] = sa.k_norm
                    keqv_wired += 1
        if keqv_wired > 0:
            halo_start_patches.say(f"layer wired k_eq_v w_k-absorb on {keqv_wired} global D=512 layers")
        _configure_tp2_allreduce()
        if first_moe is not None:
            _warmup_decode_kernels(first_moe)
        if "attn" in halo_start_patches.chosen():
            import halo_attn_patch

            halo_attn_patch.warmup()

    def fused_attn_forward(self, positions: torch.Tensor, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        layer_name = getattr(self.attn, "layer_name", None)
        if (
            layer_name is None or self.is_kv_shared_layer or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_cuda or positions.dim() != 1
            or not getattr(self.rotary_emb, "is_neox_style", False)
            or not (C.is_plain_linear(self.qkv_proj) and C.is_plain_linear(self.o_proj))
            or getattr(self.o_proj, "input_is_parallel", True) is not True
        ):  # fmt: skip
            return stock_attn_fwd(self, positions, hidden_states, **kwargs)

        is_k_eq_v = bool(getattr(self.config, "attention_k_eq_v", False)) and not self.is_sliding
        qkv_w = self.qkv_proj.weight[: self.q_size + self.kv_size] if is_k_eq_v else self.qkv_proj.weight
        qkv = torch.ops.halo.gemma4_decode_linear(hidden_states, qkv_w) if use_gemm else torch.nn.functional.linear(hidden_states, qkv_w)  # fmt: skip
        q = torch.ops.halo.gemma4_qkv_norm_rope_cache(
            qkv, self.q_norm.weight, self.k_norm.weight, positions, self.rotary_emb._match_cos_sin_cache_dtype(qkv),
            self.num_heads, self.num_kv_heads, self.head_dim, self.q_norm.variance_epsilon, is_k_eq_v, layer_name,
        )  # fmt: skip
        if not torch.compiler.is_compiling() and 1 <= hidden_states.shape[0] <= MAX_DECODE_M:
            STATE["attn_fused"] += 1
            if _SHADOW.should_check(STATE["attn_fused"], torch.cuda.is_current_stream_capturing()):
                from vllm.model_executor.layers.attention.attention import get_attention_context

                rq, rk, rv = torch.nn.functional.linear(hidden_states, self.qkv_proj.weight).split([self.q_size, self.kv_size, self.kv_size], dim=-1)  # fmt: skip
                rq = self.q_norm(rq.unflatten(-1, (self.num_heads, self.head_dim))).flatten(-2, -1)
                rk = self.k_norm(rk.unflatten(-1, (self.num_kv_heads, self.head_dim))).flatten(-2, -1)
                rq, rk = self.rotary_emb(positions, rq, rk)
                rv = self.v_norm(rv.unflatten(-1, (self.num_kv_heads, self.head_dim))).flatten(-2, -1)
                pairs = [(q, rq)]
                attn_meta, _, kv_cache, _ = get_attention_context(layer_name)
                if attn_meta is not None and kv_cache is not None and kv_cache.ndim == 4 and kv_cache.shape[3] == 2 * self.head_dim and getattr(attn_meta, "slot_mapping", None) is not None:  # fmt: skip
                    sm = attn_meta.slot_mapping[: hidden_states.shape[0]]
                    if bool((valid := sm >= 0).any()):
                        vs, bs = sm[valid].to(torch.int64), kv_cache.shape[2]
                        blk, off = vs // bs, vs % bs
                        pairs.extend([(kv_cache[blk, :, off, : self.head_dim].flatten(-2, -1), rk[valid]), (kv_cache[blk, :, off, self.head_dim :].flatten(-2, -1), rv[valid])])  # fmt: skip
                _SHADOW.record_gap(hidden_states.shape[0], max(C.rel_l2(a, b) for a, b in pairs))

        attn_output = self.attn(q, None, None)
        output = torch.ops.halo.gemma4_decode_linear(attn_output, self.o_proj.weight) if use_gemm else torch.nn.functional.linear(attn_output, self.o_proj.weight)  # fmt: skip
        return tensor_model_parallel_all_reduce(output) if (self.o_proj.reduce_results and self.o_proj.tp_size > 1) else output  # fmt: skip

    def fused_layer_forward(self, positions: torch.Tensor, hidden_states: torch.Tensor, residual: torch.Tensor | None, per_layer_input: torch.Tensor | None = None, **kwargs):  # fmt: skip
        if per_layer_input is not None or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda or not _is_eligible_decoder_layer(self):  # fmt: skip
            return stock_layer_fwd(self, positions, hidden_states, residual, per_layer_input=per_layer_input, **kwargs)

        res_in = hidden_states
        attn_out = self.self_attn(positions=positions, hidden_states=residual if residual is not None else self.input_layernorm(res_in), **kwargs)  # fmt: skip
        res_mid, h_mlp, h_moe, h_router = torch.ops.halo.gemma4_post_attn_quad_norm(
            res_in, attn_out, self.post_attention_layernorm.weight, self.pre_feedforward_layernorm.weight,
            self.pre_feedforward_layernorm_2.weight, self.router.scale, float(self.hidden_size**-0.5),
            self.post_attention_layernorm.variance_epsilon,
        )  # fmt: skip
        re = self.experts.routed_experts
        ar_local = torch.ops.halo.gemma4_mlp_moe_packed(
            h_mlp, h_moe, h_router, self.mlp.gate_up_proj.weight, self.mlp.down_proj.weight,
            self.router.proj.weight, self.router.per_expert_scale, re.w13_weight, re.w2_weight,
            self.experts.moe_config.experts_per_token, self.layer_idx,
        )  # fmt: skip
        ar_buf = tensor_model_parallel_all_reduce(ar_local) if (self.mlp.down_proj.reduce_results and self.mlp.down_proj.tp_size > 1) else ar_local  # fmt: skip

        next_ref = getattr(self, "_halo_next_layer_ref", None)
        next_layer = next_ref[0] if next_ref is not None else None
        if next_layer is not None:
            out, next_normed = torch.ops.halo.gemma4_post_ffn_dual_norm_scale_next(
                res_mid, ar_buf, self.post_feedforward_layernorm_1.weight, self.post_feedforward_layernorm_2.weight,
                self.post_feedforward_layernorm.weight, self.layer_scalar, next_layer.input_layernorm.weight,
                self.post_feedforward_layernorm.variance_epsilon,
            )  # fmt: skip
        else:
            out = torch.ops.halo.gemma4_post_ffn_dual_norm_scale(
                res_mid, ar_buf, self.post_feedforward_layernorm_1.weight, self.post_feedforward_layernorm_2.weight,
                self.post_feedforward_layernorm.weight, self.layer_scalar,
                self.post_feedforward_layernorm.variance_epsilon,
            )  # fmt: skip
            next_normed = None

        if not torch.compiler.is_compiling() and 1 <= res_in.shape[0] <= MAX_DECODE_M and _SHADOW.should_check(STATE["fused"], torch.cuda.is_current_stream_capturing()):  # fmt: skip
            from vllm.model_executor.models.gemma4 import gemma4_fused_routing_kernel_triton

            m = res_in.shape[0]
            ref_h = self.post_attention_layernorm(attn_out) + res_in
            ref_h_mlp, ref_h_moe = self.pre_feedforward_layernorm(ref_h), self.pre_feedforward_layernorm_2(ref_h)
            ref_h_rtr = self.router.norm(ref_h) * self.router.root_size.to(ref_h.dtype) * self.router.scale.to(ref_h.dtype)  # fmt: skip
            ref_ar = torch.empty_like(ar_local)
            C.stock_dense_mlp(ref_h_mlp, self.mlp.gate_up_proj.weight, self.mlp.down_proj.weight, out=ref_ar[:m])
            ref_logits, _ = self.router.proj(ref_h_rtr)
            topk = self.experts.moe_config.experts_per_token
            ref_tw, ref_ti = gemma4_fused_routing_kernel_triton(ref_logits, topk, self.router.per_expert_scale)
            fused_tw, fused_ti = gf.gemma4_decode_router_gemm_topk(h_router, self.router.proj.weight, self.router.per_expert_scale, topk=topk)  # fmt: skip
            if torch.equal(fused_ti, ref_ti):
                _stock_moe_local(self.layer_idx, ref_h_moe, ref_h_rtr, ref_ar[m:])
            else:
                res_m = self.experts._forward_impl(ref_h_moe, ref_logits, None)
                ref_moe = res_m[1] if isinstance(res_m, tuple) else res_m
                same_moe = p10m_hopper.run({"x": ref_h_moe, "w13": re.w13_weight, "w2": re.w2_weight, "topk_weights": ref_tw, "topk_ids": ref_ti}, None, **P10M_CONFIG)  # fmt: skip
                ref_ar[m:].copy_(ref_moe)
                rtr_gap = float((fused_tw.sum(dim=-1) - ref_tw.sum(dim=-1)).abs().max() / ref_tw.sum(dim=-1).abs().max().clamp_min(1e-30))  # fmt: skip
                if C.rel_l2(same_moe, ref_moe) <= LAYER_TOLERANCE and rtr_gap <= LAYER_TOLERANCE:
                    ref_ar[m:].copy_(ar_local[m:])
            ref_out = (self.post_feedforward_layernorm(self.post_feedforward_layernorm_1(ar_buf[:m]) + self.post_feedforward_layernorm_2(ar_buf[m:])) + ref_h) * self.layer_scalar  # fmt: skip
            pairs = [("mlp", ar_local[:m], ref_ar[:m]), ("moe", ar_local[m:], ref_ar[m:]), ("out", out, ref_out)]
            if next_layer is not None and next_normed is not None:
                pairs.append(("next", next_normed, next_layer.input_layernorm(ref_out)))
            gaps = {k: C.rel_l2(a, b) for k, a, b in pairs}
            if _SHADOW.record_gap(m, max(gaps.values())) and SHADOW["bad"] <= 5:
                halo_start_patches.say(f"layer shadow BAD #{SHADOW['bad']} m={m} layer={self.layer_idx} gaps={gaps} ti_eq={torch.equal(fused_ti, ref_ti)}")  # fmt: skip

        return out, next_normed

    module.Gemma4Model.__init__ = patched_model_init
    if not _STOCK_ATTN:
        module.Gemma4Attention.forward = fused_attn_forward
    if not _STOCK_LAYER:
        module.Gemma4DecoderLayer.forward = fused_layer_forward
    if _STOCK_ATTN or _STOCK_LAYER:
        halo_start_patches.say(f"layer math bisect: stock attention={_STOCK_ATTN}, stock decoder layer={_STOCK_LAYER}")
