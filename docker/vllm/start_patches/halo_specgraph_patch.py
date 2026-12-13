"""FULL CUDA graphs for MTP verify batches on Gemma 4's composite attention, for text-only rollouts.

vLLM 0.32.0 serves Gemma 4's attention through TRITON_FLASH_ATTN, a composite of Triton (image prefix masks) and
FlashAttention (causal). Its routing policy reports AttentionCGSupport.NEVER when any attention layer has an unclamped
sliding window, as the MTP assistant's layers do, and UNIFORM_SINGLE_TOKEN_DECODE otherwise
(vllm/v1/attention/backends/composite.py:104-111). With speculative decoding either one drops the whole engine to
PIECEWISE graphs (vllm/config/compilation.py:1414-1459), so every verify step runs attention eagerly, layer by layer.

Graphs are captured on the causal variant (capture_variant = 1), and a text-only rollout never routes to the image
variant, so the causal FlashAttention bound (UNIFORM_BATCH under FA4) is the composite's real one. This patch reports
it only where that holds, a Gemma 4 target with speculative decoding on FlashAttention 4, and keeps stock's answer
everywhere else; the routing then refuses at dispatch (the per-step metadata build, outside any captured region) any
batch that would need the image variant instead of replaying a graph captured for the other one. Opt-in
(HALO_START_PATCHES=...,specgraph); never for multimodal rollouts.
"""

import halo_start_patches


def _qualifies(vllm_config) -> bool:
    """A Gemma 4 target with a speculative config, served on FlashAttention 4: the case the bound above was read for."""
    from vllm.v1.attention.backends.fa_utils import get_flash_attn_version

    model_type = str(getattr(getattr(vllm_config.model_config, "hf_config", None), "model_type", ""))
    return (
        model_type.startswith("gemma4")
        and vllm_config.speculative_config is not None
        and get_flash_attn_version() == 4
    )


def apply(module) -> None:
    from vllm.v1.attention.backend import AttentionCGSupport

    routing = module.MMPrefixAttentionRouting
    if getattr(routing, "_halo_specgraph", False):
        return
    original_select = routing.select
    original_support = routing.get_cudagraph_support

    def get_cudagraph_support(vllm_config, kv_cache_spec):
        if not _qualifies(vllm_config):
            return original_support(vllm_config, kv_cache_spec)
        return AttentionCGSupport.UNIFORM_BATCH

    def select(self, metadata):
        variant = original_select(self, metadata)
        if variant != routing.capture_variant:
            raise RuntimeError(
                "halo specgraph patch: a batch needs Gemma 4's image-mask attention variant, but graphs were captured "
                "for the causal one; serve multimodal rollouts without the specgraph patch"
            )
        return variant

    routing.get_cudagraph_support = staticmethod(get_cudagraph_support)
    routing.select = select
    routing._halo_specgraph = True
    halo_start_patches.say("specgraph: composite attention reports UNIFORM_BATCH, text-only dispatch enforced")
