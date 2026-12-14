"""Job-wide settings every rank must agree on, and the COLLECTIVE check that refuses a divergence."""

import os
from datetime import timedelta

from halo.checkpoint.writing import (
    resolve_checkpoint_write_threads,
    resolve_checkpoint_writers_per_node,
    validate_checkpoint_write_threads,
    validate_checkpoint_writers_per_node,
)
from halo.distributed.expert_parallel.deepep.capacity import GIN_MAX_TOKENS_PER_RANK
from halo.distributed.expert_parallel.deepep.settings import (
    DEEPEP_GPU_TIMEOUT_S,
    DEEPEP_NUM_QPS,
    DEEPEP_NUM_SMS,
    EP_CAPACITY_DEDUP,
)
from halo.distributed.grad_reduce import GRAD_BUCKET_MB
from halo.env import (
    default_packed_microbatch_tokens,
    early_prefetch_submit,
    early_round_scoring,
    fs_probe_timeout,
    fsdp_prefetch_depth,
    nccl_timeout,
    prefix_tree_packing,
    single_bin_fused_loss,
    skip_zero_loss_no_grad,
    store_timeout,
    uncheckpointed_bin_tokens,
    weight_sync_dense_gather_ahead,
    weight_sync_gather_ahead,
    weight_sync_skip_unchanged_media,
    weight_sync_sparse,
    weight_sync_sparse_rebase_mb,
    weight_sync_sparse_update_mb,
    weight_sync_zero_copy,
)
from halo.model_loading.dtype import resolved_float32_matmul_precision
from halo.models.attention.sdpa_flex_sliding import flex_sliding_enabled
from halo.models.attention.selection import FLASH_ATTENTION_DETERMINISTIC_ENV, flash_attention_deterministic
from halo.runtime.consensus import reject_divergent_settings
from halo.runtime.ranks import has_process_group
from halo.weight_sync.parity_probe import resolve_parity_probe_mode

# Fixed by the launch or written identically on every rank (``full_determinism``), so one join per process is enough.
_env_uniformity_verified = False


def rank_uniform_settings() -> dict[str, object]:
    """Settings every rank of a collective path must agree on, as resolved values, so a launcher exporting a default on
    the head node only still passes. ``EP_DISABLE_GIN`` is DeepEP's raw string; unset or blank, the elastic backend
    derives it from topology identically on every rank of a group."""
    return {
        "HALO_EP_CAPACITY_DEDUP": EP_CAPACITY_DEDUP,
        "HALO_DEEPEP_GPU_TIMEOUT_SECONDS": DEEPEP_GPU_TIMEOUT_S,
        "HALO_DEEPEP_NUM_SMS": DEEPEP_NUM_SMS,
        "HALO_DEEPEP_NUM_QPS": DEEPEP_NUM_QPS,
        "HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK": GIN_MAX_TOKENS_PER_RANK,
        # In the operator's unit, so a divergence message names a value they can grep for.
        "HALO_GRAD_BUCKET_MB": GRAD_BUCKET_MB,
        "HALO_CHECKPOINT_WRITE_THREADS": resolve_checkpoint_write_threads(),
        "HALO_CHECKPOINT_WRITERS_PER_NODE": resolve_checkpoint_writers_per_node(),
        "DIST_NCCL_TIMEOUT_MINUTES": nccl_timeout() // timedelta(minutes=1),
        "DIST_STORE_TIMEOUT_HOURS": store_timeout() // timedelta(hours=1),
        "DIST_FS_PROBE_TIMEOUT_SECONDS": fs_probe_timeout() // timedelta(seconds=1),
        "EP_DISABLE_GIN": os.environ.get("EP_DISABLE_GIN", "").strip() or None,
        FLASH_ATTENTION_DETERMINISTIC_ENV: flash_attention_deterministic(),
        "HALO_FLEX_SLIDING": flex_sliding_enabled(),
        "HALO_FP32_MATMUL_PRECISION": resolved_float32_matmul_precision(),
        "HALO_PACKED_MICROBATCH_TOKENS": default_packed_microbatch_tokens(),
        "HALO_UNCHECKPOINTED_BIN_TOKENS": uncheckpointed_bin_tokens(),
        "HALO_EARLY_ROUND_SCORING": early_round_scoring(),
        "HALO_EARLY_PREFETCH_SUBMIT": early_prefetch_submit(),
        "HALO_PREFIX_TREE_PACKING": prefix_tree_packing(),
        "HALO_SINGLE_BIN_FUSED_LOSS": single_bin_fused_loss(),
        "HALO_SKIP_ZERO_LOSS_NO_GRAD": skip_zero_loss_no_grad(),
        "HALO_FSDP_PREFETCH_DEPTH": fsdp_prefetch_depth(),
        "HALO_WEIGHT_SYNC_GATHER_AHEAD": weight_sync_gather_ahead(),
        "HALO_WEIGHT_SYNC_DENSE_GATHER_AHEAD": weight_sync_dense_gather_ahead(),
        "HALO_WEIGHT_SYNC_ZERO_COPY": weight_sync_zero_copy(),
        "HALO_WEIGHT_SYNC_SKIP_UNCHANGED_MEDIA": weight_sync_skip_unchanged_media(),
        # The sparse push runs other collectives, sized by these budgets, on every rank.
        "HALO_WEIGHT_SYNC_SPARSE": weight_sync_sparse(),
        "HALO_WEIGHT_SYNC_SPARSE_UPDATE_MB": weight_sync_sparse_update_mb(),
        "HALO_WEIGHT_SYNC_SPARSE_REBASE_MB": weight_sync_sparse_rebase_mb(),
        "HALO_WEIGHT_SYNC_PARITY_PROBE": resolve_parity_probe_mode(),
    }


def agree_rank_uniform_env() -> None:
    """COLLECTIVE over the world, once per process: raise when ranks disagree on a setting, since a divergence hangs
    (with ``HALO_EP_CAPACITY_DEDUP`` off a rank runs the capacity all-reduce on every MoE layer, its peers once).
    Latches only once a process group exists. Also refuses a negative ``HALO_CHECKPOINT_WRITE_THREADS`` and a
    negative ``HALO_CHECKPOINT_WRITERS_PER_NODE``."""
    global _env_uniformity_verified
    if _env_uniformity_verified:
        return
    reject_divergent_settings(
        rank_uniform_settings(),
        "Rank-uniform toolkit environment",
        "Every rank of the job must agree on these — the check is world-wide, because "
        "HALO_EP_CAPACITY_DEDUP changes how many collectives a rank runs, HALO_GRAD_BUCKET_MB sets "
        "the chunk boundaries of the bucketed gradient reductions (EP, TP and QLoRA sweeps alike), "
        "HALO_CHECKPOINT_WRITE_THREADS whether a rank refuses a save its peers have entered, "
        "HALO_CHECKPOINT_WRITERS_PER_NODE which ranks retain which chunks of a gathered save, "
        "DIST_NCCL_TIMEOUT_MINUTES / DIST_STORE_TIMEOUT_HOURS decide which rank gives up on a join "
        "first, DIST_FS_PROBE_TIMEOUT_SECONDS how long every rank looks for the filesystem probe's file, "
        "FLASH_ATTENTION_DETERMINISTIC which attention backend a head_dim-256 model loads (FA4 or its "
        "fallback), HALO_FLEX_SLIDING which one an SDPA run of a sliding-window model loads, "
        "HALO_FP32_MATMUL_PRECISION whether a rank's fp32 matmuls round through TF32, "
        "HALO_PACKED_MICROBATCH_TOKENS whether a rank packs an on-policy GRPO round into the bins its peers run, "
        "HALO_UNCHECKPOINTED_BIN_TOKENS whether a rank agrees its packed slots' sizes with its peers, "
        "HALO_EARLY_ROUND_SCORING whether a rank polls and scores through the wait for a prefetched round, "
        "HALO_EARLY_PREFETCH_SUBMIT whether steady-state ranks submit the next prefetch round before awaiting the oldest, "
        "HALO_PREFIX_TREE_PACKING whether packed GRPO rounds deduplicate shared prefixes into DFS pre-order trees, "
        "HALO_SINGLE_BIN_FUSED_LOSS whether 1-bin packed environmental GRPO rounds fuse no-grad scoring into the loss forward, "
        "HALO_SKIP_ZERO_LOSS_NO_GRAD whether a rank skips zero-loss rows in the packed no-grad plan, "
        "HALO_FSDP_PREFETCH_DEPTH how many decoder-layer FSDP2 units each rank prefetches ahead, "
        "HALO_WEIGHT_SYNC_GATHER_AHEAD / HALO_WEIGHT_SYNC_DENSE_GATHER_AHEAD / HALO_WEIGHT_SYNC_ZERO_COPY / "
        "HALO_WEIGHT_SYNC_SKIP_UNCHANGED_MEDIA the collectives and staging the RL weight sync runs, "
        "HALO_WEIGHT_SYNC_PARITY_PROBE whether a rank runs the first push's probe forward, and the rest are wire "
        "parameters shared by both ends of the all-to-all.",
    )
    # Agreed by now, so a refused count raises on every rank before a save's first gather.
    validate_checkpoint_write_threads(resolve_checkpoint_write_threads())
    validate_checkpoint_writers_per_node(resolve_checkpoint_writers_per_node())
    _env_uniformity_verified = has_process_group()
