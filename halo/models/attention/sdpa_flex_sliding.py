"""The ``sdpa_flex_sliding`` attention: masked causal layers on compiled FlexAttention, wide-head global layers on
matmul attention or, on packed rows past its budget, mem-efficient attention per document; the rest on ``sdpa``."""

from __future__ import annotations

import inspect
import logging

import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from transformers.masking_utils import (
    ALL_MASK_ATTENTION_FUNCTIONS,
    and_masks,
    causal_mask_function,
    packed_sequence_mask_function,
    remap_positions_for_packed_sequence,
    sdpa_mask,
    sliding_window_causal_mask_function,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.hardware import is_blackwell_gpu, is_hopper_gpu
from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype
from halo.kernels.gemma4_norms import extract_packed_cu_seqlens_cuda
from halo.log import warn_once
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.hopper_d512_attention import (
    HOPPER_D512_HEAD_DIM,
    fused_tree_kv_gather,
    hopper_d512_tree_causal_attention,
    hopper_d512_varlen_causal_attention,
    supports_fused_tree_kv_gather,
    supports_hopper_d512_attention,
    warm_hopper_d512_attention,
)
from halo.models.attention.layout import (
    AttentionCall,
    attention_call,
    attention_calls,
    has_sliding_window_layers,
    resolve_head_dim,
)
from halo.models.attention.prefix_tree import TreeCausalMask, get_active_tree_attention_mask
from halo.models.attention.selection import (
    FLASH_MAX_HEAD_DIM,
    declared_model_class,
    effective_attn_implementation,
    flash_kernel,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
)
from halo.models.attention.tree import _GatherTokens
from halo.models.attention.tree_plan import GATHER_KEYS_PER_CALL

logger = logging.getLogger(__name__)

SDPA_FLEX_SLIDING = "sdpa_flex_sliding"

# A call carrying any of these keeps SDPA.
_SDPA_ONLY_KWARGS = ("s_aux", "softcap", "position_bias")

# Saved for backward per score: the fp32 softmax output and the 16-bit weights.
_SAVED_BYTES_PER_SCORE = 6
# 16 heads at 4,096 tokens per row; past it a global layer moves to mem-efficient SDPA.
MATMUL_GLOBAL_BUDGET_BYTES = 2 * 2**30

# Tuned on Gemma 4's head_dim-256 sliding layers on SM100+. A length-dependent choice would be a guard the compiled
# kernel recompiles on.
_SM100_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M": 128,
    "BLOCK_N": 64,
    "BLOCK_M1": 32,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 32,
    "num_warps": 8,
    "num_stages": 2,
}
_TUNED_HEAD_DIM = 256

# FlexAttention's block-sparsity tile.
_TILE = 128
# The narrowest query/key or value head Inductor's FlexAttention kernel takes (``tl.dot``'s minimum); a narrower
# one keeps SDPA, as a head wider than FLASH_MAX_HEAD_DIM does.
FLEX_MIN_HEAD_DIM = 16
# Query rows of a dense mask reduced to key runs per pass, to bound the temporaries.
_INTERVAL_ROWS = 256

# On the dense mask (empty for a mask SDPA serves), so every layer of a forward shares them and they are freed with it.
_BLOCK_MASKS_ATTR = "_flex_sliding_block_masks"
_DOCUMENTS_ATTR = "_flex_sliding_documents"
# ``custom_mask_type`` of the mem-efficient kernel: causal from each document's first query and key.
_CAUSAL_FROM_TOP_LEFT = 1

# Minimum head width to route packed Hopper calls directly to O(N) varlen masks + FA3 / Hopper d=512.
_HOPPER_VARLEN_MIN_HEAD_DIM = 256
_DUMMY_IDS = torch.empty((1, 1), dtype=torch.long)
_AND_MASKS_CODE = and_masks(causal_mask_function).__code__
_REMAP_POSITIONS_CODE = remap_positions_for_packed_sequence(causal_mask_function, _DUMMY_IDS).__code__
_PACKED_MASK_CODE = packed_sequence_mask_function(_DUMMY_IDS).__code__
_SLIDING_OVERLAY_CODE = (
    inspect.getclosurevars(sliding_window_causal_mask_function(2)).nonlocals["mask_functions"][0].__code__
)

# Every call has one shape family per attention signature (one padded row, a block mask, autocast off, all
# inputs requiring grad or none), so it compiles twice, a training and a forward-only graph, both at warm-up.
_compiled_flex = torch.compile(flex_attention, dynamic=True)

# The deterministic-algorithms mode the warm-up compiled under, ``None`` in a process that ran none.
_warmed_deterministic: bool | None = None

_warned_unwarmed_calls: set[tuple] = set()
# Cached FA3 varlen entry point on Hopper: ``False`` marks a probed miss so lookup runs once per process.
_fa3_varlen_fn = None


class _PackedCausalMask:
    """O(N) packed-document boundary metadata produced by ``_flex_sliding_mask`` on Hopper CUDA.

    Plain ``__slots__`` class (not a ``@dataclass``) so FSDP2's pytree traversal preserves ``lpt_cache`` across layers.
    """

    __slots__ = ("cu_seqlens", "max_seqlen", "batch_size", "seq_len", "local_size", "lpt_cache")

    def __init__(
        self,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        batch_size: int,
        seq_len: int,
        local_size: int | None,
        lpt_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        self.cu_seqlens = cu_seqlens
        self.max_seqlen = max_seqlen
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.local_size = local_size
        self.lpt_cache = {} if lpt_cache is None else lpt_cache

    def to_dense_bool_mask(self) -> torch.Tensor:
        device = self.cu_seqlens.device
        doc_ids = torch.zeros(self.batch_size * self.seq_len, dtype=torch.int32, device=device)
        if self.cu_seqlens.numel() > 2:
            doc_ids.index_fill_(0, self.cu_seqlens[1:-1].long(), 1)
            doc_ids = doc_ids.cumsum(0)
        doc_ids, pos = doc_ids.view(self.batch_size, self.seq_len), torch.arange(self.seq_len, device=device)
        allowed = (doc_ids[:, :, None] == doc_ids[:, None, :]) & (pos[None, :] <= pos[:, None])
        if self.local_size is not None:
            allowed &= (pos[:, None] - pos[None, :]) < self.local_size
        return allowed[:, None]


def _get_fa3_varlen_fn():
    global _fa3_varlen_fn
    if _fa3_varlen_fn is None:
        try:
            _fa3_varlen_fn = flash_kernel("flash_attention_3", varlen=True)
        except ImportError:
            _fa3_varlen_fn = False
    return _fa3_varlen_fn or None


def _is_sliding_window_causal(mask_function, local_size: int | None) -> bool:
    if local_size is None or getattr(mask_function, "__code__", None) is not _AND_MASKS_CODE:
        return False
    parts = inspect.getclosurevars(mask_function).nonlocals.get("mask_functions", ())
    return (
        len(parts) == 2
        and getattr(parts[0], "__code__", None) is _SLIDING_OVERLAY_CODE
        and parts[1] is causal_mask_function
    )


def _extract_packed_documents(
    mask_function, batch_size: int, seq_len: int, local_size: int | None, device: torch.device
) -> tuple[torch.Tensor, int] | None:
    """Extract ``(cu_seqlens, max_seqlen)`` iff ``mask_function`` is pure (packed or single-doc) causal/sliding."""
    if (local_size is None and mask_function is causal_mask_function) or _is_sliding_window_causal(
        mask_function, local_size
    ):
        return torch.arange(0, (batch_size + 1) * seq_len, seq_len, device=device, dtype=torch.int32), seq_len
    if getattr(mask_function, "__code__", None) is not _AND_MASKS_CODE:
        return None
    parts = inspect.getclosurevars(mask_function).nonlocals.get("mask_functions", ())
    if (
        len(parts) != 2
        or getattr(parts[0], "__code__", None) is not _REMAP_POSITIONS_CODE
        or getattr(parts[1], "__code__", None) is not _PACKED_MASK_CODE
    ):
        return None
    inner_fn = inspect.getclosurevars(parts[0]).nonlocals.get("mask_function")
    if not (
        inner_fn is causal_mask_function if local_size is None else _is_sliding_window_causal(inner_fn, local_size)
    ):
        return None
    packed_ids = inspect.getclosurevars(parts[1]).nonlocals.get("packed_sequence_mask")
    if not isinstance(packed_ids, torch.Tensor) or packed_ids.shape != (batch_size, seq_len):
        return None
    if packed_ids.is_cuda:
        fast = extract_packed_cu_seqlens_cuda(packed_ids, from_position_ids=False)
        if fast is not None:
            return fast
    bounds = torch.ones((batch_size, seq_len), dtype=torch.bool, device=packed_ids.device)
    bounds[:, 1:] = packed_ids[:, 1:] != packed_ids[:, :-1]
    rows, cols = bounds.nonzero(as_tuple=True)
    starts = (rows * seq_len + cols).to(torch.int32)
    cu = torch.cat([starts, starts.new_tensor([batch_size * seq_len])])
    return cu, int(cu.diff().max().item())


def _flex_sliding_mask(
    batch_size: int,
    q_length: int,
    kv_length: int,
    q_offset: int = 0,
    kv_offset: int = 0,
    mask_function=causal_mask_function,
    attention_mask: torch.Tensor | None = None,
    local_size: int | None = None,
    allow_is_causal_skip: bool = True,
    allow_is_bidirectional_skip: bool = False,
    use_vmap: bool = False,
    device: torch.device | str = "cpu",
    **kwargs,
):
    """Build an O(N) ``_PackedCausalMask`` on Hopper CUDA for unpadded causal/sliding rows; else ``sdpa_mask``."""
    active_tree = get_active_tree_attention_mask()
    if (
        active_tree is not None
        and batch_size == 1
        and q_offset == 0
        and kv_offset == 0
        and q_length == kv_length > 0
        and not allow_is_bidirectional_skip
    ):
        chosen = (
            (active_tree.get("sliding_attention") if local_size is not None else active_tree.get("full_attention"))
            if isinstance(active_tree, dict)
            else active_tree
        )
        if isinstance(chosen, TreeCausalMask) and chosen.seq_len == q_length:
            return chosen
    config, dtype, dev = kwargs.get("config"), kwargs.get("dtype"), torch.device(device)
    half_ok = dtype in (torch.bfloat16, torch.float16) or (
        dev.type == "cuda"
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") in (torch.bfloat16, torch.float16)
    )
    if (
        is_hopper_gpu()
        and dev.type == "cuda"
        and attention_mask is None
        and not use_vmap
        and not allow_is_bidirectional_skip
        and q_offset == 0
        and kv_offset == 0
        and q_length == kv_length > 0
        and half_ok
        and config is not None
        and not getattr(config, "num_kv_shared_layers", 0)
        and resolve_head_dim(config) >= _HOPPER_VARLEN_MIN_HEAD_DIM
        and not torch.are_deterministic_algorithms_enabled()
    ):
        extracted = _extract_packed_documents(mask_function, batch_size, q_length, local_size, dev)
        if extracted is not None:
            return _PackedCausalMask(*extracted, batch_size, q_length, local_size)
    return sdpa_mask(
        batch_size=batch_size,
        q_length=q_length,
        kv_length=kv_length,
        q_offset=q_offset,
        kv_offset=kv_offset,
        mask_function=mask_function,
        attention_mask=attention_mask,
        local_size=local_size,
        allow_is_causal_skip=allow_is_causal_skip,
        allow_is_bidirectional_skip=allow_is_bidirectional_skip,
        use_vmap=use_vmap,
        device=device,
        **kwargs,
    )


def _pad_to_tile(length: int) -> int:
    return -length % _TILE


def key_intervals(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Per query, the first and last key of a boolean ``[Q, K]`` mask as int32 ``[Q]`` tensors (an empty row gets
    ``first = K``, ``last = -1``), or ``None`` when some query's keys are not one contiguous run."""
    q_len, kv_len = allowed.shape
    first = torch.empty(q_len, dtype=torch.int32, device=allowed.device)
    last = torch.empty_like(first)
    contiguous = torch.ones((), dtype=torch.bool, device=allowed.device)
    for start in range(0, q_len, _INTERVAL_ROWS):
        rows = allowed[start : start + _INTERVAL_ROWS]
        count = rows.sum(dim=-1, dtype=torch.int32)
        lo = rows.view(torch.uint8).argmax(dim=-1)  # the first allowed key (0 for an empty row)
        runs = rows[:, 0].to(torch.int32) + (rows[:, 1:] & ~rows[:, :-1]).sum(dim=-1, dtype=torch.int32)
        contiguous &= (runs <= 1).all()
        empty = count == 0
        first[start : start + rows.shape[0]] = torch.where(empty, kv_len, lo)
        last[start : start + rows.shape[0]] = torch.where(empty, -1, lo + count - 1)
    if not contiguous.item():  # one host sync per mask, which every sliding layer of a forward shares
        return None
    return first, last


def interval_block_mask(first: torch.Tensor, last: torch.Tensor, kv_len: int) -> BlockMask:
    """Both sides padded to whole tiles. The mask function compares against the two ``[Q]`` bounds, as a ``[Q, K]``
    grid's flattened offset outgrows int32 past about 46k tokens."""
    q_len = first.shape[0]
    q_pad, kv_pad = q_len + _pad_to_tile(q_len), kv_len + _pad_to_tile(kv_len)
    first = torch.nn.functional.pad(first, (0, q_pad - q_len), value=kv_pad)
    last = torch.nn.functional.pad(last, (0, q_pad - q_len), value=-1)
    tile_first, tile_last = first.view(-1, _TILE), last.view(-1, _TILE)
    starts = torch.arange(0, kv_pad, _TILE, device=first.device, dtype=torch.int32)
    ends = starts + _TILE - 1
    full = (tile_first.amax(dim=1)[:, None] <= starts) & (tile_last.amin(dim=1)[:, None] >= ends)
    reached = (tile_first.amin(dim=1)[:, None] <= ends) & (tile_last.amax(dim=1)[:, None] >= starts)
    partial = reached & ~full

    def blocks(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        counts = selected.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        return counts[None, None], indices[None, None]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx >= first[q_idx]) & (kv_idx <= last[q_idx])

    return BlockMask.from_kv_blocks(
        *blocks(partial), *blocks(full), BLOCK_SIZE=_TILE, mask_mod=mask_mod, seq_lengths=(q_pad, kv_pad)
    )


def row_block_masks(attention_mask: torch.Tensor) -> list[BlockMask] | None:
    """``None`` when a row allows some query a non-contiguous set of keys, left to SDPA. Built once per mask."""
    masks = getattr(attention_mask, _BLOCK_MASKS_ATTR, None)
    if masks is not None:
        return masks or None
    kv_len = attention_mask.shape[-1]
    masks = []
    for row in attention_mask.to(torch.bool):
        intervals = key_intervals(row[0])
        if intervals is None:
            masks = []
            break
        masks.append(interval_block_mask(*intervals, kv_len))
    setattr(attention_mask, _BLOCK_MASKS_ATTR, masks)
    return masks or None


def causal_documents(attention_mask: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """``(cu_seqlens, max_len)`` when each query attends exactly its own document, from the document's first token up
    to itself; ``None`` for any other mask, which SDPA then serves. Built once per mask tensor."""
    if hasattr(attention_mask, _DOCUMENTS_ATTR):
        return getattr(attention_mask, _DOCUMENTS_ATTR)
    batch, _, seq, _ = attention_mask.shape
    positions = torch.arange(seq, dtype=torch.int32, device=attention_mask.device)
    causal = torch.ones((), dtype=torch.bool, device=attention_mask.device)
    starts, documents = [], None
    for row in attention_mask:
        intervals = key_intervals(row[0])
        if intervals is None:
            break
        first, last = intervals
        begins = first == positions
        document_start = torch.where(begins, positions, 0).cummax(dim=0).values
        causal &= ((last == positions) & (first == document_start)).all()
        starts.append(positions[begins] + len(starts) * seq)
    else:
        if causal.item():
            cu_seqlens = torch.cat([*starts, positions.new_tensor([batch * seq])])
            documents = cu_seqlens, int(cu_seqlens.diff().max())
    setattr(attention_mask, _DOCUMENTS_ATTR, documents)
    return documents


def _padded_rows(tensor: torch.Tensor) -> list[torch.Tensor]:
    """Each batch row of ``[B, H, S, D]`` as a contiguous ``[1, H, S', D]``, ``S'`` padded to whole tiles."""
    padding = _pad_to_tile(tensor.shape[-2])
    return [
        torch.nn.functional.pad(row, (0, 0, 0, padding)) if padding else row.contiguous() for row in tensor.split(1)
    ]


def _block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_masks: list[BlockMask],
    scaling: float | None,
) -> torch.Tensor:
    """Returns ``[B, S, H, D]``."""
    q_len = query.shape[-2]
    # fp32 rotary output beside 16-bit values would otherwise be a graph the warm-up never compiled.
    query, key, value = to_autocast_dtype(query, key, value)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value = (t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value))
    tuned = (
        query.dtype in (torch.bfloat16, torch.float16) and query.shape[-1] == _TUNED_HEAD_DIM and is_blackwell_gpu()
    )
    kernel_options = _SM100_SLIDING_KERNEL_OPTIONS if tuned else None
    rows = zip(_padded_rows(query), _padded_rows(key), _padded_rows(value), block_masks, strict=True)
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        out = torch.cat(
            [
                _compiled_flex(
                    q,
                    k,
                    v,
                    block_mask=block_mask,
                    scale=scaling,
                    enable_gqa=query.shape[1] != key.shape[1],
                    kernel_options=kernel_options,
                )
                for q, k, v, block_mask in rows
            ]
        )
    return out[:, :, :q_len].transpose(1, 2).contiguous()


class _Fp32ScoreMatmul(torch.autograd.Function):
    """In at least fp32 at 16-bit GEMM speed (upcast inputs would run an fp32 GEMM, ~18x slower at Gemma 4's shapes).
    :func:`bmm_fp32` has no derivative on that path, hence the explicit backward."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key_t: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(query, key_t)
        return bmm_fp32(query, key_t)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        query, key_t = ctx.saved_tensors
        grad = grad.to(query.dtype)
        grad_query = torch.bmm(grad, key_t.transpose(1, 2)) if ctx.needs_input_grad[0] else None
        grad_key_t = torch.bmm(query.transpose(1, 2), grad) if ctx.needs_input_grad[1] else None
        return grad_query, grad_key_t


def _matmul_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    is_causal: bool,
) -> torch.Tensor:
    """Two matmuls and a softmax over fp32 logits, as mem-efficient SDPA keeps them. Each KV group's query heads stack
    on the sequence axis, so no KV copy is made; masked scores take the dtype minimum, so no row softmaxes to NaN."""
    batch, heads, q_len, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    causal = attention_mask is None and is_causal and q_len > 1
    if causal:
        key, value = key[:, :, :q_len], value[:, :, :q_len]
    kv_len = key.shape[-2]
    q = query.reshape(batch * kv_heads, group * q_len, dim)
    k = key.reshape(batch * kv_heads, kv_len, dim)
    q, k = to_autocast_dtype(q, k)  # bmm's out_dtype form falls through autocast
    scores = _Fp32ScoreMatmul.apply(q, k.transpose(1, 2))
    if scaling != 1.0:
        scores.mul_(scaling)
    scores = scores.view(batch, kv_heads, group, q_len, kv_len)
    if causal:
        allowed = torch.ones(q_len, kv_len, dtype=torch.bool, device=query.device).tril()
    elif attention_mask is not None:
        allowed = (
            attention_mask[:, :, None]
            if attention_mask.shape[1] == 1
            else attention_mask.view(batch, kv_heads, group, q_len, kv_len)
        )
    else:
        allowed = None
    if allowed is not None:
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    # Rebound, so the fp32 logits are freed before the 16-bit copy of the weights is made.
    scores = torch.softmax(scores, dim=-1)
    out = torch.matmul(scores.to(query.dtype).view(batch, kv_heads, group * q_len, kv_len), value)
    return out.view(batch, heads, q_len, dim).transpose(1, 2).contiguous()


class _VarlenCausalAttention(torch.autograd.Function):
    """The kernel SDPA runs these heads on, causal within each ``cu_seqlens`` document, over their own tiles."""

    @staticmethod
    def forward(ctx, query, key, value, cu_seqlens: torch.Tensor, max_len: int, scale: float) -> torch.Tensor:
        records_grad = any(ctx.needs_input_grad[:3])
        out, logsumexp, seed, offset, *_ = torch.ops.aten._efficient_attention_forward(
            query,
            key,
            value,
            None,
            cu_seqlens,
            cu_seqlens,
            max_len,
            max_len,
            0.0,
            _CAUSAL_FROM_TOP_LEFT,
            compute_log_sumexp=records_grad,
            scale=scale,
        )
        if records_grad:
            ctx.save_for_backward(query, key, value, out, logsumexp, cu_seqlens, seed, offset)
            ctx.max_len, ctx.scale = max_len, scale
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        query, key, value, out, logsumexp, cu_seqlens, seed, offset = ctx.saved_tensors
        grad_query, grad_key, grad_value, _ = torch.ops.aten._efficient_attention_backward(
            grad.contiguous(),
            query,
            key,
            value,
            None,
            out,
            cu_seqlens,
            cu_seqlens,
            ctx.max_len,
            ctx.max_len,
            logsumexp,
            0.0,
            seed,
            offset,
            _CAUSAL_FROM_TOP_LEFT,
            False,
            scale=ctx.scale,
        )
        return grad_query, grad_key, grad_value, None, None, None


def _fa3_tree_sliding_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    tree_mask: TreeCausalMask,
    scaling: float,
    sliding_window: int | None,
) -> torch.Tensor | None:
    """Native Hopper FA3 bottom-right causal+sliding attention over DFS pre-order tree segments."""
    cu_q, cu_k, max_q, max_k, k_index = tree_mask.to_sliding_fa3_plan(sliding_window)
    if k_index is not None and k_index.numel() > GATHER_KEYS_PER_CALL:
        return None
    batch, heads, seq, dim = query.shape
    q3, k3, v3 = (
        t.transpose(1, 2).reshape(batch * seq, t.shape[1], dim).contiguous()
        for t in to_autocast_dtype(query, key, value)
    )
    if k_index is not None:
        csr = tree_mask.to_sliding_csr_tensors(sliding_window)
        if csr is not None and supports_fused_tree_kv_gather(k3, v3):
            k3, v3 = fused_tree_kv_gather(k3, v3, *csr)
        else:
            k3 = _GatherTokens.apply(k3, k_index, 0)
            v3 = _GatherTokens.apply(v3, k_index, 0)
    window = (sliding_window - 1, 0) if sliding_window is not None else (-1, -1)
    with torch.autocast(query.device.type, enabled=False):
        out = _get_fa3_varlen_fn()(
            q3,
            k3,
            v3,
            cu_q,
            cu_k,
            max_q,
            max_k,
            softmax_scale=scaling,
            causal=True,
            window_size=window,
        )
    return (out[0] if isinstance(out, tuple) else out).view(batch, seq, heads, dim)


def _fa3_varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    scaling: float,
    sliding_window: int | None,
) -> torch.Tensor:
    batch, heads, seq, dim = query.shape
    q3, k3, v3 = (
        t.transpose(1, 2).reshape(batch * seq, t.shape[1], dim).contiguous()
        for t in to_autocast_dtype(query, key, value)
    )
    window = (sliding_window - 1, 0) if sliding_window is not None else (-1, -1)
    with torch.autocast(query.device.type, enabled=False):
        out = _get_fa3_varlen_fn()(
            q3,
            k3,
            v3,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            softmax_scale=scaling,
            causal=True,
            window_size=window,
        )
    return (out[0] if isinstance(out, tuple) else out).view(batch, seq, heads, dim)


def _varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: tuple[torch.Tensor, int],
    scaling: float,
) -> torch.Tensor:
    """The KV heads repeat per query group as SDPA repeats them. Returns ``[B, S, H, D]``."""
    batch, heads, seq, dim = query.shape
    query, key, value = to_autocast_dtype(query, key, value)

    def tokens(tensor: torch.Tensor) -> torch.Tensor:
        tokens_first, group = tensor.transpose(1, 2), heads // tensor.shape[1]
        if group > 1:
            tokens_first = tokens_first.repeat_interleave(group, dim=2)
        return tokens_first.reshape(1, batch * seq, heads, dim)

    with torch.autocast(query.device.type, enabled=False):
        out = _VarlenCausalAttention.apply(tokens(query), tokens(key), tokens(value), *documents, scaling)
    return out.view(batch, seq, heads, dim)


def _flex_widths(head_dim: int, v_head_dim: int) -> bool:
    return min(head_dim, v_head_dim) >= FLEX_MIN_HEAD_DIM and head_dim <= FLASH_MAX_HEAD_DIM


def _flex_runs(call: AttentionCall) -> bool:
    return _flex_widths(call.head_dim, call.v_head_dim) and call.softcap is None


def _flex_call(module: torch.nn.Module) -> AttentionCall | None:
    call = attention_call(module)
    return call if call is not None and _flex_runs(call) else None


def _flex_serves(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    window: int | None,
    scaling: float | None,
) -> bool:
    """Whether FlexAttention takes a masked call: more queries than the window and one tile (a single-tile row gives
    the block mask size-1 dims, which Dynamo specializes on), and the heads, widths and scaling of the call the warm-up
    compiles for the module, so no call compiles mid-run."""
    if not (
        attention_mask is not None
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and _flex_widths(query.shape[-1], value.shape[-1])
        and query.shape[-2] > max(window or 0, _TILE)
    ):
        return False
    call = _flex_call(module)
    expected = None if call is None else (call.heads, call.kv_heads, call.head_dim, call.v_head_dim, call.scaling)
    made = (query.shape[1], key.shape[1], query.shape[-1], value.shape[-1], scaling)
    if made == expected:
        return True
    warn_once(
        logger,
        _warned_unwarmed_calls,
        (type(module).__name__, made),
        "%s: a %s call (query / KV heads, query / value widths, scaling) %s is not the call the FlexAttention "
        "warm-up compiles for its module, %s, so it runs SDPA",
        SDPA_FLEX_SLIDING,
        type(module).__name__,
        made,
        expected,
    )
    return False


def _varlen_serves(query: torch.Tensor, key: torch.Tensor, attention_mask: torch.Tensor | None) -> bool:
    return (
        attention_mask is not None
        and query.shape[-2] == key.shape[-2]
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and query.shape[-1] > FLASH_MAX_HEAD_DIM
    )


def flex_sliding_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | _PackedCausalMask | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Hopper packed causal/sliding calls on FA3 (d<=256) or Triton d=512; mem-efficient-only causal global calls
    within the budget on matmul attention, masked causal calls on FlexAttention, wide-head ones past the budget on
    per-document attention, the rest on ``sdpa``."""
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling
    keqv_perm = bool(kwargs.pop("_gemma4_keqv_perm", False))
    base_ok = (
        query.is_cuda
        and not dropout
        and not kwargs.get("output_attentions", False)
        and getattr(module, "is_causal", False)
        and all(kwargs.get(name) is None for name in _SDPA_ONLY_KWARGS)
    )
    if isinstance(attention_mask, TreeCausalMask):
        tree = attention_mask
        if (
            base_ok
            and query.shape[0] == 1
            and query.shape[-2] == tree.seq_len
            and key.shape[-2] == tree.seq_len
            and query.shape[-1] == value.shape[-1]
        ):
            q_cast, k_cast, v_cast = to_autocast_dtype(query, key, value)
            window = sliding_window if sliding_window is not None else tree.local_size
            if (
                not keqv_perm
                and q_cast.shape[-1] <= FLASH_MAX_HEAD_DIM
                and q_cast.dtype in (torch.bfloat16, torch.float16)
                and _get_fa3_varlen_fn() is not None
            ):
                out = _fa3_tree_sliding_attention(q_cast, k_cast, v_cast, tree, scale, window)
                if out is not None:
                    return out, None
            if (
                sliding_window is None
                and tree.local_size is None
                and keqv_perm
                and supports_hopper_d512_attention(q_cast, k_cast, v_cast, keqv_perm=True)
            ):
                return hopper_d512_tree_causal_attention(q_cast, k_cast, v_cast, tree, scale), None
            if _flex_widths(q_cast.shape[-1], v_cast.shape[-1]) and tree.seq_len > _TILE:
                return _block_sparse_attention(query, key, value, [tree.to_sliding_block_mask()], scaling), None
        attention_mask = tree.to_dense_bool_mask()

    if isinstance(attention_mask, _PackedCausalMask):
        packed = attention_mask
        if (
            base_ok
            and query.shape[0] == packed.batch_size
            and query.shape[-2] == packed.seq_len
            and key.shape[-2] == packed.seq_len
            and query.shape[-1] == value.shape[-1]
        ):
            q_cast, k_cast, v_cast = to_autocast_dtype(query, key, value)
            if (
                not keqv_perm
                and q_cast.shape[-1] <= FLASH_MAX_HEAD_DIM
                and q_cast.dtype in (torch.bfloat16, torch.float16)
                and _get_fa3_varlen_fn() is not None
            ):
                window = sliding_window if sliding_window is not None else packed.local_size
                return _fa3_varlen_causal_attention(
                    q_cast, k_cast, v_cast, packed.cu_seqlens, packed.max_seqlen, scale, window
                ), None
            if sliding_window is None and packed.local_size is None:
                if keqv_perm and supports_hopper_d512_attention(q_cast, k_cast, v_cast, keqv_perm=True):
                    return hopper_d512_varlen_causal_attention(
                        q_cast, k_cast, v_cast, packed.cu_seqlens, scale, lpt_cache=packed.lpt_cache
                    ), None
                if not keqv_perm and q_cast.shape[-1] > FLASH_MAX_HEAD_DIM:
                    return _varlen_causal_attention(
                        q_cast, k_cast, v_cast, (packed.cu_seqlens, packed.max_seqlen), scale
                    ), None
        attention_mask = packed.to_dense_bool_mask()

    boolean_mask = attention_mask is None or attention_mask.dtype == torch.bool
    eligible = base_ok and boolean_mask
    mem_efficient_only = (
        eligible
        and sliding_window is None
        and query.shape[-1] == value.shape[-1]
        # SDPA would run this head on its mem-efficient kernel alone.
        and (query.shape[-1] > FLASH_MAX_HEAD_DIM or not torch.backends.cuda.flash_sdp_enabled())
    )
    if (
        mem_efficient_only
        and query.shape[:-1].numel() * key.shape[-2] * _SAVED_BYTES_PER_SCORE <= MATMUL_GLOBAL_BUDGET_BYTES
    ):
        causal = module.is_causal if is_causal is None else is_causal
        return _matmul_global_attention(query, key, value, attention_mask, scale, causal), None
    if eligible and _flex_serves(module, query, key, value, attention_mask, sliding_window, scaling):
        block_masks = row_block_masks(attention_mask)
        if block_masks is not None:
            return _block_sparse_attention(query, key, value, block_masks, scaling), None
    if mem_efficient_only and _varlen_serves(query, key, attention_mask):
        documents = causal_documents(attention_mask)
        if documents is not None:
            return _varlen_causal_attention(query, key, value, documents, scale), None
    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
    )


def register_flex_sliding_attention() -> str:
    if SDPA_FLEX_SLIDING not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, flex_sliding_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, _flex_sliding_mask)
        logger.info(
            f"Registered attention '{SDPA_FLEX_SLIDING}': Hopper packed layers on FA3/Triton d=512, masked causal "
            "layers (sliding windows, packed documents) on compiled block-sparse FlexAttention, mem-efficient-only "
            "global layers on matmul attention or, on packed rows past its budget, per-document attention, rest on SDPA."
        )
    return SDPA_FLEX_SLIDING


def flex_sliding_enabled() -> bool:
    return env_flag("HALO_FLEX_SLIDING", True)


def resolve_flex_sliding_attn_implementation(model_config, attn_implementation: str) -> str:
    """Taken where the run resolved to ``sdpa`` on CUDA for a model with sliding-window layers or a head wider than
    flash runs. Plain SDPA stays for a model whose every call carries what these kernels are not given (GptOss's sinks,
    Gemma 2's softcap), a class transformers does not declare backend-compatible (Inkling, whose calls carry a dense
    relative bias) and remote code, whose attention need not dispatch through the registry."""
    if (
        attn_implementation != "sdpa"
        or not torch.cuda.is_available()
        or not flex_sliding_enabled()
        or uses_gpt_oss_sinks(model_config)
        or has_attention_logit_softcap(model_config)
    ):
        return attn_implementation
    model_class = declared_model_class(model_config)
    if (
        model_class is None
        or not model_class.is_backend_compatible()
        or not (has_sliding_window_layers(model_config) or has_head_dim_beyond_flash(model_config))
    ):
        return attn_implementation
    return register_flex_sliding_attention()


def flex_attention_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """The call arguments the compiled kernel's guards key on."""
    return {call for call in attention_calls(model) if _flex_runs(call)}


def warm_flex_sliding_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the training and forward-only graphs of each masked call, so no rank compiles one mid-run, and record
    the deterministic mode they compiled under. Rank-local; the caller fences it."""
    global _warmed_deterministic
    if effective_attn_implementation(model.config) != SDPA_FLEX_SLIDING:
        return
    calls = flex_attention_calls(model)
    if not calls and not is_hopper_gpu():  # no graph for a later mode to miss
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.window or 0, _TILE)
        seq = 2 * span + 3  # past the window and a tile, off the tile edge (the padded path)
        positions = torch.arange(seq, device=device)
        document = positions >= span  # two documents
        mask = (positions[None] <= positions[:, None]) & (document[None] == document[:, None])
        if call.window:
            mask &= positions[:, None] - positions[None] < call.window
        block_masks = row_block_masks(mask[None, None])
        q_shape, k_shape = (1, call.heads, seq, call.head_dim), (1, call.kv_heads, seq, call.head_dim)
        v_shape = (1, call.kv_heads, seq, call.v_head_dim)
        for records_grad in (True, False):
            q = torch.zeros(q_shape, device=device, dtype=dtype, requires_grad=records_grad)
            k = torch.zeros(k_shape, device=device, dtype=dtype, requires_grad=records_grad)
            v = torch.zeros(v_shape, device=device, dtype=dtype, requires_grad=records_grad)
            out = _block_sparse_attention(q, k, v, block_masks, call.scaling)
            if records_grad:
                out.sum().backward()
    _warmed_deterministic = torch.are_deterministic_algorithms_enabled()
    if is_hopper_gpu() and not _warmed_deterministic:
        cu_seqlens = torch.tensor([0, 128, 193], device=device, dtype=torch.int32)
        keqv = getattr(getattr(model.config, "text_config", model.config), "attention_k_eq_v", False)
        for call in sorted(attention_calls(model), key=str):
            scale = call.head_dim**-0.5 if call.scaling is None else call.scaling
            if call.head_dim == call.v_head_dim == HOPPER_D512_HEAD_DIM and dtype == torch.bfloat16 and keqv:
                warm_hopper_d512_attention(call.heads, call.kv_heads, scaling=scale, device=device)
            elif (
                call.head_dim == call.v_head_dim <= FLASH_MAX_HEAD_DIM
                and dtype in (torch.bfloat16, torch.float16)
                and _get_fa3_varlen_fn() is not None
            ):
                q, k, v = (
                    torch.zeros((1, h, 193, call.head_dim), device=device, dtype=dtype, requires_grad=True)
                    for h in (call.heads, call.kv_heads, call.kv_heads)
                )
                _fa3_varlen_causal_attention(q, k, v, cu_seqlens, 128, scale, call.window).sum().backward()
    logger.info(
        f"Compiled the {SDPA_FLEX_SLIDING} FlexAttention kernels of {len(calls)} call(s) (training and forward-only)"
    )


def reject_full_determinism_after_warmup(full_determinism: bool) -> None:
    """Call before ``Trainer.__init__`` turns it on. Dynamo guards on the mode, so each rank would recompile at its own
    first long masked call while its peers wait in the next collective."""
    if full_determinism and _warmed_deterministic is False:
        raise ValueError(
            f"full_determinism: true cannot run with the {SDPA_FLEX_SLIDING} attention this model was built with: "
            "its FlexAttention graphs were compiled at load without deterministic mode, which full_determinism "
            "turns on afterwards, so each rank would recompile them at its own first long masked call while its "
            "peers wait in the next collective (a DeepEP dispatch times out). Set HALO_FLEX_SLIDING=0 to build "
            "the model on plain SDPA, or drop full_determinism."
        )
