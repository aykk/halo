"""Sparse weight pushes from the training shards (``HALO_WEIGHT_SYNC_SPARSE=1``, vLLM's ``sparse_nccl`` wire).

Every rank keeps the acknowledged copy of the blocks it holds of each pushed hub tensor (its FSDP2 shard, in hub order)
and diffs its live shard against it, out of place and bitwise. Only the changed elements travel, as global hub indices
and values, to the forwarding rank, which sends them through the pool's sparse session; no full tensor is gathered. A
tensor with no acknowledged copy (the first push, a changed shape or dtype, after any failure or reconnect) is rebased:
every element, in hub ranges of at most ``HALO_WEIGHT_SYNC_SPARSE_REBASE_MB``, each rank sending the part it holds. The
acknowledged copies change on every rank at once, and only after every server closed the push; a failure anywhere
forgets them on every rank, as does a move of the pool's ``sparse_generation`` (a reconnect, a close), so the next push
rebases.

Scope, refused on every rank with every reason named: parameters as FSDP2 leaves them (DTensor ``Shard(0)`` over one
mesh of every rank, in rank order), or frozen plain tensors FSDP2 left out whole, identical on every rank (compared
bit for bit once) and sourced from the forwarding rank; EP layers at ep_size 1 with expert TP 1,
the fused expert layout and no expert LoRA; no PEFT, hand-sliced TP shards, engine-loaded buffers, reverse
WeightConverter on a pushed name, or fp8 rollout weights; the forwarding rank is global rank 0 and holds a
``WeightSyncPool``."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

import torch
import torch.distributed as dist
from accelerate.utils import is_peft_model
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase, named_ep_layers
from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.distributed.tensor_parallel.plain_params import hand_sliced_suffixes
from halo.env import weight_sync_sparse_rebase_mb, weight_sync_sparse_update_mb
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.expert_layout import ExpertLayoutKind, to_hub_expert_tensors
from halo.runtime.collectives import broadcast_from_rank0, collective_device
from halo.runtime.consensus import DeferredRankFailure, agree_across_ranks, rank_max, reject_across_ranks
from halo.runtime.ranks import has_process_group
from halo.trainers.grpo.rollout.weight_push import (
    _dense_params,
    _engine_loaded_buffer_attrs,
    _HubForwarder,
    _unchanged_media_prefixes,
)
from halo.weight_sync.sparse_delta import MAX_SPARSE_ELEMENTS, SparsePatch, changed_elements

logger = logging.getLogger(__name__)

# The rank that receives every change and sends it on; weight_push.FORWARDING_RANK.
FORWARDING_RANK = 0
_STATE_ATTR = "_halo_sparse_push_state"


class _Refused(Exception):
    """A tensor or layer outside the verified scope."""


@dataclass(frozen=True)
class _Item:
    """One pushed hub tensor and the block of it this rank holds: ``numel`` elements from flat index ``offset``."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    offset: int
    numel: int

    @property
    def total(self) -> int:
        return math.prod(self.shape)


@dataclass
class _Group:
    """Items whose blocks one call produces: ``produce()`` maps each hub name this rank holds to its flat block, which may
    alias the live weights."""

    items: list[_Item]
    produce: Callable[[], dict[str, torch.Tensor]]


@dataclass
class SparsePushState:
    """Per rank: what every server acknowledged. ``acked`` (hub name to shape and dtype) is the same on every rank;
    ``blocks`` holds this rank's acknowledged blocks, flat, in hub order."""

    acked: dict[str, tuple[tuple[int, ...], torch.dtype]] = field(default_factory=dict)
    blocks: dict[str, torch.Tensor] = field(default_factory=dict)
    # The pool (its lifetime token) and generation the copies were acknowledged under.
    key: tuple[str, int] | None = None
    # Frozen plain tensors already found identical on every rank.
    compared: set[str] = field(default_factory=set)

    def forget(self) -> None:
        self.acked.clear()
        self.blocks.clear()
        self.compared.clear()
        self.key = None


def push_state(model: torch.nn.Module) -> SparsePushState:
    state = getattr(model, _STATE_ATTR, None)
    if state is None:
        state = SparsePushState()
        object.__setattr__(model, _STATE_ATTR, state)
    return state


def _world() -> tuple[int, int]:
    return (dist.get_rank(), dist.get_world_size()) if has_process_group() else (0, 1)


# ---- planning -------------------------------------------------------------------------------------------------------


class _Namer:
    """The hub name the dense push forwards a runtime name under, through its own forwarder; refuses a name a reverse
    WeightConverter claims or transforms."""

    def __init__(self, model: torch.nn.Module, ep_layers: dict[str, EPMoELayerBase]):
        self._sent: list[tuple[str, torch.Tensor]] = []
        self._forwarder = _HubForwarder(self, model, ep_layers, None, DeferredRankFailure("sparse push naming"), None)

    def update_named_param(self, name: str, tensor: torch.Tensor, *, owned: bool = False) -> None:
        self._sent.append((name, tensor))

    def __call__(self, name: str, placeholder: torch.Tensor) -> str:
        self._sent.clear()
        self._forwarder._forward(name, placeholder, False, False)
        if self._forwarder._held:
            self._forwarder._held.clear()
            raise _Refused("a reverse WeightConverter claims it, so its hub tensor is built from several sources")
        if len(self._sent) != 1 or self._sent[0][1] is not placeholder:
            raise _Refused("the forwarder transforms or splits it on the way to the hub")
        return self._sent[0][0]


def _check_dtensor(data: DTensor, world: int) -> tuple[torch.Tensor, int]:
    """This rank's local rows of a ``Shard(0)`` DTensor and the global index of the first."""
    mesh = data.device_mesh
    if mesh.ndim != 1 or tuple(data.placements) != (Shard(0),):
        raise _Refused(f"placements {tuple(data.placements)} over a {mesh.ndim}-D mesh, not Shard(0) over one")
    if mesh.mesh.flatten().tolist() != list(range(world)):
        raise _Refused(f"its mesh {mesh.mesh.flatten().tolist()} is not every rank in order")
    local = data._local_tensor
    local_shape, global_offset = compute_local_shape_and_global_offset(data.shape, mesh, data.placements)
    if tuple(local.shape) != tuple(local_shape):
        raise _Refused(f"its local shard {tuple(local.shape)} is not the {tuple(local_shape)} its placement gives")
    if local.numel() and not local.is_contiguous():
        raise _Refused("its local shard is not contiguous")
    return local, (int(global_offset[0]) if local.numel() else 0)


def _held_rows(
    name: str, param: torch.Tensor, rank: int, world: int, replicated: list
) -> tuple[torch.Tensor | None, int]:
    """This rank's rows of ``param`` and the global index of the first; ``None`` where it holds none. A plain tensor in a
    multi-rank run must be one FSDP2 left out whole and frozen (a dtype no trainable tensor shares, a frozen trunk): the
    forwarding rank alone sources it, and it joins ``replicated``, whose copies the plan compares across ranks."""
    data = param.data
    if isinstance(data, DTensor):
        local, start = _check_dtensor(data, world)
        return (local if local.numel() else None), start
    if not data.is_contiguous():
        raise _Refused("it is not contiguous")
    if world > 1:
        if param.requires_grad:
            raise _Refused("a trainable plain tensor in a multi-rank run (FSDP2 shards every trainable one in scope)")
        replicated.append((name, data))
    return (data if rank == FORWARDING_RANK else None), 0


_COMPARE_CHUNK_BYTES = 16 << 20


def _replicas_differ(replicated: list[tuple[str, torch.Tensor]]) -> bool:
    """COLLECTIVE: whether any rank's copy of a frozen plain tensor differs from the forwarding rank's, bit for bit, by
    broadcasting the forwarding rank's in bounded chunks. Every rank holds the same list, so the broadcasts pair up; a
    local failure counts as a difference and never skips a broadcast."""
    differ = False
    for _, tensor in replicated:
        bits = tensor.reshape(-1).view(torch.uint8)
        for start in range(0, bits.numel(), _COMPARE_CHUNK_BYTES):
            mine = bits[start : start + _COMPARE_CHUNK_BYTES]
            theirs = mine.clone() if dist.get_rank() == FORWARDING_RANK else torch.empty_like(mine)
            dist.broadcast(theirs, src=FORWARDING_RANK)
            try:
                differ = differ or not torch.equal(mine, theirs)
            except Exception:  # noqa: BLE001 - a local failure must not skip the next broadcast
                differ = True
    return bool(rank_max([int(differ)])[0])


def _dense_group(
    name: str, param: torch.nn.Parameter, namer: _Namer, rank: int, world: int, replicated: list
) -> _Group:
    data = param.data
    shape = tuple(data.shape)
    if math.prod(shape) > MAX_SPARSE_ELEMENTS:
        raise _Refused(f"{math.prod(shape)} elements, past the sparse wire's int32 indices")
    hub = namer(name, torch.empty(shape, dtype=data.dtype, device="meta"))
    local, start = _held_rows(name, param, rank, world, replicated)
    plane = math.prod(shape[1:]) if shape else 1
    numel = 0 if local is None else local.numel()
    item = _Item(hub, shape, data.dtype, start * plane, numel)
    return _Group([item], lambda: {} if local is None else {hub: local.reshape(-1)})


def _expert_group(
    layer_name: str, layer: EPMoELayerBase, namer: _Namer, rank: int, world: int, replicated: list
) -> _Group:
    layout = layer.FAMILY.expert_layout
    if layout.kind is not ExpertLayoutKind.FUSED:
        raise _Refused(f"the {layout.kind.name} expert layout (only FUSED is verified)")
    if layer.ep_config.ep_size != 1 or layer.expert_tp_size != 1:
        raise _Refused(
            f"ep_size {layer.ep_config.ep_size}, expert TP {layer.expert_tp_size} (only 1 and 1 are verified)"
        )
    if layer.has_expert_lora:
        raise _Refused("native expert LoRA")
    params = dict(layer._base_expert_named_params())
    if set(params) != {"gate_up_proj", "down_proj"}:
        raise _Refused(f"expert tensors {sorted(params)}, not gate_up_proj and down_proj")
    held = {attr: _held_rows(f"{layer_name}.{attr}", param, rank, world, replicated) for attr, param in params.items()}
    if len({(local is None, start, None if local is None else local.shape[0]) for local, start in held.values()}) != 1:
        raise _Refused("gate_up_proj and down_proj hold different experts on this rank")
    full = {
        attr: torch.empty(param.data.shape, dtype=param.data.dtype, device="meta") for attr, param in params.items()
    }
    hub_meta = to_hub_expert_tensors(layout, full, device="meta")
    local, start = held["gate_up_proj"]
    rows = 0 if local is None else local.shape[0]
    experts = params["gate_up_proj"].data.shape[0]
    items, keys = [], {}
    for key, meta in hub_meta.items():
        if meta.shape[0] != experts:
            raise _Refused(f"its hub {key} is not expert-major ({tuple(meta.shape)})")
        if meta.numel() > MAX_SPARSE_ELEMENTS:
            raise _Refused(f"{key} has {meta.numel()} elements, past the sparse wire's int32 indices")
        name = namer(f"{layer_name}.{key}", meta)
        plane = math.prod(meta.shape[1:])
        items.append(_Item(name, tuple(meta.shape), meta.dtype, start * plane, rows * plane))
        keys[key] = name

    def produce() -> dict[str, torch.Tensor]:
        if local is None:
            return {}
        # The transform the dense push's gather applies to the full banks, applied to this rank's experts alone: it
        # works expert by expert, so it yields this rank's rows of each hub tensor.
        hub = to_hub_expert_tensors(layout, {attr: rows_ for attr, (rows_, _) in held.items()}, device=local.device)
        return {keys[key]: tensor.reshape(-1) for key, tensor in hub.items()}

    return _Group(items, produce)


def _plan(model: torch.nn.Module, rank: int, world: int, compared: set[str]) -> tuple[list[_Group], list[str]]:
    """COLLECTIVE under HALO_WEIGHT_SYNC_SKIP_UNCHANGED_MEDIA, as the dense push: every pushed tensor, in the dense
    push's order, and every reason the push is out of scope."""
    groups: list[_Group] = []
    reasons: list[str] = []
    replicated: list[torch.Tensor] = []
    ep_layers = dict(named_ep_layers(model))
    try:
        if is_peft_model(model):
            reasons.append("PEFT adapters (the sparse push sends no fold)")
        if hand_sliced_suffixes(model):
            reasons.append("hand-sliced tensor-parallel shards")
        config = getattr(base_transformers_model(model), "config", None)
        namer = _Namer(model, ep_layers)
        for layer_name, layer in ep_layers.items():
            try:
                groups.append(_expert_group(layer_name, layer, namer, rank, world, replicated))
            except _Refused as refusal:
                reasons.append(f"{layer_name} experts: {refusal}")
            except Exception as e:  # noqa: BLE001 - joined on every rank, as a refusal is
                reasons.append(f"{layer_name} experts: {type(e).__name__}: {e}")
            if _engine_loaded_buffer_attrs(layer, config):
                reasons.append(f"{layer_name}: engine-loaded buffers")
    except Exception as e:  # noqa: BLE001 - reported on every rank below; the collective must still run
        reasons.append(f"planning failed: {type(e).__name__}: {e}")
        namer = None
    skip = _unchanged_media_prefixes(model, {})
    if namer is not None:
        for name, param in _dense_params(model, ep_layers, skip_prefixes=skip):
            try:
                groups.append(_dense_group(name, param, namer, rank, world, replicated))
            except _Refused as refusal:
                reasons.append(f"{name}: {refusal}")
            except Exception as e:  # noqa: BLE001 - joined on every rank, as a refusal is
                reasons.append(f"{name}: {type(e).__name__}: {e}")
    names = [item.name for group in groups for item in group.items]
    if len(names) != len(set(names)):
        reasons.append("two tensors map to one hub name")
    # COLLECTIVE when any rank holds plain tensors not acknowledged yet (frozen, so once is enough). Their names and
    # shapes are structural; a rank whose list differs fails the count check before any broadcast pairs up wrong.
    fresh = [(name, tensor) for name, tensor in replicated if name not in compared]
    shapes = [(name, tuple(tensor.shape), str(tensor.dtype)) for name, tensor in fresh]
    if rank_max([len(fresh)])[0]:
        if not agree_across_ranks(shapes):
            reasons.append("the ranks hold different plain (FSDP-ignored) tensors")
        elif _replicas_differ(fresh):
            reasons.append("plain (FSDP-ignored) tensors that are not identical on every rank")
        else:
            compared.update(name for name, _ in fresh)
    return groups, reasons


# ---- staging --------------------------------------------------------------------------------------------------------


@dataclass
class _Staged:
    """This rank's part of one push: per item index, its changes' global hub indices (int32) and values, and its flat
    block copy where the item is rebased."""

    items: list[_Item]
    fresh: list[bool]
    counts: list[int]
    idx: dict[int, torch.Tensor]
    val: dict[int, torch.Tensor]
    copies: dict[int, torch.Tensor]


def _stage(groups: list[_Group], fresh: list[bool], state: SparsePushState) -> _Staged:
    items = [item for group in groups for item in group.items]
    counts = [0] * len(items)
    idx: dict[int, torch.Tensor] = {}
    val: dict[int, torch.Tensor] = {}
    copies: dict[int, torch.Tensor] = {}
    index = 0
    for group in groups:
        blocks = group.produce()
        for item in group.items:
            block = blocks.pop(item.name, None)
            if (block is None) != (item.numel == 0) or (block is not None and block.numel() != item.numel):
                raise RuntimeError(f"{item.name}: this rank's block does not match its plan")
            if block is not None and fresh[index]:
                # Its own copy: a block can alias the live weights, which the next step changes in place.
                copies[index] = block.clone()
            elif block is not None:
                acknowledged = state.blocks.get(item.name)
                if acknowledged is None or acknowledged.numel() != block.numel():
                    raise RuntimeError(f"{item.name}: no acknowledged block on this rank to diff against")
                changed = changed_elements(block, acknowledged)
                if changed.numel():
                    counts[index] = changed.numel()
                    idx[index] = (changed + item.offset).to(torch.int32)
                    val[index] = block.index_select(0, changed)
                del changed
            index += 1
        del blocks
    return _Staged(items, fresh, counts, idx, val, copies)


def _exchange_table(staged: _Staged, world: int) -> list[list[tuple[int, int, int]]]:
    """COLLECTIVE: every rank's (offset, numel, changed count) per item, indexed [rank][item]."""
    local = torch.tensor(
        [[item.offset, item.numel, count] for item, count in zip(staged.items, staged.counts, strict=True)],
        dtype=torch.int64,
    ).reshape(-1, 3)
    if world == 1:
        return [[tuple(row) for row in local.tolist()]]
    device = collective_device()
    gathered = torch.empty((world * local.shape[0], 3), dtype=torch.int64, device=device)
    dist.all_gather_into_tensor(gathered, local.to(device))
    return [[tuple(row) for row in rank_rows] for rank_rows in gathered.view(world, -1, 3).cpu().tolist()]


def _check_tiling(items: list[_Item], table: list[list[tuple[int, int, int]]]) -> None:
    """Every item's blocks across ranks cover its hub tensor exactly once. Rank-uniform: every rank holds the table."""
    for i, item in enumerate(items):
        blocks = sorted((rows[i][0], rows[i][1]) for rows in table if rows[i][1])
        end = 0
        for offset, numel in blocks:
            if offset != end:
                raise RuntimeError(f"{item.name}: the ranks' blocks {blocks} do not tile its {item.total} elements")
            end += numel
        if end != item.total:
            raise RuntimeError(f"{item.name}: the ranks' blocks {blocks} do not tile its {item.total} elements")


# ---- packing and exchange -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Piece:
    """One patch of an update: item ``index``'s changes (``rebase`` False), or its hub range [lo, hi) whole."""

    index: int
    rebase: bool = False
    lo: int = 0
    hi: int = 0


def _pack(staged: _Staged, table, update_bytes: int, rebase_bytes: int) -> list[list[_Piece]]:
    """The push as declared updates, the same on every rank: the changes in one update of ``update_bytes`` when they fit
    it, else in updates of ``rebase_bytes``; then every rebased item in hub ranges under ``rebase_bytes``. One patch
    of a tensor per update; a patch past the budget is an update of its own."""

    def wire(item: _Item, elements: int) -> int:
        return elements * (4 + item.dtype.itemsize)

    totals = [sum(rows[i][2] for rows in table) for i in range(len(staged.items))]
    diffs = [
        (_Piece(i), wire(item, totals[i])) for i, item in enumerate(staged.items) if not staged.fresh[i] and totals[i]
    ]
    diff_bytes = sum(size for _, size in diffs)
    rebases = []
    for i, item in enumerate(staged.items):
        if staged.fresh[i]:
            step = max(1, rebase_bytes // (4 + item.dtype.itemsize))
            for lo in range(0, item.total, step):
                hi = min(item.total, lo + step)
                rebases.append((_Piece(i, True, lo, hi), wire(item, hi - lo)))

    def group(pieces, budget: int) -> list[list[_Piece]]:
        updates, batch, size, seen = [], [], 0, set()
        for piece, nbytes in pieces:
            if batch and (size + nbytes > budget or piece.index in seen):
                updates.append(batch)
                batch, size, seen = [], 0, set()
            batch.append(piece)
            size += nbytes
            seen.add(piece.index)
        if batch:
            updates.append(batch)
        return updates

    return group(diffs, update_bytes if diff_bytes <= update_bytes else rebase_bytes) + group(rebases, rebase_bytes)


def _padded(nbytes: int) -> int:
    """Each item's value bytes start 8-byte aligned in a run of them, so a slice views back as any dtype."""
    return -(-nbytes // 8) * 8


@dataclass
class _Transfer:
    """One update's messages on this rank, in the order every rank walks them: (peer, tensor) sends to the forwarding
    rank, or receives on it; ``chunks[k]`` lists piece k's (offset, indices or None, values) in hub order."""

    sends: list[tuple[int, torch.Tensor]] = field(default_factory=list)
    receives: list[tuple[int, torch.Tensor]] = field(default_factory=list)
    chunks: list[list[tuple[int, torch.Tensor | None, torch.Tensor]]] = field(default_factory=list)


def _prepare(update: list[_Piece], staged: _Staged, table, rank: int, device) -> _Transfer:
    """Every buffer this rank's part of ``update`` needs, allocated before any message of it is posted: the receives on
    the forwarding rank, a peer's packed run of changes. Rank-local, so it runs under the push's guard."""
    forwarding = rank == FORWARDING_RANK
    transfer = _Transfer()
    if update[0].rebase:
        for piece in update:
            i, item = piece.index, staged.items[piece.index]
            chunks = []
            for offset, r in sorted((rows[i][0], r) for r, rows in enumerate(table) if rows[i][1]):
                a, b = max(piece.lo, offset) - offset, min(piece.hi, offset + table[r][i][1]) - offset
                if a >= b:
                    continue
                if r == rank:
                    if not forwarding:
                        transfer.sends.append((r, staged.copies[i][a:b]))
                    else:
                        chunks.append((offset + a, None, staged.copies[i][a:b]))
                elif forwarding:
                    buffer = torch.empty(b - a, dtype=item.dtype, device=device)
                    transfer.receives.append((r, buffer))
                    chunks.append((offset + a, None, buffer))
            transfer.chunks.append(chunks)
        return transfer
    # Changes: a peer sends its items' indices as one int32 run and their value bytes as one 8-byte-aligned run.
    runs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for r, rows in enumerate(table) if forwarding else ():
        counts = [rows[piece.index][2] for piece in update]
        if r == rank or not any(counts):
            continue
        n_idx = sum(counts)
        n_val = sum(_padded(c * staged.items[p.index].dtype.itemsize) for c, p in zip(counts, update, strict=True))
        runs[r] = (
            torch.empty(n_idx, dtype=torch.int32, device=device),
            torch.empty(n_val, dtype=torch.uint8, device=device),
        )
        transfer.receives += [(r, runs[r][0]), (r, runs[r][1])]
    if not forwarding and any(staged.counts[piece.index] for piece in update):
        idx_parts, val_parts = [], []
        for piece in update:
            i = piece.index
            if not staged.counts[i]:
                continue
            idx_parts.append(staged.idx[i])
            raw = staged.val[i].view(torch.uint8)
            val_parts.append(raw)
            if _padded(raw.numel()) != raw.numel():
                val_parts.append(torch.zeros(_padded(raw.numel()) - raw.numel(), dtype=torch.uint8, device=raw.device))
        transfer.sends += [(rank, torch.cat(idx_parts)), (rank, torch.cat(val_parts))]
    if forwarding:
        positions = {r: [0, 0] for r in runs}
        for piece in update:
            i, item = piece.index, staged.items[piece.index]
            chunks = []
            for offset, r in sorted((rows[i][0], r) for r, rows in enumerate(table) if rows[i][2]):
                count = table[r][i][2]
                if r == rank:
                    chunks.append((offset, staged.idx[i], staged.val[i]))
                    continue
                s, v = positions[r]
                idx_run, val_run = runs[r]
                chunks.append(
                    (offset, idx_run[s : s + count], val_run[v : v + count * item.dtype.itemsize].view(item.dtype))
                )
                positions[r] = [s + count, v + _padded(count * item.dtype.itemsize)]
            transfer.chunks.append(chunks)
    return transfer


def _post(transfer: _Transfer) -> None:
    """COLLECTIVE (point to point): every message of one update, posted together and waited for. A failure here is the
    communicator's, which no rank can recover from: it raises, and the job ends at the NCCL timeout at worst."""
    ops = [dist.P2POp(dist.isend, tensor, FORWARDING_RANK) for _, tensor in transfer.sends]
    ops += [dist.P2POp(dist.irecv, tensor, peer) for peer, tensor in transfer.receives]
    if ops:
        for work in dist.batch_isend_irecv(ops):
            work.wait()


def _assemble(update: list[_Piece], staged: _Staged, transfer: _Transfer, device) -> list[SparsePatch]:
    """The forwarding rank's patches of one update, indices increasing (the ranks' blocks are disjoint and in offset
    order)."""
    patches = []
    for piece, chunks in zip(update, transfer.chunks, strict=True):
        item = staged.items[piece.index]
        values = chunks[0][2] if len(chunks) == 1 else torch.cat([chunk[2] for chunk in chunks])
        if piece.rebase:
            indices = torch.arange(piece.lo, piece.hi, dtype=torch.int32, device=device)
        else:
            indices = chunks[0][1] if len(chunks) == 1 else torch.cat([chunk[1] for chunk in chunks])
        patches.append(SparsePatch(item.name, indices, values, item.shape))
    return patches


def _commit(staged: _Staged, state: SparsePushState, device: torch.device) -> None:
    """Fold the push into this rank's acknowledged copy, completed on the device before the verdict counts it."""
    for i, item in enumerate(staged.items):
        if staged.fresh[i]:
            state.acked[item.name] = (item.shape, item.dtype)
            if i in staged.copies:
                state.blocks[item.name] = staged.copies[i]
            else:
                state.blocks.pop(item.name, None)
        elif staged.counts[i]:
            state.blocks[item.name].index_copy_(0, staged.idx[i].long() - item.offset, staged.val[i])
    _sync(device)


# ---- the push -------------------------------------------------------------------------------------------------------


def _budgets() -> tuple[int, int]:
    """Bytes of one update of changes and of one rebase update, the same on every rank."""
    return weight_sync_sparse_update_mb() << 20, weight_sync_sparse_rebase_mb() << 20


def _device(model: torch.nn.Module) -> torch.device:
    data = next(model.parameters()).data
    return (data._local_tensor if isinstance(data, DTensor) else data).device


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _memory(device: torch.device, when: str) -> dict[str, float]:
    if device.type != "cuda":
        return {}
    free, _ = torch.cuda.mem_get_info(device)
    gib = 2**30
    return {
        f"{when}_free_gib": round(free / gib, 2),
        f"{when}_reserved_gib": round(torch.cuda.memory_reserved(device) / gib, 2),
        f"{when}_peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / gib, 2),
    }


def _pool_key(pool, forwarding: bool, precision: str) -> tuple[str, int]:
    if not forwarding:
        raise RuntimeError("the sparse push forwards from global rank 0, which is not this run's forwarding rank")
    if precision != "bf16":
        raise RuntimeError(f"precision {precision!r}: the sparse push sends the trained weights as they are")
    if pool is None or not hasattr(pool, "sparse_session") or not hasattr(pool, "sparse_token"):
        raise RuntimeError(
            f"the forwarding rank holds {type(pool).__name__}, not a WeightSyncPool built with HALO_WEIGHT_SYNC_SPARSE=1"
        )
    return str(pool.sparse_token), int(pool.sparse_generation)


def forget_sparse_state(model: torch.nn.Module) -> None:
    """Drop what the servers acknowledged, as after a dense push, which changes them outside this bookkeeping."""
    state = getattr(model, _STATE_ATTR, None)
    if state is not None:
        state.forget()


def sparse_push(model: torch.nn.Module, pool, *, forwarding: bool, precision: str = "bf16") -> None:
    """COLLECTIVE. One sparse push of ``model``; ``pool`` is the forwarding rank's ``WeightSyncPool`` (None elsewhere)."""
    rank, world = _world()
    state = push_state(model)
    device = _device(model)
    forwarding_rank = rank == FORWARDING_RANK
    started = time.monotonic()
    reshard_fsdp2_modules(model)
    guard = DeferredRankFailure("sparse weight push")
    key = guard.run(partial(_pool_key, pool, forwarding, precision)) if forwarding_rank else None
    if not forwarding_rank and forwarding:
        guard.run(partial(_pool_key, pool, False, precision))
    guard.reject()
    key = broadcast_from_rank0(key)
    # The acknowledged copies are bound to one pool's lifetime and generation; any rank that differs makes all forget.
    same = agree_across_ranks((state.key, sorted((name, str(sig)) for name, sig in state.acked.items())))
    if not same or state.key != key:
        state.forget()

    groups, reasons = _plan(model, rank, world, state.compared)
    reject_across_ranks("; ".join(reasons) or None, "sparse weight push (out of its verified scope)")
    items = [item for group in groups for item in group.items]
    fresh = [state.acked.get(item.name) != (item.shape, item.dtype) for item in items]
    budgets = _budgets()
    signature = ([(item.name, item.shape, str(item.dtype)) for item in items], fresh, budgets)
    if not agree_across_ranks(signature):
        raise RuntimeError("sparse weight push: the ranks planned different tensors, rebases or budgets")
    staged = guard.run(partial(_stage, groups, fresh, state))
    groups.clear()
    guard.reject()
    assert staged is not None
    table = _exchange_table(staged, world)
    _check_tiling(staged.items, table)
    updates = _pack(staged, table, *budgets)
    staged_at = time.monotonic()

    session = guard.run(pool.sparse_session) if forwarding_rank else None
    exchange_s, stopped = 0.0, False
    for update in updates:
        transfer = guard.run(partial(_prepare, update, staged, table, rank, device))
        # Every rank's buffers exist, and the forwarding rank has sent every earlier update, before any message posts.
        if rank_max([int(guard.reason is not None)])[0]:
            stopped = True
            break
        mark = time.monotonic()
        _post(transfer)
        if forwarding_rank:
            patches = guard.run(partial(_assemble, update, staged, transfer, device))
            guard.run(partial(_sync, device))
            exchange_s += time.monotonic() - mark
            if patches is not None and session is not None:
                guard.run(partial(session.send, patches))
            del patches
        del transfer
    if forwarding_rank and session is not None:
        if guard.reason is None and not stopped:
            guard.run(session.finish)
        if guard.reason is not None or stopped:
            # A push stopped part way leaves a server holding part of it: paused and unusable, never resumed.
            session.abort()
    sent_at = time.monotonic()

    failed = stopped or rank_max([int(guard.reason is not None)])[0]
    if failed:
        state.forget()
    else:
        guard.run(partial(_commit, staged, state, device))
        state.key = key
        # A failed commit leaves that rank's copies half updated while the servers hold the push: forget everywhere.
        if rank_max([int(guard.reason is not None)])[0]:
            state.forget()
    if forwarding_rank:
        guard.run(
            partial(_report, pool, staged, table, session, started, staged_at, sent_at, exchange_s, world, device)
        )
    guard.reject()


def _report(pool, staged: _Staged, table, session, started, staged_at, sent_at, exchange_s, world, device) -> None:
    totals = [sum(rows[i][2] for rows in table) for i in range(len(staged.items))]
    rebased = [i for i, fresh in enumerate(staged.fresh) if fresh]
    elements = sum(totals) + sum(staged.items[i].total for i in rebased)
    wire = sum(t * (4 + item.dtype.itemsize) for t, item in zip(totals, staged.items, strict=True))
    wire += sum(staged.items[i].total * (4 + staged.items[i].dtype.itemsize) for i in rebased)
    stats = {"elements": elements, "bytes": wire, "rebased": len(rebased), "tensors": len(staged.items), "ranks": world,
             "stage_s": round(staged_at - started, 4), "exchange_s": round(exchange_s, 4),
             **(session.stats if session is not None else {}), "commit_s": round(time.monotonic() - sent_at, 4),
             "total_s": round(time.monotonic() - started, 4), **_memory(device, "after")}  # fmt: skip
    if hasattr(pool, "last_sparse_stats"):
        pool.last_sparse_stats = stats
    logger.info(f"Sparse weight push: {stats}")
