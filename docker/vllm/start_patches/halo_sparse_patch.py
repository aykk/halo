"""Faster sparse weight updates for Gemma 4 on vLLM 0.32's sparse_nccl backend (opt-in: HALO_START_PATCHES=...,sparse).

vLLM's SparseNCCLWeightTransferEngine.receive_weights receives each tensor's (indices, values) and hands them to
load_checkpoint_weight_patches, which sorts every index array to reject duplicates, fills a NaN tensor the full size of
every checkpoint tensor and runs model.load_weights per 512 MiB chunk with Tensor.copy_ swapped for a NaN-masked
torch.where. For Gemma 4 26B-A4B that is ~0.55 s a push however few elements changed (wave16/README.md).

This keeps the wire and replaces the apply:
- validation is linear and synchronizes once: each tensor's indices strictly increasing (the sender sends them sorted
  and distinct) and in range, its values finite;
- the fused expert banks (90.5% of the trained elements) scatter straight into the TP-local w13/w2 parameters by index
  arithmetic mirroring the layer patch's vectorized loader, behind the same guard (unquantized, no EP, no shared or
  padded experts) plus shape checks; any tensor outside it falls back;
- every other tensor goes through vLLM's own sparse loader, whose duplicate sort the linear check makes redundant.

HALO_SPARSE_TIMING=1 logs receive / validate / expert / rest seconds per update. HALO_SPARSE_FAST=0 sends every tensor
through vLLM's loader; HALO_SPARSE_NATIVE_VALIDATE=1 keeps its sort. HALO_SPARSE_VERIFY=1 also applies every fast-path
tensor through vLLM's loader and requires identical bytes (HALO_SPARSE_VERIFY_NEGATIVE=1 drops the up half of the first
gate_up tensor, which the check must then catch). HALO_SPARSE_MODE_FILE names a file of `key=0/1` words (fast,
native_validate, verify, negative, timing) read at every update, so one running server can be measured in each mode.
"""

import math
import os
import re
import time

import halo_start_patches
import torch

_EXPERT = re.compile(r"layers\.(\d+)\.experts\.(gate_up_proj|down_proj)$")
STATE = {"updates": 0, "verified": 0, "mismatched": 0}


def _flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    return default if raw is None else raw.strip().lower() in ("1", "true", "yes", "on")


def _routed_by_layer(model) -> dict:
    out = {}
    for module in model.modules():
        routed = getattr(getattr(module, "experts", None), "routed_experts", None)
        if routed is not None and getattr(module, "layer_idx", None) is not None:
            out[int(module.layer_idx)] = routed
    return out


def _eligible(routed) -> bool:
    """The layer patch's vectorized-loader guard (halo_gemma4_layer_patch.py:211-221)."""
    cfg = getattr(routed, "moe_config", None)
    return (
        cfg is not None
        and getattr(routed, "quant_config", None) is None
        and type(getattr(routed, "quant_method", None)).__name__ == "UnquantizedFusedMoEMethod"
        and not cfg.use_ep
        and cfg.num_experts == cfg.num_logical_experts
        and routed.expert_map_manager.num_fused_shared_experts == 0
        and cfg.is_act_and_mul
    )


def _split(idx: torch.Tensor, shape: tuple[int, ...], transposed: bool) -> tuple[torch.Tensor, ...]:
    """(expert, row, col) in vLLM's oriented [E, rows, cols] layout from flat checkpoint indices."""
    e_dim, a_dim, b_dim = shape
    flat = idx.long()
    e, rem = flat // (a_dim * b_dim), flat % (a_dim * b_dim)
    a, b = rem // b_dim, rem % b_dim
    return (e, b, a) if transposed else (e, a, b)


def _scatter(param: torch.Tensor, local: torch.Tensor, values: torch.Tensor, keep: torch.Tensor) -> None:
    param.data.view(-1).index_put_((local[keep],), values[keep])


def _apply_gate_up(routed, shape, idx, values, negative: bool) -> bool:
    p = routed.w13_weight
    tp, rank = routed.moe_config.tp_size, routed.moe_config.tp_rank
    transposed = bool(routed.is_fused_checkpoint_transposed)
    e_dim, rows, cols = (shape[0], shape[2], shape[1]) if transposed else shape
    if getattr(p, "is_transposed", False) or not p.is_contiguous() or p.dim() != 3:
        return False
    if e_dim != p.shape[0] or cols != p.shape[2] or rows != p.shape[1] * tp or rows % 2:
        return False
    e, r, c = _split(idx, shape, transposed)
    full, n_tp = rows // 2, p.shape[1] // 2
    off = rank * n_tp
    gate = r < full
    shifted = torch.where(gate, r, r - full) - off
    keep = (shifted >= 0) & (shifted < n_tp)
    if negative:
        keep &= gate
    local_row = torch.where(gate, shifted, shifted + n_tp)
    _scatter(p, (e * p.shape[1] + local_row) * p.shape[2] + c, values, keep)
    return True


def _apply_down(routed, shape, idx, values) -> bool:
    p = routed.w2_weight
    tp, rank = routed.moe_config.tp_size, routed.moe_config.tp_rank
    transposed = bool(routed.is_fused_checkpoint_transposed)
    e_dim, rows, cols = (shape[0], shape[2], shape[1]) if transposed else shape
    if getattr(p, "is_transposed", False) or not p.is_contiguous() or p.dim() != 3:
        return False
    if e_dim != p.shape[0] or rows != p.shape[1] or cols != p.shape[2] * tp:
        return False
    e, h, c = _split(idx, shape, transposed)
    local_col = c - rank * p.shape[2]
    keep = (local_col >= 0) & (local_col < p.shape[2])
    _scatter(p, (e * p.shape[1] + h) * p.shape[2] + local_col, values, keep)
    return True


def _valid(received: list, device: torch.device, group: int = 128) -> bool:
    """Every tensor's indices strictly increasing inside [0, numel) and its values finite, in a few launches per group of
    tensors: offset each tensor's indices into one global range and check the concatenation once."""
    for start in range(0, len(received), group):
        part = [r for r in received[start : start + group] if r[3].numel()]
        if not part:
            continue
        numels = torch.tensor([math.prod(r[1]) for r in part], dtype=torch.int64, device=device)
        counts = torch.tensor([r[3].numel() for r in part], dtype=torch.int64, device=device)
        bases = torch.cumsum(numels, 0) - numels
        base = torch.repeat_interleave(bases, counts)
        local = torch.cat([r[3] for r in part]).long()
        index = local + base
        bad = (local < 0).any() | (index >= base + torch.repeat_interleave(numels, counts)).any()
        if index.numel() > 1:
            bad |= (index[1:] <= index[:-1]).any()
        bad |= ~torch.isfinite(torch.cat([r[4].float() if r[4].dtype != torch.float32 else r[4] for r in part])).all()
        if bad.item():
            return False
    return True


def _contiguous_strides(shape: tuple[int, ...]) -> list[int]:
    strides, step = [], 1
    for size in reversed(shape):
        strides.append(step)
        step *= size
    return strides[::-1]


def _src_geometry(src: torch.Tensor, probe: torch.Tensor):
    """(start coordinate per checkpoint dim, checkpoint dim per source dim) when the loader's source is a strided
    sub-block of the checkpoint tensor (a chain of views of the probe); None for anything else."""
    base = src
    while base._base is not None:
        base = base._base
    if base is not probe:
        return None
    shape, strides = tuple(probe.shape), _contiguous_strides(tuple(probe.shape))
    offset = src.storage_offset() - probe.storage_offset()
    start = [(offset // stride) % size for size, stride in zip(shape, strides, strict=True)]
    if sum(s * stride for s, stride in zip(start, strides, strict=True)) != offset:
        return None
    dims = []
    for size, stride in zip(src.shape, src.stride(), strict=True):
        if size == 1:
            dims.append(None)
            continue
        match = [k for k, (n, s) in enumerate(zip(shape, strides, strict=True)) if s == stride and n > 1]
        if len(match) != 1:
            return None
        dims.append(match[0])
    covered = [k for k in dims if k is not None]
    if len(set(covered)) != len(covered):
        return None
    if any(k is not None and start[k] + n > shape[k] for n, k in zip(src.shape, dims, strict=True)):
        return None
    return tuple(start), tuple(dims)


def _owner(candidates, destination: torch.Tensor):
    """The contiguous parameter or buffer whose elements contain every element `destination` views."""
    if destination.numel() == 0:
        return None
    first = destination.storage_offset()
    last = first + sum((n - 1) * s for n, s in zip(destination.shape, destination.stride(), strict=True))
    for tensor in candidates:
        start = tensor.storage_offset()
        if (
            tensor.is_contiguous()
            and tensor.dtype == destination.dtype
            and start <= first
            and last < start + tensor.numel()
        ):
            return tensor
    return None


def _record(model, name: str, shape: tuple[int, ...], dtype: torch.dtype, owners: dict):
    """Where the model's own loader writes each element of checkpoint tensor `name`, as copy events between a strided
    block of the checkpoint and a strided view of a parameter, recorded from a meta-device probe: nothing is written,
    and any write path other than a plain view-to-view copy_ falls back to vLLM's sparse loader."""
    probe = torch.empty(shape, dtype=dtype, device="meta")
    events, failed = [], []
    original = torch.Tensor.copy_

    def recording_copy_(destination, source, non_blocking=False):
        if source.device.type != "meta":
            return original(destination, source, non_blocking)
        owner = _owner(owners.get(destination.untyped_storage().data_ptr(), ()), destination)
        geometry = _src_geometry(source, probe)
        if (
            owner is None
            or geometry is None
            or not owner.is_contiguous()
            or destination.shape != source.shape
            or destination.dtype != source.dtype
        ):
            failed.append(name)
            return destination
        offset = destination.storage_offset() - owner.storage_offset()
        events.append((owner, offset, tuple(destination.stride()), tuple(source.shape), geometry))
        return destination

    torch.Tensor.copy_ = recording_copy_
    try:
        model.load_weights([(name, probe)])
    except Exception:  # noqa: BLE001 - any loader that cannot take a probe stays on vLLM's path
        failed.append(name)
    finally:
        torch.Tensor.copy_ = original
    return None if failed or not events else events


def _apply_events(events, shape: tuple[int, ...], idx: torch.Tensor, values: torch.Tensor, drop_last: bool) -> None:
    flat = idx.long()
    coords = [(flat // stride) % size for size, stride in zip(shape, _contiguous_strides(shape), strict=True)]
    for n, (owner, offset, dst_strides, src_shape, (start, dims)) in enumerate(events):
        if drop_last and n == len(events) - 1 and len(events) > 1:
            continue
        keep = torch.ones_like(flat, dtype=torch.bool)
        local = torch.full_like(flat, offset)
        covered = set()
        for d, k in enumerate(dims):
            if k is None:
                continue
            covered.add(k)
            shift = coords[k] - start[k]
            keep &= (shift >= 0) & (shift < src_shape[d])
            local += shift * dst_strides[d]
        for k in range(len(shape)):
            if k not in covered:
                keep &= coords[k] == start[k]
        owner.view(-1).index_put_((local[keep],), values[keep])


_KERNEL: dict = {}


def _descriptor(event, shape: tuple[int, ...]) -> list[int]:
    """One event as 19 int64 words for the batched scatter: owner pointer, destination offset, two slots filled per
    update (data offset, count), then per checkpoint dim (left-padded to 3) size, stride, start, extent and the
    destination stride its source dim maps to (0 for a dim no source dim covers)."""
    owner, offset, dst_strides, src_shape, (start, dims) = event
    pad = 3 - len(shape)
    sizes, strides = [1] * pad + list(shape), [0] * pad + _contiguous_strides(shape)
    strides = [s if s else 1 for s in strides]
    starts, extents, dsts = [0] * pad + list(start), [1] * 3, [0] * 3
    for d, k in enumerate(dims):
        if k is not None:
            extents[k + pad], dsts[k + pad] = src_shape[d], dst_strides[d]
    return [owner.data_ptr(), offset, 0, 0, *sizes, *strides, *starts, *extents, *dsts]


def _scatter_kernel():
    if "fn" not in _KERNEL:
        import triton
        import triton.language as tl

        @triton.jit
        def scatter(desc, idx, val, block_event, block_start, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            e = tl.load(block_event + pid)
            first = tl.load(block_start + pid)
            d = desc + e * 19
            owner, dst_off, data_off, count = tl.load(d), tl.load(d + 1), tl.load(d + 2), tl.load(d + 3)
            offs = first + tl.arange(0, BLOCK)
            m = offs < count
            h = tl.load(idx + data_off + offs, mask=m, other=0).to(tl.int64)
            v = tl.load(val + data_off + offs, mask=m)
            keep = m
            local = dst_off + tl.zeros([BLOCK], dtype=tl.int64)
            for k in tl.static_range(3):
                size, stride = tl.load(d + 4 + k), tl.load(d + 7 + k)
                start, extent, dst = tl.load(d + 10 + k), tl.load(d + 13 + k), tl.load(d + 16 + k)
                c = (h // stride) % size - start
                keep = keep & (c >= 0) & (c < extent)
                local += c * dst
            ptr = owner.to(tl.pointer_type(val.dtype.element_ty))
            tl.store(ptr + local, v, mask=keep)

        _KERNEL["fn"] = scatter
    return _KERNEL["fn"]


def _apply_batch(items: list, device: torch.device, block: int = 1024) -> None:
    """Every event of every item (descriptors, indices, values) in one launch per value dtype."""
    by_dtype: dict = {}
    for descs, indices, values in items:
        if indices.numel():
            by_dtype.setdefault(values.dtype, []).append((descs, indices, values))
    for group in by_dtype.values():
        rows, offset = [], 0
        for descs, indices, _ in group:
            for desc in descs:
                rows.append([*desc[:2], offset, indices.numel(), *desc[4:]])
            offset += indices.numel()
        if not rows:
            continue
        table = torch.tensor(rows, dtype=torch.int64, device=device)
        idx = torch.cat([g[1] for g in group])
        val = torch.cat([g[2] for g in group])
        counts = table[:, 3]
        blocks = (counts + block - 1) // block
        block_event = torch.repeat_interleave(torch.arange(len(rows), device=device), blocks)
        block_start = (
            torch.arange(block_event.numel(), device=device)
            - torch.repeat_interleave(torch.cumsum(blocks, 0) - blocks, blocks)
        ) * block
        _scatter_kernel()[(block_event.numel(),)](
            table, idx, val, block_event.to(torch.int32), block_start, BLOCK=block
        )


def apply(module) -> None:
    engine_cls = module.SparseNCCLWeightTransferEngine
    if getattr(engine_cls, "_halo_sparse", False):
        return
    from vllm.model_executor.model_loader.checkpoint_weight_patch import (
        CheckpointWeightPatch,
        load_checkpoint_weight_patches,
    )

    defaults = {
        "timing": _flag("HALO_SPARSE_TIMING"), "fast": _flag("HALO_SPARSE_FAST", True),
        "native_validate": _flag("HALO_SPARSE_NATIVE_VALIDATE"), "verify": _flag("HALO_SPARSE_VERIFY"),
        "negative": _flag("HALO_SPARSE_VERIFY_NEGATIVE"), "mapped": _flag("HALO_SPARSE_MAPPED", True),
    }  # fmt: skip
    mode_file = os.environ.get("HALO_SPARSE_MODE_FILE", "")

    def modes() -> dict:
        out = dict(defaults)
        if mode_file and os.path.isfile(mode_file):
            with open(mode_file, encoding="utf-8") as handle:
                for word in handle.read().split():
                    key, _, value = word.partition("=")
                    if key in out:
                        out[key] = value.strip().lower() in ("1", "true", "yes", "on")
        return out

    def receive_weights(self, update_info) -> None:
        mode = modes()
        timing, fast, native_validate = mode["timing"], mode["fast"], mode["native_validate"]
        verify, negative, mapped = mode["verify"], mode["negative"], mode["mapped"]
        if self.model_update_group is None:
            raise RuntimeError("NCCL weight transfer not initialized. Call init_transfer_engine() first.")
        device = self.model_update_group.device
        with torch.accelerator.device_index(device.index):
            stream = torch.cuda.current_stream(device=device)
            marks = [time.perf_counter()]
            received = []
            for name, dtype_name, shape, count in zip(
                update_info.names,
                update_info.dtype_names,
                update_info.shapes,
                update_info.num_updates_list,
                strict=True,
            ):
                indices = torch.empty(count, dtype=torch.int32, device=device)
                values = torch.empty(count, dtype=getattr(torch, dtype_name), device=device)
                self.model_update_group.broadcast(indices, src=0, stream=stream)
                self.model_update_group.broadcast(values, src=0, stream=stream)
                received.append((name, tuple(shape), values.dtype, indices, values))

            def mark() -> None:
                if timing:
                    torch.cuda.synchronize(device)
                    marks.append(time.perf_counter())

            mark()
            if not native_validate and not _valid(received, device):
                raise ValueError(
                    "sparse update refused: indices not strictly increasing or out of range, or values not finite"
                )
            mark()
            routed = getattr(self, "_halo_routed", None)
            if routed is None:
                routed = self._halo_routed = _routed_by_layer(self.model)
            rest, negated, negated_events, mapped_count, batch = [], negative, negative, 0, []
            if not hasattr(self, "_halo_maps"):
                self._halo_maps, self._halo_descs = {}, {}
            owner_cache: dict = {}

            def owners() -> dict:
                if not owner_cache:
                    for tensor in [*self.model.parameters(), *self.model.buffers()]:
                        owner_cache.setdefault(tensor.untyped_storage().data_ptr(), []).append(tensor.data)
                return owner_cache

            for name, shape, dtype, indices, values in received:
                patch = CheckpointWeightPatch(name=name, shape=shape, dtype=dtype, values=values, indices=indices)
                hit = _EXPERT.search(name) if fast and len(shape) == 3 else None
                target = routed.get(int(hit.group(1))) if hit else None
                if target is None or not _eligible(target):
                    events = self._halo_maps.get(name, False) if fast and mapped else None
                    if events is False:
                        events = self._halo_maps[name] = _record(self.model, name, shape, dtype, owners())
                    if not events:
                        rest.append(patch)
                        continue
                    params = list({id(e[0]): e[0] for e in events}.values())
                    references = None
                    if verify:
                        before = [p.clone() for p in params]
                        load_checkpoint_weight_patches(self.model, [patch], validate_unique_indices=False)
                        references = [p.clone() for p in params]
                        for p, b in zip(params, before, strict=True):
                            p.copy_(b)
                        del before
                    descs = self._halo_descs.get(name)
                    if descs is None:
                        descs = self._halo_descs[name] = [_descriptor(e, shape) for e in events]
                    if negated_events:
                        descs, negated_events = descs[:-1], False
                    mapped_count += 1
                    if references is None:
                        batch.append((descs, indices, values))
                        continue
                    _apply_batch([(descs, indices, values)], device)
                    if references is not None:
                        STATE["verified"] += 1
                        if not all(torch.equal(p, r) for p, r in zip(params, references, strict=True)):
                            STATE["mismatched"] += 1
                            halo_start_patches.say(f"sparse VERIFY MISMATCH {name} (mapped, {len(events)} events)")
                    continue
                param = target.w13_weight if hit.group(2) == "gate_up_proj" else target.w2_weight
                reference = None
                if verify:
                    before = param.detach().clone()
                    load_checkpoint_weight_patches(self.model, [patch], validate_unique_indices=False)
                    reference = param.detach().clone()
                    param.data.copy_(before)
                    del before
                if hit.group(2) == "gate_up_proj":
                    done = _apply_gate_up(target, shape, indices, values, negated)
                    negated = False
                else:
                    done = _apply_down(target, shape, indices, values)
                if not done:
                    if reference is not None:
                        param.data.copy_(reference)
                    else:
                        rest.append(patch)
                    continue
                if reference is not None:
                    STATE["verified"] += 1
                    if not torch.equal(param.data, reference):
                        STATE["mismatched"] += 1
                        halo_start_patches.say(
                            f"sparse VERIFY MISMATCH {name} rank {getattr(self.model_update_group, 'rank', '?')}"
                        )
            if batch:
                _apply_batch(batch, device)
            mark()
            if rest:
                load_checkpoint_weight_patches(self.model, rest, validate_unique_indices=native_validate)
            mark()
            STATE["updates"] += 1
            if timing:
                names = ("receive", "validate", "fast", "rest")
                spans = {k: round(b - a, 4) for k, a, b in zip(names, marks, marks[1:], strict=False)}
                halo_start_patches.say(
                    f"sparse timing rank {getattr(self.model_update_group, 'rank', '?')} update {STATE['updates']} tensors {len(received)} "
                    f"elements {sum(r[3].numel() for r in received)} mapped {mapped_count} rest {len(rest)} {spans} "
                    f"verified {STATE['verified']} mismatched {STATE['mismatched']}"
                )

    engine_cls.receive_weights = receive_weights
    engine_cls._halo_sparse = True
    halo_start_patches.say(f"sparse receive installed ({defaults}, mode file {mode_file or 'none'})")
