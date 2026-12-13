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
- every other tensor of at most 3 dims is mapped from a recorded meta-probe run of the model's own load_weights (copy
  events between a strided checkpoint block and a strided view of a contiguous parameter or buffer) and all of them are
  applied in one Triton scatter per dtype. A cached map is reused only while every parameter it writes is still live
  with the same data pointer, dtype and size and the incoming dtype matches; otherwise it is recorded again;
- if any two fast writes of an update could touch the same byte (bounding ranges, expert banks included), the update
  runs in received order with one launch per event instead, as vLLM's loader would;
- the tensors left (unmappable) go through vLLM's own sparse loader in received order. The probe also records every
  range their copy_ calls write (vLLM's loader masks only copy_, so that is all they can touch); when all are known and
  none crosses a fast write they go in one call at the end, else each run of them is a barrier (fast writes before it
  land first, fast writes after it wait).

HALO_SPARSE_TIMING=1 logs receive / validate / fast / rest seconds per update. HALO_SPARSE_FAST=0 sends every tensor
through vLLM's loader; HALO_SPARSE_NATIVE_VALIDATE=1 keeps its sort for those (the linear check still runs whenever a
fast path is on); HALO_SPARSE_MAPPED=0 keeps only the expert fast path. HALO_SPARSE_VERIFY=1 applies the fast tensors
through vLLM's loader and through the production path from the same baseline and compares the byte views of every
touched parameter: experts per tensor (as production applies them), the mapped tensors as one production batch, or the
whole update in the ordered case. HALO_SPARSE_VERIFY_NEGATIVE=1 (only with verify) drops the up half of the first
gate_up tensor and the last event of the first mapped tensor, which the check must catch. HALO_SPARSE_MODE_FILE names a
file of `key=0/1` words (fast, native_validate, mapped, verify, negative, timing) read at every update.
"""

import bisect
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


def _expert_fits(routed, shape: tuple[int, ...], gate_up: bool) -> bool:
    """The fused checkpoint bank `shape` scatters into this rank's w13 (gate_up) or w2 by the fast path's arithmetic."""
    p = routed.w13_weight if gate_up else routed.w2_weight
    tp = routed.moe_config.tp_size
    e_dim, rows, cols = (shape[0], shape[2], shape[1]) if routed.is_fused_checkpoint_transposed else shape
    if getattr(p, "is_transposed", False) or not p.is_contiguous() or p.dim() != 3 or e_dim != p.shape[0]:
        return False
    if gate_up:
        return cols == p.shape[2] and rows == p.shape[1] * tp and rows % 2 == 0
    return rows == p.shape[1] and cols == p.shape[2] * tp


def _apply_gate_up(routed, shape, idx, values, negative: bool) -> bool:
    if not _expert_fits(routed, shape, True):
        return False
    p = routed.w13_weight
    rank = routed.moe_config.tp_rank
    transposed = bool(routed.is_fused_checkpoint_transposed)
    rows = shape[2] if transposed else shape[1]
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
    if not _expert_fits(routed, shape, False):
        return False
    p = routed.w2_weight
    rank = routed.moe_config.tp_rank
    transposed = bool(routed.is_fused_checkpoint_transposed)
    e, h, c = _split(idx, shape, transposed)
    local_col = c - rank * p.shape[2]
    keep = (local_col >= 0) & (local_col < p.shape[2])
    _scatter(p, (e * p.shape[1] + h) * p.shape[2] + local_col, values, keep)
    return True


def _groups(received: list, group: int, entries: int):
    """Consecutive received tensors with entries, at most ``group`` tensors and (past the first) ``entries`` elements."""
    part, count = [], 0
    for item in received:
        n = item[3].numel()
        if not n:
            continue
        if part and (len(part) == group or count + n > entries):
            yield part
            part, count = [], 0
        part.append(item)
        count += n
    if part:
        yield part


def _valid(received: list, device: torch.device, group: int = 128, entries: int = 1 << 26) -> bool:
    """Every tensor's indices strictly increasing inside [0, numel) and its values finite, in a few launches per group of
    tensors: offset each tensor's indices into one global range and check the concatenation once. A group holds at most
    ``entries`` elements (past its first tensor), which bounds the int64 temporaries (~28 bytes an element)."""
    for part in _groups(received, group, entries):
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


def _view_span(view: torch.Tensor) -> tuple[int, int]:
    """Half-open byte range bounding every element a strided view covers."""
    first = view.data_ptr()
    return first, first + (
        1 + sum((n - 1) * s for n, s in zip(view.shape, view.stride(), strict=True))
    ) * view.element_size()


def _record(model, name: str, shape: tuple[int, ...], dtype: torch.dtype, owners: dict):
    """Where the model's own loader writes checkpoint tensor `name`, from a meta-device probe (nothing is written).

    Returns (events, destinations). events: copy events between a strided block of the checkpoint and a strided view of
    a contiguous parameter or buffer, or None when any write is not such a view-to-view copy_ (the tensor then stays on
    vLLM's loader). destinations: (owner, byte range) of every copy_ the loader made, or None when the probe raised, made
    no copy_, or a copy_ went to memory no parameter or buffer owns. vLLM's sparse loader masks only Tensor.copy_, so a loader that
    wrote any other way would already write its NaN fill through vLLM's own path: under that same assumption the
    destinations are all the memory the tensor can touch."""
    probe = torch.empty(shape, dtype=dtype, device="meta")
    events, dests, failed, unknown = [], [], [], []
    original = torch.Tensor.copy_

    def recording_copy_(destination, source, non_blocking=False):
        if source.device.type != "meta":
            return original(destination, source, non_blocking)
        owner = _owner(owners.get(destination.untyped_storage().data_ptr(), ()), destination)
        if owner is None:
            unknown.append(name)
            failed.append(name)
            return destination
        dests.append((owner, _view_span(destination)))
        geometry = _src_geometry(source, probe)
        if geometry is None or destination.shape != source.shape or destination.dtype != source.dtype:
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
        unknown.append(name)
    finally:
        torch.Tensor.copy_ = original
    # A loader that wrote nothing for the tensor alone (one waiting for a partner, say) has unknown destinations.
    return (None if failed or not events else events), (None if unknown or not dests else dests)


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


def _same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise equality: unlike torch.equal, -0.0 differs from 0.0."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return torch.equal(a.reshape(-1).view(torch.uint8), b.to(a.device).reshape(-1).view(torch.uint8))


def _event_span(event) -> tuple[int, int]:
    """Half-open byte range bounding every element an event writes."""
    owner, offset, dst_strides, src_shape, _ = event
    size = owner.element_size()
    first = owner.data_ptr() + offset * size
    return first, first + (1 + sum((n - 1) * s for n, s in zip(src_shape, dst_strides, strict=True))) * size


def _tensor_span(tensor: torch.Tensor) -> tuple[int, int]:
    return tensor.data_ptr(), tensor.data_ptr() + tensor.numel() * tensor.element_size()


def _overlapping(spans) -> bool:
    """Whether any two half-open ranges share a byte (conservative: bounding ranges of strided writes)."""
    end = None
    for lo, hi in sorted(spans):
        if end is not None and lo < end:
            return True
        end = hi if end is None else max(end, hi)
    return False


def _live(model) -> tuple[dict, set]:
    """(storage pointer -> contiguous-candidate tensors, the (data pointer, dtype, numel) of every parameter and buffer)."""
    owners, live = {}, set()
    for tensor in [*model.parameters(), *model.buffers()]:
        owners.setdefault(tensor.untyped_storage().data_ptr(), []).append(tensor.data)
        live.add((tensor.data_ptr(), tensor.dtype, tensor.numel()))
    return owners, live


def _entry(model, name: str, shape: tuple[int, ...], dtype: torch.dtype, owners: dict) -> dict:
    """A tensor's recorded map. Mapped (`events` set, at most 3 checkpoint dims for the descriptor): events, scatter
    descriptors and write ranges. Otherwise `events` is None and `spans` holds the ranges vLLM's loader can write for
    it, or None when unknown."""
    events, dests = _record(model, name, shape, dtype, owners)
    if events and len(shape) <= 3:
        return {
            "events": events,
            "descs": [_descriptor(e, shape) for e in events],
            "spans": [_event_span(e) for e in events],
            "owners": list({id(e[0]): e[0] for e in events}.values()),
            "dtype": dtype,
        }
    return {
        "events": None,
        "spans": None if dests is None else [span for _, span in dests],
        "owners": list({id(o): o for o, _ in dests or ()}.values()),
        "dtype": dtype,
    }


def _fresh(entry, live: set, dtype: torch.dtype) -> bool:
    """A cached entry still points at the model's current tensors: every owner it writes is a live parameter or buffer
    with the same data pointer, dtype and size (the entry holds its owners, so no other tensor can reuse their memory),
    and the incoming values have the dtype the map was recorded for (and the descriptors cast to)."""
    return (
        entry["dtype"] == dtype
        and all((o.data_ptr(), o.dtype, o.numel()) in live for o in entry["owners"])
        and (entry["events"] is None or all(o.dtype == dtype for o in entry["owners"]))
    )


def _crossing(spans, others) -> bool:
    """Whether any range of `others` shares a byte with any range of `spans` (half-open byte ranges)."""
    merged: list[list[int]] = []
    for lo, hi in sorted(spans):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    starts = [m[0] for m in merged]
    for lo, hi in others:
        i = bisect.bisect_right(starts, lo) - 1
        if (i >= 0 and merged[i][1] > lo) or (i + 1 < len(merged) and merged[i + 1][0] < hi):
            return True
    return False


def _run_steps(steps: list, ordered: bool, expert, fast, native) -> int:
    """Apply an update's steps (kind, patch, owners, payload, write ranges) with vLLM's received-order semantics.

    When every native step's write ranges are known and none crosses a fast write, the native steps keep their order
    among themselves and go in one call at the end. Otherwise each run of native steps is a barrier: pending fast writes
    go first and later fast writes wait for it. Mapped tensors between barriers go to `fast` as one batch, or one tensor
    per call when `ordered`. Expert banks are disjoint from every mapped write unless `ordered`, so they apply at once;
    a bank `expert` declines is applied natively in place after the fast writes before it. Returns the number of fast
    calls."""
    native_spans = [s[4] for s in steps if s[0] == "native"]
    defer = all(spans is not None for spans in native_spans) and not _crossing(
        [span for s in steps if s[0] != "native" for span in s[4]], [span for spans in native_spans for span in spans]
    )
    pending, natives, calls = [], [], 0

    def flush_fast() -> None:
        nonlocal calls
        if pending:
            fast(list(pending))
            pending.clear()
            calls += 1

    def flush_native() -> None:
        if natives:
            native(list(natives))
            natives.clear()

    for step in steps:
        if step[0] == "native":
            if not defer:
                flush_fast()
            natives.append(step[1])
            continue
        if not defer:
            flush_native()
        if step[0] == "expert":
            if not expert(step):
                flush_fast()
                natives.append(step[1])
                flush_native()
            continue
        pending.append(step)
        if ordered:
            flush_fast()
    flush_fast()
    flush_native()
    return calls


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

    def verify_group(model, owners: list, patches: list, produce, store) -> list | None:
        """Apply `patches` through vLLM's loader and through `produce` from the same baseline and return the indices of
        the owners whose bytes differ. If `produce` declines (returns False) the owners keep vLLM's result and None
        comes back."""
        before = [o.detach().to(store, copy=True) for o in owners]
        load_checkpoint_weight_patches(model, patches, validate_unique_indices=False)
        refs = [o.detach().to(store, copy=True) for o in owners]
        for o, b in zip(owners, before, strict=True):
            o.copy_(b)
        del before
        if produce() is False:
            for o, r in zip(owners, refs, strict=True):
                o.copy_(r)
            return None
        return [i for i, (o, r) in enumerate(zip(owners, refs, strict=True)) if not _same_bytes(o, r)]

    def receive_weights(self, update_info) -> None:
        mode = modes()
        timing, fast, native_validate = mode["timing"], mode["fast"], mode["native_validate"]
        verify, mapped = mode["verify"], mode["mapped"]
        negative = mode["negative"] and verify
        if mode["negative"] and not verify:
            halo_start_patches.say("sparse negative control ignored: it needs verify=1")
        if self.model_update_group is None:
            raise RuntimeError("NCCL weight transfer not initialized. Call init_transfer_engine() first.")
        device = self.model_update_group.device
        rank = getattr(self.model_update_group, "rank", "?")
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
            if (fast or not native_validate) and not _valid(received, device):
                raise ValueError(
                    "sparse update refused: indices not strictly increasing or out of range, or values not finite"
                )
            mark()
            if getattr(self, "_halo_model", None) is not self.model:
                self._halo_model, self._halo_routed, self._halo_maps = self.model, _routed_by_layer(self.model), {}
            routed, maps = self._halo_routed, self._halo_maps
            owner_map, live = _live(self.model) if fast and mapped else ({}, set())
            steps, recorded = [], 0
            for name, shape, dtype, indices, values in received:
                patch = CheckpointWeightPatch(name=name, shape=shape, dtype=dtype, values=values, indices=indices)
                hit = _EXPERT.search(name) if fast and len(shape) == 3 else None
                target = routed.get(int(hit.group(1))) if hit else None
                gate_up = bool(hit) and hit.group(2) == "gate_up_proj"
                if target is not None and _eligible(target) and _expert_fits(target, shape, gate_up):
                    param = target.w13_weight if gate_up else target.w2_weight
                    span = [_tensor_span(param.data)]
                    steps.append(("expert", patch, [param.data], (target, gate_up, shape, indices, values), span))
                    continue
                entry = None
                if fast and mapped:
                    key = (name, shape, dtype)
                    entry = maps.get(key, False)
                    if entry and not _fresh(entry, live, dtype):
                        entry = False
                    if entry is False:
                        entry = maps[key] = _entry(self.model, name, shape, dtype, owner_map)
                        recorded += 1
                if entry is None or entry["events"] is None:
                    steps.append(("native", patch, [], None, None if entry is None else entry["spans"]))
                    continue
                steps.append(("mapped", patch, entry["owners"], [entry["descs"], indices, values], entry["spans"]))
            first_up = None
            if negative:
                first_up = next((s for s in steps if s[0] == "expert" and s[3][1]), None)
                first_mapped = next((s for s in steps if s[0] == "mapped"), None)
                if first_mapped is not None:
                    first_mapped[3][0] = first_mapped[3][0][:-1]
            ordered = _overlapping([span for s in steps if s[0] != "native" for span in s[4]])
            if recorded:
                unmapped = [(s[1].name, s[4] is not None) for s in steps if s[0] == "native"]
                halo_start_patches.say(f"sparse rank {rank} left on vLLM's loader (name, ranges known): {unmapped}")
            names: dict = {}
            native_s = [0.0, 0]

            def report(bad: list, owners: list, what: str) -> None:
                STATE["mismatched"] += len(bad)
                if bad and not names:
                    for n, p in [*self.model.named_parameters(), *self.model.named_buffers()]:
                        names.setdefault(p.data_ptr(), n)
                for i in bad:
                    halo_start_patches.say(
                        f"sparse VERIFY MISMATCH {names.get(owners[i].data_ptr(), '?')} ({what}) rank {rank}"
                    )

            def run_expert(step) -> bool:
                target, gate_up, shape, indices, values = step[3]
                if gate_up:
                    return _apply_gate_up(target, shape, indices, values, negative and step is first_up)
                return _apply_down(target, shape, indices, values)

            def expert_apply(step) -> bool:
                if not verify:
                    return run_expert(step)
                bad = verify_group(self.model, step[2], [step[1]], lambda: run_expert(step), device)
                if bad is not None:
                    STATE["verified"] += 1
                    report(bad, step[2], "expert")
                return True

            def fast_apply(batch: list) -> None:
                # Ordered: one tensor per call, one launch per event. Otherwise every mapped tensor between two native
                # barriers in one launch. Verify compares exactly that production call against vLLM's loader on the
                # same tensors from the same baseline.
                def produce() -> None:
                    if ordered:
                        for step in batch:
                            descs, indices, values = step[3]
                            for desc in descs:
                                _apply_batch([([desc], indices, values)], device)
                    else:
                        _apply_batch([tuple(s[3]) for s in batch], device)

                if not verify:
                    produce()
                    return
                owners = list({o.data_ptr(): o for s in batch for o in s[2]}.values())
                bad = verify_group(self.model, owners, [s[1] for s in batch], produce, "cpu")
                STATE["verified"] += len(batch)
                report(bad or [], owners, "mapped batch" if len(batch) > 1 else "mapped")

            def native_apply(patches: list) -> None:
                if timing:
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                load_checkpoint_weight_patches(self.model, patches, validate_unique_indices=native_validate)
                if timing:
                    torch.cuda.synchronize(device)
                native_s[0] += time.perf_counter() - start
                native_s[1] += len(patches)

            batches = _run_steps(steps, ordered, expert_apply, fast_apply, native_apply)
            mark()
            STATE["updates"] += 1
            if timing:
                spent = {"receive": round(marks[1] - marks[0], 4), "validate": round(marks[2] - marks[1], 4)}
                spent["fast"] = round(marks[3] - marks[2] - native_s[0], 4)
                spent["rest"] = round(native_s[0], 4)
                halo_start_patches.say(
                    f"sparse timing rank {rank} update {STATE['updates']} tensors {len(received)} "
                    f"elements {sum(r[3].numel() for r in received)} "
                    f"mapped {sum(s[0] == 'mapped' for s in steps)} recorded {recorded} ordered {int(ordered)} "
                    f"batches {batches} rest {native_s[1]} {spent} verified {STATE['verified']} "
                    f"mismatched {STATE['mismatched']}"
                )

    engine_cls.receive_weights = receive_weights
    engine_cls._halo_sparse = True
    halo_start_patches.say(f"sparse receive installed ({defaults}, mode file {mode_file or 'none'})")
