"""Sparse weight pushes (opt-in, ``HALO_WEIGHT_SYNC_SPARSE=1``): the forwarding rank keeps the weights every server last
acknowledged, per checkpoint tensor, and sends only the elements whose bits changed since, as flat int32 indices and
values on vLLM's ``sparse_nccl`` wire (``--weight-transfer-config '{"backend":"sparse_nccl"}'``).

The diff is out of place: the gathered tensor is only read, and the acknowledged copy changes only once every server
closed the update. A tensor with no acknowledged copy (the first push, a changed shape or dtype, or after
:meth:`SparseDeltaTracker.forget`) is rebased: every element goes, in index ranges, so a push never assumes what a server
holds beyond what it acknowledged. The acknowledged copy is the full model on the forwarding rank's sync GPU (~50 GB
for Gemma 4 26B-A4B), which fits a trainer GPU that holds nothing else, not the forwarding rank of an FSDP run."""

import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import torch

# Flat indices ride the wire as int32.
MAX_SPARSE_ELEMENTS = 2**31
_BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


@dataclass(frozen=True)
class SparsePatch:
    """Elements of one checkpoint tensor: strictly increasing flat indices into ``shape`` and their new values."""

    name: str
    indices: torch.Tensor
    values: torch.Tensor
    shape: tuple[int, ...]

    @property
    def nbytes(self) -> int:
        return self.indices.numel() * self.indices.element_size() + self.values.numel() * self.values.element_size()


def sparse_update_info(update: list[SparsePatch]) -> dict:
    """The ``update_info`` of one sparse_nccl ``/update_weights`` call, the order the broadcasts follow."""
    return {
        "names": [patch.name for patch in update],
        "dtype_names": [str(patch.values.dtype).removeprefix("torch.") for patch in update],
        "shapes": [list(patch.shape) for patch in update],
        "num_updates_list": [patch.indices.numel() for patch in update],
    }


def changed_elements(current: torch.Tensor, acknowledged: torch.Tensor) -> torch.Tensor:
    """Flat int64 indices, increasing, of the elements whose bits differ (so -0.0 differs from 0.0, and a NaN payload
    from another)."""
    bits = _BITS[current.element_size()]
    return torch.ne(current.reshape(-1).view(bits), acknowledged.reshape(-1).view(bits)).nonzero().view(-1)


def _ranges(name: str, tensor: torch.Tensor, budget: int) -> Iterator[SparsePatch]:
    flat = tensor.reshape(-1)
    step = max(1, budget // (4 + tensor.element_size()))
    for start in range(0, flat.numel(), step):
        end = min(flat.numel(), start + step)
        indices = torch.arange(start, end, dtype=torch.int32, device=tensor.device)
        yield SparsePatch(name, indices, flat[start:end], tuple(tensor.shape))


def _group(patches: Iterable[SparsePatch], budget: int) -> Iterator[list[SparsePatch]]:
    """Patches in order, cut into updates of at most ``budget`` bytes (a larger patch is an update of its own), with at
    most one patch of a tensor per update."""
    batch: list[SparsePatch] = []
    size, names = 0, set()
    for patch in patches:
        if batch and (size + patch.nbytes > budget or patch.name in names):
            yield batch
            batch, size, names = [], 0, set()
        batch.append(patch)
        size += patch.nbytes
        names.add(patch.name)
    if batch:
        yield batch


class SparseDeltaTracker:
    """The acknowledged weights and the push staged against them."""

    def __init__(self, *, update_bytes: int, rebase_bytes: int):
        self.update_bytes = update_bytes
        self.rebase_bytes = rebase_bytes
        self._acked: dict[str, torch.Tensor] = {}
        self._diffs: list[SparsePatch] = []
        self._rebases: list[tuple[str, torch.Tensor]] = []
        self._staged: set[str] = set()
        # When the push being staged staged its first tensor (time.monotonic), for the caller's phase timings.
        self.first_staged_at: float | None = None

    @property
    def acknowledged(self) -> frozenset[str]:
        return frozenset(self._acked)

    def stage(self, name: str, weights: torch.Tensor, *, device: torch.device) -> None:
        """Diff one gathered tensor against its acknowledged copy on ``device``, or stage its rebase. A rebase keeps a
        copy of its own: a tensor the caller marks as made for this push (zero-copy) can still share storage with a
        live parameter (``param.data`` is a new wrapper of the same storage), which an in-place step would then change
        on both sides, hiding every later diff."""
        if name in self._staged:
            raise RuntimeError(f"Weight sync staged {name} twice in one sparse push.")
        if self.first_staged_at is None:
            self.first_staged_at = time.monotonic()
        tensor, copied = weights.detach(), False
        if tensor.device != device or not tensor.is_contiguous():
            tensor, copied = tensor.to(device).contiguous(), True
        if tensor.numel() > MAX_SPARSE_ELEMENTS:
            raise ValueError(f"{name} has {tensor.numel()} elements, past the sparse wire's int32 indices.")
        self._staged.add(name)
        acknowledged = self._acked.get(name)
        if acknowledged is None or acknowledged.shape != tensor.shape or acknowledged.dtype != tensor.dtype:
            self._rebases.append((name, tensor if copied else tensor.clone()))
            return
        changed = changed_elements(tensor, acknowledged)
        if changed.numel():
            values = tensor.reshape(-1).index_select(0, changed)
            self._diffs.append(SparsePatch(name, changed.to(torch.int32), values, tuple(tensor.shape)))

    def staged_bytes(self) -> int:
        """Bytes the staged push puts on the wire."""
        rebased = sum(t.numel() * (4 + t.element_size()) for _, t in self._rebases)
        return sum(patch.nbytes for patch in self._diffs) + rebased

    def staged_elements(self) -> int:
        """Elements the staged push sets."""
        return sum(p.indices.numel() for p in self._diffs) + sum(t.numel() for _, t in self._rebases)

    def staged_rebases(self) -> int:
        """Tensors the staged push rebases."""
        return len(self._rebases)

    def updates(self) -> Iterator[list[SparsePatch]]:
        """The staged push as declared updates: the changed elements, in one update of the update budget when they fit
        it and otherwise in updates of the rebase budget (an update sets the server's transient memory, and a push past
        the budget, such as a restore of many steps, is no routine step); then every element of each rebased tensor in
        ranges under the rebase budget. Rebase ranges are built as they are reached."""
        diff_bytes = sum(patch.nbytes for patch in self._diffs)
        yield from _group(self._diffs, self.update_bytes if diff_bytes <= self.update_bytes else self.rebase_bytes)
        yield from _group(
            (patch for name, tensor in self._rebases for patch in _ranges(name, tensor, self.rebase_bytes)),
            self.rebase_bytes,
        )

    def commit(self) -> None:
        """Every server holds the staged push: fold it into the acknowledged copy."""
        for patch in self._diffs:
            self._acked[patch.name].view(-1).index_copy_(0, patch.indices.long(), patch.values)
        for name, tensor in self._rebases:
            self._acked[name] = tensor
        self.discard()

    def discard(self) -> None:
        """Drop the staged push; nothing of it was sent."""
        self._diffs, self._rebases, self._staged = [], [], set()
        self.first_staged_at = None

    def forget(self) -> None:
        """No longer trust what any server holds (a failed push, a reconnect): the next push rebases every tensor."""
        self._acked.clear()
        self.discard()
