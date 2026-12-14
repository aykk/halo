"""The sparse weight-push wire (opt-in, ``HALO_WEIGHT_SYNC_SPARSE=1``): per checkpoint tensor, strictly increasing flat int32
indices and their new values, as vLLM's ``sparse_nccl`` engine receives them (serve with
``--weight-transfer-config '{"backend":"sparse_nccl"}'``). The training ranks stage the changes against what every server
acknowledged (halo/trainers/grpo/rollout/sparse_push.py); the pool sends them (``WeightSyncPool.sparse_session``)."""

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
