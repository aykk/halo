"""Decode each dataset row of a train fetch once.

TRL's ``RepeatSampler`` yields every prompt ``num_generations`` times inside a fetch and the whole generation batch
``steps_per_generation`` times (one fetch per micro-batch, all alike), and HF's ``get_batch_samples`` draws a step's
fetches before the step's first micro-batch, so before its weight sync. A ``datasets.Dataset`` decodes every index it
is asked for: under the Wave-11 recipe (3 prompts x 8 per rank, 24 micro-batches) each prompt row is decoded 192 times
a step, and a row whose test cases hold 19 MB costs its rank 1.3 s while the other ranks wait in the sync's collective.

:class:`DistinctRowFetch` decodes only the distinct indices of a fetch that the previous fetch did not hold, and hands
out a copy per index, so each episode still gets a row of its own. The indices, their order and the sampler's RNG are
untouched, and only the previous fetch's rows are held."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from halo.env import distinct_row_fetch


def _row_copy(row: Any) -> Any:
    """A row of its own: top-level containers copied, immutable values (the large strings) shared."""
    if not isinstance(row, dict):
        return row
    return {k: list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v for k, v in row.items()}


class DistinctRowFetch(torch.utils.data.Dataset):
    """A map-style view of ``dataset`` whose batched fetch decodes each distinct new index once."""

    def __init__(self, dataset):
        self.dataset = dataset
        self._held: dict[int, Any] = {}

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Any:
        return self.__getitems__([index])[0]

    def __getitems__(self, keys: Sequence[int]) -> list:
        keys = [int(k) for k in keys]
        distinct = list(dict.fromkeys(keys))
        missing = [k for k in distinct if k not in self._held]
        decoded = dict(zip(missing, self._decode(missing), strict=True))
        rows = {k: self._held[k] if k in self._held else decoded[k] for k in distinct}
        self._held = rows
        return [_row_copy(rows[k]) for k in keys]

    def _decode(self, keys: list[int]) -> list:
        if not keys:
            return []
        many = getattr(self.dataset, "__getitems__", None)
        return list(many(keys)) if many is not None else [self.dataset[k] for k in keys]

    def __getattr__(self, name: str) -> Any:
        """``column_names``, ``features`` and the rest read through to the wrapped dataset."""
        if name in ("dataset", "_held"):
            raise AttributeError(name)
        return getattr(self.dataset, name)


class DistinctRowFetchMixin:
    """Wraps the train split where both loader paths prune it: HF's ``_get_dataloader`` and Halo's ``_loader_params``
    each call ``_remove_unused_columns`` on the dataset they hand the ``DataLoader``."""

    def _remove_unused_columns(self, dataset, description: str | None = None):
        dataset = super()._remove_unused_columns(dataset, description=description)
        if distinct_row_fetch() and str(description).lower() == "training":
            return DistinctRowFetch(dataset)
        return dataset
