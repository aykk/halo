#!/usr/bin/env python
"""HALO_DISTINCT_ROW_FETCH: the train loader hands out exactly the rows, in exactly the order, the plain dataset does,
while decoding each distinct row of a step once instead of num_generations x steps_per_generation times, and every
index still gets a row of its own."""

import pickle

import datasets
import pytest
import torch
from torch.utils.data import DataLoader

from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.loop.distinct_rows import DistinctRowFetch, DistinctRowFetchMixin

PROMPTS, GENERATIONS, MICRO_BATCHES, RANKS = 40, 8, 24, 4


def _dataset() -> datasets.Dataset:
    return datasets.Dataset.from_dict({
        "id": [f"p{i}" for i in range(PROMPTS)],
        "prompt": [f"solve {i}" for i in range(PROMPTS)],
        "answer": ["t" * (i * 997) for i in range(PROMPTS)],
        "tags": [[f"tag{i}", "dp"] for i in range(PROMPTS)],
    })  # fmt: skip


class _Counting(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset, self.decoded = dataset, 0

    def __len__(self):
        return len(self.dataset)

    def __getitems__(self, keys):
        self.decoded += len(keys)
        return self.dataset.__getitems__(keys)


def _repeat_order(seed: int = 42) -> list[int]:
    """TRL's RepeatSampler stream at the Wave-11 geometry: chunks of 12 prompts, each yielded 24 times as 8 siblings."""
    order = torch.randperm(PROMPTS, generator=torch.Generator().manual_seed(seed)).tolist()
    per_round = RANKS * 3
    chunks = [order[i : i + per_round] for i in range(0, len(order) - per_round + 1, per_round)]
    return [i for chunk in chunks for _ in range(MICRO_BATCHES) for i in chunk for _ in range(GENERATIONS)]


def _batches(dataset) -> list[list[dict]]:
    loader = DataLoader(dataset, batch_size=3 * GENERATIONS, sampler=_repeat_order(), collate_fn=lambda rows: rows)
    return list(loader)


def test_every_fetch_returns_the_rows_the_plain_dataset_returns():
    assert _batches(DistinctRowFetch(_dataset())) == _batches(_dataset())


def test_a_step_decodes_each_distinct_row_once():
    counting = _Counting(_dataset())
    wrapped = DistinctRowFetch(counting)
    step = [3, 3, 3, 3, 3, 3, 3, 3, 7, 7, 7, 7, 7, 7, 7, 7, 9, 9, 9, 9, 9, 9, 9, 9]
    for _ in range(MICRO_BATCHES):
        wrapped.__getitems__(step)
    assert counting.decoded == 3
    wrapped.__getitems__([9] * 8 + [11] * 8 + [12] * 8)
    assert counting.decoded == 5


def test_each_index_gets_a_row_of_its_own():
    wrapped = DistinctRowFetch(_dataset())
    first = wrapped.__getitems__([5, 5])
    first[0]["tags"].append("mutated")
    first[0]["extra"] = 1
    assert first[1]["tags"] == ["tag5", "dp"] and "extra" not in first[1]
    again = wrapped.__getitems__([5])[0]
    assert again["tags"] == ["tag5", "dp"] and "extra" not in again


def test_a_nested_edit_reaches_no_sibling_and_no_later_fetch():
    plain = datasets.Dataset.from_dict({"messages": [[{"role": "user", "content": f"q{i}"}] for i in range(4)]})
    wrapped = DistinctRowFetch(plain)
    rows = wrapped.__getitems__([2, 2])
    rows[0]["messages"][0]["content"] = "edited"
    rows[0]["messages"].append({"role": "assistant", "content": "x"})
    assert rows[1]["messages"] == [{"role": "user", "content": "q2"}]
    assert wrapped.__getitems__([2])[0]["messages"] == [{"role": "user", "content": "q2"}]


def test_the_large_values_are_shared_not_copied():
    rows = DistinctRowFetch(_dataset()).__getitems__([30, 30])
    assert rows[0]["answer"] is rows[1]["answer"]


def test_it_reads_like_the_dataset_and_survives_a_worker_pickle():
    plain = _dataset()
    wrapped = DistinctRowFetch(plain)
    assert len(wrapped) == len(plain) and wrapped.column_names == plain.column_names
    assert wrapped[4] == plain[4]
    assert pickle.loads(pickle.dumps(wrapped)).__getitems__([1, 2, 1]) == plain.__getitems__([1, 2, 1])


class _Base:
    def _remove_unused_columns(self, dataset, description=None):
        return dataset


class _Host(DistinctRowFetchMixin, _Base):
    pass


@pytest.mark.parametrize("description", ["Training", "training"])
def test_the_flag_wraps_the_training_split_alone(monkeypatch, description):
    monkeypatch.setenv("HALO_DISTINCT_ROW_FETCH", "1")
    plain = _dataset()
    assert isinstance(_Host()._remove_unused_columns(plain, description=description), DistinctRowFetch)
    assert _Host()._remove_unused_columns(plain, description="Evaluation") is plain


def test_a_transformed_or_tensor_formatted_split_stays_unwrapped(monkeypatch):
    monkeypatch.setenv("HALO_DISTINCT_ROW_FETCH", "1")
    calls = []

    def batch_dependent(batch):
        calls.append(len(batch["id"]))
        return {"id": [f"{i}/{len(batch['id'])}" for i in batch["id"]]}

    for dataset in (_dataset().with_transform(batch_dependent), _dataset().with_format("torch", columns=["id"])):
        assert _Host()._remove_unused_columns(dataset, description="Training") is dataset


def test_unset_leaves_the_loader_as_the_base_builds_it(monkeypatch):
    monkeypatch.delenv("HALO_DISTINCT_ROW_FETCH", raising=False)
    plain = _dataset()
    assert _Host()._remove_unused_columns(plain, description="Training") is plain


def test_the_environmental_trainer_carries_it_ahead_of_hf():
    mro = DistributedAsyncEnvironmentalGRPOTrainer.__mro__
    trainer_base = next(c for c in mro if c.__name__ == "Trainer" and c.__module__.startswith("transformers"))
    assert mro.index(DistinctRowFetchMixin) < mro.index(trainer_base)
