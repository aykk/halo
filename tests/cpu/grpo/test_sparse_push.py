"""Sparse pushes from the training shards (HALO_WEIGHT_SYNC_SPARSE): a server that applies every update ends up holding,
bit for bit, what the dense push forwards (``gather_and_send_weights``, the oracle), over a rebase, changed steps
(signed zeros, the gate/up boundary of a fused expert bank), an unchanged push, a failed push and the retry, on one
process and on three gloo ranks whose FSDP2-style Shard(0) blocks are uneven or empty."""

import json
import os
import uuid

import pytest
import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor, Shard, distribute_tensor, init_device_mesh

from halo.distributed.expert_parallel.moe_layer.gather import EPGatherMixin
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.trainers.grpo.rollout import sparse_push
from halo.trainers.grpo.rollout.weight_push import gather_and_send_weights, sync_weights_to_client
from tests.common.gloo import run_gloo_ranks
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.common.weight_sync import RecordingSender


def gemma4() -> nn.Module:
    """The tiny Gemma 4 composite (vision tower included) under EP layers at ep_size 1, in bf16 as the trainer holds it."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["gemma4"]).to(torch.bfloat16)
    apply_ep_layers(model, single_process_ep_config())
    assert named_ep_layers(model), "no EP layer to push"
    return model


class Session:
    def __init__(self, pool):
        self.pool = pool
        self.stats = {"updates": 0}

    def send(self, update):
        self.pool.log.append(["update", [patch.name for patch in update]])
        if self.pool.fail:
            raise RuntimeError("engine died")
        apply(self.pool.server, update)
        self.stats["updates"] += 1

    def finish(self):
        self.pool.log.append(["finish"])

    def abort(self):
        self.pool.log.append(["abort"])
        self.pool.sparse_generation += 1


class Pool:
    """The forwarding rank's pool: a server that applies each update as sparse_nccl does."""

    def __init__(self):
        self.server: dict[str, torch.Tensor] = {}
        self.log: list = []
        self.fail = False
        self.sparse_generation = 0
        self.sparse_token = uuid.uuid4().hex
        self.last_sparse_stats = None

    def sparse_session(self):
        return Session(self)


def apply(server: dict, update) -> None:
    assert len({patch.name for patch in update}) == len(update), "one patch of a tensor per update"
    for patch in update:
        assert patch.indices.dtype == torch.int32
        if patch.indices.numel() > 1:
            assert bool((patch.indices[1:] > patch.indices[:-1]).all()), f"{patch.name}: indices not increasing"
        target = server.setdefault(patch.name, torch.zeros(patch.shape, dtype=patch.values.dtype))
        assert tuple(target.shape) == tuple(patch.shape) and target.dtype == patch.values.dtype
        target.view(-1)[patch.indices.long()] = patch.values


def bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(-1).view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[tensor.element_size()])


def mismatches(server: dict, oracle: dict) -> list[str]:
    out = sorted(set(server) ^ set(oracle))
    for name, value in oracle.items():
        if name in server and not torch.equal(bits(server[name]), bits(value)):
            out.append(name)
    return out


def oracle(model: nn.Module, forwarding: bool) -> dict:
    """COLLECTIVE: what the dense push forwards, by hub name (on the forwarding rank). Its expert gather lands on
    "cuda", here on the host."""
    original = EPGatherMixin.start_gather_expert_state_dict
    EPGatherMixin.start_gather_expert_state_dict = lambda self, **kwargs: original(self, **{**kwargs, "device": "cpu"})
    try:
        sender = RecordingSender(keep_values=True) if forwarding else None
        gather_and_send_weights(model, sender)
    finally:
        EPGatherMixin.start_gather_expert_state_dict = original
    return {param.name: param.value.clone() for param in sender.params} if sender else {}


def local(param: torch.Tensor) -> torch.Tensor:
    data = param.data
    return data._local_tensor if isinstance(data, DTensor) else data


def step(model: nn.Module, seed: int, rank: int) -> None:
    """An optimizer step on this rank's blocks: a few elements one bf16 ulp away; every fused gate_up bank's last gate
    and first up column; on the second step a zero turned negative."""
    g = torch.Generator().manual_seed(1000 * seed + rank)
    for name, param in model.named_parameters():
        block = local(param)
        if not block.numel() or not param.requires_grad:
            continue
        raw = block.view(-1).view(torch.int16)
        hit = torch.rand(raw.numel(), generator=g) < 0.05
        raw[hit] += 1
        if name.endswith("gate_up_proj") and block.dim() == 3:
            half = block.shape[2] // 2
            block[:, :, half - 1 : half + 1] *= 1.5
        if seed == 1:
            block.view(-1)[0] = 0.0
        elif seed == 2:
            block.view(-1)[0] = -0.0


FROZEN = "vision_tower"


def shard(model: nn.Module, mesh) -> None:
    """Every parameter as FSDP2 leaves it: a DTensor Shard(0) over the mesh, tied parameters still tied; the vision
    tower frozen and left out whole, as FSDP2 leaves a frozen tensor of a dtype no trainable one shares."""
    made: dict[int, nn.Parameter] = {}
    names = {id(param): name for name, param in model.named_parameters(remove_duplicate=False)}
    for module in model.modules():
        for key, param in list(module._parameters.items()):
            if param is None:
                continue
            if id(param) not in made:
                if FROZEN in names[id(param)]:
                    made[id(param)] = nn.Parameter(param.detach().clone(), requires_grad=False)
                else:
                    made[id(param)] = nn.Parameter(distribute_tensor(param.detach(), mesh, [Shard(0)]))
            module._parameters[key] = made[id(param)]


def test_a_trainable_plain_tensor_is_refused_on_several_ranks(monkeypatch):
    model = gemma4()
    monkeypatch.setattr(sparse_push, "_world", lambda: (0, 2))
    groups, reasons = sparse_push._plan(model, 0, 2, set())
    assert any("trainable plain tensor" in reason for reason in reasons), reasons[:3]


def small_budgets(monkeypatch=None):
    budgets = lambda: (2048, 1024)  # noqa: E731 - bytes: several updates of changes and of rebase ranges
    if monkeypatch is not None:
        monkeypatch.setattr(sparse_push, "_budgets", budgets)
    else:
        sparse_push._budgets = budgets


def scenario(model: nn.Module, pool: Pool | None, rank: int, forwarding: bool) -> dict:
    """Rebase, two changed steps, an unchanged push, a failed push and its retry; on every rank, collectively."""
    out: dict = {"mismatch": {}, "updates": {}, "rebased": {}}

    def push(label: str) -> None:
        start = len(pool.log) if pool else 0
        try:
            sparse_push.sparse_push(model, pool, forwarding=forwarding)
            out.setdefault("raised", {})[label] = None
        except RuntimeError as error:
            out.setdefault("raised", {})[label] = str(error)[:300]
        expected = oracle(model, forwarding)
        if pool is not None:
            out["mismatch"][label] = mismatches(pool.server, expected)
            out["updates"][label] = [entry for entry in pool.log[start:] if entry[0] == "update"]
            out["log"] = out.get("log", []) + [entry[0] for entry in pool.log[start:]]
            out["rebased"][label] = (pool.last_sparse_stats or {}).get("rebased")
        out.setdefault("acked", {})[label] = len(sparse_push.push_state(model).acked)

    push("rebase")
    step(model, 1, rank)
    push("step1")
    step(model, 2, rank)
    push("step2")
    push("unchanged")
    step(model, 3, rank)
    if pool is not None:
        pool.fail = True
    push("failed")
    if pool is not None:
        pool.fail = False
    push("retry")
    return out


def check(out: dict) -> None:
    for label in ("rebase", "step1", "step2", "unchanged", "retry"):
        assert out["raised"][label] is None, (label, out["raised"][label])
        assert out["mismatch"][label] == [], (label, out["mismatch"][label][:5])
    assert len(out["updates"]["rebase"]) > 3, "the rebase goes in bounded ranges"
    assert out["rebased"]["rebase"] > 0 and out["rebased"]["step1"] == 0 and out["rebased"]["step2"] == 0
    assert len(out["updates"]["step1"]) > 1, "changes past the update budget go in rebase-sized updates"
    assert out["updates"]["unchanged"] == [], "an unchanged model sends nothing"
    assert "engine died" in out["raised"]["failed"] and out["acked"]["failed"] == 0, "a failed push forgets"
    assert out["rebased"]["retry"] == out["rebased"]["rebase"], "the push after a failure rebases everything"


def test_one_process_matches_the_dense_push(monkeypatch):
    small_budgets(monkeypatch)
    model = gemma4()
    assert named_ep_layers(model)
    check(scenario(model, Pool(), 0, True))


def test_sync_weights_to_client_dispatches_under_the_flag(monkeypatch):
    monkeypatch.setenv("HALO_WEIGHT_SYNC_SPARSE", "1")
    model, pool = gemma4(), Pool()
    sync_weights_to_client(model, pool, True, True)
    assert mismatches(pool.server, oracle(model, True)) == []
    assert pool.last_sparse_stats["rebased"] == len(pool.server)


def test_a_reconnect_or_failed_push_of_the_pool_makes_every_rank_rebase(monkeypatch):
    model, pool = gemma4(), Pool()
    sparse_push.sparse_push(model, pool, forwarding=True)
    pool.sparse_generation += 1  # what a reconnect or a close does
    step(model, 1, 0)
    sparse_push.sparse_push(model, pool, forwarding=True)
    assert pool.last_sparse_stats["rebased"] == len(pool.server)
    assert mismatches(pool.server, oracle(model, True)) == []


def test_a_fresh_pool_rebases_even_at_the_same_generation():
    model, a, b = gemma4(), Pool(), Pool()
    sparse_push.sparse_push(model, a, forwarding=True)
    sparse_push.sparse_push(model, b, forwarding=True)
    assert b.last_sparse_stats["rebased"] == len(b.server) == len(a.server)
    assert mismatches(b.server, oracle(model, True)) == []


def test_a_dense_push_in_between_makes_the_next_sparse_push_rebase(monkeypatch):
    model, pool = gemma4(), Pool()
    sparse_push.sparse_push(model, pool, forwarding=True)
    monkeypatch.delenv("HALO_WEIGHT_SYNC_SPARSE", raising=False)
    original = EPGatherMixin.start_gather_expert_state_dict
    monkeypatch.setattr(
        EPGatherMixin, "start_gather_expert_state_dict", lambda self, **k: original(self, **{**k, "device": "cpu"})
    )
    sync_weights_to_client(model, RecordingSender(), True, True)
    assert sparse_push.push_state(model).acked == {}
    sparse_push.sparse_push(model, pool, forwarding=True)
    assert pool.last_sparse_stats["rebased"] == len(pool.server)


def test_out_of_scope_models_are_refused_with_every_reason(monkeypatch):
    model, pool = gemma4(), Pool()
    layer = next(iter(dict(named_ep_layers(model)).values()))
    monkeypatch.setattr(layer, "expert_tp_size", 2, raising=False)
    with pytest.raises(RuntimeError, match="expert TP 2"):
        sparse_push.sparse_push(model, pool, forwarding=True)
    assert pool.log == [] and pool.server == {}


def test_a_pool_without_a_sparse_session_or_another_forwarding_rank_is_refused():
    model = gemma4()
    with pytest.raises(RuntimeError, match="not a WeightSyncPool"):
        sparse_push.sparse_push(model, RecordingSender(), forwarding=True)
    with pytest.raises(RuntimeError, match="forwarding rank"):
        sparse_push.sparse_push(model, Pool(), forwarding=False)


def test_rebase_blocks_never_alias_the_live_weights():
    model, pool = gemma4(), Pool()
    sparse_push.sparse_push(model, pool, forwarding=True)
    state = sparse_push.push_state(model)
    live = {local(p).untyped_storage().data_ptr() for p in model.parameters()}
    assert all(block.untyped_storage().data_ptr() not in live for block in state.blocks.values())


def test_the_oracle_catches_an_expert_bank_left_in_the_runtime_layout(monkeypatch):
    """Negative control: the runtime banks are [E, H, 2M] and [E, M, H], transposed against the hub. Pushed in the
    runtime layout they must mismatch the oracle, or it would pass a push the server loads wrong."""
    monkeypatch.setattr(sparse_push, "to_hub_expert_tensors", lambda layout, tensors, device: dict(tensors))
    model, pool = gemma4(), Pool()
    try:
        sparse_push.sparse_push(model, pool, forwarding=True)
    except RuntimeError:
        return  # refused, which also keeps a wrong layout off the wire
    wrong = mismatches(pool.server, oracle(model, True))
    assert any("experts" in name for name in wrong), wrong


def test_blocks_that_overlap_or_leave_a_gap_are_refused():
    item = sparse_push._Item("w", (10,), torch.bfloat16, 0, 0)
    sparse_push._check_tiling([item], [[(0, 4, 0)], [(4, 6, 0)], [(0, 0, 0)]])
    for table in ([[(0, 4, 0)], [(5, 5, 0)]], [[(0, 4, 0)], [(3, 7, 0)]], [[(0, 4, 0)], [(4, 5, 0)]]):
        with pytest.raises(RuntimeError, match="do not tile"):
            sparse_push._check_tiling([item], table)


def _sharded_worker(rank: int, world: int, out_dir: str) -> None:
    small_budgets()
    model = gemma4()
    shard(model, init_device_mesh("cpu", (world,)))
    experts = [local(p).shape[0] for name, p in model.named_parameters() if name.endswith("gate_up_proj")]
    pool = Pool() if rank == 0 else None
    out = scenario(model, pool, rank, rank == 0)
    out["experts_held"] = experts
    out["plain"] = sum(not isinstance(p.data, DTensor) for p in model.parameters())
    forwarding = rank == 0

    def push(label: str) -> None:
        start = len(pool.log) if pool else 0
        try:
            sparse_push.sparse_push(model, pool, forwarding=forwarding)
            out["raised"][label] = None
        except RuntimeError as error:
            out["raised"][label] = str(error)[:300]
        expected = oracle(model, forwarding)
        if pool is not None:
            out["mismatch"][label] = mismatches(pool.server, expected)
            out["log_" + label] = [entry[0] for entry in pool.log[start:]]
            out["rebased"][label] = (pool.last_sparse_stats or {}).get("rebased")
        out["acked"][label] = len(sparse_push.push_state(model).acked)

    # One rank's copy goes missing alone: every rank forgets, and the push rebases.
    if rank == 1:
        sparse_push.push_state(model).forget()
    push("divergent")
    # A peer fails to build its second update's buffers: nothing more is sent, the servers are aborted, all forget.
    step(model, 4, rank)
    real, calls = sparse_push._prepare, [0]

    def failing(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise torch.cuda.OutOfMemoryError("no room for the run")
        return real(*args, **kwargs)

    if rank == 1:
        sparse_push._prepare = failing
    push("peer_failed")
    sparse_push._prepare = real
    push("after_peer")
    with open(os.path.join(out_dir, f"rank_{rank}.json"), "w") as fh:
        json.dump(out, fh)


@pytest.mark.parametrize("world", [3, 4])
def test_sharded_ranks_match_the_dense_push(tmp_path, world):
    run_gloo_ranks(_sharded_worker, world, world, str(tmp_path))
    results = [json.loads((tmp_path / f"rank_{rank}.json").read_text()) for rank in range(world)]
    check(results[0])
    for result in results[1:]:
        assert {k: v is None for k, v in result["raised"].items()} == {
            k: v is None for k, v in results[0]["raised"].items()
        }, "every rank raises alike"
        assert result["acked"] == results[0]["acked"], "every rank acknowledges alike"
    if world == 3:
        assert sorted(r["experts_held"][0] for r in results) == [0, 2, 2], "an empty expert shard is exercised"
    first = results[0]
    assert first["plain"] > 0, "a frozen plain tensor is exercised"
    assert first["raised"]["divergent"] is None and first["mismatch"]["divergent"] == []
    assert first["rebased"]["divergent"] == first["rebased"]["rebase"], "one rank's missing copy rebases everything"
    assert "no room for the run" in first["raised"]["peer_failed"], first["raised"]["peer_failed"]
    log = first["log_peer_failed"]
    assert log[0] == "update" and log[-1] == "abort" and "finish" not in log, log
    assert all(r["acked"]["peer_failed"] == 0 for r in results), "every rank forgets after a peer's failure"
    assert first["raised"]["after_peer"] is None and first["mismatch"]["after_peer"] == []
    assert first["rebased"]["after_peer"] == first["rebased"]["rebase"]
