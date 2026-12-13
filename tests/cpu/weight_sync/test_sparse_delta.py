"""Sparse weight pushes (HALO_WEIGHT_SYNC_SPARSE): the tracker's diff and rebase reproduce the trainer's weights bit for
bit on a server that applies each update, the vLLM client speaks sparse_nccl's wire inside one update session, and the pool
pushes to every server, commits only a push every server closed, and forgets on any failure or reconnect."""

import threading
from types import SimpleNamespace

import pytest
import requests
import torch

from halo.weight_sync import sparse_delta
from halo.weight_sync.clients.sglang import SGLangWeightSyncClient
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.pool import WeightSyncPool
from halo.weight_sync.sparse_delta import SparseDeltaTracker, SparsePatch, sparse_update_info
from tests.common.weight_sync import offline_client

CPU = torch.device("cpu")


def tracker(update_bytes: int = 1 << 20, rebase_bytes: int = 1 << 20) -> SparseDeltaTracker:
    return SparseDeltaTracker(update_bytes=update_bytes, rebase_bytes=rebase_bytes)


def apply(server: dict, updates) -> None:
    """What a sparse_nccl server does with each update: set every listed element, in declared order."""
    for update in updates:
        assert len({p.name for p in update}) == len(update), "one patch of a tensor per update"
        for patch in update:
            assert patch.indices.dtype == torch.int32
            if patch.indices.numel() > 1:
                assert bool((patch.indices[1:] > patch.indices[:-1]).all()), "strictly increasing"
            target = server.setdefault(patch.name, torch.zeros(patch.shape, dtype=patch.values.dtype))
            target.view(-1)[patch.indices.long()] = patch.values


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and torch.equal(a.reshape(-1).view(torch.int16), b.reshape(-1).view(torch.int16))


def weights(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "a": torch.randn(64, 48, generator=g).to(torch.bfloat16),
        "b": torch.randn(3, 40, 32, generator=g).to(torch.bfloat16),
        "c": torch.zeros(17, dtype=torch.bfloat16),
    }


def step(model: dict[str, torch.Tensor], seed: int, density: float = 0.05) -> None:
    """An optimizer step in place: a few elements move one bf16 ulp, as stochastic rounding does."""
    g = torch.Generator().manual_seed(seed)
    for t in model.values():
        bits = t.view(-1).view(torch.int16)
        hit = torch.rand(bits.numel(), generator=g) < density
        bits[hit] += torch.where(torch.rand(int(hit.sum()), generator=g) < 0.5, 1, -1).to(torch.int16)


def push(t: SparseDeltaTracker, model: dict, server: dict, budget_check: int | None = None) -> list:
    for name, tensor in model.items():
        t.stage(name, tensor, device=CPU)
    updates = list(t.updates())
    if budget_check is not None:
        assert all(sum(p.nbytes for p in u) <= budget_check or len(u) == 1 for u in updates)
    apply(server, updates)
    t.commit()
    return updates


def test_a_rebase_then_diffs_keep_the_server_bit_identical():
    t, model, server = tracker(rebase_bytes=600), weights(), {}
    first = push(t, model, server, budget_check=600)
    assert len(first) > 3, "the rebase goes in ranges"
    assert all(same_bits(server[n], model[n]) for n in model)
    for seed in range(1, 6):
        step(model, seed)
        updates = push(t, model, server)
        assert len(updates) == 1
        assert all(same_bits(server[n], model[n]) for n in model)


def test_only_changed_bits_are_sent_and_signed_zeros_count():
    t, model, server = tracker(), weights(), {}
    push(t, model, server)
    model["c"][3] = -0.0
    model["a"][5, 7] = model["a"][5, 7] * 2
    updates = push(t, model, server)
    sent = {p.name: p.indices.tolist() for u in updates for p in u}
    assert sent == {"a": [5 * 48 + 7], "c": [3]}
    assert same_bits(server["c"], model["c"])
    assert not push(t, model, server), "nothing changed, nothing sent"


def test_the_diff_reads_the_live_tensor_and_keeps_no_reference_to_it():
    t, model = tracker(), weights()
    t.stage("a", model["a"], device=CPU)
    model["a"].add_(1)  # the trainer steps after the sync handed it over
    (update,) = list(t.updates())
    assert not same_bits(update[0].values.view(64, 48), model["a"])
    t.commit()
    t.stage("a", model["a"], device=CPU)
    (update,) = list(t.updates())
    assert update[0].indices.numel() > 0


def test_discard_keeps_the_acknowledged_copy_and_forget_rebases_everything():
    t, model, server = tracker(), weights(), {}
    push(t, model, server)
    step(model, 1)
    for name, tensor in model.items():
        t.stage(name, tensor, device=CPU)
    t.discard()
    assert t.acknowledged == frozenset(model)
    t.forget()
    for name, tensor in model.items():
        t.stage(name, tensor, device=CPU)
    rebased = {p.name for u in t.updates() for p in u}
    assert rebased == set(model) and t.staged_bytes() == sum(x.numel() * 6 for x in model.values())


def test_a_changed_shape_rebases_that_tensor_and_a_repeat_is_refused():
    t, model, server = tracker(), weights(), {}
    push(t, model, server)
    t.stage("a", torch.zeros(10, dtype=torch.bfloat16), device=CPU)
    (update,) = list(t.updates())
    assert update[0].indices.tolist() == list(range(10))
    with pytest.raises(RuntimeError, match="twice"):
        t.stage("a", torch.zeros(10, dtype=torch.bfloat16), device=CPU)


def test_a_tensor_past_int32_indices_is_refused(monkeypatch):
    monkeypatch.setattr(sparse_delta, "MAX_SPARSE_ELEMENTS", 16)
    with pytest.raises(ValueError, match="int32"):
        tracker().stage("big", torch.zeros(17, dtype=torch.bfloat16), device=CPU)


# ---- the vLLM client's wire ----------------------------------------------------------------------------------------


class Communicator:
    def __init__(self, fail_at: int | None = None):
        self.device = CPU
        self.aborted = False
        self.sent: list[torch.Tensor] = []
        self.fail_at = fail_at

    def abort(self):
        self.aborted = True

    def broadcast(self, tensor):
        if self.fail_at is not None and len(self.sent) == self.fail_at:
            raise RuntimeError("NCCL error: peer gone")
        self.sent.append(tensor)


def wired_client(monkeypatch, communicator):
    client = offline_client(VLLMWeightSyncClient)
    client._transport = communicator
    posts: list[tuple[str, dict | None]] = []

    def request(method, path, **kwargs):
        posts.append((path, kwargs.get("json")))
        return SimpleNamespace(status_code=200, json=lambda: {})

    monkeypatch.setattr(client, "request", request)
    return client, posts


def patches() -> list[list[SparsePatch]]:
    one = SparsePatch(
        "x", torch.tensor([1, 4], dtype=torch.int32), torch.tensor([1.0, 2.0], dtype=torch.bfloat16), (2, 3)
    )
    two = SparsePatch("y", torch.tensor([0], dtype=torch.int32), torch.tensor([3.0], dtype=torch.bfloat16), (5,))
    return [[one, two], [SparsePatch("x", torch.tensor([2], dtype=torch.int32), one.values[:1], (2, 3))]]


def test_the_client_pauses_opens_the_session_declares_broadcasts_in_order_closes_and_resumes(monkeypatch):
    communicator = Communicator()
    client, posts = wired_client(monkeypatch, communicator)
    updates = patches()
    client.open_sparse_update()
    for update in updates:
        call = client.declare_sparse_update(update)
        client.enqueue_sparse_update(update)
        call.wait(timeout=10)
    client.finish_sparse_session()
    client.resume_sparse()
    assert [path for path, _ in posts] == [
        "/pause", "/start_weight_update", "/update_weights", "/update_weights", "/finish_weight_update", "/resume"
    ]  # fmt: skip
    assert posts[2][1] == {"update_info": sparse_update_info(updates[0])}
    assert posts[2][1]["update_info"] == {
        "names": ["x", "y"], "dtype_names": ["bfloat16", "bfloat16"], "shapes": [[2, 3], [5]], "num_updates_list": [2, 1]
    }  # fmt: skip
    expected = [updates[0][0].indices, updates[0][0].values, updates[0][1].indices, updates[0][1].values]
    expected += [updates[1][0].indices, updates[1][0].values]
    assert len(communicator.sent) == len(expected)
    assert all(a is b for a, b in zip(communicator.sent, expected, strict=True))
    assert not client._paused and client.can_replay_sync


def test_a_declared_update_that_fails_leaves_the_engine_paused_and_refuses_the_next_sync(monkeypatch):
    client, posts = wired_client(monkeypatch, Communicator(fail_at=1))
    client.open_sparse_update()
    client.declare_sparse_update(patches()[0]).wait(timeout=10)
    with pytest.raises(RuntimeError, match="peer gone"):
        client.enqueue_sparse_update(patches()[0])
    client.abort_weight_update()
    assert [path for path, _ in posts] == ["/pause", "/start_weight_update", "/update_weights"] and client._paused
    with pytest.raises(RuntimeError, match="RESTART"):
        client.open_sparse_update()


def test_a_failed_pause_is_lifted_and_opens_nothing(monkeypatch):
    client, posts = wired_client(monkeypatch, Communicator())

    def refusing(method, path, **kwargs):
        posts.append((path, None))
        if path == "/pause":
            raise requests.exceptions.HTTPError("500 on /pause")
        return SimpleNamespace(status_code=200, json=lambda: {})

    monkeypatch.setattr(client, "request", refusing)
    with pytest.raises(requests.exceptions.HTTPError):
        client.open_sparse_update()
    assert [path for path, _ in posts] == ["/pause", "/resume"] and client.can_replay_sync and not client._update_open


def test_a_declare_outside_an_open_update_and_a_client_without_the_wire_refuse(monkeypatch):
    client, _ = wired_client(monkeypatch, Communicator())
    with pytest.raises(RuntimeError, match="outside an open update"):
        client.declare_sparse_update(patches()[0])
    with pytest.raises(RuntimeError, match="no sparse wire"):
        offline_client(SGLangWeightSyncClient).open_sparse_update()


def test_the_reported_backend_is_read_off_the_launch_config(monkeypatch):
    client, _ = wired_client(monkeypatch, Communicator())
    info = {"vllm_env": {}, "vllm_config": {"weight_transfer_config": {"backend": "sparse_nccl"}}}
    monkeypatch.setattr(client, "request", lambda *a, **k: SimpleNamespace(status_code=200, json=lambda: info))
    assert client.weight_transfer_backend() == "sparse_nccl"


# ---- the pool ------------------------------------------------------------------------------------------------------

ORDER: list[tuple[str, str]] = []


class Server:
    """A pool client standing for one sparse_nccl server: applies each update its broadcasts carry."""

    def __init__(self, url: str = "http://s", fail_declare: bool = False):
        self.base_url = url
        self.raise_on_declare = self.raise_on_enqueue = False
        self.joined = 0
        self.state: dict[str, torch.Tensor] = {}
        self.log: list[str] = []
        self.threads: set[int] = set()
        self.fail_declare = fail_declare
        self.can_replay_sync = True
        self._unusable_reason = None
        self.restarted = False

    def verify_engine_identity(self):
        if self.restarted:
            raise RuntimeError("restarted after this client's group formed")

    def open_sparse_update(self):
        self.log.append("open")

    def declare_sparse_update(self, update):
        if self.raise_on_declare:
            raise RuntimeError("declare refused locally")
        self.log.append("update")
        error = RuntimeError("engine died") if self.fail_declare else None

        def wait(timeout):
            if error is not None:
                raise error

        def join(grace):
            self.joined += 1

        return SimpleNamespace(error=error, wait=wait, join=join)

    def enqueue_sparse_update(self, update):
        if self.raise_on_enqueue:
            raise RuntimeError("NCCL launch failed")
        self.threads.add(threading.get_ident())
        if not self.fail_declare:
            apply(self.state, [update])

    def finish_sparse_session(self):
        self.log.append("finish")
        ORDER.append(("finish", self.base_url))

    def resume_sparse(self):
        self.log.append("resume")
        ORDER.append(("resume", self.base_url))

    def abort_transport(self):
        self.log.append("abort transport")

    def drain_param_buffer(self):
        return []

    def abort_weight_update(self):
        self.log.append("abort")

    def close_communicator(self):
        self.log.append("closed")

    def close_communicator_of_restarted_server(self):
        self.log.append("dropped")


def sparse_pool(monkeypatch, servers: list[Server], topology: str = "per_server") -> WeightSyncPool:
    monkeypatch.setenv("HALO_WEIGHT_SYNC_SPARSE", "1")
    configs = [{"url": s.base_url, "group_port": 41000 + i} for i, s in enumerate(servers)]
    pool = WeightSyncPool(configs, connection_timeout=5.0, client_cls=VLLMWeightSyncClient, base_group_port=41000,
                          topology=topology)  # fmt: skip
    pool._clients, pool._initialized, pool._device = list(servers), True, CPU
    monkeypatch.setattr(pool, "_reconnect", lambda *a, **k: pytest.fail("a sparse push must not reconnect and replay"))
    return pool


def sync(pool: WeightSyncPool, model: dict) -> None:
    try:
        for name, tensor in model.items():
            pool.update_named_param(name, tensor)
        pool.finish_weight_update()
    except BaseException:
        pool.abort_weight_update()
        raise


def test_the_pool_keeps_every_server_identical_from_one_thread_and_closes_all_before_resuming_any(monkeypatch):
    servers = [Server("http://s0"), Server("http://s1")]
    pool, model = sparse_pool(monkeypatch, servers), weights()
    for seed in range(4):
        if seed:
            step(model, seed)
        ORDER.clear()
        sync(pool, model)
        for server in servers:
            assert all(same_bits(server.state[n], model[n]) for n in model)
            assert server.log[-4:] == ["open", "update", "finish", "resume"]
        assert [kind for kind, _ in ORDER] == ["finish", "finish", "resume", "resume"]
        assert pool.last_sparse_stats["elements"] > 0 and pool.last_sparse_stats["updates"] == 1
    assert {t for s in servers for t in s.threads} == {threading.get_ident()}, "one thread launches every broadcast"
    log = list(servers[0].log)
    sync(pool, model)
    assert servers[0].log == log, "an unchanged model pauses no server"
    assert pool.last_sparse_stats["elements"] == 0


def test_an_unchanged_push_still_refuses_a_restarted_server(monkeypatch):
    servers = [Server()]
    pool, model = sparse_pool(monkeypatch, servers), weights()
    sync(pool, model)
    servers[0].restarted = True
    with pytest.raises(RuntimeError, match="identity check"):
        sync(pool, model)
    assert pool._sparse.acknowledged == frozenset()


def test_a_failed_server_aborts_every_server_and_the_next_push_rebases(monkeypatch):
    good, bad = Server("http://good"), Server("http://bad")
    pool, model = sparse_pool(monkeypatch, [good, bad]), weights()
    sync(pool, model)
    step(model, 1)
    bad.fail_declare = True
    with pytest.raises(RuntimeError, match="engine died"):
        sync(pool, model)
    assert pool._sparse.acknowledged == frozenset()
    assert good.log[-1] == "abort" and bad.log[-1] == "abort" and "resume" not in good.log[-3:]
    bad.fail_declare = False
    sync(pool, model)
    assert all(same_bits(bad.state[n], model[n]) and same_bits(good.state[n], model[n]) for n in model)


@pytest.mark.parametrize("where", ["declare", "enqueue"])
def test_a_second_server_failing_locally_aborts_every_transport_joins_the_first_declare_and_resumes_none(
    monkeypatch, where
):
    first, second = Server("http://s0"), Server("http://s1")
    pool, model = sparse_pool(monkeypatch, [first, second]), weights()
    sync(pool, model)
    step(model, 1)
    setattr(second, f"raise_on_{where}", True)
    with pytest.raises(RuntimeError, match="refused locally" if where == "declare" else "launch failed"):
        sync(pool, model)
    for server in (first, second):
        tail = server.log[server.log.index("open", len(server.log) - 6) :]
        assert "abort transport" in tail and tail[-1] == "abort" and "resume" not in tail and "finish" not in tail
    assert first.joined == 1, "the first server's declare is joined, not lost"
    assert pool._sparse.acknowledged == frozenset()


def test_a_server_marked_restarted_or_unusable_is_refused_before_any_pause(monkeypatch):
    servers = [Server("http://s0"), Server("http://s1")]
    pool, model = sparse_pool(monkeypatch, servers), weights()
    pool.mark_servers_restarted(["http://s1"])
    with pytest.raises(RuntimeError, match="marked restarted"):
        sync(pool, model)
    assert "open" not in servers[0].log


def test_a_reconnect_or_a_close_forgets_what_the_servers_held(monkeypatch):
    servers = [Server()]
    pool, model = sparse_pool(monkeypatch, servers), weights()
    sync(pool, model)
    monkeypatch.undo()
    monkeypatch.setattr(pool, "_connect_client", lambda index, device: Server())
    pool._reconnect(0, peer_gone=True)
    assert pool._sparse.acknowledged == frozenset() and servers[0].log[-1] == "dropped"
    sync(pool, model)
    assert pool._sparse.acknowledged == frozenset(model)
    pool.close_communicator()
    assert pool._sparse.acknowledged == frozenset()


def test_a_rebase_never_aliases_a_live_parameter_even_when_marked_owned(monkeypatch):
    """Zero-copy hands ``param.data`` over as owned; it is the parameter's own storage."""
    servers = [Server()]
    pool = sparse_pool(monkeypatch, servers)
    layer = torch.nn.Linear(8, 4, bias=False).to(torch.bfloat16)
    pool.update_named_param("w", layer.weight.data, owned=True)
    pool.finish_weight_update()
    with torch.no_grad():
        layer.weight.mul_(1 + 2**-4)
    pool.update_named_param("w", layer.weight.data, owned=True)
    pool.finish_weight_update()
    assert servers[0].log == ["open", "update", "finish", "resume"] * 2
    assert same_bits(servers[0].state["w"], layer.weight.data)


def test_sparse_refuses_one_group_and_a_backend_without_the_wire(monkeypatch):
    monkeypatch.setenv("HALO_WEIGHT_SYNC_SPARSE", "1")
    configs = [{"url": "http://s0:8000"}, {"url": "http://s1:8000"}]
    with pytest.raises(ValueError, match="per_server"):
        WeightSyncPool(configs, connection_timeout=5.0, client_cls=VLLMWeightSyncClient, base_group_port=41000,
                       topology="single_group")  # fmt: skip
    with pytest.raises(ValueError, match="no sparse wire"):
        WeightSyncPool(configs, connection_timeout=5.0, client_cls=SGLangWeightSyncClient, base_group_port=41000)


@pytest.mark.parametrize(("sparse", "reported", "refused"), [(True, "nccl", True), (False, "sparse_nccl", False),
                                                             (True, "sparse_nccl", False), (True, None, False)])  # fmt: skip
def test_a_server_on_the_other_backend_is_refused_at_connect(monkeypatch, sparse, reported, refused):
    if sparse:
        monkeypatch.setenv("HALO_WEIGHT_SYNC_SPARSE", "1")
    pool = WeightSyncPool([{"url": "http://s0:8000", "group_port": 41000}], connection_timeout=5.0,
                          client_cls=VLLMWeightSyncClient, base_group_port=41000)  # fmt: skip
    client = SimpleNamespace(base_url="http://s0:8000", weight_transfer_backend=lambda: reported, closed=[])
    client.close_communicator = lambda: client.closed.append(True)
    if refused:
        with pytest.raises(RuntimeError, match="weight-transfer backend"):
            pool._check_transfer_backend(client)
        assert client.closed
    else:
        pool._check_transfer_backend(client)


def test_a_large_diff_goes_in_rebase_sized_updates():
    t, model, server = tracker(update_bytes=4000, rebase_bytes=1000), weights(), {}
    push(t, model, server)
    for seed in range(1, 4):
        step(model, seed, density=0.3)
    for name, tensor in model.items():
        t.stage(name, tensor, device=CPU)
    updates = list(t.updates())
    assert t.staged_bytes() > 4000 and all(sum(p.nbytes for p in u) <= 1000 or len(u) == 1 for u in updates)
    apply(server, updates)
    assert all(same_bits(server[n], model[n]) for n in model)
