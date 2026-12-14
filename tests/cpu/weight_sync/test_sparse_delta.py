"""The sparse weight-push wire (HALO_WEIGHT_SYNC_SPARSE): the bitwise diff, the vLLM client's sparse_nccl wire inside one
update session, and the pool's sparse session, which pushes every update to every server from one thread, closes every
server before resuming any, and on any failure aborts every server and moves its generation so the trainer rebases."""

import threading
from types import SimpleNamespace

import pytest
import requests
import torch

from halo.weight_sync.clients.sglang import SGLangWeightSyncClient
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.pool import WeightSyncPool
from halo.weight_sync.sparse_delta import SparsePatch, changed_elements, sparse_update_info
from tests.common.weight_sync import offline_client

CPU = torch.device("cpu")


def apply(server: dict, update) -> None:
    """What a sparse_nccl server does with an update: set every listed element, in declared order."""
    assert len({p.name for p in update}) == len(update), "one patch of a tensor per update"
    for patch in update:
        target = server.setdefault(patch.name, torch.zeros(patch.shape, dtype=patch.values.dtype))
        target.view(-1)[patch.indices.long()] = patch.values


def test_the_diff_is_bitwise_so_signed_zeros_and_nan_payloads_count():
    acked = torch.tensor([0.0, 1.0, float("nan"), 2.0], dtype=torch.bfloat16)
    live = acked.clone()
    live[0] = -0.0
    live.view(torch.int16)[2] += 1  # another NaN payload
    assert changed_elements(live, acked).tolist() == [0, 2]
    assert changed_elements(acked, acked.clone()).tolist() == []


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
        self.log.append("identity")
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
            apply(self.state, update)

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


def updates() -> list[list[SparsePatch]]:
    a = SparsePatch("a", torch.tensor([0, 3], dtype=torch.int32), torch.tensor([1.0, 2.0], dtype=torch.bfloat16), (4,))
    b = SparsePatch("b", torch.tensor([1], dtype=torch.int32), torch.tensor([3.0], dtype=torch.bfloat16), (2,))
    return [[a, b], [SparsePatch("a", torch.tensor([1], dtype=torch.int32), b.values, (4,))]]


def push(pool: WeightSyncPool, sent: list[list[SparsePatch]]) -> None:
    session = pool.sparse_session()
    try:
        for update in sent:
            session.send(update)
        session.finish()
    except BaseException:
        session.abort()
        raise


def test_the_session_sends_from_one_thread_and_closes_every_server_before_resuming_any(monkeypatch):
    servers = [Server("http://s0"), Server("http://s1")]
    pool = sparse_pool(monkeypatch, servers)
    ORDER.clear()
    push(pool, updates())
    for server in servers:
        assert server.log == ["open", "update", "update", "finish", "resume"]
        assert server.state["a"].tolist() == [1.0, 3.0, 0.0, 2.0] and server.state["b"].tolist() == [0.0, 3.0]
    assert [kind for kind, _ in ORDER] == ["finish", "finish", "resume", "resume"]
    assert {t for s in servers for t in s.threads} == {threading.get_ident()}, "one thread launches every broadcast"
    assert pool.sparse_generation == 0


def test_a_push_that_sends_nothing_pauses_nothing_but_refuses_a_restarted_server(monkeypatch):
    servers = [Server()]
    pool = sparse_pool(monkeypatch, servers)
    push(pool, [])
    assert servers[0].log == ["identity"]
    servers[0].restarted = True
    with pytest.raises(RuntimeError, match="identity check"):
        push(pool, [])
    assert servers[0].log[-1] == "abort" and pool.sparse_generation == 1


def test_a_failed_server_aborts_every_server_resumes_none_and_moves_the_generation(monkeypatch):
    good, bad = Server("http://good"), Server("http://bad", fail_declare=True)
    pool = sparse_pool(monkeypatch, [good, bad])
    with pytest.raises(RuntimeError, match="engine died"):
        push(pool, updates())
    assert good.log[-1] == "abort" and bad.log[-1] == "abort"
    assert "resume" not in good.log and "finish" not in good.log
    assert pool.sparse_generation == 1


@pytest.mark.parametrize("where", ["declare", "enqueue"])
def test_a_second_server_failing_locally_aborts_every_transport_joins_the_first_declare_and_resumes_none(
    monkeypatch, where
):
    first, second = Server("http://s0"), Server("http://s1")
    pool = sparse_pool(monkeypatch, [first, second])
    setattr(second, f"raise_on_{where}", True)
    with pytest.raises(RuntimeError, match="refused locally" if where == "declare" else "launch failed"):
        push(pool, updates())
    for server in (first, second):
        assert "abort transport" in server.log and server.log[-1] == "abort"
        assert "resume" not in server.log and "finish" not in server.log
    assert first.joined == 1, "the first server's declare is joined, not lost"


def test_a_server_marked_restarted_or_unusable_is_refused_before_any_pause(monkeypatch):
    servers = [Server("http://s0"), Server("http://s1")]
    pool = sparse_pool(monkeypatch, servers)
    pool.mark_servers_restarted(["http://s1"])
    with pytest.raises(RuntimeError, match="marked restarted"):
        push(pool, updates())
    assert "open" not in servers[0].log


def test_a_reconnect_or_a_close_moves_the_generation(monkeypatch):
    servers = [Server()]
    pool = sparse_pool(monkeypatch, servers)
    monkeypatch.undo()
    monkeypatch.setattr(pool, "_connect_client", lambda index, device: Server())
    pool._reconnect(0, peer_gone=True)
    assert pool.sparse_generation == 1 and servers[0].log[-1] == "dropped"
    pool.close_communicator()
    assert pool.sparse_generation == 2


def test_a_sparse_pool_takes_no_dense_parameter(monkeypatch):
    pool = sparse_pool(monkeypatch, [Server()])
    with pytest.raises(RuntimeError, match="sparse_session"):
        pool.update_named_param("w", torch.zeros(2))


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
