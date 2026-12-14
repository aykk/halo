"""Weight-sync clients for several rollout servers, replicas of one policy, kept in step: they share one snapshot
per parameter and one chunk decision, and either each form a group of their own or all form one."""

import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from functools import partial
from typing import Any

import torch

from halo.env import weight_sync_sparse
from halo.weight_sync.chunking import WEIGHT_SYNC_CHUNK_BYTES, resolve_sync_device, snapshot_to_sync_device
from halo.weight_sync.clients.base import WeightSyncClientBase
from halo.weight_sync.clients.server_calls import map_concurrently
from halo.weight_sync.group import WeightSyncGroup
from halo.weight_sync.group_eligibility import ServerReading, resolve_sync_topology
from halo.weight_sync.group_layout import (
    SyncTopologySetting,
    resolve_group_host,
    resolve_node_label,
    validate_sync_topology,
)
from halo.weight_sync.staging import ChunkStager
from halo.weight_sync.transport.bounded_waits import CHUNK_SYNC_TIMEOUT_S
from halo.weight_sync.transport.rendezvous import is_local_address
from halo.weight_sync.update_stream import UpdateStream

logger = logging.getLogger(__name__)
# How often a sparse push checks its broadcasts' landing and its declares.
_SPARSE_POLL_S = 0.0005
# How long a failed sparse update waits for its declares and its stream before raising the original failure.
SPARSE_UNWIND_GRACE_S = 30.0


class WeightSyncPool:
    """One weight-sync client per rollout server, each with its own NCCL group and trainer-side group port, or with
    ``single_group`` one group over every server, which sends each chunk once. Either way each chunk is staged once,
    and every client broadcasts from that one buffer."""

    def __init__(
        self,
        server_configs: list[dict[str, Any]],
        *,
        connection_timeout: float,
        client_cls: type[WeightSyncClientBase],
        base_group_port: int,
        topology: SyncTopologySetting = "per_server",
    ):
        """``server_configs``: one ``{"url", "group_port", "group_host", "node"}`` dict per server, ``url`` required. A
        server without its own ``group_port`` takes ``base_group_port + index``, or a kernel-assigned port at base 0.
        Under ``single_group`` the one group binds ``base_group_port`` and ``group_port`` is refused. ``auto``
        settles at :meth:`init_communicator`, once the servers have been read."""
        self.server_configs = server_configs
        self.connection_timeout = connection_timeout
        self.base_group_port = base_group_port
        # One client per server, or under ``single_group`` the one group.
        self._clients: list[UpdateStream] = []
        self._initialized = False
        self._device: torch.device | None = None
        self._co_load_module_names: tuple[str, ...] | None = None
        # Only the pool knows when every server is done with a snapshot.
        self._buffered_bytes = 0
        # The one staging every client of a ``per_server`` pool broadcasts from.
        self._stager: ChunkStager = client_cls.CHUNK_STAGER()
        # NCCL groups cannot form concurrently, so reconnects from parallel flush threads take turns.
        self._reconnect_lock = threading.Lock()
        # Servers known to have restarted whose client still holds the old peer's communicator.
        self._restarted_urls: set[str] = set()
        self._client_cls = client_cls
        # HALO_WEIGHT_SYNC_SPARSE: pushes go as changes against what every server acknowledged, staged on every training
        # rank (halo/trainers/grpo/rollout/sparse_push.py) and sent through sparse_session().
        self._sparse = weight_sync_sparse()
        if self._sparse:
            if not client_cls.SPARSE_WIRE:
                raise ValueError(
                    f"HALO_WEIGHT_SYNC_SPARSE=1, but the {client_cls.BACKEND_NAME} client has no sparse wire."
                )
            if topology == "single_group":
                raise ValueError(
                    "HALO_WEIGHT_SYNC_SPARSE=1 pushes per server; set rollout_sync_topology to per_server."
                )
        # Bumped whenever a server may no longer hold the weights the trainer acknowledged (a failed or aborted push, a
        # reconnect, a close): the trainer's ranks forget their acknowledged copies when it moves, and rebase.
        self.sparse_generation = 0
        # Unique to this pool: acknowledged copies made through another pool never count here.
        self.sparse_token = uuid.uuid4().hex
        self._sparse_stream: torch.cuda.Stream | None = None
        # Fences of failed sparse updates whose stream never drained, kept so nothing they read is freed.
        self._sparse_parked: list = []
        # The last sparse push's sizes, phase seconds and sync-GPU memory, for the caller's logs.
        self.last_sparse_stats: dict[str, Any] | None = None
        validate_sync_topology(topology, server_configs)
        self._group_host = resolve_group_host(server_configs) if topology == "single_group" else None
        self._topology: SyncTopologySetting = topology

        # Kernel-assigned ports never collide.
        if topology == "per_server":
            self._reject_duplicate_group_ports()
        logger.info(f"WeightSyncPool created for {len(server_configs)} servers: {[c['url'] for c in server_configs]}")

    def init_communicator(self, device: torch.device | str | int) -> None:
        """Form one NCCL group per server, in turn, on the trainer's GPU ``device``; a failure closes the clients
        already connected and raises with the server's error."""
        if self._initialized:
            logger.warning("WeightSyncPool already initialized, skipping")
            return

        device = resolve_sync_device(device)
        if self._sparse and self._topology == "auto":
            # A sparse push goes per server, and auto would settle into one group where it can.
            logger.info("Weight-sync topology per_server: HALO_WEIGHT_SYNC_SPARSE=1 pushes per server")
            self._topology = "per_server"
            self._reject_duplicate_group_ports()
        probed = self._settle_auto_topology() if self._topology == "auto" else None
        if self._topology == "single_group":
            self._init_group(device, probed)
            return

        for i, config in enumerate(self.server_configs):
            url = config["url"]
            port = self._group_port(i)
            logger.info(
                f"Initializing {self._client_cls.BACKEND_NAME} weight-sync client "
                f"{i + 1}/{len(self.server_configs)}: {url} (port {port}, device {device})"
            )
            started = time.monotonic()
            try:
                client = self._connect_client(i, device)
            except Exception as e:
                # Else the already-initialized clients hold their TCPStore listeners until atexit.
                self.close_communicator()
                raise RuntimeError(
                    f"{self._client_cls.BACKEND_NAME} weight-sync client {i + 1}/{len(self.server_configs)} "
                    f"for {url} (group_port {port}) failed to initialize: {type(e).__name__}: {e}"
                ) from e
            self._clients.append(client)
            logger.info(f"  Connected to {url} in {time.monotonic() - started:.1f} s")

        self._device = device
        self._initialized = True
        logger.info(f"WeightSyncPool initialized: {len(self._clients)} clients connected")

    @property
    def scoring_client(self) -> WeightSyncClientBase:
        """The first server's client (a group's leader): replicas of one policy answer a probe alike."""
        if not self._clients:
            raise RuntimeError("WeightSyncPool has no connected client to score on. Call init_communicator() first.")
        group = self.group
        return self._clients[0] if group is None else group.leader

    def scope_co_load_groups(self, module_names: Iterable[str]) -> None:
        """Narrow every client's co-load groups to the pushed model, rebuilt clients included."""
        self._co_load_module_names = tuple(module_names)
        for client in self._clients:
            client.scope_co_load_groups(self._co_load_module_names)

    def mark_servers_restarted(self, urls: Iterable[str]) -> None:
        """Record servers known to have restarted whose clients are not replaced yet: :meth:`reconnect_servers`
        replaces them, and a close releases them without contacting the old peer. A single group re-forms itself at
        its next update, so it records nothing."""
        if self._topology != "single_group":
            self._restarted_urls.update(urls)

    def reconnect_servers(self, urls: Iterable[str] = ()) -> None:
        """Replace the client of each server in ``urls`` and of each one marked restarted with one on a fresh group;
        the replacements serve base weights until a full push."""
        if self._topology == "single_group":
            return
        with self._reconnect_lock:
            restarted = self._restarted_urls | set(urls)
            self._restarted_urls.clear()
            for index, config in enumerate(self.server_configs):
                if config["url"] in restarted:
                    self._reconnect(index, peer_gone=True)

    def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
        """Buffer one shared snapshot in every client, sending the pending chunk to every server first when it would
        overflow, as a snapshot may go only once every server sent it."""
        if not self._initialized:
            raise RuntimeError("WeightSyncPool not initialized. Call init_communicator() first.")
        if not self._clients:
            return
        if self._sparse:
            raise RuntimeError(
                "HALO_WEIGHT_SYNC_SPARSE=1: a push stages on every training rank and goes through sparse_session(); "
                "this pool takes no dense parameter."
            )
        snapshot = snapshot_to_sync_device(
            name,
            weights,
            device=self._device,
            buffered_bytes=self._buffered_bytes,
            budget=WEIGHT_SYNC_CHUNK_BYTES,
            flush=self._flush_chunk_to_every_server,
            owned=owned,
        )
        for client in self._clients:
            client.buffer_param(name, snapshot)
        self._buffered_bytes += snapshot.nbytes

    def finish_weight_update(self) -> None:
        """Send the tail chunk to every server and close their updates; no-op if nothing was buffered. The fan-out
        shares the forwarding rank's GPU and NICs, so it costs the sum of the pushes, not the slowest one."""
        if not self._initialized or not self._clients:
            return
        if self._sparse:
            return  # nothing is buffered: a sparse push closes through its session
        try:
            self._run_on_every_client(lambda index: self._clients[index].finish_weight_update(), "final flush")
        finally:
            self._stager.release()
        self._buffered_bytes = 0

    def sparse_session(self) -> "SparsePushSession":
        """One sparse push to every server, update by update (forwarding rank only)."""
        if not self._sparse:
            raise RuntimeError("sparse_session() needs HALO_WEIGHT_SYNC_SPARSE=1 when the pool is built.")
        if not self._initialized or not self._clients:
            raise RuntimeError("WeightSyncPool not initialized. Call init_communicator() first.")
        return SparsePushSession(self)

    def _send_sparse(self, update: list) -> None:
        device = self._device
        cuda = device is not None and device.type == "cuda"
        if cuda:
            # Staged on any stream, rebase ranges made just now: landed before any broadcast reads them.
            torch.cuda.synchronize(device)
            if self._sparse_stream is None:
                self._sparse_stream = torch.cuda.Stream(device)
        calls: list = []
        landed = None
        try:
            for client in self._clients:
                calls.append(client.declare_sparse_update(update))
            if cuda:
                stream = self._sparse_stream
                for patch in update:
                    # Read on the side stream: the allocator must not hand their memory out before that finishes.
                    patch.indices.record_stream(stream)
                    patch.values.record_stream(stream)
                with torch.cuda.stream(stream):
                    try:
                        for client in self._clients:
                            client.enqueue_sparse_update(update)
                    finally:
                        # A fence even after a partial launch, so the cleanup knows when the stream is done with them.
                        landed = torch.cuda.Event()
                        landed.record(stream)
                self._await_sparse_landing(landed, calls)
            else:
                for client in self._clients:
                    client.enqueue_sparse_update(update)
            errors = []
            for client, call in zip(self._clients, calls, strict=False):
                try:
                    call.wait(timeout=CHUNK_SYNC_TIMEOUT_S)
                except Exception as e:
                    errors.append(f"{client.base_url}: {type(e).__name__}: {e}")
            if errors:
                raise RuntimeError(
                    f"Sparse weight update failed on {len(errors)}/{len(calls)} server(s): {'; '.join(errors)}"
                )
        except BaseException:
            self._unwind_sparse_send(calls, landed)
            raise

    def _unwind_sparse_send(self, calls: list, landed) -> None:
        """After a failed update: abort every transport an update reached (a broadcast or a receive may be parked), then
        give every started declare and the stream's fence a bounded wait, never raising over the original failure. The
        engines involved stay paused and unusable (the pool's abort marks them), as after a failed chunk."""
        # Once a declare started, any engine may sit in its receive and any launched broadcast may be parked.
        for client in self._clients if calls else []:
            try:
                client.abort_transport()
            except Exception as e:  # noqa: BLE001 - the original failure is the one to report
                logger.warning(f"Could not abort the weight-sync transport of {client.base_url}: {e}")
        for call in calls:
            call.join(SPARSE_UNWIND_GRACE_S)
        if landed is not None:
            deadline = time.monotonic() + SPARSE_UNWIND_GRACE_S
            while not landed.query() and time.monotonic() < deadline:
                time.sleep(_SPARSE_POLL_S)
            if not landed.query():
                logger.error("The sparse broadcast stream did not drain after the aborts; its patches stay referenced")
                self._sparse_parked.append(landed)

    def _await_sparse_landing(self, landed, calls: list) -> None:
        """Wait for every broadcast of the update to land. A declare that failed means that engine never receives, so its
        parked broadcast would hold the stream: its communicator is aborted, which frees the stream for the others."""
        deadline = time.monotonic() + CHUNK_SYNC_TIMEOUT_S
        aborted: list[str] = []
        while not landed.query():
            for client, call in zip(self._clients, calls, strict=True):
                if call.error is not None and client.base_url not in aborted:
                    client.abort_transport()
                    aborted.append(client.base_url)
            if time.monotonic() > deadline:
                for client in self._clients:
                    client.abort_transport()
                raise TimeoutError(f"Sparse weight broadcast still in flight after {CHUNK_SYNC_TIMEOUT_S:.0f}s")
            time.sleep(_SPARSE_POLL_S)
        if aborted:
            raise RuntimeError(
                f"Sparse update refused before its broadcast by {aborted}; their communicators are aborted"
            )

    def _on_every_sparse_client(self, operation: Callable[[Any], None], what: str) -> None:
        """``operation`` (HTTP only) on every client concurrently, one aggregated failure, no reconnect or replay: a
        replacement's server would not hold the acknowledged weights a sparse push applies against."""

        def attempt(client) -> str | None:
            try:
                operation(client)
                return None
            except Exception as e:
                return f"{client.base_url}: {type(e).__name__}: {e}"

        errors = [e for e in map_concurrently(attempt, self._clients) if e is not None]
        if errors:
            raise RuntimeError(
                f"Weight sync ({what}) failed for {len(errors)}/{len(self._clients)} {self._client_cls.BACKEND_NAME} "
                f"server(s) — continuing would train on stale-policy rollouts. Failures: {'; '.join(errors)}"
            )

    def _reject_unservable_clients(self) -> None:
        restarted = [c["url"] for i, c in enumerate(self.server_configs) if self._is_marked_restarted(i)]
        unusable = [client.base_url for client in self._clients if client._unusable_reason is not None]
        if restarted or unusable:
            raise RuntimeError(
                f"Sparse weight push refused: servers marked restarted {restarted} or left unusable {unusable} do not "
                f"hold the acknowledged weights; reconnect them (the next push then rebases) first."
            )

    def abort_weight_update(self) -> None:
        """Close the open update on every server after a failed sync; never raises."""
        if self._sparse:
            # A server may hold part of the push: the trainer must rebase.
            self.sparse_generation += 1
        for index, client in enumerate(self._clients):
            if self._is_marked_restarted(index):
                client.close_communicator_of_restarted_server()
            else:
                client.abort_weight_update()
        self._stager.release()
        self._buffered_bytes = 0

    def close_communicator(self) -> None:
        """Close every client; one marked restarted is released without contacting its old peer, which is gone."""
        # A pool initialized again may face servers that never held the acknowledged weights.
        self.sparse_generation += 1
        self._sparse_stream = None
        for index, client in enumerate(self._clients):
            try:
                if self._is_marked_restarted(index):
                    client.close_communicator_of_restarted_server()
                else:
                    client.close_communicator()
            except Exception as e:
                logger.warning(f"Error closing client: {e}")

        self._restarted_urls.clear()
        self._stager.release()
        self._clients = []
        self._initialized = False
        logger.info("WeightSyncPool closed all connections")

    def _is_marked_restarted(self, index: int) -> bool:
        return self._topology != "single_group" and self.server_configs[index]["url"] in self._restarted_urls

    @property
    def group(self) -> WeightSyncGroup | None:
        """The one group over every server, ``None`` under ``per_server`` or before formation."""
        return next((client for client in self._clients if isinstance(client, WeightSyncGroup)), None)

    def _build_group_clients(self) -> list[WeightSyncClientBase]:
        return [
            self._client_cls(
                base_url=config["url"], connection_timeout=self.connection_timeout, group_host=self._group_host
            )
            for config in self.server_configs
        ]

    def _settle_auto_topology(self) -> list[WeightSyncClientBase] | None:
        """Resolve ``auto`` once, from what the servers report, and log the verdict. Returns the clients built to read
        them when the answer is ``single_group``, for the group to adopt."""
        servers = self.server_configs
        clients: list[WeightSyncClientBase] = []
        try:
            validate_sync_topology("single_group", servers)
        except ValueError as refusal:
            topology, why = "per_server", str(refusal)
        else:
            if len(servers) > 1:
                self._group_host = resolve_group_host(servers)
                clients = self._build_group_clients()
            topology, why = resolve_sync_topology("auto", self._read_servers(clients), self._group_host)
        logger.info(f"Weight-sync topology {topology}: {why}")
        self._topology = topology
        if topology == "single_group":
            return clients
        for client in clients:
            client.close_http_session()
        self._group_host = None
        self._reject_duplicate_group_ports()
        return None

    def _read_servers(self, clients: list[WeightSyncClientBase]) -> list[ServerReading]:
        """Every client's answers for the group, concurrently and in server order; a server that fails to answer reads
        as unread, which keeps ``auto`` per server and leaves the refusal to the connect."""
        return map_concurrently(self._read_server, clients, self.server_configs)

    @staticmethod
    def _read_server(client: WeightSyncClientBase, config: dict[str, Any]) -> ServerReading:
        try:
            model, flags = client.served_model_id(), client.read_server_flags()
        except Exception as e:  # any failure to answer keeps the verdict per server
            logger.warning(f"Could not read {client.base_url} for the sync topology: {type(e).__name__}: {e}")
            model, flags = None, None
        return ServerReading(
            url=client.base_url,
            node=resolve_node_label(config),
            host=client.host,
            is_local=is_local_address(client.host),
            model=model,
            flags=flags,
            pipeline_stages=(flags.pipeline_stages if flags else None) or 1,
        )

    def _reject_duplicate_group_ports(self) -> None:
        effective_ports = [self._group_port(i) for i in range(len(self.server_configs))]
        fixed_ports = [port for port in effective_ports if port]
        if len(set(fixed_ports)) != len(fixed_ports):
            raise ValueError(
                f"Duplicate weight-sync group_port across servers: {effective_ports}. Each server "
                f"needs a UNIQUE group_port — it is bound on the trainer host (one listener "
                f"per server), so distinct {self._client_cls.BACKEND_NAME} hosts do NOT make a shared "
                f"port safe. URLs: {[c['url'] for c in self.server_configs]}"
            )

    def _init_group(self, device: torch.device, clients: list[WeightSyncClientBase] | None = None) -> None:
        """Form the one group over ``clients`` (built here unless read already); a failed formation leaves nothing held
        and raises with the cause."""
        clients = clients or self._build_group_clients()
        group = WeightSyncGroup(
            clients,
            nodes=[resolve_node_label(config) for config in self.server_configs],
            group_port=self.base_group_port,
            group_host=self._group_host,
        )
        try:
            group.init_communicator(device)
        except Exception as e:
            raise RuntimeError(
                f"{self._client_cls.BACKEND_NAME} weight-sync group over {len(clients)} servers failed to form "
                f"(group port {self.base_group_port}): {type(e).__name__}: {e}"
            ) from e
        self._clients = [group]
        if self._co_load_module_names is not None:
            group.scope_co_load_groups(self._co_load_module_names)
        self._device = device
        self._initialized = True
        logger.info(f"WeightSyncPool initialized: one group over {len(clients)} servers")

    def _group_port(self, index: int) -> int:
        config = self.server_configs[index]
        if "group_port" in config:
            return config["group_port"]
        return self.base_group_port + index if self.base_group_port else 0

    def _connect_client(self, index: int, device: torch.device) -> WeightSyncClientBase:
        config = self.server_configs[index]
        client = self._client_cls(
            base_url=config["url"],
            group_port=self._group_port(index),
            connection_timeout=self.connection_timeout,
            group_host=config.get("group_host"),
        )
        client.share_stager(self._stager)
        client.init_communicator(device=device)
        self._check_transfer_backend(client)
        if self._co_load_module_names is not None:
            client.scope_co_load_groups(self._co_load_module_names)
        return client

    def _check_transfer_backend(self, client: WeightSyncClientBase) -> None:
        """A sparse pool needs servers on a sparse backend (a dense pool's first declare already fails loudly on a sparse
        server, so it costs no extra request); a server that does not report its backend is let through, and a mismatch
        then fails at the first declare."""
        if not self._sparse:
            return
        reported = client.weight_transfer_backend()
        if reported is None:
            logger.warning(f"{client.base_url} does not report its weight-transfer backend; it goes unchecked")
            return
        if not reported.startswith("sparse"):
            client.close_communicator()
            raise RuntimeError(
                f"{client.base_url} serves the {reported!r} weight-transfer backend; HALO_WEIGHT_SYNC_SPARSE=1 needs a "
                'server started with --weight-transfer-config \'{"backend":"sparse_nccl"}\'.'
            )

    def _flush_chunk_to_every_server(self) -> None:
        self._run_on_every_client(lambda index: self._clients[index].flush_chunk(), "chunk flush")
        # Every client holds the same snapshots, so what one kept back for a co-load partner they all did.
        self._buffered_bytes = max((client.buffered_bytes for client in self._clients), default=0)

    def _run_on_every_client(self, operation: Callable[[int], None], what: str) -> None:
        """Run ``operation(index)`` on every client concurrently, raising one aggregated failure. Indexed, so a
        retry reaches the client a reconnect swapped in. A group recovers itself, and its failure is final."""
        if self._topology == "single_group":
            try:
                operation(0)
            except Exception:
                self._clients[0].drain_param_buffer()
                raise
            return
        run = partial(self._with_recovery, operation, what)
        outcomes = [run(0)] if len(self._clients) == 1 else map_concurrently(run, range(len(self._clients)))
        errors = [e for e in outcomes if e is not None]
        if errors:
            raise RuntimeError(
                f"Weight sync ({what}) failed for {len(errors)}/{len(self._clients)} "
                f"{self._client_cls.BACKEND_NAME} server(s) — "
                f"continuing would train on stale-policy rollouts. Failures: {'; '.join(errors)}"
            )

    def _with_recovery(self, operation: Callable[[int], None], what: str, index: int) -> str | None:
        """Run one client's step, reconnecting and retrying once where nothing of the sync landed yet; ``None`` on
        success, else the error for the aggregated raise."""
        client = self._clients[index]
        url = self.server_configs[index]["url"]
        try:
            operation(index)
            return None
        except Exception as e:
            first_error = e
        if self._sparse:
            # A replacement client serves whatever its server holds, not the acknowledged weights a sparse push assumes.
            client.drain_param_buffer()
            return (
                f"{url}: {first_error} (not retried: a sparse push applies only to the weights acknowledged before it)"
            )
        if not client.can_replay_sync:
            client.drain_param_buffer()
            return (
                f"{url}: {first_error} (not retried: this sync was already streaming, so the engine "
                f"holds part of the new weights and the trainer no longer has the rest to re-send — "
                f"restart that server before serving again)"
            )
        logger.error(f"Weight-sync {what} failed for {url}: {first_error}; attempting one reconnect")
        try:
            with self._reconnect_lock:
                self._reconnect(index)
            operation(index)
            logger.warning(f"Weight sync to {url} recovered after reconnect")
            return None
        except Exception as retry_error:
            # The pool entry holds the snapshots: the original after a failed reconnect, else the replacement.
            self._clients[index].drain_param_buffer()
            return f"{url}: {first_error} (reconnect retry failed: {retry_error})"

    def _reconnect(self, index: int, *, peer_gone: bool = False) -> None:
        """Replace server ``index``'s client, carrying its buffer over; the replacement serves base weights until the
        re-flush. The old client closes first, lifting its failed sync's pause and freeing the group port; with
        ``peer_gone`` (a server known to have restarted) it is dropped without contacting the old peer."""
        url = self.server_configs[index]["url"]
        old = self._clients[index]
        logger.warning(
            f"Reconnecting weight-sync client for {url} on group_port {self._group_port(index)}; "
            f"full re-sync required before rollouts"
        )
        buffered = old.drain_param_buffer()
        # The replacement's server holds base weights, or whatever a failed push left: a sparse push must rebase.
        self.sparse_generation += 1
        try:
            if peer_gone:
                old.close_communicator_of_restarted_server()
            else:
                old.close_communicator()
        except Exception as e:  # the old client is already dead; never mask the rebuild
            logger.warning(f"Error closing stale client for {url}: {e}")
        client = self._connect_client(index, self._device)
        for name, snapshot in buffered:
            client.buffer_param(name, snapshot)
        self._clients[index] = client


class SparsePushSession:
    """One sparse push to every server of a pool, opened by the first update (forwarding rank only).

    ``send`` pauses and opens every server's update session at the first update (HTTP, concurrently), then starts every
    declare and launches every server's broadcasts from this one thread on one stream (NCCL is not safe from several
    threads on one device; server A applies while B receives). ``finish`` closes every session before resuming any; a
    push that sent nothing pauses nothing, but every server must still be the launch that acknowledged the weights.
    After any failure call ``abort``: it leaves a server that may hold part of the push paused and unusable, as after a
    failed chunk, and moves the pool's ``sparse_generation``, so the trainer rebases."""

    def __init__(self, pool: WeightSyncPool):
        self._pool = pool
        self._opened = False
        self.stats: dict[str, Any] = {"updates": 0, "open_s": 0.0, "send_s": 0.0, "close_s": 0.0, "resume_s": 0.0}

    def send(self, update: list) -> None:
        pool = self._pool
        if not self._opened:
            started = time.monotonic()
            pool._reject_unservable_clients()
            pool._on_every_sparse_client(lambda client: client.open_sparse_update(), "sparse open")
            self._opened = True
            self.stats["open_s"] = round(time.monotonic() - started, 4)
        started = time.monotonic()
        pool._send_sparse(update)
        self.stats["updates"] += 1
        self.stats["send_s"] = round(self.stats["send_s"] + time.monotonic() - started, 4)

    def finish(self) -> None:
        pool = self._pool
        if not self._opened:
            pool._reject_unservable_clients()
            pool._on_every_sparse_client(lambda client: client.verify_engine_identity(), "identity check")
            return
        started = time.monotonic()
        pool._on_every_sparse_client(lambda client: client.finish_sparse_session(), "sparse session close")
        self.stats["close_s"] = round(time.monotonic() - started, 4)
        started = time.monotonic()
        pool._on_every_sparse_client(lambda client: client.resume_sparse(), "sparse resume")
        self.stats["resume_s"] = round(time.monotonic() - started, 4)

    def abort(self) -> None:
        """Never raises."""
        self._pool.abort_weight_update()
