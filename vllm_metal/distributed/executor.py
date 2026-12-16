# SPDX-License-Identifier: Apache-2.0
"""Persistent TCP_NODELAY distributed executor driving remote Mac TP ranks.

Rank 0 runs inside the vLLM EngineCore process using ``WorkerWrapperBase`` for
local Metal execution and dispatches RPCs over persistent Thunderbolt 5 TCP
connections to remote workers (``rank >= 1``) running in headless mode via
``python -m vllm_metal.distributed.executor --rank 1``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import select
import socket
import struct
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from multiprocessing import Lock
from typing import Any

import cloudpickle
from vllm.utils.network_utils import get_ip
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.executor.abstract import Executor
from vllm.v1.outputs import AsyncModelRunnerOutput, DraftTokenIds, ModelRunnerOutput
from vllm.v1.serial_utils import run_method
from vllm.v1.worker.worker_base import WorkerWrapperBase

import vllm_metal.envs as envs

logger = logging.getLogger(__name__)

_LEN_STRUCT = struct.Struct("!Q")
_HOT_ACK_METHODS = frozenset(("execute_model", "sample_tokens"))


def _dumps_rpc(obj: Any, *, force_cloudpickle: bool = False) -> bytes:
    if not force_cloudpickle:
        try:
            return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        except (pickle.PicklingError, TypeError, AttributeError):
            pass
    return cloudpickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)


def _tune_socket(sock: socket.socket) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)


def _send_frame(sock: socket.socket, payload: bytes) -> None:
    header = _LEN_STRUCT.pack(len(payload))
    sock.sendall(header + payload)


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    if size == 0:
        return b""
    buf = bytearray(size)
    view = memoryview(buf)
    received = 0
    while received < size:
        n = sock.recv_into(view[received:], size - received)
        if n == 0:
            raise EOFError("Peer closed MacRDMAExecutor RPC socket")
        received += n
    return bytes(buf)


def _recv_frame(sock: socket.socket) -> bytes:
    header = _recv_exact(sock, _LEN_STRUCT.size)
    (length,) = _LEN_STRUCT.unpack(header)
    return _recv_exact(sock, length)


def _socket_readable(sock: socket.socket) -> bool:
    try:
        rlist, _, _ = select.select([sock], [], [], 0.0)
        return bool(rlist)
    except OSError:
        return True


def _sanitize_remote_kwargs(
    method: str | Callable, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Strip unpicklable local multiprocessing locks before sending RPCs."""
    if method != "init_worker" or "all_kwargs" not in kwargs:
        return args, kwargs
    sanitized_all = []
    for item in kwargs["all_kwargs"]:
        copy = dict(item)
        copy["shared_worker_lock"] = None
        sanitized_all.append(copy)
    new_kwargs = dict(kwargs)
    new_kwargs["all_kwargs"] = sanitized_all
    return args, new_kwargs


class _MacTPFuture(Future):
    """FIFO-ordered Future synchronizing local rank-0 output and remote ACKs."""

    def __init__(
        self,
        futures_queue: deque[_MacTPFuture],
        local_result: Any,
        remote_sockets: list[socket.socket],
        single_value: bool,
        ack_only: bool,
        lock: threading.Lock,
        prior_future: _MacTPFuture | None = None,
    ) -> None:
        super().__init__()
        self._futures_queue = futures_queue
        self._local_result = local_result
        self._remote_sockets = remote_sockets
        self._single_value = single_value
        self._ack_only = ack_only
        self._lock = lock
        self._prior_future = prior_future
        self._futures_queue.appendleft(self)

    def poll(self) -> bool:
        with self._lock:
            while not self.done():
                head = self._futures_queue[-1]
                if not head._responses_ready():
                    return False
                self._futures_queue.pop()
                head._collect()
            return True

    def result(self, timeout: float | None = None) -> Any:
        if timeout is not None:
            raise RuntimeError("timeout is not supported on _MacTPFuture")
        with self._lock:
            while not self.done():
                head = self._futures_queue.pop()
                head._collect()
        if self._prior_future is not None:
            self._prior_future.result()
        return super().result()

    def _responses_ready(self) -> bool:
        if isinstance(self._local_result, AsyncModelRunnerOutput):
            # Let collect resolve AsyncModelRunnerOutput once peers have replied.
            return all(_socket_readable(s) for s in self._remote_sockets)
        return all(_socket_readable(s) for s in self._remote_sockets)

    def _collect(self) -> None:
        if self.done():
            return
        local_err: BaseException | None = None
        remote_err: BaseException | None = None
        remote_values: list[Any] = []

        if isinstance(self._local_result, BaseException):
            local_err = self._local_result
        elif isinstance(self._local_result, AsyncModelRunnerOutput):
            try:
                local_val = self._local_result.get_output()
            except BaseException as exc:
                local_err = exc
                local_val = None
        else:
            local_val = self._local_result

        # Always drain remote response frames in FIFO order even on local error
        # so subsequent RPCs never desynchronize on the TCP stream.
        for sock in self._remote_sockets:
            try:
                frame = _recv_frame(sock)
                if not frame:
                    raise EOFError("Empty RPC reply frame from remote Mac worker")
                status = frame[0]
                if status == 1:
                    if not self._ack_only:
                        remote_values.append(cloudpickle.loads(frame[1:]))
                    else:
                        remote_values.append(None)
                else:
                    exc = cloudpickle.loads(frame[1:])
                    if remote_err is None:
                        remote_err = (
                            exc
                            if isinstance(exc, BaseException)
                            else RuntimeError(str(exc))
                        )
            except BaseException as exc:
                if remote_err is None:
                    remote_err = exc

        if local_err is not None:
            self.set_exception(local_err)
        elif remote_err is not None:
            self.set_exception(remote_err)
        elif self._single_value:
            self.set_result(local_val)
        else:
            self.set_result([local_val, *remote_values])


class MacRDMAExecutor(Executor):
    """Low-latency TP=2 executor binding rank 0 locally and rank 1 over TB5."""

    uses_ray: bool = False
    supports_pp: bool = False

    def _init_executor(self) -> None:
        tp_size = self.parallel_config.tensor_parallel_size
        pp_size = self.parallel_config.pipeline_parallel_size
        if pp_size != 1:
            raise NotImplementedError(
                f"MacRDMAExecutor does not support pipeline parallelism (pp={pp_size})."
            )
        if tp_size < 2:
            raise ValueError(
                f"MacRDMAExecutor requires tensor_parallel_size >= 2, got {tp_size}."
            )

        self._world_size = tp_size
        self._futures_queue: deque[_MacTPFuture] = deque()
        self._pending_exec_future: _MacTPFuture | None = None
        self._queue_lock = threading.Lock()
        self._defer_sample_ack = os.environ.get("VLLM_METAL_TP_DEFER_SAMPLE_ACK", "1") != "0"
        self._worker_sockets: dict[int, socket.socket] = {}
        self._listen_sock: socket.socket | None = None
        self.driver_worker: WorkerWrapperBase | None = None

        gloo_iface = envs.VLLM_METAL_TP_GLOO_IFACE
        if gloo_iface:
            os.environ.setdefault("GLOO_SOCKET_IFNAME", gloo_iface)

        bind_host = envs.VLLM_METAL_TP_RPC_BIND
        rpc_port = envs.VLLM_METAL_TP_RPC_PORT
        rpc_host = envs.VLLM_METAL_TP_RPC_HOST
        gloo_port = envs.VLLM_METAL_TP_GLOO_PORT
        connect_timeout = float(envs.VLLM_METAL_TP_CONNECT_TIMEOUT)

        # Ensure rank 0 and remote ranks agree on gloo bootstrap host.
        master_host = rpc_host or get_ip()
        distributed_init_method = f"tcp://{master_host}:{gloo_port}"

        listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        _tune_socket(listen_sock)
        listen_sock.bind((bind_host, rpc_port))
        listen_sock.listen(tp_size)
        listen_sock.settimeout(connect_timeout)
        self._listen_sock = listen_sock

        try:
            logger.info(
                "MacRDMAExecutor waiting for %d remote TP worker(s) on %s:%d",
                tp_size - 1,
                bind_host,
                rpc_port,
            )
            while len(self._worker_sockets) < tp_size - 1:
                conn, addr = listen_sock.accept()
                _tune_socket(conn)
                conn.settimeout(None)
                handshake = json.loads(_recv_frame(conn).decode("utf-8"))
                remote_rank = int(handshake["rank"])
                if not (1 <= remote_rank < tp_size):
                    conn.close()
                    raise RuntimeError(
                        f"Unexpected remote worker rank {remote_rank} (world_size={tp_size})"
                    )
                if remote_rank in self._worker_sockets:
                    conn.close()
                    raise RuntimeError(
                        f"Duplicate remote worker rank {remote_rank} from {addr}"
                    )
                self._worker_sockets[remote_rank] = conn
                logger.info(
                    "Accepted remote TP worker rank=%d from %s (pid=%s host=%s)",
                    remote_rank,
                    addr,
                    handshake.get("pid"),
                    handshake.get("hostname"),
                )

            self._ordered_socks = [
                self._worker_sockets[r] for r in range(1, tp_size)
            ]

            self.driver_worker = WorkerWrapperBase(rpc_rank=0)
            shared_lock = Lock()
            all_kwargs = [
                dict(
                    vllm_config=self.vllm_config,
                    local_rank=0,
                    rank=rank,
                    distributed_init_method=distributed_init_method,
                    is_driver_worker=(rank == 0),
                    shared_worker_lock=shared_lock if rank == 0 else None,
                )
                for rank in range(tp_size)
            ]

            self.collective_rpc("init_worker", kwargs={"all_kwargs": all_kwargs})
            self.collective_rpc("init_device")
            self.collective_rpc("load_model")
            from vllm.platforms import current_platform

            current_platform.update_block_size_for_backend(self.vllm_config)
        except BaseException:
            self.shutdown()
            raise

    def _drain_pending_exec(self) -> None:
        pending = getattr(self, "_pending_exec_future", None)
        if pending is not None:
            self._pending_exec_future = None
            pending.result()

    def collective_rpc(  # type: ignore[override]
        self,
        method: str | Callable,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
        single_value: bool = False,
    ) -> Any:
        if method != "sample_tokens":
            self._drain_pending_exec()
        if kwargs is None:
            kwargs = {}
        assert self.driver_worker is not None

        ack_only = isinstance(method, str) and method in _HOT_ACK_METHODS
        remote_args, remote_kwargs = _sanitize_remote_kwargs(method, args, kwargs)
        payload = _dumps_rpc(
            (ack_only, method, remote_args, remote_kwargs),
            force_cloudpickle=callable(method),
        )

        # Write RPC command to remote workers FIRST so TB5 wire transit overlaps
        # with rank-0 Python/MLX dispatch.
        for sock in self._ordered_socks:
            _send_frame(sock, payload)

        local_result: Any
        try:
            local_result = run_method(self.driver_worker, method, args, kwargs)
        except BaseException as exc:
            local_result = exc

        future = _MacTPFuture(
            futures_queue=self._futures_queue,
            local_result=local_result,
            remote_sockets=self._ordered_socks,
            single_value=single_value,
            ack_only=ack_only,
            lock=self._queue_lock,
        )
        if non_block:
            return future
        return future.result()

    def execute_model(  # type: ignore[override]
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        self._drain_pending_exec()
        output = self.collective_rpc(
            "execute_model",
            args=(scheduler_output,),
            non_block=True,
            single_value=True,
        )
        if isinstance(output._local_result, BaseException):
            output.result()
        if output._local_result is not None:
            if non_block:
                if output.done():
                    output.result()
                return output
            return output.result()
        self._pending_exec_future = output
        if non_block:
            done_fut: Future[ModelRunnerOutput | None] = Future()
            done_fut.set_result(None)
            return done_fut
        return None

    def sample_tokens(  # type: ignore[override]
        self, grammar_output: GrammarOutput | None, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        pending = getattr(self, "_pending_exec_future", None)
        self._pending_exec_future = None
        sample_fut = self.collective_rpc(
            "sample_tokens",
            args=(grammar_output,),
            non_block=True,
            single_value=True,
        )
        if (
            not non_block
            and getattr(self, "_defer_sample_ack", False)
            and not isinstance(
                sample_fut._local_result, (BaseException, AsyncModelRunnerOutput)
            )
        ):
            if pending is not None:
                try:
                    pending.result()
                except BaseException:
                    self._pending_exec_future = sample_fut
                    raise
            self._pending_exec_future = sample_fut
            return sample_fut._local_result
        sample_fut._prior_future = pending
        if non_block:
            return sample_fut
        return sample_fut.result()

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        if not getattr(self, "_defer_sample_ack", False):
            self._drain_pending_exec()
        assert self.driver_worker is not None
        return self.driver_worker.take_draft_token_ids()

    def check_health(self) -> None:
        pending = getattr(self, "_pending_exec_future", None)
        if pending is not None and pending.poll():
            self._drain_pending_exec()
        return

    def shutdown(self) -> None:
        try:
            self._drain_pending_exec()
        except Exception:
            logger.exception("Pending execute_model future failed during shutdown")
        for sock in getattr(self, "_ordered_socks", []):
            try:
                payload = pickle.dumps(
                    (True, "__shutdown__", (), {}),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
                _send_frame(sock, payload)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        self._ordered_socks = []
        self._worker_sockets.clear()
        if getattr(self, "_listen_sock", None) is not None:
            try:
                self._listen_sock.close()
            except OSError:
                pass
            self._listen_sock = None
        if getattr(self, "driver_worker", None) is not None:
            try:
                self.driver_worker.shutdown()
            finally:
                self.driver_worker = None

    @classmethod
    def supports_async_scheduling(cls) -> bool:
        return True


def _connect_with_retry(
    host: str, port: int, timeout_s: float | None = None
) -> socket.socket:
    deadline = None if timeout_s is None else (time.monotonic() + timeout_s)
    while True:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            _tune_socket(sock)
            sock.connect((host, port))
            return sock
        except OSError:
            sock.close()
            if deadline is not None and time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def serve_remote_worker(
    *,
    host: str,
    port: int,
    rank: int,
    once: bool = False,
    connect_timeout_s: float | None = None,
) -> None:
    """Run one or more persistent TP worker sessions connecting to ``host:port``."""
    gloo_iface = envs.VLLM_METAL_TP_GLOO_IFACE
    if gloo_iface:
        os.environ.setdefault("GLOO_SOCKET_IFNAME", gloo_iface)

    while True:
        sock = _connect_with_retry(host, port, connect_timeout_s)
        worker: WorkerWrapperBase | None = None
        try:
            handshake = json.dumps(
                {"rank": rank, "pid": os.getpid(), "hostname": socket.gethostname()}
            ).encode("utf-8")
            _send_frame(sock, handshake)
            worker = WorkerWrapperBase(rpc_rank=rank)
            shared_lock = Lock()

            while True:
                try:
                    raw = _recv_frame(sock)
                except EOFError:
                    break
                ack_only, method, args, kwargs = pickle.loads(raw)
                if method == "__shutdown__":
                    break
                if method == "init_worker" and "all_kwargs" in kwargs:
                    fixed = []
                    for item in kwargs["all_kwargs"]:
                        copy = dict(item)
                        if copy.get("shared_worker_lock") is None:
                            copy["shared_worker_lock"] = shared_lock
                        fixed.append(copy)
                    kwargs = dict(kwargs)
                    kwargs["all_kwargs"] = fixed
                try:
                    res = run_method(worker, method, args, kwargs)
                    if isinstance(res, AsyncModelRunnerOutput):
                        res = res.get_output()
                    if ack_only:
                        _send_frame(sock, b"\x01")
                    else:
                        _send_frame(
                            sock,
                            b"\x01"
                            + cloudpickle.dumps(res, protocol=pickle.HIGHEST_PROTOCOL),
                        )
                except BaseException as exc:
                    err_payload = b"\x00" + cloudpickle.dumps(
                        exc, protocol=pickle.HIGHEST_PROTOCOL
                    )
                    try:
                        _send_frame(sock, err_payload)
                    except OSError:
                        pass
                    raise
        finally:
            if worker is not None:
                try:
                    worker.shutdown()
                except Exception:
                    logger.exception("Remote TP worker shutdown failed")
            try:
                import mlx.core as mx

                mx.synchronize()
                mx.clear_cache()
            except Exception:
                pass
            try:
                sock.close()
            except OSError:
                pass

        if once:
            return


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run headless remote worker for MacRDMAExecutor."
    )
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--host", default=envs.VLLM_METAL_TP_RPC_HOST)
    parser.add_argument("--port", type=int, default=envs.VLLM_METAL_TP_RPC_PORT)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [tp-worker-%(process)d] %(message)s",
    )
    serve_remote_worker(
        host=args.host,
        port=args.port,
        rank=args.rank,
        once=args.once,
    )


if __name__ == "__main__":
    main()
