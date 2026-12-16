# SPDX-License-Identifier: Apache-2.0
"""Unit tests for TP=2 JACCL helpers and MacRDMAExecutor FIFO RPC protocol."""

from __future__ import annotations

import socket
import threading
from collections import deque
from typing import Any

import cloudpickle
import pytest
from vllm.v1.outputs import AsyncModelRunnerOutput

from vllm_metal.distributed.executor import (
    _MacTPFuture,
    _recv_frame,
    _sanitize_remote_kwargs,
    _send_frame,
)
from vllm_metal.distributed.tensor_parallel import (
    TensorParallelGroup,
    build_jaccl_devices_matrix,
)


class _FakeAsyncOutput(AsyncModelRunnerOutput):
    def __init__(self, value: Any) -> None:
        self._value = value

    def get_output(self) -> Any:
        return self._value

    def get_kv_connector_output(self) -> Any:
        return None


def test_build_jaccl_devices_matrix_dual_wires() -> None:
    matrix = build_jaccl_devices_matrix(2, ("rdma_en3", "rdma_en4"))
    assert matrix == [
        [None, ["rdma_en3", "rdma_en4"]],
        [["rdma_en3", "rdma_en4"], None],
    ]


def test_build_jaccl_devices_matrix_rejects_invalid_args() -> None:
    with pytest.raises(ValueError, match="world_size must be >= 2"):
        build_jaccl_devices_matrix(1)
    with pytest.raises(ValueError, match="at least one RDMA wire"):
        build_jaccl_devices_matrix(2, ())


def test_tensor_parallel_group_shard_bounds() -> None:
    class _Group:
        def __init__(self, rank: int, size: int) -> None:
            self._rank = rank
            self._size = size

        def rank(self) -> int:
            return self._rank

        def size(self) -> int:
            return self._size

    tp0 = TensorParallelGroup(_Group(0, 2))
    tp1 = TensorParallelGroup(_Group(1, 2))
    assert tp0.shard_bounds(512) == (0, 256)
    assert tp1.shard_bounds(512) == (256, 512)
    with pytest.raises(ValueError, match="evenly shard"):
        tp0.shard_bounds(513)


def test_sanitize_remote_kwargs_clears_worker_lock() -> None:
    sentinel_lock = object()
    _, cleaned = _sanitize_remote_kwargs(
        "init_worker",
        (),
        {
            "all_kwargs": [
                {"rank": 0, "shared_worker_lock": sentinel_lock},
                {"rank": 1, "shared_worker_lock": sentinel_lock},
            ]
        },
    )
    assert cleaned["all_kwargs"][0]["shared_worker_lock"] is None
    assert cleaned["all_kwargs"][1]["shared_worker_lock"] is None


def test_mac_tp_future_fifo_drains_in_wire_order() -> None:
    srv, cli = socket.socketpair()
    try:
        futures_queue: deque[_MacTPFuture] = deque()
        lock = threading.Lock()

        # Enqueue two replies in wire order: ack first, then integer value.
        _send_frame(srv, b"\x01")
        _send_frame(srv, b"\x01" + cloudpickle.dumps(42))

        f1 = _MacTPFuture(
            futures_queue=futures_queue,
            local_result=_FakeAsyncOutput("step1"),
            remote_sockets=[cli],
            single_value=True,
            ack_only=True,
            lock=lock,
        )
        f2 = _MacTPFuture(
            futures_queue=futures_queue,
            local_result="local42",
            remote_sockets=[cli],
            single_value=False,
            ack_only=False,
            lock=lock,
        )

        # Resolving f2 out-of-order must drain f1 first so frames align.
        assert f2.result() == ["local42", 42]
        assert f1.done()
        assert f1.result() == "step1"
    finally:
        srv.close()
        cli.close()


def test_mac_tp_future_propagates_remote_error_and_drains_socket() -> None:
    srv, cli = socket.socketpair()
    try:
        futures_queue: deque[_MacTPFuture] = deque()
        lock = threading.Lock()
        _send_frame(srv, b"\x00" + cloudpickle.dumps(RuntimeError("rank1 boom")))
        _send_frame(srv, b"\x01" + cloudpickle.dumps("ok_after"))

        f1 = _MacTPFuture(
            futures_queue=futures_queue,
            local_result="local_ok",
            remote_sockets=[cli],
            single_value=True,
            ack_only=True,
            lock=lock,
        )
        f2 = _MacTPFuture(
            futures_queue=futures_queue,
            local_result="local_next",
            remote_sockets=[cli],
            single_value=False,
            ack_only=False,
            lock=lock,
        )

        with pytest.raises(RuntimeError, match="rank1 boom"):
            f1.result()
        assert f2.result() == ["local_next", "ok_after"]
        assert _recv_frame.__name__ == "_recv_frame"
    finally:
        srv.close()
        cli.close()


def test_ensure_jaccl_env_unwraps_mlx_launch_hostfile(
    tmp_path, monkeypatch
) -> None:
    import json
    from pathlib import Path

    from vllm_metal.distributed.tensor_parallel import ensure_jaccl_env

    hostfile = tmp_path / "hostfile.json"
    hostfile.write_text(
        json.dumps(
            {
                "backend": "jaccl",
                "hosts": [
                    {"ssh": "bunsen", "ips": ["10.0.0.114"], "rdma": [None, ["rdma_en3", "rdma_en4"]]},
                    {"ssh": "beaker", "ips": ["10.0.0.72"], "rdma": [["rdma_en3", "rdma_en4"], None]},
                ],
            }
        )
    )
    orig_is_file = Path.is_file
    orig_read_text = Path.read_text
    monkeypatch.delenv("VLLM_METAL_JACCL_DEVICES", raising=False)
    monkeypatch.delenv("MLX_IBV_DEVICES", raising=False)
    monkeypatch.setattr(
        Path,
        "is_file",
        lambda p: True if str(p) == "/Users/inference/mlx/hostfile.json" else orig_is_file(p),
    )
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda p, *a, **kw: (
            hostfile.read_text()
            if str(p) == "/Users/inference/mlx/hostfile.json"
            else orig_read_text(p, *a, **kw)
        ),
    )

    out_path = ensure_jaccl_env(world_size=2, rank=1, coordinator_addr="192.168.0.1:9924")
    loaded = json.loads(out_path.read_text())
    assert loaded == [
        [None, ["rdma_en3", "rdma_en4"]],
        [["rdma_en3", "rdma_en4"], None],
    ]


def test_dumps_rpc_pickle_fast_path_and_cloudpickle_fallback() -> None:
    import pickle

    from vllm_metal.distributed.executor import _dumps_rpc

    payload_str = _dumps_rpc((True, "execute_model", (1, 2), {"flag": False}))
    assert pickle.loads(payload_str) == (True, "execute_model", (1, 2), {"flag": False})

    local_fn = lambda x: x + 7  # noqa: E731
    payload_fn = _dumps_rpc((False, local_fn, (), {}), force_cloudpickle=True)
    ack, fn, args, kw = pickle.loads(payload_fn)
    assert ack is False and args == () and kw == {}
    assert fn(5) == 12


def _make_pipelined_stub_executor(
    cli: socket.socket, exec_return: Any = None, sample_return: Any = "sampled"
) -> Any:
    from types import SimpleNamespace

    from vllm_metal.distributed.executor import MacRDMAExecutor

    ex = MacRDMAExecutor.__new__(MacRDMAExecutor)
    ex._futures_queue = deque()
    ex._pending_exec_future = None
    ex._queue_lock = threading.Lock()
    ex._ordered_socks = [cli]
    ex.calls = []  # type: ignore[attr-defined]

    def _exec(sched_out: Any) -> Any:
        ex.calls.append(("execute_model", sched_out))  # type: ignore[attr-defined]
        return exec_return

    def _sample(gram_out: Any) -> Any:
        ex.calls.append(("sample_tokens", gram_out))  # type: ignore[attr-defined]
        return sample_return

    ex.driver_worker = SimpleNamespace(
        execute_model=_exec,
        sample_tokens=_sample,
        take_draft_token_ids=lambda: ["draft-1"],
        shutdown=lambda: None,
    )
    return ex


def test_mac_rdma_executor_pipelines_execute_model_and_sample_tokens() -> None:
    import pickle

    srv, cli = socket.socketpair()
    try:
        ex = _make_pipelined_stub_executor(cli, exec_return=None, sample_return="tok-out")

        # execute_model returns a resolved Future(None) before peer sends any ACK.
        exec_fut = ex.execute_model("sched-1", non_block=True)
        assert exec_fut.done()
        assert exec_fut.result() is None

        # Wire has execute_model frame; send sample_tokens before peer ACKs execute_model.
        f1 = pickle.loads(_recv_frame(srv))
        assert f1[1] == "execute_model"

        sample_fut = ex.sample_tokens("gram-1", non_block=True)
        f2 = pickle.loads(_recv_frame(srv))
        assert f2[1] == "sample_tokens"
        assert not sample_fut.done()

        # Now peer sends both replies in wire order.
        _send_frame(srv, b"\x01")
        _send_frame(srv, b"\x01")
        assert sample_fut.result() == "tok-out"
        assert ex._pending_exec_future is None
        assert len(ex._futures_queue) == 0
    finally:
        srv.close()
        cli.close()


def test_mac_rdma_executor_propagates_deferred_exec_error_in_sample_tokens() -> None:
    srv, cli = socket.socketpair()
    try:
        ex = _make_pipelined_stub_executor(cli, exec_return=None, sample_return="tok-out")
        assert ex.execute_model("sched-1", non_block=False) is None
        _ = _recv_frame(srv)

        sample_fut = ex.sample_tokens(None, non_block=True)
        _ = _recv_frame(srv)

        # Peer fails on execute_model (frame 1), then succeeds on sample_tokens (frame 2).
        _send_frame(srv, b"\x00" + cloudpickle.dumps(RuntimeError("remote exec boom")))
        _send_frame(srv, b"\x01")
        with pytest.raises(RuntimeError, match="remote exec boom"):
            sample_fut.result()
        assert len(ex._futures_queue) == 0
    finally:
        srv.close()
        cli.close()


def test_mac_rdma_executor_non_none_execute_model_does_not_defer() -> None:
    srv, cli = socket.socketpair()
    try:
        ex = _make_pipelined_stub_executor(cli, exec_return="pool-out")
        _send_frame(srv, b"\x01")
        assert ex.execute_model("sched-pool", non_block=False) == "pool-out"
        _ = _recv_frame(srv)
        assert ex._pending_exec_future is None
        assert len(ex._futures_queue) == 0
    finally:
        srv.close()
        cli.close()


def test_mac_rdma_executor_defers_sync_sample_ack_until_next_execute_model() -> None:
    srv, cli = socket.socketpair()
    try:
        ex = _make_pipelined_stub_executor(cli, exec_return=None, sample_return="tok-w18")
        ex._defer_sample_ack = True

        # Step 1: synchronous execute_model -> deferred future stays in _pending_exec_future.
        assert ex.execute_model("sched-1", non_block=False) is None
        _ = _recv_frame(srv)
        # Peer finishes execute_model before or during sample_tokens.
        _send_frame(srv, b"\x01")

        # Synchronous sample_tokens drains step 1's execute_model ACK, returns rank-0
        # sampled tokens immediately, and defers sample_tokens' ACK until next step.
        assert ex.sample_tokens("gram-1", non_block=False) == "tok-w18"
        _ = _recv_frame(srv)
        assert ex._pending_exec_future is not None
        assert len(ex._futures_queue) == 1

        # take_draft_token_ids reads rank 0 locally without blocking on remote sample ACK.
        assert ex.take_draft_token_ids() == ["draft-1"]
        assert len(ex._futures_queue) == 1

        # Peer returns a delayed sample_tokens error; next execute_model surfaces it cleanly.
        _send_frame(srv, b"\x00" + cloudpickle.dumps(RuntimeError("remote sample boom")))
        with pytest.raises(RuntimeError, match="remote sample boom"):
            ex.execute_model("sched-2", non_block=False)
        assert ex._pending_exec_future is None
        assert len(ex._futures_queue) == 0
    finally:
        srv.close()
        cli.close()
