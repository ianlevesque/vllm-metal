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
