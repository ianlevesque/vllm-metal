# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel group primitives over MLX JACCL (Thunderbolt 5 RDMA)."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import mlx.core as mx

import vllm_metal.envs as envs

logger = logging.getLogger(__name__)


def build_jaccl_devices_matrix(
    world_size: int,
    wires: tuple[str, ...] = ("rdma_en3", "rdma_en4"),
) -> list[list[list[str] | None]]:
    """Return the NxN mesh connectivity matrix expected by JACCL.

    Diagonal entries are ``None`` (serialized as JSON ``null``), as required by
    ``jaccl::Config::is_valid_mesh()``.
    """
    if world_size < 2:
        raise ValueError(f"world_size must be >= 2 for JACCL, got {world_size}")
    if not wires:
        raise ValueError("at least one RDMA wire name is required")
    wire_list = list(wires)
    return [
        [None if i == j else list(wire_list) for j in range(world_size)]
        for i in range(world_size)
    ]


def ensure_jaccl_env(
    world_size: int,
    rank: int,
    coordinator_addr: str | None = None,
) -> Path:
    """Configure JACCL environment variables and return the device hostfile path."""
    wires = tuple(
        w.strip() for w in envs.VLLM_METAL_JACCL_WIRES.split(",") if w.strip()
    )
    explicit = envs.VLLM_METAL_JACCL_DEVICES or os.environ.get("MLX_IBV_DEVICES")
    if explicit and Path(explicit).is_file():
        hostfile = Path(explicit)
    else:
        matrix = None
        default_mac_hostfile = Path("/Users/inference/mlx/hostfile.json")
        if default_mac_hostfile.is_file():
            try:
                parsed = json.loads(default_mac_hostfile.read_text())
                if isinstance(parsed, list):
                    matrix = parsed
                elif isinstance(parsed, dict) and isinstance(parsed.get("hosts"), list):
                    rdmas = [h.get("rdma") for h in parsed["hosts"]]
                    if len(rdmas) == world_size and all(isinstance(r, list) for r in rdmas):
                        matrix = rdmas
            except Exception:
                matrix = None
        if matrix is None:
            matrix = build_jaccl_devices_matrix(world_size, wires)
        hostfile = Path(tempfile.gettempdir()) / f"vllm-metal-jaccl-tp{world_size}.json"
        hostfile.write_text(json.dumps(matrix))

    os.environ["MLX_IBV_DEVICES"] = str(hostfile)
    os.environ["MLX_RANK"] = str(rank)
    if coordinator_addr is None:
        coord_host = envs.VLLM_METAL_TP_RPC_HOST
        coord_port = envs.VLLM_METAL_TP_JACCL_PORT
        coordinator_addr = f"{coord_host}:{coord_port}"
    os.environ["MLX_JACCL_COORDINATOR"] = coordinator_addr
    os.environ.setdefault("MLX_JACCL_GPU_PIPELINE", "1")
    return hostfile


class TensorParallelGroup:
    """Wrapper around an ``mx.distributed`` JACCL group for TP=2 execution."""

    def __init__(self, group: Any | None) -> None:
        self._group = group
        self._rank: int = group.rank() if group is not None else 0
        self._size: int = group.size() if group is not None else 1

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def size(self) -> int:
        return self._size

    @property
    def group(self) -> Any | None:
        return self._group

    def all_sum(self, x: mx.array, stream: mx.StreamOrDevice | None = None) -> mx.array:
        if self._group is None or self._size <= 1:
            return x
        if stream is None:
            return mx.distributed.all_sum(x, group=self._group)
        return mx.distributed.all_sum(x, group=self._group, stream=stream)

    def all_gather(
        self, x: mx.array, stream: mx.StreamOrDevice | None = None
    ) -> mx.array:
        if self._group is None or self._size <= 1:
            return x
        if stream is None:
            return mx.distributed.all_gather(x, group=self._group)
        return mx.distributed.all_gather(x, group=self._group, stream=stream)

    def all_max(self, x: mx.array, stream: mx.StreamOrDevice | None = None) -> mx.array:
        if self._group is None or self._size <= 1:
            return x
        if stream is None:
            return mx.distributed.all_max(x, group=self._group)
        return mx.distributed.all_max(x, group=self._group, stream=stream)

    def shard_bounds(self, total: int) -> tuple[int, int]:
        """Return ``[start, end)`` slice for this rank along a TP-sharded axis."""
        if self._size <= 1:
            return 0, total
        if total % self._size != 0:
            raise ValueError(
                f"Cannot evenly shard size={total} across tensor_parallel_size={self._size}"
            )
        chunk = total // self._size
        start = self._rank * chunk
        return start, start + chunk


def init_tp_group(
    world_size: int,
    rank: int,
    *,
    coordinator_addr: str | None = None,
    group: Any | None = None,
) -> TensorParallelGroup:
    """Initialize the JACCL tensor-parallel group for ``world_size`` ranks."""
    if world_size <= 1:
        return TensorParallelGroup(None)

    if group is not None:
        tp = TensorParallelGroup(group)
    else:
        hostfile = ensure_jaccl_env(world_size, rank, coordinator_addr)
        backend = os.environ.get("VLLM_METAL_TP_BACKEND", "jaccl")
        logger.info(
            "Initializing TP group: rank=%d/%d backend=%s coordinator=%s devices=%s",
            rank,
            world_size,
            backend,
            os.environ.get("MLX_JACCL_COORDINATOR"),
            hostfile,
        )
        dist_group = mx.distributed.init(backend=backend, strict=True)
        tp = TensorParallelGroup(dist_group)

    if tp.size != world_size or tp.rank != rank:
        raise RuntimeError(
            f"TP group mismatch: expected rank {rank}/{world_size}, "
            f"got rank {tp.rank}/{tp.size}"
        )
    return tp
