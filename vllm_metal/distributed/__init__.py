# SPDX-License-Identifier: Apache-2.0
"""Distributed primitives for vLLM Metal (pipeline and tensor parallelism)."""

from vllm_metal.distributed.executor import MacRDMAExecutor, serve_remote_worker
from vllm_metal.distributed.pipeline import (
    PipelinedModel,
    PipelineGroup,
    apply_pipeline_split,
    is_non_last_stage,
    pipeline_send,
)
from vllm_metal.distributed.tensor_parallel import (
    TensorParallelGroup,
    build_jaccl_devices_matrix,
    init_tp_group,
)

__all__ = [
    "MacRDMAExecutor",
    "PipelineGroup",
    "PipelinedModel",
    "TensorParallelGroup",
    "apply_pipeline_split",
    "build_jaccl_devices_matrix",
    "init_tp_group",
    "is_non_last_stage",
    "pipeline_send",
    "serve_remote_worker",
]
