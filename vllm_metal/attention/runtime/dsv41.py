# SPDX-License-Identifier: Apache-2.0
"""Quantized hybrid paged KV runtime for DeepSeek-V4.1."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import torch
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayerConfig,
)

from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.context import PagedAttentionContext, get_context
from vllm_metal.attention.runtime.base import PagedAttentionRuntimeBase
from vllm_metal.metal import get_ops

WINDOW_SLOT_BYTES = 528
FULL_ENTRY_BYTES = 356
COMPRESS_HEAD_DIM = 512
INDEX_HEAD_DIM = 128


@dataclass(frozen=True)
class DSV41Plan:
    """Layer topology and compression schedule for DeepSeek-V4.1 paged attention."""

    num_hidden_layers: int
    sliding_window: int
    compress_ratios: tuple[int, ...]
    kv_source_layer_ids: tuple[int, ...]
    index_source_layer_ids: tuple[int, ...]
    candidate_source_layer_id: int
    candidate_topk_blocks: int
    candidate_block_size: int
    index_topk: int
    engram_layer_ids: tuple[int, ...]

    @classmethod
    def from_config(cls, args: Any) -> DSV41Plan:
        return cls(
            num_hidden_layers=int(args.num_hidden_layers),
            sliding_window=int(args.sliding_window),
            compress_ratios=tuple(int(r) for r in args.compress_ratios),
            kv_source_layer_ids=tuple(int(i) for i in args.kv_source_layer_ids),
            index_source_layer_ids=tuple(int(i) for i in args.index_source_layer_ids),
            candidate_source_layer_id=int(args.candidate_source_layer_id),
            candidate_topk_blocks=int(args.candidate_topk_blocks),
            candidate_block_size=int(args.candidate_block_size),
            index_topk=int(args.index_topk),
            engram_layer_ids=tuple(int(i) for i in getattr(args, "engram_layer_ids", ())),
        )

    @staticmethod
    def window_name(layer_id: int) -> str:
        return f"layers.{layer_id}.window"

    @staticmethod
    def full_name(layer_id: int) -> str:
        return f"layers.{layer_id}.full"

    def cache_layer_configs(self, block_size: int) -> dict[str, KVCacheLayerConfig]:
        if block_size < 2 or block_size % 2 != 0:
            raise ValueError(
                f"DeepSeek-V4.1 requires an even block_size >= 2; got {block_size}"
            )
        specs: dict[str, KVCacheLayerConfig] = {}
        window_mgr = SlidingWindowManager.config(sliding_window=self.sliding_window)
        window_spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=WINDOW_SLOT_BYTES,
            head_size_v=0,
            dtype=torch.uint8,
            state_content_bytes=WINDOW_SLOT_BYTES,
        )
        for layer_id in range(self.num_hidden_layers):
            specs[self.window_name(layer_id)] = KVCacheLayerConfig(
                window_mgr, window_spec
            )

        full_mgr = FullAttentionManager.config()
        for layer_id in self.kv_source_layer_ids:
            ratio = (
                self.compress_ratios[layer_id]
                if layer_id < len(self.compress_ratios)
                else 0
            )
            if ratio <= 0:
                continue
            if block_size % ratio != 0:
                raise ValueError(
                    f"block_size={block_size} must divide compression ratio={ratio} "
                    f"at layer {layer_id}"
                )
            specs[self.full_name(layer_id)] = KVCacheLayerConfig(
                full_mgr,
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=COMPRESS_HEAD_DIM,
                    head_size_v=0,
                    dtype=torch.uint8,
                    state_content_bytes=FULL_ENTRY_BYTES,
                    tokens_per_state=ratio,
                ),
            )
        return specs


def _apply_paged_rope(
    x: mx.array,
    rope: Any,
    *,
    rope_dim: int,
    pos: mx.array,
    single_offset: int | None,
    scale: float = 1.0,
    inverse: bool = False,
) -> mx.array:
    """Apply interleaved YarnRoPE to trailing ``rope_dim`` features of ``[T, H, D]``."""
    if rope_dim == 0 or x.shape[0] == 0:
        return x
    head = x[..., :-rope_dim]
    tail = x[..., -rope_dim:].astype(mx.float32)
    if single_offset is not None:
        rotated = rope(
            tail.transpose(1, 0, 2)[None],
            offset=single_offset,
            scale=scale,
            inverse=inverse,
        )[0].transpose(1, 0, 2)
    else:
        rotated = rope(
            tail[:, :, None, :],
            offset=pos,
            scale=scale,
            inverse=inverse,
        )[:, :, 0, :]
    return mx.concatenate([head, rotated.astype(x.dtype)], axis=-1)


@dataclass
class _PagedStepCache:
    """Per-forward carrier passed to ``ResidentEngram`` in paged mode."""

    engram_cu_seqlens: mx.array | None = None
    engram_history_batch: mx.array | None = None
    engram_history: mx.array | None = None


class _PagedTextModel(nn.Module):
    """Paged wrapper for ``deepseek_v41.model.TextModel``."""

    def __init__(self, inner: nn.Module, runtime: DSV41PagedAttentionRuntime) -> None:
        super().__init__()
        dict.update(self, inner)
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "runtime", runtime)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            inner = object.__getattribute__(self, "_inner")
            return getattr(inner, name)

    def __call__(
        self,
        inputs: mx.array,
        cache: Any = None,
        *,
        inputs_embeds: mx.array | None = None,
        capture_dspark_aux: bool = False,
    ) -> mx.array:
        inner = object.__getattribute__(self, "_inner")
        if get_context() is None:
            return inner(
                inputs,
                cache=cache,
                inputs_embeds=inputs_embeds,
                capture_dspark_aux=capture_dspark_aux,
            )

        runtime = self.runtime
        h = inputs_embeds if inputs_embeds is not None else inner.embed_tokens(inputs)
        batch, length, _ = h.shape
        args = inner.args

        streams = mx.broadcast_to(
            h[:, :, None, :], (batch, length, args.hc_mult, args.hidden_size)
        )
        pre_mix = mx.zeros((batch, length, args.hc_mult), dtype=mx.float32)
        pre_mix[..., 0] = 1.0

        step_cache = _PagedStepCache(
            engram_cu_seqlens=runtime._step_engram_cu_seqlens,
            engram_history_batch=runtime._step_engram_history,
        )
        shared: dict[str, Any] = {}
        capture_aux = capture_dspark_aux or inner._capture_dspark_aux_override
        target_aux = set(args.dspark_target_layer_ids) if capture_aux else set()
        captured_aux: list[mx.array] = []
        dummy_window_idx = mx.zeros((batch, length, 0), dtype=mx.int32)

        for layer in inner.pipeline_layers:
            streams, pre_mix = layer(
                streams,
                pre_mix,
                start_pos=0,
                window_idx=dummy_window_idx,
                cache=step_cache,
                shared=shared,
                input_ids=inputs,
                token_map=inner._engram_token_map,
                aux_out=captured_aux if layer.layer_idx in target_aux else None,
            )
        inner._last_dspark_aux = captured_aux

        from mlx_lm.models.deepseek_v41.layers import collapse

        out = collapse(streams, pre_mix)
        return inner.norm(out)


class _PagedAttention(nn.Module):
    """Paged replacement for ``deepseek_v41.layers.Attention``."""

    def __init__(
        self, inner: nn.Module, layer_id: int, runtime: DSV41PagedAttentionRuntime
    ) -> None:
        super().__init__()
        self.inner = inner
        self.layer_id = layer_id
        object.__setattr__(self, "runtime", runtime)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            if "inner" not in self:
                raise
            return getattr(self["inner"], name)

    def __call__(
        self,
        x: mx.array,
        *,
        start_pos: int,
        window_idx: mx.array,
        cache: Any,
        shared: dict[str, Any],
    ) -> mx.array:
        ctx = get_context()
        if ctx is None:
            return self.inner(
                x, start_pos=start_pos, window_idx=window_idx, cache=cache, shared=shared
            )

        runtime = self.runtime
        attn = self.inner
        ops = get_ops()
        batch, t_count, _ = x.shape
        if batch != 1:
            raise RuntimeError(
                f"DSV41 paged attention expects packed batch=1, got {batch}"
            )
        if t_count == 0:
            return mx.zeros_like(x)

        x_2d = x[0]
        req_ids_per_tok, query_pos, max_end_pos, single_offset = runtime._token_meta()

        # 1. Q & window KV projection + interleaved RoPE
        q_residual = attn.q_a_norm(attn.q_a_proj(x_2d))
        q = attn.q_b_proj(q_residual).reshape(t_count, attn.num_heads, attn.head_dim)
        q = _apply_paged_rope(
            q, attn.rope, rope_dim=attn.rope_dim, pos=query_pos, single_offset=single_offset
        )

        kv = attn.kv_norm(attn.kv_proj(x_2d))[:, None, :]
        kv = _apply_paged_rope(
            kv,
            attn.rope,
            rope_dim=attn.rope_dim,
            pos=query_pos,
            single_offset=single_offset,
        )[:, 0, :]

        win_group = runtime._groups[runtime.plan.window_name(self.layer_id)]
        win_slot_mapping, win_block_tables = runtime._group_meta(win_group)
        win_view = runtime.window_views[self.layer_id]
        updated_win = ops.dsv41_write_window_cache(
            kv.astype(runtime.dtype), win_view, win_slot_mapping
        )
        runtime.window_views[self.layer_id] = updated_win

        # 2. Compressed full cache + sparse indexer
        full_cache: mx.array | None = None
        full_block_tables: mx.array | None = None
        topk_indices: mx.array | None = None

        if attn.ratio:
            if attn.is_kv_source:
                self._compress_and_write_full(x_2d, shared)
            if attn.is_index_source:
                self._run_indexer(
                    x_2d,
                    q_residual,
                    query_pos=query_pos,
                    req_ids_per_tok=req_ids_per_tok,
                    max_end_pos=max_end_pos,
                    single_offset=single_offset,
                    shared=shared,
                )
            full_cache = shared.get("full_cache")
            full_block_tables = shared.get("full_block_tables")
            topk_indices = shared.get("topk_idx")

        # 3. Paged sparse MLA with sink + MXFP8 window + FP4 compressed top-k
        out = ops.dsv41_paged_sparse_mla(
            q.astype(runtime.dtype),
            attn.sinks.astype(mx.float32),
            updated_win,
            win_block_tables,
            req_ids_per_tok,
            query_pos,
            runtime.plan.sliding_window,
            attn.head_dim**-0.5,
            full_cache=full_cache,
            full_block_tables=full_block_tables,
            topk_indices=topk_indices,
        )
        out = _apply_paged_rope(
            out,
            attn.rope,
            rope_dim=attn.rope_dim,
            pos=query_pos,
            single_offset=single_offset,
            inverse=True,
        ).astype(x_2d.dtype)
        out_grouped = out.reshape(t_count, attn.o_groups, 1, -1)
        out_grouped = attn.o_a_proj(out_grouped, attn._group_ids)
        result = attn.o_b_proj(out_grouped.reshape(1, t_count, -1))
        if attn.sharding_group is not None and attn.sharding_group.size() > 1:
            result = mx.distributed.all_sum(result, group=attn.sharding_group)
        return result

    def _compress_and_write_full(
        self,
        x_2d: mx.array,
        shared: dict[str, Any],
    ) -> None:
        attn = self.inner
        comp = attn.compressor
        runtime = self.runtime
        ratio = attn.ratio
        full_name = runtime.plan.full_name(self.layer_id)
        full_idx = runtime._full_view_idx[self.layer_id]
        full_group_idx = runtime._groups[full_name]
        full_group = runtime.context.kv_groups[full_group_idx]
        _, full_req_bt = runtime._group_meta(full_group_idx)
        entries_per_block = full_group.block_size // ratio
        spans = runtime.context.request_spans
        step_req_ids = runtime._step_req_ids

        if len(step_req_ids) != len(spans):
            raise RuntimeError(
                f"DSV41 request metadata mismatch: {len(step_req_ids)} req_ids vs "
                f"{len(spans)} request_spans"
            )

        if ratio == 1:
            entry_pos_list: list[int] = []
            entry_slot_list: list[int] = []
            single_req = len(spans) == 1
            for seg_idx, req_start, tok_lo, tok_hi in spans:
                bt = full_group.block_tables[seg_idx]
                for abs_p in range(req_start, req_start + (tok_hi - tok_lo)):
                    entry_pos_list.append(abs_p)
                    blk = bt[abs_p // entries_per_block]
                    entry_slot_list.append(blk * entries_per_block + (abs_p % entries_per_block))
            latent = comp.kv_norm(comp.kv_proj(x_2d))
            entry_pos = mx.array(entry_pos_list, dtype=mx.int32)
            entry_slots = mx.array(entry_slot_list, dtype=mx.int32)
            single_entry_off = entry_pos_list[0] if (single_req and entry_pos_list) else None
        else:
            if ratio != 2:
                raise NotImplementedError(
                    f"DSV41 paged compression only supports ratio 1 or 2, got {ratio}"
                )
            h_f32 = x_2d.astype(mx.float32)
            kv_all = comp.kv_proj(h_f32)
            gate_all = comp.gate_proj(h_f32)

            pair_kvs: list[mx.array] = []
            pair_gates: list[mx.array] = []
            entry_pos_list = []
            entry_slot_list = []
            single_entry_off = None

            for r_idx, (seg_idx, req_start, tok_lo, tok_hi) in enumerate(spans):
                req_id = step_req_ids[r_idx]
                key = (self.layer_id, req_id)
                even_cache = runtime._even_proj_by_req.setdefault(key, {})
                seg_len = tok_hi - tok_lo
                req_end = req_start + seg_len
                bt = full_group.block_tables[seg_idx]

                kv_r = kv_all[tok_lo:tok_hi]
                gate_r = gate_all[tok_lo:tok_hi]

                # Prune stale even entries well behind the active tip while
                # preserving recent even positions for speculative rejection rollback.
                prune_before = max(0, req_start - 8)
                for stale_pos in [p for p in even_cache if p < prune_before]:
                    even_cache.pop(stale_pos, None)

                keep_from = max(req_start, req_end - 8)
                for local_i in range(seg_len):
                    abs_p = req_start + local_i
                    if abs_p % 2 == 0 and abs_p >= keep_from:
                        kv_row = kv_r[local_i]
                        gate_row = gate_r[local_i]
                        even_cache[abs_p] = (kv_row, gate_row)
                        runtime._pending_eval_arrays.append(kv_row)
                        runtime._pending_eval_arrays.append(gate_row)

                if req_start % 2 == 1:
                    prev_pair = even_cache.get(req_start - 1)
                    if prev_pair is None:
                        raise RuntimeError(
                            f"DSV41 ratio=2 compressor missing pre-step even token "
                            f"{req_start - 1} for request {req_id!r} at layer {self.layer_id}"
                        )
                    kv_seq = mx.concatenate([prev_pair[0][None, :], kv_r], axis=0)
                    gate_seq = mx.concatenate([prev_pair[1][None, :], gate_r], axis=0)
                    first_entry = (req_start - 1) // 2
                else:
                    kv_seq = kv_r
                    gate_seq = gate_r
                    first_entry = req_start // 2

                num_pairs = int(kv_seq.shape[0]) // 2
                if num_pairs > 0:
                    usable = num_pairs * 2
                    pair_kvs.append(kv_seq[:usable].reshape(num_pairs, 2, COMPRESS_HEAD_DIM))
                    pair_gates.append(
                        gate_seq[:usable].reshape(num_pairs, 2, COMPRESS_HEAD_DIM)
                    )
                    for e in range(first_entry, first_entry + num_pairs):
                        entry_pos_list.append(e)
                        blk = bt[e // entries_per_block]
                        entry_slot_list.append(
                            blk * entries_per_block + (e % entries_per_block)
                        )

            if pair_kvs:
                pkv = mx.concatenate(pair_kvs, axis=0)
                pgate = mx.concatenate(pair_gates, axis=0)
                pooled = mx.sum(pkv * mx.softmax(pgate, axis=1), axis=1).astype(x_2d.dtype)
                latent = comp.kv_norm(pooled)
                entry_pos = mx.array(entry_pos_list, dtype=mx.int32)
                entry_slots = mx.array(entry_slot_list, dtype=mx.int32)
                if len(spans) == 1:
                    single_entry_off = entry_pos_list[0]
            else:
                latent = None
                entry_pos = None
                entry_slots = None

        full_view = runtime.full_views[full_idx]
        if latent is not None and entry_pos is not None and entry_slots is not None:
            m_count = int(latent.shape[0])
            latent_roped = _apply_paged_rope(
                latent[:, None, :],
                attn.rope,
                rope_dim=attn.rope_dim,
                pos=entry_pos,
                single_offset=single_entry_off,
                scale=float(ratio),
            )[:, 0, :]
            if attn.is_index_source:
                k_raw = attn.indexer.k_norm(attn.indexer.k_proj(latent))
                index_k = _apply_paged_rope(
                    k_raw[:, None, :],
                    attn.rope,
                    rope_dim=attn.rope_dim,
                    pos=entry_pos,
                    single_offset=single_entry_off,
                    scale=float(ratio),
                )[:, 0, :]
            else:
                index_k = mx.zeros((m_count, INDEX_HEAD_DIM), dtype=latent.dtype)
            full_view = get_ops().dsv41_write_full_cache(
                latent_roped.astype(runtime.dtype),
                index_k.astype(runtime.dtype),
                full_view,
                entry_slots,
            )
            runtime.full_views[full_idx] = full_view

        shared["full_cache"] = full_view
        shared["full_block_tables"] = full_req_bt
        shared["full_ratio"] = ratio

    def _run_indexer(
        self,
        x_2d: mx.array,
        q_residual: mx.array,
        *,
        query_pos: mx.array,
        req_ids_per_tok: mx.array,
        max_end_pos: int,
        single_offset: int | None,
        shared: dict[str, Any],
    ) -> None:
        attn = self.inner
        indexer = attn.indexer
        t_count = int(x_2d.shape[0])
        full_cache = shared.get("full_cache")
        full_bt = shared.get("full_block_tables")
        max_entries = max_end_pos // attn.ratio

        if full_cache is None or full_bt is None or max_entries <= 0:
            shared["topk_idx"] = mx.zeros((t_count, 0), dtype=mx.int32)
            if indexer.is_candidate_source and indexer.candidate_topk_blocks > 0:
                shared["candidates"] = None
            return

        iq = indexer.q_b_proj(q_residual).reshape(
            t_count, indexer.num_heads, indexer.head_dim
        )
        iq = _apply_paged_rope(
            iq,
            attn.rope,
            rope_dim=indexer.rope_dim,
            pos=query_pos,
            single_offset=single_offset,
        )
        weights = indexer.weights_proj(x_2d).astype(mx.float32) * (
            (indexer.num_heads**-0.5) * (indexer.head_dim**-0.5)
        )
        scores = get_ops().dsv41_paged_indexer_scores(
            iq.astype(self.runtime.dtype),
            weights,
            full_cache,
            full_bt,
            req_ids_per_tok,
            query_pos,
            attn.ratio,
            max_entries,
        )

        lens = ((query_pos + 1) // attn.ratio)[:, None]
        candidates = shared.get("candidates")
        if indexer.is_candidate_source and indexer.candidate_topk_blocks > 0:
            block = indexer.candidate_block_size
            pad = (-scores.shape[-1]) % block
            padded = (
                mx.pad(scores, [(0, 0), (0, pad)], constant_values=-mx.inf)
                if pad
                else scores
            )
            block_scores = padded.reshape(t_count, -1, block).max(axis=-1)
            last = mx.where(lens > 0, (lens - 1) // block, -1)
            num_cand_blocks = block_scores.shape[-1]
            block_scores = mx.where(
                mx.arange(num_cand_blocks, dtype=mx.int32)[None, :] == last,
                mx.inf,
                block_scores,
            )
            k_blocks = min(indexer.candidate_topk_blocks, num_cand_blocks)
            chosen_blocks = mx.argpartition(-block_scores, k_blocks - 1, axis=-1)[
                :, :k_blocks
            ]
            reachable = mx.take_along_axis(block_scores, chosen_blocks, axis=-1) > -mx.inf
            cand = mx.zeros(block_scores.shape, dtype=mx.bool_)
            cand = mx.put_along_axis(cand, chosen_blocks, reachable, axis=-1)
            candidates = mx.repeat(cand, block, axis=-1)[:, : scores.shape[-1]]
            shared["candidates"] = candidates
        elif candidates is not None:
            scores = mx.where(candidates, scores, -mx.inf)

        k = min(indexer.index_topk, max_entries)
        chosen = mx.argpartition(-scores, k - 1, axis=-1)[:, :k].astype(mx.int32)
        shared["topk_idx"] = mx.where(chosen < lens, chosen, -1)


class DSV41PagedAttentionRuntime(PagedAttentionRuntimeBase):
    """Runtime adapter for quantized hybrid paged KV & sparse MLA in DeepSeek-V4.1."""

    def __init__(
        self,
        plan: DSV41Plan,
        dtype: mx.Dtype,
        *,
        token_history_fn: Callable[[str, int], Sequence[int]] | None = None,
    ) -> None:
        self.plan = plan
        self.dtype = dtype
        self._token_history_fn = token_history_fn
        self._memo_context: Any = None
        self._memo: dict[Any, Any] = {}
        self._step_req_ids: tuple[str, ...] = ()
        self._step_engram_cu_seqlens: mx.array | None = None
        self._step_engram_history: mx.array | None = None
        self._even_proj_by_req: dict[
            tuple[int, str], dict[int, tuple[mx.array, mx.array]]
        ] = {}
        self._pending_eval_arrays: list[mx.array] = []

    def initialize_from_config(self, config: KVCacheConfig) -> None:
        self.storage = KVCacheStorage(config)
        self._cache = self.storage
        self._groups = {
            name: i
            for i, group in enumerate(config.kv_cache_groups)
            for name in group.layer_names
        }
        win_names = [
            self.plan.window_name(i) for i in range(self.plan.num_hidden_layers)
        ]
        self.window_views = self.storage.views(
            [self.storage.tensors[name][:, 0] for name in win_names]
        )
        full_layers = [
            layer_id
            for layer_id in self.plan.kv_source_layer_ids
            if layer_id < len(self.plan.compress_ratios)
            and self.plan.compress_ratios[layer_id] > 0
        ]
        self._full_view_idx = {layer_id: i for i, layer_id in enumerate(full_layers)}
        self.full_views = self.storage.views(
            [
                self.storage.tensors[self.plan.full_name(layer_id)][:, 0]
                for layer_id in full_layers
            ]
        )

    @property
    def context(self) -> PagedAttentionContext:
        ctx = get_context()
        if ctx is None or ctx.kv_groups is None:
            raise RuntimeError(
                "DSV41 paged execution requires grouped PagedAttentionContext"
            )
        return ctx

    def _per_forward(self, key: Any, build: Callable[[], Any]) -> Any:
        ctx = self.context
        if self._memo_context is not ctx:
            self._memo_context = ctx
            self._memo = {}
        if key not in self._memo:
            self._memo[key] = build()
        return self._memo[key]

    def _token_meta(self) -> tuple[mx.array, mx.array, int, int | None]:
        return self._per_forward("token_meta", self._build_token_meta)

    def _build_token_meta(self) -> tuple[mx.array, mx.array, int, int | None]:
        spans = self.context.request_spans
        req_ids_per_tok: list[int] = []
        query_pos: list[int] = []
        max_end_pos = 0
        for r_idx, (_, start_pos, tok_lo, tok_hi) in enumerate(spans):
            seg_len = tok_hi - tok_lo
            end_pos = start_pos + seg_len
            max_end_pos = max(max_end_pos, end_pos)
            req_ids_per_tok.extend([r_idx] * seg_len)
            query_pos.extend(range(start_pos, end_pos))
        single_offset = spans[0][1] if len(spans) == 1 and query_pos else None
        return (
            mx.array(req_ids_per_tok, dtype=mx.int32),
            mx.array(query_pos, dtype=mx.int32),
            max_end_pos,
            single_offset,
        )

    def _group_meta(self, group_idx: int) -> tuple[mx.array, mx.array]:
        return self._per_forward(
            ("group", group_idx), lambda: self._build_group_meta(group_idx)
        )

    def _build_group_meta(self, group_idx: int) -> tuple[mx.array, mx.array]:
        ctx = self.context
        assert ctx.kv_groups is not None
        group = ctx.kv_groups[group_idx]
        spans = ctx.request_spans
        req_tables = [group.block_tables[seg_idx] for seg_idx, _, _, _ in spans]
        max_blocks = max((len(t) for t in req_tables), default=1)
        padded = [
            list(t) + [0] * (max_blocks - len(t))
            for t in req_tables
        ] or [[0]]
        return (
            mx.array(group.slot_mapping, dtype=mx.int32),
            mx.array(padded, dtype=mx.int32),
        )

    def needs_step_context(self) -> bool:
        return True

    def populate_step_context(
        self,
        *,
        req_ids: list[str],
        ctx: PagedAttentionContext,
        state_block_ids: list[list[list[int]]] | None = None,
        step_positions: list[tuple[int, int]] | None = None,
    ) -> None:
        del state_block_ids, step_positions
        spans = ctx.request_spans
        if len(req_ids) != len(spans):
            raise RuntimeError(
                f"DSV41 populate_step_context received {len(req_ids)} req_ids "
                f"for {len(spans)} request_spans"
            )
        self._step_req_ids = tuple(req_ids)
        cu = [0]
        hist_rows: list[list[int]] = []
        for req_id, (_, start_offset, _, tok_hi) in zip(req_ids, spans, strict=True):
            cu.append(tok_hi)
            if self._token_history_fn is None or start_offset <= 0:
                hist_rows.append([-1, -1, -1])
            else:
                tail = [int(t) for t in self._token_history_fn(req_id, start_offset)[-3:]]
                if len(tail) < 3:
                    tail = [-1] * (3 - len(tail)) + tail
                hist_rows.append(tail)
        self._step_engram_cu_seqlens = mx.array(cu, dtype=mx.int32)
        self._step_engram_history = (
            mx.array(hist_rows, dtype=mx.int32)
            if hist_rows
            else mx.zeros((0, 3), dtype=mx.int32)
        )

    def patch_model(self, model: Any) -> int:
        text = getattr(model, "model", model)
        if text.args.has_engram and text._engram_token_map is None:
            raise RuntimeError(
                "DeepSeek-V4.1 ResidentEngram requires _engram_token_map to be "
                "built from tokenizer.json during model loading"
            )
        for layer_id, layer in enumerate(text.layers):
            layer.self_attn = _PagedAttention(layer.self_attn, layer_id, self)
        patched_text = _PagedTextModel(text, self)
        if hasattr(model, "model"):
            model.model = patched_text
        return len(text.layers)

    def num_blocks(self) -> int:
        return int(self._require_initialized("num_blocks").config.num_blocks)

    def zero_blocks(self, block_ids: Sequence[int]) -> None:
        self._require_initialized("zero_blocks").zero_blocks(block_ids)

    def kv_scheduler_group_indices(self) -> tuple[int, ...]:
        storage = self._require_initialized("kv_scheduler_group_indices")
        return tuple(range(len(storage.config.kv_cache_groups)))

    def kv_group_block_sizes(self) -> tuple[int, ...]:
        storage = self._require_initialized("kv_group_block_sizes")
        return tuple(g.block_size for g in storage.config.kv_cache_groups)

    def extend_forward_eval_outputs(self, outputs: list[mx.array]) -> None:
        storage = self._require_initialized("extend_forward_eval_outputs")
        storage.depend(outputs)
        outputs.extend(storage.buffers)
        if self._pending_eval_arrays:
            outputs.extend(self._pending_eval_arrays)

    def materialize_pending_state(self) -> None:
        self._pending_eval_arrays.clear()

    def release_requests(self, req_ids: set[str]) -> None:
        if not req_ids:
            return
        for key in [k for k in self._even_proj_by_req if k[1] in req_ids]:
            self._even_proj_by_req.pop(key, None)

    def release_kv_memory(self) -> None:
        self._require_initialized("release_kv_memory").release()

    def restore_kv_memory(self) -> None:
        self._require_initialized("restore_kv_memory").reallocate()


__all__ = [
    "DSV41PagedAttentionRuntime",
    "DSV41Plan",
]
