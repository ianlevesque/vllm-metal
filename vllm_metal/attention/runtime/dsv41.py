# SPDX-License-Identifier: Apache-2.0
"""Quantized hybrid paged KV runtime for DeepSeek-V4.1."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import functools
import math
import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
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

from vllm_metal import envs
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.context import PagedAttentionContext, get_context
from vllm_metal.attention.runtime.base import PagedAttentionRuntimeBase
from vllm_metal.metal import get_ops

WINDOW_SLOT_BYTES = 528
FULL_ENTRY_BYTES = 356
COMPRESS_HEAD_DIM = 512
INDEX_HEAD_DIM = 128
_INDEXER_SCORE_CHUNK_ROWS = 1024
_MOE_CUSTOM_MAX_TOKENS = 80
_MOE_CUSTOM_MAX_ROUTES = 512
_MOE_CUSTOM_MAX_EXPERTS = 512


def _sort_valid_indices_asc(indices: mx.array) -> mx.array:
    """Sort valid non-negative indices ascending while packing -1 sentinels at tail."""
    indices_i32 = indices.astype(mx.int32)
    sentinel = mx.array(0x7FFFFFFF, dtype=mx.int32)
    sorted_vals = mx.sort(mx.where(indices_i32 >= 0, indices_i32, sentinel), axis=-1)
    return mx.where(sorted_vals == sentinel, mx.array(-1, dtype=mx.int32), sorted_vals)


def _build_padded_block_table_cached(
    cache: dict[Any, Any],
    key: Any,
    req_tables: Sequence[Sequence[int]],
) -> mx.array:
    """Build or incrementally update a padded [B, max_blocks] int32 block table."""
    if not req_tables:
        entry = cache.get(key)
        if entry is not None and entry[0] == []:
            return entry[3]
        empty_mx = mx.zeros((1, 1), dtype=mx.int32)
        cache[key] = ([], None, 0, empty_mx)
        return empty_mx

    norm_tables = [t if isinstance(t, list) else list(t) for t in req_tables]
    n_reqs = len(norm_tables)
    entry = cache.get(key)
    if entry is not None:
        prev_tables, buf, prev_cols, prev_mx = entry
        if len(prev_tables) == n_reqs and all(
            t == p for t, p in zip(norm_tables, prev_tables)
        ):
            return prev_mx
        max_blocks = max((len(t) for t in norm_tables), default=1)
        if (
            len(prev_tables) == n_reqs
            and buf is not None
            and max_blocks > 0
            and n_reqs <= buf.shape[0]
            and max_blocks <= buf.shape[1]
            and all(
                len(t) >= len(p) and t[: len(p)] == p
                for t, p in zip(norm_tables, prev_tables)
            )
        ):
            if max_blocks > prev_cols:
                buf[:n_reqs, prev_cols:max_blocks] = 0
            for i, (t, p) in enumerate(zip(norm_tables, prev_tables)):
                if len(t) > len(p):
                    buf[i, len(p) : len(t)] = t[len(p) :]
                    prev_tables[i].extend(t[len(p) :])
            bt_mx = mx.array(np.ascontiguousarray(buf[:n_reqs, :max_blocks]))
            cache[key] = (prev_tables, buf, max_blocks, bt_mx)
            return bt_mx

    max_blocks = max((len(t) for t in norm_tables), default=1)
    if max_blocks == 0:
        bt_mx = mx.zeros((n_reqs, 0), dtype=mx.int32)
        cache[key] = ([list(t) for t in norm_tables], None, 0, bt_mx)
        return bt_mx

    prev_buf = entry[1] if entry is not None else None
    if (
        prev_buf is not None
        and n_reqs <= prev_buf.shape[0]
        and max_blocks <= prev_buf.shape[1]
    ):
        buf = prev_buf
    else:
        cap_r = max(n_reqs, prev_buf.shape[0] if prev_buf is not None else 0, 8)
        cap_c = max(
            max_blocks + 64,
            prev_buf.shape[1] if prev_buf is not None else 0,
            16,
        )
        buf = np.zeros((cap_r, cap_c), dtype=np.int32)
    buf[:n_reqs, :max_blocks] = 0
    for i, t in enumerate(norm_tables):
        if t:
            buf[i, : len(t)] = t
    bt_mx = mx.array(np.ascontiguousarray(buf[:n_reqs, :max_blocks]))
    cache[key] = ([list(t) for t in norm_tables], buf, max_blocks, bt_mx)
    return bt_mx


@functools.cache
def _dsv41_mlx_modules() -> tuple[Any, Any, Any]:
    from mlx_lm.layers import moe as moe_layers
    from mlx_lm.models.deepseek_v41 import kernels as dsv41_kernels
    from mlx_lm.models.deepseek_v41 import layers as dsv41_layers

    return dsv41_kernels, dsv41_layers, moe_layers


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

    @property
    def ced_decoder_start(self) -> int | None:
        """Layer index switching from compressed encoder to full-res SWA decoder."""
        if not self.kv_source_layer_ids:
            return None
        boundary = max(self.kv_source_layer_ids)
        if (
            0 < boundary < min(self.num_hidden_layers, len(self.compress_ratios))
            and self.compress_ratios[boundary] == 1
            and any(r > 1 for r in self.compress_ratios[:boundary])
        ):
            return boundary
        return None

    def cache_layer_configs(self, block_size: int) -> dict[str, KVCacheLayerConfig]:
        if block_size < 2 or block_size % 2 != 0:
            raise ValueError(
                f"DeepSeek-V4.1 requires an even block_size >= 2; got {block_size}"
            )
        specs: dict[str, KVCacheLayerConfig] = {}
        ced_start = self.ced_decoder_start
        enc_win_mgr = SlidingWindowManager.config(sliding_window=self.sliding_window)
        dec_win_mgr = SlidingWindowManager.config(
            sliding_window=self.sliding_window, bounded_replay=True
        )
        window_spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=WINDOW_SLOT_BYTES,
            head_size_v=0,
            dtype=torch.uint8,
            state_content_bytes=WINDOW_SLOT_BYTES,
        )
        for layer_id in range(self.num_hidden_layers):
            win_mgr = (
                dec_win_mgr
                if (ced_start is not None and layer_id >= ced_start)
                else enc_win_mgr
            )
            specs[self.window_name(layer_id)] = KVCacheLayerConfig(
                win_mgr, window_spec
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
        raw_layers = os.environ.get("VLLM_METAL_DSV41_ASYNC_EVAL_LAYERS", "8").strip()
        if raw_layers.lower() in ("", "off", "none"):
            async_layers: frozenset[int] = frozenset()
        else:
            async_layers = frozenset(
                int(tok.strip()) for tok in raw_layers.split(",") if tok.strip()
            )
        layer_specs = []
        for layer in inner.pipeline_layers:
            attn_hc = getattr(layer, "attn_hc", None)
            ffn_hc = getattr(layer, "ffn_hc", None)
            in_ln = getattr(layer, "input_layernorm", None)
            post_ln = getattr(layer, "post_attention_layernorm", None)
            if (
                attn_hc is None
                or ffn_hc is None
                or in_ln is None
                or post_ln is None
            ):
                layer_specs = []
                break
            attn_sc = attn_hc.scale if attn_hc.scale.dtype == mx.float32 else attn_hc.scale.astype(mx.float32)
            attn_bs = attn_hc.base if attn_hc.base.dtype == mx.float32 else attn_hc.base.astype(mx.float32)
            ffn_sc = ffn_hc.scale if ffn_hc.scale.dtype == mx.float32 else ffn_hc.scale.astype(mx.float32)
            ffn_bs = ffn_hc.base if ffn_hc.base.dtype == mx.float32 else ffn_hc.base.astype(mx.float32)
            layer_specs.append(
                (
                    layer,
                    int(layer.layer_idx),
                    layer.engram,
                    layer.self_attn,
                    layer.mlp,
                    attn_hc.fn,
                    attn_sc,
                    attn_bs,
                    in_ln.weight,
                    float(attn_hc.hc_eps),
                    float(in_ln.eps),
                    int(attn_hc.iters),
                    ffn_hc.fn,
                    ffn_sc,
                    ffn_bs,
                    post_ln.weight,
                    float(ffn_hc.hc_eps),
                    float(post_ln.eps),
                    int(ffn_hc.iters),
                )
            )
        object.__setattr__(self, "_decode_async_layers", async_layers)
        object.__setattr__(self, "_layer_specs", tuple(layer_specs))
        object.__setattr__(self, "_pre_mix_cache", {})
        object.__setattr__(self, "_dummy_win_cache", {})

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
        k_mod, _, _ = _dsv41_mlx_modules()

        inner._last_dspark_ced_skipped = False
        hc_mult = int(args.hc_mult)
        streams = mx.broadcast_to(
            h[:, :, None, :], (batch, length, hc_mult, args.hidden_size)
        )
        if length <= 80:
            pm_key = (batch, length)
            pre_mix = self._pre_mix_cache.get(pm_key)
            if pre_mix is None:
                pre_mix = mx.zeros((batch, length, hc_mult), dtype=mx.float32)
                pre_mix[..., 0] = 1.0
                mx.eval(pre_mix)
                if len(self._pre_mix_cache) > 128:
                    self._pre_mix_cache.clear()
                self._pre_mix_cache[pm_key] = pre_mix
            dummy_window_idx = self._dummy_win_cache.get(pm_key)
            if dummy_window_idx is None:
                dummy_window_idx = mx.zeros((batch, length, 0), dtype=mx.int32)
                mx.eval(dummy_window_idx)
                if len(self._dummy_win_cache) > 128:
                    self._dummy_win_cache.clear()
                self._dummy_win_cache[pm_key] = dummy_window_idx
        else:
            pre_mix = mx.zeros((batch, length, hc_mult), dtype=mx.float32)
            pre_mix[..., 0] = 1.0
            dummy_window_idx = mx.zeros((batch, length, 0), dtype=mx.int32)

        step_cache = _PagedStepCache(
            engram_cu_seqlens=runtime._step_engram_cu_seqlens,
            engram_history_batch=runtime._step_engram_history,
        )
        shared: dict[str, Any] = {}
        capture_aux = capture_dspark_aux or inner._capture_dspark_aux_override
        target_aux = set(args.dspark_target_layer_ids) if capture_aux else set()
        captured_aux: list[mx.array] = []

        ctx = runtime.context
        engram_ids = tuple(getattr(args, "engram_layer_ids", ()))
        ced_start = runtime.plan.ced_decoder_start
        keep_rows_np = runtime._resolve_ced_keep_rows(ced_start, engram_ids)
        ced_skip_all = keep_rows_np is not None and keep_rows_np.size == 0
        ced_compact = (
            keep_rows_np is not None
            and 0 < keep_rows_np.size < length
        )
        keep_idx_mx = (
            mx.array(keep_rows_np, dtype=mx.int32) if ced_compact else None
        )
        active_inputs = inputs
        layer_specs = self._layer_specs
        use_fused_hc = (
            bool(layer_specs)
            and hc_mult == 4
            and args.hidden_size > 0
            and (args.hidden_size % 128) == 0
            and h.dtype in (mx.bfloat16, mx.float16)
        )
        ops = get_ops() if use_fused_hc else None
        pending_prev: tuple[mx.array, mx.array, mx.array] | None = None

        def _flush_pending() -> None:
            nonlocal streams, pending_prev
            if pending_prev is not None:
                assert ops is not None
                px, pp, pc = pending_prev
                streams = ops.dsv41_hc_expand(px, streams, pp, pc)[0]
                pending_prev = None

        runtime.exit_compacted_decoder()
        try:
            if use_fused_hc:
                assert ops is not None
                engram_map = inner._engram_token_map
                norm_cls = k_mod.hc_collapse_rmsnorm
                async_layers = self._decode_async_layers
                for (
                    _layer,
                    layer_idx,
                    engram,
                    self_attn,
                    mlp,
                    attn_fn,
                    attn_scale,
                    attn_base,
                    in_ln_w,
                    attn_hc_eps,
                    in_ln_eps,
                    attn_iters,
                    ffn_fn,
                    ffn_scale,
                    ffn_base,
                    post_ln_w,
                    ffn_hc_eps,
                    post_ln_eps,
                    ffn_iters,
                ) in layer_specs:
                    if ced_start is not None and layer_idx == ced_start and (
                        ced_skip_all or ced_compact
                    ):
                        _flush_pending()
                        if (
                            engram is not None
                            and inputs is not None
                            and engram_map is not None
                        ):
                            streams = engram(
                                streams,
                                inputs,
                                step_cache,
                                token_map=engram_map,
                            )
                        if ced_skip_all:
                            if (
                                isinstance(self_attn, _PagedAttention)
                                and self_attn._is_kv_source
                            ):
                                normed = norm_cls(
                                    streams,
                                    pre_mix,
                                    in_ln_w,
                                    eps=in_ln_eps,
                                )
                                self_attn._compress_and_write_full(normed[0], shared)
                            inner._last_dspark_aux = []
                            inner._last_dspark_ced_skipped = True
                            return mx.zeros((batch, length, args.hidden_size), dtype=h.dtype)

                        assert keep_idx_mx is not None and keep_rows_np is not None
                        if isinstance(self_attn, _PagedAttention) and self_attn._is_kv_source:
                            h_comp_full = norm_cls(
                                streams,
                                pre_mix,
                                in_ln_w,
                                eps=in_ln_eps,
                            )
                            self_attn._compress_and_write_full(h_comp_full[0], shared)
                            shared.setdefault("_compress_done_layers", set()).add(layer_idx)

                        streams = streams[:, keep_idx_mx, :, :]
                        pre_mix = pre_mix[:, keep_idx_mx, :]
                        if inputs is not None:
                            active_inputs = inputs[:, keep_idx_mx]
                        k_len = int(keep_rows_np.size)
                        dummy_window_idx = mx.zeros((batch, k_len, 0), dtype=mx.int32)
                        runtime.enter_compacted_decoder(keep_rows_np)

                    if (
                        engram is not None
                        and active_inputs is not None
                        and engram_map is not None
                    ):
                        _flush_pending()
                        streams = engram(
                            streams,
                            active_inputs,
                            step_cache,
                            token_map=engram_map,
                        )

                    want_aux = layer_idx in target_aux
                    if pending_prev is not None:
                        px, pp, pc = pending_prev
                        hc1 = ops.dsv41_hc_fused(
                            streams,
                            pre_mix,
                            attn_fn,
                            attn_scale,
                            attn_base,
                            in_ln_w,
                            prev_x=px,
                            prev_post=pp,
                            prev_comb=pc,
                            hc_eps=attn_hc_eps,
                            norm_eps=in_ln_eps,
                            iters=attn_iters,
                            capture_aux=want_aux,
                        )
                    else:
                        hc1 = ops.dsv41_hc_fused(
                            streams,
                            pre_mix,
                            attn_fn,
                            attn_scale,
                            attn_base,
                            in_ln_w,
                            hc_eps=attn_hc_eps,
                            norm_eps=in_ln_eps,
                            iters=attn_iters,
                            capture_aux=want_aux,
                        )
                    streams, h_attn_in, attn_pre, attn_post, attn_comb = hc1[:5]
                    pending_prev = None
                    if want_aux:
                        captured_aux.append(hc1[5])

                    h_attn = self_attn(
                        h_attn_in,
                        start_pos=0,
                        window_idx=dummy_window_idx,
                        cache=step_cache,
                        shared=shared,
                    )
                    hc2 = ops.dsv41_hc_fused(
                        streams,
                        attn_pre,
                        ffn_fn,
                        ffn_scale,
                        ffn_base,
                        post_ln_w,
                        prev_x=h_attn,
                        prev_post=attn_post,
                        prev_comb=attn_comb,
                        hc_eps=ffn_hc_eps,
                        norm_eps=post_ln_eps,
                        iters=ffn_iters,
                        capture_aux=False,
                    )
                    streams, h_ffn_in, ffn_pre, ffn_post, ffn_comb = hc2[:5]
                    h_ffn = mlp(h_ffn_in, input_ids=active_inputs)
                    pending_prev = (h_ffn, ffn_post, ffn_comb)
                    pre_mix = ffn_pre
                    if (
                        layer_idx in async_layers
                        and not ced_skip_all
                        and int(streams.shape[1]) <= 80
                    ):
                        mx.async_eval(streams, pre_mix, h_ffn, ffn_post, ffn_comb)
                    elif (layer_idx & 7) == 7 and int(streams.shape[1]) >= 1024:
                        mx.eval(streams, pre_mix, h_ffn, ffn_post, ffn_comb)
            else:
                for layer in inner.pipeline_layers:
                    if ced_start is not None and layer.layer_idx == ced_start and (
                        ced_skip_all or ced_compact
                    ):
                        if (
                            layer.engram is not None
                            and inputs is not None
                            and inner._engram_token_map is not None
                        ):
                            streams = layer.engram(
                                streams,
                                inputs,
                                step_cache,
                                token_map=inner._engram_token_map,
                            )
                        attn_wrapper = layer.self_attn
                        if ced_skip_all:
                            if (
                                isinstance(attn_wrapper, _PagedAttention)
                                and attn_wrapper._is_kv_source
                            ):
                                normed = k_mod.hc_collapse_rmsnorm(
                                    streams,
                                    pre_mix,
                                    layer.input_layernorm.weight,
                                    eps=layer.input_layernorm.eps,
                                )
                                attn_wrapper._compress_and_write_full(normed[0], shared)
                            inner._last_dspark_aux = []
                            inner._last_dspark_ced_skipped = True
                            return mx.zeros((batch, length, args.hidden_size), dtype=h.dtype)

                        assert keep_idx_mx is not None and keep_rows_np is not None
                        if isinstance(attn_wrapper, _PagedAttention) and attn_wrapper._is_kv_source:
                            h_comp_full = k_mod.hc_collapse_rmsnorm(
                                streams,
                                pre_mix,
                                layer.input_layernorm.weight,
                                eps=layer.input_layernorm.eps,
                            )
                            attn_wrapper._compress_and_write_full(h_comp_full[0], shared)
                            shared.setdefault("_compress_done_layers", set()).add(layer.layer_idx)

                        streams = streams[:, keep_idx_mx, :, :]
                        pre_mix = pre_mix[:, keep_idx_mx, :]
                        if inputs is not None:
                            active_inputs = inputs[:, keep_idx_mx]
                        k_len = int(keep_rows_np.size)
                        dummy_window_idx = mx.zeros((batch, k_len, 0), dtype=mx.int32)
                        runtime.enter_compacted_decoder(keep_rows_np)

                    streams, pre_mix = layer(
                        streams,
                        pre_mix,
                        start_pos=0,
                        window_idx=dummy_window_idx,
                        cache=step_cache,
                        shared=shared,
                        input_ids=active_inputs,
                        token_map=inner._engram_token_map,
                        aux_out=captured_aux if layer.layer_idx in target_aux else None,
                    )
            _flush_pending()
        finally:
            runtime.exit_compacted_decoder()

        out = k_mod.hc_collapse_rmsnorm(
            streams,
            pre_mix,
            inner.norm.weight,
            eps=inner.norm.eps,
        )
        if ced_compact:
            assert keep_idx_mx is not None
            full_out = mx.zeros((batch, length, args.hidden_size), dtype=out.dtype)
            full_out[:, keep_idx_mx, :] = out
            out = full_out
            if captured_aux:
                full_aux: list[mx.array] = []
                for aux_arr in captured_aux:
                    if int(aux_arr.shape[1]) == length:
                        full_aux.append(aux_arr)
                    else:
                        buf = mx.zeros(
                            (batch, length, args.hidden_size), dtype=aux_arr.dtype
                        )
                        buf[:, keep_idx_mx, :] = aux_arr
                        full_aux.append(buf)
                captured_aux = full_aux
        inner._last_dspark_aux = captured_aux
        return out


def _is_mxfp8_qlinear_nax_ok(mod: Any, *, min_out_align: int = 32) -> bool:
    """Return True when ``mod`` is an unbiased MXFP8 projection eligible for NAX QMV."""
    if mod is None:
        return False
    if isinstance(mod, nn.QuantizedLinear):
        if (
            ("biases" in mod)
            or ("bias" in mod)
            or getattr(mod, "global_scale", None) is not None
        ):
            return False
    elif not (
        hasattr(mod, "weight")
        and hasattr(mod, "scales")
        and not hasattr(mod, "biases")
        and not hasattr(mod, "bias")
        and getattr(mod, "global_scale", None) is None
    ):
        return False
    w = getattr(mod, "weight", None)
    s = getattr(mod, "scales", None)
    if (
        w is None
        or s is None
        or getattr(mod, "mode", None) != "mxfp8"
        or getattr(mod, "bits", None) != 8
        or getattr(mod, "group_size", None) != 32
        or w.ndim != 2
        or s.ndim != 2
    ):
        return False
    return (int(w.shape[0]) % min_out_align) == 0 and ((int(w.shape[1]) * 4) % 128) == 0


def _dsv41_nax_qmv_enabled(ops: Any) -> bool:
    return (
        os.environ.get("VLLM_METAL_NAX_QMV", "1") != "0"
        and hasattr(ops, "dsv41_mxfp8_qmv")
        and hasattr(ops, "dsv41_mxfp8_swiglu_qmv")
        and hasattr(ops, "nax_ready")
        and bool(ops.nax_ready())
    )


def _mxfp8_exact_splitk_wk(mod: Any) -> int:
    if not _is_mxfp8_qlinear_nax_ok(mod, min_out_align=64):
        return 0
    n_out = int(mod.weight.shape[0])
    k_in = int(mod.weight.shape[1]) * 4
    if (k_in % 64) != 0:
        return 0
    tiles = n_out // 64
    if tiles * 2 > 480 or (k_in % 128) != 0:
        return 1
    split_k = 1
    while (
        split_k < 4
        and tiles * split_k * 2 <= 480
        and (k_in % (split_k * 128)) == 0
        and (k_in // (split_k * 2)) >= 256
    ):
        split_k *= 2
    return split_k if split_k in (1, 2, 4) else 0


class _PagedMoE(nn.Module):
    """Paged replacement dispatching small batches via custom MXFP4 MoE Metal kernels."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        _, l_mod, m_mod = _dsv41_mlx_modules()
        ops = get_ops()
        in_dim = int(inner.dim)
        gate = inner.gate
        num_experts_gate = int(gate.weight.shape[0])
        top_k = int(gate.top_k)
        sf = str(gate.score_func)
        score_fn_id = 0 if sf == "sigmoid" else (1 if sf == "softmax" else 2)
        bias_vl = getattr(gate, "bias_vl", None)
        img_id = getattr(gate, "image_token_id", None)
        has_vl_cfg = bias_vl is not None and img_id is not None and int(img_id) >= 0
        img_id_int = int(img_id) if img_id is not None else -1
        router_ok = (
            gate.weight.dtype in (mx.bfloat16, mx.float16, mx.float32)
            and 1 <= num_experts_gate <= _MOE_CUSTOM_MAX_EXPERTS
            and 1 <= top_k <= min(8, num_experts_gate)
            and (in_dim % 8) == 0
        )

        experts = getattr(inner, "experts", None)
        is_std_experts = type(experts) is l_mod.Experts and hasattr(experts, "switch_mlp")
        switch_mlp = experts.switch_mlp if is_std_experts else None
        shared_experts = inner.shared_experts if is_std_experts else None

        custom_mxfp4_ok = False
        gp = up = dp = None
        num_experts = inter_dim = 0
        limit = 0.0
        gu_tiles_256 = gu_tiles_64 = 0
        dn_tiles_256 = dn_tiles_64 = 0
        nax_gu_tiles = nax_dn_tiles = 0
        dn_256_ok = False
        if switch_mlp is not None:
            gp = getattr(switch_mlp, "gate_proj", None)
            up = getattr(switch_mlp, "up_proj", None)
            dp = getattr(switch_mlp, "down_proj", None)
            qswitch_cls = m_mod.QuantizedSwitchLinear
            if (
                isinstance(gp, qswitch_cls)
                and isinstance(up, qswitch_cls)
                and isinstance(dp, qswitch_cls)
                and gp.mode == "mxfp4"
                and up.mode == "mxfp4"
                and dp.mode == "mxfp4"
                and gp.bits == 4
                and up.bits == 4
                and dp.bits == 4
                and gp.group_size == 32
                and up.group_size == 32
                and dp.group_size == 32
                and "biases" not in gp
                and "biases" not in up
                and "biases" not in dp
                and gp.global_scale is None
                and up.global_scale is None
                and dp.global_scale is None
            ):
                num_experts = int(gp["weight"].shape[0])
                inter_dim = int(gp["weight"].shape[1])
                if (
                    num_experts <= _MOE_CUSTOM_MAX_EXPERTS
                    and (in_dim % 32) == 0
                    and (inter_dim % 32) == 0
                ):
                    custom_mxfp4_ok = True
                    limit = float(getattr(switch_mlp.activation, "limit", 0.0))
                    gu_tiles_256 = (inter_dim + 31) // 32
                    gu_tiles_64 = (inter_dim + 7) // 8
                    dn_256_ok = inter_dim <= 1152 and (inter_dim % 32) == 0
                    dn_tiles_256 = (in_dim + 63) // 64
                    dn_tiles_64 = (in_dim + 7) // 8
                    nax_gu_tiles = (inter_dim + 15) // 16
                    nax_dn_tiles = (in_dim + 31) // 32

        sharding_group = inner.sharding_group
        is_sharded = sharding_group is not None and sharding_group.size() > 1
        gp_w = gp["weight"] if custom_mxfp4_ok else None
        gp_s = gp["scales"] if custom_mxfp4_ok else None
        up_w = up["weight"] if custom_mxfp4_ok else None
        up_s = up["scales"] if custom_mxfp4_ok else None
        dp_w = dp["weight"] if custom_mxfp4_ok else None
        dp_s = dp["scales"] if custom_mxfp4_ok else None
        nax_qmv_ok = _dsv41_nax_qmv_enabled(ops)
        nax_moe_ok = (
            custom_mxfp4_ok
            and os.environ.get("VLLM_METAL_NAX_MOE", "1") != "0"
            and hasattr(ops, "nax_ready")
            and bool(ops.nax_ready())
        )
        nax_moe_min_routes = max(
            5, int(os.environ.get("VLLM_METAL_NAX_MOE_MIN_ROUTES", "5"))
        )
        nax_moe_min_p = max(
            nax_moe_min_routes,
            int(os.environ.get("VLLM_METAL_NAX_MOE_MIN_P", "256")),
        )
        sh_f = getattr(shared_experts, "_gate_up_fused", None)
        sh_dn = getattr(shared_experts, "down_proj", None)
        sh_limit = float(
            getattr(getattr(shared_experts, "activation", None), "limit", limit)
        )
        sh_gu_nax_ok = nax_qmv_ok and _is_mxfp8_qlinear_nax_ok(sh_f, min_out_align=32)
        sh_gu_exact_wk = _mxfp8_exact_splitk_wk(sh_f) if sh_gu_nax_ok else 0
        sh_dn_nax_ok = nax_qmv_ok and _is_mxfp8_qlinear_nax_ok(sh_dn, min_out_align=32)
        sh_dn_exact_wk = _mxfp8_exact_splitk_wk(sh_dn) if sh_dn_nax_ok else 0

        set_attr = object.__setattr__
        set_attr(self, "_inner_ref", inner)
        set_attr(self, "_ops", ops)
        set_attr(self, "_l_mod", l_mod)
        set_attr(self, "_in_dim", in_dim)
        set_attr(self, "_gate", gate)
        set_attr(self, "_gate_w", gate.weight)
        set_attr(self, "_gate_bias", getattr(gate, "e_score_correction_bias", None))
        set_attr(self, "_router_ok", router_ok)
        set_attr(self, "_score_fn_id", score_fn_id)
        set_attr(self, "_bias_vl", bias_vl)
        set_attr(self, "_has_vl_cfg", has_vl_cfg)
        set_attr(self, "_img_id", img_id_int)
        set_attr(self, "_gate_temp", float(gate.gate_temp))
        set_attr(self, "_norm_topk_prob", bool(gate.norm_topk_prob))
        set_attr(self, "_route_scale", float(gate.route_scale))
        set_attr(self, "_is_std_experts", is_std_experts)
        set_attr(self, "_switch_mlp", switch_mlp)
        set_attr(self, "_shared_experts", shared_experts)
        set_attr(self, "_custom_mxfp4_ok", custom_mxfp4_ok)
        set_attr(self, "_gp", gp)
        set_attr(self, "_up", up)
        set_attr(self, "_dp", dp)
        set_attr(self, "_gp_w", gp_w)
        set_attr(self, "_gp_s", gp_s)
        set_attr(self, "_up_w", up_w)
        set_attr(self, "_up_s", up_s)
        set_attr(self, "_dp_w", dp_w)
        set_attr(self, "_dp_s", dp_s)
        set_attr(self, "_num_experts", num_experts)
        set_attr(self, "_top_k", top_k)
        set_attr(self, "_limit", limit)
        set_attr(self, "_gu_tiles_256", gu_tiles_256)
        set_attr(self, "_gu_tiles_64", gu_tiles_64)
        set_attr(self, "_dn_256_ok", dn_256_ok)
        set_attr(self, "_dn_tiles_256", dn_tiles_256)
        set_attr(self, "_dn_tiles_64", dn_tiles_64)
        set_attr(self, "_nax_gu_tiles", nax_gu_tiles)
        set_attr(self, "_nax_dn_tiles", nax_dn_tiles)
        set_attr(self, "_nax_moe_ok", nax_moe_ok)
        set_attr(self, "_nax_moe_min_routes", nax_moe_min_routes)
        set_attr(self, "_nax_moe_min_p", nax_moe_min_p)
        set_attr(self, "_sharding_group", sharding_group)
        set_attr(self, "_is_sharded", is_sharded)
        set_attr(self, "_sh_limit", sh_limit)
        set_attr(self, "_sh_gu_nax_ok", sh_gu_nax_ok)
        set_attr(self, "_sh_gu_exact_wk", sh_gu_exact_wk)
        set_attr(self, "_sh_dn_nax_ok", sh_dn_nax_ok)
        set_attr(self, "_sh_dn_exact_wk", sh_dn_exact_wk)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            if "inner" not in self:
                raise
            return getattr(self["inner"], name)

    def _route_gate(
        self, flat: mx.array, input_ids: mx.array | None
    ) -> tuple[mx.array, mx.array]:
        if self._router_ok and flat.dtype in (mx.bfloat16, mx.float16):
            has_vl = self._has_vl_cfg and input_ids is not None
            return self._ops.dsv41_router_gate_topk(
                flat,
                self._gate_w,
                self._gate_bias,
                bias_vl=self._bias_vl if has_vl else None,
                input_ids=input_ids.reshape(-1) if has_vl else None,
                top_k=self._top_k,
                image_token_id=self._img_id,
                score_func=self._score_fn_id,
                gate_temp=self._gate_temp,
                norm_topk_prob=self._norm_topk_prob,
                route_scale=self._route_scale,
            )
        return self._gate(flat, input_ids=input_ids)

    def _run_shared_experts(self, flat: mx.array) -> mx.array:
        sh = self._shared_experts
        f = getattr(sh, "_gate_up_fused", None)
        if (
            f is not None
            and hasattr(self._ops, "dsv41_swiglu_split")
            and flat.dtype in (mx.bfloat16, mx.float16, mx.float32)
        ):
            m_rows = int(flat.shape[0])
            if (
                self._sh_gu_nax_ok
                and 1 <= m_rows <= 10
                and flat.dtype in (mx.bfloat16, mx.float16)
            ):
                inter = self._ops.dsv41_mxfp8_swiglu_qmv(
                    flat, f.weight, f.scales, self._sh_limit
                )
            elif (
                self._sh_gu_exact_wk in (1, 2, 4)
                and 11 <= m_rows <= 32
                and flat.dtype in (mx.bfloat16, mx.float16)
            ):
                inter = self._ops.dsv41_mxfp8_swiglu_qmv(
                    flat, f.weight, f.scales, self._sh_limit, self._sh_gu_exact_wk, True
                )
            else:
                gu = mx.quantized_matmul(
                    flat,
                    f.weight,
                    f.scales,
                    transpose=True,
                    group_size=f.group_size,
                    bits=f.bits,
                    mode=f.mode,
                )
                sh_limit = float(
                    getattr(getattr(sh, "activation", None), "limit", self._limit)
                )
                inter = self._ops.dsv41_swiglu_split(gu, sh_limit)
                if inter.dtype != flat.dtype:
                    inter = inter.astype(flat.dtype)
            dn = getattr(sh, "down_proj", None)
            if (
                self._sh_dn_nax_ok
                and 5 <= m_rows <= 10
                and inter.dtype in (mx.bfloat16, mx.float16)
            ):
                return self._ops.dsv41_mxfp8_qmv(
                    inter, dn.weight, dn.scales, 4, False
                )
            if (
                self._sh_dn_exact_wk in (1, 2, 4)
                and (m_rows == 4 or 11 <= m_rows <= 32)
                and inter.dtype in (mx.bfloat16, mx.float16)
            ):
                return self._ops.dsv41_mxfp8_qmv(
                    inter, dn.weight, dn.scales, self._sh_dn_exact_wk, True
                )
            if (
                isinstance(dn, nn.QuantizedLinear)
                and ("biases" not in dn)
                and ("bias" not in dn)
                and getattr(dn, "global_scale", None) is None
            ):
                return mx.quantized_matmul(
                    inter,
                    dn.weight,
                    dn.scales,
                    transpose=True,
                    group_size=dn.group_size,
                    bits=dn.bits,
                    mode=dn.mode,
                )
            return sh.down_proj(inter)
        return sh(flat)

    def __call__(
        self, x: mx.array, input_ids: mx.array | None = None
    ) -> mx.array:
        if not self._is_std_experts:
            return self._inner_ref(x, input_ids=input_ids)

        shape = x.shape
        ndim = len(shape)
        if ndim == 2:
            t_tokens = int(shape[0])
        elif ndim == 3:
            t_tokens = int(shape[0]) * int(shape[1])
        elif ndim <= 1:
            t_tokens = 1
        else:
            t_tokens = int(math.prod(shape[:-1]))

        flat = x.reshape(-1, self._in_dim)
        if (
            not self._custom_mxfp4_ok
            or t_tokens <= 0
            or t_tokens > _MOE_CUSTOM_MAX_TOKENS
            or t_tokens * self._top_k > _MOE_CUSTOM_MAX_ROUTES
        ):
            indices, weights = self._route_gate(flat, input_ids)
            routed = self._switch_mlp(flat, indices)
            shared_out = self._run_shared_experts(flat)
            out = (
                self._l_mod._moe_combine_with_shared(routed, weights, shared_out)
                .reshape(shape)
                .astype(x.dtype)
            )
            if self._is_sharded:
                out = mx.distributed.all_sum(out, group=self._sharding_group)
            return out

        ops = self._ops
        use_256 = t_tokens >= 2
        gu_tiles_x = self._gu_tiles_256 if use_256 else self._gu_tiles_64
        use_dn_256 = use_256 and self._dn_256_ok
        dn_tiles_x = self._dn_tiles_256 if use_dn_256 else self._dn_tiles_64
        dn_threads = 256 if use_dn_256 else 64
        use_nax_moe = (
            self._nax_moe_ok
            and (t_tokens * self._top_k) >= self._nax_moe_min_p
            and bool(ops.nax_ready())
        )
        nax_gu_tiles = self._nax_gu_tiles if use_nax_moe else 0
        nax_dn_tiles = self._nax_dn_tiles if use_nax_moe else 0
        nax_min_routes = self._nax_moe_min_routes if use_nax_moe else 5

        if self._router_ok and t_tokens <= 10 and flat.dtype in (mx.bfloat16, mx.float16):
            has_vl = self._has_vl_cfg and input_ids is not None
            weights, c_exp, c_pairs, p_to_out, indirect_args = (
                ops.dsv41_router_gate_topk_grouped(
                    flat,
                    self._gate_w,
                    self._gate_bias,
                    gu_tiles_x,
                    dn_tiles_x,
                    bias_vl=self._bias_vl if has_vl else None,
                    input_ids=input_ids.reshape(-1) if has_vl else None,
                    top_k=self._top_k,
                    image_token_id=self._img_id,
                    score_func=self._score_fn_id,
                    gate_temp=self._gate_temp,
                    norm_topk_prob=self._norm_topk_prob,
                    route_scale=self._route_scale,
                    nax_gu_tiles_x=nax_gu_tiles,
                    nax_dn_tiles_x=nax_dn_tiles,
                    nax_min_routes=nax_min_routes,
                )
            )
        else:
            indices, weights = self._route_gate(flat, input_ids)
            c_exp, c_pairs, p_to_out, indirect_args = (
                ops.dsv41_moe_group_routes_indirect(
                    indices,
                    self._num_experts,
                    gu_tiles_x,
                    dn_tiles_x,
                    nax_gu_tiles_x=nax_gu_tiles,
                    nax_dn_tiles_x=nax_dn_tiles,
                    nax_min_routes=nax_min_routes,
                )
            )
        inter = ops.dsv41_mxfp4_moe_gate_up_swiglu(
            flat,
            self._gp_w,
            self._gp_s,
            self._up_w,
            self._up_s,
            c_exp,
            c_pairs,
            self._top_k,
            self._limit,
            indirect_args=indirect_args,
        )
        expert_out = ops.dsv41_mxfp4_moe_down(
            inter,
            self._dp_w,
            self._dp_s,
            c_exp,
            c_pairs,
            indirect_args=indirect_args,
            kernel_threads=dn_threads,
        )
        shared_out = self._run_shared_experts(flat)
        out = ops.dsv41_moe_combine(
            expert_out,
            weights,
            p_to_out,
            shared_out=shared_out,
        ).reshape(shape)
        if self._is_sharded:
            out = mx.distributed.all_sum(out, group=self._sharding_group)
        return out


class _PagedAttention(nn.Module):
    """Paged replacement for ``deepseek_v41.layers.Attention``."""

    def __init__(
        self, inner: nn.Module, layer_id: int, runtime: DSV41PagedAttentionRuntime
    ) -> None:
        super().__init__()
        self.inner = inner
        self.layer_id = layer_id
        _, l_mod, m_mod = _dsv41_mlx_modules()
        ops = get_ops()
        rope_mscale = float(inner.rope.mscale)
        sinks_f32 = getattr(inner, "_sinks_f32", None)
        if sinks_f32 is None:
            sinks_f32 = inner.sinks.astype(mx.float32)
        inv_rope_mscale = float(getattr(inner, "_inv_rope_mscale", 1.0 / rope_mscale))
        o_a = inner.o_a_proj
        use_grouped_oa = (
            isinstance(o_a, (m_mod.QuantizedSwitchLinear, m_mod.SwitchLinear))
            and "bias" not in o_a
        )
        oa_is_qswitch = isinstance(o_a, m_mod.QuantizedSwitchLinear)
        sharding_group = inner.sharding_group
        is_sharded = sharding_group is not None and sharding_group.size() > 1
        ced_start = runtime.plan.ced_decoder_start
        win_name = runtime.plan.window_name(layer_id)
        groups_map = getattr(runtime, "_groups", {})
        win_group = groups_map.get(win_name)
        oa_w = o_a["weight"] if use_grouped_oa else None
        oa_s = o_a["scales"] if (use_grouped_oa and oa_is_qswitch) else None
        oa_b = o_a.get("biases") if (use_grouped_oa and oa_is_qswitch) else None
        oa_gs = o_a.group_size if (use_grouped_oa and oa_is_qswitch) else 0
        oa_bits = o_a.bits if (use_grouped_oa and oa_is_qswitch) else 0
        oa_mode = o_a.mode if (use_grouped_oa and oa_is_qswitch) else ""
        oa_gscale = o_a.global_scale if (use_grouped_oa and oa_is_qswitch) else None
        oa_wt = None if (not use_grouped_oa or oa_is_qswitch) else oa_w.swapaxes(-1, -2)
        oa_use_grouped_nax = (
            os.environ.get("VLLM_METAL_GROUPED_PROJ_OA", "1") != "0"
            and use_grouped_oa
            and oa_is_qswitch
            and oa_b is None
            and oa_gscale is None
            and oa_mode == "mxfp8"
            and oa_bits == 8
            and oa_gs == 32
            and oa_w is not None
            and (int(oa_w.shape[1]) % 32) == 0
            and ((int(oa_w.shape[2]) * 4) % 128) == 0
            and hasattr(ops, "dsv41_mxfp8_grouped_proj")
            and hasattr(ops, "nax_ready")
            and bool(ops.nax_ready())
        )
        fused_qk = getattr(inner, "_q_a_kv_fused", None)
        nax_qmv_ok = _dsv41_nax_qmv_enabled(ops)
        fqk_nax_ok = nax_qmv_ok and _is_mxfp8_qlinear_nax_ok(fused_qk, min_out_align=32)
        fqk_exact_wk = _mxfp8_exact_splitk_wk(fused_qk) if fqk_nax_ok else 0
        qb_nax_ok = nax_qmv_ok and _is_mxfp8_qlinear_nax_ok(inner.q_b_proj, min_out_align=32)
        qb_exact_wk = _mxfp8_exact_splitk_wk(inner.q_b_proj) if qb_nax_ok else 0
        ob_nax_ok = nax_qmv_ok and _is_mxfp8_qlinear_nax_ok(inner.o_b_proj, min_out_align=32)
        qb_w = inner.q_b_proj.weight if qb_nax_ok else None
        qb_s = inner.q_b_proj.scales if qb_nax_ok else None
        ob_exact_wk = _mxfp8_exact_splitk_wk(inner.o_b_proj) if ob_nax_ok else 0
        ob_w = inner.o_b_proj.weight if ob_nax_ok else None
        ob_s = inner.o_b_proj.scales if ob_nax_ok else None

        set_attr = object.__setattr__
        set_attr(self, "runtime", runtime)
        set_attr(self, "_inner_ref", inner)
        set_attr(self, "_ops", ops)
        set_attr(self, "_l_mod", l_mod)
        set_attr(self, "_fused_qk", getattr(inner, "_q_a_kv_fused", None))
        set_attr(self, "_q_a_norm", inner.q_a_norm)
        set_attr(self, "_q_b_proj", inner.q_b_proj)
        set_attr(self, "_kv_norm_w", inner.kv_norm.weight)
        set_attr(self, "_o_b_proj", inner.o_b_proj)
        set_attr(self, "_q_lora_rank", int(inner.q_lora_rank))
        set_attr(self, "_num_heads", int(inner.num_heads))
        set_attr(self, "_head_dim", int(inner.head_dim))
        set_attr(self, "_o_groups", int(inner.o_groups))
        set_attr(self, "_head_scale", float(inner.head_dim**-0.5))
        set_attr(self, "_rope_freqs", inner.rope._freqs)
        set_attr(self, "_rope_mscale", rope_mscale)
        set_attr(self, "_inv_rope_mscale", inv_rope_mscale)
        set_attr(self, "_sinks_f32", sinks_f32)
        set_attr(self, "_kv_norm_eps", float(inner.kv_norm.eps))
        set_attr(self, "_ratio", inner.ratio)
        set_attr(self, "_is_kv_source", bool(inner.is_kv_source))
        set_attr(self, "_is_index_source", bool(inner.is_index_source))
        set_attr(self, "_indexer", getattr(inner, "indexer", None))
        set_attr(self, "_win_name", win_name)
        set_attr(self, "_win_group", win_group)
        set_attr(self, "_sliding_window", int(runtime.plan.sliding_window))
        set_attr(
            self,
            "_use_replay_floor",
            bool(ced_start is not None and layer_id >= ced_start),
        )
        set_attr(self, "_use_grouped_oa", use_grouped_oa)
        set_attr(self, "_oa_is_qswitch", oa_is_qswitch)
        set_attr(self, "_oa_w", oa_w)
        set_attr(self, "_oa_s", oa_s)
        set_attr(self, "_oa_b", oa_b)
        set_attr(self, "_oa_gs", oa_gs)
        set_attr(self, "_oa_bits", oa_bits)
        set_attr(self, "_oa_mode", oa_mode)
        set_attr(self, "_oa_gscale", oa_gscale)
        set_attr(self, "_oa_wt", oa_wt)
        set_attr(self, "_oa_fast_ok", oa_use_grouped_nax)
        set_attr(self, "_oa_use_grouped_nax", oa_use_grouped_nax)
        set_attr(self, "_fqk_nax_ok", fqk_nax_ok)
        set_attr(self, "_fqk_exact_wk", fqk_exact_wk)
        set_attr(self, "_qb_nax_ok", qb_nax_ok)
        set_attr(self, "_qb_exact_wk", qb_exact_wk)
        set_attr(self, "_qb_w", qb_w)
        set_attr(self, "_qb_s", qb_s)
        set_attr(self, "_ob_nax_ok", ob_nax_ok)
        set_attr(self, "_ob_exact_wk", ob_exact_wk)
        set_attr(self, "_ob_w", ob_w)
        set_attr(self, "_ob_s", ob_s)
        set_attr(self, "_sharding_group", sharding_group)
        set_attr(self, "_is_sharded", is_sharded)
        set_attr(self, "_comp_kv_gate_cache", None)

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
            return self._inner_ref(
                x, start_pos=start_pos, window_idx=window_idx, cache=cache, shared=shared
            )

        runtime = self.runtime
        attn = self._inner_ref
        ops = self._ops
        batch, t_count, _ = x.shape
        if batch != 1:
            raise RuntimeError(
                f"DSV41 paged attention expects packed batch=1, got {batch}"
            )
        if t_count == 0:
            return mx.zeros_like(x)

        x_2d = x[0]
        req_ids_per_tok, query_pos, max_end_pos, _ = runtime._token_meta()
        rope_scale = 1.0
        rope_mscale = self._rope_mscale
        rope_freqs = self._rope_freqs
        runtime_dtype = runtime.dtype

        # 1. Q & window KV projection + fused YarnRoPE & MXFP8 window scatter
        fused_qk = self._fused_qk
        if fused_qk is not None:
            if (
                self._fqk_nax_ok
                and 9 <= t_count <= 10
                and x_2d.dtype in (mx.bfloat16, mx.float16)
            ):
                qkv = ops.dsv41_mxfp8_qmv(
                    x_2d, fused_qk.weight, fused_qk.scales, 8, False
                )
            elif (
                self._fqk_exact_wk in (1, 2, 4)
                and (4 <= t_count <= 8 or 11 <= t_count <= 32)
                and x_2d.dtype in (mx.bfloat16, mx.float16)
            ):
                qkv = ops.dsv41_mxfp8_qmv(
                    x_2d, fused_qk.weight, fused_qk.scales, self._fqk_exact_wk, True
                )
            else:
                qkv = mx.quantized_matmul(
                    x_2d,
                    fused_qk.weight,
                    fused_qk.scales,
                    transpose=True,
                    group_size=fused_qk.group_size,
                    bits=fused_qk.bits,
                    mode=fused_qk.mode,
                )
            q_raw = qkv[..., : self._q_lora_rank]
            kv_raw = qkv[..., self._q_lora_rank :]
        else:
            q_raw = attn.q_a_proj(x_2d)
            kv_raw = attn.kv_proj(x_2d)

        q_residual = self._q_a_norm(q_raw)
        if (
            self._qb_nax_ok
            and 5 <= t_count <= 10
            and q_residual.dtype in (mx.bfloat16, mx.float16)
        ):
            q = ops.dsv41_mxfp8_qmv(
                q_residual, self._qb_w, self._qb_s, 4, False
            ).reshape(t_count, self._num_heads, self._head_dim)
        elif (
            self._qb_exact_wk in (1, 2, 4)
            and (t_count == 4 or 11 <= t_count <= 16)
            and q_residual.dtype in (mx.bfloat16, mx.float16)
        ):
            q = ops.dsv41_mxfp8_qmv(
                q_residual, self._qb_w, self._qb_s, self._qb_exact_wk, True
            ).reshape(t_count, self._num_heads, self._head_dim)
        else:
            q = self._q_b_proj(q_residual).reshape(
                t_count, self._num_heads, self._head_dim
            )
        q_in = q if q.dtype == runtime_dtype else q.astype(runtime_dtype)
        q = ops.dsv41_paged_rope(
            q_in,
            query_pos,
            rope_freqs,
            scale=rope_scale,
            mscale=rope_mscale,
            inverse=False,
        )

        win_group = self._win_group
        if win_group is None:
            win_group = runtime._groups[self._win_name]
        win_slot_mapping, win_block_tables = runtime._group_meta(win_group)
        win_view = runtime.window_views[self.layer_id]
        kv_in = kv_raw if kv_raw.dtype == runtime_dtype else kv_raw.astype(runtime_dtype)
        updated_win = ops.dsv41_kv_norm_rope_write_window(
            kv_in,
            self._kv_norm_w,
            win_view,
            win_slot_mapping,
            query_pos,
            rope_freqs,
            self._kv_norm_eps,
            rope_scale=rope_scale,
            mscale=rope_mscale,
        )
        runtime.window_views[self.layer_id] = updated_win

        # 2. Compressed full cache + sparse indexer
        full_cache: mx.array | None = None
        full_block_tables: mx.array | None = None
        topk_indices: mx.array | None = None

        if self._ratio:
            if self._is_kv_source and self.layer_id not in shared.get(
                "_compress_done_layers", ()
            ):
                self._compress_and_write_full(x_2d, shared)
            if self._is_index_source:
                self._run_indexer(
                    x_2d,
                    q_residual,
                    query_pos=query_pos,
                    req_ids_per_tok=req_ids_per_tok,
                    max_end_pos=max_end_pos,
                    single_offset=None,
                    shared=shared,
                )
            full_cache = shared.get("full_cache")
            full_block_tables = shared.get("full_block_tables")
            topk_indices = shared.get("topk_idx")

        replay_starts = (
            runtime._step_decoder_floors_mx if self._use_replay_floor else None
        )

        # 3. Paged sparse MLA with sink + MXFP8 window + FP4 compressed top-k + inv RoPE epilogue
        out = ops.dsv41_paged_sparse_mla(
            q,
            self._sinks_f32,
            updated_win,
            win_block_tables,
            req_ids_per_tok,
            query_pos,
            self._sliding_window,
            self._head_scale,
            full_cache=full_cache,
            full_block_tables=full_block_tables,
            topk_indices=topk_indices,
            rope_freqs=rope_freqs,
            rope_scale=rope_scale,
            rope_inv_mscale=self._inv_rope_mscale,
            replay_starts=replay_starts,
            out_groups=self._o_groups if self._use_grouped_oa else 0,
        )
        if self._use_grouped_oa:
            if self._oa_is_qswitch:
                if self._oa_use_grouped_nax and t_count <= 32:
                    out_grouped = ops.dsv41_mxfp8_grouped_proj(
                        out, self._oa_w, self._oa_s
                    )
                else:
                    out_grouped = mx.quantized_matmul(
                        out,
                        self._oa_w,
                        self._oa_s,
                        self._oa_b,
                        transpose=True,
                        group_size=self._oa_gs,
                        bits=self._oa_bits,
                        mode=self._oa_mode,
                        global_scale=self._oa_gscale,
                    ).swapaxes(0, 1)
            else:
                out_grouped = (out @ self._oa_wt).swapaxes(0, 1)
        else:
            out_grouped = self._l_mod.apply_o_a_proj(
                attn.o_a_proj,
                out.astype(x_2d.dtype).reshape(t_count, self._o_groups, -1),
                attn._group_ids,
            )
        ob_in = out_grouped.reshape(1, t_count, -1)
        if (
            self._ob_nax_ok
            and 5 <= t_count <= 10
            and ob_in.dtype in (mx.bfloat16, mx.float16)
        ):
            result = ops.dsv41_mxfp8_qmv(ob_in, self._ob_w, self._ob_s, 4, False)
        elif (
            self._ob_exact_wk in (1, 2, 4)
            and (t_count == 4 or 11 <= t_count <= 32)
            and ob_in.dtype in (mx.bfloat16, mx.float16)
        ):
            result = ops.dsv41_mxfp8_qmv(
                ob_in, self._ob_w, self._ob_s, self._ob_exact_wk, True
            )
        else:
            result = self._o_b_proj(ob_in)
        if self._is_sharded:
            result = mx.distributed.all_sum(result, group=self._sharding_group)
        return result

    def _compress_and_write_full(
        self,
        x_2d: mx.array,
        shared: dict[str, Any],
    ) -> None:
        attn = self._inner_ref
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
        hit_ends = runtime._step_prefix_hit_ends

        if len(step_req_ids) != len(spans):
            raise RuntimeError(
                f"DSV41 request metadata mismatch: {len(step_req_ids)} req_ids vs "
                f"{len(spans)} request_spans"
            )

        if ratio == 1:
            entry_pos_parts: list[np.ndarray] = []
            entry_slot_parts: list[np.ndarray] = []
            for r_idx, (seg_idx, req_start, tok_lo, tok_hi) in enumerate(spans):
                seg_len = tok_hi - tok_lo
                if seg_len <= 0:
                    continue
                pos_np = np.arange(req_start, req_start + seg_len, dtype=np.int32)
                bt_np = np.asarray(full_group.block_tables[seg_idx], dtype=np.int32)
                slots_np = (
                    bt_np[pos_np // entries_per_block] * entries_per_block
                    + (pos_np % entries_per_block)
                )
                hit_end = hit_ends[r_idx] if r_idx < len(hit_ends) else 0
                if hit_end > 0:
                    slots_np = np.where(pos_np < hit_end, -1, slots_np)
                entry_pos_parts.append(pos_np)
                entry_slot_parts.append(slots_np)
            latent = comp.kv_norm(comp.kv_proj(x_2d))
            entry_pos = (
                mx.array(np.concatenate(entry_pos_parts), dtype=mx.int32)
                if entry_pos_parts
                else mx.zeros((0,), dtype=mx.int32)
            )
            entry_slots = (
                mx.array(np.concatenate(entry_slot_parts), dtype=mx.int32)
                if entry_slot_parts
                else mx.zeros((0,), dtype=mx.int32)
            )
        else:
            if ratio != 2:
                raise NotImplementedError(
                    f"DSV41 paged compression only supports ratio 1 or 2, got {ratio}"
                )
            h_f32 = x_2d.astype(mx.float32)
            if (
                isinstance(comp.kv_proj, nn.Linear)
                and isinstance(comp.gate_proj, nn.Linear)
                and "bias" not in comp.kv_proj
                and "bias" not in comp.gate_proj
            ):
                kv_w = comp.kv_proj.weight
                gate_w = comp.gate_proj.weight
                cache_key = (id(kv_w), id(gate_w))
                cached_w = self._comp_kv_gate_cache
                if cached_w is not None and cached_w[0] == cache_key:
                    w_cat_t = cached_w[1]
                else:
                    w_cat_t = mx.contiguous(
                        mx.concatenate([kv_w, gate_w], axis=0).astype(mx.float32).T
                    )
                    mx.eval(w_cat_t)
                    object.__setattr__(self, "_comp_kv_gate_cache", (cache_key, w_cat_t))
                kv_gate = h_f32 @ w_cat_t
                split_dim = int(kv_w.shape[0])
                kv_all = kv_gate[:, :split_dim]
                gate_all = kv_gate[:, split_dim:]
            else:
                kv_all = comp.kv_proj(h_f32)
                gate_all = comp.gate_proj(h_f32)

            def _build_r2_spans() -> tuple[tuple[np.ndarray, int], ...]:
                return tuple(
                    (
                        np.asarray(full_group.block_tables[seg_idx], dtype=np.int32),
                        hit_ends[r_idx] if r_idx < len(hit_ends) else 0,
                    )
                    for r_idx, (seg_idx, _, _, _) in enumerate(spans)
                )

            r2_spans = runtime._per_forward(("comp_r2_spans", full_group_idx), _build_r2_spans)
            pair_kvs: list[mx.array] = []
            pair_gates: list[mx.array] = []
            pair_specs: list[tuple[int, int, int]] = []
            stored_even = False

            for r_idx, (_, req_start, tok_lo, tok_hi) in enumerate(spans):
                req_id = step_req_ids[r_idx]
                key = (self.layer_id, req_id)
                even_cache = runtime._even_proj_by_req.setdefault(key, {})
                seg_len = tok_hi - tok_lo
                req_end = req_start + seg_len

                kv_r = kv_all[tok_lo:tok_hi]
                gate_r = gate_all[tok_lo:tok_hi]

                # Prune stale even entries well behind the active tip while
                # preserving recent even positions for speculative rejection rollback.
                prune_before = max(0, req_start - 8)
                for stale_pos in [p for p in even_cache if p < prune_before]:
                    even_cache.pop(stale_pos, None)
                keep_from = max(req_start, req_end - 8)
                first_kept = keep_from + (keep_from % 2)
                for abs_p in range(first_kept, req_end, 2):
                    local_i = abs_p - req_start
                    even_cache[abs_p] = (kv_r[local_i], gate_r[local_i])
                    stored_even = True

                _, hit_end = r2_spans[r_idx]
                if req_start % 2 == 1:
                    prev_pair = even_cache.get(req_start - 1)
                    if prev_pair is not None:
                        kv_seq = mx.concatenate([prev_pair[0][None, :], kv_r], axis=0)
                        gate_seq = mx.concatenate([prev_pair[1][None, :], gate_r], axis=0)
                        first_entry = (req_start - 1) // 2
                    elif req_start - 1 < hit_end and int(kv_r.shape[0]) > 1:
                        kv_seq = kv_r[1:]
                        gate_seq = gate_r[1:]
                        first_entry = (req_start + 1) // 2
                    elif req_start - 1 < hit_end:
                        kv_seq = kv_r[:0]
                        gate_seq = gate_r[:0]
                        first_entry = (req_start + 1) // 2
                    else:
                        raise RuntimeError(
                            f"DSV41 ratio=2 compressor missing pre-step even token "
                            f"{req_start - 1} for request {req_id!r} at layer {self.layer_id}"
                        )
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
                    pair_specs.append((r_idx, first_entry, num_pairs))

            if stored_even:
                runtime._pending_eval_arrays.append(kv_all)
                runtime._pending_eval_arrays.append(gate_all)

            if pair_kvs:
                pkv = pair_kvs[0] if len(pair_kvs) == 1 else mx.concatenate(pair_kvs, axis=0)
                pgate = (
                    pair_gates[0]
                    if len(pair_gates) == 1
                    else mx.concatenate(pair_gates, axis=0)
                )
                pooled = mx.sum(pkv * mx.softmax(pgate, axis=1), axis=1).astype(x_2d.dtype)
                latent = comp.kv_norm(pooled)

                def _build_r2_pos_slots() -> tuple[mx.array, mx.array]:
                    entry_pos_parts: list[np.ndarray] = []
                    entry_slot_parts: list[np.ndarray] = []
                    for r_idx, first_entry, num_pairs in pair_specs:
                        bt_np, hit_end = r2_spans[r_idx]
                        e_np = np.arange(first_entry, first_entry + num_pairs, dtype=np.int32)
                        slots_np = (
                            bt_np[e_np // entries_per_block] * entries_per_block
                            + (e_np % entries_per_block)
                        )
                        if hit_end > 0:
                            slots_np = np.where((2 * e_np + 1) < hit_end, -1, slots_np)
                        entry_pos_parts.append(e_np)
                        entry_slot_parts.append(slots_np)
                    return (
                        mx.array(np.concatenate(entry_pos_parts), dtype=mx.int32),
                        mx.array(np.concatenate(entry_slot_parts), dtype=mx.int32),
                    )

                entry_pos, entry_slots = runtime._per_forward(
                    ("comp_r2_pos_slots", full_group_idx, tuple(pair_specs)),
                    _build_r2_pos_slots,
                )
            else:
                latent = None
                entry_pos = None
                entry_slots = None

        full_view = runtime.full_views[full_idx]
        ops = get_ops()
        if (
            latent is not None
            and entry_pos is not None
            and entry_slots is not None
            and int(latent.shape[0]) > 0
        ):
            m_count = int(latent.shape[0])
            rope_freqs = attn.rope._freqs
            rope_mscale = float(attn.rope.mscale)
            comp_dt = mx.float32 if latent.dtype == mx.float32 else runtime.dtype
            latent_roped = ops.dsv41_paged_rope(
                latent.astype(comp_dt),
                entry_pos,
                rope_freqs,
                scale=float(ratio),
                mscale=rope_mscale,
                inverse=False,
            )
            if attn.is_index_source:
                k_raw = attn.indexer.k_norm(attn.indexer.k_proj(latent))
                k_dt = mx.float32 if k_raw.dtype == mx.float32 else runtime.dtype
                index_k = ops.dsv41_paged_rope(
                    k_raw.astype(k_dt),
                    entry_pos,
                    rope_freqs,
                    scale=float(ratio),
                    mscale=rope_mscale,
                    inverse=False,
                )
                write_dt = (
                    mx.float32
                    if (
                        latent_roped.dtype == mx.float32
                        or index_k.dtype == mx.float32
                    )
                    else runtime.dtype
                )
                latent_roped = latent_roped.astype(write_dt)
                index_k = index_k.astype(write_dt)
            else:
                index_k = mx.zeros((m_count, INDEX_HEAD_DIM), dtype=latent_roped.dtype)
            full_view = ops.dsv41_write_full_cache(
                latent_roped,
                index_k,
                full_view,
                entry_slots,
            )
            runtime.full_views[full_idx] = full_view

        shared["full_cache"] = full_view
        shared["full_block_tables"] = full_req_bt
        shared["full_ratio"] = ratio
        shared["cand_blocks"] = None
        shared["cand_block_size"] = 0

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
        del single_offset
        indexer = self._indexer
        t_count = int(x_2d.shape[0])
        full_cache = shared.get("full_cache")
        full_bt = shared.get("full_block_tables")
        max_entries = max_end_pos // self._ratio

        if full_cache is None or full_bt is None or max_entries <= 0:
            shared["topk_idx"] = mx.zeros((t_count, 0), dtype=mx.int32)
            if indexer.is_candidate_source and indexer.candidate_topk_blocks > 0:
                shared["cand_blocks"] = None
                shared["cand_block_size"] = 0
            return

        block = indexer.candidate_block_size
        num_cand_blocks_total = (
            (max_entries + block - 1) // block if block > 0 else 0
        )
        needs_candidate_pruning = (
            indexer.is_candidate_source
            and indexer.candidate_topk_blocks > 0
            and num_cand_blocks_total > indexer.candidate_topk_blocks
        )
        if (
            indexer.is_candidate_source
            and indexer.candidate_topk_blocks > 0
            and not needs_candidate_pruning
        ):
            shared["cand_blocks"] = None
            shared["cand_block_size"] = 0

        cand_blocks = shared.get("cand_blocks")
        cand_block_size = int(shared.get("cand_block_size", 0))
        has_pruned_candidates = (
            not indexer.is_candidate_source
            and cand_blocks is not None
            and cand_block_size > 0
        )
        if (
            max_entries <= indexer.index_topk
            and not needs_candidate_pruning
            and not has_pruned_candidates
        ):
            def _build_trivial_topk() -> mx.array:
                lens = ((query_pos + 1) // self._ratio)[:, None]
                entries = mx.arange(max_entries, dtype=mx.int32)[None, :]
                return mx.where(entries < lens, entries, -1)

            shared["topk_idx"] = self.runtime._per_forward(
                (
                    "trivial_topk",
                    self._ratio,
                    max_entries,
                    self.runtime._compacted_token_meta is not None,
                ),
                _build_trivial_topk,
            )
            return

        ops = self._ops
        iq = indexer.q_b_proj(q_residual).reshape(
            t_count, indexer.num_heads, indexer.head_dim
        )
        iq = ops.dsv41_paged_rope(
            iq.astype(self.runtime.dtype),
            query_pos,
            self._rope_freqs,
            scale=1.0,
            mscale=self._rope_mscale,
            inverse=False,
        )
        weights = indexer.weights_proj(x_2d).astype(mx.float32) * (
            (indexer.num_heads**-0.5) * (indexer.head_dim**-0.5)
        )

        if has_pruned_candidates:
            assert cand_blocks is not None
            k_blocks = int(cand_blocks.shape[1])
            total_cand = k_blocks * cand_block_size
            k = min(indexer.index_topk, total_cand, max_entries)
            if k <= 0:
                shared["topk_idx"] = mx.zeros((t_count, 0), dtype=mx.int32)
                return
            chunk_rows = (
                _INDEXER_SCORE_CHUNK_ROWS
                if (t_count > _INDEXER_SCORE_CHUNK_ROWS and total_cand > 4096)
                else t_count
            )
            topk_parts: list[mx.array] = []
            for lo in range(0, t_count, chunk_rows):
                hi = min(lo + chunk_rows, t_count)
                sub_scores, sub_entries = ops.dsv41_paged_indexer_candidate_scores(
                    iq[lo:hi],
                    weights[lo:hi],
                    full_cache,
                    full_bt,
                    req_ids_per_tok[lo:hi],
                    query_pos[lo:hi],
                    cand_blocks[lo:hi],
                    self._ratio,
                    cand_block_size,
                    max_entries,
                )
                if k <= 512:
                    topk_parts.append(
                        ops.dsv41_indexer_topk_sorted(
                            sub_scores,
                            query_pos[lo:hi],
                            self._ratio,
                            k,
                            entries=sub_entries,
                        )
                    )
                elif k == total_cand:
                    topk_parts.append(_sort_valid_indices_asc(sub_entries))
                else:
                    chosen = mx.argpartition(-sub_scores, k - 1, axis=-1)[:, :k]
                    picked = mx.take_along_axis(sub_entries, chosen, axis=-1)
                    topk_parts.append(_sort_valid_indices_asc(picked))
            shared["topk_idx"] = (
                topk_parts[0] if len(topk_parts) == 1 else mx.concatenate(topk_parts, axis=0)
            )
            return

        k = min(indexer.index_topk, max_entries)
        chunk_rows = (
            _INDEXER_SCORE_CHUNK_ROWS
            if (t_count > _INDEXER_SCORE_CHUNK_ROWS and max_entries > 4096)
            else t_count
        )
        select_candidates = needs_candidate_pruning
        topk_parts = []
        cand_blk_parts: list[mx.array] = []

        for lo in range(0, t_count, chunk_rows):
            hi = min(lo + chunk_rows, t_count)
            slice_t = hi - lo
            q_sub = iq[lo:hi]
            w_sub = weights[lo:hi]
            req_sub = req_ids_per_tok[lo:hi]
            pos_sub = query_pos[lo:hi]
            if slice_t >= 16:
                q_fp4 = ops.dsv41_quant_fp4_q(q_sub)
                s_sub = ops.dsv41_paged_indexer_scores_mma(
                    q_fp4,
                    w_sub,
                    full_cache,
                    full_bt,
                    req_sub,
                    pos_sub,
                    self._ratio,
                    max_entries,
                )
            else:
                s_sub = ops.dsv41_paged_indexer_scores(
                    q_sub,
                    w_sub,
                    full_cache,
                    full_bt,
                    req_sub,
                    pos_sub,
                    self._ratio,
                    max_entries,
                )

            if k == max_entries:
                lens_sub = ((pos_sub + 1) // self._ratio)[:, None]
                chosen_sub = mx.broadcast_to(
                    mx.arange(max_entries, dtype=mx.int32)[None, :], (slice_t, max_entries)
                )
                topk_parts.append(mx.where(chosen_sub < lens_sub, chosen_sub, -1))
            elif k <= 512:
                topk_parts.append(
                    ops.dsv41_indexer_topk_sorted(s_sub, pos_sub, self._ratio, k)
                )
            else:
                lens_sub = ((pos_sub + 1) // self._ratio)[:, None]
                chosen_sub = mx.argpartition(-s_sub, k - 1, axis=-1)[:, :k].astype(mx.int32)
                topk_parts.append(
                    _sort_valid_indices_asc(mx.where(chosen_sub < lens_sub, chosen_sub, -1))
                )

            if select_candidates:
                num_cand_blocks = (max_entries + block - 1) // block
                k_blocks = min(indexer.candidate_topk_blocks, num_cand_blocks)
                if k_blocks <= 512:
                    cand_blk_parts.append(
                        ops.dsv41_indexer_cand_blocks_sorted(
                            s_sub, pos_sub, self._ratio, block, k_blocks
                        )
                    )
                else:
                    lens_sub = ((pos_sub + 1) // self._ratio)[:, None]
                    pad = (-max_entries) % block
                    padded = (
                        mx.pad(s_sub, [(0, 0), (0, pad)], constant_values=-mx.inf)
                        if pad
                        else s_sub
                    )
                    block_scores = padded.reshape(slice_t, -1, block).max(axis=-1)
                    last = mx.where(lens_sub > 0, (lens_sub - 1) // block, -1)
                    block_scores = mx.where(
                        mx.arange(num_cand_blocks, dtype=mx.int32)[None, :] == last,
                        mx.inf,
                        block_scores,
                    )
                    if k_blocks == num_cand_blocks:
                        chosen_blocks = mx.broadcast_to(
                            mx.arange(num_cand_blocks, dtype=mx.int32)[None, :],
                            (slice_t, num_cand_blocks),
                        )
                        reachable = (
                            mx.take_along_axis(block_scores, chosen_blocks, axis=-1) > -mx.inf
                        )
                        cand_blk_parts.append(
                            mx.where(reachable, chosen_blocks.astype(mx.int32), -1)
                        )
                    else:
                        chosen_blocks = mx.argpartition(-block_scores, k_blocks - 1, axis=-1)[
                            :, :k_blocks
                        ]
                        reachable = (
                            mx.take_along_axis(block_scores, chosen_blocks, axis=-1) > -mx.inf
                        )
                        cand_blk_parts.append(
                            _sort_valid_indices_asc(
                                mx.where(reachable, chosen_blocks.astype(mx.int32), -1)
                            )
                        )

        shared["topk_idx"] = (
            topk_parts[0] if len(topk_parts) == 1 else mx.concatenate(topk_parts, axis=0)
        )
        if select_candidates:
            shared["cand_blocks"] = (
                cand_blk_parts[0]
                if len(cand_blk_parts) == 1
                else mx.concatenate(cand_blk_parts, axis=0)
            )
            shared["cand_block_size"] = block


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
        self._staged_replay_meta: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        self._step_decoder_floors: tuple[int, ...] = ()
        self._step_prefix_hit_ends: tuple[int, ...] = ()
        self._step_decoder_floors_mx: mx.array | None = None
        self._prefix_cacheable_win_groups: set[int] = set()
        self._compacted_keep_idx: np.ndarray | None = None
        self._compacted_token_meta: tuple[mx.array, mx.array, int, int | None] | None = None
        self._compacted_group_cache: dict[int, tuple[mx.array, mx.array]] = {}
        self._bt_decode_cache: dict[
            int, tuple[tuple[tuple[int, ...], ...], mx.array]
        ] = {}

    def initialize_from_config(self, config: KVCacheConfig) -> None:
        self.storage = KVCacheStorage(config)
        self._cache = self.storage
        self._groups = {
            name: i
            for i, group in enumerate(config.kv_cache_groups)
            for name in group.layer_names
        }
        ced_start = self.plan.ced_decoder_start
        enc_limit = self.plan.num_hidden_layers if ced_start is None else ced_start
        self._prefix_cacheable_win_groups = {
            self._groups[self.plan.window_name(i)]
            for i in range(enc_limit)
            if self.plan.window_name(i) in self._groups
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
        if self._compacted_token_meta is not None:
            return self._compacted_token_meta
        return self._per_forward("token_meta", self._build_token_meta)

    def _build_token_meta(self) -> tuple[mx.array, mx.array, int, int | None]:
        spans = self.context.request_spans
        if len(spans) == 1:
            _, start_pos, tok_lo, tok_hi = spans[0]
            seg_len = tok_hi - tok_lo
            end_pos = start_pos + seg_len
            single_offset = start_pos if seg_len > 0 else None
            return (
                mx.zeros((seg_len,), dtype=mx.int32),
                mx.arange(start_pos, end_pos, dtype=mx.int32),
                end_pos,
                single_offset,
            )
        req_parts: list[np.ndarray] = []
        pos_parts: list[np.ndarray] = []
        max_end_pos = 0
        for r_idx, (_, start_pos, tok_lo, tok_hi) in enumerate(spans):
            seg_len = tok_hi - tok_lo
            end_pos = start_pos + seg_len
            max_end_pos = max(max_end_pos, end_pos)
            if seg_len > 0:
                req_parts.append(np.full(seg_len, r_idx, dtype=np.int32))
                pos_parts.append(np.arange(start_pos, end_pos, dtype=np.int32))
        req_arr = (
            mx.array(np.concatenate(req_parts), dtype=mx.int32)
            if req_parts
            else mx.zeros((0,), dtype=mx.int32)
        )
        pos_arr = (
            mx.array(np.concatenate(pos_parts), dtype=mx.int32)
            if pos_parts
            else mx.zeros((0,), dtype=mx.int32)
        )
        return req_arr, pos_arr, max_end_pos, None

    def _group_meta(self, group_idx: int) -> tuple[mx.array, mx.array]:
        if self._compacted_keep_idx is not None:
            cached = self._compacted_group_cache.get(group_idx)
            if cached is None:
                ctx = self.context
                assert ctx.kv_groups is not None
                group = ctx.kv_groups[group_idx]
                slots_np = np.asarray(group.slot_mapping, dtype=np.int32)[
                    self._compacted_keep_idx
                ]
                _, full_bt = self._per_forward(
                    ("group", group_idx), lambda: self._build_group_meta(group_idx)
                )
                cached = (mx.array(slots_np, dtype=mx.int32), full_bt)
                self._compacted_group_cache[group_idx] = cached
            return cached
        return self._per_forward(
            ("group", group_idx), lambda: self._build_group_meta(group_idx)
        )

    def _build_group_meta(self, group_idx: int) -> tuple[mx.array, mx.array]:
        ctx = self.context
        assert ctx.kv_groups is not None
        group = ctx.kv_groups[group_idx]
        spans = ctx.request_spans
        req_tables = [group.block_tables[seg_idx] for seg_idx, _, _, _ in spans]
        bt_mx = _build_padded_block_table_cached(
            self._bt_decode_cache, group_idx, req_tables
        )
        slots_np = np.asarray(group.slot_mapping, dtype=np.int32)
        if group_idx in self._prefix_cacheable_win_groups and any(
            h > 0 for h in self._step_prefix_hit_ends
        ):
            masked = slots_np.copy()
            for r_idx, (_, start_pos, tok_lo, tok_hi) in enumerate(spans):
                hit_end = (
                    self._step_prefix_hit_ends[r_idx]
                    if r_idx < len(self._step_prefix_hit_ends)
                    else 0
                )
                if hit_end > start_pos and tok_hi > tok_lo:
                    cut = min(tok_hi, tok_lo + (hit_end - start_pos))
                    masked[tok_lo:cut] = -1
            slots_np = masked
        return (
            mx.array(slots_np, dtype=mx.int32),
            bt_mx,
        )

    def _resolve_ced_keep_rows(
        self, ced_start: int | None, engram_ids: tuple[int, ...]
    ) -> np.ndarray | None:
        """Return token row indices [0..T) kept by the decoder after ``ced_start``."""
        ctx = self.context
        if (
            ced_start is None
            or ced_start >= self.plan.num_hidden_layers
            or any(eid >= ced_start for eid in engram_ids)
            or ctx.all_rows_consumed
            or not self._step_decoder_floors
        ):
            return None
        if not any(f > 0 for f in self._step_decoder_floors):
            return None
        kept: list[np.ndarray] = []
        for r_idx, (_, start_pos, tok_lo, tok_hi) in enumerate(ctx.request_spans):
            seg_len = tok_hi - tok_lo
            if seg_len <= 0:
                continue
            floor = (
                self._step_decoder_floors[r_idx]
                if r_idx < len(self._step_decoder_floors)
                else 0
            )
            if floor <= start_pos:
                kept.append(np.arange(tok_lo, tok_hi, dtype=np.int32))
            elif start_pos + seg_len > floor:
                kept.append(
                    np.arange(tok_lo + (floor - start_pos), tok_hi, dtype=np.int32)
                )
        if not kept:
            return np.zeros((0,), dtype=np.int32)
        return kept[0] if len(kept) == 1 else np.concatenate(kept)

    def enter_compacted_decoder(self, keep_rows_np: np.ndarray) -> None:
        req_mx, pos_mx, max_end_pos, _ = self._per_forward(
            "token_meta", self._build_token_meta
        )
        keep_mx = mx.array(keep_rows_np, dtype=mx.int32)
        self._compacted_keep_idx = keep_rows_np
        self._compacted_group_cache.clear()
        self._compacted_token_meta = (
            req_mx[keep_mx],
            pos_mx[keep_mx],
            max_end_pos,
            None,
        )

    def exit_compacted_decoder(self) -> None:
        self._compacted_keep_idx = None
        self._compacted_token_meta = None
        self._compacted_group_cache.clear()

    def needs_step_context(self) -> bool:
        return True

    def set_step_replay_metadata(
        self,
        *,
        decoder_floors: Sequence[int],
        prefix_hit_ends: Sequence[int],
    ) -> None:
        """Stage per-request bounded-replay floors and shared-prefix bounds."""
        self._staged_replay_meta = (
            tuple(int(v) for v in decoder_floors),
            tuple(int(v) for v in prefix_hit_ends),
        )

    def populate_step_context(
        self,
        *,
        req_ids: list[str],
        ctx: PagedAttentionContext,
        state_block_ids: list[list[list[int]]] | None = None,
        step_positions: list[tuple[int, int]] | None = None,
        decoder_floors: Sequence[int] | None = None,
        prefix_hit_ends: Sequence[int] | None = None,
    ) -> None:
        del state_block_ids, step_positions
        spans = ctx.request_spans
        if len(req_ids) != len(spans):
            raise RuntimeError(
                f"DSV41 populate_step_context received {len(req_ids)} req_ids "
                f"for {len(spans)} request_spans"
            )
        self.exit_compacted_decoder()
        staged = self._staged_replay_meta
        self._staged_replay_meta = None
        if decoder_floors is not None and prefix_hit_ends is not None:
            resolved_floors = tuple(int(v) for v in decoder_floors)
            resolved_hits = tuple(int(v) for v in prefix_hit_ends)
        elif staged is not None:
            resolved_floors, resolved_hits = staged
        else:
            prefill_prompt_lens = tuple(int(p) for p in ctx.prefill_prompt_lens)
            use_prompt_floors = (
                self.plan.ced_decoder_start is not None
                and not ctx.all_rows_consumed
                and len(prefill_prompt_lens) == (len(spans) - ctx.num_decode_requests)
            )
            floors_list: list[int] = []
            for idx in range(len(spans)):
                if use_prompt_floors and idx >= ctx.num_decode_requests:
                    p_len = prefill_prompt_lens[idx - ctx.num_decode_requests]
                    floors_list.append(max(0, p_len - self.plan.sliding_window))
                else:
                    floors_list.append(0)
            resolved_floors = tuple(floors_list)
            resolved_hits = (0,) * len(spans)
        if len(resolved_floors) != len(spans) or len(resolved_hits) != len(spans):
            raise RuntimeError(
                f"DSV41 replay metadata count mismatch: spans={len(spans)} "
                f"floors={len(resolved_floors)} hits={len(resolved_hits)}"
            )
        self._step_decoder_floors = resolved_floors
        self._step_prefix_hit_ends = resolved_hits
        self._step_decoder_floors_mx = (
            mx.array(resolved_floors, dtype=mx.int32)
            if resolved_floors
            else mx.zeros((1,), dtype=mx.int32)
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
        _, l_mod, _ = _dsv41_mlx_modules()
        text = getattr(model, "model", model)
        first_attn = (
            getattr(text.layers[0].self_attn, "inner", text.layers[0].self_attn)
            if getattr(text, "layers", None)
            else None
        )
        if first_attn is None or getattr(first_attn, "_q_a_kv_fused", None) is None:
            l_mod.fuse_quantized_projections(model)
        if text.args.has_engram and text._engram_token_map is None:
            raise RuntimeError(
                "DeepSeek-V4.1 ResidentEngram requires _engram_token_map to be "
                "built from tokenizer.json during model loading"
            )
        use_custom_moe = bool(envs.VLLM_METAL_DSV41_CUSTOM_MOE)
        precomputed_sinks: list[mx.array] = []
        for layer_id, layer in enumerate(text.layers):
            attn_mod = getattr(layer.self_attn, "inner", layer.self_attn)
            sinks_f32 = attn_mod.sinks.astype(mx.float32)
            attn_mod._sinks_f32 = sinks_f32
            attn_mod._inv_rope_mscale = 1.0 / float(attn_mod.rope.mscale)
            precomputed_sinks.append(sinks_f32)
            layer.self_attn = _PagedAttention(layer.self_attn, layer_id, self)
            if (
                use_custom_moe
                and hasattr(layer, "mlp")
                and isinstance(layer.mlp, l_mod.MoE)
            ):
                layer.mlp = _PagedMoE(layer.mlp)
        mtp = getattr(model, "mtp", None)
        if mtp is not None and hasattr(mtp, "layers"):
            for layer in mtp.layers:
                attn_mod = getattr(layer.self_attn, "inner", layer.self_attn)
                sinks_f32 = attn_mod.sinks.astype(mx.float32)
                attn_mod._sinks_f32 = sinks_f32
                attn_mod._inv_rope_mscale = 1.0 / float(attn_mod.rope.mscale)
                precomputed_sinks.append(sinks_f32)
                if (
                    use_custom_moe
                    and hasattr(layer, "mlp")
                    and isinstance(layer.mlp, l_mod.MoE)
                ):
                    layer.mlp = _PagedMoE(layer.mlp)
        if precomputed_sinks:
            mx.eval(*precomputed_sinks)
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
        self._bt_decode_cache.clear()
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
