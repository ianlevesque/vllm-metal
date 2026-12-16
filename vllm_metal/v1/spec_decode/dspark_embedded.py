# SPDX-License-Identifier: Apache-2.0
"""Embedded DSpark speculative proposer for DeepSeek-V4.1 paged serving."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import numpy as np
import torch
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayerConfig,
    KVCacheSpec,
)
from vllm.v1.outputs import DraftTokenIds

import vllm_metal.envs as envs
from vllm_metal.attention.caches.storage import KVCacheStorage, gather_cache_coords
from vllm_metal.attention.runtime.dsv41 import WINDOW_SLOT_BYTES, _apply_paged_rope
from vllm_metal.metal import get_ops
from vllm_metal.v1.spec_decode.proposer import ProposeContext, validate_scheduler_blocks

if TYPE_CHECKING:
    from vllm_metal.v1.model_runner import MetalModelRunner


class DSV41AuxCapture:
    """Capture DeepSeek-V4.1 target layers via native ``_capture_dspark_aux_override``."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self.layer_ids: tuple[int, ...] = tuple(
            int(i) for i in model.args.dspark_target_layer_ids
        )

    def _raw_text_model(self) -> Any:
        text = self._model.model
        return getattr(text, "_inner", text)

    def run(
        self, forward: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> tuple[Any, tuple[mx.array, ...]]:
        text = self._raw_text_model()
        prev = bool(getattr(text, "_capture_dspark_aux_override", False))
        text._capture_dspark_aux_override = True
        text._last_dspark_aux = []
        text._last_dspark_ced_skipped = False
        try:
            output = forward(*args, **kwargs)
        finally:
            text._capture_dspark_aux_override = prev
        captured = tuple(a[0] for a in text._last_dspark_aux)
        ced_skipped = bool(getattr(text, "_last_dspark_ced_skipped", False))
        text._last_dspark_aux = []
        text._last_dspark_ced_skipped = False
        if len(captured) == 0 and ced_skipped:
            return output, ()
        if len(captured) != len(self.layer_ids):
            raise RuntimeError(
                f"DSpark expected {len(self.layer_ids)} target auxiliary tensors, "
                f"got {len(captured)}"
            )
        return output, captured


def _unpack_mxfp8_rows(raw: mx.array, dtype: mx.Dtype) -> mx.array:
    """Dequantize ``[..., 528]`` MXFP8 E4M3 + UE8M0 cache slots to ``[..., 512]``."""
    prefix = raw.shape[:-1]
    fp8 = mx.from_fp8(raw[..., :512], mx.float32).reshape(*prefix, 16, 32)
    sb = raw[..., 512:].astype(mx.int32)
    u32 = mx.where(
        sb == 0,
        0x00400000,
        mx.where(sb == 255, 0x7FC00000, sb << 23),
    ).astype(mx.uint32)
    scales = u32.view(mx.float32)[..., None]
    return (fp8 * scales).reshape(*prefix, 512).astype(dtype)


class _MTPStepCache:
    """Minimal cache wrapper carrying historical window KV for scalar ``draft_block``."""

    def __init__(self, window: mx.array | None, offset: int) -> None:
        self.window = window
        self.offset = offset


class DSparkEmbeddedProposer:
    """Paged DSpark MTP drafter backed by the target checkpoint's embedded ``mtp``."""

    def __init__(self, runner: MetalModelRunner) -> None:
        config = runner.vllm_config
        spec = config.speculative_config
        if spec is None or spec.method != "dspark":
            raise ValueError("DSparkEmbeddedProposer requires speculative method='dspark'")
        if (
            spec.enable_adaptive_verification
            or spec.draft_sample_method != "greedy"
            or spec.rejection_sample_method != "standard"
        ):
            raise NotImplementedError(
                "Embedded DSpark on Metal requires greedy drafting and standard "
                "verification without adaptive verification."
            )
        target_model = runner._forward_model
        mtp = getattr(target_model, "mtp", None)
        if mtp is None:
            raise RuntimeError(
                "DeepSeek-V4.1 checkpoint does not contain embedded DSpark MTP weights"
            )
        dtype = runner.kv_cache_dtype
        if dtype is None:
            # Resolve from target model_config.dtype before KV planning runs.
            from vllm_metal.tensor_bridge import TORCH_TO_MLX_DTYPE

            dtype = TORCH_TO_MLX_DTYPE.get(runner.model_config.dtype, mx.bfloat16)
        if dtype not in (mx.float16, mx.bfloat16):
            raise ValueError(f"DSpark serving requires FP16 or BF16; got {dtype}")

        self.target_model = target_model
        self.mtp = mtp
        self.controller = runner._spec_decode_controller
        self.controller.allow_stochastic = True
        self.enable_prefix_caching = bool(
            config.cache_config.enable_prefix_caching
        )
        self.sliding_window = int(mtp.args.sliding_window)
        self.block_size_draft = int(mtp.args.dspark_block_size)
        self.num_draft_tokens = min(
            int(spec.num_speculative_tokens), self.block_size_draft
        )
        self.dtype = dtype
        self.max_model_len = min(
            int(runner.model_config.max_model_len),
            int(getattr(mtp.args, "max_position_embeddings", runner.model_config.max_model_len)),
        )
        self.layer_names: tuple[str, ...] = tuple(
            f"dspark_mtp.{m}.window" for m in range(len(self.mtp.layers))
        )
        self.storage: KVCacheStorage | None = None
        self.mtp_views: Any = None
        self._group_by_layer: tuple[int, ...] = ()
        self._block_size = 0
        self._valid_ends: dict[str, int] = {}

    def target_capture(self, model: Any) -> DSV41AuxCapture:
        return DSV41AuxCapture(model)

    def needs_target_hidden_states(
        self,
        decode_segments: Sequence[Any],
        *,
        has_final_prefill: bool,
    ) -> bool:
        del decode_segments, has_final_prefill
        return False

    def kv_layer_configs(self, block_size: int) -> dict[str, KVCacheLayerConfig]:
        mgr = SlidingWindowManager.config(sliding_window=self.sliding_window)
        spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=WINDOW_SLOT_BYTES,
            head_size_v=0,
            dtype=torch.uint8,
            state_content_bytes=WINDOW_SLOT_BYTES,
        )
        return {name: KVCacheLayerConfig(mgr, spec, is_draft=True) for name in self.layer_names}

    def kv_specs(self, block_size: int) -> dict[str, KVCacheSpec]:
        return {name: cfg.spec for name, cfg in self.kv_layer_configs(block_size).items()}

    def bind_dsv41_cache(
        self,
        storage: KVCacheStorage,
        *,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
    ) -> None:
        self.storage = storage
        self.max_model_len = min(
            int(max_model_len),
            int(getattr(self.mtp.args, "max_position_embeddings", max_model_len)),
        )
        layer_to_group = {
            name: gi
            for gi, group in enumerate(kv_cache_config.kv_cache_groups)
            for name in group.layer_names
        }
        missing = [n for n in self.layer_names if n not in layer_to_group]
        if missing:
            raise ValueError(
                f"KV cache config is missing scheduler groups for DSpark layers: {missing}"
            )
        self._group_by_layer = tuple(layer_to_group[name] for name in self.layer_names)
        self._block_size = kv_cache_config.kv_cache_groups[self._group_by_layer[0]].block_size
        self.mtp_views = storage.views(
            [storage.tensors[name][:, 0] for name in self.layer_names]
        )

    def release_requests(self, req_ids: set[str]) -> None:
        for req_id in req_ids:
            self._valid_ends.pop(req_id, None)

    def profile_warmup(self, runner: MetalModelRunner, tokens: mx.array) -> None:
        """Warm up DSpark aux fusion, ingest projections, and drafting pipelines."""
        seq_len = max(1, int(tokens.shape[-1]))
        hidden = int(self.mtp.args.hidden_size)
        aux = [
            mx.zeros((1, seq_len, hidden), dtype=self.dtype)
            for _ in self.mtp.args.dspark_target_layer_ids
        ]
        main_x = self.mtp.combine_hidden_states(aux)[0]
        pos_arr = mx.arange(seq_len, dtype=mx.int32)
        kv_projs: list[mx.array] = []
        for layer in self.mtp.layers:
            attn = layer.self_attn
            kv = attn.kv_norm(attn.kv_proj(main_x))[:, None, :]
            kv_roped = _apply_paged_rope(
                kv,
                attn.rope,
                rope_dim=attn.rope_dim,
                pos=pos_arr,
                single_offset=None,
            )[:, 0, :]
            kv_projs.append(kv_roped.astype(self.dtype))

        b = max(1, int(getattr(getattr(runner, "scheduler_config", None), "max_num_seqs", 1) or 1))
        anchors = mx.zeros((b,), dtype=mx.int32)
        caches: list[Any] = [_MTPStepCache(None, 0) for _ in self.mtp.layers]
        draft_tokens, _, conf_logits = self.mtp.draft_block(
            self.target_model,
            anchors,
            caches,
            num_draft_tokens=self.num_draft_tokens,
            return_logits=False,
        )
        mx.eval(main_x, *kv_projs, draft_tokens, conf_logits)

    def propose(self, ctx: ProposeContext) -> DraftTokenIds | None:
        if self.storage is None or self.mtp_views is None:
            raise RuntimeError("DSpark cache is not bound to scheduler KV")

        for req_id in ctx.finished_req_ids:
            self._valid_ends.pop(req_id, None)

        self._ingest_committed(ctx)

        eligible = self.controller.draft_eligible_requests(
            ctx.decode_reqs,
            ctx.decode_token_ids,
            ctx.prefill_reqs,
            ctx.prefill_token_ids,
            ctx.prefill_result_modes,
            ctx.request_states,
        )

        req_ids: list[str] = []
        anchors: list[int] = []
        end_positions: list[int] = []
        block_ids_list: list[tuple[tuple[int, ...], ...]] = []
        limits: list[int] = []

        for req_id, state in eligible:
            if state.sampling_params.structured_outputs is not None:
                continue
            limit = min(ctx.num_speculative_tokens, self.num_draft_tokens)
            if ctx.draft_caps is not None:
                cap = ctx.draft_caps.get(req_id)
                if cap is not None:
                    limit = min(limit, cap)
            max_tokens = state.sampling_params.max_tokens
            if max_tokens is not None:
                limit = min(limit, max_tokens - state.generated_tokens - 1)
            if limit < 1:
                continue
            end = len(state.token_ids) - 1
            if end + self.block_size_draft > self.max_model_len:
                continue
            if end != self._valid_ends.get(req_id, 0):
                raise RuntimeError(
                    f"DSpark anchor for {req_id!r} at {end} does not follow "
                    f"committed target features ({self._valid_ends.get(req_id, 0)})"
                )
            blocks = tuple(tuple(g) for g in state.block_ids)
            validate_scheduler_blocks(
                req_id,
                blocks[self._group_by_layer[0]],
                self._block_size,
                total_positions=end,
            )
            req_ids.append(req_id)
            anchors.append(int(state.token_ids[-1]))
            end_positions.append(end)
            block_ids_list.append(blocks)
            limits.append(limit)

        if not req_ids:
            if self.storage.buffers:
                mx.async_eval(*self.storage.buffers)
            return None

        n_draft = max(limits)
        draft_tokens, conf_logits = self._run_draft(
            anchors, end_positions, block_ids_list, n_draft=n_draft
        )
        conf_probs = mx.sigmoid(conf_logits.astype(mx.float32))
        mx.eval(draft_tokens, conf_probs, *self.storage.buffers)

        tau = float(envs.VLLM_METAL_DSPARK_TAU)
        toks_host: list[list[int]] = draft_tokens.tolist()  # type: ignore[assignment]
        probs_host: list[list[float]] = conf_probs.tolist()  # type: ignore[assignment]

        out_req_ids: list[str] = []
        out_drafts: list[list[int]] = []
        for req_id, limit, row_toks, row_probs in zip(
            req_ids, limits, toks_host, probs_host, strict=True
        ):
            keep = 0
            survival = 1.0
            for j in range(limit):
                survival *= float(row_probs[j])
                if j == 0 and tau < 1.0:
                    keep = 1
                elif survival >= tau:
                    keep = j + 1
                else:
                    break
            if keep > 0:
                out_req_ids.append(req_id)
                out_drafts.append(row_toks[:keep])

        if not out_req_ids:
            return None
        return DraftTokenIds(req_ids=out_req_ids, draft_token_ids=out_drafts)

    def _ingest_committed(self, ctx: ProposeContext) -> None:
        features = ctx.target_aux_hidden_states
        if not features:
            if ctx.decode_segments or any(
                len(sampled) > 0 for sampled in ctx.decode_token_ids
            ):
                raise RuntimeError(
                    "DSpark missing target auxiliary features on a decode step"
                )
            for prefill in ctx.prefill_reqs:
                count = len(prefill.token_ids)
                if count <= 0:
                    continue
                req_id = prefill.req_id
                if (
                    req_id not in self._valid_ends
                    and prefill.start_pos > 0
                    and self.enable_prefix_caching
                ):
                    expected = prefill.start_pos
                else:
                    expected = self._valid_ends.get(req_id, 0)
                if prefill.start_pos != expected:
                    raise RuntimeError(
                        f"DSpark committed range for {req_id!r} starts at {prefill.start_pos}, "
                        f"expected {expected}"
                    )
                self._valid_ends[req_id] = prefill.start_pos + count
            return

        bs = self._block_size
        slices: list[slice] = []
        pos_parts: list[np.ndarray] = []
        slot_parts_by_layer: list[list[np.ndarray]] = [[] for _ in self.mtp.layers]
        updates: dict[str, int] = {}

        def _collect(
            req_id: str,
            block_ids: tuple[tuple[int, ...], ...],
            start_pos: int,
            count: int,
            start_row: int,
            *,
            is_prefill: bool,
        ) -> None:
            if count <= 0:
                return
            if (
                req_id not in self._valid_ends
                and start_pos > 0
                and is_prefill
                and self.enable_prefix_caching
            ):
                expected = start_pos
            else:
                expected = self._valid_ends.get(req_id, 0)
            if start_pos != expected:
                raise RuntimeError(
                    f"DSpark committed range for {req_id!r} starts at {start_pos}, "
                    f"expected {expected}"
                )
            end = start_pos + count
            keep = min(count, self.sliding_window) if is_prefill else count
            pos_start = end - keep
            slice_start = start_row + (count - keep)
            slices.append(slice(slice_start, start_row + count))
            pos_np = np.arange(pos_start, end, dtype=np.int32)
            pos_parts.append(pos_np)
            for m, g_idx in enumerate(self._group_by_layer):
                bt_np = np.asarray(block_ids[g_idx], dtype=np.int32)
                slots_np = bt_np[pos_np // bs] * bs + (pos_np % bs)
                slot_parts_by_layer[m].append(slots_np)
            updates[req_id] = end

        for segment, sampled in zip(
            ctx.decode_segments, ctx.decode_token_ids, strict=True
        ):
            _collect(
                segment.req_id,
                segment.block_ids,
                segment.cache_start_pos,
                len(sampled),
                segment.start_row,
                is_prefill=False,
            )

        for i, prefill in enumerate(ctx.prefill_reqs):
            _collect(
                prefill.req_id,
                tuple(tuple(g) for g in prefill.block_ids),
                prefill.start_pos,
                len(prefill.token_ids),
                ctx.cu_seqlens[ctx.num_decode_segments + i],
                is_prefill=True,
            )

        if not slices:
            return

        total_rows = int(features[0].shape[0])
        committed_count = int(sum(int(p.size) for p in pos_parts))
        if committed_count == total_rows and all(
            s == slice(a, b) for s, (a, b) in zip(slices, self._contiguous_pairs(slices), strict=True)
        ):
            committed_aux = features
        else:
            committed_aux = tuple(
                mx.concatenate([f[s] for s in slices], axis=0) for f in features
            )

        main_x = self.mtp.combine_hidden_states([f[None] for f in committed_aux])[0]
        pos_arr = mx.array(np.concatenate(pos_parts), dtype=mx.int32)
        ops = get_ops()
        assert self.mtp_views is not None
        for m, layer in enumerate(self.mtp.layers):
            attn = layer.self_attn
            slots_arr = mx.array(np.concatenate(slot_parts_by_layer[m]), dtype=mx.int32)
            self.mtp_views[m] = ops.dsv41_kv_norm_rope_write_window(
                attn.kv_proj(main_x).astype(self.dtype),
                attn.kv_norm.weight,
                self.mtp_views[m],
                slots_arr,
                pos_arr,
                attn.rope._freqs,
                float(attn.kv_norm.eps),
                1.0,
                float(attn.rope.mscale),
            )
        self._valid_ends.update(updates)

    @staticmethod
    def _contiguous_pairs(slices: list[slice]) -> list[tuple[int, int]]:
        cur = 0
        out: list[tuple[int, int]] = []
        for s in slices:
            span = s.stop - s.start
            out.append((cur, cur + span))
            cur += span
        return out

    def _gather_window_histories(
        self,
        end_positions: Sequence[int],
        block_ids_list: Sequence[tuple[tuple[int, ...], ...]],
    ) -> tuple[list[mx.array | None], mx.array | None, int]:
        """Gather and dequantize ``<= sliding_window`` history rows per MTP layer."""
        assert self.mtp_views is not None
        b = len(end_positions)
        bs = self._block_size
        hist_lens = [min(self.sliding_window, end) for end in end_positions]
        h_max = max(hist_lens, default=0)
        if h_max == 0:
            return [None] * len(self.mtp.layers), None, 0

        uniform = all(h == h_max for h in hist_lens)
        windows: list[mx.array | None] = []
        coord_cache: dict[int, tuple[mx.array, mx.array]] = {}
        for m, g_idx in enumerate(self._group_by_layer):
            view = self.mtp_views[m]
            _, _, strides, _, _ = self.mtp_views.descriptors[m]
            block_stride = strides[0]
            if g_idx not in coord_cache:
                blk_coords_np = np.empty((b, h_max), dtype=np.int32)
                slot_coords_np = np.empty((b, h_max), dtype=np.int32)
                for req_i, (end, blocks) in enumerate(
                    zip(end_positions, block_ids_list, strict=True)
                ):
                    h_len = hist_lens[req_i]
                    pad = h_max - h_len
                    bt_np = np.asarray(blocks[g_idx], dtype=np.int32)
                    if pad:
                        blk_coords_np[req_i, :pad] = bt_np[max(0, end - 1) // bs]
                        slot_coords_np[req_i, :pad] = 0
                    if h_len:
                        pos_np = np.arange(end - h_len, end, dtype=np.int32)
                        blk_coords_np[req_i, pad:] = bt_np[pos_np // bs]
                        slot_coords_np[req_i, pad:] = pos_np % bs
                coord_cache[g_idx] = (
                    mx.array(blk_coords_np, dtype=mx.int32),
                    mx.array(slot_coords_np, dtype=mx.int32),
                )
            blk_arr, slot_arr = coord_cache[g_idx]
            raw = gather_cache_coords(
                view,
                blk_arr,
                slot_arr,
                block_stride,
            )
            windows.append(_unpack_mxfp8_rows(raw, self.dtype))

        if uniform:
            return windows, None, h_max

        total_keys = h_max + self.block_size_draft
        valid_mask = mx.zeros((b, 1, 1, total_keys), dtype=mx.float32)
        pads = mx.array([h_max - h for h in hist_lens], dtype=mx.int32)[:, None, None, None]
        key_pos = mx.arange(total_keys, dtype=mx.int32)[None, None, None, :]
        valid_mask = mx.where(key_pos < pads, -1e9, valid_mask)
        return windows, valid_mask, h_max

    def _run_draft(
        self,
        anchors: Sequence[int],
        end_positions: Sequence[int],
        block_ids_list: Sequence[tuple[tuple[int, ...], ...]],
        *,
        n_draft: int,
    ) -> tuple[mx.array, mx.array]:
        windows, pad_mask, _ = self._gather_window_histories(end_positions, block_ids_list)
        anchor_mx = mx.array(anchors, dtype=mx.int32)

        # Scalar-offset fast path calls mtp.draft_block directly.
        if len(set(end_positions)) == 1:
            start_pos = int(end_positions[0])
            caches = [_MTPStepCache(w, start_pos) for w in windows]
            draft_tokens, _, conf_logits = self.mtp.draft_block(
                self.target_model,
                anchor_mx,
                caches,
                num_draft_tokens=n_draft,
                return_logits=False,
            )
            return draft_tokens, conf_logits

        # Heterogeneous batched decode: per-request vector RoPE + valid-window mask.
        from mlx_lm.models.deepseek_v41.kernels import hc_collapse_rmsnorm
        from mlx_lm.models.deepseek_v41.layers import (
            _expand,
            _fake_quant_fp8,
            apply_o_a_proj,
            collapse,
        )

        b = len(anchors)
        block_size = self.block_size_draft
        draft_ids = mx.full(
            (b, block_size), self.mtp.args.dspark_noise_token_id, dtype=mx.int32
        )
        draft_ids[:, 0] = anchor_mx
        emb = self.target_model.model.embed_tokens(draft_ids)
        streams = mx.broadcast_to(
            emb[:, :, None, :],
            (b, block_size, self.mtp.args.hc_mult, self.mtp.args.hidden_size),
        )
        pre_mix = mx.zeros((b, block_size, self.mtp.args.hc_mult), dtype=mx.float32)
        pre_mix[..., 0] = 1.0

        pos_flat = mx.array(
            np.concatenate(
                [np.arange(p, p + block_size, dtype=np.int32) for p in end_positions]
            ),
            dtype=mx.int32,
        )
        ops = get_ops()

        for m, layer in enumerate(self.mtp.layers):
            hist_kv = windows[m]
            attn_pre, attn_post, attn_comb = layer.attn_hc(streams)
            x = hc_collapse_rmsnorm(
                streams,
                pre_mix,
                layer.input_layernorm.weight,
                eps=layer.input_layernorm.eps,
            )
            attn = layer.self_attn

            fused_qk = getattr(attn, "_q_a_kv_fused", None)
            if fused_qk is not None:
                qkv = mx.quantized_matmul(
                    x,
                    fused_qk.weight,
                    fused_qk.scales,
                    transpose=True,
                    group_size=fused_qk.group_size,
                    bits=fused_qk.bits,
                    mode=fused_qk.mode,
                )
                q_raw = qkv[..., : attn.q_lora_rank]
                kv_raw = qkv[..., attn.q_lora_rank :]
            else:
                q_raw = attn.q_a_proj(x)
                kv_raw = attn.kv_proj(x)

            q_res = attn.q_a_norm(q_raw)
            q_flat = attn.q_b_proj(q_res).reshape(
                b * block_size, attn.num_heads, attn.head_dim
            )
            q_roped = ops.dsv41_paged_rope(
                q_flat,
                pos_flat,
                attn.rope._freqs,
                scale=1.0,
                mscale=float(attn.rope.mscale),
                inverse=False,
            ).reshape(b, block_size, attn.num_heads, attn.head_dim)

            kv_flat = attn.kv_norm(kv_raw).reshape(b * block_size, 1, attn.head_dim)
            block_kv = ops.dsv41_paged_rope(
                kv_flat,
                pos_flat,
                attn.rope._freqs,
                scale=1.0,
                mscale=float(attn.rope.mscale),
                inverse=False,
            ).reshape(b, block_size, attn.head_dim)
            block_kv = _fake_quant_fp8(block_kv, 32)

            keys = (
                block_kv
                if hist_kv is None
                else mx.concatenate([hist_kv, block_kv], axis=1)
            )
            keys_f = keys[:, None, :, :].astype(mx.float32)
            attn_out = mx.fast.scaled_dot_product_attention(
                q_roped.transpose(0, 2, 1, 3).astype(mx.float32),
                keys_f,
                keys_f,
                scale=attn.head_dim**-0.5,
                mask=pad_mask,
                sinks=attn.sinks.astype(mx.float32),
            )
            out_flat = (
                attn_out.transpose(0, 2, 1, 3)
                .astype(x.dtype)
                .reshape(b * block_size, attn.num_heads, attn.head_dim)
            )
            out_flat = ops.dsv41_paged_rope(
                out_flat,
                pos_flat,
                attn.rope._freqs,
                scale=1.0,
                mscale=1.0 / float(attn.rope.mscale),
                inverse=True,
            )
            out_g = apply_o_a_proj(
                attn.o_a_proj,
                out_flat.reshape(b * block_size, attn.o_groups, -1),
                attn._group_ids,
            )
            h = attn.o_b_proj(out_g.reshape(b, block_size, -1))
            if attn.sharding_group is not None and attn.sharding_group.size() > 1:
                h = mx.distributed.all_sum(h, group=attn.sharding_group)
            streams = _expand(h, streams, attn_post, attn_comb)

            ffn_pre, ffn_post, ffn_comb = layer.ffn_hc(streams)
            h = layer.mlp(
                hc_collapse_rmsnorm(
                    streams,
                    attn_pre,
                    layer.post_attention_layernorm.weight,
                    eps=layer.post_attention_layernorm.eps,
                ),
                input_ids=None,
            )
            streams = _expand(h, streams, ffn_post, ffn_comb)
            pre_mix = ffn_pre

        hidden = hc_collapse_rmsnorm(
            streams,
            pre_mix,
            self.mtp.norm.weight,
            eps=self.mtp.norm.eps,
        )[:, :n_draft, :]
        return self._markov_readout(hidden, anchor_mx, n_draft=n_draft)

    def _markov_readout(
        self, hidden: mx.array, anchor_ids: mx.array, *, n_draft: int
    ) -> tuple[mx.array, mx.array]:
        from mlx_lm.models.deepseek_v41.packed_bf16 import PackedBF16LMHead

        mtp = self.mtp
        target = self.target_model
        b = int(hidden.shape[0])
        group = mtp.sharding_group
        sharded_vocab = (
            group is not None
            and group.size() > 1
            and isinstance(target.lm_head, PackedBF16LMHead)
            and mtp.markov_head.head.weight.shape[0] == target.lm_head.local_vocab_size
        )
        prev = anchor_ids
        out_toks: list[mx.array] = []
        markov_embeds: list[mx.array] = []

        if sharded_vocab:
            assert group is not None
            world, rank = group.size(), group.rank()
            local_v = target.lm_head.local_vocab_size
            base_local = (
                target.lm_head._project_local(hidden.reshape(-1, hidden.shape[-1]))
                .reshape(b, n_draft, local_v)
                .astype(mx.float32)
            )
            for i in range(n_draft):
                m_emb = mtp.markov_head.embed_tokens(prev)
                markov_embeds.append(m_emb[:, None, :])
                step_local = base_local[:, i, :] + mtp.markov_head.bias(m_emb).astype(
                    mx.float32
                )
                local_idx = mx.argmax(step_local, axis=-1).astype(mx.int32)
                local_max = mx.take_along_axis(
                    step_local, local_idx[:, None], axis=-1
                ).squeeze(-1)
                pair = mx.stack(
                    [local_max.view(mx.int32), local_idx + rank * local_v], axis=-1
                )
                gathered = mx.distributed.all_gather(pair, group=group).reshape(
                    world, b, 2
                )
                scores = gathered[:, :, 0].view(mx.float32)
                ids_all = gathered[:, :, 1]
                best_rank = mx.argmax(scores, axis=0)
                prev = mx.take_along_axis(ids_all, best_rank[None, :], axis=0)[0].astype(
                    mx.int32
                )
                out_toks.append(prev[:, None])
        else:
            base_logits = target.lm_head(hidden).astype(mx.float32)
            for i in range(n_draft):
                m_emb = mtp.markov_head.embed_tokens(prev)
                markov_embeds.append(m_emb[:, None, :])
                step_logits = base_logits[:, i, :] + mtp.markov_head.bias(
                    m_emb
                ).astype(mx.float32)
                prev = mx.argmax(step_logits, axis=-1).astype(mx.int32)
                out_toks.append(prev[:, None])

        markov_stack = mx.concatenate(markov_embeds, axis=1)
        conf_logits = mtp.confidence_head(hidden, markov_stack)
        return mx.concatenate(out_toks, axis=1), conf_logits


__all__ = [
    "DSV41AuxCapture",
    "DSparkEmbeddedProposer",
]
