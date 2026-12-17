# SPDX-License-Identifier: Apache-2.0
"""Paged KV, compression, Engram, spec-verify rollback, and VLM checks for DeepSeek-V4.1."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import torch
from mlx.utils import tree_flatten
from mlx_lm.layers.moe import QuantizedSwitchLinear
from mlx_lm.layers.rope import YarnRoPE
from mlx_lm.models.deepseek_v41 import Model, ModelArgs
from mlx_lm.models.deepseek_v41.engram import build_geometry
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItem
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)

from tests.stub_runner import _grouping_config
from vllm_metal.attention.context import clear_context, prepare_grouped
from vllm_metal.attention.runtime.dsv41 import DSV41PagedAttentionRuntime, DSV41Plan
from vllm_metal.metal import get_ops
from vllm_metal.multimodal.deepseek_v41 import DeepseekV41MultimodalAdapter
from vllm_metal.multimodal.feature_spec import (
    MultiModalFeatureSpec,
    PlaceholderRange,
)


def _make_tiny_args(
    *,
    with_engram: bool = False,
    with_vision: bool = False,
    with_mtp: bool = False,
) -> ModelArgs:
    engram_ids = (1,) if with_engram else ()
    engram_sizes = ()
    if with_engram:
        geom = build_geometry(
            layer_ids=engram_ids,
            base_table_size=17,
            compressed_vocab_size=64,
        )
        engram_sizes = geom.num_embeddings
    vision_cfg = (
        {
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 2,
            "hidden_size": 64,
            "num_attention_heads": 4,
            "intermediate_size": 128,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "downsample_ratio": 3,
            "max_image_tokens": 16,
        }
        if with_vision
        else None
    )
    return ModelArgs(
        model_type="deepseek_v41",
        vocab_size=64,
        hidden_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        head_dim=512,
        q_lora_rank=64,
        qk_rope_head_dim=64,
        o_groups=2,
        o_lora_rank=32,
        moe_intermediate_size=64,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        rms_norm_eps=1e-6,
        sliding_window=8,
        compress_ratios=(0, 2, 2, 1, 1, 1),
        kv_source_layer_ids=(1, 3),
        index_source_layer_ids=(1, 3, 5),
        compress_rope_theta=160000.0,
        candidate_source_layer_id=3,
        candidate_topk_blocks=2,
        candidate_block_size=4,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=4,
        rope_theta=10000.0,
        max_position_embeddings=4096,
        hc_mult=4,
        hc_sinkhorn_iters=6,
        engram_layer_ids=engram_ids,
        engram_num_embeddings=engram_sizes,
        engram_vocab_size=17,
        engram_compressed_vocab_size=64,
        num_nextn_predict_layers=2 if with_mtp else 0,
        dspark_block_size=5,
        dspark_noise_token_id=59,
        dspark_target_layer_ids=(1, 4),
        dspark_markov_rank=32,
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
        image_token_id=60,
        vision_config=vision_cfg,
    )


def _init_weights(model: Model, *, seed: int = 11) -> None:
    mx.random.seed(seed)
    cast_pred = model.cast_predicate
    weights = []
    for name, val in tree_flatten(model.parameters()):
        if ".engram.embed." in name or name.startswith("lm_head."):
            continue
        dt = mx.bfloat16 if cast_pred(name) else mx.float32
        w = (mx.random.normal(val.shape) * 0.1).astype(dt)
        weights.append((name, w))
    model.load_weights(weights, strict=False)
    raw_head = (
        mx.random.normal((model.args.vocab_size, model.args.hidden_size)) * 0.1
    ).astype(mx.bfloat16)
    model.lm_head.load_bf16(raw_head)
    if model.args.has_engram:
        for layer in model.layers:
            if layer.engram is not None:
                raw_e = (
                    mx.random.normal((layer.engram.local_rows, 256), dtype=mx.bfloat16)
                    * 0.1
                )
                qw, qs = mx.quantize(raw_e, group_size=32, bits=8, mode="mxfp8")
                layer.engram.embed.weight = qw.view(mx.uint8)
                layer.engram.embed.scale = qs
        model.model._engram_token_map = mx.arange(64, dtype=mx.int64)
    mx.eval(model.parameters())


def _clone_weights(src: Model, dst: Model) -> None:
    filtered = [
        (name, val)
        for name, val in tree_flatten(deepcopy(src.parameters()))
        if not name.startswith("lm_head.") and ".engram.embed." not in name
    ]
    dst.load_weights(filtered, strict=False)
    dst.lm_head.weight = mx.array(src.lm_head.weight)
    dst.lm_head.exponent_base = src.lm_head.exponent_base
    dst.lm_head.row_offsets = mx.array(src.lm_head.row_offsets)
    dst.lm_head.exception_entries = mx.array(src.lm_head.exception_entries)
    dst.lm_head.local_vocab_size = src.lm_head.local_vocab_size
    dst.lm_head.refresh_exception_flag()
    if src.args.has_engram:
        for src_layer, dst_layer in zip(src.layers, dst.layers, strict=True):
            if src_layer.engram is not None and dst_layer.engram is not None:
                dst_layer.engram.embed.weight = mx.array(src_layer.engram.embed.weight)
                dst_layer.engram.embed.scale = mx.array(src_layer.engram.embed.scale)
        dst.model._engram_token_map = src.model._engram_token_map
    mx.eval(dst.parameters())


def _build_runtime(
    model: Model,
    *,
    block_size: int = 16,
    max_len: int = 1024,
    num_blocks: int = 128,
    token_history_fn=None,
) -> DSV41PagedAttentionRuntime:
    plan = DSV41Plan.from_config(model.args)
    runtime = DSV41PagedAttentionRuntime(
        plan, mx.bfloat16, token_history_fn=token_history_fn
    )
    specs = plan.cache_layer_configs(block_size)
    cfg = _grouping_config(block_size, max_len)
    groups = get_kv_cache_groups(cfg, specs)
    kv_cfg = get_kv_cache_config_from_groups(cfg, groups, num_blocks=num_blocks)
    kv_cfg.kv_cache_layout = "LBNHC"
    runtime.initialize_from_config(kv_cfg)
    runtime.patch_model(model)
    return runtime


def _run_step(
    model: Model,
    runtime: DSV41PagedAttentionRuntime,
    *,
    decode_reqs: list[tuple[str, list[int], list[list[int]], int, int]] = (),
    prefill_reqs: list[tuple[str, list[int], list[list[int]], int]] = (),
    merge_verify_windows: bool = True,
) -> mx.array:
    """Run one packed paged step and return logits ``(1, T, V)``.

    decode_reqs entries: (req_id, tokens, block_ids_by_group, seq_len, num_tokens)
    prefill_reqs entries: (req_id, tokens, block_ids_by_group, start_pos)
    """
    all_tokens: list[int] = []
    decode_meta = []
    req_ids: list[str] = []
    for req_id, toks, block_ids, seq_len, num_tokens in decode_reqs:
        req_ids.append(req_id)
        all_tokens.extend(toks)
        decode_meta.append((block_ids, seq_len, num_tokens))
    prefill_meta = []
    for req_id, toks, block_ids, start_pos in prefill_reqs:
        req_ids.append(req_id)
        all_tokens.extend(toks)
        prefill_meta.append((block_ids, len(toks), start_pos))

    prepare_grouped(
        decode_meta,
        prefill_meta,
        runtime.kv_group_block_sizes(),
        merge_verify_windows=merge_verify_windows,
    )
    try:
        ctx = runtime.context
        runtime.populate_step_context(req_ids=req_ids, ctx=ctx)
        logits = model(mx.array([all_tokens], dtype=mx.int32))
        outputs = [logits]
        runtime.extend_forward_eval_outputs(outputs)
        mx.eval(*outputs)
        runtime.materialize_pending_state()
        return logits
    finally:
        clear_context()


def _alloc_tables(
    runtime: DSV41PagedAttentionRuntime, base_block: int, total_len: int
) -> list[list[int]]:
    sizes = runtime.kv_group_block_sizes()
    return [
        list(
            range(
                base_block + g * 4,
                base_block + g * 4 + max(1, (total_len + bs - 1) // bs),
            )
        )
        for g, bs in enumerate(sizes)
    ]


class TestDSV41PlanSizing:
    def test_1214_plan_emits_890_bytes_per_token_full_growth(self) -> None:
        ratios = (0, 0) + (2,) * 18 + (1,) * 20
        args = SimpleNamespace(
            num_hidden_layers=40,
            sliding_window=128,
            compress_ratios=ratios,
            kv_source_layer_ids=(2, 8, 14, 20),
            index_source_layer_ids=(2, 8, 14, 20, 24, 28, 32, 36),
            candidate_source_layer_id=20,
            candidate_topk_blocks=16,
            candidate_block_size=64,
            index_topk=512,
            engram_layer_ids=(1, 14),
        )
        plan = DSV41Plan.from_config(args)
        specs = plan.cache_layer_configs(block_size=16)
        assert len(specs) == 44  # 40 window + 4 compressed full
        full_bytes_per_block = sum(
            specs[f"layers.{lid}.full"].spec.page_size_bytes for lid in (2, 8, 14, 20)
        )
        assert full_bytes_per_block / 16 == 890
        assert specs["layers.0.window"].spec.page_size_bytes == 16 * 528


class TestDSV41PagedParity:
    def test_packed_prefill_decode_and_engram_match_reference(self) -> None:
        args = _make_tiny_args(with_engram=True)
        reference = Model(args)
        _init_weights(reference, seed=2)

        paged = Model(args)
        _clone_weights(reference, paged)

        histories = {
            "r0": [5, 11, 23, 7, 13, 29, 3, 19, 31, 41, 2, 17, 25, 37],
            "r1": [9, 14, 21, 33, 6, 18, 27, 12, 44],
        }
        runtime = _build_runtime(
            paged,
            block_size=16,
            token_history_fn=lambda rid, end: histories[rid][max(0, end - 3) : end],
        )

        # Unpaged references per request (split at odd offsets so ratio=2 compressor
        # across chunks/decode is exercised end-to-end).
        ref_r0 = reference.make_cache()
        out0_p0 = reference(mx.array([histories["r0"][:9]], dtype=mx.int32), cache=ref_r0)
        out0_d1 = reference(mx.array([histories["r0"][9:12]], dtype=mx.int32), cache=ref_r0)
        out0_d2 = reference(mx.array([histories["r0"][12:14]], dtype=mx.int32), cache=ref_r0)
        mx.eval(out0_p0, out0_d1, out0_d2)

        ref_r1 = reference.make_cache()
        out1_p0 = reference(mx.array([histories["r1"][:6]], dtype=mx.int32), cache=ref_r1)
        out1_d1 = reference(mx.array([histories["r1"][6:9]], dtype=mx.int32), cache=ref_r1)
        mx.eval(out1_p0, out1_d1)

        bt0 = _alloc_tables(runtime, 0, 16)
        bt1 = _alloc_tables(runtime, 32, 16)

        # Step 1: mixed batched prefill (9 tokens r0 [odd end!], 6 tokens r1 [even])
        logits1 = _run_step(
            paged,
            runtime,
            prefill_reqs=[
                ("r0", histories["r0"][:9], bt0, 0),
                ("r1", histories["r1"][:6], bt1, 0),
            ],
        )
        np.testing.assert_allclose(
            np.asarray(logits1[0, :9].astype(mx.float32)),
            np.asarray(out0_p0[0].astype(mx.float32)),
            atol=5e-3,
            rtol=5e-3,
        )
        np.testing.assert_allclose(
            np.asarray(logits1[0, 9:15].astype(mx.float32)),
            np.asarray(out1_p0[0].astype(mx.float32)),
            atol=5e-3,
            rtol=5e-3,
        )

        # Step 2: batched decode/spec-verify windows (r0 starts at odd pos 9, r1 at even pos 6)
        logits2 = _run_step(
            paged,
            runtime,
            decode_reqs=[
                ("r0", histories["r0"][9:12], bt0, 9, 3),
                ("r1", histories["r1"][6:9], bt1, 6, 3),
            ],
        )
        np.testing.assert_allclose(
            np.asarray(logits2[0, :3].astype(mx.float32)),
            np.asarray(out0_d1[0].astype(mx.float32)),
            atol=5e-3,
            rtol=5e-3,
        )
        np.testing.assert_allclose(
            np.asarray(logits2[0, 3:6].astype(mx.float32)),
            np.asarray(out1_d1[0].astype(mx.float32)),
            atol=5e-3,
            rtol=5e-3,
        )

        # Step 3: simulate rejection on r0 so r0 keeps only first 2 of 3 (next start = 11 + 1? No,
        # continue sequentially from 12 using odd boundary rollback test below).
        logits3 = _run_step(
            paged,
            runtime,
            decode_reqs=[("r0", histories["r0"][12:14], bt0, 12, 2)],
        )
        np.testing.assert_allclose(
            np.asarray(logits3[0, :2].astype(mx.float32)),
            np.asarray(out0_d2[0].astype(mx.float32)),
            atol=5e-3,
            rtol=5e-3,
        )

    def test_speculative_rejection_rollback_at_odd_compressor_boundary(self) -> None:
        args = _make_tiny_args(with_engram=False)
        reference = Model(args)
        _init_weights(reference, seed=29)

        paged = Model(args)
        _clone_weights(reference, paged)
        runtime = _build_runtime(paged, block_size=16)

        prefix = [4, 7, 11, 15, 19]  # ends at 5 (odd -> position 4 unpaired!)
        verify_draft = [21, 22, 23, 24]  # speculative verify span at pos 5,6,7,8
        # Suppose draft 21 accepted, draft 22 rejected and corrected to token 42:
        committed_step2 = [21, 42]  # pos 5, 6 (next start_pos = 7 [odd!], pos 6 stashed!)
        step3_tokens = [31]  # pos 7 -> pairs (6=42, 7=31) into entry 3!

        ref_cache = reference.make_cache()
        r0 = reference(mx.array([prefix], dtype=mx.int32), cache=ref_cache)
        r1 = reference(mx.array([committed_step2], dtype=mx.int32), cache=ref_cache)
        r2 = reference(mx.array([step3_tokens], dtype=mx.int32), cache=ref_cache)
        mx.eval(r0, r1, r2)

        bt = _alloc_tables(runtime, 0, 16)
        _run_step(paged, runtime, prefill_reqs=[("req", prefix, bt, 0)])
        # Verify span proposes wrong tail [22, 23, 24] starting at 5:
        _run_step(paged, runtime, decode_reqs=[("req", verify_draft, bt, 5, 4)])
        # Rejected after index 0 (only token 21 accepted, next token corrected to 42 at pos 6?
        # Wait: verify input_token_ids=[last=21, d0=22, d1=23, d2=24]; assume pos 5 had tok 21 (accepted)
        # and pos 6 was corrected to 42 -> real seq after step 2 has 42 at pos 6, step 3 resumes at 7:
        _run_step(paged, runtime, decode_reqs=[("req", [42, 31], bt, 6, 2)])
        # Wait: re-verify full match against reference on pos 6=42, pos 7=31!
        # Since prefill wrote pos 0..4 (`prefix`), verify wrote pos 5 (`21`) + bogus 6,7,8,
        # resuming at pos 6 with `[42, 31]` overwrites window slot 6 & 7 AND even_cache[6]!
        # Let's compare `pos=7` logits against reference `[prefix, 21, 42, 31]`:
        ref_cache2 = reference.make_cache()
        reference(mx.array([prefix + [21]], dtype=mx.int32), cache=ref_cache2)
        ref_tail = reference(mx.array([[42, 31]], dtype=mx.int32), cache=ref_cache2)
        paged2 = _run_step(paged, runtime, decode_reqs=[("req", [18], bt, 8, 1)])
        ref_next = reference(mx.array([[18]], dtype=mx.int32), cache=ref_cache2)
        mx.eval(ref_tail, ref_next)
        np.testing.assert_allclose(
            np.asarray(paged2[0, 0].astype(mx.float32)),
            np.asarray(ref_next[0, 0].astype(mx.float32)),
            atol=5e-3,
            rtol=5e-3,
        )

    def test_prefix_cache_block_boundary_hit(self) -> None:
        args = _make_tiny_args(with_engram=False)
        reference = Model(args)
        _init_weights(reference, seed=17)
        paged = Model(args)
        _clone_weights(reference, paged)
        runtime = _build_runtime(paged, block_size=16)

        shared_prefix = [int(i % 40) + 1 for i in range(16)]
        suffix_a = [41, 42, 43]
        suffix_b = [45, 46]

        ref_cache_a = reference.make_cache()
        reference(mx.array([shared_prefix], dtype=mx.int32), cache=ref_cache_a)
        ref_a = reference(mx.array([suffix_a], dtype=mx.int32), cache=ref_cache_a)
        ref_cache_b = reference.make_cache()
        reference(mx.array([shared_prefix], dtype=mx.int32), cache=ref_cache_b)
        ref_b = reference(mx.array([suffix_b], dtype=mx.int32), cache=ref_cache_b)
        mx.eval(ref_a, ref_b)

        # Prefix request occupies block 0 in every cache group.
        sizes = runtime.kv_group_block_sizes()
        prefix_bt = [[g * 10 + 0] for g in range(len(sizes))]
        _run_step(paged, runtime, prefill_reqs=[("p0", shared_prefix, prefix_bt, 0)])

        # New requests share block 0 and allocate separate tail blocks for pos 16..
        bt_a = [[g * 10 + 0, g * 10 + 1] for g in range(len(sizes))]
        bt_b = [[g * 10 + 0, g * 10 + 2] for g in range(len(sizes))]
        logits = _run_step(
            paged,
            runtime,
            prefill_reqs=[
                ("qa", suffix_a, bt_a, 16),
                ("qb", suffix_b, bt_b, 16),
            ],
        )
        np.testing.assert_allclose(
            np.asarray(logits[0, :3].astype(mx.float32)),
            np.asarray(ref_a[0].astype(mx.float32)),
            atol=5e-3,
            rtol=5e-3,
        )
        np.testing.assert_allclose(
            np.asarray(logits[0, 3:5].astype(mx.float32)),
            np.asarray(ref_b[0].astype(mx.float32)),
            atol=5e-3,
            rtol=5e-3,
        )


class TestDeepseekV41MultimodalAdapter:
    def test_profile_features_and_encode_forward(self) -> None:
        args = _make_tiny_args(with_vision=True)
        model = Model(args)
        _init_weights(model, seed=37)
        # Construct adapter BEFORE patch_model(), matching runner startup order.
        adapter = DeepseekV41MultimodalAdapter.from_loaded_model(model)
        runtime = _build_runtime(model, block_size=16)

        feats = adapter.profile_features()
        assert len(feats) == 1
        encoded = adapter.encode_multimodal(feats)
        assert len(encoded) == 1
        n_img = feats[0].mm_position.get_num_embeds()
        assert int(encoded[0].hidden_states.shape[0]) == n_img

        # Run call_lm and call_lm_hidden_states under paged context with image placeholders.
        ids_list = [5] + [args.image_token_id] * n_img + [7]
        bt = _alloc_tables(runtime, 0, len(ids_list) + 16)
        prepare_grouped([], [(bt, len(ids_list), 0)], runtime.kv_group_block_sizes())
        try:
            runtime.populate_step_context(req_ids=["mm0"], ctx=runtime.context)
            input_ids = mx.array([ids_list], dtype=mx.int32)
            base_embeds = adapter.embed_tokens(input_ids)
            from vllm_metal.multimodal.embeddings import merge_multimodal_embeddings

            mask_np = np.zeros((1, len(ids_list)), dtype=bool)
            mask_np[0, 1 : 1 + n_img] = True
            merged = merge_multimodal_embeddings(
                base_embeds, [encoded[0].hidden_states], mx.array(mask_np)
            )
            hidden = adapter.call_lm_hidden_states(
                input_ids,
                merged,
                [],
                mx.zeros((3, 1, len(ids_list)), dtype=mx.int32),
            )
            logits = adapter.call_lm(
                input_ids,
                merged,
                [],
                mx.zeros((3, 1, len(ids_list)), dtype=mx.int32),
            )
            mx.eval(hidden, logits)
            assert hidden.shape == (1, len(ids_list), args.hidden_size)
            assert logits.shape == (1, len(ids_list), args.vocab_size)
        finally:
            clear_context()


class TestDSV41FusedKernels:
    def test_paged_rope_kv_norm_write_window_and_mla_inv_rope_parity(self) -> None:
        ops = get_ops()
        mx.random.seed(11)
        rope = YarnRoPE(
            dims=64,
            traditional=True,
            max_position_embeddings=2048,
            base=160000.0,
            scaling_factor=4.0,
            mscale=1.2,
            mscale_all_dim=1.0,
        )
        pos = mx.array([0, 3, 19, 45], dtype=mx.int32)

        for head_dim, num_heads in ((512, 8), (128, 32)):
            x = mx.random.normal((4, num_heads, head_dim)).astype(mx.bfloat16)
            got_fwd = ops.dsv41_paged_rope(
                x, pos, rope._freqs, scale=2.0, mscale=float(rope.mscale), inverse=False
            )
            tail = rope(
                x[..., -64:].astype(mx.float32)[:, :, None, :],
                offset=pos,
                scale=2.0,
                inverse=False,
            )[:, :, 0, :].astype(mx.bfloat16)
            ref_fwd = mx.concatenate([x[..., :-64], tail], axis=-1)
            mx.eval(got_fwd, ref_fwd)
            np.testing.assert_allclose(
                np.asarray(got_fwd.astype(mx.float32)),
                np.asarray(ref_fwd.astype(mx.float32)),
                atol=2e-2,
                rtol=2e-2,
            )

            got_inv = ops.dsv41_paged_rope(
                x,
                pos,
                rope._freqs,
                scale=1.0,
                mscale=1.0 / float(rope.mscale),
                inverse=True,
            )
            tail_inv = rope(
                x[..., -64:].astype(mx.float32)[:, :, None, :],
                offset=pos,
                scale=1.0,
                inverse=True,
            )[:, :, 0, :].astype(mx.bfloat16)
            ref_inv = mx.concatenate([x[..., :-64], tail_inv], axis=-1)
            mx.eval(got_inv, ref_inv)
            np.testing.assert_allclose(
                np.asarray(got_inv.astype(mx.float32)),
                np.asarray(ref_inv.astype(mx.float32)),
                atol=2e-2,
                rtol=2e-2,
            )

        # Float32 paged RoPE parity for compressor/indexer paths.
        xf32 = mx.random.normal((4, 512)).astype(mx.float32)
        got_f32 = ops.dsv41_paged_rope(
            xf32,
            pos,
            rope._freqs,
            scale=2.0,
            mscale=float(rope.mscale),
            inverse=False,
        )
        tail_f32 = rope(
            xf32[..., -64:][:, None, None, :],
            offset=pos,
            scale=2.0,
            inverse=False,
        )[:, 0, 0, :]
        ref_f32 = mx.concatenate([xf32[..., :-64], tail_f32], axis=-1)
        mx.eval(got_f32, ref_f32)
        np.testing.assert_allclose(
            np.asarray(got_f32),
            np.asarray(ref_f32),
            atol=1e-5,
            rtol=1e-5,
        )

        # Fused RMSNorm + RoPE + MXFP8 window scatter parity.
        kv_raw = mx.random.normal((4, 512)).astype(mx.bfloat16)
        nw = mx.random.uniform(0.5, 1.5, shape=(512,)).astype(mx.bfloat16)
        slots = mx.array([2, 7, 17, 29], dtype=mx.int32)
        eps = 1e-6

        win_fused = mx.zeros((4, 16, 528), dtype=mx.uint8)
        win_fused = ops.dsv41_kv_norm_rope_write_window(
            kv_raw, nw, win_fused, slots, pos, rope._freqs, eps, 1.0, float(rope.mscale)
        )
        win_ref = mx.zeros((4, 16, 528), dtype=mx.uint8)
        normed = mx.fast.rms_norm(kv_raw, nw, eps)
        tail_kv = rope(
            normed[..., -64:].astype(mx.float32)[:, None, None, :],
            offset=pos,
            scale=1.0,
            inverse=False,
        )[:, 0, 0, :].astype(mx.bfloat16)
        kv_ref = mx.concatenate([normed[..., :-64], tail_kv], axis=-1)
        win_ref = ops.dsv41_write_window_cache(kv_ref, win_ref, slots)
        mx.eval(win_fused, win_ref)
        assert np.array_equal(np.asarray(win_fused), np.asarray(win_ref))

        # Sparse MLA with in-epilogue inverse RoPE + auto heads_per_tg <= 2 for T > 8.
        q_mla = mx.random.normal((10, 8, 512)).astype(mx.bfloat16)
        sinks = mx.zeros((8,), dtype=mx.float32)
        win_bt = mx.array([[0, 1]], dtype=mx.int32)
        req_ids = mx.zeros((10,), dtype=mx.int32)
        q_pos = mx.arange(10, dtype=mx.int32)
        win_fill = ops.dsv41_write_window_cache(
            mx.random.normal((10, 512)).astype(mx.bfloat16),
            mx.zeros((2, 16, 528), dtype=mx.uint8),
            q_pos,
        )
        mla_fused = ops.dsv41_paged_sparse_mla(
            q_mla,
            sinks,
            win_fill,
            win_bt,
            req_ids,
            q_pos,
            128,
            512**-0.5,
            rope_freqs=rope._freqs,
            rope_scale=1.0,
            rope_inv_mscale=1.0 / float(rope.mscale),
        )
        mla_base = ops.dsv41_paged_sparse_mla(
            q_mla,
            sinks,
            win_fill,
            win_bt,
            req_ids,
            q_pos,
            128,
            512**-0.5,
        )
        mla_ref = ops.dsv41_paged_rope(
            mla_base,
            q_pos,
            rope._freqs,
            scale=1.0,
            mscale=1.0 / float(rope.mscale),
            inverse=True,
        )
        mx.eval(mla_fused, mla_ref)
        np.testing.assert_allclose(
            np.asarray(mla_fused.astype(mx.float32)),
            np.asarray(mla_ref.astype(mx.float32)),
            atol=5e-3,
            rtol=5e-3,
        )

    def test_mxfp4_moe_kernels_non_aligned_and_paged_moe_parity(self) -> None:
        from mlx_lm.models.deepseek_v41.layers import MoE

        ops = get_ops()
        mx.random.seed(23)
        # Exercise E=16, T=7, k=4 (collisions), K=1152 (not divisible by 512), N=12 (edge TG).
        t_tok, k_in, n_mid, d_out, num_exp, top_k = 7, 64, 1152, 12, 16, 4
        x = mx.random.normal((t_tok, k_in)).astype(mx.bfloat16)

        def _make_mxfp4_switch(e: int, out_d: int, in_d: int) -> QuantizedSwitchLinear:
            mod = QuantizedSwitchLinear(
                in_d, out_d, e, bias=False, group_size=32, bits=4, mode="mxfp4"
            )
            mod["weight"] = mx.random.randint(
                0, 2**31 - 1, shape=(e, out_d, in_d // 8), dtype=mx.uint32
            )
            mod["scales"] = mx.random.randint(
                122, 129, shape=(e, out_d, in_d // 32), dtype=mx.uint8
            )
            return mod

        gp = _make_mxfp4_switch(num_exp, n_mid, k_in)
        up = _make_mxfp4_switch(num_exp, n_mid, k_in)
        dp = _make_mxfp4_switch(num_exp, d_out, n_mid)
        inds = mx.array(
            [[0, 2, 5, 0], [2, 2, 1, 7], [0, 3, 2, 5], [15, 0, 2, 4], [2, 5, 9, 12], [0, 1, 2, 3], [5, 5, 6, 7]],
            dtype=mx.uint32,
        )
        scores = mx.random.uniform(0.1, 1.0, shape=(t_tok, top_k)).astype(mx.float32)

        c_exp, c_pairs, p_to_out = ops.dsv41_moe_group_routes(inds, num_exp)
        assert c_pairs.shape == (t_tok * top_k * 4,)
        inter = ops.dsv41_mxfp4_moe_gate_up_swiglu(
            x, gp["weight"], gp["scales"], up["weight"], up["scales"], c_exp, c_pairs, top_k, 10.0
        )
        assert inter.shape == (t_tok * top_k, n_mid)
        exp_out = ops.dsv41_mxfp4_moe_down(
            inter, dp["weight"], dp["scales"], c_exp, c_pairs
        )
        assert exp_out.shape == (t_tok * top_k, d_out)
        shared_out = mx.random.normal((t_tok, d_out)).astype(mx.bfloat16)
        got = ops.dsv41_moe_combine(exp_out, scores, p_to_out, shared_out=shared_out)

        gp_f = mx.dequantize(
            gp["weight"], gp["scales"], group_size=32, bits=4, mode="mxfp4", dtype=mx.float32
        )
        up_f = mx.dequantize(
            up["weight"], up["scales"], group_size=32, bits=4, mode="mxfp4", dtype=mx.float32
        )
        dp_f = mx.dequantize(
            dp["weight"], dp["scales"], group_size=32, bits=4, mode="mxfp4", dtype=mx.float32
        )
        xf = x.astype(mx.float32)
        g_ref = mx.clip(mx.einsum("tk,tenk->ten", xf, gp_f[inds]), None, 10.0)
        u_ref = mx.clip(mx.einsum("tk,tenk->ten", xf, up_f[inds]), -10.0, 10.0)
        act_ref = (nn.silu(g_ref) * u_ref).astype(mx.bfloat16).astype(mx.float32)
        routed_ref = mx.einsum("ten,tedn->ted", act_ref, dp_f[inds])
        ref = mx.sum(routed_ref * scores[:, :, None], axis=1) + shared_out.astype(mx.float32)
        mx.eval(got, ref)
        np.testing.assert_allclose(
            np.asarray(got.astype(mx.float32)), np.asarray(ref), atol=5e-2, rtol=3e-2
        )

        # Verify _PagedMoE wrapper dispatches identically when attached to MoE.
        from vllm_metal.attention.runtime.dsv41 import _PagedMoE

        tiny = _make_tiny_args(with_engram=False)
        tiny.hidden_size = 64
        tiny.moe_intermediate_size = 128
        tiny.n_routed_experts = 8
        tiny.num_experts_per_tok = 2
        def _make_q_switch(e: int, out_d: int, in_d: int) -> QuantizedSwitchLinear:
            mod = QuantizedSwitchLinear(
                in_d, out_d, e, bias=False, group_size=32, bits=4, mode="mxfp4"
            )
            w = (mx.random.normal((e, out_d, in_d)) * 0.05).astype(mx.bfloat16)
            qw, qs = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")
            mod["weight"], mod["scales"] = qw, qs
            return mod

        moe = MoE(tiny)
        moe.experts.switch_mlp.gate_proj = _make_q_switch(8, 128, 64)
        moe.experts.switch_mlp.up_proj = _make_q_switch(8, 128, 64)
        moe.experts.switch_mlp.down_proj = _make_q_switch(8, 64, 128)
        moe.gate.weight = mx.random.normal(moe.gate.weight.shape) * 0.05
        moe.gate.e_score_correction_bias = (
            mx.random.normal(moe.gate.e_score_correction_bias.shape) * 0.01
        )
        for attr, shape in (
            ("gate_proj", (128, 64)),
            ("up_proj", (128, 64)),
            ("down_proj", (64, 128)),
        ):
            getattr(moe.shared_experts, attr).weight = (
                mx.random.normal(shape) * 0.05
            ).astype(mx.bfloat16)
        x3 = mx.random.normal((1, 5, 64)).astype(mx.bfloat16)
        ref_moe = moe(x3)
        paged_moe = _PagedMoE(moe)
        got_moe = paged_moe(x3)
        mx.eval(ref_moe, got_moe)
        np.testing.assert_allclose(
            np.asarray(got_moe.astype(mx.float32)),
            np.asarray(ref_moe.astype(mx.float32)),
            atol=5e-3,
            rtol=5e-3,
        )

    def test_indexer_candidate_and_mma_parity_including_mixed_request_tile(self) -> None:
        ops = get_ops()
        mx.random.seed(31)
        num_blocks, block_entries, ratio = 16, 16, 1
        max_entries = 96
        full_cache = mx.zeros((num_blocks, block_entries, 356), dtype=mx.uint8)
        ckv = mx.random.normal((max_entries, 512)).astype(mx.bfloat16)
        ik = mx.random.normal((max_entries, 128)).astype(mx.bfloat16)
        slots = mx.arange(max_entries, dtype=mx.int32)
        full_cache = ops.dsv41_write_full_cache(ckv, ik, full_cache, slots)

        # Two requests share a 16-row tile at row 10 -> exercises mixed-req fallback!
        t_tok = 35
        q = mx.random.normal((t_tok, 32, 128)).astype(mx.bfloat16)
        weights = mx.random.uniform(0.0, 0.5, shape=(t_tok, 32)).astype(mx.float32)
        bt = mx.array(
            [[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]], dtype=mx.int32
        )
        req_ids = mx.array([0] * 10 + [1] * 25, dtype=mx.int32)
        q_pos = mx.array(list(range(20, 30)) + list(range(40, 65)), dtype=mx.int32)

        ref = ops.dsv41_paged_indexer_scores(
            q, weights, full_cache, bt, req_ids, q_pos, ratio, max_entries
        )
        q_fp4 = ops.dsv41_quant_fp4_q(q)
        mma = ops.dsv41_paged_indexer_scores_mma(
            q_fp4, weights, full_cache, bt, req_ids, q_pos, ratio, max_entries
        )
        mx.eval(ref, mma)
        ref_np = np.asarray(ref)
        mma_np = np.asarray(mma)
        assert np.array_equal(np.isfinite(ref_np), np.isfinite(mma_np))
        finite = np.isfinite(ref_np)
        np.testing.assert_allclose(mma_np[finite], ref_np[finite], atol=2e-2, rtol=1e-2)

        # Candidate block scoring with cand_block_size=8 and -1 / out-of-window slots.
        cand_blocks = mx.array(
            np.tile(np.array([[0, 2, 5, -1]], dtype=np.int32), (t_tok, 1))
        )
        c_scores, c_entries = ops.dsv41_paged_indexer_candidate_scores(
            q, weights, full_cache, bt, req_ids, q_pos, cand_blocks, ratio, 8, max_entries
        )
        mx.eval(c_scores, c_entries)
        cs_np = np.asarray(c_scores)
        ce_np = np.asarray(c_entries)
        for ti in range(t_tok):
            for ci in range(ce_np.shape[1]):
                e = int(ce_np[ti, ci])
                if e >= 0:
                    np.testing.assert_allclose(cs_np[ti, ci], ref_np[ti, e], atol=1e-5)
                else:
                    assert cs_np[ti, ci] == -np.inf

    def test_ced_causal_cone_skip_and_dense_prefix_cache_guard(self) -> None:
        args = _make_tiny_args(with_engram=False)
        args.sliding_window = 4
        plan = DSV41Plan.from_config(args)
        assert plan.ced_decoder_start == 3
        cfgs = plan.cache_layer_configs(16)
        assert cfgs[plan.window_name(0)].manager_config.params.bounded_replay is False
        assert cfgs[plan.window_name(2)].manager_config.params.bounded_replay is False
        assert cfgs[plan.window_name(3)].manager_config.params.bounded_replay is True
        assert cfgs[plan.window_name(5)].manager_config.params.bounded_replay is True

        reference = Model(args)
        _init_weights(reference, seed=53)
        paged = Model(args)
        _clone_weights(reference, paged)
        runtime = _build_runtime(paged, block_size=16, max_len=128, num_blocks=64)

        prompt = [int((i * 7 + 3) % 60) + 1 for i in range(36)]
        # Bounded-replay oracle at ced_start=3: prefill [0..32), clear decoder windows
        # for layers 3..5, then forward [32..36) matching bounded replay at decoder_floor=32.
        from mlx_lm.models.deepseek_v41.model import _window_indices, collapse

        ref_cache = reference.make_cache()
        _ref_pre = reference(mx.array([prompt[:32]], dtype=mx.int32), cache=ref_cache)
        mx.eval(_ref_pre)
        for l_idx in range(3, 6):
            ref_cache[l_idx].window = None
        tail_ids = mx.array([prompt[32:36]], dtype=mx.int32)
        w_enc = _window_indices(previous=4, length=4, window=4)
        win_enc = mx.broadcast_to(w_enc, (1, *w_enc.shape))
        w_dec = _window_indices(previous=0, length=4, window=4)
        win_dec = mx.broadcast_to(w_dec, (1, *w_dec.shape))
        h_ref = reference.model.embed_tokens(tail_ids)
        st_ref = mx.broadcast_to(
            h_ref[:, :, None, :],
            (1, 4, args.hc_mult, args.hidden_size),
        )
        pm_ref = mx.zeros((1, 4, args.hc_mult), dtype=mx.float32)
        pm_ref[..., 0] = 1.0
        shared_ref: dict[str, mx.array | None] = {}
        for l_idx in range(6):
            st_ref, pm_ref = reference.model.layers[l_idx](
                st_ref,
                pm_ref,
                start_pos=32,
                window_idx=win_enc if l_idx < 3 else win_dec,
                cache=ref_cache[l_idx],
                shared=shared_ref,
                input_ids=tail_ids,
                token_map=reference.model._engram_token_map,
            )
        ref_logits = reference.lm_head(reference.model.norm(collapse(st_ref, pm_ref)))
        mx.eval(ref_logits)

        runtime_ref = _build_runtime(paged, block_size=16, max_len=128, num_blocks=64)
        bt_ref = _alloc_tables(runtime_ref, 0, 64)
        prepare_grouped(
            [],
            [(bt_ref, 36, 0)],
            runtime_ref.kv_group_block_sizes(),
            prefill_prompt_lens=(36,),
            enable_prefix_caching=False,
        )
        try:
            runtime_ref.populate_step_context(req_ids=["r_full"], ctx=runtime_ref.context)
            single_logits = paged(mx.array([prompt], dtype=mx.int32))
            assert paged.model._last_dspark_ced_skipped is False
            outs = [single_logits]
            runtime_ref.extend_forward_eval_outputs(outs)
            mx.eval(*outs)
            runtime_ref.materialize_pending_state()
        finally:
            clear_context()
        np.testing.assert_allclose(
            np.asarray(single_logits[0, -1].astype(mx.float32)),
            np.asarray(ref_logits[0, -1].astype(mx.float32)),
            atol=2e-2,
            rtol=2e-2,
        )
        assert int(mx.argmax(single_logits[0, -1])) == int(mx.argmax(ref_logits[0, -1]))

        paged_chunked = Model(args)
        _clone_weights(reference, paged_chunked)
        runtime = _build_runtime(paged_chunked, block_size=16, max_len=128, num_blocks=64)
        bt = _alloc_tables(runtime, 0, 64)
        # Chunks (0, 12) and (12, 24) end <= 36 - 4 = 32 -> encoder-only CED skip
        # even when dense prefix caching (retention=None) is active; final chunk
        # (24, 36) compacts layers >= 3 down to the last 4 rows [32..36).
        chunks = [(0, 12, True), (12, 24, True), (24, 36, False)]
        dense_logits = None
        for lo, hi, expect_skip in chunks:
            prepare_grouped(
                [],
                [(bt, hi - lo, lo)],
                runtime.kv_group_block_sizes(),
                prefill_prompt_lens=(36,),
                enable_prefix_caching=True,
                prefix_cache_retention_interval=None,
            )
            try:
                runtime.populate_step_context(req_ids=["r_dense"], ctx=runtime.context)
                dense_logits = paged_chunked(mx.array([prompt[lo:hi]], dtype=mx.int32))
                assert bool(paged_chunked.model._last_dspark_ced_skipped) is expect_skip
                outs = [dense_logits]
                runtime.extend_forward_eval_outputs(outs)
                mx.eval(*outs)
                runtime.materialize_pending_state()
            finally:
                clear_context()
        assert dense_logits is not None
        np.testing.assert_allclose(
            np.asarray(dense_logits[0, -1].astype(mx.float32)),
            np.asarray(single_logits[0, -1].astype(mx.float32)),
            atol=5e-3,
            rtol=5e-3,
        )

        # Asymmetric split crossing decoder_floor=32 -> (0, 34) + (34, 36).
        paged_split = Model(args)
        _clone_weights(reference, paged_split)
        rt_split = _build_runtime(paged_split, block_size=16, max_len=128, num_blocks=64)
        bt_split = _alloc_tables(rt_split, 0, 64)
        split_logits = None
        for lo, hi in ((0, 34), (34, 36)):
            prepare_grouped(
                [],
                [(bt_split, hi - lo, lo)],
                rt_split.kv_group_block_sizes(),
                prefill_prompt_lens=(36,),
                enable_prefix_caching=True,
                prefix_cache_retention_interval=8192,
            )
            try:
                rt_split.populate_step_context(req_ids=["r_split"], ctx=rt_split.context)
                paged_split.model._inner._capture_dspark_aux_override = True
                try:
                    split_logits = paged_split(
                        mx.array([prompt[lo:hi]], dtype=mx.int32)
                    )
                finally:
                    paged_split.model._inner._capture_dspark_aux_override = False
                assert paged_split.model._last_dspark_ced_skipped is False
                assert len(paged_split.model._inner._last_dspark_aux) == len(
                    args.dspark_target_layer_ids
                )
                for aux_arr in paged_split.model._inner._last_dspark_aux:
                    assert aux_arr.shape == (1, hi - lo, args.hidden_size)
                outs = [split_logits]
                rt_split.extend_forward_eval_outputs(outs)
                mx.eval(*outs, *paged_split.model._inner._last_dspark_aux)
                rt_split.materialize_pending_state()
            finally:
                clear_context()
        assert split_logits is not None
        np.testing.assert_allclose(
            np.asarray(split_logits[0, -1].astype(mx.float32)),
            np.asarray(single_logits[0, -1].astype(mx.float32)),
            atol=5e-3,
            rtol=5e-3,
        )

        # Prefix-hit replay from replay_start=28 (hit [0..32)) reuses cached encoder
        # + full blocks without overwriting <32 and matches single_logits.
        saved_enc_win = np.array(runtime.window_views[0][:2], copy=True)
        saved_full = np.array(runtime.full_views[1][:2], copy=True)
        prepare_grouped(
            [],
            [(bt, 8, 28)],
            runtime.kv_group_block_sizes(),
            prefill_prompt_lens=(36,),
            enable_prefix_caching=True,
            prefix_cache_retention_interval=0,
        )
        try:
            runtime.set_step_replay_metadata(
                decoder_floors=[32], prefix_hit_ends=[32]
            )
            runtime.populate_step_context(req_ids=["r_replay"], ctx=runtime.context)
            replay_logits = paged_chunked(mx.array([prompt[28:36]], dtype=mx.int32))
            outs = [replay_logits]
            runtime.extend_forward_eval_outputs(outs)
            mx.eval(*outs)
            runtime.materialize_pending_state()
        finally:
            clear_context()
        assert np.array_equal(np.asarray(runtime.window_views[0][:2]), saved_enc_win)
        assert np.array_equal(np.asarray(runtime.full_views[1][:2]), saved_full)
        np.testing.assert_allclose(
            np.asarray(replay_logits[0, -1].astype(mx.float32)),
            np.asarray(dense_logits[0, -1].astype(mx.float32)),
            atol=5e-3,
            rtol=5e-3,
        )

    def test_paged_mtp_draft_mla_parity(self) -> None:
        from vllm_metal.v1.spec_decode.dspark_embedded import _unpack_mxfp8_rows

        ops = get_ops()
        mx.random.seed(67)
        num_heads = 8
        block_size = 16
        sliding_window = 10
        k_draft = 5
        rope = YarnRoPE(
            dims=64,
            traditional=True,
            max_position_embeddings=256,
            base=160000.0,
            scaling_factor=4.0,
            mscale=1.2,
            mscale_all_dim=1.0,
        )
        sinks = mx.random.normal((num_heads,)).astype(mx.float32) * 0.25
        win_cache = mx.zeros((8, block_size, 528), dtype=mx.uint8)
        all_kv = (mx.random.normal((40, 512)) * 0.6).astype(mx.bfloat16)
        # Request 0 uses blocks [0, 1] at positions [0..20) (floor=13 -> window [13..20));
        # Request 1 uses blocks [3, 4] at positions [0..6) (floor=0 -> window [0..6)).
        bt0_kv_slots = np.arange(0, 20, dtype=np.int32)
        bt1_kv_slots = np.arange(48, 54, dtype=np.int32)
        win_cache = ops.dsv41_write_window_cache(
            all_kv[:20], win_cache, mx.array(bt0_kv_slots, dtype=mx.int32)
        )
        win_cache = ops.dsv41_write_window_cache(
            all_kv[20:26], win_cache, mx.array(bt1_kv_slots, dtype=mx.int32)
        )
        mx.eval(win_cache)

        for ctx_lens_list, floors_list, bt_rows in (
            ([20], [13], [[0, 1]]),
            ([20, 6], [13, 0], [[0, 1], [3, 4]]),
        ):
            b = len(ctx_lens_list)
            q = (mx.random.normal((b * k_draft, num_heads, 512)) * 0.5).astype(
                mx.bfloat16
            )
            draft_kv = (mx.random.normal((b * k_draft, 512)) * 0.5).astype(
                mx.bfloat16
            )
            win_bt = mx.array(bt_rows, dtype=mx.int32)
            ctx_lens = mx.array(ctx_lens_list, dtype=mx.int32)
            floors = mx.array(floors_list, dtype=mx.int32)

            got = ops.dsv41_paged_mtp_draft_mla(
                q,
                draft_kv,
                sinks,
                win_cache,
                win_bt,
                ctx_lens,
                k_draft,
                sliding_window,
                512**-0.5,
                rope_freqs=rope._freqs,
                rope_scale=1.0,
                rope_inv_mscale=1.0 / float(rope.mscale),
                replay_starts=floors,
            )

            ref_rows: list[mx.array] = []
            for req_i, (c_len, floor) in enumerate(
                zip(ctx_lens_list, floors_list, strict=True)
            ):
                w_start = max(floor, c_len - sliding_window)
                pos_w = np.arange(w_start, c_len, dtype=np.int32)
                b_row = np.asarray(bt_rows[req_i], dtype=np.int32)
                raw = win_cache[
                    mx.array(b_row[pos_w // block_size], dtype=mx.int32),
                    mx.array(pos_w % block_size, dtype=mx.int32),
                ]
                hist_k = _unpack_mxfp8_rows(raw, mx.float32)
                dk = draft_kv[req_i * k_draft : (req_i + 1) * k_draft].astype(mx.float32)
                keys = mx.concatenate([hist_k, dk], axis=0)[None, None, :, :]
                q_req = q[req_i * k_draft : (req_i + 1) * k_draft][None].transpose(
                    0, 2, 1, 3
                ).astype(mx.float32)
                att = mx.fast.scaled_dot_product_attention(
                    q_req,
                    keys,
                    keys,
                    scale=512**-0.5,
                    mask=None,
                    sinks=sinks,
                ).transpose(0, 2, 1, 3)[0].astype(mx.bfloat16)
                att = ops.dsv41_paged_rope(
                    att,
                    mx.arange(c_len, c_len + k_draft, dtype=mx.int32),
                    rope._freqs,
                    scale=1.0,
                    mscale=1.0 / float(rope.mscale),
                    inverse=True,
                )
                ref_rows.append(att)
            ref = mx.concatenate(ref_rows, axis=0)
            mx.eval(got, ref)
            np.testing.assert_allclose(
                np.asarray(got.astype(mx.float32)),
                np.asarray(ref.astype(mx.float32)),
                atol=2e-2,
                rtol=2e-2,
            )

    def test_unscheduled_slice_inputs_are_made_contiguous(self) -> None:
        ops = get_ops()
        a = mx.arange(10 * 1792, dtype=mx.float32).reshape(10, 1792).astype(mx.bfloat16)
        w = mx.eye(1792, dtype=mx.bfloat16)
        rn_w = mx.ones((512,), dtype=mx.bfloat16)
        freqs = mx.full((32,), 100.0, dtype=mx.float32)
        slots = mx.arange(10, dtype=mx.int32)
        pos = mx.arange(10, dtype=mx.int32)
        wc0 = mx.zeros((2, 16, 528), dtype=mx.uint8)
        mx.eval(a, w, rn_w, freqs, slots, pos, wc0)

        # Build an unscheduled matmul + slices (do NOT eval before passing to ops).
        lazy_qkv = a @ w
        lazy_kv = lazy_qkv[:, 1280:]
        lazy_q = lazy_qkv[:, :1024].reshape(10, 2, 512)

        wc_lazy = ops.dsv41_kv_norm_rope_write_window(
            lazy_kv, rn_w, wc0, slots, pos, freqs, 1e-20, rope_scale=1.0, mscale=1.0
        )
        q_lazy = ops.dsv41_paged_rope(
            lazy_q, pos, freqs, scale=1.0, mscale=1.0, inverse=False
        )

        mx.eval(lazy_kv, lazy_q)
        wc_ref = ops.dsv41_kv_norm_rope_write_window(
            mx.contiguous(lazy_kv),
            rn_w,
            wc0,
            slots,
            pos,
            freqs,
            1e-20,
            rope_scale=1.0,
            mscale=1.0,
        )
        q_ref = ops.dsv41_paged_rope(
            mx.contiguous(lazy_q), pos, freqs, scale=1.0, mscale=1.0, inverse=False
        )
        mx.eval(wc_lazy, q_lazy, wc_ref, q_ref)
        assert np.array_equal(np.asarray(wc_lazy), np.asarray(wc_ref))
        assert np.array_equal(np.asarray(q_lazy.astype(mx.float32)), np.asarray(q_ref.astype(mx.float32)))

    def test_top2_argmax_ties_tail_and_dtypes(self) -> None:
        ops = get_ops()
        for dt in (mx.bfloat16, mx.float16, mx.float32):
            arr = mx.array(
                [
                    [1.0, 5.0, 2.0, 5.0, -3.0, 99.0],  # tie at idx 1 & 3 within valid_cols=5; 99 masked out
                    [-4.0, -2.0, -1.0, -3.0, -5.0, 99.0],
                    [0.5, 4.0, 2.0, 3.5, 1.0, 99.0],
                ],
                dtype=dt,
            )
            res = ops.dsv41_top2_argmax(arr, vocab_offset=100, valid_cols=5)
            mx.eval(res)
            assert res.shape == (3, 3) and res.dtype == mx.int32
            v1 = np.asarray(res[:, 0].view(mx.float32))
            idx = np.asarray(res[:, 1])
            v2 = np.asarray(res[:, 2].view(mx.float32))
            assert idx.tolist() == [101, 102, 101]
            np.testing.assert_allclose(v1, [5.0, -1.0, 4.0], atol=1e-3)
            np.testing.assert_allclose(v2, [5.0, -2.0, 3.5], atol=1e-3)

        empty = ops.dsv41_top2_argmax(mx.zeros((0, 8), dtype=mx.float32))
        mx.eval(empty)
        assert empty.shape == (0, 3)

    def test_mxfp4_moe_large_bf16_activation_and_max_m8_chunk(self) -> None:
        from mlx_lm.models.deepseek_v41.layers import QuantizedSwitchLinear

        mx.random.seed(29)
        ops = get_ops()
        t_tok, k_in, n_mid, d_out, num_exp, top_k = 10, 64, 64, 64, 4, 2
        # Inject > 65504 BF16 activation alongside exact-zero weights to verify no FP16 INF*0=NaN.
        x_np = np.asarray(
            (mx.random.normal((t_tok, k_in)) * 0.25).astype(mx.float32)
        ).copy()
        x_np[0, 0] = np.float32(80000.0)
        x = mx.array(x_np).astype(mx.bfloat16)

        def _make_mxfp4(e: int, out_d: int, in_d: int) -> QuantizedSwitchLinear:
            mod = QuantizedSwitchLinear(
                in_d, out_d, e, bias=False, group_size=32, bits=4, mode="mxfp4"
            )
            mod["weight"] = mx.zeros((e, out_d, in_d // 8), dtype=mx.uint32)
            mod["scales"] = mx.full((e, out_d, in_d // 32), 127, dtype=mx.uint8)
            return mod

        gp = _make_mxfp4(num_exp, n_mid, k_in)
        up = _make_mxfp4(num_exp, n_mid, k_in)
        dp = _make_mxfp4(num_exp, d_out, n_mid)
        # Send 7 pairs to expert 0 (exercises MAX_M=8 chunk size) and 7 to expert 1, plus 6 to expert 2.
        inds = mx.array([[0, 1]] * 7 + [[2, 3]] * 3, dtype=mx.uint32)
        scores = mx.ones((t_tok, top_k), dtype=mx.float32)

        c_exp, c_pairs, p_to_out = ops.dsv41_moe_group_routes(inds, num_exp)
        inter = ops.dsv41_mxfp4_moe_gate_up_swiglu(
            x, gp["weight"], gp["scales"], up["weight"], up["scales"], c_exp, c_pairs, top_k, 0.0
        )
        exp_out = ops.dsv41_mxfp4_moe_down(
            inter, dp["weight"], dp["scales"], c_exp, c_pairs
        )
        got = ops.dsv41_moe_combine(exp_out, scores, p_to_out)
        mx.eval(got)
        got_np = np.asarray(got.astype(mx.float32))
        assert np.all(np.isfinite(got_np))
        np.testing.assert_allclose(got_np, 0.0, atol=1e-6)

    def test_wave2_grouped_mla_out_groups(self) -> None:
        ops = get_ops()
        mx.random.seed(41)
        t_tok, num_heads, head_dim, o_groups = 6, 8, 512, 4
        win_blocks, block_sz, k_draft = 8, 16, 4
        q = mx.random.normal((t_tok, num_heads, head_dim)).astype(mx.bfloat16)
        sinks = mx.random.normal((num_heads,)).astype(mx.float32) * 0.2
        win_cache = mx.zeros((win_blocks, block_sz, 528), dtype=mx.uint8)
        kv = mx.random.normal((24, head_dim)).astype(mx.bfloat16)
        win_cache = ops.dsv41_write_window_cache(
            kv, win_cache, mx.arange(24, dtype=mx.int32)
        )
        win_bt = mx.array([[0, 1], [1, 0]], dtype=mx.int32)
        req_ids = mx.array([0, 0, 0, 1, 1, 1], dtype=mx.int32)
        q_pos = mx.array([10, 11, 12, 8, 9, 10], dtype=mx.int32)

        ref = ops.dsv41_paged_sparse_mla(
            q, sinks, win_cache, win_bt, req_ids, q_pos, 8, head_dim**-0.5, out_groups=0
        )
        grp = ops.dsv41_paged_sparse_mla(
            q,
            sinks,
            win_cache,
            win_bt,
            req_ids,
            q_pos,
            8,
            head_dim**-0.5,
            out_groups=o_groups,
        )
        mx.eval(ref, grp)
        assert grp.shape == (o_groups, t_tok, (num_heads // o_groups) * head_dim)
        ref_grp = ref.reshape(t_tok, o_groups, -1).swapaxes(0, 1)
        mx.eval(ref_grp)
        assert np.array_equal(
            np.asarray(grp.astype(mx.float32)), np.asarray(ref_grp.astype(mx.float32))
        )

        # Verify MTP draft MLA out_groups matches out_groups=0 as well (B=2, K=3 -> T=6).
        b_sz = 2
        q_mtp = mx.random.normal((b_sz * 3, num_heads, head_dim)).astype(mx.bfloat16)
        draft_kv = mx.random.normal((b_sz * 3, head_dim)).astype(mx.bfloat16)
        ctx_lens = mx.array([10, 12], dtype=mx.int32)
        ref_d = ops.dsv41_paged_mtp_draft_mla(
            q_mtp, draft_kv, sinks, win_cache, win_bt, ctx_lens, 3, 8, head_dim**-0.5, out_groups=0
        )
        grp_d = ops.dsv41_paged_mtp_draft_mla(
            q_mtp,
            draft_kv,
            sinks,
            win_cache,
            win_bt,
            ctx_lens,
            3,
            8,
            head_dim**-0.5,
            out_groups=o_groups,
        )
        mx.eval(ref_d, grp_d)
        assert grp_d.shape == (o_groups, b_sz * 3, (num_heads // o_groups) * head_dim)
        ref_d_grp = ref_d.reshape(b_sz * 3, o_groups, -1).swapaxes(0, 1)
        mx.eval(ref_d_grp)
        assert np.array_equal(
            np.asarray(grp_d.astype(mx.float32)), np.asarray(ref_d_grp.astype(mx.float32))
        )

    def test_wave2_moe_indirect_and_tg256_parity(self) -> None:
        from mlx_lm.models.deepseek_v41.layers import QuantizedSwitchLinear

        ops = get_ops()
        mx.random.seed(43)
        k_in, d_out, num_exp, top_k = 128, 128, 12, 3

        def _make_mxfp4(e: int, out_d: int, in_d: int) -> QuantizedSwitchLinear:
            mod = QuantizedSwitchLinear(
                in_d, out_d, e, bias=False, group_size=32, bits=4, mode="mxfp4"
            )
            w = (mx.random.normal((e, out_d, in_d)) * 0.05).astype(mx.bfloat16)
            qw, qs = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")
            mod["weight"], mod["scales"] = qw, qs
            return mod

        for n_mid, dn_threads_list in ((128, (64, 256)), (192, (64,))):
            gp = _make_mxfp4(num_exp, n_mid, k_in)
            up = _make_mxfp4(num_exp, n_mid, k_in)
            dp = _make_mxfp4(num_exp, d_out, n_mid)
            gp_f = mx.dequantize(
                gp["weight"], gp["scales"], group_size=32, bits=4, mode="mxfp4", dtype=mx.float32
            )
            up_f = mx.dequantize(
                up["weight"], up["scales"], group_size=32, bits=4, mode="mxfp4", dtype=mx.float32
            )
            dp_f = mx.dequantize(
                dp["weight"], dp["scales"], group_size=32, bits=4, mode="mxfp4", dtype=mx.float32
            )
            for t_tok in (1, 2, 7, 16, 48):
                x = (mx.random.normal((t_tok, k_in)) * 0.5).astype(mx.bfloat16)
                inds = mx.array(
                    np.stack(
                        [
                            np.random.default_rng(t_tok + n_mid).choice(
                                num_exp, size=top_k, replace=False
                            )
                            for _ in range(t_tok)
                        ],
                        axis=0,
                    ),
                    dtype=mx.int32,
                )
                scores = mx.softmax(
                    mx.random.normal((t_tok, top_k)), axis=-1
                ).astype(mx.float32)
                shared = (mx.random.normal((t_tok, d_out)) * 0.2).astype(mx.bfloat16)

                xf = x.astype(mx.float32)
                g_ref = mx.clip(mx.einsum("tk,tenk->ten", xf, gp_f[inds]), None, 10.0)
                u_ref = mx.clip(mx.einsum("tk,tenk->ten", xf, up_f[inds]), -10.0, 10.0)
                act_ref = (nn.silu(g_ref) * u_ref).astype(mx.bfloat16).astype(mx.float32)
                routed_ref = mx.einsum("ten,tedn->ted", act_ref, dp_f[inds])
                ref = (
                    mx.sum(routed_ref * scores[:, :, None], axis=1)
                    + shared.astype(mx.float32)
                )

                for dn_threads in dn_threads_list:
                    if t_tok == 1 and dn_threads == 256:
                        continue
                    gu_tiles = (n_mid + 31) // 32 if t_tok >= 2 else (n_mid + 7) // 8
                    dn_tiles = (d_out + 63) // 64 if dn_threads == 256 else (d_out + 7) // 8
                    c_exp, c_pairs, p_to_out, indirect = ops.dsv41_moe_group_routes_indirect(
                        inds, num_exp, gu_tiles, dn_tiles
                    )
                    inter = ops.dsv41_mxfp4_moe_gate_up_swiglu(
                        x,
                        gp["weight"],
                        gp["scales"],
                        up["weight"],
                        up["scales"],
                        c_exp,
                        c_pairs,
                        top_k,
                        10.0,
                        indirect_args=indirect,
                    )
                    exp_out = ops.dsv41_mxfp4_moe_down(
                        inter,
                        dp["weight"],
                        dp["scales"],
                        c_exp,
                        c_pairs,
                        indirect_args=indirect,
                        kernel_threads=dn_threads,
                    )
                    got = ops.dsv41_moe_combine(exp_out, scores, p_to_out, shared_out=shared)
                    mx.eval(got, ref)
                    assert got.dtype == mx.bfloat16
                    np.testing.assert_allclose(
                        np.asarray(got.astype(mx.float32)),
                        np.asarray(ref),
                        atol=6e-2,
                        rtol=3e-2,
                    )

    def test_wave2_hc_fused_and_expand_parity(self) -> None:
        from mlx_lm.models.deepseek_v41.kernels import hc_collapse_rmsnorm
        from mlx_lm.models.deepseek_v41.layers import HyperConnection, _expand

        ops = get_ops()
        mx.random.seed(47)
        tiny = _make_tiny_args(with_engram=False)
        tiny.hidden_size = 256
        tiny.hc_mult = 4
        hc = HyperConnection(tiny)
        hc.fn = mx.random.normal(hc.fn.shape).astype(mx.float32) * 0.1
        hc.base = mx.random.normal(hc.base.shape).astype(mx.float32) * 0.2
        hc.scale = mx.array([0.8, 1.1, 0.9], dtype=mx.float32)

        for dt in (mx.bfloat16, mx.float16):
            t_tok = 7
            streams = (mx.random.normal((1, t_tok, 4, 256)) * 0.5).astype(dt)
            pre_in = mx.random.uniform(0.1, 1.0, shape=(1, t_tok, 4)).astype(mx.float32)
            ln_w = (mx.random.normal((256,)) * 0.2 + 1.0).astype(dt)

            # Case 1: without prev + capture_aux=True
            aux_ref = streams.astype(mx.float32).mean(axis=2).astype(dt)
            pre_ref, post_ref, comb_ref = hc(streams)
            h_ref = hc_collapse_rmsnorm(streams, pre_in, ln_w, eps=1e-6)
            out1 = ops.dsv41_hc_fused(
                streams,
                pre_in,
                hc.fn,
                hc.scale,
                hc.base,
                ln_w,
                hc_eps=float(hc.hc_eps),
                norm_eps=float(hc.norm_eps),
                iters=int(hc.iters),
                capture_aux=True,
            )
            assert len(out1) == 6
            s_out, h_out, pre_out, post_out, comb_out, aux_out = out1
            mx.eval(
                s_out, h_out, pre_out, post_out, comb_out, aux_out,
                h_ref, pre_ref, post_ref, comb_ref, aux_ref,
            )
            tol = {"atol": 3e-2, "rtol": 3e-2}
            np.testing.assert_allclose(np.asarray(h_out.astype(mx.float32)), np.asarray(h_ref.astype(mx.float32)), **tol)
            np.testing.assert_allclose(np.asarray(pre_out), np.asarray(pre_ref), atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(np.asarray(post_out), np.asarray(post_ref), atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(np.asarray(comb_out), np.asarray(comb_ref), atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(np.asarray(aux_out.astype(mx.float32)), np.asarray(aux_ref.astype(mx.float32)), **tol)

            # Case 2: with deferred prev expand + capture_aux=True, then standalone expand
            prev_x = (mx.random.normal((1, t_tok, 256)) * 0.4).astype(dt)
            exp_ref = _expand(prev_x, streams, post_ref, comb_ref)
            aux2_ref = exp_ref.astype(mx.float32).mean(axis=2).astype(dt)
            pre2_ref, post2_ref, comb2_ref = hc(exp_ref)
            h2_ref = hc_collapse_rmsnorm(exp_ref, pre_ref, ln_w, eps=1e-6)
            out2 = ops.dsv41_hc_fused(
                streams,
                pre_ref,
                hc.fn,
                hc.scale,
                hc.base,
                ln_w,
                prev_x=prev_x,
                prev_post=post_ref,
                prev_comb=comb_ref,
                hc_eps=float(hc.hc_eps),
                norm_eps=float(hc.norm_eps),
                iters=int(hc.iters),
                capture_aux=True,
            )
            mx.eval(*out2, exp_ref, h2_ref, pre2_ref, post2_ref, comb2_ref, aux2_ref)
            np.testing.assert_allclose(np.asarray(out2[0].astype(mx.float32)), np.asarray(exp_ref.astype(mx.float32)), **tol)
            np.testing.assert_allclose(np.asarray(out2[1].astype(mx.float32)), np.asarray(h2_ref.astype(mx.float32)), **tol)
            np.testing.assert_allclose(np.asarray(out2[5].astype(mx.float32)), np.asarray(aux2_ref.astype(mx.float32)), **tol)

            exp_only = ops.dsv41_hc_expand(prev_x, streams, post_ref, comb_ref, capture_aux=True)
            mx.eval(*exp_only)
            np.testing.assert_allclose(np.asarray(exp_only[0].astype(mx.float32)), np.asarray(exp_ref.astype(mx.float32)), **tol)
            np.testing.assert_allclose(np.asarray(exp_only[1].astype(mx.float32)), np.asarray(aux2_ref.astype(mx.float32)), **tol)

    def test_wave2_router_gate_topk_variants(self) -> None:
        from mlx_lm.models.deepseek_v41.layers import Router

        ops = get_ops()
        mx.random.seed(53)
        tiny = _make_tiny_args(with_engram=False, with_vision=True)
        tiny.hidden_size = 128
        tiny.n_routed_experts = 384
        tiny.num_experts_per_tok = 6

        for sf, sf_id in (("sigmoid", 0), ("softmax", 1), ("softplus_sqrt", 2)):
            tiny.scoring_func = sf
            tiny.gate_temp = 0.85
            tiny.norm_topk_prob = sf_id != 1
            tiny.routed_scaling_factor = 2.5
            tiny.image_token_id = 100
            router = Router(tiny)
            router.weight = (mx.random.normal((384, 128)) * 0.25).astype(mx.bfloat16)
            router.e_score_correction_bias = (
                mx.random.normal((384,)) * 0.05
            ).astype(mx.float32)
            router.bias_vl = (mx.random.normal((384,)) * 0.05).astype(mx.float32)

            t_tok = 19
            x = (mx.random.normal((t_tok, 128)) * 0.4).astype(mx.bfloat16)
            in_ids = mx.array([5, 100, 104, 105, 9] * 4, dtype=mx.int32)[:t_tok]

            ref_inds, ref_w = router(x, input_ids=in_ids)
            got_inds, got_w = ops.dsv41_router_gate_topk(
                x,
                router.weight,
                router.e_score_correction_bias,
                bias_vl=router.bias_vl,
                input_ids=in_ids,
                top_k=6,
                image_token_id=100,
                score_func=sf_id,
                gate_temp=0.85,
                norm_topk_prob=(sf_id != 1),
                route_scale=2.5,
            )
            mx.eval(ref_inds, ref_w, got_inds, got_w)
            ri = np.asarray(ref_inds)
            rw = np.asarray(ref_w)
            gi = np.asarray(got_inds)
            gw = np.asarray(got_w)
            for r in range(t_tok):
                ref_pairs = dict(zip(ri[r].tolist(), rw[r].tolist(), strict=True))
                got_pairs = dict(zip(gi[r].tolist(), gw[r].tolist(), strict=True))
                assert set(ref_pairs) == set(got_pairs)
                for k in ref_pairs:
                    np.testing.assert_allclose(got_pairs[k], ref_pairs[k], atol=1e-4, rtol=1e-4)

    def test_wave2_markov_top2_argmax_sharded_and_fallback(self) -> None:
        ops = get_ops()
        mx.random.seed(59)
        for r_dim in (128, 48, 272):
            b, v_stride, valid_cols, offset = 3, 512, 500, 1000
            base = (mx.random.normal((b, v_stride)) * 1.5).astype(mx.bfloat16)
            emb = (mx.random.normal((b, r_dim)) * 0.3).astype(mx.bfloat16)
            mw = (mx.random.normal((v_stride, r_dim)) * 0.3).astype(mx.bfloat16)

            got = ops.dsv41_markov_top2_argmax(
                base, emb, mw, vocab_offset=offset, valid_cols=valid_cols
            )
            full_logits = base.astype(mx.float32) + (
                emb.astype(mx.float32) @ mw.T.astype(mx.float32)
            )
            ref = ops.dsv41_top2_argmax(
                full_logits, vocab_offset=offset, valid_cols=valid_cols
            )
            mx.eval(got, ref)
            assert np.array_equal(np.asarray(got[:, 1]), np.asarray(ref[:, 1]))
            np.testing.assert_allclose(
                np.asarray(got[:, 0].view(mx.float32)),
                np.asarray(ref[:, 0].view(mx.float32)),
                atol=1e-3,
                rtol=1e-3,
            )
            np.testing.assert_allclose(
                np.asarray(got[:, 2].view(mx.float32)),
                np.asarray(ref[:, 2].view(mx.float32)),
                atol=1e-3,
                rtol=1e-3,
            )

    def test_wave7_strided_kv_norm_rope_write_window_and_fake_fp8_parity(self) -> None:
        from mlx_lm.models.deepseek_v41.layers import _fake_quant_fp8

        ops = get_ops()
        mx.random.seed(67)
        rope = YarnRoPE(64, traditional=True, base=10000.0, scaling_factor=16.0, mscale=1.0)
        for dt in (mx.bfloat16, mx.float16):
            for n_rows in (1, 6, 10):
                qkv = (mx.random.normal((n_rows, 1792)) * 0.4).astype(dt)
                kv_strided = qkv[:, 1280:]
                kv_contig = mx.contiguous(kv_strided)
                nw = mx.random.uniform(0.5, 1.5, shape=(512,)).astype(dt)
                slots = mx.arange(n_rows, dtype=mx.int32)
                pos = mx.arange(n_rows, dtype=mx.int32) + 5
                eps = 1e-6

                win_strided = mx.zeros((2, 16, 528), dtype=mx.uint8)
                win_contig = mx.zeros((2, 16, 528), dtype=mx.uint8)
                win_strided = ops.dsv41_kv_norm_rope_write_window(
                    kv_strided, nw, win_strided, slots, pos, rope._freqs, eps, 1.0, float(rope.mscale)
                )
                win_contig = ops.dsv41_kv_norm_rope_write_window(
                    kv_contig, nw, win_contig, slots, pos, rope._freqs, eps, 1.0, float(rope.mscale)
                )

                got_fp8 = ops.dsv41_kv_norm_rope_fake_fp8(
                    kv_strided, nw, pos, rope._freqs, eps, 1.0, float(rope.mscale)
                )
                normed = mx.fast.rms_norm(kv_contig, nw, eps)
                tail_kv = rope(
                    normed[..., -64:].astype(mx.float32)[:, None, None, :],
                    offset=pos,
                    scale=1.0,
                    inverse=False,
                )[:, 0, 0, :].astype(dt)
                kv_roped = mx.concatenate([normed[..., :-64], tail_kv], axis=-1)
                ref_fp8 = _fake_quant_fp8(kv_roped, 32).astype(dt)

                mx.eval(win_strided, win_contig, got_fp8, ref_fp8)
                assert np.array_equal(np.asarray(win_strided), np.asarray(win_contig))
                assert np.array_equal(
                    np.asarray(got_fp8.astype(mx.float32)),
                    np.asarray(ref_fp8.astype(mx.float32)),
                )

    def test_wave8_indexer_short_circuit_and_candidate_pruning_parity(self) -> None:
        import types
        from vllm_metal.attention.runtime.dsv41 import _PagedAttention

        args = _make_tiny_args(with_engram=False)
        args.sliding_window = 64
        args.index_topk = 12
        args.candidate_topk_blocks = 4
        args.candidate_block_size = 4  # threshold = 16

        reference = Model(args)
        _init_weights(reference, seed=71)
        paged = Model(args)
        _clone_weights(reference, paged)
        runtime = _build_runtime(paged, block_size=16, max_len=128, num_blocks=64)

        paged_full = Model(args)
        _clone_weights(reference, paged_full)
        runtime_full = _build_runtime(
            paged_full, block_size=16, max_len=128, num_blocks=64
        )

        # Install non-short-circuiting indexer path on paged_full for bit-exact oracle comparison.
        def _full_run_indexer(
            attn_self,
            x_2d: mx.array,
            q_residual: mx.array,
            *,
            query_pos: mx.array,
            req_ids_per_tok: mx.array,
            max_end_pos: int,
            single_offset: int | None,
            shared: dict[str, object],
        ) -> None:
            del single_offset
            indexer = attn_self._indexer
            t_count = int(x_2d.shape[0])
            full_cache = shared.get("full_cache")
            full_bt = shared.get("full_block_tables")
            max_entries = max_end_pos // attn_self._ratio
            if full_cache is None or full_bt is None or max_entries <= 0:
                shared["topk_idx"] = mx.zeros((t_count, 0), dtype=mx.int32)
                if indexer.is_candidate_source and indexer.candidate_topk_blocks > 0:
                    shared["cand_blocks"] = None
                    shared["cand_block_size"] = 0
                return
            ops = attn_self._ops
            iq = indexer.q_b_proj(q_residual).reshape(
                t_count, indexer.num_heads, indexer.head_dim
            )
            iq = ops.dsv41_paged_rope(
                iq.astype(attn_self.runtime.dtype),
                query_pos,
                attn_self._rope_freqs,
                scale=1.0,
                mscale=attn_self._rope_mscale,
                inverse=False,
            )
            weights = indexer.weights_proj(x_2d).astype(mx.float32) * (
                (indexer.num_heads**-0.5) * (indexer.head_dim**-0.5)
            )
            cand_blocks = shared.get("cand_blocks")
            cand_block_size = int(shared.get("cand_block_size", 0))
            if (
                not indexer.is_candidate_source
                and cand_blocks is not None
                and cand_block_size > 0
            ):
                k_blocks = int(cand_blocks.shape[1])
                total_cand = k_blocks * cand_block_size
                k = min(indexer.index_topk, total_cand, max_entries)
                sub_scores, sub_entries = ops.dsv41_paged_indexer_candidate_scores(
                    iq,
                    weights,
                    full_cache,
                    full_bt,
                    req_ids_per_tok,
                    query_pos,
                    cand_blocks,
                    attn_self._ratio,
                    cand_block_size,
                    max_entries,
                )
                if k == total_cand:
                    shared["topk_idx"] = sub_entries
                else:
                    chosen = mx.argpartition(-sub_scores, k - 1, axis=-1)[:, :k]
                    shared["topk_idx"] = mx.take_along_axis(sub_entries, chosen, axis=-1)
                return
            k = min(indexer.index_topk, max_entries)
            select_candidates = (
                indexer.is_candidate_source and indexer.candidate_topk_blocks > 0
            )
            block = indexer.candidate_block_size
            s_sub = ops.dsv41_paged_indexer_scores(
                iq, weights, full_cache, full_bt, req_ids_per_tok, query_pos,
                attn_self._ratio, max_entries,
            )
            lens_sub = ((query_pos + 1) // attn_self._ratio)[:, None]
            if k == max_entries:
                chosen_sub = mx.broadcast_to(
                    mx.arange(max_entries, dtype=mx.int32)[None, :], (t_count, max_entries)
                )
            else:
                chosen_sub = mx.argpartition(-s_sub, k - 1, axis=-1)[:, :k].astype(mx.int32)
            shared["topk_idx"] = mx.where(chosen_sub < lens_sub, chosen_sub, -1)
            if select_candidates:
                pad = (-max_entries) % block
                padded = (
                    mx.pad(s_sub, [(0, 0), (0, pad)], constant_values=-mx.inf)
                    if pad
                    else s_sub
                )
                block_scores = padded.reshape(t_count, -1, block).max(axis=-1)
                last = mx.where(lens_sub > 0, (lens_sub - 1) // block, -1)
                num_cand_blocks = int(block_scores.shape[-1])
                block_scores = mx.where(
                    mx.arange(num_cand_blocks, dtype=mx.int32)[None, :] == last,
                    mx.inf,
                    block_scores,
                )
                k_blocks = min(indexer.candidate_topk_blocks, num_cand_blocks)
                if k_blocks == num_cand_blocks:
                    chosen_blocks = mx.broadcast_to(
                        mx.arange(num_cand_blocks, dtype=mx.int32)[None, :],
                        (t_count, num_cand_blocks),
                    )
                else:
                    chosen_blocks = mx.argpartition(-block_scores, k_blocks - 1, axis=-1)[
                        :, :k_blocks
                    ]
                reachable = mx.take_along_axis(block_scores, chosen_blocks, axis=-1) > -mx.inf
                shared["cand_blocks"] = mx.where(
                    reachable, chosen_blocks.astype(mx.int32), -1
                )
                shared["cand_block_size"] = block

        for layer in paged_full.model._inner.layers:
            if isinstance(layer.self_attn, _PagedAttention):
                layer.self_attn._run_indexer = types.MethodType(
                    _full_run_indexer, layer.self_attn
                )

        tokens = [int((i * 11 + 5) % 60) + 1 for i in range(22)]
        bt = _alloc_tables(runtime, 0, 32)
        bt_full = _alloc_tables(runtime_full, 0, 32)
        ref_cache = reference.make_cache()

        try:
            # Phase 1: prefill [0..4) + decode at pos=4 -> max_entries <= 5 <= index_topk=12.
            # Every indexer layer must short-circuit without calling q_b_proj.
            allow_indexer = False
            for layer_idx in args.index_source_layer_ids:
                indexer = paged.model._inner.layers[layer_idx].self_attn._indexer
                orig_qb = indexer.q_b_proj

                def _guarded_qb(inp, _orig=orig_qb):
                    if not allow_indexer:
                        raise AssertionError(
                            "indexer q_b_proj should short-circuit when max_entries <= index_topk"
                        )
                    return _orig(inp)

                indexer.q_b_proj = _guarded_qb

            ref_p0 = reference(mx.array([tokens[:4]], dtype=mx.int32), cache=ref_cache)
            ref_d0 = reference(mx.array([tokens[4:5]], dtype=mx.int32), cache=ref_cache)
            mx.eval(ref_p0, ref_d0)

            got_p0 = _run_step(paged, runtime, prefill_reqs=[("r0", tokens[:4], bt, 0)])
            got_d0 = _run_step(paged, runtime, decode_reqs=[("r0", tokens[4:5], bt, 4, 1)])
            full_p0 = _run_step(
                paged_full, runtime_full, prefill_reqs=[("r0", tokens[:4], bt_full, 0)]
            )
            full_d0 = _run_step(
                paged_full, runtime_full, decode_reqs=[("r0", tokens[4:5], bt_full, 4, 1)]
            )
            assert mx.array_equal(got_p0, full_p0)
            assert mx.array_equal(got_d0, full_d0)
            np.testing.assert_allclose(
                np.asarray(got_p0[0].astype(mx.float32)),
                np.asarray(ref_p0[0].astype(mx.float32)),
                atol=5e-3,
                rtol=5e-3,
            )
            np.testing.assert_allclose(
                np.asarray(got_d0[0].astype(mx.float32)),
                np.asarray(ref_d0[0].astype(mx.float32)),
                atol=5e-3,
                rtol=5e-3,
            )

            # Phase 2: extend [5..14) -> max_entries=14 (12 < 14 <= 16): skips candidate pruning at L3,
            # short-circuits L1 (max_entries=7 <= 12).
            allow_indexer = True
            ref_p1 = reference(mx.array([tokens[5:14]], dtype=mx.int32), cache=ref_cache)
            got_p1 = _run_step(paged, runtime, prefill_reqs=[("r0", tokens[5:14], bt, 5)])
            full_p1 = _run_step(
                paged_full, runtime_full, prefill_reqs=[("r0", tokens[5:14], bt_full, 5)]
            )
            mx.eval(ref_p1)
            assert mx.array_equal(got_p1, full_p1)
            np.testing.assert_allclose(
                np.asarray(got_p1[0].astype(mx.float32)),
                np.asarray(ref_p1[0].astype(mx.float32)),
                atol=5e-3,
                rtol=5e-3,
            )

            # Phase 3: extend [14..22) -> max_entries=22 > 16: candidate pruning active at L3.
            ref_p2 = reference(mx.array([tokens[14:21]], dtype=mx.int32), cache=ref_cache)
            ref_d2 = reference(mx.array([tokens[21:22]], dtype=mx.int32), cache=ref_cache)
            got_p2 = _run_step(paged, runtime, prefill_reqs=[("r0", tokens[14:21], bt, 14)])
            got_d2 = _run_step(paged, runtime, decode_reqs=[("r0", tokens[21:22], bt, 21, 1)])
            full_p2 = _run_step(
                paged_full, runtime_full, prefill_reqs=[("r0", tokens[14:21], bt_full, 14)]
            )
            full_d2 = _run_step(
                paged_full, runtime_full, decode_reqs=[("r0", tokens[21:22], bt_full, 21, 1)]
            )
            mx.eval(ref_p2, ref_d2)
            assert mx.array_equal(got_p2, full_p2)
            assert mx.array_equal(got_d2, full_d2)
            np.testing.assert_allclose(
                np.asarray(got_p2[0].astype(mx.float32)),
                np.asarray(ref_p2[0].astype(mx.float32)),
                atol=2e-2,
                rtol=2e-2,
            )
            np.testing.assert_allclose(
                np.asarray(got_d2[0].astype(mx.float32)),
                np.asarray(ref_d2[0].astype(mx.float32)),
                atol=2e-2,
                rtol=2e-2,
            )
        finally:
            runtime.release_kv_memory()
            runtime_full.release_kv_memory()


def test_wave9_kernel_and_contiguous_parity() -> None:
    from mlx_lm.models.deepseek_v41.kernels import hc_collapse_rmsnorm
    from mlx_lm.models.deepseek_v41.layers import HyperConnection, Router

    ops = get_ops()
    mx.random.seed(909)

    # 1. dsv41_router_gate_topk parity across T=1,4,7,13,19 and even/odd E (384 and 15).
    for e_dim in (384, 15):
        tiny_r = _make_tiny_args(with_engram=False, with_vision=False)
        tiny_r.hidden_size = 128
        tiny_r.n_routed_experts = e_dim
        tiny_r.num_experts_per_tok = 6
        tiny_r.scoring_func = "sigmoid"
        tiny_r.gate_temp = 1.0
        tiny_r.norm_topk_prob = True
        tiny_r.routed_scaling_factor = 1.0
        router = Router(tiny_r)
        router.weight = (mx.random.normal((e_dim, 128)) * 0.2).astype(mx.float32)
        router.e_score_correction_bias = (
            mx.random.normal((e_dim,)) * 0.05
        ).astype(mx.float32)
        for t_tok in (1, 4, 7, 13, 19):
            x = (mx.random.normal((t_tok, 128)) * 0.5).astype(mx.bfloat16)
            ref_inds, ref_w = router(x)
            got_inds, got_w = ops.dsv41_router_gate_topk(
                x,
                router.weight,
                router.e_score_correction_bias,
                top_k=6,
                score_func=0,
                gate_temp=1.0,
                norm_topk_prob=True,
                route_scale=1.0,
            )
            mx.eval(ref_inds, ref_w, got_inds, got_w)
            ri, rw = np.asarray(ref_inds), np.asarray(ref_w)
            gi, gw = np.asarray(got_inds), np.asarray(got_w)
            for row in range(t_tok):
                ref_pairs = dict(zip(ri[row].tolist(), rw[row].tolist(), strict=True))
                got_pairs = dict(zip(gi[row].tolist(), gw[row].tolist(), strict=True))
                assert set(ref_pairs) == set(got_pairs)
                for k in ref_pairs:
                    np.testing.assert_allclose(got_pairs[k], ref_pairs[k], atol=1e-5, rtol=1e-5)

        # Verify contiguous_if_needed handles unscheduled non-Slice AND unscheduled strided Slice views.
        x_wide = (mx.random.normal((5, 256)) * 0.5).astype(mx.bfloat16)
        mx.eval(x_wide)
        x_non_slice = x_wide[:, :128] + mx.array(0.05, dtype=mx.bfloat16)  # unscheduled Add
        x_strided_slice = x_wide[:, ::2]  # unscheduled stepped Slice
        for inp in (x_non_slice, x_strided_slice):
            r_i, r_w = router(inp)
            g_i, g_w = ops.dsv41_router_gate_topk(
                inp,
                router.weight,
                router.e_score_correction_bias,
                top_k=6,
                score_func=0,
                gate_temp=1.0,
                norm_topk_prob=True,
                route_scale=1.0,
            )
            mx.eval(r_i, r_w, g_i, g_w)
            assert np.array_equal(np.asarray(g_i), np.asarray(r_i))
            np.testing.assert_allclose(np.asarray(g_w), np.asarray(r_w), atol=1e-5, rtol=1e-5)

    # 2. dsv41_hc_fused parity across T=1,4,7,17 and H=256,5120 (including stepped Slice unscheduled input).
    for h_dim in (256, 5120):
        tiny_h = _make_tiny_args(with_engram=False)
        tiny_h.hidden_size = h_dim
        tiny_h.hc_mult = 4
        hc = HyperConnection(tiny_h)
        hc.fn = (mx.random.normal(hc.fn.shape) * 0.05).astype(mx.float32)
        hc.base = (mx.random.normal(hc.base.shape) * 0.1).astype(mx.float32)
        hc.scale = mx.array([0.8, 1.1, 0.9], dtype=mx.float32)
        ln_w = (mx.random.normal((h_dim,)) * 0.15 + 1.0).astype(mx.bfloat16)

        t_cases = (1, 4, 7, 17) if h_dim == 256 else (1, 4, 6, 7, 14)
        for t_tok in t_cases:
            streams = (mx.random.normal((1, t_tok, 4, h_dim)) * 0.4).astype(mx.bfloat16)
            pre_in = mx.random.uniform(0.1, 1.0, shape=(1, t_tok, 4)).astype(mx.float32)
            # Keep streams unscheduled for the first case to exercise non-Slice fast path.
            streams_in = streams + mx.array(0.01, dtype=mx.bfloat16) if t_tok == 1 else streams
            pre_ref, post_ref, comb_ref = hc(streams_in)
            h_ref = hc_collapse_rmsnorm(streams_in, pre_in, ln_w, eps=1e-6)
            s_out, h_out, pre_out, post_out, comb_out = ops.dsv41_hc_fused(
                streams_in,
                pre_in,
                hc.fn,
                hc.scale,
                hc.base,
                ln_w,
                hc_eps=float(hc.hc_eps),
                norm_eps=float(hc.norm_eps),
                iters=int(hc.iters),
                capture_aux=False,
            )
            mx.eval(
                s_out, h_out, pre_out, post_out, comb_out,
                h_ref, pre_ref, post_ref, comb_ref,
            )
            np.testing.assert_allclose(np.asarray(pre_out), np.asarray(pre_ref), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(np.asarray(post_out), np.asarray(post_ref), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(np.asarray(comb_out), np.asarray(comb_ref), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(
                np.asarray(h_out.astype(mx.float32)),
                np.asarray(h_ref.astype(mx.float32)),
                atol=2e-2,
                rtol=2e-2,
            )

    # Also test unscheduled strided Slice into dsv41_hc_fused (H=256 sliced from 512).
    streams_base = (mx.random.normal((1, 4, 4, 512)) * 0.4).astype(mx.bfloat16)
    mx.eval(streams_base)
    streams_step = streams_base[:, :, :, ::2]  # unscheduled strided Slice
    pre_step = mx.random.uniform(0.1, 1.0, shape=(1, 4, 4)).astype(mx.float32)
    tiny_s = _make_tiny_args(with_engram=False)
    tiny_s.hidden_size = 256
    tiny_s.hc_mult = 4
    hc_s = HyperConnection(tiny_s)
    ln_s = mx.ones((256,), dtype=mx.bfloat16)
    pre_rs, post_rs, comb_rs = hc_s(streams_step)
    h_rs = hc_collapse_rmsnorm(streams_step, pre_step, ln_s, eps=1e-6)
    out_s = ops.dsv41_hc_fused(
        streams_step,
        pre_step,
        hc_s.fn,
        hc_s.scale,
        hc_s.base,
        ln_s,
        hc_eps=float(hc_s.hc_eps),
        norm_eps=float(hc_s.norm_eps),
        iters=int(hc_s.iters),
        capture_aux=False,
    )
    mx.eval(*out_s, pre_rs, post_rs, comb_rs, h_rs)
    np.testing.assert_allclose(np.asarray(out_s[2]), np.asarray(pre_rs), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(out_s[3]), np.asarray(post_rs), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(out_s[4]), np.asarray(comb_rs), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        np.asarray(out_s[1].astype(mx.float32)),
        np.asarray(h_rs.astype(mx.float32)),
        atol=2e-2,
        rtol=2e-2,
    )

    # Guard Layer-0 unscheduled mx.broadcast_to into dsv41_hc_fused.
    h0 = (mx.random.normal((1, 4, 256)) * 0.4).astype(mx.bfloat16)
    mx.eval(h0)
    streams_bcast = mx.broadcast_to(h0[:, :, None, :], (1, 4, 4, 256))
    pre_bcast = mx.ones((1, 4, 4), dtype=mx.float32) * 0.25
    pre_rb, post_rb, comb_rb = hc_s(streams_bcast)
    h_rb = hc_collapse_rmsnorm(streams_bcast, pre_bcast, ln_s, eps=1e-6)
    out_b = ops.dsv41_hc_fused(
        streams_bcast,
        pre_bcast,
        hc_s.fn,
        hc_s.scale,
        hc_s.base,
        ln_s,
        hc_eps=float(hc_s.hc_eps),
        norm_eps=float(hc_s.norm_eps),
        iters=int(hc_s.iters),
        capture_aux=False,
    )
    mx.eval(*out_b, pre_rb, post_rb, comb_rb, h_rb)
    np.testing.assert_allclose(np.asarray(out_b[2]), np.asarray(pre_rb), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(out_b[3]), np.asarray(post_rb), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(out_b[4]), np.asarray(comb_rb), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        np.asarray(out_b[1].astype(mx.float32)),
        np.asarray(h_rb.astype(mx.float32)),
        atol=2e-2,
        rtol=2e-2,
    )


def test_wave13_moe_gu_tg256_mv_and_compressor_trivial_topk() -> None:
    ops = get_ops()
    mx.random.seed(1313)

    # 1. Exercise indirect tg256 gate_up_swiglu across MV=1,2,3,4 on aligned N=64 and tail N=10.
    k_in, num_exp, top_k = 64, 4, 2
    for n_mid in (64, 10):
        gp_w = mx.random.randint(0, 2**31 - 1, shape=(num_exp, n_mid, k_in // 8), dtype=mx.uint32)
        gp_s = mx.random.randint(122, 129, shape=(num_exp, n_mid, k_in // 32), dtype=mx.uint8)
        up_w = mx.random.randint(0, 2**31 - 1, shape=(num_exp, n_mid, k_in // 8), dtype=mx.uint32)
        up_s = mx.random.randint(122, 129, shape=(num_exp, n_mid, k_in // 32), dtype=mx.uint8)
        gp_f = mx.dequantize(gp_w, gp_s, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)
        up_f = mx.dequantize(up_w, up_s, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)

        for mv in (1, 2, 3, 4):
            t_tok = max(2, mv)  # ensure MV <= 4 chunk hits t_tok>=2 -> indirect tg256
            x = (mx.random.normal((t_tok, k_in)) * 0.4).astype(mx.bfloat16)
            # Force all first `mv` tokens onto expert 0 slot 0 so chunk 0 has n_valid == mv (plus expert 1 tail).
            inds_rows = [[0, 1] for _ in range(mv)] + [[2, 3] for _ in range(t_tok - mv)]
            inds = mx.array(inds_rows, dtype=mx.uint32)
            c_exp, c_pairs, _p2o, ind_args = ops.dsv41_moe_group_routes_indirect(
                inds, num_exp, (n_mid + 31) // 32, (k_in + 63) // 64
            )
            got = ops.dsv41_mxfp4_moe_gate_up_swiglu(
                x, gp_w, gp_s, up_w, up_s, c_exp, c_pairs, top_k, 10.0, indirect_args=ind_args
            )
            xf = x.astype(mx.float32)
            g_ref = mx.clip(mx.einsum("tk,tenk->ten", xf, gp_f[inds]), None, 10.0)
            u_ref = mx.clip(mx.einsum("tk,tenk->ten", xf, up_f[inds]), -10.0, 10.0)
            ref = (nn.silu(g_ref) * u_ref).reshape(t_tok * top_k, n_mid)
            mx.eval(got, ref)
            np.testing.assert_allclose(
                np.asarray(got.astype(mx.float32)),
                np.asarray(ref),
                atol=3e-2,
                rtol=2e-2,
            )

    # 2. Trivial top-k memoization within a forward pass & ratio=2 fused kv+gate projection parity.
    args = _make_tiny_args(with_engram=False)
    args.index_source_layer_ids = (1, 2, 3, 5)  # two ratio=2 sources and two ratio=1 sources
    args.kv_source_layer_ids = (1, 3)
    args.index_topk = 16
    paged = Model(args)
    _init_weights(paged, seed=137)
    runtime = _build_runtime(paged, block_size=16, max_len=64, num_blocks=64)
    bt = _alloc_tables(runtime, 0, 16)
    try:
        seq = [1, 2, 3, 4, 5, 6]
        prepare_grouped([], [(bt, len(seq), 0)], runtime.kv_group_block_sizes())
        ctx = runtime.context
        runtime.populate_step_context(req_ids=["r0"], ctx=ctx)
        req_ids_per_tok, query_pos, max_end_pos, _ = runtime._token_meta()

        # Verify trivial_topk memo returns exact cached array object on second same-ratio layer.
        x_in = (mx.random.normal((1, len(seq), args.hidden_size)) * 0.1).astype(mx.bfloat16)
        q_res = (mx.random.normal((len(seq), args.q_lora_rank)) * 0.1).astype(mx.bfloat16)
        l1 = paged.model._inner.layers[1].self_attn
        l2 = paged.model._inner.layers[2].self_attn
        shared_a: dict[str, object] = {}
        l1._compress_and_write_full(x_in[0], shared_a)
        l1._run_indexer(
            x_in[0],
            q_res,
            query_pos=query_pos,
            req_ids_per_tok=req_ids_per_tok,
            max_end_pos=max_end_pos,
            single_offset=None,
            shared=shared_a,
        )
        tk_1 = shared_a["topk_idx"]
        shared_a.pop("topk_idx")
        l2._run_indexer(
            x_in[0],
            q_res,
            query_pos=query_pos,
            req_ids_per_tok=req_ids_per_tok,
            max_end_pos=max_end_pos,
            single_offset=None,
            shared=shared_a,
        )
        assert shared_a["topk_idx"] is tk_1

        # Verify compacted decoder does not reuse uncompacted trivial_topk memo.
        runtime.enter_compacted_decoder(np.array([4, 5], dtype=np.int32))
        rids_c, qpos_c, max_end_c, _ = runtime._token_meta()
        l3 = paged.model._inner.layers[3].self_attn
        l5 = paged.model._inner.layers[5].self_attn
        shared_c: dict[str, object] = {
            "full_cache": shared_a["full_cache"],
            "full_block_tables": shared_a["full_block_tables"],
        }
        l3._run_indexer(
            x_in[0, 4:6],
            q_res[4:6],
            query_pos=qpos_c,
            req_ids_per_tok=rids_c,
            max_end_pos=max_end_c,
            single_offset=None,
            shared=shared_c,
        )
        tk_3 = shared_c["topk_idx"]
        assert tk_3.shape[0] == 2
        l5._run_indexer(
            x_in[0, 4:6],
            q_res[4:6],
            query_pos=qpos_c,
            req_ids_per_tok=rids_c,
            max_end_pos=max_end_c,
            single_offset=None,
            shared=shared_c,
        )
        assert shared_c["topk_idx"] is tk_3

        # Verify fused ratio=2 compressor matches unfused kv_proj/gate_proj and invalidates on weight replacement.
        runtime.exit_compacted_decoder()
        runtime._even_proj_by_req.clear()
        comp = l1._inner_ref.compressor
        mx.eval(runtime.full_views[runtime._full_view_idx[1]])
        saved_np = [np.asarray(v).copy() for v in runtime.full_views]
        shared_fused: dict[str, object] = {}
        l1._compress_and_write_full(x_in[0], shared_fused)
        fused_raw = runtime.full_views[runtime._full_view_idx[1]]
        mx.eval(fused_raw)
        fused_np = np.asarray(fused_raw).copy()

        runtime.full_views = [mx.array(a) for a in saved_np]
        runtime._even_proj_by_req.clear()
        orig_kv_call = comp.kv_proj
        orig_gate_call = comp.gate_proj
        comp.kv_proj = lambda t, _m=orig_kv_call: _m(t)
        comp.gate_proj = lambda t, _m=orig_gate_call: _m(t)
        shared_unfused: dict[str, object] = {}
        l1._compress_and_write_full(x_in[0], shared_unfused)
        unfused_raw = runtime.full_views[runtime._full_view_idx[1]]
        mx.eval(unfused_raw)
        assert np.array_equal(fused_np, np.asarray(unfused_raw))
        comp.kv_proj = orig_kv_call
        comp.gate_proj = orig_gate_call

        # Replacing weight invalidates _comp_kv_gate_cache (negate rather than scale since kv_norm is scale-invariant).
        comp.kv_proj.weight = -comp.kv_proj.weight
        runtime.full_views = [mx.array(a) for a in saved_np]
        runtime._even_proj_by_req.clear()
        shared_updated: dict[str, object] = {}
        l1._compress_and_write_full(x_in[0], shared_updated)
        updated_raw = runtime.full_views[runtime._full_view_idx[1]]
        mx.eval(updated_raw)
        assert l1._comp_kv_gate_cache is not None
        assert l1._comp_kv_gate_cache[0][0] == id(comp.kv_proj.weight)
        assert not np.array_equal(np.asarray(updated_raw), fused_np)
    finally:
        clear_context()
        runtime.release_kv_memory()


def test_dsv41_swiglu_split_and_paged_moe_shared_experts_parity() -> None:
    from mlx_lm.models.deepseek_v41.layers import (
        DeepseekV41SwiGLU,
        MoE,
        fuse_quantized_projections,
    )

    from vllm_metal.attention.runtime.dsv41 import _PagedMoE

    ops = get_ops()
    mx.random.seed(1701)

    for dt in (mx.bfloat16, mx.float16, mx.float32):
        for lim in (10.0, 0.0):
            act = DeepseekV41SwiGLU(lim)
            gu = (mx.random.normal((5, 2304)) * 1.5).astype(dt)
            mx.eval(gu)
            got = ops.dsv41_swiglu_split(gu, lim)
            ref = act(gu[:, 1152:], gu[:, :1152]).astype(dt)
            mx.eval(got, ref)
            assert got.dtype == dt
            assert got.shape == (5, 1152)
            atol = 1e-5 if dt == mx.float32 else 2e-2
            rtol = 1e-5 if dt == mx.float32 else 2e-2
            assert mx.allclose(got, ref, atol=atol, rtol=rtol), (
                f"dsv41_swiglu_split mismatch dt={dt} lim={lim}"
            )

    args = _make_tiny_args()
    ref_moe = MoE(args)
    mx.random.seed(1702)
    weights = []
    for name, p in tree_flatten(ref_moe.parameters()):
        dt = mx.float32 if "bias" in name else mx.bfloat16
        weights.append((name, (mx.random.normal(p.shape) * 0.05).astype(dt)))
    ref_moe.load_weights(weights)
    nn.quantize(ref_moe.experts, group_size=32, bits=4, mode="mxfp4")
    nn.quantize(ref_moe.shared_experts, group_size=32, bits=8, mode="mxfp8")
    mx.eval(ref_moe.parameters())

    paged_moe = MoE(args)
    nn.quantize(paged_moe.experts, group_size=32, bits=4, mode="mxfp4")
    nn.quantize(paged_moe.shared_experts, group_size=32, bits=8, mode="mxfp8")
    paged_moe.load_weights([(k, mx.array(v)) for k, v in tree_flatten(ref_moe.parameters())])
    mx.eval(paged_moe.parameters())
    fuse_quantized_projections(
        SimpleNamespace(
            model=SimpleNamespace(
                layers=[SimpleNamespace(self_attn=SimpleNamespace(), mlp=paged_moe)]
            )
        )
    )
    assert paged_moe.shared_experts._gate_up_fused is not None
    wrapped = _PagedMoE(paged_moe)
    assert wrapped._custom_mxfp4_ok is True

    x_small = (mx.random.normal((1, 4, args.hidden_size)) * 0.25).astype(mx.bfloat16)
    x_large = (mx.random.normal((1, 85, args.hidden_size)) * 0.25).astype(mx.bfloat16)
    mx.eval(x_small, x_large)

    for x_test in (x_small, x_large):
        y_ref = ref_moe(x_test)
        y_got = wrapped(x_test)
        mx.eval(y_ref, y_got)
        assert mx.allclose(y_got, y_ref, atol=2e-2, rtol=2e-2)


def test_dsv41_router_gate_topk_wide_and_sub_256_dims() -> None:
    ops = get_ops()
    mx.random.seed(1801)
    cases = [
        (384, 6, (64, 136, 512, 5120), (1, 4, 7, 8, 9, 13, 20), (0, 2)),
        (128, 3, (5120,), (1, 3, 8, 9, 13, 20), (0,)),
        (15, 6, (64, 136, 512, 5120), (1, 4, 7, 13, 20), (0, 2)),
    ]
    for num_experts, top_k, h_dims, t_list, score_funcs in cases:
        for h_dim in h_dims:
            weight = (mx.random.normal((num_experts, h_dim)) * 0.05).astype(mx.bfloat16)
            bias = (mx.random.normal((num_experts,)) * 0.02).astype(mx.float32)
            bias_vl = (mx.random.normal((num_experts,)) * 0.02).astype(mx.float32)
            mx.eval(weight, bias, bias_vl)
            for t_toks in t_list:
                x = (mx.random.normal((t_toks, h_dim)) * 0.25).astype(mx.bfloat16)
                input_ids = mx.array(
                    [60 if i % 2 == 0 else 5 for i in range(t_toks)], dtype=mx.int32
                )
                mx.eval(x, input_ids)
                logits_ref = x.astype(mx.float32) @ weight.astype(mx.float32).T
                mx.eval(logits_ref)
                vl_modes = (False, True) if h_dim == 5120 else (True,)
                for use_vl in vl_modes:
                    for score_func in score_funcs:
                        chosen, weights = ops.dsv41_router_gate_topk(
                            x,
                            weight,
                            bias,
                            bias_vl=bias_vl if use_vl else None,
                            input_ids=input_ids if use_vl else None,
                            top_k=top_k,
                            image_token_id=60,
                            score_func=score_func,
                            gate_temp=1.0,
                            norm_topk_prob=True,
                            route_scale=1.5,
                        )
                        mx.eval(chosen, weights)
                        assert chosen.shape == (t_toks, top_k)
                        assert weights.shape == (t_toks, top_k)

                        logits_np = np.asarray(logits_ref, dtype=np.float32)
                        bias_np = np.asarray(bias, dtype=np.float32)
                        bias_vl_np = np.asarray(bias_vl, dtype=np.float32)
                        if score_func == 0:
                            raw = 1.0 / (1.0 + np.exp(-logits_np))
                        else:
                            raw = np.sqrt(
                                np.log1p(np.exp(np.clip(logits_np, -40.0, 40.0)))
                            )
                        for row in range(t_toks):
                            b_row = bias_vl_np if (use_vl and row % 2 == 0) else bias_np
                            order = np.argsort(-(raw[row] + b_row), kind="stable")[:top_k]
                            assert chosen[row].tolist() == order.tolist()
                            exp_w = (
                                raw[row, order] / (np.sum(raw[row, order]) + 1e-20)
                            ) * 1.5
                            np.testing.assert_allclose(
                                np.asarray(weights[row]), exp_w, atol=1e-4, rtol=1e-4
                            )


def test_dsv41_stoch_verify_exact_mass_and_edge_cases() -> None:
    ops = get_ops()
    # Row 0: normal finite logits with draft=1
    # Row 1: single survivor (only draft=2 is finite -> p_accept=1, res_sum=0)
    # Row 2: pruned draft (draft=0 is -inf -> p_accept=0, res_sum=1, sampled in {1, 3})
    # Row 3: bonus row (draft=-1 -> p_accept=0, res_sum=0, sampled from all finite)
    v = 512
    row0 = np.full(v, -np.inf, dtype=np.float32)
    row0[:4] = np.array([1.0, 2.0, 0.5, -1.0], dtype=np.float32)
    row1 = np.full(v, -np.inf, dtype=np.float32)
    row1[2] = 3.5
    row2 = np.full(v, -np.inf, dtype=np.float32)
    row2[1] = 2.0
    row2[3] = 1.0
    row3 = np.full(v, -np.inf, dtype=np.float32)
    row3[0] = 0.0
    row3[400] = 2.0
    filtered = mx.array(np.stack([row0, row1, row2, row3], axis=0), dtype=mx.float32)
    draft_tokens = mx.array([1, 2, 0, -1], dtype=mx.int32)

    p_a, r_s, tok_a = ops.dsv41_stoch_verify(filtered, draft_tokens, 0x123456789ABCDEF0)
    p_b, r_b, tok_b = ops.dsv41_stoch_verify(filtered, draft_tokens, 0x123456789ABCDEF0)
    mx.eval(p_a, r_s, tok_a, p_b, r_b, tok_b)

    assert mx.array_equal(tok_a, tok_b)
    assert mx.allclose(p_a, p_b, atol=1e-7)
    probs0 = np.exp(row0[:4] - np.max(row0[:4]))
    probs0 /= probs0.sum()
    np.testing.assert_allclose(float(p_a[0].item()), float(probs0[1]), atol=1e-6)
    np.testing.assert_allclose(float(r_s[0].item()), float(1.0 - probs0[1]), atol=1e-6)
    assert int(tok_a[0].item()) in (0, 2, 3)

    assert float(p_a[1].item()) == pytest.approx(1.0)
    assert float(r_s[1].item()) == pytest.approx(0.0)
    assert float(p_a[2].item()) == pytest.approx(0.0)
    assert float(r_s[2].item()) == pytest.approx(1.0)
    assert int(tok_a[2].item()) in (1, 3)
    assert float(p_a[3].item()) == pytest.approx(0.0)
    assert float(r_s[3].item()) == pytest.approx(0.0)
    assert int(tok_a[3].item()) in (0, 400)


def test_wave21_bank_free_gu_ktiled_dn_tg256_and_comp_r2_memo() -> None:
    ops = get_ops()
    mx.random.seed(2121)

    # 1. Verify padded sh_x gate_up_tg256 + K-tiled sh_in down_tg256 across MV=1..4,
    # K in {384, 5120}, and tail N % 64 != 0 against dequantized FP32 reference.
    num_exp, top_k = 4, 2
    for k_in, n_mid, n_out in ((5120, 128, 130), (384, 1152, 70)):
        gp_w, gp_s = mx.quantize(
            (mx.random.normal((num_exp, n_mid, k_in)) * 0.03).astype(mx.bfloat16),
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        up_w, up_s = mx.quantize(
            (mx.random.normal((num_exp, n_mid, k_in)) * 0.03).astype(mx.bfloat16),
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        dn_w, dn_s = mx.quantize(
            (mx.random.normal((num_exp, n_out, n_mid)) * 0.03).astype(mx.bfloat16),
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        gp_f = mx.dequantize(gp_w, gp_s, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)
        up_f = mx.dequantize(up_w, up_s, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)
        dn_f = mx.dequantize(dn_w, dn_s, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)

        for mv in (1, 2, 3, 4):
            t_tok = max(2, mv)
            x = (mx.random.normal((t_tok, k_in)) * 0.2).astype(mx.bfloat16)
            inds_rows = [[0, 1] for _ in range(mv)] + [[2, 3] for _ in range(t_tok - mv)]
            inds = mx.array(inds_rows, dtype=mx.uint32)
            scores = mx.full((t_tok, top_k), 0.5, dtype=mx.float32)
            c_exp, c_pairs, p2o, ind_args = ops.dsv41_moe_group_routes_indirect(
                inds, num_exp, (n_mid + 31) // 32, (n_out + 63) // 64
            )
            inter = ops.dsv41_mxfp4_moe_gate_up_swiglu(
                x, gp_w, gp_s, up_w, up_s, c_exp, c_pairs, top_k, 10.0, indirect_args=ind_args
            )
            exp_out = ops.dsv41_mxfp4_moe_down(
                inter, dn_w, dn_s, c_exp, c_pairs, indirect_args=ind_args, kernel_threads=256
            )
            got = ops.dsv41_moe_combine(exp_out, scores, p2o)

            xf = x.astype(mx.float32)
            g_ref = mx.clip(mx.einsum("tk,tenk->ten", xf, gp_f[inds]), None, 10.0)
            u_ref = mx.clip(mx.einsum("tk,tenk->ten", xf, up_f[inds]), -10.0, 10.0)
            inter_ref = (nn.silu(g_ref) * u_ref).astype(mx.bfloat16).astype(mx.float32)
            eo_ref = mx.einsum("ten,teon->teo", inter_ref, dn_f[inds])
            ref = mx.sum(eo_ref * scores[:, :, None], axis=1)
            mx.eval(got, ref)
            np.testing.assert_allclose(
                np.asarray(got.astype(mx.float32)),
                np.asarray(ref),
                atol=6e-2,
                rtol=3e-2,
            )

    # 2. Verify ratio=2 per-forward entry_pos/entry_slots memo reuses identical tensors across kv_sources
    # and stays isolated when decode starts at an odd position after even history population.
    args = _make_tiny_args(with_engram=False)
    args.compress_ratios = (0, 2, 2, 2, 2, 2)
    args.kv_source_layer_ids = (1, 2)
    args.index_source_layer_ids = (1, 2)
    args.candidate_source_layer_id = 2
    args.index_topk = 16
    paged = Model(args)
    _init_weights(paged, seed=2122)
    runtime = _build_runtime(paged, block_size=16, max_len=64, num_blocks=64)
    bt = _alloc_tables(runtime, 0, 16)
    try:
        l1 = paged.model._inner.layers[1].self_attn
        l2 = paged.model._inner.layers[2].self_attn
        x_pref = (mx.random.normal((1, 5, args.hidden_size)) * 0.1).astype(mx.bfloat16)
        prepare_grouped([], [(bt, 5, 0)], runtime.kv_group_block_sizes())
        runtime.populate_step_context(req_ids=["r0"], ctx=runtime.context)
        shared_p: dict[str, object] = {}
        l1._compress_and_write_full(x_pref[0], shared_p)
        l2._compress_and_write_full(x_pref[0], shared_p)
        r2_keys = [k for k in runtime._memo if isinstance(k, tuple) and k[0] == "comp_r2_pos_slots"]
        assert len(r2_keys) == 1
        assert len(runtime._pending_eval_arrays) == 4  # 2 tensors per layer (kv_all, gate_all)
        mx.eval(*runtime._pending_eval_arrays, *runtime.full_views)
        runtime.materialize_pending_state()
        clear_context()

        # Next decode step starting at odd pos=5 uses each layer's cached even position pos=4 cleanly.
        x_dec = (mx.random.normal((1, 2, args.hidden_size)) * 0.1).astype(mx.bfloat16)
        prepare_grouped([(bt, 5, 2)], [], runtime.kv_group_block_sizes())
        runtime.populate_step_context(req_ids=["r0"], ctx=runtime.context)
        shared_d: dict[str, object] = {}
        l1._compress_and_write_full(x_dec[0], shared_d)
        l2._compress_and_write_full(x_dec[0], shared_d)
        mx.eval(*runtime._pending_eval_arrays, *runtime.full_views)
        runtime.materialize_pending_state()
    finally:
        clear_context()
        runtime.release_kv_memory()


def test_wave22_router_fast_sqrtsoftplus_sk8_and_bm8() -> None:
    ops = get_ops()
    mx.random.seed(2201)
    h_dim = 5120
    for num_experts, top_k in ((384, 6), (128, 3)):
        weight = (mx.random.normal((num_experts, h_dim)) * 0.05).astype(mx.bfloat16)
        bias = (mx.random.normal((num_experts,)) * 0.02).astype(mx.float32)
        bias_vl = (mx.random.normal((num_experts,)) * 0.02).astype(mx.float32)
        mx.eval(weight, bias, bias_vl)
        for t_toks in (1, 4, 8, 15, 20):
            x = (mx.random.normal((t_toks, h_dim)) * 0.25).astype(mx.bfloat16)
            input_ids = mx.array(
                [60 if i % 2 == 0 else 5 for i in range(t_toks)], dtype=mx.int32
            )
            mx.eval(x, input_ids)
            logits_ref = x.astype(mx.float32) @ weight.astype(mx.float32).T
            mx.eval(logits_ref)
            logits_np = np.asarray(logits_ref, dtype=np.float32)
            bias_np = np.asarray(bias, dtype=np.float32)
            bias_vl_np = np.asarray(bias_vl, dtype=np.float32)
            raw = np.sqrt(np.log1p(np.exp(np.clip(logits_np, -40.0, 40.0))))
            for use_vl in (False, True):
                chosen, weights = ops.dsv41_router_gate_topk(
                    x,
                    weight,
                    bias,
                    bias_vl=bias_vl if use_vl else None,
                    input_ids=input_ids if use_vl else None,
                    top_k=top_k,
                    image_token_id=60,
                    score_func=2,
                    gate_temp=1.0,
                    norm_topk_prob=True,
                    route_scale=1.5,
                )
                mx.eval(chosen, weights)
                for row in range(t_toks):
                    b_row = bias_vl_np if (use_vl and row % 2 == 0) else bias_np
                    order = np.argsort(-(raw[row] + b_row), kind="stable")[:top_k]
                    assert chosen[row].tolist() == order.tolist()
                    exp_w = (raw[row, order] / (np.sum(raw[row, order]) + 1e-20)) * 1.5
                    np.testing.assert_allclose(
                        np.asarray(weights[row]), exp_w, atol=1e-4, rtol=1e-4
                    )



def _ref_e4m3_encode_scalar(x: float) -> int:
    sign = 0x80 if x < 0.0 else 0x00
    ay = min(abs(x), 448.0)
    if ay < 0.015625:
        return sign | int(round(ay * 512.0))
    bits = int(np.float32(ay).view(np.uint32))
    fexp = ((bits >> 23) & 0xFF) - 127 + 7
    mant = bits & 0x7FFFFF
    lsb = (mant >> 20) & 1
    mant3 = (mant + 0x7FFFF + lsb) >> 20
    if mant3 >= 8:
        mant3 = 0
        fexp += 1
    if fexp > 15 or (fexp == 15 and mant3 > 6):
        fexp = 15
        mant3 = 6
    return sign | ((fexp << 3) | mant3)


def _ref_e4m3_decode_scalar(bits: int) -> float:
    exp = (bits >> 3) & 0xF
    man = bits & 0x7
    if exp == 0:
        val = float(np.ldexp(man / 8.0, -6))
    else:
        val = float(np.ldexp(1.0 + man / 8.0, exp - 7))
    return -val if (bits & 0x80) else val


def _ref_fp4_nibble_scalar(v: float) -> int:
    sign = 0x8 if v < 0.0 else 0x0
    mag = abs(v)
    idx = 0
    if mag > 0.25:
        idx += 1
    if mag >= 0.75:
        idx += 1
    if mag > 1.25:
        idx += 1
    if mag >= 1.75:
        idx += 1
    if mag > 2.5:
        idx += 1
    if mag >= 3.5:
        idx += 1
    if mag > 5.0:
        idx += 1
    return sign | idx


def _ref_ue8m0_from_scaled(val_f32: np.ndarray) -> np.ndarray:
    bits = val_f32.astype(np.float32).view(np.uint32)
    ceiled = np.where((bits & 0x7FFFFF) != 0, bits + 0x00800000, bits)
    return np.clip(((ceiled >> 23) & 0xFF).astype(np.int32), 1, 254).astype(np.uint8)


def test_wave24_switchless_kv_bit_parity_and_tp2_moe_down_k576() -> None:
    from vllm_metal.attention.runtime.dsv41 import _sort_valid_indices_asc

    ops = get_ops()

    # 1. compress_kv exact IEEE division x / scale on E2M1 ties-to-even midpoints + 448.0 clamp.
    ck_np = np.zeros((2, 512), dtype=np.float32)
    # Group 0: amax = 18.0 -> scale = 3.0 exact; midpoints 0.75, 3.75, 7.5, 15.0 hit 0.25, 1.25, 2.5, 5.0.
    ck_np[0, :9] = [18.0, 0.75, 3.75, 7.5, 15.0, -0.75, -3.75, -7.5, -15.0]
    # Group 1: amax = 3072.0 (> 6 * 448) clamps scale byte to E4M3(448.0) = 0x7E.
    ck_np[0, 16:20] = [3072.0, -3072.0, 1344.0, -448.0]
    rng = np.random.default_rng(2401)
    ck_np[1, :] = (rng.standard_normal(512) * 3.5).astype(np.float32)
    ck_bf16 = mx.array(ck_np).astype(mx.bfloat16)
    ik_bf16 = (mx.array(rng.standard_normal((2, 128))) * 1.25).astype(mx.bfloat16)
    full_cache = mx.zeros((1, 4, 356), dtype=mx.uint8)
    full_cache = ops.dsv41_write_full_cache(
        ck_bf16, ik_bf16, full_cache, mx.array([0, 1], dtype=mx.int32)
    )
    mx.eval(full_cache)
    fc_np = np.asarray(full_cache)
    ck_f32 = np.asarray(ck_bf16.astype(mx.float32))
    ik_f32 = np.asarray(ik_bf16.astype(mx.float32))
    for tok in range(2):
        slot_bytes = fc_np[0, tok]
        for grp in range(32):
            vals = ck_f32[tok, grp * 16 : (grp + 1) * 16]
            amax = max(float(np.max(np.abs(vals))), 6.0 * 0.001953125)
            sb_ref = _ref_e4m3_encode_scalar(min(amax / 6.0, 448.0))
            assert int(slot_bytes[256 + grp]) == sb_ref
            scale_ref = _ref_e4m3_decode_scalar(sb_ref)
            for pair_idx in range(8):
                q0 = _ref_fp4_nibble_scalar(float(np.clip(vals[2 * pair_idx] / scale_ref, -6.0, 6.0)))
                q1 = _ref_fp4_nibble_scalar(float(np.clip(vals[2 * pair_idx + 1] / scale_ref, -6.0, 6.0)))
                assert int(slot_bytes[grp * 8 + pair_idx]) == (q0 | (q1 << 4))
        ik_amax = np.max(np.abs(ik_f32[tok].reshape(4, 32)), axis=-1)
        ik_sb_ref = _ref_ue8m0_from_scaled(np.maximum(ik_amax, 6.0 * np.float32(2.0**-126)) / np.float32(6.0))
        assert np.array_equal(slot_bytes[352:356], ik_sb_ref)

    # 2. Window KV + fake_fp8 exact IEEE mantissa-bump UE8M0 ceiling parity.
    kv_np = (rng.standard_normal((3, 512)) * 12.0).astype(np.float32)
    kv_np[0, 0] = 56.0  # 56.0 / 448.0 = 0.125 exact power-of-2
    kv_np[1, 0] = 448.0
    kv_bf16 = mx.array(kv_np).astype(mx.bfloat16)
    kv_f32 = np.asarray(kv_bf16.astype(mx.float32))
    win_cache = mx.zeros((1, 4, 528), dtype=mx.uint8)
    win_cache = ops.dsv41_write_window_cache(kv_bf16, win_cache, mx.array([0, 1, 2], dtype=mx.int32))
    mx.eval(win_cache)
    wc_np = np.asarray(win_cache)
    win_amax = np.max(np.abs(kv_f32.reshape(3, 16, 32)), axis=-1)
    win_sb_ref = _ref_ue8m0_from_scaled(np.maximum(win_amax, np.float32(1e-4)) / np.float32(448.0))
    assert np.array_equal(wc_np[0, :3, 512:528], win_sb_ref)

    # fake_fp8 + kv_norm_rope_write_window exact UE8M0 + long-context RoPE parity.
    rope = YarnRoPE(64, traditional=True, base=10000.0, scaling_factor=16.0, mscale=1.0)
    rms_w = mx.ones((512,), dtype=mx.bfloat16)
    slots_3 = mx.array([0, 1, 2], dtype=mx.int32)
    pos_3 = mx.array([0, 16384, 140000], dtype=mx.int32)
    fake_kv = ops.dsv41_kv_norm_rope_fake_fp8(
        kv_bf16, rms_w, pos_3, rope._freqs, 1e-6, 1.0, float(rope.mscale)
    )
    win_norm = mx.zeros((1, 4, 528), dtype=mx.uint8)
    win_norm = ops.dsv41_kv_norm_rope_write_window(
        kv_bf16, rms_w, win_norm, slots_3, pos_3, rope._freqs, 1e-6, 1.0, float(rope.mscale)
    )
    normed = mx.fast.rms_norm(kv_bf16, rms_w, 1e-6)
    tail_kv = rope(
        normed[..., -64:].astype(mx.float32)[:, None, None, :],
        offset=pos_3,
        scale=1.0,
        inverse=False,
    )[:, 0, 0, :].astype(mx.bfloat16)
    kv_roped = mx.concatenate([normed[..., :-64], tail_kv], axis=-1)
    win_norm_ref = mx.zeros((1, 4, 528), dtype=mx.uint8)
    win_norm_ref = ops.dsv41_write_window_cache(kv_roped, win_norm_ref, slots_3)
    mx.eval(fake_kv, win_norm, win_norm_ref)
    assert np.array_equal(np.asarray(win_norm), np.asarray(win_norm_ref))

    pos_lc = mx.array([0, 16384, 140000, 980000], dtype=mx.int32)
    q_lc = mx.array(rng.standard_normal((4, 2, 64)), dtype=mx.float32)
    got_rope = ops.dsv41_paged_rope(
        q_lc, pos_lc, rope._freqs, scale=1.0, mscale=float(rope.mscale), inverse=False
    )
    mx.eval(got_rope)
    freqs_f32 = np.asarray(rope._freqs.astype(mx.float32), dtype=np.float32)
    theta_f32 = np.array([0, 16384, 140000, 980000], dtype=np.float32)[:, None] / freqs_f32[None, :]
    cos_f64 = (np.cos(theta_f32.astype(np.float64)) * float(rope.mscale)).astype(np.float32)[:, None, :]
    sin_f64 = (np.sin(theta_f32.astype(np.float64)) * float(rope.mscale)).astype(np.float32)[:, None, :]
    qf = np.asarray(q_lc, dtype=np.float32)
    ref_rope = np.empty_like(qf)
    ref_rope[..., 0::2] = qf[..., 0::2] * cos_f64 - qf[..., 1::2] * sin_f64
    ref_rope[..., 1::2] = qf[..., 0::2] * sin_f64 + qf[..., 1::2] * cos_f64
    assert float(np.max(np.abs(np.asarray(got_rope) - ref_rope))) < 1e-5
    # Check non-zero padded slot readback on dsv41_quant_fp4_q matches exact UE8M0 scale.
    q_idx = mx.array(rng.standard_normal((3, 32, 128))).astype(mx.bfloat16)
    q_fp4 = ops.dsv41_quant_fp4_q(q_idx)
    mx.eval(q_fp4)
    q_f32 = np.asarray(q_idx.astype(mx.float32)).reshape(3, 32, 4, 32)
    q_amax = np.max(np.abs(q_f32), axis=-1)
    q_sb = _ref_ue8m0_from_scaled(np.maximum(q_amax, np.float32(6.0 * (2.0**-126))) / np.float32(6.0))
    q_scale = np.ldexp(np.ones_like(q_sb, dtype=np.float32), q_sb.astype(np.int32) - 127)[..., None]
    q_scaled = np.clip(q_f32 / q_scale, -6.0, 6.0)
    q_deq = np.vectorize(_ref_fp4_nibble_scalar)(q_scaled)
    # Reconstruct reference float magnitude/sign and compare exact bfloat16 output!
    lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    q_val_ref = np.where((q_deq & 0x8) != 0, -lut[q_deq & 0x7], lut[q_deq & 0x7]) * q_scale
    q_bf16_ref = mx.array(q_val_ref.reshape(3, 32, 128)).astype(mx.bfloat16)
    mx.eval(q_bf16_ref)
    # q_fp4 has shape (32, T_pad, 128), valid rows along axis 1 are :3
    got_q = np.asarray(mx.transpose(q_fp4[:, :3, :], (1, 0, 2)).astype(mx.float32))
    assert np.array_equal(got_q, np.asarray(q_bf16_ref.astype(mx.float32)))

    # 3. _sort_valid_indices_asc keeps ascending valid IDs and -1 tail sentinels.
    unsorted = mx.array([[10, 2, -1, 5, -1], [0, -1, 7, 3, 1]], dtype=mx.int32)
    sorted_asc = _sort_valid_indices_asc(unsorted)
    mx.eval(sorted_asc)
    assert sorted_asc.tolist() == [[2, 5, 10, -1, -1], [0, 1, 3, 7, -1]]

    # 4. TP=2 dsv41_mxfp4_moe_down with inter_dim=576 (576 % 128 == 64) supports tg256 cleanly.
    mx.random.seed(2402)
    num_exp, top_k, n_mid, n_out = 8, 4, 576, 128
    dn_w, dn_s = mx.quantize(
        (mx.random.normal((num_exp, n_out, n_mid)) * 0.05).astype(mx.bfloat16),
        group_size=32,
        bits=4,
        mode="mxfp4",
    )
    for t_tok in (4, 8, 12, 16):
        inter = (mx.random.normal((t_tok * top_k, n_mid)) * 0.2).astype(mx.bfloat16)
        inds = mx.array(
            [[(i + j) % num_exp for j in range(top_k)] for i in range(t_tok)],
            dtype=mx.uint32,
        )
        c_exp, c_pairs, _, ind_args = ops.dsv41_moe_group_routes_indirect(
            inds, num_exp, (n_mid + 31) // 32, (n_out + 63) // 64
        )
        out_256 = ops.dsv41_mxfp4_moe_down(
            inter, dn_w, dn_s, c_exp, c_pairs, indirect_args=ind_args, kernel_threads=256
        )
        out_64 = ops.dsv41_mxfp4_moe_down(
            inter, dn_w, dn_s, c_exp, c_pairs, kernel_threads=64
        )
        mx.eval(out_256, out_64)
        np.testing.assert_allclose(
            np.asarray(out_256.astype(mx.float32)),
            np.asarray(out_64.astype(mx.float32)),
            atol=1e-2,
            rtol=1e-2,
        )

    # 5. Same-expert MV=1..4 (specifically MV=3,4 UNROLL_ROWS=false) parity in moe_down_tg256.
    for t_same in (1, 2, 3, 4, 8):
        inter_s = (mx.random.normal((t_same * top_k, n_mid)) * 0.2).astype(mx.bfloat16)
        inds_s = mx.array([[0, 1, 2, 3]] * t_same, dtype=mx.uint32)
        c_exp_s, c_pairs_s, _, ind_s = ops.dsv41_moe_group_routes_indirect(
            inds_s, num_exp, (n_mid + 31) // 32, (n_out + 63) // 64
        )
        out_256_s = ops.dsv41_mxfp4_moe_down(
            inter_s, dn_w, dn_s, c_exp_s, c_pairs_s, indirect_args=ind_s, kernel_threads=256
        )
        out_64_s = ops.dsv41_mxfp4_moe_down(
            inter_s, dn_w, dn_s, c_exp_s, c_pairs_s, kernel_threads=64
        )
        mx.eval(out_256_s, out_64_s)
        np.testing.assert_allclose(
            np.asarray(out_256_s.astype(mx.float32)),
            np.asarray(out_64_s.astype(mx.float32)),
            atol=1e-2,
            rtol=1e-2,
        )


def test_wave29_moe_mv34_unroll_and_router_sk1() -> None:
    ops = get_ops()
    mx.random.seed(2901)

    # 1. MoE MV=3 and MV=4 at TP=2 hidden dimensions (k_in=5120, n_mid=1152) and tail N=130.
    for num_exp, top_k, k_in, n_mid, n_out in (
        (6, 2, 5120, 1152, 5120),
        (6, 2, 256, 128, 130),
    ):
        gp_w, gp_s = mx.quantize(
            (mx.random.normal((num_exp, n_mid, k_in)) * 0.02).astype(mx.bfloat16),
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        up_w, up_s = mx.quantize(
            (mx.random.normal((num_exp, n_mid, k_in)) * 0.02).astype(mx.bfloat16),
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        dn_w, dn_s = mx.quantize(
            (mx.random.normal((num_exp, n_out, n_mid)) * 0.02).astype(mx.bfloat16),
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        gp_f = mx.dequantize(gp_w, gp_s, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)
        up_f = mx.dequantize(up_w, up_s, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)
        dn_f = mx.dequantize(dn_w, dn_s, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)

        for mv in (3, 4):
            t_tok = mv
            x = (mx.random.normal((t_tok, k_in)) * 0.15).astype(mx.bfloat16)
            inds = mx.array([[0, 1] for _ in range(mv)], dtype=mx.uint32)
            scores = mx.full((t_tok, top_k), 0.5, dtype=mx.float32)
            c_exp, c_pairs, p2o, ind_args = ops.dsv41_moe_group_routes_indirect(
                inds, num_exp, (n_mid + 31) // 32, (n_out + 63) // 64
            )
            inter = ops.dsv41_mxfp4_moe_gate_up_swiglu(
                x, gp_w, gp_s, up_w, up_s, c_exp, c_pairs, top_k, 10.0, indirect_args=ind_args
            )
            exp_out = ops.dsv41_mxfp4_moe_down(
                inter, dn_w, dn_s, c_exp, c_pairs, indirect_args=ind_args, kernel_threads=256
            )
            got = ops.dsv41_moe_combine(exp_out, scores, p2o)

            xf = x.astype(mx.float32)
            g_ref = mx.clip(mx.einsum("tk,tenk->ten", xf, gp_f[inds]), None, 10.0)
            u_ref = mx.clip(mx.einsum("tk,tenk->ten", xf, up_f[inds]), -10.0, 10.0)
            inter_ref = (nn.silu(g_ref) * u_ref).astype(mx.bfloat16).astype(mx.float32)
            eo_ref = mx.einsum("ten,teon->teo", inter_ref, dn_f[inds])
            ref = mx.sum(eo_ref * scores[:, :, None], axis=1)
            mx.eval(got, ref)
            np.testing.assert_allclose(
                np.asarray(got.astype(mx.float32)),
                np.asarray(ref),
                atol=8e-2,
                rtol=4e-2,
            )

    # 1b. Standalone gate_up_swiglu MV=3,4 tail check for non-multiple-of-4 N and partial K tiles.
    for n_tail, k_tail in ((130, 256), (131, 160)):
        gp_t, gp_ts = mx.quantize(
            (mx.random.normal((4, n_tail, k_tail)) * 0.02).astype(mx.bfloat16),
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        up_t, up_ts = mx.quantize(
            (mx.random.normal((4, n_tail, k_tail)) * 0.02).astype(mx.bfloat16),
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        gp_tf = mx.dequantize(gp_t, gp_ts, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)
        up_tf = mx.dequantize(up_t, up_ts, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)
        for inds_t in (
            mx.array([[0, 1] for _ in range(3)], dtype=mx.uint32),
            mx.array([[0, 1] for _ in range(4)], dtype=mx.uint32),
            mx.array(([[0, 1]] * 6) + ([[0, 2]] * 1) + ([[2, 3]] * 5), dtype=mx.uint32),
        ):
            t_t = int(inds_t.shape[0])
            x_t = (mx.random.normal((t_t, k_tail)) * 0.15).astype(mx.bfloat16)
            c_exp_t, c_pairs_t, _, ind_t = ops.dsv41_moe_group_routes_indirect(
                inds_t, 4, (n_tail + 31) // 32, 2
            )
            inter_t = ops.dsv41_mxfp4_moe_gate_up_swiglu(
                x_t, gp_t, gp_ts, up_t, up_ts, c_exp_t, c_pairs_t, 2, 10.0, indirect_args=ind_t
            )
            xf_t = x_t.astype(mx.float32)
            g_t = mx.clip(mx.einsum("tk,tenk->ten", xf_t, gp_tf[inds_t]), None, 10.0)
            u_t = mx.clip(mx.einsum("tk,tenk->ten", xf_t, up_tf[inds_t]), -10.0, 10.0)
            ref_t = (nn.silu(g_t) * u_t).reshape(t_t * 2, n_tail)
            mx.eval(inter_t, ref_t)
            np.testing.assert_allclose(
                np.asarray(inter_t.astype(mx.float32)),
                np.asarray(ref_t),
                atol=2e-2,
                rtol=2e-2,
            )

    # 2. Router split_k=8 (h_dim=5120) and split_k=1 (h_dim=256) fast top-k for sig & sqrtsoftplus.
    for h_dim, bm_toks in ((5120, (1, 4, 8, 17, 33)), (256, (1, 17))):
        for num_experts, top_k in ((384, 6), (128, 3)):
            weight = (mx.random.normal((num_experts, h_dim)) * 0.05).astype(mx.bfloat16)
            bias = (mx.random.normal((num_experts,)) * 0.02).astype(mx.float32)
            mx.eval(weight, bias)
            bias_np = np.asarray(bias, dtype=np.float32)
            for t_toks in bm_toks:
                x = (mx.random.normal((t_toks, h_dim)) * 0.2).astype(mx.bfloat16)
                mx.eval(x)
                logits_ref = x.astype(mx.float32) @ weight.astype(mx.float32).T
                mx.eval(logits_ref)
                logits_np = np.asarray(logits_ref, dtype=np.float32)
                for score_func in (0, 2):
                    if score_func == 0:
                        raw = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -40.0, 40.0)))
                    else:
                        raw = np.sqrt(np.log1p(np.exp(np.clip(logits_np, -40.0, 40.0))))
                    chosen, weights = ops.dsv41_router_gate_topk(
                        x,
                        weight,
                        bias,
                        top_k=top_k,
                        score_func=score_func,
                        gate_temp=1.0,
                        norm_topk_prob=True,
                        route_scale=2.5,
                    )
                    mx.eval(chosen, weights)
                    for row in range(t_toks):
                        order = np.argsort(-(raw[row] + bias_np), kind="stable")[:top_k]
                        assert chosen[row].tolist() == order.tolist()
                        exp_w = (raw[row, order] / (np.sum(raw[row, order]) + 1e-20)) * 2.5
                        np.testing.assert_allclose(
                            np.asarray(weights[row]), exp_w, atol=1e-4, rtol=1e-4
                        )
                    g_w, g_ce, g_cp, g_p2o, g_ind = ops.dsv41_router_gate_topk_grouped(
                        x,
                        weight,
                        bias,
                        36,
                        80,
                        top_k=top_k,
                        score_func=score_func,
                        gate_temp=1.0,
                        norm_topk_prob=True,
                        route_scale=2.5,
                    )
                    r_ce, r_cp, r_p2o, r_ind = ops.dsv41_moe_group_routes_indirect(
                        chosen, num_experts, 36, 80
                    )
                    mx.eval(g_w, g_ce, g_cp, g_p2o, g_ind, r_ce, r_cp, r_p2o, r_ind)
                    assert np.array_equal(np.asarray(g_w), np.asarray(weights))
                    assert np.array_equal(np.asarray(g_ce), np.asarray(r_ce))
                    assert np.array_equal(np.asarray(g_cp), np.asarray(r_cp))
                    assert np.array_equal(np.asarray(g_p2o), np.asarray(r_p2o))
                    assert np.array_equal(np.asarray(g_ind), np.asarray(r_ind))
    # 2b. Fallback router+group path (score_func=1, split_k=2, odd E=15).
    x_fb = (mx.random.normal((6, 512)) * 0.2).astype(mx.bfloat16)
    w_fb = (mx.random.normal((15, 512)) * 0.05).astype(mx.bfloat16)
    b_fb = (mx.random.normal((15,)) * 0.02).astype(mx.float32)
    c_fb, wts_fb = ops.dsv41_router_gate_topk(
        x_fb, w_fb, b_fb, top_k=3, score_func=1, gate_temp=1.0, norm_topk_prob=True, route_scale=1.5
    )
    r_fb = ops.dsv41_moe_group_routes_indirect(c_fb, 15, 8, 12)
    gw_fb, gce_fb, gcp_fb, gp2o_fb, gind_fb = ops.dsv41_router_gate_topk_grouped(
        x_fb, w_fb, b_fb, 8, 12, top_k=3, score_func=1, gate_temp=1.0, norm_topk_prob=True, route_scale=1.5
    )
    mx.eval(wts_fb, *r_fb, gw_fb, gce_fb, gcp_fb, gp2o_fb, gind_fb)
    assert np.array_equal(np.asarray(gw_fb), np.asarray(wts_fb))
    assert np.array_equal(np.asarray(gce_fb), np.asarray(r_fb[0]))
    assert np.array_equal(np.asarray(gcp_fb), np.asarray(r_fb[1]))
    assert np.array_equal(np.asarray(gp2o_fb), np.asarray(r_fb[2]))
    assert np.array_equal(np.asarray(gind_fb), np.asarray(r_fb[3]))


def test_mxfp8_grouped_proj_parity_and_router_grouped_t10_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlx_lm.models.deepseek_v41.layers import MoE
    from vllm_metal.attention.runtime.dsv41 import _PagedMoE

    ops = get_ops()
    mx.random.seed(3401)
    g_cnt = 4

    # 1. Parity of dsv41_mxfp8_grouped_proj across shapes, BM={8,16,24}, split_k={1,2,4,8}, dtypes, and non-contig slices.
    for dt in (mx.bfloat16, mx.float16):
        shape_cases = [
            (0, 64, 32),
            (6, 64, 32),
            (8, 256, 64),
            (14, 2048, 512),
            (15, 256, 64),
            (20, 2048, 512),
            (25, 256, 32),
        ]
        for t_toks, k_dim, n_dim in shape_cases:
            x = (mx.random.normal((g_cnt, t_toks, k_dim)) * 0.15).astype(dt)
            w_f = (mx.random.normal((g_cnt, n_dim, k_dim)) * 0.05).astype(dt)
            qw, qs = mx.quantize(w_f, group_size=32, bits=8, mode="mxfp8")
            mx.eval(x, qw, qs)
            got = ops.dsv41_mxfp8_grouped_proj(x, qw, qs)
            ref = (
                mx.quantized_matmul(
                    x, qw, qs, transpose=True, group_size=32, bits=8, mode="mxfp8"
                )
                .swapaxes(0, 1)
                .reshape(t_toks, g_cnt * n_dim)
            )
            mx.eval(got, ref)
            assert got.dtype == dt
            assert got.shape == (t_toks, g_cnt * n_dim)
            if t_toks > 0:
                np.testing.assert_allclose(
                    np.asarray(got.astype(mx.float32)),
                    np.asarray(ref.astype(mx.float32)),
                    atol=2e-2,
                    rtol=2e-2,
                )

        # Non-contiguous sliced inputs must be normalized transparently.
        x_big = (mx.random.normal((g_cnt, 12, 256)) * 0.15).astype(dt)
        x_nc = x_big[:, ::2, :128]
        w_f = (mx.random.normal((g_cnt, 64, 128)) * 0.05).astype(dt)
        qw, qs = mx.quantize(w_f, group_size=32, bits=8, mode="mxfp8")
        mx.eval(x_big, qw, qs)
        got_nc = ops.dsv41_mxfp8_grouped_proj(x_nc, qw, qs)
        ref_nc = (
            mx.quantized_matmul(
                x_nc, qw, qs, transpose=True, group_size=32, bits=8, mode="mxfp8"
            )
            .swapaxes(0, 1)
            .reshape(6, g_cnt * 64)
        )
        mx.eval(got_nc, ref_nc)
        np.testing.assert_allclose(
            np.asarray(got_nc.astype(mx.float32)),
            np.asarray(ref_nc.astype(mx.float32)),
            atol=2e-2,
            rtol=2e-2,
        )

    # 2. _PagedMoE routes T<=10 through dsv41_router_gate_topk_grouped and T>=11 through split router+group.
    tiny = _make_tiny_args(with_engram=False)
    tiny.hidden_size = 64
    tiny.moe_intermediate_size = 128
    tiny.n_routed_experts = 8
    tiny.num_experts_per_tok = 2

    def _make_q_switch(e: int, out_d: int, in_d: int) -> QuantizedSwitchLinear:
        mod = QuantizedSwitchLinear(
            in_d, out_d, e, bias=False, group_size=32, bits=4, mode="mxfp4"
        )
        w = (mx.random.normal((e, out_d, in_d)) * 0.05).astype(mx.bfloat16)
        qw, qs = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")
        mod["weight"], mod["scales"] = qw, qs
        return mod

    moe = MoE(tiny)
    moe.experts.switch_mlp.gate_proj = _make_q_switch(8, 128, 64)
    moe.experts.switch_mlp.up_proj = _make_q_switch(8, 128, 64)
    moe.experts.switch_mlp.down_proj = _make_q_switch(8, 64, 128)
    moe.gate.weight = (mx.random.normal(moe.gate.weight.shape) * 0.05).astype(mx.bfloat16)
    moe.gate.e_score_correction_bias = (
        mx.random.normal(moe.gate.e_score_correction_bias.shape) * 0.01
    ).astype(mx.float32)
    for attr, shape in (
        ("gate_proj", (128, 64)),
        ("up_proj", (128, 64)),
        ("down_proj", (64, 128)),
    ):
        getattr(moe.shared_experts, attr).weight = (
            mx.random.normal(shape) * 0.05
        ).astype(mx.bfloat16)
    mx.eval(moe.parameters())
    paged_moe = _PagedMoE(moe)

    calls: list[tuple[str, int]] = []
    orig_grouped = ops.dsv41_router_gate_topk_grouped
    orig_topk = ops.dsv41_router_gate_topk
    orig_group_ind = ops.dsv41_moe_group_routes_indirect

    def _spy_grouped(flat, *a, **kw):
        calls.append(("grouped", int(flat.shape[0])))
        return orig_grouped(flat, *a, **kw)

    def _spy_topk(flat, *a, **kw):
        calls.append(("topk", int(flat.shape[0])))
        return orig_topk(flat, *a, **kw)

    def _spy_group_ind(inds, *a, **kw):
        calls.append(("group_ind", int(inds.shape[0])))
        return orig_group_ind(inds, *a, **kw)

    monkeypatch.setattr(ops, "dsv41_router_gate_topk_grouped", _spy_grouped)
    monkeypatch.setattr(ops, "dsv41_router_gate_topk", _spy_topk)
    monkeypatch.setattr(ops, "dsv41_moe_group_routes_indirect", _spy_group_ind)

    for tok_n in (4, 10, 11, 15):
        xt = (mx.random.normal((1, tok_n, 64)) * 0.1).astype(mx.bfloat16)
        yt = paged_moe(xt)
        ref_t = moe(xt)
        mx.eval(yt, ref_t)
        np.testing.assert_allclose(
            np.asarray(yt.astype(mx.float32)),
            np.asarray(ref_t.astype(mx.float32)),
            atol=2e-2,
            rtol=2e-2,
        )

    assert calls == [
        ("grouped", 4),
        ("grouped", 10),
        ("topk", 11),
        ("group_ind", 11),
        ("topk", 15),
        ("group_ind", 15),
    ]


def test_wave35_moe_k1024_gu_and_k1152_down_bit_exact() -> None:
    ops = get_ops()
    mx.random.seed(3501)
    e_cnt = 8
    top_k = 4
    # Route tokens so experts have MV=1, 2, 3, and 4 pairs in their chunks.
    rows = []
    for t in range(12):
        if t < 4:
            rows.append([0, 1, 2, 3])
        elif t < 7:
            rows.append([1, 2, 4, 5])
        elif t < 9:
            rows.append([2, 5, 6, 7])
        else:
            rows.append([3, 4, 6, 7])
    inds = mx.array(rows, dtype=mx.int32)
    t_toks = int(inds.shape[0])
    p_cnt = t_toks * top_k

    for dt in (mx.bfloat16, mx.float16):
        # 1. dsv41_mxfp4_moe_gate_up_swiglu_tg256_sub16_k1024 vs generic sub16 on identical first 64 rows.
        k_gu = 2048
        n_fast = 64
        n_ref = 80
        x = (mx.random.normal((t_toks, k_gu)) * 0.2).astype(dt)
        gate_w_f = (mx.random.normal((e_cnt, n_ref, k_gu)) * 0.1).astype(dt)
        up_w_f = (mx.random.normal((e_cnt, n_ref, k_gu)) * 0.1).astype(dt)
        gw_ref, gs_ref = mx.quantize(gate_w_f, group_size=32, bits=4, mode="mxfp4")
        uw_ref, us_ref = mx.quantize(up_w_f, group_size=32, bits=4, mode="mxfp4")
        gw_fast = mx.contiguous(gw_ref[:, :n_fast, :])
        gs_fast = mx.contiguous(gs_ref[:, :n_fast, :])
        uw_fast = mx.contiguous(uw_ref[:, :n_fast, :])
        us_fast = mx.contiguous(us_ref[:, :n_fast, :])
        ce_f, cp_f, _, ia_f = ops.dsv41_moe_group_routes_indirect(
            inds, e_cnt, (n_fast + 31) // 32, 1
        )
        ce_r, cp_r, _, ia_r = ops.dsv41_moe_group_routes_indirect(
            inds, e_cnt, (n_ref + 31) // 32, 1
        )
        mx.eval(
            x,
            gw_ref,
            gs_ref,
            uw_ref,
            us_ref,
            gw_fast,
            gs_fast,
            uw_fast,
            us_fast,
            ce_f,
            cp_f,
            ia_f,
            ce_r,
            cp_r,
            ia_r,
        )
        for lim in (10.0, 0.0):
            got_gu = ops.dsv41_mxfp4_moe_gate_up_swiglu(
                x, gw_fast, gs_fast, uw_fast, us_fast, ce_f, cp_f, top_k, lim, indirect_args=ia_f
            )
            ref_gu = ops.dsv41_mxfp4_moe_gate_up_swiglu(
                x, gw_ref, gs_ref, uw_ref, us_ref, ce_r, cp_r, top_k, lim, indirect_args=ia_r
            )
            mx.eval(got_gu, ref_gu)
            diff_gu = float(
                mx.max(
                    mx.abs(
                        got_gu.astype(mx.float32) - ref_gu[:, :n_fast].astype(mx.float32)
                    )
                )
            )
            assert diff_gu == 0.0, f"gate_up_k1024 bit mismatch dt={dt} lim={lim}: {diff_gu}"
            assert mx.array_equal(got_gu, ref_gu[:, :n_fast])

        # 2. dsv41_mxfp4_moe_down_tg256_k1152 vs generic tg256 on identical first 128 rows.
        k_dn = 1152
        n_dn_fast = 128
        n_dn_ref = 160
        inter = (mx.random.normal((p_cnt, k_dn)) * 0.2).astype(dt)
        dn_w_f = (mx.random.normal((e_cnt, n_dn_ref, k_dn)) * 0.1).astype(dt)
        dw_ref, ds_ref = mx.quantize(dn_w_f, group_size=32, bits=4, mode="mxfp4")
        dw_fast = mx.contiguous(dw_ref[:, :n_dn_fast, :])
        ds_fast = mx.contiguous(ds_ref[:, :n_dn_fast, :])
        ce_df, cp_df, _, ia_df = ops.dsv41_moe_group_routes_indirect(
            inds, e_cnt, 1, (n_dn_fast + 63) // 64
        )
        ce_dr, cp_dr, _, ia_dr = ops.dsv41_moe_group_routes_indirect(
            inds, e_cnt, 1, (n_dn_ref + 63) // 64
        )
        mx.eval(inter, dw_ref, ds_ref, dw_fast, ds_fast, ce_df, cp_df, ia_df, ce_dr, cp_dr, ia_dr)
        got_dn = ops.dsv41_mxfp4_moe_down(
            inter, dw_fast, ds_fast, ce_df, cp_df, indirect_args=ia_df, kernel_threads=256
        )
        ref_dn = ops.dsv41_mxfp4_moe_down(
            inter, dw_ref, ds_ref, ce_dr, cp_dr, indirect_args=ia_dr, kernel_threads=256
        )
        mx.eval(got_dn, ref_dn)
        diff_dn = float(
            mx.max(
                mx.abs(
                    got_dn.astype(mx.float32) - ref_dn[:, :n_dn_fast].astype(mx.float32)
                )
            )
        )
        assert diff_dn == 0.0, f"down_k1152 bit mismatch dt={dt}: {diff_dn}"
        assert mx.array_equal(got_dn, ref_dn[:, :n_dn_fast])


def test_wave36_nax_grouped_proj_and_gu_tg256_k1024() -> None:
    ops = get_ops()
    assert bool(ops.nax_ready()), "Expected NAX kernel library to be active on M5 Ultra"
    mx.random.seed(3601)
    g_cnt, n_dim, k_dim = 4, 64, 256

    # 1. Verify NAX WK=4 grouped_proj and non-NAX fallback across dtypes & token counts.
    for dt in (mx.bfloat16, mx.float16):
        w_f = (mx.random.normal((g_cnt, n_dim, k_dim)) * 0.05).astype(dt)
        w_q, s_q = mx.quantize(w_f, group_size=32, bits=8, mode="mxfp8")
        mx.eval(w_q, s_q)
        for t_tok in (0, 1, 4, 7, 15, 16, 17, 25):
            x = (mx.random.normal((g_cnt, t_tok, k_dim)) * 0.2).astype(dt)
            mx.eval(x)
            ref = (
                mx.quantized_matmul(
                    x, w_q, s_q, transpose=True, group_size=32, bits=8, mode="mxfp8"
                )
                .swapaxes(0, 1)
                .reshape(t_tok, g_cnt * n_dim)
            )
            got_nax = ops.dsv41_mxfp8_grouped_proj(x, w_q, s_q)
            mx.eval(ref, got_nax)
            assert got_nax.shape == (t_tok, g_cnt * n_dim)
            assert got_nax.dtype == dt

            ops.set_nax_enabled(False)
            try:
                got_fb = ops.dsv41_mxfp8_grouped_proj(x, w_q, s_q)
                mx.eval(got_fb)
            finally:
                ops.set_nax_enabled(True)
            assert got_fb.shape == (t_tok, g_cnt * n_dim)
            assert got_fb.dtype == dt

            if t_tok > 0:
                ref_f = ref.astype(mx.float32)
                max_diff_nax = float(
                    mx.max(mx.abs(ref_f - got_nax.astype(mx.float32))).item()
                )
                assert max_diff_nax <= 1.5e-2, (
                    f"NAX grouped_proj diff {max_diff_nax} dt={dt} T={t_tok}"
                )
                np.testing.assert_allclose(
                    np.asarray(got_nax.astype(mx.float32)),
                    np.asarray(ref_f),
                    atol=1.5e-2,
                    rtol=1.5e-2,
                )
                np.testing.assert_allclose(
                    np.asarray(got_fb.astype(mx.float32)),
                    np.asarray(ref_f),
                    atol=1.5e-2,
                    rtol=1.5e-2,
                )

    # 2. Verify dsv41_mxfp4_moe_gate_up_swiglu_tg256_k1024 (t_toks=7) is 0-ULP bit-exact
    # across n_valid = 1, 2, 3, 4 chunks vs generic tg256 on identical first 64 rows.
    e_cnt, top_k = 8, 4
    inds = mx.array(
        [
            [0, 1, 2, 3],
            [0, 1, 2, 4],
            [0, 1, 5, 6],
            [0, 3, 5, 7],
            [2, 4, 6, 7],
            [3, 4, 5, 6],
            [1, 3, 6, 7],
        ],
        dtype=mx.int32,
    )
    t_toks = int(inds.shape[0])
    assert t_toks == 7
    k_gu, n_fast, n_ref = 2048, 64, 66
    for dt in (mx.bfloat16, mx.float16):
        x = (mx.random.normal((t_toks, k_gu)) * 0.2).astype(dt)
        gate_w_f = (mx.random.normal((e_cnt, n_ref, k_gu)) * 0.1).astype(dt)
        up_w_f = (mx.random.normal((e_cnt, n_ref, k_gu)) * 0.1).astype(dt)
        gw_ref, gs_ref = mx.quantize(gate_w_f, group_size=32, bits=4, mode="mxfp4")
        uw_ref, us_ref = mx.quantize(up_w_f, group_size=32, bits=4, mode="mxfp4")
        gw_fast = mx.contiguous(gw_ref[:, :n_fast, :])
        gs_fast = mx.contiguous(gs_ref[:, :n_fast, :])
        uw_fast = mx.contiguous(uw_ref[:, :n_fast, :])
        us_fast = mx.contiguous(us_ref[:, :n_fast, :])
        ce_f, cp_f, _, ia_f = ops.dsv41_moe_group_routes_indirect(
            inds, e_cnt, (n_fast + 31) // 32, 1
        )
        ce_r, cp_r, _, ia_r = ops.dsv41_moe_group_routes_indirect(
            inds, e_cnt, (n_ref + 31) // 32, 1
        )
        mx.eval(
            x,
            gw_ref,
            gs_ref,
            uw_ref,
            us_ref,
            gw_fast,
            gs_fast,
            uw_fast,
            us_fast,
            ce_f,
            cp_f,
            ia_f,
            ce_r,
            cp_r,
            ia_r,
        )
        for lim in (10.0, 0.0):
            got_gu = ops.dsv41_mxfp4_moe_gate_up_swiglu(
                x, gw_fast, gs_fast, uw_fast, us_fast, ce_f, cp_f, top_k, lim, indirect_args=ia_f
            )
            ref_gu = ops.dsv41_mxfp4_moe_gate_up_swiglu(
                x, gw_ref, gs_ref, uw_ref, us_ref, ce_r, cp_r, top_k, lim, indirect_args=ia_r
            )
            mx.eval(got_gu, ref_gu)
            diff_gu = float(
                mx.max(
                    mx.abs(
                        got_gu.astype(mx.float32) - ref_gu[:, :n_fast].astype(mx.float32)
                    )
                )
            )
            assert diff_gu == 0.0, f"gate_up_tg256_k1024 bit mismatch dt={dt} lim={lim}: {diff_gu}"
            assert mx.array_equal(got_gu, ref_gu[:, :n_fast])


def test_wave37_nax_qmv_2d_and_fused_swiglu() -> None:
    ops = get_ops()
    assert bool(ops.nax_ready()), "Expected NAX kernel library to be active on M5 Ultra"
    mx.random.seed(3701)
    k_dim, n_dim = 256, 64

    # 1. Verify dsv41_mxfp8_qmv for wk in (4, 8), 2D and 3D inputs, bfloat16 & float16, NAX on & off.
    for dt in (mx.bfloat16, mx.float16):
        w_f = (mx.random.normal((n_dim, k_dim)) * 0.05).astype(dt)
        w_q, s_q = mx.quantize(w_f, group_size=32, bits=8, mode="mxfp8")
        mx.eval(w_q, s_q)
        for m_rows in (0, 1, 5, 7, 14, 16, 17, 20, 24, 30, 32, 35):
            x_2d = (mx.random.normal((m_rows, k_dim)) * 0.2).astype(dt)
            x_3d = x_2d[None, :, :]
            mx.eval(x_2d, x_3d)
            ref_2d = mx.quantized_matmul(
                x_2d, w_q, s_q, transpose=True, group_size=32, bits=8, mode="mxfp8"
            )
            ref_3d = ref_2d[None, :, :]
            mx.eval(ref_2d, ref_3d)

            for wk in (4, 8):
                got_2d = ops.dsv41_mxfp8_qmv(x_2d, w_q, s_q, wk)
                got_3d = ops.dsv41_mxfp8_qmv(x_3d, w_q, s_q, wk)
                mx.eval(got_2d, got_3d)
                assert got_2d.shape == (m_rows, n_dim) and got_2d.dtype == dt
                assert got_3d.shape == (1, m_rows, n_dim) and got_3d.dtype == dt

                ops.set_nax_enabled(False)
                try:
                    fb_2d = ops.dsv41_mxfp8_qmv(x_2d, w_q, s_q, wk)
                    fb_3d = ops.dsv41_mxfp8_qmv(x_3d, w_q, s_q, wk)
                    mx.eval(fb_2d, fb_3d)
                finally:
                    ops.set_nax_enabled(True)
                assert fb_2d.shape == (m_rows, n_dim) and fb_2d.dtype == dt
                assert fb_3d.shape == (1, m_rows, n_dim) and fb_3d.dtype == dt

                if m_rows > 0:
                    np.testing.assert_allclose(
                        np.asarray(got_2d.astype(mx.float32)),
                        np.asarray(ref_2d.astype(mx.float32)),
                        atol=1.5e-2,
                        rtol=1.5e-2,
                    )
                    np.testing.assert_allclose(
                        np.asarray(got_3d.astype(mx.float32)),
                        np.asarray(ref_3d.astype(mx.float32)),
                        atol=1.5e-2,
                        rtol=1.5e-2,
                    )
                    np.testing.assert_allclose(
                        np.asarray(fb_2d.astype(mx.float32)),
                        np.asarray(ref_2d.astype(mx.float32)),
                        atol=1.5e-2,
                        rtol=1.5e-2,
                    )
                    np.testing.assert_allclose(
                        np.asarray(fb_3d.astype(mx.float32)),
                        np.asarray(ref_3d.astype(mx.float32)),
                        atol=1.5e-2,
                        rtol=1.5e-2,
                    )

    # 2. Verify dsv41_mxfp8_swiglu_qmv against quantized_matmul + dsv41_swiglu_split.
    h_dim = 64
    for dt in (mx.bfloat16, mx.float16):
        w_f = (mx.random.normal((2 * h_dim, k_dim)) * 0.05).astype(dt)
        w_gu, s_gu = mx.quantize(w_f, group_size=32, bits=8, mode="mxfp8")
        mx.eval(w_gu, s_gu)
        for m_rows in (0, 1, 4, 7, 14, 17, 20, 24, 30, 32, 35):
            x = (mx.random.normal((m_rows, k_dim)) * 0.25).astype(dt)
            mx.eval(x)
            for lim in (7.0, 0.0):
                gu_ref = mx.quantized_matmul(
                    x, w_gu, s_gu, transpose=True, group_size=32, bits=8, mode="mxfp8"
                )
                ref = ops.dsv41_swiglu_split(gu_ref, lim)
                got = ops.dsv41_mxfp8_swiglu_qmv(x, w_gu, s_gu, lim)
                mx.eval(ref, got)
                assert got.shape == (m_rows, h_dim) and got.dtype == dt

                ops.set_nax_enabled(False)
                try:
                    fb = ops.dsv41_mxfp8_swiglu_qmv(x, w_gu, s_gu, lim)
                    mx.eval(fb)
                finally:
                    ops.set_nax_enabled(True)
                assert fb.shape == (m_rows, h_dim) and fb.dtype == dt

                if m_rows > 0:
                    np.testing.assert_allclose(
                        np.asarray(got.astype(mx.float32)),
                        np.asarray(ref.astype(mx.float32)),
                        atol=2e-2,
                        rtol=2e-2,
                    )
                    np.testing.assert_allclose(
                        np.asarray(fb.astype(mx.float32)),
                        np.asarray(ref.astype(mx.float32)),
                        atol=2e-2,
                        rtol=2e-2,
                    )

    # 3. Verify 0-ULP bit-exact dsv41_mxfp8_qmv(..., exact=True) across wk in (1, 2, 4).
    for dt in (mx.bfloat16, mx.float16):
        for n_ex, k_ex, wk_ex in (
            (5120, 1024, 4),
            (5120, 1152, 2),
            (1792, 5120, 4),
            (16384, 1280, 1),
        ):
            w_f = (mx.random.normal((n_ex, k_ex)) * 0.02).astype(dt)
            w_q, s_q = mx.quantize(w_f, group_size=32, bits=8, mode="mxfp8")
            mx.eval(w_q, s_q)
            for m_rows in (5, 7, 14, 20, 30):
                x_in = (mx.random.normal((m_rows, k_ex)) * 0.5).astype(dt)
                mx.eval(x_in)
                ref = mx.quantized_matmul(
                    x_in, w_q, s_q, transpose=True, group_size=32, bits=8, mode="mxfp8"
                )
                got_ex = ops.dsv41_mxfp8_qmv(x_in, w_q, s_q, wk_ex, True)
                mx.eval(ref, got_ex)
                diff_ex = float(
                    mx.max(
                        mx.abs(ref.astype(mx.float32) - got_ex.astype(mx.float32))
                    ).item()
                )
                assert diff_ex == 0.0, (
                    f"exact_qmv mismatch dt={dt} N={n_ex} K={k_ex} wk={wk_ex} M={m_rows}: {diff_ex}"
                )
                assert mx.array_equal(got_ex, ref)

                if (n_ex, k_ex) in ((5120, 1024), (5120, 1152)) and m_rows in (7, 14, 20):
                    ops.set_nax_enabled(False)
                    try:
                        fb_ex = ops.dsv41_mxfp8_qmv(x_in, w_q, s_q, wk_ex, True)
                        mx.eval(fb_ex)
                    finally:
                        ops.set_nax_enabled(True)
                    np.testing.assert_allclose(
                        np.asarray(fb_ex.astype(mx.float32)),
                        np.asarray(ref.astype(mx.float32)),
                        atol=2e-2,
                        rtol=2e-2,
                    )

    # 4. Verify 0-ULP bit-exact dsv41_mxfp8_swiglu_qmv(..., exact=True) at wk=4 on [2304, 5120].
    for dt in (mx.bfloat16, mx.float16):
        w_f = (mx.random.normal((2304, 5120)) * 0.02).astype(dt)
        w_gu, s_gu = mx.quantize(w_f, group_size=32, bits=8, mode="mxfp8")
        mx.eval(w_gu, s_gu)
        for m_rows in (5, 7, 14, 24, 30):
            x_in = (mx.random.normal((m_rows, 5120)) * 0.25).astype(dt)
            mx.eval(x_in)
            for lim in (7.0, 0.0):
                gu_ref = mx.quantized_matmul(
                    x_in, w_gu, s_gu, transpose=True, group_size=32, bits=8, mode="mxfp8"
                )
                ref = ops.dsv41_swiglu_split(gu_ref, lim)
                got = ops.dsv41_mxfp8_swiglu_qmv(x_in, w_gu, s_gu, lim, 4, True)
                mx.eval(ref, got)
                diff_sw = float(
                    mx.max(
                        mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))
                    ).item()
                )
                assert diff_sw == 0.0, (
                    f"exact_swiglu_qmv mismatch dt={dt} lim={lim} M={m_rows}: {diff_sw}"
                )
                assert mx.array_equal(got, ref)


def test_wave39_hybrid_bm4_nax_mxfp4_moe() -> None:
    ops = get_ops()
    assert bool(ops.nax_ready()), "Expected NAX kernel library to be active on M5 Ultra"

    mx.random.seed(3901)

    # 1. Mixed count_e in {0, 1, 4, 5, 8, 15, 16, 17, 20, 25} on TP=2 (K=5120, N=576)
    #    where inter_dim=576 tests down-proj K % 128 == 64 tail guarding,
    #    and edge shapes (total16==0, total4==0, unaligned N=131).
    routes = (
        [0] * 25
        + [1] * 20
        + [2] * 17
        + [3] * 16
        + [4] * 15
        + [5] * 8
        + [6] * 5
        + [7] * 4
        + [8] * 1
        + [9] * 1
    )
    assert len(routes) == 112  # 28 tokens * top_k=4 -> 112 pairs (11 experts total)
    inds_mixed = mx.array(routes, dtype=mx.int32).reshape(28, 4)
    inds_all_bm4 = mx.array(
        [[0, 1, 2, 3], [0, 1, 2, 4]], dtype=mx.int32
    )  # counts <= 2 -> total16 == 0
    inds_all_nax = mx.array(
        [[0, 1, 2, 3]] * 5, dtype=mx.int32
    )  # each count == 5 -> total4 == 0

    for label, k_in, n_inter, d_out, e_cnt, top_k, inds in (
        ("tp2_mixed", 5120, 576, 5120, 16, 4, inds_mixed),
        ("odd_down_out", 160, 160, 131, 12, 4, inds_mixed),
        ("all_bm4", 256, 64, 256, 8, 4, inds_all_bm4),
        ("all_nax", 256, 64, 256, 8, 4, inds_all_nax),
    ):
        for dt in (mx.bfloat16, mx.float16):
            t_toks = int(inds.shape[0])
            x = (mx.random.normal((t_toks, k_in)) * 0.15).astype(dt)
            gw_f = (mx.random.normal((e_cnt, n_inter, k_in)) * 0.04).astype(dt)
            uw_f = (mx.random.normal((e_cnt, n_inter, k_in)) * 0.04).astype(dt)
            dw_f = (mx.random.normal((e_cnt, d_out, n_inter)) * 0.04).astype(dt)
            gw, gs = mx.quantize(gw_f, group_size=32, bits=4, mode="mxfp4")
            uw, us = mx.quantize(uw_f, group_size=32, bits=4, mode="mxfp4")
            dw, ds = mx.quantize(dw_f, group_size=32, bits=4, mode="mxfp4")
            scores = mx.full((t_toks, top_k), 1.0 / top_k, dtype=mx.float32)

            ce_ref, cp_ref, p2o_ref, ia_ref = ops.dsv41_moe_group_routes_indirect(
                inds, e_cnt, (n_inter + 31) // 32, (d_out + 63) // 64
            )
            ce_hyb, cp_hyb, p2o_hyb, ia_hyb = ops.dsv41_moe_group_routes_indirect(
                inds,
                e_cnt,
                (n_inter + 31) // 32,
                (d_out + 63) // 64,
                nax_gu_tiles_x=(n_inter + 15) // 16,
                nax_dn_tiles_x=(d_out + 31) // 32,
                nax_min_routes=5,
            )
            mx.eval(
                x, gw, gs, uw, us, dw, ds, scores, ce_ref, cp_ref, p2o_ref, ia_ref,
                ce_hyb, cp_hyb, p2o_hyb, ia_hyb,
            )
            assert ia_ref.shape == (6,)
            assert ia_hyb.shape == (12,)

            for lim in (10.0, 0.0):
                inter_ref = ops.dsv41_mxfp4_moe_gate_up_swiglu(
                    x, gw, gs, uw, us, ce_ref, cp_ref, top_k, lim, indirect_args=ia_ref
                )
                inter_hyb = ops.dsv41_mxfp4_moe_gate_up_swiglu(
                    x, gw, gs, uw, us, ce_hyb, cp_hyb, top_k, lim, indirect_args=ia_hyb
                )
                dn_ref = ops.dsv41_mxfp4_moe_down(
                    inter_ref, dw, ds, ce_ref, cp_ref, indirect_args=ia_ref, kernel_threads=256
                )
                dn_hyb = ops.dsv41_mxfp4_moe_down(
                    inter_hyb, dw, ds, ce_hyb, cp_hyb, indirect_args=ia_hyb, kernel_threads=256
                )
                out_ref = ops.dsv41_moe_combine(dn_ref, scores, p2o_ref)
                out_hyb = ops.dsv41_moe_combine(dn_hyb, scores, p2o_hyb)
                mx.eval(inter_ref, inter_hyb, out_ref, out_hyb)
                np.testing.assert_allclose(
                    np.asarray(inter_hyb.astype(mx.float32)),
                    np.asarray(inter_ref.astype(mx.float32)),
                    atol=5e-2,
                    rtol=3e-2,
                    err_msg=f"gate_up {label} dt={dt} lim={lim}",
                )
                np.testing.assert_allclose(
                    np.asarray(out_hyb.astype(mx.float32)),
                    np.asarray(out_ref.astype(mx.float32)),
                    atol=8e-2,
                    rtol=3e-2,
                    err_msg=f"down {label} dt={dt} lim={lim}",
                )

    # 1b. Odd gate_up output width (N=131) on NAX-16 mixed chunks.
    for dt in (mx.bfloat16, mx.float16):
        t_toks = int(inds_mixed.shape[0])
        x_o = (mx.random.normal((t_toks, 160)) * 0.15).astype(dt)
        gw_o, gs_o = mx.quantize(
            (mx.random.normal((12, 131, 160)) * 0.04).astype(dt),
            group_size=32, bits=4, mode="mxfp4",
        )
        uw_o, us_o = mx.quantize(
            (mx.random.normal((12, 131, 160)) * 0.04).astype(dt),
            group_size=32, bits=4, mode="mxfp4",
        )
        ce_or, cp_or, _, ia_or = ops.dsv41_moe_group_routes_indirect(inds_mixed, 12, (131 + 31) // 32, 1)
        ce_oh, cp_oh, _, ia_oh = ops.dsv41_moe_group_routes_indirect(
            inds_mixed, 12, (131 + 31) // 32, 1,
            nax_gu_tiles_x=(131 + 15) // 16, nax_dn_tiles_x=5, nax_min_routes=5,
        )
        g_or = ops.dsv41_mxfp4_moe_gate_up_swiglu(x_o, gw_o, gs_o, uw_o, us_o, ce_or, cp_or, 4, 10.0, indirect_args=ia_or)
        g_oh = ops.dsv41_mxfp4_moe_gate_up_swiglu(x_o, gw_o, gs_o, uw_o, us_o, ce_oh, cp_oh, 4, 10.0, indirect_args=ia_oh)
        mx.eval(g_or, g_oh)
        np.testing.assert_allclose(
            np.asarray(g_oh.astype(mx.float32)),
            np.asarray(g_or.astype(mx.float32)),
            atol=5e-2, rtol=3e-2, err_msg=f"odd_gu_out dt={dt}",
        )

    # 2. Verify dsv41_router_topk_group_fast vs dsv41_moe_group_routes_indirect with NAX enabled.
    for e_cnt, top_k in ((384, 6), (128, 3)):
        x_r = (mx.random.normal((6, 5120)) * 0.2).astype(mx.bfloat16)
        w_r = (mx.random.normal((e_cnt, 5120)) * 0.05).astype(mx.bfloat16)
        b_r = (mx.random.normal((e_cnt,)) * 0.02).astype(mx.float32)
        chosen, w_exp = ops.dsv41_router_gate_topk(
            x_r, w_r, b_r, top_k=top_k, score_func=0, gate_temp=1.0, norm_topk_prob=True, route_scale=2.5
        )
        r_ce, r_cp, r_p2o, r_ia = ops.dsv41_moe_group_routes_indirect(
            chosen, e_cnt, 18, 80, nax_gu_tiles_x=36, nax_dn_tiles_x=160, nax_min_routes=5
        )
        gw, g_ce, g_cp, g_p2o, g_ia = ops.dsv41_router_gate_topk_grouped(
            x_r, w_r, b_r, 18, 80, top_k=top_k, score_func=0, gate_temp=1.0,
            norm_topk_prob=True, route_scale=2.5, nax_gu_tiles_x=36, nax_dn_tiles_x=160,
            nax_min_routes=5,
        )
        mx.eval(w_exp, r_ce, r_cp, r_p2o, r_ia, gw, g_ce, g_cp, g_p2o, g_ia)
        assert np.array_equal(np.asarray(gw), np.asarray(w_exp))
        assert np.array_equal(np.asarray(g_ce), np.asarray(r_ce))
        assert np.array_equal(np.asarray(g_cp), np.asarray(r_cp))
        assert np.array_equal(np.asarray(g_p2o), np.asarray(r_p2o))
        assert np.array_equal(np.asarray(g_ia), np.asarray(r_ia))


def test_wave40_indexer_bm3_fused_select_and_block_table_cache() -> None:
    from vllm_metal.attention.runtime.dsv41 import (
        FULL_ENTRY_BYTES,
        WINDOW_SLOT_BYTES,
        _build_padded_block_table_cached,
    )

    ops = get_ops()
    mx.random.seed(4001)

    # 1. BM=3 dsv41_paged_indexer_scores vs single-token oracle + block_size=64 full cache (32 entries/block).
    block_size = 64
    ratio = 2
    entries_per_block = block_size // ratio  # 32
    max_entries = 195  # spans 7 blocks of 32 entries
    num_phys_blocks = 20
    bt_np = np.array(
        [
            [3, 1, 7, 11, 5, 13, 2, 0],
            [9, 4, 14, 0, 18, 6, 10, 0],
        ],
        dtype=np.int32,
    )
    bt = mx.array(bt_np, dtype=mx.int32)
    ckv = (mx.random.normal((max_entries * 2, 512)) * 0.2).astype(mx.bfloat16)
    ik = (mx.random.normal((max_entries * 2, 128)) * 0.2).astype(mx.bfloat16)
    # Build contiguous entry_slots across both requests ([0..max_entries-1] into req 0 and req 1)
    slots_r0 = np.array(
        [bt_np[0, e // entries_per_block] * entries_per_block + (e % entries_per_block) for e in range(max_entries)],
        dtype=np.int32,
    )
    slots_r1 = np.array(
        [bt_np[1, e // entries_per_block] * entries_per_block + (e % entries_per_block) for e in range(max_entries)],
        dtype=np.int32,
    )
    full_cache = mx.zeros((num_phys_blocks, block_size, FULL_ENTRY_BYTES // ratio), dtype=mx.uint8)
    full_cache = ops.dsv41_write_full_cache(ckv[:max_entries], ik[:max_entries], full_cache, mx.array(slots_r0, dtype=mx.int32))
    full_cache = ops.dsv41_write_full_cache(ckv[max_entries:], ik[max_entries:], full_cache, mx.array(slots_r1, dtype=mx.int32))
    mx.eval(full_cache)

    for dt in (mx.bfloat16, mx.float16):
        # Same-req T=6 and T=7, plus mixed-req T=5
        for req_list, pos_list in (
            ([0] * 7, [150, 152, 154, 156, 300, 380, 388]),
            ([0, 0, 1, 1, 0], [180, 380, 120, 389, 240]),
        ):
            t_tok = len(req_list)
            q_bm3 = (mx.random.normal((t_tok, 32, 128)) * 0.25).astype(dt)
            w_bm3 = (mx.random.normal((t_tok, 32)) * 0.1).astype(mx.float32)
            req_mx = mx.array(req_list, dtype=mx.int32)
            pos_mx = mx.array(pos_list, dtype=mx.int32)
            got = ops.dsv41_paged_indexer_scores(
                q_bm3, w_bm3, full_cache, bt, req_mx, pos_mx, ratio, max_entries
            )
            refs = [
                ops.dsv41_paged_indexer_scores(
                    q_bm3[i : i + 1],
                    w_bm3[i : i + 1],
                    full_cache,
                    bt,
                    req_mx[i : i + 1],
                    pos_mx[i : i + 1],
                    ratio,
                    max_entries,
                )
                for i in range(t_tok)
            ]
            ref = mx.concatenate(refs, axis=0)
            mx.eval(got, ref)
            # Finite entries match 0-ULP or within fp32 fma rounding; -inf masks must match identically.
            g_np = np.asarray(got)
            r_np = np.asarray(ref)
            assert np.array_equal(np.isinf(g_np), np.isinf(r_np))
            fin = np.isfinite(r_np)
            np.testing.assert_allclose(g_np[fin], r_np[fin], atol=1e-4, rtol=1e-4)

    # 2. dsv41_indexer_topk_sorted: N<=2048 w/ entries, N=17500, N=70500, <k valid, vis=0, massive ties.
    def _topk_oracle(sc_row: np.ndarray, ent_row: np.ndarray | None, vis: int, k: int) -> np.ndarray:
        ids = np.arange(sc_row.shape[0], dtype=np.int32) if ent_row is None else ent_row
        valid = (ids >= 0) & (ids < vis) & np.isfinite(sc_row)
        # Check infs separately: +inf is valid if finite/nan mask is handled carefully:
        valid = (ids >= 0) & (ids < vis) & (~np.isnan(sc_row)) & (sc_row > -np.inf)
        idx_v = np.nonzero(valid)[0]
        if idx_v.size == 0:
            return np.full((k,), -1, dtype=np.int32)
        if idx_v.size <= k:
            picked = np.sort(ids[idx_v])
            out = np.full((k,), -1, dtype=np.int32)
            out[: picked.size] = picked
            return out
        # Exact tie-break by lowest col index when float scores tie cleanly:
        order = np.lexsort((idx_v, -sc_row[idx_v]))[:k]
        return np.sort(ids[idx_v[order]]).astype(np.int32)

    rng = np.random.default_rng(4002)
    # 2a. Sparse entries N=2048
    sc_s = rng.standard_normal((3, 2048)).astype(np.float32)
    ent_s = np.tile(np.arange(2048, dtype=np.int32) * 3, (3, 1))
    ent_s[1, 100:500] = -1
    sc_s[2, ::5] = np.nan
    sc_s[0, 10] = np.inf
    qpos_s = mx.array([4000, 12000, 0], dtype=mx.int32)  # vis=2000, 6000, 0
    got_s = ops.dsv41_indexer_topk_sorted(
        mx.array(sc_s), qpos_s, ratio, 512, entries=mx.array(ent_s, dtype=mx.int32)
    )
    mx.eval(got_s)
    for row_i, vis_i in enumerate((2000, 6000, 0)):
        exp_i = _topk_oracle(sc_s[row_i], ent_s[row_i], vis_i, 512)
        assert np.array_equal(np.asarray(got_s[row_i]), exp_i)

    # 2b. Large dense N=17500 & 70500 + massive exact ties + vis<k
    for n_dense in (17500, 70500):
        sc_d = rng.standard_normal((4, n_dense)).astype(np.float32)
        sc_d[1, :] = 0.25  # all equal ties!
        sc_d[2, :200] = np.float32(2.0)
        sc_d[2, 200:2000] = np.float32(0.5)  # 1800 exact ties competing for 312 remaining slots!
        sc_d[2, 2000:] = np.float32(-2.0)
        qpos_d = mx.array([n_dense * 2 - 10, 400, 20000, n_dense * 2], dtype=mx.int32)
        got_d = ops.dsv41_indexer_topk_sorted(mx.array(sc_d), qpos_d, ratio, 512)
        mx.eval(got_d)
        for row_i, qp in enumerate((n_dense * 2 - 10, 400, 20000, n_dense * 2)):
            vis_i = (qp + 1) // ratio
            exp_i = _topk_oracle(sc_d[row_i], None, vis_i, 512)
            assert np.array_equal(np.asarray(got_d[row_i]), exp_i), f"mismatch n={n_dense} row={row_i}"

    # 3. dsv41_indexer_cand_blocks_sorted: both num_blocks<=4096 and >4096
    for max_e, qp_vals in ((17500, [34999, 100, 0]), (135000, [269900, 40000, 32])):
        t_b = len(qp_vals)
        sc_cb = rng.standard_normal((t_b, max_e)).astype(np.float32)
        sc_cb[1, 32:96] = -np.inf  # unreachable block
        qp_mx = mx.array(qp_vals, dtype=mx.int32)
        got_cb = ops.dsv41_indexer_cand_blocks_sorted(mx.array(sc_cb), qp_mx, ratio, 32, 64)
        mx.eval(got_cb)
        for r_i, qp in enumerate(qp_vals):
            vis_i = (qp + 1) // ratio
            nblks = (max_e + 31) // 32
            pad = (-max_e) % 32
            row_p = np.pad(sc_cb[r_i], (0, pad), constant_values=-np.inf) if pad else sc_cb[r_i]
            # Mask entries >= vis_i to -inf before block max
            idx_e = np.arange(row_p.size)
            row_p = np.where(idx_e < vis_i, row_p, -np.inf)
            b_sc = row_p.reshape(nblks, 32).max(axis=-1)
            if vis_i > 0:
                b_sc[(vis_i - 1) // 32] = np.inf
            exp_cb = _topk_oracle(b_sc, None, nblks, 64)
            assert np.array_equal(np.asarray(got_cb[r_i]), exp_cb), f"cand_blk mismatch max_e={max_e} row={r_i}"

    # 4. _build_padded_block_table_cached state machine (steady hit, +1 in-place append, grow, shrink, reorder)
    cache: dict[Any, Any] = {}
    t_orig = [[10, 11], [20, 21, 22]]
    a0 = _build_padded_block_table_cached(cache, 0, t_orig)
    a1 = _build_padded_block_table_cached(cache, 0, [[10, 11], [20, 21, 22]])
    assert a0 is a1
    # Mutate caller list in-place before next step -> must NOT fool cache!
    t_orig[0].append(12)
    a2 = _build_padded_block_table_cached(cache, 0, t_orig)
    assert a2 is not a0
    mx.eval(a2)
    assert np.array_equal(np.asarray(a2), np.array([[10, 11, 12], [20, 21, 22]], dtype=np.int32))
    # Grow past initial +64 cols
    t_big = [list(range(80)), list(range(10, 95))]
    a3 = _build_padded_block_table_cached(cache, 0, t_big)
    mx.eval(a3)
    assert a3.shape == (2, 85)
    assert np.array_equal(np.asarray(a3[0, :80]), np.arange(80, dtype=np.int32))
    assert np.array_equal(np.asarray(a3[1, :85]), np.arange(10, 95, dtype=np.int32))
    # Shrink / reorder
    a4 = _build_padded_block_table_cached(cache, 0, [[99]])
    mx.eval(a4)
    assert np.array_equal(np.asarray(a4), np.array([[99]], dtype=np.int32))

    # 5. block_size=64 window + full hybrid sparse MLA round-trip
    w_cache = mx.zeros((num_phys_blocks, block_size, WINDOW_SLOT_BYTES), dtype=mx.uint8)
    k_win = (mx.random.normal((max_entries * 2, 512)) * 0.1).astype(mx.bfloat16)
    win_slots = np.array(
        [bt_np[0, pos // block_size] * block_size + (pos % block_size) for pos in range(66)],
        dtype=np.int32,
    )
    w_cache = ops.dsv41_write_window_cache(k_win[:66], w_cache, mx.array(win_slots, dtype=mx.int32))
    q_mla = (mx.random.normal((1, 16, 512)) * 0.1).astype(mx.bfloat16)
    sinks = mx.ones((16,), dtype=mx.float32) * 0.01
    topk_mla = mx.arange(64, dtype=mx.int32)[None, :]
    out_mla = ops.dsv41_paged_sparse_mla(
        q_mla, sinks, w_cache, bt[:1], mx.array([0], dtype=mx.int32), mx.array([65], dtype=mx.int32),
        128, 512 ** -0.5, full_cache=full_cache, full_block_tables=bt[:1], topk_indices=topk_mla, heads_per_tg=4,
    )
    mx.eval(out_mla)
    assert out_mla.shape == (1, 16, 512) and bool(mx.all(mx.isfinite(out_mla)).item())


def test_wave41_hc_fused_bf16_guard_and_exact_wk_selection() -> None:
    import mlx.nn as nn

    from vllm_metal.attention.runtime.dsv41 import _mxfp8_exact_splitk_wk

    ops = get_ops()
    mx.random.seed(4101)

    # 1. Multi-token (t_toks=3) dsv41_hc_fused must cast bfloat16 fn -> float32 (part1 reads float*).
    t_tok, h_dim = 3, 256
    streams = (mx.random.normal((1, t_tok, 4, h_dim)) * 0.3).astype(mx.bfloat16)
    pre_in = mx.ones((1, t_tok, 4), dtype=mx.float32) * 0.25
    fn_f32 = (mx.random.normal((24, 4 * h_dim)) * 0.05).astype(mx.float32)
    fn_bf16 = fn_f32.astype(mx.bfloat16)
    fn_ref = fn_bf16.astype(mx.float32)
    scale = mx.ones((3,), dtype=mx.float32) * 0.5
    base = (mx.random.normal((24,)) * 0.1).astype(mx.float32)
    ln_w = mx.ones((h_dim,), dtype=mx.bfloat16)
    mx.eval(streams, pre_in, fn_bf16, fn_ref, scale, base, ln_w)

    out_ref = ops.dsv41_hc_fused(streams, pre_in, fn_ref, scale, base, ln_w, hc_eps=1e-6, norm_eps=1e-6, iters=20)
    out_got = ops.dsv41_hc_fused(streams, pre_in, fn_bf16, scale, base, ln_w, hc_eps=1e-6, norm_eps=1e-6, iters=20)
    mx.eval(*out_ref, *out_got)
    for idx, (a_got, a_ref) in enumerate(zip(out_got, out_ref)):
        assert mx.array_equal(a_got, a_ref), f"dsv41_hc_fused mismatch output {idx} for t_toks={t_tok} bf16 fn"

    # 2. _mxfp8_exact_splitk_wk covers wk in {1, 2, 4} for TP=2 projections.
    for in_k, out_n, exp_wk in (
        (1280, 18432, 1),
        (1152, 5120, 2),
        (5120, 2304, 4),
        (5120, 4096, 4),
    ):
        ql = nn.QuantizedLinear(in_k, out_n, bias=False, group_size=32, bits=8, mode="mxfp8")
        assert _mxfp8_exact_splitk_wk(ql) == exp_wk, f"unexpected exact wk for ({in_k}, {out_n})"
