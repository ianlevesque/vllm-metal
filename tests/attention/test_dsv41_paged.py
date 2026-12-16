# SPDX-License-Identifier: Apache-2.0
"""Paged KV, compression, Engram, spec-verify rollback, and VLM checks for DeepSeek-V4.1."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
import torch
from mlx.utils import tree_flatten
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
