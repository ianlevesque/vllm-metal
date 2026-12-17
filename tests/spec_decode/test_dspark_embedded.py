# SPDX-License-Identifier: Apache-2.0
"""Tests for embedded DSpark proposer, MXFP8 unpack, and stochastic verification."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.deepseek_v41 import Model
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)

from tests.attention.test_dsv41_paged import (
    _alloc_tables,
    _init_weights,
    _make_tiny_args,
)
from tests.stub_runner import _grouping_config
from vllm_metal.attention.context import clear_context, prepare_grouped
from vllm_metal.attention.runtime.dsv41 import DSV41PagedAttentionRuntime, DSV41Plan
from vllm_metal.metal import get_ops
from vllm_metal.v1.spec_decode.dspark_embedded import (
    DSV41AuxCapture,
    DSparkEmbeddedProposer,
    _CopyDrafter,
    _unpack_mxfp8_rows,
)
from vllm_metal.v1.spec_decode.proposer import ProposeContext
from vllm_metal.v1.spec_decode.runtime import (
    PagedDecodeSegment,
    SpeculativeDecodeController,
)


def _req_state(
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int | None = None,
    generated_tokens: int = 1,
    max_tokens: int | None = 64,
    token_ids: list[int] | None = None,
    block_ids: tuple[tuple[int, ...], ...] = (),
):
    sp = SamplingParams(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
    )
    gen = None
    if seed is not None:
        import torch

        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
    return SimpleNamespace(
        sampling_params=sp,
        generator=gen,
        generated_tokens=generated_tokens,
        token_ids=list(token_ids or [1]),
        block_ids=block_ids,
    )


class TestStochasticSpeculativeVerification:
    def test_greedy_controller_still_rejects_random_when_disabled(self) -> None:
        seg = PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7),
            start_row=0,
            num_query_tokens=2,
            draft_token_ids=(7,),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        ctrl = SpeculativeDecodeController(allow_stochastic=False)
        assert not ctrl.can_draft_greedy(
            "r0", _req_state(temperature=1.0, top_p=0.95), [1]
        )
        with pytest.raises(NotImplementedError, match="greedy sampling"):
            ctrl.verify_greedy(_logits_from_probs([[0.9, 0.1], [0.5, 0.5]]), [("r0", _req_state(temperature=1.0))], (seg,))

        stochastic_ctrl = SpeculativeDecodeController(allow_stochastic=True)
        assert stochastic_ctrl.can_draft_greedy(
            "r0", _req_state(temperature=1.0, top_p=0.95), [1]
        )

    def test_stochastic_verification_preserves_target_distribution(self) -> None:
        # 2-token categorical over tokens 0, 1, 2 with target probs [0.2, 0.5, 0.3],
        # deterministic draft d0 = 1 (p(1) = 0.5). Residual when rejected assigns
        # P(0) = 0.2/0.5 = 0.4, P(2) = 0.3/0.5 = 0.6. Combined marginal P(x) must
        # match [0.2, 0.5, 0.3].
        target_p = mx.array([0.2, 0.5, 0.3, 0.0], dtype=mx.float32)
        logits_row = mx.log(mx.maximum(target_p, 1e-9))
        # Bonus row favors token 3 deterministically.
        bonus_logits = mx.array([-30.0, -30.0, -30.0, 0.0], dtype=mx.float32)
        logits = mx.stack([logits_row, bonus_logits], axis=0)[None]
        seg = PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(0, 1),
            start_row=0,
            num_query_tokens=2,
            draft_token_ids=(1,),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        ctrl = SpeculativeDecodeController(allow_stochastic=True)
        counts = [0, 0, 0]
        state = _req_state(temperature=1.0, top_p=1.0, seed=12345)
        n_trials = 600
        for _ in range(n_trials):
            res = ctrl.verify_greedy(logits, [("r0", state)], (seg,))
            counts[res[0][0]] += 1
        emp = np.array(counts, dtype=np.float64) / n_trials
        np.testing.assert_allclose(emp, [0.2, 0.5, 0.3], atol=0.06)

    def test_block_verification_k3_preserves_target_distribution(self) -> None:
        # Three draft tokens (1, 2, 0) over a 4-token vocabulary across K=3 steps.
        p0 = [0.15, 0.55, 0.20, 0.10]  # target prob of draft 1 is 0.55
        p1 = [0.25, 0.15, 0.45, 0.15]  # target prob of draft 2 is 0.45
        p2 = [0.60, 0.10, 0.20, 0.10]  # target prob of draft 0 is 0.60
        p3 = [0.25, 0.25, 0.25, 0.25]  # bonus distribution if all 3 accepted
        logits = _logits_from_probs([p0, p1, p2, p3])
        seg = PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(9, 1, 2, 0),
            start_row=0,
            num_query_tokens=4,
            draft_token_ids=(1, 2, 0),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        ctrl = SpeculativeDecodeController(
            allow_stochastic=True, use_block_verification=True
        )
        step0_counts = np.zeros(4, dtype=np.float64)
        joint_12_bonus = np.zeros(4, dtype=np.float64)
        state = _req_state(temperature=1.0, top_p=1.0, seed=9876)
        n_trials = 2400
        for _ in range(n_trials):
            res = ctrl.verify_greedy(logits, [("r0", state)], (seg,))[0]
            step0_counts[res[0]] += 1.0
            if len(res) == 4 and res[:3] == [1, 2, 0]:
                joint_12_bonus[res[3]] += 1.0
        np.testing.assert_allclose(step0_counts / n_trials, p0, atol=0.04)
        expected_all3 = 0.55 * 0.45 * 0.60 * np.array(p3)
        np.testing.assert_allclose(joint_12_bonus / n_trials, expected_all3, atol=0.025)


def _logits_from_probs(rows: list[list[float]]) -> mx.array:
    arr = mx.array(rows, dtype=mx.float32)
    return mx.log(mx.maximum(arr, 1e-9))[None]


class TestDSparkEmbeddedProposer:
    def test_mxfp8_write_and_unpack_roundtrip(self) -> None:
        ops = get_ops()
        cache = mx.zeros((2, 16, 528), dtype=mx.uint8)
        mx.random.seed(5)
        kv = (mx.random.normal((4, 512)) * 1.5).astype(mx.bfloat16)
        slots = mx.array([0, 3, 17, 30], dtype=mx.int32)
        updated = ops.dsv41_write_window_cache(kv, cache, slots)
        mx.eval(updated)

        gathered = mx.stack(
            [updated[0, 0], updated[0, 3], updated[1, 1], updated[1, 14]], axis=0
        )
        unpacked = _unpack_mxfp8_rows(gathered, mx.bfloat16)
        mx.eval(unpacked)
        np.testing.assert_allclose(
            np.asarray(unpacked.astype(mx.float32)),
            np.asarray(kv.astype(mx.float32)),
            rtol=0.15,
            atol=0.15,
        )

    def test_dspark_embedded_capture_ingest_and_propose_batch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_DSPARK_TAU", "0.0")
        args = _make_tiny_args(with_mtp=True)
        model = Model(args)
        _init_weights(model, seed=41)

        plan = DSV41Plan.from_config(model.args)
        ctrl = SpeculativeDecodeController()
        spec = SimpleNamespace(
            method="dspark",
            num_speculative_tokens=3,
            enable_adaptive_verification=False,
            draft_sample_method="greedy",
            rejection_sample_method="standard",
        )
        stub_runner = SimpleNamespace(
            vllm_config=SimpleNamespace(
                speculative_config=spec,
                cache_config=SimpleNamespace(enable_prefix_caching=True),
            ),
            model_config=SimpleNamespace(max_model_len=512, dtype="bfloat16"),
            kv_cache_dtype=mx.bfloat16,
            _forward_model=model,
            _spec_decode_controller=ctrl,
        )
        proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
        assert ctrl.allow_stochastic is True

        specs = plan.cache_layer_configs(16)
        specs.update(proposer.kv_layer_configs(16))
        cfg = _grouping_config(16, 512)
        groups = get_kv_cache_groups(cfg, specs)
        kv_cfg = get_kv_cache_config_from_groups(cfg, groups, num_blocks=256)
        kv_cfg.kv_cache_layout = "LBNHC"

        runtime = DSV41PagedAttentionRuntime(plan, mx.bfloat16)
        runtime.initialize_from_config(kv_cfg)
        runtime.patch_model(model)
        proposer.bind_dsv41_cache(
            runtime.storage, kv_cache_config=kv_cfg, max_model_len=512
        )
        capture = proposer.target_capture(model)
        assert isinstance(capture, DSV41AuxCapture)

        # Prefill 2 requests of DIFFERENT lengths (heterogeneous batch drafting).
        prompt0 = [5, 9, 13, 17, 21]
        prompt1 = [6, 10, 14]
        bt0 = _alloc_tables(runtime, 0, 32)
        bt1 = _alloc_tables(runtime, 64, 32)
        st0 = _req_state(token_ids=prompt0 + [30], block_ids=tuple(tuple(g) for g in bt0))
        st1 = _req_state(token_ids=prompt1 + [31], block_ids=tuple(tuple(g) for g in bt1))
        prefill_reqs = [
            SimpleNamespace(req_id="r0", token_ids=prompt0, block_ids=bt0, start_pos=0),
            SimpleNamespace(req_id="r1", token_ids=prompt1, block_ids=bt1, start_pos=0),
        ]

        prepare_grouped(
            [],
            [(bt0, len(prompt0), 0), (bt1, len(prompt1), 0)],
            runtime.kv_group_block_sizes(),
        )
        try:
            runtime.populate_step_context(req_ids=["r0", "r1"], ctx=runtime.context)
            _, aux = capture.run(
                model, mx.array([prompt0 + prompt1], dtype=mx.int32)
            )
            out = list(aux) + list(runtime.storage.buffers)
            mx.eval(*out)
        finally:
            clear_context()

        drafts = proposer.propose(
            ProposeContext(
                target_hidden_states=None,
                target_aux_hidden_states=aux,
                decode_reqs=(),
                decode_segments=(),
                decode_token_ids=(),
                prefill_reqs=prefill_reqs,  # type: ignore[arg-type]
                prefill_token_ids=[30, 31],
                prefill_result_modes=["final", "final"],
                request_states={"r0": st0, "r1": st1},  # type: ignore[dict-item]
                cu_seqlens=[0, len(prompt0), len(prompt0) + len(prompt1)],
                num_decode_segments=0,
                num_speculative_tokens=3,
                finished_req_ids=set(),
            )
        )
        assert drafts is not None
        assert drafts.req_ids == ["r0", "r1"]
        assert len(drafts.draft_token_ids[0]) == 3
        assert len(drafts.draft_token_ids[1]) == 3

    def test_dspark_profile_warmup_runs_before_kv_binding(self) -> None:
        args = _make_tiny_args(with_mtp=True)
        model = Model(args)
        _init_weights(model, seed=43)

        ctrl = SpeculativeDecodeController()
        spec = SimpleNamespace(
            method="dspark",
            num_speculative_tokens=3,
            enable_adaptive_verification=False,
            draft_sample_method="greedy",
            rejection_sample_method="standard",
        )
        stub_runner = SimpleNamespace(
            vllm_config=SimpleNamespace(
                speculative_config=spec,
                cache_config=SimpleNamespace(enable_prefix_caching=False),
            ),
            model_config=SimpleNamespace(max_model_len=512, dtype="bfloat16"),
            scheduler_config=SimpleNamespace(max_num_seqs=4),
            kv_cache_dtype=mx.bfloat16,
            _forward_model=model,
            _spec_decode_controller=ctrl,
        )
        proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
        assert proposer.mtp_views is None
        proposer.profile_warmup(stub_runner, mx.zeros((1, 16), dtype=mx.int32))  # type: ignore[arg-type]

    def test_dspark_survival_product_pruning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        args = _make_tiny_args(with_mtp=True)
        model = Model(args)
        _init_weights(model, seed=47)
        plan = DSV41Plan.from_config(args)
        ctrl = SpeculativeDecodeController()
        spec = SimpleNamespace(
            method="dspark",
            num_speculative_tokens=4,
            enable_adaptive_verification=False,
            draft_sample_method="greedy",
            rejection_sample_method="standard",
        )
        stub_runner = SimpleNamespace(
            vllm_config=SimpleNamespace(
                speculative_config=spec,
                cache_config=SimpleNamespace(enable_prefix_caching=False),
            ),
            model_config=SimpleNamespace(max_model_len=512, dtype="bfloat16"),
            kv_cache_dtype=mx.bfloat16,
            _forward_model=model,
            _spec_decode_controller=ctrl,
        )
        proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
        specs = plan.cache_layer_configs(16)
        specs.update(proposer.kv_layer_configs(16))
        cfg = _grouping_config(16, 512)
        groups = get_kv_cache_groups(cfg, specs)
        kv_cfg = get_kv_cache_config_from_groups(cfg, groups, num_blocks=128)
        kv_cfg.kv_cache_layout = "LBNHC"
        runtime = DSV41PagedAttentionRuntime(plan, mx.bfloat16)
        runtime.initialize_from_config(kv_cfg)
        runtime.patch_model(model)
        proposer.bind_dsv41_cache(
            runtime.storage, kv_cache_config=kv_cfg, max_model_len=512
        )

        # Mock _run_draft so survival products are exact:
        # 0.8 -> 0.8 (keep 1), *0.5=0.4 (keep 2), *0.5=0.2 (keep 3), *0.5=0.1 < 0.12 (stop at 3).
        conf = mx.array(
            [[np.log(0.8 / 0.2), np.log(0.5 / 0.5), np.log(0.5 / 0.5), np.log(0.5 / 0.5)]],
            dtype=mx.float32,
        )
        toks = mx.array([[10, 11, 12, 13]], dtype=mx.int32)
        monkeypatch.setattr(proposer, "_run_draft", lambda *a, **k: (toks, conf))
        proposer._valid_ends["r0"] = 1

        bt = _alloc_tables(runtime, 0, 32)
        st = _req_state(
            token_ids=[5, 6],
            block_ids=tuple(tuple(g) for g in bt),
        )
        ctx = ProposeContext(
            target_hidden_states=None,
            target_aux_hidden_states=(),
            decode_reqs=[("r0", st)],  # type: ignore[list-item]
            decode_segments=(),
            decode_token_ids=(),
            prefill_reqs=(),
            prefill_token_ids=(),
            prefill_result_modes=(),
            request_states={"r0": st},  # type: ignore[dict-item]
            cu_seqlens=[0, 2],
            num_decode_segments=0,
            num_speculative_tokens=4,
            finished_req_ids=set(),
        )
        monkeypatch.setattr(
            proposer,
            "_ingest_committed",
            lambda _ctx: None,
        )
        monkeypatch.setattr(
            proposer.controller,
            "draft_eligible_requests",
            lambda *a, **k: [("r0", st)],
        )
        monkeypatch.setenv("VLLM_METAL_DSPARK_TAU", "0.12")
        out = proposer.propose(ctx)
        assert out is not None
        assert out.draft_token_ids == [[10, 11, 12]]

        monkeypatch.setenv("VLLM_METAL_DSPARK_TAU", "1.0")
        assert proposer.propose(ctx) is None

    def test_dspark_ced_empty_aux_and_trailing_window_ingest(self) -> None:
        args = _make_tiny_args(with_mtp=True)
        args.sliding_window = 4
        model = Model(args)
        _init_weights(model, seed=59)
        plan = DSV41Plan.from_config(args)
        ctrl = SpeculativeDecodeController()
        spec = SimpleNamespace(
            method="dspark",
            num_speculative_tokens=3,
            enable_adaptive_verification=False,
            draft_sample_method="greedy",
            rejection_sample_method="standard",
        )
        stub_runner = SimpleNamespace(
            vllm_config=SimpleNamespace(
                speculative_config=spec,
                cache_config=SimpleNamespace(enable_prefix_caching=True),
            ),
            model_config=SimpleNamespace(max_model_len=512, dtype="bfloat16"),
            kv_cache_dtype=mx.bfloat16,
            _forward_model=model,
            _spec_decode_controller=ctrl,
        )
        proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
        specs = plan.cache_layer_configs(16)
        specs.update(proposer.kv_layer_configs(16))
        cfg = _grouping_config(16, 512)
        groups = get_kv_cache_groups(cfg, specs)
        kv_cfg = get_kv_cache_config_from_groups(cfg, groups, num_blocks=256)
        kv_cfg.kv_cache_layout = "LBNHC"
        runtime = DSV41PagedAttentionRuntime(plan, mx.bfloat16)
        runtime.initialize_from_config(kv_cfg)
        runtime.patch_model(model)
        proposer.bind_dsv41_cache(
            runtime.storage, kv_cache_config=kv_cfg, max_model_len=512
        )
        capture = proposer.target_capture(model)

        # Simulate CED-skipped intermediate chunk [0..8) followed by final chunk [8..18) (> sliding_window=4).
        bt = _alloc_tables(runtime, 0, 64)
        model.model._last_dspark_ced_skipped = True
        assert getattr(model.model, "_last_dspark_ced_skipped") is True
        prepare_grouped(
            [],
            [(bt, 8, 0)],
            runtime.kv_group_block_sizes(),
            prefill_prompt_lens=(40,),
            enable_prefix_caching=True,
            prefix_cache_retention_interval=0,
        )
        try:
            runtime.populate_step_context(req_ids=["rced"], ctx=runtime.context)
            _, aux0 = capture.run(model, mx.zeros((1, 8), dtype=mx.int32))
            assert aux0 == ()
        finally:
            clear_context()

        pr0 = SimpleNamespace(req_id="rced", token_ids=list(range(8)), block_ids=bt, start_pos=0)
        st0 = _req_state(token_ids=list(range(9)), block_ids=tuple(tuple(g) for g in bt))
        assert (
            proposer.propose(
                ProposeContext(
                    target_hidden_states=None,
                    target_aux_hidden_states=aux0,
                    decode_reqs=(),
                    decode_segments=(),
                    decode_token_ids=(),
                    prefill_reqs=[pr0],  # type: ignore[list-item]
                    prefill_token_ids=[0],
                    prefill_result_modes=["intermediate"],
                    request_states={"rced": st0},  # type: ignore[dict-item]
                    cu_seqlens=[0, 8],
                    num_decode_segments=0,
                    num_speculative_tokens=3,
                    finished_req_ids=set(),
                )
            )
            is None
        )
        assert proposer._valid_ends["rced"] == 8

        # Final chunk [8..18) with count=10 > sliding_window=4: ingests trailing 4 and proposes.
        hidden_dim = int(args.hidden_size)
        aux1 = tuple(
            mx.random.normal((10, hidden_dim)).astype(mx.bfloat16)
            for _ in args.dspark_target_layer_ids
        )
        pr1 = SimpleNamespace(req_id="rced", token_ids=list(range(8, 18)), block_ids=bt, start_pos=8)
        st1 = _req_state(token_ids=list(range(19)), block_ids=tuple(tuple(g) for g in bt))
        drafts = proposer.propose(
            ProposeContext(
                target_hidden_states=None,
                target_aux_hidden_states=aux1,
                decode_reqs=(),
                decode_segments=(),
                decode_token_ids=(),
                prefill_reqs=[pr1],  # type: ignore[list-item]
                prefill_token_ids=[18],
                prefill_result_modes=["final"],
                request_states={"rced": st1},  # type: ignore[dict-item]
                cu_seqlens=[0, 10],
                num_decode_segments=0,
                num_speculative_tokens=3,
                finished_req_ids=set(),
            )
        )
        assert proposer._valid_ends["rced"] == 18
        assert drafts is not None and drafts.req_ids == ["rced"]

    def test_stochastic_verify_batched_unseeded_and_seeded(self) -> None:
        ctrl = SpeculativeDecodeController(allow_stochastic=True)
        logits = mx.log(
            mx.array(
                [
                    [
                        [0.05, 0.70, 0.15, 0.10],
                        [0.10, 0.10, 0.60, 0.20],
                        [0.25, 0.25, 0.25, 0.25],
                        [0.10, 0.80, 0.05, 0.05],
                        [0.05, 0.05, 0.10, 0.80],
                    ]
                ],
                dtype=mx.float32,
            )
        )
        r0 = _req_state(temperature=0.8, top_k=3, top_p=0.9)
        r1 = _req_state(temperature=0.9, top_k=0, top_p=0.95)
        segs = (
            PagedDecodeSegment(
                req_id="r0",
                input_token_ids=(1, 1, 2),
                start_row=0,
                num_query_tokens=3,
                draft_token_ids=(1, 2),
                cache_start_pos=4,
                block_ids=((0,),),
            ),
            PagedDecodeSegment(
                req_id="r1",
                input_token_ids=(2, 1),
                start_row=3,
                num_query_tokens=2,
                draft_token_ids=(1,),
                cache_start_pos=4,
                block_ids=((1,),),
            ),
        )
        out = ctrl.verify_greedy(logits, [("r0", r0), ("r1", r1)], segs)
        assert len(out) == 2 and all(1 <= len(x) <= s.num_query_tokens for x, s in zip(out, segs, strict=True))

        # Seeded reproducibility with batched path.
        s0 = _req_state(temperature=0.8, top_k=3, top_p=0.9, seed=1234)
        s1 = _req_state(temperature=0.8, top_k=3, top_p=0.9, seed=1234)
        out_s0 = ctrl.verify_greedy(logits, [("r0", s0)], (segs[0],))
        out_s1 = ctrl.verify_greedy(logits, [("r0", s1)], (segs[0],))
        assert out_s0 == out_s1

    def test_dspark_adaptive_verification_and_copy_drafter_skip(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        args = _make_tiny_args(with_mtp=True)
        model = Model(args)
        _init_weights(model, seed=61)
        plan = DSV41Plan.from_config(args)
        ctrl = SpeculativeDecodeController()
        spec = SimpleNamespace(
            method="dspark",
            num_speculative_tokens=4,
            enable_adaptive_verification=True,
            draft_sample_method="greedy",
            rejection_sample_method="standard",
        )
        stub_runner = SimpleNamespace(
            vllm_config=SimpleNamespace(
                speculative_config=spec,
                cache_config=SimpleNamespace(enable_prefix_caching=False),
            ),
            model_config=SimpleNamespace(max_model_len=512, dtype="bfloat16"),
            kv_cache_dtype=mx.bfloat16,
            _forward_model=model,
            _spec_decode_controller=ctrl,
        )
        proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
        specs = plan.cache_layer_configs(16)
        specs.update(proposer.kv_layer_configs(16))
        cfg = _grouping_config(16, 512)
        groups = get_kv_cache_groups(cfg, specs)
        kv_cfg = get_kv_cache_config_from_groups(cfg, groups, num_blocks=128)
        kv_cfg.kv_cache_layout = "LBNHC"
        runtime = DSV41PagedAttentionRuntime(plan, mx.bfloat16)
        runtime.initialize_from_config(kv_cfg)
        runtime.patch_model(model)
        proposer.bind_dsv41_cache(
            runtime.storage, kv_cache_config=kv_cfg, max_model_len=512
        )

        # Verify bounded_replay=True + extra_retained_tokens=1 on DSpark MTP specs.
        for name in proposer.layer_names:
            p = specs[name].manager_config.params
            assert p.bounded_replay is True
            assert p.extra_retained_tokens == 1

        bt = _alloc_tables(runtime, 0, 32)
        draft_calls = 0

        def _fake_draft(*a, **k):
            nonlocal draft_calls
            draft_calls += 1
            return (
                mx.array([[10, 11, 12, 13]], dtype=mx.int32),
                mx.array([[4.0, 4.0, -5.0, -5.0]], dtype=mx.float32),
                mx.array([[20.0, 20.0, 0.0, 0.0]], dtype=mx.float32),
            )

        monkeypatch.setattr(proposer, "_run_draft", _fake_draft)
        monkeypatch.setattr(proposer, "_ingest_committed", lambda _ctx: None)
        monkeypatch.setattr(
            proposer.controller,
            "draft_eligible_requests",
            lambda *a, **k: list(a[5].items()),
        )

        # (1) Unique suffix (no 4-gram repeat) calls _run_draft and adapts draft length < 4.
        st_unique = _req_state(
            token_ids=[5, 6, 7, 8, 9, 10, 11, 12],
            block_ids=tuple(tuple(g) for g in bt),
        )
        proposer._valid_ends["r0"] = 7
        out1 = proposer.propose(
            ProposeContext(
                target_hidden_states=None,
                target_aux_hidden_states=(),
                decode_reqs=[("r0", st_unique)],  # type: ignore[list-item]
                decode_segments=(),
                decode_token_ids=(),
                prefill_reqs=(),
                prefill_token_ids=(),
                prefill_result_modes=(),
                request_states={"r0": st_unique},  # type: ignore[dict-item]
                cu_seqlens=[0, 2],
                num_decode_segments=0,
                num_speculative_tokens=4,
                finished_req_ids=set(),
            )
        )
        assert draft_calls == 1
        assert out1 is not None and out1.draft_token_ids == [[10, 11]]

        # (2) Repeated 4-gram suffix matches CopyDrafter and skips _run_draft completely!
        st_copy = _req_state(
            token_ids=[5, 6, 7, 8, 30, 31, 32, 33, 5, 6, 7, 8],
            block_ids=tuple(tuple(g) for g in bt),
        )
        proposer._valid_ends["r1"] = 11
        out2 = proposer.propose(
            ProposeContext(
                target_hidden_states=None,
                target_aux_hidden_states=(),
                decode_reqs=[("r1", st_copy)],  # type: ignore[list-item]
                decode_segments=(),
                decode_token_ids=(),
                prefill_reqs=(),
                prefill_token_ids=(),
                prefill_result_modes=(),
                request_states={"r1": st_copy},  # type: ignore[dict-item]
                cu_seqlens=[0, 2],
                num_decode_segments=0,
                num_speculative_tokens=4,
                finished_req_ids=set(),
            )
        )
        assert draft_calls == 1
        assert out2 is not None and out2.draft_token_ids == [[30, 31, 32, 33]]

    def test_vllm_config_allows_adaptive_verification_on_dsv41_dspark_without_cudagraphs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from vllm.config.compilation import CUDAGraphMode
        from vllm.config.vllm import VllmConfig

        from vllm_metal.compat import ensure_vllm_adaptive_verification_patch
        from vllm_metal.platform import MetalPlatform

        monkeypatch.setenv("VLLM_METAL_BACKEND", "mlx")
        monkeypatch.setattr("vllm.platforms.current_platform", MetalPlatform())
        ensure_vllm_adaptive_verification_patch()

        def _fake_cfg(model_type: str) -> SimpleNamespace:
            return SimpleNamespace(
                speculative_config=SimpleNamespace(
                    enable_adaptive_verification=True,
                    method="dspark",
                ),
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(model_type=model_type)
                ),
                compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
                lora_config=None,
                parallel_config=SimpleNamespace(pipeline_parallel_size=1),
            )

        # Allowed on deepseek_v41 embedded dspark without CUDA graphs.
        VllmConfig._validate_adaptive_verification(_fake_cfg("deepseek_v41"))  # type: ignore[arg-type]

        # Still rejected for non-dsv41 models without CUDA graphs.
        with pytest.raises(ValueError, match="Adaptive verification requires full CUDA graphs"):
            VllmConfig._validate_adaptive_verification(_fake_cfg("qwen3"))  # type: ignore[arg-type]

    def test_markov_readout_top2_margin_and_c1_scale(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from vllm_metal.v1.spec_decode.dspark_embedded import (
            _resolve_sharded_top2_margin,
            _step_cost_factor,
        )

        args = _make_tiny_args(with_mtp=True)
        model = Model(args)
        _init_weights(model, seed=71)
        plan = DSV41Plan.from_config(args)
        ctrl = SpeculativeDecodeController()
        spec = SimpleNamespace(
            method="dspark",
            num_speculative_tokens=3,
            enable_adaptive_verification=True,
            draft_sample_method="greedy",
            rejection_sample_method="standard",
        )
        stub_runner = SimpleNamespace(
            vllm_config=SimpleNamespace(
                speculative_config=spec,
                cache_config=SimpleNamespace(enable_prefix_caching=False),
            ),
            model_config=SimpleNamespace(max_model_len=512, dtype="bfloat16"),
            kv_cache_dtype=mx.bfloat16,
            _forward_model=model,
            _spec_decode_controller=ctrl,
        )
        monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C1_SCALE", "1.4")
        proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
        assert proposer.c1_scale == pytest.approx(1.4)
        assert _step_cost_factor(4, num_reqs=1, row_cost=0.025, k_draft=3, c1_scale=1.4) == pytest.approx(
            1.0 + 0.025 * 1.4 * 4.0
        )

        hidden = mx.random.normal((2, 3, args.hidden_size)).astype(mx.bfloat16)
        anchors = mx.array([5, 11], dtype=mx.int32)
        toks, conf, margins = proposer._markov_readout(hidden, hidden, anchors, n_draft=3)
        mx.eval(toks, conf, margins)
        assert toks.shape == (2, 3) and conf.shape == (2, 3)
        assert margins is not None
        assert margins.shape == (2, 3)

        # Verify sharded top2 resolution on cross-shard ties, intra-shard ties, and distinct shards.
        def _bits(x: float) -> int:
            return int(np.array([x], dtype=np.float32).view(np.int32)[0])

        gathered = mx.array(
            [
                [[_bits(5.0), 4, _bits(3.0)], [_bits(5.0), 3, _bits(4.5)], [_bits(2.0), 1, _bits(1.0)]],
                [[_bits(4.0), 20, _bits(1.0)], [_bits(5.0), 19, _bits(2.0)], [_bits(6.0), 25, _bits(4.2)]],
            ],
            dtype=mx.int32,
        )
        winners, sharded_margins = _resolve_sharded_top2_margin(gathered, vocab_size=64)
        mx.eval(winners, sharded_margins)
        assert winners.tolist() == [4, 3, 25]
        np.testing.assert_allclose(np.asarray(sharded_margins), [1.0, 0.0, 1.8], atol=1e-5)

    def test_adaptive_dead_rows_tau_and_greedy_only_irls(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from vllm.sampling_params import SamplingParams

        args = _make_tiny_args(with_mtp=True)
        model = Model(args)
        _init_weights(model, seed=79)
        ctrl = SpeculativeDecodeController()
        spec = SimpleNamespace(
            method="dspark",
            num_speculative_tokens=4,
            enable_adaptive_verification=True,
            draft_sample_method="greedy",
            rejection_sample_method="block",
        )
        stub_runner = SimpleNamespace(
            vllm_config=SimpleNamespace(
                speculative_config=spec,
                cache_config=SimpleNamespace(enable_prefix_caching=False),
            ),
            model_config=SimpleNamespace(max_model_len=512, dtype="bfloat16"),
            kv_cache_dtype=mx.bfloat16,
            _forward_model=model,
            _spec_decode_controller=ctrl,
        )
        monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU", "0.20")
        proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
        assert proposer.online_irls is False
        assert ctrl.use_block_verification is True
        # With c1_scale=1.8 and row_cost=0.038, greedy effective_dead_rows_tau is ~0.1135:
        # j=1 survival 0.10 < 0.1135 is pruned even greedily, while 0.15 is pruned stochastically (< 0.20).
        counts_low = proposer._allocate_adaptive_counts(
            ["r0"],
            np.array([[0.50, 0.20, 0.99, 0.99]], dtype=np.float64),
            [4],
        )
        assert counts_low[0] <= 1
        counts_stoch = proposer._allocate_adaptive_counts(
            ["r0"],
            np.array([[0.50, 0.30, 0.99, 0.99]], dtype=np.float64),
            [4],
            stochastic=True,
        )
        assert counts_stoch[0] <= 1

        # By default (VLLM_METAL_DSPARK_ONLINE_IRLS="0"), online IRLS is frozen at the
        # offline-calibrated 1214 warm prior even on greedy steps so long/mixed runs do
        # not degrade mid-serve.
        n_before_default = float(np.sum(proposer._estimator._n))
        slope_before = proposer._estimator.slope
        intercept_before = proposer._estimator.intercept.copy()
        proposer._last_proposed["r_default_greedy"] = (
            np.ones((4,), dtype=np.float64),
            2,
            False,
        )
        seg_dg = SimpleNamespace(req_id="r_default_greedy")
        req_dg = SimpleNamespace(sampling_params=SamplingParams(temperature=0.0))
        proposer._observe_verified_step(
            ProposeContext(
                target_hidden_states=None,
                target_aux_hidden_states=(),
                decode_reqs=[("r_default_greedy", req_dg)],  # type: ignore[list-item]
                decode_segments=(seg_dg,),  # type: ignore[arg-type]
                decode_token_ids=([1, 2, 3],),
                prefill_reqs=(),
                prefill_token_ids=(),
                prefill_result_modes=(),
                request_states={"r_default_greedy": req_dg},  # type: ignore[dict-item]
                cu_seqlens=[0, 3],
                num_decode_segments=1,
                num_speculative_tokens=4,
                finished_req_ids=set(),
            )
        )
        assert float(np.sum(proposer._estimator._n)) == n_before_default
        assert proposer._estimator.slope == slope_before
        np.testing.assert_array_equal(proposer._estimator.intercept, intercept_before)

        # When VLLM_METAL_DSPARK_ONLINE_IRLS="1" is enabled, IRLS still ignores
        # stochastic proposals (temperature > 0) and updates only on greedy steps.
        monkeypatch.setenv("VLLM_METAL_DSPARK_ONLINE_IRLS", "1")
        proposer_irls = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
        assert proposer_irls.online_irls is True
        proposer_irls._last_proposed["r_stoch"] = (
            np.ones((4,), dtype=np.float64),
            2,
            False,
        )
        seg_s = SimpleNamespace(req_id="r_stoch")
        req_s = SimpleNamespace(sampling_params=SamplingParams(temperature=0.8))
        n_before = float(np.sum(proposer_irls._estimator._n))
        proposer_irls._observe_verified_step(
            ProposeContext(
                target_hidden_states=None,
                target_aux_hidden_states=(),
                decode_reqs=[("r_stoch", req_s)],  # type: ignore[list-item]
                decode_segments=(seg_s,),  # type: ignore[arg-type]
                decode_token_ids=([1, 2],),
                prefill_reqs=(),
                prefill_token_ids=(),
                prefill_result_modes=(),
                request_states={"r_stoch": req_s},  # type: ignore[dict-item]
                cu_seqlens=[0, 3],
                num_decode_segments=1,
                num_speculative_tokens=4,
                finished_req_ids=set(),
            )
        )
        assert float(np.sum(proposer_irls._estimator._n)) == n_before

        proposer_irls._last_proposed["r_greedy"] = (
            np.ones((4,), dtype=np.float64),
            2,
            False,
        )
        seg_g = SimpleNamespace(req_id="r_greedy")
        req_g = SimpleNamespace(sampling_params=SamplingParams(temperature=0.0))
        proposer_irls._observe_verified_step(
            ProposeContext(
                target_hidden_states=None,
                target_aux_hidden_states=(),
                decode_reqs=[("r_greedy", req_g)],  # type: ignore[list-item]
                decode_segments=(seg_g,),  # type: ignore[arg-type]
                decode_token_ids=([1, 2, 3],),
                prefill_reqs=(),
                prefill_token_ids=(),
                prefill_result_modes=(),
                request_states={"r_greedy": req_g},  # type: ignore[dict-item]
                cu_seqlens=[0, 3],
                num_decode_segments=1,
                num_speculative_tokens=4,
                finished_req_ids=set(),
            )
        )
        assert float(np.sum(proposer_irls._estimator._n)) == n_before + 2.0

    def test_vocab_parallel_greedy_fast_path_and_sampling(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from vllm_metal.v1.model_adapter import DefaultModelAdapter
        from vllm_metal.v1.model_runner import MetalModelRunner, _PagedForwardState

        runner = MetalModelRunner.__new__(MetalModelRunner)
        runner.tp = SimpleNamespace(size=2, rank=1)  # type: ignore[assignment]
        runner._is_vlm = False
        runner._multimodal_adapter = None
        runner._selective_logits_supported = True
        runner._vocab_size = 64
        runner._model_adapter = DefaultModelAdapter()
        runner._paged_request_seq_lens = {"r0": 10, "r1": 10}
        runner._request_states = {
            "p0": SimpleNamespace(prompt_len=4, token_ids=[1, 2, 3, 4], generated_tokens=0, mrope_position_delta=None),
        }
        runner._paged_attention_runtime = None
        runner._drafter = None
        runner._prompt_logprobs_tracker = SimpleNamespace(wants=lambda _rid: False)
        runner._native_sampling_enabled = False
        runner._draft_token_ids = None
        runner._structured_output_applier = None  # type: ignore[assignment]

        class _Head:
            def project_greedy_tokens(self, h: mx.array) -> mx.array:
                return mx.arange(h.shape[1], dtype=mx.int32)[None, :] + 7

        runner.model = SimpleNamespace(
            lm_head=_Head(),
            args=SimpleNamespace(tie_word_embeddings=False),
        )

        sched_ok = SimpleNamespace(has_structured_output_requests=False)
        req_r0 = _req_state(temperature=0.0)
        req_r1 = _req_state(temperature=0.0)
        req_t = _req_state(temperature=0.7)
        pref_g = SimpleNamespace(req_id="p0", prompt_len=4, token_ids=[1, 2, 3, 4], start_pos=0, sampling_params=SamplingParams(temperature=0.0))

        assert runner._can_use_vocab_parallel_greedy(
            sched_ok, [("r0", req_r0)], [pref_g], needs_prompt_logprob_rows=False  # type: ignore[arg-type]
        )
        assert not runner._can_use_vocab_parallel_greedy(
            sched_ok, [("r0", req_t)], [], needs_prompt_logprob_rows=False  # type: ignore[arg-type]
        )

        # Verify selective greedy projection on subset indices.
        hidden = mx.zeros((1, 5, 8), dtype=mx.float32)
        sel = runner._model_adapter.project_greedy_tokens(
            runner._forward_model, hidden, logits_indices=mx.array([1, 4], dtype=mx.int32)
        )
        mx.eval(sel)
        assert sel.shape == (1, 2) and sel.dtype == mx.int32

        # Verify _sample_paged_batch consumes greedy_token_ids without broadcasting.
        broadcast_calls = 0

        def _no_broadcast(*_a, **_k) -> None:
            nonlocal broadcast_calls
            broadcast_calls += 1

        monkeypatch.setattr(runner, "_broadcast_sampled_tokens", _no_broadcast)
        outputs: dict[int, list[int]] = {}
        batch = SimpleNamespace(
            paged_prefill_entries=[SimpleNamespace(result_mode="final", output_idx=2)],
            paged_decode_reqs=[("r0", req_r0), ("r1", req_r1)],
            set_output=lambda idx, toks, _lp=None: outputs.__setitem__(idx, toks),
            add_output=lambda req_id, toks, _lp=None: outputs.__setitem__(hash(req_id), toks),
        )
        segs = (
            PagedDecodeSegment("r0", (1, 10, 11), start_row=0, num_query_tokens=3, draft_token_ids=(10, 11), cache_start_pos=9, block_ids=((0,),)),
            PagedDecodeSegment("r1", (2,), start_row=3, num_query_tokens=1, draft_token_ids=(), cache_start_pos=9, block_ids=((1,),)),
        )
        # r0 accepts 10, rejects 11 with 99; r1 gets 42; prefill p0 gets 55.
        runner._execute_model_state = _PagedForwardState(
            batch=batch,  # type: ignore[arg-type]
            prefill_reqs=[pref_g],  # type: ignore[list-item]
            decode_reqs=[("r0", req_r0), ("r1", req_r1)],  # type: ignore[list-item]
            scheduler_output=SimpleNamespace(has_structured_output_requests=False, num_spec_tokens_to_schedule=0, finished_req_ids=set()),  # type: ignore[arg-type]
            logits=None,
            target_hidden_states=None,
            cu_seqlens=[0, 3, 4, 8],
            logits_cu_seqlens=[0, 3, 4, 5],
            decode_segments=segs,
            num_decode_tokens=4,
            mm_prefill_deltas={},
            greedy_token_ids=mx.array([[10, 99, 12, 42, 55]], dtype=mx.int32),
        )
        runner._sample_paged_batch(None)
        assert broadcast_calls == 0
        assert req_r0.token_ids == [1, 10, 99]
        assert req_r1.token_ids == [1, 42]
        assert outputs[2] == [55]
        assert outputs[hash("r0")] == [10, 99]
        assert outputs[hash("r1")] == [42]


def test_dspark_release_requests_clears_copy_and_bt_cache() -> None:
    copy = _CopyDrafter()
    copy.sync_request("r0", [1, 2, 3, 4, 1, 2, 3, 4])
    copy.observe("r0", 2, 2)
    copy.release_requests({"r0"})
    assert "r0" not in copy._hist_bytes
    assert "r0" not in copy._hist_len
    assert "r0" not in copy._stats

    proposer = object.__new__(DSparkEmbeddedProposer)
    proposer._bt_decode_cache = {0: (((1, 2),), mx.array([[1, 2]], dtype=mx.int32))}
    proposer._valid_ends = {"r0": 10}
    proposer._floors = {"r0": 1}
    proposer._last_proposed = {"r0": (2, None, False)}
    proposer._idle_zero_steps = {"r0": 1}
    proposer._copy_drafter = _CopyDrafter()
    proposer._copy_drafter.sync_request("r0", [5, 6, 7, 8])

    proposer.release_requests({"r0"})
    assert proposer._bt_decode_cache == {}
    assert proposer._valid_ends == {}
    assert proposer._floors == {}
    assert proposer._last_proposed == {}
    assert proposer._idle_zero_steps == {}
    assert "r0" not in proposer._copy_drafter._hist_bytes


def test_stochastic_block_verification_logsumexp_fast_path() -> None:
    ctrl = SpeculativeDecodeController(allow_stochastic=True, use_block_verification=True)
    # Two strong candidate tokens (0, 1) inside top_p=0.95; tokens 2, 3 filtered to -inf.
    logits = mx.array(
        [
            [
                [10.0, 9.5, -20.0, -20.0],
                [10.0, 9.5, -20.0, -20.0],
                [10.0, -20.0, -20.0, 9.5],
            ]
        ],
        dtype=mx.float32,
    )
    seg = PagedDecodeSegment(
        req_id="r0",
        input_token_ids=(0, 1, 0),
        start_row=0,
        num_query_tokens=3,
        draft_token_ids=(0, 0),
        cache_start_pos=4,
        block_ids=((0,),),
    )
    for _ in range(16):
        state = _req_state(temperature=1.0, top_k=0, top_p=0.95, seed=None)
        out = ctrl.verify_greedy(logits, [("r0", state)], (seg,))[0]
        assert 1 <= len(out) <= 3
        for tok in out[:-1]:
            assert tok in (0, 1)
        if len(out) == 3:
            assert out[-1] in (0, 3)


def test_dspark_fused_mtp_kv_proj_ingest_matches_unfused() -> None:
    from mlx_lm.models.deepseek_v41.layers import fuse_quantized_projections

    args = _make_tiny_args(with_mtp=True)
    model = Model(args)
    _init_weights(model, seed=71)
    for layer in model.mtp.layers:
        layer.self_attn.kv_proj = layer.self_attn.kv_proj.to_quantized(
            group_size=32, bits=8, mode="mxfp8"
        )
    fuse_quantized_projections(model)
    assert getattr(model.mtp, "_kv_proj_fused", None) is not None

    plan = DSV41Plan.from_config(args)
    ctrl = SpeculativeDecodeController()
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=3,
        enable_adaptive_verification=False,
        draft_sample_method="greedy",
        rejection_sample_method="standard",
    )
    stub_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=spec,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
        model_config=SimpleNamespace(max_model_len=256, dtype="bfloat16"),
        kv_cache_dtype=mx.bfloat16,
        _forward_model=model,
        _spec_decode_controller=ctrl,
    )
    proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
    specs = plan.cache_layer_configs(16)
    specs.update(proposer.kv_layer_configs(16))
    cfg = _grouping_config(16, 256)
    groups = get_kv_cache_groups(cfg, specs)
    kv_cfg = get_kv_cache_config_from_groups(cfg, groups, num_blocks=64)
    kv_cfg.kv_cache_layout = "LBNHC"
    runtime = DSV41PagedAttentionRuntime(plan, mx.bfloat16)
    runtime.initialize_from_config(kv_cfg)
    runtime.storage._raw.zero_()
    proposer.bind_dsv41_cache(runtime.storage, kv_cache_config=kv_cfg, max_model_len=256)

    for n_rows in (1, 6):
        bt = _alloc_tables(runtime, 0, 16)
        n_aux = len(args.dspark_target_layer_ids)
        mx.random.seed(73 + n_rows)
        aux = [
            (mx.random.normal((n_rows, args.hidden_size)) * 0.2).astype(mx.bfloat16)
            for _ in range(n_aux)
        ]
        prefill = SimpleNamespace(
            req_id=f"r_{n_rows}",
            token_ids=list(range(1, n_rows + 1)),
            start_pos=0,
            block_ids=bt,
        )
        ctx = ProposeContext(
            target_hidden_states=None,
            target_aux_hidden_states=tuple(aux),
            decode_reqs=[],
            decode_segments=(),
            decode_token_ids=[],
            prefill_reqs=[prefill],
            prefill_token_ids=[7],
            prefill_result_modes=["final"],
            request_states={f"r_{n_rows}": _req_state()},
            cu_seqlens=[0, n_rows],
            num_decode_segments=0,
            num_speculative_tokens=3,
            finished_req_ids=set(),
        )

        proposer._valid_ends.clear()
        proposer._floors.clear()
        runtime.storage._raw.zero_()
        proposer.bind_dsv41_cache(
            runtime.storage, kv_cache_config=kv_cfg, max_model_len=256
        )
        proposer._ingest_committed(ctx)
        mx.eval(*proposer.mtp_views)
        fused_views = [mx.array(v) for v in proposer.mtp_views]
        mx.eval(*fused_views)

        saved_fused = model.mtp._kv_proj_fused
        model.mtp._kv_proj_fused = None
        proposer._valid_ends.clear()
        proposer._floors.clear()
        runtime2 = DSV41PagedAttentionRuntime(plan, mx.bfloat16)
        runtime2.initialize_from_config(kv_cfg)
        runtime2.storage._raw.zero_()
        proposer.bind_dsv41_cache(
            runtime2.storage, kv_cache_config=kv_cfg, max_model_len=256
        )
        try:
            proposer._ingest_committed(ctx)
            mx.eval(*proposer.mtp_views)
            for m, (v_fused, v_unfused) in enumerate(
                zip(fused_views, proposer.mtp_views, strict=True)
            ):
                blk = bt[proposer._group_by_layer[m]][0]
                assert (
                    int(mx.sum(mx.abs(v_fused[blk, :n_rows].astype(mx.int32))).item()) > 0
                )
                assert mx.array_equal(v_fused, v_unfused)
        finally:
            model.mtp._kv_proj_fused = saved_fused


def test_markov_readout_replicated_vocab_under_tp_skips_all_gather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlx_lm.models.deepseek_v41.packed_bf16 import PackedBF16LMHead

    args = _make_tiny_args(with_mtp=True)
    model = Model(args)
    _init_weights(model, seed=91)
    assert isinstance(model.lm_head, PackedBF16LMHead)
    model.lm_head.sharding_group = None
    assert model.lm_head.local_vocab_size == args.vocab_size
    assert int(model.mtp.markov_head.head.weight.shape[0]) == args.vocab_size

    ctrl = SpeculativeDecodeController()
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=3,
        enable_adaptive_verification=False,
        draft_sample_method="greedy",
        rejection_sample_method="standard",
    )
    stub_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=spec,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
        model_config=SimpleNamespace(max_model_len=256, dtype="bfloat16"),
        kv_cache_dtype=mx.bfloat16,
        _forward_model=model,
        _spec_decode_controller=ctrl,
    )
    proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]

    mx.random.seed(93)
    head_hidden = (mx.random.normal((2, 3, args.hidden_size)) * 0.25).astype(
        mx.bfloat16
    )
    hidden = (mx.random.normal((2, 3, args.hidden_size)) * 0.25).astype(mx.bfloat16)
    anchor_ids = mx.array([5, 17], dtype=mx.int32)

    model.mtp.sharding_group = None
    ref_toks, ref_conf, ref_margins = proposer._markov_readout(
        head_hidden, hidden, anchor_ids, n_draft=3
    )
    mx.eval(ref_toks, ref_conf, ref_margins)

    model.mtp.sharding_group = SimpleNamespace(size=lambda: 2, rank=lambda: 1)
    monkeypatch.setattr(
        mx.distributed,
        "all_gather",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected all_gather")),
    )
    got_toks, got_conf, got_margins = proposer._markov_readout(
        head_hidden, hidden, anchor_ids, n_draft=3
    )
    mx.eval(got_toks, got_conf, got_margins)

    assert mx.array_equal(got_toks, ref_toks)
    assert mx.allclose(got_conf, ref_conf, atol=1e-5, rtol=1e-5)
    assert got_margins is not None and ref_margins is not None
    assert mx.allclose(got_margins, ref_margins, atol=1e-5, rtol=1e-5)


def test_resolve_sharded_top2_margin_tp2_matches_general_solver() -> None:
    from vllm_metal.v1.spec_decode.dspark_embedded import _resolve_sharded_top2_margin

    # Pack [world=2, B=5, 3] with distinct maxima, exact ties (rank0 wins),
    # negative scores, -inf empty shard, and margin clamping above margin_cap.
    v1 = mx.array(
        [
            [5.0, 4.0, -3.5, 100.0, 2.0],
            [2.0, 4.0, -3.5, -float("inf"), 6.0],
        ],
        dtype=mx.float32,
    )
    gids = mx.array(
        [
            [11, 12, 13, 14, 15],
            [101, 102, 103, 100, 105],
        ],
        dtype=mx.int32,
    )
    v2 = mx.array(
        [
            [3.5, 1.0, -5.0, 10.0, 1.5],
            [1.0, 3.0, -4.0, -float("inf"), 5.25],
        ],
        dtype=mx.float32,
    )
    gathered = mx.stack([v1.view(mx.int32), gids, v2.view(mx.int32)], axis=-1)

    got_win, got_margin = _resolve_sharded_top2_margin(
        gathered, vocab_size=200, margin_cap=64.0
    )

    # Compare against world>2 path by duplicating rank1 with -inf candidates.
    inf_row = mx.full((1, 5), -float("inf"), dtype=mx.float32)
    gid_pad = mx.full((1, 5), 199, dtype=mx.int32)
    pad_row = mx.stack([inf_row.view(mx.int32), gid_pad, inf_row.view(mx.int32)], axis=-1)
    gathered_w3 = mx.concatenate([gathered, pad_row], axis=0)
    ref_win, ref_margin = _resolve_sharded_top2_margin(
        gathered_w3, vocab_size=200, margin_cap=64.0
    )

    mx.eval(got_win, got_margin, ref_win, ref_margin)
    assert mx.array_equal(got_win, ref_win)
    assert mx.allclose(got_margin, ref_margin, atol=1e-6, rtol=1e-6)
    assert got_win.tolist() == [11, 12, 13, 14, 105]
    assert np.allclose(np.asarray(got_margin), [1.5, 0.0, 0.0, 64.0, 0.75], atol=1e-6)


def test_wave8_shared_slope_irls_stability_and_b4_verify_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_metal.v1.spec_decode.dspark_embedded import _OnlineAcceptanceEstimator

    est = _OnlineAcceptanceEstimator(num_steps=5)
    rng = np.random.default_rng(202612)
    true_pos_probs = np.array([0.85, 0.72, 0.55, 0.25, 0.08], dtype=np.float64)

    for step in range(500):
        feats_row = rng.normal(loc=2.0, scale=1.5, size=(5,))
        drafted = 5 if (step % 4 == 0) else 3
        accepted = 0
        for t in range(drafted):
            p_t = float(np.clip(true_pos_probs[t] + 0.04 * feats_row[t], 0.02, 0.98))
            if rng.random() < p_t:
                accepted += 1
            else:
                break
        est.observe(feats_row, accepted, drafted)
        est.maybe_refit()

    assert 0.0 <= est.slope <= est.MAX_SLOPE
    assert np.all(np.isfinite(est.intercept))
    assert np.all(np.abs(est.intercept) <= est.MAX_ABS_INTERCEPT)
    # Tail positions with lower true survival must stay below pos 0 intercept (no phantom upward drift).
    assert est.intercept[3] < est.intercept[0]
    assert est.intercept[4] < est.intercept[1]
    assert float(np.min(est._n)) > 0.0

    probs = est.predict(np.array([[2.0, 2.0, 2.0, 2.0, 2.0]], dtype=np.float64))
    assert probs.shape == (1, 5)
    assert np.all((probs > 0.0) & (probs < 1.0))

    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_ROW_COST", "0.015")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C1_SCALE", "1.0")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU", "0.05")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_MAX_VERIFY_ROWS_B4", "16")

    args = _make_tiny_args(with_mtp=True)
    model = Model(args)
    _init_weights(model, seed=79)
    ctrl = SpeculativeDecodeController()
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=5,
        enable_adaptive_verification=True,
        draft_sample_method="greedy",
        rejection_sample_method="block",
    )
    stub_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=spec,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
        model_config=SimpleNamespace(max_model_len=512, dtype="bfloat16"),
        kv_cache_dtype=mx.bfloat16,
        _forward_model=model,
        _spec_decode_controller=ctrl,
    )
    proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
    probs_b4 = np.array(
        [
            [0.98, 0.96, 0.95, 0.94, 0.92],
            [0.80, 0.72, 0.62, 0.50, 0.40],
            [0.78, 0.70, 0.60, 0.48, 0.38],
            [0.76, 0.68, 0.58, 0.45, 0.35],
        ],
        dtype=np.float64,
    )
    counts = proposer._allocate_adaptive_counts(
        ["r0", "r1", "r2", "r3"], probs_b4, [5, 5, 5, 5]
    )
    assert len(counts) == 4
    assert 4 + sum(counts) <= 16
    assert counts[0] >= 4


def test_wave9_temperature_scaled_features_and_tp2_stochastic_irls_lockstep() -> None:
    from vllm_metal.v1.spec_decode.dspark_embedded import _OnlineAcceptanceEstimator

    raw = np.zeros((4, 3), dtype=np.float64)
    margins = np.full((4, 3), 2.0, dtype=np.float64)
    feats = _OnlineAcceptanceEstimator.build_features(
        raw, margins, temperatures=[0.0, 0.5, 1.0, 1.5]
    )
    expected_m = np.array([2.0, 4.0, 2.0, 2.0 / 1.5], dtype=np.float64)
    expected = 2.0 * np.log1p(expected_m)[:, None]
    np.testing.assert_allclose(feats, np.broadcast_to(expected, (4, 3)), atol=1e-12)

    # Simulate two TP ranks observing identical canonical rank-0 stochastic rollouts (temp=1.0).
    rank0 = _OnlineAcceptanceEstimator(num_steps=5)
    rank1 = _OnlineAcceptanceEstimator(num_steps=5)
    rng = np.random.default_rng(20261209)
    true_probs = np.array([0.82, 0.68, 0.50, 0.30, 0.12], dtype=np.float64)
    for _step in range(300):
        raw_step = rng.normal(loc=0.5, scale=1.2, size=(1, 5))
        marg_step = rng.uniform(0.0, 3.0, size=(1, 5))
        f0 = rank0.build_features(raw_step, marg_step, temperatures=[1.0])[0]
        f1 = rank1.build_features(raw_step, marg_step, temperatures=[1.0])[0]
        drafted = 5
        accepted = 0
        for t in range(drafted):
            if rng.random() < true_probs[t]:
                accepted += 1
            else:
                break
        rank0.observe(f0, accepted, drafted)
        rank1.observe(f1, accepted, drafted)
        rank0.maybe_refit()
        rank1.maybe_refit()

    assert rank0.slope == pytest.approx(rank1.slope, abs=1e-12)
    np.testing.assert_allclose(rank0.intercept, rank1.intercept, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(rank0._n, rank1._n, atol=1e-12, rtol=1e-12)
    assert rank0.intercept[4] < rank0.intercept[0]


def test_wave10_zero_copy_mixed_draft_verify_and_metal_step_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.sampling_params import SamplingParams

    from vllm_metal.v1.spec_decode.dspark_embedded import _step_cost_factor
    from vllm_metal.v1.spec_decode.runtime import (
        PagedDecodeSegment,
        SpeculativeDecodeController,
    )

    ctrl = SpeculativeDecodeController(allow_stochastic=True, use_block_verification=True)

    reqs = [
        ("r0", SimpleNamespace(sampling_params=SamplingParams(temperature=1.0, top_p=0.95), generated_tokens=5)),
        ("r1", SimpleNamespace(sampling_params=SamplingParams(temperature=1.0, top_p=0.95), generated_tokens=5)),
        ("r2", SimpleNamespace(sampling_params=SamplingParams(temperature=1.0, top_p=0.95), generated_tokens=5)),
        ("r3", SimpleNamespace(sampling_params=SamplingParams(temperature=1.0, top_p=0.95), generated_tokens=5)),
    ]
    assert all(ctrl.can_verify_request(rid, st) for rid, st in reqs)
    assert not ctrl.can_verify_request(
        "r_lp",
        SimpleNamespace(sampling_params=SamplingParams(temperature=1.0, logprobs=1), generated_tokens=5),
    )

    # BS=4 contiguous segments with mixed draft counts k_draft = (3, 0, 2, 0).
    segs = [
        PagedDecodeSegment("r0", (1, 10, 11, 12), start_row=0, num_query_tokens=4, draft_token_ids=(10, 11, 12), cache_start_pos=5, block_ids=((0,),)),
        PagedDecodeSegment("r1", (2,), start_row=4, num_query_tokens=1, draft_token_ids=(), cache_start_pos=5, block_ids=((1,),)),
        PagedDecodeSegment("r2", (3, 20, 21), start_row=5, num_query_tokens=3, draft_token_ids=(20, 21), cache_start_pos=5, block_ids=((2,),)),
        PagedDecodeSegment("r3", (4,), start_row=8, num_query_tokens=1, draft_token_ids=(), cache_start_pos=5, block_ids=((3,),)),
    ]
    logits = mx.random.normal((1, 9, 32)).astype(mx.bfloat16)
    mx.eval(logits)

    def _forbid_concat(*_args, **_kwargs):
        raise AssertionError("contiguous verify_greedy should not call mx.concatenate")

    monkeypatch.setattr(mx, "concatenate", _forbid_concat)
    sampled = ctrl.verify_greedy(logits, reqs, segs)  # type: ignore[arg-type]
    assert len(sampled) == 4
    assert 1 <= len(sampled[0]) <= 4
    assert len(sampled[1]) == 1
    assert 1 <= len(sampled[2]) <= 3
    assert len(sampled[3]) == 1

    # Also verify all-zero-draft stochastic batch (no empty-tensor crash).
    segs_zero = [
        PagedDecodeSegment(f"r{i}", (i + 1,), start_row=i, num_query_tokens=1, draft_token_ids=(), cache_start_pos=5, block_ids=((i,),))
        for i in range(4)
    ]
    sampled_zero = ctrl.verify_greedy(logits[:, :4, :], reqs, segs_zero)  # type: ignore[arg-type]
    assert [len(x) for x in sampled_zero] == [1, 1, 1, 1]

    # Verify pure linear step cost mode when tile_cost_share=0.0 has no padding jump at m=4 -> m=5 (B=4).
    c7 = _step_cost_factor(
        7, num_reqs=4, row_cost=0.02, k_draft=5, c1_scale=2.0, tile_cost_share=0.0
    )
    c8 = _step_cost_factor(
        8, num_reqs=4, row_cost=0.02, k_draft=5, c1_scale=2.0, tile_cost_share=0.0
    )
    c9 = _step_cost_factor(
        9, num_reqs=4, row_cost=0.02, k_draft=5, c1_scale=2.0, tile_cost_share=0.0
    )
    assert c8 - c7 == pytest.approx(c9 - c8, rel=1e-12, abs=1e-12)


def test_wave12_c2_scale_b4_dead_tau_and_async_propose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_metal.v1.spec_decode.dspark_embedded import _step_cost_factor

    # Verify c2_scale applies strictly to num_reqs in {2, 3} while leaving c1 and BS>=4 untouched.
    assert _step_cost_factor(
        6, num_reqs=2, row_cost=0.013, k_draft=5, c1_scale=3.45, c2_scale=4.04
    ) == pytest.approx(1.0 + 6.0 * (0.013 * 4.04), rel=1e-12)
    assert _step_cost_factor(
        8,
        num_reqs=3,
        row_cost=0.013,
        k_draft=5,
        c1_scale=3.45,
        c2_scale=4.04,
        tile_cost_share=0.0,
    ) == pytest.approx(1.0 + 8.0 * (0.013 * 4.04), rel=1e-12)
    assert _step_cost_factor(4, num_reqs=1, row_cost=0.013, k_draft=5, c1_scale=3.45, c2_scale=4.04) == pytest.approx(
        1.0 + 4.0 * (0.013 * 3.45), rel=1e-12
    )
    assert _step_cost_factor(12, num_reqs=4, row_cost=0.013, k_draft=5, c1_scale=3.45, c2_scale=4.04) == pytest.approx(
        _step_cost_factor(12, num_reqs=4, row_cost=0.013, k_draft=5, c1_scale=3.45, c2_scale=0.0),
        rel=1e-12,
    )
    assert _step_cost_factor(6, num_reqs=2, row_cost=0.013, k_draft=5, c1_scale=3.45, c2_scale=0.0) == pytest.approx(
        1.0 + 6.0 * (0.013 * (1.0 + 0.76 / 2.0)), rel=1e-12
    )

    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_ROW_COST", "0.013")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C1_SCALE", "3.45")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C2_SCALE", "4.04")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU", "0.12")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU_B4", "0.06")

    args = _make_tiny_args(with_mtp=True)
    model = Model(args)
    _init_weights(model, seed=121)
    ctrl = SpeculativeDecodeController()
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=5,
        enable_adaptive_verification=True,
        draft_sample_method="greedy",
        rejection_sample_method="block",
    )
    stub_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=spec,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
        model_config=SimpleNamespace(max_model_len=512, dtype="bfloat16"),
        kv_cache_dtype=mx.bfloat16,
        _forward_model=model,
        _spec_decode_controller=ctrl,
    )
    proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]

    # pos 0: 0.40, pos 1: 0.20 -> survival = 0.08 (cut under TAU=0.12 for BS=2, admitted under TAU_B4=0.06 for BS=4).
    p_row = [0.40, 0.20, 0.01, 0.01, 0.01]
    counts_b2 = proposer._allocate_adaptive_counts(
        ["r0", "r1"], np.array([p_row, p_row], dtype=np.float64), [5, 5]
    )
    assert counts_b2 == [1, 1]

    counts_b4 = proposer._allocate_adaptive_counts(
        ["r0", "r1", "r2", "r3"], np.array([p_row] * 4, dtype=np.float64), [5, 5, 5, 5]
    )
    assert counts_b4 == [2, 2, 2, 2]


def test_wave13_markov_readout_multibatch_unsharded_and_sharded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mlx.nn as nn
    from mlx_lm.models.deepseek_v41.packed_bf16 import PackedBF16LMHead

    args = _make_tiny_args(with_mtp=True)
    args.dspark_block_size = 5
    model_full = Model(args)
    _init_weights(model_full, seed=131)

    ctrl = SpeculativeDecodeController()
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=5,
        enable_adaptive_verification=False,
        draft_sample_method="greedy",
        rejection_sample_method="standard",
    )
    stub_runner_full = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=spec,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
        model_config=SimpleNamespace(max_model_len=256, dtype="bfloat16"),
        kv_cache_dtype=mx.bfloat16,
        _forward_model=model_full,
        _spec_decode_controller=ctrl,
    )
    proposer_full = DSparkEmbeddedProposer(stub_runner_full)  # type: ignore[arg-type]

    mx.random.seed(139)
    b, n_draft = 4, 5
    head_hidden = (mx.random.normal((b, n_draft, args.hidden_size)) * 0.25).astype(mx.bfloat16)
    hidden = (mx.random.normal((b, n_draft, args.hidden_size)) * 0.25).astype(mx.bfloat16)
    anchors = mx.array([3, 17, 29, 41], dtype=mx.int32)
    mx.eval(head_hidden, hidden, anchors)

    # 1. Verify unsharded unfused path matches explicit base_logits + markov_head.bias reference.
    ops = get_ops()
    got_toks, got_conf, got_margins = proposer_full._markov_readout(
        head_hidden, hidden, anchors, n_draft=n_draft
    )
    base_logits_ref = model_full.lm_head(hidden).astype(mx.float32)
    prev_ref = anchors
    ref_toks_l: list[mx.array] = []
    ref_emb_l: list[mx.array] = []
    ref_marg_l: list[mx.array] = []
    for i in range(n_draft):
        m_emb = model_full.mtp.markov_head.embed_tokens(prev_ref)
        ref_emb_l.append(m_emb[:, None, :])
        step_logits = base_logits_ref[:, i, :] + model_full.mtp.markov_head.bias(m_emb).astype(mx.float32)
        top2 = ops.dsv41_top2_argmax(step_logits, vocab_offset=0, valid_cols=args.vocab_size)
        t1 = top2[:, 0].view(mx.float32)
        prev_ref = top2[:, 1]
        t2 = top2[:, 2].view(mx.float32)
        ref_marg_l.append(mx.clip(mx.maximum(t1 - t2, 0.0), 0.0, 64.0)[:, None])
        ref_toks_l.append(prev_ref[:, None])
    ref_toks = mx.concatenate(ref_toks_l, axis=1)
    ref_marg = mx.concatenate(ref_marg_l, axis=1)
    ref_conf = model_full.mtp.confidence_head(head_hidden, mx.concatenate(ref_emb_l, axis=1))
    mx.eval(got_toks, got_conf, got_margins, ref_toks, ref_conf, ref_marg)
    assert got_toks.shape == (b, n_draft)
    assert mx.array_equal(got_toks, ref_toks)
    assert got_margins is not None
    assert mx.allclose(got_margins, ref_marg, atol=1e-5, rtol=1e-5)
    assert mx.allclose(got_conf, ref_conf, atol=1e-5, rtol=1e-5)

    # 2. Verify TP=2 sharded vocab path matches unsharded reference exactly across b=4, n_draft=5.
    half_v = args.vocab_size // 2
    assert isinstance(model_full.lm_head, PackedBF16LMHead)
    from mlx_lm.models.deepseek_v41.packed_bf16 import unpack_bf16_weight

    full_head_bf16 = unpack_bf16_weight(
        model_full.lm_head.weight,
        model_full.lm_head.exponent_base,
        model_full.lm_head.row_offsets,
        model_full.lm_head.exception_entries,
    )
    full_mk_w = model_full.mtp.markov_head.head.weight

    shard_models = []
    for r in range(2):
        m_r = Model(args)
        _init_weights(m_r, seed=131)
        m_r.lm_head.local_vocab_size = half_v
        m_r.lm_head.sharding_group = SimpleNamespace(size=lambda: 2, rank=lambda _r=r: _r)
        m_r.lm_head.load_bf16(full_head_bf16[r * half_v : (r + 1) * half_v])
        m_r.mtp.markov_head.head = nn.Linear(args.dspark_markov_rank, half_v, bias=False)
        m_r.mtp.markov_head.head.weight = full_mk_w[r * half_v : (r + 1) * half_v]
        m_r.mtp.sharding_group = SimpleNamespace(size=lambda: 2, rank=lambda _r=r: _r)
        shard_models.append(m_r)

    hidden_nb = mx.contiguous(hidden.swapaxes(0, 1))
    base_shards = [
        m_r.lm_head._project_local(hidden_nb.reshape(-1, args.hidden_size))
        .reshape(n_draft, b, half_v)
        .astype(mx.float32)
        for m_r in shard_models
    ]
    step_counter = [0]

    def _fake_all_gather(local_top2: mx.array, group: object = None) -> mx.array:
        del group
        step_i = step_counter[0]
        step_counter[0] += 1
        # local_top2 is rank 0's output; compute rank 1's output for the same step.
        m_emb = shard_models[1].mtp.markov_head.embed_tokens(
            anchors if step_i == 0 else prev_list[-1]
        )
        bias_1 = (
            m_emb.astype(shard_models[1].mtp.markov_head.head.weight.dtype)
            @ shard_models[1].mtp.markov_head.head.weight.T
        )
        top2_r1 = ops.dsv41_top2_argmax(
            base_shards[1][step_i] + bias_1.astype(mx.float32),
            vocab_offset=half_v,
            valid_cols=half_v,
        )
        combined = mx.concatenate([local_top2, top2_r1], axis=0)
        from vllm_metal.v1.spec_decode.dspark_embedded import _resolve_sharded_top2_margin

        win, _ = _resolve_sharded_top2_margin(
            combined.reshape(2, b, 3), vocab_size=args.vocab_size
        )
        prev_list.append(win)
        return combined

    prev_list: list[mx.array] = []
    stub_runner_r0 = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=spec,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
        model_config=SimpleNamespace(max_model_len=256, dtype="bfloat16"),
        kv_cache_dtype=mx.bfloat16,
        _forward_model=shard_models[0],
        _spec_decode_controller=ctrl,
    )
    proposer_r0 = DSparkEmbeddedProposer(stub_runner_r0)  # type: ignore[arg-type]
    monkeypatch.setattr(mx.distributed, "all_gather", _fake_all_gather)
    sharded_toks, sharded_conf, sharded_marg = proposer_r0._markov_readout(
        head_hidden, hidden, anchors, n_draft=n_draft
    )
    mx.eval(sharded_toks, sharded_conf, sharded_marg)
    assert mx.array_equal(sharded_toks, ref_toks)
    assert sharded_marg is not None
    assert mx.allclose(sharded_marg, ref_marg, atol=1e-4, rtol=1e-4)
    assert mx.allclose(sharded_conf, ref_conf, atol=1e-5, rtol=1e-5)


def test_wave14_c4_scale_and_max_draft_b4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_metal.v1.spec_decode.dspark_embedded import _step_cost_factor

    # Verify c4_scale applies strictly to num_reqs >= 4, while c4_scale=0.0 preserves
    # 1.0 + 0.76 / 4.0 and num_reqs=1 / num_reqs=2 stay controlled by c1_scale / c2_scale.
    assert _step_cost_factor(
        12, num_reqs=4, row_cost=0.034, k_draft=5, c1_scale=1.32, c2_scale=1.54, c4_scale=0.55
    ) == pytest.approx(1.0 + 12.0 * (0.034 * 0.55), rel=1e-12)
    assert _step_cost_factor(
        12, num_reqs=4, row_cost=0.034, k_draft=5, c1_scale=1.32, c2_scale=1.54, c4_scale=0.0
    ) == pytest.approx(1.0 + 12.0 * (0.034 * (1.0 + 0.76 / 4.0)), rel=1e-12)
    assert _step_cost_factor(
        4, num_reqs=1, row_cost=0.034, k_draft=5, c1_scale=1.32, c2_scale=1.54, c4_scale=0.55
    ) == pytest.approx(1.0 + 4.0 * (0.034 * 1.32), rel=1e-12)
    assert _step_cost_factor(
        6, num_reqs=2, row_cost=0.034, k_draft=5, c1_scale=1.32, c2_scale=1.54, c4_scale=0.55
    ) == pytest.approx(1.0 + 6.0 * (0.034 * 1.54), rel=1e-12)

    args = _make_tiny_args(with_mtp=True)
    model = Model(args)
    _init_weights(model, seed=141)
    ctrl = SpeculativeDecodeController()
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=5,
        enable_adaptive_verification=True,
        draft_sample_method="greedy",
        rejection_sample_method="block",
    )
    stub_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=spec,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
        model_config=SimpleNamespace(max_model_len=512, dtype="bfloat16"),
        kv_cache_dtype=mx.bfloat16,
        _forward_model=model,
        _spec_decode_controller=ctrl,
    )

    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_ROW_COST", "0.034")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C1_SCALE", "1.32")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C2_SCALE", "1.54")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C4_SCALE", "0.0")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU", "0.12")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU_B4", "0.11")
    monkeypatch.setenv("VLLM_METAL_DSPARK_MAX_DRAFT_B4", "3")
    proposer_base = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]

    # pos 0: 0.68, pos 1: 0.40 (s=0.272), pos 2: 0.48 (s=0.13056 >= 0.11), pos 3/4: 0.95.
    p_row = [0.68, 0.40, 0.48, 0.95, 0.95]
    counts_base = proposer_base._allocate_adaptive_counts(
        ["r0", "r1", "r2", "r3"],
        np.array([p_row] * 4, dtype=np.float64),
        [3, 3, 3, 3],
    )
    assert counts_base == [2, 2, 2, 2]

    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C4_SCALE", "0.55")
    proposer_tuned = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
    assert proposer_tuned.c4_scale == pytest.approx(0.55)
    assert proposer_tuned.max_draft_b4 == 3
    counts_tuned = proposer_tuned._allocate_adaptive_counts(
        ["r0", "r1", "r2", "r3"],
        np.array([p_row] * 4, dtype=np.float64),
        [3, 3, 3, 3],
    )
    assert counts_tuned == [3, 3, 3, 3]


def test_wave15_top2_bias_stochastic_guard_and_lockstep_verify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_metal.metal import get_ops
    from vllm_metal.v1.spec_decode.runtime import PagedDecodeSegment

    ops = get_ops()

    # 1. ops.dsv41_top2_argmax(..., bias=...) bit-exact parity on V=64640 (sliced + aligned) and V=131.
    mx.random.seed(1501)
    for dt in (mx.bfloat16, mx.float16, mx.float32):
        base_all = (mx.random.normal((3, 2, 64640)) * 2.0).astype(dt)
        bias_v = (mx.random.normal((2, 64640)) * 0.5).astype(dt)
        mx.eval(base_all, bias_v)
        base_slice = base_all[2]
        got = ops.dsv41_top2_argmax(
            base_slice, vocab_offset=64640, valid_cols=64640, bias=bias_v
        )
        ref = ops.dsv41_top2_argmax(
            base_slice.astype(mx.float32) + bias_v.astype(mx.float32),
            vocab_offset=64640,
            valid_cols=64640,
        )
        mx.eval(got, ref)
        assert mx.array_equal(got, ref), f"top2_argmax bias mismatch on V=64640 dtype={dt}"

        base_unaligned = (mx.random.normal((3, 131)) * 2.0).astype(dt)
        bias_unaligned = (mx.random.normal((3, 131)) * 0.5).astype(dt)
        mx.eval(base_unaligned, bias_unaligned)
        got_u = ops.dsv41_top2_argmax(
            base_unaligned, vocab_offset=100, valid_cols=129, bias=bias_unaligned
        )
        ref_u = ops.dsv41_top2_argmax(
            base_unaligned.astype(mx.float32) + bias_unaligned.astype(mx.float32),
            vocab_offset=100,
            valid_cols=129,
        )
        mx.eval(got_u, ref_u)
        assert mx.array_equal(got_u, ref_u), f"top2_argmax bias mismatch on V=131 dtype={dt}"

    # 2. Stochastic guard in _allocate_adaptive_counts disables coalesced c4_scale and enforces dead_tau >= 0.20 at B >= 4.
    args = _make_tiny_args(with_mtp=True)
    model = Model(args)
    _init_weights(model, seed=1502)
    ctrl = SpeculativeDecodeController()
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=5,
        enable_adaptive_verification=True,
        draft_sample_method="greedy",
        rejection_sample_method="block",
    )
    stub_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=spec,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
        model_config=SimpleNamespace(max_model_len=512, dtype="bfloat16"),
        kv_cache_dtype=mx.bfloat16,
        _forward_model=model,
        _spec_decode_controller=ctrl,
    )
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_ROW_COST", "0.034")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C1_SCALE", "1.32")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C2_SCALE", "1.38")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C4_SCALE", "0.52")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU", "0.12")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU_B4", "0.11")
    monkeypatch.setenv("VLLM_METAL_DSPARK_MAX_DRAFT_B4", "0")
    proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]

    # pos 0: 0.70, pos 1: 0.27 (s=0.189 in [0.11, 0.20) -> cut at pos1 only when stochastic dead_tau >= 0.20).
    p_row = [0.70, 0.27, 0.90, 0.90, 0.90]
    counts_greedy = proposer._allocate_adaptive_counts(
        ["r0", "r1", "r2", "r3"],
        np.array([p_row] * 4, dtype=np.float64),
        [5, 5, 5, 5],
        stochastic=False,
    )
    counts_stoch = proposer._allocate_adaptive_counts(
        ["r0", "r1", "r2", "r3"],
        np.array([p_row] * 4, dtype=np.float64),
        [5, 5, 5, 5],
        stochastic=True,
    )
    assert all(c >= 2 for c in counts_greedy)
    assert counts_stoch == [1, 1, 1, 1]

    # 3. Lockstep deterministic verify_greedy(..., step_seed=12345) across two simulated ranks.
    stoch_ctrl = SpeculativeDecodeController(allow_stochastic=True, use_block_verification=True)
    logits = mx.array(
        [[[1.2, 0.9, 0.4, -0.5, 0.1]] * 6], dtype=mx.bfloat16
    )
    state = SimpleNamespace(
        sampling_params=SimpleNamespace(
            temperature=1.0,
            top_k=0,
            top_p=0.95,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            num_logprobs=None,
            allowed_token_ids=None,
            bad_words_token_ids=None,
            logit_bias=None,
            min_tokens=0,
        ),
        generated_tokens=4,
        generator=None,
    )
    seg = PagedDecodeSegment(
        req_id="r0",
        input_token_ids=(0, 1, 2, 3, 4, 0),
        start_row=0,
        num_query_tokens=6,
        draft_token_ids=(1, 2, 3, 4, 0),
        cache_start_pos=4,
        block_ids=((0,),),
    )
    out_r0 = stoch_ctrl.verify_greedy(logits, [("r0", state)], (seg,), step_seed=12345)
    out_r1 = stoch_ctrl.verify_greedy(logits, [("r0", state)], (seg,), step_seed=12345)
    assert out_r0 == out_r1
    assert 1 <= len(out_r0[0]) <= 6


def test_wave16_greedy_logit_bonus_and_stochastic_scale_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_metal.v1.spec_decode.dspark_embedded import (
        DSparkEmbeddedProposer,
        _OnlineAcceptanceEstimator,
    )
    from vllm_metal.v1.spec_decode.runtime import SpeculativeDecodeController

    # 1. Default predict(feats) stays invariant; greedy_mask only lifts greedy rows when bonus > 0.
    est = _OnlineAcceptanceEstimator(num_steps=5)
    feats = np.full((2, 5), 0.5, dtype=np.float64)
    p_base = est.predict(feats)
    p_zero = est.predict(feats, greedy_mask=[True, False], greedy_bonus_scale=0.0)
    p_greedy = est.predict(feats, greedy_mask=[True, False], greedy_bonus_scale=1.0)
    np.testing.assert_allclose(p_zero, p_base, atol=1e-12)
    np.testing.assert_allclose(p_greedy[1], p_base[1], atol=1e-12)
    assert np.all(p_greedy[0] > p_base[0])

    # 2. Stochastic cost-scale and B>=4 dead-tau overrides lift stochastic counts over defaults.
    args = _make_tiny_args(with_mtp=True)
    model = Model(args)
    _init_weights(model, seed=1601)
    ctrl = SpeculativeDecodeController()
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=5,
        enable_adaptive_verification=True,
        draft_sample_method="greedy",
        rejection_sample_method="block",
    )
    stub_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=spec,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
        model_config=SimpleNamespace(max_model_len=512, dtype="bfloat16"),
        kv_cache_dtype=mx.bfloat16,
        _forward_model=model,
        _spec_decode_controller=ctrl,
    )
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_ROW_COST", "0.034")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C1_SCALE", "1.32")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C2_SCALE", "1.26")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C4_SCALE", "0.36")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU", "0.12")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU_B4", "0.09")
    monkeypatch.setenv("VLLM_METAL_DSPARK_MAX_DRAFT_B4", "0")

    p_row = [0.70, 0.25, 0.90, 0.90, 0.90]
    proposer_default = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
    assert proposer_default.c2_stoch_scale == pytest.approx(0.0)
    assert proposer_default.c4_stoch_scale == pytest.approx(0.0)
    assert proposer_default.dead_rows_tau_b4_stoch == pytest.approx(0.20)
    counts_default_b4 = proposer_default._allocate_adaptive_counts(
        ["r0", "r1", "r2", "r3"],
        np.array([p_row] * 4, dtype=np.float64),
        [5, 5, 5, 5],
        stochastic=True,
    )
    assert counts_default_b4 == [1, 1, 1, 1]

    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C2_STOCH_SCALE", "0.85")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C4_STOCH_SCALE", "0.72")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU_B4_STOCH", "0.16")
    proposer_tuned = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
    assert proposer_tuned.c2_stoch_scale == pytest.approx(0.85)
    assert proposer_tuned.c4_stoch_scale == pytest.approx(0.72)
    assert proposer_tuned.dead_rows_tau_b4_stoch == pytest.approx(0.16)
    counts_tuned_b4 = proposer_tuned._allocate_adaptive_counts(
        ["r0", "r1", "r2", "r3"],
        np.array([p_row] * 4, dtype=np.float64),
        [5, 5, 5, 5],
        stochastic=True,
    )
    assert counts_tuned_b4 == [2, 2, 2, 2]


def test_wave17_max_draft_b4_stoch_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_metal.v1.spec_decode.proposer import ProposeContext
    from vllm_metal.v1.spec_decode.runtime import (
        PagedDecodeSegment,
        SpeculativeDecodeController,
    )

    args = _make_tiny_args(with_mtp=True)
    model = Model(args)
    _init_weights(model, seed=1703)
    ctrl = SpeculativeDecodeController()
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=5,
        enable_adaptive_verification=True,
        draft_sample_method="greedy",
        rejection_sample_method="block",
    )
    stub_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=spec,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
        model_config=SimpleNamespace(max_model_len=512, dtype="bfloat16"),
        kv_cache_dtype=mx.bfloat16,
        _forward_model=model,
        _spec_decode_controller=ctrl,
    )
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_ROW_COST", "0.034")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C4_SCALE", "0.54")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C4_STOCH_SCALE", "0.90")
    monkeypatch.setenv("VLLM_METAL_DSPARK_MAX_DRAFT_B4", "4")
    monkeypatch.setenv("VLLM_METAL_DSPARK_MAX_DRAFT_B4_STOCH", "3")

    proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
    assert proposer.max_draft_b4 == 4
    assert proposer.max_draft_b4_stoch == 3
    proposer.storage = SimpleNamespace(buffers=())
    proposer.mtp_views = ()
    proposer._group_by_layer = (0,) * len(proposer.mtp.layers)
    proposer._block_size = 16

    seen_n_draft: list[int] = []

    def fake_run_draft(
        anchors,
        end_positions,
        block_ids_list,
        *,
        n_draft: int,
        replay_starts=None,
    ):
        del end_positions, block_ids_list, replay_starts
        seen_n_draft.append(int(n_draft))
        b = len(anchors)
        return (
            mx.ones((b, n_draft), dtype=mx.int32),
            mx.full((b, n_draft), 4.0, dtype=mx.float32),
            mx.full((b, n_draft), 4.0, dtype=mx.float32),
        )

    monkeypatch.setattr(proposer, "_run_draft", fake_run_draft)
    monkeypatch.setattr(proposer, "_ingest_committed", lambda _ctx: None)
    monkeypatch.setattr(proposer, "_observe_verified_step", lambda _ctx: None)

    for rid in ("r0", "r1", "r2", "r3"):
        proposer._valid_ends[rid] = 5

    def make_ctx(temp: float) -> ProposeContext:
        decode_reqs = []
        decode_segments = []
        req_states = {}
        for idx, rid in enumerate(("r0", "r1", "r2", "r3")):
            state = SimpleNamespace(
                token_ids=[1, 2, 3, 4, 5, 6],
                generated_tokens=1,
                block_ids=((idx,),),
                decoder_floor=0,
                sampling_params=SamplingParams(
                    temperature=temp,
                    top_p=0.95,
                    max_tokens=128,
                ),
            )
            decode_reqs.append((rid, state))
            req_states[rid] = state
            decode_segments.append(
                PagedDecodeSegment(
                    req_id=rid,
                    input_token_ids=(6,),
                    start_row=idx,
                    num_query_tokens=1,
                    draft_token_ids=(),
                    cache_start_pos=5,
                    block_ids=((idx,),),
                )
            )
        return ProposeContext(
            target_hidden_states=None,
            target_aux_hidden_states=(),
            decode_reqs=decode_reqs,
            decode_segments=decode_segments,
            decode_token_ids=[[6]] * 4,
            prefill_reqs=[],
            prefill_token_ids=[],
            prefill_result_modes=[],
            request_states=req_states,
            cu_seqlens=[0, 1, 2, 3, 4],
            num_decode_segments=4,
            num_speculative_tokens=5,
            finished_req_ids=set(),
        )

    out_greedy = proposer.propose(make_ctx(0.0))
    out_stoch = proposer.propose(make_ctx(1.0))
    assert seen_n_draft == [4, 3]
    assert out_greedy is not None and all(
        1 <= len(toks) <= 4 for toks in out_greedy.draft_token_ids
    )
    assert out_stoch is not None and all(
        1 <= len(toks) <= 3 for toks in out_stoch.draft_token_ids
    )


def test_wave18_stoch_calibration_verify_caps_and_fp8_draft_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlx_lm.models.deepseek_v41.packed_bf16 import PackedBF16LMHead

    from vllm_metal.v1.spec_decode.dspark_embedded import _OnlineAcceptanceEstimator

    # 1. Estimator stochastic margin bonus is isolated to non-greedy rows (~greedy_mask).
    est = _OnlineAcceptanceEstimator(5)
    feats = np.zeros((2, 4), dtype=np.float64)
    p_base = est.predict(feats, greedy_mask=[True, False], greedy_bonus_scale=0.0, stoch_bonus_scale=0.0)
    p_stoch = est.predict(feats, greedy_mask=[True, False], greedy_bonus_scale=0.0, stoch_bonus_scale=0.65)
    np.testing.assert_allclose(p_stoch[0], p_base[0], atol=1e-12)
    assert np.all(p_stoch[1] > p_base[1])

    # 2. c1_stoch_scale, max_verify_rows_b2, max_verify_rows_b4_stoch, and fp8_draft_lm_head.
    args = _make_tiny_args(with_mtp=True)
    model = Model(args)
    _init_weights(model, seed=1802)
    assert isinstance(model.lm_head, PackedBF16LMHead)
    mx.random.seed(1803)
    w_bf16 = (mx.random.normal((args.vocab_size, args.hidden_size)) * 0.1).astype(mx.bfloat16)
    mx.eval(w_bf16)
    model.lm_head.weight = w_bf16
    model.lm_head.row_offsets = mx.zeros((1,), dtype=mx.int32)
    model.lm_head.exception_entries = mx.zeros((1,), dtype=mx.int32)
    model.lm_head._has_exceptions = False

    ctrl = SpeculativeDecodeController()
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=5,
        enable_adaptive_verification=True,
        draft_sample_method="greedy",
        rejection_sample_method="block",
    )
    stub_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=spec,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
        model_config=SimpleNamespace(max_model_len=512, dtype="bfloat16"),
        kv_cache_dtype=mx.bfloat16,
        _forward_model=model,
        _spec_decode_controller=ctrl,
    )
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_ROW_COST", "0.034")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C1_SCALE", "1.32")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C1_STOCH_SCALE", "1.05")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C2_SCALE", "1.35")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C2_STOCH_SCALE", "0.85")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C4_SCALE", "0.54")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C4_STOCH_SCALE", "0.78")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU", "0.12")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU_B4", "0.11")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU_B4_STOCH", "0.16")
    monkeypatch.setenv("VLLM_METAL_DSPARK_STOCH_BONUS_SCALE", "0.65")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_MAX_VERIFY_ROWS_B2", "8")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_MAX_VERIFY_ROWS_B4", "0")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_MAX_VERIFY_ROWS_B4_STOCH", "14")
    monkeypatch.setenv("VLLM_METAL_DSPARK_FP8_LM_HEAD", "1")

    proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
    assert proposer.stoch_bonus_scale == pytest.approx(0.65)
    assert proposer.c1_stoch_scale == pytest.approx(1.05)
    assert proposer.max_verify_rows_b2 == 8
    assert proposer.max_verify_rows_b4_stoch == 14
    assert proposer.fp8_draft_lm_head is True

    # Verify max_verify_rows_b2=8 caps B=2 to <=6 draft rows, and max_verify_rows_b4_stoch=14
    # caps stochastic B=4 to <=10 draft rows while leaving greedy B=4 uncapped (all 20).
    hi_probs_b2 = np.full((2, 5), 0.98, dtype=np.float64)
    counts_b2 = proposer._allocate_adaptive_counts(["r0", "r1"], hi_probs_b2, [5, 5], stochastic=True)
    assert sum(counts_b2) <= 6

    hi_probs_b4 = np.full((4, 5), 0.98, dtype=np.float64)
    counts_b4_stoch = proposer._allocate_adaptive_counts(
        ["r0", "r1", "r2", "r3"], hi_probs_b4, [5, 5, 5, 5], stochastic=True
    )
    counts_b4_greedy = proposer._allocate_adaptive_counts(
        ["r0", "r1", "r2", "r3"], hi_probs_b4, [5, 5, 5, 5], stochastic=False
    )
    assert sum(counts_b4_stoch) == 10
    assert sum(counts_b4_greedy) > 10

    # Verify cached MXFP8 draft LM head projection matches MXFP8 dequantized ref
    # and stays close to exact BF16 head (plus argmax parity).
    x_2d = (mx.random.normal((6, args.hidden_size)) * 0.25).astype(mx.bfloat16)
    mx.eval(x_2d)
    logits_fp8 = proposer._project_draft_lm_local(x_2d)
    w_deq = mx.dequantize(
        *mx.quantize(w_bf16, group_size=32, bits=8, mode="mxfp8"),
        group_size=32,
        bits=8,
        mode="mxfp8",
        dtype=mx.bfloat16,
    )
    logits_deq = x_2d @ w_deq.T
    logits_bf16 = model.lm_head._project_local(x_2d)
    mx.eval(logits_fp8, logits_deq, logits_bf16)
    assert proposer._draft_lm_fp8_cache is not None
    assert proposer._draft_lm_fp8_cache[0] == id(w_bf16)
    assert mx.allclose(logits_fp8, logits_deq, atol=1e-2, rtol=1e-2)
    assert mx.allclose(logits_fp8, logits_bf16, atol=8e-2, rtol=8e-2)


def test_wave20_tile_cost_share_and_greedy_effective_dead_rows_tau(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_metal.v1.spec_decode.dspark_embedded import _step_cost_factor

    # Default tile_cost_share=0.30 weights unpadded vs active-request-wave padded rows.
    # For B=4, total_rows=13 has padded_rows=16 -> eff_rows = 0.7 * 13 + 0.3 * 16 = 13.9.
    eff_rc = 0.034 * 0.45
    got_13 = _step_cost_factor(13, num_reqs=4, row_cost=0.034, k_draft=5, c4_scale=0.45)
    assert got_13 == pytest.approx(1.0 + eff_rc * (0.7 * 13.0 + 0.3 * 16.0), rel=1e-12)
    got_16 = _step_cost_factor(16, num_reqs=4, row_cost=0.034, k_draft=5, c4_scale=0.45)
    assert got_16 == pytest.approx(1.0 + eff_rc * 16.0, rel=1e-12)

    args = _make_tiny_args(with_mtp=True)
    model = Model(args)
    _init_weights(model, seed=2001)
    ctrl = SpeculativeDecodeController()
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=5,
        enable_adaptive_verification=True,
        draft_sample_method="greedy",
        rejection_sample_method="block",
    )
    stub_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=spec,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
        model_config=SimpleNamespace(max_model_len=512, dtype="bfloat16"),
        kv_cache_dtype=mx.bfloat16,
        _forward_model=model,
        _spec_decode_controller=ctrl,
    )
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_ROW_COST", "0.034")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C4_SCALE", "0.45")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C4_STOCH_SCALE", "0.78")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU", "0.12")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU_B4", "0.10")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU_B4_STOCH", "0.16")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_MAX_VERIFY_ROWS_B4", "16")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_MAX_VERIFY_ROWS_B4_STOCH", "13")

    proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
    assert proposer.tile_cost_share == pytest.approx(0.30)

    # Greedy eff_rc = 0.034 * 0.45 = 0.0153 -> effective_dead_rows_tau = 0.0306 / 1.0459 ~= 0.0293.
    # s = [0.65, 0.3575, 0.143, 0.1287] stays >= 0.0293 greedily (completing wave m=12) but < 0.16 stochastically.
    p_row = [0.65, 0.55, 0.40, 0.90, 0.05]
    counts_greedy = proposer._allocate_adaptive_counts(
        ["r0", "r1", "r2", "r3"],
        np.array([p_row] * 4, dtype=np.float64),
        [5, 5, 5, 5],
        stochastic=False,
    )
    counts_stoch = proposer._allocate_adaptive_counts(
        ["r0", "r1", "r2", "r3"],
        np.array([p_row] * 4, dtype=np.float64),
        [5, 5, 5, 5],
        stochastic=True,
    )
    assert sum(counts_greedy) > sum(counts_stoch)
    assert all(c >= 3 for c in counts_greedy) and 4 + sum(counts_greedy) <= 16
    assert 4 + sum(counts_stoch) <= 13


def test_wave23_explicit_b4_dead_tau_unclamped_and_b2_stoch_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_metal.v1.spec_decode.proposer import ProposeContext
    from vllm_metal.v1.spec_decode.runtime import (
        PagedDecodeSegment,
        SpeculativeDecodeController,
    )

    args = _make_tiny_args(with_mtp=True)
    model = Model(args)
    _init_weights(model, seed=2301)
    ctrl = SpeculativeDecodeController()
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=5,
        enable_adaptive_verification=True,
        draft_sample_method="greedy",
        rejection_sample_method="block",
    )
    stub_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=spec,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
        model_config=SimpleNamespace(max_model_len=512, dtype="bfloat16"),
        kv_cache_dtype=mx.bfloat16,
        _forward_model=model,
        _spec_decode_controller=ctrl,
    )
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_ROW_COST", "0.034")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_TILE_COST_SHARE", "0.0")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C2_SCALE", "1.32")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C4_SCALE", "0.54")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C2_STOCH_SCALE", "1.18")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_C4_STOCH_SCALE", "1.05")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU", "0.12")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU_B4", "0.11")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU_B2_STOCH", "0.24")
    monkeypatch.setenv("VLLM_METAL_DSPARK_DEAD_ROWS_TAU_B4_STOCH", "0.22")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_MAX_VERIFY_ROWS_B2", "10")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_MAX_VERIFY_ROWS_B2_STOCH", "8")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_MAX_VERIFY_ROWS_B4", "0")
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_MAX_VERIFY_ROWS_B4_STOCH", "0")
    monkeypatch.setenv("VLLM_METAL_DSPARK_MAX_DRAFT_B2", "0")
    monkeypatch.setenv("VLLM_METAL_DSPARK_MAX_DRAFT_B2_STOCH", "2")

    proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
    assert proposer.dead_rows_tau_b2_stoch == pytest.approx(0.24)
    assert proposer.max_draft_b2_stoch == 2
    assert proposer.max_verify_rows_b2_stoch == 8

    # At B=4 greedy with eff_rc = 0.034 * 0.54 = 0.01836, the generic cost clamp
    # is ~0.0348. Explicit DEAD_ROWS_TAU_B4=0.11 must NOT be clamped below 0.11:
    # s = [0.45, 0.1575, 0.102375, 0.0921375, 0.08292375] drops < 0.11 at step 3
    # while staying profitable under rate optimization (0.102375 / 0.01836 > 5.27).
    p_row_b4 = [0.45, 0.35, 0.65, 0.90, 0.90]
    counts_b4_explicit = proposer._allocate_adaptive_counts(
        ["r0", "r1", "r2", "r3"],
        np.array([p_row_b4] * 4, dtype=np.float64),
        [5, 5, 5, 5],
        stochastic=False,
    )
    assert counts_b4_explicit == [2, 2, 2, 2]

    proposer.dead_rows_tau_b4 = -1.0
    counts_b4_clamped = proposer._allocate_adaptive_counts(
        ["r0", "r1", "r2", "r3"],
        np.array([p_row_b4] * 4, dtype=np.float64),
        [5, 5, 5, 5],
        stochastic=False,
    )
    assert all(c >= 3 for c in counts_b4_clamped)

    # At B=2, DEAD_ROWS_TAU_B2_STOCH=0.24 truncates s=[0.70, 0.35, 0.1575, ...] at 2,
    # while MAX_VERIFY_ROWS_B2_STOCH=8 limits high-acceptance B=2 stochastic to <= 6 draft rows.
    p_row_b2 = [0.70, 0.50, 0.45, 0.90, 0.90]
    counts_b2_stoch = proposer._allocate_adaptive_counts(
        ["r0", "r1"],
        np.array([p_row_b2] * 2, dtype=np.float64),
        [5, 5],
        stochastic=True,
    )
    assert counts_b2_stoch == [2, 2]

    p_row_hi = [0.95, 0.95, 0.95, 0.95, 0.95]
    counts_b2_hi_greedy = proposer._allocate_adaptive_counts(
        ["r0", "r1"],
        np.array([p_row_hi] * 2, dtype=np.float64),
        [5, 5],
        stochastic=False,
    )
    counts_b2_hi_stoch = proposer._allocate_adaptive_counts(
        ["r0", "r1"],
        np.array([p_row_hi] * 2, dtype=np.float64),
        [5, 5],
        stochastic=True,
    )
    assert 2 + sum(counts_b2_hi_greedy) == 10
    assert 2 + sum(counts_b2_hi_stoch) == 8

    # Verify MAX_DRAFT_B2_STOCH caps stochastic B=2 in propose() without capping greedy B=2.
    proposer.storage = SimpleNamespace(buffers=())
    proposer.mtp_views = ()
    proposer._group_by_layer = (0,) * len(proposer.mtp.layers)
    proposer._block_size = 16
    seen_n_draft: list[int] = []

    def fake_run_draft(
        anchors,
        end_positions,
        block_ids_list,
        *,
        n_draft: int,
        replay_starts=None,
    ):
        del end_positions, block_ids_list, replay_starts
        seen_n_draft.append(int(n_draft))
        b = len(anchors)
        return (
            mx.ones((b, n_draft), dtype=mx.int32),
            mx.full((b, n_draft), 4.0, dtype=mx.float32),
            mx.full((b, n_draft), 4.0, dtype=mx.float32),
        )

    monkeypatch.setattr(proposer, "_run_draft", fake_run_draft)
    monkeypatch.setattr(proposer, "_ingest_committed", lambda _ctx: None)
    monkeypatch.setattr(proposer, "_observe_verified_step", lambda _ctx: None)
    for rid in ("r0", "r1"):
        proposer._valid_ends[rid] = 5

    def make_b2_ctx(temp: float) -> ProposeContext:
        decode_reqs = []
        decode_segments = []
        req_states = {}
        for idx, rid in enumerate(("r0", "r1")):
            state = SimpleNamespace(
                token_ids=[1, 2, 3, 4, 5, 6],
                generated_tokens=1,
                block_ids=((idx,),),
                decoder_floor=0,
                sampling_params=SamplingParams(
                    temperature=temp,
                    top_p=0.95,
                    max_tokens=128,
                ),
            )
            decode_reqs.append((rid, state))
            req_states[rid] = state
            decode_segments.append(
                PagedDecodeSegment(
                    req_id=rid,
                    input_token_ids=(6,),
                    start_row=idx,
                    num_query_tokens=1,
                    draft_token_ids=(),
                    cache_start_pos=5,
                    block_ids=((idx,),),
                )
            )
        return ProposeContext(
            target_hidden_states=None,
            target_aux_hidden_states=(),
            decode_reqs=decode_reqs,
            decode_segments=decode_segments,
            decode_token_ids=[[6], [6]],
            prefill_reqs=[],
            prefill_token_ids=[],
            prefill_result_modes=[],
            request_states=req_states,
            cu_seqlens=[0, 1, 2],
            num_decode_segments=2,
            num_speculative_tokens=5,
            finished_req_ids=set(),
        )

    out_b2_greedy = proposer.propose(make_b2_ctx(0.0))
    out_b2_stoch = proposer.propose(make_b2_ctx(1.0))
    assert len(seen_n_draft) == 2
    assert seen_n_draft[0] >= 4
    assert seen_n_draft[1] == 2
    assert out_b2_greedy is not None and all(
        len(toks) >= 4 for toks in out_b2_greedy.draft_token_ids
    )
    assert out_b2_stoch is not None and all(
        1 <= len(toks) <= 2 for toks in out_b2_stoch.draft_token_ids
    )


def test_wave21_deferred_ingest_flush_single_eval_in_propose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = _make_tiny_args(with_mtp=True)
    model = Model(args)
    _init_weights(model, seed=2123)
    plan = DSV41Plan.from_config(args)
    ctrl = SpeculativeDecodeController()
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=3,
        enable_adaptive_verification=False,
        draft_sample_method="greedy",
        rejection_sample_method="standard",
    )
    stub_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=spec,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
        model_config=SimpleNamespace(max_model_len=256, dtype="bfloat16"),
        kv_cache_dtype=mx.bfloat16,
        _forward_model=model,
        _spec_decode_controller=ctrl,
    )
    proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
    specs = plan.cache_layer_configs(16)
    specs.update(proposer.kv_layer_configs(16))
    cfg = _grouping_config(16, 256)
    groups = get_kv_cache_groups(cfg, specs)
    kv_cfg = get_kv_cache_config_from_groups(cfg, groups, num_blocks=64)
    kv_cfg.kv_cache_layout = "LBNHC"
    runtime = DSV41PagedAttentionRuntime(plan, mx.bfloat16)
    runtime.initialize_from_config(kv_cfg)
    runtime.patch_model(model)
    proposer.bind_dsv41_cache(runtime.storage, kv_cache_config=kv_cfg, max_model_len=256)
    try:
        bt = _alloc_tables(runtime, 0, 16)
        st = _req_state(token_ids=[5, 6, 7, 8], block_ids=tuple(tuple(g) for g in bt))
        aux_pref = tuple(
            mx.ones((3, args.hidden_size), dtype=mx.bfloat16) * 0.05
            for _ in args.dspark_target_layer_ids
        )
        prefill = SimpleNamespace(req_id="r0", token_ids=[5, 6, 7], start_pos=0, block_ids=bt)
        ctx_pref = ProposeContext(
            target_hidden_states=None,
            target_aux_hidden_states=aux_pref,
            decode_reqs=[],
            decode_segments=(),
            decode_token_ids=(),
            prefill_reqs=[prefill],  # type: ignore[list-item]
            prefill_token_ids=[8],
            prefill_result_modes=["final"],
            request_states={"r0": st},  # type: ignore[dict-item]
            cu_seqlens=[0, 3],
            num_decode_segments=0,
            num_speculative_tokens=3,
            finished_req_ids=set(),
        )
        monkeypatch.setattr(
            proposer.controller,
            "draft_eligible_requests",
            lambda *a, **k: [("r0", st)],
        )
        monkeypatch.setenv("VLLM_METAL_DSPARK_TAU", "0.0")
        # Step 1 warms _cached_noise_vec and _cached_pre_mix[1].
        out1 = proposer.propose(ctx_pref)
        assert out1 is not None

        # Step 2 (steady-state decode): verify overlapped async_eval flushes for
        # ingest, MTP layer 0, and readout pre-eval, plus a single mx.eval covering
        # only draft outputs + mtp_views (not all target storage buffers).
        st.token_ids.append(9)
        seg = PagedDecodeSegment(
            req_id="r0",
            block_ids=tuple(tuple(g) for g in bt),
            cache_start_pos=3,
            input_token_ids=[8],
            draft_token_ids=[],
            start_row=0,
            num_query_tokens=1,
        )
        aux_dec = tuple(
            mx.ones((1, args.hidden_size), dtype=mx.bfloat16) * 0.05
            for _ in args.dspark_target_layer_ids
        )
        ctx_dec = ProposeContext(
            target_hidden_states=None,
            target_aux_hidden_states=aux_dec,
            decode_reqs=[("r0", st)],  # type: ignore[list-item]
            decode_segments=(seg,),
            decode_token_ids=([9],),
            prefill_reqs=[],
            prefill_token_ids=[],
            prefill_result_modes=[],
            request_states={"r0": st},  # type: ignore[dict-item]
            cu_seqlens=[0, 1],
            num_decode_segments=1,
            num_speculative_tokens=3,
            finished_req_ids=set(),
        )

        async_calls: list[int] = []
        sync_calls: list[tuple[mx.array, ...]] = []
        orig_async_eval = mx.async_eval
        orig_eval = mx.eval

        def _spy_async_eval(*arrs: mx.array):
            async_calls.append(len(arrs))
            return orig_async_eval(*arrs)

        def _spy_eval(*arrs: mx.array):
            sync_calls.append(arrs)
            return orig_eval(*arrs)

        monkeypatch.setattr(mx, "async_eval", _spy_async_eval)
        monkeypatch.setattr(mx, "eval", _spy_eval)
        out2 = proposer.propose(ctx_dec)
        assert out2 is not None
        assert len(out2.draft_token_ids[0]) == 3
        expected_async = [len(proposer.mtp_views or ())]
        if len(proposer.mtp.layers) > 1:
            expected_async.append(5 if proposer.mtp.args.hc_mult == 4 else 2)
        expected_async.append(2)
        assert async_calls == expected_async
        assert len(sync_calls) == 1
        assert len(sync_calls[0]) == 3 + len(proposer.mtp_views or ())
        target_storage_ids = {id(buf) for buf in runtime.storage.buffers}
        assert all(id(arr) not in target_storage_ids for arr in sync_calls[0])
        assert proposer._defer_ingest_flush is False
    finally:
        runtime.release_kv_memory()




def test_wave24_prepared_stoch_verify_matches_verify_greedy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_metal.v1.model_runner import MetalModelRunner, _PagedForwardState
    from vllm_metal.v1.spec_decode.runtime import SpeculativeDecodeController

    logits = mx.array(
        [[
            [1.4, 0.9, 0.3, -0.5, 0.1],
            [0.2, 1.6, 0.7, -0.2, 0.4],
            [-0.1, 0.5, 1.8, 0.9, 0.0],
            [0.6, 0.8, 0.2, 1.5, -0.3],
            [0.4, 0.7, 0.1, -0.4, 1.7],
            [1.1, 0.6, -0.2, 0.3, 0.8],
        ]],
        dtype=mx.bfloat16,
    )
    stoch_state = _req_state(temperature=1.0, top_p=0.95)
    greedy_state = _req_state(temperature=0.0)
    reqs = [("r0", stoch_state), ("r1", greedy_state)]
    segs_contig = (
        PagedDecodeSegment("r0", (0, 1, 2), start_row=0, num_query_tokens=3, draft_token_ids=(1, 2), cache_start_pos=4, block_ids=((0,),)),
        PagedDecodeSegment("r1", (1, 3), start_row=3, num_query_tokens=2, draft_token_ids=(3,), cache_start_pos=6, block_ids=((1,),)),
    )
    segs_noncontig = (
        PagedDecodeSegment("r0", (0, 1, 2), start_row=1, num_query_tokens=3, draft_token_ids=(1, 2), cache_start_pos=4, block_ids=((0,),)),
        PagedDecodeSegment("r1", (1, 3), start_row=4, num_query_tokens=2, draft_token_ids=(3,), cache_start_pos=6, block_ids=((1,),)),
    )

    for use_block in (False, True):
        ctrl = SpeculativeDecodeController(allow_stochastic=True, use_block_verification=use_block)
        for segs in (segs_contig, segs_noncontig):
            prepared = ctrl.prepare_stoch_verify(logits[:, :5, :], reqs[:1], (segs[0],), step_seed=12345)
            assert prepared is not None
            got_single = ctrl.finish_stoch_verify(prepared)
            exp_single = ctrl.verify_greedy(logits[:, :5, :], reqs[:1], (segs[0],), step_seed=12345)
            assert got_single == exp_single

            prep_mixed = ctrl.prepare_stoch_verify(logits, reqs, segs, step_seed=12345)
            assert prep_mixed is not None
            got_mixed = ctrl.finish_stoch_verify(prep_mixed)
            exp_mixed = ctrl.verify_greedy(logits, reqs, segs, step_seed=12345)
            assert got_mixed == exp_mixed

    # Verify MetalModelRunner._sample_paged_batch consumes prepared_stoch_verify without logits when elided.
    ctrl = SpeculativeDecodeController(allow_stochastic=True, use_block_verification=True)
    prepared = ctrl.prepare_stoch_verify(
        logits[:, :3, :],
        [("r0", _req_state(temperature=1.0, top_p=0.95))],
        (PagedDecodeSegment("r0", (0, 1, 2), start_row=0, num_query_tokens=3, draft_token_ids=(1, 2), cache_start_pos=4, block_ids=((0,),)),),
        step_seed=777,
    )
    assert prepared is not None
    expected_toks = ctrl.finish_stoch_verify(prepared)

    r0 = _req_state(temperature=1.0, top_p=0.95)
    runner = MetalModelRunner.__new__(MetalModelRunner)
    runner.tp = SimpleNamespace(size=2, rank=1)  # type: ignore[assignment]
    runner._is_vlm = False
    runner._multimodal_adapter = None
    runner._vocab_size = 5
    runner._paged_request_seq_lens = {"r0": 4}
    runner._request_states = {"r0": r0}  # type: ignore[assignment]
    runner._paged_attention_runtime = None
    runner._drafter = None
    runner._native_sampling_enabled = False
    runner._draft_token_ids = None
    runner._structured_output_applier = None  # type: ignore[assignment]
    runner._spec_decode_controller = ctrl
    runner._lockstep_verify_step = 1
    monkeypatch.setattr(runner, "_broadcast_sampled_tokens", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("unexpected broadcast")))

    outputs: dict[str, list[int]] = {}
    batch = SimpleNamespace(
        paged_prefill_entries=[],
        paged_decode_reqs=[("r0", r0)],
        add_output=lambda req_id, toks, _lp=None: outputs.__setitem__(req_id, toks),
    )
    runner._execute_model_state = _PagedForwardState(
        batch=batch,  # type: ignore[arg-type]
        prefill_reqs=[],
        decode_reqs=[("r0", r0)],  # type: ignore[list-item]
        scheduler_output=SimpleNamespace(has_structured_output_requests=False, num_spec_tokens_to_schedule=0, finished_req_ids=set()),  # type: ignore[arg-type]
        logits=None,
        target_hidden_states=None,
        cu_seqlens=[0, 3],
        logits_cu_seqlens=[0, 3],
        decode_segments=prepared.decode_segments,
        num_decode_tokens=3,
        mm_prefill_deltas={},
        prepared_stoch_verify=prepared,
        lockstep_tp_spec_verify=True,
        lockstep_step_seed=777,
    )
    runner._sample_paged_batch(None)
    assert outputs["r0"] == expected_toks[0]
    assert runner._lockstep_verify_step == 1


def test_wave26_propose_async_resolve_parity_rank1_drain_and_block_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_metal.v1.model_runner import MetalModelRunner
    from vllm_metal.v1.spec_decode.dspark_embedded import _PendingDSparkProposal
    from vllm_metal.v1.spec_decode.runtime import (
        SpeculativeDecodeController,
        cached_state_block_ids,
    )

    def _build_env(seed: int):
        args = _make_tiny_args(with_mtp=True)
        model = Model(args)
        _init_weights(model, seed=seed)
        plan = DSV41Plan.from_config(args)
        ctrl = SpeculativeDecodeController()
        spec = SimpleNamespace(
            method="dspark",
            num_speculative_tokens=3,
            enable_adaptive_verification=True,
            draft_sample_method="greedy",
            rejection_sample_method="block",
        )
        runner = SimpleNamespace(
            vllm_config=SimpleNamespace(
                speculative_config=spec,
                cache_config=SimpleNamespace(enable_prefix_caching=False),
            ),
            model_config=SimpleNamespace(max_model_len=256, dtype="bfloat16"),
            kv_cache_dtype=mx.bfloat16,
            _forward_model=model,
            _spec_decode_controller=ctrl,
        )
        prop = DSparkEmbeddedProposer(runner)  # type: ignore[arg-type]
        specs = plan.cache_layer_configs(16)
        specs.update(prop.kv_layer_configs(16))
        cfg = _grouping_config(16, 256)
        groups = get_kv_cache_groups(cfg, specs)
        kv_cfg = get_kv_cache_config_from_groups(cfg, groups, num_blocks=64)
        kv_cfg.kv_cache_layout = "LBNHC"
        rt = DSV41PagedAttentionRuntime(plan, mx.bfloat16)
        rt.initialize_from_config(kv_cfg)
        rt.patch_model(model)
        prop.bind_dsv41_cache(rt.storage, kv_cache_config=kv_cfg, max_model_len=256)
        bt = _alloc_tables(rt, 0, 16)
        return args, rt, prop, bt

    args_sync, rt_sync, prop_sync, bt_sync = _build_env(2601)
    args_async, rt_async, prop_async, bt_async = _build_env(2601)
    try:
        st_sync = _req_state(token_ids=[5, 6, 7, 8], block_ids=[list(g) for g in bt_sync])
        st_async = _req_state(token_ids=[5, 6, 7, 8], block_ids=[list(g) for g in bt_async])

        # 1. Verify cached_state_block_ids + build_decode_segments cache reuse and invalidation.
        b_tup_1 = cached_state_block_ids(st_async)
        b_tup_2 = cached_state_block_ids(st_async)
        assert b_tup_1 is b_tup_2
        build_decode_segments = prop_async.controller.build_decode_segments
        segs = build_decode_segments([("r0", st_async)], {"r0": [1, 2]}, {"r0": 3})
        assert segs[0].block_ids is b_tup_1
        assert segs[0].input_token_ids == (8, 1, 2)
        assert segs[0].cache_start_pos == 3
        st_async.block_ids[0].append(bt_async[0][-1] + 1)
        b_tup_3 = cached_state_block_ids(st_async)
        assert b_tup_3 is not b_tup_1
        st_async.block_ids[0].pop()
        st_async._cached_block_ids_entry = None

        aux_pref = tuple(
            mx.ones((3, args_sync.hidden_size), dtype=mx.bfloat16) * 0.05
            for _ in args_sync.dspark_target_layer_ids
        )
        pref_sync = SimpleNamespace(req_id="r0", token_ids=[5, 6, 7], start_pos=0, block_ids=bt_sync)
        pref_async = SimpleNamespace(req_id="r0", token_ids=[5, 6, 7], start_pos=0, block_ids=bt_async)
        for p in (prop_sync, prop_async):
            monkeypatch.setattr(
                p.controller,
                "draft_eligible_requests",
                lambda *_a, st_map=None, _p=p, **_k: [("r0", st_sync if _p is prop_sync else st_async)],
            )

        ctx_sync = ProposeContext(
            target_hidden_states=None,
            target_aux_hidden_states=aux_pref,
            decode_reqs=[],
            decode_segments=(),
            decode_token_ids=(),
            prefill_reqs=[pref_sync],  # type: ignore[list-item]
            prefill_token_ids=[8],
            prefill_result_modes=["final"],
            request_states={"r0": st_sync},  # type: ignore[dict-item]
            cu_seqlens=[0, 3],
            num_decode_segments=0,
            num_speculative_tokens=3,
            finished_req_ids=set(),
        )
        ctx_async = ProposeContext(
            target_hidden_states=None,
            target_aux_hidden_states=aux_pref,
            decode_reqs=[],
            decode_segments=(),
            decode_token_ids=(),
            prefill_reqs=[pref_async],  # type: ignore[list-item]
            prefill_token_ids=[8],
            prefill_result_modes=["final"],
            request_states={"r0": st_async},  # type: ignore[dict-item]
            cu_seqlens=[0, 3],
            num_decode_segments=0,
            num_speculative_tokens=3,
            finished_req_ids=set(),
        )

        # 2. propose_async + resolve_proposal parity with synchronous propose().
        out_sync = prop_sync.propose(ctx_sync)
        pending = prop_async.propose_async(ctx_async)
        assert isinstance(pending, _PendingDSparkProposal)
        assert prop_async._pending_proposal is pending
        assert "r0" not in prop_async._last_proposed
        out_async = prop_async.resolve_proposal(pending)
        assert prop_async._pending_proposal is None
        assert out_sync == out_async

        # 3. Auto-drain when a second propose_async runs without prior resolve_proposal (Rank 1 pattern).
        st_async.token_ids.append(9)
        seg_dec1 = PagedDecodeSegment(
            req_id="r0",
            block_ids=tuple(tuple(g) for g in bt_async),
            cache_start_pos=3,
            input_token_ids=(8,),
            draft_token_ids=(),
            start_row=0,
            num_query_tokens=1,
        )
        aux_dec = tuple(
            mx.ones((1, args_async.hidden_size), dtype=mx.bfloat16) * 0.05
            for _ in args_async.dspark_target_layer_ids
        )
        ctx_dec1 = ProposeContext(
            target_hidden_states=None,
            target_aux_hidden_states=aux_dec,
            decode_reqs=[("r0", st_async)],  # type: ignore[list-item]
            decode_segments=(seg_dec1,),
            decode_token_ids=([9],),
            prefill_reqs=[],
            prefill_token_ids=[],
            prefill_result_modes=[],
            request_states={"r0": st_async},  # type: ignore[dict-item]
            cu_seqlens=[0, 1],
            num_decode_segments=1,
            num_speculative_tokens=3,
            finished_req_ids=set(),
        )
        p1 = prop_async.propose_async(ctx_dec1)
        assert isinstance(p1, _PendingDSparkProposal)

        observed_prev: list[bool] = []
        orig_obs = prop_async._observe_verified_step

        def _spy_obs(ctx_arg):
            observed_prev.append("r0" in prop_async._last_proposed)
            return orig_obs(ctx_arg)

        monkeypatch.setattr(prop_async, "_observe_verified_step", _spy_obs)
        st_async.token_ids.append(10)
        seg_dec2 = PagedDecodeSegment(
            req_id="r0",
            block_ids=tuple(tuple(g) for g in bt_async),
            cache_start_pos=4,
            input_token_ids=(9,),
            draft_token_ids=(),
            start_row=0,
            num_query_tokens=1,
        )
        ctx_dec2 = ProposeContext(
            target_hidden_states=None,
            target_aux_hidden_states=aux_dec,
            decode_reqs=[("r0", st_async)],  # type: ignore[list-item]
            decode_segments=(seg_dec2,),
            decode_token_ids=([10],),
            prefill_reqs=[],
            prefill_token_ids=[],
            prefill_result_modes=[],
            request_states={"r0": st_async},  # type: ignore[dict-item]
            cu_seqlens=[0, 1],
            num_decode_segments=1,
            num_speculative_tokens=3,
            finished_req_ids=set(),
        )
        p2 = prop_async.propose_async(ctx_dec2)
        assert observed_prev == [True]
        assert isinstance(p2, _PendingDSparkProposal)

        # 4. MetalModelRunner.take_draft_token_ids & __new__ safety.
        fake_runner = MetalModelRunner.__new__(MetalModelRunner)
        fake_runner._draft_token_ids = None
        assert fake_runner.take_draft_token_ids() is None
        fake_runner._drafter = prop_async  # type: ignore[assignment]
        fake_runner._pending_draft_proposal = p2
        taken = fake_runner.take_draft_token_ids()
        assert taken is not None and taken.req_ids == ["r0"]
        assert fake_runner.take_draft_token_ids() is None
    finally:
        rt_sync.release_kv_memory()
        rt_async.release_kv_memory()


def test_wave31_async_propose_rank0_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.v1.outputs import DraftTokenIds
    from vllm_metal.v1.model_runner import MetalModelRunner, _PagedForwardState

    class _SpyDrafter:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def propose(self, ctx: ProposeContext) -> DraftTokenIds:
            self.calls.append("propose")
            return DraftTokenIds(req_ids=["r0"], draft_token_ids=[[11]])

        def propose_async(self, ctx: ProposeContext):
            self.calls.append("propose_async")
            return SimpleNamespace(kind="pending")

        def resolve_proposal(self, pending) -> DraftTokenIds:
            self.calls.append(f"resolve:{pending.kind}")
            return DraftTokenIds(req_ids=["r0"], draft_token_ids=[[11]])

    monkeypatch.setenv("VLLM_METAL_ASYNC_PROPOSE", "1")
    ctrl = SpeculativeDecodeController()
    for tp, expected_calls, expect_pending in (
        (SimpleNamespace(size=2, rank=0), ["propose_async", "resolve:pending"], True),
        (SimpleNamespace(size=2, rank=1), ["propose"], False),
        (None, ["propose_async", "resolve:pending"], True),
    ):
        r0 = _req_state(temperature=0.0)
        drafter = _SpyDrafter()
        runner = MetalModelRunner.__new__(MetalModelRunner)
        runner.tp = tp  # type: ignore[assignment]
        runner._is_vlm = False
        runner._multimodal_adapter = None
        runner._vocab_size = 5
        runner._paged_request_seq_lens = {"r0": 4}
        runner._request_states = {"r0": r0}  # type: ignore[assignment]
        runner._paged_attention_runtime = None
        runner._drafter = drafter  # type: ignore[assignment]
        runner._native_sampling_enabled = False
        runner._draft_token_ids = None
        runner._pending_draft_proposal = None
        runner._structured_output_applier = None  # type: ignore[assignment]
        runner._spec_decode_controller = ctrl
        runner._lockstep_verify_step = 0
        outputs: dict[str, list[int]] = {}
        batch = SimpleNamespace(
            paged_prefill_entries=[],
            paged_decode_reqs=[("r0", r0)],
            add_output=lambda req_id, toks, _lp=None: outputs.__setitem__(req_id, toks),
        )
        runner._execute_model_state = _PagedForwardState(
            batch=batch,  # type: ignore[arg-type]
            prefill_reqs=[],
            decode_reqs=[("r0", r0)],  # type: ignore[list-item]
            scheduler_output=SimpleNamespace(
                has_structured_output_requests=False,
                num_spec_tokens_to_schedule=1,
                finished_req_ids=set(),
            ),  # type: ignore[arg-type]
            logits=None,
            target_hidden_states=None,
            cu_seqlens=[0, 1],
            logits_cu_seqlens=[0, 1],
            decode_segments=(
                PagedDecodeSegment(
                    "r0",
                    (0,),
                    start_row=0,
                    num_query_tokens=1,
                    draft_token_ids=(),
                    cache_start_pos=4,
                    block_ids=((0,),),
                ),
            ),
            num_decode_tokens=1,
            mm_prefill_deltas={},
            greedy_token_ids=mx.zeros((1, 1), dtype=mx.int32),
        )
        runner._sample_paged_batch(None)
        assert (runner._pending_draft_proposal is not None) is expect_pending
        taken = runner.take_draft_token_ids()
        assert taken is not None and taken.draft_token_ids == [[11]]
        assert drafter.calls == expected_calls


def test_wave33_max_draft_b2_does_not_cap_b4(monkeypatch: pytest.MonkeyPatch) -> None:
    args = _make_tiny_args(with_mtp=True)
    model = Model(args)
    _init_weights(model, seed=3301)
    plan = DSV41Plan.from_config(args)
    ctrl = SpeculativeDecodeController()
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=5,
        enable_adaptive_verification=True,
        draft_sample_method="greedy",
        rejection_sample_method="block",
    )
    stub_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=spec,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
        model_config=SimpleNamespace(max_model_len=256, dtype="bfloat16"),
        kv_cache_dtype=mx.bfloat16,
        _forward_model=model,
        _spec_decode_controller=ctrl,
    )
    monkeypatch.setenv("VLLM_METAL_DSPARK_MAX_DRAFT_B2", "4")
    monkeypatch.setenv("VLLM_METAL_DSPARK_MAX_DRAFT_B4", "0")
    monkeypatch.setenv("VLLM_METAL_DSPARK_MAX_DRAFT_B4_STOCH", "3")
    proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]
    specs = plan.cache_layer_configs(16)
    specs.update(proposer.kv_layer_configs(16))
    cfg = _grouping_config(16, 256)
    groups = get_kv_cache_groups(cfg, specs)
    kv_cfg = get_kv_cache_config_from_groups(cfg, groups, num_blocks=64)
    kv_cfg.kv_cache_layout = "LBNHC"
    runtime = DSV41PagedAttentionRuntime(plan, mx.bfloat16)
    runtime.initialize_from_config(kv_cfg)
    runtime.patch_model(model)
    proposer.bind_dsv41_cache(runtime.storage, kv_cache_config=kv_cfg, max_model_len=256)
    try:
        seen_n_draft: list[int] = []
        monkeypatch.setattr(proposer, "_ingest_committed", lambda _ctx: None)
        monkeypatch.setattr(
            proposer.controller,
            "draft_eligible_requests",
            lambda reqs, *_a, **_k: list(reqs),
        )

        def _fake_run_draft(anchors, _ends, _bts, *, n_draft, replay_starts=None):
            del _ends, _bts, replay_starts
            seen_n_draft.append(int(n_draft))
            b = len(anchors)
            return (
                mx.ones((b, n_draft), dtype=mx.int32),
                mx.zeros((b, n_draft), dtype=mx.float32),
                mx.ones((b, n_draft), dtype=mx.float32),
            )

        monkeypatch.setattr(proposer, "_run_draft", _fake_run_draft)
        bt = _alloc_tables(runtime, 0, 16)
        bt_tuples = tuple(tuple(g) for g in bt)

        def _run_case(n_reqs: int, *, temp: float) -> None:
            reqs = []
            req_states = {}
            segs = []
            for idx in range(n_reqs):
                rid = f"r{idx}"
                st = _req_state(
                    token_ids=[5, 6, 7, 8],
                    block_ids=bt_tuples,
                    temperature=temp,
                    top_p=0.95 if temp > 0 else 1.0,
                )
                proposer._valid_ends[rid] = 3
                reqs.append((rid, st))
                req_states[rid] = st
                segs.append(
                    PagedDecodeSegment(
                        req_id=rid,
                        block_ids=bt_tuples,
                        cache_start_pos=2,
                        input_token_ids=(8,),
                        draft_token_ids=(),
                        start_row=idx,
                        num_query_tokens=1,
                    )
                )
            ctx = ProposeContext(
                target_hidden_states=None,
                target_aux_hidden_states=(),
                decode_reqs=reqs,  # type: ignore[arg-type]
                decode_segments=tuple(segs),
                decode_token_ids=tuple([8] for _ in range(n_reqs)),
                prefill_reqs=[],
                prefill_token_ids=[],
                prefill_result_modes=[],
                request_states=req_states,  # type: ignore[dict-item]
                cu_seqlens=list(range(n_reqs + 1)),
                num_decode_segments=n_reqs,
                num_speculative_tokens=5,
                finished_req_ids=set(),
            )
            proposer.propose(ctx)

        _run_case(2, temp=0.0)
        _run_case(4, temp=0.0)
        _run_case(4, temp=1.0)
        assert seen_n_draft == [4, 5, 3]
    finally:
        runtime.release_kv_memory()


def test_wave34_greedy_bonus_scale_b4_only_affects_greedy_bs4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = _make_tiny_args(with_mtp=True)
    model = Model(args)
    _init_weights(model, seed=3402)
    ctrl = SpeculativeDecodeController()
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=5,
        enable_adaptive_verification=True,
        draft_sample_method="greedy",
        rejection_sample_method="block",
    )
    stub_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=spec,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
        model_config=SimpleNamespace(max_model_len=256, dtype="bfloat16"),
        kv_cache_dtype=mx.bfloat16,
        _forward_model=model,
        _spec_decode_controller=ctrl,
    )
    monkeypatch.setenv("VLLM_METAL_DSPARK_GREEDY_BONUS_SCALE", "0.0")
    monkeypatch.setenv("VLLM_METAL_DSPARK_GREEDY_BONUS_SCALE_B4", "0.75")
    monkeypatch.setenv("VLLM_METAL_DSPARK_STOCH_BONUS_SCALE", "0.55")
    proposer = DSparkEmbeddedProposer(stub_runner)  # type: ignore[arg-type]

    seen_calls: list[tuple[int, tuple[bool, ...], float, float]] = []
    seen_probs: list[np.ndarray] = []
    orig_predict = proposer._estimator.predict
    orig_select = proposer._select_draft_tokens

    def _spy_predict(feats, *, greedy_mask=None, greedy_bonus_scale=0.0, stoch_bonus_scale=0.0):
        seen_calls.append(
            (
                int(feats.shape[0]),
                tuple(bool(x) for x in (greedy_mask or ())),
                float(greedy_bonus_scale),
                float(stoch_bonus_scale),
            )
        )
        return orig_predict(
            feats,
            greedy_mask=greedy_mask,
            greedy_bonus_scale=greedy_bonus_scale,
            stoch_bonus_scale=stoch_bonus_scale,
        )

    def _spy_select(*, req_ids, limits, toks_host, probs_np, feats_np, is_copy, stochastic):
        seen_probs.append(probs_np.copy())
        return orig_select(
            req_ids=req_ids,
            limits=limits,
            toks_host=toks_host,
            probs_np=probs_np,
            feats_np=feats_np,
            is_copy=is_copy,
            stochastic=stochastic,
        )

    monkeypatch.setattr(proposer._estimator, "predict", _spy_predict)
    monkeypatch.setattr(proposer, "_select_draft_tokens", _spy_select)

    def _eval_batch(n_reqs: int, temp: float) -> np.ndarray:
        req_ids = [f"r{i}" for i in range(n_reqs)]
        states = [
            _req_state(token_ids=[1, 2, 3], block_ids=((0,),), temperature=temp)
            for _ in range(n_reqs)
        ]
        proposer._finalize_evaluated_proposal(
            req_ids=req_ids,
            states=states,
            limits=[5] * n_reqs,
            copy_proposals=[None] * n_reqs,
            copy_rates=[0.0] * n_reqs,
            toks_host=[[10, 11, 12, 13, 14] for _ in range(n_reqs)],
            raw_conf_np=np.full((n_reqs, 5), 0.2, dtype=np.float64),
            margins_np=np.full((n_reqs, 5), 1.5, dtype=np.float64),
        )
        return seen_probs[-1]

    p_b1 = _eval_batch(1, 0.0)
    p_b2 = _eval_batch(2, 0.0)
    p_b4_greedy = _eval_batch(4, 0.0)
    p_b4_stoch = _eval_batch(4, 1.0)

    assert seen_calls == [
        (1, (True,), 0.0, 0.55),
        (2, (True, True), 0.0, 0.55),
        (4, (True, True, True, True), 0.75, 0.55),
        (4, (False, False, False, False), 0.75, 0.55),
    ]
    # Greedy BS=1 and BS=2 stay at unbonused probability; Greedy BS=4 gets the 0.75 bonus.
    np.testing.assert_allclose(p_b2[0], p_b1[0], atol=1e-12, rtol=1e-12)
    assert np.all(p_b4_greedy[0] > p_b1[0] + 1e-3)
    # Stochastic BS=4 is unaffected by greedy_bonus_scale_b4 (matches unbonused stoch_bonus_scale=0.55).
    feats_st = proposer._estimator.build_features(
        np.full((4, 5), 0.2, dtype=np.float64),
        np.full((4, 5), 1.5, dtype=np.float64),
        temperatures=[1.0] * 4,
    )
    expected_st = orig_predict(
        feats_st, greedy_mask=[False] * 4, greedy_bonus_scale=0.0, stoch_bonus_scale=0.55
    )
    np.testing.assert_allclose(p_b4_stoch, expected_st, atol=1e-12, rtol=1e-12)


def test_wave41_vocab_sharded_stoch_verify_parity() -> None:
    from vllm_metal.v1.model_runner import MetalModelRunner
    from vllm_metal.v1.spec_decode.runtime import (
        PagedDecodeSegment,
        SpeculativeDecodeController,
    )

    ops = get_ops()
    rng = np.random.default_rng(20261217)
    v_local = 64640

    for vocab_size in (129280, 129275):
        # Construct 7 rows with realistic LLM dynamic range so partitioned top-16 packets
        # cover top_p/top_k/min_p without overflow, plus padded tail beyond vocab_size.
        m_rows = 7
        logits_np = rng.normal(loc=-12.0, scale=0.8, size=(m_rows, 2 * v_local)).astype(
            np.float32
        )
        hot_vals = np.linspace(11.0, 4.0, 180, dtype=np.float32)
        for r in range(m_rows):
            s0_cols = rng.choice(v_local, size=90, replace=False)
            s1_cols = v_local + rng.choice(
                min(v_local, vocab_size - v_local), size=90, replace=False
            )
            logits_np[r, s0_cols] = hot_vals[0::2] + 0.1 * r
            logits_np[r, s1_cols] = hot_vals[1::2] - 0.05 * r
        # Row 5: place 1600 ties at 2.0 (w4 window trims cleanly under 128 per partition) + distributed hot peak.
        logits_np[5, 1000:2600] = 2.0
        logits_np[5, 100 : 100 + 32 * 37 : 37] = np.linspace(
            13.0, 10.0, 32, dtype=np.float32
        )
        if vocab_size < 2 * v_local:
            # Verify padded tail cols beyond vocab_size are masked cleanly even if large.
            logits_np[:, vocab_size:] = 50.0

        logits_bf16 = mx.array(logits_np, dtype=mx.bfloat16)
        full_valid = logits_bf16[:, :vocab_size]
        s0 = logits_bf16[:, :v_local]
        s1 = logits_bf16[:, v_local:]

        # 1. Compare op-level min_p + top_k + top_p against sampling_filter + dsv41_stoch_verify.
        drafts_op = np.array(
            [10, v_local + 15, 3, -1, 100, 1200, v_local + 25], dtype=np.int32
        )
        # Ensure drafts test valid shard0/shard1/pruned/bonus hits.
        top_idx_0 = int(np.argmax(logits_np[0, :vocab_size]))
        drafts_op[0] = top_idx_0
        top_idx_1 = int(np.argmax(logits_np[1, :vocab_size]))
        drafts_op[1] = top_idx_1
        # Force row 1 draft to shard 1 top token if needed.
        shard1_top = v_local + int(np.argmax(logits_np[1, v_local:vocab_size]))
        drafts_op[1] = shard1_top
        temps_op = mx.array([1.0, 0.8, 1.0, 1.2, 0.9, 1.0, 1.0], dtype=mx.float32)
        topk_op = mx.array([0, 50, 0, 96, 0, 0, 64], dtype=mx.int32)
        topp_op = mx.array([0.95, 0.90, 0.95, 0.95, 0.95, 0.95, 0.92], dtype=mx.float32)
        minp_op = mx.array([0.0, 0.0, 0.05, 0.0, 0.05, 0.0, 0.02], dtype=mx.float32)
        draft_mx = mx.array(drafts_op, dtype=mx.int32)

        filt_ref = ops.sampling_filter(full_valid, temps_op, topk_op, topp_op, minp_op)
        p_ref, r_ref, d_ref = ops.dsv41_stoch_verify(filt_ref, draft_mx, 424242)

        pkt0 = ops.dsv41_stoch_verify_shard_topk_packet(s0, draft_mx, temps_op, 0, vocab_size)
        pkt1 = ops.dsv41_stoch_verify_shard_topk_packet(s1, draft_mx, temps_op, v_local, vocab_size)
        gathered_pkt = mx.stack([pkt0, pkt1], axis=0)
        p_sh, r_sh, d_sh, ov_sh = ops.dsv41_stoch_verify_merge_tp2(
            gathered_pkt, draft_mx, topk_op, topp_op, minp_op, vocab_size, 424242
        )
        mx.eval(p_ref, r_ref, d_ref, p_sh, r_sh, d_sh, ov_sh)
        assert ov_sh.tolist() == [0] * m_rows
        np.testing.assert_allclose(np.array(p_sh.tolist()), np.array(p_ref.tolist()), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.array(r_sh.tolist()), np.array(r_ref.tolist()), atol=1e-5, rtol=1e-5)
        assert d_sh.tolist() == d_ref.tolist()

        # 2. Controller-level parity: unfiltered (top_p=1.0), default (top_p=0.95), top_k+top_p,
        # and both use_block_verification modes across shard 0 & shard 1.
        segs = (
            PagedDecodeSegment("r0", (1, top_idx_0, shard1_top, 3), start_row=0, num_query_tokens=4, draft_token_ids=(top_idx_0, shard1_top, 3), cache_start_pos=8, block_ids=((0,),)),
            PagedDecodeSegment("r1", (5, 100, 1200), start_row=4, num_query_tokens=3, draft_token_ids=(100, 1200), cache_start_pos=12, block_ids=((1,),)),
        )
        for sp_kwargs in (
            {"temperature": 1.0, "top_p": 1.0, "top_k": 0},
            {"temperature": 0.7, "top_p": 1.0, "top_k": 0},
            {"temperature": 1.0, "top_p": 0.95, "top_k": 0},
            {"temperature": 0.8, "top_p": 0.90, "top_k": 50},
        ):
            reqs = [("r0", _req_state(**sp_kwargs)), ("r1", _req_state(**sp_kwargs))]
            for use_block in (False, True):
                ctrl = SpeculativeDecodeController(
                    allow_stochastic=True, use_block_verification=use_block
                )
                ref_prep = ctrl.prepare_stoch_verify(
                    full_valid[None], reqs, segs, step_seed=987654
                )
                assert ref_prep is not None
                ref_toks = ctrl.finish_stoch_verify(ref_prep)

                # Helper gather simulating rank-0 + rank-1 all_gather on the same step inputs.
                row_drafts = [*segs[0].draft_token_ids, -1, *segs[1].draft_token_ids, -1]
                row_temps = [float(sp_kwargs["temperature"])] * m_rows

                def _gather_sim(
                    arr0: mx.array,
                    *,
                    _s1=s1,
                    _row_drafts=row_drafts,
                    _row_temps=row_temps,
                ) -> mx.array:
                    if arr0.shape[-1] == 5:
                        pkt_b = ops.dsv41_stoch_verify_shard_unfiltered(
                            _s1,
                            mx.array(_row_drafts, dtype=mx.int32),
                            mx.array(_row_temps, dtype=mx.float32),
                            v_local,
                            vocab_size,
                            987654,
                        )
                        return mx.stack([arr0, pkt_b], axis=0)
                    pkt_b = ops.dsv41_stoch_verify_shard_topk_packet(
                        _s1,
                        mx.array(_row_drafts, dtype=mx.int32),
                        mx.array(_row_temps, dtype=mx.float32),
                        v_local,
                        vocab_size,
                    )
                    return mx.stack([arr0, pkt_b], axis=0)

                sh_prep = ctrl.prepare_stoch_verify_sharded(
                    s0[None],
                    reqs,
                    segs,
                    local_vocab_offset=0,
                    vocab_size=vocab_size,
                    all_gather_fn=_gather_sim,
                    step_seed=987654,
                )
                assert sh_prep is not None
                sh_toks = ctrl.finish_stoch_verify(sh_prep)
                mx.eval(
                    ref_prep.p_accept_all,
                    ref_prep.res_sum_all,
                    sh_prep.p_accept_all,
                    sh_prep.res_sum_all,
                )
                np.testing.assert_allclose(
                    np.array(sh_prep.p_accept_all.tolist()),
                    np.array(ref_prep.p_accept_all.tolist()),
                    atol=1e-5,
                    rtol=1e-5,
                )
                np.testing.assert_allclose(
                    np.array(sh_prep.res_sum_all.tolist()),
                    np.array(ref_prep.res_sum_all.tolist()),
                    atol=1e-5,
                    rtol=1e-5,
                )
                assert sh_prep.draws_all.tolist() == ref_prep.draws_all.tolist()
                assert sh_toks == ref_toks

    # 3. Flat uniform distribution (>1024 kept by top_p=0.95) triggers overflow fallback cleanly.
    flat_logits = mx.zeros((1, 2, 2 * v_local), dtype=mx.bfloat16)
    flat_segs = (
        PagedDecodeSegment("r0", (1, 2), start_row=0, num_query_tokens=2, draft_token_ids=(2,), cache_start_pos=4, block_ids=((0,),)),
    )
    flat_reqs = [("r0", _req_state(temperature=1.0, top_p=0.95))]
    ctrl = SpeculativeDecodeController(allow_stochastic=True, use_block_verification=True)
    ref_flat = ctrl.prepare_stoch_verify(flat_logits[:, :, :129280], flat_reqs, flat_segs, step_seed=31415)
    assert ref_flat is not None
    exp_flat = ctrl.finish_stoch_verify(ref_flat)

    fallback_calls = 0

    def _flat_gather(arr: mx.array) -> mx.array:
        nonlocal fallback_calls
        if arr.shape[-1] == 596:
            pkt1 = ops.dsv41_stoch_verify_shard_topk_packet(
                flat_logits[0, :, v_local:],
                mx.array([2, -1], dtype=mx.int32),
                mx.array([1.0, 1.0], dtype=mx.float32),
                v_local,
                129280,
            )
            return mx.stack([arr, pkt1], axis=0)
        fallback_calls += 1
        return mx.stack([arr, flat_logits[0, :, v_local:]], axis=0)

    sh_flat = ctrl.prepare_stoch_verify_sharded(
        flat_logits[:, :, :v_local],
        flat_reqs,
        flat_segs,
        local_vocab_offset=0,
        vocab_size=129280,
        all_gather_fn=_flat_gather,
        step_seed=31415,
    )
    assert sh_flat is not None
    got_flat = ctrl.finish_stoch_verify(sh_flat)
    assert sh_flat.row_overflow is not None and sh_flat.row_overflow.tolist() == [1, 1]
    assert fallback_calls == 1
    assert got_flat == exp_flat

    # 3b. Dense single-partition cluster (>16 kept within one 32-col tile) also falls back cleanly.
    dense_vals = np.full((1, 1, 2 * v_local), -12.0, dtype=np.float32)
    dense_vals[0, 0, 96:124] = np.linspace(12.0, 11.4, 28, dtype=np.float32)
    dense_logits = mx.array(dense_vals, dtype=mx.bfloat16)
    dense_segs = (
        PagedDecodeSegment("r0", (1,), start_row=0, num_query_tokens=1, draft_token_ids=(), cache_start_pos=4, block_ids=((0,),)),
    )
    dense_reqs = [("r0", _req_state(temperature=1.0, top_p=0.95))]
    ref_dense = ctrl.prepare_stoch_verify(dense_logits[:, :, :129280], dense_reqs, dense_segs, step_seed=2718)
    assert ref_dense is not None
    exp_dense = ctrl.finish_stoch_verify(ref_dense)
    dense_fb = 0

    def _dense_gather(arr: mx.array) -> mx.array:
        nonlocal dense_fb
        if arr.shape[-1] == 596:
            pkt1 = ops.dsv41_stoch_verify_shard_topk_packet(
                dense_logits[0, :, v_local:],
                mx.array([-1], dtype=mx.int32),
                mx.array([1.0], dtype=mx.float32),
                v_local,
                129280,
            )
            return mx.stack([arr, pkt1], axis=0)
        dense_fb += 1
        return mx.stack([arr, dense_logits[0, :, v_local:]], axis=0)

    sh_dense = ctrl.prepare_stoch_verify_sharded(
        dense_logits[:, :, :v_local],
        dense_reqs,
        dense_segs,
        local_vocab_offset=0,
        vocab_size=129280,
        all_gather_fn=_dense_gather,
        step_seed=2718,
    )
    assert sh_dense is not None
    got_dense = ctrl.finish_stoch_verify(sh_dense)
    assert sh_dense.row_overflow is not None and sh_dense.row_overflow.tolist() == [1]
    assert dense_fb == 1
    assert got_dense == exp_dense

    # 4. MetalModelRunner._can_use_vocab_parallel_stoch gating checks.
    runner = MetalModelRunner.__new__(MetalModelRunner)
    runner.tp = SimpleNamespace(size=2, rank=0)  # type: ignore[assignment]
    runner._is_vlm = False
    runner._selective_logits_supported = True
    runner.model = object()
    runner._spec_decode_controller = ctrl
    runner._model_adapter = SimpleNamespace(  # type: ignore[assignment]
        supports_vocab_parallel_logits=lambda _m: True
    )
    sched_ok = SimpleNamespace(has_structured_output_requests=False)
    segs_ok = (
        PagedDecodeSegment("r0", (1, 2), 0, 2, (2,), 4, ((0,),)),
    )
    reqs_stoch = [("r0", _req_state(temperature=1.0, top_p=0.95))]
    assert runner._can_use_vocab_parallel_stoch(
        sched_ok,  # type: ignore[arg-type]
        reqs_stoch,  # type: ignore[arg-type]
        [],
        segs_ok,
        use_vp_greedy=False,
        collect_target_hidden_states=False,
        needs_prompt_logprob_rows=False,
    )
    assert not runner._can_use_vocab_parallel_stoch(
        sched_ok,  # type: ignore[arg-type]
        [("r0", _req_state(temperature=0.0)), ("r1", _req_state(temperature=1.0, top_p=0.95))],  # type: ignore[arg-type]
        [],
        segs_ok,
        use_vp_greedy=False,
        collect_target_hidden_states=False,
        needs_prompt_logprob_rows=False,
    )
    st_pen = _req_state(temperature=1.0, top_p=0.95)
    st_pen.sampling_params.presence_penalty = 0.2
    assert not runner._can_use_vocab_parallel_stoch(
        sched_ok,  # type: ignore[arg-type]
        [("r0", st_pen)],  # type: ignore[arg-type]
        [],
        segs_ok,
        use_vp_greedy=False,
        collect_target_hidden_states=False,
        needs_prompt_logprob_rows=False,
    )
    st_lp = _req_state(temperature=1.0, top_p=0.95)
    st_lp.sampling_params.logprobs = 1
    assert not runner._can_use_vocab_parallel_stoch(
        sched_ok,  # type: ignore[arg-type]
        [("r0", st_lp)],  # type: ignore[arg-type]
        [],
        segs_ok,
        use_vp_greedy=False,
        collect_target_hidden_states=False,
        needs_prompt_logprob_rows=False,
    )
    assert not runner._can_use_vocab_parallel_stoch(
        SimpleNamespace(has_structured_output_requests=True),  # type: ignore[arg-type]
        reqs_stoch,  # type: ignore[arg-type]
        [],
        segs_ok,
        use_vp_greedy=False,
        collect_target_hidden_states=False,
        needs_prompt_logprob_rows=False,
    )
    runner.tp = SimpleNamespace(size=1, rank=0)  # type: ignore[assignment]
    assert not runner._can_use_vocab_parallel_stoch(
        sched_ok,  # type: ignore[arg-type]
        reqs_stoch,  # type: ignore[arg-type]
        [],
        segs_ok,
        use_vp_greedy=False,
        collect_target_hidden_states=False,
        needs_prompt_logprob_rows=False,
    )
