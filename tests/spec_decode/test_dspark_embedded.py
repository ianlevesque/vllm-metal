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
