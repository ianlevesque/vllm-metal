# SPDX-License-Identifier: Apache-2.0
"""Embedded DSpark speculative proposer for DeepSeek-V4.1 paged serving."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
import os
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import mlx.nn as nn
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
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.runtime.dsv41 import (
    WINDOW_SLOT_BYTES,
    DSV41Plan,
    _apply_paged_rope,
    _build_padded_block_table_cached,
    _dsv41_nax_qmv_enabled,
    _is_mxfp8_qlinear_nax_ok,
    _mxfp8_exact_splitk_wk,
)
from vllm_metal.metal import get_ops
from vllm_metal.v1.sampling_batch import GREEDY_TEMPERATURE_EPS
from vllm_metal.v1.spec_decode.gemma4_mtp import Gemma4MTPDraftSeed
from vllm_metal.v1.spec_decode.proposer import ProposeContext, validate_scheduler_blocks
from vllm_metal.v1.spec_decode.runtime import cached_state_block_ids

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


# Constants mirroring Spark switchless (`spark_ds41`) adaptive DSpark tuning.
_CONFIDENCE_MARGIN_GAIN = 2.0
_MARGIN_CAP = 64.0
_MAX_LOG_ODDS = 20.0
_WARM_MARGIN_CONFIDENCE_SLOPE = 0.67
_WARM_MARGIN_CONFIDENCE_INTERCEPTS: tuple[float, ...] = (
    -1.41,
    -1.79,
    -2.25,
    -2.25,
    -2.23,
)
_GREEDY_MARGIN_CONFIDENCE_LOGIT_BONUS: tuple[float, ...] = (
    0.32,
    0.42,
    0.58,
    0.58,
    0.52,
)
_DEFAULT_ADAPTIVE_ROW_COST = 0.038
_SINGLE_REQ_CALIBRATED_ROW_COST_SCALE = 1.8
_SMALL_BATCH_L2_ROW_COST_BONUS = 0.76
_SMALL_BATCH_COALESCE_REQS = 8
_HIGH_ROW_COST_KNEE = 16
_CALIBRATED_HIGH_ROW_COST_SCALE = 0.65
_WIDE_ROW_COST_KNEE = 32
_CALIBRATED_WIDE_ROW_COST_SCALE = 0.50
_CALIBRATED_TILE_COST_SHARE = 0.30
_DEFAULT_DEAD_ROWS_TAU = 0.20
_EXPLORE_AFTER_IDLE_STEPS = 32
_COPY_MIN_MATCH = 4
_ONLINE_COST_DECAY = 0.97
_ONLINE_COST_MIN_RC = 0.02
_ONLINE_COST_MAX_RC = 0.50


class _OnlineAcceptanceEstimator:
    """Margin-augmented shared-slope Schur-complement damped IRLS estimator."""

    REFIT_INTERVAL = 100
    DAMPING_OBSERVATIONS = 50.0
    L2 = 1e-3
    INFO_RETENTION = 0.75
    WARM_PRIOR_CURVATURE = 40.0
    WARM_PRIOR_COUNTS = 200.0
    MAX_STEP = 1.0
    MAX_SLOPE = 4.0
    MAX_ABS_INTERCEPT = 8.0

    def __init__(self, num_steps: int) -> None:
        self.num_steps = max(1, int(num_steps))
        self.slope = float(_WARM_MARGIN_CONFIDENCE_SLOPE)
        self.intercept = np.array(
            [
                _WARM_MARGIN_CONFIDENCE_INTERCEPTS[
                    min(t, len(_WARM_MARGIN_CONFIDENCE_INTERCEPTS) - 1)
                ]
                for t in range(self.num_steps)
            ],
            dtype=np.float64,
        )
        self._info_a = np.full(
            self.num_steps,
            (self.WARM_PRIOR_CURVATURE * 4.0) / self.num_steps,
            dtype=np.float64,
        )
        self._info_b = np.zeros(self.num_steps, dtype=np.float64)
        self._info_c = np.full(self.num_steps, self.WARM_PRIOR_CURVATURE, dtype=np.float64)
        self._g0 = np.zeros(self.num_steps, dtype=np.float64)
        self._g1 = np.zeros(self.num_steps, dtype=np.float64)
        self._n = np.full(self.num_steps, self.WARM_PRIOR_COUNTS, dtype=np.float64)
        self._steps_since_refit = 0

    @staticmethod
    def build_features(
        raw_logits: np.ndarray,
        margins: np.ndarray | None,
        temperatures: np.ndarray | Sequence[float] | None = None,
    ) -> np.ndarray:
        raw = np.nan_to_num(raw_logits.astype(np.float64, copy=False), nan=0.0)
        if margins is not None:
            m = np.nan_to_num(margins.astype(np.float64, copy=False), nan=0.0)
            if temperatures is not None:
                temps = np.asarray(temperatures, dtype=np.float64).reshape(-1, 1)
                scale = np.where(temps > 0.0, 1.0 / np.maximum(temps, 0.1), 1.0)
                m = m * scale
            m = np.clip(m, 0.0, _MARGIN_CAP)
            raw = raw + _CONFIDENCE_MARGIN_GAIN * np.log1p(m)
        return np.clip(raw, -_MAX_LOG_ODDS, _MAX_LOG_ODDS)

    def predict(
        self,
        features: np.ndarray,
        *,
        greedy_mask: Sequence[bool] | np.ndarray | None = None,
        greedy_bonus_scale: float = 0.0,
        stoch_bonus_scale: float = 0.0,
    ) -> np.ndarray:
        n_cols = int(features.shape[1])
        z = self.intercept[None, :n_cols] + (self.slope * features)
        if (
            greedy_mask is not None
            and (greedy_bonus_scale > 0.0 or stoch_bonus_scale > 0.0)
            and n_cols > 0
        ):
            bonus = np.array(
                [
                    _GREEDY_MARGIN_CONFIDENCE_LOGIT_BONUS[
                        min(t, len(_GREEDY_MARGIN_CONFIDENCE_LOGIT_BONUS) - 1)
                    ]
                    for t in range(n_cols)
                ],
                dtype=np.float64,
            )
            mask = np.asarray(greedy_mask, dtype=bool).reshape(-1, 1)
            scale = np.where(
                mask,
                max(float(greedy_bonus_scale), 0.0),
                max(float(stoch_bonus_scale), 0.0),
            )
            z = z + scale * bonus[None, :]
        z = np.clip(z, -_MAX_LOG_ODDS, _MAX_LOG_ODDS)
        return 1.0 / (1.0 + np.exp(-z))

    def observe(self, features_row: np.ndarray, accepted_count: int, drafted_count: int) -> None:
        tested = min(drafted_count, accepted_count + 1, self.num_steps, int(features_row.size))
        for t in range(tested):
            x = float(features_row[t])
            y = 1.0 if t < accepted_count else 0.0
            z = float(np.clip(self.intercept[t] + self.slope * x, -_MAX_LOG_ODDS, _MAX_LOG_ODDS))
            p = 1.0 / (1.0 + float(np.exp(-z)))
            w = p * (1.0 - p)
            self._info_a[t] += w * x * x
            self._info_b[t] += w * x
            self._info_c[t] += w
            r = y - p
            self._g0[t] += r * x
            self._g1[t] += r
            self._n[t] += 1.0

    def maybe_refit(self) -> None:
        self._steps_since_refit += 1
        if self._steps_since_refit < self.REFIT_INTERVAL:
            return
        self._steps_since_refit = 0
        a_k = self._info_a
        b_k = self._info_b
        c_k = self._info_c + self.L2
        a = float(a_k.sum()) + self.L2
        g0 = float(self._g0.sum())
        g1_k = self._g1
        n = self._n

        shrink = b_k * b_k / c_k
        coupling = b_k * g1_k / c_k
        denom = a - float(shrink.sum())
        step_w = (g0 - float(coupling.sum())) / denom if denom > 1e-12 else 0.0
        total_n = float(n.sum())
        if total_n > 0.0:
            step_w *= total_n / (total_n + self.DAMPING_OBSERVATIONS)
        else:
            step_w = 0.0
        if not np.isfinite(step_w) or (self.slope + step_w < 0.0):
            step_w = 0.0
        step_w = float(np.clip(step_w, -self.MAX_STEP, self.MAX_STEP))
        new_w = min(self.slope + step_w, self.MAX_SLOPE)

        step_bias = ((g1_k - b_k * step_w) / c_k) * np.where(
            n > 0.0, n / (n + self.DAMPING_OBSERVATIONS), 0.0
        )
        step_bias = np.where(np.isfinite(step_bias), step_bias, 0.0)
        step_bias = np.clip(step_bias, -self.MAX_STEP, self.MAX_STEP)
        new_bias = np.clip(
            self.intercept + step_bias, -self.MAX_ABS_INTERCEPT, self.MAX_ABS_INTERCEPT
        )

        self.slope = float(new_w)
        self.intercept = new_bias
        self._info_a *= self.INFO_RETENTION
        self._info_b *= self.INFO_RETENTION
        self._info_c *= self.INFO_RETENTION
        self._g0.fill(0.0)
        self._g1.fill(0.0)
        self._n *= self.INFO_RETENTION


class _CopyDrafter:
    """Fast C-memmem (``bytearray.rfind``) n-gram suffix matcher for decode steps."""

    def __init__(self, min_match: int = _COPY_MIN_MATCH) -> None:
        self.min_match = max(2, int(min_match))
        self._hist_bytes: dict[str, bytearray] = {}
        self._hist_len: dict[str, int] = {}
        # Decayed empirical (accepted, judged); starts at 0.85 with 4 pseudo-obs.
        self._stats: dict[str, tuple[float, float, int]] = {}

    def sync_request(self, req_id: str, token_ids: Sequence[int]) -> None:
        cur = self._hist_len.get(req_id, 0)
        n = len(token_ids)
        if n == cur:
            return
        if n < cur:
            self._hist_bytes[req_id] = bytearray(
                np.asarray(token_ids, dtype=np.int32).tobytes()
            )
            self._hist_len[req_id] = n
            return
        buf = self._hist_bytes.setdefault(req_id, bytearray())
        buf.extend(np.asarray(token_ids[cur:], dtype=np.int32).tobytes())
        self._hist_len[req_id] = n

    def observe(self, req_id: str, accepted: int, drafted: int) -> None:
        if drafted <= 0:
            return
        acc, judged, raw_judged = self._stats.get(req_id, (3.4, 4.0, 0))
        self._stats[req_id] = (
            0.9 * acc + float(accepted),
            0.9 * judged + float(drafted),
            raw_judged + drafted,
        )

    def copy_rate(self, req_id: str) -> tuple[float, bool]:
        acc, judged, raw_judged = self._stats.get(req_id, (3.4, 4.0, 0))
        rate = acc / max(judged, 1e-6)
        allowed = not (raw_judged >= 4 and rate < 0.50)
        return float(np.clip(rate, 0.05, 0.98)), allowed

    def match(self, req_id: str, token_ids: Sequence[int], limit: int) -> list[int] | None:
        self.sync_request(req_id, token_ids)
        rate, allowed = self.copy_rate(req_id)
        if not allowed:
            return None
        n = len(token_ids)
        m = self.min_match
        if n < 2 * m or limit <= 0:
            return None
        buf = self._hist_bytes[req_id]
        needle = bytes(buf[-m * 4 :])
        # Search recent 32k tokens first for tight locality, then full history.
        search_hi = (n - 1) * 4
        lo = max(0, (n - 32768) * 4)
        pos_b = buf.rfind(needle, lo, search_hi)
        while pos_b >= 0 and (pos_b % 4) != 0:
            pos_b = buf.rfind(needle, lo, pos_b)
        if pos_b < 0 and lo > 0:
            pos_b = buf.rfind(needle, 0, search_hi)
            while pos_b >= 0 and (pos_b % 4) != 0:
                pos_b = buf.rfind(needle, 0, pos_b)
        if pos_b < 0:
            return None
        start_tok = (pos_b // 4) + m
        if start_tok >= n:
            return None
        period = n - start_tok
        avail = int(n - start_tok)
        if avail >= limit:
            return np.frombuffer(
                buf[start_tok * 4 : (start_tok + limit) * 4], dtype=np.int32
            ).tolist()
        if period <= 0:
            return None
        pat = np.frombuffer(buf[start_tok * 4 : n * 4], dtype=np.int32).tolist()
        return [pat[j % period] for j in range(limit)]

    def release_requests(self, req_ids: set[str]) -> None:
        for req_id in req_ids:
            self._hist_bytes.pop(req_id, None)
            self._hist_len.pop(req_id, None)
            self._stats.pop(req_id, None)


def _step_cost_factor(
    total_rows: int,
    *,
    num_reqs: int,
    row_cost: float,
    k_draft: int,
    c1_scale: float = _SINGLE_REQ_CALIBRATED_ROW_COST_SCALE,
    c2_scale: float = 0.0,
    c4_scale: float = 0.0,
    tile_cost_share: float = _CALIBRATED_TILE_COST_SHARE,
) -> float:
    """Piecewise verification step cost model ported from ``spark_ds41``."""
    r = float(total_rows)
    if num_reqs <= 1:
        c1_rc = row_cost * c1_scale
        base_block = float(1 + k_draft)
        r1 = min(r, base_block)
        r2 = max(min(r, float(_HIGH_ROW_COST_KNEE)) - base_block, 0.0)
        r3 = max(min(r, float(_WIDE_ROW_COST_KNEE)) - float(_HIGH_ROW_COST_KNEE), 0.0)
        r4 = max(r - float(_WIDE_ROW_COST_KNEE), 0.0)
        return (
            1.0
            + c1_rc * r1
            + row_cost * r2
            + (row_cost * _CALIBRATED_HIGH_ROW_COST_SCALE) * r3
            + (row_cost * _CALIBRATED_WIDE_ROW_COST_SCALE) * r4
        )
    if 2 <= num_reqs <= 3 and c2_scale > 0.0:
        eff_rc = row_cost * c2_scale
    elif num_reqs >= 4 and c4_scale > 0.0:
        eff_rc = row_cost * c4_scale
    else:
        req_scale = (
            1.0 + _SMALL_BATCH_L2_ROW_COST_BONUS / float(num_reqs)
            if num_reqs < _SMALL_BATCH_COALESCE_REQS
            else 1.0
        )
        eff_rc = row_cost * req_scale

    def _piecewise(x: float) -> float:
        x1 = min(x, float(_HIGH_ROW_COST_KNEE))
        x2 = max(min(x, float(_WIDE_ROW_COST_KNEE)) - float(_HIGH_ROW_COST_KNEE), 0.0)
        x3 = max(x - float(_WIDE_ROW_COST_KNEE), 0.0)
        return (
            x1
            + _CALIBRATED_HIGH_ROW_COST_SCALE * x2
            + _CALIBRATED_WIDE_ROW_COST_SCALE * x3
        )

    if tile_cost_share <= 0.0:
        return 1.0 + eff_rc * _piecewise(r)

    draft_rows = max(total_rows - num_reqs, 0)
    padded_rows = num_reqs + ((draft_rows + num_reqs - 1) // num_reqs) * num_reqs
    eff_rows = (1.0 - tile_cost_share) * _piecewise(r) + (
        tile_cost_share * _piecewise(float(padded_rows))
    )
    return 1.0 + eff_rc * eff_rows


class _OnlineStepCostModel:
    """Single-rank WLS fit of marginal row cost (disabled under TP>1 lockstep)."""

    def __init__(
        self,
        prior_row_cost: float,
        *,
        decay: float = _ONLINE_COST_DECAY,
        prior_base_s: float = 0.04,
        min_row_cost: float = _ONLINE_COST_MIN_RC,
        max_row_cost: float = _ONLINE_COST_MAX_RC,
    ) -> None:
        self.prior_row_cost = max(
            min_row_cost, min(max_row_cost, float(prior_row_cost))
        )
        self.decay = float(decay)
        self.min_row_cost = float(min_row_cost)
        self.max_row_cost = float(max_row_cost)
        a0 = float(prior_base_s)
        s0 = a0 * self.prior_row_cost
        self._p_w = 2.0
        self._p_x = 6.0
        self._p_xx = 20.0
        self._p_y = (a0 + 2.0 * s0) + (a0 + 4.0 * s0)
        self._p_xy = 2.0 * (a0 + 2.0 * s0) + 4.0 * (a0 + 4.0 * s0)
        self._stats: dict[int, list[float]] = {}
        self._last_t: float | None = None
        self._last_reqs: int = 0
        self._last_rows: int = 0
        self._last_pure_decode: bool = False

    def observe(
        self, *, now_s: float, num_reqs: int, rows: int, pure_decode: bool
    ) -> None:
        if (
            self._last_t is not None
            and self._last_pure_decode
            and self._last_reqs > 0
            and self._last_rows > 0
        ):
            dt = float(now_s - self._last_t)
            if 0.005 <= dt <= 1.5:
                st = self._stats.get(self._last_reqs)
                if st is None:
                    st = [0.0, 0.0, 0.0, 0.0, 0.0]
                    self._stats[self._last_reqs] = st
                g = self.decay
                x = float(self._last_rows)
                st[0] = st[0] * g + 1.0
                st[1] = st[1] * g + x
                st[2] = st[2] * g + x * x
                st[3] = st[3] * g + dt
                st[4] = st[4] * g + x * dt
        self._last_t = float(now_s)
        self._last_reqs = int(num_reqs)
        self._last_rows = int(rows)
        self._last_pure_decode = bool(pure_decode)

    def row_cost(self, num_reqs: int) -> float:
        st = self._stats.get(int(num_reqs))
        if st is None or st[0] < 1.0:
            return self.prior_row_cost
        w = st[0] + self._p_w
        x = st[1] + self._p_x
        xx = st[2] + self._p_xx
        y = st[3] + self._p_y
        xy = st[4] + self._p_xy
        det = w * xx - x * x
        if det <= 1e-9:
            return self.prior_row_cost
        a = (xx * y - x * xy) / det
        s = (w * xy - x * y) / det
        if a <= 0.002 or s <= 0.0:
            return self.min_row_cost if s <= 0.0 else self.prior_row_cost
        return max(self.min_row_cost, min(self.max_row_cost, float(s / a)))


@partial(mx.compile, shapeless=True)
def _compiled_resolve_top2_tp2_core(
    v1_0: mx.array,
    v1_1: mx.array,
    g0: mx.array,
    g1: mx.array,
    v2_0: mx.array,
    v2_1: mx.array,
    vocab_size: int,
    margin_cap: float,
) -> tuple[mx.array, mx.array]:
    """Resolve TP=2 global winner ID and top1-top2 margin in a fused kernel."""
    top1_val = mx.maximum(v1_0, v1_1)
    sentinel = vocab_size + 1
    c0 = mx.where(v1_0 == top1_val, g0, sentinel)
    c1 = mx.where(v1_1 == top1_val, g1, sentinel)
    winner = mx.minimum(c0, c1).astype(mx.int32)
    winner = mx.where(winner <= vocab_size, winner, g0)
    other0 = mx.where(g0 == winner, -float("inf"), v1_0)
    other1 = mx.where(g1 == winner, -float("inf"), v1_1)
    top2_val = mx.maximum(mx.maximum(other0, other1), mx.maximum(v2_0, v2_1))
    margin = mx.minimum(mx.maximum(top1_val - top2_val, 0.0), margin_cap)
    return winner, margin


def _resolve_sharded_top2_margin(
    gathered: mx.array,
    *,
    vocab_size: int,
    margin_cap: float = _MARGIN_CAP,
) -> tuple[mx.array, mx.array]:
    """Resolve global winner ID and clipped top1-top2 margin from per-rank top2 records."""
    if int(gathered.shape[0]) == 2:
        return _compiled_resolve_top2_tp2_core(
            gathered[0, :, 0].view(mx.float32),
            gathered[1, :, 0].view(mx.float32),
            gathered[0, :, 1],
            gathered[1, :, 1],
            gathered[0, :, 2].view(mx.float32),
            gathered[1, :, 2].view(mx.float32),
            vocab_size,
            margin_cap,
        )

    v1_all = gathered[:, :, 0].view(mx.float32)
    gids_all = gathered[:, :, 1]
    v2_all = gathered[:, :, 2].view(mx.float32)

    top1_val = mx.max(v1_all, axis=0)
    is_top1 = v1_all == top1_val[None, :]
    sentinel = vocab_size + 1
    winner = mx.min(mx.where(is_top1, gids_all, sentinel), axis=0).astype(mx.int32)
    winner = mx.where(winner <= vocab_size, winner, gids_all[0])

    is_win_slot = gids_all == winner[None, :]
    other_v1 = mx.where(is_win_slot, -float("inf"), v1_all)
    top2_val = mx.max(mx.concatenate([other_v1, v2_all], axis=0), axis=0)
    margin = mx.clip(mx.maximum(top1_val - top2_val, 0.0), 0.0, margin_cap)
    return winner, margin


@dataclass(frozen=True, slots=True)
class _PendingDSparkProposal:
    """In-flight asynchronous DSpark draft arrays awaiting host materialization."""

    req_ids: tuple[str, ...]
    states: tuple[Any, ...]
    limits: tuple[int, ...]
    copy_proposals: tuple[list[int] | None, ...]
    copy_rates: tuple[float, ...]
    draft_tokens: mx.array
    conf_f32: mx.array
    margins_f32: mx.array | None
    pending_views: tuple[mx.array, ...]


class DSparkEmbeddedProposer:
    """Paged DSpark MTP drafter backed by the target checkpoint's embedded ``mtp``."""

    def __init__(self, runner: MetalModelRunner) -> None:
        config = runner.vllm_config
        spec = config.speculative_config
        if spec is None or spec.method != "dspark":
            raise ValueError("DSparkEmbeddedProposer requires speculative method='dspark'")
        if (
            spec.draft_sample_method != "greedy"
            or spec.rejection_sample_method not in ("standard", "block")
        ):
            raise NotImplementedError(
                "Embedded DSpark on Metal requires greedy drafting and standard or "
                "block verification."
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
        self.controller.use_block_verification = (
            spec.rejection_sample_method == "block"
            or os.environ.get("VLLM_METAL_DSPARK_BLOCK_VERIFY", "1") != "0"
        )
        self.enable_prefix_caching = bool(
            config.cache_config.enable_prefix_caching
        )
        self.adaptive_verification = bool(spec.enable_adaptive_verification)
        self.row_cost = float(
            os.environ.get("VLLM_METAL_ADAPTIVE_ROW_COST", str(_DEFAULT_ADAPTIVE_ROW_COST))
        )
        self.c1_scale = float(
            os.environ.get(
                "VLLM_METAL_ADAPTIVE_C1_SCALE",
                str(_SINGLE_REQ_CALIBRATED_ROW_COST_SCALE),
            )
        )
        self.c2_scale = float(
            os.environ.get("VLLM_METAL_ADAPTIVE_C2_SCALE", "0.0")
        )
        self.c4_scale = float(
            os.environ.get("VLLM_METAL_ADAPTIVE_C4_SCALE", "0.0")
        )
        self.c2_stoch_scale = float(
            os.environ.get("VLLM_METAL_ADAPTIVE_C2_STOCH_SCALE", "0.0")
        )
        self.c4_stoch_scale = float(
            os.environ.get("VLLM_METAL_ADAPTIVE_C4_STOCH_SCALE", "0.0")
        )
        self.tile_cost_share = float(
            os.environ.get(
                "VLLM_METAL_ADAPTIVE_TILE_COST_SHARE",
                str(_CALIBRATED_TILE_COST_SHARE),
            )
        )
        self.dead_rows_tau = float(
            os.environ.get("VLLM_METAL_DSPARK_DEAD_ROWS_TAU", str(_DEFAULT_DEAD_ROWS_TAU))
        )
        self.dead_rows_tau_b4 = float(
            os.environ.get("VLLM_METAL_DSPARK_DEAD_ROWS_TAU_B4", "-1.0")
        )
        self.dead_rows_tau_b2_stoch = float(
            os.environ.get("VLLM_METAL_DSPARK_DEAD_ROWS_TAU_B2_STOCH", "-1.0")
        )
        self.dead_rows_tau_b4_stoch = float(
            os.environ.get("VLLM_METAL_DSPARK_DEAD_ROWS_TAU_B4_STOCH", "0.20")
        )
        self.greedy_bonus_scale = float(
            os.environ.get("VLLM_METAL_DSPARK_GREEDY_BONUS_SCALE", "1.0")
        )
        self.greedy_bonus_scale_b4 = float(
            os.environ.get("VLLM_METAL_DSPARK_GREEDY_BONUS_SCALE_B4", "-1.0")
        )
        self.stoch_bonus_scale = float(
            os.environ.get("VLLM_METAL_DSPARK_STOCH_BONUS_SCALE", "0.0")
        )
        self.c1_stoch_scale = float(
            os.environ.get("VLLM_METAL_ADAPTIVE_C1_STOCH_SCALE", "0.0")
        )
        self.max_draft_b2 = int(os.environ.get("VLLM_METAL_DSPARK_MAX_DRAFT_B2", "0"))
        self.max_draft_b2_stoch = int(
            os.environ.get("VLLM_METAL_DSPARK_MAX_DRAFT_B2_STOCH", "0")
        )
        self.max_draft_b4 = int(os.environ.get("VLLM_METAL_DSPARK_MAX_DRAFT_B4", "0"))
        self.max_draft_b4_stoch = int(
            os.environ.get("VLLM_METAL_DSPARK_MAX_DRAFT_B4_STOCH", "0")
        )
        self.max_verify_rows_b2 = int(
            os.environ.get("VLLM_METAL_ADAPTIVE_MAX_VERIFY_ROWS_B2", "0")
        )
        self.max_verify_rows_b2_stoch = int(
            os.environ.get("VLLM_METAL_ADAPTIVE_MAX_VERIFY_ROWS_B2_STOCH", "0")
        )
        self.max_verify_rows_b4 = int(
            os.environ.get("VLLM_METAL_ADAPTIVE_MAX_VERIFY_ROWS_B4", "0")
        )
        self.max_verify_rows_b4_stoch = int(
            os.environ.get("VLLM_METAL_ADAPTIVE_MAX_VERIFY_ROWS_B4_STOCH", "0")
        )
        self.fp8_draft_lm_head = (
            os.environ.get("VLLM_METAL_DSPARK_FP8_LM_HEAD", "1") != "0"
        )
        self._draft_lm_fp8_cache: tuple[int, mx.array, mx.array, bool, int] | None = None
        self.online_irls = (
            os.environ.get("VLLM_METAL_DSPARK_ONLINE_IRLS", "0") == "1"
        )
        self.copy_min_match = int(
            os.environ.get("VLLM_METAL_DSPARK_COPY_MIN_MATCH", str(_COPY_MIN_MATCH))
        )
        sharding_group = getattr(mtp, "sharding_group", None)
        is_distributed = sharding_group is not None and sharding_group.size() > 1
        use_online = (
            not is_distributed
            and self.adaptive_verification
            and os.environ.get("VLLM_METAL_ADAPTIVE_ONLINE_ROW_COST", "0") == "1"
        )
        self._online_cost: _OnlineStepCostModel | None = (
            _OnlineStepCostModel(self.row_cost) if use_online else None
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
        self._floors: dict[str, int] = {}
        self._estimator = _OnlineAcceptanceEstimator(self.num_draft_tokens)
        self._copy_drafter = _CopyDrafter(min_match=self.copy_min_match)
        self._last_proposed: dict[str, tuple[np.ndarray | None, int, bool]] = {}
        self._idle_zero_steps: dict[str, int] = {}
        self._cached_noise_vec: mx.array | None = None
        self._cached_pre_mix: dict[int, mx.array] = {}
        self._bt_decode_cache: dict[
            int, tuple[tuple[tuple[int, ...], ...], mx.array]
        ] = {}
        self._mtp_layer_specs: tuple[Any, ...] | None = None
        self._defer_ingest_flush: bool = False
        self._pending_proposal: _PendingDSparkProposal | None = None
        self._ingest_bt_np_cache: dict[int, tuple[tuple[int, ...], np.ndarray]] = {}

    def _build_mtp_layer_specs(self) -> tuple[Any, ...]:
        from mlx_lm.layers.moe import QuantizedSwitchLinear, SwitchLinear

        ops = get_ops()
        grouped_oa_env = os.environ.get("VLLM_METAL_GROUPED_PROJ_OA", "1") != "0"
        has_grouped_nax = (
            grouped_oa_env
            and hasattr(ops, "dsv41_mxfp8_grouped_proj")
            and hasattr(ops, "nax_ready")
            and bool(ops.nax_ready())
        )
        nax_qmv_ok = _dsv41_nax_qmv_enabled(ops)
        specs = []
        for m, layer in enumerate(self.mtp.layers):
            attn = layer.self_attn
            o_a = attn.o_a_proj
            use_grouped_oa = (
                isinstance(o_a, (QuantizedSwitchLinear, SwitchLinear))
                and "bias" not in o_a
            )
            oa_is_qswitch = isinstance(o_a, QuantizedSwitchLinear)
            sinks_f32 = getattr(attn, "_sinks_f32", None)
            if sinks_f32 is None:
                sinks_f32 = attn.sinks.astype(mx.float32)
            inv_rope_mscale = getattr(attn, "_inv_rope_mscale", None)
            if inv_rope_mscale is None:
                inv_rope_mscale = 1.0 / float(attn.rope.mscale)
            oa_w = o_a["weight"] if use_grouped_oa else None
            oa_s = o_a["scales"] if (use_grouped_oa and oa_is_qswitch) else None
            oa_b = o_a.get("biases") if (use_grouped_oa and oa_is_qswitch) else None
            oa_gs = o_a.group_size if (use_grouped_oa and oa_is_qswitch) else 0
            oa_bits = o_a.bits if (use_grouped_oa and oa_is_qswitch) else 0
            oa_mode = o_a.mode if (use_grouped_oa and oa_is_qswitch) else ""
            oa_gscale = o_a.global_scale if (use_grouped_oa and oa_is_qswitch) else None
            oa_wt = None if (not use_grouped_oa or oa_is_qswitch) else oa_w.swapaxes(-1, -2)
            oa_use_grouped_nax = (
                has_grouped_nax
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
            )
            fused_qk = getattr(attn, "_q_a_kv_fused", None)
            fqk_nax_ok = nax_qmv_ok and _is_mxfp8_qlinear_nax_ok(
                fused_qk, min_out_align=32
            )
            fqk_exact_wk = _mxfp8_exact_splitk_wk(fused_qk) if fqk_nax_ok else 0
            qb_nax_ok = nax_qmv_ok and _is_mxfp8_qlinear_nax_ok(
                attn.q_b_proj, min_out_align=32
            )
            qb_exact_wk = _mxfp8_exact_splitk_wk(attn.q_b_proj) if qb_nax_ok else 0
            ob_nax_ok = nax_qmv_ok and _is_mxfp8_qlinear_nax_ok(
                attn.o_b_proj, min_out_align=32
            )
            ob_exact_wk = _mxfp8_exact_splitk_wk(attn.o_b_proj) if ob_nax_ok else 0
            specs.append(
                (
                    m,
                    layer,
                    attn,
                    fused_qk,
                    fqk_nax_ok,
                    fqk_exact_wk,
                    qb_nax_ok,
                    qb_exact_wk,
                    ob_nax_ok,
                    ob_exact_wk,
                    attn.q_a_norm,
                    attn.q_b_proj,
                    attn.rope._freqs,
                    float(attn.rope.mscale),
                    float(inv_rope_mscale),
                    attn.kv_norm.weight,
                    float(attn.kv_norm.eps),
                    int(attn.num_heads),
                    int(attn.head_dim),
                    int(attn.o_groups),
                    float(attn.head_dim**-0.5),
                    sinks_f32,
                    use_grouped_oa,
                    oa_is_qswitch,
                    oa_use_grouped_nax,
                    oa_w,
                    oa_s,
                    oa_b,
                    oa_gs,
                    oa_bits,
                    oa_mode,
                    oa_gscale,
                    oa_wt,
                    attn.o_b_proj,
                    attn.sharding_group,
                    attn.sharding_group is not None and attn.sharding_group.size() > 1,
                    layer.attn_hc,
                    layer.attn_hc.fn,
                    layer.attn_hc.scale if layer.attn_hc.scale.dtype == mx.float32 else layer.attn_hc.scale.astype(mx.float32),
                    layer.attn_hc.base if layer.attn_hc.base.dtype == mx.float32 else layer.attn_hc.base.astype(mx.float32),
                    float(layer.attn_hc.hc_eps),
                    int(layer.attn_hc.iters),
                    layer.input_layernorm.weight,
                    float(layer.input_layernorm.eps),
                    layer.ffn_hc,
                    layer.ffn_hc.fn,
                    layer.ffn_hc.scale if layer.ffn_hc.scale.dtype == mx.float32 else layer.ffn_hc.scale.astype(mx.float32),
                    layer.ffn_hc.base if layer.ffn_hc.base.dtype == mx.float32 else layer.ffn_hc.base.astype(mx.float32),
                    float(layer.ffn_hc.hc_eps),
                    int(layer.ffn_hc.iters),
                    layer.post_attention_layernorm.weight,
                    float(layer.post_attention_layernorm.eps),
                    layer.mlp,
                )
            )
        return tuple(specs)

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
        args = self.mtp.args
        bounded_replay = False
        if hasattr(args, "compress_ratios") and hasattr(args, "kv_source_layer_ids"):
            bounded_replay = DSV41Plan.from_config(args).ced_decoder_start is not None
        mgr = SlidingWindowManager.config(
            sliding_window=self.sliding_window,
            extra_retained_tokens=1,
            bounded_replay=bounded_replay,
        )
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
        self._mtp_layer_specs = self._build_mtp_layer_specs()
        _ = self._project_draft_lm_local(
            mx.zeros((1, int(self.mtp.args.hidden_size)), dtype=self.dtype)
        )
        if (
            self.mtp_views
            and int(self.mtp.args.head_dim) == 512
            and callable(getattr(get_ops(), "dsv41_paged_mtp_draft_mla", None))
        ):
            num_groups = len(kv_cache_config.kv_cache_groups)
            for b_warm in (1, 2, 4):
                warm_out = self._run_draft(
                    [0] * b_warm,
                    [1] * b_warm,
                    [((0,),) * num_groups] * b_warm,
                    n_draft=self.num_draft_tokens,
                    replay_starts=[0] * b_warm,
                )
                mx.eval(*(arr for arr in warm_out if arr is not None))
            self._bt_decode_cache.clear()

    def _drain_pending_proposal(self) -> DraftTokenIds | None:
        pending = getattr(self, "_pending_proposal", None)
        if pending is None:
            return None
        return self.resolve_proposal(pending)

    def release_requests(self, req_ids: set[str]) -> None:
        self._drain_pending_proposal()
        self._bt_decode_cache.clear()
        bt_np_cache = getattr(self, "_ingest_bt_np_cache", None)
        if bt_np_cache is not None:
            bt_np_cache.clear()
        for req_id in req_ids:
            self._valid_ends.pop(req_id, None)
            self._floors.pop(req_id, None)
            self._last_proposed.pop(req_id, None)
            self._idle_zero_steps.pop(req_id, None)
        self._copy_drafter.release_requests(req_ids)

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
        lm_head = getattr(self.target_model, "lm_head", None)
        project_greedy = getattr(lm_head, "project_greedy_tokens", None)
        if callable(project_greedy):
            greedy_outs = [
                project_greedy(mx.zeros((1, m, hidden), dtype=self.dtype))
                for m in (1, 4, 8, 16, 24)
            ]
            mx.eval(*greedy_outs)

    def _observe_verified_step(self, ctx: ProposeContext) -> None:
        if not self.adaptive_verification:
            return
        if self._online_cost is not None:
            import time

            pure_decode = bool(ctx.decode_segments) and not bool(ctx.prefill_reqs)
            obs_rows = sum(
                int(getattr(seg, "num_query_tokens", 1))
                for seg in ctx.decode_segments
            )
            self._online_cost.observe(
                now_s=time.monotonic(),
                num_reqs=len(ctx.decode_segments),
                rows=obs_rows,
                pure_decode=pure_decode,
            )
        req_by_id = dict(ctx.decode_reqs)
        observed_dspark = False
        for segment, sampled in zip(
            ctx.decode_segments, ctx.decode_token_ids, strict=True
        ):
            req_id = segment.req_id
            prev = self._last_proposed.pop(req_id, None)
            if prev is None:
                continue
            feats_row, drafted_len, was_copy = prev
            if drafted_len <= 0:
                continue
            accepted = max(0, len(sampled) - 1)
            if was_copy:
                self._copy_drafter.observe(req_id, accepted, drafted_len)
            elif feats_row is not None and getattr(self, "online_irls", False):
                req_state = req_by_id.get(req_id)
                temp = (
                    float(getattr(req_state.sampling_params, "temperature", 0.0) or 0.0)
                    if req_state is not None
                    else 0.0
                )
                if temp < GREEDY_TEMPERATURE_EPS:
                    self._estimator.observe(feats_row, accepted, drafted_len)
                    observed_dspark = True
        if observed_dspark:
            self._estimator.maybe_refit()

    def _allocate_adaptive_counts(
        self,
        req_ids: Sequence[str],
        probs: np.ndarray,
        limits: Sequence[int],
        *,
        stochastic: bool = False,
    ) -> list[int]:
        """Choose per-request draft lengths maximizing expected tok/step-time."""
        b = len(req_ids)
        if b == 0:
            return []
        dead_tau_b4 = float(getattr(self, "dead_rows_tau_b4", -1.0))
        explicit_b4_tau = b >= 4 and dead_tau_b4 >= 0.0
        if explicit_b4_tau:
            dead_tau = dead_tau_b4
        else:
            dead_tau = float(getattr(self, "dead_rows_tau", _DEFAULT_DEAD_ROWS_TAU))
        c1_stoch_scale = float(getattr(self, "c1_stoch_scale", 0.0))
        c1_scale = (
            c1_stoch_scale
            if (stochastic and b == 1 and c1_stoch_scale > 0.0)
            else getattr(self, "c1_scale", _SINGLE_REQ_CALIBRATED_ROW_COST_SCALE)
        )
        c2_scale = (
            float(getattr(self, "c2_stoch_scale", 0.0))
            if (stochastic and b >= 2)
            else float(getattr(self, "c2_scale", 0.0))
        )
        c4_scale = (
            float(getattr(self, "c4_stoch_scale", 0.0))
            if (stochastic and b >= 2)
            else float(getattr(self, "c4_scale", 0.0))
        )
        online_cost = getattr(self, "_online_cost", None)
        eff_row_cost = (
            online_cost.row_cost(b) if online_cost is not None else self.row_cost
        )
        if b <= 1:
            eff_rc = eff_row_cost * c1_scale
        elif 2 <= b <= 3 and c2_scale > 0.0:
            eff_rc = eff_row_cost * c2_scale
        elif b >= 4 and c4_scale > 0.0:
            eff_rc = eff_row_cost * c4_scale
        else:
            req_scale = (
                1.0 + _SMALL_BATCH_L2_ROW_COST_BONUS / float(b)
                if b < _SMALL_BATCH_COALESCE_REQS
                else 1.0
            )
            eff_rc = eff_row_cost * req_scale

        if stochastic and b >= 4:
            dead_tau = max(
                dead_tau, float(getattr(self, "dead_rows_tau_b4_stoch", 0.20))
            )
        elif stochastic and 2 <= b <= 3:
            dead_tau_b2_stoch = float(
                getattr(self, "dead_rows_tau_b2_stoch", -1.0)
            )
            if dead_tau_b2_stoch >= 0.0:
                dead_tau = max(dead_tau, dead_tau_b2_stoch)
        elif not stochastic and not explicit_b4_tau and dead_tau > 0.0 and eff_rc > 0.0:
            dead_tau = min(dead_tau, (2.0 * eff_rc) / (1.0 + 3.0 * eff_rc))

        candidates: list[tuple[float, int]] = []
        for idx, (limit, p_row) in enumerate(zip(limits, probs, strict=True)):
            s = 1.0
            for j in range(limit):
                s *= float(p_row[j])
                if j > 0 and dead_tau > 0.0 and s < dead_tau:
                    break
                candidates.append((s, idx))

        candidates.sort(key=lambda item: item[0], reverse=True)
        total_avail = len(candidates)
        max_verify_b4_stoch = int(getattr(self, "max_verify_rows_b4_stoch", 0))
        eff_max_verify_b4 = (
            max_verify_b4_stoch
            if (stochastic and max_verify_b4_stoch > 0)
            else int(getattr(self, "max_verify_rows_b4", 0))
        )
        max_verify_b2_stoch = int(getattr(self, "max_verify_rows_b2_stoch", 0))
        eff_max_verify_b2 = (
            max_verify_b2_stoch
            if (stochastic and max_verify_b2_stoch > 0)
            else int(getattr(self, "max_verify_rows_b2", 0))
        )
        if b >= 4 and eff_max_verify_b4 > b:
            total_avail = min(total_avail, eff_max_verify_b4 - b)
        elif 2 <= b <= 3 and eff_max_verify_b2 > b:
            total_avail = min(total_avail, eff_max_verify_b2 - b)
        tile_cost_share = float(
            getattr(self, "tile_cost_share", _CALIBRATED_TILE_COST_SHARE)
        )
        best_m = 0
        best_util = float(b) / _step_cost_factor(
            b,
            num_reqs=b,
            row_cost=eff_row_cost,
            k_draft=self.num_draft_tokens,
            c1_scale=c1_scale,
            c2_scale=c2_scale,
            c4_scale=c4_scale,
            tile_cost_share=tile_cost_share,
        )
        cum_gain = float(b)
        for m in range(1, total_avail + 1):
            cum_gain += candidates[m - 1][0]
            util = cum_gain / _step_cost_factor(
                b + m,
                num_reqs=b,
                row_cost=eff_row_cost,
                k_draft=self.num_draft_tokens,
                c1_scale=c1_scale,
                c2_scale=c2_scale,
                c4_scale=c4_scale,
                tile_cost_share=tile_cost_share,
            )
            if util > best_util:
                best_util = util
                best_m = m

        counts = [0] * b
        for m in range(best_m):
            counts[candidates[m][1]] += 1

        # Exploration guard so long low-confidence tails still re-probe after idle steps.
        for idx, req_id in enumerate(req_ids):
            if counts[idx] == 0 and limits[idx] >= 1:
                idle = self._idle_zero_steps.get(req_id, 0) + 1
                if idle >= _EXPLORE_AFTER_IDLE_STEPS:
                    counts[idx] = 1
                    self._idle_zero_steps[req_id] = 0
                else:
                    self._idle_zero_steps[req_id] = idle
            elif counts[idx] > 0:
                self._idle_zero_steps[req_id] = 0
        return counts

    def _select_draft_tokens(
        self,
        *,
        req_ids: Sequence[str],
        limits: Sequence[int],
        toks_host: list[list[int]],
        probs_np: np.ndarray,
        feats_np: np.ndarray | None,
        is_copy: Sequence[bool],
        stochastic: bool,
    ) -> DraftTokenIds | None:
        out_req_ids: list[str] = []
        out_drafts: list[list[int]] = []
        if self.adaptive_verification:
            chosen_counts = self._allocate_adaptive_counts(
                req_ids, probs_np, limits, stochastic=stochastic
            )
            for idx, (req_id, keep, row_toks) in enumerate(
                zip(req_ids, chosen_counts, toks_host, strict=True)
            ):
                if keep > 0:
                    self._last_proposed[req_id] = (
                        None if (is_copy[idx] or feats_np is None) else feats_np[idx].copy(),
                        keep,
                        is_copy[idx],
                    )
                    out_req_ids.append(req_id)
                    out_drafts.append(row_toks[:keep])
        else:
            tau = float(envs.VLLM_METAL_DSPARK_TAU)
            probs_host = probs_np.tolist()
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

    def _finalize_evaluated_proposal(
        self,
        *,
        req_ids: Sequence[str],
        states: Sequence[Any],
        limits: Sequence[int],
        copy_proposals: Sequence[list[int] | None],
        copy_rates: Sequence[float],
        toks_host: list[list[int]],
        raw_conf_np: np.ndarray,
        margins_np: np.ndarray | None,
    ) -> DraftTokenIds | None:
        is_copy = [False] * len(req_ids)
        stochastic = False
        if self.adaptive_verification:
            temps = [
                float(getattr(s.sampling_params, "temperature", 0.0) or 0.0)
                for s in states
            ]
            stochastic = any(t >= 0.05 for t in temps)
            feats_np: np.ndarray | None = self._estimator.build_features(
                raw_conf_np, margins_np, temperatures=temps
            )
            greedy_mask = [t < GREEDY_TEMPERATURE_EPS for t in temps]
            b4_greedy_bonus = float(getattr(self, "greedy_bonus_scale_b4", -1.0))
            eff_greedy_bonus = (
                b4_greedy_bonus
                if (len(req_ids) >= 4 and b4_greedy_bonus >= 0.0)
                else float(getattr(self, "greedy_bonus_scale", 1.0))
            )
            bonus_scale = (
                0.0
                if getattr(self, "online_irls", False)
                else eff_greedy_bonus
            )
            stoch_bonus_scale = (
                0.0
                if getattr(self, "online_irls", False)
                else float(getattr(self, "stoch_bonus_scale", 0.0))
            )
            probs_np = self._estimator.predict(
                feats_np,
                greedy_mask=greedy_mask,
                greedy_bonus_scale=bonus_scale,
                stoch_bonus_scale=stoch_bonus_scale,
            )
            # Override per request if suffix copy beats DSpark expected yield.
            for idx, (c_toks, c_rate, limit) in enumerate(
                zip(copy_proposals, copy_rates, limits, strict=True)
            ):
                if c_toks is None:
                    continue
                c_len = min(len(c_toks), limit)
                dspark_gain = 0.0
                s_ds = 1.0
                for j in range(limit):
                    s_ds *= float(probs_np[idx, j])
                    dspark_gain += s_ds
                copy_gain = sum(c_rate ** (j + 1) for j in range(c_len))
                if copy_gain > dspark_gain:
                    toks_host[idx][:c_len] = c_toks[:c_len]
                    probs_np[idx, :c_len] = c_rate
                    probs_np[idx, c_len:] = 0.0
                    is_copy[idx] = True
        else:
            feats_np = None
            z = np.clip(raw_conf_np, -40.0, 40.0)
            probs_np = 1.0 / (1.0 + np.exp(-z))
        return self._select_draft_tokens(
            req_ids=req_ids,
            limits=limits,
            toks_host=toks_host,
            probs_np=probs_np,
            feats_np=feats_np,
            is_copy=is_copy,
            stochastic=stochastic,
        )

    def _prepare_proposal(
        self, ctx: ProposeContext, *, async_submit: bool
    ) -> _PendingDSparkProposal | DraftTokenIds | None:
        if self.storage is None or self.mtp_views is None:
            raise RuntimeError("DSpark cache is not bound to scheduler KV")

        # Drain any prior unresolved async proposal so _last_proposed is visible
        # to _observe_verified_step (including on Rank 1 without take_draft_token_ids).
        self._drain_pending_proposal()

        if ctx.finished_req_ids:
            self.release_requests(ctx.finished_req_ids)

        self._ingest_committed(ctx)
        self._observe_verified_step(ctx)

        eligible = self.controller.draft_eligible_requests(
            ctx.decode_reqs,
            ctx.decode_token_ids,
            ctx.prefill_reqs,
            ctx.prefill_token_ids,
            ctx.prefill_result_modes,
            ctx.request_states,
        )

        req_ids: list[str] = []
        states: list[Any] = []
        anchors: list[int] = []
        end_positions: list[int] = []
        replay_starts: list[int] = []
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
            blocks = cached_state_block_ids(state)
            validate_scheduler_blocks(
                req_id,
                blocks[self._group_by_layer[0]],
                self._block_size,
                total_positions=end,
            )
            floor = int(getattr(state, "decoder_floor", self._floors.get(req_id, 0)) or 0)
            self._floors[req_id] = floor
            req_ids.append(req_id)
            states.append(state)
            anchors.append(int(state.token_ids[-1]))
            end_positions.append(end)
            replay_starts.append(floor)
            block_ids_list.append(blocks)
            limits.append(limit)

        if not req_ids:
            pending_views = tuple(self.mtp_views or ())
            if pending_views:
                mx.async_eval(*pending_views)
            return None

        any_stoch_req = any(
            float(getattr(s.sampling_params, "temperature", 0.0) or 0.0) >= 0.05
            for s in states
        )
        max_b4_stoch = int(getattr(self, "max_draft_b4_stoch", 0))
        eff_max_b4 = (
            max_b4_stoch
            if (any_stoch_req and max_b4_stoch > 0)
            else self.max_draft_b4
        )
        max_b2_stoch = int(getattr(self, "max_draft_b2_stoch", 0))
        eff_max_b2 = (
            max_b2_stoch
            if (any_stoch_req and max_b2_stoch > 0)
            else self.max_draft_b2
        )
        if len(req_ids) >= 4:
            if eff_max_b4 > 0:
                limits = [min(lim, eff_max_b4) for lim in limits]
        elif len(req_ids) >= 2:
            if eff_max_b2 > 0:
                limits = [min(lim, eff_max_b2) for lim in limits]

        n_draft = max(limits)

        # CopyDrafter: attempt C-speed suffix match before firing MTP layers.
        copy_proposals: list[list[int] | None] = [None] * len(req_ids)
        copy_rates: list[float] = [0.0] * len(req_ids)
        if self.adaptive_verification:
            for idx, (req_id, state, limit) in enumerate(
                zip(req_ids, states, limits, strict=True)
            ):
                matched = self._copy_drafter.match(req_id, state.token_ids, limit)
                if matched is not None:
                    copy_proposals[idx] = matched
                    copy_rates[idx], _ = self._copy_drafter.copy_rate(req_id)

        all_full_copy = (
            self.adaptive_verification
            and bool(req_ids)
            and all(
                c is not None and len(c) == limit
                for c, limit in zip(copy_proposals, limits, strict=True)
            )
        )

        if all_full_copy:
            pending_views = tuple(self.mtp_views or ())
            if pending_views:
                mx.async_eval(*pending_views)
            probs_np = np.zeros((len(req_ids), n_draft), dtype=np.float64)
            toks_host: list[list[int]] = []
            stochastic = any(
                float(getattr(s.sampling_params, "temperature", 0.0) or 0.0) >= 0.05
                for s in states
            )
            for idx, (c_toks, c_rate) in enumerate(
                zip(copy_proposals, copy_rates, strict=True)
            ):
                assert c_toks is not None
                toks_host.append(c_toks)
                probs_np[idx, : len(c_toks)] = c_rate
            return self._select_draft_tokens(
                req_ids=req_ids,
                limits=limits,
                toks_host=toks_host,
                probs_np=probs_np,
                feats_np=None,
                is_copy=[True] * len(req_ids),
                stochastic=stochastic,
            )

        draft_out = self._run_draft(
            anchors,
            end_positions,
            block_ids_list,
            n_draft=n_draft,
            replay_starts=replay_starts,
        )
        if len(draft_out) == 3:
            draft_tokens, conf_logits, margins = draft_out
        else:
            draft_tokens, conf_logits = draft_out
            margins = None

        pending_views = tuple(self.mtp_views or ())
        conf_f32 = (
            conf_logits
            if conf_logits.dtype == mx.float32
            else conf_logits.astype(mx.float32)
        )
        margins_f32 = (
            None
            if margins is None
            else (margins if margins.dtype == mx.float32 else margins.astype(mx.float32))
        )

        if async_submit:
            if margins_f32 is not None:
                mx.async_eval(draft_tokens, conf_f32, margins_f32, *pending_views)
            else:
                mx.async_eval(draft_tokens, conf_f32, *pending_views)
            pending = _PendingDSparkProposal(
                req_ids=tuple(req_ids),
                states=tuple(states),
                limits=tuple(limits),
                copy_proposals=tuple(copy_proposals),
                copy_rates=tuple(copy_rates),
                draft_tokens=draft_tokens,
                conf_f32=conf_f32,
                margins_f32=margins_f32,
                pending_views=pending_views,
            )
            self._pending_proposal = pending
            return pending

        if margins_f32 is not None:
            mx.eval(
                draft_tokens,
                conf_f32,
                margins_f32,
                *pending_views,
            )
            margins_np: np.ndarray | None = np.asarray(margins_f32, dtype=np.float64)
        else:
            mx.eval(
                draft_tokens,
                conf_f32,
                *pending_views,
            )
            margins_np = None

        toks_host = draft_tokens.tolist()  # type: ignore[assignment]
        raw_conf_np = np.asarray(conf_f32, dtype=np.float64)
        return self._finalize_evaluated_proposal(
            req_ids=req_ids,
            states=states,
            limits=limits,
            copy_proposals=copy_proposals,
            copy_rates=copy_rates,
            toks_host=toks_host,
            raw_conf_np=raw_conf_np,
            margins_np=margins_np,
        )

    def propose_async(
        self, ctx: ProposeContext
    ) -> _PendingDSparkProposal | DraftTokenIds | None:
        """Submit DSpark drafting asynchronously so post-step scheduler work overlaps."""
        return self._prepare_proposal(ctx, async_submit=True)

    def resolve_proposal(
        self, pending: _PendingDSparkProposal | DraftTokenIds | None = None
    ) -> DraftTokenIds | None:
        """Materialize an in-flight asynchronous DSpark proposal into ``DraftTokenIds``."""
        if pending is None:
            pending = getattr(self, "_pending_proposal", None)
        if pending is None:
            return None
        if isinstance(pending, DraftTokenIds):
            return pending
        if getattr(self, "_pending_proposal", None) is pending:
            self._pending_proposal = None
        if pending.margins_f32 is not None:
            mx.eval(
                pending.draft_tokens,
                pending.conf_f32,
                pending.margins_f32,
                *pending.pending_views,
            )
            margins_np: np.ndarray | None = np.asarray(
                pending.margins_f32, dtype=np.float64
            )
        else:
            mx.eval(
                pending.draft_tokens,
                pending.conf_f32,
                *pending.pending_views,
            )
            margins_np = None
        toks_host: list[list[int]] = pending.draft_tokens.tolist()  # type: ignore[assignment]
        raw_conf_np = np.asarray(pending.conf_f32, dtype=np.float64)
        return self._finalize_evaluated_proposal(
            req_ids=pending.req_ids,
            states=pending.states,
            limits=pending.limits,
            copy_proposals=pending.copy_proposals,
            copy_rates=pending.copy_rates,
            toks_host=toks_host,
            raw_conf_np=raw_conf_np,
            margins_np=margins_np,
        )

    def propose(self, ctx: ProposeContext) -> DraftTokenIds | None:
        res = self._prepare_proposal(ctx, async_submit=False)
        if isinstance(res, _PendingDSparkProposal):
            return self.resolve_proposal(res)
        return res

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
            updates[req_id] = end
            state = ctx.request_states.get(req_id)
            floor = int(getattr(state, "decoder_floor", self._floors.get(req_id, 0)) or 0)
            self._floors[req_id] = floor
            keep = min(count, self.sliding_window) if is_prefill else count
            pos_start = max(end - keep, floor)
            if pos_start >= end:
                return
            eff_keep = end - pos_start
            slice_start = start_row + (count - eff_keep)
            slices.append(slice(slice_start, start_row + count))
            pos_np = np.arange(pos_start, end, dtype=np.int32)
            pos_parts.append(pos_np)
            bt_np_cache = getattr(self, "_ingest_bt_np_cache", None)
            if bt_np_cache is None:
                bt_np_cache = {}
                self._ingest_bt_np_cache = bt_np_cache
            for m, g_idx in enumerate(self._group_by_layer):
                grp = block_ids[g_idx]
                cached_bt = bt_np_cache.get(id(grp))
                if cached_bt is not None and cached_bt[0] is grp:
                    bt_np = cached_bt[1]
                else:
                    bt_np = np.asarray(grp, dtype=np.int32)
                    if len(bt_np_cache) > 256:
                        bt_np_cache.clear()
                    bt_np_cache[id(grp)] = (grp, bt_np)
                slots_np = bt_np[pos_np // bs] * bs + (pos_np % bs)
                slot_parts_by_layer[m].append(slots_np)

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
            self._valid_ends.update(updates)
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
        fused_kv = getattr(self.mtp, "_kv_proj_fused", None)
        if fused_kv is not None:
            kv_cat = mx.quantized_matmul(
                main_x,
                fused_kv.weight,
                fused_kv.scales,
                transpose=True,
                group_size=fused_kv.group_size,
                bits=fused_kv.bits,
                mode=fused_kv.mode,
            )
            if kv_cat.dtype != self.dtype:
                kv_cat = kv_cat.astype(self.dtype)
            splits = getattr(
                self.mtp,
                "_kv_proj_splits",
                tuple(
                    int(layer.self_attn.kv_proj.weight.shape[0])
                    for layer in self.mtp.layers
                ),
            )
            kv_offset = 0
            kv_per_layer: list[mx.array] = []
            for width in splits:
                kv_per_layer.append(kv_cat[:, kv_offset : kv_offset + width])
                kv_offset += width
        else:
            kv_per_layer = [
                layer.self_attn.kv_proj(main_x).astype(self.dtype)
                for layer in self.mtp.layers
            ]
        for m, layer in enumerate(self.mtp.layers):
            attn = layer.self_attn
            slots_arr = mx.array(np.concatenate(slot_parts_by_layer[m]), dtype=mx.int32)
            self.mtp_views[m] = ops.dsv41_kv_norm_rope_write_window(
                kv_per_layer[m],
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
        if self.mtp_views and not getattr(self, "_defer_ingest_flush", False):
            mx.async_eval(*self.mtp_views)

    @staticmethod
    def _contiguous_pairs(slices: list[slice]) -> list[tuple[int, int]]:
        cur = 0
        out: list[tuple[int, int]] = []
        for s in slices:
            span = s.stop - s.start
            out.append((cur, cur + span))
            cur += span
        return out

    def _run_draft(
        self,
        anchors: Sequence[int],
        end_positions: Sequence[int],
        block_ids_list: Sequence[tuple[tuple[int, ...], ...]],
        *,
        n_draft: int,
        replay_starts: Sequence[int] | None = None,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """Unified Metal paged MTP draft forward across BS=1..32."""
        from mlx_lm.layers.moe import QuantizedSwitchLinear, SwitchLinear
        from mlx_lm.models.deepseek_v41.kernels import hc_collapse_rmsnorm
        from mlx_lm.models.deepseek_v41.layers import (
            _expand,
            _fake_quant_fp8,
            apply_o_a_proj,
            collapse,
        )

        assert self.mtp_views is not None
        b = len(anchors)
        block_size = self.block_size_draft
        anchor_mx = mx.array(anchors, dtype=mx.int32)
        noise_vec = getattr(self, "_cached_noise_vec", None)
        if noise_vec is None:
            noise_id = mx.full(
                (1, 1), self.mtp.args.dspark_noise_token_id, dtype=mx.int32
            )
            noise_vec = self.target_model.model.embed_tokens(noise_id)
            mx.eval(noise_vec)
            self._cached_noise_vec = noise_vec
        anchor_emb = self.target_model.model.embed_tokens(anchor_mx[:, None])
        if block_size > 1:
            noise_tail = mx.broadcast_to(
                noise_vec, (b, block_size - 1, self.mtp.args.hidden_size)
            )
            emb = mx.concatenate([anchor_emb, noise_tail], axis=1)
        else:
            emb = anchor_emb
        streams = mx.broadcast_to(
            emb[:, :, None, :],
            (b, block_size, self.mtp.args.hc_mult, self.mtp.args.hidden_size),
        )
        pre_mix_cache = getattr(self, "_cached_pre_mix", None)
        if pre_mix_cache is None:
            pre_mix_cache = {}
            self._cached_pre_mix = pre_mix_cache
        pre_mix = pre_mix_cache.get(b)
        if pre_mix is None:
            pre_mix = mx.zeros(
                (b, block_size, self.mtp.args.hc_mult), dtype=mx.float32
            )
            pre_mix[..., 0] = 1.0
            mx.eval(pre_mix)
            pre_mix_cache[b] = pre_mix

        pos_flat = mx.array(
            np.concatenate(
                [np.arange(p, p + block_size, dtype=np.int32) for p in end_positions]
            ),
            dtype=mx.int32,
        )
        ctx_lens_mx = mx.array(end_positions, dtype=mx.int32)
        replay_mx = (
            mx.array(replay_starts, dtype=mx.int32)
            if replay_starts is not None
            else None
        )
        bt_by_group: dict[int, mx.array] = {}
        bt_cache = getattr(self, "_bt_decode_cache", None)
        if bt_cache is None:
            bt_cache = {}
            self._bt_decode_cache = bt_cache
        for g_idx in set(self._group_by_layer):
            tables = [blocks[g_idx] for blocks in block_ids_list]
            bt_by_group[g_idx] = _build_padded_block_table_cached(
                bt_cache, g_idx, tables
            )

        ops = get_ops()
        use_fused_hc = (
            self.mtp.args.hc_mult == 4
            and (self.mtp.args.hidden_size % 128) == 0
            and streams.dtype in (mx.bfloat16, mx.float16)
        )
        pending_prev: tuple[mx.array, mx.array, mx.array] | None = None
        layer_specs = getattr(self, "_mtp_layer_specs", None)
        if layer_specs is None:
            layer_specs = self._build_mtp_layer_specs()
            self._mtp_layer_specs = layer_specs
        fake_fp8_ok = hasattr(ops, "dsv41_kv_norm_rope_fake_fp8")

        for (
            m,
            _layer,
            attn,
            fused_qk,
            fqk_nax_ok,
            fqk_exact_wk,
            qb_nax_ok,
            qb_exact_wk,
            ob_nax_ok,
            ob_exact_wk,
            q_a_norm,
            q_b_proj,
            rope_freqs,
            rope_mscale,
            inv_rope_mscale,
            kv_norm_w,
            kv_norm_eps,
            attn_num_heads,
            attn_head_dim,
            attn_o_groups,
            attn_head_scale,
            sinks_f32,
            use_grouped_oa,
            oa_is_qswitch,
            oa_use_grouped_nax,
            oa_w,
            oa_s,
            oa_b,
            oa_gs,
            oa_bits,
            oa_mode,
            oa_gscale,
            oa_wt,
            o_b_proj,
            sharding_group,
            is_sharded,
            attn_hc,
            attn_fn,
            attn_scale,
            attn_base,
            attn_hc_eps,
            attn_iters,
            in_ln_w,
            in_ln_eps,
            ffn_hc,
            ffn_fn,
            ffn_scale,
            ffn_base,
            ffn_hc_eps,
            ffn_iters,
            post_ln_w,
            post_ln_eps,
            mlp,
        ) in layer_specs:
            if use_fused_hc:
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
                        capture_aux=False,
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
                        capture_aux=False,
                    )
                streams, x, attn_pre, attn_post, attn_comb = hc1[:5]
                pending_prev = None
            else:
                attn_pre, attn_post, attn_comb = attn_hc(streams)
                x = hc_collapse_rmsnorm(
                    streams,
                    pre_mix,
                    in_ln_w,
                    eps=in_ln_eps,
                )

            b_toks = b * block_size
            if fused_qk is not None:
                x_2d = x.reshape(b_toks, -1)
                if (
                    fqk_nax_ok
                    and 9 <= b_toks <= 10
                    and x_2d.dtype in (mx.bfloat16, mx.float16)
                ):
                    qkv = ops.dsv41_mxfp8_qmv(
                        x_2d, fused_qk.weight, fused_qk.scales, 8, False
                    )
                elif (
                    fqk_exact_wk in (1, 2, 4)
                    and (4 <= b_toks <= 8 or 11 <= b_toks <= 32)
                    and x_2d.dtype in (mx.bfloat16, mx.float16)
                ):
                    qkv = ops.dsv41_mxfp8_qmv(
                        x_2d, fused_qk.weight, fused_qk.scales, fqk_exact_wk, True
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
                q_raw = qkv[:, : attn.q_lora_rank]
                kv_raw = qkv[:, attn.q_lora_rank :]
            else:
                q_raw = attn.q_a_proj(x).reshape(b_toks, attn.q_lora_rank)
                kv_raw = attn.kv_proj(x).reshape(b_toks, attn_head_dim)

            q_res = q_a_norm(q_raw)
            if (
                qb_nax_ok
                and 5 <= b_toks <= 10
                and q_res.dtype in (mx.bfloat16, mx.float16)
            ):
                q_flat = ops.dsv41_mxfp8_qmv(
                    q_res, q_b_proj.weight, q_b_proj.scales, 4, False
                ).reshape(b_toks, attn_num_heads, attn_head_dim)
            elif (
                qb_exact_wk in (1, 2, 4)
                and (b_toks == 4 or 11 <= b_toks <= 16)
                and q_res.dtype in (mx.bfloat16, mx.float16)
            ):
                q_flat = ops.dsv41_mxfp8_qmv(
                    q_res, q_b_proj.weight, q_b_proj.scales, qb_exact_wk, True
                ).reshape(b_toks, attn_num_heads, attn_head_dim)
            else:
                q_flat = q_b_proj(q_res).reshape(
                    b_toks, attn_num_heads, attn_head_dim
                )
            q_in = q_flat if q_flat.dtype == self.dtype else q_flat.astype(self.dtype)
            q_roped = ops.dsv41_paged_rope(
                q_in,
                pos_flat,
                rope_freqs,
                scale=1.0,
                mscale=rope_mscale,
                inverse=False,
            )

            if attn_head_dim == 512 and fake_fp8_ok:
                kv_in = kv_raw if kv_raw.dtype == self.dtype else kv_raw.astype(self.dtype)
                draft_kv = ops.dsv41_kv_norm_rope_fake_fp8(
                    kv_in,
                    kv_norm_w,
                    pos_flat,
                    rope_freqs,
                    kv_norm_eps,
                    1.0,
                    rope_mscale,
                )
            else:
                kv_flat = attn.kv_norm(kv_raw).reshape(b * block_size, 1, attn_head_dim)
                kv_roped = ops.dsv41_paged_rope(
                    kv_flat if kv_flat.dtype == self.dtype else kv_flat.astype(self.dtype),
                    pos_flat,
                    rope_freqs,
                    scale=1.0,
                    mscale=rope_mscale,
                    inverse=False,
                ).reshape(b, block_size, attn_head_dim)
                draft_kv = _fake_quant_fp8(kv_roped, 32).reshape(
                    b * block_size, attn_head_dim
                )
                if draft_kv.dtype != self.dtype:
                    draft_kv = draft_kv.astype(self.dtype)

            win_bt = bt_by_group[self._group_by_layer[m]]
            out_flat = ops.dsv41_paged_mtp_draft_mla(
                q_roped,
                draft_kv,
                sinks_f32,
                self.mtp_views[m],
                win_bt,
                ctx_lens_mx,
                block_size,
                self.sliding_window,
                attn_head_scale,
                rope_freqs=rope_freqs,
                rope_scale=1.0,
                rope_inv_mscale=inv_rope_mscale,
                replay_starts=replay_mx,
                out_groups=attn_o_groups if use_grouped_oa else 0,
            )
            if use_grouped_oa:
                if oa_is_qswitch:
                    if oa_use_grouped_nax and (b * block_size) <= 32:
                        out_g = ops.dsv41_mxfp8_grouped_proj(out_flat, oa_w, oa_s)
                    else:
                        out_g = mx.quantized_matmul(
                            out_flat,
                            oa_w,
                            oa_s,
                            oa_b,
                            transpose=True,
                            group_size=oa_gs,
                            bits=oa_bits,
                            mode=oa_mode,
                            global_scale=oa_gscale,
                        ).swapaxes(0, 1)
                else:
                    out_g = (out_flat @ oa_wt).swapaxes(0, 1)
            else:
                out_g = apply_o_a_proj(
                    attn.o_a_proj,
                    out_flat.reshape(b * block_size, attn_o_groups, -1),
                    attn._group_ids,
                )
            ob_in = out_g.reshape(b, block_size, -1)
            if (
                ob_nax_ok
                and 5 <= b_toks <= 10
                and ob_in.dtype in (mx.bfloat16, mx.float16)
            ):
                h = ops.dsv41_mxfp8_qmv(ob_in, o_b_proj.weight, o_b_proj.scales, 4, False)
            elif (
                ob_exact_wk in (1, 2, 4)
                and (b_toks == 4 or 11 <= b_toks <= 32)
                and ob_in.dtype in (mx.bfloat16, mx.float16)
            ):
                h = ops.dsv41_mxfp8_qmv(
                    ob_in, o_b_proj.weight, o_b_proj.scales, ob_exact_wk, True
                )
            else:
                h = o_b_proj(ob_in)
            if is_sharded:
                h = mx.distributed.all_sum(h, group=sharding_group)
            if use_fused_hc:
                hc2 = ops.dsv41_hc_fused(
                    streams,
                    attn_pre,
                    ffn_fn,
                    ffn_scale,
                    ffn_base,
                    post_ln_w,
                    prev_x=h,
                    prev_post=attn_post,
                    prev_comb=attn_comb,
                    hc_eps=ffn_hc_eps,
                    norm_eps=post_ln_eps,
                    iters=ffn_iters,
                    capture_aux=False,
                )
                streams, h_mlp_in, ffn_pre, ffn_post, ffn_comb = hc2[:5]
                h_mlp = mlp(h_mlp_in, input_ids=None)
                pending_prev = (h_mlp, ffn_post, ffn_comb)
                pre_mix = ffn_pre
            else:
                streams = _expand(h, streams, attn_post, attn_comb)

                ffn_pre, ffn_post, ffn_comb = ffn_hc(streams)
                h = mlp(
                    hc_collapse_rmsnorm(
                        streams,
                        attn_pre,
                        post_ln_w,
                        eps=post_ln_eps,
                    ),
                    input_ids=None,
                )
                streams = _expand(h, streams, ffn_post, ffn_comb)
                pre_mix = ffn_pre

            if m == 0 and len(layer_specs) > 1:
                if pending_prev is not None:
                    mx.async_eval(streams, pre_mix, *pending_prev)
                else:
                    mx.async_eval(streams, pre_mix)

        if pending_prev is not None:
            px, pp, pc = pending_prev
            streams = ops.dsv41_hc_expand(px, streams, pp, pc)[0]

        head_hidden = collapse(streams, pre_mix)[:, :n_draft, :]
        hidden = mx.fast.rms_norm(
            head_hidden, self.mtp.norm.weight, float(self.mtp.norm.eps)
        )
        mx.async_eval(head_hidden, hidden)
        return self._markov_readout(head_hidden, hidden, anchor_mx, n_draft=n_draft)

    def _project_draft_lm_local(self, x_2d: mx.array) -> mx.array:
        """Project draft hidden states using cached MXFP8 LM head weights when eligible."""
        lm_head = self.target_model.lm_head
        if int(x_2d.shape[0]) == 0:
            return lm_head._project_local(x_2d)
        w = getattr(lm_head, "weight", None)
        if (
            getattr(self, "fp8_draft_lm_head", True)
            and isinstance(w, mx.array)
            and w.ndim == 2
            and w.dtype in (mx.bfloat16, mx.float16)
            and int(w.shape[1]) % 32 == 0
        ):
            cache = getattr(self, "_draft_lm_fp8_cache", None)
            wid = id(w)
            if cache is None or cache[0] != wid:
                wq, ws = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")
                mx.eval(wq, ws)
                nax_ok = (int(wq.shape[0]) % 32) == 0 and ((int(wq.shape[1]) * 4) % 128) == 0
                exact_wk = 1 if (nax_ok and (int(wq.shape[0]) % 64) == 0) else 0
                cache = (wid, wq, ws, nax_ok, exact_wk)
                self._draft_lm_fp8_cache = cache
            m_rows = int(x_2d.shape[0])
            ops = get_ops()
            if (
                cache[3]
                and 4 <= m_rows <= 10
                and x_2d.dtype in (mx.bfloat16, mx.float16)
                and _dsv41_nax_qmv_enabled(ops)
            ):
                out = ops.dsv41_mxfp8_qmv(x_2d, cache[1], cache[2], 4, False)
            elif (
                cache[4] == 1
                and 11 <= m_rows <= 16
                and x_2d.dtype in (mx.bfloat16, mx.float16)
                and _dsv41_nax_qmv_enabled(ops)
            ):
                out = ops.dsv41_mxfp8_qmv(x_2d, cache[1], cache[2], 1, True)
            else:
                out = mx.quantized_matmul(
                    x_2d,
                    cache[1],
                    cache[2],
                    transpose=True,
                    group_size=32,
                    bits=8,
                    mode="mxfp8",
                )
            return out if out.dtype == x_2d.dtype else out.astype(x_2d.dtype)
        return lm_head._project_local(x_2d)

    def _markov_readout(
        self,
        head_hidden: mx.array,
        hidden: mx.array,
        anchor_ids: mx.array,
        *,
        n_draft: int,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        from mlx_lm.models.deepseek_v41.packed_bf16 import PackedBF16LMHead

        mtp = self.mtp
        target = self.target_model
        b = int(hidden.shape[0])
        vocab_size = int(mtp.args.vocab_size)
        group = mtp.sharding_group
        sharded_vocab = (
            group is not None
            and group.size() > 1
            and isinstance(target.lm_head, PackedBF16LMHead)
            and target.lm_head.sharding_group is not None
            and target.lm_head.local_vocab_size < vocab_size
            and mtp.markov_head.head.weight.shape[0] == target.lm_head.local_vocab_size
        )
        prev = anchor_ids
        out_toks: list[mx.array] = []
        markov_embeds: list[mx.array] = []
        margins_list: list[mx.array] = []

        ops = get_ops()
        markov_head_lin = getattr(mtp.markov_head, "head", None)
        can_fuse_markov = (
            isinstance(markov_head_lin, nn.Linear)
            and "bias" not in markov_head_lin
            and markov_head_lin.weight.dtype in (mx.bfloat16, mx.float16, mx.float32)
        )
        hidden_nb = mx.contiguous(hidden.swapaxes(0, 1))
        if sharded_vocab:
            assert group is not None
            world, rank = group.size(), group.rank()
            local_v = target.lm_head.local_vocab_size
            offset = rank * local_v
            valid_cols = max(0, min(local_v, vocab_size - offset))
            base_local = self._project_draft_lm_local(
                hidden_nb.reshape(-1, hidden.shape[-1])
            ).reshape(n_draft, b, local_v)
            use_unfused_markov = (
                can_fuse_markov
                and base_local.dtype in (mx.bfloat16, mx.float16, mx.float32)
            )
            for i in range(n_draft):
                m_emb = mtp.markov_head.embed_tokens(prev)
                markov_embeds.append(m_emb[:, None, :])
                if use_unfused_markov:
                    assert markov_head_lin is not None
                    bias_local = (
                        m_emb.astype(markov_head_lin.weight.dtype)
                        @ markov_head_lin.weight.T
                    )
                else:
                    bias_local = mtp.markov_head.bias(m_emb)
                if bias_local.dtype != base_local.dtype:
                    bias_local = bias_local.astype(base_local.dtype)
                top2_loc = ops.dsv41_top2_argmax(
                    base_local[i],
                    vocab_offset=offset,
                    valid_cols=valid_cols,
                    bias=bias_local,
                )
                gathered = mx.distributed.all_gather(top2_loc, group=group).reshape(
                    world, b, 3
                )
                prev, margin = _resolve_sharded_top2_margin(
                    gathered, vocab_size=vocab_size, margin_cap=_MARGIN_CAP
                )
                margins_list.append(margin[:, None])
                out_toks.append(prev[:, None])
        else:
            if isinstance(target.lm_head, PackedBF16LMHead) and (
                target.lm_head.sharding_group is None
                or target.lm_head.sharding_group.size() <= 1
            ):
                base_logits = self._project_draft_lm_local(
                    hidden_nb.reshape(-1, hidden.shape[-1])
                ).reshape(n_draft, b, target.lm_head.local_vocab_size)
                if int(base_logits.shape[-1]) > vocab_size:
                    base_logits = base_logits[:, :, :vocab_size]
            else:
                base_logits = target.lm_head(hidden_nb)
            if (
                base_logits.shape[-1] != vocab_size
                and group is not None
                and group.size() > 1
            ):
                world = group.size()
                local_v = base_logits.shape[-1]
                gathered = mx.distributed.all_gather(base_logits, group=group)
                base_logits = (
                    gathered.reshape(world, n_draft, b, local_v)
                    .transpose(1, 2, 0, 3)
                    .reshape(n_draft, b, world * local_v)
                )[:, :, :vocab_size]
            use_unfused_markov = (
                can_fuse_markov
                and base_logits.dtype in (mx.bfloat16, mx.float16, mx.float32)
                and int(markov_head_lin.weight.shape[0]) >= vocab_size
            )
            for i in range(n_draft):
                m_emb = mtp.markov_head.embed_tokens(prev)
                markov_embeds.append(m_emb[:, None, :])
                if use_unfused_markov:
                    assert markov_head_lin is not None
                    mw = (
                        markov_head_lin.weight
                        if int(markov_head_lin.weight.shape[0]) == vocab_size
                        else markov_head_lin.weight[:vocab_size]
                    )
                    bias_local = m_emb.astype(mw.dtype) @ mw.T
                else:
                    bias_local = mtp.markov_head.bias(m_emb)
                if bias_local.dtype != base_logits.dtype:
                    bias_local = bias_local.astype(base_logits.dtype)
                top2 = ops.dsv41_top2_argmax(
                    base_logits[i],
                    vocab_offset=0,
                    valid_cols=vocab_size,
                    bias=bias_local,
                )
                top1_val = top2[:, 0].view(mx.float32)
                prev = top2[:, 1]
                top2_val = top2[:, 2].view(mx.float32)
                margin = mx.clip(mx.maximum(top1_val - top2_val, 0.0), 0.0, _MARGIN_CAP)
                margins_list.append(margin[:, None])
                out_toks.append(prev[:, None])

        margins_mx = mx.concatenate(margins_list, axis=1)
        markov_stack = mx.concatenate(markov_embeds, axis=1)
        # Replicated weights + identical inputs mean every TP rank already computes
        # identical confidence logits locally without an extra RDMA all_sum.
        conf_logits = mtp.confidence_head(head_hidden, markov_stack)
        return mx.concatenate(out_toks, axis=1), conf_logits, margins_mx


__all__ = [
    "DSV41AuxCapture",
    "DSparkEmbeddedProposer",
]
