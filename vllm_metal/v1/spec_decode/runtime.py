# SPDX-License-Identifier: Apache-2.0
"""Speculative decode ownership for the Metal paged target path."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import mlx.core as mx
import numpy as np
import torch
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_metal.metal import get_ops
from vllm_metal.v1.sampling_batch import GREEDY_TEMPERATURE_EPS
from vllm_metal.v1.spec_decode.gemma4_mtp import Gemma4MTPDraftSeed

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig

    from vllm_metal.v1.model_runner import RequestState


class _PagedDecodeStateLike(Protocol):
    token_ids: Sequence[int]
    block_ids: Sequence[Sequence[int]]


class _SpecDecodeRequestStateLike(Protocol):
    sampling_params: Any
    generated_tokens: int


class _SpecDecodePrefillLike(Protocol):
    req_id: str
    token_ids: Sequence[int]
    block_ids: Sequence[Sequence[int]]
    start_pos: int


@dataclass(frozen=True, slots=True)
class PagedDecodeSegment:
    """Logits-row metadata for one paged decode request.

    ``input_token_ids`` is the target-model verification span:
    ``[last_token, *draft_token_ids]``. Each input token produces one logits
    row; draft rows verify scheduled draft tokens, and the final row is the
    bonus token if all drafts are accepted.
    """

    req_id: str
    input_token_ids: tuple[int, ...]
    start_row: int
    num_query_tokens: int
    draft_token_ids: tuple[int, ...]
    cache_start_pos: int
    block_ids: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if self.start_row < 0:
            raise ValueError("start_row must be non-negative")
        if self.num_query_tokens != len(self.input_token_ids):
            raise ValueError("num_query_tokens must match input_token_ids")
        if self.num_query_tokens != len(self.draft_token_ids) + 1:
            raise ValueError(
                "num_query_tokens must include one bonus row after draft tokens"
            )


def _filtered_target_probs(
    logits: mx.array,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
) -> mx.array:
    """Compute float32 probabilities after temperature, top-k, and top-p filtering."""
    scaled = logits.astype(mx.float32) / float(temperature)
    vocab = int(scaled.shape[-1])
    if 0 < top_k < vocab:
        kth = mx.min(mx.topk(scaled, int(top_k), axis=-1), axis=-1, keepdims=True)
        scaled = mx.where(scaled >= kth, scaled, -mx.inf)
    probs = mx.softmax(scaled, axis=-1)
    if 0.0 < top_p < 1.0:
        order = mx.argsort(-scaled, axis=-1)
        sorted_probs = mx.take_along_axis(probs, order, axis=-1)
        cum = mx.cumsum(sorted_probs, axis=-1)
        keep_sorted = (cum - sorted_probs) < float(top_p)
        filtered_sorted = mx.where(keep_sorted, sorted_probs, 0.0)
        probs = mx.put_along_axis(mx.zeros_like(probs), order, filtered_sorted, axis=-1)
        probs = probs / mx.maximum(mx.sum(probs, axis=-1, keepdims=True), 1e-30)
    return probs


def _rand_uniform(generator: torch.Generator | None) -> float:
    if generator is not None:
        return float(torch.rand((), generator=generator).item())
    return random.random()


def _sample_from_prob_row(row_p: mx.array, generator: torch.Generator | None) -> int:
    if generator is not None:
        t_p = torch.from_numpy(np.asarray(row_p, dtype=np.float32).copy())
        return int(torch.multinomial(t_p, num_samples=1, generator=generator).item())
    return int(mx.random.categorical(mx.log(mx.maximum(row_p, 1e-30))).item())


def _block_accept_length(
    p_accept: Sequence[float], draws: Sequence[float]
) -> int:
    """Lossless one-hot block verification (Sun et al., 2024)."""
    k_draft = len(p_accept)
    accepted_len = 0
    pi = 1.0
    for j in range(k_draft):
        pi *= max(0.0, min(1.0, float(p_accept[j])))
        if j < k_draft - 1:
            next_p = max(0.0, min(1.0, float(p_accept[j + 1])))
            res_mass = pi * (1.0 - next_p)
            denom = res_mass + (1.0 - pi)
            h = (res_mass / denom) if denom > 0.0 else 1.0
        else:
            h = pi
        if 1.0 - h <= 1e-12 or float(draws[j]) < h:
            accepted_len = j + 1
    return accepted_len


class SpeculativeDecodeController:
    """Owns Metal's current target-side speculative decode contract."""

    def __init__(
        self,
        *,
        allow_stochastic: bool = False,
        use_block_verification: bool = True,
    ) -> None:
        self.allow_stochastic = allow_stochastic
        self.use_block_verification = use_block_verification

    @staticmethod
    def active_spec_decode_tokens(
        scheduler_output: SchedulerOutput,
    ) -> dict[str, tuple[int, ...]]:
        """Drop uniform-width placeholder drafts for newly admitted requests.

        Synchronous scheduling can pad drafts with -1 when admitting a request
        to a decode batch. Other negative IDs and mismatched token accounting
        still reach the sentinel guards.
        """
        spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        num_scheduled = scheduler_output.num_scheduled_tokens
        return {
            req_id: tuple(tokens)
            for req_id, tokens in spec_tokens.items()
            if not (
                tokens
                and all(token_id == -1 for token_id in tokens)
                and num_scheduled.get(req_id) == 1 + len(tokens)
            )
        }

    def validate_supported(
        self,
        scheduler_output: SchedulerOutput,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        *,
        is_hybrid: bool,
        use_async_scheduling: bool = False,
        speculative_config: SpeculativeConfig | None = None,
        hybrid_family: str | None = None,
    ) -> None:
        """Fail fast for unsupported or inconsistent scheduler handoffs."""
        # All three Metal proposers (draft-model, MTP, n-gram) hand drafts
        # back to the scheduler synchronously via take_draft_token_ids(), so
        # async scheduling is unsupported whenever SD is enabled.
        if use_async_scheduling and speculative_config is not None:
            raise NotImplementedError(
                "Speculative decoding on Metal requires synchronous scheduling "
                "so take_draft_token_ids() can hand drafts back to the "
                "scheduler. Use --no-async-scheduling."
            )

        spec_tokens = self.active_spec_decode_tokens(scheduler_output)
        if not spec_tokens:
            return

        active_spec_tokens = {
            req_id: tuple(tokens) for req_id, tokens in spec_tokens.items() if tokens
        }

        # Hybrid GDN targets verify n-gram drafts through packed decode spans:
        # full-attention layers take the extra query rows, the GDN layers run
        # their state scan over the span, and the acceptance fixup in gdn_spec
        # rolls partial accepts back to the accepted depth. The staging and
        # fixup live in the GDN state wrapper only — other hybrid state
        # families (mamba2, KDA, shortconv) have no rollback, so a partial
        # accept would silently corrupt their recurrent state — and the other
        # speculators are not validated on hybrid targets yet.
        if active_spec_tokens and is_hybrid:
            if hybrid_family is not None and hybrid_family != "gdn":
                raise NotImplementedError(
                    "Speculative decode verification for hybrid models on "
                    f"Metal is implemented for the GDN state family only; "
                    f"this target's state family is {hybrid_family!r}."
                )
            method = (
                speculative_config.method if speculative_config is not None else None
            )
            if method != "ngram":
                raise NotImplementedError(
                    "Speculative decode verification for hybrid models on "
                    "Metal supports the ngram method only (draft-model, MTP, "
                    "and block drafts are not validated on hybrid GDN "
                    "targets yet)."
                )

        decode_req_ids = {req_id for req_id, _ in decode_reqs}
        unexpected_req_ids = sorted(set(spec_tokens) - decode_req_ids)
        if unexpected_req_ids:
            raise ValueError(
                "Speculative decode scheduler handoff referenced requests "
                f"outside the current decode set: {unexpected_req_ids}"
            )

        if not active_spec_tokens:
            return

        request_by_id = dict(decode_reqs)
        draft_reqs: list[tuple[str, _SpecDecodeRequestStateLike]] = []
        for req_id, draft_token_ids in active_spec_tokens.items():
            if any(token_id < 0 for token_id in draft_token_ids):
                raise NotImplementedError(
                    "Speculative decode verification on Metal does not support "
                    "invalid draft-token sentinels yet."
                )

            expected_num_scheduled = len(draft_token_ids) + 1
            actual_num_scheduled = scheduler_output.num_scheduled_tokens.get(req_id)
            if actual_num_scheduled != expected_num_scheduled:
                raise ValueError(
                    "Speculative decode scheduler handoff has inconsistent "
                    f"token accounting for {req_id!r}: expected "
                    f"{expected_num_scheduled}, got {actual_num_scheduled}"
                )
            draft_reqs.append((req_id, request_by_id[req_id]))

        self._validate_greedy_sampling(draft_reqs)

    def build_decode_segments(
        self,
        decode_reqs: Sequence[tuple[str, _PagedDecodeStateLike]],
        scheduled_spec_decode_tokens: Mapping[str, Sequence[int]] | None,
        paged_request_seq_lens: Mapping[str, int],
    ) -> tuple[PagedDecodeSegment, ...]:
        """Build row-span metadata for paged decode requests."""
        spec_tokens = scheduled_spec_decode_tokens or {}
        decode_req_ids = {req_id for req_id, _ in decode_reqs}
        unexpected_req_ids = sorted(set(spec_tokens) - decode_req_ids)
        if unexpected_req_ids:
            raise ValueError(
                "Speculative decode scheduler handoff referenced requests "
                f"outside the current decode set: {unexpected_req_ids}"
            )

        segments: list[PagedDecodeSegment] = []
        start_row = 0

        for req_id, state in decode_reqs:
            token_ids = tuple(state.token_ids)
            block_ids = tuple(tuple(group) for group in state.block_ids)
            draft_token_ids = tuple(spec_tokens.get(req_id, ()))
            if any(token_id < 0 for token_id in draft_token_ids):
                raise NotImplementedError(
                    "Speculative decode verification on Metal does not support "
                    "invalid draft-token sentinels yet."
                )
            last_token = token_ids[-1] if token_ids else 0
            input_token_ids = (last_token, *draft_token_ids)
            cache_start_pos = paged_request_seq_lens.get(req_id, len(token_ids) - 1)

            segment = PagedDecodeSegment(
                req_id=req_id,
                input_token_ids=input_token_ids,
                start_row=start_row,
                num_query_tokens=len(input_token_ids),
                draft_token_ids=draft_token_ids,
                cache_start_pos=cache_start_pos,
                block_ids=block_ids,
            )
            segments.append(segment)
            start_row += segment.num_query_tokens

        return tuple(segments)

    def can_verify_request(
        self, req_id: str, request_state: _SpecDecodeRequestStateLike
    ) -> bool:
        """Whether *request_state* is eligible for ``verify_greedy`` fast verification."""
        if getattr(request_state.sampling_params, "logprobs", None) is not None:
            return False
        try:
            self._validate_greedy_sampling([(req_id, request_state)])
        except NotImplementedError:
            return False
        return True

    def verify_greedy(
        self,
        logits: mx.array,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        decode_segments: Sequence[PagedDecodeSegment],
        *,
        step_seed: int | None = None,
    ) -> list[list[int]]:
        """Verify scheduled draft tokens with greedy target logits."""
        if len(decode_reqs) != len(decode_segments):
            raise ValueError("decode_reqs and decode_segments must have equal length")

        if not decode_segments:
            return []

        for (req_id, _), segment in zip(decode_reqs, decode_segments, strict=True):
            if req_id != segment.req_id:
                raise ValueError(
                    "Speculative decode verification received mismatched request "
                    f"metadata: {req_id!r} != {segment.req_id!r}"
                )

        self._validate_greedy_sampling(decode_reqs)

        all_greedy = all(
            req_state.sampling_params.temperature < GREEDY_TEMPERATURE_EPS
            for _, req_state in decode_reqs
        )
        if all_greedy:
            num_decode_rows = max(
                segment.start_row + segment.num_query_tokens
                for segment in decode_segments
            )
            target_tokens = mx.argmax(logits[0, :num_decode_rows, :], axis=-1)
            mx.eval(target_tokens)
            flat_target_tokens: list[int] = target_tokens.tolist()  # type: ignore[assignment]

            sampled_token_ids: list[list[int]] = []
            for segment in decode_segments:
                row_tokens = flat_target_tokens[
                    segment.start_row : segment.start_row + segment.num_query_tokens
                ]
                output_ids: list[int] = []
                rejected = False

                for draft_index, draft_token_id in enumerate(segment.draft_token_ids):
                    target_token_id = int(row_tokens[draft_index])
                    if target_token_id == draft_token_id:
                        output_ids.append(draft_token_id)
                        continue

                    output_ids.append(target_token_id)
                    rejected = True
                    break

                if not rejected:
                    output_ids.append(int(row_tokens[len(segment.draft_token_ids)]))
                sampled_token_ids.append(output_ids)

            return sampled_token_ids

        # Exact speculative rejection verification for deterministic drafts under
        # stochastic sampling (temperature > 0, top_k, top_p).
        sampled_token_ids: list[list[int]] = [[] for _ in decode_segments]
        stoch_indices: list[int] = []
        for idx, (req_item, segment) in enumerate(
            zip(decode_reqs, decode_segments, strict=True)
        ):
            _, req_state = req_item
            sp = req_state.sampling_params
            if sp.temperature < GREEDY_TEMPERATURE_EPS:
                seg_logits = logits[
                    0, segment.start_row : segment.start_row + segment.num_query_tokens, :
                ]
                row_tokens_mx = mx.argmax(seg_logits, axis=-1)
                mx.eval(row_tokens_mx)
                row_tokens = row_tokens_mx.tolist()
                output_ids: list[int] = []
                rejected = False
                for draft_index, draft_token_id in enumerate(segment.draft_token_ids):
                    t_tok = int(row_tokens[draft_index])
                    if t_tok == draft_token_id:
                        output_ids.append(draft_token_id)
                        continue
                    output_ids.append(t_tok)
                    rejected = True
                    break
                if not rejected:
                    output_ids.append(int(row_tokens[len(segment.draft_token_ids)]))
                sampled_token_ids[idx] = output_ids
            else:
                stoch_indices.append(idx)

        if not stoch_indices:
            return sampled_token_ids

        vocab = int(logits.shape[-1])
        logits_2d = logits[0]
        row_slices: list[mx.array] = []
        row_temps: list[float] = []
        row_topk: list[int] = []
        row_topp: list[float] = []
        row_minp: list[float] = []
        draft_row_offsets: list[int] = []
        draft_tok_flat: list[int] = []
        bonus_row_offsets: list[int] = []
        seg_row_spans: list[tuple[int, int, int]] = []
        has_seeded = False
        cur_row = 0
        first_start = decode_segments[stoch_indices[0]].start_row
        expected_next_row = first_start
        is_contiguous = True

        for idx in stoch_indices:
            _, req_state = decode_reqs[idx]
            segment = decode_segments[idx]
            sp = req_state.sampling_params
            if getattr(req_state, "generator", None) is not None:
                has_seeded = True
            k_draft = len(segment.draft_token_ids)
            n_rows = segment.num_query_tokens
            if segment.start_row != expected_next_row:
                is_contiguous = False
            expected_next_row = segment.start_row + n_rows
            row_slices.append(logits_2d[segment.start_row : segment.start_row + n_rows])
            temp_f = float(sp.temperature)
            tk = int(sp.top_k)
            tk = tk if 0 < tk < vocab else 0
            tp = float(sp.top_p)
            row_temps.extend([temp_f] * n_rows)
            row_topk.extend([tk] * n_rows)
            row_topp.extend([tp] * n_rows)
            row_minp.extend([0.0] * n_rows)
            for j, d_tok in enumerate(segment.draft_token_ids):
                draft_row_offsets.append(cur_row + j)
                draft_tok_flat.append(int(d_tok))
            bonus_row_offsets.append(cur_row + k_draft)
            seg_row_spans.append((idx, cur_row, len(draft_row_offsets) - k_draft))
            cur_row += n_rows

        if is_contiguous:
            packed_logits = (
                logits_2d
                if first_start == 0 and cur_row == int(logits_2d.shape[0])
                else logits_2d[first_start : first_start + cur_row]
            )
        else:
            packed_logits = (
                row_slices[0]
                if len(row_slices) == 1
                else mx.concatenate(row_slices, axis=0)
            )
        filtered = get_ops().sampling_filter(
            packed_logits,
            mx.array(row_temps, dtype=mx.float32),
            mx.array(row_topk, dtype=mx.int32),
            mx.array(row_topp, dtype=mx.float32),
            mx.array(row_minp, dtype=mx.float32),
        )

        if not has_seeded:
            if step_seed is not None:
                keys = mx.random.split(
                    mx.random.key(int(step_seed) & 0xFFFFFFFF), 3
                )
                bonus_key, res_key, unif_key = keys[0], keys[1], keys[2]
            else:
                bonus_key = None
                res_key = None
                unif_key = None
            n_draft_rows = len(draft_row_offsets)
            bonus_logits = filtered[mx.array(bonus_row_offsets, dtype=mx.int32)]
            bonus_draws_mx = (
                mx.random.categorical(bonus_logits, key=bonus_key)
                if bonus_key is not None
                else mx.random.categorical(bonus_logits)
            )
            if n_draft_rows > 0:
                draft_idx_arr = mx.array(draft_row_offsets, dtype=mx.int32)
                draft_tok_arr = mx.array(draft_tok_flat, dtype=mx.int32)
                filtered_draft = filtered[draft_idx_arr]
                lse = mx.logsumexp(filtered_draft, axis=-1)
                draft_logit = mx.take_along_axis(
                    filtered_draft, draft_tok_arr[:, None], axis=-1
                )[:, 0]
                p_accept_mx = mx.where(
                    mx.isfinite(draft_logit), mx.exp(draft_logit - lse), 0.0
                )
                res_sum_mx = mx.maximum(1.0 - p_accept_mx, 0.0)
                res_logits = filtered_draft
                res_logits[mx.arange(n_draft_rows, dtype=mx.int32), draft_tok_arr] = -1e9
                res_draws_mx = (
                    mx.random.categorical(res_logits, key=res_key)
                    if res_key is not None
                    else mx.random.categorical(res_logits)
                )

                if unif_key is not None:
                    unif_draws_mx = mx.random.uniform(
                        shape=(n_draft_rows,), dtype=mx.float32, key=unif_key
                    )
                    mx.eval(
                        p_accept_mx,
                        res_sum_mx,
                        res_draws_mx,
                        bonus_draws_mx,
                        unif_draws_mx,
                    )
                    unif_draws_host: list[float] | None = unif_draws_mx.tolist()  # type: ignore[assignment]
                else:
                    mx.eval(p_accept_mx, res_sum_mx, res_draws_mx, bonus_draws_mx)
                    unif_draws_host = None
                p_accept_host = p_accept_mx.tolist()
                res_sum_host = res_sum_mx.tolist()
                res_draws_host = res_draws_mx.tolist()
            else:
                mx.eval(bonus_draws_mx)
                p_accept_host = []
                res_sum_host = []
                res_draws_host = []
                unif_draws_host = None
            bonus_draws_host = bonus_draws_mx.tolist()

            for s_pos, (idx, _, d_base) in enumerate(seg_row_spans):
                segment = decode_segments[idx]
                k_draft = len(segment.draft_token_ids)
                if self.use_block_verification:
                    p_slice = [float(p_accept_host[d_base + j]) for j in range(k_draft)]
                    draws = (
                        [float(unif_draws_host[d_base + j]) for j in range(k_draft)]
                        if unif_draws_host is not None
                        else [_rand_uniform(None) for _ in range(k_draft)]
                    )
                    accepted_len = _block_accept_length(p_slice, draws)
                    output_ids = list(segment.draft_token_ids[:accepted_len])
                    if accepted_len == k_draft:
                        output_ids.append(int(bonus_draws_host[s_pos]))
                    else:
                        p_rej = p_slice[accepted_len]
                        if (
                            1.0 - p_rej <= 1e-12
                            or float(res_sum_host[d_base + accepted_len]) <= 1e-12
                        ):
                            output_ids.append(segment.draft_token_ids[accepted_len])
                        else:
                            output_ids.append(int(res_draws_host[d_base + accepted_len]))
                    sampled_token_ids[idx] = output_ids
                    continue

                output_ids = []
                rejected = False
                for j, draft_token_id in enumerate(segment.draft_token_ids):
                    p_accept = float(p_accept_host[d_base + j])
                    u_draw = (
                        float(unif_draws_host[d_base + j])
                        if unif_draws_host is not None
                        else _rand_uniform(None)
                    )
                    if u_draw < p_accept:
                        output_ids.append(draft_token_id)
                        continue
                    if 1.0 - p_accept <= 1e-12 or float(res_sum_host[d_base + j]) <= 1e-12:
                        output_ids.append(draft_token_id)
                    else:
                        output_ids.append(int(res_draws_host[d_base + j]))
                    rejected = True
                    break
                if not rejected:
                    output_ids.append(int(bonus_draws_host[s_pos]))
                sampled_token_ids[idx] = output_ids
            return sampled_token_ids

        probs = mx.softmax(filtered, axis=-1)
        if draft_row_offsets:
            draft_idx_arr = mx.array(draft_row_offsets, dtype=mx.int32)
            draft_tok_arr = mx.array(draft_tok_flat, dtype=mx.int32)
            probs_draft = probs[draft_idx_arr]
            p_accept_mx = mx.take_along_axis(
                probs_draft, draft_tok_arr[:, None], axis=-1
            )[:, 0]
            vocab_idx = mx.arange(vocab, dtype=mx.int32)
            mx.eval(probs, p_accept_mx)
            p_accept_host = p_accept_mx.tolist()
        else:
            vocab_idx = mx.arange(vocab, dtype=mx.int32)
            mx.eval(probs)
            p_accept_host = []
        for s_pos, (idx, r_base, d_base) in enumerate(seg_row_spans):
            _, req_state = decode_reqs[idx]
            segment = decode_segments[idx]
            gen = getattr(req_state, "generator", None)
            k_draft = len(segment.draft_token_ids)
            if self.use_block_verification:
                p_slice = [float(p_accept_host[d_base + j]) for j in range(k_draft)]
                draws = [_rand_uniform(gen) for _ in range(k_draft)]
                accepted_len = _block_accept_length(p_slice, draws)
                output_ids = list(segment.draft_token_ids[:accepted_len])
                if accepted_len == k_draft:
                    output_ids.append(_sample_from_prob_row(probs[r_base + k_draft], gen))
                else:
                    rej_tok = segment.draft_token_ids[accepted_len]
                    p_rej = p_slice[accepted_len]
                    if 1.0 - p_rej <= 1e-12:
                        output_ids.append(rej_tok)
                    else:
                        row_res = mx.where(
                            vocab_idx != rej_tok, probs[r_base + accepted_len], 0.0
                        )
                        res_sum = float(mx.sum(row_res).item())
                        if res_sum <= 1e-12:
                            output_ids.append(rej_tok)
                        else:
                            output_ids.append(_sample_from_prob_row(row_res / res_sum, gen))
                sampled_token_ids[idx] = output_ids
                continue

            output_ids = []
            rejected = False
            for j, draft_token_id in enumerate(segment.draft_token_ids):
                p_accept = float(p_accept_host[d_base + j])
                if _rand_uniform(gen) < p_accept:
                    output_ids.append(draft_token_id)
                    continue
                if 1.0 - p_accept <= 1e-12:
                    output_ids.append(draft_token_id)
                else:
                    row_res = mx.where(
                        vocab_idx != draft_token_id, probs[r_base + j], 0.0
                    )
                    res_sum = float(mx.sum(row_res).item())
                    if res_sum <= 1e-12:
                        output_ids.append(draft_token_id)
                    else:
                        output_ids.append(_sample_from_prob_row(row_res / res_sum, gen))
                rejected = True
                break
            if not rejected:
                output_ids.append(_sample_from_prob_row(probs[r_base + k_draft], gen))
            sampled_token_ids[idx] = output_ids

        return sampled_token_ids

    def build_gemma4_mtp_draft_seeds(
        self,
        *,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        decode_segments: Sequence[PagedDecodeSegment],
        decode_token_ids: Sequence[Sequence[int]],
        prefill_reqs: Sequence[_SpecDecodePrefillLike],
        prefill_token_ids: Sequence[int],
        prefill_result_modes: Sequence[str],
        request_states: Mapping[str, _SpecDecodeRequestStateLike],
        cu_seqlens: Sequence[int],
        num_decode_segments: int,
    ) -> tuple[Gemma4MTPDraftSeed, ...]:
        """Build target-row seeds for one-token Gemma4 MTP drafts."""
        seeds: list[Gemma4MTPDraftSeed] = []
        for (req_id, state), segment, sampled_ids in zip(
            decode_reqs,
            decode_segments,
            decode_token_ids,
            strict=True,
        ):
            if not sampled_ids or not self.can_draft_greedy(req_id, state, sampled_ids):
                continue
            accepted_offset = len(sampled_ids) - 1
            seeds.append(
                Gemma4MTPDraftSeed(
                    req_id=req_id,
                    token_id=sampled_ids[-1],
                    target_hidden_row=segment.start_row + accepted_offset,
                    target_position=segment.cache_start_pos + accepted_offset,
                    block_ids=segment.block_ids,
                )
            )

        for i, (prefill, token_id, result_mode) in enumerate(
            zip(prefill_reqs, prefill_token_ids, prefill_result_modes, strict=True)
        ):
            if result_mode == "intermediate":
                continue
            state = request_states.get(prefill.req_id)
            if state is None or not self.can_draft_greedy(
                prefill.req_id, state, (token_id,)
            ):
                continue
            prefill_end = cu_seqlens[num_decode_segments + i + 1]
            seeds.append(
                Gemma4MTPDraftSeed(
                    req_id=prefill.req_id,
                    token_id=token_id,
                    target_hidden_row=prefill_end - 1,
                    target_position=prefill.start_pos + len(prefill.token_ids) - 1,
                    block_ids=tuple(tuple(group) for group in prefill.block_ids),
                )
            )

        return tuple(seeds)

    def can_draft_greedy(
        self,
        req_id: str,
        request_state: _SpecDecodeRequestStateLike,
        sampled_ids: Sequence[int],
    ) -> bool:
        """Whether a request may be drafted under greedy-only spec decode."""
        # Sampling updates the output count before the scheduler retires a request.
        sampling_params = request_state.sampling_params
        max_tokens = sampling_params.max_tokens
        if max_tokens is not None and request_state.generated_tokens >= max_tokens:
            return False
        # Match the scheduler's token-stop rules, including ignore_eos. A stop
        # can occur before the last accepted token in a verification window.
        if sampling_params.eos_token_id in sampled_ids:
            return False
        if any(
            token in (sampling_params.stop_token_ids or ()) for token in sampled_ids
        ):
            return False
        try:
            self._validate_greedy_sampling([(req_id, request_state)])
        except NotImplementedError:
            return False
        return True

    def draft_eligible_requests(
        self,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        decode_token_ids: Sequence[Sequence[int]],
        prefill_reqs: Sequence[_SpecDecodePrefillLike],
        prefill_token_ids: Sequence[int],
        prefill_result_modes: Sequence[str],
        request_states: Mapping[str, _SpecDecodeRequestStateLike],
    ) -> Sequence[tuple[str, RequestState]]:
        """Filter ``ctx`` to requests eligible for drafting this step.

        Shared eligibility filter for block-draft, draft-model and n-gram
        proposers: skip decode rows that did not sample this step, skip
        finished or non-greedy requests via :meth:`can_draft_greedy`, skip
        intermediate prefill chunks, and de-duplicate prefill rows whose
        ``req_id`` was already admitted through decode.

        Callers post-process the returned pairs (e.g. the draft-model
        proposer maps each to its per-step ingest plan and drops rows with
        no newly-committed tokens), but the eligibility decisions live here
        so the proposers cannot drift out of sync.
        """
        eligible: list[tuple[str, RequestState]] = []
        seen: set[str] = set()

        for (req_id, state), sampled_ids in zip(
            decode_reqs, decode_token_ids, strict=True
        ):
            if not sampled_ids:
                continue
            if not self.can_draft_greedy(req_id, state, sampled_ids):
                continue
            eligible.append((req_id, state))  # type: ignore[arg-type]
            seen.add(req_id)

        for i, (prefill, result_mode) in enumerate(
            zip(prefill_reqs, prefill_result_modes, strict=True)
        ):
            if result_mode == "intermediate" or prefill.req_id in seen:
                continue
            state = request_states.get(prefill.req_id)
            if state is None or not self.can_draft_greedy(
                prefill.req_id, state, (prefill_token_ids[i],)
            ):
                continue
            eligible.append((prefill.req_id, state))  # type: ignore[arg-type]

        return eligible

    def _validate_greedy_sampling(
        self,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
    ) -> None:
        for _, request_state in decode_reqs:
            sampling_params = request_state.sampling_params
            disallowed_stochastic = (
                False
                if self.allow_stochastic
                and sampling_params.temperature >= 0.0
                and sampling_params.top_k >= -1
                and 0.0 < sampling_params.top_p <= 1.0
                else (
                    sampling_params.temperature >= GREEDY_TEMPERATURE_EPS
                    or sampling_params.top_k > 0
                    or sampling_params.top_p != 1.0
                )
            )
            unsupported = (
                disallowed_stochastic
                or sampling_params.frequency_penalty != 0.0
                or sampling_params.presence_penalty != 0.0
                or sampling_params.repetition_penalty != 1.0
                or sampling_params.num_logprobs is not None
                or bool(sampling_params.allowed_token_ids)
                or bool(sampling_params.bad_words_token_ids)
                or bool(sampling_params.logit_bias)
                or request_state.generated_tokens < sampling_params.min_tokens
            )
            if unsupported:
                raise NotImplementedError(
                    "Speculative decode verification on Metal currently "
                    "supports greedy sampling only (temperature=0, no "
                    "penalties, constraints, logprobs, or logit_bias, and "
                    "not before a request reaches min_tokens)."
                )


__all__ = [
    "PagedDecodeSegment",
    "SpeculativeDecodeController",
]
