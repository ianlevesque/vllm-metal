// SPDX-License-Identifier: Apache-2.0
// NAX (M5 tensor-unit) paged prefill attention. Portions adapted from MLX
// steel_attention_nax (MIT, Copyright © 2025 Apple Inc.).
//
// QK^T and PV use MPP 16x32x16 matmul2d operations. Q/K/V move directly from
// device memory to register fragments without threadgroup staging.
// relaxed_precision=true is required by the cooperative-tensor register layout
// mirrored in nax_coord(); it also truncates the fp32 P operand of PV.
//
// Each 16-row K/V fragment is two 8-token page-local loads. Block sizes
// 8/16/32 therefore need four block-table lookups per 32-token KV tile.
// This optional metallib requires macOS 26.2.

#include "utils.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

constant bool nax_use_sinks [[function_constant(40)]];
// Host-selected per launch (see dispatch_paged_attention_nax): true runs the
// split loop that skips bounds checks on complete KV tiles of full Q blocks;
// false runs the original single guarded loop.
constant bool nax_split_full [[function_constant(41)]];

template <typename T>
using nax_frag8 = metal::vec<T, 8>;

#define NAX_FINITE_MIN (-3.402823466e+38f)

// Lane -> (col base fn, row fm) inside a 16x16 fragment: each lane owns rows
// {fm, fm+8} x cols {fn..fn+3}, element i*4+j = (fm + i*8, fn + j).  Mirrors
// mlx BaseNAXFrag::get_coord; see the relaxed_precision note above for why
// this map is descriptor-dependent.
METAL_FUNC short2 nax_coord() {
  const ushort lane = __metal_get_thread_index_in_simdgroup(ushort());
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  return short2{fn, fm};
}

// C[16x32] (two 16x16 frags) += A[16x16] @ B, one simdgroup.
//   TB=true : B frags are rows 0-15 / 16-31 of a (32 tokens x 16) tile (K^T)
//   TB=false: B frags are cols 0-15 / 16-31 of a (16 x 32) tile (V)
template <typename CT, typename AT, typename BT, bool TB>
METAL_FUNC void nax_mma(thread nax_frag8<CT>& Cn0, thread nax_frag8<CT>& Cn1,
                        const thread nax_frag8<AT>& A,
                        const thread nax_frag8<BT>& Bn0,
                        const thread nax_frag8<BT>& Bn1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16,
      /*transpose_left=*/false, /*transpose_right=*/TB,
      /*relaxed_precision=*/true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<AT, BT, CT>();
  auto ct_b = op.template get_right_input_cooperative_tensor<AT, BT, CT>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      metal::remove_addrspace_t<decltype(ct_b)>, CT>();
#pragma clang loop unroll(full)
  for (short i = 0; i < 8; i++) {
    ct_a[i] = A[i];
    ct_b[i] = Bn0[i];
    ct_b[8 + i] = Bn1[i];
    ct_c[i] = Cn0[i];
    ct_c[8 + i] = Cn1[i];
  }
  op.run(ct_a, ct_b, ct_c);
#pragma clang loop unroll(full)
  for (short i = 0; i < 8; i++) {
    Cn0[i] = ct_c[i];
    Cn1[i] = ct_c[8 + i];
  }
}

struct NaxMaxOp {
  METAL_FUNC static float apply(float a, float b) { return metal::max(a, b); }
};
struct NaxSumOp {
  METAL_FUNC static float apply(float a, float b) { return a + b; }
};

// Reduce each of the lane's 2 rows across the 4 lanes sharing it.  The row
// index depends only on lane bits {4,2,1}, so the 4 lanes of a row differ in
// bits {0,3} -> xor masks 1 then 8 (same butterfly as the tiled kernel).
template <typename Op>
METAL_FUNC void nax_row_reduce(const thread nax_frag8<float>& f,
                               thread float* vals) {
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
    float r = Op::apply(Op::apply(f[i * 4 + 0], f[i * 4 + 1]),
                        Op::apply(f[i * 4 + 2], f[i * 4 + 3]));
    r = Op::apply(r, simd_shuffle_xor(r, ushort(1)));
    r = Op::apply(r, simd_shuffle_xor(r, ushort(8)));
    vals[i] = Op::apply(vals[i], r);
  }
}

// One 32-token KV tile of the online-softmax loop.  GUARDED=false is only
// called for tiles whose 32 KV tokens are all < seq_len, by a threadgroup whose
// 64 Q rows are all valid: its body has no q_ok/kv_ok selects and its mask is
// the causal (and optional sliding-window) compare alone.  GUARDED=true is the
// general path, used for the boundary tile and for partial Q blocks.  On the
// tiles GUARDED=false sees, every guard of the general path is true, so both
// paths compute identical values.
template <typename T, int HEAD_SIZE, int BLOCK_SIZE, bool GUARDED, int VALUE_SIZE>
METAL_FUNC void nax_kv_tile(
    const int tile_start,
    const thread metal::array<const device T *, 2> &q_row,
    const thread bool *q_ok,
    device const T *k_cache,
    device const T *v_cache,
    device const int *block_tables,
    const long bt_row,
    const int kv_block_stride,
    const long kv_token_stride,
    const int kv_head_idx,
    const int kv_head_stride,
    const int seq_len,
    const short fm,
    const short fn,
    const int row_lim,
    const int q_abs_sg,
    const int min_q_abs_sg,
    const float scale_log2,
    const float softcapping,
    const int sliding_window,
    thread nax_frag8<float> *Otile,
    thread float *max_score,
    thread float *sum_score) {
  constexpr int TILE_KV = 32;
  constexpr int TD = HEAD_SIZE / 16;
  constexpr int VD = VALUE_SIZE / 16;
  using T4 = metal::vec<T, 4>;

  // Resolve the tile's 4 half-bases (one block lookup each) and fold in
  // this lane's row, so the load loops are pure `ptr + constant` vec4s.
  const device T *k_row[4];
  const device T *v_row[4];
  bool kv_ok[4];
#pragma clang loop unroll(full)
  for (short h = 0; h < 4; h++) {
    const int tok = tile_start + h * 8;
    long off = 0;
    short rows = 8;
    if (!GUARDED || tok < seq_len) {
      const long pb = long(block_tables[bt_row + tok / BLOCK_SIZE]);
      off = pb * long(kv_block_stride)
          + long(tok % BLOCK_SIZE) * kv_token_stride
          + kv_head_idx * long(kv_head_stride);
      if (GUARDED) rows = short(min(8, seq_len - tok));
    } else {
      rows = 0;
    }
    const long lane_off = off + fm * kv_token_stride + fn;
    k_row[h] = k_cache + lane_off;
    v_row[h] = v_cache + lane_off;
    kv_ok[h] = !GUARDED || fm < rows;
  }

  // S = Q K^T.  Q is re-read per KV tile to reduce register pressure.
  nax_frag8<float> S0 = nax_frag8<float>(0.0f);
  nax_frag8<float> S1 = nax_frag8<float>(0.0f);
#pragma clang loop unroll_count(4)
  for (short id = 0; id < TD; id++) {
    nax_frag8<T> Qf, K0, K1;
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++) {
      T4 qv, k0, k1;
      if (GUARDED) {
        qv = q_ok[i] ? *(const device T4 *)(q_row[i] + id * 16) : T4(T(0));
        // K frag 0 rows 0-15 = halves {0,1}; frag 1 rows 16-31 = {2,3}.
        k0 = kv_ok[i] ? *(const device T4 *)(k_row[i] + id * 16) : T4(T(0));
        k1 = kv_ok[2 + i]
            ? *(const device T4 *)(k_row[2 + i] + id * 16) : T4(T(0));
      } else {
        qv = *(const device T4 *)(q_row[i] + id * 16);
        k0 = *(const device T4 *)(k_row[i] + id * 16);
        k1 = *(const device T4 *)(k_row[2 + i] + id * 16);
      }
#pragma clang loop unroll(full)
      for (short j = 0; j < 4; j++) {
        Qf[i * 4 + j] = qv[j];
        K0[i * 4 + j] = k0[j];
        K1[i * 4 + j] = k1[j];
      }
    }
    nax_mma<float, T, T, true>(S0, S1, Qf, K0, K1);
  }

  // Scale + softcap + mask.  Fast path when the whole tile is strictly
  // causal-past for every row this SG owns and needs no other masking.
  const bool tile_no_mask = (tile_start + TILE_KV - 1) < min_q_abs_sg
      && softcapping <= 0.0f
      && sliding_window < 0
      && (!GUARDED
          || ((tile_start + TILE_KV) <= seq_len && row_lim >= 16));
  if (tile_no_mask) {
#pragma clang loop unroll(full)
    for (short e = 0; e < 8; e++) {
      S0[e] *= scale_log2;
      S1[e] *= scale_log2;
    }
  } else {
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++) {
      const int q_abs = q_abs_sg + fm + i * 8;
      const bool row_masked = GUARDED && (fm + i * 8) >= row_lim;
#pragma clang loop unroll(full)
      for (short j = 0; j < 4; j++) {
#pragma clang loop unroll(full)
        for (short f = 0; f < 2; f++) {
          const int kv_pos = tile_start + f * 16 + fn + j;
          float s = (f == 0 ? S0[i * 4 + j] : S1[i * 4 + j]) * scale_log2;
          if (softcapping > 0.0f) {
            const float s_orig = s / M_LOG2E_F;
            s = softcapping * precise::tanh(s_orig / softcapping)
                * M_LOG2E_F;
          }
          bool masked = kv_pos > q_abs;
          if (GUARDED) masked = masked || row_masked || (kv_pos >= seq_len);
          if (sliding_window >= 0)
            masked = masked || (kv_pos < q_abs + 1 - sliding_window);
          const float v = masked ? NAX_FINITE_MIN : s;
          if (f == 0) S0[i * 4 + j] = v; else S1[i * 4 + j] = v;
        }
      }
    }
  }

  // Online softmax, finite-sentinel form: masked logits are NAX_FINITE_MIN
  // and exp gets a zero select.  The select is what keeps rows whose
  // sliding window has not opened yet exact; their running max is still
  // the sentinel, and exp2(s - max) would otherwise be exp2(0) = 1.
  float new_max[2] = {max_score[0], max_score[1]};
  nax_row_reduce<NaxMaxOp>(S0, new_max);
  nax_row_reduce<NaxMaxOp>(S1, new_max);

  float factor[2];
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
    factor[i] = fast::exp2(max_score[i] - new_max[i]);
    max_score[i] = new_max[i];
  }
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
#pragma clang loop unroll(full)
    for (short j = 0; j < 4; j++) {
      const float s0 = S0[i * 4 + j];
      const float s1 = S1[i * 4 + j];
      S0[i * 4 + j] =
          (s0 == NAX_FINITE_MIN) ? 0.0f : fast::exp2(s0 - new_max[i]);
      S1[i * 4 + j] =
          (s1 == NAX_FINITE_MIN) ? 0.0f : fast::exp2(s1 - new_max[i]);
    }
  }

  float row_sum[2] = {0.0f, 0.0f};
  nax_row_reduce<NaxSumOp>(S0, row_sum);
  nax_row_reduce<NaxSumOp>(S1, row_sum);
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
    sum_score[i] = sum_score[i] * factor[i] + row_sum[i];
  }
#pragma clang loop unroll(full)
  for (short d = 0; d < VD; d++) {
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++) {
#pragma clang loop unroll(full)
      for (short j = 0; j < 4; j++) {
        Otile[d][i * 4 + j] *= factor[i];
      }
    }
  }

  simdgroup_barrier(mem_flags::mem_none);

  // O += P @ V.  P is fp32 in registers, but the matmul2d descriptor is
  // relaxed_precision (required by the register layout nax_coord() mirrors),
  // so the tensor unit truncates it -- unlike pagedattention_tiled.metal,
  // which keeps P fp32 through the MMA and is precision-neutral by contract.
  // That divergence is what tools/nax_prefill_parity.py bounds.
  // V is re-read per d-pair like MLX; the bases are already resolved.
#pragma clang loop unroll(full)
  for (short id = 0; id < VD; id += 2) {
    if (VD >= 8 && id == VD / 2) {
      // Keep the scheduling barrier at the midpoint of the output slice.
      threadgroup_barrier(mem_flags::mem_none);
    }
#pragma clang loop unroll(full)
    for (short f = 0; f < 2; f++) {
      nax_frag8<T> V0, V1;
#pragma clang loop unroll(full)
      for (short i = 0; i < 2; i++) {
        const short h = 2 * f + i;
        T4 v0, v1;
        if (GUARDED) {
          v0 = kv_ok[h]
              ? *(const device T4 *)(v_row[h] + id * 16) : T4(T(0));
          v1 = kv_ok[h]
              ? *(const device T4 *)(v_row[h] + (id + 1) * 16) : T4(T(0));
        } else {
          v0 = *(const device T4 *)(v_row[h] + id * 16);
          v1 = *(const device T4 *)(v_row[h] + (id + 1) * 16);
        }
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) {
          V0[i * 4 + j] = v0[j];
          V1[i * 4 + j] = v1[j];
        }
      }
      nax_mma<float, float, T, false>(
          Otile[id], Otile[id + 1], (f == 0 ? S0 : S1), V0, V1);
    }
  }
}

template <typename T, int HEAD_SIZE, int BLOCK_SIZE, int VALUE_SIZE = HEAD_SIZE>
[[kernel, max_total_threads_per_threadgroup(128)]] void paged_attention_nax(
    device T *out [[buffer(2)]],
    device const T *q [[buffer(3)]],
    device const T *k_cache [[buffer(4)]],
    device const T *v_cache [[buffer(5)]],
    const constant int &num_kv_heads [[buffer(8)]],
    const constant float &scale [[buffer(9)]],
    const constant float &softcapping [[buffer(10)]],
    device const int *block_tables [[buffer(11)]],
    device const int *context_lens [[buffer(12)]],
    const constant int &max_num_blocks_per_seq [[buffer(13)]],
    const constant int &q_stride [[buffer(15)]],
    const constant int &kv_block_stride [[buffer(16)]],
    const constant int &kv_head_stride [[buffer(17)]],
    device const float *sinks
    [[buffer(18), function_constant(nax_use_sinks)]],
    device const int *cu_seqlens_q [[buffer(19)]],
    const constant int &num_seqs [[buffer(20)]],
    const constant int &sliding_window [[buffer(21)]],
    const constant int &q_block_offset [[buffer(30)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint3 tgpg [[threadgroups_per_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]])
{
  constexpr int BQ = 64;       // 16 rows per simdgroup x 4 simdgroups
  constexpr int TILE_KV = 32;  // 2 K fragments of 16 tokens
  constexpr int TD = HEAD_SIZE / 16;
  constexpr int VD = VALUE_SIZE / 16;
  static_assert(HEAD_SIZE % 16 == 0, "HEAD_SIZE must be a multiple of 16");
  static_assert(VALUE_SIZE % 32 == 0 && HEAD_SIZE % VALUE_SIZE == 0,
                "value slices must partition the head into 32-column tiles");
  static_assert(BLOCK_SIZE % 8 == 0,
                "an 8-token fragment half must never cross a block boundary");

  const int head_idx = int(tgp.x);
  // Mixed batches dispatch only the prefill suffix; the host skips the
  // q-blocks of the leading decode rows (same contract as the tiled kernel).
  const int q_block_global_idx = int(tgp.y) + q_block_offset;
  const int num_heads = int(tgpg.x);
  const int sg = int(sg_idx);

  const int kv_head_idx = head_idx / (num_heads / num_kv_heads);
  const long kv_token_stride = long(num_kv_heads) * kv_head_stride;

  // Varlen: map global q-block -> (sequence, block-within-sequence).
  const int seq_idx =
      find_seq_idx<BQ>(cu_seqlens_q, q_block_global_idx, num_seqs);
  const int q_seq_start = cu_seqlens_q[seq_idx];
  const int cur_batch_query_len = cu_seqlens_q[seq_idx + 1] - q_seq_start;
  const int q_block_start = first_q_block<BQ>(q_seq_start, seq_idx);
  const int q_pos_start = (q_block_global_idx - q_block_start) * BQ;
  if (q_pos_start >= cur_batch_query_len) return;

  const int seq_len = context_lens[seq_idx];
  const int context_len = seq_len - cur_batch_query_len;
  const int valid_q = min(BQ, cur_batch_query_len - q_pos_start);
  const int row_lim = valid_q - sg * 16;  // may be <= 0 (fully padded SG)

  const short2 sc = nax_coord();
  const short fm = sc.y;
  const short fn = sc.x;

  // All bases and lane offsets keep vec4 fragment loads aligned. Row-half
  // guards preserve those wide loads at partial-tile boundaries.
  using T4 = metal::vec<T, 4>;

  // D512's split pipeline assigns each z-plane 256 output columns. QK and
  // softmax are repeated, but each lane holds half as many O accumulators.
  const int value_offset = VALUE_SIZE == HEAD_SIZE ? 0 : int(tgp.z) * VALUE_SIZE;
  v_cache += value_offset;

  const device T *q_base = q
      + long(q_seq_start + q_pos_start + sg * 16) * q_stride
      + head_idx * HEAD_SIZE;
  metal::array<const device T *, 2> q_row;
  bool q_ok[2];
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
    q_row[i] = q_base + (fm + i * 8) * q_stride + fn;
    q_ok[i] = (fm + i * 8) < row_lim;
  }
  const long bt_row = long(seq_idx) * max_num_blocks_per_seq;

  // Sinks enter the initial denominator-only softmax state.
  float max_score[2];
  float sum_score[2] = {0.0f, 0.0f};
  if (nax_use_sinks) {
    const float s = M_LOG2E_F * sinks[head_idx];
    max_score[0] = s; max_score[1] = s;
    sum_score[0] = 1.0f; sum_score[1] = 1.0f;
  } else {
    max_score[0] = NAX_FINITE_MIN; max_score[1] = NAX_FINITE_MIN;
  }

  nax_frag8<float> Otile[VD];
#pragma clang loop unroll(full)
  for (short d = 0; d < VD; d++) Otile[d] = nax_frag8<float>(0.0f);

  const float scale_log2 = scale * M_LOG2E_F;
  const int min_q_abs_sg = context_len + q_pos_start + sg * 16;

  // Sliding window: tiles before every row's window are fully masked -> skip.
  int kb_start = 0;
  if (sliding_window >= 0) {
    kb_start = max(0, (context_len + q_pos_start + 1 - sliding_window)
                          / TILE_KV);
  }
  const int num_kv_tiles = (seq_len + TILE_KV - 1) / TILE_KV;

  if (nax_split_full) {
    // Tiles past the last valid Q row's causal position are fully masked.
    const int kb_end = min(num_kv_tiles,
                           (context_len + q_pos_start + valid_q - 1) / TILE_KV
                               + 1);
    // Keep both loop bounds uniform across the threadgroup: nax_kv_tile has a
    // threadgroup barrier. Partial Q blocks run all tiles through the guarded
    // loop; full Q blocks only need it for the final partial KV tile.
    const int kb_full_end = valid_q == BQ
        ? max(kb_start, min(kb_end, seq_len / TILE_KV)) : kb_start;
    const int q_abs_sg = context_len + q_pos_start + sg * 16;

    for (int kb = kb_start; kb < kb_full_end; kb++) {
      nax_kv_tile<T, HEAD_SIZE, BLOCK_SIZE, false, VALUE_SIZE>(
          kb * TILE_KV, q_row, q_ok, k_cache, v_cache, block_tables, bt_row,
          kv_block_stride, kv_token_stride, kv_head_idx, kv_head_stride,
          seq_len, fm, fn, row_lim, q_abs_sg, min_q_abs_sg, scale_log2,
          softcapping, sliding_window, Otile, max_score, sum_score);
    }
    for (int kb = kb_full_end; kb < kb_end; kb++) {
      nax_kv_tile<T, HEAD_SIZE, BLOCK_SIZE, true, VALUE_SIZE>(
          kb * TILE_KV, q_row, q_ok, k_cache, v_cache, block_tables, bt_row,
          kv_block_stride, kv_token_stride, kv_head_idx, kv_head_stride,
          seq_len, fm, fn, row_lim, q_abs_sg, min_q_abs_sg, scale_log2,
          softcapping, sliding_window, Otile, max_score, sum_score);
    }
  } else {
    // Original loop structure, in its own pipeline: sharing a kernel body
    // with the split loop regressed short/partial launches through codegen
    // alone, and keeping this loop restored their measured performance.
    // Do not dedupe or merge this into nax_kv_tile<..., true>.
    for (int kb = kb_start; kb < num_kv_tiles; kb++) {
      const int tile_start = kb * TILE_KV;
      if (tile_start > context_len + q_pos_start + valid_q - 1) break;

      // Resolve the tile's 4 half-bases (one block lookup each) and fold in
      // this lane's row, so the load loops are pure `ptr + constant` vec4s.
      const device T *k_row[4];
      const device T *v_row[4];
      bool kv_ok[4];
#pragma clang loop unroll(full)
      for (short h = 0; h < 4; h++) {
        const int tok = tile_start + h * 8;
        long off = 0;
        short rows = 0;
        if (tok < seq_len) {
          const long pb = long(block_tables[bt_row + tok / BLOCK_SIZE]);
          off = pb * long(kv_block_stride)
              + long(tok % BLOCK_SIZE) * kv_token_stride
              + kv_head_idx * long(kv_head_stride);
          rows = short(min(8, seq_len - tok));
        }
        const long lane_off = off + fm * kv_token_stride + fn;
        k_row[h] = k_cache + lane_off;
        v_row[h] = v_cache + lane_off;
        kv_ok[h] = fm < rows;
      }

      // Q is re-read per KV tile to reduce register pressure.
      nax_frag8<float> S0 = nax_frag8<float>(0.0f);
      nax_frag8<float> S1 = nax_frag8<float>(0.0f);
#pragma clang loop unroll_count(4)
      for (short id = 0; id < TD; id++) {
        nax_frag8<T> Qf, K0, K1;
#pragma clang loop unroll(full)
        for (short i = 0; i < 2; i++) {
          const T4 qv = q_ok[i]
              ? *(const device T4 *)(q_row[i] + id * 16) : T4(T(0));
          // K frag 0 rows 0-15 = halves {0,1}; frag 1 rows 16-31 = {2,3}.
          const T4 k0 = kv_ok[i]
              ? *(const device T4 *)(k_row[i] + id * 16) : T4(T(0));
          const T4 k1 = kv_ok[2 + i]
              ? *(const device T4 *)(k_row[2 + i] + id * 16) : T4(T(0));
#pragma clang loop unroll(full)
          for (short j = 0; j < 4; j++) {
            Qf[i * 4 + j] = qv[j];
            K0[i * 4 + j] = k0[j];
            K1[i * 4 + j] = k1[j];
          }
        }
        nax_mma<float, T, T, true>(S0, S1, Qf, K0, K1);
      }

      // Scale + softcap + mask.  Fast path when the whole tile is strictly
      // causal-past for every row this SG owns and needs no other masking.
      const bool tile_no_mask = (tile_start + TILE_KV - 1) < min_q_abs_sg
          && (tile_start + TILE_KV) <= seq_len
          && softcapping <= 0.0f
          && sliding_window < 0
          && row_lim >= 16;
      if (tile_no_mask) {
#pragma clang loop unroll(full)
        for (short e = 0; e < 8; e++) {
          S0[e] *= scale_log2;
          S1[e] *= scale_log2;
        }
      } else {
#pragma clang loop unroll(full)
        for (short i = 0; i < 2; i++) {
          const int q_abs = context_len + q_pos_start + sg * 16 + fm + i * 8;
          const bool row_masked = (fm + i * 8) >= row_lim;
#pragma clang loop unroll(full)
          for (short j = 0; j < 4; j++) {
#pragma clang loop unroll(full)
            for (short f = 0; f < 2; f++) {
              const int kv_pos = tile_start + f * 16 + fn + j;
              float s = (f == 0 ? S0[i * 4 + j] : S1[i * 4 + j]) * scale_log2;
              if (softcapping > 0.0f) {
                const float s_orig = s / M_LOG2E_F;
                s = softcapping * precise::tanh(s_orig / softcapping)
                    * M_LOG2E_F;
              }
              bool masked = row_masked
                  || (kv_pos > q_abs)
                  || (kv_pos >= seq_len);
              if (sliding_window >= 0)
                masked = masked || (kv_pos < q_abs + 1 - sliding_window);
              const float v = masked ? NAX_FINITE_MIN : s;
              if (f == 0) S0[i * 4 + j] = v; else S1[i * 4 + j] = v;
            }
          }
        }
      }

      // Online softmax, finite-sentinel form: masked logits are NAX_FINITE_MIN
      // and exp gets a zero select.  The select is what keeps rows whose
      // sliding window has not opened yet exact; their running max is still
      // the sentinel, and exp2(s - max) would otherwise be exp2(0) = 1.
      float new_max[2] = {max_score[0], max_score[1]};
      nax_row_reduce<NaxMaxOp>(S0, new_max);
      nax_row_reduce<NaxMaxOp>(S1, new_max);

      float factor[2];
#pragma clang loop unroll(full)
      for (short i = 0; i < 2; i++) {
        factor[i] = fast::exp2(max_score[i] - new_max[i]);
        max_score[i] = new_max[i];
      }
#pragma clang loop unroll(full)
      for (short i = 0; i < 2; i++) {
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) {
          const float s0 = S0[i * 4 + j];
          const float s1 = S1[i * 4 + j];
          S0[i * 4 + j] =
              (s0 == NAX_FINITE_MIN) ? 0.0f : fast::exp2(s0 - new_max[i]);
          S1[i * 4 + j] =
              (s1 == NAX_FINITE_MIN) ? 0.0f : fast::exp2(s1 - new_max[i]);
        }
      }

      float row_sum[2] = {0.0f, 0.0f};
      nax_row_reduce<NaxSumOp>(S0, row_sum);
      nax_row_reduce<NaxSumOp>(S1, row_sum);
#pragma clang loop unroll(full)
      for (short i = 0; i < 2; i++) {
        sum_score[i] = sum_score[i] * factor[i] + row_sum[i];
      }
#pragma clang loop unroll(full)
      for (short d = 0; d < VD; d++) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 2; i++) {
#pragma clang loop unroll(full)
          for (short j = 0; j < 4; j++) {
            Otile[d][i * 4 + j] *= factor[i];
          }
        }
      }

      simdgroup_barrier(mem_flags::mem_none);

      // O += P @ V.  P is fp32 in registers, but the matmul2d descriptor is
      // relaxed_precision (required by the register layout nax_coord() mirrors),
      // so the tensor unit truncates it -- unlike pagedattention_tiled.metal,
      // which keeps P fp32 through the MMA and is precision-neutral by contract.
      // That divergence is what tools/nax_prefill_parity.py bounds.
      // V is re-read per d-pair like MLX; the bases are already resolved.
#pragma clang loop unroll(full)
      for (short id = 0; id < VD; id += 2) {
        if (VD >= 8 && id == VD / 2) {
          // Keep the scheduling barrier at the midpoint of the output slice.
          threadgroup_barrier(mem_flags::mem_none);
        }
#pragma clang loop unroll(full)
        for (short f = 0; f < 2; f++) {
          nax_frag8<T> V0, V1;
#pragma clang loop unroll(full)
          for (short i = 0; i < 2; i++) {
            const short h = 2 * f + i;
            const T4 v0 = kv_ok[h]
                ? *(const device T4 *)(v_row[h] + id * 16) : T4(T(0));
            const T4 v1 = kv_ok[h]
                ? *(const device T4 *)(v_row[h] + (id + 1) * 16) : T4(T(0));
#pragma clang loop unroll(full)
            for (short j = 0; j < 4; j++) {
              V0[i * 4 + j] = v0[j];
              V1[i * 4 + j] = v1[j];
            }
          }
          nax_mma<float, float, T, false>(
              Otile[id], Otile[id + 1], (f == 0 ? S0 : S1), V0, V1);
        }
      }
    }
  }

  // Normalize and store valid rows only.
  threadgroup_barrier(mem_flags::mem_none);
  device T *out_base = out
      + long(q_seq_start + q_pos_start + sg * 16) * q_stride
      + head_idx * HEAD_SIZE + value_offset;
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
    if (q_ok[i]) {
      // Match tiled attention's zero-denominator guard for fully masked rows.
      const float rcp = 1.0f / (sum_score[i] + 1e-6f);
      device T *out_row = out_base + (fm + i * 8) * q_stride + fn;
#pragma clang loop unroll(full)
      for (short d = 0; d < VD; d++) {
        T4 ov;
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) {
          ov[j] = static_cast<T>(Otile[d][i * 4 + j] * rcp);
        }
        *(device T4 *)(out_row + d * 16) = ov;
      }
    }
  }
}

#define instantiate_paged_attention_nax_impl(type, head_size, block_size, value_size, suffix)          \
  template [[host_name("paged_attention_nax_" #type                          \
                       "_hs" #head_size "_bs" #block_size suffix)]]                 \
  [[kernel]] void paged_attention_nax<type, head_size, block_size, value_size>(          \
      device type *out [[buffer(2)]],                                        \
      device const type *q [[buffer(3)]],                                    \
      device const type *k_cache [[buffer(4)]],                              \
      device const type *v_cache [[buffer(5)]],                              \
      const constant int &num_kv_heads [[buffer(8)]],                        \
      const constant float &scale [[buffer(9)]],                             \
      const constant float &softcapping [[buffer(10)]],                      \
      device const int *block_tables [[buffer(11)]],                         \
      device const int *context_lens [[buffer(12)]],                         \
      const constant int &max_num_blocks_per_seq [[buffer(13)]],             \
      const constant int &q_stride [[buffer(15)]],                           \
      const constant int &kv_block_stride [[buffer(16)]],                    \
      const constant int &kv_head_stride [[buffer(17)]],                     \
      device const float *sinks                                              \
      [[buffer(18), function_constant(nax_use_sinks)]],                      \
      device const int *cu_seqlens_q [[buffer(19)]],                         \
      const constant int &num_seqs [[buffer(20)]],                           \
      const constant int &sliding_window [[buffer(21)]],                     \
      const constant int &q_block_offset [[buffer(30)]],                     \
      uint3 tgp [[threadgroup_position_in_grid]],                            \
      uint3 tgpg [[threadgroups_per_grid]],                                  \
      uint sg_idx [[simdgroup_index_in_threadgroup]]);

#define instantiate_paged_attention_nax(type, head_size, block_size) \
  instantiate_paged_attention_nax_impl(type, head_size, block_size, head_size, "")

#define instantiate_paged_attention_nax_all(type)                            \
  instantiate_paged_attention_nax(type, 64, 8);                              \
  instantiate_paged_attention_nax(type, 64, 16);                             \
  instantiate_paged_attention_nax(type, 64, 32);                             \
  instantiate_paged_attention_nax(type, 128, 8);                             \
  instantiate_paged_attention_nax(type, 128, 16);                            \
  instantiate_paged_attention_nax(type, 128, 32);                            \
  instantiate_paged_attention_nax(type, 256, 8);                             \
  instantiate_paged_attention_nax(type, 256, 16);                            \
  instantiate_paged_attention_nax(type, 256, 32);                            \
  instantiate_paged_attention_nax(type, 96, 8);                              \
  instantiate_paged_attention_nax(type, 96, 16);                             \
  instantiate_paged_attention_nax(type, 96, 32);                             \
  instantiate_paged_attention_nax(type, 512, 8);                             \
  instantiate_paged_attention_nax(type, 512, 16);                            \
  instantiate_paged_attention_nax(type, 512, 32);

instantiate_paged_attention_nax_all(half);
instantiate_paged_attention_nax_all(bfloat16_t);

#define instantiate_paged_attention_nax_d512(type) \
  instantiate_paged_attention_nax_impl(type, 512, 8, 256, "_v256"); \
  instantiate_paged_attention_nax_impl(type, 512, 16, 256, "_v256"); \
  instantiate_paged_attention_nax_impl(type, 512, 32, 256, "_v256");

instantiate_paged_attention_nax_d512(half);
instantiate_paged_attention_nax_d512(bfloat16_t);

// Grouped prefill: BQ=16 query rows shared across HEADS_PER_TG query heads of
// one KV head, so all SIMD-groups in the threadgroup share each 32-token KV
// tile in L1 while keeping 16-row query granularity. Full 16-row tiles run
// unguarded; partial Q/KV boundary tiles stay guarded.
template <typename T, int HEAD_SIZE, int BLOCK_SIZE, int HEADS_PER_TG>
[[kernel, max_total_threads_per_threadgroup(32 * HEADS_PER_TG)]]
void paged_attention_nax_grouped(
    device T *out [[buffer(2)]],
    device const T *q [[buffer(3)]],
    device const T *k_cache [[buffer(4)]],
    device const T *v_cache [[buffer(5)]],
    const constant int &num_kv_heads [[buffer(8)]],
    const constant float &scale [[buffer(9)]],
    const constant float &softcapping [[buffer(10)]],
    device const int *block_tables [[buffer(11)]],
    device const int *context_lens [[buffer(12)]],
    const constant int &max_num_blocks_per_seq [[buffer(13)]],
    const constant int &q_stride [[buffer(15)]],
    const constant int &kv_block_stride [[buffer(16)]],
    const constant int &kv_head_stride [[buffer(17)]],
    device const float *sinks
    [[buffer(18), function_constant(nax_use_sinks)]],
    device const int *cu_seqlens_q [[buffer(19)]],
    const constant int &num_seqs [[buffer(20)]],
    const constant int &sliding_window [[buffer(21)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint3 tgpg [[threadgroups_per_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]])
{
  constexpr int BQ = 16;
  constexpr int TILE_KV = 32;
  constexpr int TD = HEAD_SIZE / 16;
  static_assert(HEAD_SIZE % 16 == 0, "HEAD_SIZE must be a multiple of 16");
  static_assert(BLOCK_SIZE % 8 == 0,
                "an 8-token fragment half must never cross a block boundary");
  static_assert(HEADS_PER_TG >= 2,
                "grouped NAX requires at least two heads per threadgroup");

  // Host dispatches grid.x = num_heads / HEADS_PER_TG with (num_heads /
  // num_kv_heads) % HEADS_PER_TG == 0, so every SIMD-group in a threadgroup
  // maps to the same kv_head_idx regardless of the model's GQA ratio.
  const int head_idx = int(tgp.x) * HEADS_PER_TG + int(sg_idx);
  const int num_heads = int(tgpg.x) * HEADS_PER_TG;
  const int kv_head_idx = head_idx / (num_heads / num_kv_heads);
  const int q_block_global_idx = int(tgp.y);
  const long kv_token_stride = long(num_kv_heads) * kv_head_stride;

  // Varlen: map global q-block -> (sequence, block-within-sequence).
  const int seq_idx =
      find_seq_idx<BQ>(cu_seqlens_q, q_block_global_idx, num_seqs);
  const int q_seq_start = cu_seqlens_q[seq_idx];
  const int cur_batch_query_len = cu_seqlens_q[seq_idx + 1] - q_seq_start;
  const int q_block_start = first_q_block<BQ>(q_seq_start, seq_idx);
  const int q_pos_start = (q_block_global_idx - q_block_start) * BQ;
  // Every SIMD-group owns the same query rows, so this return is uniform.
  if (q_pos_start >= cur_batch_query_len) return;

  const int seq_len = context_lens[seq_idx];
  const int context_len = seq_len - cur_batch_query_len;
  const int valid_q = min(BQ, cur_batch_query_len - q_pos_start);

  const short2 sc = nax_coord();
  const short fm = sc.y;
  const short fn = sc.x;

  using T4 = metal::vec<T, 4>;

  const device T *q_base = q
      + long(q_seq_start + q_pos_start) * q_stride
      + head_idx * HEAD_SIZE;
  metal::array<const device T *, 2> q_row;
  bool q_ok[2];
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
    q_row[i] = q_base + (fm + i * 8) * q_stride + fn;
    q_ok[i] = (fm + i * 8) < valid_q;
  }
  const long bt_row = long(seq_idx) * max_num_blocks_per_seq;

  float max_score[2];
  float sum_score[2] = {0.0f, 0.0f};
  if (nax_use_sinks) {
    const float s = M_LOG2E_F * sinks[head_idx];
    max_score[0] = s; max_score[1] = s;
    sum_score[0] = 1.0f; sum_score[1] = 1.0f;
  } else {
    max_score[0] = NAX_FINITE_MIN; max_score[1] = NAX_FINITE_MIN;
  }

  nax_frag8<float> Otile[TD];
#pragma clang loop unroll(full)
  for (short d = 0; d < TD; d++) Otile[d] = nax_frag8<float>(0.0f);

  const float scale_log2 = scale * M_LOG2E_F;
  const int min_q_abs = context_len + q_pos_start;

  int kb_start = 0;
  if (sliding_window >= 0) {
    kb_start = max(0, (context_len + q_pos_start + 1 - sliding_window)
                          / TILE_KV);
  }
  const int num_kv_tiles = (seq_len + TILE_KV - 1) / TILE_KV;

  const int kb_end = min(num_kv_tiles,
      (context_len + q_pos_start + valid_q - 1) / TILE_KV + 1);
  // Every SIMD-group has the same valid_q and loop bounds.
  const int kb_full_end = valid_q == BQ
      ? max(kb_start, min(kb_end, seq_len / TILE_KV)) : kb_start;
  for (int kb = kb_start; kb < kb_full_end; kb++) {
    nax_kv_tile<T, HEAD_SIZE, BLOCK_SIZE, false, HEAD_SIZE>(
        kb * TILE_KV, q_row, q_ok, k_cache, v_cache, block_tables, bt_row,
        kv_block_stride, kv_token_stride, kv_head_idx, kv_head_stride,
        seq_len, fm, fn, valid_q, min_q_abs, min_q_abs, scale_log2,
        softcapping, sliding_window, Otile, max_score, sum_score);
  }
  for (int kb = kb_full_end; kb < kb_end; kb++) {
    nax_kv_tile<T, HEAD_SIZE, BLOCK_SIZE, true, HEAD_SIZE>(
        kb * TILE_KV, q_row, q_ok, k_cache, v_cache, block_tables, bt_row,
        kv_block_stride, kv_token_stride, kv_head_idx, kv_head_stride,
        seq_len, fm, fn, valid_q, min_q_abs, min_q_abs, scale_log2,
        softcapping, sliding_window, Otile, max_score, sum_score);
  }

  threadgroup_barrier(mem_flags::mem_none);
  device T *out_base = out
      + long(q_seq_start + q_pos_start) * q_stride
      + head_idx * HEAD_SIZE;
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
    if (q_ok[i]) {
      const float rcp = 1.0f / (sum_score[i] + 1e-6f);
      device T *out_row = out_base + (fm + i * 8) * q_stride + fn;
#pragma clang loop unroll(full)
      for (short d = 0; d < TD; d++) {
        T4 ov;
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) {
          ov[j] = static_cast<T>(Otile[d][i * 4 + j] * rcp);
        }
        *(device T4 *)(out_row + d * 16) = ov;
      }
    }
  }
}

#define instantiate_paged_attention_nax_grouped(                             \
    type, head_size, block_size, width)                                      \
  template [[host_name("paged_attention_nax_" #type                          \
                       "_hs" #head_size "_bs" #block_size "_h" #width)]]     \
  [[kernel]] void paged_attention_nax_grouped<                               \
      type, head_size, block_size, width>(                                   \
      device type *out [[buffer(2)]],                                        \
      device const type *q [[buffer(3)]],                                    \
      device const type *k_cache [[buffer(4)]],                              \
      device const type *v_cache [[buffer(5)]],                              \
      const constant int &num_kv_heads [[buffer(8)]],                        \
      const constant float &scale [[buffer(9)]],                             \
      const constant float &softcapping [[buffer(10)]],                      \
      device const int *block_tables [[buffer(11)]],                         \
      device const int *context_lens [[buffer(12)]],                         \
      const constant int &max_num_blocks_per_seq [[buffer(13)]],             \
      const constant int &q_stride [[buffer(15)]],                           \
      const constant int &kv_block_stride [[buffer(16)]],                    \
      const constant int &kv_head_stride [[buffer(17)]],                     \
      device const float *sinks                                              \
      [[buffer(18), function_constant(nax_use_sinks)]],                      \
      device const int *cu_seqlens_q [[buffer(19)]],                         \
      const constant int &num_seqs [[buffer(20)]],                           \
      const constant int &sliding_window [[buffer(21)]],                     \
      uint3 tgp [[threadgroup_position_in_grid]],                            \
      uint3 tgpg [[threadgroups_per_grid]],                                  \
      uint sg_idx [[simdgroup_index_in_threadgroup]]);

#define instantiate_paged_attention_nax_grouped_widths(type, hs, bs) \
  instantiate_paged_attention_nax_grouped(type, hs, bs, 2);          \
  instantiate_paged_attention_nax_grouped(type, hs, bs, 3);          \
  instantiate_paged_attention_nax_grouped(type, hs, bs, 4);

#define instantiate_paged_attention_nax_grouped_all(type)        \
  instantiate_paged_attention_nax_grouped_widths(type, 128, 8);  \
  instantiate_paged_attention_nax_grouped_widths(type, 128, 16); \
  instantiate_paged_attention_nax_grouped_widths(type, 128, 32); \
  instantiate_paged_attention_nax_grouped_widths(type, 256, 8);  \
  instantiate_paged_attention_nax_grouped_widths(type, 256, 16); \
  instantiate_paged_attention_nax_grouped_widths(type, 256, 32);

instantiate_paged_attention_nax_grouped_all(half);
instantiate_paged_attention_nax_grouped_all(bfloat16_t);

// ---------------------------------------------------------------------------
// Batched MXFP8 grouped projection (o_a_proj) using Apple NAX 16x32x16 MMA
// with WK=4 simdgroups (128 threads/TG, BN=32, BK=128) and zero temp buffers.
// ---------------------------------------------------------------------------

METAL_FUNC float dsv41_nax_e8m0_scale_256(uint8_t bits) {
  uint32_t out = (bits == 0)
      ? 0x400000u
      : (bits == 0xFF ? 0x7FC00000u : (static_cast<uint32_t>(bits) << 23));
  return as_type<float>(out) * 256.0f;
}

METAL_FUNC vec<bfloat16_t, 4> dsv41_nax_dequant_mxfp8_x4(uint q, float scale) {
  const uint lo = (q & 0x000000ffu) | ((q & 0x0000ff00u) << 8);
  const uint hi = ((q >> 16) & 0x000000ffu) | ((q >> 8) & 0x00ff0000u);
  const half2 a = as_type<half2>(
      ((lo & 0x00800080u) << 8) | ((lo & 0x007f007fu) << 7));
  const half2 b = as_type<half2>(
      ((hi & 0x00800080u) << 8) | ((hi & 0x007f007fu) << 7));
  return vec<bfloat16_t, 4>(
      bfloat16_t(float(a.x) * scale),
      bfloat16_t(float(a.y) * scale),
      bfloat16_t(float(b.x) * scale),
      bfloat16_t(float(b.y) * scale));
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void
dsv41_mxfp8_grouped_proj_nax(
    device T *out [[buffer(0)]],
    const device T *x [[buffer(1)]],
    const device uint32_t *w [[buffer(2)]],
    const device uint8_t *scales [[buffer(3)]],
    constant int &G [[buffer(4)]],
    constant int &T_toks [[buffer(5)]],
    constant int &N [[buffer(6)]],
    constant int &K [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
  constexpr int WK = 4;
  constexpr int BN = 32;
  constexpr int BK = 128;

  const int y_col = int(tg_pos.x) * BN;
  const int g = int(tg_pos.y);
  const int y_row = int(tg_pos.z) * 16;
  if (y_row >= T_toks || y_col >= N || g >= G) {
    return;
  }

  const short2 coord = nax_coord();
  const short fm = coord.y;
  const int k_lane = 8 * int(coord.x);
  const int row_bytes = K;
  const int row_scales = K >> 5;

  const int tile_rows = min(16, T_toks - y_row);
  const bool x_rows0 = int(fm) < tile_rows;
  const bool x_rows1 = (int(fm) + 8) < tile_rows;

  const device uint8_t *wl = reinterpret_cast<const device uint8_t *>(w) +
      (int64_t(g) * N + y_col + int(fm)) * row_bytes + k_lane;
  const device uint8_t *sl = scales +
      (int64_t(g) * N + y_col + int(fm)) * row_scales + (k_lane >> 5);
  const device T *xl =
      x + (int64_t(g) * T_toks + y_row + int(fm)) * K + k_lane;

  nax_frag8<float> D0 = nax_frag8<float>(0.0f);
  nax_frag8<float> D1 = nax_frag8<float>(0.0f);

  for (int k = int(simd_gid) * BK; k < K; k += WK * BK) {
    vec<T, 8> xs[2][4];
#pragma clang loop unroll(full)
    for (short i = 0; i < 4; ++i) {
      xs[0][i] = x_rows0
          ? *reinterpret_cast<const device vec<T, 8> *>(xl + k + 8 * i)
          : vec<T, 8>(T(0.0f));
      xs[1][i] = x_rows1
          ? *reinterpret_cast<const device vec<T, 8> *>(
                xl + 8 * int64_t(K) + k + 8 * i)
          : vec<T, 8>(T(0.0f));
    }

    uint4 ws[2][2][2];
    float fs[2][2];
#pragma clang loop unroll(full)
    for (short t = 0; t < 2; ++t) {
#pragma clang loop unroll(full)
      for (short r = 0; r < 2; ++r) {
        const int row = 16 * t + 8 * r;
        const device uint8_t *wt = wl + row * int64_t(row_bytes) + k;
        const device uint8_t *st = sl + row * int64_t(row_scales) + (k >> 5);
        ws[t][r][0] = *reinterpret_cast<const device uint4 *>(wt);
        ws[t][r][1] = *reinterpret_cast<const device uint4 *>(wt + 16);
        fs[t][r] = dsv41_nax_e8m0_scale_256(*st);
      }
    }

#pragma clang loop unroll(full)
    for (short f = 0; f < 8; ++f) {
      nax_frag8<T> a;
#pragma clang loop unroll(full)
      for (short r = 0; r < 2; ++r) {
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          a[4 * r + j] = xs[r][f / 2][4 * (f % 2) + j];
        }
      }
      nax_frag8<bfloat16_t> b0;
      nax_frag8<bfloat16_t> b1;
#pragma clang loop unroll(full)
      for (short r = 0; r < 2; ++r) {
        const uint q0 = ws[0][r][f / 4][f % 4];
        const uint q1 = ws[1][r][f / 4][f % 4];
        const vec<bfloat16_t, 4> v0 =
            dsv41_nax_dequant_mxfp8_x4(q0, fs[0][r]);
        const vec<bfloat16_t, 4> v1 =
            dsv41_nax_dequant_mxfp8_x4(q1, fs[1][r]);
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          b0[4 * r + j] = v0[j];
          b1[4 * r + j] = v1[j];
        }
      }
      nax_mma<float, T, bfloat16_t, true>(D0, D1, a, b0, b1);
    }
  }

  threadgroup float Ps[(WK - 1) * 16 * BN];
  if (simd_gid > 0u) {
    threadgroup float *pdst =
        Ps + (simd_gid - 1u) * (16 * BN) + int(fm) * BN + int(coord.x);
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      *reinterpret_cast<threadgroup float4 *>(pdst + i * (8 * BN)) =
          float4(D0[i * 4 + 0], D0[i * 4 + 1], D0[i * 4 + 2], D0[i * 4 + 3]);
      *reinterpret_cast<threadgroup float4 *>(pdst + i * (8 * BN) + 16) =
          float4(D1[i * 4 + 0], D1[i * 4 + 1], D1[i * 4 + 2], D1[i * 4 + 3]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid > 0u) {
    return;
  }
#pragma clang loop unroll(full)
  for (int s = 0; s < WK - 1; ++s) {
    const threadgroup float *psrc =
        Ps + s * (16 * BN) + int(fm) * BN + int(coord.x);
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      const float4 p0 =
          *reinterpret_cast<const threadgroup float4 *>(psrc + i * (8 * BN));
      const float4 p1 =
          *reinterpret_cast<const threadgroup float4 *>(psrc + i * (8 * BN) + 16);
      D0[i * 4 + 0] += p0.x;
      D0[i * 4 + 1] += p0.y;
      D0[i * 4 + 2] += p0.z;
      D0[i * 4 + 3] += p0.w;
      D1[i * 4 + 0] += p1.x;
      D1[i * 4 + 1] += p1.y;
      D1[i * 4 + 2] += p1.z;
      D1[i * 4 + 3] += p1.w;
    }
  }

  const int out_ld = G * N;
  device T *out_base = out + int64_t(y_row) * out_ld + g * N + y_col;
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    const int rr = int(fm) + i * 8;
    if (rr < tile_rows) {
      device T *row_p = out_base + int64_t(rr) * out_ld + int(coord.x);
      *reinterpret_cast<device vec<T, 4> *>(row_p) = vec<T, 4>(
          static_cast<T>(D0[i * 4 + 0]),
          static_cast<T>(D0[i * 4 + 1]),
          static_cast<T>(D0[i * 4 + 2]),
          static_cast<T>(D0[i * 4 + 3]));
      *reinterpret_cast<device vec<T, 4> *>(row_p + 16) = vec<T, 4>(
          static_cast<T>(D1[i * 4 + 0]),
          static_cast<T>(D1[i * 4 + 1]),
          static_cast<T>(D1[i * 4 + 2]),
          static_cast<T>(D1[i * 4 + 3]));
    }
  }
}

template [[host_name("dsv41_mxfp8_grouped_proj_nax_bfloat16_t")]]
[[kernel]] void dsv41_mxfp8_grouped_proj_nax<bfloat16_t>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    constant int &, uint3, uint);
template [[host_name("dsv41_mxfp8_grouped_proj_nax_half")]]
[[kernel]] void dsv41_mxfp8_grouped_proj_nax<half>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    constant int &, uint3, uint);

// ---------------------------------------------------------------------------
// Register-direct Apple NAX MXFP4 Grouped MoE (BM=16, hot experts >= 5)
// ---------------------------------------------------------------------------

METAL_FUNC float dsv41_nax_e8m0_scale_16384(uint8_t bits) {
  uint32_t out = (bits == 0)
      ? 0x400000u
      : (bits == 0xFF ? 0x7FC00000u : (static_cast<uint32_t>(bits) << 23));
  return as_type<float>(out) * 16384.0f;
}

METAL_FUNC vec<bfloat16_t, 4> dsv41_nax_dequant_mxfp4_x4(
    ushort q16, float scale) {
  const uint q32 = uint(q16);
  const half2 v01 = as_type<half2>(
      ((q32 & 0x0007u) << 9) | ((q32 & 0x0008u) << 12) |
      ((q32 & 0x0070u) << 21) | ((q32 & 0x0080u) << 24));
  const half2 v23 = as_type<half2>(
      ((q32 & 0x0700u) << 1) | ((q32 & 0x0800u) << 4) |
      ((q32 & 0x7000u) << 13) | ((q32 & 0x8000u) << 16));
  return vec<bfloat16_t, 4>(
      bfloat16_t(float(v01.x) * scale),
      bfloat16_t(float(v01.y) * scale),
      bfloat16_t(float(v23.x) * scale),
      bfloat16_t(float(v23.y) * scale));
}

template <typename T, int WK = 4>
[[kernel, max_total_threads_per_threadgroup(WK * 32)]] void
dsv41_mxfp4_moe_gate_up_swiglu_nax(
    device T *out [[buffer(0)]],
    const device T *x [[buffer(1)]],
    const device uint32_t *gate_w [[buffer(2)]],
    const device uint8_t *gate_s [[buffer(3)]],
    const device uint32_t *up_w [[buffer(4)]],
    const device uint8_t *up_s [[buffer(5)]],
    const device int *chunk_expert [[buffer(6)]],
    const device int *chunk_pairs [[buffer(7)]],
    constant int &P [[buffer(8)]],
    constant int &K [[buffer(9)]],
    constant int &N [[buffer(10)]],
    constant int &top_k [[buffer(11)]],
    constant float &limit [[buffer(12)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
  constexpr int BN = 16;
  constexpr int BK = 128;

  const int c_nax = int(tg_pos.y);
  const int y_col = int(tg_pos.x) * BN;
  if (y_col >= N || c_nax >= P) {
    return;
  }
  const int exp_id = chunk_expert[P - 1 - c_nax];
  if (exp_id < 0) {
    return;
  }

  const short2 coord = nax_coord();
  const short fm = coord.y;
  const short fn = coord.x;
  const int pair_base = 4 * P - 16 * (c_nax + 1);
  const int p0 = chunk_pairs[pair_base + int(fm)];
  const int p1 = chunk_pairs[pair_base + 8 + int(fm)];
  const bool valid_m0 = (p0 >= 0);
  const bool valid_m1 = (p1 >= 0);
  const int tok0 = valid_m0 ? (p0 / top_k) : 0;
  const int tok1 = valid_m1 ? (p1 / top_k) : 0;

  const int k_lane = 8 * int(fn);
  const int w_words = K >> 3;
  const int s_groups = K >> 5;
  const int w_lane_words = k_lane >> 3;
  const int s_lane_idx = k_lane >> 5;

  const int n_row0 = y_col + int(fm);
  const int n_row1 = y_col + 8 + int(fm);
  const bool valid_n0 = n_row0 < N;
  const bool valid_n1 = n_row1 < N;

  const int64_t exp_w_off = int64_t(exp_id) * N;
  const device uint32_t *gw0 =
      gate_w + (exp_w_off + (valid_n0 ? n_row0 : 0)) * w_words + w_lane_words;
  const device uint32_t *gw1 =
      gate_w + (exp_w_off + (valid_n1 ? n_row1 : 0)) * w_words + w_lane_words;
  const device uint8_t *gs0 =
      gate_s + (exp_w_off + (valid_n0 ? n_row0 : 0)) * s_groups + s_lane_idx;
  const device uint8_t *gs1 =
      gate_s + (exp_w_off + (valid_n1 ? n_row1 : 0)) * s_groups + s_lane_idx;

  const device uint32_t *uw0 =
      up_w + (exp_w_off + (valid_n0 ? n_row0 : 0)) * w_words + w_lane_words;
  const device uint32_t *uw1 =
      up_w + (exp_w_off + (valid_n1 ? n_row1 : 0)) * w_words + w_lane_words;
  const device uint8_t *us0 =
      up_s + (exp_w_off + (valid_n0 ? n_row0 : 0)) * s_groups + s_lane_idx;
  const device uint8_t *us1 =
      up_s + (exp_w_off + (valid_n1 ? n_row1 : 0)) * s_groups + s_lane_idx;

  const device T *x0_base = x + int64_t(tok0) * K + k_lane;
  const device T *x1_base = x + int64_t(tok1) * K + k_lane;

  nax_frag8<float> Dg = nax_frag8<float>(0.0f);
  nax_frag8<float> Du = nax_frag8<float>(0.0f);

  for (int k = int(simd_gid) * BK; k < K; k += WK * BK) {
    const bool k_valid = (k + k_lane) < K;
    vec<T, 8> xs[2][4];
    uint4 wg[2];
    uint4 wu[2];
    float fsg[2];
    float fsu[2];

    if (k_valid) {
#pragma clang loop unroll(full)
      for (short i = 0; i < 4; ++i) {
        xs[0][i] = valid_m0
            ? *reinterpret_cast<const device vec<T, 8> *>(x0_base + k + 8 * i)
            : vec<T, 8>(T(0.0f));
        xs[1][i] = valid_m1
            ? *reinterpret_cast<const device vec<T, 8> *>(x1_base + k + 8 * i)
            : vec<T, 8>(T(0.0f));
      }
      const int k_word = k >> 3;
      const int k_grp = k >> 5;
      wg[0] =
          valid_n0 ? *reinterpret_cast<const device uint4 *>(gw0 + k_word) : uint4(0u);
      wg[1] =
          valid_n1 ? *reinterpret_cast<const device uint4 *>(gw1 + k_word) : uint4(0u);
      wu[0] =
          valid_n0 ? *reinterpret_cast<const device uint4 *>(uw0 + k_word) : uint4(0u);
      wu[1] =
          valid_n1 ? *reinterpret_cast<const device uint4 *>(uw1 + k_word) : uint4(0u);
      fsg[0] = valid_n0 ? dsv41_nax_e8m0_scale_16384(*(gs0 + k_grp)) : 0.0f;
      fsg[1] = valid_n1 ? dsv41_nax_e8m0_scale_16384(*(gs1 + k_grp)) : 0.0f;
      fsu[0] = valid_n0 ? dsv41_nax_e8m0_scale_16384(*(us0 + k_grp)) : 0.0f;
      fsu[1] = valid_n1 ? dsv41_nax_e8m0_scale_16384(*(us1 + k_grp)) : 0.0f;
    } else {
#pragma clang loop unroll(full)
      for (short i = 0; i < 4; ++i) {
        xs[0][i] = vec<T, 8>(T(0.0f));
        xs[1][i] = vec<T, 8>(T(0.0f));
      }
      wg[0] = uint4(0u);
      wg[1] = uint4(0u);
      wu[0] = uint4(0u);
      wu[1] = uint4(0u);
      fsg[0] = 0.0f;
      fsg[1] = 0.0f;
      fsu[0] = 0.0f;
      fsu[1] = 0.0f;
    }

#pragma clang loop unroll(full)
    for (short f = 0; f < 8; ++f) {
      nax_frag8<T> a;
#pragma clang loop unroll(full)
      for (short r = 0; r < 2; ++r) {
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          a[4 * r + j] = xs[r][f / 2][4 * (f % 2) + j];
        }
      }
      nax_frag8<bfloat16_t> b0;
      nax_frag8<bfloat16_t> b1;
#pragma clang loop unroll(full)
      for (short r = 0; r < 2; ++r) {
        const uint qg32 = wg[r][f >> 1];
        const uint qu32 = wu[r][f >> 1];
        const ushort qg16 = ((f & 1) == 0) ? ushort(qg32) : ushort(qg32 >> 16);
        const ushort qu16 = ((f & 1) == 0) ? ushort(qu32) : ushort(qu32 >> 16);
        const vec<bfloat16_t, 4> dg = dsv41_nax_dequant_mxfp4_x4(qg16, fsg[r]);
        const vec<bfloat16_t, 4> du = dsv41_nax_dequant_mxfp4_x4(qu16, fsu[r]);
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          b0[4 * r + j] = dg[j];
          b1[4 * r + j] = du[j];
        }
      }
      nax_mma<float, T, bfloat16_t, true>(Dg, Du, a, b0, b1);
    }
  }

  threadgroup float Ps[(WK - 1) * 16 * 32];
  if (simd_gid > 0u) {
    threadgroup float *pdst =
        Ps + (simd_gid - 1u) * (16 * 32) + int(fm) * 32 + int(fn);
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      *reinterpret_cast<threadgroup float4 *>(pdst + i * (8 * 32)) =
          float4(Dg[i * 4 + 0], Dg[i * 4 + 1], Dg[i * 4 + 2], Dg[i * 4 + 3]);
      *reinterpret_cast<threadgroup float4 *>(pdst + i * (8 * 32) + 16) =
          float4(Du[i * 4 + 0], Du[i * 4 + 1], Du[i * 4 + 2], Du[i * 4 + 3]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid > 0u) {
    return;
  }
#pragma clang loop unroll(full)
  for (int s = 0; s < WK - 1; ++s) {
    const threadgroup float *psrc =
        Ps + s * (16 * 32) + int(fm) * 32 + int(fn);
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      const float4 p0_val =
          *reinterpret_cast<const threadgroup float4 *>(psrc + i * (8 * 32));
      const float4 p1_val =
          *reinterpret_cast<const threadgroup float4 *>(psrc + i * (8 * 32) + 16);
      Dg[i * 4 + 0] += p0_val.x;
      Dg[i * 4 + 1] += p0_val.y;
      Dg[i * 4 + 2] += p0_val.z;
      Dg[i * 4 + 3] += p0_val.w;
      Du[i * 4 + 0] += p1_val.x;
      Du[i * 4 + 1] += p1_val.y;
      Du[i * 4 + 2] += p1_val.z;
      Du[i * 4 + 3] += p1_val.w;
    }
  }

  const bool col_aligned = ((N & 3) == 0) && (y_col + int(fn) + 4 <= N);
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    const int p_row = (i == 0) ? p0 : p1;
    if (p_row >= 0) {
      vec<T, 4> res;
#pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        float gv = Dg[i * 4 + j];
        float uv = Du[i * 4 + j];
        if (limit > 0.0f) {
          gv = min(gv, limit);
          uv = clamp(uv, -limit, limit);
        }
        const float sig = (gv >= 0.0f)
            ? (1.0f / (1.0f + metal::exp(-gv)))
            : (metal::exp(gv) / (1.0f + metal::exp(gv)));
        res[j] = static_cast<T>((gv * sig) * uv);
      }
      device T *dst = out + int64_t(p_row) * N + y_col + int(fn);
      if (col_aligned) {
        *reinterpret_cast<device vec<T, 4> *>(dst) = res;
      } else {
        for (short j = 0; j < 4; ++j) {
          if (y_col + int(fn) + int(j) < N) {
            dst[j] = res[j];
          }
        }
      }
    }
  }
}

template [[host_name("dsv41_mxfp4_moe_gate_up_swiglu_nax_bfloat16_t")]]
[[kernel]] void dsv41_mxfp4_moe_gate_up_swiglu_nax<bfloat16_t, 4>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, const device uint32_t *, const device uint8_t *,
    const device int *, const device int *, constant int &, constant int &,
    constant int &, constant int &, constant float &, uint3, uint);
template [[host_name("dsv41_mxfp4_moe_gate_up_swiglu_nax_half")]]
[[kernel]] void dsv41_mxfp4_moe_gate_up_swiglu_nax<half, 4>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, const device uint32_t *, const device uint8_t *,
    const device int *, const device int *, constant int &, constant int &,
    constant int &, constant int &, constant float &, uint3, uint);

template <typename T, int WK>
[[kernel, max_total_threads_per_threadgroup(WK * 32)]] void
dsv41_mxfp4_moe_down_nax(
    device T *out [[buffer(0)]],
    const device T *inter [[buffer(1)]],
    const device uint32_t *down_w [[buffer(2)]],
    const device uint8_t *down_s [[buffer(3)]],
    const device int *chunk_expert [[buffer(4)]],
    const device int *chunk_pairs [[buffer(5)]],
    constant int &P [[buffer(6)]],
    constant int &K [[buffer(7)]],
    constant int &N [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
  constexpr int BN = 32;
  constexpr int BK = 128;

  const int c_nax = int(tg_pos.y);
  const int y_col = int(tg_pos.x) * BN;
  if (y_col >= N || c_nax >= P) {
    return;
  }
  const int exp_id = chunk_expert[P - 1 - c_nax];
  if (exp_id < 0) {
    return;
  }

  const short2 coord = nax_coord();
  const short fm = coord.y;
  const short fn = coord.x;
  const int pair_base = 4 * P - 16 * (c_nax + 1);
  const int p0 = chunk_pairs[pair_base + int(fm)];
  const int p1 = chunk_pairs[pair_base + 8 + int(fm)];
  const bool valid_m0 = (p0 >= 0);
  const bool valid_m1 = (p1 >= 0);

  const int k_lane = 8 * int(fn);
  const int w_words = K >> 3;
  const int s_groups = K >> 5;
  const int w_lane_words = k_lane >> 3;
  const int s_lane_idx = k_lane >> 5;

  const int64_t exp_w_off = int64_t(exp_id) * N;
  const device T *x0_base =
      inter + (valid_m0 ? int64_t(p0) * K : 0) + k_lane;
  const device T *x1_base =
      inter + (valid_m1 ? int64_t(p1) * K : 0) + k_lane;

  nax_frag8<float> D0 = nax_frag8<float>(0.0f);
  nax_frag8<float> D1 = nax_frag8<float>(0.0f);

  for (int k = int(simd_gid) * BK; k < K; k += WK * BK) {
    const bool k_valid = (k + k_lane) < K;
    vec<T, 8> xs[2][4];
    uint4 ws[2][2];
    float fs[2][2];

    if (k_valid) {
#pragma clang loop unroll(full)
      for (short i = 0; i < 4; ++i) {
        xs[0][i] = valid_m0
            ? *reinterpret_cast<const device vec<T, 8> *>(x0_base + k + 8 * i)
            : vec<T, 8>(T(0.0f));
        xs[1][i] = valid_m1
            ? *reinterpret_cast<const device vec<T, 8> *>(x1_base + k + 8 * i)
            : vec<T, 8>(T(0.0f));
      }
      const int k_word = k >> 3;
      const int k_grp = k >> 5;
#pragma clang loop unroll(full)
      for (short t = 0; t < 2; ++t) {
#pragma clang loop unroll(full)
        for (short r = 0; r < 2; ++r) {
          const int row = y_col + 16 * t + 8 * r + int(fm);
          if (row < N) {
            const int64_t r_off = exp_w_off + row;
            ws[t][r] = *reinterpret_cast<const device uint4 *>(
                down_w + r_off * w_words + w_lane_words + k_word);
            fs[t][r] = dsv41_nax_e8m0_scale_16384(
                down_s[r_off * s_groups + s_lane_idx + k_grp]);
          } else {
            ws[t][r] = uint4(0u);
            fs[t][r] = 0.0f;
          }
        }
      }
    } else {
#pragma clang loop unroll(full)
      for (short i = 0; i < 4; ++i) {
        xs[0][i] = vec<T, 8>(T(0.0f));
        xs[1][i] = vec<T, 8>(T(0.0f));
      }
#pragma clang loop unroll(full)
      for (short t = 0; t < 2; ++t) {
#pragma clang loop unroll(full)
        for (short r = 0; r < 2; ++r) {
          ws[t][r] = uint4(0u);
          fs[t][r] = 0.0f;
        }
      }
    }

#pragma clang loop unroll(full)
    for (short f = 0; f < 8; ++f) {
      nax_frag8<T> a;
#pragma clang loop unroll(full)
      for (short r = 0; r < 2; ++r) {
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          a[4 * r + j] = xs[r][f / 2][4 * (f % 2) + j];
        }
      }
      nax_frag8<bfloat16_t> b0;
      nax_frag8<bfloat16_t> b1;
#pragma clang loop unroll(full)
      for (short r = 0; r < 2; ++r) {
        const uint q0_32 = ws[0][r][f >> 1];
        const uint q1_32 = ws[1][r][f >> 1];
        const ushort q0_16 = ((f & 1) == 0) ? ushort(q0_32) : ushort(q0_32 >> 16);
        const ushort q1_16 = ((f & 1) == 0) ? ushort(q1_32) : ushort(q1_32 >> 16);
        const vec<bfloat16_t, 4> d0 = dsv41_nax_dequant_mxfp4_x4(q0_16, fs[0][r]);
        const vec<bfloat16_t, 4> d1 = dsv41_nax_dequant_mxfp4_x4(q1_16, fs[1][r]);
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          b0[4 * r + j] = d0[j];
          b1[4 * r + j] = d1[j];
        }
      }
      nax_mma<float, T, bfloat16_t, true>(D0, D1, a, b0, b1);
    }
  }

  threadgroup float Ps[(WK - 1) * 16 * BN];
  if (simd_gid > 0u) {
    threadgroup float *pdst =
        Ps + (simd_gid - 1u) * (16 * BN) + int(fm) * BN + int(fn);
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      *reinterpret_cast<threadgroup float4 *>(pdst + i * (8 * BN)) =
          float4(D0[i * 4 + 0], D0[i * 4 + 1], D0[i * 4 + 2], D0[i * 4 + 3]);
      *reinterpret_cast<threadgroup float4 *>(pdst + i * (8 * BN) + 16) =
          float4(D1[i * 4 + 0], D1[i * 4 + 1], D1[i * 4 + 2], D1[i * 4 + 3]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid > 0u) {
    return;
  }
#pragma clang loop unroll(full)
  for (int s = 0; s < WK - 1; ++s) {
    const threadgroup float *psrc =
        Ps + s * (16 * BN) + int(fm) * BN + int(fn);
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      const float4 p0_val =
          *reinterpret_cast<const threadgroup float4 *>(psrc + i * (8 * BN));
      const float4 p1_val =
          *reinterpret_cast<const threadgroup float4 *>(psrc + i * (8 * BN) + 16);
      D0[i * 4 + 0] += p0_val.x;
      D0[i * 4 + 1] += p0_val.y;
      D0[i * 4 + 2] += p0_val.z;
      D0[i * 4 + 3] += p0_val.w;
      D1[i * 4 + 0] += p1_val.x;
      D1[i * 4 + 1] += p1_val.y;
      D1[i * 4 + 2] += p1_val.z;
      D1[i * 4 + 3] += p1_val.w;
    }
  }

  const bool col_aligned0 = ((N & 3) == 0) && (y_col + int(fn) + 4 <= N);
  const bool col_aligned1 = ((N & 3) == 0) && (y_col + 16 + int(fn) + 4 <= N);
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    const int p_row = (i == 0) ? p0 : p1;
    if (p_row >= 0) {
      device T *dst = out + int64_t(p_row) * N + y_col + int(fn);
      const vec<T, 4> r0(
          static_cast<T>(D0[i * 4 + 0]),
          static_cast<T>(D0[i * 4 + 1]),
          static_cast<T>(D0[i * 4 + 2]),
          static_cast<T>(D0[i * 4 + 3]));
      const vec<T, 4> r1(
          static_cast<T>(D1[i * 4 + 0]),
          static_cast<T>(D1[i * 4 + 1]),
          static_cast<T>(D1[i * 4 + 2]),
          static_cast<T>(D1[i * 4 + 3]));
      if (col_aligned0) {
        *reinterpret_cast<device vec<T, 4> *>(dst) = r0;
      } else {
        for (short j = 0; j < 4; ++j) {
          if (y_col + int(fn) + int(j) < N) {
            dst[j] = r0[j];
          }
        }
      }
      if (col_aligned1) {
        *reinterpret_cast<device vec<T, 4> *>(dst + 16) = r1;
      } else {
        for (short j = 0; j < 4; ++j) {
          if (y_col + 16 + int(fn) + int(j) < N) {
            dst[16 + j] = r1[j];
          }
        }
      }
    }
  }
}

template [[host_name("dsv41_mxfp4_moe_down_nax_wk2_bfloat16_t")]]
[[kernel]] void dsv41_mxfp4_moe_down_nax<bfloat16_t, 2>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, const device int *, const device int *,
    constant int &, constant int &, constant int &, uint3, uint);
template [[host_name("dsv41_mxfp4_moe_down_nax_wk4_bfloat16_t")]]
[[kernel]] void dsv41_mxfp4_moe_down_nax<bfloat16_t, 4>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, const device int *, const device int *,
    constant int &, constant int &, constant int &, uint3, uint);
template [[host_name("dsv41_mxfp4_moe_down_nax_wk2_half")]]
[[kernel]] void dsv41_mxfp4_moe_down_nax<half, 2>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, const device int *, const device int *,
    constant int &, constant int &, constant int &, uint3, uint);
template [[host_name("dsv41_mxfp4_moe_down_nax_wk4_half")]]
[[kernel]] void dsv41_mxfp4_moe_down_nax<half, 4>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, const device int *, const device int *,
    constant int &, constant int &, constant int &, uint3, uint);

// ---------------------------------------------------------------------------
// 2D MXFP8 QMV and fused Gate+Up SwiGLU QMV using Apple NAX 16x32x16 MMA
// (M5 Ultra M=5..32 bypasses 2-kernel splitk_nax + BM=64 75%-dead-warp penalty).
// ---------------------------------------------------------------------------

template <typename T, int WK>
[[kernel, max_total_threads_per_threadgroup(WK * 32)]] void
dsv41_mxfp8_qmv_nax(
    device T *out [[buffer(0)]],
    const device T *x [[buffer(1)]],
    const device uint32_t *w [[buffer(2)]],
    const device uint8_t *scales [[buffer(3)]],
    constant int &M [[buffer(4)]],
    constant int &N [[buffer(5)]],
    constant int &K [[buffer(6)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
  constexpr int BN = 32;
  constexpr int BK = 128;

  const int y_col = int(tg_pos.x) * BN;
  const int y_row = int(tg_pos.y) * 16;
  if (y_row >= M || y_col >= N) {
    return;
  }

  const short2 coord = nax_coord();
  const short fm = coord.y;
  const int k_lane = 8 * int(coord.x);
  const int row_bytes = K;
  const int row_scales = K >> 5;

  const int tile_rows = min(16, M - y_row);
  const bool x_rows0 = int(fm) < tile_rows;
  const bool x_rows1 = (int(fm) + 8) < tile_rows;

  const device uint8_t *wl = reinterpret_cast<const device uint8_t *>(w) +
      int64_t(y_col + int(fm)) * row_bytes + k_lane;
  const device uint8_t *sl =
      scales + int64_t(y_col + int(fm)) * row_scales + (k_lane >> 5);
  const device T *xl = x + int64_t(y_row + int(fm)) * K + k_lane;

  nax_frag8<float> D0 = nax_frag8<float>(0.0f);
  nax_frag8<float> D1 = nax_frag8<float>(0.0f);

  for (int k = int(simd_gid) * BK; k < K; k += WK * BK) {
    vec<T, 8> xs[2][4];
#pragma clang loop unroll(full)
    for (short i = 0; i < 4; ++i) {
      xs[0][i] = x_rows0
          ? *reinterpret_cast<const device vec<T, 8> *>(xl + k + 8 * i)
          : vec<T, 8>(T(0.0f));
      xs[1][i] = x_rows1
          ? *reinterpret_cast<const device vec<T, 8> *>(
                xl + 8 * int64_t(K) + k + 8 * i)
          : vec<T, 8>(T(0.0f));
    }

    uint4 ws[2][2][2];
    float fs[2][2];
#pragma clang loop unroll(full)
    for (short t = 0; t < 2; ++t) {
#pragma clang loop unroll(full)
      for (short r = 0; r < 2; ++r) {
        const int row = 16 * t + 8 * r;
        const device uint8_t *wt = wl + row * int64_t(row_bytes) + k;
        const device uint8_t *st = sl + row * int64_t(row_scales) + (k >> 5);
        ws[t][r][0] = *reinterpret_cast<const device uint4 *>(wt);
        ws[t][r][1] = *reinterpret_cast<const device uint4 *>(wt + 16);
        fs[t][r] = dsv41_nax_e8m0_scale_256(*st);
      }
    }

#pragma clang loop unroll(full)
    for (short f = 0; f < 8; ++f) {
      nax_frag8<T> a;
#pragma clang loop unroll(full)
      for (short r = 0; r < 2; ++r) {
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          a[4 * r + j] = xs[r][f / 2][4 * (f % 2) + j];
        }
      }
      nax_frag8<bfloat16_t> b0;
      nax_frag8<bfloat16_t> b1;
#pragma clang loop unroll(full)
      for (short r = 0; r < 2; ++r) {
        const uint q0 = ws[0][r][f / 4][f % 4];
        const uint q1 = ws[1][r][f / 4][f % 4];
        const vec<bfloat16_t, 4> v0 =
            dsv41_nax_dequant_mxfp8_x4(q0, fs[0][r]);
        const vec<bfloat16_t, 4> v1 =
            dsv41_nax_dequant_mxfp8_x4(q1, fs[1][r]);
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          b0[4 * r + j] = v0[j];
          b1[4 * r + j] = v1[j];
        }
      }
      nax_mma<float, T, bfloat16_t, true>(D0, D1, a, b0, b1);
    }
  }

  threadgroup float Ps[(WK - 1) * 16 * BN];
  if (simd_gid > 0u) {
    threadgroup float *pdst =
        Ps + (simd_gid - 1u) * (16 * BN) + int(fm) * BN + int(coord.x);
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      *reinterpret_cast<threadgroup float4 *>(pdst + i * (8 * BN)) =
          float4(D0[i * 4 + 0], D0[i * 4 + 1], D0[i * 4 + 2], D0[i * 4 + 3]);
      *reinterpret_cast<threadgroup float4 *>(pdst + i * (8 * BN) + 16) =
          float4(D1[i * 4 + 0], D1[i * 4 + 1], D1[i * 4 + 2], D1[i * 4 + 3]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid > 0u) {
    return;
  }
#pragma clang loop unroll(full)
  for (int s = 0; s < WK - 1; ++s) {
    const threadgroup float *psrc =
        Ps + s * (16 * BN) + int(fm) * BN + int(coord.x);
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      const float4 p0 =
          *reinterpret_cast<const threadgroup float4 *>(psrc + i * (8 * BN));
      const float4 p1 =
          *reinterpret_cast<const threadgroup float4 *>(psrc + i * (8 * BN) + 16);
      D0[i * 4 + 0] += p0.x;
      D0[i * 4 + 1] += p0.y;
      D0[i * 4 + 2] += p0.z;
      D0[i * 4 + 3] += p0.w;
      D1[i * 4 + 0] += p1.x;
      D1[i * 4 + 1] += p1.y;
      D1[i * 4 + 2] += p1.z;
      D1[i * 4 + 3] += p1.w;
    }
  }

  device T *out_base = out + int64_t(y_row) * N + y_col;
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    const int rr = int(fm) + i * 8;
    if (rr < tile_rows) {
      device T *row_p = out_base + int64_t(rr) * N + int(coord.x);
      *reinterpret_cast<device vec<T, 4> *>(row_p) = vec<T, 4>(
          static_cast<T>(D0[i * 4 + 0]),
          static_cast<T>(D0[i * 4 + 1]),
          static_cast<T>(D0[i * 4 + 2]),
          static_cast<T>(D0[i * 4 + 3]));
      *reinterpret_cast<device vec<T, 4> *>(row_p + 16) = vec<T, 4>(
          static_cast<T>(D1[i * 4 + 0]),
          static_cast<T>(D1[i * 4 + 1]),
          static_cast<T>(D1[i * 4 + 2]),
          static_cast<T>(D1[i * 4 + 3]));
    }
  }
}

template [[host_name("dsv41_mxfp8_qmv_nax_wk4_bfloat16_t")]]
[[kernel]] void dsv41_mxfp8_qmv_nax<bfloat16_t, 4>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    uint3, uint);
template [[host_name("dsv41_mxfp8_qmv_nax_wk8_bfloat16_t")]]
[[kernel]] void dsv41_mxfp8_qmv_nax<bfloat16_t, 8>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    uint3, uint);
template [[host_name("dsv41_mxfp8_qmv_nax_wk4_half")]]
[[kernel]] void dsv41_mxfp8_qmv_nax<half, 4>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    uint3, uint);
template [[host_name("dsv41_mxfp8_qmv_nax_wk8_half")]]
[[kernel]] void dsv41_mxfp8_qmv_nax<half, 8>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    uint3, uint);

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void
dsv41_mxfp8_swiglu_qmv_nax(
    device T *out [[buffer(0)]],
    const device T *x [[buffer(1)]],
    const device uint32_t *w [[buffer(2)]],
    const device uint8_t *scales [[buffer(3)]],
    constant int &M [[buffer(4)]],
    constant int &H [[buffer(5)]],
    constant int &K [[buffer(6)]],
    constant float &limit [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
  constexpr int WK = 8;
  constexpr int BK = 128;

  const int y_col = int(tg_pos.x) * 16;
  const int y_row = int(tg_pos.y) * 16;
  if (y_row >= M || y_col >= H) {
    return;
  }

  const short2 coord = nax_coord();
  const short fm = coord.y;
  const int k_lane = 8 * int(coord.x);
  const int row_bytes = K;
  const int row_scales = K >> 5;

  const int tile_rows = min(16, M - y_row);
  const bool x_rows0 = int(fm) < tile_rows;
  const bool x_rows1 = (int(fm) + 8) < tile_rows;

  const device uint8_t *wg = reinterpret_cast<const device uint8_t *>(w) +
      int64_t(y_col + int(fm)) * row_bytes + k_lane;
  const device uint8_t *sg =
      scales + int64_t(y_col + int(fm)) * row_scales + (k_lane >> 5);
  const device uint8_t *wu = reinterpret_cast<const device uint8_t *>(w) +
      int64_t(H + y_col + int(fm)) * row_bytes + k_lane;
  const device uint8_t *su =
      scales + int64_t(H + y_col + int(fm)) * row_scales + (k_lane >> 5);
  const device T *xl = x + int64_t(y_row + int(fm)) * K + k_lane;

  nax_frag8<float> Dg = nax_frag8<float>(0.0f);
  nax_frag8<float> Du = nax_frag8<float>(0.0f);

  for (int k = int(simd_gid) * BK; k < K; k += WK * BK) {
    vec<T, 8> xs[2][4];
#pragma clang loop unroll(full)
    for (short i = 0; i < 4; ++i) {
      xs[0][i] = x_rows0
          ? *reinterpret_cast<const device vec<T, 8> *>(xl + k + 8 * i)
          : vec<T, 8>(T(0.0f));
      xs[1][i] = x_rows1
          ? *reinterpret_cast<const device vec<T, 8> *>(
                xl + 8 * int64_t(K) + k + 8 * i)
          : vec<T, 8>(T(0.0f));
    }

    uint4 wgs[2][2];
    uint4 wus[2][2];
    float fgs[2];
    float fus[2];
#pragma clang loop unroll(full)
    for (short r = 0; r < 2; ++r) {
      const int row = 8 * r;
      const device uint8_t *wgt = wg + row * int64_t(row_bytes) + k;
      const device uint8_t *sgt = sg + row * int64_t(row_scales) + (k >> 5);
      const device uint8_t *wut = wu + row * int64_t(row_bytes) + k;
      const device uint8_t *sut = su + row * int64_t(row_scales) + (k >> 5);
      wgs[r][0] = *reinterpret_cast<const device uint4 *>(wgt);
      wgs[r][1] = *reinterpret_cast<const device uint4 *>(wgt + 16);
      fgs[r] = dsv41_nax_e8m0_scale_256(*sgt);
      wus[r][0] = *reinterpret_cast<const device uint4 *>(wut);
      wus[r][1] = *reinterpret_cast<const device uint4 *>(wut + 16);
      fus[r] = dsv41_nax_e8m0_scale_256(*sut);
    }

#pragma clang loop unroll(full)
    for (short f = 0; f < 8; ++f) {
      nax_frag8<T> a;
      nax_frag8<bfloat16_t> bg;
      nax_frag8<bfloat16_t> bu;
#pragma clang loop unroll(full)
      for (short r = 0; r < 2; ++r) {
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          a[4 * r + j] = xs[r][f / 2][4 * (f % 2) + j];
        }
        const vec<bfloat16_t, 4> vg =
            dsv41_nax_dequant_mxfp8_x4(wgs[r][f / 4][f % 4], fgs[r]);
        const vec<bfloat16_t, 4> vu =
            dsv41_nax_dequant_mxfp8_x4(wus[r][f / 4][f % 4], fus[r]);
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          bg[4 * r + j] = vg[j];
          bu[4 * r + j] = vu[j];
        }
      }
      nax_mma<float, T, bfloat16_t, true>(Dg, Du, a, bg, bu);
    }
  }

  threadgroup float Ps[(WK - 1) * 16 * 32];
  if (simd_gid > 0u) {
    threadgroup float *pdst =
        Ps + (simd_gid - 1u) * 512 + int(fm) * 32 + int(coord.x);
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      *reinterpret_cast<threadgroup float4 *>(pdst + i * 256) =
          float4(Dg[i * 4 + 0], Dg[i * 4 + 1], Dg[i * 4 + 2], Dg[i * 4 + 3]);
      *reinterpret_cast<threadgroup float4 *>(pdst + i * 256 + 16) =
          float4(Du[i * 4 + 0], Du[i * 4 + 1], Du[i * 4 + 2], Du[i * 4 + 3]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid > 0u) {
    return;
  }
#pragma clang loop unroll(full)
  for (int s = 0; s < WK - 1; ++s) {
    const threadgroup float *psrc = Ps + s * 512 + int(fm) * 32 + int(coord.x);
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      const float4 pg =
          *reinterpret_cast<const threadgroup float4 *>(psrc + i * 256);
      const float4 pu =
          *reinterpret_cast<const threadgroup float4 *>(psrc + i * 256 + 16);
      Dg[i * 4 + 0] += pg.x;
      Dg[i * 4 + 1] += pg.y;
      Dg[i * 4 + 2] += pg.z;
      Dg[i * 4 + 3] += pg.w;
      Du[i * 4 + 0] += pu.x;
      Du[i * 4 + 1] += pu.y;
      Du[i * 4 + 2] += pu.z;
      Du[i * 4 + 3] += pu.w;
    }
  }

  device T *out_base = out + int64_t(y_row) * H + y_col;
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    const int rr = int(fm) + i * 8;
    if (rr < tile_rows) {
      vec<T, 4> res;
#pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        float gv = float(static_cast<T>(Dg[i * 4 + j]));
        float uv = float(static_cast<T>(Du[i * 4 + j]));
        if (limit > 0.0f) {
          gv = min(gv, limit);
          uv = clamp(uv, -limit, limit);
        }
        const float sig = (gv >= 0.0f)
            ? (1.0f / (1.0f + metal::exp(-gv)))
            : (metal::exp(gv) / (1.0f + metal::exp(gv)));
        res[j] = static_cast<T>((gv * sig) * uv);
      }
      *reinterpret_cast<device vec<T, 4> *>(
          out_base + int64_t(rr) * H + int(coord.x)) = res;
    }
  }
}

template [[host_name("dsv41_mxfp8_swiglu_qmv_nax_bfloat16_t")]]
[[kernel]] void dsv41_mxfp8_swiglu_qmv_nax<bfloat16_t>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    constant float &, uint3, uint);
template [[host_name("dsv41_mxfp8_swiglu_qmv_nax_half")]]
[[kernel]] void dsv41_mxfp8_swiglu_qmv_nax<half>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    constant float &, uint3, uint);

// 0-ULP bit-exact contiguous-partition staged Apple NAX QMV matching MLX
// fp_qmm_t_nax_splitk accumulation order with single kernel and 0 temp buffers.
template <typename T, int WK>
[[kernel, max_total_threads_per_threadgroup(WK * 32)]] void
dsv41_mxfp8_qmv_exact_nax(
    device T *out [[buffer(0)]],
    const device T *x [[buffer(1)]],
    const device uint32_t *w [[buffer(2)]],
    const device uint8_t *scales [[buffer(3)]],
    constant int &M [[buffer(4)]],
    constant int &N [[buffer(5)]],
    constant int &K [[buffer(6)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int BN = 32;
  constexpr int BK = 64;
  constexpr int BK_PAD = 72;

  const int y_col = int(tg_pos.x) * BN;
  const int y_row = int(tg_pos.y) * 16;
  if (y_row >= M || y_col >= N) {
    return;
  }

  const short2 sc = nax_coord();
  const int tile_rows = min(16, M - y_row);
  const int r0 = min(int(sc.y), tile_rows - 1);
  const int r1 = min(int(sc.y) + 8, tile_rows - 1);

  const int k_part = K / WK;
  const int k_start = int(simd_gid) * k_part;
  const int k_end = k_start + k_part;

  const int ks = K >> 5;
  const int ld_r_off = int(lane >> 2);
  const int ld_c16 = int(lane & 3u);
  const device uint8_t *w_base = reinterpret_cast<const device uint8_t *>(w) +
      int64_t(y_col + ld_r_off) * K + ld_c16 * 16;
  const device uint8_t *s_base =
      scales + int64_t(y_col + ld_r_off) * ks + (ld_c16 >> 1);

  const device T *x0 = x + int64_t(y_row + r0) * K + int(sc.x);
  const device T *x1 = x + int64_t(y_row + r1) * K + int(sc.x);

  alignas(16) threadgroup bfloat16_t Ws_all[WK * BN * BK_PAD];
  alignas(16) threadgroup float Ps[(WK > 1) ? ((WK - 1) * 16 * BN) : 1];
  threadgroup bfloat16_t *Ws = Ws_all + simd_gid * (BN * BK_PAD);

  nax_frag8<float> D0 = nax_frag8<float>(0.0f);
  nax_frag8<float> D1 = nax_frag8<float>(0.0f);

  for (int k = k_start; k < k_end; k += BK) {
#pragma clang loop unroll(full)
    for (short b = 0; b < 4; ++b) {
      const int rr = b * 8;
      const uint4 q4 =
          *reinterpret_cast<const device uint4 *>(w_base + rr * int64_t(K) + k);
      const float fsc = dsv41_nax_e8m0_scale_256(
          *(s_base + rr * int64_t(ks) + (k >> 5)));
      const vec<bfloat16_t, 4> d0 = dsv41_nax_dequant_mxfp8_x4(q4.x, fsc);
      const vec<bfloat16_t, 4> d1 = dsv41_nax_dequant_mxfp8_x4(q4.y, fsc);
      const vec<bfloat16_t, 4> d2 = dsv41_nax_dequant_mxfp8_x4(q4.z, fsc);
      const vec<bfloat16_t, 4> d3 = dsv41_nax_dequant_mxfp8_x4(q4.w, fsc);
      threadgroup bfloat16_t *dst =
          Ws + (rr + ld_r_off) * BK_PAD + ld_c16 * 16;
      *reinterpret_cast<threadgroup vec<bfloat16_t, 8> *>(dst) =
          vec<bfloat16_t, 8>(
              d0[0], d0[1], d0[2], d0[3], d1[0], d1[1], d1[2], d1[3]);
      *reinterpret_cast<threadgroup vec<bfloat16_t, 8> *>(dst + 8) =
          vec<bfloat16_t, 8>(
              d2[0], d2[1], d2[2], d2[3], d3[0], d3[1], d3[2], d3[3]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const threadgroup bfloat16_t *ws_lane =
        Ws + int(sc.y) * BK_PAD + int(sc.x);
#pragma clang loop unroll(full)
    for (short s = 0; s < 4; ++s) {
      const vec<T, 4> a0 =
          *reinterpret_cast<const device vec<T, 4> *>(x0 + k + s * 16);
      const vec<T, 4> a1 =
          *reinterpret_cast<const device vec<T, 4> *>(x1 + k + s * 16);
      const threadgroup bfloat16_t *p0 = ws_lane + s * 16;
      const threadgroup bfloat16_t *p1 = p0 + 16 * BK_PAD;
      const vec<bfloat16_t, 4> u00 =
          *reinterpret_cast<const threadgroup vec<bfloat16_t, 4> *>(p0);
      const vec<bfloat16_t, 4> u01 =
          *reinterpret_cast<const threadgroup vec<bfloat16_t, 4> *>(
              p0 + 8 * BK_PAD);
      const vec<bfloat16_t, 4> u10 =
          *reinterpret_cast<const threadgroup vec<bfloat16_t, 4> *>(p1);
      const vec<bfloat16_t, 4> u11 =
          *reinterpret_cast<const threadgroup vec<bfloat16_t, 4> *>(
              p1 + 8 * BK_PAD);
      nax_frag8<T> A;
      nax_frag8<bfloat16_t> B0;
      nax_frag8<bfloat16_t> B1;
#pragma clang loop unroll(full)
      for (short c = 0; c < 4; ++c) {
        A[c] = a0[c];
        A[4 + c] = a1[c];
        B0[c] = u00[c];
        B0[4 + c] = u01[c];
        B1[c] = u10[c];
        B1[4 + c] = u11[c];
      }
      nax_mma<float, T, bfloat16_t, true>(D0, D1, A, B0, B1);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (WK > 1) {
    if (simd_gid > 0u) {
      threadgroup float *pdst =
          Ps + (simd_gid - 1u) * (16 * BN) + int(sc.y) * BN + int(sc.x);
#pragma clang loop unroll(full)
      for (short i = 0; i < 2; ++i) {
        *reinterpret_cast<threadgroup float4 *>(pdst + i * (8 * BN)) =
            float4(D0[i * 4 + 0], D0[i * 4 + 1], D0[i * 4 + 2], D0[i * 4 + 3]);
        *reinterpret_cast<threadgroup float4 *>(pdst + i * (8 * BN) + 16) =
            float4(D1[i * 4 + 0], D1[i * 4 + 1], D1[i * 4 + 2], D1[i * 4 + 3]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid > 0u) {
      return;
    }
  }

  float4 acc0[2];
  float4 acc1[2];
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    acc0[i] =
        float4(D0[i * 4 + 0], D0[i * 4 + 1], D0[i * 4 + 2], D0[i * 4 + 3]);
    acc1[i] =
        float4(D1[i * 4 + 0], D1[i * 4 + 1], D1[i * 4 + 2], D1[i * 4 + 3]);
  }
#pragma clang loop unroll(full)
  for (int s = 0; s < WK - 1; ++s) {
    const threadgroup float *psrc =
        Ps + s * (16 * BN) + int(sc.y) * BN + int(sc.x);
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      acc0[i] += *reinterpret_cast<const threadgroup float4 *>(psrc + i * (8 * BN));
      acc1[i] += *reinterpret_cast<const threadgroup float4 *>(
          psrc + i * (8 * BN) + 16);
    }
  }

  device T *out_base = out + int64_t(y_row) * N + y_col;
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    const int rr = int(sc.y) + i * 8;
    if (rr < tile_rows) {
      device T *row_p = out_base + int64_t(rr) * N + int(sc.x);
      *reinterpret_cast<device vec<T, 4> *>(row_p) = vec<T, 4>(
          static_cast<T>(acc0[i].x),
          static_cast<T>(acc0[i].y),
          static_cast<T>(acc0[i].z),
          static_cast<T>(acc0[i].w));
      *reinterpret_cast<device vec<T, 4> *>(row_p + 16) = vec<T, 4>(
          static_cast<T>(acc1[i].x),
          static_cast<T>(acc1[i].y),
          static_cast<T>(acc1[i].z),
          static_cast<T>(acc1[i].w));
    }
  }
}

template [[host_name("dsv41_mxfp8_qmv_exact_nax_wk1_bfloat16_t")]]
[[kernel]] void dsv41_mxfp8_qmv_exact_nax<bfloat16_t, 1>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    uint3, uint, uint);
template [[host_name("dsv41_mxfp8_qmv_exact_nax_wk2_bfloat16_t")]]
[[kernel]] void dsv41_mxfp8_qmv_exact_nax<bfloat16_t, 2>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    uint3, uint, uint);
template [[host_name("dsv41_mxfp8_qmv_exact_nax_wk4_bfloat16_t")]]
[[kernel]] void dsv41_mxfp8_qmv_exact_nax<bfloat16_t, 4>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    uint3, uint, uint);
template [[host_name("dsv41_mxfp8_qmv_exact_nax_wk1_half")]]
[[kernel]] void dsv41_mxfp8_qmv_exact_nax<half, 1>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    uint3, uint, uint);
template [[host_name("dsv41_mxfp8_qmv_exact_nax_wk2_half")]]
[[kernel]] void dsv41_mxfp8_qmv_exact_nax<half, 2>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    uint3, uint, uint);
template [[host_name("dsv41_mxfp8_qmv_exact_nax_wk4_half")]]
[[kernel]] void dsv41_mxfp8_qmv_exact_nax<half, 4>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    uint3, uint, uint);

// 0-ULP bit-exact fused Gate+Up SwiGLU NAX QMV matching MLX fp_qmm_t_nax_splitk
// + dsv41_swiglu_split in a single kernel with 0 temp buffers.
template <typename T, int WK>
[[kernel, max_total_threads_per_threadgroup(WK * 32)]] void
dsv41_mxfp8_swiglu_qmv_exact_nax(
    device T *out [[buffer(0)]],
    const device T *x [[buffer(1)]],
    const device uint32_t *w [[buffer(2)]],
    const device uint8_t *scales [[buffer(3)]],
    constant int &M [[buffer(4)]],
    constant int &H [[buffer(5)]],
    constant int &K [[buffer(6)]],
    constant float &limit [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int HN = 16;
  constexpr int BN = 32;
  constexpr int BK = 64;
  constexpr int BK_PAD = 72;

  const int y_col = int(tg_pos.x) * HN;
  const int y_row = int(tg_pos.y) * 16;
  if (y_row >= M || y_col >= H) {
    return;
  }

  const short2 sc = nax_coord();
  const int tile_rows = min(16, M - y_row);
  const int r0 = min(int(sc.y), tile_rows - 1);
  const int r1 = min(int(sc.y) + 8, tile_rows - 1);

  const int k_part = K / WK;
  const int k_start = int(simd_gid) * k_part;
  const int k_end = k_start + k_part;

  const int ks = K >> 5;
  const int ld_r_off = int(lane >> 2);
  const int ld_c16 = int(lane & 3u);
  const device uint8_t *wg_base = reinterpret_cast<const device uint8_t *>(w) +
      int64_t(y_col + ld_r_off) * K + ld_c16 * 16;
  const device uint8_t *sg_base =
      scales + int64_t(y_col + ld_r_off) * ks + (ld_c16 >> 1);
  const device uint8_t *wu_base = reinterpret_cast<const device uint8_t *>(w) +
      int64_t(H + y_col + ld_r_off) * K + ld_c16 * 16;
  const device uint8_t *su_base =
      scales + int64_t(H + y_col + ld_r_off) * ks + (ld_c16 >> 1);

  const device T *x0 = x + int64_t(y_row + r0) * K + int(sc.x);
  const device T *x1 = x + int64_t(y_row + r1) * K + int(sc.x);

  alignas(16) threadgroup bfloat16_t Ws_all[WK * BN * BK_PAD];
  alignas(16) threadgroup float Ps[(WK > 1) ? ((WK - 1) * 16 * BN) : 1];
  threadgroup bfloat16_t *Ws = Ws_all + simd_gid * (BN * BK_PAD);

  nax_frag8<float> Dg = nax_frag8<float>(0.0f);
  nax_frag8<float> Du = nax_frag8<float>(0.0f);

  for (int k = k_start; k < k_end; k += BK) {
#pragma clang loop unroll(full)
    for (short b = 0; b < 2; ++b) {
      const int rr = b * 8;
      const uint4 q4g =
          *reinterpret_cast<const device uint4 *>(wg_base + rr * int64_t(K) + k);
      const float fscg = dsv41_nax_e8m0_scale_256(
          *(sg_base + rr * int64_t(ks) + (k >> 5)));
      const vec<bfloat16_t, 4> dg0 = dsv41_nax_dequant_mxfp8_x4(q4g.x, fscg);
      const vec<bfloat16_t, 4> dg1 = dsv41_nax_dequant_mxfp8_x4(q4g.y, fscg);
      const vec<bfloat16_t, 4> dg2 = dsv41_nax_dequant_mxfp8_x4(q4g.z, fscg);
      const vec<bfloat16_t, 4> dg3 = dsv41_nax_dequant_mxfp8_x4(q4g.w, fscg);
      threadgroup bfloat16_t *dst_g =
          Ws + (rr + ld_r_off) * BK_PAD + ld_c16 * 16;
      *reinterpret_cast<threadgroup vec<bfloat16_t, 8> *>(dst_g) =
          vec<bfloat16_t, 8>(
              dg0[0], dg0[1], dg0[2], dg0[3], dg1[0], dg1[1], dg1[2], dg1[3]);
      *reinterpret_cast<threadgroup vec<bfloat16_t, 8> *>(dst_g + 8) =
          vec<bfloat16_t, 8>(
              dg2[0], dg2[1], dg2[2], dg2[3], dg3[0], dg3[1], dg3[2], dg3[3]);

      const uint4 q4u =
          *reinterpret_cast<const device uint4 *>(wu_base + rr * int64_t(K) + k);
      const float fscu = dsv41_nax_e8m0_scale_256(
          *(su_base + rr * int64_t(ks) + (k >> 5)));
      const vec<bfloat16_t, 4> du0 = dsv41_nax_dequant_mxfp8_x4(q4u.x, fscu);
      const vec<bfloat16_t, 4> du1 = dsv41_nax_dequant_mxfp8_x4(q4u.y, fscu);
      const vec<bfloat16_t, 4> du2 = dsv41_nax_dequant_mxfp8_x4(q4u.z, fscu);
      const vec<bfloat16_t, 4> du3 = dsv41_nax_dequant_mxfp8_x4(q4u.w, fscu);
      threadgroup bfloat16_t *dst_u =
          Ws + (16 + rr + ld_r_off) * BK_PAD + ld_c16 * 16;
      *reinterpret_cast<threadgroup vec<bfloat16_t, 8> *>(dst_u) =
          vec<bfloat16_t, 8>(
              du0[0], du0[1], du0[2], du0[3], du1[0], du1[1], du1[2], du1[3]);
      *reinterpret_cast<threadgroup vec<bfloat16_t, 8> *>(dst_u + 8) =
          vec<bfloat16_t, 8>(
              du2[0], du2[1], du2[2], du2[3], du3[0], du3[1], du3[2], du3[3]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const threadgroup bfloat16_t *ws_lane =
        Ws + int(sc.y) * BK_PAD + int(sc.x);
#pragma clang loop unroll(full)
    for (short s = 0; s < 4; ++s) {
      const vec<T, 4> a0 =
          *reinterpret_cast<const device vec<T, 4> *>(x0 + k + s * 16);
      const vec<T, 4> a1 =
          *reinterpret_cast<const device vec<T, 4> *>(x1 + k + s * 16);
      const threadgroup bfloat16_t *p0 = ws_lane + s * 16;
      const threadgroup bfloat16_t *p1 = p0 + 16 * BK_PAD;
      const vec<bfloat16_t, 4> u00 =
          *reinterpret_cast<const threadgroup vec<bfloat16_t, 4> *>(p0);
      const vec<bfloat16_t, 4> u01 =
          *reinterpret_cast<const threadgroup vec<bfloat16_t, 4> *>(
              p0 + 8 * BK_PAD);
      const vec<bfloat16_t, 4> u10 =
          *reinterpret_cast<const threadgroup vec<bfloat16_t, 4> *>(p1);
      const vec<bfloat16_t, 4> u11 =
          *reinterpret_cast<const threadgroup vec<bfloat16_t, 4> *>(
              p1 + 8 * BK_PAD);
      nax_frag8<T> A;
      nax_frag8<bfloat16_t> Bg;
      nax_frag8<bfloat16_t> Bu;
#pragma clang loop unroll(full)
      for (short c = 0; c < 4; ++c) {
        A[c] = a0[c];
        A[4 + c] = a1[c];
        Bg[c] = u00[c];
        Bg[4 + c] = u01[c];
        Bu[c] = u10[c];
        Bu[4 + c] = u11[c];
      }
      nax_mma<float, T, bfloat16_t, true>(Dg, Du, A, Bg, Bu);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (WK > 1) {
    if (simd_gid > 0u) {
      threadgroup float *pdst =
          Ps + (simd_gid - 1u) * (16 * BN) + int(sc.y) * BN + int(sc.x);
#pragma clang loop unroll(full)
      for (short i = 0; i < 2; ++i) {
        *reinterpret_cast<threadgroup float4 *>(pdst + i * (8 * BN)) =
            float4(Dg[i * 4 + 0], Dg[i * 4 + 1], Dg[i * 4 + 2], Dg[i * 4 + 3]);
        *reinterpret_cast<threadgroup float4 *>(pdst + i * (8 * BN) + 16) =
            float4(Du[i * 4 + 0], Du[i * 4 + 1], Du[i * 4 + 2], Du[i * 4 + 3]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid > 0u) {
      return;
    }
  }

  float4 acc_g[2];
  float4 acc_u[2];
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    acc_g[i] =
        float4(Dg[i * 4 + 0], Dg[i * 4 + 1], Dg[i * 4 + 2], Dg[i * 4 + 3]);
    acc_u[i] =
        float4(Du[i * 4 + 0], Du[i * 4 + 1], Du[i * 4 + 2], Du[i * 4 + 3]);
  }
#pragma clang loop unroll(full)
  for (int s = 0; s < WK - 1; ++s) {
    const threadgroup float *psrc =
        Ps + s * (16 * BN) + int(sc.y) * BN + int(sc.x);
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      acc_g[i] +=
          *reinterpret_cast<const threadgroup float4 *>(psrc + i * (8 * BN));
      acc_u[i] += *reinterpret_cast<const threadgroup float4 *>(
          psrc + i * (8 * BN) + 16);
    }
  }

  device T *out_base = out + int64_t(y_row) * H + y_col;
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    const int rr = int(sc.y) + i * 8;
    if (rr < tile_rows) {
      vec<T, 4> res;
#pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        float gv = float(static_cast<T>(acc_g[i][j]));
        float uv = float(static_cast<T>(acc_u[i][j]));
        if (limit > 0.0f) {
          gv = min(gv, limit);
          uv = clamp(uv, -limit, limit);
        }
        const float sig = (gv >= 0.0f)
            ? (1.0f / (1.0f + metal::exp(-gv)))
            : (metal::exp(gv) / (1.0f + metal::exp(gv)));
        res[j] = static_cast<T>((gv * sig) * uv);
      }
      *reinterpret_cast<device vec<T, 4> *>(
          out_base + int64_t(rr) * H + int(sc.x)) = res;
    }
  }
}

template [[host_name("dsv41_mxfp8_swiglu_qmv_exact_nax_wk1_bfloat16_t")]]
[[kernel]] void dsv41_mxfp8_swiglu_qmv_exact_nax<bfloat16_t, 1>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    constant float &, uint3, uint, uint);
template [[host_name("dsv41_mxfp8_swiglu_qmv_exact_nax_wk2_bfloat16_t")]]
[[kernel]] void dsv41_mxfp8_swiglu_qmv_exact_nax<bfloat16_t, 2>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    constant float &, uint3, uint, uint);
template [[host_name("dsv41_mxfp8_swiglu_qmv_exact_nax_wk4_bfloat16_t")]]
[[kernel]] void dsv41_mxfp8_swiglu_qmv_exact_nax<bfloat16_t, 4>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    constant float &, uint3, uint, uint);
template [[host_name("dsv41_mxfp8_swiglu_qmv_exact_nax_wk1_half")]]
[[kernel]] void dsv41_mxfp8_swiglu_qmv_exact_nax<half, 1>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    constant float &, uint3, uint, uint);
template [[host_name("dsv41_mxfp8_swiglu_qmv_exact_nax_wk2_half")]]
[[kernel]] void dsv41_mxfp8_swiglu_qmv_exact_nax<half, 2>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    constant float &, uint3, uint, uint);
template [[host_name("dsv41_mxfp8_swiglu_qmv_exact_nax_wk4_half")]]
[[kernel]] void dsv41_mxfp8_swiglu_qmv_exact_nax<half, 4>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, constant int &, constant int &, constant int &,
    constant float &, uint3, uint, uint);
