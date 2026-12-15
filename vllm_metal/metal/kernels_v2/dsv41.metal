// SPDX-License-Identifier: Apache-2.0
// Quantized paged attention & cache-write kernels for DeepSeek-V4.1:
//   - Window cache: MXFP8 E4M3 (512 bytes) + 16 UE8M0 scales = 528 B/slot
//   - Full cache: compress_kv FP4 E2M1 + E4M3 (288 B) + index_k FP4 + UE8M0 (68 B) = 356 B/entry
//   - Indexer scoring & Sparse MLA attention with attn_sink in log2 online softmax.

#include "utils.metal"
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

constant float kLog2E = 1.4426950408889634f;

// Decode OCP E4M3 (exponent bias 7) * UE8M0 scale_bits (127 => scale 1.0f).
inline float dsv41_decode_fp8_ue8m0(uint8_t bits, uint8_t scale_bits) {
  uint16_t v = bits & 127u;
  uint16_t sign_bit = uint16_t((bits >> 7) & 1u) << 15;
  uint16_t u = (v << 7) | (((v + 1u) >> 7) << 14) | sign_bit;
  float f = float(as_type<half>(u)) * 256.0f;
  uint32_t s_out = (scale_bits == 0u)
      ? 0x00400000u
      : (scale_bits == 0xFFu ? 0x7FC00000u : (uint32_t(scale_bits) << 23));
  return f * as_type<float>(s_out);
}

inline float dsv41_decode_ue8m0(uint8_t scale_bits) {
  uint32_t s_out = (scale_bits == 0u)
      ? 0x00400000u
      : (scale_bits == 0xFFu ? 0x7FC00000u : (uint32_t(scale_bits) << 23));
  return as_type<float>(s_out);
}

// Encode float32 to OCP E4M3fn (max 448.0f, round-to-nearest-even, no NaN).
inline uint8_t dsv41_encode_fp8_e4m3(float x) {
  uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
  float ay = min(fabs(x), 448.0f);
  if (ay < 0.015625f) {
    uint32_t m = uint32_t(rint(ay * 512.0f));
    return sign | uint8_t(m);
  }
  uint32_t fbits = as_type<uint32_t>(ay);
  int fexp = int((fbits >> 23) & 0xFFu) - 127 + 7;
  uint32_t mant = fbits & 0x7FFFFFu;
  uint32_t lsb = (mant >> 20) & 1u;
  uint32_t mant3 = (mant + 0x7FFFFu + lsb) >> 20;
  if (mant3 >= 8u) {
    mant3 = 0u;
    fexp += 1;
  }
  if (fexp > 15 || (fexp == 15 && mant3 > 6u)) {
    fexp = 15;
    mant3 = 6u;
  }
  return sign | uint8_t((uint32_t(fexp) << 3) | mant3);
}

// Exact FP4 E2M1 nibble matching DeepSeek-V4.1 round-to-even thresholds.
inline uint8_t dsv41_encode_fp4_nibble(float v) {
  uint8_t sign = (v < 0.0f) ? 0x8u : 0x0u;
  float mag = fabs(v);
  uint8_t idx = 0u;
  if (mag > 0.25f) idx++;
  if (mag >= 0.75f) idx++;
  if (mag > 1.25f) idx++;
  if (mag >= 1.75f) idx++;
  if (mag > 2.5f) idx++;
  if (mag >= 3.5f) idx++;
  if (mag > 5.0f) idx++;
  return sign | idx;
}

inline float dsv41_decode_fp4_nibble(uint8_t nibble) {
  constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  float mag = lut[nibble & 0x7u];
  return (nibble & 0x8u) ? -mag : mag;
}

inline float dsv41_quant_fp4_unit(float v) {
  return dsv41_decode_fp4_nibble(dsv41_encode_fp4_nibble(v));
}

// ---------------------------------------------------------------------------
// 1. Window KV write (MXFP8 E4M3 + UE8M0, 528 B/slot)
// ---------------------------------------------------------------------------

template <typename T>
[[kernel]] void dsv41_write_window_cache(
    device uint8_t *window_cache [[buffer(0)]],
    const device T *kv [[buffer(1)]],
    const device int *slot_mapping [[buffer(2)]],
    constant int &block_size [[buffer(3)]],
    constant int64_t &block_stride [[buffer(4)]],
    constant int64_t &slot_stride [[buffer(5)]],
    uint tid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int tok = int(tid);
  const int slot = slot_mapping[tok];
  if (slot < 0) {
    return;
  }
  const int64_t b = int64_t(slot) / block_size;
  const int64_t s = int64_t(slot) % block_size;
  device uint8_t *dst = window_cache + b * block_stride + s * slot_stride;

  const uint dim = sg * 32u + lane;
  const float val = float(kv[int64_t(tok) * 512 + dim]);
  const float amax = max(simd_max(fabs(val)), 1e-4f);
  const int exp = int(ceil(log2(amax / 448.0f)));
  const int sb = clamp(exp + 127, 1, 254);
  const float inv_scale = as_type<float>(uint32_t(254 - sb) << 23);
  dst[dim] = dsv41_encode_fp8_e4m3(val * inv_scale);
  if (lane == 0u) {
    dst[512u + sg] = uint8_t(sb);
  }
}

template [[host_name("dsv41_write_window_cache_bfloat16_t")]]
[[kernel]] void dsv41_write_window_cache<bfloat16_t>(
    device uint8_t *, const device bfloat16_t *, const device int *,
    constant int &, constant int64_t &, constant int64_t &, uint, uint, uint);
template [[host_name("dsv41_write_window_cache_half")]]
[[kernel]] void dsv41_write_window_cache<half>(
    device uint8_t *, const device half *, const device int *,
    constant int &, constant int64_t &, constant int64_t &, uint, uint, uint);

// ---------------------------------------------------------------------------
// 2. Full compressed + index KV write (FP4+E4M3 288 B + FP4+UE8M0 68 B = 356 B)
// ---------------------------------------------------------------------------

template <typename T>
[[kernel]] void dsv41_write_full_cache(
    device uint8_t *full_cache [[buffer(0)]],
    const device T *compress_kv [[buffer(1)]],
    const device T *index_k [[buffer(2)]],
    const device int *entry_slots [[buffer(3)]],
    constant int &entries_per_block [[buffer(4)]],
    constant int64_t &block_stride [[buffer(5)]],
    uint m_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int slot = entry_slots[m_id];
  if (slot < 0) {
    return;
  }
  const int64_t b = int64_t(slot) / entries_per_block;
  const int64_t e = int64_t(slot) % entries_per_block;
  device uint8_t *dst = full_cache + b * block_stride + e * 356;

  // compress_kv: 256 threads handle pair (2*tid, 2*tid+1); 8 threads = 16 elements.
  {
    const device T *ck = compress_kv + int64_t(m_id) * 512;
    const float x0 = float(ck[2u * tid]);
    const float x1 = float(ck[2u * tid + 1u]);
    float mval = max(fabs(x0), fabs(x1));
    mval = max(mval, simd_shuffle_xor(mval, 4u));
    mval = max(mval, simd_shuffle_xor(mval, 2u));
    mval = max(mval, simd_shuffle_xor(mval, 1u));
    const float amax = max(mval, 6.0f * 0.001953125f);  // 6.0 * 2^-9
    const uint8_t sb = dsv41_encode_fp8_e4m3(amax / 6.0f);
    const float scale = dsv41_decode_fp8_ue8m0(sb, 127u);
    const float inv_s = 1.0f / scale;
    const uint8_t q0 = dsv41_encode_fp4_nibble(clamp(x0 * inv_s, -6.0f, 6.0f));
    const uint8_t q1 = dsv41_encode_fp4_nibble(clamp(x1 * inv_s, -6.0f, 6.0f));
    dst[tid] = q0 | (q1 << 4);
    if ((tid & 7u) == 0u) {
      dst[256u + (tid >> 3)] = sb;
    }
  }

  // index_k: first 64 threads handle pair (2*tid, 2*tid+1); 16 threads = 32 elements.
  if (tid < 64u) {
    const device T *ik = index_k + int64_t(m_id) * 128;
    const float k0 = float(ik[2u * tid]);
    const float k1 = float(ik[2u * tid + 1u]);
    float mval = max(fabs(k0), fabs(k1));
    mval = max(mval, simd_shuffle_xor(mval, 8u));
    mval = max(mval, simd_shuffle_xor(mval, 4u));
    mval = max(mval, simd_shuffle_xor(mval, 2u));
    mval = max(mval, simd_shuffle_xor(mval, 1u));
    const float floor_v = 6.0f * as_type<float>(0x00800000u);  // 6.0 * 2^-126
    const float amax = max(mval, floor_v);
    const int exp = int(ceil(log2(amax / 6.0f)));
    const int sb = clamp(exp + 127, 1, 254);
    const float inv_s = as_type<float>(uint32_t(254 - sb) << 23);
    const uint8_t q0 = dsv41_encode_fp4_nibble(clamp(k0 * inv_s, -6.0f, 6.0f));
    const uint8_t q1 = dsv41_encode_fp4_nibble(clamp(k1 * inv_s, -6.0f, 6.0f));
    dst[288u + tid] = q0 | (q1 << 4);
    if ((tid & 15u) == 0u) {
      dst[352u + (tid >> 4)] = uint8_t(sb);
    }
  }
}

template [[host_name("dsv41_write_full_cache_bfloat16_t")]]
[[kernel]] void dsv41_write_full_cache<bfloat16_t>(
    device uint8_t *, const device bfloat16_t *, const device bfloat16_t *,
    const device int *, constant int &, constant int64_t &, uint, uint);
template [[host_name("dsv41_write_full_cache_half")]]
[[kernel]] void dsv41_write_full_cache<half>(
    device uint8_t *, const device half *, const device half *,
    const device int *, constant int &, constant int64_t &, uint, uint);
template [[host_name("dsv41_write_full_cache_float")]]
[[kernel]] void dsv41_write_full_cache<float>(
    device uint8_t *, const device float *, const device float *,
    const device int *, constant int &, constant int64_t &, uint, uint);

// ---------------------------------------------------------------------------
// 3. Paged Indexer Scoring (FP4 Q vs Paged FP4 index_k, 32 heads = 32 lanes)
// ---------------------------------------------------------------------------

template <typename T>
[[kernel]] void dsv41_paged_indexer_scores(
    device float *out_scores [[buffer(0)]],
    const device T *q [[buffer(1)]],
    const device float *weights [[buffer(2)]],
    const device uint8_t *full_cache [[buffer(3)]],
    const device int *block_tables [[buffer(4)]],
    const device int *req_ids_per_tok [[buffer(5)]],
    const device int *query_pos [[buffer(6)]],
    constant int &max_blocks [[buffer(7)]],
    constant int &ratio [[buffer(8)]],
    constant int &entries_per_block [[buffer(9)]],
    constant int &max_entries [[buffer(10)]],
    constant int64_t &full_block_stride [[buffer(11)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int t = int(tg_pos.y);
  const int base_e = int(tg_pos.x) * 64;
  if (base_e >= max_entries) {
    return;
  }

  const int vis = (query_pos[t] + 1) / ratio;
  if (base_e >= vis) {
    if (int(tid) < 64 && base_e + int(tid) < max_entries) {
      out_scores[int64_t(t) * max_entries + base_e + int(tid)] = -INFINITY;
    }
    return;
  }

  threadgroup float sh_q[32][132];
  threadgroup float sh_k[8][132];

  // Quantize q[t, 0..31, 0..127] to FP4 across 8 simdgroups x 16 steps = 128 blocks.
  const float q_floor = 6.0f * as_type<float>(0x00800000u);
  const device T *qt = q + int64_t(t) * 32 * 128;
  for (int step = 0; step < 16; ++step) {
    const int blk = int(sg) * 16 + step;
    const int h = blk >> 2;
    const int g32 = blk & 3;
    const float v = float(qt[h * 128 + g32 * 32 + int(lane)]);
    const float amax = max(simd_max(fabs(v)), q_floor);
    const int exp = int(ceil(log2(amax / 6.0f)));
    const int sb = clamp(exp + 127, 1, 254);
    const float inv_s = as_type<float>(uint32_t(254 - sb) << 23);
    const float scale = as_type<float>(uint32_t(sb) << 23);
    sh_q[h][g32 * 32 + int(lane)] =
        dsv41_quant_fp4_unit(clamp(v * inv_s, -6.0f, 6.0f)) * scale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int req = req_ids_per_tok[t];
  const device int *bt_row = block_tables + int64_t(req) * max_blocks;
  const float w_h = weights[t * 32 + int(lane)];

  for (int w = 0; w < 8; ++w) {
    const int e = base_e + w * 8 + int(sg);
    if (e >= max_entries) {
      continue;
    }
    if (e >= vis) {
      if (lane == 0u) {
        out_scores[int64_t(t) * max_entries + e] = -INFINITY;
      }
      continue;
    }
    const int blk_idx = e / entries_per_block;
    const int e_slot = e % entries_per_block;
    const int p_blk = bt_row[blk_idx];
    const device uint8_t *ik_ptr =
        full_cache + int64_t(p_blk) * full_block_stride + int64_t(e_slot) * 356 + 288;

    const float s0 = dsv41_decode_ue8m0(ik_ptr[64u + (lane >> 4)]);
    const float s1 = dsv41_decode_ue8m0(ik_ptr[66u + (lane >> 4)]);
    const uint8_t b0 = ik_ptr[lane];
    const uint8_t b1 = ik_ptr[32u + lane];
    sh_k[sg][2u * lane] = dsv41_decode_fp4_nibble(b0 & 0xFu) * s0;
    sh_k[sg][2u * lane + 1u] = dsv41_decode_fp4_nibble(b0 >> 4) * s0;
    sh_k[sg][64u + 2u * lane] = dsv41_decode_fp4_nibble(b1 & 0xFu) * s1;
    sh_k[sg][64u + 2u * lane + 1u] = dsv41_decode_fp4_nibble(b1 >> 4) * s1;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float dot = 0.0f;
#pragma unroll
    for (int d = 0; d < 128; d += 4) {
      const float4 qv = *reinterpret_cast<const threadgroup float4 *>(&sh_q[lane][d]);
      const float4 kv = *reinterpret_cast<const threadgroup float4 *>(&sh_k[sg][d]);
      dot += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
    }
    const float weighted = max(dot, 0.0f) * w_h;
    const float total = simd_sum(weighted);
    if (lane == 0u) {
      out_scores[int64_t(t) * max_entries + e] = total;
    }
  }
}

template [[host_name("dsv41_paged_indexer_scores_bfloat16_t")]]
[[kernel]] void dsv41_paged_indexer_scores<bfloat16_t>(
    device float *, const device bfloat16_t *, const device float *,
    const device uint8_t *, const device int *, const device int *,
    const device int *, constant int &, constant int &, constant int &,
    constant int &, constant int64_t &, uint3, uint, uint, uint);
template [[host_name("dsv41_paged_indexer_scores_half")]]
[[kernel]] void dsv41_paged_indexer_scores<half>(
    device float *, const device half *, const device float *,
    const device uint8_t *, const device int *, const device int *,
    const device int *, constant int &, constant int &, constant int &,
    constant int &, constant int64_t &, uint3, uint, uint, uint);

// ---------------------------------------------------------------------------
// 4. Paged Sparse MLA (MXFP8 Window + FP4 Compressed KV + attn_sink)
// ---------------------------------------------------------------------------

template <typename T, int HEADS_PER_TG>
[[kernel, max_total_threads_per_threadgroup(256)]] void dsv41_paged_sparse_mla(
    device T *out [[buffer(0)]],
    const device T *q [[buffer(1)]],
    const device float *sinks [[buffer(2)]],
    const device uint8_t *window_cache [[buffer(3)]],
    const device int *win_block_tables [[buffer(4)]],
    const device uint8_t *full_cache [[buffer(5)]],
    const device int *full_block_tables [[buffer(6)]],
    const device int *topk_indices [[buffer(7)]],
    const device int *req_ids_per_tok [[buffer(8)]],
    const device int *query_pos [[buffer(9)]],
    constant int &num_heads [[buffer(10)]],
    constant int &win_max_blocks [[buffer(11)]],
    constant int &win_block_size [[buffer(12)]],
    constant int64_t &win_block_stride [[buffer(13)]],
    constant int64_t &win_slot_stride [[buffer(14)]],
    constant int &sliding_window [[buffer(15)]],
    constant int &full_max_blocks [[buffer(16)]],
    constant int &full_entries_per_block [[buffer(17)]],
    constant int64_t &full_block_stride [[buffer(18)]],
    constant int &k_top [[buffer(19)]],
    constant float &scale [[buffer(20)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int BN = 8;
  constexpr int DIM_PER_LANE = 16;  // 512 / 32

  const int tok = int(tg_pos.y);
  const int head_base = int(tg_pos.x) * HEADS_PER_TG;
  if (head_base >= num_heads) {
    return;
  }

  float q_loc[HEADS_PER_TG * DIM_PER_LANE];
  float v_loc[HEADS_PER_TG * DIM_PER_LANE];
  float m_loc[HEADS_PER_TG];
  float l_loc[HEADS_PER_TG];

#pragma unroll
  for (int h = 0; h < HEADS_PER_TG; ++h) {
    const int head_idx = head_base + h;
    const device T *qp = q + (int64_t(tok) * num_heads + head_idx) * 512 + lane * DIM_PER_LANE;
#pragma unroll
    for (int j = 0; j < DIM_PER_LANE; ++j) {
      q_loc[h * DIM_PER_LANE + j] = float(qp[j]);
      v_loc[h * DIM_PER_LANE + j] = 0.0f;
    }
    m_loc[h] = -INFINITY;
    l_loc[h] = 0.0f;
  }

  const int req = req_ids_per_tok[tok];
  const int pos = query_pos[tok];
  const int w_start = max(0, pos - sliding_window + 1);
  const int w_len = max(0, pos - w_start + 1);
  const float score_scale = scale * kLog2E;

  // Phase 1: MXFP8 window KV (one uint4 + 1 scale byte per lane).
  const device int *win_bt = win_block_tables + int64_t(req) * win_max_blocks;
  for (int w = int(sg); w < w_len; w += BN) {
    const int abs_p = w_start + w;
    const int p_blk = win_bt[abs_p / win_block_size];
    const int slot = abs_p % win_block_size;
    const device uint8_t *slot_ptr =
        window_cache + int64_t(p_blk) * win_block_stride + int64_t(slot) * win_slot_stride;

    const uint4 raw = uint4(
        *reinterpret_cast<const device packed_uint4 *>(slot_ptr + lane * 16u));
    const uint8_t sb = slot_ptr[512u + (lane >> 1)];
    uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    float k_loc[DIM_PER_LANE];
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      uint32_t wv = words[wi];
      k_loc[wi * 4 + 0] = dsv41_decode_fp8_ue8m0(uint8_t(wv & 0xFFu), sb);
      k_loc[wi * 4 + 1] = dsv41_decode_fp8_ue8m0(uint8_t((wv >> 8) & 0xFFu), sb);
      k_loc[wi * 4 + 2] = dsv41_decode_fp8_ue8m0(uint8_t((wv >> 16) & 0xFFu), sb);
      k_loc[wi * 4 + 3] = dsv41_decode_fp8_ue8m0(uint8_t((wv >> 24) & 0xFFu), sb);
    }

#pragma unroll
    for (int h = 0; h < HEADS_PER_TG; ++h) {
      float partial = 0.0f;
#pragma unroll
      for (int j = 0; j < DIM_PER_LANE; ++j) {
        partial += q_loc[h * DIM_PER_LANE + j] * k_loc[j];
      }
      const float s = simd_sum(partial) * score_scale;
      const float new_m = max(m_loc[h], s);
      const float fac = (m_loc[h] == -INFINITY) ? 0.0f : fast::exp2(m_loc[h] - new_m);
      const float es = fast::exp2(s - new_m);
      m_loc[h] = new_m;
      l_loc[h] = l_loc[h] * fac + es;
#pragma unroll
      for (int j = 0; j < DIM_PER_LANE; ++j) {
        v_loc[h * DIM_PER_LANE + j] = v_loc[h * DIM_PER_LANE + j] * fac + es * k_loc[j];
      }
    }
  }

  // Phase 2: FP4 compressed sparse top-k entries (one uint2 + 1 E4M3 scale byte per lane).
  if (k_top > 0) {
    const device int *full_bt = full_block_tables + int64_t(req) * full_max_blocks;
    const device int *tk_row = topk_indices + int64_t(tok) * k_top;
    for (int ki = int(sg); ki < k_top; ki += BN) {
      const int entry = tk_row[ki];
      if (entry < 0) {
        continue;
      }
      const int p_blk = full_bt[entry / full_entries_per_block];
      const int e_slot = entry % full_entries_per_block;
      const device uint8_t *entry_ptr =
          full_cache + int64_t(p_blk) * full_block_stride + int64_t(e_slot) * 356;

      const uint2 raw = uint2(
          *reinterpret_cast<const device packed_uint2 *>(entry_ptr + lane * 8u));
      const float s_val = dsv41_decode_fp8_ue8m0(entry_ptr[256u + lane], 127u);
      uint32_t words[2] = {raw.x, raw.y};
      float k_loc[DIM_PER_LANE];
#pragma unroll
      for (int wi = 0; wi < 2; ++wi) {
        uint32_t wv = words[wi];
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
          uint8_t byte_v = uint8_t((wv >> (bi * 8)) & 0xFFu);
          k_loc[wi * 8 + bi * 2 + 0] = dsv41_decode_fp4_nibble(byte_v & 0xFu) * s_val;
          k_loc[wi * 8 + bi * 2 + 1] = dsv41_decode_fp4_nibble(byte_v >> 4) * s_val;
        }
      }

#pragma unroll
      for (int h = 0; h < HEADS_PER_TG; ++h) {
        float partial = 0.0f;
#pragma unroll
        for (int j = 0; j < DIM_PER_LANE; ++j) {
          partial += q_loc[h * DIM_PER_LANE + j] * k_loc[j];
        }
        const float s = simd_sum(partial) * score_scale;
        const float new_m = max(m_loc[h], s);
        const float fac = (m_loc[h] == -INFINITY) ? 0.0f : fast::exp2(m_loc[h] - new_m);
        const float es = fast::exp2(s - new_m);
        m_loc[h] = new_m;
        l_loc[h] = l_loc[h] * fac + es;
#pragma unroll
        for (int j = 0; j < DIM_PER_LANE; ++j) {
          v_loc[h * DIM_PER_LANE + j] = v_loc[h * DIM_PER_LANE + j] * fac + es * k_loc[j];
        }
      }
    }
  }

  // Phase 3: Cross-simdgroup reduction + attn_sink using sh_v[8 * 512] (16 KB).
  threadgroup float sh_v[BN * 512];
  threadgroup float sh_m[BN];
  threadgroup float sh_l[BN];
  threadgroup float sh_rescale[BN];
  threadgroup float tg_inv_global;

#pragma unroll
  for (int h = 0; h < HEADS_PER_TG; ++h) {
    if (lane == 0u) {
      sh_m[sg] = m_loc[h];
      sh_l[sg] = l_loc[h];
    }
#pragma unroll
    for (int j = 0; j < DIM_PER_LANE; ++j) {
      sh_v[int(sg) * 512 + int(lane) * DIM_PER_LANE + j] = v_loc[h * DIM_PER_LANE + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const float sink_log2 = sinks[head_base + h] * kLog2E;
      const float sg_m = (int(lane) < BN) ? sh_m[lane] : -INFINITY;
      const float g_max = max(simd_max(sg_m), sink_log2);
      const float res = (sg_m == -INFINITY) ? 0.0f : fast::exp2(sg_m - g_max);
      if (int(lane) < BN) {
        sh_rescale[lane] = res;
      }
      const float kv_sum = simd_sum((int(lane) < BN) ? (sh_l[lane] * res) : 0.0f);
      const float g_sum = kv_sum + fast::exp2(sink_log2 - g_max);
      if (lane == 0u) {
        tg_inv_global = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
#pragma unroll
    for (int s = 0; s < BN; ++s) {
      const float rs = sh_rescale[s];
      acc0 += sh_v[s * 512 + int(tid)] * rs;
      acc1 += sh_v[s * 512 + int(tid) + 256] * rs;
    }
    const float inv = tg_inv_global;
    device T *out_ptr = out + (int64_t(tok) * num_heads + (head_base + h)) * 512;
    out_ptr[tid] = T(acc0 * inv);
    out_ptr[tid + 256u] = T(acc1 * inv);
    if (h + 1 < HEADS_PER_TG) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

#define instantiate_dsv41_sparse_mla(type, heads_per_tg)                         \
  template [[host_name("dsv41_paged_sparse_mla_" #type "_g" #heads_per_tg)]]     \
  [[kernel]] void dsv41_paged_sparse_mla<type, heads_per_tg>(                    \
      device type *, const device type *, const device float *,                  \
      const device uint8_t *, const device int *, const device uint8_t *,        \
      const device int *, const device int *, const device int *,                \
      const device int *, constant int &, constant int &, constant int &,        \
      constant int64_t &, constant int64_t &, constant int &, constant int &,    \
      constant int &, constant int64_t &, constant int &, constant float &,      \
      uint3, uint, uint, uint);

instantiate_dsv41_sparse_mla(bfloat16_t, 1);
instantiate_dsv41_sparse_mla(bfloat16_t, 2);
instantiate_dsv41_sparse_mla(bfloat16_t, 4);
instantiate_dsv41_sparse_mla(half, 1);
instantiate_dsv41_sparse_mla(half, 2);
instantiate_dsv41_sparse_mla(half, 4);
