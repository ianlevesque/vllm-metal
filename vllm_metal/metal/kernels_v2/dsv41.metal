// SPDX-License-Identifier: Apache-2.0
// Quantized paged attention & cache-write kernels for DeepSeek-V4.1:
//   - Window cache: MXFP8 E4M3 (512 bytes) + 16 UE8M0 scales = 528 B/slot
//   - Full cache: compress_kv FP4 E2M1 + E4M3 (288 B) + index_k FP4 + UE8M0 (68 B) = 356 B/entry
//   - Indexer scoring & Sparse MLA attention with attn_sink in log2 online softmax.

#include "utils.metal"
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

using namespace metal;

constant float kLog2E = 1.4426950408889634f;

inline short2 dsv41_frag_coord(ushort lane_id) {
  const short qid = short(lane_id) / 4;
  const short fm = (qid & 4) + (short(lane_id) / 2) % 4;
  const short fn = (qid & 2) * 2 + (short(lane_id) % 2) * 2;
  return short2{fn, fm};
}

inline void dsv41_yarn_rope_pair(
    float x_e,
    float x_o,
    int pos,
    float freq,
    float scale,
    float mscale,
    bool inverse,
    thread float &out_e,
    thread float &out_o) {
  const float theta = (scale * float(pos)) / freq;
  const float c = fast::cos(theta);
  const float s = fast::sin(theta);
  const float ae = x_e * mscale;
  const float ao = x_o * mscale;
  if (inverse) {
    out_e = ae * c + ao * s;
    out_o = -ae * s + ao * c;
  } else {
    out_e = ae * c - ao * s;
    out_o = ae * s + ao * c;
  }
}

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
    const device float *rope_freqs [[buffer(21)]],
    constant int &has_rope_inv [[buffer(22)]],
    constant float &rope_scale [[buffer(23)]],
    constant float &rope_inv_mscale [[buffer(24)]],
    const device int *replay_starts [[buffer(25)]],
    constant int &has_replay_starts [[buffer(26)]],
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
  const int floor_pos = (has_replay_starts != 0) ? replay_starts[req] : 0;
  const int w_start = max(floor_pos, pos - sliding_window + 1);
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
    float out0 = acc0 * inv;
    float out1 = float(T(acc1 * inv));
    if (has_rope_inv != 0 && sg >= 6u) {
      const float partner = simd_shuffle_xor(out1, 1u);
      const bool is_odd = (lane & 1u) != 0u;
      const int pair = int((sg - 6u) * 16u + (lane >> 1));
      float re = 0.0f;
      float ro = 0.0f;
      dsv41_yarn_rope_pair(
          is_odd ? partner : out1,
          is_odd ? out1 : partner,
          pos,
          rope_freqs[pair],
          rope_scale,
          rope_inv_mscale,
          true,
          re,
          ro);
      out1 = is_odd ? ro : re;
    }
    device T *out_ptr = out + (int64_t(tok) * num_heads + (head_base + h)) * 512;
    out_ptr[tid] = T(out0);
    out_ptr[tid + 256u] = T(out1);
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
      const device float *, constant int &, constant float &, constant float &,  \
      const device int *, constant int &, uint3, uint, uint, uint);

instantiate_dsv41_sparse_mla(bfloat16_t, 1);
instantiate_dsv41_sparse_mla(bfloat16_t, 2);
instantiate_dsv41_sparse_mla(bfloat16_t, 4);
instantiate_dsv41_sparse_mla(half, 1);
instantiate_dsv41_sparse_mla(half, 2);
instantiate_dsv41_sparse_mla(half, 4);

// Bidirectional DSpark MTP draft attention over MXFP8 sliding window + BF16 block KV.
template <typename T, int HEADS_PER_TG>
[[kernel, max_total_threads_per_threadgroup(256)]] void dsv41_paged_mtp_draft_mla(
    device T *out [[buffer(0)]],
    const device T *q [[buffer(1)]],
    const device T *draft_kv [[buffer(2)]],
    const device float *sinks [[buffer(3)]],
    const device uint8_t *window_cache [[buffer(4)]],
    const device int *win_block_tables [[buffer(5)]],
    const device int *context_lens [[buffer(6)]],
    const device int *replay_starts [[buffer(7)]],
    constant int &num_heads [[buffer(8)]],
    constant int &win_max_blocks [[buffer(9)]],
    constant int &win_block_size [[buffer(10)]],
    constant int64_t &win_block_stride [[buffer(11)]],
    constant int64_t &win_slot_stride [[buffer(12)]],
    constant int &sliding_window [[buffer(13)]],
    constant int &k_draft [[buffer(14)]],
    constant float &scale [[buffer(15)]],
    const device float *rope_freqs [[buffer(16)]],
    constant int &has_rope_inv [[buffer(17)]],
    constant float &rope_scale [[buffer(18)]],
    constant float &rope_inv_mscale [[buffer(19)]],
    constant int &has_replay_starts [[buffer(20)]],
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

  const int b = tok / k_draft;
  const int j_draft = tok % k_draft;
  const int ctx_len = context_lens[b];
  const int pos = ctx_len + j_draft;
  const int floor_pos = (has_replay_starts != 0) ? replay_starts[b] : 0;
  const int w_start = max(floor_pos, ctx_len - sliding_window);
  const int w_len = max(0, ctx_len - w_start);
  const float score_scale = scale * kLog2E;

  // Phase 1: MXFP8 window history [w_start .. ctx_len - 1].
  const device int *win_bt = win_block_tables + int64_t(b) * win_max_blocks;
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
      for (int jj = 0; jj < DIM_PER_LANE; ++jj) {
        partial += q_loc[h * DIM_PER_LANE + jj] * k_loc[jj];
      }
      const float s = simd_sum(partial) * score_scale;
      const float new_m = max(m_loc[h], s);
      const float fac = (m_loc[h] == -INFINITY) ? 0.0f : fast::exp2(m_loc[h] - new_m);
      const float es = fast::exp2(s - new_m);
      m_loc[h] = new_m;
      l_loc[h] = l_loc[h] * fac + es;
#pragma unroll
      for (int jj = 0; jj < DIM_PER_LANE; ++jj) {
        v_loc[h * DIM_PER_LANE + jj] = v_loc[h * DIM_PER_LANE + jj] * fac + es * k_loc[jj];
      }
    }
  }

  // Phase 2: Bidirectional draft block KV [0 .. k_draft - 1] in BF16/FP16.
  for (int d = int(sg); d < k_draft; d += BN) {
    const device T *dkp =
        draft_kv + (int64_t(b) * k_draft + d) * 512 + lane * DIM_PER_LANE;
    float k_loc[DIM_PER_LANE];
#pragma unroll
    for (int jj = 0; jj < DIM_PER_LANE; ++jj) {
      k_loc[jj] = float(dkp[jj]);
    }
#pragma unroll
    for (int h = 0; h < HEADS_PER_TG; ++h) {
      float partial = 0.0f;
#pragma unroll
      for (int jj = 0; jj < DIM_PER_LANE; ++jj) {
        partial += q_loc[h * DIM_PER_LANE + jj] * k_loc[jj];
      }
      const float s = simd_sum(partial) * score_scale;
      const float new_m = max(m_loc[h], s);
      const float fac = (m_loc[h] == -INFINITY) ? 0.0f : fast::exp2(m_loc[h] - new_m);
      const float es = fast::exp2(s - new_m);
      m_loc[h] = new_m;
      l_loc[h] = l_loc[h] * fac + es;
#pragma unroll
      for (int jj = 0; jj < DIM_PER_LANE; ++jj) {
        v_loc[h * DIM_PER_LANE + jj] = v_loc[h * DIM_PER_LANE + jj] * fac + es * k_loc[jj];
      }
    }
  }

  // Phase 3: Cross-simdgroup reduction + sink + trailing-64 inverse YaRN RoPE.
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
    for (int jj = 0; jj < DIM_PER_LANE; ++jj) {
      sh_v[int(sg) * 512 + int(lane) * DIM_PER_LANE + jj] = v_loc[h * DIM_PER_LANE + jj];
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
    float out0 = acc0 * inv;
    float out1 = float(T(acc1 * inv));
    if (has_rope_inv != 0 && sg >= 6u) {
      const float partner = simd_shuffle_xor(out1, 1u);
      const bool is_odd = (lane & 1u) != 0u;
      const int pair = int((sg - 6u) * 16u + (lane >> 1));
      float re = 0.0f;
      float ro = 0.0f;
      dsv41_yarn_rope_pair(
          is_odd ? partner : out1,
          is_odd ? out1 : partner,
          pos,
          rope_freqs[pair],
          rope_scale,
          rope_inv_mscale,
          true,
          re,
          ro);
      out1 = is_odd ? ro : re;
    }
    device T *out_ptr = out + (int64_t(tok) * num_heads + (head_base + h)) * 512;
    out_ptr[tid] = T(out0);
    out_ptr[tid + 256u] = T(out1);
    if (h + 1 < HEADS_PER_TG) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

#define instantiate_dsv41_mtp_draft_mla(type, heads_per_tg)                       \
  template [[host_name("dsv41_paged_mtp_draft_mla_" #type "_g" #heads_per_tg)]]   \
  [[kernel]] void dsv41_paged_mtp_draft_mla<type, heads_per_tg>(                  \
      device type *, const device type *, const device type *,                    \
      const device float *, const device uint8_t *, const device int *,           \
      const device int *, const device int *, constant int &, constant int &,     \
      constant int &, constant int64_t &, constant int64_t &, constant int &,     \
      constant int &, constant float &, const device float *, constant int &,     \
      constant float &, constant float &, constant int &, uint3, uint, uint,      \
      uint);

instantiate_dsv41_mtp_draft_mla(bfloat16_t, 1);
instantiate_dsv41_mtp_draft_mla(bfloat16_t, 2);
instantiate_dsv41_mtp_draft_mla(bfloat16_t, 4);
instantiate_dsv41_mtp_draft_mla(half, 1);
instantiate_dsv41_mtp_draft_mla(half, 2);
instantiate_dsv41_mtp_draft_mla(half, 4);

// ---------------------------------------------------------------------------
// 5. Trailing-64 Interleaved YarnRoPE & Fused RMSNorm+RoPE+Window-Cache Write
// ---------------------------------------------------------------------------

template <typename T>
[[kernel]] void dsv41_paged_rope(
    device T *out [[buffer(0)]],
    const device T *x [[buffer(1)]],
    const device int *query_pos [[buffer(2)]],
    const device float *freqs [[buffer(3)]],
    constant int &num_heads [[buffer(4)]],
    constant int &head_dim [[buffer(5)]],
    constant float &scale [[buffer(6)]],
    constant float &mscale [[buffer(7)]],
    constant int &inverse [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tpg [[threads_per_threadgroup]]) {
  const int tok = int(tg_pos.y);
  const int h = int(tg_pos.x);
  if (h >= num_heads) {
    return;
  }
  const int half_dim = head_dim >> 1;
  const int rope_start_pair = (head_dim - 64) >> 1;
  const int pos = query_pos[tok];
  const int64_t row_off = (int64_t(tok) * num_heads + h) * head_dim;
  const device T *src = x + row_off;
  device T *dst = out + row_off;

  for (int p = int(tid); p < half_dim; p += int(tpg.x)) {
    const int d0 = p * 2;
    const T v0 = src[d0];
    const T v1 = src[d0 + 1];
    if (p < rope_start_pair) {
      dst[d0] = v0;
      dst[d0 + 1] = v1;
    } else {
      const int pair = p - rope_start_pair;
      float oe = 0.0f;
      float oo = 0.0f;
      dsv41_yarn_rope_pair(
          float(v0),
          float(v1),
          pos,
          freqs[pair],
          scale,
          mscale,
          inverse != 0,
          oe,
          oo);
      dst[d0] = T(oe);
      dst[d0 + 1] = T(oo);
    }
  }
}

template [[host_name("dsv41_paged_rope_bfloat16_t")]]
[[kernel]] void dsv41_paged_rope<bfloat16_t>(
    device bfloat16_t *, const device bfloat16_t *, const device int *,
    const device float *, constant int &, constant int &, constant float &,
    constant float &, constant int &, uint3, uint, uint3);
template [[host_name("dsv41_paged_rope_half")]]
[[kernel]] void dsv41_paged_rope<half>(
    device half *, const device half *, const device int *,
    const device float *, constant int &, constant int &, constant float &,
    constant float &, constant int &, uint3, uint, uint3);
template [[host_name("dsv41_paged_rope_float")]]
[[kernel]] void dsv41_paged_rope<float>(
    device float *, const device float *, const device int *,
    const device float *, constant int &, constant int &, constant float &,
    constant float &, constant int &, uint3, uint, uint3);

template <typename T>
[[kernel, max_total_threads_per_threadgroup(512)]] void dsv41_kv_norm_rope_write_window(
    device uint8_t *window_cache [[buffer(0)]],
    const device T *kv_raw [[buffer(1)]],
    const device T *norm_weight [[buffer(2)]],
    const device int *slot_mapping [[buffer(3)]],
    const device int *query_pos [[buffer(4)]],
    const device float *freqs [[buffer(5)]],
    constant float &eps [[buffer(6)]],
    constant float &rope_scale [[buffer(7)]],
    constant float &mscale [[buffer(8)]],
    constant int &block_size [[buffer(9)]],
    constant int64_t &block_stride [[buffer(10)]],
    constant int64_t &slot_stride [[buffer(11)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int tok = int(tg_id);
  const int slot = slot_mapping[tok];
  if (slot < 0) {
    return;
  }

  const uint dim = sg * 32u + lane;
  const float x_val = float(kv_raw[int64_t(tok) * 512 + dim]);

  threadgroup float sh_ss[16];
  threadgroup float sh_inv_rms;
  const float ss_sg = simd_sum(x_val * x_val);
  if (lane == 0u) {
    sh_ss[sg] = ss_sg;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float v = (lane < 16u) ? sh_ss[lane] : 0.0f;
    const float total_ss = simd_sum(v);
    if (lane == 0u) {
      sh_inv_rms = metal::precise::rsqrt(total_ss / 512.0f + eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Match MLX rms_norm (w * T(x * inv_rms)) before trailing-64 YarnRoPE.
  float val = float(norm_weight[dim] * T(x_val * sh_inv_rms));
  if (sg >= 14u) {
    const float partner = simd_shuffle_xor(val, 1u);
    const bool is_odd = (lane & 1u) != 0u;
    const int pair = int((sg - 14u) * 16u + (lane >> 1));
    float re = 0.0f;
    float ro = 0.0f;
    dsv41_yarn_rope_pair(
        is_odd ? partner : val,
        is_odd ? val : partner,
        query_pos[tok],
        freqs[pair],
        rope_scale,
        mscale,
        false,
        re,
        ro);
    val = float(T(is_odd ? ro : re));
  }

  const int64_t b = int64_t(slot) / block_size;
  const int64_t s = int64_t(slot) % block_size;
  device uint8_t *dst = window_cache + b * block_stride + s * slot_stride;
  const float amax = max(simd_max(fabs(val)), 1e-4f);
  const int exp = int(ceil(log2(amax / 448.0f)));
  const int sb = clamp(exp + 127, 1, 254);
  const float inv_scale = as_type<float>(uint32_t(254 - sb) << 23);
  dst[dim] = dsv41_encode_fp8_e4m3(val * inv_scale);
  if (lane == 0u) {
    dst[512u + sg] = uint8_t(sb);
  }
}

template [[host_name("dsv41_kv_norm_rope_write_window_bfloat16_t")]]
[[kernel]] void dsv41_kv_norm_rope_write_window<bfloat16_t>(
    device uint8_t *, const device bfloat16_t *, const device bfloat16_t *,
    const device int *, const device int *, const device float *,
    constant float &, constant float &, constant float &, constant int &,
    constant int64_t &, constant int64_t &, uint, uint, uint);
template [[host_name("dsv41_kv_norm_rope_write_window_half")]]
[[kernel]] void dsv41_kv_norm_rope_write_window<half>(
    device uint8_t *, const device half *, const device half *,
    const device int *, const device int *, const device float *,
    constant float &, constant float &, constant float &, constant int &,
    constant int64_t &, constant int64_t &, uint, uint, uint);

// ---------------------------------------------------------------------------
// 6. Expert-Deduplicated MXFP4 MoE (MAX_M = 4, zero-barrier, compact [P, N])
// ---------------------------------------------------------------------------

// Decode 8 FP4 E2M1 nibbles from one uint32 into 4 half2s scaled by 2^-14 (0 branches).
inline void dsv41_unpack_fp4x8(uint32_t q, thread float *w8) {
  const half2 v0 =
      as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12));
  const half2 v1 =
      as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8));
  const half2 v2 =
      as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4));
  const half2 v3 =
      as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u));
  w8[0] = float(v0.x);
  w8[1] = float(v1.x);
  w8[2] = float(v2.x);
  w8[3] = float(v3.x);
  w8[4] = float(v0.y);
  w8[5] = float(v1.y);
  w8[6] = float(v2.y);
  w8[7] = float(v3.y);
}

[[kernel, max_total_threads_per_threadgroup(512)]] void dsv41_moe_group_routes(
    device int *chunk_expert [[buffer(0)]],
    device int *chunk_pairs [[buffer(1)]],
    device int *pair_to_out [[buffer(2)]],
    const device uint32_t *inds [[buffer(3)]],
    constant int &P [[buffer(4)]],
    constant int &num_experts [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup int sh_expert[512];
  threadgroup int sh_chunks[512];
  threadgroup int sh_sg_totals[16];

  const int idx = int(tid);
  if (idx < P) {
    sh_expert[idx] = int(inds[idx]);
    chunk_expert[idx] = -1;
    pair_to_out[idx] = idx;
    for (int m = 0; m < 4; ++m) {
      chunk_pairs[idx * 4 + m] = -1;
    }
  }
  sh_chunks[idx] = 0;
  if (idx < 16) {
    sh_sg_totals[idx] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int count_e = 0;
  int chunks_e = 0;
  if (idx < num_experts) {
    for (int p = 0; p < P; ++p) {
      if (sh_expert[p] == idx) {
        count_e += 1;
      }
    }
    chunks_e = (count_e + 3) >> 2;
    sh_chunks[idx] = chunks_e;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Two-level inclusive/exclusive prefix sum across 512 threads (16 simdgroups).
  const int val = sh_chunks[idx];
  const int sg_excl = simd_prefix_exclusive_sum(val);
  if (lane == 31u) {
    sh_sg_totals[sg] = sg_excl + val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const int sgv = (lane < 16u) ? sh_sg_totals[lane] : 0;
    const int sgp = simd_prefix_exclusive_sum(sgv);
    if (lane < 16u) {
      sh_sg_totals[lane] = sgp;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int c_start = sh_sg_totals[sg] + sg_excl;
  if (idx < num_experts && chunks_e > 0) {
    for (int c = 0; c < chunks_e; ++c) {
      chunk_expert[c_start + c] = idx;
    }
    int seen = 0;
    for (int p = 0; p < P; ++p) {
      if (sh_expert[p] == idx) {
        const int slot = (c_start + (seen >> 2)) * 4 + (seen & 3);
        chunk_pairs[slot] = p;
        seen += 1;
      }
    }
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(64)]] void dsv41_mxfp4_moe_gate_up_swiglu(
    device T *out [[buffer(0)]],
    const device T *x [[buffer(1)]],
    const device uint32_t *gate_w [[buffer(2)]],
    const device uint8_t *gate_s [[buffer(3)]],
    const device uint32_t *up_w [[buffer(4)]],
    const device uint8_t *up_s [[buffer(5)]],
    const device int *chunk_expert [[buffer(6)]],
    const device int *chunk_pairs [[buffer(7)]],
    constant int &K [[buffer(8)]],
    constant int &N [[buffer(9)]],
    constant int &top_k [[buffer(10)]],
    constant float &limit [[buffer(11)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int chunk = int(tg_pos.y);
  const int exp_id = chunk_expert[chunk];
  if (exp_id < 0) {
    return;
  }

  int ps[4];
  int toks[4];
  int n_valid = 0;
#pragma clang loop unroll(full)
  for (int m = 0; m < 4; ++m) {
    const int p = chunk_pairs[chunk * 4 + m];
    ps[m] = p;
    if (p >= 0) {
      toks[m] = p / top_k;
      n_valid = m + 1;
    } else {
      toks[m] = 0;
    }
  }
  if (n_valid == 0) {
    return;
  }

  const int out_row = int(tg_pos.x) * 8 + int(sg) * 4;
  if (out_row >= N) {
    return;
  }

  const int w_words = K >> 3;
  const int w_vec_words = w_words >> 1;
  const int s_groups = K >> 5;
  const device uint2 *gwp = reinterpret_cast<const device uint2 *>(
      gate_w + (int64_t(exp_id) * N + out_row) * w_words + int(lane) * 2);
  const device uint2 *uwp = reinterpret_cast<const device uint2 *>(
      up_w + (int64_t(exp_id) * N + out_row) * w_words + int(lane) * 2);
  const device uint8_t *gsp =
      gate_s + (int64_t(exp_id) * N + out_row) * s_groups + (int(lane) >> 1);
  const device uint8_t *usp =
      up_s + (int64_t(exp_id) * N + out_row) * s_groups + (int(lane) >> 1);

  float ga[4][4] = {{0.0f}};
  float ua[4][4] = {{0.0f}};
  const int valid_rows = min(4, N - out_row);

  for (int k = 0; k < K; k += 512) {
    const int rem = min(512, K - k);
    if (int(lane) * 16 < rem) {
      float xv[4][16];
      for (int m = 0; m < n_valid; ++m) {
        const device vec<T, 8> *xp = reinterpret_cast<const device vec<T, 8> *>(
            x + int64_t(toks[m]) * K + k + int(lane) * 16);
        const vec<T, 8> x0 = xp[0];
        const vec<T, 8> x1 = xp[1];
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
          xv[m][i] = float(x0[i]);
          xv[m][8 + i] = float(x1[i]);
        }
      }

      if (valid_rows == 4) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          const uint2 gq = gwp[r * w_vec_words];
          const uint2 uq = uwp[r * w_vec_words];
          const float gsc = dsv41_decode_ue8m0(gsp[r * s_groups]);
          const float usc = dsv41_decode_ue8m0(usp[r * s_groups]);
          float gw16[16];
          float uw16[16];
          dsv41_unpack_fp4x8(gq.x, gw16);
          dsv41_unpack_fp4x8(gq.y, gw16 + 8);
          dsv41_unpack_fp4x8(uq.x, uw16);
          dsv41_unpack_fp4x8(uq.y, uw16 + 8);
          for (int m = 0; m < n_valid; ++m) {
            float dg = 0.0f;
            float du = 0.0f;
#pragma clang loop unroll(full)
            for (int i = 0; i < 16; ++i) {
              dg = fma(xv[m][i], gw16[i], dg);
              du = fma(xv[m][i], uw16[i], du);
            }
            ga[m][r] = fma(dg * 16384.0f, gsc, ga[m][r]);
            ua[m][r] = fma(du * 16384.0f, usc, ua[m][r]);
          }
        }
      } else {
        for (int r = 0; r < valid_rows; ++r) {
          const uint2 gq = gwp[r * w_vec_words];
          const uint2 uq = uwp[r * w_vec_words];
          const float gsc = dsv41_decode_ue8m0(gsp[r * s_groups]);
          const float usc = dsv41_decode_ue8m0(usp[r * s_groups]);
          float gw16[16];
          float uw16[16];
          dsv41_unpack_fp4x8(gq.x, gw16);
          dsv41_unpack_fp4x8(gq.y, gw16 + 8);
          dsv41_unpack_fp4x8(uq.x, uw16);
          dsv41_unpack_fp4x8(uq.y, uw16 + 8);
          for (int m = 0; m < n_valid; ++m) {
            float dg = 0.0f;
            float du = 0.0f;
#pragma clang loop unroll(full)
            for (int i = 0; i < 16; ++i) {
              dg = fma(xv[m][i], gw16[i], dg);
              du = fma(xv[m][i], uw16[i], du);
            }
            ga[m][r] = fma(dg * 16384.0f, gsc, ga[m][r]);
            ua[m][r] = fma(du * 16384.0f, usc, ua[m][r]);
          }
        }
      }
    }
    gwp += 32;
    uwp += 32;
    gsp += 16;
    usp += 16;
  }

  for (int m = 0; m < n_valid; ++m) {
    device T *dst = out + int64_t(ps[m]) * N + out_row;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      float gv = simd_sum(ga[m][r]);
      float uv = simd_sum(ua[m][r]);
      if (lane == 0u && r < valid_rows) {
        if (limit > 0.0f) {
          gv = min(gv, limit);
          uv = clamp(uv, -limit, limit);
        }
        const float sig = (gv >= 0.0f)
            ? (1.0f / (1.0f + metal::exp(-gv)))
            : (metal::exp(gv) / (1.0f + metal::exp(gv)));
        dst[r] = T((gv * sig) * uv);
      }
    }
  }
}

template [[host_name("dsv41_mxfp4_moe_gate_up_swiglu_bfloat16_t")]]
[[kernel]] void dsv41_mxfp4_moe_gate_up_swiglu<bfloat16_t>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, const device uint32_t *, const device uint8_t *,
    const device int *, const device int *, constant int &, constant int &,
    constant int &, constant float &, uint3, uint, uint);
template [[host_name("dsv41_mxfp4_moe_gate_up_swiglu_half")]]
[[kernel]] void dsv41_mxfp4_moe_gate_up_swiglu<half>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, const device uint32_t *, const device uint8_t *,
    const device int *, const device int *, constant int &, constant int &,
    constant int &, constant float &, uint3, uint, uint);

template <typename T>
[[kernel, max_total_threads_per_threadgroup(64)]] void dsv41_mxfp4_moe_down(
    device T *out [[buffer(0)]],
    const device T *inter [[buffer(1)]],
    const device uint32_t *down_w [[buffer(2)]],
    const device uint8_t *down_s [[buffer(3)]],
    const device int *chunk_expert [[buffer(4)]],
    const device int *chunk_pairs [[buffer(5)]],
    constant int &K [[buffer(6)]],
    constant int &N [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int chunk = int(tg_pos.y);
  const int exp_id = chunk_expert[chunk];
  if (exp_id < 0) {
    return;
  }

  int ps[4];
  int n_valid = 0;
#pragma clang loop unroll(full)
  for (int m = 0; m < 4; ++m) {
    const int p = chunk_pairs[chunk * 4 + m];
    ps[m] = p;
    if (p >= 0) {
      n_valid = m + 1;
    }
  }
  if (n_valid == 0) {
    return;
  }

  const int out_row = int(tg_pos.x) * 8 + int(sg) * 4;
  if (out_row >= N) {
    return;
  }

  const int w_words = K >> 3;
  const int w_vec_words = w_words >> 1;
  const int s_groups = K >> 5;
  const device uint2 *dwp = reinterpret_cast<const device uint2 *>(
      down_w + (int64_t(exp_id) * N + out_row) * w_words + int(lane) * 2);
  const device uint8_t *dsp =
      down_s + (int64_t(exp_id) * N + out_row) * s_groups + (int(lane) >> 1);

  float da[4][4] = {{0.0f}};
  const int valid_rows = min(4, N - out_row);

  for (int k = 0; k < K; k += 512) {
    const int rem = min(512, K - k);
    if (int(lane) * 16 < rem) {
      float xv[4][16];
      for (int m = 0; m < n_valid; ++m) {
        const device vec<T, 8> *xp = reinterpret_cast<const device vec<T, 8> *>(
            inter + int64_t(ps[m]) * K + k + int(lane) * 16);
        const vec<T, 8> x0 = xp[0];
        const vec<T, 8> x1 = xp[1];
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
          xv[m][i] = float(x0[i]);
          xv[m][8 + i] = float(x1[i]);
        }
      }

      if (valid_rows == 4) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          const uint2 dq = dwp[r * w_vec_words];
          const float dsc = dsv41_decode_ue8m0(dsp[r * s_groups]);
          float dw16[16];
          dsv41_unpack_fp4x8(dq.x, dw16);
          dsv41_unpack_fp4x8(dq.y, dw16 + 8);
          for (int m = 0; m < n_valid; ++m) {
            float dd = 0.0f;
#pragma clang loop unroll(full)
            for (int i = 0; i < 16; ++i) {
              dd = fma(xv[m][i], dw16[i], dd);
            }
            da[m][r] = fma(dd * 16384.0f, dsc, da[m][r]);
          }
        }
      } else {
        for (int r = 0; r < valid_rows; ++r) {
          const uint2 dq = dwp[r * w_vec_words];
          const float dsc = dsv41_decode_ue8m0(dsp[r * s_groups]);
          float dw16[16];
          dsv41_unpack_fp4x8(dq.x, dw16);
          dsv41_unpack_fp4x8(dq.y, dw16 + 8);
          for (int m = 0; m < n_valid; ++m) {
            float dd = 0.0f;
#pragma clang loop unroll(full)
            for (int i = 0; i < 16; ++i) {
              dd = fma(xv[m][i], dw16[i], dd);
            }
            da[m][r] = fma(dd * 16384.0f, dsc, da[m][r]);
          }
        }
      }
    }
    dwp += 32;
    dsp += 16;
  }

  for (int m = 0; m < n_valid; ++m) {
    device T *dst = out + int64_t(ps[m]) * N + out_row;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const float dv = simd_sum(da[m][r]);
      if (lane == 0u && r < valid_rows) {
        dst[r] = T(dv);
      }
    }
  }
}

template [[host_name("dsv41_mxfp4_moe_down_bfloat16_t")]]
[[kernel]] void dsv41_mxfp4_moe_down<bfloat16_t>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, const device int *, const device int *,
    constant int &, constant int &, uint3, uint, uint);
template [[host_name("dsv41_mxfp4_moe_down_half")]]
[[kernel]] void dsv41_mxfp4_moe_down<half>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, const device int *, const device int *,
    constant int &, constant int &, uint3, uint, uint);

template <typename T>
[[kernel]] void dsv41_moe_combine(
    device float *out [[buffer(0)]],
    const device T *expert_out [[buffer(1)]],
    const device float *scores [[buffer(2)]],
    const device int *pair_to_out [[buffer(3)]],
    const device T *shared_out [[buffer(4)]],
    constant int &T_tokens [[buffer(5)]],
    constant int &D [[buffer(6)]],
    constant int &top_k [[buffer(7)]],
    constant int &has_shared [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int tok = int(tg_pos.y);
  const int d = int(tg_pos.x) * 256 + int(tid);
  if (tok >= T_tokens || d >= D) {
    return;
  }
  float acc = 0.0f;
  const int base_p = tok * top_k;
  for (int s = 0; s < top_k; ++s) {
    const int slot = pair_to_out[base_p + s];
    acc += float(expert_out[int64_t(slot) * D + d]) * scores[base_p + s];
  }
  if (has_shared != 0) {
    acc += float(shared_out[int64_t(tok) * D + d]);
  }
  out[int64_t(tok) * D + d] = acc;
}

template [[host_name("dsv41_moe_combine_bfloat16_t")]]
[[kernel]] void dsv41_moe_combine<bfloat16_t>(
    device float *, const device bfloat16_t *, const device float *,
    const device int *, const device bfloat16_t *, constant int &,
    constant int &, constant int &, constant int &, uint3, uint);
template [[host_name("dsv41_moe_combine_half")]]
[[kernel]] void dsv41_moe_combine<half>(
    device float *, const device half *, const device float *,
    const device int *, const device half *, constant int &,
    constant int &, constant int &, constant int &, uint3, uint);

// ---------------------------------------------------------------------------
// 7. Candidate-Block & MMA Tiled Indexer Scoring
// ---------------------------------------------------------------------------

template <typename T>
[[kernel]] void dsv41_paged_indexer_candidate_scores(
    device float *out_scores [[buffer(0)]],
    device int *out_entries [[buffer(1)]],
    const device T *q [[buffer(2)]],
    const device float *weights [[buffer(3)]],
    const device uint8_t *full_cache [[buffer(4)]],
    const device int *block_tables [[buffer(5)]],
    const device int *req_ids_per_tok [[buffer(6)]],
    const device int *query_pos [[buffer(7)]],
    const device int *cand_blocks [[buffer(8)]],
    constant int &max_blocks [[buffer(9)]],
    constant int &ratio [[buffer(10)]],
    constant int &entries_per_block [[buffer(11)]],
    constant int &k_blocks [[buffer(12)]],
    constant int &cand_block_size [[buffer(13)]],
    constant int &max_entries [[buffer(14)]],
    constant int64_t &full_block_stride [[buffer(15)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int t = int(tg_pos.y);
  const int total_cand = k_blocks * cand_block_size;
  const int base_c = int(tg_pos.x) * 64;
  if (base_c >= total_cand) {
    return;
  }

  const int vis = (query_pos[t] + 1) / ratio;
  threadgroup float sh_q[32][132];
  threadgroup float sh_k[8][132];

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
  const device int *cb_row = cand_blocks + int64_t(t) * k_blocks;
  const float w_h = weights[t * 32 + int(lane)];

  for (int w = 0; w < 8; ++w) {
    const int c_idx = base_c + w * 8 + int(sg);
    if (c_idx >= total_cand) {
      continue;
    }
    const int cb = cb_row[c_idx / cand_block_size];
    const int e = (cb >= 0) ? (cb * cand_block_size + (c_idx % cand_block_size)) : -1;
    if (e < 0 || e >= vis || e >= max_entries) {
      if (lane == 0u) {
        out_scores[int64_t(t) * total_cand + c_idx] = -INFINITY;
        out_entries[int64_t(t) * total_cand + c_idx] = -1;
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
      out_scores[int64_t(t) * total_cand + c_idx] = total;
      out_entries[int64_t(t) * total_cand + c_idx] = e;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template [[host_name("dsv41_paged_indexer_candidate_scores_bfloat16_t")]]
[[kernel]] void dsv41_paged_indexer_candidate_scores<bfloat16_t>(
    device float *, device int *, const device bfloat16_t *, const device float *,
    const device uint8_t *, const device int *, const device int *,
    const device int *, const device int *, constant int &, constant int &,
    constant int &, constant int &, constant int &, constant int &,
    constant int64_t &, uint3, uint, uint);
template [[host_name("dsv41_paged_indexer_candidate_scores_half")]]
[[kernel]] void dsv41_paged_indexer_candidate_scores<half>(
    device float *, device int *, const device half *, const device float *,
    const device uint8_t *, const device int *, const device int *,
    const device int *, const device int *, constant int &, constant int &,
    constant int &, constant int &, constant int &, constant int &,
    constant int64_t &, uint3, uint, uint);

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void dsv41_quant_fp4_q(
    device bfloat16_t *out_q [[buffer(0)]],
    const device T *q [[buffer(1)]],
    constant int &T_tokens [[buffer(2)]],
    constant int &T_pad [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int t = int(tg_id);
  if (t >= T_pad) {
    return;
  }
  if (t >= T_tokens) {
    for (int step = 0; step < 16; ++step) {
      const int blk = int(sg) * 16 + step;
      const int h = blk >> 2;
      const int g32 = blk & 3;
      out_q[(int64_t(h) * T_pad + t) * 128 + g32 * 32 + int(lane)] = bfloat16_t(0.0f);
    }
    return;
  }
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
    const float qv = dsv41_quant_fp4_unit(clamp(v * inv_s, -6.0f, 6.0f)) * scale;
    out_q[(int64_t(h) * T_pad + t) * 128 + g32 * 32 + int(lane)] = bfloat16_t(qv);
  }
}

template [[host_name("dsv41_quant_fp4_q_bfloat16_t")]]
[[kernel]] void dsv41_quant_fp4_q<bfloat16_t>(
    device bfloat16_t *, const device bfloat16_t *, constant int &, constant int &,
    uint, uint, uint);
template [[host_name("dsv41_quant_fp4_q_half")]]
[[kernel]] void dsv41_quant_fp4_q<half>(
    device bfloat16_t *, const device half *, constant int &, constant int &,
    uint, uint, uint);

[[kernel, max_total_threads_per_threadgroup(256)]] void dsv41_paged_indexer_scores_mma(
    device float *out_scores [[buffer(0)]],
    const device bfloat16_t *q_fp4 [[buffer(1)]],
    const device float *weights [[buffer(2)]],
    const device uint8_t *full_cache [[buffer(3)]],
    const device int *block_tables [[buffer(4)]],
    const device int *req_ids_per_tok [[buffer(5)]],
    const device int *query_pos [[buffer(6)]],
    constant int &T_tokens [[buffer(7)]],
    constant int &T_pad [[buffer(8)]],
    constant int &max_blocks [[buffer(9)]],
    constant int &ratio [[buffer(10)]],
    constant int &entries_per_block [[buffer(11)]],
    constant int &max_entries [[buffer(12)]],
    constant int64_t &full_block_stride [[buffer(13)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int m_base = int(tg_pos.y) * 16;
  const int n_base = int(tg_pos.x) * 32;
  if (m_base >= T_tokens || n_base >= max_entries) {
    return;
  }
  const int rows = min(16, T_tokens - m_base);

  threadgroup bfloat16_t sh_k[32][136];
  threadgroup float sh_w[16][32];
  threadgroup float sh_partial[8][512];
  threadgroup int sh_req[16];
  threadgroup int sh_vis[16];
  threadgroup int tg_same_req;
  threadgroup int tg_max_vis;

  if (int(tid) < 16) {
    const int row_i = min(int(tid), rows - 1);
    sh_req[tid] = req_ids_per_tok[m_base + row_i];
    sh_vis[tid] = (int(tid) < rows) ? ((query_pos[m_base + int(tid)] + 1) / ratio) : 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const int r_val = (int(lane) < rows) ? sh_req[lane] : sh_req[0];
    const int v_val = (int(lane) < rows) ? sh_vis[lane] : 0;
    const int r_min = simd_min(r_val);
    const int r_max = simd_max(r_val);
    const int v_max = simd_max(v_val);
    if (lane == 0u) {
      tg_same_req = (r_min == r_max) ? 1 : 0;
      tg_max_vis = v_max;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tg_same_req != 0) {
    if (n_base >= tg_max_vis) {
      for (int idx = int(tid); idx < rows * 32; idx += 256) {
        const int r = idx >> 5;
        const int c = idx & 31;
        if (n_base + c < max_entries) {
          out_scores[int64_t(m_base + r) * max_entries + n_base + c] = -INFINITY;
        }
      }
      return;
    }

    const int req = sh_req[0];
    const device int *bt_row = block_tables + int64_t(req) * max_blocks;

    // Decode 32 compressed index_k keys (4 waves across 8 simdgroups).
    for (int w = 0; w < 4; ++w) {
      const int c_loc = w * 8 + int(sg);
      const int e = n_base + c_loc;
      if (e >= tg_max_vis || e >= max_entries) {
        sh_k[c_loc][lane * 4u + 0u] = bfloat16_t(0.0f);
        sh_k[c_loc][lane * 4u + 1u] = bfloat16_t(0.0f);
        sh_k[c_loc][lane * 4u + 2u] = bfloat16_t(0.0f);
        sh_k[c_loc][lane * 4u + 3u] = bfloat16_t(0.0f);
      } else {
        const int blk_idx = e / entries_per_block;
        const int e_slot = e % entries_per_block;
        const int p_blk = bt_row[blk_idx];
        const device uint8_t *ik_ptr =
            full_cache + int64_t(p_blk) * full_block_stride + int64_t(e_slot) * 356 + 288;
        const float s0 = dsv41_decode_ue8m0(ik_ptr[64u + (lane >> 4)]);
        const float s1 = dsv41_decode_ue8m0(ik_ptr[66u + (lane >> 4)]);
        const uint8_t b0 = ik_ptr[lane];
        const uint8_t b1 = ik_ptr[32u + lane];
        sh_k[c_loc][2u * lane] = bfloat16_t(dsv41_decode_fp4_nibble(b0 & 0xFu) * s0);
        sh_k[c_loc][2u * lane + 1u] = bfloat16_t(dsv41_decode_fp4_nibble(b0 >> 4) * s0);
        sh_k[c_loc][64u + 2u * lane] = bfloat16_t(dsv41_decode_fp4_nibble(b1 & 0xFu) * s1);
        sh_k[c_loc][64u + 2u * lane + 1u] = bfloat16_t(dsv41_decode_fp4_nibble(b1 >> 4) * s1);
      }
    }

    for (int idx = int(tid); idx < 512; idx += 256) {
      const int r = idx >> 5;
      const int h = idx & 31;
      sh_w[r][h] = (r < rows) ? weights[int64_t(m_base + r) * 32 + h] : 0.0f;
    }
    for (int i = 0; i < 16; ++i) {
      sh_partial[sg][i * 32 + int(lane)] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 fc = dsv41_frag_coord(ushort(lane));
    for (int wave = 0; wave < 4; ++wave) {
      const int h = wave * 8 + int(sg);
      const device bfloat16_t *qh_base = q_fp4 + (int64_t(h) * T_pad + m_base) * 128;

      vec<float, 2> acc_reg[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          acc_reg[mi][ni] = vec<float, 2>(0.0f);
        }
      }

      for (int d = 0; d < 128; d += 8) {
        simdgroup_matrix<bfloat16_t, 8, 8> a0;
        simdgroup_matrix<bfloat16_t, 8, 8> a1;
        simdgroup_load(a0, qh_base + d, 128);
        simdgroup_load(a1, qh_base + 8 * 128 + d, 128);

#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          simdgroup_matrix<bfloat16_t, 8, 8> b_frag;
          simdgroup_load(b_frag, &sh_k[ni * 8][d], 136, ulong2(0), true);

          simdgroup_matrix<float, 8, 8> c0;
          reinterpret_cast<thread vec<float, 2> &>(c0.thread_elements()) = acc_reg[0][ni];
          simdgroup_multiply_accumulate(c0, a0, b_frag, c0);
          acc_reg[0][ni] = reinterpret_cast<thread vec<float, 2> &>(c0.thread_elements());

          simdgroup_matrix<float, 8, 8> c1;
          reinterpret_cast<thread vec<float, 2> &>(c1.thread_elements()) = acc_reg[1][ni];
          simdgroup_multiply_accumulate(c1, a1, b_frag, c1);
          acc_reg[1][ni] = reinterpret_cast<thread vec<float, 2> &>(c1.thread_elements());
        }
      }

#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int row = mi * 8 + int(fc.y);
        const float w_val = sh_w[row][h];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int col0 = ni * 8 + int(fc.x);
          sh_partial[sg][row * 32 + col0] += max(acc_reg[mi][ni][0], 0.0f) * w_val;
          sh_partial[sg][row * 32 + col0 + 1] += max(acc_reg[mi][ni][1], 0.0f) * w_val;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < rows * 32; idx += 256) {
      const int r = idx >> 5;
      const int c = idx & 31;
      if (n_base + c < max_entries) {
        if (n_base + c >= sh_vis[r]) {
          out_scores[int64_t(m_base + r) * max_entries + n_base + c] = -INFINITY;
        } else {
          float sum = 0.0f;
#pragma unroll
          for (int s = 0; s < 8; ++s) {
            sum += sh_partial[s][idx];
          }
          out_scores[int64_t(m_base + r) * max_entries + n_base + c] = sum;
        }
      }
    }
    return;
  }

  // Inline mixed-request tile fallback (only hits on a packed multi-request boundary).
  for (int r = 0; r < rows; ++r) {
    const int req = sh_req[r];
    const int vis = sh_vis[r];
    const device int *bt_row = block_tables + int64_t(req) * max_blocks;
    const float w_h = weights[int64_t(m_base + r) * 32 + int(lane)];
    const device bfloat16_t *qh_row = q_fp4 + (int64_t(lane) * T_pad + (m_base + r)) * 128;

    for (int w = 0; w < 4; ++w) {
      const int c = w * 8 + int(sg);
      const int e = n_base + c;
      if (e >= max_entries) {
        continue;
      }
      if (e >= vis) {
        if (lane == 0u) {
          out_scores[int64_t(m_base + r) * max_entries + e] = -INFINITY;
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
      sh_k[sg][2u * lane] = bfloat16_t(dsv41_decode_fp4_nibble(b0 & 0xFu) * s0);
      sh_k[sg][2u * lane + 1u] = bfloat16_t(dsv41_decode_fp4_nibble(b0 >> 4) * s0);
      sh_k[sg][64u + 2u * lane] = bfloat16_t(dsv41_decode_fp4_nibble(b1 & 0xFu) * s1);
      sh_k[sg][64u + 2u * lane + 1u] = bfloat16_t(dsv41_decode_fp4_nibble(b1 >> 4) * s1);
      simdgroup_barrier(mem_flags::mem_threadgroup);

      float dot = 0.0f;
#pragma unroll
      for (int d = 0; d < 128; ++d) {
        dot += float(qh_row[d]) * float(sh_k[sg][d]);
      }
      const float total = simd_sum(max(dot, 0.0f) * w_h);
      if (lane == 0u) {
        out_scores[int64_t(m_base + r) * max_entries + e] = total;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ---------------------------------------------------------------------------
// 8. Fused Rowwise Top-2 Value + Lowest-Index Argmax
// ---------------------------------------------------------------------------

inline void dsv41_merge_top2(
    thread float &v1,
    thread int &i1,
    thread float &v2,
    thread int &i2,
    float ov1,
    int oi1,
    float ov2,
    int oi2) {
  if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
    const float old_v1 = v1;
    const int old_i1 = i1;
    v1 = ov1;
    i1 = oi1;
    if (old_v1 > v2 || (old_v1 == v2 && old_i1 < i2)) {
      v2 = old_v1;
      i2 = old_i1;
    }
    if (ov2 > v2 || (ov2 == v2 && oi2 < i2)) {
      v2 = ov2;
      i2 = oi2;
    }
  } else {
    if (ov1 > v2 || (ov1 == v2 && oi1 < i2)) {
      v2 = ov1;
      i2 = oi1;
    }
    if (ov2 > v2 || (ov2 == v2 && oi2 < i2)) {
      v2 = ov2;
      i2 = oi2;
    }
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void dsv41_top2_argmax(
    device int *out [[buffer(0)]],
    const device T *logits [[buffer(1)]],
    constant int &V_stride [[buffer(2)]],
    constant int &V_eff [[buffer(3)]],
    constant int &vocab_offset [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int row = int(tg_pos.x);
  const device T *row_ptr = logits + int64_t(row) * V_stride;

  float v1 = -INFINITY;
  int i1 = 0x7FFFFFFF;
  float v2 = -INFINITY;
  int i2 = 0x7FFFFFFF;

  for (int col = int(tid); col < V_eff; col += 256) {
    const float v = float(row_ptr[col]);
    if (v > v1 || (v == v1 && col < i1)) {
      v2 = v1;
      i2 = i1;
      v1 = v;
      i1 = col;
    } else if (v > v2 || (v == v2 && col < i2)) {
      v2 = v;
      i2 = col;
    }
  }

  for (uint offset = 16u; offset > 0u; offset >>= 1) {
    const float ov1 = simd_shuffle_down(v1, offset);
    const int oi1 = simd_shuffle_down(i1, offset);
    const float ov2 = simd_shuffle_down(v2, offset);
    const int oi2 = simd_shuffle_down(i2, offset);
    dsv41_merge_top2(v1, i1, v2, i2, ov1, oi1, ov2, oi2);
  }

  threadgroup float sh_v1[8];
  threadgroup int sh_i1[8];
  threadgroup float sh_v2[8];
  threadgroup int sh_i2[8];
  if (lane == 0u) {
    sh_v1[sg] = v1;
    sh_i1[sg] = i1;
    sh_v2[sg] = v2;
    sh_i2[sg] = i2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    v1 = (lane < 8u) ? sh_v1[lane] : -INFINITY;
    i1 = (lane < 8u) ? sh_i1[lane] : 0x7FFFFFFF;
    v2 = (lane < 8u) ? sh_v2[lane] : -INFINITY;
    i2 = (lane < 8u) ? sh_i2[lane] : 0x7FFFFFFF;
    for (uint offset = 4u; offset > 0u; offset >>= 1) {
      const float ov1 = simd_shuffle_down(v1, offset);
      const int oi1 = simd_shuffle_down(i1, offset);
      const float ov2 = simd_shuffle_down(v2, offset);
      const int oi2 = simd_shuffle_down(i2, offset);
      dsv41_merge_top2(v1, i1, v2, i2, ov1, oi1, ov2, oi2);
    }
    if (lane == 0u) {
      device int *dst = out + int64_t(row) * 3;
      dst[0] = as_type<int>(v1);
      dst[1] = vocab_offset + (i1 == 0x7FFFFFFF ? 0 : i1);
      dst[2] = as_type<int>(v2);
    }
  }
}

template [[host_name("dsv41_top2_argmax_bfloat16_t")]]
[[kernel]] void dsv41_top2_argmax<bfloat16_t>(
    device int *, const device bfloat16_t *, constant int &, constant int &,
    constant int &, uint3, uint, uint, uint);
template [[host_name("dsv41_top2_argmax_half")]]
[[kernel]] void dsv41_top2_argmax<half>(
    device int *, const device half *, constant int &, constant int &,
    constant int &, uint3, uint, uint, uint);
template [[host_name("dsv41_top2_argmax_float")]]
[[kernel]] void dsv41_top2_argmax<float>(
    device int *, const device float *, constant int &, constant int &,
    constant int &, uint3, uint, uint, uint);
