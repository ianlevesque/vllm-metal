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

// Exact IEEE float32 mantissa-bump UE8M0 ceiling matching switchless.
inline int dsv41_ue8m0_from_scaled_amax(float scaled_amax) {
  const uint32_t bits = as_type<uint32_t>(scaled_amax);
  const uint32_t ceiled =
      ((bits & 0x7FFFFFu) != 0u) ? (bits + 0x00800000u) : bits;
  return clamp(int((ceiled >> 23) & 0xFFu), 1, 254);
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
  const int sb = dsv41_ue8m0_from_scaled_amax(amax / 448.0f);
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
    const uint8_t sb = dsv41_encode_fp8_e4m3(min(amax / 6.0f, 448.0f));
    const float scale = dsv41_decode_fp8_ue8m0(sb, 127u);
    const uint8_t q0 = dsv41_encode_fp4_nibble(clamp(x0 / scale, -6.0f, 6.0f));
    const uint8_t q1 = dsv41_encode_fp4_nibble(clamp(x1 / scale, -6.0f, 6.0f));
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
    const int sb = dsv41_ue8m0_from_scaled_amax(amax / 6.0f);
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
    const int sb = dsv41_ue8m0_from_scaled_amax(amax / 6.0f);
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

// Multi-token (BM=3) shared-K sparse indexer scoring: loads each compressed
// index_k entry once per 3 consecutive query tokens (exact FP4*UE8M0 in bf16).
template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void
dsv41_paged_indexer_scores_bm3(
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
    constant int &T_tokens [[buffer(12)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int t_base = int(tg_pos.y) * 3;
  const int base_e = int(tg_pos.x) * 64;
  if (t_base >= T_tokens || base_e >= max_entries) {
    return;
  }
  const int rows = min(3, T_tokens - t_base);

  int req_r[3];
  int vis_r[3];
  float wh_r[3];
  int max_vis = 0;
  bool same_req = true;
  for (int r = 0; r < rows; ++r) {
    req_r[r] = req_ids_per_tok[t_base + r];
    vis_r[r] = (query_pos[t_base + r] + 1) / ratio;
    wh_r[r] = weights[(t_base + r) * 32 + int(lane)];
    max_vis = max(max_vis, vis_r[r]);
    if (req_r[r] != req_r[0]) {
      same_req = false;
    }
  }
  if (base_e >= max_vis) {
    if (int(tid) < 64 && base_e + int(tid) < max_entries) {
      for (int r = 0; r < rows; ++r) {
        out_scores[int64_t(t_base + r) * max_entries + base_e + int(tid)] =
            -INFINITY;
      }
    }
    return;
  }

  threadgroup bfloat16_t sh_q[3][32][136];
  threadgroup bfloat16_t sh_k[8][136];

  const float q_floor = 6.0f * as_type<float>(0x00800000u);
  for (int r = 0; r < rows; ++r) {
    const device T *qt = q + int64_t(t_base + r) * 32 * 128;
    for (int step = 0; step < 16; ++step) {
      const int blk = int(sg) * 16 + step;
      const int h = blk >> 2;
      const int g32 = blk & 3;
      const float v = float(qt[h * 128 + g32 * 32 + int(lane)]);
      const float amax = max(simd_max(fabs(v)), q_floor);
      const int sb = dsv41_ue8m0_from_scaled_amax(amax / 6.0f);
      const float inv_s = as_type<float>(uint32_t(254 - sb) << 23);
      const float scale = as_type<float>(uint32_t(sb) << 23);
      sh_q[r][h][g32 * 32 + int(lane)] = bfloat16_t(
          dsv41_quant_fp4_unit(clamp(v * inv_s, -6.0f, 6.0f)) * scale);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (same_req) {
    const device int *bt_row = block_tables + int64_t(req_r[0]) * max_blocks;
    for (int w = 0; w < 8; ++w) {
      const int e = base_e + w * 8 + int(sg);
      if (e >= max_entries) {
        continue;
      }
      if (e >= max_vis) {
        if (lane == 0u) {
          for (int r = 0; r < rows; ++r) {
            out_scores[int64_t(t_base + r) * max_entries + e] = -INFINITY;
          }
        }
        continue;
      }
      const int blk_idx = e / entries_per_block;
      const int e_slot = e % entries_per_block;
      const int p_blk = bt_row[blk_idx];
      const device uint8_t *ik_ptr = full_cache +
          int64_t(p_blk) * full_block_stride + int64_t(e_slot) * 356 + 288;

      const float s0 = dsv41_decode_ue8m0(ik_ptr[64u + (lane >> 4)]);
      const float s1 = dsv41_decode_ue8m0(ik_ptr[66u + (lane >> 4)]);
      const uint8_t b0 = ik_ptr[lane];
      const uint8_t b1 = ik_ptr[32u + lane];
      sh_k[sg][2u * lane] = bfloat16_t(dsv41_decode_fp4_nibble(b0 & 0xFu) * s0);
      sh_k[sg][2u * lane + 1u] = bfloat16_t(dsv41_decode_fp4_nibble(b0 >> 4) * s0);
      sh_k[sg][64u + 2u * lane] = bfloat16_t(dsv41_decode_fp4_nibble(b1 & 0xFu) * s1);
      sh_k[sg][64u + 2u * lane + 1u] = bfloat16_t(dsv41_decode_fp4_nibble(b1 >> 4) * s1);
      simdgroup_barrier(mem_flags::mem_threadgroup);

      float dot0 = 0.0f;
      float dot1 = 0.0f;
      float dot2 = 0.0f;
#pragma unroll
      for (int d = 0; d < 128; d += 4) {
        const float4 kv = float4(*reinterpret_cast<const threadgroup vec<bfloat16_t, 4> *>(
            &sh_k[sg][d]));
        const float4 qv0 = float4(*reinterpret_cast<const threadgroup vec<bfloat16_t, 4> *>(
            &sh_q[0][lane][d]));
        dot0 = fma(qv0.x, kv.x, fma(qv0.y, kv.y, fma(qv0.z, kv.z, fma(qv0.w, kv.w, dot0))));
        if (rows > 1) {
          const float4 qv1 = float4(*reinterpret_cast<const threadgroup vec<bfloat16_t, 4> *>(
              &sh_q[1][lane][d]));
          dot1 = fma(qv1.x, kv.x, fma(qv1.y, kv.y, fma(qv1.z, kv.z, fma(qv1.w, kv.w, dot1))));
        }
        if (rows > 2) {
          const float4 qv2 = float4(*reinterpret_cast<const threadgroup vec<bfloat16_t, 4> *>(
              &sh_q[2][lane][d]));
          dot2 = fma(qv2.x, kv.x, fma(qv2.y, kv.y, fma(qv2.z, kv.z, fma(qv2.w, kv.w, dot2))));
        }
      }
      const float tot0 = simd_sum(max(dot0, 0.0f) * wh_r[0]);
      if (lane == 0u) {
        out_scores[int64_t(t_base) * max_entries + e] = (e < vis_r[0]) ? tot0 : -INFINITY;
      }
      if (rows > 1) {
        const float tot1 = simd_sum(max(dot1, 0.0f) * wh_r[1]);
        if (lane == 0u) {
          out_scores[int64_t(t_base + 1) * max_entries + e] = (e < vis_r[1]) ? tot1 : -INFINITY;
        }
      }
      if (rows > 2) {
        const float tot2 = simd_sum(max(dot2, 0.0f) * wh_r[2]);
        if (lane == 0u) {
          out_scores[int64_t(t_base + 2) * max_entries + e] = (e < vis_r[2]) ? tot2 : -INFINITY;
        }
      }
    }
  } else {
    for (int r = 0; r < rows; ++r) {
      const device int *bt_row = block_tables + int64_t(req_r[r]) * max_blocks;
      for (int w = 0; w < 8; ++w) {
        const int e = base_e + w * 8 + int(sg);
        if (e >= max_entries) {
          continue;
        }
        if (e >= vis_r[r]) {
          if (lane == 0u) {
            out_scores[int64_t(t_base + r) * max_entries + e] = -INFINITY;
          }
          continue;
        }
        const int blk_idx = e / entries_per_block;
        const int e_slot = e % entries_per_block;
        const int p_blk = bt_row[blk_idx];
        const device uint8_t *ik_ptr = full_cache +
            int64_t(p_blk) * full_block_stride + int64_t(e_slot) * 356 + 288;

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
        for (int d = 0; d < 128; d += 4) {
          const float4 kv = float4(*reinterpret_cast<const threadgroup vec<bfloat16_t, 4> *>(
              &sh_k[sg][d]));
          const float4 qv = float4(*reinterpret_cast<const threadgroup vec<bfloat16_t, 4> *>(
              &sh_q[r][lane][d]));
          dot = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, fma(qv.w, kv.w, dot))));
        }
        const float total = simd_sum(max(dot, 0.0f) * wh_r[r]);
        if (lane == 0u) {
          out_scores[int64_t(t_base + r) * max_entries + e] = total;
        }
      }
    }
  }
}

template [[host_name("dsv41_paged_indexer_scores_bm3_bfloat16_t")]]
[[kernel]] void dsv41_paged_indexer_scores_bm3<bfloat16_t>(
    device float *, const device bfloat16_t *, const device float *,
    const device uint8_t *, const device int *, const device int *,
    const device int *, constant int &, constant int &, constant int &,
    constant int &, constant int64_t &, constant int &, uint3, uint, uint, uint);
template [[host_name("dsv41_paged_indexer_scores_bm3_half")]]
[[kernel]] void dsv41_paged_indexer_scores_bm3<half>(
    device float *, const device half *, const device float *,
    const device uint8_t *, const device int *, const device int *,
    const device int *, constant int &, constant int &, constant int &,
    constant int &, constant int64_t &, constant int &, uint3, uint, uint, uint);

// ---------------------------------------------------------------------------
// 4. Paged Sparse MLA (MXFP8 Window + FP4 Compressed KV + attn_sink)
// ---------------------------------------------------------------------------

template <typename T>
inline device T *dsv41_mla_out_ptr(
    device T *out,
    int tok,
    int total_tokens,
    int num_heads,
    int out_groups,
    int head_idx) {
  if (out_groups > 0) {
    const int hpg = num_heads / out_groups;
    const int g = head_idx / hpg;
    const int lh = head_idx % hpg;
    return out + ((int64_t(g) * total_tokens + tok) * hpg + lh) * 512;
  }
  return out + (int64_t(tok) * num_heads + head_idx) * 512;
}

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
    constant int &out_groups [[buffer(27)]],
    constant int &total_tokens [[buffer(28)]],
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
    device T *out_ptr = dsv41_mla_out_ptr(
        out, tok, total_tokens, num_heads, out_groups, head_base + h);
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
      const device int *, constant int &, constant int &, constant int &,        \
      uint3, uint, uint, uint);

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
    constant int &out_groups [[buffer(21)]],
    constant int &total_tokens [[buffer(22)]],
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
    device T *out_ptr = dsv41_mla_out_ptr(
        out, tok, total_tokens, num_heads, out_groups, head_base + h);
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
      constant float &, constant float &, constant int &, constant int &,         \
      constant int &, uint3, uint, uint, uint);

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
    constant int64_t &kv_row_stride [[buffer(12)]],
    constant int64_t &kv_col_stride [[buffer(13)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int tok = int(tg_id);
  const int slot = slot_mapping[tok];
  if (slot < 0) {
    return;
  }

  const uint dim = sg * 32u + lane;
  const float x_val = float(
      kv_raw[int64_t(tok) * kv_row_stride + int64_t(dim) * kv_col_stride]);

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
  const int sb = dsv41_ue8m0_from_scaled_amax(amax / 448.0f);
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
    constant int64_t &, constant int64_t &, constant int64_t &,
    constant int64_t &, uint, uint, uint);
template [[host_name("dsv41_kv_norm_rope_write_window_half")]]
[[kernel]] void dsv41_kv_norm_rope_write_window<half>(
    device uint8_t *, const device half *, const device half *,
    const device int *, const device int *, const device float *,
    constant float &, constant float &, constant float &, constant int &,
    constant int64_t &, constant int64_t &, constant int64_t &,
    constant int64_t &, uint, uint, uint);

template <typename T>
[[kernel, max_total_threads_per_threadgroup(512)]] void dsv41_kv_norm_rope_fake_fp8(
    device T *out [[buffer(0)]],
    const device T *kv_raw [[buffer(1)]],
    const device T *norm_weight [[buffer(2)]],
    const device int *query_pos [[buffer(3)]],
    const device float *freqs [[buffer(4)]],
    constant float &eps [[buffer(5)]],
    constant float &rope_scale [[buffer(6)]],
    constant float &mscale [[buffer(7)]],
    constant int64_t &kv_row_stride [[buffer(8)]],
    constant int64_t &kv_col_stride [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int tok = int(tg_id);
  const uint dim = sg * 32u + lane;
  const float x_val = float(
      kv_raw[int64_t(tok) * kv_row_stride + int64_t(dim) * kv_col_stride]);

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

  // Match MLX rms_norm + trailing-64 YarnRoPE + block-32 FP8 round-trip.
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

  const float amax = max(simd_max(fabs(val)), 1e-4f);
  const int sb = dsv41_ue8m0_from_scaled_amax(amax / 448.0f);
  const float scale = as_type<float>(uint32_t(sb) << 23);
  const uint8_t fp8 =
      dsv41_encode_fp8_e4m3(clamp(val / scale, -448.0f, 448.0f));
  out[int64_t(tok) * 512 + dim] =
      T(dsv41_decode_fp8_ue8m0(fp8, 127u) * scale);
}

template [[host_name("dsv41_kv_norm_rope_fake_fp8_bfloat16_t")]]
[[kernel]] void dsv41_kv_norm_rope_fake_fp8<bfloat16_t>(
    device bfloat16_t *, const device bfloat16_t *, const device bfloat16_t *,
    const device int *, const device float *, constant float &,
    constant float &, constant float &, constant int64_t &,
    constant int64_t &, uint, uint, uint);
template [[host_name("dsv41_kv_norm_rope_fake_fp8_half")]]
[[kernel]] void dsv41_kv_norm_rope_fake_fp8<half>(
    device half *, const device half *, const device half *,
    const device int *, const device float *, constant float &,
    constant float &, constant float &, constant int64_t &,
    constant int64_t &, uint, uint, uint);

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

inline void dsv41_moe_pack_routes(
    device int *chunk_expert,
    device int *chunk_pairs,
    device uint32_t *indirect_args,
    const threadgroup int *sh_expert,
    threadgroup int *sh_sg4,
    threadgroup int *sh_sg16,
    int count_e,
    bool active_expert,
    int idx,
    uint sg,
    uint lane,
    int P,
    int gu_tiles_x,
    int dn_tiles_x,
    bool write_indirect,
    int nax_gu_tiles_x,
    int nax_dn_tiles_x,
    int nax_min_routes) {
  const bool nax_on =
      write_indirect && (nax_gu_tiles_x > 0) && (nax_dn_tiles_x > 0);
  const int min_r = max(5, min(16, nax_min_routes));
  int nax_e = 0;
  int bm4_e = 0;
  if (nax_on) {
    const int q16 = count_e >> 4;
    const int rem = count_e & 15;
    nax_e = q16 + ((rem >= min_r) ? 1 : 0);
    bm4_e = (rem >= min_r) ? 0 : ((rem + 3) >> 2);
  } else {
    bm4_e = (count_e + 3) >> 2;
  }

  const int sg_excl4 = simd_prefix_exclusive_sum(bm4_e);
  const int sg_excl16 = simd_prefix_exclusive_sum(nax_e);
  if (lane == 31u) {
    sh_sg4[sg] = sg_excl4 + bm4_e;
    sh_sg16[sg] = sg_excl16 + nax_e;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const int v4 = (lane < 16u) ? sh_sg4[lane] : 0;
    const int p4 = simd_prefix_exclusive_sum(v4);
    const int v16 = (lane < 16u) ? sh_sg16[lane] : 0;
    const int p16 = simd_prefix_exclusive_sum(v16);
    if (lane < 16u) {
      sh_sg4[lane] = p4;
      sh_sg16[lane] = p16;
    }
    if (write_indirect && lane == 15u) {
      const uint total4 = uint(p4 + v4);
      indirect_args[0] = uint32_t(gu_tiles_x);
      indirect_args[1] = total4;
      indirect_args[2] = 1u;
      indirect_args[3] = uint32_t(dn_tiles_x);
      indirect_args[4] = total4;
      indirect_args[5] = 1u;
      if (nax_on) {
        const uint total16 = uint(p16 + v16);
        indirect_args[6] = uint32_t(nax_gu_tiles_x);
        indirect_args[7] = total16;
        indirect_args[8] = 1u;
        indirect_args[9] = uint32_t(nax_dn_tiles_x);
        indirect_args[10] = total16;
        indirect_args[11] = 1u;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!active_expert || (bm4_e == 0 && nax_e == 0)) {
    return;
  }
  const int c4_start = sh_sg4[sg] + sg_excl4;
  const int c16_start = sh_sg16[sg] + sg_excl16;
  const int nax_pairs = nax_e * 16;
  for (int c = 0; c < nax_e; ++c) {
    chunk_expert[P - 1 - (c16_start + c)] = idx;
  }
  for (int c = 0; c < bm4_e; ++c) {
    chunk_expert[c4_start + c] = idx;
  }
  int seen = 0;
  for (int p = 0; p < P; ++p) {
    if (sh_expert[p] == idx) {
      if (seen < nax_pairs) {
        const int c_nax = c16_start + (seen >> 4);
        const int slot = 4 * P - 16 * (c_nax + 1) + (seen & 15);
        chunk_pairs[slot] = p;
      } else {
        const int tail = seen - nax_pairs;
        const int slot = (c4_start + (tail >> 2)) * 4 + (tail & 3);
        chunk_pairs[slot] = p;
      }
      seen += 1;
      if (seen == count_e) {
        break;
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(512)]] void dsv41_moe_group_routes(
    device int *chunk_expert [[buffer(0)]],
    device int *chunk_pairs [[buffer(1)]],
    device int *pair_to_out [[buffer(2)]],
    const device uint32_t *inds [[buffer(3)]],
    constant int &P [[buffer(4)]],
    constant int &num_experts [[buffer(5)]],
    device uint32_t *indirect_args [[buffer(6)]],
    constant int &gu_tiles_x [[buffer(7)]],
    constant int &dn_tiles_x [[buffer(8)]],
    constant int &write_indirect [[buffer(9)]],
    constant int &nax_gu_tiles_x [[buffer(10)]],
    constant int &nax_dn_tiles_x [[buffer(11)]],
    constant int &nax_min_routes [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup int sh_expert[512];
  threadgroup atomic_int sh_counts[512];
  threadgroup int sh_sg_totals[32];

  const int idx = int(tid);
  atomic_store_explicit(&sh_counts[idx], 0, memory_order_relaxed);
  if (idx < 32) {
    sh_sg_totals[idx] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (idx < P) {
    const int e = int(inds[idx]);
    sh_expert[idx] = e;
    chunk_expert[idx] = -1;
    pair_to_out[idx] = idx;
    *reinterpret_cast<device int4 *>(chunk_pairs + idx * 4) =
        int4(-1, -1, -1, -1);
    if (uint(e) < uint(num_experts)) {
      atomic_fetch_add_explicit(&sh_counts[e], 1, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int count_e = (idx < num_experts)
      ? atomic_load_explicit(&sh_counts[idx], memory_order_relaxed)
      : 0;
  dsv41_moe_pack_routes(
      chunk_expert,
      chunk_pairs,
      indirect_args,
      sh_expert,
      sh_sg_totals,
      sh_sg_totals + 16,
      count_e,
      idx < num_experts,
      idx,
      sg,
      lane,
      P,
      gu_tiles_x,
      dn_tiles_x,
      write_indirect != 0,
      nax_gu_tiles_x,
      nax_dn_tiles_x,
      nax_min_routes);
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

inline int dsv41_pad16(int c) {
  return c + ((c >> 4) << 1);
}

template <typename T, int MV, bool UNROLL_R>
inline void dsv41_moe_gu_tg256_body(
    device T *out,
    const device T *x,
    const device uint32_t *gate_w,
    const device uint8_t *gate_s,
    const device uint32_t *up_w,
    const device uint8_t *up_s,
    int exp_id,
    thread const int *ps,
    thread const int *toks,
    int out_row,
    int valid_rows,
    int K,
    int N,
    float limit,
    uint tid,
    uint lane,
    threadgroup T (*sh_x)[578]) {
  const int w_words = K >> 3;
  const int w_vec_words = w_words >> 1;
  const int s_groups = K >> 5;
  const int safe_row = (valid_rows > 0) ? out_row : 0;
  const device uint2 *gwp = reinterpret_cast<const device uint2 *>(
      gate_w + (int64_t(exp_id) * N + safe_row) * w_words + int(lane) * 2);
  const device uint2 *uwp = reinterpret_cast<const device uint2 *>(
      up_w + (int64_t(exp_id) * N + safe_row) * w_words + int(lane) * 2);
  const device uint8_t *gsp =
      gate_s + (int64_t(exp_id) * N + safe_row) * s_groups + (int(lane) >> 1);
  const device uint8_t *usp =
      up_s + (int64_t(exp_id) * N + safe_row) * s_groups + (int(lane) >> 1);

  float ga[MV][4];
  float ua[MV][4];
#pragma clang loop unroll(full)
  for (int m = 0; m < MV; ++m) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      ga[m][r] = 0.0f;
      ua[m][r] = 0.0f;
    }
  }

  for (int k = 0; k < K; k += 512) {
    const int rem = min(512, K - k);
    const int col_base = int(tid) * 2;
    const int sc0 = dsv41_pad16(col_base);
#pragma clang loop unroll(full)
    for (int m = 0; m < MV; ++m) {
      if (col_base + 1 < rem) {
        const device T *xp = x + int64_t(toks[m]) * K + k + col_base;
        sh_x[m][sc0] = xp[0];
        sh_x[m][sc0 + 1] = xp[1];
      } else if (col_base < rem) {
        sh_x[m][sc0] = x[int64_t(toks[m]) * K + k + col_base];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_rows > 0 && int(lane) * 16 < rem) {
      const int lb = int(lane) * 18;
      if (UNROLL_R && valid_rows == 4) {
        float xv[MV][16];
#pragma clang loop unroll(full)
        for (int m = 0; m < MV; ++m) {
#pragma clang loop unroll(full)
          for (int i = 0; i < 16; ++i) {
            xv[m][i] = float(sh_x[m][lb + i]);
          }
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          const uint2 gq = gwp[r * w_vec_words];
          const uint2 uq = uwp[r * w_vec_words];
          const float gsc = dsv41_decode_ue8m0(gsp[r * s_groups]) * 16384.0f;
          const float usc = dsv41_decode_ue8m0(usp[r * s_groups]) * 16384.0f;
          float w8[8];
          float dg[MV];
          float du[MV];
#pragma clang loop unroll(full)
          for (int m = 0; m < MV; ++m) {
            dg[m] = 0.0f;
            du[m] = 0.0f;
          }
          dsv41_unpack_fp4x8(gq.x, w8);
#pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
            for (int m = 0; m < MV; ++m) {
              dg[m] = fma(xv[m][i], w8[i], dg[m]);
            }
          }
          dsv41_unpack_fp4x8(gq.y, w8);
#pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
            for (int m = 0; m < MV; ++m) {
              dg[m] = fma(xv[m][8 + i], w8[i], dg[m]);
            }
          }
          dsv41_unpack_fp4x8(uq.x, w8);
#pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
            for (int m = 0; m < MV; ++m) {
              du[m] = fma(xv[m][i], w8[i], du[m]);
            }
          }
          dsv41_unpack_fp4x8(uq.y, w8);
#pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
            for (int m = 0; m < MV; ++m) {
              du[m] = fma(xv[m][8 + i], w8[i], du[m]);
            }
          }
#pragma clang loop unroll(full)
          for (int m = 0; m < MV; ++m) {
            ga[m][r] = fma(dg[m], gsc, ga[m][r]);
            ua[m][r] = fma(du[m], usc, ua[m][r]);
          }
        }
      } else {
        // Unroll r in 0..3 while skipping xv[MV][16] for MV >= 3 so 256-thread TGs keep ga/ua in registers without stack spills.
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          if (valid_rows == 4 || r < valid_rows) {
            const uint2 gq = gwp[r * w_vec_words];
            const uint2 uq = uwp[r * w_vec_words];
            const float gsc = dsv41_decode_ue8m0(gsp[r * s_groups]) * 16384.0f;
            const float usc = dsv41_decode_ue8m0(usp[r * s_groups]) * 16384.0f;
            float w8[8];
            float dg[MV];
            float du[MV];
#pragma clang loop unroll(full)
            for (int m = 0; m < MV; ++m) {
              dg[m] = 0.0f;
              du[m] = 0.0f;
            }
            dsv41_unpack_fp4x8(gq.x, w8);
#pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
              for (int m = 0; m < MV; ++m) {
                dg[m] = fma(float(sh_x[m][lb + i]), w8[i], dg[m]);
              }
            }
            dsv41_unpack_fp4x8(uq.x, w8);
#pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
              for (int m = 0; m < MV; ++m) {
                du[m] = fma(float(sh_x[m][lb + i]), w8[i], du[m]);
              }
            }
            dsv41_unpack_fp4x8(gq.y, w8);
#pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
              for (int m = 0; m < MV; ++m) {
                dg[m] = fma(float(sh_x[m][lb + 8 + i]), w8[i], dg[m]);
              }
            }
            dsv41_unpack_fp4x8(uq.y, w8);
#pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
              for (int m = 0; m < MV; ++m) {
                du[m] = fma(float(sh_x[m][lb + 8 + i]), w8[i], du[m]);
              }
            }
#pragma clang loop unroll(full)
            for (int m = 0; m < MV; ++m) {
              ga[m][r] = fma(dg[m], gsc, ga[m][r]);
              ua[m][r] = fma(du[m], usc, ua[m][r]);
            }
          }
        }
      }
    }
    gwp += 32;
    uwp += 32;
    gsp += 16;
    usp += 16;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (valid_rows > 0) {
#pragma clang loop unroll(full)
    for (int m = 0; m < MV; ++m) {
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
}

template <typename T, int MV>
inline void dsv41_moe_gu_sub16_tg256_body(
    device T *out,
    const device T *x,
    const device uint32_t *gate_w,
    const device uint8_t *gate_s,
    const device uint32_t *up_w,
    const device uint8_t *up_s,
    int exp_id,
    thread const int *ps,
    thread const int *toks,
    int out_row,
    int valid_rows,
    int K,
    int N,
    float limit,
    uint tid,
    uint sub_lane,
    threadgroup T (*sh_x)[264]) {
  const int w_words = K >> 3;
  const int s_groups = K >> 5;
  const int safe_row = (valid_rows > 0) ? out_row : 0;
  const device uint32_t *gwp =
      gate_w + (int64_t(exp_id) * N + safe_row) * w_words + int(sub_lane);
  const device uint32_t *uwp =
      up_w + (int64_t(exp_id) * N + safe_row) * w_words + int(sub_lane);
  const device uint8_t *gsp =
      gate_s + (int64_t(exp_id) * N + safe_row) * s_groups + (int(sub_lane) >> 2);
  const device uint8_t *usp =
      up_s + (int64_t(exp_id) * N + safe_row) * s_groups + (int(sub_lane) >> 2);

  float ga[MV][2];
  float ua[MV][2];
#pragma clang loop unroll(full)
  for (int m = 0; m < MV; ++m) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; ++r) {
      ga[m][r] = 0.0f;
      ua[m][r] = 0.0f;
    }
  }

  for (int kt = 0; kt < K; kt += 256) {
    const int rem = min(256, K - kt);
#pragma clang loop unroll(full)
    for (int m = 0; m < MV; ++m) {
      if (int(tid) < rem) {
        sh_x[m][tid] = x[int64_t(toks[m]) * K + kt + int(tid)];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_rows > 0) {
      for (int ks = 0; ks < rem; ks += 128) {
        if (ks + int(sub_lane) * 8 < rem) {
          const int lb = ks + int(sub_lane) * 8;
#pragma clang loop unroll(full)
          for (int r = 0; r < 2; ++r) {
            if (valid_rows == 2 || r < valid_rows) {
              const uint32_t gq = gwp[r * w_words];
              const uint32_t uq = uwp[r * w_words];
              const float gsc = dsv41_decode_ue8m0(gsp[r * s_groups]) * 16384.0f;
              const float usc = dsv41_decode_ue8m0(usp[r * s_groups]) * 16384.0f;
              float w8[8];
              float dg[MV];
              float du[MV];
#pragma clang loop unroll(full)
              for (int m = 0; m < MV; ++m) {
                dg[m] = 0.0f;
                du[m] = 0.0f;
              }
              dsv41_unpack_fp4x8(gq, w8);
#pragma clang loop unroll(full)
              for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
                for (int m = 0; m < MV; ++m) {
                  dg[m] = fma(float(sh_x[m][lb + i]), w8[i], dg[m]);
                }
              }
              dsv41_unpack_fp4x8(uq, w8);
#pragma clang loop unroll(full)
              for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
                for (int m = 0; m < MV; ++m) {
                  du[m] = fma(float(sh_x[m][lb + i]), w8[i], du[m]);
                }
              }
#pragma clang loop unroll(full)
              for (int m = 0; m < MV; ++m) {
                ga[m][r] = fma(dg[m], gsc, ga[m][r]);
                ua[m][r] = fma(du[m], usc, ua[m][r]);
              }
            }
          }
        }
        gwp += 16;
        uwp += 16;
        gsp += 4;
        usp += 4;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma clang loop unroll(full)
  for (int m = 0; m < MV; ++m) {
    device T *dst = (valid_rows > 0) ? (out + int64_t(ps[m]) * N + out_row) : nullptr;
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; ++r) {
      float gv = ga[m][r];
      float uv = ua[m][r];
      gv += simd_shuffle_xor(gv, 8u);
      gv += simd_shuffle_xor(gv, 4u);
      gv += simd_shuffle_xor(gv, 2u);
      gv += simd_shuffle_xor(gv, 1u);
      uv += simd_shuffle_xor(uv, 8u);
      uv += simd_shuffle_xor(uv, 4u);
      uv += simd_shuffle_xor(uv, 2u);
      uv += simd_shuffle_xor(uv, 1u);
      if (sub_lane == 0u && valid_rows > 0 && r < valid_rows) {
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

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void
dsv41_mxfp4_moe_gate_up_swiglu_tg256(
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
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int chunk = int(tg_pos.y);
  const int exp_id = chunk_expert[chunk];
  if (exp_id < 0 || int(tg_pos.x) * 32 >= N) {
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
  const int out_row = int(tg_pos.x) * 32 + int(sg) * 4;
  const int valid_rows = (out_row < N) ? min(4, N - out_row) : 0;
  threadgroup T sh_x[4][578];
  switch (n_valid) {
    case 1:
      dsv41_moe_gu_tg256_body<T, 1, true>(
          out, x, gate_w, gate_s, up_w, up_s, exp_id, ps, toks, out_row,
          valid_rows, K, N, limit, tid, lane, sh_x);
      break;
    case 2:
      dsv41_moe_gu_tg256_body<T, 2, true>(
          out, x, gate_w, gate_s, up_w, up_s, exp_id, ps, toks, out_row,
          valid_rows, K, N, limit, tid, lane, sh_x);
      break;
    case 3:
      dsv41_moe_gu_tg256_body<T, 3, false>(
          out, x, gate_w, gate_s, up_w, up_s, exp_id, ps, toks, out_row,
          valid_rows, K, N, limit, tid, lane, sh_x);
      break;
    case 4:
      dsv41_moe_gu_tg256_body<T, 4, false>(
          out, x, gate_w, gate_s, up_w, up_s, exp_id, ps, toks, out_row,
          valid_rows, K, N, limit, tid, lane, sh_x);
      break;
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void
dsv41_mxfp4_moe_gate_up_swiglu_tg256_sub16(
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
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  (void)sg;
  (void)lane;
  const int chunk = int(tg_pos.y);
  const int exp_id = chunk_expert[chunk];
  if (exp_id < 0 || int(tg_pos.x) * 32 >= N) {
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
  const uint half_sg = tid >> 4;
  const uint sub_lane = tid & 15u;
  const int out_row = int(tg_pos.x) * 32 + int(half_sg) * 2;
  const int valid_rows = (out_row < N) ? min(2, N - out_row) : 0;
  threadgroup T sh_x[4][264];
  switch (n_valid) {
    case 1:
      dsv41_moe_gu_sub16_tg256_body<T, 1>(
          out, x, gate_w, gate_s, up_w, up_s, exp_id, ps, toks, out_row,
          valid_rows, K, N, limit, tid, sub_lane, sh_x);
      break;
    case 2:
      dsv41_moe_gu_sub16_tg256_body<T, 2>(
          out, x, gate_w, gate_s, up_w, up_s, exp_id, ps, toks, out_row,
          valid_rows, K, N, limit, tid, sub_lane, sh_x);
      break;
    case 3:
      dsv41_moe_gu_sub16_tg256_body<T, 3>(
          out, x, gate_w, gate_s, up_w, up_s, exp_id, ps, toks, out_row,
          valid_rows, K, N, limit, tid, sub_lane, sh_x);
      break;
    case 4:
      dsv41_moe_gu_sub16_tg256_body<T, 4>(
          out, x, gate_w, gate_s, up_w, up_s, exp_id, ps, toks, out_row,
          valid_rows, K, N, limit, tid, sub_lane, sh_x);
      break;
  }
}

template [[host_name("dsv41_mxfp4_moe_gate_up_swiglu_tg256_bfloat16_t")]]
[[kernel]] void dsv41_mxfp4_moe_gate_up_swiglu_tg256<bfloat16_t>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, const device uint32_t *, const device uint8_t *,
    const device int *, const device int *, constant int &, constant int &,
    constant int &, constant float &, uint3, uint, uint, uint);
template [[host_name("dsv41_mxfp4_moe_gate_up_swiglu_tg256_half")]]
[[kernel]] void dsv41_mxfp4_moe_gate_up_swiglu_tg256<half>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, const device uint32_t *, const device uint8_t *,
    const device int *, const device int *, constant int &, constant int &,
    constant int &, constant float &, uint3, uint, uint, uint);
template [[host_name("dsv41_mxfp4_moe_gate_up_swiglu_tg256_sub16_bfloat16_t")]]
[[kernel]] void dsv41_mxfp4_moe_gate_up_swiglu_tg256_sub16<bfloat16_t>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, const device uint32_t *, const device uint8_t *,
    const device int *, const device int *, constant int &, constant int &,
    constant int &, constant float &, uint3, uint, uint, uint);
template [[host_name("dsv41_mxfp4_moe_gate_up_swiglu_tg256_sub16_half")]]
[[kernel]] void dsv41_mxfp4_moe_gate_up_swiglu_tg256_sub16<half>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, const device uint32_t *, const device uint8_t *,
    const device int *, const device int *, constant int &, constant int &,
    constant int &, constant float &, uint3, uint, uint, uint);

template <typename T, int MV>
inline void dsv41_moe_gu_sub16_k1024_tg256_body(
    device T *out,
    const device T *x,
    const device uint32_t *gate_w,
    const device uint8_t *gate_s,
    const device uint32_t *up_w,
    const device uint8_t *up_s,
    int exp_id,
    thread const int *ps,
    thread const int *toks,
    int out_row,
    int K,
    int N,
    float limit,
    uint tid,
    uint sub_lane,
    threadgroup T (*sh_x)[1024]) {
  const int w_words = K >> 3;
  const int s_groups = K >> 5;
  const device uint32_t *gwp =
      gate_w + (int64_t(exp_id) * N + out_row) * w_words + int(sub_lane);
  const device uint32_t *uwp =
      up_w + (int64_t(exp_id) * N + out_row) * w_words + int(sub_lane);
  const device uint8_t *gsp =
      gate_s + (int64_t(exp_id) * N + out_row) * s_groups + (int(sub_lane) >> 2);
  const device uint8_t *usp =
      up_s + (int64_t(exp_id) * N + out_row) * s_groups + (int(sub_lane) >> 2);

  float ga[MV][2];
  float ua[MV][2];
#pragma clang loop unroll(full)
  for (int m = 0; m < MV; ++m) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; ++r) {
      ga[m][r] = 0.0f;
      ua[m][r] = 0.0f;
    }
  }

  for (int kt = 0; kt < K; kt += 1024) {
#pragma clang loop unroll(full)
    for (int m = 0; m < MV; ++m) {
      const device vec<T, 4> *src4 = reinterpret_cast<const device vec<T, 4> *>(
          x + int64_t(toks[m]) * K + kt);
      threadgroup vec<T, 4> *dst4 =
          reinterpret_cast<threadgroup vec<T, 4> *>(sh_x[m]);
      dst4[tid] = src4[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ks = 0; ks < 1024; ks += 128) {
      const int lb = ks + int(sub_lane) * 8;
#pragma clang loop unroll(full)
      for (int r = 0; r < 2; ++r) {
        const uint32_t gq = gwp[r * w_words];
        const uint32_t uq = uwp[r * w_words];
        const float gsc = dsv41_decode_ue8m0(gsp[r * s_groups]) * 16384.0f;
        const float usc = dsv41_decode_ue8m0(usp[r * s_groups]) * 16384.0f;
        float w8[8];
        float dg[MV];
        float du[MV];
#pragma clang loop unroll(full)
        for (int m = 0; m < MV; ++m) {
          dg[m] = 0.0f;
          du[m] = 0.0f;
        }
        dsv41_unpack_fp4x8(gq, w8);
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
          for (int m = 0; m < MV; ++m) {
            dg[m] = fma(float(sh_x[m][lb + i]), w8[i], dg[m]);
          }
        }
        dsv41_unpack_fp4x8(uq, w8);
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
          for (int m = 0; m < MV; ++m) {
            du[m] = fma(float(sh_x[m][lb + i]), w8[i], du[m]);
          }
        }
#pragma clang loop unroll(full)
        for (int m = 0; m < MV; ++m) {
          ga[m][r] = fma(dg[m], gsc, ga[m][r]);
          ua[m][r] = fma(du[m], usc, ua[m][r]);
        }
      }
      gwp += 16;
      uwp += 16;
      gsp += 4;
      usp += 4;
    }
    if (kt + 1024 < K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

#pragma clang loop unroll(full)
  for (int m = 0; m < MV; ++m) {
    device T *dst = out + int64_t(ps[m]) * N + out_row;
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; ++r) {
      float gv = ga[m][r];
      float uv = ua[m][r];
      gv += simd_shuffle_xor(gv, 8u);
      gv += simd_shuffle_xor(gv, 4u);
      gv += simd_shuffle_xor(gv, 2u);
      gv += simd_shuffle_xor(gv, 1u);
      uv += simd_shuffle_xor(uv, 8u);
      uv += simd_shuffle_xor(uv, 4u);
      uv += simd_shuffle_xor(uv, 2u);
      uv += simd_shuffle_xor(uv, 1u);
      if (sub_lane == 0u) {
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

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void
dsv41_mxfp4_moe_gate_up_swiglu_tg256_sub16_k1024(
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
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  (void)sg;
  (void)lane;
  const int chunk = int(tg_pos.y);
  const int exp_id = chunk_expert[chunk];
  if (exp_id < 0 || int(tg_pos.x) * 32 >= N) {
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
  const uint half_sg = tid >> 4;
  const uint sub_lane = tid & 15u;
  const int out_row = int(tg_pos.x) * 32 + int(half_sg) * 2;
  alignas(16) threadgroup T sh_x[4][1024];
  switch (n_valid) {
    case 1:
      dsv41_moe_gu_sub16_k1024_tg256_body<T, 1>(
          out, x, gate_w, gate_s, up_w, up_s, exp_id, ps, toks, out_row,
          K, N, limit, tid, sub_lane, sh_x);
      break;
    case 2:
      dsv41_moe_gu_sub16_k1024_tg256_body<T, 2>(
          out, x, gate_w, gate_s, up_w, up_s, exp_id, ps, toks, out_row,
          K, N, limit, tid, sub_lane, sh_x);
      break;
    case 3:
      dsv41_moe_gu_sub16_k1024_tg256_body<T, 3>(
          out, x, gate_w, gate_s, up_w, up_s, exp_id, ps, toks, out_row,
          K, N, limit, tid, sub_lane, sh_x);
      break;
    case 4:
      dsv41_moe_gu_sub16_k1024_tg256_body<T, 4>(
          out, x, gate_w, gate_s, up_w, up_s, exp_id, ps, toks, out_row,
          K, N, limit, tid, sub_lane, sh_x);
      break;
  }
}

template [[host_name("dsv41_mxfp4_moe_gate_up_swiglu_tg256_sub16_k1024_bfloat16_t")]]
[[kernel]] void dsv41_mxfp4_moe_gate_up_swiglu_tg256_sub16_k1024<bfloat16_t>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, const device uint32_t *, const device uint8_t *,
    const device int *, const device int *, constant int &, constant int &,
    constant int &, constant float &, uint3, uint, uint, uint);
template [[host_name("dsv41_mxfp4_moe_gate_up_swiglu_tg256_sub16_k1024_half")]]
[[kernel]] void dsv41_mxfp4_moe_gate_up_swiglu_tg256_sub16_k1024<half>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, const device uint32_t *, const device uint8_t *,
    const device int *, const device int *, constant int &, constant int &,
    constant int &, constant float &, uint3, uint, uint, uint);

template <typename T>
inline void dsv41_moe_gu_tg256_k1024_mv1_body(
    device T *out,
    const device T *x,
    const device uint32_t *gate_w,
    const device uint8_t *gate_s,
    const device uint32_t *up_w,
    const device uint8_t *up_s,
    int exp_id,
    int p0,
    int tok0,
    int out_row,
    int K,
    int N,
    float limit,
    uint lane) {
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
  const device T *xp = x + int64_t(tok0) * K + int(lane) * 16;

  float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int k = 0; k < K; k += 512) {
    const device vec<T, 4> *xp4 =
        reinterpret_cast<const device vec<T, 4> *>(xp + k);
    const vec<T, 4> vx0 = xp4[0];
    const vec<T, 4> vx1 = xp4[1];
    const vec<T, 4> vx2 = xp4[2];
    const vec<T, 4> vx3 = xp4[3];
    float xv[16];
    xv[0] = float(vx0[0]);
    xv[1] = float(vx0[1]);
    xv[2] = float(vx0[2]);
    xv[3] = float(vx0[3]);
    xv[4] = float(vx1[0]);
    xv[5] = float(vx1[1]);
    xv[6] = float(vx1[2]);
    xv[7] = float(vx1[3]);
    xv[8] = float(vx2[0]);
    xv[9] = float(vx2[1]);
    xv[10] = float(vx2[2]);
    xv[11] = float(vx2[3]);
    xv[12] = float(vx3[0]);
    xv[13] = float(vx3[1]);
    xv[14] = float(vx3[2]);
    xv[15] = float(vx3[3]);

#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const uint2 gq = gwp[r * w_vec_words];
      const uint2 uq = uwp[r * w_vec_words];
      const float gsc = dsv41_decode_ue8m0(gsp[r * s_groups]) * 16384.0f;
      const float usc = dsv41_decode_ue8m0(usp[r * s_groups]) * 16384.0f;
      float w8[8];
      float dg = 0.0f;
      float du = 0.0f;
      dsv41_unpack_fp4x8(gq.x, w8);
#pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        dg = fma(xv[i], w8[i], dg);
      }
      dsv41_unpack_fp4x8(gq.y, w8);
#pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        dg = fma(xv[8 + i], w8[i], dg);
      }
      dsv41_unpack_fp4x8(uq.x, w8);
#pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        du = fma(xv[i], w8[i], du);
      }
      dsv41_unpack_fp4x8(uq.y, w8);
#pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        du = fma(xv[8 + i], w8[i], du);
      }
      ga[r] = fma(dg, gsc, ga[r]);
      ua[r] = fma(du, usc, ua[r]);
    }
    gwp += 32;
    uwp += 32;
    gsp += 16;
    usp += 16;
  }

  device T *dst = out + int64_t(p0) * N + out_row;
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    float gv = simd_sum(ga[r]);
    float uv = simd_sum(ua[r]);
    if (lane == 0u) {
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

template <typename T, int MV, bool UNROLL_R>
inline void dsv41_moe_gu_tg256_k1024_body(
    device T *out,
    const device T *x,
    const device uint32_t *gate_w,
    const device uint8_t *gate_s,
    const device uint32_t *up_w,
    const device uint8_t *up_s,
    int exp_id,
    thread const int *ps,
    thread const int *toks,
    int out_row,
    int K,
    int N,
    float limit,
    uint tid,
    uint lane,
    threadgroup T (*sh_x)[1024]) {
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

  float ga[MV][4];
  float ua[MV][4];
#pragma clang loop unroll(full)
  for (int m = 0; m < MV; ++m) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      ga[m][r] = 0.0f;
      ua[m][r] = 0.0f;
    }
  }

  for (int kt = 0; kt < K; kt += 1024) {
#pragma clang loop unroll(full)
    for (int m = 0; m < MV; ++m) {
      const device vec<T, 4> *src4 = reinterpret_cast<const device vec<T, 4> *>(
          x + int64_t(toks[m]) * K + kt);
      threadgroup vec<T, 4> *dst4 =
          reinterpret_cast<threadgroup vec<T, 4> *>(sh_x[m]);
      dst4[tid] = src4[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ks = 0; ks < 1024; ks += 512) {
      const int lb = ks + int(lane) * 16;
      if constexpr (UNROLL_R) {
        float xv[MV][16];
#pragma clang loop unroll(full)
        for (int m = 0; m < MV; ++m) {
#pragma clang loop unroll(full)
          for (int i = 0; i < 16; ++i) {
            xv[m][i] = float(sh_x[m][lb + i]);
          }
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          const uint2 gq = gwp[r * w_vec_words];
          const uint2 uq = uwp[r * w_vec_words];
          const float gsc = dsv41_decode_ue8m0(gsp[r * s_groups]) * 16384.0f;
          const float usc = dsv41_decode_ue8m0(usp[r * s_groups]) * 16384.0f;
          float w8[8];
          float dg[MV];
          float du[MV];
#pragma clang loop unroll(full)
          for (int m = 0; m < MV; ++m) {
            dg[m] = 0.0f;
            du[m] = 0.0f;
          }
          dsv41_unpack_fp4x8(gq.x, w8);
#pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
            for (int m = 0; m < MV; ++m) {
              dg[m] = fma(xv[m][i], w8[i], dg[m]);
            }
          }
          dsv41_unpack_fp4x8(gq.y, w8);
#pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
            for (int m = 0; m < MV; ++m) {
              dg[m] = fma(xv[m][8 + i], w8[i], dg[m]);
            }
          }
          dsv41_unpack_fp4x8(uq.x, w8);
#pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
            for (int m = 0; m < MV; ++m) {
              du[m] = fma(xv[m][i], w8[i], du[m]);
            }
          }
          dsv41_unpack_fp4x8(uq.y, w8);
#pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
            for (int m = 0; m < MV; ++m) {
              du[m] = fma(xv[m][8 + i], w8[i], du[m]);
            }
          }
#pragma clang loop unroll(full)
          for (int m = 0; m < MV; ++m) {
            ga[m][r] = fma(dg[m], gsc, ga[m][r]);
            ua[m][r] = fma(du[m], usc, ua[m][r]);
          }
        }
      } else {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          const uint2 gq = gwp[r * w_vec_words];
          const uint2 uq = uwp[r * w_vec_words];
          const float gsc = dsv41_decode_ue8m0(gsp[r * s_groups]) * 16384.0f;
          const float usc = dsv41_decode_ue8m0(usp[r * s_groups]) * 16384.0f;
          float w8[8];
          float dg[MV];
          float du[MV];
#pragma clang loop unroll(full)
          for (int m = 0; m < MV; ++m) {
            dg[m] = 0.0f;
            du[m] = 0.0f;
          }
          dsv41_unpack_fp4x8(gq.x, w8);
#pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
            for (int m = 0; m < MV; ++m) {
              dg[m] = fma(float(sh_x[m][lb + i]), w8[i], dg[m]);
            }
          }
          dsv41_unpack_fp4x8(uq.x, w8);
#pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
            for (int m = 0; m < MV; ++m) {
              du[m] = fma(float(sh_x[m][lb + i]), w8[i], du[m]);
            }
          }
          dsv41_unpack_fp4x8(gq.y, w8);
#pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
            for (int m = 0; m < MV; ++m) {
              dg[m] = fma(float(sh_x[m][lb + 8 + i]), w8[i], dg[m]);
            }
          }
          dsv41_unpack_fp4x8(uq.y, w8);
#pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
            for (int m = 0; m < MV; ++m) {
              du[m] = fma(float(sh_x[m][lb + 8 + i]), w8[i], du[m]);
            }
          }
#pragma clang loop unroll(full)
          for (int m = 0; m < MV; ++m) {
            ga[m][r] = fma(dg[m], gsc, ga[m][r]);
            ua[m][r] = fma(du[m], usc, ua[m][r]);
          }
        }
      }
      gwp += 32;
      uwp += 32;
      gsp += 16;
      usp += 16;
    }
    if (kt + 1024 < K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

#pragma clang loop unroll(full)
  for (int m = 0; m < MV; ++m) {
    device T *dst = out + int64_t(ps[m]) * N + out_row;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      float gv = simd_sum(ga[m][r]);
      float uv = simd_sum(ua[m][r]);
      if (lane == 0u) {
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

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void
dsv41_mxfp4_moe_gate_up_swiglu_tg256_k1024(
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
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int chunk = int(tg_pos.y);
  const int exp_id = chunk_expert[chunk];
  if (exp_id < 0 || int(tg_pos.x) * 32 >= N) {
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
  const int out_row = int(tg_pos.x) * 32 + int(sg) * 4;
  alignas(16) threadgroup T sh_x[4][1024];
  switch (n_valid) {
    case 1:
      dsv41_moe_gu_tg256_k1024_mv1_body<T>(
          out, x, gate_w, gate_s, up_w, up_s, exp_id, ps[0], toks[0], out_row,
          K, N, limit, lane);
      break;
    case 2:
      dsv41_moe_gu_tg256_k1024_body<T, 2, true>(
          out, x, gate_w, gate_s, up_w, up_s, exp_id, ps, toks, out_row,
          K, N, limit, tid, lane, sh_x);
      break;
    case 3:
      dsv41_moe_gu_tg256_k1024_body<T, 3, false>(
          out, x, gate_w, gate_s, up_w, up_s, exp_id, ps, toks, out_row,
          K, N, limit, tid, lane, sh_x);
      break;
    case 4:
      dsv41_moe_gu_tg256_k1024_body<T, 4, false>(
          out, x, gate_w, gate_s, up_w, up_s, exp_id, ps, toks, out_row,
          K, N, limit, tid, lane, sh_x);
      break;
  }
}

template [[host_name("dsv41_mxfp4_moe_gate_up_swiglu_tg256_k1024_bfloat16_t")]]
[[kernel]] void dsv41_mxfp4_moe_gate_up_swiglu_tg256_k1024<bfloat16_t>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, const device uint32_t *, const device uint8_t *,
    const device int *, const device int *, constant int &, constant int &,
    constant int &, constant float &, uint3, uint, uint, uint);
template [[host_name("dsv41_mxfp4_moe_gate_up_swiglu_tg256_k1024_half")]]
[[kernel]] void dsv41_mxfp4_moe_gate_up_swiglu_tg256_k1024<half>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, const device uint32_t *, const device uint8_t *,
    const device int *, const device int *, constant int &, constant int &,
    constant int &, constant float &, uint3, uint, uint, uint);

template <typename T, int MV, bool UNROLL_ROWS>
inline void dsv41_moe_dn_tg256_body(
    device T *out,
    const device T *inter,
    const device uint32_t *down_w,
    const device uint8_t *down_s,
    int exp_id,
    thread const int *ps,
    int out_row,
    int valid_rows,
    int K,
    int N,
    uint tid,
    uint sub_lane,
    threadgroup T (*sh_in)[264]) {
  const int w_words = K >> 3;
  const int s_groups = K >> 5;
  const int safe_row = (valid_rows > 0) ? out_row : 0;
  const device uint32_t *dwp =
      down_w + (int64_t(exp_id) * N + safe_row) * w_words + int(sub_lane);
  const device uint8_t *dsp =
      down_s + (int64_t(exp_id) * N + safe_row) * s_groups + (int(sub_lane) >> 2);

  float da[MV][4];
#pragma clang loop unroll(full)
  for (int m = 0; m < MV; ++m) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      da[m][r] = 0.0f;
    }
  }

  for (int kt = 0; kt < K; kt += 256) {
    const int rem = min(256, K - kt);
#pragma clang loop unroll(full)
    for (int m = 0; m < MV; ++m) {
      if (int(tid) < rem) {
        sh_in[m][tid] = inter[int64_t(ps[m]) * K + kt + int(tid)];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_rows > 0) {
      for (int ks = 0; ks < rem; ks += 128) {
        if (ks + int(sub_lane) * 8 < rem) {
          if (UNROLL_ROWS) {
            float xv[MV][8];
#pragma clang loop unroll(full)
            for (int m = 0; m < MV; ++m) {
#pragma clang loop unroll(full)
              for (int i = 0; i < 8; ++i) {
                xv[m][i] = float(sh_in[m][ks + int(sub_lane) * 8 + i]);
              }
            }
            if (valid_rows == 4) {
#pragma clang loop unroll(full)
              for (int r = 0; r < 4; ++r) {
                const uint32_t dq = dwp[r * w_words];
                const float dsc = dsv41_decode_ue8m0(dsp[r * s_groups]) * 16384.0f;
                float w8[8];
                dsv41_unpack_fp4x8(dq, w8);
                float dd[MV];
#pragma clang loop unroll(full)
                for (int m = 0; m < MV; ++m) {
                  dd[m] = 0.0f;
                }
#pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
                  for (int m = 0; m < MV; ++m) {
                    dd[m] = fma(xv[m][i], w8[i], dd[m]);
                  }
                }
#pragma clang loop unroll(full)
                for (int m = 0; m < MV; ++m) {
                  da[m][r] = fma(dd[m], dsc, da[m][r]);
                }
              }
            } else {
              for (int r = 0; r < valid_rows; ++r) {
                const uint32_t dq = dwp[r * w_words];
                const float dsc = dsv41_decode_ue8m0(dsp[r * s_groups]) * 16384.0f;
                float w8[8];
                dsv41_unpack_fp4x8(dq, w8);
                float dd[MV];
#pragma clang loop unroll(full)
                for (int m = 0; m < MV; ++m) {
                  dd[m] = 0.0f;
                }
#pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
                  for (int m = 0; m < MV; ++m) {
                    dd[m] = fma(xv[m][i], w8[i], dd[m]);
                  }
                }
#pragma clang loop unroll(full)
                for (int m = 0; m < MV; ++m) {
                  da[m][r] = fma(dd[m], dsc, da[m][r]);
                }
              }
            }
          } else {
            // Unroll r in 0..3 while skipping xv[MV][8] for MV >= 3 so 256-thread TGs keep da in registers without stack spills.
            const int lb = ks + int(sub_lane) * 8;
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
              if (valid_rows == 4 || r < valid_rows) {
                const uint32_t dq = dwp[r * w_words];
                const float dsc = dsv41_decode_ue8m0(dsp[r * s_groups]) * 16384.0f;
                float w8[8];
                dsv41_unpack_fp4x8(dq, w8);
                float dd[MV];
#pragma clang loop unroll(full)
                for (int m = 0; m < MV; ++m) {
                  dd[m] = 0.0f;
                }
#pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
                  for (int m = 0; m < MV; ++m) {
                    dd[m] = fma(float(sh_in[m][lb + i]), w8[i], dd[m]);
                  }
                }
#pragma clang loop unroll(full)
                for (int m = 0; m < MV; ++m) {
                  da[m][r] = fma(dd[m], dsc, da[m][r]);
                }
              }
            }
          }
        }
        dwp += 16;
        dsp += 4;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (valid_rows > 0) {
#pragma clang loop unroll(full)
    for (int m = 0; m < MV; ++m) {
      device T *dst = out + int64_t(ps[m]) * N + out_row;
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        float v = da[m][r];
        v += simd_shuffle_xor(v, 8u);
        v += simd_shuffle_xor(v, 4u);
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 1u);
        if (sub_lane == 0u && r < valid_rows) {
          dst[r] = T(v);
        }
      }
    }
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void dsv41_mxfp4_moe_down_tg256(
    device T *out [[buffer(0)]],
    const device T *inter [[buffer(1)]],
    const device uint32_t *down_w [[buffer(2)]],
    const device uint8_t *down_s [[buffer(3)]],
    const device int *chunk_expert [[buffer(4)]],
    const device int *chunk_pairs [[buffer(5)]],
    constant int &K [[buffer(6)]],
    constant int &N [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int chunk = int(tg_pos.y);
  const int exp_id = chunk_expert[chunk];
  if (exp_id < 0 || int(tg_pos.x) * 64 >= N) {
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
  const uint sub_sg = lane >> 4;
  const uint sub_lane = lane & 15u;
  const int out_row = int(tg_pos.x) * 64 + int(sg) * 8 + int(sub_sg) * 4;
  const int valid_rows = (out_row < N) ? min(4, N - out_row) : 0;
  threadgroup T sh_in[4][264];
  switch (n_valid) {
    case 1:
      dsv41_moe_dn_tg256_body<T, 1, true>(
          out, inter, down_w, down_s, exp_id, ps, out_row, valid_rows, K, N,
          tid, sub_lane, sh_in);
      break;
    case 2:
      dsv41_moe_dn_tg256_body<T, 2, true>(
          out, inter, down_w, down_s, exp_id, ps, out_row, valid_rows, K, N,
          tid, sub_lane, sh_in);
      break;
    case 3:
      dsv41_moe_dn_tg256_body<T, 3, false>(
          out, inter, down_w, down_s, exp_id, ps, out_row, valid_rows, K, N,
          tid, sub_lane, sh_in);
      break;
    case 4:
      dsv41_moe_dn_tg256_body<T, 4, false>(
          out, inter, down_w, down_s, exp_id, ps, out_row, valid_rows, K, N,
          tid, sub_lane, sh_in);
      break;
  }
}

template [[host_name("dsv41_mxfp4_moe_down_tg256_bfloat16_t")]]
[[kernel]] void dsv41_mxfp4_moe_down_tg256<bfloat16_t>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, const device int *, const device int *,
    constant int &, constant int &, uint3, uint, uint, uint);
template [[host_name("dsv41_mxfp4_moe_down_tg256_half")]]
[[kernel]] void dsv41_mxfp4_moe_down_tg256<half>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, const device int *, const device int *,
    constant int &, constant int &, uint3, uint, uint, uint);

template <typename T, int MV, bool UNROLL_ROWS>
inline void dsv41_moe_dn_k1152_tg256_body(
    device T *out,
    const device T *inter,
    const device uint32_t *down_w,
    const device uint8_t *down_s,
    int exp_id,
    thread const int *ps,
    int out_row,
    int N,
    uint tid,
    uint sub_lane,
    threadgroup T (*sh_in)[1152]) {
  constexpr int K = 1152;
  constexpr int w_words = 144;
  constexpr int s_groups = 36;
#pragma clang loop unroll(full)
  for (int m = 0; m < MV; ++m) {
    const device vec<T, 4> *src4 =
        reinterpret_cast<const device vec<T, 4> *>(inter + int64_t(ps[m]) * K);
    threadgroup vec<T, 4> *dst4 =
        reinterpret_cast<threadgroup vec<T, 4> *>(sh_in[m]);
    dst4[tid] = src4[tid];
    if (tid < 32u) {
      dst4[256u + tid] = src4[256u + tid];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device uint32_t *dwp =
      down_w + (int64_t(exp_id) * N + out_row) * w_words + int(sub_lane);
  const device uint8_t *dsp =
      down_s + (int64_t(exp_id) * N + out_row) * s_groups + (int(sub_lane) >> 2);

  float da[MV][4];
#pragma clang loop unroll(full)
  for (int m = 0; m < MV; ++m) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      da[m][r] = 0.0f;
    }
  }

  for (int ks = 0; ks < K; ks += 128) {
    const int lb = ks + int(sub_lane) * 8;
    if (UNROLL_ROWS) {
      float xv[MV][8];
#pragma clang loop unroll(full)
      for (int m = 0; m < MV; ++m) {
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
          xv[m][i] = float(sh_in[m][lb + i]);
        }
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        const uint32_t dq = dwp[r * w_words];
        const float dsc = dsv41_decode_ue8m0(dsp[r * s_groups]) * 16384.0f;
        float w8[8];
        dsv41_unpack_fp4x8(dq, w8);
        float dd[MV];
#pragma clang loop unroll(full)
        for (int m = 0; m < MV; ++m) {
          dd[m] = 0.0f;
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
          for (int m = 0; m < MV; ++m) {
            dd[m] = fma(xv[m][i], w8[i], dd[m]);
          }
        }
#pragma clang loop unroll(full)
        for (int m = 0; m < MV; ++m) {
          da[m][r] = fma(dd[m], dsc, da[m][r]);
        }
      }
    } else {
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        const uint32_t dq = dwp[r * w_words];
        const float dsc = dsv41_decode_ue8m0(dsp[r * s_groups]) * 16384.0f;
        float w8[8];
        dsv41_unpack_fp4x8(dq, w8);
        float dd[MV];
#pragma clang loop unroll(full)
        for (int m = 0; m < MV; ++m) {
          dd[m] = 0.0f;
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
#pragma clang loop unroll(full)
          for (int m = 0; m < MV; ++m) {
            dd[m] = fma(float(sh_in[m][lb + i]), w8[i], dd[m]);
          }
        }
#pragma clang loop unroll(full)
        for (int m = 0; m < MV; ++m) {
          da[m][r] = fma(dd[m], dsc, da[m][r]);
        }
      }
    }
    dwp += 16;
    dsp += 4;
  }

#pragma clang loop unroll(full)
  for (int m = 0; m < MV; ++m) {
    device T *dst = out + int64_t(ps[m]) * N + out_row;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      float v = da[m][r];
      v += simd_shuffle_xor(v, 8u);
      v += simd_shuffle_xor(v, 4u);
      v += simd_shuffle_xor(v, 2u);
      v += simd_shuffle_xor(v, 1u);
      if (sub_lane == 0u) {
        dst[r] = T(v);
      }
    }
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void dsv41_mxfp4_moe_down_tg256_k1152(
    device T *out [[buffer(0)]],
    const device T *inter [[buffer(1)]],
    const device uint32_t *down_w [[buffer(2)]],
    const device uint8_t *down_s [[buffer(3)]],
    const device int *chunk_expert [[buffer(4)]],
    const device int *chunk_pairs [[buffer(5)]],
    constant int &K [[buffer(6)]],
    constant int &N [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  (void)K;
  const int chunk = int(tg_pos.y);
  const int exp_id = chunk_expert[chunk];
  if (exp_id < 0 || int(tg_pos.x) * 64 >= N) {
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
  const uint sub_sg = lane >> 4;
  const uint sub_lane = lane & 15u;
  const int out_row = int(tg_pos.x) * 64 + int(sg) * 8 + int(sub_sg) * 4;
  alignas(16) threadgroup T sh_in[4][1152];
  switch (n_valid) {
    case 1:
      dsv41_moe_dn_k1152_tg256_body<T, 1, true>(
          out, inter, down_w, down_s, exp_id, ps, out_row, N, tid, sub_lane, sh_in);
      break;
    case 2:
      dsv41_moe_dn_k1152_tg256_body<T, 2, true>(
          out, inter, down_w, down_s, exp_id, ps, out_row, N, tid, sub_lane, sh_in);
      break;
    case 3:
      dsv41_moe_dn_k1152_tg256_body<T, 3, false>(
          out, inter, down_w, down_s, exp_id, ps, out_row, N, tid, sub_lane, sh_in);
      break;
    case 4:
      dsv41_moe_dn_k1152_tg256_body<T, 4, false>(
          out, inter, down_w, down_s, exp_id, ps, out_row, N, tid, sub_lane, sh_in);
      break;
  }
}

template [[host_name("dsv41_mxfp4_moe_down_tg256_k1152_bfloat16_t")]]
[[kernel]] void dsv41_mxfp4_moe_down_tg256_k1152<bfloat16_t>(
    device bfloat16_t *, const device bfloat16_t *, const device uint32_t *,
    const device uint8_t *, const device int *, const device int *,
    constant int &, constant int &, uint3, uint, uint, uint);
template [[host_name("dsv41_mxfp4_moe_down_tg256_k1152_half")]]
[[kernel]] void dsv41_mxfp4_moe_down_tg256_k1152<half>(
    device half *, const device half *, const device uint32_t *,
    const device uint8_t *, const device int *, const device int *,
    constant int &, constant int &, uint3, uint, uint, uint);

template <typename T>
[[kernel]] void dsv41_moe_combine(
    device T *out [[buffer(0)]],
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
  const int d0 = (int(tg_pos.x) * 256 + int(tid)) * 8;
  if (tok >= T_tokens || d0 >= D) {
    return;
  }
  const int base_p = tok * top_k;
  if (((D & 7) == 0) && (d0 + 7 < D)) {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < top_k; ++s) {
      const int slot = pair_to_out[base_p + s];
      const float w = scores[base_p + s];
      const device vec<T, 4> *ep =
          reinterpret_cast<const device vec<T, 4> *>(
              expert_out + int64_t(slot) * D + d0);
      const vec<T, 4> e0 = ep[0];
      const vec<T, 4> e1 = ep[1];
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
        acc[i] += float(e0[i]) * w;
        acc[4 + i] += float(e1[i]) * w;
      }
    }
    if (has_shared != 0) {
      const device vec<T, 4> *sp =
          reinterpret_cast<const device vec<T, 4> *>(
              shared_out + int64_t(tok) * D + d0);
      const vec<T, 4> s0 = sp[0];
      const vec<T, 4> s1 = sp[1];
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
        acc[i] += float(s0[i]);
        acc[4 + i] += float(s1[i]);
      }
    }
    vec<T, 4> o0;
    vec<T, 4> o1;
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      o0[i] = T(acc[i]);
      o1[i] = T(acc[4 + i]);
    }
    device vec<T, 4> *op =
        reinterpret_cast<device vec<T, 4> *>(out + int64_t(tok) * D + d0);
    op[0] = o0;
    op[1] = o1;
  } else {
    const int d_end = min(D, d0 + 8);
    for (int d = d0; d < d_end; ++d) {
      float acc = 0.0f;
      for (int s = 0; s < top_k; ++s) {
        const int slot = pair_to_out[base_p + s];
        acc += float(expert_out[int64_t(slot) * D + d]) * scores[base_p + s];
      }
      if (has_shared != 0) {
        acc += float(shared_out[int64_t(tok) * D + d]);
      }
      out[int64_t(tok) * D + d] = T(acc);
    }
  }
}

template [[host_name("dsv41_moe_combine_bfloat16_t")]]
[[kernel]] void dsv41_moe_combine<bfloat16_t>(
    device bfloat16_t *, const device bfloat16_t *, const device float *,
    const device int *, const device bfloat16_t *, constant int &,
    constant int &, constant int &, constant int &, uint3, uint);
template [[host_name("dsv41_moe_combine_half")]]
[[kernel]] void dsv41_moe_combine<half>(
    device half *, const device half *, const device float *,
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
    const int sb = dsv41_ue8m0_from_scaled_amax(amax / 6.0f);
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
    const int sb = dsv41_ue8m0_from_scaled_amax(amax / 6.0f);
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
    const device T *bias [[buffer(2)]],
    constant int &bias_row_stride [[buffer(3)]],
    constant int &bias_col_stride [[buffer(4)]],
    constant int &has_bias [[buffer(5)]],
    constant int &V_row_stride [[buffer(6)]],
    constant int &V_col_stride [[buffer(7)]],
    constant int &V_eff [[buffer(8)]],
    constant int &vocab_offset [[buffer(9)]],
    constant int &use_vec8 [[buffer(10)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int row = int(tg_pos.x);
  const device T *row_ptr = logits + int64_t(row) * int64_t(V_row_stride);
  const device T *bias_ptr =
      (has_bias != 0) ? (bias + int64_t(row) * int64_t(bias_row_stride)) : row_ptr;

  float v1 = -INFINITY;
  int i1 = 0x7FFFFFFF;
  float v2 = -INFINITY;
  int i2 = 0x7FFFFFFF;

  if (use_vec8 != 0) {
    const int vec_limit = V_eff & ~7;
    for (int col = int(tid) * 8; col < vec_limit; col += 256 * 8) {
      const Vec8<T> lv = *reinterpret_cast<const device Vec8<T> *>(row_ptr + col);
      Vec8<T> bv;
      if (has_bias != 0) {
        bv = *reinterpret_cast<const device Vec8<T> *>(bias_ptr + col);
      }
      float vals[8];
      vals[0] = float(lv.x[0]);
      vals[1] = float(lv.x[1]);
      vals[2] = float(lv.x[2]);
      vals[3] = float(lv.x[3]);
      vals[4] = float(lv.y[0]);
      vals[5] = float(lv.y[1]);
      vals[6] = float(lv.y[2]);
      vals[7] = float(lv.y[3]);
      if (has_bias != 0) {
        vals[0] += float(bv.x[0]);
        vals[1] += float(bv.x[1]);
        vals[2] += float(bv.x[2]);
        vals[3] += float(bv.x[3]);
        vals[4] += float(bv.y[0]);
        vals[5] += float(bv.y[1]);
        vals[6] += float(bv.y[2]);
        vals[7] += float(bv.y[3]);
      }
#pragma clang loop unroll(full)
      for (int j = 0; j < 8; ++j) {
        const float v = vals[j];
        const int c = col + j;
        if (v > v1 || (v == v1 && c < i1)) {
          v2 = v1;
          i2 = i1;
          v1 = v;
          i1 = c;
        } else if (v > v2 || (v == v2 && c < i2)) {
          v2 = v;
          i2 = c;
        }
      }
    }
    for (int col = vec_limit + int(tid); col < V_eff; col += 256) {
      const float v = (has_bias != 0)
          ? (float(row_ptr[col]) + float(bias_ptr[col]))
          : float(row_ptr[col]);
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
  } else {
    for (int col = int(tid); col < V_eff; col += 256) {
      const float v = (has_bias != 0)
          ? (float(row_ptr[int64_t(col) * V_col_stride]) +
             float(bias_ptr[int64_t(col) * bias_col_stride]))
          : float(row_ptr[int64_t(col) * V_col_stride]);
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
    device int *, const device bfloat16_t *, const device bfloat16_t *,
    constant int &, constant int &, constant int &, constant int &,
    constant int &, constant int &, constant int &, constant int &,
    uint3, uint, uint, uint);
template [[host_name("dsv41_top2_argmax_half")]]
[[kernel]] void dsv41_top2_argmax<half>(
    device int *, const device half *, const device half *,
    constant int &, constant int &, constant int &, constant int &,
    constant int &, constant int &, constant int &, constant int &,
    uint3, uint, uint, uint);
template [[host_name("dsv41_top2_argmax_float")]]
[[kernel]] void dsv41_top2_argmax<float>(
    device int *, const device float *, const device float *,
    constant int &, constant int &, constant int &, constant int &,
    constant int &, constant int &, constant int &, constant int &,
    uint3, uint, uint, uint);

// ---------------------------------------------------------------------------
// 9. Fused 2-Stage Split-K HyperConnection + Collapse + RMSNorm & Expand
// ---------------------------------------------------------------------------

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void dsv41_hc_split_part1(
    device T *streams_out [[buffer(0)]],
    device T *collapsed_tmp [[buffer(1)]],
    device float *raw_part [[buffer(2)]],
    device float *sq_streams_part [[buffer(3)]],
    device float *sq_col_part [[buffer(4)]],
    device T *aux_out [[buffer(5)]],
    const device T *streams_in [[buffer(6)]],
    const device float *pre_in [[buffer(7)]],
    const device float *fn [[buffer(8)]],
    const device T *prev_x [[buffer(9)]],
    const device float *prev_post [[buffer(10)]],
    const device float *prev_comb [[buffer(11)]],
    constant int &T_toks [[buffer(12)]],
    constant int &H [[buffer(13)]],
    constant int &splits [[buffer(14)]],
    constant int &has_prev [[buffer(15)]],
    constant int &capture_aux [[buffer(16)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint sp = tg_pos.x;
  const uint tb = tg_pos.y;
  const uint t0 = tb * 4u;
  if (int(sp) >= splits || int(t0) >= T_toks) {
    return;
  }
  const uint n_toks = min(4u, uint(T_toks) - t0);
  const uint h0 = sp * 64u;
  const uint tok = tid >> 6;
  const uint col = tid & 63u;
  const uint gcol = h0 + col;
  const uint t = t0 + tok;

  threadgroup float sh_s[4][4][64];
  threadgroup float sh_sq_s[4][2];
  threadgroup float sh_sq_c[4][2];

  float sq_s = 0.0f;
  float sq_c = 0.0f;
  if (tok < n_toks) {
    float s_loc[4];
    if (has_prev != 0) {
      const float xv = float(prev_x[size_t(t) * size_t(H) + gcol]);
      float rv[4];
      float post_c[4];
      float comb_c[16];
#pragma clang loop unroll(full)
      for (int m = 0; m < 4; ++m) {
        rv[m] = float(
            streams_in[(size_t(t) * 4u + uint(m)) * size_t(H) + gcol]);
        post_c[m] = prev_post[size_t(t) * 4u + uint(m)];
      }
#pragma clang loop unroll(full)
      for (int k = 0; k < 16; ++k) {
        comb_c[k] = prev_comb[size_t(t) * 16u + uint(k)];
      }
      float aux_acc = 0.0f;
#pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        float acc = post_c[j] * xv;
#pragma clang loop unroll(full)
        for (int a = 0; a < 4; ++a) {
          acc = fma(comb_c[a * 4 + j], rv[a], acc);
        }
        const T bv = T(acc);
        streams_out[(size_t(t) * 4u + uint(j)) * size_t(H) + gcol] = bv;
        const float fv = float(bv);
        s_loc[j] = fv;
        sh_s[tok][j][col] = fv;
        sq_s = fma(fv, fv, sq_s);
        if (capture_aux != 0) {
          aux_acc += fv;
        }
      }
      if (capture_aux != 0) {
        aux_out[size_t(t) * size_t(H) + gcol] = T(0.25f * aux_acc);
      }
    } else {
      float aux_acc = 0.0f;
#pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        const T bv =
            streams_in[(size_t(t) * 4u + uint(j)) * size_t(H) + gcol];
        streams_out[(size_t(t) * 4u + uint(j)) * size_t(H) + gcol] = bv;
        const float fv = float(bv);
        s_loc[j] = fv;
        sh_s[tok][j][col] = fv;
        sq_s = fma(fv, fv, sq_s);
        if (capture_aux != 0) {
          aux_acc += fv;
        }
      }
      if (capture_aux != 0) {
        aux_out[size_t(t) * size_t(H) + gcol] = T(0.25f * aux_acc);
      }
    }
    float col_v = 0.0f;
#pragma clang loop unroll(full)
    for (int m = 0; m < 4; ++m) {
      col_v = fma(pre_in[size_t(t) * 4u + uint(m)], s_loc[m], col_v);
    }
    const T cb = T(col_v);
    collapsed_tmp[size_t(t) * size_t(H) + gcol] = cb;
    const float cf = float(cb);
    sq_c = cf * cf;
  }

  const float sg_sq_s = simd_sum(sq_s);
  const float sg_sq_c = simd_sum(sq_c);
  if (lane == 0u) {
    sh_sq_s[tok][col >> 5] = sg_sq_s;
    sh_sq_c[tok][col >> 5] = sg_sq_c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < n_toks) {
    const uint tt = t0 + tid;
    sq_streams_part[size_t(tt) * size_t(splits) + size_t(sp)] =
        sh_sq_s[tid][0] + sh_sq_s[tid][1];
    sq_col_part[size_t(tt) * size_t(splits) + size_t(sp)] =
        sh_sq_c[tid][0] + sh_sq_c[tid][1];
  }

  const uint m_idx = lane >> 3;
  const uint c8 = (lane & 7u) * 8u;
  const size_t fn_stream_off =
      size_t(m_idx) * size_t(H) + size_t(h0 + c8);
  const size_t fn_row_stride = 4u * size_t(H);
  float4 s0[4], s1[4];
  for (uint t_loc = 0u; t_loc < n_toks; ++t_loc) {
    s0[t_loc] = *reinterpret_cast<const threadgroup float4 *>(
        &sh_s[t_loc][m_idx][c8]);
    s1[t_loc] = *reinterpret_cast<const threadgroup float4 *>(
        &sh_s[t_loc][m_idx][c8 + 4u]);
  }

#pragma clang loop unroll(full)
  for (uint k = 0u; k < 3u; ++k) {
    const uint r = sg * 3u + k;
    const device float *fn_ptr =
        fn + size_t(r) * fn_row_stride + fn_stream_off;
    const float4 w0 = *reinterpret_cast<const device float4 *>(fn_ptr);
    const float4 w1 = *reinterpret_cast<const device float4 *>(fn_ptr + 4);
    for (uint t_loc = 0u; t_loc < n_toks; ++t_loc) {
      const float d = dot(w0, s0[t_loc]) + dot(w1, s1[t_loc]);
      const float tot = simd_sum(d);
      if (lane == 0u) {
        raw_part[(size_t(t0 + t_loc) * 24u + r) * size_t(splits) + size_t(sp)] =
            tot;
      }
    }
  }
}

template [[host_name("dsv41_hc_split_part1_bfloat16_t")]]
[[kernel]] void dsv41_hc_split_part1<bfloat16_t>(
    device bfloat16_t *, device bfloat16_t *, device float *, device float *,
    device float *, device bfloat16_t *, const device bfloat16_t *,
    const device float *, const device float *, const device bfloat16_t *,
    const device float *, const device float *, constant int &, constant int &,
    constant int &, constant int &, constant int &, uint3, uint, uint, uint);
template [[host_name("dsv41_hc_split_part1_half")]]
[[kernel]] void dsv41_hc_split_part1<half>(
    device half *, device half *, device float *, device float *, device float *,
    device half *, const device half *, const device float *,
    const device float *, const device half *, const device float *,
    const device float *, constant int &, constant int &, constant int &,
    constant int &, constant int &, uint3, uint, uint, uint);

template <typename T, typename W_T>
[[kernel, max_total_threads_per_threadgroup(256)]] void dsv41_hc_finalize_part2(
    device T *h_normed [[buffer(0)]],
    device float *pre_out [[buffer(1)]],
    device float *post_out [[buffer(2)]],
    device float *comb_out [[buffer(3)]],
    const device T *collapsed_tmp [[buffer(4)]],
    const device float *raw_part [[buffer(5)]],
    const device float *sq_streams_part [[buffer(6)]],
    const device float *sq_col_part [[buffer(7)]],
    const device float *scale [[buffer(8)]],
    const device float *base [[buffer(9)]],
    const device W_T *ln_weight [[buffer(10)]],
    constant int &H [[buffer(11)]],
    constant int &splits [[buffer(12)]],
    constant float &hc_eps [[buffer(13)]],
    constant float &norm_eps [[buffer(14)]],
    constant int &iters [[buffer(15)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tg_x = tg_pos.x;
  const uint t = tg_pos.y;
  if (tg_x == 0u) {
    threadgroup float sh_r[24];
    threadgroup float sh_inv_rms;
    if (sg == 0u) {
      float sq_s = 0.0f;
      for (int sp = int(lane); sp < splits; sp += 32) {
        sq_s += sq_streams_part[size_t(t) * size_t(splits) + size_t(sp)];
      }
      sq_s = simd_sum(sq_s);
      if (lane == 0u) {
        sh_inv_rms = metal::precise::rsqrt(sq_s / float(4 * H) + norm_eps);
      }
    }
#pragma clang loop unroll(full)
    for (uint k = 0u; k < 3u; ++k) {
      const uint r = sg * 3u + k;
      float acc = 0.0f;
      for (int sp = int(lane); sp < splits; sp += 32) {
        acc += raw_part[(size_t(t) * 24u + r) * size_t(splits) + size_t(sp)];
      }
      const float row_sum = simd_sum(acc);
      if (lane == 0u) {
        sh_r[r] = row_sum;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) {
      return;
    }

    const float my_r = (lane < 24u) ? (sh_r[lane] * sh_inv_rms) : 0.0f;

    if (lane < 4u) {
      const float vp = my_r * scale[0] + base[lane];
      pre_out[size_t(t) * 4u + lane] = (1.0f / (1.0f + metal::exp(-vp))) + hc_eps;
    } else if (lane < 8u) {
      const uint j = lane - 4u;
      const float vq = my_r * scale[1] + base[4u + j];
      post_out[size_t(t) * 4u + j] = 2.0f / (1.0f + metal::exp(-vq));
    }

    const float r_comb = simd_shuffle_down(my_r, 8u);
    const float z =
        (lane < 16u) ? (r_comb * scale[2] + base[8u + lane]) : 0.0f;
    float rmax = metal::max(z, simd_shuffle_xor(z, 1u));
    rmax = metal::max(rmax, simd_shuffle_xor(rmax, 2u));
    const float ex = metal::exp(z - rmax);
    float rsum = ex + simd_shuffle_xor(ex, 1u);
    rsum += simd_shuffle_xor(rsum, 2u);
    float m_val = (ex / rsum) + hc_eps;

    const int n_steps = 2 * iters - 1;
    for (int it = 0; it < n_steps; ++it) {
      if ((it & 1) == 0) {
        float csum = m_val + simd_shuffle_xor(m_val, 4u);
        csum += simd_shuffle_xor(csum, 8u);
        m_val = m_val / (csum + hc_eps);
      } else {
        float rsum_s = m_val + simd_shuffle_xor(m_val, 1u);
        rsum_s += simd_shuffle_xor(rsum_s, 2u);
        m_val = m_val / (rsum_s + hc_eps);
      }
    }
    if (lane < 16u) {
      comb_out[size_t(t) * 16u + lane] = m_val;
    }
  } else {
    threadgroup float tg_inv_c;
    if (tid < 32u) {
      float sq_c = 0.0f;
      for (int sp = int(tid); sp < splits; sp += 32) {
        sq_c += sq_col_part[size_t(t) * size_t(splits) + size_t(sp)];
      }
      sq_c = simd_sum(sq_c);
      if (tid == 0u) {
        tg_inv_c = metal::precise::rsqrt(sq_c / float(H) + norm_eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint col_base = (tg_x - 1u) * 2048u + tid * 8u;
    if (col_base + 7u < uint(H)) {
      const Vec8<T> cv = *reinterpret_cast<const device Vec8<T> *>(
          collapsed_tmp + size_t(t) * size_t(H) + col_base);
      const Vec8<W_T> wv = *reinterpret_cast<const device Vec8<W_T> *>(
          ln_weight + col_base);
      Vec8<T> outv;
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
        const T n0 = T(float(cv.x[i]) * tg_inv_c);
        const T n1 = T(float(cv.y[i]) * tg_inv_c);
        outv.x[i] = T(float(n0) * float(wv.x[i]));
        outv.y[i] = T(float(n1) * float(wv.y[i]));
      }
      *reinterpret_cast<device Vec8<T> *>(
          h_normed + size_t(t) * size_t(H) + col_base) = outv;
    } else if (col_base < uint(H)) {
      const uint lim = min(8u, uint(H) - col_base);
      for (uint i = 0u; i < lim; ++i) {
        const uint col = col_base + i;
        const T normed = T(float(collapsed_tmp[size_t(t) * size_t(H) + col]) * tg_inv_c);
        h_normed[size_t(t) * size_t(H) + col] = T(float(normed) * float(ln_weight[col]));
      }
    }
  }
}

#define instantiate_dsv41_hc_finalize_part2(t_type, w_type)                      \
  template [[host_name("dsv41_hc_finalize_part2_" #t_type "_" #w_type)]]         \
  [[kernel]] void dsv41_hc_finalize_part2<t_type, w_type>(                       \
      device t_type *, device float *, device float *, device float *,           \
      const device t_type *, const device float *, const device float *,         \
      const device float *, const device float *, const device float *,          \
      const device w_type *, constant int &, constant int &, constant float &,   \
      constant float &, constant int &, uint3, uint, uint, uint);

instantiate_dsv41_hc_finalize_part2(bfloat16_t, bfloat16_t);
instantiate_dsv41_hc_finalize_part2(bfloat16_t, float);
instantiate_dsv41_hc_finalize_part2(half, half);
instantiate_dsv41_hc_finalize_part2(half, float);

// Small-M coalesced HyperConnection kernels (1 token/TG, 128 cols/TG, packed reduction).
template <typename T, typename FN_T>
[[kernel, max_total_threads_per_threadgroup(128)]] void dsv41_hc_split_part1_small(
    device T *streams_out [[buffer(0)]],
    device T *collapsed_tmp [[buffer(1)]],
    device float *red_part [[buffer(2)]],
    device T *aux_out [[buffer(3)]],
    const device T *streams_in [[buffer(4)]],
    const device float *pre_in [[buffer(5)]],
    const device FN_T *fn [[buffer(6)]],
    const device T *prev_x [[buffer(7)]],
    const device float *prev_post [[buffer(8)]],
    const device float *prev_comb [[buffer(9)]],
    constant int &T_toks [[buffer(10)]],
    constant int &H [[buffer(11)]],
    constant int &splits [[buffer(12)]],
    constant int &has_prev [[buffer(13)]],
    constant int &capture_aux [[buffer(14)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint sp = tg_pos.x;
  const uint t = tg_pos.y;
  if (int(sp) >= splits || int(t) >= T_toks) {
    return;
  }
  const uint gcol = sp * 128u + tid;

  threadgroup float sh_s[4][128];
  threadgroup float sh_sq_s[4];
  threadgroup float sh_sq_c[4];

  float s_loc[4];
  if (has_prev != 0) {
    const float xv = float(prev_x[size_t(t) * size_t(H) + gcol]);
    float rv[4];
    float post_c[4];
    float comb_c[16];
#pragma clang loop unroll(full)
    for (int m = 0; m < 4; ++m) {
      rv[m] = float(
          streams_in[(size_t(t) * 4u + uint(m)) * size_t(H) + gcol]);
      post_c[m] = prev_post[size_t(t) * 4u + uint(m)];
    }
#pragma clang loop unroll(full)
    for (int k = 0; k < 16; ++k) {
      comb_c[k] = prev_comb[size_t(t) * 16u + uint(k)];
    }
    float aux_acc = 0.0f;
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      float acc = post_c[j] * xv;
#pragma clang loop unroll(full)
      for (int a = 0; a < 4; ++a) {
        acc = fma(comb_c[a * 4 + j], rv[a], acc);
      }
      const T bv = T(acc);
      streams_out[(size_t(t) * 4u + uint(j)) * size_t(H) + gcol] = bv;
      const float fv = float(bv);
      s_loc[j] = fv;
      sh_s[j][tid] = fv;
      if (capture_aux != 0) {
        aux_acc += fv;
      }
    }
    if (capture_aux != 0) {
      aux_out[size_t(t) * size_t(H) + gcol] = T(0.25f * aux_acc);
    }
  } else {
    float aux_acc = 0.0f;
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const T bv =
          streams_in[(size_t(t) * 4u + uint(j)) * size_t(H) + gcol];
      streams_out[(size_t(t) * 4u + uint(j)) * size_t(H) + gcol] = bv;
      const float fv = float(bv);
      s_loc[j] = fv;
      sh_s[j][tid] = fv;
      if (capture_aux != 0) {
        aux_acc += fv;
      }
    }
    if (capture_aux != 0) {
      aux_out[size_t(t) * size_t(H) + gcol] = T(0.25f * aux_acc);
    }
  }

  float sq_s = 0.0f;
  float col_v = 0.0f;
#pragma clang loop unroll(full)
  for (int m = 0; m < 4; ++m) {
    const float fv = s_loc[m];
    sq_s = fma(fv, fv, sq_s);
    col_v = fma(pre_in[size_t(t) * 4u + uint(m)], fv, col_v);
  }
  const T cb = T(col_v);
  collapsed_tmp[size_t(t) * size_t(H) + gcol] = cb;
  const float cf = float(cb);
  const float sg_sq_s = simd_sum(sq_s);
  const float sg_sq_c = simd_sum(cf * cf);
  if (lane == 0u) {
    sh_sq_s[sg] = sg_sq_s;
    sh_sq_c[sg] = sg_sq_c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t red_base = size_t(t) * 26u * size_t(splits) + size_t(sp);
  if (tid < 2u) {
    const float v = (tid == 0u)
        ? (sh_sq_s[0] + sh_sq_s[1] + sh_sq_s[2] + sh_sq_s[3])
        : (sh_sq_c[0] + sh_sq_c[1] + sh_sq_c[2] + sh_sq_c[3]);
    red_part[red_base + (24u + tid) * size_t(splits)] = v;
  }

  const uint c4 = lane * 4u;
  float4 sv[4];
#pragma clang loop unroll(full)
  for (int m = 0; m < 4; ++m) {
    sv[m] = *reinterpret_cast<const threadgroup float4 *>(&sh_s[m][c4]);
  }
  const size_t fn_row_stride = 4u * size_t(H);
  const size_t fn_col_base = size_t(sp) * 128u + size_t(c4);

#pragma clang loop unroll(full)
  for (uint k = 0u; k < 6u; ++k) {
    const uint r = sg * 6u + k;
    float d = 0.0f;
#pragma clang loop unroll(full)
    for (int m = 0; m < 4; ++m) {
      const device FN_T *fp =
          fn + size_t(r) * fn_row_stride + size_t(m) * size_t(H) + fn_col_base;
      const vec<FN_T, 4> wv = *reinterpret_cast<const device vec<FN_T, 4> *>(fp);
      d += dot(
          float4(float(wv[0]), float(wv[1]), float(wv[2]), float(wv[3])),
          sv[m]);
    }
    const float tot = simd_sum(d);
    if (lane == 0u) {
      red_part[red_base + size_t(r) * size_t(splits)] = tot;
    }
  }
}

#define instantiate_dsv41_hc_split_part1_small(t_type, fn_type)                \
  template [[host_name("dsv41_hc_split_part1_small_" #t_type "_" #fn_type)]]   \
  [[kernel]] void dsv41_hc_split_part1_small<t_type, fn_type>(                 \
      device t_type *, device t_type *, device float *, device t_type *,       \
      const device t_type *, const device float *, const device fn_type *,     \
      const device t_type *, const device float *, const device float *,       \
      constant int &, constant int &, constant int &, constant int &,          \
      constant int &, uint3, uint, uint, uint);

instantiate_dsv41_hc_split_part1_small(bfloat16_t, float);
instantiate_dsv41_hc_split_part1_small(bfloat16_t, bfloat16_t);
instantiate_dsv41_hc_split_part1_small(half, float);
instantiate_dsv41_hc_split_part1_small(half, half);

template <typename T, typename W_T>
[[kernel, max_total_threads_per_threadgroup(128)]] void
dsv41_hc_finalize_part2_small(
    device T *h_normed [[buffer(0)]],
    device float *pre_out [[buffer(1)]],
    device float *post_out [[buffer(2)]],
    device float *comb_out [[buffer(3)]],
    const device T *collapsed_tmp [[buffer(4)]],
    const device float *red_part [[buffer(5)]],
    const device float *scale [[buffer(6)]],
    const device float *base [[buffer(7)]],
    const device W_T *ln_weight [[buffer(8)]],
    constant int &H [[buffer(9)]],
    constant int &splits [[buffer(10)]],
    constant float &hc_eps [[buffer(11)]],
    constant float &norm_eps [[buffer(12)]],
    constant int &iters [[buffer(13)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tg_x = tg_pos.x;
  const uint t = tg_pos.y;
  const size_t red_base = size_t(t) * 26u * size_t(splits);
  if (tg_x == 0u) {
    threadgroup float sh_r[24];
    threadgroup float sh_inv_rms;
    if (sg == 0u) {
      float sq_s = 0.0f;
      for (int sp = int(lane); sp < splits; sp += 32) {
        sq_s += red_part[red_base + 24u * size_t(splits) + size_t(sp)];
      }
      sq_s = simd_sum(sq_s);
      if (lane == 0u) {
        sh_inv_rms = metal::precise::rsqrt(sq_s / float(4 * H) + norm_eps);
      }
    }
    const uint sg_row = sg * 6u;
#pragma clang loop unroll(full)
    for (uint k = 0u; k < 6u; ++k) {
      const uint r = sg_row + k;
      float acc = 0.0f;
      for (int sp = int(lane); sp < splits; sp += 32) {
        acc += red_part[red_base + size_t(r) * size_t(splits) + size_t(sp)];
      }
      const float row_sum = simd_sum(acc);
      if (lane == 0u) {
        sh_r[r] = row_sum;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) {
      return;
    }

    const float my_r = (lane < 24u) ? (sh_r[lane] * sh_inv_rms) : 0.0f;

    if (lane < 4u) {
      const float vp = my_r * scale[0] + base[lane];
      pre_out[size_t(t) * 4u + lane] = (1.0f / (1.0f + metal::exp(-vp))) + hc_eps;
    } else if (lane < 8u) {
      const uint j = lane - 4u;
      const float vq = my_r * scale[1] + base[4u + j];
      post_out[size_t(t) * 4u + j] = 2.0f / (1.0f + metal::exp(-vq));
    }

    const float r_comb = simd_shuffle_down(my_r, 8u);
    const float z =
        (lane < 16u) ? (r_comb * scale[2] + base[8u + lane]) : 0.0f;
    float rmax = metal::max(z, simd_shuffle_xor(z, 1u));
    rmax = metal::max(rmax, simd_shuffle_xor(rmax, 2u));
    const float ex = metal::exp(z - rmax);
    float rsum = ex + simd_shuffle_xor(ex, 1u);
    rsum += simd_shuffle_xor(rsum, 2u);
    float m_val = (ex / rsum) + hc_eps;

    const int n_steps = 2 * iters - 1;
    for (int it = 0; it < n_steps; ++it) {
      if ((it & 1) == 0) {
        float csum = m_val + simd_shuffle_xor(m_val, 4u);
        csum += simd_shuffle_xor(csum, 8u);
        m_val = m_val / (csum + hc_eps);
      } else {
        float rsum_s = m_val + simd_shuffle_xor(m_val, 1u);
        rsum_s += simd_shuffle_xor(rsum_s, 2u);
        m_val = m_val / (rsum_s + hc_eps);
      }
    }
    if (lane < 16u) {
      comb_out[size_t(t) * 16u + lane] = m_val;
    }
  } else {
    threadgroup float tg_inv_c;
    if (tid < 32u) {
      float sq_c = 0.0f;
      for (int sp = int(tid); sp < splits; sp += 32) {
        sq_c += red_part[red_base + 25u * size_t(splits) + size_t(sp)];
      }
      sq_c = simd_sum(sq_c);
      if (tid == 0u) {
        tg_inv_c = metal::precise::rsqrt(sq_c / float(H) + norm_eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 512 cols per TG (128 threads x 4 cols) -> 10 RMSNorm TGs + 1 Sinkhorn TG per token.
    const uint col_base = (tg_x - 1u) * 512u + tid * 4u;
    if (col_base + 3u < uint(H)) {
      const vec<T, 4> cv = *reinterpret_cast<const device vec<T, 4> *>(
          collapsed_tmp + size_t(t) * size_t(H) + col_base);
      const vec<W_T, 4> wv = *reinterpret_cast<const device vec<W_T, 4> *>(
          ln_weight + col_base);
      vec<T, 4> outv;
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
        const T normed = T(float(cv[i]) * tg_inv_c);
        outv[i] = T(float(normed) * float(wv[i]));
      }
      *reinterpret_cast<device vec<T, 4> *>(
          h_normed + size_t(t) * size_t(H) + col_base) = outv;
    }
  }
}

#define instantiate_dsv41_hc_finalize_part2_small(t_type, w_type)              \
  template [[host_name("dsv41_hc_finalize_part2_small_" #t_type "_" #w_type)]] \
  [[kernel]] void dsv41_hc_finalize_part2_small<t_type, w_type>(               \
      device t_type *, device float *, device float *, device float *,         \
      const device t_type *, const device float *, const device float *,       \
      const device float *, const device w_type *, constant int &,             \
      constant int &, constant float &, constant float &, constant int &,      \
      uint3, uint, uint, uint);

instantiate_dsv41_hc_finalize_part2_small(bfloat16_t, bfloat16_t);
instantiate_dsv41_hc_finalize_part2_small(bfloat16_t, float);
instantiate_dsv41_hc_finalize_part2_small(half, half);
instantiate_dsv41_hc_finalize_part2_small(half, float);

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void dsv41_hc_expand(
    device T *streams_out [[buffer(0)]],
    device T *aux_out [[buffer(1)]],
    const device T *prev_x [[buffer(2)]],
    const device T *streams_in [[buffer(3)]],
    const device float *prev_post [[buffer(4)]],
    const device float *prev_comb [[buffer(5)]],
    constant int &H [[buffer(6)]],
    constant int &capture_aux [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint col = tg_pos.x * 256u + tid;
  const uint t = tg_pos.y;
  if (col >= uint(H)) {
    return;
  }
  const float xv = float(prev_x[size_t(t) * size_t(H) + col]);
  float rv[4];
#pragma clang loop unroll(full)
  for (int a = 0; a < 4; ++a) {
    rv[a] = float(streams_in[(size_t(t) * 4u + uint(a)) * size_t(H) + col]);
  }
  float aux_acc = 0.0f;
#pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    float acc = prev_post[size_t(t) * 4u + uint(j)] * xv;
#pragma clang loop unroll(full)
    for (int a = 0; a < 4; ++a) {
      acc = fma(prev_comb[size_t(t) * 16u + uint(a * 4 + j)], rv[a], acc);
    }
    const T bv = T(acc);
    streams_out[(size_t(t) * 4u + uint(j)) * size_t(H) + col] = bv;
    if (capture_aux != 0) {
      aux_acc += float(bv);
    }
  }
  if (capture_aux != 0) {
    aux_out[size_t(t) * size_t(H) + col] = T(0.25f * aux_acc);
  }
}

template [[host_name("dsv41_hc_expand_bfloat16_t")]]
[[kernel]] void dsv41_hc_expand<bfloat16_t>(
    device bfloat16_t *, device bfloat16_t *, const device bfloat16_t *,
    const device bfloat16_t *, const device float *, const device float *,
    constant int &, constant int &, uint3, uint);
template [[host_name("dsv41_hc_expand_half")]]
[[kernel]] void dsv41_hc_expand<half>(
    device half *, device half *, const device half *, const device half *,
    const device float *, const device float *, constant int &, constant int &,
    uint3, uint);

// ---------------------------------------------------------------------------
// 10. Fused BF16-Weight Exact-FP32 Router Projection + Top-K Gating
// ---------------------------------------------------------------------------

template <typename X_T, typename W_T, int BM>
[[kernel, max_total_threads_per_threadgroup(256)]] void dsv41_router_gemm(
    device float *out_logits [[buffer(0)]],
    const device X_T *x [[buffer(1)]],
    const device W_T *weight [[buffer(2)]],
    constant int &T_toks [[buffer(3)]],
    constant int &E [[buffer(4)]],
    constant int &H [[buffer(5)]],
    constant int &k_chunk [[buffer(6)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int exp_base = int(tg_pos.x) * 16 + int(sg) * 2;
  const int t_base = int(tg_pos.y) * BM;
  if (t_base >= T_toks) {
    return;
  }
  const int sk = int(tg_pos.z);
  const int k_start = min(H, sk * k_chunk);
  const int k_end = min(H, k_start + k_chunk);

  threadgroup float sh_x[BM][256];
  float acc0[BM];
  float acc1[BM];
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
    acc0[m] = 0.0f;
    acc1[m] = 0.0f;
  }
  const device W_T *w0_row = weight + int64_t(min(exp_base, E - 1)) * H;
  const device W_T *w1_row = weight + int64_t(min(exp_base + 1, E - 1)) * H;

  for (int kb = k_start; kb < k_end; kb += 256) {
    const int rem = min(256, k_end - kb);
    if (int(tid) < rem) {
      const int col = kb + int(tid);
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
        const int gm = t_base + m;
        sh_x[m][tid] = (gm < T_toks) ? float(x[int64_t(gm) * H + col]) : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (exp_base < E) {
      const int k_off = int(lane) * 8;
      if (k_off + 7 < rem) {
        const Vec8<W_T> wv0 =
            *reinterpret_cast<const device Vec8<W_T> *>(w0_row + kb + k_off);
        float w0[8];
        w0[0] = float(wv0.x[0]);
        w0[1] = float(wv0.x[1]);
        w0[2] = float(wv0.x[2]);
        w0[3] = float(wv0.x[3]);
        w0[4] = float(wv0.y[0]);
        w0[5] = float(wv0.y[1]);
        w0[6] = float(wv0.y[2]);
        w0[7] = float(wv0.y[3]);
        float w1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (exp_base + 1 < E) {
          const Vec8<W_T> wv1 =
              *reinterpret_cast<const device Vec8<W_T> *>(w1_row + kb + k_off);
          w1[0] = float(wv1.x[0]);
          w1[1] = float(wv1.x[1]);
          w1[2] = float(wv1.x[2]);
          w1[3] = float(wv1.x[3]);
          w1[4] = float(wv1.y[0]);
          w1[5] = float(wv1.y[1]);
          w1[6] = float(wv1.y[2]);
          w1[7] = float(wv1.y[3]);
        }
#pragma clang loop unroll(full)
        for (int m = 0; m < BM; ++m) {
          float d0 = 0.0f;
          float d1 = 0.0f;
#pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) {
            const float xv = sh_x[m][k_off + i];
            d0 = fma(w0[i], xv, d0);
            d1 = fma(w1[i], xv, d1);
          }
          acc0[m] += d0;
          acc1[m] += d1;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (exp_base < E) {
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
      const float t0 = simd_sum(acc0[m]);
      const float t1 = simd_sum(acc1[m]);
      const int gm = t_base + m;
      if (lane == 0u && gm < T_toks) {
        const int64_t base_idx = int64_t(sk * T_toks + gm) * E;
        out_logits[base_idx + exp_base] = t0;
        if (exp_base + 1 < E) {
          out_logits[base_idx + exp_base + 1] = t1;
        }
      }
    }
  }
}

#define instantiate_dsv41_router_gemm(x_type, w_type, bm_val)                  \
  template [[host_name("dsv41_router_gemm_" #x_type "_" #w_type "_bm" #bm_val)]] \
  [[kernel]] void dsv41_router_gemm<x_type, w_type, bm_val>(                   \
      device float *, const device x_type *, const device w_type *,              \
      constant int &, constant int &, constant int &, constant int &, uint3,     \
      uint, uint, uint);

#define instantiate_dsv41_router_gemm_bms(x_type, w_type)                      \
  instantiate_dsv41_router_gemm(x_type, w_type, 4);                            \
  instantiate_dsv41_router_gemm(x_type, w_type, 8);                            \
  instantiate_dsv41_router_gemm(x_type, w_type, 16);

instantiate_dsv41_router_gemm_bms(bfloat16_t, bfloat16_t);
instantiate_dsv41_router_gemm_bms(bfloat16_t, half);
instantiate_dsv41_router_gemm_bms(bfloat16_t, float);
instantiate_dsv41_router_gemm_bms(half, bfloat16_t);
instantiate_dsv41_router_gemm_bms(half, half);
instantiate_dsv41_router_gemm_bms(half, float);

[[kernel, max_total_threads_per_threadgroup(32)]] void dsv41_router_topk(
    device int *chosen [[buffer(0)]],
    device float *weights [[buffer(1)]],
    const device float *logits [[buffer(2)]],
    const device float *bias [[buffer(3)]],
    const device float *bias_vl [[buffer(4)]],
    const device int *input_ids [[buffer(5)]],
    constant int &T_toks [[buffer(6)]],
    constant int &E [[buffer(7)]],
    constant int &top_k [[buffer(8)]],
    constant int &image_token_id [[buffer(9)]],
    constant int &score_func [[buffer(10)]],
    constant float &gate_temp [[buffer(11)]],
    constant int &norm_topk [[buffer(12)]],
    constant float &route_scale [[buffer(13)]],
    constant int &use_vl [[buffer(14)]],
    constant int &split_k [[buffer(15)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int m = int(tg_pos.y);
  if (m >= T_toks) {
    return;
  }
  bool tok_vl = (use_vl != 0);
  if (tok_vl) {
    const int tid_val = input_ids[m];
    tok_vl = (tid_val >= image_token_id) && (tid_val < image_token_id + 5);
  }
  const int64_t l_base = int64_t(m) * E;
  const int64_t slice_stride = int64_t(T_toks) * E;
  float raw_s[16];
  float biased_s[16];
  int slot_e[16];
  int slots = 0;

  if (score_func == 1) {
    float lmax = -INFINITY;
    for (int e = int(lane); e < E; e += 32) {
      float lsum_k = 0.0f;
      for (int sk = 0; sk < split_k; ++sk) {
        lsum_k += logits[int64_t(sk) * slice_stride + l_base + e];
      }
      const float lv = lsum_k / gate_temp;
      raw_s[slots] = lv;
      slot_e[slots] = e;
      lmax = metal::max(lmax, lv);
      slots++;
    }
    const float g_max = simd_max(lmax);
    float lsum = 0.0f;
    for (int s = 0; s < slots; ++s) {
      const float ex = metal::exp(raw_s[s] - g_max);
      raw_s[s] = ex;
      lsum += ex;
    }
    const float g_sum = simd_sum(lsum);
    const float inv_s = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    for (int s = 0; s < slots; ++s) {
      const float sc = raw_s[s] * inv_s;
      const int e = slot_e[s];
      const float b = tok_vl ? bias_vl[e] : bias[e];
      raw_s[s] = sc;
      biased_s[s] = sc + b;
    }
  } else {
    for (int e = int(lane); e < E; e += 32) {
      float lsum_k = 0.0f;
      for (int sk = 0; sk < split_k; ++sk) {
        lsum_k += logits[int64_t(sk) * slice_stride + l_base + e];
      }
      const float lv = lsum_k / gate_temp;
      float sc;
      if (score_func == 0) {
        sc = 1.0f / (1.0f + metal::exp(-lv));
      } else {
        const float sp = (lv > 20.0f)
            ? lv
            : ((lv > 0.0f)
                   ? (lv + metal::log(1.0f + metal::exp(-lv)))
                   : ((lv < -20.0f) ? metal::exp(lv)
                                    : metal::log(1.0f + metal::exp(lv))));
        sc = metal::sqrt(sp);
      }
      const float b = tok_vl ? bias_vl[e] : bias[e];
      raw_s[slots] = sc;
      biased_s[slots] = sc + b;
      slot_e[slots] = e;
      slots++;
    }
  }

  int picked_idx[8];
  float picked_raw[8];
  for (int k = 0; k < top_k; ++k) {
    float local_best = -INFINITY;
    uint local_idx = 0xFFFFFFFFu;
    for (int s = 0; s < slots; ++s) {
      const float v = biased_s[s];
      if (v > local_best) {
        local_best = v;
        local_idx = uint(slot_e[s]);
      }
    }
    const float g_max = simd_max(local_best);
    const uint win_idx = simd_min((local_best == g_max) ? local_idx : 0xFFFFFFFFu);
    float my_raw = 0.0f;
    for (int s = 0; s < slots; ++s) {
      if (uint(slot_e[s]) == win_idx) {
        my_raw = raw_s[s];
        biased_s[s] = -INFINITY;
      }
    }
    const float win_raw = simd_sum(my_raw);
    if (lane == 0u) {
      picked_idx[k] = int(win_idx);
      picked_raw[k] = win_raw;
    }
  }
  if (lane == 0u) {
    float denom = 1.0f;
    if (norm_topk != 0 && top_k > 1) {
      float ssum = 0.0f;
      for (int k = 0; k < top_k; ++k) {
        ssum += picked_raw[k];
      }
      denom = ssum + 1e-20f;
    }
    const int64_t o_base = int64_t(m) * top_k;
    for (int k = 0; k < top_k; ++k) {
      chosen[o_base + k] = picked_idx[k];
      weights[o_base + k] = (picked_raw[k] / denom) * route_scale;
    }
  }
}

template <int E_FIXED, int TOPK_FIXED, int SCORE_FUNC = 0, int SPLIT_K = 8>
[[kernel, max_total_threads_per_threadgroup(256)]] void
dsv41_router_topk_fast_sig_sk8(
    device int *chosen [[buffer(0)]],
    device float *weights [[buffer(1)]],
    const device float *logits [[buffer(2)]],
    const device float *bias [[buffer(3)]],
    const device float *bias_vl [[buffer(4)]],
    const device int *input_ids [[buffer(5)]],
    constant int &T_toks [[buffer(6)]],
    constant int &image_token_id [[buffer(7)]],
    constant float &gate_temp [[buffer(8)]],
    constant int &norm_topk [[buffer(9)]],
    constant float &route_scale [[buffer(10)]],
    constant int &use_vl [[buffer(11)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int m = int(tg_pos.y) * 8 + int(sg);
  if (m >= T_toks) {
    return;
  }
  bool tok_vl = (use_vl != 0);
  if (tok_vl) {
    const int tid_val = input_ids[m];
    tok_vl = (tid_val >= image_token_id) && (tid_val < image_token_id + 5);
  }
  const int64_t l_base = int64_t(m) * E_FIXED;
  const int64_t slice_stride = int64_t(T_toks) * E_FIXED;
  constexpr int SLOTS = E_FIXED / 32;
  float raw_s[SLOTS];
  float biased_s[SLOTS];

#pragma clang loop unroll(full)
  for (int s = 0; s < SLOTS; ++s) {
    const int e = s * 32 + int(lane);
    float lsum_k = 0.0f;
#pragma clang loop unroll(full)
    for (int sk = 0; sk < SPLIT_K; ++sk) {
      lsum_k += logits[int64_t(sk) * slice_stride + l_base + e];
    }
    const float lv = lsum_k / gate_temp;
    float sc;
    if (SCORE_FUNC == 0) {
      sc = 1.0f / (1.0f + metal::exp(-lv));
    } else {
      const float sp = (lv > 20.0f)
          ? lv
          : ((lv > 0.0f)
                 ? (lv + metal::log(1.0f + metal::exp(-lv)))
                 : ((lv < -20.0f) ? metal::exp(lv)
                                  : metal::log(1.0f + metal::exp(lv))));
      sc = metal::sqrt(sp);
    }
    const float b = tok_vl ? bias_vl[e] : bias[e];
    raw_s[s] = sc;
    biased_s[s] = sc + b;
  }

  int picked_idx[TOPK_FIXED];
  float picked_raw[TOPK_FIXED];
#pragma clang loop unroll(full)
  for (int k = 0; k < TOPK_FIXED; ++k) {
    float local_best = -INFINITY;
    uint local_idx = 0xFFFFFFFFu;
#pragma clang loop unroll(full)
    for (int s = 0; s < SLOTS; ++s) {
      const float v = biased_s[s];
      if (v > local_best) {
        local_best = v;
        local_idx = uint(s * 32 + int(lane));
      }
    }
    const float g_max = simd_max(local_best);
    const uint win_idx =
        simd_min((local_best == g_max) ? local_idx : 0xFFFFFFFFu);
    float my_raw = 0.0f;
#pragma clang loop unroll(full)
    for (int s = 0; s < SLOTS; ++s) {
      if (uint(s * 32 + int(lane)) == win_idx) {
        my_raw = raw_s[s];
        biased_s[s] = -INFINITY;
      }
    }
    const float win_raw = simd_sum(my_raw);
    if (lane == 0u) {
      picked_idx[k] = int(win_idx);
      picked_raw[k] = win_raw;
    }
  }
  if (lane == 0u) {
    float denom = 1.0f;
    if (norm_topk != 0 && TOPK_FIXED > 1) {
      float ssum = 0.0f;
#pragma clang loop unroll(full)
      for (int k = 0; k < TOPK_FIXED; ++k) {
        ssum += picked_raw[k];
      }
      denom = ssum + 1e-20f;
    }
    const int64_t o_base = int64_t(m) * TOPK_FIXED;
#pragma clang loop unroll(full)
    for (int k = 0; k < TOPK_FIXED; ++k) {
      chosen[o_base + k] = picked_idx[k];
      weights[o_base + k] = (picked_raw[k] / denom) * route_scale;
    }
  }
}

template [[host_name("dsv41_router_topk_fast_sig_sk8_384_6")]]
[[kernel]] void dsv41_router_topk_fast_sig_sk8<384, 6, 0, 8>(
    device int *, device float *, const device float *, const device float *,
    const device float *, const device int *, constant int &, constant int &,
    constant float &, constant int &, constant float &, constant int &,
    uint3, uint, uint);
template [[host_name("dsv41_router_topk_fast_sig_sk8_128_3")]]
[[kernel]] void dsv41_router_topk_fast_sig_sk8<128, 3, 0, 8>(
    device int *, device float *, const device float *, const device float *,
    const device float *, const device int *, constant int &, constant int &,
    constant float &, constant int &, constant float &, constant int &,
    uint3, uint, uint);
template [[host_name("dsv41_router_topk_fast_sp_sk8_384_6")]]
[[kernel]] void dsv41_router_topk_fast_sig_sk8<384, 6, 2, 8>(
    device int *, device float *, const device float *, const device float *,
    const device float *, const device int *, constant int &, constant int &,
    constant float &, constant int &, constant float &, constant int &,
    uint3, uint, uint);
template [[host_name("dsv41_router_topk_fast_sp_sk8_128_3")]]
[[kernel]] void dsv41_router_topk_fast_sig_sk8<128, 3, 2, 8>(
    device int *, device float *, const device float *, const device float *,
    const device float *, const device int *, constant int &, constant int &,
    constant float &, constant int &, constant float &, constant int &,
    uint3, uint, uint);
template [[host_name("dsv41_router_topk_fast_sig_sk1_384_6")]]
[[kernel]] void dsv41_router_topk_fast_sig_sk8<384, 6, 0, 1>(
    device int *, device float *, const device float *, const device float *,
    const device float *, const device int *, constant int &, constant int &,
    constant float &, constant int &, constant float &, constant int &,
    uint3, uint, uint);
template [[host_name("dsv41_router_topk_fast_sig_sk1_128_3")]]
[[kernel]] void dsv41_router_topk_fast_sig_sk8<128, 3, 0, 1>(
    device int *, device float *, const device float *, const device float *,
    const device float *, const device int *, constant int &, constant int &,
    constant float &, constant int &, constant float &, constant int &,
    uint3, uint, uint);
template [[host_name("dsv41_router_topk_fast_sp_sk1_384_6")]]
[[kernel]] void dsv41_router_topk_fast_sig_sk8<384, 6, 2, 1>(
    device int *, device float *, const device float *, const device float *,
    const device float *, const device int *, constant int &, constant int &,
    constant float &, constant int &, constant float &, constant int &,
    uint3, uint, uint);
template [[host_name("dsv41_router_topk_fast_sp_sk1_128_3")]]
[[kernel]] void dsv41_router_topk_fast_sig_sk8<128, 3, 2, 1>(
    device int *, device float *, const device float *, const device float *,
    const device float *, const device int *, constant int &, constant int &,
    constant float &, constant int &, constant float &, constant int &,
    uint3, uint, uint);

template <int E_FIXED, int TOPK_FIXED, int SCORE_FUNC, int SPLIT_K>
[[kernel, max_total_threads_per_threadgroup(512)]] void
dsv41_router_topk_group_fast(
    device float *weights [[buffer(0)]],
    device int *chunk_expert [[buffer(1)]],
    device int *chunk_pairs [[buffer(2)]],
    device int *pair_to_out [[buffer(3)]],
    device uint32_t *indirect_args [[buffer(4)]],
    const device float *logits [[buffer(5)]],
    const device float *bias [[buffer(6)]],
    const device float *bias_vl [[buffer(7)]],
    const device int *input_ids [[buffer(8)]],
    constant int &T_toks [[buffer(9)]],
    constant int &image_token_id [[buffer(10)]],
    constant float &gate_temp [[buffer(11)]],
    constant int &norm_topk [[buffer(12)]],
    constant float &route_scale [[buffer(13)]],
    constant int &use_vl [[buffer(14)]],
    constant int &gu_tiles_x [[buffer(15)]],
    constant int &dn_tiles_x [[buffer(16)]],
    constant int &nax_gu_tiles_x [[buffer(17)]],
    constant int &nax_dn_tiles_x [[buffer(18)]],
    constant int &nax_min_routes [[buffer(19)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup int sh_expert[512];
  threadgroup atomic_int sh_counts[512];
  threadgroup int sh_sg_totals[32];

  const int idx = int(tid);
  const int P = T_toks * TOPK_FIXED;
  atomic_store_explicit(&sh_counts[idx], 0, memory_order_relaxed);
  if (idx < P) {
    chunk_expert[idx] = -1;
    pair_to_out[idx] = idx;
    *reinterpret_cast<device int4 *>(chunk_pairs + idx * 4) =
        int4(-1, -1, -1, -1);
  }
  if (idx < 32) {
    sh_sg_totals[idx] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int64_t slice_stride = int64_t(T_toks) * E_FIXED;
  constexpr int SLOTS = E_FIXED / 32;
  for (int m = int(sg); m < T_toks; m += 16) {
    bool tok_vl = (use_vl != 0);
    if (tok_vl) {
      const int tid_val = input_ids[m];
      tok_vl = (tid_val >= image_token_id) && (tid_val < image_token_id + 5);
    }
    const int64_t l_base = int64_t(m) * E_FIXED;
    float raw_s[SLOTS];
    float biased_s[SLOTS];

#pragma clang loop unroll(full)
    for (int s = 0; s < SLOTS; ++s) {
      const int e = s * 32 + int(lane);
      float lsum_k = 0.0f;
#pragma clang loop unroll(full)
      for (int sk = 0; sk < SPLIT_K; ++sk) {
        lsum_k += logits[int64_t(sk) * slice_stride + l_base + e];
      }
      const float lv = lsum_k / gate_temp;
      float sc;
      if (SCORE_FUNC == 0) {
        sc = 1.0f / (1.0f + metal::exp(-lv));
      } else {
        const float sp = (lv > 20.0f)
            ? lv
            : ((lv > 0.0f)
                   ? (lv + metal::log(1.0f + metal::exp(-lv)))
                   : ((lv < -20.0f) ? metal::exp(lv)
                                    : metal::log(1.0f + metal::exp(lv))));
        sc = metal::sqrt(sp);
      }
      const float b = tok_vl ? bias_vl[e] : bias[e];
      raw_s[s] = sc;
      biased_s[s] = sc + b;
    }

    int picked_idx[TOPK_FIXED];
    float picked_raw[TOPK_FIXED];
#pragma clang loop unroll(full)
    for (int k = 0; k < TOPK_FIXED; ++k) {
      float local_best = -INFINITY;
      uint local_idx = 0xFFFFFFFFu;
#pragma clang loop unroll(full)
      for (int s = 0; s < SLOTS; ++s) {
        const float v = biased_s[s];
        if (v > local_best) {
          local_best = v;
          local_idx = uint(s * 32 + int(lane));
        }
      }
      const float g_max = simd_max(local_best);
      const uint win_idx =
          simd_min((local_best == g_max) ? local_idx : 0xFFFFFFFFu);
      float my_raw = 0.0f;
#pragma clang loop unroll(full)
      for (int s = 0; s < SLOTS; ++s) {
        if (uint(s * 32 + int(lane)) == win_idx) {
          my_raw = raw_s[s];
          biased_s[s] = -INFINITY;
        }
      }
      const float win_raw = simd_sum(my_raw);
      if (lane == 0u) {
        picked_idx[k] = int(win_idx);
        picked_raw[k] = win_raw;
      }
    }
    if (lane == 0u) {
      float denom = 1.0f;
      if (norm_topk != 0 && TOPK_FIXED > 1) {
        float ssum = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < TOPK_FIXED; ++k) {
          ssum += picked_raw[k];
        }
        denom = ssum + 1e-20f;
      }
      const int o_base = m * TOPK_FIXED;
#pragma clang loop unroll(full)
      for (int k = 0; k < TOPK_FIXED; ++k) {
        const int exp_k = picked_idx[k];
        weights[o_base + k] = (picked_raw[k] / denom) * route_scale;
        sh_expert[o_base + k] = exp_k;
        atomic_fetch_add_explicit(&sh_counts[exp_k], 1, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int count_e = (idx < E_FIXED)
      ? atomic_load_explicit(&sh_counts[idx], memory_order_relaxed)
      : 0;
  dsv41_moe_pack_routes(
      chunk_expert,
      chunk_pairs,
      indirect_args,
      sh_expert,
      sh_sg_totals,
      sh_sg_totals + 16,
      count_e,
      idx < E_FIXED,
      idx,
      sg,
      lane,
      P,
      gu_tiles_x,
      dn_tiles_x,
      true,
      nax_gu_tiles_x,
      nax_dn_tiles_x,
      nax_min_routes);
}

template [[host_name("dsv41_router_topk_group_fast_sig_sk8_384_6")]]
[[kernel]] void dsv41_router_topk_group_fast<384, 6, 0, 8>(
    device float *, device int *, device int *, device int *, device uint32_t *,
    const device float *, const device float *, const device float *,
    const device int *, constant int &, constant int &, constant float &,
    constant int &, constant float &, constant int &, constant int &,
    constant int &, constant int &, constant int &, constant int &,
    uint, uint, uint);
template [[host_name("dsv41_router_topk_group_fast_sig_sk8_128_3")]]
[[kernel]] void dsv41_router_topk_group_fast<128, 3, 0, 8>(
    device float *, device int *, device int *, device int *, device uint32_t *,
    const device float *, const device float *, const device float *,
    const device int *, constant int &, constant int &, constant float &,
    constant int &, constant float &, constant int &, constant int &,
    constant int &, constant int &, constant int &, constant int &,
    uint, uint, uint);
template [[host_name("dsv41_router_topk_group_fast_sp_sk8_384_6")]]
[[kernel]] void dsv41_router_topk_group_fast<384, 6, 2, 8>(
    device float *, device int *, device int *, device int *, device uint32_t *,
    const device float *, const device float *, const device float *,
    const device int *, constant int &, constant int &, constant float &,
    constant int &, constant float &, constant int &, constant int &,
    constant int &, constant int &, constant int &, constant int &,
    uint, uint, uint);
template [[host_name("dsv41_router_topk_group_fast_sp_sk8_128_3")]]
[[kernel]] void dsv41_router_topk_group_fast<128, 3, 2, 8>(
    device float *, device int *, device int *, device int *, device uint32_t *,
    const device float *, const device float *, const device float *,
    const device int *, constant int &, constant int &, constant float &,
    constant int &, constant float &, constant int &, constant int &,
    constant int &, constant int &, constant int &, constant int &,
    uint, uint, uint);
template [[host_name("dsv41_router_topk_group_fast_sig_sk1_384_6")]]
[[kernel]] void dsv41_router_topk_group_fast<384, 6, 0, 1>(
    device float *, device int *, device int *, device int *, device uint32_t *,
    const device float *, const device float *, const device float *,
    const device int *, constant int &, constant int &, constant float &,
    constant int &, constant float &, constant int &, constant int &,
    constant int &, constant int &, constant int &, constant int &,
    uint, uint, uint);
template [[host_name("dsv41_router_topk_group_fast_sig_sk1_128_3")]]
[[kernel]] void dsv41_router_topk_group_fast<128, 3, 0, 1>(
    device float *, device int *, device int *, device int *, device uint32_t *,
    const device float *, const device float *, const device float *,
    const device int *, constant int &, constant int &, constant float &,
    constant int &, constant float &, constant int &, constant int &,
    constant int &, constant int &, constant int &, constant int &,
    uint, uint, uint);
template [[host_name("dsv41_router_topk_group_fast_sp_sk1_384_6")]]
[[kernel]] void dsv41_router_topk_group_fast<384, 6, 2, 1>(
    device float *, device int *, device int *, device int *, device uint32_t *,
    const device float *, const device float *, const device float *,
    const device int *, constant int &, constant int &, constant float &,
    constant int &, constant float &, constant int &, constant int &,
    constant int &, constant int &, constant int &, constant int &,
    uint, uint, uint);
template [[host_name("dsv41_router_topk_group_fast_sp_sk1_128_3")]]
[[kernel]] void dsv41_router_topk_group_fast<128, 3, 2, 1>(
    device float *, device int *, device int *, device int *, device uint32_t *,
    const device float *, const device float *, const device float *,
    const device int *, constant int &, constant int &, constant float &,
    constant int &, constant float &, constant int &, constant int &,
    constant int &, constant int &, constant int &, constant int &,
    uint, uint, uint);

// ---------------------------------------------------------------------------
// 11. Fused Markov Bias GEMV + Base Logits Add + Rowwise Top-2 Argmax
// ---------------------------------------------------------------------------

template <typename BL_T, typename W_T>
[[kernel, max_total_threads_per_threadgroup(256)]] void dsv41_markov_gemv_top2_part(
    device float *part_v1 [[buffer(0)]],
    device int *part_i1 [[buffer(1)]],
    device float *part_v2 [[buffer(2)]],
    device int *part_i2 [[buffer(3)]],
    const device BL_T *base_logits [[buffer(4)]],
    const device W_T *m_emb [[buffer(5)]],
    const device W_T *markov_w [[buffer(6)]],
    constant int &b_lo [[buffer(7)]],
    constant int &b_sub [[buffer(8)]],
    constant int &V_stride [[buffer(9)]],
    constant int &V_eff [[buffer(10)]],
    constant int &R [[buffer(11)]],
    constant int &num_tgs [[buffer(12)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sh_emb[8][256];
  for (int idx = int(tid); idx < b_sub * R; idx += 256) {
    const int b = idx / R;
    const int c = idx % R;
    sh_emb[b][c] = float(m_emb[int64_t(b_lo + b) * R + c]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int active_lanes = R >> 3;
  float v1[8], v2[8];
  int i1[8], i2[8];
  for (int b = 0; b < b_sub; ++b) {
    v1[b] = -INFINITY;
    i1[b] = 0x7FFFFFFF;
    v2[b] = -INFINITY;
    i2[b] = 0x7FFFFFFF;
  }

  for (int v = int(tg_pos.x) * 8 + int(sg); v < V_eff; v += num_tgs * 8) {
    float w8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (int(lane) < active_lanes) {
      const Vec8<W_T> wv = *reinterpret_cast<const device Vec8<W_T> *>(
          markov_w + int64_t(v) * R + int(lane) * 8);
      w8[0] = float(wv.x[0]);
      w8[1] = float(wv.x[1]);
      w8[2] = float(wv.x[2]);
      w8[3] = float(wv.x[3]);
      w8[4] = float(wv.y[0]);
      w8[5] = float(wv.y[1]);
      w8[6] = float(wv.y[2]);
      w8[7] = float(wv.y[3]);
    }
    for (int b = 0; b < b_sub; ++b) {
      float d = 0.0f;
      if (int(lane) < active_lanes) {
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
          d = fma(w8[i], sh_emb[b][int(lane) * 8 + i], d);
        }
      }
      const float bias = simd_sum(d);
      if (lane == 0u) {
        const float val = float(base_logits[int64_t(b_lo + b) * V_stride + v]) + bias;
        if (val > v1[b] || (val == v1[b] && v < i1[b])) {
          v2[b] = v1[b];
          i2[b] = i1[b];
          v1[b] = val;
          i1[b] = v;
        } else if (val > v2[b] || (val == v2[b] && v < i2[b])) {
          v2[b] = val;
          i2[b] = v;
        }
      }
    }
  }

  threadgroup float sh_v1[8][8];
  threadgroup int sh_i1[8][8];
  threadgroup float sh_v2[8][8];
  threadgroup int sh_i2[8][8];
  if (lane == 0u) {
    for (int b = 0; b < b_sub; ++b) {
      sh_v1[b][sg] = v1[b];
      sh_i1[b][sg] = i1[b];
      sh_v2[b][sg] = v2[b];
      sh_i2[b][sg] = i2[b];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    for (int b = 0; b < b_sub; ++b) {
      float fv1 = (lane < 8u) ? sh_v1[b][lane] : -INFINITY;
      int fi1 = (lane < 8u) ? sh_i1[b][lane] : 0x7FFFFFFF;
      float fv2 = (lane < 8u) ? sh_v2[b][lane] : -INFINITY;
      int fi2 = (lane < 8u) ? sh_i2[b][lane] : 0x7FFFFFFF;
      for (uint offset = 4u; offset > 0u; offset >>= 1) {
        const float ov1 = simd_shuffle_down(fv1, offset);
        const int oi1 = simd_shuffle_down(fi1, offset);
        const float ov2 = simd_shuffle_down(fv2, offset);
        const int oi2 = simd_shuffle_down(fi2, offset);
        dsv41_merge_top2(fv1, fi1, fv2, fi2, ov1, oi1, ov2, oi2);
      }
      if (lane == 0u) {
        const int64_t p_idx = int64_t(b) * num_tgs + int64_t(tg_pos.x);
        part_v1[p_idx] = fv1;
        part_i1[p_idx] = fi1;
        part_v2[p_idx] = fv2;
        part_i2[p_idx] = fi2;
      }
    }
  }
}

#define instantiate_dsv41_markov_gemv_top2_part(bl_type, w_type)                 \
  template [[host_name("dsv41_markov_gemv_top2_part_" #bl_type "_" #w_type)]]    \
  [[kernel]] void dsv41_markov_gemv_top2_part<bl_type, w_type>(                  \
      device float *, device int *, device float *, device int *,                \
      const device bl_type *, const device w_type *, const device w_type *,      \
      constant int &, constant int &, constant int &, constant int &,            \
      constant int &, constant int &, uint3, uint, uint, uint);

instantiate_dsv41_markov_gemv_top2_part(bfloat16_t, bfloat16_t);
instantiate_dsv41_markov_gemv_top2_part(bfloat16_t, half);
instantiate_dsv41_markov_gemv_top2_part(bfloat16_t, float);
instantiate_dsv41_markov_gemv_top2_part(half, bfloat16_t);
instantiate_dsv41_markov_gemv_top2_part(half, half);
instantiate_dsv41_markov_gemv_top2_part(half, float);
instantiate_dsv41_markov_gemv_top2_part(float, bfloat16_t);
instantiate_dsv41_markov_gemv_top2_part(float, half);
instantiate_dsv41_markov_gemv_top2_part(float, float);

[[kernel, max_total_threads_per_threadgroup(256)]] void dsv41_markov_top2_reduce(
    device int *out [[buffer(0)]],
    const device float *part_v1 [[buffer(1)]],
    const device int *part_i1 [[buffer(2)]],
    const device float *part_v2 [[buffer(3)]],
    const device int *part_i2 [[buffer(4)]],
    constant int &b_lo [[buffer(5)]],
    constant int &num_tgs [[buffer(6)]],
    constant int &vocab_offset [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int b = int(tg_pos.x);
  const int64_t p_base = int64_t(b) * num_tgs;
  float v1 = -INFINITY;
  int i1 = 0x7FFFFFFF;
  float v2 = -INFINITY;
  int i2 = 0x7FFFFFFF;
  for (int idx = int(tid); idx < num_tgs; idx += 256) {
    dsv41_merge_top2(
        v1, i1, v2, i2,
        part_v1[p_base + idx], part_i1[p_base + idx],
        part_v2[p_base + idx], part_i2[p_base + idx]);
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
      device int *dst = out + int64_t(b_lo + b) * 3;
      dst[0] = as_type<int>(v1);
      dst[1] = vocab_offset + (i1 == 0x7FFFFFFF ? 0 : i1);
      dst[2] = as_type<int>(v2);
    }
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void dsv41_swiglu_split(
    device T *out [[buffer(0)]],
    const device T *gu [[buffer(1)]],
    constant int &total_out [[buffer(2)]],
    constant int &half_dim [[buffer(3)]],
    constant float &limit [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  const int idx = int(gid);
  if (idx >= total_out) {
    return;
  }
  const int row = idx / half_dim;
  const int col = idx - row * half_dim;
  const int64_t base = int64_t(row) * (half_dim * 2) + col;
  float g = float(gu[base]);
  float u = float(gu[base + half_dim]);
  if (limit > 0.0f) {
    g = min(g, limit);
    u = clamp(u, -limit, limit);
  }
  const float sig = (g >= 0.0f)
      ? (1.0f / (1.0f + metal::exp(-g)))
      : (metal::exp(g) / (1.0f + metal::exp(g)));
  out[idx] = T((g * sig) * u);
}

template [[host_name("dsv41_swiglu_split_bfloat16_t")]]
[[kernel]] void dsv41_swiglu_split<bfloat16_t>(
    device bfloat16_t *, const device bfloat16_t *, constant int &,
    constant int &, constant float &, uint);
template [[host_name("dsv41_swiglu_split_half")]]
[[kernel]] void dsv41_swiglu_split<half>(
    device half *, const device half *, constant int &,
    constant int &, constant float &, uint);
template [[host_name("dsv41_swiglu_split_float")]]
[[kernel]] void dsv41_swiglu_split<float>(
    device float *, const device float *, constant int &,
    constant int &, constant float &, uint);

// ---------------------------------------------------------------------------
// 13. Fused Stochastic Speculative Verify (Excluded-Draft LogSumExp + Gumbel)
// ---------------------------------------------------------------------------

inline float dsv41_stoch_gumbel(uint seed_lo, uint seed_hi, uint row, uint col) {
  uint h = seed_lo ^ 0x9E3779B9u;
  h = (h ^ (row * 0x85EBCA6Bu)) * 0xCC9E2D51u;
  h = ((h << 13) | (h >> 19)) ^ (seed_hi + col * 0x27D4EB2Du);
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  // 23-bit mantissa + 0.5 guarantees u strictly inside (0, 1) without rounding to 1.0f.
  const float u = (float(h >> 9) + 0.5f) * 1.1920928955078125e-07f;
  return -metal::log(-metal::log(u));
}

[[kernel, max_total_threads_per_threadgroup(256)]] void dsv41_stoch_verify_part(
    device float *part_max [[buffer(0)]],
    device float *part_sum [[buffer(1)]],
    device float *part_g [[buffer(2)]],
    device int *part_idx [[buffer(3)]],
    const device float *filtered [[buffer(4)]],
    const device int *draft_tokens [[buffer(5)]],
    constant int &vocab_size [[buffer(6)]],
    constant uint &seed_lo [[buffer(7)]],
    constant uint &seed_hi [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int p = int(tg_pos.x);
  const int r = int(tg_pos.y);
  const int d_tok = draft_tokens[r];
  const device float *row_ptr = filtered + int64_t(r) * int64_t(vocab_size);

  float local_max = -INFINITY;
  float local_sum = 0.0f;
  float best_g = -INFINITY;
  int best_col = 0x7FFFFFFF;

  for (int col = p * 256 + int(tid); col < vocab_size; col += 64 * 256) {
    if (col == d_tok) {
      continue;
    }
    const float v = row_ptr[col];
    if (!isfinite(v)) {
      continue;
    }
    if (v > local_max) {
      local_sum = (local_sum > 0.0f && isfinite(local_max))
          ? (local_sum * metal::exp(local_max - v) + 1.0f)
          : 1.0f;
      local_max = v;
    } else if (v == local_max) {
      local_sum += 1.0f;
    } else {
      const float diff = v - local_max;
      if (diff > -88.0f) {
        local_sum += metal::exp(diff);
      }
    }
    const float g = v + dsv41_stoch_gumbel(seed_lo, seed_hi, uint(r), uint(col));
    if (g > best_g || (g == best_g && col < best_col)) {
      best_g = g;
      best_col = col;
    }
  }

  const float sg_max = simd_max(local_max);
  const float term = (local_sum > 0.0f && isfinite(local_max) && isfinite(sg_max))
      ? ((local_max == sg_max) ? local_sum : local_sum * metal::exp(local_max - sg_max))
      : 0.0f;
  const float sg_sum = simd_sum(term);
  const float sg_g = simd_max(best_g);
  const int sg_col = simd_min((best_g == sg_g) ? best_col : 0x7FFFFFFF);

  threadgroup float sh_m[8];
  threadgroup float sh_s[8];
  threadgroup float sh_g[8];
  threadgroup int sh_c[8];
  if (lane == 0u) {
    sh_m[sg] = sg_max;
    sh_s[sg] = sg_sum;
    sh_g[sg] = sg_g;
    sh_c[sg] = sg_col;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float m = (lane < 8u) ? sh_m[lane] : -INFINITY;
    const float s = (lane < 8u) ? sh_s[lane] : 0.0f;
    const float bg = (lane < 8u) ? sh_g[lane] : -INFINITY;
    const int bc = (lane < 8u) ? sh_c[lane] : 0x7FFFFFFF;

    const float tg_max = simd_max(m);
    const float tterm = (s > 0.0f && isfinite(m) && isfinite(tg_max))
        ? ((m == tg_max) ? s : s * metal::exp(m - tg_max))
        : 0.0f;
    const float tg_sum = simd_sum(tterm);
    const float tg_g = simd_max(bg);
    const int tg_col = simd_min((bg == tg_g) ? bc : 0x7FFFFFFF);
    if (lane == 0u) {
      const int out_idx = r * 64 + p;
      part_max[out_idx] = tg_max;
      part_sum[out_idx] = tg_sum;
      part_g[out_idx] = tg_g;
      part_idx[out_idx] = tg_col;
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void dsv41_stoch_verify_reduce(
    device float *p_accept [[buffer(0)]],
    device float *res_sum [[buffer(1)]],
    device int *sampled_tok [[buffer(2)]],
    const device float *part_max [[buffer(3)]],
    const device float *part_sum [[buffer(4)]],
    const device float *part_g [[buffer(5)]],
    const device int *part_idx [[buffer(6)]],
    const device float *filtered [[buffer(7)]],
    const device int *draft_tokens [[buffer(8)]],
    constant int &vocab_size [[buffer(9)]],
    uint tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int r = int(tg_pos);
  const int idx = r * 64 + int(sg * 32u + lane);
  const float m = part_max[idx];
  const float s = part_sum[idx];
  const float bg = part_g[idx];
  const int bc = part_idx[idx];

  const float sg_max = simd_max(m);
  const float term = (s > 0.0f && isfinite(m) && isfinite(sg_max))
      ? ((m == sg_max) ? s : s * metal::exp(m - sg_max))
      : 0.0f;
  const float sg_sum = simd_sum(term);
  const float sg_g = simd_max(bg);
  const int sg_col = simd_min((bg == sg_g) ? bc : 0x7FFFFFFF);

  threadgroup float sh_m[2];
  threadgroup float sh_s[2];
  threadgroup float sh_g[2];
  threadgroup int sh_c[2];
  if (lane == 0u) {
    sh_m[sg] = sg_max;
    sh_s[sg] = sg_sum;
    sh_g[sg] = sg_g;
    sh_c[sg] = sg_col;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg != 0u || lane != 0u) {
    return;
  }
  const float m0 = sh_m[0], m1 = sh_m[1];
  const float s0 = sh_s[0], s1 = sh_s[1];
  const bool ok0 = (s0 > 0.0f) && isfinite(m0);
  const bool ok1 = (s1 > 0.0f) && isfinite(m1);
  float m_other = -INFINITY;
  float s_other = 0.0f;
  if (ok0 && ok1) {
    m_other = metal::max(m0, m1);
    s_other = s0 * metal::exp(m0 - m_other) + s1 * metal::exp(m1 - m_other);
  } else if (ok0) {
    m_other = m0;
    s_other = s0;
  } else if (ok1) {
    m_other = m1;
    s_other = s1;
  }

  const float g0 = sh_g[0], g1 = sh_g[1];
  const int c0 = sh_c[0], c1 = sh_c[1];
  const int best_tok = (g0 > g1 || (g0 == g1 && c0 < c1)) ? c0 : c1;
  const int valid_best = (best_tok >= 0 && best_tok < vocab_size) ? best_tok : 0;

  const int d_tok = draft_tokens[r];
  if (d_tok < 0 || d_tok >= vocab_size) {
    p_accept[r] = 0.0f;
    res_sum[r] = 0.0f;
    sampled_tok[r] = valid_best;
    return;
  }
  const float d_val = filtered[int64_t(r) * int64_t(vocab_size) + d_tok];
  const bool d_ok = isfinite(d_val);
  if (!(s_other > 0.0f && isfinite(m_other))) {
    p_accept[r] = d_ok ? 1.0f : 0.0f;
    res_sum[r] = 0.0f;
    sampled_tok[r] = d_tok;
    return;
  }
  if (!d_ok) {
    p_accept[r] = 0.0f;
    res_sum[r] = 1.0f;
    sampled_tok[r] = valid_best;
    return;
  }
  const float m_all = metal::max(d_val, m_other);
  const float d_mass = metal::exp(d_val - m_all);
  const float o_mass = s_other * metal::exp(m_other - m_all);
  const float tot = d_mass + o_mass;
  p_accept[r] = (tot > 0.0f) ? (d_mass / tot) : 0.0f;
  res_sum[r] = (tot > 0.0f) ? (o_mass / tot) : 0.0f;
  sampled_tok[r] = valid_best;
}

// ---------------------------------------------------------------------------
// 14. Split-K MMA Grouped MXFP8 Projection (o_a_proj batched decode/verify)
// ---------------------------------------------------------------------------

template <typename T, int BM>
[[kernel, max_total_threads_per_threadgroup(256)]] void
dsv41_mxfp8_grouped_proj_part(
    device float *part [[buffer(0)]],
    const device T *x [[buffer(1)]],
    const device uint32_t *w [[buffer(2)]],
    const device uint8_t *s [[buffer(3)]],
    constant int &G [[buffer(4)]],
    constant int &T_toks [[buffer(5)]],
    constant int &N [[buffer(6)]],
    constant int &K [[buffer(7)]],
    constant int &split_k [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int BN = 32;
  constexpr int BK = 64;
  constexpr int N_SGS = 2;
  constexpr int M_SGS = BM / 8;
  constexpr int THREADS = M_SGS * N_SGS * 32;

  const int g = int(tg_pos.y);
  const int n0 = int(tg_pos.x) * BN;
  const int z = int(tg_pos.z);
  const int sk = z % split_k;
  const int t0 = (z / split_k) * BM;
  if (g >= G || n0 >= N || t0 >= T_toks) {
    return;
  }
  const int n_tok = min(BM, T_toks - t0);
  const int k_chunk = K / split_k;
  const int k_start = sk * k_chunk;
  const int k_end = k_start + k_chunk;

  const uint sg_m = sg / N_SGS;
  const uint sg_n = sg % N_SGS;

  threadgroup T sh_x[BM][BK + 8];
  threadgroup T sh_w[BK][BN + 8];

  simdgroup_matrix<float, 8, 8> acc0(0.0f);
  simdgroup_matrix<float, 8, 8> acc1(0.0f);

  const device T *xg = x + int64_t(g) * T_toks * K;
  const int w_words = K >> 2;
  const int s_groups = K >> 5;
  const device uint32_t *wg = w + (int64_t(g) * N + n0) * w_words;
  const device uint8_t *sg_ptr = s + (int64_t(g) * N + n0) * s_groups;

  for (int kt = k_start; kt < k_end; kt += BK) {
    for (uint idx4 = tid * 4u; idx4 < uint(BM * BK); idx4 += uint(THREADS * 4)) {
      const int xm = int(idx4 >> 6);
      const int xk = int(idx4 & 63u);
      if (xm < n_tok) {
        *reinterpret_cast<threadgroup vec<T, 4> *>(&sh_x[xm][xk]) =
            *reinterpret_cast<const device vec<T, 4> *>(
                xg + int64_t(t0 + xm) * K + kt + xk);
      } else {
        *reinterpret_cast<threadgroup vec<T, 4> *>(&sh_x[xm][xk]) =
            vec<T, 4>(T(0.0f));
      }
    }
    for (uint w_idx = tid; w_idx < uint(BN * 4); w_idx += uint(THREADS)) {
      const int wn = int(w_idx >> 2);
      const int wk4 = int(w_idx & 3u);
      const uint4 q4 = *reinterpret_cast<const device uint4 *>(
          wg + wn * w_words + (kt >> 2) + wk4 * 4);
      const uint8_t sb = sg_ptr[wn * s_groups + (kt >> 5) + (wk4 >> 1)];
      const int k_base = wk4 * 16;
      const uint32_t words[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma clang loop unroll(full)
      for (int wi = 0; wi < 4; ++wi) {
        const uint32_t wv = words[wi];
        sh_w[k_base + wi * 4 + 0][wn] =
            T(dsv41_decode_fp8_ue8m0(uint8_t(wv & 0xFFu), sb));
        sh_w[k_base + wi * 4 + 1][wn] =
            T(dsv41_decode_fp8_ue8m0(uint8_t((wv >> 8) & 0xFFu), sb));
        sh_w[k_base + wi * 4 + 2][wn] =
            T(dsv41_decode_fp8_ue8m0(uint8_t((wv >> 16) & 0xFFu), sb));
        sh_w[k_base + wi * 4 + 3][wn] =
            T(dsv41_decode_fp8_ue8m0(uint8_t((wv >> 24) & 0xFFu), sb));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
    for (int ks = 0; ks < BK; ks += 8) {
      simdgroup_matrix<T, 8, 8> ma;
      simdgroup_matrix<T, 8, 8> mb0;
      simdgroup_matrix<T, 8, 8> mb1;
      simdgroup_load(ma, &sh_x[sg_m * 8][ks], BK + 8);
      simdgroup_load(mb0, &sh_w[ks][sg_n * 16 + 0], BN + 8);
      simdgroup_load(mb1, &sh_w[ks][sg_n * 16 + 8], BN + 8);
      simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
      simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float sh_out[BM][BN];
  simdgroup_store(acc0, &sh_out[sg_m * 8][sg_n * 16 + 0], BN);
  simdgroup_store(acc1, &sh_out[sg_m * 8][sg_n * 16 + 8], BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int gn = G * N;
  for (uint idx = tid; idx < uint(n_tok * BN); idx += uint(THREADS)) {
    const int m = int(idx / BN);
    const int n = int(idx % BN);
    part[(int64_t(sk) * T_toks + (t0 + m)) * gn + g * N + n0 + n] =
        sh_out[m][n];
  }
}

#define instantiate_dsv41_mxfp8_grouped_proj_part(type, bm_val)                 \
  template [[host_name("dsv41_mxfp8_grouped_proj_part_" #type "_bm" #bm_val)]] \
  [[kernel]] void dsv41_mxfp8_grouped_proj_part<type, bm_val>(                \
      device float *, const device type *, const device uint32_t *,             \
      const device uint8_t *, constant int &, constant int &, constant int &,   \
      constant int &, constant int &, uint3, uint, uint);

instantiate_dsv41_mxfp8_grouped_proj_part(bfloat16_t, 8);
instantiate_dsv41_mxfp8_grouped_proj_part(bfloat16_t, 16);
instantiate_dsv41_mxfp8_grouped_proj_part(bfloat16_t, 24);
instantiate_dsv41_mxfp8_grouped_proj_part(half, 8);
instantiate_dsv41_mxfp8_grouped_proj_part(half, 16);
instantiate_dsv41_mxfp8_grouped_proj_part(half, 24);

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void
dsv41_mxfp8_grouped_proj_reduce(
    device T *out [[buffer(0)]],
    const device float *part [[buffer(1)]],
    constant int &total_elems [[buffer(2)]],
    constant int &split_k [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const int idx4 = int(gid) * 4;
  if (idx4 >= total_elems) {
    return;
  }
  float4 tot = float4(0.0f);
  for (int sk = 0; sk < split_k; ++sk) {
    tot += *reinterpret_cast<const device float4 *>(
        part + int64_t(sk) * total_elems + idx4);
  }
  *reinterpret_cast<device vec<T, 4> *>(out + idx4) =
      vec<T, 4>(T(tot.x), T(tot.y), T(tot.z), T(tot.w));
}

template [[host_name("dsv41_mxfp8_grouped_proj_reduce_bfloat16_t")]]
[[kernel]] void dsv41_mxfp8_grouped_proj_reduce<bfloat16_t>(
    device bfloat16_t *, const device float *, constant int &, constant int &,
    uint);
template [[host_name("dsv41_mxfp8_grouped_proj_reduce_half")]]
[[kernel]] void dsv41_mxfp8_grouped_proj_reduce<half>(
    device half *, const device float *, constant int &, constant int &, uint);

// ---------------------------------------------------------------------------
// 13. Fused Single-TG Sparse Indexer Top-K and Candidate-Block Selection
// ---------------------------------------------------------------------------

inline uint32_t dsv41_float_to_ordered(float x) {
  uint32_t bits = as_type<uint32_t>(x);
  if (bits == 0x80000000u) {
    bits = 0u;
  }
  return ((bits & 0x80000000u) != 0u) ? ~bits : (bits | 0x80000000u);
}

inline void dsv41_bitonic_sort_512_asc(
    threadgroup int32_t *sh_ids,
    uint tid) {
  for (int k_stage = 2; k_stage <= 512; k_stage <<= 1) {
    for (int j = k_stage >> 1; j > 0; j >>= 1) {
      const int ixj = int(tid) ^ j;
      if (ixj > int(tid)) {
        const bool asc = ((int(tid) & k_stage) == 0);
        const int32_t a = sh_ids[tid];
        const int32_t b = sh_ids[ixj];
        if ((asc && a > b) || (!asc && a < b)) {
          sh_ids[tid] = b;
          sh_ids[ixj] = a;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

inline void dsv41_radix_step_hist_reduce(
    const threadgroup atomic_uint *sh_counts,
    threadgroup int *sh_sg,
    threadgroup int &tg_rem,
    threadgroup uint32_t &tg_prefix,
    threadgroup int &tg_bin_cnt,
    uint tid,
    uint sg,
    uint lane) {
  const uint rev_bin = (tid < 256u) ? (255u - tid) : 0u;
  const uint rev_c = (tid < 256u)
      ? atomic_load_explicit(&sh_counts[rev_bin], memory_order_relaxed)
      : 0u;
  const uint sg_excl = simd_prefix_exclusive_sum(rev_c);
  if (lane == 31u && sg < 8u) {
    sh_sg[sg] = int(sg_excl + rev_c);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const int v = (lane < 8u) ? sh_sg[lane] : 0;
    const int p = simd_prefix_exclusive_sum(v);
    if (lane < 8u) {
      sh_sg[lane] = p;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 256u && rev_c > 0u) {
    const int above = sh_sg[sg] + int(sg_excl);
    const int rem_now = tg_rem;
    if (above < rem_now && (above + int(rev_c)) >= rem_now) {
      tg_bin_cnt = int(rev_c);
      tg_rem = rem_now - above;
      tg_prefix = (tg_prefix << 8) | rev_bin;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline uint32_t dsv41_cand_block_ord(
    const device float *scores_row,
    int b,
    int cand_block_size,
    int max_entries,
    int vis,
    int last_block) {
  const int e0 = b * cand_block_size;
  if (e0 >= vis || e0 >= max_entries) {
    return 0u;
  }
  if (b == last_block) {
    return dsv41_float_to_ordered(INFINITY);
  }
  const int e1 = min(min(vis, max_entries), e0 + cand_block_size);
  float bmax = -INFINITY;
  for (int e = e0; e < e1; ++e) {
    const float sc = scores_row[e];
    if (!isnan(sc)) {
      bmax = fmax(bmax, sc);
    }
  }
  return (bmax > -INFINITY) ? dsv41_float_to_ordered(bmax) : 0u;
}

[[kernel, max_total_threads_per_threadgroup(512)]] void dsv41_indexer_topk_sorted(
    device int32_t *out_idx [[buffer(0)]],
    const device float *scores [[buffer(1)]],
    const device int32_t *entries [[buffer(2)]],
    const device int32_t *query_pos [[buffer(3)]],
    constant int &N [[buffer(4)]],
    constant int &ratio [[buffer(5)]],
    constant int &k [[buffer(6)]],
    constant int &has_entries [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int t = int(tg_pos.x);
  const int vis = (query_pos[t] + 1) / ratio;
  device int32_t *out_row = out_idx + int64_t(t) * k;
  const device float *scores_row = scores + int64_t(t) * N;
  const device int32_t *ent_row =
      (has_entries != 0) ? (entries + int64_t(t) * N) : nullptr;

  if (vis <= 0 || N <= 0 || k <= 0) {
    if (int(tid) < k) {
      out_row[tid] = -1;
    }
    return;
  }

  threadgroup atomic_uint sh_counts[256];
  threadgroup int sh_sg[16];
  threadgroup int32_t sh_out[512];
  threadgroup uint32_t sh_ord[2048];
  threadgroup int32_t sh_id[2048];
  threadgroup uint32_t tg_prefix;
  threadgroup int tg_rem;
  threadgroup int tg_valid;
  threadgroup atomic_int tg_out_cnt;
  threadgroup int tg_bin_cnt;
  threadgroup int tg_chunk_eq;

  if (tid < 256u) {
    atomic_store_explicit(&sh_counts[tid], 0u, memory_order_relaxed);
  }
  sh_out[tid] = 0x7FFFFFFF;
  if (tid == 0u) {
    tg_prefix = 0u;
    tg_rem = k;
    tg_valid = 0;
    atomic_store_explicit(&tg_out_cnt, 0, memory_order_relaxed);
    tg_bin_cnt = 0;
    tg_chunk_eq = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int local_valid = 0;
  const bool use_shared = (N <= 2048);
  for (int c = int(tid); c < N; c += 512) {
    const int32_t eid = (has_entries != 0) ? ent_row[c] : int32_t(c);
    const float sc = scores_row[c];
    const bool valid =
        (eid >= 0) && (eid < vis) && !isnan(sc) && (sc > -INFINITY);
    uint32_t ord = 0u;
    if (valid) {
      local_valid += 1;
      ord = dsv41_float_to_ordered(sc);
      atomic_fetch_add_explicit(&sh_counts[ord >> 24], 1u, memory_order_relaxed);
    }
    if (use_shared) {
      sh_id[c] = valid ? eid : -1;
      sh_ord[c] = ord;
    }
  }
  const int sg_val = simd_sum(local_valid);
  if (lane == 0u) {
    sh_sg[sg] = sg_val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const int v = (lane < 16u) ? sh_sg[lane] : 0;
    const int tot = simd_sum(v);
    if (lane == 0u) {
      tg_valid = tot;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tg_valid <= 0) {
    if (int(tid) < k) {
      out_row[tid] = -1;
    }
    return;
  }

  if (tg_valid <= k) {
    if (use_shared) {
      for (int c = int(tid); c < N; c += 512) {
        const int32_t eid = sh_id[c];
        if (eid >= 0) {
          const int pos =
              atomic_fetch_add_explicit(&tg_out_cnt, 1, memory_order_relaxed);
          if (pos < k) {
            sh_out[pos] = eid;
          }
        }
      }
    } else {
      for (int c = int(tid); c < N; c += 512) {
        const int32_t eid = (has_entries != 0) ? ent_row[c] : int32_t(c);
        const float sc = scores_row[c];
        if (eid >= 0 && eid < vis && !isnan(sc) && sc > -INFINITY) {
          const int pos =
              atomic_fetch_add_explicit(&tg_out_cnt, 1, memory_order_relaxed);
          if (pos < k) {
            sh_out[pos] = eid;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dsv41_bitonic_sort_512_asc(sh_out, tid);
    if (int(tid) < k) {
      const int32_t val = sh_out[tid];
      out_row[tid] = (val == 0x7FFFFFFF) ? -1 : val;
    }
    return;
  }

  dsv41_radix_step_hist_reduce(
      sh_counts, sh_sg, tg_rem, tg_prefix, tg_bin_cnt, tid, sg, lane);

  for (int pass = 0; pass < 3; ++pass) {
    const int shift = 16 - pass * 8;
    const uint32_t pref = tg_prefix;
    if (tid < 256u) {
      atomic_store_explicit(&sh_counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (use_shared) {
      for (int c = int(tid); c < N; c += 512) {
        if (sh_id[c] >= 0) {
          const uint32_t ord = sh_ord[c];
          if ((ord >> (shift + 8)) == pref) {
            atomic_fetch_add_explicit(
                &sh_counts[(ord >> shift) & 0xFFu], 1u, memory_order_relaxed);
          }
        }
      }
    } else {
      for (int c = int(tid); c < N; c += 512) {
        const int32_t eid = (has_entries != 0) ? ent_row[c] : int32_t(c);
        const float sc = scores_row[c];
        if (eid >= 0 && eid < vis && !isnan(sc) && sc > -INFINITY) {
          const uint32_t ord = dsv41_float_to_ordered(sc);
          if ((ord >> (shift + 8)) == pref) {
            atomic_fetch_add_explicit(
                &sh_counts[(ord >> shift) & 0xFFu], 1u, memory_order_relaxed);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dsv41_radix_step_hist_reduce(
        sh_counts, sh_sg, tg_rem, tg_prefix, tg_bin_cnt, tid, sg, lane);
  }

  const uint32_t thresh_u = tg_prefix;
  const int rem_ties = tg_rem;
  const bool take_all_eq = (tg_bin_cnt <= rem_ties);

  if (use_shared) {
    for (int c = int(tid); c < N; c += 512) {
      const int32_t eid = sh_id[c];
      if (eid >= 0) {
        const uint32_t ord = sh_ord[c];
        if ((ord > thresh_u) || (take_all_eq && ord == thresh_u)) {
          const int pos =
              atomic_fetch_add_explicit(&tg_out_cnt, 1, memory_order_relaxed);
          if (pos < k) {
            sh_out[pos] = eid;
          }
        }
      }
    }
  } else {
    for (int c = int(tid); c < N; c += 512) {
      const int32_t eid = (has_entries != 0) ? ent_row[c] : int32_t(c);
      const float sc = scores_row[c];
      if (eid >= 0 && eid < vis && !isnan(sc) && sc > -INFINITY) {
        const uint32_t ord = dsv41_float_to_ordered(sc);
        if ((ord > thresh_u) || (take_all_eq && ord == thresh_u)) {
          const int pos =
              atomic_fetch_add_explicit(&tg_out_cnt, 1, memory_order_relaxed);
          if (pos < k) {
            sh_out[pos] = eid;
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!take_all_eq) {
    for (int base = 0; base < N; base += 512) {
      const int base_out =
          atomic_load_explicit(&tg_out_cnt, memory_order_relaxed);
      if (base_out >= k) {
        break;
      }
      const int col = base + int(tid);
      int32_t eq_id = -1;
      if (col < N) {
        if (use_shared) {
          const int32_t eid = sh_id[col];
          if (eid >= 0 && sh_ord[col] == thresh_u) {
            eq_id = eid;
          }
        } else {
          const int32_t eid = (has_entries != 0) ? ent_row[col] : int32_t(col);
          const float sc = scores_row[col];
          if (eid >= 0 && eid < vis && !isnan(sc) && sc > -INFINITY &&
              dsv41_float_to_ordered(sc) == thresh_u) {
            eq_id = eid;
          }
        }
      }
      const int match = (eq_id >= 0) ? 1 : 0;
      const int sg_ex = simd_prefix_exclusive_sum(match);
      if (lane == 31u) {
        sh_sg[sg] = sg_ex + match;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const int v = (lane < 16u) ? sh_sg[lane] : 0;
        const int p = simd_prefix_exclusive_sum(v);
        if (lane < 16u) {
          sh_sg[lane] = p;
        }
        if (lane == 15u) {
          tg_chunk_eq = p + v;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const int dst_pos = base_out + sh_sg[sg] + sg_ex;
      if (match != 0 && dst_pos < k) {
        sh_out[dst_pos] = eq_id;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        atomic_store_explicit(
            &tg_out_cnt, min(k, base_out + tg_chunk_eq), memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  dsv41_bitonic_sort_512_asc(sh_out, tid);
  if (int(tid) < k) {
    const int32_t val = sh_out[tid];
    out_row[tid] = (val == 0x7FFFFFFF) ? -1 : val;
  }
}

[[kernel, max_total_threads_per_threadgroup(512)]] void
dsv41_indexer_cand_blocks_sorted(
    device int32_t *out_blocks [[buffer(0)]],
    const device float *scores [[buffer(1)]],
    const device int32_t *query_pos [[buffer(2)]],
    constant int &max_entries [[buffer(3)]],
    constant int &ratio [[buffer(4)]],
    constant int &cand_block_size [[buffer(5)]],
    constant int &num_blocks [[buffer(6)]],
    constant int &k_blocks [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int t = int(tg_pos.x);
  const int vis = (query_pos[t] + 1) / ratio;
  device int32_t *out_row = out_blocks + int64_t(t) * k_blocks;
  const device float *scores_row = scores + int64_t(t) * max_entries;

  if (vis <= 0 || num_blocks <= 0 || k_blocks <= 0) {
    if (int(tid) < k_blocks) {
      out_row[tid] = -1;
    }
    return;
  }
  const int last_block = (vis - 1) / cand_block_size;

  threadgroup atomic_uint sh_counts[256];
  threadgroup int sh_sg[16];
  threadgroup int32_t sh_out[512];
  threadgroup uint32_t sh_ord[4096];
  threadgroup uint32_t tg_prefix;
  threadgroup int tg_rem;
  threadgroup int tg_valid;
  threadgroup atomic_int tg_out_cnt;
  threadgroup int tg_bin_cnt;
  threadgroup int tg_chunk_eq;

  if (tid < 256u) {
    atomic_store_explicit(&sh_counts[tid], 0u, memory_order_relaxed);
  }
  sh_out[tid] = 0x7FFFFFFF;
  if (tid == 0u) {
    tg_prefix = 0u;
    tg_rem = k_blocks;
    tg_valid = 0;
    atomic_store_explicit(&tg_out_cnt, 0, memory_order_relaxed);
    tg_bin_cnt = 0;
    tg_chunk_eq = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int local_valid = 0;
  const bool use_shared = (num_blocks <= 4096);
  for (int b = int(tid); b < num_blocks; b += 512) {
    const uint32_t ord = dsv41_cand_block_ord(
        scores_row, b, cand_block_size, max_entries, vis, last_block);
    if (ord > 0u) {
      local_valid += 1;
      atomic_fetch_add_explicit(&sh_counts[ord >> 24], 1u, memory_order_relaxed);
    }
    if (use_shared) {
      sh_ord[b] = ord;
    }
  }
  const int sg_val = simd_sum(local_valid);
  if (lane == 0u) {
    sh_sg[sg] = sg_val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const int v = (lane < 16u) ? sh_sg[lane] : 0;
    const int tot = simd_sum(v);
    if (lane == 0u) {
      tg_valid = tot;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tg_valid <= 0) {
    if (int(tid) < k_blocks) {
      out_row[tid] = -1;
    }
    return;
  }

  if (tg_valid <= k_blocks) {
    for (int b = int(tid); b < num_blocks; b += 512) {
      const uint32_t ord = use_shared
          ? sh_ord[b]
          : dsv41_cand_block_ord(
                scores_row, b, cand_block_size, max_entries, vis, last_block);
      if (ord > 0u) {
        const int pos =
            atomic_fetch_add_explicit(&tg_out_cnt, 1, memory_order_relaxed);
        if (pos < k_blocks) {
          sh_out[pos] = int32_t(b);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dsv41_bitonic_sort_512_asc(sh_out, tid);
    if (int(tid) < k_blocks) {
      const int32_t val = sh_out[tid];
      out_row[tid] = (val == 0x7FFFFFFF) ? -1 : val;
    }
    return;
  }

  dsv41_radix_step_hist_reduce(
      sh_counts, sh_sg, tg_rem, tg_prefix, tg_bin_cnt, tid, sg, lane);

  for (int pass = 0; pass < 3; ++pass) {
    const int shift = 16 - pass * 8;
    const uint32_t pref = tg_prefix;
    if (tid < 256u) {
      atomic_store_explicit(&sh_counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int b = int(tid); b < num_blocks; b += 512) {
      const uint32_t ord = use_shared
          ? sh_ord[b]
          : dsv41_cand_block_ord(
                scores_row, b, cand_block_size, max_entries, vis, last_block);
      if (ord > 0u && (ord >> (shift + 8)) == pref) {
        atomic_fetch_add_explicit(
            &sh_counts[(ord >> shift) & 0xFFu], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dsv41_radix_step_hist_reduce(
        sh_counts, sh_sg, tg_rem, tg_prefix, tg_bin_cnt, tid, sg, lane);
  }

  const uint32_t thresh_u = tg_prefix;
  const int rem_ties = tg_rem;
  const bool take_all_eq = (tg_bin_cnt <= rem_ties);

  for (int b = int(tid); b < num_blocks; b += 512) {
    const uint32_t ord = use_shared
        ? sh_ord[b]
        : dsv41_cand_block_ord(
              scores_row, b, cand_block_size, max_entries, vis, last_block);
    if (ord > 0u && ((ord > thresh_u) || (take_all_eq && ord == thresh_u))) {
      const int pos =
          atomic_fetch_add_explicit(&tg_out_cnt, 1, memory_order_relaxed);
      if (pos < k_blocks) {
        sh_out[pos] = int32_t(b);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!take_all_eq) {
    for (int base = 0; base < num_blocks; base += 512) {
      const int base_out =
          atomic_load_explicit(&tg_out_cnt, memory_order_relaxed);
      if (base_out >= k_blocks) {
        break;
      }
      const int b = base + int(tid);
      bool match = false;
      if (b < num_blocks) {
        const uint32_t ord = use_shared
            ? sh_ord[b]
            : dsv41_cand_block_ord(
                  scores_row, b, cand_block_size, max_entries, vis, last_block);
        match = (ord == thresh_u);
      }
      const int m_int = match ? 1 : 0;
      const int sg_ex = simd_prefix_exclusive_sum(m_int);
      if (lane == 31u) {
        sh_sg[sg] = sg_ex + m_int;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const int v = (lane < 16u) ? sh_sg[lane] : 0;
        const int p = simd_prefix_exclusive_sum(v);
        if (lane < 16u) {
          sh_sg[lane] = p;
        }
        if (lane == 15u) {
          tg_chunk_eq = p + v;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const int dst_pos = base_out + sh_sg[sg] + sg_ex;
      if (match && dst_pos < k_blocks) {
        sh_out[dst_pos] = int32_t(b);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        atomic_store_explicit(
            &tg_out_cnt, min(k_blocks, base_out + tg_chunk_eq), memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  dsv41_bitonic_sort_512_asc(sh_out, tid);
  if (int(tid) < k_blocks) {
    const int32_t val = sh_out[tid];
    out_row[tid] = (val == 0x7FFFFFFF) ? -1 : val;
  }
}

// ---------------------------------------------------------------------------
// 14. Vocab-Sharded TP Stochastic Speculative Verification
// ---------------------------------------------------------------------------

constexpr constant float DSV41_SV_Q32_UNIT = 4294967296.0f;
constexpr constant uint DSV41_SV_PKT_CAP = 1024u;
constexpr constant uint DSV41_SV_PKT_STRIDE = 2054u;

inline float dsv41_sv_ordered_to_float(uint32_t o) {
  const uint32_t mask = (o & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
  return as_type<float>(o ^ mask);
}

inline uint dsv41_sv_dist_bin(float d) {
  if (isnan(d)) {
    return 255u;
  }
  const float f = d * 16.0f;
  if (f <= 0.0f) {
    return 255u;
  }
  const uint idx = (f >= 255.0f) ? 255u : uint(f);
  return 255u - idx;
}

inline void dsv41_sv_float_to_q32(float x, thread uint &hi, thread uint &lo) {
  if (x <= 0.0f) {
    hi = 0u;
    lo = 0u;
    return;
  }
  hi = uint(x);
  const float rem = (x - float(hi)) * DSV41_SV_Q32_UNIT;
  if (rem >= DSV41_SV_Q32_UNIT) {
    hi += 1u;
    lo = 0u;
  } else if (rem > 0.0f) {
    lo = uint(rem);
  } else {
    lo = 0u;
  }
}

inline ulong dsv41_sv_prob_mass(float weight, float mass_scale) {
  uint hi, lo;
  dsv41_sv_float_to_q32(weight * mass_scale, hi, lo);
  return (ulong(hi) << 32u) | lo;
}

inline ulong dsv41_sv_top_p_budget(ulong total_mass, float top_p) {
  const uint fraction = uint(top_p * DSV41_SV_Q32_UNIT);
  return (total_mass >> 32u) * fraction +
      ((ulong(uint(total_mass)) * fraction) >> 32u);
}

inline ulong dsv41_sv_prefix_mass(ulong mass) {
  ulong prefix_mass = 0u;
  for (uint shift = 0u; shift < 64u; shift += 16u) {
    const uint part = uint(mass >> shift) & 0xFFFFu;
    prefix_mass += ulong(simd_prefix_exclusive_sum(part)) << shift;
  }
  return prefix_mass;
}

inline void dsv41_sv_bitonic_sort_desc(
    threadgroup float *vals,
    threadgroup uint32_t *toks,
    uint n,
    uint tid,
    uint tg_size) {
  uint sort_n = 1u;
  while (sort_n < n) {
    sort_n <<= 1u;
  }
  for (uint i = n + tid; i < sort_n; i += tg_size) {
    vals[i] = -INFINITY;
    toks[i] = 0xFFFFFFFFu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint k = 2u; k <= sort_n; k <<= 1u) {
    for (uint j = k >> 1u; j > 0u; j >>= 1u) {
      for (uint i = tid; i < sort_n; i += tg_size) {
        const uint ixj = i ^ j;
        if (ixj > i) {
          const float a = vals[i];
          const float b = vals[ixj];
          const uint32_t ta = toks[i];
          const uint32_t tb = toks[ixj];
          const bool asc = ((i & k) != 0u);
          const bool a_after_b = (a < b) || (a == b && ta > tb);
          const bool b_after_a = (a > b) || (a == b && ta < tb);
          if (asc ? b_after_a : a_after_b) {
            vals[i] = b;
            vals[ixj] = a;
            toks[i] = tb;
            toks[ixj] = ta;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

inline void dsv41_sv_resolve_row(
    device float *p_accept,
    device float *res_sum,
    device int *sampled_tok,
    int r,
    int d_tok,
    int vocab_size,
    bool d_ok,
    float d_val,
    float m_other,
    float s_other,
    int best_tok) {
  const int valid_best =
      (best_tok >= 0 && best_tok < vocab_size) ? best_tok : 0;
  if (d_tok < 0 || d_tok >= vocab_size) {
    p_accept[r] = 0.0f;
    res_sum[r] = 0.0f;
    sampled_tok[r] = valid_best;
    return;
  }
  if (!(s_other > 0.0f && isfinite(m_other))) {
    p_accept[r] = d_ok ? 1.0f : 0.0f;
    res_sum[r] = 0.0f;
    sampled_tok[r] = d_tok;
    return;
  }
  if (!d_ok) {
    p_accept[r] = 0.0f;
    res_sum[r] = 1.0f;
    sampled_tok[r] = valid_best;
    return;
  }
  const float m_all = metal::max(d_val, m_other);
  const float d_mass = metal::exp(d_val - m_all);
  const float o_mass = s_other * metal::exp(m_other - m_all);
  const float tot = d_mass + o_mass;
  p_accept[r] = (tot > 0.0f) ? (d_mass / tot) : 0.0f;
  res_sum[r] = (tot > 0.0f) ? (o_mass / tot) : 0.0f;
  sampled_tok[r] = valid_best;
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(512)]] void
dsv41_stoch_verify_shard_unfiltered(
    device float *packet [[buffer(0)]],
    const device T *local_logits [[buffer(1)]],
    const device int *draft_tokens [[buffer(2)]],
    const device float *temperatures [[buffer(3)]],
    constant int &v_local [[buffer(4)]],
    constant int &vocab_offset [[buffer(5)]],
    constant int &vocab_size [[buffer(6)]],
    constant uint &seed_lo [[buffer(7)]],
    constant uint &seed_hi [[buffer(8)]],
    uint tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int r = int(tg_pos);
  const int active_cols = max(0, min(v_local, vocab_size - vocab_offset));
  const device T *row_ptr = local_logits + int64_t(r) * int64_t(v_local);
  const int d_tok = draft_tokens[r];
  const float temp = temperatures[r];
  const bool scale_logits = (temp > 0.0f && temp != 1.0f);

  float local_max = -INFINITY;
  float local_sum = 0.0f;
  float best_g = -INFINITY;
  int best_col = 0x7FFFFFFF;

  for (int col = int(tid); col < active_cols; col += 512) {
    const float raw = float(row_ptr[col]);
    const float v = scale_logits ? (raw / temp) : raw;
    const int global_col = vocab_offset + col;
    if (global_col == d_tok || !isfinite(v)) {
      continue;
    }
    if (v > local_max) {
      local_sum = (local_sum > 0.0f && isfinite(local_max))
          ? (local_sum * metal::exp(local_max - v) + 1.0f)
          : 1.0f;
      local_max = v;
    } else if (v == local_max) {
      local_sum += 1.0f;
    } else {
      const float diff = v - local_max;
      if (diff > -88.0f) {
        local_sum += metal::exp(diff);
      }
    }
    const float g =
        v + dsv41_stoch_gumbel(seed_lo, seed_hi, uint(r), uint(global_col));
    if (g > best_g || (g == best_g && global_col < best_col)) {
      best_g = g;
      best_col = global_col;
    }
  }

  const float sg_max = simd_max(local_max);
  const float term = (local_sum > 0.0f && isfinite(local_max) && isfinite(sg_max))
      ? ((local_max == sg_max) ? local_sum
                               : local_sum * metal::exp(local_max - sg_max))
      : 0.0f;
  const float sg_sum = simd_sum(term);
  const float sg_g = simd_max(best_g);
  const int sg_col = simd_min((best_g == sg_g) ? best_col : 0x7FFFFFFF);

  threadgroup float sh_m[16];
  threadgroup float sh_s[16];
  threadgroup float sh_g[16];
  threadgroup int sh_c[16];
  if (lane == 0u) {
    sh_m[sg] = sg_max;
    sh_s[sg] = sg_sum;
    sh_g[sg] = sg_g;
    sh_c[sg] = sg_col;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float m = (lane < 16u) ? sh_m[lane] : -INFINITY;
    const float s = (lane < 16u) ? sh_s[lane] : 0.0f;
    const float bg = (lane < 16u) ? sh_g[lane] : -INFINITY;
    const int bc = (lane < 16u) ? sh_c[lane] : 0x7FFFFFFF;

    const float tg_max = simd_max(m);
    const float tterm = (s > 0.0f && isfinite(m) && isfinite(tg_max))
        ? ((m == tg_max) ? s : s * metal::exp(m - tg_max))
        : 0.0f;
    const float tg_sum = simd_sum(tterm);
    const float tg_g = simd_max(bg);
    const int tg_col = simd_min((bg == tg_g) ? bc : 0x7FFFFFFF);
    if (lane == 0u) {
      float d_scaled = -INFINITY;
      if (d_tok >= vocab_offset && d_tok < vocab_offset + active_cols) {
        const float draw = float(row_ptr[d_tok - vocab_offset]);
        const float dv = scale_logits ? (draw / temp) : draw;
        if (isfinite(dv)) {
          d_scaled = dv;
        }
      }
      device float *out = packet + int64_t(r) * 5;
      out[0] = tg_max;
      out[1] = tg_sum;
      out[2] = tg_g;
      out[3] = as_type<float>(tg_col);
      out[4] = d_scaled;
    }
  }
}

#define INSTANTIATE_SV_UNFILTERED(T)                                           \
  template [[host_name("dsv41_stoch_verify_shard_unfiltered_" #T)]]            \
  [[kernel]] void dsv41_stoch_verify_shard_unfiltered<T>(                      \
      device float *, const device T *, const device int *,                    \
      const device float *, constant int &, constant int &, constant int &,    \
      constant uint &, constant uint &, uint, uint, uint, uint);

INSTANTIATE_SV_UNFILTERED(bfloat16_t);
INSTANTIATE_SV_UNFILTERED(half);
INSTANTIATE_SV_UNFILTERED(float);
#undef INSTANTIATE_SV_UNFILTERED

[[kernel, max_total_threads_per_threadgroup(32)]] void
dsv41_stoch_verify_merge_unfiltered(
    device float *p_accept [[buffer(0)]],
    device float *res_sum [[buffer(1)]],
    device int *sampled_tok [[buffer(2)]],
    const device float *gathered [[buffer(3)]],
    const device int *draft_tokens [[buffer(4)]],
    constant int &world [[buffer(5)]],
    constant int &m_rows [[buffer(6)]],
    constant int &vocab_size [[buffer(7)]],
    uint tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int r = int(tg_pos);
  float m = -INFINITY;
  float s = 0.0f;
  float bg = -INFINITY;
  int bc = 0x7FFFFFFF;
  float dv = -INFINITY;

  if (int(lane) < world) {
    const device float *pkt =
        gathered + (int64_t(lane) * m_rows + int64_t(r)) * 5;
    m = pkt[0];
    s = pkt[1];
    bg = pkt[2];
    bc = as_type<int>(pkt[3]);
    dv = pkt[4];
  }

  const float m_other = simd_max(m);
  const float term = (s > 0.0f && isfinite(m) && isfinite(m_other))
      ? ((m == m_other) ? s : s * metal::exp(m - m_other))
      : 0.0f;
  const float s_other = simd_sum(term);
  const float best_g = simd_max(bg);
  const int best_tok = simd_min((bg == best_g) ? bc : 0x7FFFFFFF);
  const float d_val = simd_max(isfinite(dv) ? dv : -INFINITY);
  if (lane == 0u) {
    dsv41_sv_resolve_row(
        p_accept,
        res_sum,
        sampled_tok,
        r,
        draft_tokens[r],
        vocab_size,
        isfinite(d_val),
        d_val,
        m_other,
        s_other,
        best_tok);
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(512)]] void
dsv41_stoch_verify_shard_topk_packet(
    device float *packet [[buffer(0)]],
    const device T *local_logits [[buffer(1)]],
    const device int *draft_tokens [[buffer(2)]],
    const device float *temperatures [[buffer(3)]],
    constant int &v_local [[buffer(4)]],
    constant int &vocab_offset [[buffer(5)]],
    constant int &vocab_size [[buffer(6)]],
    uint tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int r = int(tg_pos);
  const int active_cols = max(0, min(v_local, vocab_size - vocab_offset));
  const device T *row_ptr = local_logits + int64_t(r) * int64_t(v_local);
  const int d_tok = draft_tokens[r];
  const float temp = temperatures[r];
  const bool scale_logits = (temp > 0.0f && temp != 1.0f);
  device float *pkt = packet + int64_t(r) * DSV41_SV_PKT_STRIDE;

  threadgroup float sh_cand_v[DSV41_SV_PKT_CAP];
  threadgroup uint32_t sh_cand_t[DSV41_SV_PKT_CAP];
  threadgroup atomic_uint sh_counts[256];
  threadgroup float sh_sg_f[16];
  threadgroup uint32_t sh_sg_u[16];
  threadgroup float sh_row_max;
  threadgroup uint32_t sh_valid_count;
  threadgroup float sh_d_scaled;
  threadgroup atomic_uint sh_cand_cnt;
  threadgroup int sh_selected_bin;
  threadgroup uint32_t sh_count_above;
  threadgroup uint32_t sh_bin_count;
  threadgroup uint32_t sh_rank_in_bin;
  threadgroup uint32_t sh_radix_prefix;
  threadgroup uint32_t sh_radix_rem;
  threadgroup uint32_t sh_radix_cnt;
  threadgroup float sh_cut_val;
  threadgroup uint32_t sh_cut_tok;
  threadgroup uint32_t sh_strictly_above;
  threadgroup uint32_t sh_ties_seen;
  threadgroup float sh_floor_logit;
  threadgroup float sh_tail_sum;

  float local_max = -INFINITY;
  uint32_t local_valid = 0u;
  for (int col = int(tid); col < active_cols; col += 512) {
    const float raw = float(row_ptr[col]);
    const float v = scale_logits ? (raw / temp) : raw;
    if (!isnan(v) && v > -INFINITY) {
      local_max = fmax(local_max, v);
      local_valid += 1u;
    }
  }
  const float sg_max = simd_max(local_max);
  const uint32_t sg_val = simd_sum(local_valid);
  if (lane == 0u) {
    sh_sg_f[sg] = sg_max;
    sh_sg_u[sg] = sg_val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float rmax = -INFINITY;
    uint32_t vtot = 0u;
    for (uint g = 0u; g < 16u; ++g) {
      rmax = fmax(rmax, sh_sg_f[g]);
      vtot += sh_sg_u[g];
    }
    sh_row_max = rmax;
    sh_valid_count = vtot;
    float ds = -INFINITY;
    if (d_tok >= vocab_offset && d_tok < vocab_offset + active_cols) {
      const float draw = float(row_ptr[d_tok - vocab_offset]);
      const float dv = scale_logits ? (draw / temp) : draw;
      if (!isnan(dv) && dv > -INFINITY) {
        ds = dv;
      }
    }
    sh_d_scaled = ds;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float row_max = sh_row_max;
  const uint32_t valid_count = sh_valid_count;
  const float d_scaled = sh_d_scaled;

  if (valid_count == 0u || !isfinite(row_max)) {
    if (tid == 0u) {
      pkt[0] = row_max;
      pkt[1] = 0.0f;
      pkt[2] = (valid_count > 0u) ? row_max : -INFINITY;
      pkt[3] = d_scaled;
      pkt[4] = as_type<float>(0u);
      pkt[5] = as_type<float>(valid_count);
    }
    return;
  }

  if (valid_count <= DSV41_SV_PKT_CAP) {
    if (tid == 0u) {
      atomic_store_explicit(&sh_cand_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int col = int(tid); col < active_cols; col += 512) {
      const float raw = float(row_ptr[col]);
      const float v = scale_logits ? (raw / temp) : raw;
      if (!isnan(v) && v > -INFINITY) {
        const uint32_t pos =
            atomic_fetch_add_explicit(&sh_cand_cnt, 1u, memory_order_relaxed);
        if (pos < DSV41_SV_PKT_CAP) {
          sh_cand_v[pos] = v;
          sh_cand_t[pos] = uint32_t(vocab_offset + col);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t n_cand = min(
        atomic_load_explicit(&sh_cand_cnt, memory_order_relaxed),
        DSV41_SV_PKT_CAP);
    dsv41_sv_bitonic_sort_desc(
        sh_cand_v, sh_cand_t, n_cand, tid, 512u);

    if (tid == 0u) {
      pkt[0] = row_max;
      pkt[1] = 0.0f;
      pkt[2] = -INFINITY;
      pkt[3] = d_scaled;
      pkt[4] = as_type<float>(n_cand);
      pkt[5] = as_type<float>(valid_count);
    }
    for (uint i = tid; i < DSV41_SV_PKT_CAP; i += 512u) {
      pkt[6u + i] = (i < n_cand) ? sh_cand_v[i] : -INFINITY;
      pkt[6u + DSV41_SV_PKT_CAP + i] = (i < n_cand)
          ? as_type<float>(sh_cand_t[i])
          : as_type<float>(0xFFFFFFFFu);
    }
    return;
  }

  // Distance histogram over 256 bins to isolate rank 1024.
  if (tid < 256u) {
    atomic_store_explicit(&sh_counts[tid], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint32_t local_tail_cnt = 0u;
  for (int col = int(tid); col < active_cols; col += 512) {
    const float raw = float(row_ptr[col]);
    const float v = scale_logits ? (raw / temp) : raw;
    if (!isnan(v) && v > -INFINITY) {
      const uint bin = dsv41_sv_dist_bin(row_max - v);
      if (bin == 0u) {
        local_tail_cnt += 1u;
      } else {
        atomic_fetch_add_explicit(
            &sh_counts[bin], 1u, memory_order_relaxed);
      }
    }
  }
  const uint32_t sg_tail = simd_sum(local_tail_cnt);
  if (lane == 0u && sg_tail != 0u) {
    atomic_fetch_add_explicit(&sh_counts[0], sg_tail, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint32_t above = 0u;
    uint32_t rem = DSV41_SV_PKT_CAP;
    int sel = 0;
    for (int bin = 255; bin >= 0; --bin) {
      const uint32_t c =
          atomic_load_explicit(&sh_counts[bin], memory_order_relaxed);
      if (c >= rem) {
        sel = bin;
        sh_count_above = above;
        sh_bin_count = c;
        sh_rank_in_bin = rem;
        break;
      }
      above += c;
      rem -= c;
    }
    sh_selected_bin = sel;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int selected_bin = sh_selected_bin;
  const uint32_t count_above = sh_count_above;
  const uint32_t bin_count = sh_bin_count;
  const uint32_t rank_in_bin = sh_rank_in_bin;
  const bool exact_top_bins = (count_above + bin_count == DSV41_SV_PKT_CAP);

  if (exact_top_bins) {
    if (tid == 0u) {
      atomic_store_explicit(&sh_cand_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int col = int(tid); col < active_cols; col += 512) {
      const float raw = float(row_ptr[col]);
      const float v = scale_logits ? (raw / temp) : raw;
      if (!isnan(v) && v > -INFINITY &&
          int(dsv41_sv_dist_bin(row_max - v)) >= selected_bin) {
        const uint32_t pos =
            atomic_fetch_add_explicit(&sh_cand_cnt, 1u, memory_order_relaxed);
        if (pos < DSV41_SV_PKT_CAP) {
          sh_cand_v[pos] = v;
          sh_cand_t[pos] = uint32_t(vocab_offset + col);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    dsv41_sv_bitonic_sort_desc(
        sh_cand_v, sh_cand_t, DSV41_SV_PKT_CAP, tid, 512u);
    if (tid == 0u) {
      sh_cut_val = sh_cand_v[DSV41_SV_PKT_CAP - 1u];
      sh_cut_tok = sh_cand_t[DSV41_SV_PKT_CAP - 1u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (bin_count <= DSV41_SV_PKT_CAP) {
    if (tid == 0u) {
      atomic_store_explicit(&sh_cand_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int col = int(tid); col < active_cols; col += 512) {
      const float raw = float(row_ptr[col]);
      const float v = scale_logits ? (raw / temp) : raw;
      if (!isnan(v) && v > -INFINITY &&
          int(dsv41_sv_dist_bin(row_max - v)) == selected_bin) {
        const uint32_t pos =
            atomic_fetch_add_explicit(&sh_cand_cnt, 1u, memory_order_relaxed);
        if (pos < DSV41_SV_PKT_CAP) {
          sh_cand_v[pos] = v;
          sh_cand_t[pos] = uint32_t(vocab_offset + col);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t n_bin = min(
        atomic_load_explicit(&sh_cand_cnt, memory_order_relaxed),
        DSV41_SV_PKT_CAP);
    dsv41_sv_bitonic_sort_desc(sh_cand_v, sh_cand_t, n_bin, tid, 512u);
    if (tid == 0u) {
      sh_cut_val = sh_cand_v[rank_in_bin - 1u];
      sh_cut_tok = sh_cand_t[rank_in_bin - 1u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    // Exact 4-pass MSB radix select inside selected_bin.
    if (tid == 0u) {
      sh_radix_prefix = 0u;
      sh_radix_rem = rank_in_bin;
      sh_radix_cnt = bin_count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
      const uint32_t rem = sh_radix_rem;
      const uint32_t cur_cnt = sh_radix_cnt;
      const uint32_t prefix = sh_radix_prefix;
      const uint shift = 24u - pass * 8u;
      const uint32_t rmask = (pass == 0u) ? 0u : (~0u << (shift + 8u));

      if (rem == 1u || rem == cur_cnt) {
        const bool want_max = (rem == 1u);
        uint32_t lex = want_max ? 0u : 0xFFFFFFFFu;
        for (int col = int(tid); col < active_cols; col += 512) {
          const float raw = float(row_ptr[col]);
          const float v = scale_logits ? (raw / temp) : raw;
          if (!isnan(v) && v > -INFINITY &&
              int(dsv41_sv_dist_bin(row_max - v)) == selected_bin) {
            const uint32_t o = dsv41_float_to_ordered(v);
            if ((o & rmask) == prefix) {
              lex = want_max ? max(lex, o) : min(lex, o);
            }
          }
        }
        const uint32_t sg_ex = want_max ? simd_max(lex) : simd_min(lex);
        if (lane == 0u) {
          sh_sg_u[sg] = sg_ex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
          uint32_t ex = want_max ? 0u : 0xFFFFFFFFu;
          for (uint g = 0u; g < 16u; ++g) {
            ex = want_max ? max(ex, sh_sg_u[g]) : min(ex, sh_sg_u[g]);
          }
          sh_radix_prefix = ex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        break;
      }

      if (tid < 256u) {
        atomic_store_explicit(&sh_counts[tid], 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int col = int(tid); col < active_cols; col += 512) {
        const float raw = float(row_ptr[col]);
        const float v = scale_logits ? (raw / temp) : raw;
        if (!isnan(v) && v > -INFINITY &&
            int(dsv41_sv_dist_bin(row_max - v)) == selected_bin) {
          const uint32_t o = dsv41_float_to_ordered(v);
          if ((o & rmask) == prefix) {
            atomic_fetch_add_explicit(
                &sh_counts[(o >> shift) & 0xFFu], 1u, memory_order_relaxed);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (tid == 0u) {
        uint32_t rleft = rem;
        for (int b = 255; b >= 0; --b) {
          const uint32_t c =
              atomic_load_explicit(&sh_counts[b], memory_order_relaxed);
          if (c >= rleft) {
            sh_radix_prefix = prefix | (uint32_t(b) << shift);
            sh_radix_rem = rleft;
            sh_radix_cnt = c;
            break;
          }
          rleft -= c;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float cut_val = dsv41_sv_ordered_to_float(sh_radix_prefix);
    uint32_t local_above = 0u;
    for (int col = int(tid); col < active_cols; col += 512) {
      const float raw = float(row_ptr[col]);
      const float v = scale_logits ? (raw / temp) : raw;
      if (!isnan(v) && v > cut_val) {
        local_above += 1u;
      }
    }
    const uint32_t sg_abv = simd_sum(local_above);
    if (lane == 0u) {
      sh_sg_u[sg] = sg_abv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint32_t tot_abv = 0u;
      for (uint g = 0u; g < 16u; ++g) {
        tot_abv += sh_sg_u[g];
      }
      sh_strictly_above = tot_abv;
      sh_cut_val = cut_val;
      sh_cut_tok = 0xFFFFFFFFu;
      sh_ties_seen = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t ties_needed = DSV41_SV_PKT_CAP - sh_strictly_above;
    for (int base = 0; base < active_cols; base += 512) {
      const uint32_t seen = sh_ties_seen;
      if (seen >= ties_needed) {
        break;
      }
      const int col = base + int(tid);
      bool is_tie = false;
      if (col < active_cols) {
        const float raw = float(row_ptr[col]);
        const float v = scale_logits ? (raw / temp) : raw;
        is_tie = (!isnan(v) && v > -INFINITY && v == cut_val);
      }
      const uint32_t f = is_tie ? 1u : 0u;
      const uint32_t sg_ex = simd_prefix_exclusive_sum(f);
      const uint32_t sg_sum = simd_sum(f);
      if (lane == 0u) {
        sh_sg_u[sg] = sg_sum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      uint32_t sg_off = 0u;
      uint32_t chunk_tot = 0u;
      for (uint g = 0u; g < 16u; ++g) {
        const uint32_t c = sh_sg_u[g];
        if (g < sg) {
          sg_off += c;
        }
        chunk_tot += c;
      }
      const uint32_t my_rank_1based = seen + sg_off + sg_ex + 1u;
      if (is_tie && my_rank_1based == ties_needed) {
        sh_cut_tok = uint32_t(vocab_offset + col);
      }
      if (tid == 0u) {
        sh_ties_seen = seen + chunk_tot;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const float cut_val = sh_cut_val;
  const uint32_t cut_tok = sh_cut_tok;
  const bool need_gather = !exact_top_bins;
  if (need_gather && tid == 0u) {
    atomic_store_explicit(&sh_cand_cnt, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float local_floor = -INFINITY;
  float local_tail_sum = 0.0f;
  for (int col = int(tid); col < active_cols; col += 512) {
    const float raw = float(row_ptr[col]);
    const float v = scale_logits ? (raw / temp) : raw;
    if (isnan(v) || v <= -INFINITY) {
      continue;
    }
    const uint32_t gcol = uint32_t(vocab_offset + col);
    const bool keep = (v > cut_val) || (v == cut_val && gcol <= cut_tok);
    if (keep) {
      if (need_gather) {
        const uint32_t pos =
            atomic_fetch_add_explicit(&sh_cand_cnt, 1u, memory_order_relaxed);
        if (pos < DSV41_SV_PKT_CAP) {
          sh_cand_v[pos] = v;
          sh_cand_t[pos] = gcol;
        }
      }
    } else {
      local_floor = fmax(local_floor, v);
      const float diff = v - row_max;
      if (diff > -88.0f) {
        local_tail_sum += metal::exp(diff);
      }
    }
  }
  const float sg_fl = simd_max(local_floor);
  const float sg_ts = simd_sum(local_tail_sum);
  if (lane == 0u) {
    sh_sg_f[sg] = sg_fl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float fl = -INFINITY;
    for (uint g = 0u; g < 16u; ++g) {
      fl = fmax(fl, sh_sg_f[g]);
    }
    sh_floor_logit = fl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u) {
    sh_sg_f[sg] = sg_ts;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float ts = 0.0f;
    for (uint g = 0u; g < 16u; ++g) {
      ts += sh_sg_f[g];
    }
    sh_tail_sum = ts;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (need_gather) {
    dsv41_sv_bitonic_sort_desc(
        sh_cand_v, sh_cand_t, DSV41_SV_PKT_CAP, tid, 512u);
  }

  if (tid == 0u) {
    pkt[0] = row_max;
    pkt[1] = sh_tail_sum;
    pkt[2] = sh_floor_logit;
    pkt[3] = d_scaled;
    pkt[4] = as_type<float>(DSV41_SV_PKT_CAP);
    pkt[5] = as_type<float>(valid_count);
  }
  for (uint i = tid; i < DSV41_SV_PKT_CAP; i += 512u) {
    pkt[6u + i] = sh_cand_v[i];
    pkt[6u + DSV41_SV_PKT_CAP + i] = as_type<float>(sh_cand_t[i]);
  }
}

#define INSTANTIATE_SV_TOPK_PKT(T)                                             \
  template [[host_name("dsv41_stoch_verify_shard_topk_packet_" #T)]]          \
  [[kernel]] void dsv41_stoch_verify_shard_topk_packet<T>(                     \
      device float *, const device T *, const device int *,                    \
      const device float *, constant int &, constant int &, constant int &,    \
      uint, uint, uint, uint);

INSTANTIATE_SV_TOPK_PKT(bfloat16_t);
INSTANTIATE_SV_TOPK_PKT(half);
INSTANTIATE_SV_TOPK_PKT(float);
#undef INSTANTIATE_SV_TOPK_PKT

[[kernel, max_total_threads_per_threadgroup(512)]] void
dsv41_stoch_verify_merge_tp2(
    device float *p_accept [[buffer(0)]],
    device float *res_sum [[buffer(1)]],
    device int *sampled_tok [[buffer(2)]],
    device int *row_overflow [[buffer(3)]],
    const device float *gathered [[buffer(4)]],
    const device int *draft_tokens [[buffer(5)]],
    const device int *top_k [[buffer(6)]],
    const device float *top_p [[buffer(7)]],
    const device float *min_p [[buffer(8)]],
    constant int &m_rows [[buffer(9)]],
    constant int &vocab_size [[buffer(10)]],
    constant uint &seed_lo [[buffer(11)]],
    constant uint &seed_hi [[buffer(12)]],
    uint tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int r = int(tg_pos);
  const device float *p0 = gathered + int64_t(r) * DSV41_SV_PKT_STRIDE;
  const device float *p1 =
      gathered + (int64_t(m_rows) + int64_t(r)) * DSV41_SV_PKT_STRIDE;

  const float m0 = p0[0];
  const float ts0 = p0[1];
  const float fl0 = p0[2];
  const float d0 = p0[3];
  const uint32_t n0 = min(as_type<uint32_t>(p0[4]), DSV41_SV_PKT_CAP);
  const uint32_t vc0 = as_type<uint32_t>(p0[5]);

  const float m1 = p1[0];
  const float ts1 = p1[1];
  const float fl1 = p1[2];
  const float d1 = p1[3];
  const uint32_t n1 = min(as_type<uint32_t>(p1[4]), DSV41_SV_PKT_CAP);
  const uint32_t vc1 = as_type<uint32_t>(p1[5]);

  const int d_tok = draft_tokens[r];
  const uint32_t total_valid = vc0 + vc1;
  if (total_valid == 0u) {
    if (tid == 0u) {
      row_overflow[r] = 0;
      p_accept[r] = 0.0f;
      res_sum[r] = 0.0f;
      sampled_tok[r] = (d_tok >= 0 && d_tok < vocab_size) ? d_tok : 0;
    }
    return;
  }

  const float g_max = fmax(m0, m1);
  if (!isfinite(g_max)) {
    if (tid == 0u) {
      row_overflow[r] = 1;
      p_accept[r] = 0.0f;
      res_sum[r] = 0.0f;
      sampled_tok[r] = 0;
    }
    return;
  }

  const float missing_floor = fmax(fl0, fl1);
  const uint32_t n_tot = n0 + n1;
  const int tk = top_k[r];
  const float tp = top_p[r];
  const float mp = min_p[r];
  const bool filter_tk = (tk > 0 && uint32_t(tk) < total_valid);

  threadgroup float sh_vals[2u * DSV41_SV_PKT_CAP];
  threadgroup uint32_t sh_toks[2u * DSV41_SV_PKT_CAP];
  threadgroup ulong sh_sg_mass[16];
  threadgroup float sh_sg_f[16];
  threadgroup uint32_t sh_sg_u[16];
  threadgroup int sh_sg_i[16];
  threadgroup ulong sh_last_incl_mass;
  threadgroup ulong sh_budget;
  threadgroup uint32_t sh_last_kept;
  threadgroup float sh_cut_logit;
  threadgroup uint32_t sh_cut_tok;
  threadgroup int sh_overflow;

  for (uint i = tid; i < n_tot; i += 512u) {
    if (i < n0) {
      sh_vals[i] = p0[6u + i];
      sh_toks[i] = as_type<uint32_t>(p0[6u + DSV41_SV_PKT_CAP + i]);
    } else {
      const uint j = i - n0;
      sh_vals[i] = p1[6u + j];
      sh_toks[i] = as_type<uint32_t>(p1[6u + DSV41_SV_PKT_CAP + j]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  dsv41_sv_bitonic_sort_desc(sh_vals, sh_toks, n_tot, tid, 512u);

  if (tid == 0u) {
    int ov = 0;
    float tk_min = -INFINITY;
    if (filter_tk) {
      if (uint32_t(tk) > n_tot) {
        ov = 1;
      } else {
        tk_min = sh_vals[uint32_t(tk) - 1u];
      }
    }
    const float mp_min = (mp > 0.0f) ? (g_max + metal::log(mp)) : -INFINITY;
    const float min_l = fmax(tk_min, mp_min);
    if (isfinite(missing_floor)) {
      if (min_l > -INFINITY) {
        if (min_l <= missing_floor) {
          ov = 1;
        }
      } else if (tp >= 1.0f) {
        ov = 1;
      }
    }
    sh_overflow = ov;
    sh_cut_logit = min_l;
    sh_cut_tok = 0xFFFFFFFFu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sh_overflow != 0) {
    if (tid == 0u) {
      row_overflow[r] = 1;
      p_accept[r] = 0.0f;
      res_sum[r] = 0.0f;
      sampled_tok[r] = 0;
    }
    return;
  }

  const float min_logit = sh_cut_logit;
  if (tp < 1.0f) {
    const float mass_scale = float(1u << clz(uint(vocab_size)));
    ulong my_mass[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    ulong my_prefix[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    ulong cand_total = 0ULL;

    for (uint c = 0u; c < 4u; ++c) {
      const uint idx = c * 512u + tid;
      const bool in_range = (idx < n_tot);
      const float v = in_range ? sh_vals[idx] : -INFINITY;
      const float w =
          (in_range && v >= min_logit) ? metal::exp(v - g_max) : 0.0f;
      const ulong m = dsv41_sv_prob_mass(w, mass_scale);
      ulong leading = dsv41_sv_prefix_mass(m);
      if (lane == 31u) {
        sh_sg_mass[sg] = leading + m;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      ulong chunk_mass = 0ULL;
      for (uint g = 0u; g < 16u; ++g) {
        if (g < sg) {
          leading += sh_sg_mass[g];
        }
        chunk_mass += sh_sg_mass[g];
      }
      my_mass[c] = m;
      my_prefix[c] = cand_total + leading;
      cand_total += chunk_mass;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
      ulong tail_mass = 0ULL;
      if (isfinite(missing_floor) && !(min_logit > missing_floor)) {
        if (ts0 > 0.0f && isfinite(m0)) {
          tail_mass += dsv41_sv_prob_mass(
              ts0 * metal::exp(m0 - g_max), mass_scale);
        }
        if (ts1 > 0.0f && isfinite(m1)) {
          tail_mass += dsv41_sv_prob_mass(
              ts1 * metal::exp(m1 - g_max), mass_scale);
        }
      }
      sh_budget = dsv41_sv_top_p_budget(cand_total + tail_mass, tp);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong budget = sh_budget;
    uint32_t local_last = 0u;
    for (uint c = 0u; c < 4u; ++c) {
      const uint idx = c * 512u + tid;
      if (idx < n_tot && sh_vals[idx] >= min_logit &&
          (idx == 0u || my_prefix[c] < budget)) {
        local_last = idx;
      }
    }
    const uint32_t sg_last = simd_max(local_last);
    if (lane == 0u) {
      sh_sg_u[sg] = sg_last;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      uint32_t lk = 0u;
      for (uint g = 0u; g < 16u; ++g) {
        lk = max(lk, sh_sg_u[g]);
      }
      sh_last_kept = lk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t lk = sh_last_kept;
    for (uint c = 0u; c < 4u; ++c) {
      const uint idx = c * 512u + tid;
      if (idx == lk) {
        sh_last_incl_mass = my_prefix[c] + my_mass[c];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      if (isfinite(missing_floor) &&
          !(sh_vals[lk] > missing_floor && sh_last_incl_mass >= budget)) {
        sh_overflow = 1;
      } else {
        sh_cut_logit = sh_vals[lk];
        sh_cut_tok = sh_toks[lk];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (sh_overflow != 0) {
    if (tid == 0u) {
      row_overflow[r] = 1;
      p_accept[r] = 0.0f;
      res_sum[r] = 0.0f;
      sampled_tok[r] = 0;
    }
    return;
  }

  const float cutoff_logit = sh_cut_logit;
  const uint32_t cutoff_tok = sh_cut_tok;

  float local_max = -INFINITY;
  float local_sum = 0.0f;
  float best_g = -INFINITY;
  int best_col = 0x7FFFFFFF;

  for (uint i = tid; i < n_tot; i += 512u) {
    const float v = sh_vals[i];
    const uint32_t t = sh_toks[i];
    if (!isfinite(v)) {
      continue;
    }
    const bool keep =
        (v > cutoff_logit) || (v == cutoff_logit && t <= cutoff_tok);
    if (!keep || int(t) == d_tok) {
      continue;
    }
    if (v > local_max) {
      local_sum = (local_sum > 0.0f && isfinite(local_max))
          ? (local_sum * metal::exp(local_max - v) + 1.0f)
          : 1.0f;
      local_max = v;
    } else if (v == local_max) {
      local_sum += 1.0f;
    } else {
      const float diff = v - local_max;
      if (diff > -88.0f) {
        local_sum += metal::exp(diff);
      }
    }
    const float g = v + dsv41_stoch_gumbel(seed_lo, seed_hi, uint(r), t);
    if (g > best_g || (g == best_g && int(t) < best_col)) {
      best_g = g;
      best_col = int(t);
    }
  }

  const float sg_max = simd_max(local_max);
  const float term = (local_sum > 0.0f && isfinite(local_max) && isfinite(sg_max))
      ? ((local_max == sg_max) ? local_sum
                               : local_sum * metal::exp(local_max - sg_max))
      : 0.0f;
  const float sg_sum = simd_sum(term);
  const float sg_g = simd_max(best_g);
  const int sg_col = simd_min((best_g == sg_g) ? best_col : 0x7FFFFFFF);
  threadgroup float sh_sg_s[16];
  if (lane == 0u) {
    sh_sg_f[sg] = sg_max;
    sh_sg_s[sg] = sg_sum;
    sh_sg_u[sg] = as_type<uint32_t>(sg_g);
    sh_sg_i[sg] = sg_col;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float m = (lane < 16u) ? sh_sg_f[lane] : -INFINITY;
    const float s = (lane < 16u) ? sh_sg_s[lane] : 0.0f;
    const float bg = (lane < 16u) ? as_type<float>(sh_sg_u[lane]) : -INFINITY;
    const int bc = (lane < 16u) ? sh_sg_i[lane] : 0x7FFFFFFF;

    const float m_other = simd_max(m);
    const float tterm = (s > 0.0f && isfinite(m) && isfinite(m_other))
        ? ((m == m_other) ? s : s * metal::exp(m - m_other))
        : 0.0f;
    const float s_other = simd_sum(tterm);
    const float tg_g = simd_max(bg);
    const int best_tok = simd_min((bg == tg_g) ? bc : 0x7FFFFFFF);

    if (lane == 0u) {
      const float d_val = isfinite(d0) ? d0 : d1;
      const bool d_ok = (d_tok >= 0 && d_tok < vocab_size) &&
          isfinite(d_val) &&
          (d_val > cutoff_logit ||
           (d_val == cutoff_logit && uint32_t(d_tok) <= cutoff_tok));
      row_overflow[r] = 0;
      dsv41_sv_resolve_row(
          p_accept,
          res_sum,
          sampled_tok,
          r,
          d_tok,
          vocab_size,
          d_ok,
          d_val,
          m_other,
          s_other,
          best_tok);
    }
  }
}
