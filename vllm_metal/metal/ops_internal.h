// SPDX-License-Identifier: Apache-2.0
// Shared internal types and declarations for the MLX ops translation units.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "metal_device.h"
#include "paged_attention_kernels.h"

#include "mlx/mlx.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"

namespace kernels = vllm_metal::kernels;
namespace hardware = vllm_metal::hardware;
using namespace mlx::core;

metal::CommandEncoder& kv_cache_command_encoder(Stream stream);

#ifndef VLLM_METAL_PARTITION_SIZE
#define VLLM_METAL_PARTITION_SIZE 512
#endif
constexpr int kPartitionSize = VLLM_METAL_PARTITION_SIZE;
// Process-wide diagnostic for tests; not a per-request trace or routing input.
enum class PagedDispatch {
  None, GqaDecode, PerToken, SplitKv, Window, WindowSplitKv, NaxPrefill,
  TiledPrefill, MixedPrefillDecode, MixedNaxPrefillDecode,
  NaxGroupedPrefill, Count
};
// Process-wide test diagnostic naming why a non-NAX/non-Tiled batch ran
// `paged_attention` instead of `GqaDecode`.
enum class PagedFallbackReason {
  None,
  SpecVerifyWindow,
  NonTiledPrefill,
  Disabled,
  UnmarkedDecodeRows,
  UnsupportedDtype,
  LogitSoftcap,
  ZeroSlidingWindow,
  TurboQuantSlidingWindow,
  UnsupportedGeometry,
  MissingLengthPlan,
  UnknownGpuCores,
  BelowWorkBudget,
  ScratchLimit,
  ReducerThreadgroupMemory,
};
using hardware::detected_gpu_core_count;
using hardware::gpu_core_count;
// One measured dispatch table, also exposed read-only to numerical/routing
// tests. Include the kernel page view so geometry and page admission cannot
// drift independently. Model names are not routing inputs; the calibrated
// work budget below is separate from functional geometry admission.
struct GqaDecodeGeometry {
  int num_heads;
  int num_kv_heads;
  int head_size;
  int block_size;
};
constexpr std::array<GqaDecodeGeometry, 11> kGqaDecodeGeometries = {{
    {32, 8, 128, 16},
    {24, 8, 128, 16},
    {24, 4, 256, 16},
    {24, 4, 256, 32},
    {16, 2, 128, 16},
    {16, 2, 256, 16},
    {16, 2, 256, 32},
    {8, 4, 256, 16},
    {8, 2, 256, 16},
    {16, 8, 256, 16},
    {32, 16, 128, 16},
}};

// A query head walks its partition serially, so partitions are the producer's
// only parallelism over context length: 128 tokens below the work budget, 256
// at it. A span that fits in one partition runs in a single pass.
constexpr int kGqaMinPartitionSize = 128;
constexpr int kGqaPartitionSize = 256;
constexpr int64_t kGqaSimdGroupsPerCore = 33;

// Bound partial outputs, both statistics and any compact-layout offsets.
// This is a per-invocation ceiling, not a reservation or a process memory limit.
constexpr size_t kGqaMaxScratchBytes = 512 * 1024 * 1024;
// Immutable CPU metadata shared by every attention layer of one forward.
// No device reads or geometry-dependent policy are captured here.
// Lengths are whole contexts. The planner applies a sliding layer's window,
// so one plan serves every layer of the forward.
struct GqaDecodeLengthPlan {
  int num_requests = 0;
  int max_length = 0;
  int64_t full_partitions = 0;
  std::shared_ptr<const std::vector<int64_t>> partition_offsets;
  // Each row's context length, for counting a sliding layer's visible work.
  std::shared_ptr<const std::vector<int>> lengths;

  bool operator==(const GqaDecodeLengthPlan& other) const {
    return num_requests == other.num_requests && max_length == other.max_length &&
        full_partitions == other.full_partitions &&
        same(partition_offsets, other.partition_offsets) &&
        same(lengths, other.lengths);
  }

 private:
  template <typename T>
  static bool same(const std::shared_ptr<const std::vector<T>>& a,
                   const std::shared_ptr<const std::vector<T>>& b) {
    return a == b || (a && b && *a == *b);
  }
};

extern std::atomic<PagedDispatch> g_last_dispatch;
extern std::atomic<PagedFallbackReason> g_last_fallback_reason;
extern std::atomic<int> g_last_gqa_partition;
extern std::atomic<int> g_last_gqa_partitions;
extern std::atomic<int> g_last_gqa_requests;
extern std::atomic<bool> g_dispatch_diagnostics_enabled;
extern std::atomic<int> g_last_nax_split;
extern std::atomic<int> g_last_nax_heads_per_tg;
extern bool nax_lib_ready_;
extern bool nax_enabled_;
template <typename Lengths>
static GqaDecodeLengthPlan gqa_decode_length_plan(const Lengths& context_lens) {
  GqaDecodeLengthPlan plan;
  auto lengths = std::make_shared<std::vector<int>>();
  lengths->reserve(context_lens.size());
  auto offsets = context_lens.size() > 1
      ? std::make_shared<std::vector<int64_t>>() : nullptr;
  if (offsets) {
    offsets->reserve(context_lens.size() + 1);
    offsets->push_back(0);
  }
  for (int length : context_lens) {
    if (length <= 0) return {};
    ++plan.num_requests;
    plan.max_length = std::max(plan.max_length, length);
    plan.full_partitions += length / kGqaPartitionSize;
    lengths->push_back(length);
    if (offsets) {
      offsets->push_back(offsets->back() +
          (int64_t(length) + kGqaPartitionSize - 1) / kGqaPartitionSize);
    }
  }
  if (plan.num_requests > 0) {
    plan.partition_offsets = std::move(offsets);
    plan.lengths = std::move(lengths);
  }
  return plan;
}

bool gqa_decode_geometry_supported(int num_heads, int num_kv_heads,
                                   int head_size, int block_size);
bool gqa_decode_kernel_supported(int num_heads, int num_kv_heads,
                                 int head_size, int block_size);
std::string gqa_decode_kernel_name(
    const std::string& dtype, int head_size, int block_size);
std::string gqa_decode_tq_kernel_name(
    const std::string& dtype, const std::string& k_cache_dtype, int head_size,
    int block_size);
int gqa_decode_plan_for_lengths(
    int num_heads, int num_kv_heads, int head_size,
    const GqaDecodeLengthPlan& plan, int gpu_cores, int block_size,
    int max_seq_len = 0, int sliding_window = -1);
void init_library_path(const std::string& name, const std::string& path);
void init_nax_library_path(const std::string& path);
std::string dtype_to_metal(Dtype dt);
array paged_attention_primitive_fn(
    const array& query,
    const array& key_cache, const array& value_cache,
    int num_kv_heads, float scale, float softcap,
    const array& block_tables, const array& seq_lens,
    const array& cu_seqlens_q,
    int block_size, int max_seq_len, int sliding_window,
    bool use_turboquant = false, const std::string& quant_type = "",
    const array* key_scale_cache = nullptr,
    const array* value_scale_cache = nullptr,
    const array* key_zero_cache = nullptr,
    const array* v_centroids = nullptr,
    int v_bits = 3, int window_seqlen_q = 1,
    const array* sinks = nullptr,
    const array* mm_prefix_ranges = nullptr,
    int num_decode_requests = -1,
    int num_decode_tokens = 0,
    int max_decode_context_len = 0, bool gqa_disabled = false,
    bool force_gqa = false,
    const std::optional<GqaDecodeLengthPlan>& gqa_length_plan = std::nullopt,
    int nax_split_hint = -1, int nax_prefill_split_hint = -1,
    int forced_gqa_partition_size = 0,
    const array* relative_bias = nullptr,
    bool block_anchored_window = false);
std::tuple<array, array, array, array, array> tq_encode_primitive_fn(
    const array& key, const array& value,
    const array& key_cache, const array& value_cache,
    const array& key_scale_cache, const array& value_scale_cache,
    const array& key_zero_cache,
    const array& slot_mapping, const array& v_centroids,
    int v_bits, int k_bits, bool k_signed);
std::tuple<array, array> reshape_and_cache_primitive_fn(
    const array& key, const array& value,
    const array& key_cache, const array& value_cache,
    const array& slot_mapping);
std::tuple<array, array> gdn_conv1d_update_primitive_fn(
    const array& x, const array& pool, const array& weight, const array& slots);
array gdn_state_scatter_primitive_fn(
    const array& pool, const array& src, const array& dst_ids,
    bool zero = false, bool paged = false);
std::tuple<array, array> inkling_short_conv_primitive_fn(
    const array& x, const array& cache, const array& weight,
    const array& cu_seqlens, const array& history_slots,
    const array& slot_mapping, float divisor,
    const array* dynamic_weight = nullptr,
    const array* residual = nullptr,
    bool output_f32 = false, int num_heads = 0);
array mla_paged_attention_primitive_fn(
    const array& q_nope,
    const array& q_pe,
    const array& latent_cache,
    const array& block_tables,
    const array& context_lens,
    const array& cu_seqlens_q,
    int block_size,
    float scale,
    int heads_per_tg);

array gumbel_sample_primitive_fn(
    const array& logits, const array& seeds, const array& positions,
    const array& temperatures, const std::optional<array>& token_ids);

array sampling_filter_primitive_fn(
    const array& logits, const array& temperatures, const array& top_k,
    const array& top_p, const array& min_p);

array dsv41_write_window_cache_fn(
    const array& kv, const array& window_cache, const array& slot_mapping);
array dsv41_write_full_cache_fn(
    const array& compress_kv, const array& index_k,
    const array& full_cache, const array& entry_slots);
array dsv41_paged_indexer_scores_fn(
    const array& q, const array& weights, const array& full_cache,
    const array& block_tables, const array& req_ids_per_tok,
    const array& query_pos, int ratio, int max_entries);
array dsv41_paged_sparse_mla_fn(
    const array& q, const array& sinks, const array& window_cache,
    const array& win_block_tables, const array& req_ids_per_tok,
    const array& query_pos, int sliding_window, float scale,
    const array* full_cache = nullptr, const array* full_block_tables = nullptr,
    const array* topk_indices = nullptr, int heads_per_tg = 0,
    const array* rope_freqs = nullptr, float rope_scale = 1.0f,
    float rope_inv_mscale = 1.0f, const array* replay_starts = nullptr,
    int out_groups = 0);

array dsv41_paged_mtp_draft_mla_fn(
    const array& q, const array& draft_kv, const array& sinks,
    const array& window_cache, const array& win_block_tables,
    const array& context_lens, int k_draft, int sliding_window, float scale,
    int heads_per_tg = 0, const array* rope_freqs = nullptr,
    float rope_scale = 1.0f, float rope_inv_mscale = 1.0f,
    const array* replay_starts = nullptr, int out_groups = 0);

array dsv41_paged_rope_fn(
    const array& x, const array& query_pos, const array& freqs,
    float scale = 1.0f, float mscale = 1.0f, bool inverse = false);

array dsv41_kv_norm_rope_write_window_fn(
    const array& kv_raw, const array& norm_weight, const array& window_cache,
    const array& slot_mapping, const array& query_pos, const array& freqs,
    float eps, float rope_scale = 1.0f, float mscale = 1.0f);

array dsv41_kv_norm_rope_fake_fp8_fn(
    const array& kv_raw, const array& norm_weight, const array& query_pos,
    const array& freqs, float eps, float rope_scale = 1.0f,
    float mscale = 1.0f);

std::tuple<array, array, array> dsv41_moe_group_routes_fn(
    const array& inds, int num_experts);

std::tuple<array, array, array, array> dsv41_moe_group_routes_indirect_fn(
    const array& inds, int num_experts, int gu_tiles_x, int dn_tiles_x,
    int nax_gu_tiles_x = 0, int nax_dn_tiles_x = 0, int nax_min_routes = 5);

array dsv41_mxfp4_moe_gate_up_swiglu_fn(
    const array& x, const array& gate_w, const array& gate_s,
    const array& up_w, const array& up_s, const array& chunk_expert,
    const array& chunk_pairs, int top_k, float limit,
    const array* indirect_args = nullptr);

array dsv41_mxfp4_moe_down_fn(
    const array& inter, const array& down_w, const array& down_s,
    const array& chunk_expert, const array& chunk_pairs,
    const array* indirect_args = nullptr, int kernel_threads = 0);

array dsv41_moe_combine_fn(
    const array& expert_out, const array& scores, const array& pair_to_out,
    const array* shared_out = nullptr);

std::vector<array> dsv41_hc_fused_fn(
    const array& streams_in, const array& pre_in, const array& fn,
    const array& scale, const array& base, const array& ln_weight,
    const array* prev_x = nullptr, const array* prev_post = nullptr,
    const array* prev_comb = nullptr, float hc_eps = 1e-6f,
    float norm_eps = 1e-6f, int iters = 20, bool capture_aux = false);

std::vector<array> dsv41_hc_expand_fn(
    const array& prev_x, const array& streams_in, const array& prev_post,
    const array& prev_comb, bool capture_aux = false);

std::pair<array, array> dsv41_router_gate_topk_fn(
    const array& x, const array& weight, const array& bias,
    const array* bias_vl = nullptr, const array* input_ids = nullptr,
    int top_k = 6, int image_token_id = -1, int score_func = 0,
    float gate_temp = 1.0f, bool norm_topk_prob = true,
    float route_scale = 1.0f);

std::tuple<array, array, array, array, array> dsv41_router_gate_topk_grouped_fn(
    const array& x, const array& weight, const array& bias,
    int gu_tiles_x, int dn_tiles_x,
    const array* bias_vl = nullptr, const array* input_ids = nullptr,
    int top_k = 6, int image_token_id = -1, int score_func = 0,
    float gate_temp = 1.0f, bool norm_topk_prob = true,
    float route_scale = 1.0f,
    int nax_gu_tiles_x = 0, int nax_dn_tiles_x = 0, int nax_min_routes = 5);

array dsv41_markov_top2_argmax_fn(
    const array& base_logits, const array& m_emb, const array& markov_weight,
    int vocab_offset = 0, int valid_cols = -1);

std::pair<array, array> dsv41_paged_indexer_candidate_scores_fn(
    const array& q, const array& weights, const array& full_cache,
    const array& block_tables, const array& req_ids_per_tok,
    const array& query_pos, const array& cand_blocks, int ratio,
    int cand_block_size, int max_entries);

array dsv41_quant_fp4_q_fn(const array& q);

array dsv41_paged_indexer_scores_mma_fn(
    const array& q_fp4, const array& weights, const array& full_cache,
    const array& block_tables, const array& req_ids_per_tok,
    const array& query_pos, int ratio, int max_entries);

array dsv41_indexer_topk_sorted_fn(
    const array& scores, const array& query_pos, int ratio, int k,
    const array* entries = nullptr);

array dsv41_indexer_cand_blocks_sorted_fn(
    const array& scores, const array& query_pos, int ratio,
    int cand_block_size, int k_blocks);

array dsv41_top2_argmax_fn(
    const array& logits,
    int vocab_offset = 0,
    int valid_cols = -1,
    const array* bias = nullptr);

array dsv41_swiglu_split_fn(const array& gu, float limit = 0.0f);

std::tuple<array, array, array> dsv41_stoch_verify_fn(
    const array& filtered,
    const array& draft_tokens,
    uint64_t seed = 0ULL);

array dsv41_stoch_verify_shard_unfiltered_fn(
    const array& local_logits,
    const array& draft_tokens,
    const array& temperatures,
    int vocab_offset,
    int vocab_size,
    uint64_t seed = 0ULL);

std::tuple<array, array, array> dsv41_stoch_verify_merge_unfiltered_fn(
    const array& gathered,
    const array& draft_tokens,
    int vocab_size);

array dsv41_stoch_verify_shard_topk_packet_fn(
    const array& local_logits,
    const array& draft_tokens,
    const array& temperatures,
    int vocab_offset,
    int vocab_size);

std::tuple<array, array, array, array> dsv41_stoch_verify_merge_tp2_fn(
    const array& gathered,
    const array& draft_tokens,
    const array& top_k,
    const array& top_p,
    const array& min_p,
    int vocab_size,
    uint64_t seed = 0ULL);

array dsv41_mxfp8_grouped_proj_fn(
    const array& x,
    const array& w,
    const array& scales);
array dsv41_mxfp8_qmv_fn(
    const array& x,
    const array& w,
    const array& scales,
    int wk = 4,
    bool exact = false);
array dsv41_mxfp8_swiglu_qmv_fn(
    const array& x,
    const array& w,
    const array& scales,
    float limit = 0.0f,
    int wk = 8,
    bool exact = false);
