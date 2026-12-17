// SPDX-License-Identifier: Apache-2.0
// MLX Metal primitives for DeepSeek-V4.1 quantized hybrid paged KV & sparse MLA.
#include "ops_internal.h"
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

static std::string dsv41_kernel_suffix(Dtype dt, bool allow_float32 = false) {
  if (dt == bfloat16) {
    return "bfloat16_t";
  }
  if (dt == float16) {
    return "half";
  }
  if (allow_float32 && dt == float32) {
    return "float";
  }
  throw std::invalid_argument(
      std::string("dsv41: tensor dtype must be ") +
      (allow_float32 ? "bfloat16, float16, or float32, got "
                     : "bfloat16 or float16, got ") +
      dtype_to_metal(dt));
}

static bool is_guaranteed_row_contiguous(const array& a, int depth = 0) {
  if (!a.flags().row_contiguous) {
    return false;
  }
  if (a.status() != array::Status::unscheduled) {
    return true;
  }
  if (!a.has_primitive() || depth > 8) {
    return false;
  }
  const char* name = a.primitive().name();
  if (std::strncmp(name, "DSV41", 5) == 0 &&
      std::strncmp(name, "DSV41Write", 10) != 0 &&
      std::strcmp(name, "DSV41KvNormRopeWriteWindow") != 0) {
    return true;
  }
  if (std::strcmp(name, "QuantizedMatmul") == 0 ||
      std::strcmp(name, "Matmul") == 0 ||
      std::strcmp(name, "GatherQMM") == 0 ||
      std::strcmp(name, "QQMatmul") == 0 ||
      std::strcmp(name, "Concatenate") == 0 ||
      std::strncmp(name, "AllReduce", 9) == 0 ||
      std::strncmp(name, "AllGather", 9) == 0) {
    return true;
  }
  if ((std::strcmp(name, "Reshape") == 0 ||
       std::strcmp(name, "Flatten") == 0 ||
       std::strcmp(name, "Unflatten") == 0 ||
       std::strcmp(name, "Squeeze") == 0 ||
       std::strcmp(name, "ExpandDims") == 0 ||
       std::strcmp(name, "StopGradient") == 0 ||
       std::strcmp(name, "AsType") == 0) &&
      a.inputs().size() == 1) {
    return is_guaranteed_row_contiguous(a.inputs()[0], depth + 1);
  }
  return false;
}

static inline array contiguous_if_needed(const array& a) {
  return is_guaranteed_row_contiguous(a) ? a : contiguous(a);
}

static void check_cache_row_contiguous(const array& cache, const char* name) {
  if (cache.ndim() != 3 || cache.dtype() != uint8 ||
      cache.shape(0) <= 0 || cache.shape(1) <= 0 || cache.shape(2) <= 0) {
    throw std::invalid_argument(
        std::string(name) +
        ": cache must be 3-D uint8 [num_blocks, slots_per_block, bytes] with positive dims");
  }
  if (cache.strides()[2] != 1 ||
      cache.strides()[1] != static_cast<int64_t>(cache.shape(2))) {
    throw std::invalid_argument(
        std::string(name) + ": cache inner block rows must be contiguous");
  }
}

class DSV41WriteWindowCachePrimitive : public UnaryPrimitive {
 public:
  explicit DSV41WriteWindowCachePrimitive(Stream stream) : UnaryPrimitive(stream) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41WriteWindowCache only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    const array& window_cache = inputs[0];
    const array& kv = inputs[1];
    const array& slot_mapping = inputs[2];
    out.copy_shared_buffer(window_cache);

    const int total_tokens = static_cast<int>(kv.shape(0));
    if (total_tokens == 0) {
      return;
    }
    const int block_size = static_cast<int>(window_cache.shape(1));
    const int64_t block_stride = window_cache.strides()[0];
    const int64_t slot_stride = window_cache.strides()[1];

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname =
        "dsv41_write_window_cache_" + dsv41_kernel_suffix(kv.dtype());
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = kv_cache_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(kv, 1);
    enc.set_input_array(slot_mapping, 2);
    enc.set_bytes(block_size, 3);
    enc.set_bytes(block_stride, 4);
    enc.set_bytes(slot_stride, 5);
    enc.dispatch_threadgroups(
        MTL::Size::Make(total_tokens, 1, 1),
        MTL::Size::Make(512, 1, 1));
  }

  const char* name() const override { return "DSV41WriteWindowCache"; }
};

class DSV41WriteFullCachePrimitive : public UnaryPrimitive {
 public:
  DSV41WriteFullCachePrimitive(Stream stream, int entries_per_block)
      : UnaryPrimitive(stream), entries_per_block_(entries_per_block) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41WriteFullCache only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    const array& full_cache = inputs[0];
    const array& compress_kv = inputs[1];
    const array& index_k = inputs[2];
    const array& entry_slots = inputs[3];
    out.copy_shared_buffer(full_cache);

    const int m_count = static_cast<int>(compress_kv.shape(0));
    if (m_count == 0) {
      return;
    }
    const int64_t block_stride = full_cache.strides()[0];

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname =
        "dsv41_write_full_cache_" + dsv41_kernel_suffix(compress_kv.dtype(), true);
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = kv_cache_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(compress_kv, 1);
    enc.set_input_array(index_k, 2);
    enc.set_input_array(entry_slots, 3);
    enc.set_bytes(entries_per_block_, 4);
    enc.set_bytes(block_stride, 5);
    enc.dispatch_threadgroups(
        MTL::Size::Make(m_count, 1, 1),
        MTL::Size::Make(256, 1, 1));
  }

  const char* name() const override { return "DSV41WriteFullCache"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41WriteFullCachePrimitive*>(&other);
    return rhs && rhs->entries_per_block_ == entries_per_block_;
  }

 private:
  int entries_per_block_;
};

class DSV41PagedIndexerScoresPrimitive : public UnaryPrimitive {
 public:
  DSV41PagedIndexerScoresPrimitive(
      Stream stream, int ratio, int entries_per_block, int max_entries)
      : UnaryPrimitive(stream),
        ratio_(ratio),
        entries_per_block_(entries_per_block),
        max_entries_(max_entries) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41PagedIndexerScores only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    const array& q = inputs[0];
    const array& weights = inputs[1];
    const array& full_cache = inputs[2];
    const array& block_tables = inputs[3];
    const array& req_ids_per_tok = inputs[4];
    const array& query_pos = inputs[5];

    const int total_tokens = static_cast<int>(q.shape(0));
    if (total_tokens == 0 || max_entries_ <= 0) {
      return;
    }
    const int max_blocks = static_cast<int>(block_tables.shape(1));
    const int64_t full_block_stride = full_cache.strides()[0];

    auto s = stream();
    auto& d = metal::device(s.device);
    const bool use_bm3 = total_tokens >= 2;
    const std::string kname =
        std::string(use_bm3 ? "dsv41_paged_indexer_scores_bm3_"
                            : "dsv41_paged_indexer_scores_") +
        dsv41_kernel_suffix(q.dtype());
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = kv_cache_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(q, 1);
    enc.set_input_array(weights, 2);
    enc.set_input_array(full_cache, 3);
    enc.set_input_array(block_tables, 4);
    enc.set_input_array(req_ids_per_tok, 5);
    enc.set_input_array(query_pos, 6);
    enc.set_bytes(max_blocks, 7);
    enc.set_bytes(ratio_, 8);
    enc.set_bytes(entries_per_block_, 9);
    enc.set_bytes(max_entries_, 10);
    enc.set_bytes(full_block_stride, 11);

    const int tiles_x = (max_entries_ + 63) / 64;
    if (use_bm3) {
      enc.set_bytes(total_tokens, 12);
      const int tiles_y = (total_tokens + 2) / 3;
      enc.dispatch_threadgroups(
          MTL::Size::Make(tiles_x, tiles_y, 1),
          MTL::Size::Make(256, 1, 1));
    } else {
      enc.dispatch_threadgroups(
          MTL::Size::Make(tiles_x, total_tokens, 1),
          MTL::Size::Make(256, 1, 1));
    }
  }

  const char* name() const override { return "DSV41PagedIndexerScores"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41PagedIndexerScoresPrimitive*>(&other);
    return rhs && rhs->ratio_ == ratio_ &&
        rhs->entries_per_block_ == entries_per_block_ &&
        rhs->max_entries_ == max_entries_;
  }

 private:
  int ratio_;
  int entries_per_block_;
  int max_entries_;
};

class DSV41PagedSparseMLAPrimitive : public UnaryPrimitive {
 public:
  DSV41PagedSparseMLAPrimitive(
      Stream stream,
      int sliding_window,
      int full_entries_per_block,
      float scale,
      bool has_full,
      int heads_per_tg,
      bool has_rope_inv,
      float rope_scale,
      float rope_inv_mscale,
      bool has_replay_starts,
      int out_groups)
      : UnaryPrimitive(stream),
        sliding_window_(sliding_window),
        full_entries_per_block_(full_entries_per_block),
        scale_(scale),
        has_full_(has_full),
        heads_per_tg_(heads_per_tg),
        has_rope_inv_(has_rope_inv),
        rope_scale_(rope_scale),
        rope_inv_mscale_(rope_inv_mscale),
        has_replay_starts_(has_replay_starts),
        out_groups_(out_groups) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41PagedSparseMLA only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    const array& q = inputs[0];
    const array& sinks = inputs[1];
    const array& window_cache = inputs[2];
    const array& win_block_tables = inputs[3];
    const array& req_ids_per_tok = inputs[4];
    const array& query_pos = inputs[5];
    size_t idx = 6;
    const array& full_cache = has_full_ ? inputs[idx++] : window_cache;
    const array& full_block_tables = has_full_ ? inputs[idx++] : win_block_tables;
    const array& topk_indices = has_full_ ? inputs[idx++] : query_pos;
    const array& rope_freqs = has_rope_inv_ ? inputs[idx++] : sinks;
    const array& replay_starts =
        has_replay_starts_ ? inputs[idx++] : req_ids_per_tok;

    const int total_tokens = static_cast<int>(q.shape(0));
    if (total_tokens == 0) {
      return;
    }
    const int num_heads = static_cast<int>(q.shape(1));
    const int win_max_blocks = static_cast<int>(win_block_tables.shape(1));
    const int win_block_size = static_cast<int>(window_cache.shape(1));
    const int64_t win_block_stride = window_cache.strides()[0];
    const int64_t win_slot_stride = window_cache.strides()[1];
    const int full_max_blocks =
        has_full_ ? static_cast<int>(full_block_tables.shape(1)) : 1;
    const int64_t full_block_stride =
        has_full_ ? full_cache.strides()[0] : win_block_stride;
    const int k_top =
        has_full_ ? static_cast<int>(topk_indices.shape(1)) : 0;
    const int has_rope_inv_i = has_rope_inv_ ? 1 : 0;
    const int has_replay_starts_i = has_replay_starts_ ? 1 : 0;

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname = "dsv41_paged_sparse_mla_" +
        dsv41_kernel_suffix(q.dtype()) + "_g" + std::to_string(heads_per_tg_);
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = kv_cache_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(q, 1);
    enc.set_input_array(sinks, 2);
    enc.set_input_array(window_cache, 3);
    enc.set_input_array(win_block_tables, 4);
    enc.set_input_array(full_cache, 5);
    enc.set_input_array(full_block_tables, 6);
    enc.set_input_array(topk_indices, 7);
    enc.set_input_array(req_ids_per_tok, 8);
    enc.set_input_array(query_pos, 9);
    enc.set_bytes(num_heads, 10);
    enc.set_bytes(win_max_blocks, 11);
    enc.set_bytes(win_block_size, 12);
    enc.set_bytes(win_block_stride, 13);
    enc.set_bytes(win_slot_stride, 14);
    enc.set_bytes(sliding_window_, 15);
    enc.set_bytes(full_max_blocks, 16);
    enc.set_bytes(full_entries_per_block_, 17);
    enc.set_bytes(full_block_stride, 18);
    enc.set_bytes(k_top, 19);
    enc.set_bytes(scale_, 20);
    enc.set_input_array(rope_freqs, 21);
    enc.set_bytes(has_rope_inv_i, 22);
    enc.set_bytes(rope_scale_, 23);
    enc.set_bytes(rope_inv_mscale_, 24);
    enc.set_input_array(replay_starts, 25);
    enc.set_bytes(has_replay_starts_i, 26);
    enc.set_bytes(out_groups_, 27);
    enc.set_bytes(total_tokens, 28);

    enc.dispatch_threadgroups(
        MTL::Size::Make(num_heads / heads_per_tg_, total_tokens, 1),
        MTL::Size::Make(256, 1, 1));
  }

  const char* name() const override { return "DSV41PagedSparseMLA"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41PagedSparseMLAPrimitive*>(&other);
    return rhs && rhs->sliding_window_ == sliding_window_ &&
        rhs->full_entries_per_block_ == full_entries_per_block_ &&
        rhs->scale_ == scale_ && rhs->has_full_ == has_full_ &&
        rhs->heads_per_tg_ == heads_per_tg_ &&
        rhs->has_rope_inv_ == has_rope_inv_ &&
        rhs->rope_scale_ == rope_scale_ &&
        rhs->rope_inv_mscale_ == rope_inv_mscale_ &&
        rhs->has_replay_starts_ == has_replay_starts_ &&
        rhs->out_groups_ == out_groups_;
  }

 private:
  int sliding_window_;
  int full_entries_per_block_;
  float scale_;
  bool has_full_;
  int heads_per_tg_;
  bool has_rope_inv_;
  float rope_scale_;
  float rope_inv_mscale_;
  bool has_replay_starts_;
  int out_groups_;
};

class DSV41PagedMTPDraftMLAPrimitive : public UnaryPrimitive {
 public:
  DSV41PagedMTPDraftMLAPrimitive(
      Stream stream,
      int k_draft,
      int sliding_window,
      float scale,
      int heads_per_tg,
      bool has_rope_inv,
      float rope_scale,
      float rope_inv_mscale,
      bool has_replay_starts,
      int out_groups)
      : UnaryPrimitive(stream),
        k_draft_(k_draft),
        sliding_window_(sliding_window),
        scale_(scale),
        heads_per_tg_(heads_per_tg),
        has_rope_inv_(has_rope_inv),
        rope_scale_(rope_scale),
        rope_inv_mscale_(rope_inv_mscale),
        has_replay_starts_(has_replay_starts),
        out_groups_(out_groups) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41PagedMTPDraftMLA only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    const array& q = inputs[0];
    const array& draft_kv = inputs[1];
    const array& sinks = inputs[2];
    const array& window_cache = inputs[3];
    const array& win_block_tables = inputs[4];
    const array& context_lens = inputs[5];
    size_t idx = 6;
    const array& rope_freqs = has_rope_inv_ ? inputs[idx++] : sinks;
    const array& replay_starts =
        has_replay_starts_ ? inputs[idx++] : context_lens;

    const int total_tokens = static_cast<int>(q.shape(0));
    if (total_tokens == 0) {
      return;
    }
    const int num_heads = static_cast<int>(q.shape(1));
    const int win_max_blocks = static_cast<int>(win_block_tables.shape(1));
    const int win_block_size = static_cast<int>(window_cache.shape(1));
    const int64_t win_block_stride = window_cache.strides()[0];
    const int64_t win_slot_stride = window_cache.strides()[1];
    const int has_rope_inv_i = has_rope_inv_ ? 1 : 0;
    const int has_replay_starts_i = has_replay_starts_ ? 1 : 0;

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname = "dsv41_paged_mtp_draft_mla_" +
        dsv41_kernel_suffix(q.dtype()) + "_g" + std::to_string(heads_per_tg_);
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = kv_cache_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(q, 1);
    enc.set_input_array(draft_kv, 2);
    enc.set_input_array(sinks, 3);
    enc.set_input_array(window_cache, 4);
    enc.set_input_array(win_block_tables, 5);
    enc.set_input_array(context_lens, 6);
    enc.set_input_array(replay_starts, 7);
    enc.set_bytes(num_heads, 8);
    enc.set_bytes(win_max_blocks, 9);
    enc.set_bytes(win_block_size, 10);
    enc.set_bytes(win_block_stride, 11);
    enc.set_bytes(win_slot_stride, 12);
    enc.set_bytes(sliding_window_, 13);
    enc.set_bytes(k_draft_, 14);
    enc.set_bytes(scale_, 15);
    enc.set_input_array(rope_freqs, 16);
    enc.set_bytes(has_rope_inv_i, 17);
    enc.set_bytes(rope_scale_, 18);
    enc.set_bytes(rope_inv_mscale_, 19);
    enc.set_bytes(has_replay_starts_i, 20);
    enc.set_bytes(out_groups_, 21);
    enc.set_bytes(total_tokens, 22);

    enc.dispatch_threadgroups(
        MTL::Size::Make(num_heads / heads_per_tg_, total_tokens, 1),
        MTL::Size::Make(256, 1, 1));
  }

  const char* name() const override { return "DSV41PagedMTPDraftMLA"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41PagedMTPDraftMLAPrimitive*>(&other);
    return rhs && rhs->k_draft_ == k_draft_ &&
        rhs->sliding_window_ == sliding_window_ && rhs->scale_ == scale_ &&
        rhs->heads_per_tg_ == heads_per_tg_ &&
        rhs->has_rope_inv_ == has_rope_inv_ &&
        rhs->rope_scale_ == rope_scale_ &&
        rhs->rope_inv_mscale_ == rope_inv_mscale_ &&
        rhs->has_replay_starts_ == has_replay_starts_ &&
        rhs->out_groups_ == out_groups_;
  }

 private:
  int k_draft_;
  int sliding_window_;
  float scale_;
  int heads_per_tg_;
  bool has_rope_inv_;
  float rope_scale_;
  float rope_inv_mscale_;
  bool has_replay_starts_;
  int out_groups_;
};

class DSV41PagedRopePrimitive : public UnaryPrimitive {
 public:
  DSV41PagedRopePrimitive(Stream stream, float scale, float mscale, bool inverse)
      : UnaryPrimitive(stream),
        scale_(scale),
        mscale_(mscale),
        inverse_(inverse) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41PagedRope only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    const array& x = inputs[0];
    const array& query_pos = inputs[1];
    const array& freqs = inputs[2];

    const int total_tokens = static_cast<int>(x.shape(0));
    if (total_tokens == 0) {
      return;
    }
    const int num_heads = (x.ndim() == 3) ? static_cast<int>(x.shape(1)) : 1;
    const int head_dim = static_cast<int>(x.shape(-1));
    const int inv_flag = inverse_ ? 1 : 0;

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname =
        "dsv41_paged_rope_" + dsv41_kernel_suffix(x.dtype(), true);
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(x, 1);
    enc.set_input_array(query_pos, 2);
    enc.set_input_array(freqs, 3);
    enc.set_bytes(num_heads, 4);
    enc.set_bytes(head_dim, 5);
    enc.set_bytes(scale_, 6);
    enc.set_bytes(mscale_, 7);
    enc.set_bytes(inv_flag, 8);

    const int tg_x = std::min(head_dim / 2, 256);
    enc.dispatch_threadgroups(
        MTL::Size::Make(num_heads, total_tokens, 1),
        MTL::Size::Make(tg_x, 1, 1));
  }

  const char* name() const override { return "DSV41PagedRope"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41PagedRopePrimitive*>(&other);
    return rhs && rhs->scale_ == scale_ && rhs->mscale_ == mscale_ &&
        rhs->inverse_ == inverse_;
  }

 private:
  float scale_;
  float mscale_;
  bool inverse_;
};

class DSV41KvNormRopeWriteWindowPrimitive : public UnaryPrimitive {
 public:
  DSV41KvNormRopeWriteWindowPrimitive(
      Stream stream, float eps, float rope_scale, float mscale)
      : UnaryPrimitive(stream),
        eps_(eps),
        rope_scale_(rope_scale),
        mscale_(mscale) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41KvNormRopeWriteWindow only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    const array& window_cache = inputs[0];
    const array& kv_raw = inputs[1];
    const array& norm_weight = inputs[2];
    const array& slot_mapping = inputs[3];
    const array& query_pos = inputs[4];
    const array& freqs = inputs[5];
    out.copy_shared_buffer(window_cache);

    const int total_tokens = static_cast<int>(kv_raw.shape(0));
    if (total_tokens == 0) {
      return;
    }
    const int block_size = static_cast<int>(window_cache.shape(1));
    const int64_t block_stride = window_cache.strides()[0];
    const int64_t slot_stride = window_cache.strides()[1];
    const int64_t kv_row_stride = kv_raw.strides()[0];
    const int64_t kv_col_stride = kv_raw.strides()[1];

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname =
        "dsv41_kv_norm_rope_write_window_" + dsv41_kernel_suffix(kv_raw.dtype());
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = kv_cache_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(kv_raw, 1);
    enc.set_input_array(norm_weight, 2);
    enc.set_input_array(slot_mapping, 3);
    enc.set_input_array(query_pos, 4);
    enc.set_input_array(freqs, 5);
    enc.set_bytes(eps_, 6);
    enc.set_bytes(rope_scale_, 7);
    enc.set_bytes(mscale_, 8);
    enc.set_bytes(block_size, 9);
    enc.set_bytes(block_stride, 10);
    enc.set_bytes(slot_stride, 11);
    enc.set_bytes(kv_row_stride, 12);
    enc.set_bytes(kv_col_stride, 13);
    enc.dispatch_threadgroups(
        MTL::Size::Make(total_tokens, 1, 1),
        MTL::Size::Make(512, 1, 1));
  }

  const char* name() const override { return "DSV41KvNormRopeWriteWindow"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41KvNormRopeWriteWindowPrimitive*>(&other);
    return rhs && rhs->eps_ == eps_ && rhs->rope_scale_ == rope_scale_ &&
        rhs->mscale_ == mscale_;
  }

 private:
  float eps_;
  float rope_scale_;
  float mscale_;
};

class DSV41KvNormRopeFakeFp8Primitive : public UnaryPrimitive {
 public:
  DSV41KvNormRopeFakeFp8Primitive(
      Stream stream, float eps, float rope_scale, float mscale)
      : UnaryPrimitive(stream),
        eps_(eps),
        rope_scale_(rope_scale),
        mscale_(mscale) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41KvNormRopeFakeFp8 only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    const array& kv_raw = inputs[0];
    const array& norm_weight = inputs[1];
    const array& query_pos = inputs[2];
    const array& freqs = inputs[3];

    const int total_tokens = static_cast<int>(kv_raw.shape(0));
    if (total_tokens == 0) {
      return;
    }
    const int64_t kv_row_stride = kv_raw.strides()[0];
    const int64_t kv_col_stride = kv_raw.strides()[1];

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname =
        "dsv41_kv_norm_rope_fake_fp8_" + dsv41_kernel_suffix(kv_raw.dtype());
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(kv_raw, 1);
    enc.set_input_array(norm_weight, 2);
    enc.set_input_array(query_pos, 3);
    enc.set_input_array(freqs, 4);
    enc.set_bytes(eps_, 5);
    enc.set_bytes(rope_scale_, 6);
    enc.set_bytes(mscale_, 7);
    enc.set_bytes(kv_row_stride, 8);
    enc.set_bytes(kv_col_stride, 9);
    enc.dispatch_threadgroups(
        MTL::Size::Make(total_tokens, 1, 1),
        MTL::Size::Make(512, 1, 1));
  }

  const char* name() const override { return "DSV41KvNormRopeFakeFp8"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41KvNormRopeFakeFp8Primitive*>(&other);
    return rhs && rhs->eps_ == eps_ && rhs->rope_scale_ == rope_scale_ &&
        rhs->mscale_ == mscale_;
  }

 private:
  float eps_;
  float rope_scale_;
  float mscale_;
};

class DSV41MoeGroupRoutesPrimitive : public Primitive {
 public:
  DSV41MoeGroupRoutesPrimitive(
      Stream stream,
      int p,
      int num_experts,
      bool write_indirect = false,
      int gu_tiles_x = 0,
      int dn_tiles_x = 0,
      int nax_gu_tiles_x = 0,
      int nax_dn_tiles_x = 0,
      int nax_min_routes = 5)
      : Primitive(stream),
        p_(p),
        num_experts_(num_experts),
        write_indirect_(write_indirect),
        gu_tiles_x_(gu_tiles_x),
        dn_tiles_x_(dn_tiles_x),
        nax_gu_tiles_x_(nax_gu_tiles_x),
        nax_dn_tiles_x_(nax_dn_tiles_x),
        nax_min_routes_(nax_min_routes) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DSV41MoeGroupRoutes only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    for (auto& o : outputs) {
      o.set_data(allocator::malloc(o.nbytes()));
    }
    if (p_ == 0) {
      return;
    }
    auto s = stream();
    auto& d = metal::device(s.device);
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(
        "dsv41_moe_group_routes", lib, "dsv41_moe_group_routes", {});

    const int write_indirect_i = write_indirect_ ? 1 : 0;
    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(outputs[0], 0);
    enc.set_output_array(outputs[1], 1);
    enc.set_output_array(outputs[2], 2);
    enc.set_input_array(inputs[0], 3);
    enc.set_bytes(p_, 4);
    enc.set_bytes(num_experts_, 5);
    if (write_indirect_) {
      enc.set_output_array(outputs[3], 6);
    } else {
      enc.set_input_array(inputs[0], 6);
    }
    enc.set_bytes(gu_tiles_x_, 7);
    enc.set_bytes(dn_tiles_x_, 8);
    enc.set_bytes(write_indirect_i, 9);
    enc.set_bytes(nax_gu_tiles_x_, 10);
    enc.set_bytes(nax_dn_tiles_x_, 11);
    enc.set_bytes(nax_min_routes_, 12);
    enc.dispatch_threadgroups(
        MTL::Size::Make(1, 1, 1),
        MTL::Size::Make(512, 1, 1));
  }

  const char* name() const override { return "DSV41MoeGroupRoutes"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41MoeGroupRoutesPrimitive*>(&other);
    return rhs && rhs->p_ == p_ && rhs->num_experts_ == num_experts_ &&
        rhs->write_indirect_ == write_indirect_ &&
        rhs->gu_tiles_x_ == gu_tiles_x_ &&
        rhs->dn_tiles_x_ == dn_tiles_x_ &&
        rhs->nax_gu_tiles_x_ == nax_gu_tiles_x_ &&
        rhs->nax_dn_tiles_x_ == nax_dn_tiles_x_ &&
        rhs->nax_min_routes_ == nax_min_routes_;
  }

 private:
  int p_;
  int num_experts_;
  bool write_indirect_;
  int gu_tiles_x_;
  int dn_tiles_x_;
  int nax_gu_tiles_x_;
  int nax_dn_tiles_x_;
  int nax_min_routes_;
};

class DSV41Mxfp4MoeGateUpSwigluPrimitive : public UnaryPrimitive {
 public:
  DSV41Mxfp4MoeGateUpSwigluPrimitive(
      Stream stream, int top_k, float limit, bool has_indirect)
      : UnaryPrimitive(stream),
        top_k_(top_k),
        limit_(limit),
        has_indirect_(has_indirect) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41Mxfp4MoeGateUpSwiglu only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    const array& x = inputs[0];
    const array& gate_w = inputs[1];
    const array& gate_s = inputs[2];
    const array& up_w = inputs[3];
    const array& up_s = inputs[4];
    const array& chunk_expert = inputs[5];
    const array& chunk_pairs = inputs[6];

    const int p = static_cast<int>(chunk_expert.shape(0));
    if (p == 0 || x.shape(0) == 0) {
      return;
    }
    const int k = static_cast<int>(x.shape(1));
    const int n = static_cast<int>(gate_w.shape(1));
    const int t_toks = static_cast<int>(x.shape(0));
    const bool use_tg256 = t_toks >= 2;
    const bool use_sub16 = t_toks >= 11;
    const bool use_k1024 =
        (k >= 1024) && ((k % 1024) == 0) && (n >= 32) && ((n % 32) == 0);
    const bool use_sub16_k1024 = use_sub16 && use_k1024;
    const bool use_tg256_k1024 = use_tg256 && !use_sub16 && use_k1024;

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string t_suffix = dsv41_kernel_suffix(x.dtype());
    const std::string kname =
        std::string(use_sub16_k1024
                        ? "dsv41_mxfp4_moe_gate_up_swiglu_tg256_sub16_k1024_"
                        : (use_sub16
                               ? "dsv41_mxfp4_moe_gate_up_swiglu_tg256_sub16_"
                               : (use_tg256_k1024
                                      ? "dsv41_mxfp4_moe_gate_up_swiglu_tg256_k1024_"
                                      : (use_tg256
                                             ? "dsv41_mxfp4_moe_gate_up_swiglu_tg256_"
                                             : "dsv41_mxfp4_moe_gate_up_swiglu_")))) +
        t_suffix;
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(x, 1);
    enc.set_input_array(gate_w, 2);
    enc.set_input_array(gate_s, 3);
    enc.set_input_array(up_w, 4);
    enc.set_input_array(up_s, 5);
    enc.set_input_array(chunk_expert, 6);
    enc.set_input_array(chunk_pairs, 7);
    enc.set_bytes(k, 8);
    enc.set_bytes(n, 9);
    enc.set_bytes(top_k_, 10);
    enc.set_bytes(limit_, 11);

    const int threads = use_tg256 ? 256 : 64;
    const bool use_nax_moe = has_indirect_ && inputs[7].shape(0) >= 12;
    if (has_indirect_) {
      const array& indirect_args = inputs[7];
      enc.dispatch_threadgroups(
          indirect_args, 0, MTL::Size::Make(threads, 1, 1));
    } else {
      const int tiles_x = use_tg256 ? ((n + 31) / 32) : ((n + 7) / 8);
      enc.dispatch_threadgroups(
          MTL::Size::Make(tiles_x, p, 1),
          MTL::Size::Make(threads, 1, 1));
    }
    if (use_nax_moe) {
      if (!nax_lib_ready_ || !nax_enabled_) {
        throw std::runtime_error(
            "DSV41Mxfp4MoeGateUpSwiglu: NAX indirect args require NAX library");
      }
      const std::string nax_name =
          "dsv41_mxfp4_moe_gate_up_swiglu_nax_" + t_suffix;
      auto* nax_lib = d.get_library("paged_attention_nax_kern");
      auto* k_nax = d.get_kernel(nax_name, nax_lib, nax_name, {});
      enc.set_compute_pipeline_state(k_nax);
      enc.set_output_array(out, 0);
      enc.set_input_array(x, 1);
      enc.set_input_array(gate_w, 2);
      enc.set_input_array(gate_s, 3);
      enc.set_input_array(up_w, 4);
      enc.set_input_array(up_s, 5);
      enc.set_input_array(chunk_expert, 6);
      enc.set_input_array(chunk_pairs, 7);
      enc.set_bytes(p, 8);
      enc.set_bytes(k, 9);
      enc.set_bytes(n, 10);
      enc.set_bytes(top_k_, 11);
      enc.set_bytes(limit_, 12);
      enc.dispatch_threadgroups(
          inputs[7], 24, MTL::Size::Make(128, 1, 1));
    }
  }

  const char* name() const override { return "DSV41Mxfp4MoeGateUpSwiglu"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41Mxfp4MoeGateUpSwigluPrimitive*>(&other);
    return rhs && rhs->top_k_ == top_k_ && rhs->limit_ == limit_ &&
        rhs->has_indirect_ == has_indirect_;
  }

 private:
  int top_k_;
  float limit_;
  bool has_indirect_;
};

class DSV41Mxfp4MoeDownPrimitive : public UnaryPrimitive {
 public:
  DSV41Mxfp4MoeDownPrimitive(Stream stream, bool has_indirect, int kernel_threads)
      : UnaryPrimitive(stream),
        has_indirect_(has_indirect),
        kernel_threads_(kernel_threads) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41Mxfp4MoeDown only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    const array& inter = inputs[0];
    const array& down_w = inputs[1];
    const array& down_s = inputs[2];
    const array& chunk_expert = inputs[3];
    const array& chunk_pairs = inputs[4];

    const int p = static_cast<int>(chunk_expert.shape(0));
    if (p == 0) {
      return;
    }
    const int k = static_cast<int>(inter.shape(1));
    const int n = static_cast<int>(down_w.shape(1));
    const bool use_tg256 =
        (kernel_threads_ == 256) ||
        (kernel_threads_ == 0 && p >= 12 && k <= 1152 && (k % 32) == 0);
    const bool use_tg256_k1152 =
        use_tg256 && (k == 1152) && (n >= 64) && ((n % 64) == 0);

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string t_suffix = dsv41_kernel_suffix(inter.dtype());
    const std::string kname =
        std::string(use_tg256_k1152
                        ? "dsv41_mxfp4_moe_down_tg256_k1152_"
                        : (use_tg256
                               ? "dsv41_mxfp4_moe_down_tg256_"
                               : "dsv41_mxfp4_moe_down_")) +
        t_suffix;
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(inter, 1);
    enc.set_input_array(down_w, 2);
    enc.set_input_array(down_s, 3);
    enc.set_input_array(chunk_expert, 4);
    enc.set_input_array(chunk_pairs, 5);
    enc.set_bytes(k, 6);
    enc.set_bytes(n, 7);

    const int threads = use_tg256 ? 256 : 64;
    const bool use_nax_moe = has_indirect_ && inputs[5].shape(0) >= 12;
    if (has_indirect_) {
      const array& indirect_args = inputs[5];
      enc.dispatch_threadgroups(
          indirect_args, 12, MTL::Size::Make(threads, 1, 1));
    } else {
      const int tiles_x = use_tg256 ? ((n + 63) / 64) : ((n + 7) / 8);
      enc.dispatch_threadgroups(
          MTL::Size::Make(tiles_x, p, 1),
          MTL::Size::Make(threads, 1, 1));
    }
    if (use_nax_moe) {
      if (!nax_lib_ready_ || !nax_enabled_) {
        throw std::runtime_error(
            "DSV41Mxfp4MoeDown: NAX indirect args require NAX library");
      }
      const int nax_wk = (k <= 576) ? 2 : 4;
      const std::string nax_name =
          "dsv41_mxfp4_moe_down_nax_wk" + std::to_string(nax_wk) + "_" + t_suffix;
      auto* nax_lib = d.get_library("paged_attention_nax_kern");
      auto* k_nax = d.get_kernel(nax_name, nax_lib, nax_name, {});
      enc.set_compute_pipeline_state(k_nax);
      enc.set_output_array(out, 0);
      enc.set_input_array(inter, 1);
      enc.set_input_array(down_w, 2);
      enc.set_input_array(down_s, 3);
      enc.set_input_array(chunk_expert, 4);
      enc.set_input_array(chunk_pairs, 5);
      enc.set_bytes(p, 6);
      enc.set_bytes(k, 7);
      enc.set_bytes(n, 8);
      enc.dispatch_threadgroups(
          inputs[5], 36, MTL::Size::Make(nax_wk * 32, 1, 1));
    }
  }

  const char* name() const override { return "DSV41Mxfp4MoeDown"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41Mxfp4MoeDownPrimitive*>(&other);
    return rhs && rhs->has_indirect_ == has_indirect_ &&
        rhs->kernel_threads_ == kernel_threads_;
  }

 private:
  bool has_indirect_;
  int kernel_threads_;
};

class DSV41MoeCombinePrimitive : public UnaryPrimitive {
 public:
  DSV41MoeCombinePrimitive(Stream stream, int top_k, bool has_shared)
      : UnaryPrimitive(stream), top_k_(top_k), has_shared_(has_shared) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41MoeCombine only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    const array& expert_out = inputs[0];
    const array& scores = inputs[1];
    const array& pair_to_out = inputs[2];
    const array& shared_out = has_shared_ ? inputs[3] : expert_out;

    const int t_tokens = static_cast<int>(scores.shape(0));
    const int d_dim = static_cast<int>(expert_out.shape(1));
    if (t_tokens == 0 || d_dim == 0) {
      return;
    }
    const int has_shared_i = has_shared_ ? 1 : 0;

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname =
        "dsv41_moe_combine_" + dsv41_kernel_suffix(expert_out.dtype());
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(expert_out, 1);
    enc.set_input_array(scores, 2);
    enc.set_input_array(pair_to_out, 3);
    enc.set_input_array(shared_out, 4);
    enc.set_bytes(t_tokens, 5);
    enc.set_bytes(d_dim, 6);
    enc.set_bytes(top_k_, 7);
    enc.set_bytes(has_shared_i, 8);

    const int tiles_x = (d_dim + 2047) / 2048;
    enc.dispatch_threadgroups(
        MTL::Size::Make(tiles_x, t_tokens, 1),
        MTL::Size::Make(256, 1, 1));
  }

  const char* name() const override { return "DSV41MoeCombine"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41MoeCombinePrimitive*>(&other);
    return rhs && rhs->top_k_ == top_k_ && rhs->has_shared_ == has_shared_;
  }

 private:
  int top_k_;
  bool has_shared_;
};

class DSV41PagedIndexerCandidateScoresPrimitive : public Primitive {
 public:
  DSV41PagedIndexerCandidateScoresPrimitive(
      Stream stream,
      int ratio,
      int entries_per_block,
      int k_blocks,
      int cand_block_size,
      int max_entries)
      : Primitive(stream),
        ratio_(ratio),
        entries_per_block_(entries_per_block),
        k_blocks_(k_blocks),
        cand_block_size_(cand_block_size),
        max_entries_(max_entries) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DSV41PagedIndexerCandidateScores only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    for (auto& o : outputs) {
      o.set_data(allocator::malloc(o.nbytes()));
    }
    const array& q = inputs[0];
    const array& weights = inputs[1];
    const array& full_cache = inputs[2];
    const array& block_tables = inputs[3];
    const array& req_ids_per_tok = inputs[4];
    const array& query_pos = inputs[5];
    const array& cand_blocks = inputs[6];

    const int total_tokens = static_cast<int>(q.shape(0));
    const int total_cand = k_blocks_ * cand_block_size_;
    if (total_tokens == 0 || total_cand <= 0) {
      return;
    }
    const int max_blocks = static_cast<int>(block_tables.shape(1));
    const int64_t full_block_stride = full_cache.strides()[0];

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname =
        "dsv41_paged_indexer_candidate_scores_" + dsv41_kernel_suffix(q.dtype());
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = kv_cache_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(outputs[0], 0);
    enc.set_output_array(outputs[1], 1);
    enc.set_input_array(q, 2);
    enc.set_input_array(weights, 3);
    enc.set_input_array(full_cache, 4);
    enc.set_input_array(block_tables, 5);
    enc.set_input_array(req_ids_per_tok, 6);
    enc.set_input_array(query_pos, 7);
    enc.set_input_array(cand_blocks, 8);
    enc.set_bytes(max_blocks, 9);
    enc.set_bytes(ratio_, 10);
    enc.set_bytes(entries_per_block_, 11);
    enc.set_bytes(k_blocks_, 12);
    enc.set_bytes(cand_block_size_, 13);
    enc.set_bytes(max_entries_, 14);
    enc.set_bytes(full_block_stride, 15);

    const int tiles_x = (total_cand + 63) / 64;
    enc.dispatch_threadgroups(
        MTL::Size::Make(tiles_x, total_tokens, 1),
        MTL::Size::Make(256, 1, 1));
  }

  const char* name() const override { return "DSV41PagedIndexerCandidateScores"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41PagedIndexerCandidateScoresPrimitive*>(&other);
    return rhs && rhs->ratio_ == ratio_ &&
        rhs->entries_per_block_ == entries_per_block_ &&
        rhs->k_blocks_ == k_blocks_ &&
        rhs->cand_block_size_ == cand_block_size_ &&
        rhs->max_entries_ == max_entries_;
  }

 private:
  int ratio_;
  int entries_per_block_;
  int k_blocks_;
  int cand_block_size_;
  int max_entries_;
};

class DSV41QuantFp4QPrimitive : public UnaryPrimitive {
 public:
  DSV41QuantFp4QPrimitive(Stream stream, int t_tokens, int t_pad)
      : UnaryPrimitive(stream), t_tokens_(t_tokens), t_pad_(t_pad) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41QuantFp4Q only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    if (t_pad_ == 0) {
      return;
    }
    const array& q = inputs[0];

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname =
        "dsv41_quant_fp4_q_" + dsv41_kernel_suffix(q.dtype());
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(q, 1);
    enc.set_bytes(t_tokens_, 2);
    enc.set_bytes(t_pad_, 3);
    enc.dispatch_threadgroups(
        MTL::Size::Make(t_pad_, 1, 1),
        MTL::Size::Make(256, 1, 1));
  }

  const char* name() const override { return "DSV41QuantFp4Q"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41QuantFp4QPrimitive*>(&other);
    return rhs && rhs->t_tokens_ == t_tokens_ && rhs->t_pad_ == t_pad_;
  }

 private:
  int t_tokens_;
  int t_pad_;
};

class DSV41PagedIndexerScoresMmaPrimitive : public UnaryPrimitive {
 public:
  DSV41PagedIndexerScoresMmaPrimitive(
      Stream stream, int ratio, int entries_per_block, int max_entries)
      : UnaryPrimitive(stream),
        ratio_(ratio),
        entries_per_block_(entries_per_block),
        max_entries_(max_entries) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41PagedIndexerScoresMma only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    const array& q_fp4 = inputs[0];
    const array& weights = inputs[1];
    const array& full_cache = inputs[2];
    const array& block_tables = inputs[3];
    const array& req_ids_per_tok = inputs[4];
    const array& query_pos = inputs[5];

    const int t_tokens = static_cast<int>(query_pos.shape(0));
    const int t_pad = static_cast<int>(q_fp4.shape(1));
    if (t_tokens == 0 || t_pad == 0 || max_entries_ <= 0) {
      return;
    }
    const int max_blocks = static_cast<int>(block_tables.shape(1));
    const int64_t full_block_stride = full_cache.strides()[0];

    auto s = stream();
    auto& d = metal::device(s.device);
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(
        "dsv41_paged_indexer_scores_mma", lib, "dsv41_paged_indexer_scores_mma", {});

    auto& enc = kv_cache_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(q_fp4, 1);
    enc.set_input_array(weights, 2);
    enc.set_input_array(full_cache, 3);
    enc.set_input_array(block_tables, 4);
    enc.set_input_array(req_ids_per_tok, 5);
    enc.set_input_array(query_pos, 6);
    enc.set_bytes(t_tokens, 7);
    enc.set_bytes(t_pad, 8);
    enc.set_bytes(max_blocks, 9);
    enc.set_bytes(ratio_, 10);
    enc.set_bytes(entries_per_block_, 11);
    enc.set_bytes(max_entries_, 12);
    enc.set_bytes(full_block_stride, 13);

    const int tiles_x = (max_entries_ + 31) / 32;
    const int tiles_y = t_pad / 16;
    enc.dispatch_threadgroups(
        MTL::Size::Make(tiles_x, tiles_y, 1),
        MTL::Size::Make(256, 1, 1));
  }

  const char* name() const override { return "DSV41PagedIndexerScoresMma"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41PagedIndexerScoresMmaPrimitive*>(&other);
    return rhs && rhs->ratio_ == ratio_ &&
        rhs->entries_per_block_ == entries_per_block_ &&
        rhs->max_entries_ == max_entries_;
  }

 private:
  int ratio_;
  int entries_per_block_;
  int max_entries_;
};

class DSV41Top2ArgmaxPrimitive : public UnaryPrimitive {
 public:
  DSV41Top2ArgmaxPrimitive(
      Stream stream, int v_eff, int vocab_offset, bool has_bias)
      : UnaryPrimitive(stream),
        v_eff_(v_eff),
        vocab_offset_(vocab_offset),
        has_bias_(has_bias) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41Top2Argmax only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    const array& logits = inputs[0];
    const int b = static_cast<int>(logits.shape(0));
    if (b == 0) {
      return;
    }
    const int64_t v_row_stride_64 = logits.strides(0);
    const int64_t v_col_stride_64 = logits.strides(1);
    const int v_row_stride = static_cast<int>(v_row_stride_64);
    const int v_col_stride = static_cast<int>(v_col_stride_64);
    bool use_vec8 = (v_col_stride_64 == 1) && (v_row_stride_64 >= 0) &&
        ((logits.offset() & 15) == 0) &&
        (((v_row_stride_64 * static_cast<int64_t>(logits.itemsize())) & 15) ==
         0);

    const array& bias = has_bias_ ? inputs[1] : logits;
    int bias_row_stride = 0;
    int bias_col_stride = 0;
    if (has_bias_) {
      const int64_t b_row_stride_64 = bias.strides(0);
      const int64_t b_col_stride_64 = bias.strides(1);
      bias_row_stride = static_cast<int>(b_row_stride_64);
      bias_col_stride = static_cast<int>(b_col_stride_64);
      const bool bias_vec8_ok = (b_col_stride_64 == 1) &&
          (b_row_stride_64 >= 0) && ((bias.offset() & 15) == 0) &&
          (((b_row_stride_64 * static_cast<int64_t>(bias.itemsize())) & 15) ==
           0);
      use_vec8 = use_vec8 && bias_vec8_ok;
    }
    const int has_bias_i = has_bias_ ? 1 : 0;
    const int use_vec8_i = use_vec8 ? 1 : 0;

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname =
        "dsv41_top2_argmax_" + dsv41_kernel_suffix(logits.dtype(), true);
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(logits, 1);
    enc.set_input_array(bias, 2);
    enc.set_bytes(bias_row_stride, 3);
    enc.set_bytes(bias_col_stride, 4);
    enc.set_bytes(has_bias_i, 5);
    enc.set_bytes(v_row_stride, 6);
    enc.set_bytes(v_col_stride, 7);
    enc.set_bytes(v_eff_, 8);
    enc.set_bytes(vocab_offset_, 9);
    enc.set_bytes(use_vec8_i, 10);
    enc.dispatch_threadgroups(
        MTL::Size::Make(b, 1, 1),
        MTL::Size::Make(256, 1, 1));
  }

  const char* name() const override { return "DSV41Top2Argmax"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41Top2ArgmaxPrimitive*>(&other);
    return rhs && rhs->v_eff_ == v_eff_ && rhs->vocab_offset_ == vocab_offset_ &&
        rhs->has_bias_ == has_bias_;
  }

 private:
  int v_eff_;
  int vocab_offset_;
  bool has_bias_;
};

static array make_dsv41_temp(
    metal::CommandEncoder& enc, Shape shape, Dtype dtype) {
  array a(std::move(shape), dtype, nullptr, {});
  a.set_data(allocator::malloc(a.nbytes()));
  enc.add_temporary(a);
  return a;
}

class DSV41HcFusedPrimitive : public Primitive {
 public:
  DSV41HcFusedPrimitive(
      Stream stream,
      bool has_prev,
      float hc_eps,
      float norm_eps,
      int iters,
      bool capture_aux)
      : Primitive(stream),
        has_prev_(has_prev),
        hc_eps_(hc_eps),
        norm_eps_(norm_eps),
        iters_(iters),
        capture_aux_(capture_aux) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DSV41HcFused only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    for (auto& o : outputs) {
      o.set_data(allocator::malloc(o.nbytes()));
    }
    const array& streams_in = inputs[0];
    const array& pre_in = inputs[1];
    const array& fn = inputs[2];
    const array& scale = inputs[3];
    const array& base = inputs[4];
    const array& ln_weight = inputs[5];
    const array& prev_x = has_prev_ ? inputs[6] : streams_in;
    const array& prev_post = has_prev_ ? inputs[7] : pre_in;
    const array& prev_comb = has_prev_ ? inputs[8] : fn;

    const int h_dim = static_cast<int>(streams_in.shape(-1));
    const int t_toks = static_cast<int>(streams_in.size() / (4 * h_dim));
    if (t_toks == 0 || h_dim == 0) {
      return;
    }
    const int splits = h_dim / 64;
    const int has_prev_i = has_prev_ ? 1 : 0;
    const int capture_aux_i = capture_aux_ ? 1 : 0;

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string t_suffix = dsv41_kernel_suffix(streams_in.dtype());
    const std::string w_suffix = dsv41_kernel_suffix(ln_weight.dtype(), true);
    auto* lib = d.get_library("paged_mla_kern");
    auto& enc = metal::get_command_encoder(s);

    if (t_toks == 1 && (h_dim % 256) == 0 &&
        (fn.dtype() == float32 || fn.dtype() == streams_in.dtype())) {
      const int splits_small = h_dim / 128;
      const std::string fn_suffix = dsv41_kernel_suffix(fn.dtype(), true);
      auto* k_p1 = d.get_kernel(
          "dsv41_hc_split_part1_small_" + t_suffix + "_" + fn_suffix, lib,
          "dsv41_hc_split_part1_small_" + t_suffix + "_" + fn_suffix, {});
      auto* k_p2 = d.get_kernel(
          "dsv41_hc_finalize_part2_small_" + t_suffix + "_" + w_suffix, lib,
          "dsv41_hc_finalize_part2_small_" + t_suffix + "_" + w_suffix, {});
      array collapsed_tmp =
          make_dsv41_temp(enc, {t_toks, h_dim}, streams_in.dtype());
      array red_part =
          make_dsv41_temp(enc, {t_toks, 26, splits_small}, float32);

      enc.set_compute_pipeline_state(k_p1);
      enc.set_output_array(outputs[0], 0);
      enc.set_output_array(collapsed_tmp, 1);
      enc.set_output_array(red_part, 2);
      if (capture_aux_) {
        enc.set_output_array(outputs[5], 3);
      } else {
        enc.set_input_array(streams_in, 3);
      }
      enc.set_input_array(streams_in, 4);
      enc.set_input_array(pre_in, 5);
      enc.set_input_array(fn, 6);
      enc.set_input_array(prev_x, 7);
      enc.set_input_array(prev_post, 8);
      enc.set_input_array(prev_comb, 9);
      enc.set_bytes(t_toks, 10);
      enc.set_bytes(h_dim, 11);
      enc.set_bytes(splits_small, 12);
      enc.set_bytes(has_prev_i, 13);
      enc.set_bytes(capture_aux_i, 14);
      enc.dispatch_threadgroups(
          MTL::Size::Make(splits_small, t_toks, 1),
          MTL::Size::Make(128, 1, 1));

      enc.set_compute_pipeline_state(k_p2);
      enc.set_output_array(outputs[1], 0);
      enc.set_output_array(outputs[2], 1);
      enc.set_output_array(outputs[3], 2);
      enc.set_output_array(outputs[4], 3);
      enc.set_input_array(collapsed_tmp, 4);
      enc.set_input_array(red_part, 5);
      enc.set_input_array(scale, 6);
      enc.set_input_array(base, 7);
      enc.set_input_array(ln_weight, 8);
      enc.set_bytes(h_dim, 9);
      enc.set_bytes(splits_small, 10);
      enc.set_bytes(hc_eps_, 11);
      enc.set_bytes(norm_eps_, 12);
      enc.set_bytes(iters_, 13);
      enc.dispatch_threadgroups(
          MTL::Size::Make(1 + (h_dim + 511) / 512, t_toks, 1),
          MTL::Size::Make(128, 1, 1));
      return;
    }

    auto* k_p1 = d.get_kernel(
        "dsv41_hc_split_part1_" + t_suffix, lib,
        "dsv41_hc_split_part1_" + t_suffix, {});
    auto* k_p2 = d.get_kernel(
        "dsv41_hc_finalize_part2_" + t_suffix + "_" + w_suffix, lib,
        "dsv41_hc_finalize_part2_" + t_suffix + "_" + w_suffix, {});

    array collapsed_tmp = make_dsv41_temp(enc, {t_toks, h_dim}, streams_in.dtype());
    array raw_part = make_dsv41_temp(enc, {t_toks, 24, splits}, float32);
    array sq_streams_part = make_dsv41_temp(enc, {t_toks, splits}, float32);
    array sq_col_part = make_dsv41_temp(enc, {t_toks, splits}, float32);

    enc.set_compute_pipeline_state(k_p1);
    enc.set_output_array(outputs[0], 0);
    enc.set_output_array(collapsed_tmp, 1);
    enc.set_output_array(raw_part, 2);
    enc.set_output_array(sq_streams_part, 3);
    enc.set_output_array(sq_col_part, 4);
    if (capture_aux_) {
      enc.set_output_array(outputs[5], 5);
    } else {
      enc.set_input_array(streams_in, 5);
    }
    enc.set_input_array(streams_in, 6);
    enc.set_input_array(pre_in, 7);
    enc.set_input_array(fn, 8);
    enc.set_input_array(prev_x, 9);
    enc.set_input_array(prev_post, 10);
    enc.set_input_array(prev_comb, 11);
    enc.set_bytes(t_toks, 12);
    enc.set_bytes(h_dim, 13);
    enc.set_bytes(splits, 14);
    enc.set_bytes(has_prev_i, 15);
    enc.set_bytes(capture_aux_i, 16);
    enc.dispatch_threadgroups(
        MTL::Size::Make(splits, (t_toks + 3) / 4, 1),
        MTL::Size::Make(256, 1, 1));

    enc.set_compute_pipeline_state(k_p2);
    enc.set_output_array(outputs[1], 0);
    enc.set_output_array(outputs[2], 1);
    enc.set_output_array(outputs[3], 2);
    enc.set_output_array(outputs[4], 3);
    enc.set_input_array(collapsed_tmp, 4);
    enc.set_input_array(raw_part, 5);
    enc.set_input_array(sq_streams_part, 6);
    enc.set_input_array(sq_col_part, 7);
    enc.set_input_array(scale, 8);
    enc.set_input_array(base, 9);
    enc.set_input_array(ln_weight, 10);
    enc.set_bytes(h_dim, 11);
    enc.set_bytes(splits, 12);
    enc.set_bytes(hc_eps_, 13);
    enc.set_bytes(norm_eps_, 14);
    enc.set_bytes(iters_, 15);
    enc.dispatch_threadgroups(
        MTL::Size::Make(1 + (h_dim + 2047) / 2048, t_toks, 1),
        MTL::Size::Make(256, 1, 1));
  }

  const char* name() const override { return "DSV41HcFused"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41HcFusedPrimitive*>(&other);
    return rhs && rhs->has_prev_ == has_prev_ && rhs->hc_eps_ == hc_eps_ &&
        rhs->norm_eps_ == norm_eps_ && rhs->iters_ == iters_ &&
        rhs->capture_aux_ == capture_aux_;
  }

 private:
  bool has_prev_;
  float hc_eps_;
  float norm_eps_;
  int iters_;
  bool capture_aux_;
};

class DSV41HcExpandPrimitive : public Primitive {
 public:
  DSV41HcExpandPrimitive(Stream stream, bool capture_aux)
      : Primitive(stream), capture_aux_(capture_aux) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DSV41HcExpand only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    for (auto& o : outputs) {
      o.set_data(allocator::malloc(o.nbytes()));
    }
    const array& prev_x = inputs[0];
    const array& streams_in = inputs[1];
    const array& prev_post = inputs[2];
    const array& prev_comb = inputs[3];

    const int h_dim = static_cast<int>(streams_in.shape(-1));
    const int t_toks = static_cast<int>(streams_in.size() / (4 * h_dim));
    if (t_toks == 0 || h_dim == 0) {
      return;
    }
    const int capture_aux_i = capture_aux_ ? 1 : 0;

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname =
        "dsv41_hc_expand_" + dsv41_kernel_suffix(streams_in.dtype());
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(outputs[0], 0);
    if (capture_aux_) {
      enc.set_output_array(outputs[1], 1);
    } else {
      enc.set_input_array(prev_x, 1);
    }
    enc.set_input_array(prev_x, 2);
    enc.set_input_array(streams_in, 3);
    enc.set_input_array(prev_post, 4);
    enc.set_input_array(prev_comb, 5);
    enc.set_bytes(h_dim, 6);
    enc.set_bytes(capture_aux_i, 7);
    enc.dispatch_threadgroups(
        MTL::Size::Make((h_dim + 255) / 256, t_toks, 1),
        MTL::Size::Make(256, 1, 1));
  }

  const char* name() const override { return "DSV41HcExpand"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41HcExpandPrimitive*>(&other);
    return rhs && rhs->capture_aux_ == capture_aux_;
  }

 private:
  bool capture_aux_;
};

class DSV41RouterGateTopkPrimitive : public Primitive {
 public:
  DSV41RouterGateTopkPrimitive(
      Stream stream,
      int top_k,
      int image_token_id,
      int score_func,
      float gate_temp,
      bool norm_topk_prob,
      float route_scale,
      bool use_vl)
      : Primitive(stream),
        top_k_(top_k),
        image_token_id_(image_token_id),
        score_func_(score_func),
        gate_temp_(gate_temp),
        norm_topk_prob_(norm_topk_prob),
        route_scale_(route_scale),
        use_vl_(use_vl) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DSV41RouterGateTopk only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    for (auto& o : outputs) {
      o.set_data(allocator::malloc(o.nbytes()));
    }
    const array& x = inputs[0];
    const array& weight = inputs[1];
    const array& bias = inputs[2];
    const array& bias_vl = use_vl_ ? inputs[3] : bias;
    const array& input_ids = use_vl_ ? inputs[4] : bias;

    const int t_toks = static_cast<int>(x.shape(0));
    const int h_dim = static_cast<int>(x.shape(1));
    const int e_dim = static_cast<int>(weight.shape(0));
    if (t_toks == 0 || e_dim == 0) {
      return;
    }

    const int bm = (t_toks <= 4) ? 4 : ((t_toks <= 16) ? 8 : 16);
    const int split_k = (h_dim >= 2048) ? 8 : ((h_dim >= 512) ? 2 : 1);
    const int k_chunk = (((h_dim + split_k - 1) / split_k) + 7) & ~7;
    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string k_gemm_name = "dsv41_router_gemm_" +
        dsv41_kernel_suffix(x.dtype()) + "_" +
        dsv41_kernel_suffix(weight.dtype(), true) +
        "_bm" + std::to_string(bm);
    auto* lib = d.get_library("paged_mla_kern");
    auto* k_gemm = d.get_kernel(k_gemm_name, lib, k_gemm_name, {});

    auto& enc = metal::get_command_encoder(s);
    array logits = make_dsv41_temp(enc, {split_k, t_toks, e_dim}, float32);

    enc.set_compute_pipeline_state(k_gemm);
    enc.set_output_array(logits, 0);
    enc.set_input_array(x, 1);
    enc.set_input_array(weight, 2);
    enc.set_bytes(t_toks, 3);
    enc.set_bytes(e_dim, 4);
    enc.set_bytes(h_dim, 5);
    enc.set_bytes(k_chunk, 6);
    enc.dispatch_threadgroups(
        MTL::Size::Make((e_dim + 15) / 16, (t_toks + bm - 1) / bm, split_k),
        MTL::Size::Make(256, 1, 1));

    const int norm_topk_i = norm_topk_prob_ ? 1 : 0;
    const int use_vl_i = use_vl_ ? 1 : 0;
    const bool use_fast_sk =
        (score_func_ == 0 || score_func_ == 2) && (split_k == 1 || split_k == 8) &&
        ((e_dim == 384 && top_k_ == 6) || (e_dim == 128 && top_k_ == 3));
    if (use_fast_sk) {
      const char* sk_tag = (split_k == 1) ? "sk1" : "sk8";
      const std::string k_fast_name = std::string("dsv41_router_topk_fast_") +
          ((score_func_ == 0) ? "sig_" : "sp_") + sk_tag + "_" +
          ((e_dim == 384) ? "384_6" : "128_3");
      auto* k_topk_fast = d.get_kernel(k_fast_name, lib, k_fast_name, {});
      enc.set_compute_pipeline_state(k_topk_fast);
      enc.set_output_array(outputs[0], 0);
      enc.set_output_array(outputs[1], 1);
      enc.set_input_array(logits, 2);
      enc.set_input_array(bias, 3);
      enc.set_input_array(bias_vl, 4);
      enc.set_input_array(input_ids, 5);
      enc.set_bytes(t_toks, 6);
      enc.set_bytes(image_token_id_, 7);
      enc.set_bytes(gate_temp_, 8);
      enc.set_bytes(norm_topk_i, 9);
      enc.set_bytes(route_scale_, 10);
      enc.set_bytes(use_vl_i, 11);
      enc.dispatch_threadgroups(
          MTL::Size::Make(1, (t_toks + 7) / 8, 1),
          MTL::Size::Make(256, 1, 1));
    } else {
      auto* k_topk =
          d.get_kernel("dsv41_router_topk", lib, "dsv41_router_topk", {});
      enc.set_compute_pipeline_state(k_topk);
      enc.set_output_array(outputs[0], 0);
      enc.set_output_array(outputs[1], 1);
      enc.set_input_array(logits, 2);
      enc.set_input_array(bias, 3);
      enc.set_input_array(bias_vl, 4);
      enc.set_input_array(input_ids, 5);
      enc.set_bytes(t_toks, 6);
      enc.set_bytes(e_dim, 7);
      enc.set_bytes(top_k_, 8);
      enc.set_bytes(image_token_id_, 9);
      enc.set_bytes(score_func_, 10);
      enc.set_bytes(gate_temp_, 11);
      enc.set_bytes(norm_topk_i, 12);
      enc.set_bytes(route_scale_, 13);
      enc.set_bytes(use_vl_i, 14);
      enc.set_bytes(split_k, 15);
      enc.dispatch_threadgroups(
          MTL::Size::Make(1, t_toks, 1),
          MTL::Size::Make(32, 1, 1));
    }
  }

  const char* name() const override { return "DSV41RouterGateTopk"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41RouterGateTopkPrimitive*>(&other);
    return rhs && rhs->top_k_ == top_k_ &&
        rhs->image_token_id_ == image_token_id_ &&
        rhs->score_func_ == score_func_ &&
        rhs->gate_temp_ == gate_temp_ &&
        rhs->norm_topk_prob_ == norm_topk_prob_ &&
        rhs->route_scale_ == route_scale_ &&
        rhs->use_vl_ == use_vl_;
  }

 private:
  int top_k_;
  int image_token_id_;
  int score_func_;
  float gate_temp_;
  bool norm_topk_prob_;
  float route_scale_;
  bool use_vl_;
};

class DSV41RouterGateTopkGroupedPrimitive : public Primitive {
 public:
  DSV41RouterGateTopkGroupedPrimitive(
      Stream stream,
      int top_k,
      int image_token_id,
      int score_func,
      float gate_temp,
      bool norm_topk_prob,
      float route_scale,
      bool use_vl,
      int gu_tiles_x,
      int dn_tiles_x,
      int nax_gu_tiles_x = 0,
      int nax_dn_tiles_x = 0,
      int nax_min_routes = 5)
      : Primitive(stream),
        top_k_(top_k),
        image_token_id_(image_token_id),
        score_func_(score_func),
        gate_temp_(gate_temp),
        norm_topk_prob_(norm_topk_prob),
        route_scale_(route_scale),
        use_vl_(use_vl),
        gu_tiles_x_(gu_tiles_x),
        dn_tiles_x_(dn_tiles_x),
        nax_gu_tiles_x_(nax_gu_tiles_x),
        nax_dn_tiles_x_(nax_dn_tiles_x),
        nax_min_routes_(nax_min_routes) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DSV41RouterGateTopkGrouped only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    for (auto& o : outputs) {
      o.set_data(allocator::malloc(o.nbytes()));
    }
    const array& x = inputs[0];
    const array& weight = inputs[1];
    const array& bias = inputs[2];
    const array& bias_vl = use_vl_ ? inputs[3] : bias;
    const array& input_ids = use_vl_ ? inputs[4] : bias;

    const int t_toks = static_cast<int>(x.shape(0));
    const int h_dim = static_cast<int>(x.shape(1));
    const int e_dim = static_cast<int>(weight.shape(0));
    if (t_toks == 0 || e_dim == 0) {
      return;
    }
    const int p = t_toks * top_k_;
    const int bm = (t_toks <= 4) ? 4 : ((t_toks <= 16) ? 8 : 16);
    const int split_k = (h_dim >= 2048) ? 8 : ((h_dim >= 512) ? 2 : 1);
    const int k_chunk = (((h_dim + split_k - 1) / split_k) + 7) & ~7;
    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string k_gemm_name = "dsv41_router_gemm_" +
        dsv41_kernel_suffix(x.dtype()) + "_" +
        dsv41_kernel_suffix(weight.dtype(), true) +
        "_bm" + std::to_string(bm);
    auto* lib = d.get_library("paged_mla_kern");
    auto* k_gemm = d.get_kernel(k_gemm_name, lib, k_gemm_name, {});

    auto& enc = metal::get_command_encoder(s);
    array logits = make_dsv41_temp(enc, {split_k, t_toks, e_dim}, float32);

    enc.set_compute_pipeline_state(k_gemm);
    enc.set_output_array(logits, 0);
    enc.set_input_array(x, 1);
    enc.set_input_array(weight, 2);
    enc.set_bytes(t_toks, 3);
    enc.set_bytes(e_dim, 4);
    enc.set_bytes(h_dim, 5);
    enc.set_bytes(k_chunk, 6);
    enc.dispatch_threadgroups(
        MTL::Size::Make((e_dim + 15) / 16, (t_toks + bm - 1) / bm, split_k),
        MTL::Size::Make(256, 1, 1));

    const int norm_topk_i = norm_topk_prob_ ? 1 : 0;
    const int use_vl_i = use_vl_ ? 1 : 0;
    const bool use_fast_sk =
        (score_func_ == 0 || score_func_ == 2) && (split_k == 1 || split_k == 8) &&
        ((e_dim == 384 && top_k_ == 6) || (e_dim == 128 && top_k_ == 3));
    if (use_fast_sk) {
      const char* sk_tag = (split_k == 1) ? "sk1" : "sk8";
      const std::string k_fast_name = std::string("dsv41_router_topk_group_fast_") +
          ((score_func_ == 0) ? "sig_" : "sp_") + sk_tag + "_" +
          ((e_dim == 384) ? "384_6" : "128_3");
      auto* k_fast = d.get_kernel(k_fast_name, lib, k_fast_name, {});
      enc.set_compute_pipeline_state(k_fast);
      enc.set_output_array(outputs[0], 0);
      enc.set_output_array(outputs[1], 1);
      enc.set_output_array(outputs[2], 2);
      enc.set_output_array(outputs[3], 3);
      enc.set_output_array(outputs[4], 4);
      enc.set_input_array(logits, 5);
      enc.set_input_array(bias, 6);
      enc.set_input_array(bias_vl, 7);
      enc.set_input_array(input_ids, 8);
      enc.set_bytes(t_toks, 9);
      enc.set_bytes(image_token_id_, 10);
      enc.set_bytes(gate_temp_, 11);
      enc.set_bytes(norm_topk_i, 12);
      enc.set_bytes(route_scale_, 13);
      enc.set_bytes(use_vl_i, 14);
      enc.set_bytes(gu_tiles_x_, 15);
      enc.set_bytes(dn_tiles_x_, 16);
      enc.set_bytes(nax_gu_tiles_x_, 17);
      enc.set_bytes(nax_dn_tiles_x_, 18);
      enc.set_bytes(nax_min_routes_, 19);
      enc.dispatch_threadgroups(
          MTL::Size::Make(1, 1, 1),
          MTL::Size::Make(512, 1, 1));
    } else {
      array chosen = make_dsv41_temp(enc, {t_toks, top_k_}, int32);
      auto* k_topk =
          d.get_kernel("dsv41_router_topk", lib, "dsv41_router_topk", {});
      enc.set_compute_pipeline_state(k_topk);
      enc.set_output_array(chosen, 0);
      enc.set_output_array(outputs[0], 1);
      enc.set_input_array(logits, 2);
      enc.set_input_array(bias, 3);
      enc.set_input_array(bias_vl, 4);
      enc.set_input_array(input_ids, 5);
      enc.set_bytes(t_toks, 6);
      enc.set_bytes(e_dim, 7);
      enc.set_bytes(top_k_, 8);
      enc.set_bytes(image_token_id_, 9);
      enc.set_bytes(score_func_, 10);
      enc.set_bytes(gate_temp_, 11);
      enc.set_bytes(norm_topk_i, 12);
      enc.set_bytes(route_scale_, 13);
      enc.set_bytes(use_vl_i, 14);
      enc.set_bytes(split_k, 15);
      enc.dispatch_threadgroups(
          MTL::Size::Make(1, t_toks, 1),
          MTL::Size::Make(32, 1, 1));

      auto* k_group =
          d.get_kernel("dsv41_moe_group_routes", lib, "dsv41_moe_group_routes", {});
      const int write_indirect_i = 1;
      enc.set_compute_pipeline_state(k_group);
      enc.set_output_array(outputs[1], 0);
      enc.set_output_array(outputs[2], 1);
      enc.set_output_array(outputs[3], 2);
      enc.set_input_array(chosen, 3);
      enc.set_bytes(p, 4);
      enc.set_bytes(e_dim, 5);
      enc.set_output_array(outputs[4], 6);
      enc.set_bytes(gu_tiles_x_, 7);
      enc.set_bytes(dn_tiles_x_, 8);
      enc.set_bytes(write_indirect_i, 9);
      enc.set_bytes(nax_gu_tiles_x_, 10);
      enc.set_bytes(nax_dn_tiles_x_, 11);
      enc.set_bytes(nax_min_routes_, 12);
      enc.dispatch_threadgroups(
          MTL::Size::Make(1, 1, 1),
          MTL::Size::Make(512, 1, 1));
    }
  }

  const char* name() const override { return "DSV41RouterGateTopkGrouped"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41RouterGateTopkGroupedPrimitive*>(&other);
    return rhs && rhs->top_k_ == top_k_ &&
        rhs->image_token_id_ == image_token_id_ &&
        rhs->score_func_ == score_func_ &&
        rhs->gate_temp_ == gate_temp_ &&
        rhs->norm_topk_prob_ == norm_topk_prob_ &&
        rhs->route_scale_ == route_scale_ &&
        rhs->use_vl_ == use_vl_ &&
        rhs->gu_tiles_x_ == gu_tiles_x_ &&
        rhs->dn_tiles_x_ == dn_tiles_x_ &&
        rhs->nax_gu_tiles_x_ == nax_gu_tiles_x_ &&
        rhs->nax_dn_tiles_x_ == nax_dn_tiles_x_ &&
        rhs->nax_min_routes_ == nax_min_routes_;
  }

 private:
  int top_k_;
  int image_token_id_;
  int score_func_;
  float gate_temp_;
  bool norm_topk_prob_;
  float route_scale_;
  bool use_vl_;
  int gu_tiles_x_;
  int dn_tiles_x_;
  int nax_gu_tiles_x_;
  int nax_dn_tiles_x_;
  int nax_min_routes_;
};

class DSV41MarkovTop2ArgmaxPrimitive : public UnaryPrimitive {
 public:
  DSV41MarkovTop2ArgmaxPrimitive(Stream stream, int v_eff, int vocab_offset)
      : UnaryPrimitive(stream), v_eff_(v_eff), vocab_offset_(vocab_offset) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41MarkovTop2Argmax only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    const array& base_logits = inputs[0];
    const array& m_emb = inputs[1];
    const array& markov_w = inputs[2];

    const int b = static_cast<int>(base_logits.shape(0));
    const int v_stride = static_cast<int>(base_logits.shape(1));
    const int r_dim = static_cast<int>(m_emb.shape(1));
    if (b == 0) {
      return;
    }

    const int num_tgs = std::max(1, std::min(160, (v_eff_ + 7) / 8));
    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string k_part_name = "dsv41_markov_gemv_top2_part_" +
        dsv41_kernel_suffix(base_logits.dtype(), true) + "_" +
        dsv41_kernel_suffix(markov_w.dtype(), true);
    auto* lib = d.get_library("paged_mla_kern");
    auto* k_part = d.get_kernel(k_part_name, lib, k_part_name, {});
    auto* k_red = d.get_kernel(
        "dsv41_markov_top2_reduce", lib, "dsv41_markov_top2_reduce", {});

    auto& enc = metal::get_command_encoder(s);
    for (int b_lo = 0; b_lo < b; b_lo += 8) {
      const int b_sub = std::min(8, b - b_lo);
      array part_v1 = make_dsv41_temp(enc, {b_sub, num_tgs}, float32);
      array part_i1 = make_dsv41_temp(enc, {b_sub, num_tgs}, int32);
      array part_v2 = make_dsv41_temp(enc, {b_sub, num_tgs}, float32);
      array part_i2 = make_dsv41_temp(enc, {b_sub, num_tgs}, int32);

      enc.set_compute_pipeline_state(k_part);
      enc.set_output_array(part_v1, 0);
      enc.set_output_array(part_i1, 1);
      enc.set_output_array(part_v2, 2);
      enc.set_output_array(part_i2, 3);
      enc.set_input_array(base_logits, 4);
      enc.set_input_array(m_emb, 5);
      enc.set_input_array(markov_w, 6);
      enc.set_bytes(b_lo, 7);
      enc.set_bytes(b_sub, 8);
      enc.set_bytes(v_stride, 9);
      enc.set_bytes(v_eff_, 10);
      enc.set_bytes(r_dim, 11);
      enc.set_bytes(num_tgs, 12);
      enc.dispatch_threadgroups(
          MTL::Size::Make(num_tgs, 1, 1),
          MTL::Size::Make(256, 1, 1));

      enc.set_compute_pipeline_state(k_red);
      enc.set_output_array(out, 0);
      enc.set_input_array(part_v1, 1);
      enc.set_input_array(part_i1, 2);
      enc.set_input_array(part_v2, 3);
      enc.set_input_array(part_i2, 4);
      enc.set_bytes(b_lo, 5);
      enc.set_bytes(num_tgs, 6);
      enc.set_bytes(vocab_offset_, 7);
      enc.dispatch_threadgroups(
          MTL::Size::Make(b_sub, 1, 1),
          MTL::Size::Make(256, 1, 1));
    }
  }

  const char* name() const override { return "DSV41MarkovTop2Argmax"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41MarkovTop2ArgmaxPrimitive*>(&other);
    return rhs && rhs->v_eff_ == v_eff_ && rhs->vocab_offset_ == vocab_offset_;
  }

 private:
  int v_eff_;
  int vocab_offset_;
};

class DSV41SwigluSplitPrimitive : public UnaryPrimitive {
 public:
  DSV41SwigluSplitPrimitive(Stream stream, int half_dim, float limit)
      : UnaryPrimitive(stream), half_dim_(half_dim), limit_(limit) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("dsv41_swiglu_split only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    const int total_out = static_cast<int>(out.size());
    if (total_out == 0 || half_dim_ <= 0) {
      return;
    }
    const array& gu = inputs[0];
    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname =
        "dsv41_swiglu_split_" + dsv41_kernel_suffix(gu.dtype(), true);
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(gu, 1);
    enc.set_bytes(total_out, 2);
    enc.set_bytes(half_dim_, 3);
    enc.set_bytes(limit_, 4);
    const int tgs = (total_out + 255) / 256;
    enc.dispatch_threadgroups(
        MTL::Size::Make(tgs, 1, 1),
        MTL::Size::Make(256, 1, 1));
  }

  const char* name() const override { return "DSV41SwigluSplit"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41SwigluSplitPrimitive*>(&other);
    return rhs && rhs->half_dim_ == half_dim_ && rhs->limit_ == limit_;
  }

 private:
  int half_dim_;
  float limit_;
};

class DSV41StochVerifyPrimitive : public Primitive {
 public:
  DSV41StochVerifyPrimitive(Stream stream, uint32_t seed_lo, uint32_t seed_hi)
      : Primitive(stream), seed_lo_(seed_lo), seed_hi_(seed_hi) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("dsv41_stoch_verify only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    for (auto& o : outputs) {
      o.set_data(allocator::malloc(o.nbytes()));
    }
    const array& filtered = inputs[0];
    const array& draft_tokens = inputs[1];
    const int m_rows = static_cast<int>(filtered.shape(0));
    const int vocab_size = static_cast<int>(filtered.shape(1));
    if (m_rows == 0 || vocab_size == 0) {
      return;
    }

    auto s = stream();
    auto& d = metal::device(s.device);
    auto* lib = d.get_library("paged_mla_kern");
    auto* k_part = d.get_kernel(
        "dsv41_stoch_verify_part", lib, "dsv41_stoch_verify_part", {});
    auto* k_red = d.get_kernel(
        "dsv41_stoch_verify_reduce", lib, "dsv41_stoch_verify_reduce", {});

    auto& enc = metal::get_command_encoder(s);
    array part_max = make_dsv41_temp(enc, {m_rows, 64}, float32);
    array part_sum = make_dsv41_temp(enc, {m_rows, 64}, float32);
    array part_g = make_dsv41_temp(enc, {m_rows, 64}, float32);
    array part_idx = make_dsv41_temp(enc, {m_rows, 64}, int32);

    enc.set_compute_pipeline_state(k_part);
    enc.set_output_array(part_max, 0);
    enc.set_output_array(part_sum, 1);
    enc.set_output_array(part_g, 2);
    enc.set_output_array(part_idx, 3);
    enc.set_input_array(filtered, 4);
    enc.set_input_array(draft_tokens, 5);
    enc.set_bytes(vocab_size, 6);
    enc.set_bytes(seed_lo_, 7);
    enc.set_bytes(seed_hi_, 8);
    enc.dispatch_threadgroups(
        MTL::Size::Make(64, m_rows, 1),
        MTL::Size::Make(256, 1, 1));

    enc.set_compute_pipeline_state(k_red);
    enc.set_output_array(outputs[0], 0);
    enc.set_output_array(outputs[1], 1);
    enc.set_output_array(outputs[2], 2);
    enc.set_input_array(part_max, 3);
    enc.set_input_array(part_sum, 4);
    enc.set_input_array(part_g, 5);
    enc.set_input_array(part_idx, 6);
    enc.set_input_array(filtered, 7);
    enc.set_input_array(draft_tokens, 8);
    enc.set_bytes(vocab_size, 9);
    enc.dispatch_threadgroups(
        MTL::Size::Make(m_rows, 1, 1),
        MTL::Size::Make(64, 1, 1));
  }

  const char* name() const override { return "DSV41StochVerify"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41StochVerifyPrimitive*>(&other);
    return rhs && rhs->seed_lo_ == seed_lo_ && rhs->seed_hi_ == seed_hi_;
  }

 private:
  uint32_t seed_lo_;
  uint32_t seed_hi_;
};

class DSV41StochVerifyShardUnfilteredPrimitive : public Primitive {
 public:
  DSV41StochVerifyShardUnfilteredPrimitive(
      Stream stream,
      std::string dtype_suffix,
      int vocab_offset,
      int vocab_size,
      uint32_t seed_lo,
      uint32_t seed_hi)
      : Primitive(stream),
        dtype_suffix_(std::move(dtype_suffix)),
        vocab_offset_(vocab_offset),
        vocab_size_(vocab_size),
        seed_lo_(seed_lo),
        seed_hi_(seed_hi) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error(
        "dsv41_stoch_verify_shard_unfiltered only supports GPU");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    array& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));
    const array& local_logits = inputs[0];
    const array& draft_tokens = inputs[1];
    const array& temperatures = inputs[2];
    const int m_rows = static_cast<int>(local_logits.shape(0));
    const int v_local = static_cast<int>(local_logits.shape(1));
    if (m_rows == 0 || v_local == 0) {
      return;
    }

    auto s = stream();
    auto& d = metal::device(s.device);
    auto* lib = d.get_library("paged_mla_kern");
    const std::string kpart_name =
        "dsv41_stoch_verify_shard_unfiltered_part_" + dtype_suffix_;
    const std::string kred_name =
        "dsv41_stoch_verify_shard_unfiltered_reduce_" + dtype_suffix_;
    auto* k_part = d.get_kernel(kpart_name, lib, kpart_name, {});
    auto* k_red = d.get_kernel(kred_name, lib, kred_name, {});

    auto& enc = metal::get_command_encoder(s);
    array part_buf = make_dsv41_temp(enc, {m_rows, 64}, float32);

    enc.set_compute_pipeline_state(k_part);
    enc.set_output_array(part_buf, 0);
    enc.set_input_array(local_logits, 1);
    enc.set_input_array(draft_tokens, 2);
    enc.set_input_array(temperatures, 3);
    enc.set_bytes(v_local, 4);
    enc.set_bytes(vocab_offset_, 5);
    enc.set_bytes(vocab_size_, 6);
    enc.set_bytes(seed_lo_, 7);
    enc.set_bytes(seed_hi_, 8);
    enc.dispatch_threadgroups(
        MTL::Size::Make(16, m_rows, 1), MTL::Size::Make(256, 1, 1));

    enc.set_compute_pipeline_state(k_red);
    enc.set_output_array(out, 0);
    enc.set_input_array(part_buf, 1);
    enc.set_input_array(local_logits, 2);
    enc.set_input_array(draft_tokens, 3);
    enc.set_input_array(temperatures, 4);
    enc.set_bytes(v_local, 5);
    enc.set_bytes(vocab_offset_, 6);
    enc.set_bytes(vocab_size_, 7);
    enc.dispatch_threadgroups(
        MTL::Size::Make(m_rows, 1, 1), MTL::Size::Make(32, 1, 1));
  }

  const char* name() const override {
    return "DSV41StochVerifyShardUnfiltered";
  }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs =
        dynamic_cast<const DSV41StochVerifyShardUnfilteredPrimitive*>(&other);
    return rhs && rhs->dtype_suffix_ == dtype_suffix_ &&
        rhs->vocab_offset_ == vocab_offset_ &&
        rhs->vocab_size_ == vocab_size_ && rhs->seed_lo_ == seed_lo_ &&
        rhs->seed_hi_ == seed_hi_;
  }

 private:
  std::string dtype_suffix_;
  int vocab_offset_;
  int vocab_size_;
  uint32_t seed_lo_;
  uint32_t seed_hi_;
};

class DSV41StochVerifyMergeUnfilteredPrimitive : public Primitive {
 public:
  DSV41StochVerifyMergeUnfilteredPrimitive(Stream stream, int vocab_size)
      : Primitive(stream), vocab_size_(vocab_size) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error(
        "dsv41_stoch_verify_merge_unfiltered only supports GPU");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    for (auto& o : outputs) {
      o.set_data(allocator::malloc(o.nbytes()));
    }
    const array& gathered = inputs[0];
    const array& draft_tokens = inputs[1];
    const int world = static_cast<int>(gathered.shape(0));
    const int m_rows = static_cast<int>(gathered.shape(1));
    if (m_rows == 0) {
      return;
    }

    auto s = stream();
    auto& d = metal::device(s.device);
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(
        "dsv41_stoch_verify_merge_unfiltered",
        lib,
        "dsv41_stoch_verify_merge_unfiltered",
        {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(outputs[0], 0);
    enc.set_output_array(outputs[1], 1);
    enc.set_output_array(outputs[2], 2);
    enc.set_input_array(gathered, 3);
    enc.set_input_array(draft_tokens, 4);
    enc.set_bytes(world, 5);
    enc.set_bytes(m_rows, 6);
    enc.set_bytes(vocab_size_, 7);
    enc.dispatch_threadgroups(
        MTL::Size::Make(m_rows, 1, 1), MTL::Size::Make(32, 1, 1));
  }

  const char* name() const override {
    return "DSV41StochVerifyMergeUnfiltered";
  }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs =
        dynamic_cast<const DSV41StochVerifyMergeUnfilteredPrimitive*>(&other);
    return rhs && rhs->vocab_size_ == vocab_size_;
  }

 private:
  int vocab_size_;
};

class DSV41StochVerifyShardTopkPacketPrimitive : public Primitive {
 public:
  DSV41StochVerifyShardTopkPacketPrimitive(
      Stream stream,
      std::string dtype_suffix,
      int vocab_offset,
      int vocab_size)
      : Primitive(stream),
        dtype_suffix_(std::move(dtype_suffix)),
        vocab_offset_(vocab_offset),
        vocab_size_(vocab_size) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error(
        "dsv41_stoch_verify_shard_topk_packet only supports GPU");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    array& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));
    const array& local_logits = inputs[0];
    const array& draft_tokens = inputs[1];
    const array& temperatures = inputs[2];
    const int m_rows = static_cast<int>(local_logits.shape(0));
    const int v_local = static_cast<int>(local_logits.shape(1));
    if (m_rows == 0 || v_local == 0) {
      return;
    }

    auto s = stream();
    auto& d = metal::device(s.device);
    auto* lib = d.get_library("paged_mla_kern");
    const std::string kname =
        "dsv41_stoch_verify_shard_topk_packet_" + dtype_suffix_;
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(local_logits, 1);
    enc.set_input_array(draft_tokens, 2);
    enc.set_input_array(temperatures, 3);
    enc.set_bytes(v_local, 4);
    enc.set_bytes(vocab_offset_, 5);
    enc.set_bytes(vocab_size_, 6);
    enc.dispatch_threadgroups(
        MTL::Size::Make(16, m_rows, 1), MTL::Size::Make(256, 1, 1));
  }

  const char* name() const override {
    return "DSV41StochVerifyShardTopkPacket";
  }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs =
        dynamic_cast<const DSV41StochVerifyShardTopkPacketPrimitive*>(&other);
    return rhs && rhs->dtype_suffix_ == dtype_suffix_ &&
        rhs->vocab_offset_ == vocab_offset_ &&
        rhs->vocab_size_ == vocab_size_;
  }

 private:
  std::string dtype_suffix_;
  int vocab_offset_;
  int vocab_size_;
};

class DSV41StochVerifyMergeTp2Primitive : public Primitive {
 public:
  DSV41StochVerifyMergeTp2Primitive(
      Stream stream, int vocab_size, uint32_t seed_lo, uint32_t seed_hi)
      : Primitive(stream),
        vocab_size_(vocab_size),
        seed_lo_(seed_lo),
        seed_hi_(seed_hi) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("dsv41_stoch_verify_merge_tp2 only supports GPU");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    for (auto& o : outputs) {
      o.set_data(allocator::malloc(o.nbytes()));
    }
    const array& gathered = inputs[0];
    const array& draft_tokens = inputs[1];
    const array& top_k = inputs[2];
    const array& top_p = inputs[3];
    const array& min_p = inputs[4];
    const int m_rows = static_cast<int>(gathered.shape(1));
    if (m_rows == 0) {
      return;
    }

    auto s = stream();
    auto& d = metal::device(s.device);
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(
        "dsv41_stoch_verify_merge_tp2", lib, "dsv41_stoch_verify_merge_tp2", {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(outputs[0], 0);
    enc.set_output_array(outputs[1], 1);
    enc.set_output_array(outputs[2], 2);
    enc.set_output_array(outputs[3], 3);
    enc.set_input_array(gathered, 4);
    enc.set_input_array(draft_tokens, 5);
    enc.set_input_array(top_k, 6);
    enc.set_input_array(top_p, 7);
    enc.set_input_array(min_p, 8);
    enc.set_bytes(m_rows, 9);
    enc.set_bytes(vocab_size_, 10);
    enc.set_bytes(seed_lo_, 11);
    enc.set_bytes(seed_hi_, 12);
    enc.dispatch_threadgroups(
        MTL::Size::Make(m_rows, 1, 1), MTL::Size::Make(256, 1, 1));
  }

  const char* name() const override { return "DSV41StochVerifyMergeTp2"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41StochVerifyMergeTp2Primitive*>(&other);
    return rhs && rhs->vocab_size_ == vocab_size_ &&
        rhs->seed_lo_ == seed_lo_ && rhs->seed_hi_ == seed_hi_;
  }

 private:
  int vocab_size_;
  uint32_t seed_lo_;
  uint32_t seed_hi_;
};

class DSV41Mxfp8GroupedProjPrimitive : public Primitive {
 public:
  DSV41Mxfp8GroupedProjPrimitive(Stream stream, int bm, int split_k, bool use_nax)
      : Primitive(stream), bm_(bm), split_k_(split_k), use_nax_(use_nax) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("dsv41_mxfp8_grouped_proj only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    array& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));
    const array& x = inputs[0];
    const array& w = inputs[1];
    const array& scales = inputs[2];
    const int g = static_cast<int>(x.shape(0));
    const int t_toks = static_cast<int>(x.shape(1));
    const int k_dim = static_cast<int>(x.shape(2));
    const int n_dim = static_cast<int>(w.shape(1));
    if (t_toks == 0 || g == 0 || n_dim == 0) {
      return;
    }

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string t_suffix = dsv41_kernel_suffix(x.dtype());
    auto& enc = metal::get_command_encoder(s);

    if (use_nax_) {
      const std::string nax_name = "dsv41_mxfp8_grouped_proj_nax_" + t_suffix;
      auto* nax_lib = d.get_library("paged_attention_nax_kern");
      auto* k_nax = d.get_kernel(nax_name, nax_lib, nax_name, {});
      enc.set_compute_pipeline_state(k_nax);
      enc.set_output_array(out, 0);
      enc.set_input_array(x, 1);
      enc.set_input_array(w, 2);
      enc.set_input_array(scales, 3);
      enc.set_bytes(g, 4);
      enc.set_bytes(t_toks, 5);
      enc.set_bytes(n_dim, 6);
      enc.set_bytes(k_dim, 7);
      enc.dispatch_threadgroups(
          MTL::Size::Make(n_dim / 32, g, (t_toks + 15) / 16),
          MTL::Size::Make(128, 1, 1));
      return;
    }

    const std::string part_name =
        "dsv41_mxfp8_grouped_proj_part_" + t_suffix + "_bm" + std::to_string(bm_);
    const std::string red_name = "dsv41_mxfp8_grouped_proj_reduce_" + t_suffix;
    auto* lib = d.get_library("paged_mla_kern");
    auto* k_part = d.get_kernel(part_name, lib, part_name, {});
    auto* k_red = d.get_kernel(red_name, lib, red_name, {});

    array part = make_dsv41_temp(enc, {split_k_, t_toks, g * n_dim}, float32);

    const int threads = (bm_ / 8) * 2 * 32;
    const int tz = split_k_ * ((t_toks + bm_ - 1) / bm_);
    enc.set_compute_pipeline_state(k_part);
    enc.set_output_array(part, 0);
    enc.set_input_array(x, 1);
    enc.set_input_array(w, 2);
    enc.set_input_array(scales, 3);
    enc.set_bytes(g, 4);
    enc.set_bytes(t_toks, 5);
    enc.set_bytes(n_dim, 6);
    enc.set_bytes(k_dim, 7);
    enc.set_bytes(split_k_, 8);
    enc.dispatch_threadgroups(
        MTL::Size::Make(n_dim / 32, g, tz),
        MTL::Size::Make(threads, 1, 1));

    const int total_elems = t_toks * g * n_dim;
    const int total4 = total_elems / 4;
    enc.set_compute_pipeline_state(k_red);
    enc.set_output_array(out, 0);
    enc.set_input_array(part, 1);
    enc.set_bytes(total_elems, 2);
    enc.set_bytes(split_k_, 3);
    enc.dispatch_threadgroups(
        MTL::Size::Make((total4 + 255) / 256, 1, 1),
        MTL::Size::Make(256, 1, 1));
  }

  const char* name() const override { return "DSV41Mxfp8GroupedProj"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41Mxfp8GroupedProjPrimitive*>(&other);
    return rhs && rhs->bm_ == bm_ && rhs->split_k_ == split_k_ &&
        rhs->use_nax_ == use_nax_;
  }

 private:
  int bm_;
  int split_k_;
  bool use_nax_;
};

class DSV41Mxfp8QmvNaxPrimitive : public Primitive {
 public:
  DSV41Mxfp8QmvNaxPrimitive(Stream stream, int wk, bool exact)
      : Primitive(stream), wk_(wk), exact_(exact) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("dsv41_mxfp8_qmv only supports GPU");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    array& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));
    const array& x = inputs[0];
    const array& w = inputs[1];
    const array& scales = inputs[2];
    const int k_dim = static_cast<int>(x.shape(-1));
    const int n_dim = static_cast<int>(w.shape(0));
    const int m_rows = static_cast<int>(x.size() / static_cast<size_t>(k_dim));
    if (m_rows == 0 || n_dim == 0) {
      return;
    }

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname =
        std::string(
            exact_ ? "dsv41_mxfp8_qmv_exact_nax_wk" : "dsv41_mxfp8_qmv_nax_wk") +
        std::to_string(wk_) + "_" + dsv41_kernel_suffix(x.dtype());
    auto* lib = d.get_library("paged_attention_nax_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(x, 1);
    enc.set_input_array(w, 2);
    enc.set_input_array(scales, 3);
    enc.set_bytes(m_rows, 4);
    enc.set_bytes(n_dim, 5);
    enc.set_bytes(k_dim, 6);
    enc.dispatch_threadgroups(
        MTL::Size::Make(n_dim / 32, (m_rows + 15) / 16, 1),
        MTL::Size::Make(wk_ * 32, 1, 1));
  }

  const char* name() const override { return "DSV41Mxfp8QmvNax"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41Mxfp8QmvNaxPrimitive*>(&other);
    return rhs && rhs->wk_ == wk_ && rhs->exact_ == exact_;
  }

 private:
  int wk_;
  bool exact_;
};

class DSV41Mxfp8SwigluQmvNaxPrimitive : public Primitive {
 public:
  DSV41Mxfp8SwigluQmvNaxPrimitive(Stream stream, float limit, int wk, bool exact)
      : Primitive(stream), limit_(limit), wk_(wk), exact_(exact) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("dsv41_mxfp8_swiglu_qmv only supports GPU");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    array& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));
    const array& x = inputs[0];
    const array& w = inputs[1];
    const array& scales = inputs[2];
    const int m_rows = static_cast<int>(x.shape(0));
    const int k_dim = static_cast<int>(x.shape(1));
    const int h_dim = static_cast<int>(w.shape(0) / 2);
    if (m_rows == 0 || h_dim == 0) {
      return;
    }

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname = exact_
        ? ("dsv41_mxfp8_swiglu_qmv_exact_nax_wk" + std::to_string(wk_) + "_" +
           dsv41_kernel_suffix(x.dtype()))
        : ("dsv41_mxfp8_swiglu_qmv_nax_" + dsv41_kernel_suffix(x.dtype()));
    auto* lib = d.get_library("paged_attention_nax_kern");
    auto* kernel = d.get_kernel(kname, lib, kname, {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(x, 1);
    enc.set_input_array(w, 2);
    enc.set_input_array(scales, 3);
    enc.set_bytes(m_rows, 4);
    enc.set_bytes(h_dim, 5);
    enc.set_bytes(k_dim, 6);
    enc.set_bytes(limit_, 7);
    const int tg_threads = exact_ ? (wk_ * 32) : 256;
    enc.dispatch_threadgroups(
        MTL::Size::Make(h_dim / 16, (m_rows + 15) / 16, 1),
        MTL::Size::Make(tg_threads, 1, 1));
  }

  const char* name() const override { return "DSV41Mxfp8SwigluQmvNax"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41Mxfp8SwigluQmvNaxPrimitive*>(&other);
    return rhs && rhs->limit_ == limit_ && rhs->wk_ == wk_ &&
        rhs->exact_ == exact_;
  }

 private:
  float limit_;
  int wk_;
  bool exact_;
};

}  // namespace

array dsv41_write_window_cache_fn(
    const array& kv, const array& window_cache, const array& slot_mapping) {
  if (kv.ndim() != 2 || kv.shape(1) != 512) {
    throw std::invalid_argument("dsv41_write_window_cache: kv must be [T, 512]");
  }
  dsv41_kernel_suffix(kv.dtype());
  check_cache_row_contiguous(window_cache, "dsv41_write_window_cache");
  if (window_cache.shape(2) != 528) {
    throw std::invalid_argument(
        "dsv41_write_window_cache: window_cache inner width must be 528 bytes");
  }
  if (slot_mapping.ndim() != 1 || slot_mapping.dtype() != int32 ||
      slot_mapping.shape(0) != kv.shape(0)) {
    throw std::invalid_argument(
        "dsv41_write_window_cache: slot_mapping must be 1-D int32 matching T");
  }
  auto prim = std::make_shared<DSV41WriteWindowCachePrimitive>(
      default_stream(Device::gpu));
  return array(
      window_cache.shape(),
      window_cache.dtype(),
      std::move(prim),
      {window_cache, contiguous(kv), contiguous(slot_mapping)});
}

array dsv41_write_full_cache_fn(
    const array& compress_kv,
    const array& index_k,
    const array& full_cache,
    const array& entry_slots) {
  if (compress_kv.ndim() != 2 || compress_kv.shape(1) != 512 ||
      index_k.ndim() != 2 || index_k.shape(1) != 128 ||
      compress_kv.shape(0) != index_k.shape(0)) {
    throw std::invalid_argument(
        "dsv41_write_full_cache: expected compress_kv [M, 512] and index_k [M, 128]");
  }
  if (compress_kv.dtype() != index_k.dtype()) {
    throw std::invalid_argument(
        "dsv41_write_full_cache: compress_kv and index_k dtypes must match");
  }
  dsv41_kernel_suffix(compress_kv.dtype(), true);
  check_cache_row_contiguous(full_cache, "dsv41_write_full_cache");
  const int64_t bytes_per_block = full_cache.shape(1) * full_cache.shape(2);
  if (bytes_per_block <= 0 || bytes_per_block % 356 != 0) {
    throw std::invalid_argument(
        "dsv41_write_full_cache: full_cache block byte size must be a positive multiple of 356");
  }
  if (entry_slots.ndim() != 1 || entry_slots.dtype() != int32 ||
      entry_slots.shape(0) != compress_kv.shape(0)) {
    throw std::invalid_argument(
        "dsv41_write_full_cache: entry_slots must be 1-D int32 matching M");
  }
  const int entries_per_block = static_cast<int>(bytes_per_block / 356);
  auto prim = std::make_shared<DSV41WriteFullCachePrimitive>(
      default_stream(Device::gpu), entries_per_block);
  return array(
      full_cache.shape(),
      full_cache.dtype(),
      std::move(prim),
      {full_cache, contiguous(compress_kv), contiguous(index_k),
       contiguous(entry_slots)});
}

array dsv41_paged_indexer_scores_fn(
    const array& q,
    const array& weights,
    const array& full_cache,
    const array& block_tables,
    const array& req_ids_per_tok,
    const array& query_pos,
    int ratio,
    int max_entries) {
  if (q.ndim() != 3 || q.shape(1) != 32 || q.shape(2) != 128) {
    throw std::invalid_argument(
        "dsv41_paged_indexer_scores: q must be [T, 32, 128]");
  }
  dsv41_kernel_suffix(q.dtype());
  const int64_t t = q.shape(0);
  if (weights.ndim() != 2 || weights.dtype() != float32 ||
      weights.shape(0) != t || weights.shape(1) != 32) {
    throw std::invalid_argument(
        "dsv41_paged_indexer_scores: weights must be [T, 32] float32");
  }
  check_cache_row_contiguous(full_cache, "dsv41_paged_indexer_scores");
  const int64_t bytes_per_block = full_cache.shape(1) * full_cache.shape(2);
  if (bytes_per_block <= 0 || bytes_per_block % 356 != 0) {
    throw std::invalid_argument(
        "dsv41_paged_indexer_scores: full_cache block byte size must be a positive multiple of 356");
  }
  if (block_tables.ndim() != 2 || block_tables.dtype() != int32 ||
      req_ids_per_tok.ndim() != 1 || req_ids_per_tok.dtype() != int32 ||
      req_ids_per_tok.shape(0) != t ||
      query_pos.ndim() != 1 || query_pos.dtype() != int32 ||
      query_pos.shape(0) != t) {
    throw std::invalid_argument(
        "dsv41_paged_indexer_scores: invalid metadata tensor shapes/dtypes");
  }
  if (max_entries <= 0 || t == 0) {
    return zeros({static_cast<int>(t), std::max(0, max_entries)}, float32);
  }
  const int entries_per_block = static_cast<int>(bytes_per_block / 356);
  auto prim = std::make_shared<DSV41PagedIndexerScoresPrimitive>(
      default_stream(Device::gpu), ratio, entries_per_block, max_entries);
  return array(
      {static_cast<int>(t), max_entries},
      float32,
      std::move(prim),
      {contiguous(q), contiguous(weights), full_cache, contiguous(block_tables),
       contiguous(req_ids_per_tok), contiguous(query_pos)});
}

array dsv41_paged_sparse_mla_fn(
    const array& q,
    const array& sinks,
    const array& window_cache,
    const array& win_block_tables,
    const array& req_ids_per_tok,
    const array& query_pos,
    int sliding_window,
    float scale,
    const array* full_cache,
    const array* full_block_tables,
    const array* topk_indices,
    int heads_per_tg,
    const array* rope_freqs,
    float rope_scale,
    float rope_inv_mscale,
    const array* replay_starts,
    int out_groups) {
  if (q.ndim() != 3 || q.shape(2) != 512) {
    throw std::invalid_argument(
        "dsv41_paged_sparse_mla: q must be [T, num_heads, 512]");
  }
  dsv41_kernel_suffix(q.dtype());
  const int t = static_cast<int>(q.shape(0));
  const int num_heads = static_cast<int>(q.shape(1));
  if (out_groups < 0 || (out_groups > 0 && (num_heads % out_groups) != 0)) {
    throw std::invalid_argument(
        "dsv41_paged_sparse_mla: out_groups must be 0 or divide num_heads");
  }
  if (sinks.ndim() != 1 || sinks.dtype() != float32 || sinks.shape(0) != num_heads) {
    throw std::invalid_argument(
        "dsv41_paged_sparse_mla: sinks must be [num_heads] float32");
  }
  check_cache_row_contiguous(window_cache, "dsv41_paged_sparse_mla(window)");
  if (window_cache.shape(2) != 528) {
    throw std::invalid_argument(
        "dsv41_paged_sparse_mla: window_cache inner width must be 528");
  }
  if (win_block_tables.ndim() != 2 || win_block_tables.dtype() != int32 ||
      req_ids_per_tok.ndim() != 1 || req_ids_per_tok.dtype() != int32 ||
      req_ids_per_tok.shape(0) != t ||
      query_pos.ndim() != 1 || query_pos.dtype() != int32 ||
      query_pos.shape(0) != t) {
    throw std::invalid_argument(
        "dsv41_paged_sparse_mla: invalid window/step metadata shapes");
  }

  const bool has_full = full_cache != nullptr && full_block_tables != nullptr &&
      topk_indices != nullptr && topk_indices->shape(1) > 0;
  int full_entries_per_block = 1;
  if (has_full) {
    check_cache_row_contiguous(*full_cache, "dsv41_paged_sparse_mla(full)");
    const int64_t bytes_per_block = full_cache->shape(1) * full_cache->shape(2);
    if (bytes_per_block <= 0 || bytes_per_block % 356 != 0) {
      throw std::invalid_argument(
          "dsv41_paged_sparse_mla: full_cache block size must be a multiple of 356");
    }
    full_entries_per_block = static_cast<int>(bytes_per_block / 356);
    if (full_block_tables->ndim() != 2 || full_block_tables->dtype() != int32 ||
        topk_indices->ndim() != 2 || topk_indices->dtype() != int32 ||
        topk_indices->shape(0) != t) {
      throw std::invalid_argument(
          "dsv41_paged_sparse_mla: invalid full_block_tables / topk_indices");
    }
  }

  const bool has_rope_inv = rope_freqs != nullptr;
  if (has_rope_inv) {
    if (rope_freqs->ndim() != 1 || rope_freqs->dtype() != float32 ||
        rope_freqs->shape(0) != 32) {
      throw std::invalid_argument(
          "dsv41_paged_sparse_mla: rope_freqs must be [32] float32");
    }
  }

  if (heads_per_tg <= 0) {
    heads_per_tg = (t > 2 && num_heads % 2 == 0) ? 2 : 1;
  }
  if ((heads_per_tg != 1 && heads_per_tg != 2 && heads_per_tg != 4) ||
      num_heads % heads_per_tg != 0) {
    throw std::invalid_argument(
        "dsv41_paged_sparse_mla: heads_per_tg must divide num_heads and be in {1, 2, 4}");
  }

  const bool has_replay_starts = replay_starts != nullptr;
  if (has_replay_starts) {
    if (replay_starts->ndim() != 1 || replay_starts->dtype() != int32 ||
        replay_starts->shape(0) < 1) {
      throw std::invalid_argument(
          "dsv41_paged_sparse_mla: replay_starts must be [B] int32");
    }
  }

  std::vector<array> prim_inputs = {
      contiguous_if_needed(q),
      contiguous_if_needed(sinks),
      window_cache,
      contiguous_if_needed(win_block_tables),
      contiguous_if_needed(req_ids_per_tok),
      contiguous_if_needed(query_pos),
  };
  if (has_full) {
    prim_inputs.push_back(*full_cache);
    prim_inputs.push_back(contiguous_if_needed(*full_block_tables));
    prim_inputs.push_back(contiguous_if_needed(*topk_indices));
  }
  if (has_rope_inv) {
    prim_inputs.push_back(contiguous_if_needed(*rope_freqs));
  }
  if (has_replay_starts) {
    prim_inputs.push_back(contiguous_if_needed(*replay_starts));
  }
  auto prim = std::make_shared<DSV41PagedSparseMLAPrimitive>(
      default_stream(Device::gpu),
      sliding_window,
      full_entries_per_block,
      scale,
      has_full,
      heads_per_tg,
      has_rope_inv,
      rope_scale,
      rope_inv_mscale,
      has_replay_starts,
      out_groups);
  Shape out_shape = (out_groups > 0)
      ? Shape{out_groups, t, (num_heads / out_groups) * 512}
      : q.shape();
  return array(
      std::move(out_shape),
      q.dtype(),
      std::move(prim),
      std::move(prim_inputs));
}

array dsv41_paged_mtp_draft_mla_fn(
    const array& q,
    const array& draft_kv,
    const array& sinks,
    const array& window_cache,
    const array& win_block_tables,
    const array& context_lens,
    int k_draft,
    int sliding_window,
    float scale,
    int heads_per_tg,
    const array* rope_freqs,
    float rope_scale,
    float rope_inv_mscale,
    const array* replay_starts,
    int out_groups) {
  if (q.ndim() != 3 || q.shape(2) != 512) {
    throw std::invalid_argument(
        "dsv41_paged_mtp_draft_mla: q must be [B * K, num_heads, 512]");
  }
  dsv41_kernel_suffix(q.dtype());
  const int t = static_cast<int>(q.shape(0));
  const int num_heads = static_cast<int>(q.shape(1));
  if (out_groups < 0 || (out_groups > 0 && (num_heads % out_groups) != 0)) {
    throw std::invalid_argument(
        "dsv41_paged_mtp_draft_mla: out_groups must be 0 or divide num_heads");
  }
  if (k_draft <= 0 || (t > 0 && t % k_draft != 0)) {
    throw std::invalid_argument(
        "dsv41_paged_mtp_draft_mla: q.shape(0) must be a multiple of k_draft > 0");
  }
  const int batch_size = context_lens.ndim() == 1 ? static_cast<int>(context_lens.shape(0)) : -1;
  if (batch_size < 0 || t != batch_size * k_draft ||
      draft_kv.ndim() != 2 || draft_kv.dtype() != q.dtype() ||
      draft_kv.shape(0) != t || draft_kv.shape(1) != 512 ||
      sinks.ndim() != 1 || sinks.dtype() != float32 || sinks.shape(0) != num_heads) {
    throw std::invalid_argument(
        "dsv41_paged_mtp_draft_mla: invalid q, draft_kv, sinks, or context_lens shape/dtype");
  }
  check_cache_row_contiguous(window_cache, "dsv41_paged_mtp_draft_mla(window)");
  if (window_cache.shape(2) != 528 ||
      win_block_tables.ndim() != 2 || win_block_tables.dtype() != int32 ||
      win_block_tables.shape(0) < batch_size || context_lens.dtype() != int32) {
    throw std::invalid_argument(
        "dsv41_paged_mtp_draft_mla: invalid window_cache, win_block_tables, or context_lens");
  }
  const bool has_rope_inv = rope_freqs != nullptr;
  if (has_rope_inv && (rope_freqs->ndim() != 1 || rope_freqs->dtype() != float32 ||
                       rope_freqs->shape(0) != 32)) {
    throw std::invalid_argument(
        "dsv41_paged_mtp_draft_mla: rope_freqs must be [32] float32");
  }
  const bool has_replay_starts = replay_starts != nullptr;
  if (has_replay_starts && (replay_starts->ndim() != 1 || replay_starts->dtype() != int32 ||
                            replay_starts->shape(0) < batch_size)) {
    throw std::invalid_argument(
        "dsv41_paged_mtp_draft_mla: replay_starts must be [B] int32");
  }
  if (heads_per_tg <= 0) {
    heads_per_tg = (t > 8 && num_heads % 2 == 0) ? 2 : 1;
  }
  if ((heads_per_tg != 1 && heads_per_tg != 2 && heads_per_tg != 4) ||
      num_heads % heads_per_tg != 0) {
    throw std::invalid_argument(
        "dsv41_paged_mtp_draft_mla: heads_per_tg must divide num_heads and be in {1, 2, 4}");
  }
  std::vector<array> prim_inputs = {
      contiguous_if_needed(q),
      contiguous_if_needed(draft_kv),
      contiguous_if_needed(sinks),
      window_cache,
      contiguous_if_needed(win_block_tables),
      contiguous_if_needed(context_lens),
  };
  if (has_rope_inv) {
    prim_inputs.push_back(contiguous_if_needed(*rope_freqs));
  }
  if (has_replay_starts) {
    prim_inputs.push_back(contiguous_if_needed(*replay_starts));
  }
  auto prim = std::make_shared<DSV41PagedMTPDraftMLAPrimitive>(
      default_stream(Device::gpu),
      k_draft,
      sliding_window,
      scale,
      heads_per_tg,
      has_rope_inv,
      rope_scale,
      rope_inv_mscale,
      has_replay_starts,
      out_groups);
  Shape out_shape = (out_groups > 0)
      ? Shape{out_groups, t, (num_heads / out_groups) * 512}
      : q.shape();
  return array(
      std::move(out_shape),
      q.dtype(),
      std::move(prim),
      std::move(prim_inputs));
}

array dsv41_paged_rope_fn(
    const array& x,
    const array& query_pos,
    const array& freqs,
    float scale,
    float mscale,
    bool inverse) {
  if (x.ndim() != 2 && x.ndim() != 3) {
    throw std::invalid_argument(
        "dsv41_paged_rope: x must be [T, D] or [T, H, D]");
  }
  dsv41_kernel_suffix(x.dtype(), true);
  const int t = static_cast<int>(x.shape(0));
  const int head_dim = static_cast<int>(x.shape(-1));
  if (head_dim < 64 || (head_dim % 2) != 0) {
    throw std::invalid_argument(
        "dsv41_paged_rope: trailing head_dim must be even and >= 64");
  }
  if (query_pos.ndim() != 1 || query_pos.dtype() != int32 ||
      query_pos.shape(0) != t) {
    throw std::invalid_argument(
        "dsv41_paged_rope: query_pos must be 1-D int32 matching T");
  }
  if (freqs.ndim() != 1 || freqs.dtype() != float32 || freqs.shape(0) != 32) {
    throw std::invalid_argument(
        "dsv41_paged_rope: freqs must be [32] float32");
  }
  if (t == 0) {
    return x;
  }
  auto prim = std::make_shared<DSV41PagedRopePrimitive>(
      default_stream(Device::gpu), scale, mscale, inverse);
  return array(
      x.shape(),
      x.dtype(),
      std::move(prim),
      {contiguous_if_needed(x), contiguous_if_needed(query_pos),
       contiguous_if_needed(freqs)});
}

array dsv41_kv_norm_rope_write_window_fn(
    const array& kv_raw,
    const array& norm_weight,
    const array& window_cache,
    const array& slot_mapping,
    const array& query_pos,
    const array& freqs,
    float eps,
    float rope_scale,
    float mscale) {
  if (kv_raw.ndim() != 2 || kv_raw.shape(1) != 512) {
    throw std::invalid_argument(
        "dsv41_kv_norm_rope_write_window: kv_raw must be [T, 512]");
  }
  dsv41_kernel_suffix(kv_raw.dtype());
  if (norm_weight.ndim() != 1 || norm_weight.shape(0) != 512) {
    throw std::invalid_argument(
        "dsv41_kv_norm_rope_write_window: norm_weight must be [512]");
  }
  check_cache_row_contiguous(window_cache, "dsv41_kv_norm_rope_write_window");
  if (window_cache.shape(2) != 528) {
    throw std::invalid_argument(
        "dsv41_kv_norm_rope_write_window: window_cache inner width must be 528 bytes");
  }
  const int t = static_cast<int>(kv_raw.shape(0));
  if (slot_mapping.ndim() != 1 || slot_mapping.dtype() != int32 ||
      slot_mapping.shape(0) != t ||
      query_pos.ndim() != 1 || query_pos.dtype() != int32 ||
      query_pos.shape(0) != t) {
    throw std::invalid_argument(
        "dsv41_kv_norm_rope_write_window: slot_mapping and query_pos must be 1-D int32 matching T");
  }
  if (freqs.ndim() != 1 || freqs.dtype() != float32 || freqs.shape(0) != 32) {
    throw std::invalid_argument(
        "dsv41_kv_norm_rope_write_window: freqs must be [32] float32");
  }
  const array nw = (norm_weight.dtype() == kv_raw.dtype())
      ? contiguous_if_needed(norm_weight)
      : contiguous_if_needed(astype(norm_weight, kv_raw.dtype(), default_stream(Device::gpu)));
  auto prim = std::make_shared<DSV41KvNormRopeWriteWindowPrimitive>(
      default_stream(Device::gpu), eps, rope_scale, mscale);
  return array(
      window_cache.shape(),
      window_cache.dtype(),
      std::move(prim),
      {window_cache, kv_raw, nw,
       contiguous_if_needed(slot_mapping), contiguous_if_needed(query_pos),
       contiguous_if_needed(freqs)});
}

array dsv41_kv_norm_rope_fake_fp8_fn(
    const array& kv_raw,
    const array& norm_weight,
    const array& query_pos,
    const array& freqs,
    float eps,
    float rope_scale,
    float mscale) {
  if (kv_raw.ndim() != 2 || kv_raw.shape(1) != 512) {
    throw std::invalid_argument(
        "dsv41_kv_norm_rope_fake_fp8: kv_raw must be [T, 512]");
  }
  dsv41_kernel_suffix(kv_raw.dtype());
  if (norm_weight.ndim() != 1 || norm_weight.shape(0) != 512) {
    throw std::invalid_argument(
        "dsv41_kv_norm_rope_fake_fp8: norm_weight must be [512]");
  }
  const int t = static_cast<int>(kv_raw.shape(0));
  if (query_pos.ndim() != 1 || query_pos.dtype() != int32 ||
      query_pos.shape(0) != t) {
    throw std::invalid_argument(
        "dsv41_kv_norm_rope_fake_fp8: query_pos must be 1-D int32 matching T");
  }
  if (freqs.ndim() != 1 || freqs.dtype() != float32 || freqs.shape(0) != 32) {
    throw std::invalid_argument(
        "dsv41_kv_norm_rope_fake_fp8: freqs must be [32] float32");
  }
  const array nw = (norm_weight.dtype() == kv_raw.dtype())
      ? contiguous_if_needed(norm_weight)
      : contiguous_if_needed(
            astype(norm_weight, kv_raw.dtype(), default_stream(Device::gpu)));
  auto prim = std::make_shared<DSV41KvNormRopeFakeFp8Primitive>(
      default_stream(Device::gpu), eps, rope_scale, mscale);
  return array(
      kv_raw.shape(),
      kv_raw.dtype(),
      std::move(prim),
      {kv_raw, nw, contiguous_if_needed(query_pos), contiguous_if_needed(freqs)});
}

std::tuple<array, array, array> dsv41_moe_group_routes_fn(
    const array& inds, int num_experts) {
  if (inds.ndim() != 2 || (inds.dtype() != uint32 && inds.dtype() != int32)) {
    throw std::invalid_argument(
        "dsv41_moe_group_routes: inds must be 2-D [T, top_k] uint32 or int32");
  }
  if (num_experts <= 0 || num_experts > 512) {
    throw std::invalid_argument(
        "dsv41_moe_group_routes: num_experts must be in 1..512");
  }
  const int p = static_cast<int>(inds.shape(0) * inds.shape(1));
  if (p > 512) {
    throw std::invalid_argument(
        "dsv41_moe_group_routes: total routes T * top_k must be <= 512");
  }
  if (p == 0) {
    return {zeros({0}, int32), zeros({0}, int32), zeros({0}, int32)};
  }
  auto s = default_stream(Device::gpu);
  const array inds_u32 = (inds.dtype() == uint32)
      ? contiguous_if_needed(inds)
      : contiguous_if_needed(astype(inds, uint32, s));
  auto prim = std::make_shared<DSV41MoeGroupRoutesPrimitive>(s, p, num_experts);
  auto outputs = array::make_arrays(
      {Shape{p}, Shape{p * 4}, Shape{p}},
      {int32, int32, int32},
      std::move(prim),
      {inds_u32});
  return {outputs[0], outputs[1], outputs[2]};
}

std::tuple<array, array, array, array> dsv41_moe_group_routes_indirect_fn(
    const array& inds, int num_experts, int gu_tiles_x, int dn_tiles_x,
    int nax_gu_tiles_x, int nax_dn_tiles_x, int nax_min_routes) {
  if (inds.ndim() != 2 || (inds.dtype() != uint32 && inds.dtype() != int32)) {
    throw std::invalid_argument(
        "dsv41_moe_group_routes_indirect: inds must be 2-D [T, top_k] uint32 or int32");
  }
  if (num_experts <= 0 || num_experts > 512) {
    throw std::invalid_argument(
        "dsv41_moe_group_routes_indirect: num_experts must be in 1..512");
  }
  if (gu_tiles_x < 0 || dn_tiles_x < 0 || nax_gu_tiles_x < 0 ||
      nax_dn_tiles_x < 0) {
    throw std::invalid_argument(
        "dsv41_moe_group_routes_indirect: tile counts must be non-negative");
  }
  const bool nax_on = (nax_gu_tiles_x > 0) && (nax_dn_tiles_x > 0);
  const int indirect_len = nax_on ? 12 : 6;
  const int p = static_cast<int>(inds.shape(0) * inds.shape(1));
  if (p > 512) {
    throw std::invalid_argument(
        "dsv41_moe_group_routes_indirect: total routes T * top_k must be <= 512");
  }
  if (p == 0) {
    if (nax_on) {
      uint32_t init[12] = {
          static_cast<uint32_t>(gu_tiles_x), 0u, 1u,
          static_cast<uint32_t>(dn_tiles_x), 0u, 1u,
          static_cast<uint32_t>(nax_gu_tiles_x), 0u, 1u,
          static_cast<uint32_t>(nax_dn_tiles_x), 0u, 1u};
      return {
          zeros({0}, int32),
          zeros({0}, int32),
          zeros({0}, int32),
          array(init, {12}, uint32)};
    }
    uint32_t init[6] = {
        static_cast<uint32_t>(gu_tiles_x), 0u, 1u,
        static_cast<uint32_t>(dn_tiles_x), 0u, 1u};
    return {
        zeros({0}, int32),
        zeros({0}, int32),
        zeros({0}, int32),
        array(init, {6}, uint32)};
  }
  auto s = default_stream(Device::gpu);
  const array inds_u32 = (inds.dtype() == uint32)
      ? contiguous_if_needed(inds)
      : contiguous_if_needed(astype(inds, uint32, s));
  auto prim = std::make_shared<DSV41MoeGroupRoutesPrimitive>(
      s, p, num_experts, true, gu_tiles_x, dn_tiles_x,
      nax_gu_tiles_x, nax_dn_tiles_x, nax_min_routes);
  auto outputs = array::make_arrays(
      {Shape{p}, Shape{p * 4}, Shape{p}, Shape{indirect_len}},
      {int32, int32, int32, uint32},
      std::move(prim),
      {inds_u32});
  return {outputs[0], outputs[1], outputs[2], outputs[3]};
}

array dsv41_mxfp4_moe_gate_up_swiglu_fn(
    const array& x,
    const array& gate_w,
    const array& gate_s,
    const array& up_w,
    const array& up_s,
    const array& chunk_expert,
    const array& chunk_pairs,
    int top_k,
    float limit,
    const array* indirect_args) {
  if (x.ndim() != 2 || x.shape(1) <= 0 || (x.shape(1) % 32) != 0) {
    throw std::invalid_argument(
        "dsv41_mxfp4_moe_gate_up_swiglu: x must be [T, K] with K > 0 and K % 32 == 0");
  }
  dsv41_kernel_suffix(x.dtype(), true);
  const int k = static_cast<int>(x.shape(1));
  const int num_experts = static_cast<int>(gate_w.shape(0));
  const int n = static_cast<int>(gate_w.shape(1));
  if (gate_w.ndim() != 3 || gate_w.dtype() != uint32 ||
      gate_w.shape(2) != k / 8 ||
      gate_s.ndim() != 3 || gate_s.dtype() != uint8 ||
      gate_s.shape(0) != num_experts || gate_s.shape(1) != n ||
      gate_s.shape(2) != k / 32 ||
      up_w.shape() != gate_w.shape() || up_w.dtype() != uint32 ||
      up_s.shape() != gate_s.shape() || up_s.dtype() != uint8) {
    throw std::invalid_argument(
        "dsv41_mxfp4_moe_gate_up_swiglu: weight/scale shapes or dtypes mismatch");
  }
  const int p = static_cast<int>(chunk_expert.shape(0));
  if (chunk_expert.ndim() != 1 || chunk_expert.dtype() != int32 ||
      chunk_pairs.ndim() != 1 || chunk_pairs.dtype() != int32 ||
      chunk_pairs.shape(0) != p * 4 || top_k <= 0) {
    throw std::invalid_argument(
        "dsv41_mxfp4_moe_gate_up_swiglu: invalid routing metadata");
  }
  const bool has_indirect = indirect_args != nullptr;
  if (has_indirect &&
      (indirect_args->ndim() != 1 || indirect_args->dtype() != uint32 ||
       indirect_args->shape(0) < 3)) {
    throw std::invalid_argument(
        "dsv41_mxfp4_moe_gate_up_swiglu: indirect_args must be uint32[>=3]");
  }
  if (p == 0 || x.shape(0) == 0 || n == 0) {
    return zeros({p, n}, x.dtype());
  }
  std::vector<array> prim_inputs = {
      contiguous_if_needed(x),
      contiguous_if_needed(gate_w),
      contiguous_if_needed(gate_s),
      contiguous_if_needed(up_w),
      contiguous_if_needed(up_s),
      contiguous_if_needed(chunk_expert),
      contiguous_if_needed(chunk_pairs),
  };
  if (has_indirect) {
    prim_inputs.push_back(contiguous_if_needed(*indirect_args));
  }
  auto prim = std::make_shared<DSV41Mxfp4MoeGateUpSwigluPrimitive>(
      default_stream(Device::gpu), top_k, limit, has_indirect);
  return array(
      {p, n},
      x.dtype(),
      std::move(prim),
      std::move(prim_inputs));
}

array dsv41_mxfp4_moe_down_fn(
    const array& inter,
    const array& down_w,
    const array& down_s,
    const array& chunk_expert,
    const array& chunk_pairs,
    const array* indirect_args,
    int kernel_threads) {
  if (inter.ndim() != 2 || inter.shape(1) <= 0 || (inter.shape(1) % 32) != 0) {
    throw std::invalid_argument(
        "dsv41_mxfp4_moe_down: inter must be [P, K] with K > 0 and K % 32 == 0");
  }
  dsv41_kernel_suffix(inter.dtype());
  if (kernel_threads != 0 && kernel_threads != 64 && kernel_threads != 256) {
    throw std::invalid_argument(
        "dsv41_mxfp4_moe_down: kernel_threads must be 0, 64, or 256");
  }
  const int p = static_cast<int>(chunk_expert.shape(0));
  const int k = static_cast<int>(inter.shape(1));
  if (kernel_threads == 256 && (k > 1152 || (k % 32) != 0)) {
    throw std::invalid_argument(
        "dsv41_mxfp4_moe_down: kernel_threads=256 requires K <= 1152 and K % 32 == 0");
  }
  const int num_experts = static_cast<int>(down_w.shape(0));
  const int n = static_cast<int>(down_w.shape(1));
  if (chunk_expert.ndim() != 1 || chunk_expert.dtype() != int32 ||
      chunk_pairs.ndim() != 1 || chunk_pairs.dtype() != int32 ||
      chunk_pairs.shape(0) != p * 4 || inter.shape(0) != p) {
    throw std::invalid_argument(
        "dsv41_mxfp4_moe_down: invalid chunk shapes");
  }
  if (down_w.ndim() != 3 || down_w.dtype() != uint32 ||
      down_w.shape(2) != k / 8 ||
      down_s.ndim() != 3 || down_s.dtype() != uint8 ||
      down_s.shape(0) != num_experts || down_s.shape(1) != n ||
      down_s.shape(2) != k / 32) {
    throw std::invalid_argument(
        "dsv41_mxfp4_moe_down: weight/scale shapes or dtypes mismatch");
  }
  const bool has_indirect = indirect_args != nullptr;
  if (has_indirect &&
      (indirect_args->ndim() != 1 || indirect_args->dtype() != uint32 ||
       indirect_args->shape(0) < 6)) {
    throw std::invalid_argument(
        "dsv41_mxfp4_moe_down: indirect_args must be uint32[>=6]");
  }
  if (p == 0 || n == 0) {
    return zeros({p, n}, inter.dtype());
  }
  std::vector<array> prim_inputs = {
      contiguous_if_needed(inter),
      contiguous_if_needed(down_w),
      contiguous_if_needed(down_s),
      contiguous_if_needed(chunk_expert),
      contiguous_if_needed(chunk_pairs),
  };
  if (has_indirect) {
    prim_inputs.push_back(contiguous_if_needed(*indirect_args));
  }
  auto prim = std::make_shared<DSV41Mxfp4MoeDownPrimitive>(
      default_stream(Device::gpu), has_indirect, kernel_threads);
  return array(
      {p, n},
      inter.dtype(),
      std::move(prim),
      std::move(prim_inputs));
}

array dsv41_moe_combine_fn(
    const array& expert_out,
    const array& scores,
    const array& pair_to_out,
    const array* shared_out) {
  if (expert_out.ndim() != 2 || scores.ndim() != 2 || pair_to_out.ndim() != 1) {
    throw std::invalid_argument("dsv41_moe_combine: invalid tensor ranks");
  }
  dsv41_kernel_suffix(expert_out.dtype());
  const int t = static_cast<int>(scores.shape(0));
  const int top_k = static_cast<int>(scores.shape(1));
  const int d_dim = static_cast<int>(expert_out.shape(1));
  if (pair_to_out.dtype() != int32 || pair_to_out.shape(0) != t * top_k) {
    throw std::invalid_argument(
        "dsv41_moe_combine: pair_to_out must be 1-D int32 of length T * top_k");
  }
  const bool has_shared = shared_out != nullptr;
  if (has_shared) {
    if (shared_out->ndim() != 2 || shared_out->shape(0) != t ||
        shared_out->shape(1) != d_dim) {
      throw std::invalid_argument(
          "dsv41_moe_combine: shared_out shape must be [T, D]");
    }
  }
  if (t == 0 || d_dim == 0) {
    return zeros({t, d_dim}, expert_out.dtype());
  }
  auto s = default_stream(Device::gpu);
  const array scores_f32 = (scores.dtype() == float32)
      ? contiguous_if_needed(scores)
      : contiguous_if_needed(astype(scores, float32, s));
  std::vector<array> prim_inputs = {
      contiguous_if_needed(expert_out),
      scores_f32,
      contiguous_if_needed(pair_to_out),
  };
  if (has_shared) {
    const array sh = (shared_out->dtype() == expert_out.dtype())
        ? contiguous_if_needed(*shared_out)
        : contiguous_if_needed(astype(*shared_out, expert_out.dtype(), s));
    prim_inputs.push_back(sh);
  }
  auto prim = std::make_shared<DSV41MoeCombinePrimitive>(s, top_k, has_shared);
  return array(
      {t, d_dim},
      expert_out.dtype(),
      std::move(prim),
      std::move(prim_inputs));
}

std::pair<array, array> dsv41_paged_indexer_candidate_scores_fn(
    const array& q,
    const array& weights,
    const array& full_cache,
    const array& block_tables,
    const array& req_ids_per_tok,
    const array& query_pos,
    const array& cand_blocks,
    int ratio,
    int cand_block_size,
    int max_entries) {
  if (q.ndim() != 3 || q.shape(1) != 32 || q.shape(2) != 128) {
    throw std::invalid_argument(
        "dsv41_paged_indexer_candidate_scores: q must be [T, 32, 128]");
  }
  dsv41_kernel_suffix(q.dtype());
  const int t = static_cast<int>(q.shape(0));
  if (weights.ndim() != 2 || weights.dtype() != float32 ||
      weights.shape(0) != t || weights.shape(1) != 32) {
    throw std::invalid_argument(
        "dsv41_paged_indexer_candidate_scores: weights must be [T, 32] float32");
  }
  check_cache_row_contiguous(full_cache, "dsv41_paged_indexer_candidate_scores");
  const int64_t bytes_per_block = full_cache.shape(1) * full_cache.shape(2);
  if (bytes_per_block <= 0 || bytes_per_block % 356 != 0) {
    throw std::invalid_argument(
        "dsv41_paged_indexer_candidate_scores: full_cache block byte size must be a positive multiple of 356");
  }
  if (block_tables.ndim() != 2 || block_tables.dtype() != int32 ||
      req_ids_per_tok.ndim() != 1 || req_ids_per_tok.dtype() != int32 ||
      req_ids_per_tok.shape(0) != t ||
      query_pos.ndim() != 1 || query_pos.dtype() != int32 ||
      query_pos.shape(0) != t ||
      cand_blocks.ndim() != 2 || cand_blocks.dtype() != int32 ||
      cand_blocks.shape(0) != t || cand_block_size <= 0) {
    throw std::invalid_argument(
        "dsv41_paged_indexer_candidate_scores: invalid metadata / cand_blocks");
  }
  const int k_blocks = static_cast<int>(cand_blocks.shape(1));
  const int total_cand = k_blocks * cand_block_size;
  if (t == 0 || total_cand <= 0 || max_entries <= 0) {
    return {
        full({t, std::max(0, total_cand)}, -INFINITY, float32),
        full({t, std::max(0, total_cand)}, -1, int32),
    };
  }
  const int entries_per_block = static_cast<int>(bytes_per_block / 356);
  auto prim = std::make_shared<DSV41PagedIndexerCandidateScoresPrimitive>(
      default_stream(Device::gpu),
      ratio,
      entries_per_block,
      k_blocks,
      cand_block_size,
      max_entries);
  auto outputs = array::make_arrays(
      {Shape{t, total_cand}, Shape{t, total_cand}},
      {float32, int32},
      std::move(prim),
      {contiguous_if_needed(q),
       contiguous_if_needed(weights),
       full_cache,
       contiguous_if_needed(block_tables),
       contiguous_if_needed(req_ids_per_tok),
       contiguous_if_needed(query_pos),
       contiguous_if_needed(cand_blocks)});
  return {outputs[0], outputs[1]};
}

array dsv41_quant_fp4_q_fn(const array& q) {
  if (q.ndim() != 3 || q.shape(1) != 32 || q.shape(2) != 128) {
    throw std::invalid_argument(
        "dsv41_quant_fp4_q: q must be [T, 32, 128]");
  }
  dsv41_kernel_suffix(q.dtype());
  const int t = static_cast<int>(q.shape(0));
  if (t == 0) {
    return zeros({32, 0, 128}, bfloat16);
  }
  const int t_pad = ((t + 15) / 16) * 16;
  auto prim = std::make_shared<DSV41QuantFp4QPrimitive>(
      default_stream(Device::gpu), t, t_pad);
  return array(
      {32, t_pad, 128},
      bfloat16,
      std::move(prim),
      {contiguous_if_needed(q)});
}

array dsv41_paged_indexer_scores_mma_fn(
    const array& q_fp4,
    const array& weights,
    const array& full_cache,
    const array& block_tables,
    const array& req_ids_per_tok,
    const array& query_pos,
    int ratio,
    int max_entries) {
  if (q_fp4.ndim() != 3 || q_fp4.dtype() != bfloat16 ||
      q_fp4.shape(0) != 32 || (q_fp4.shape(1) % 16) != 0 ||
      q_fp4.shape(2) != 128) {
    throw std::invalid_argument(
        "dsv41_paged_indexer_scores_mma: q_fp4 must be [32, T_pad, 128] bfloat16");
  }
  const int t = static_cast<int>(query_pos.shape(0));
  if (t > q_fp4.shape(1)) {
    throw std::invalid_argument(
        "dsv41_paged_indexer_scores_mma: T exceeds q_fp4 T_pad");
  }
  if (weights.ndim() != 2 || weights.dtype() != float32 ||
      weights.shape(0) != t || weights.shape(1) != 32) {
    throw std::invalid_argument(
        "dsv41_paged_indexer_scores_mma: weights must be [T, 32] float32");
  }
  check_cache_row_contiguous(full_cache, "dsv41_paged_indexer_scores_mma");
  const int64_t bytes_per_block = full_cache.shape(1) * full_cache.shape(2);
  if (bytes_per_block <= 0 || bytes_per_block % 356 != 0) {
    throw std::invalid_argument(
        "dsv41_paged_indexer_scores_mma: full_cache block byte size must be a positive multiple of 356");
  }
  if (block_tables.ndim() != 2 || block_tables.dtype() != int32 ||
      req_ids_per_tok.ndim() != 1 || req_ids_per_tok.dtype() != int32 ||
      req_ids_per_tok.shape(0) != t ||
      query_pos.ndim() != 1 || query_pos.dtype() != int32) {
    throw std::invalid_argument(
        "dsv41_paged_indexer_scores_mma: invalid metadata tensor shapes/dtypes");
  }
  if (max_entries <= 0 || t == 0) {
    return zeros({t, std::max(0, max_entries)}, float32);
  }
  const int entries_per_block = static_cast<int>(bytes_per_block / 356);
  auto prim = std::make_shared<DSV41PagedIndexerScoresMmaPrimitive>(
      default_stream(Device::gpu), ratio, entries_per_block, max_entries);
  return array(
      {t, max_entries},
      float32,
      std::move(prim),
      {contiguous_if_needed(q_fp4),
       contiguous_if_needed(weights),
       full_cache,
       contiguous_if_needed(block_tables),
       contiguous_if_needed(req_ids_per_tok),
       contiguous_if_needed(query_pos)});
}

array dsv41_top2_argmax_fn(
    const array& logits, int vocab_offset, int valid_cols, const array* bias) {
  if (logits.ndim() != 2) {
    throw std::invalid_argument("dsv41_top2_argmax: logits must be 2-D [B, V]");
  }
  dsv41_kernel_suffix(logits.dtype(), true);
  const int b = static_cast<int>(logits.shape(0));
  const int v_stride = static_cast<int>(logits.shape(1));
  const int v_eff =
      (valid_cols < 0) ? v_stride : std::min(std::max(valid_cols, 0), v_stride);
  if (b == 0) {
    return zeros({0, 3}, int32);
  }
  auto s = default_stream(Device::gpu);
  std::vector<array> prim_inputs{logits};
  bool has_bias = false;
  if (bias != nullptr) {
    if (bias->ndim() != 2 || bias->shape(0) != logits.shape(0) ||
        bias->shape(1) < v_eff) {
      throw std::invalid_argument(
          "dsv41_top2_argmax: bias must be 2-D [B, >=valid_cols]");
    }
    dsv41_kernel_suffix(bias->dtype(), true);
    array bias_arr =
        (bias->dtype() == logits.dtype()) ? *bias : astype(*bias, logits.dtype(), s);
    prim_inputs.push_back(std::move(bias_arr));
    has_bias = true;
  }
  auto prim = std::make_shared<DSV41Top2ArgmaxPrimitive>(
      s, v_eff, vocab_offset, has_bias);
  return array(
      {b, 3},
      int32,
      std::move(prim),
      std::move(prim_inputs));
}

std::vector<array> dsv41_hc_fused_fn(
    const array& streams_in,
    const array& pre_in,
    const array& fn,
    const array& scale,
    const array& base,
    const array& ln_weight,
    const array* prev_x,
    const array* prev_post,
    const array* prev_comb,
    float hc_eps,
    float norm_eps,
    int iters,
    bool capture_aux) {
  if (streams_in.ndim() < 2 || streams_in.shape(-2) != 4 ||
      streams_in.shape(-1) <= 0 || (streams_in.shape(-1) % 128) != 0) {
    throw std::invalid_argument(
        "dsv41_hc_fused: streams_in must be [..., 4, H] with H > 0 and H % 128 == 0");
  }
  dsv41_kernel_suffix(streams_in.dtype());
  dsv41_kernel_suffix(ln_weight.dtype(), true);
  const int h_dim = static_cast<int>(streams_in.shape(-1));
  const int t_toks = static_cast<int>(streams_in.size() / (4 * h_dim));

  Shape lead(streams_in.shape().begin(), streams_in.shape().end() - 2);
  auto mk_shape = [&](std::initializer_list<int> tail) {
    Shape s = lead;
    for (int d : tail) {
      s.push_back(d);
    }
    return s;
  };
  Shape s_streams = streams_in.shape();
  Shape s_hidden = mk_shape({h_dim});
  Shape s_mix4 = mk_shape({4});
  Shape s_comb = mk_shape({4, 4});

  if (pre_in.ndim() < 1 || pre_in.shape(-1) != 4 || pre_in.size() != t_toks * 4) {
    throw std::invalid_argument("dsv41_hc_fused: pre_in shape mismatch");
  }
  if (fn.ndim() != 2 || fn.shape(0) != 24 || fn.shape(1) != 4 * h_dim) {
    throw std::invalid_argument("dsv41_hc_fused: fn must be [24, 4*H]");
  }
  if (scale.size() != 3 || base.size() != 24 ||
      ln_weight.ndim() != 1 || ln_weight.shape(0) != h_dim) {
    throw std::invalid_argument("dsv41_hc_fused: scale/base/ln_weight mismatch");
  }
  const bool has_prev = prev_x != nullptr && prev_post != nullptr && prev_comb != nullptr;
  if ((prev_x != nullptr || prev_post != nullptr || prev_comb != nullptr) && !has_prev) {
    throw std::invalid_argument(
        "dsv41_hc_fused: prev_x, prev_post, and prev_comb must all be provided together");
  }
  if (has_prev) {
    if (prev_x->dtype() != streams_in.dtype() || prev_x->shape(-1) != h_dim ||
        prev_x->size() != t_toks * h_dim || prev_post->size() != t_toks * 4 ||
        prev_comb->size() != t_toks * 16) {
      throw std::invalid_argument("dsv41_hc_fused: prev tensor shape/dtype mismatch");
    }
  }
  if (t_toks == 0) {
    std::vector<array> out = {
        zeros(s_streams, streams_in.dtype()),
        zeros(s_hidden, streams_in.dtype()),
        zeros(s_mix4, float32),
        zeros(s_mix4, float32),
        zeros(s_comb, float32),
    };
    if (capture_aux) {
      out.push_back(zeros(s_hidden, streams_in.dtype()));
    }
    return out;
  }

  auto s = default_stream(Device::gpu);
  auto as_f32 = [&](const array& a) {
    return (a.dtype() == float32)
        ? contiguous_if_needed(a)
        : contiguous_if_needed(astype(a, float32, s));
  };
  const bool use_small_hc =
      t_toks == 1 && (h_dim % 256) == 0 && fn.dtype() == streams_in.dtype();
  std::vector<array> prim_inputs = {
      contiguous_if_needed(streams_in),
      as_f32(pre_in),
      use_small_hc ? contiguous_if_needed(fn) : as_f32(fn),
      as_f32(scale),
      as_f32(base),
      contiguous_if_needed(ln_weight),
  };
  if (has_prev) {
    prim_inputs.push_back(contiguous_if_needed(*prev_x));
    prim_inputs.push_back(as_f32(*prev_post));
    prim_inputs.push_back(as_f32(*prev_comb));
  }
  std::vector<Shape> out_shapes = {s_streams, s_hidden, s_mix4, s_mix4, s_comb};
  std::vector<Dtype> out_dtypes = {
      streams_in.dtype(), streams_in.dtype(), float32, float32, float32};
  if (capture_aux) {
    out_shapes.push_back(s_hidden);
    out_dtypes.push_back(streams_in.dtype());
  }
  auto prim = std::make_shared<DSV41HcFusedPrimitive>(
      s, has_prev, hc_eps, norm_eps, iters, capture_aux);
  return array::make_arrays(
      out_shapes, out_dtypes, std::move(prim), std::move(prim_inputs));
}

std::vector<array> dsv41_hc_expand_fn(
    const array& prev_x,
    const array& streams_in,
    const array& prev_post,
    const array& prev_comb,
    bool capture_aux) {
  if (streams_in.ndim() < 2 || streams_in.shape(-2) != 4 || streams_in.shape(-1) <= 0) {
    throw std::invalid_argument(
        "dsv41_hc_expand: streams_in must be [..., 4, H]");
  }
  dsv41_kernel_suffix(streams_in.dtype());
  const int h_dim = static_cast<int>(streams_in.shape(-1));
  const int t_toks = static_cast<int>(streams_in.size() / (4 * h_dim));
  if (prev_x.dtype() != streams_in.dtype() || prev_x.shape(-1) != h_dim ||
      prev_x.size() != t_toks * h_dim || prev_post.size() != t_toks * 4 ||
      prev_comb.size() != t_toks * 16) {
    throw std::invalid_argument("dsv41_hc_expand: input shape or dtype mismatch");
  }
  Shape s_streams = streams_in.shape();
  Shape s_aux(streams_in.shape().begin(), streams_in.shape().end() - 2);
  s_aux.push_back(h_dim);
  if (t_toks == 0) {
    std::vector<array> out = {zeros(s_streams, streams_in.dtype())};
    if (capture_aux) {
      out.push_back(zeros(s_aux, streams_in.dtype()));
    }
    return out;
  }
  auto s = default_stream(Device::gpu);
  auto as_f32 = [&](const array& a) {
    return (a.dtype() == float32)
        ? contiguous_if_needed(a)
        : contiguous_if_needed(astype(a, float32, s));
  };
  std::vector<array> prim_inputs = {
      contiguous_if_needed(prev_x),
      contiguous_if_needed(streams_in),
      as_f32(prev_post),
      as_f32(prev_comb),
  };
  std::vector<Shape> out_shapes = {s_streams};
  std::vector<Dtype> out_dtypes = {streams_in.dtype()};
  if (capture_aux) {
    out_shapes.push_back(s_aux);
    out_dtypes.push_back(streams_in.dtype());
  }
  auto prim = std::make_shared<DSV41HcExpandPrimitive>(s, capture_aux);
  return array::make_arrays(
      out_shapes, out_dtypes, std::move(prim), std::move(prim_inputs));
}

std::pair<array, array> dsv41_router_gate_topk_fn(
    const array& x,
    const array& weight,
    const array& bias,
    const array* bias_vl,
    const array* input_ids,
    int top_k,
    int image_token_id,
    int score_func,
    float gate_temp,
    bool norm_topk_prob,
    float route_scale) {
  if (x.ndim() != 2 || weight.ndim() != 2 ||
      x.shape(1) <= 0 || (x.shape(1) % 8) != 0 ||
      weight.shape(1) != x.shape(1)) {
    throw std::invalid_argument(
        "dsv41_router_gate_topk: x must be [T, H], weight [E, H] with H > 0 and H % 8 == 0");
  }
  dsv41_kernel_suffix(x.dtype());
  dsv41_kernel_suffix(weight.dtype(), true);
  const int t_toks = static_cast<int>(x.shape(0));
  const int e_dim = static_cast<int>(weight.shape(0));
  if (e_dim <= 0 || e_dim > 512 || top_k <= 0 || top_k > 8 || top_k > e_dim) {
    throw std::invalid_argument(
        "dsv41_router_gate_topk: E must be in 1..512 and top_k in 1..min(8, E)");
  }
  if (score_func < 0 || score_func > 2) {
    throw std::invalid_argument(
        "dsv41_router_gate_topk: score_func must be 0 (sigmoid), 1 (softmax), or 2 (softplus_sqrt)");
  }
  if (bias.ndim() != 1 || bias.shape(0) != e_dim) {
    throw std::invalid_argument("dsv41_router_gate_topk: bias must be [E]");
  }
  const bool use_vl =
      bias_vl != nullptr && input_ids != nullptr && image_token_id >= 0;
  if (use_vl) {
    if (bias_vl->ndim() != 1 || bias_vl->shape(0) != e_dim ||
        input_ids->size() != t_toks) {
      throw std::invalid_argument(
          "dsv41_router_gate_topk: bias_vl/input_ids shape mismatch");
    }
  }
  if (t_toks == 0) {
    return {zeros({0, top_k}, int32), zeros({0, top_k}, float32)};
  }
  auto s = default_stream(Device::gpu);
  auto as_f32 = [&](const array& a) {
    return (a.dtype() == float32)
        ? contiguous_if_needed(a)
        : contiguous_if_needed(astype(a, float32, s));
  };
  std::vector<array> prim_inputs = {
      contiguous_if_needed(x),
      contiguous_if_needed(weight),
      as_f32(bias),
  };
  if (use_vl) {
    prim_inputs.push_back(as_f32(*bias_vl));
    const array ids_i32 = (input_ids->dtype() == int32)
        ? contiguous_if_needed(*input_ids)
        : contiguous_if_needed(astype(*input_ids, int32, s));
    prim_inputs.push_back(ids_i32);
  }
  auto prim = std::make_shared<DSV41RouterGateTopkPrimitive>(
      s, top_k, image_token_id, score_func, gate_temp,
      norm_topk_prob, route_scale, use_vl);
  auto outputs = array::make_arrays(
      {Shape{t_toks, top_k}, Shape{t_toks, top_k}},
      {int32, float32},
      std::move(prim),
      std::move(prim_inputs));
  return {outputs[0], outputs[1]};
}

std::tuple<array, array, array, array, array> dsv41_router_gate_topk_grouped_fn(
    const array& x,
    const array& weight,
    const array& bias,
    int gu_tiles_x,
    int dn_tiles_x,
    const array* bias_vl,
    const array* input_ids,
    int top_k,
    int image_token_id,
    int score_func,
    float gate_temp,
    bool norm_topk_prob,
    float route_scale,
    int nax_gu_tiles_x,
    int nax_dn_tiles_x,
    int nax_min_routes) {
  if (x.ndim() != 2 || weight.ndim() != 2 ||
      x.shape(1) <= 0 || (x.shape(1) % 8) != 0 ||
      weight.shape(1) != x.shape(1)) {
    throw std::invalid_argument(
        "dsv41_router_gate_topk_grouped: x must be [T, H], weight [E, H] with H > 0 and H % 8 == 0");
  }
  dsv41_kernel_suffix(x.dtype());
  dsv41_kernel_suffix(weight.dtype(), true);
  const int t_toks = static_cast<int>(x.shape(0));
  const int e_dim = static_cast<int>(weight.shape(0));
  if (e_dim <= 0 || e_dim > 512 || top_k <= 0 || top_k > 8 || top_k > e_dim) {
    throw std::invalid_argument(
        "dsv41_router_gate_topk_grouped: E must be in 1..512 and top_k in 1..min(8, E)");
  }
  if (gu_tiles_x < 0 || dn_tiles_x < 0 || nax_gu_tiles_x < 0 ||
      nax_dn_tiles_x < 0) {
    throw std::invalid_argument(
        "dsv41_router_gate_topk_grouped: tile counts must be non-negative");
  }
  const bool nax_on = (nax_gu_tiles_x > 0) && (nax_dn_tiles_x > 0);
  const int indirect_len = nax_on ? 12 : 6;
  const int p = t_toks * top_k;
  if (p > 512) {
    throw std::invalid_argument(
        "dsv41_router_gate_topk_grouped: total routes T * top_k must be <= 512");
  }
  if (score_func < 0 || score_func > 2) {
    throw std::invalid_argument(
        "dsv41_router_gate_topk_grouped: score_func must be 0 (sigmoid), 1 (softmax), or 2 (softplus_sqrt)");
  }
  if (bias.ndim() != 1 || bias.shape(0) != e_dim) {
    throw std::invalid_argument("dsv41_router_gate_topk_grouped: bias must be [E]");
  }
  const bool use_vl =
      bias_vl != nullptr && input_ids != nullptr && image_token_id >= 0;
  if (use_vl) {
    if (bias_vl->ndim() != 1 || bias_vl->shape(0) != e_dim ||
        input_ids->size() != t_toks) {
      throw std::invalid_argument(
          "dsv41_router_gate_topk_grouped: bias_vl/input_ids shape mismatch");
    }
  }
  if (t_toks == 0) {
    if (nax_on) {
      uint32_t init[12] = {
          static_cast<uint32_t>(gu_tiles_x), 0u, 1u,
          static_cast<uint32_t>(dn_tiles_x), 0u, 1u,
          static_cast<uint32_t>(nax_gu_tiles_x), 0u, 1u,
          static_cast<uint32_t>(nax_dn_tiles_x), 0u, 1u};
      return {
          zeros({0, top_k}, float32),
          zeros({0}, int32),
          zeros({0}, int32),
          zeros({0}, int32),
          array(init, {12}, uint32)};
    }
    uint32_t init[6] = {
        static_cast<uint32_t>(gu_tiles_x), 0u, 1u,
        static_cast<uint32_t>(dn_tiles_x), 0u, 1u};
    return {
        zeros({0, top_k}, float32),
        zeros({0}, int32),
        zeros({0}, int32),
        zeros({0}, int32),
        array(init, {6}, uint32)};
  }
  auto s = default_stream(Device::gpu);
  auto as_f32 = [&](const array& a) {
    return (a.dtype() == float32)
        ? contiguous_if_needed(a)
        : contiguous_if_needed(astype(a, float32, s));
  };
  std::vector<array> prim_inputs = {
      contiguous_if_needed(x),
      contiguous_if_needed(weight),
      as_f32(bias),
  };
  if (use_vl) {
    prim_inputs.push_back(as_f32(*bias_vl));
    const array ids_i32 = (input_ids->dtype() == int32)
        ? contiguous_if_needed(*input_ids)
        : contiguous_if_needed(astype(*input_ids, int32, s));
    prim_inputs.push_back(ids_i32);
  }
  auto prim = std::make_shared<DSV41RouterGateTopkGroupedPrimitive>(
      s, top_k, image_token_id, score_func, gate_temp,
      norm_topk_prob, route_scale, use_vl, gu_tiles_x, dn_tiles_x,
      nax_gu_tiles_x, nax_dn_tiles_x, nax_min_routes);
  auto outputs = array::make_arrays(
      {Shape{t_toks, top_k}, Shape{p}, Shape{p * 4}, Shape{p}, Shape{indirect_len}},
      {float32, int32, int32, int32, uint32},
      std::move(prim),
      std::move(prim_inputs));
  return {outputs[0], outputs[1], outputs[2], outputs[3], outputs[4]};
}

array dsv41_markov_top2_argmax_fn(
    const array& base_logits,
    const array& m_emb,
    const array& markov_weight,
    int vocab_offset,
    int valid_cols) {
  if (base_logits.ndim() != 2 || m_emb.ndim() != 2 || markov_weight.ndim() != 2 ||
      base_logits.shape(0) != m_emb.shape(0) ||
      m_emb.shape(1) != markov_weight.shape(1)) {
    throw std::invalid_argument(
        "dsv41_markov_top2_argmax: expected [B, V], [B, R], [V_w, R]");
  }
  dsv41_kernel_suffix(base_logits.dtype(), true);
  dsv41_kernel_suffix(m_emb.dtype(), true);
  dsv41_kernel_suffix(markov_weight.dtype(), true);
  const int b = static_cast<int>(base_logits.shape(0));
  const int v_stride = static_cast<int>(base_logits.shape(1));
  const int v_eff =
      (valid_cols < 0) ? v_stride : std::min(std::max(valid_cols, 0), v_stride);
  const int r_dim = static_cast<int>(m_emb.shape(1));
  if (markov_weight.shape(0) < v_eff) {
    throw std::invalid_argument(
        "dsv41_markov_top2_argmax: markov_weight rows < valid_cols");
  }
  if (b == 0) {
    return zeros({0, 3}, int32);
  }
  auto s = default_stream(Device::gpu);
  if (r_dim <= 0 || r_dim > 256 || (r_dim % 8) != 0 ||
      m_emb.dtype() != markov_weight.dtype() || v_eff == 0) {
    array emb = (m_emb.dtype() == float32) ? m_emb : astype(m_emb, float32, s);
    array mw = (markov_weight.dtype() == float32)
        ? markov_weight
        : astype(markov_weight, float32, s);
    if (mw.shape(0) > v_eff) {
      mw = slice(mw, {0, 0}, {v_eff, r_dim}, s);
    }
    array bias = matmul(emb, transpose(mw, s), s);
    array bl = (base_logits.dtype() == float32)
        ? base_logits
        : astype(base_logits, float32, s);
    if (v_eff < v_stride) {
      bl = slice(bl, {0, 0}, {b, v_eff}, s);
    }
    return dsv41_top2_argmax_fn(add(bl, bias, s), vocab_offset, v_eff);
  }
  auto prim = std::make_shared<DSV41MarkovTop2ArgmaxPrimitive>(
      s, v_eff, vocab_offset);
  return array(
      {b, 3},
      int32,
      std::move(prim),
      {contiguous_if_needed(base_logits),
       contiguous_if_needed(m_emb),
       contiguous_if_needed(markov_weight)});
}

array dsv41_swiglu_split_fn(const array& gu, float limit) {
  if (gu.ndim() < 1 || (gu.shape(-1) % 2) != 0) {
    throw std::invalid_argument(
        "dsv41_swiglu_split: expected tensor with even last dimension");
  }
  dsv41_kernel_suffix(gu.dtype(), true);
  Shape out_shape = gu.shape();
  const int full_dim = out_shape.back();
  const int half_dim = full_dim / 2;
  out_shape.back() = half_dim;
  if (gu.size() == 0) {
    return zeros(out_shape, gu.dtype());
  }
  if (out_shape.back() > 0 &&
      (gu.size() / 2) > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument(
        "dsv41_swiglu_split: output element count exceeds int32 grid limit");
  }
  auto s = default_stream(Device::gpu);
  auto prim = std::make_shared<DSV41SwigluSplitPrimitive>(s, half_dim, limit);
  return array(
      std::move(out_shape),
      gu.dtype(),
      std::move(prim),
      {contiguous_if_needed(gu)});
}

std::tuple<array, array, array> dsv41_stoch_verify_fn(
    const array& filtered,
    const array& draft_tokens,
    uint64_t seed) {
  if (filtered.ndim() != 2 || draft_tokens.ndim() != 1 ||
      draft_tokens.shape(0) != filtered.shape(0) || filtered.shape(1) <= 0) {
    throw std::invalid_argument(
        "dsv41_stoch_verify: expected [M, V>0] filtered logits and [M] draft_tokens");
  }
  const int m_rows = static_cast<int>(filtered.shape(0));
  if (m_rows == 0) {
    return {zeros({0}, float32), zeros({0}, float32), zeros({0}, int32)};
  }
  auto s = default_stream(Device::gpu);
  array f_in = (filtered.dtype() == float32)
      ? contiguous_if_needed(filtered)
      : contiguous_if_needed(astype(filtered, float32, s));
  array dt_in = (draft_tokens.dtype() == int32)
      ? contiguous_if_needed(draft_tokens)
      : contiguous_if_needed(astype(draft_tokens, int32, s));
  const uint32_t seed_lo = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
  const uint32_t seed_hi = static_cast<uint32_t>((seed >> 32) & 0xFFFFFFFFULL);
  auto prim = std::make_shared<DSV41StochVerifyPrimitive>(s, seed_lo, seed_hi);
  auto outputs = array::make_arrays(
      {Shape{m_rows}, Shape{m_rows}, Shape{m_rows}},
      {float32, float32, int32},
      std::move(prim),
      {std::move(f_in), std::move(dt_in)});
  return {outputs[0], outputs[1], outputs[2]};
}

array dsv41_mxfp8_grouped_proj_fn(
    const array& x,
    const array& w,
    const array& scales) {
  if (x.ndim() != 3 || w.ndim() != 3 || scales.ndim() != 3) {
    throw std::invalid_argument(
        "dsv41_mxfp8_grouped_proj: expected 3-D tensors [G, T, K], [G, N, K/4], [G, N, K/32]");
  }
  dsv41_kernel_suffix(x.dtype());
  if (w.dtype() != uint32 || scales.dtype() != uint8) {
    throw std::invalid_argument(
        "dsv41_mxfp8_grouped_proj: w must be uint32 and scales must be uint8");
  }
  const int g = static_cast<int>(x.shape(0));
  const int t = static_cast<int>(x.shape(1));
  const int k = static_cast<int>(x.shape(2));
  const int n = static_cast<int>(w.shape(1));
  if (g < 1 || n < 32 || (n % 32) != 0 || k < 64 || (k % 64) != 0 ||
      w.shape(0) != g || scales.shape(0) != g || scales.shape(1) != n ||
      w.shape(2) * 4 != k || scales.shape(2) * 32 != k) {
    throw std::invalid_argument(
        "dsv41_mxfp8_grouped_proj: incompatible shapes or unsupported divisibility (need N%32==0, K%64==0)");
  }
  if (t == 0) {
    return zeros({0, g * n}, x.dtype(), default_stream(Device::gpu));
  }
  const bool use_nax = nax_lib_ready_ && nax_enabled_ && (k >= 128) &&
      ((k % 128) == 0) && ((n % 32) == 0);
  const int split_k =
      (k >= 512 && (k % 512) == 0) ? 8
      : ((k >= 256 && (k % 256) == 0) ? 4
         : ((k >= 128 && (k % 128) == 0) ? 2 : 1));
  const int bm = (t <= 8) ? 8 : ((t <= 16) ? 16 : 24);
  auto s = default_stream(Device::gpu);
  auto prim =
      std::make_shared<DSV41Mxfp8GroupedProjPrimitive>(s, bm, split_k, use_nax);
  return array(
      {t, g * n},
      x.dtype(),
      std::move(prim),
      {contiguous_if_needed(x), contiguous_if_needed(w),
       contiguous_if_needed(scales)});
}

array dsv41_mxfp8_qmv_fn(
    const array& x,
    const array& w,
    const array& scales,
    int wk,
    bool exact) {
  if (x.ndim() < 2 || w.ndim() != 2 || scales.ndim() != 2) {
    throw std::invalid_argument(
        "dsv41_mxfp8_qmv: expected x[..., K], w[N, K/4], scales[N, K/32]");
  }
  dsv41_kernel_suffix(x.dtype());
  if (w.dtype() != uint32 || scales.dtype() != uint8) {
    throw std::invalid_argument(
        "dsv41_mxfp8_qmv: w must be uint32 and scales must be uint8");
  }
  if (exact) {
    if (wk != 1 && wk != 2 && wk != 4) {
      throw std::invalid_argument(
          "dsv41_mxfp8_qmv(exact=True): wk must be 1, 2, or 4");
    }
  } else if (wk != 4 && wk != 8) {
    throw std::invalid_argument("dsv41_mxfp8_qmv: wk must be 4 or 8");
  }
  const int k = static_cast<int>(x.shape(-1));
  const int n = static_cast<int>(w.shape(0));
  const int k_align = exact ? (wk * 64) : 128;
  if (k < k_align || (k % k_align) != 0 || n < 32 || (n % 32) != 0 ||
      w.shape(1) * 4 != k || scales.shape(0) != n ||
      scales.shape(1) * 32 != k) {
    throw std::invalid_argument(
        "dsv41_mxfp8_qmv: incompatible shapes or unsupported divisibility");
  }
  Shape out_shape = x.shape();
  out_shape.back() = n;
  const int m_rows = static_cast<int>(x.size() / static_cast<size_t>(k));
  auto s = default_stream(Device::gpu);
  if (m_rows == 0) {
    return zeros(out_shape, x.dtype(), s);
  }
  if (nax_lib_ready_ && nax_enabled_) {
    auto prim = std::make_shared<DSV41Mxfp8QmvNaxPrimitive>(s, wk, exact);
    return array(
        std::move(out_shape),
        x.dtype(),
        std::move(prim),
        {contiguous_if_needed(x), contiguous_if_needed(w),
         contiguous_if_needed(scales)});
  }
  array x3 = reshape(contiguous_if_needed(x), {1, m_rows, k}, s);
  array w3 = reshape(contiguous_if_needed(w), {1, n, k / 4}, s);
  array s3 = reshape(contiguous_if_needed(scales), {1, n, k / 32}, s);
  return reshape(dsv41_mxfp8_grouped_proj_fn(x3, w3, s3), out_shape, s);
}

array dsv41_mxfp8_swiglu_qmv_fn(
    const array& x,
    const array& w,
    const array& scales,
    float limit,
    int wk,
    bool exact) {
  if (x.ndim() != 2 || w.ndim() != 2 || scales.ndim() != 2) {
    throw std::invalid_argument(
        "dsv41_mxfp8_swiglu_qmv: expected x[M, K], w[2*H, K/4], scales[2*H, K/32]");
  }
  dsv41_kernel_suffix(x.dtype());
  if (w.dtype() != uint32 || scales.dtype() != uint8) {
    throw std::invalid_argument(
        "dsv41_mxfp8_swiglu_qmv: w must be uint32 and scales must be uint8");
  }
  if (exact) {
    if (wk != 1 && wk != 2 && wk != 4) {
      throw std::invalid_argument(
          "dsv41_mxfp8_swiglu_qmv(exact=True): wk must be 1, 2, or 4");
    }
  } else if (wk != 8) {
    throw std::invalid_argument(
        "dsv41_mxfp8_swiglu_qmv(exact=False): wk must be 8");
  }
  const int m = static_cast<int>(x.shape(0));
  const int k = static_cast<int>(x.shape(1));
  const int two_h = static_cast<int>(w.shape(0));
  const int h = two_h / 2;
  const int k_align = exact ? (wk * 64) : 128;
  if ((two_h % 32) != 0 || h < 16 || k < k_align || (k % k_align) != 0 ||
      w.shape(1) * 4 != k || scales.shape(0) != two_h ||
      scales.shape(1) * 32 != k) {
    throw std::invalid_argument(
        "dsv41_mxfp8_swiglu_qmv: incompatible shapes or unsupported divisibility (need (2*H)%32==0, K%k_align==0)");
  }
  auto s = default_stream(Device::gpu);
  if (m == 0) {
    return zeros({0, h}, x.dtype(), s);
  }
  if (nax_lib_ready_ && nax_enabled_) {
    auto prim = std::make_shared<DSV41Mxfp8SwigluQmvNaxPrimitive>(
        s, limit, wk, exact);
    return array(
        {m, h},
        x.dtype(),
        std::move(prim),
        {contiguous_if_needed(x), contiguous_if_needed(w),
         contiguous_if_needed(scales)});
  }
  if (exact) {
    return dsv41_swiglu_split_fn(
        dsv41_mxfp8_qmv_fn(x, w, scales, wk, true), limit);
  }
  return dsv41_swiglu_split_fn(dsv41_mxfp8_qmv_fn(x, w, scales, 8), limit);
}

namespace {

class DSV41IndexerTopkSortedPrimitive : public UnaryPrimitive {
 public:
  DSV41IndexerTopkSortedPrimitive(
      Stream stream, int ratio, int k, bool has_entries)
      : UnaryPrimitive(stream),
        ratio_(ratio),
        k_(k),
        has_entries_(has_entries) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41IndexerTopkSorted only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    const array& scores = inputs[0];
    const array& query_pos = inputs[1];
    const array& entries = has_entries_ ? inputs[2] : query_pos;
    const int t_toks = static_cast<int>(scores.shape(0));
    const int n_cols = static_cast<int>(scores.shape(1));
    if (t_toks == 0 || k_ <= 0) {
      return;
    }

    auto s = stream();
    auto& d = metal::device(s.device);
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(
        "dsv41_indexer_topk_sorted", lib, "dsv41_indexer_topk_sorted", {});
    const int has_ent_i = has_entries_ ? 1 : 0;

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(scores, 1);
    enc.set_input_array(entries, 2);
    enc.set_input_array(query_pos, 3);
    enc.set_bytes(n_cols, 4);
    enc.set_bytes(ratio_, 5);
    enc.set_bytes(k_, 6);
    enc.set_bytes(has_ent_i, 7);
    enc.dispatch_threadgroups(
        MTL::Size::Make(t_toks, 1, 1),
        MTL::Size::Make(512, 1, 1));
  }

  const char* name() const override { return "DSV41IndexerTopkSorted"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41IndexerTopkSortedPrimitive*>(&other);
    return rhs && rhs->ratio_ == ratio_ && rhs->k_ == k_ &&
        rhs->has_entries_ == has_entries_;
  }

 private:
  int ratio_;
  int k_;
  bool has_entries_;
};

class DSV41IndexerCandBlocksSortedPrimitive : public UnaryPrimitive {
 public:
  DSV41IndexerCandBlocksSortedPrimitive(
      Stream stream, int ratio, int cand_block_size, int k_blocks)
      : UnaryPrimitive(stream),
        ratio_(ratio),
        cand_block_size_(cand_block_size),
        k_blocks_(k_blocks) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41IndexerCandBlocksSorted only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    const array& scores = inputs[0];
    const array& query_pos = inputs[1];
    const int t_toks = static_cast<int>(scores.shape(0));
    const int max_entries = static_cast<int>(scores.shape(1));
    if (t_toks == 0 || k_blocks_ <= 0) {
      return;
    }
    const int num_blocks =
        (max_entries + cand_block_size_ - 1) / cand_block_size_;

    auto s = stream();
    auto& d = metal::device(s.device);
    auto* lib = d.get_library("paged_mla_kern");
    auto* kernel = d.get_kernel(
        "dsv41_indexer_cand_blocks_sorted",
        lib,
        "dsv41_indexer_cand_blocks_sorted",
        {});

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.set_input_array(scores, 1);
    enc.set_input_array(query_pos, 2);
    enc.set_bytes(max_entries, 3);
    enc.set_bytes(ratio_, 4);
    enc.set_bytes(cand_block_size_, 5);
    enc.set_bytes(num_blocks, 6);
    enc.set_bytes(k_blocks_, 7);
    enc.dispatch_threadgroups(
        MTL::Size::Make(t_toks, 1, 1),
        MTL::Size::Make(512, 1, 1));
  }

  const char* name() const override { return "DSV41IndexerCandBlocksSorted"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41IndexerCandBlocksSortedPrimitive*>(&other);
    return rhs && rhs->ratio_ == ratio_ &&
        rhs->cand_block_size_ == cand_block_size_ &&
        rhs->k_blocks_ == k_blocks_;
  }

 private:
  int ratio_;
  int cand_block_size_;
  int k_blocks_;
};

}  // namespace

array dsv41_indexer_topk_sorted_fn(
    const array& scores,
    const array& query_pos,
    int ratio,
    int k,
    const array* entries) {
  if (scores.ndim() != 2 || scores.dtype() != float32 ||
      query_pos.ndim() != 1 || query_pos.dtype() != int32 ||
      query_pos.shape(0) != scores.shape(0)) {
    throw std::invalid_argument(
        "dsv41_indexer_topk_sorted: expected float32 scores [T, N] and int32 query_pos [T]");
  }
  if (ratio <= 0 || k < 0 || k > 512) {
    throw std::invalid_argument(
        "dsv41_indexer_topk_sorted: ratio must be > 0 and k in 0..512");
  }
  const bool has_entries = entries != nullptr;
  if (has_entries) {
    if (entries->ndim() != 2 || entries->dtype() != int32 ||
        entries->shape() != scores.shape()) {
      throw std::invalid_argument(
          "dsv41_indexer_topk_sorted: entries must match scores shape [T, N] int32");
    }
  }
  const int t = static_cast<int>(scores.shape(0));
  const int n = static_cast<int>(scores.shape(1));
  if (t == 0 || k == 0 || n == 0) {
    return full({t, std::max(0, k)}, -1, int32);
  }
  auto s = default_stream(Device::gpu);
  std::vector<array> prim_inputs = {
      contiguous_if_needed(scores), contiguous_if_needed(query_pos)};
  if (has_entries) {
    prim_inputs.push_back(contiguous_if_needed(*entries));
  }
  auto prim = std::make_shared<DSV41IndexerTopkSortedPrimitive>(
      s, ratio, k, has_entries);
  return array({t, k}, int32, std::move(prim), std::move(prim_inputs));
}

array dsv41_indexer_cand_blocks_sorted_fn(
    const array& scores,
    const array& query_pos,
    int ratio,
    int cand_block_size,
    int k_blocks) {
  if (scores.ndim() != 2 || scores.dtype() != float32 ||
      query_pos.ndim() != 1 || query_pos.dtype() != int32 ||
      query_pos.shape(0) != scores.shape(0)) {
    throw std::invalid_argument(
        "dsv41_indexer_cand_blocks_sorted: expected float32 scores [T, max_entries] and int32 query_pos [T]");
  }
  if (ratio <= 0 || cand_block_size <= 0 || k_blocks < 0 || k_blocks > 512) {
    throw std::invalid_argument(
        "dsv41_indexer_cand_blocks_sorted: invalid ratio/cand_block_size or k_blocks > 512");
  }
  const int t = static_cast<int>(scores.shape(0));
  const int max_entries = static_cast<int>(scores.shape(1));
  if (t == 0 || k_blocks == 0 || max_entries == 0) {
    return full({t, std::max(0, k_blocks)}, -1, int32);
  }
  auto s = default_stream(Device::gpu);
  auto prim = std::make_shared<DSV41IndexerCandBlocksSortedPrimitive>(
      s, ratio, cand_block_size, k_blocks);
  return array(
      {t, k_blocks},
      int32,
      std::move(prim),
      {contiguous_if_needed(scores), contiguous_if_needed(query_pos)});
}

array dsv41_stoch_verify_shard_unfiltered_fn(
    const array& local_logits,
    const array& draft_tokens,
    const array& temperatures,
    int vocab_offset,
    int vocab_size,
    uint64_t seed) {
  if (local_logits.ndim() != 2 || local_logits.shape(1) <= 0 ||
      draft_tokens.ndim() != 1 ||
      draft_tokens.shape(0) != local_logits.shape(0) ||
      temperatures.ndim() != 1 ||
      temperatures.shape(0) != local_logits.shape(0) ||
      vocab_offset < 0 || vocab_size <= 0) {
    throw std::invalid_argument(
        "dsv41_stoch_verify_shard_unfiltered: invalid input shapes or vocab bounds");
  }
  const std::string suffix = dsv41_kernel_suffix(local_logits.dtype(), true);
  const int m_rows = static_cast<int>(local_logits.shape(0));
  if (m_rows == 0) {
    return zeros({0, 5}, float32);
  }
  auto s = default_stream(Device::gpu);
  array dt_in = (draft_tokens.dtype() == int32)
      ? contiguous_if_needed(draft_tokens)
      : contiguous_if_needed(astype(draft_tokens, int32, s));
  array t_in = (temperatures.dtype() == float32)
      ? contiguous_if_needed(temperatures)
      : contiguous_if_needed(astype(temperatures, float32, s));
  const uint32_t seed_lo = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
  const uint32_t seed_hi = static_cast<uint32_t>((seed >> 32) & 0xFFFFFFFFULL);
  auto prim = std::make_shared<DSV41StochVerifyShardUnfilteredPrimitive>(
      s, suffix, vocab_offset, vocab_size, seed_lo, seed_hi);
  return array(
      {m_rows, 5},
      float32,
      std::move(prim),
      {contiguous_if_needed(local_logits), std::move(dt_in), std::move(t_in)});
}

std::tuple<array, array, array> dsv41_stoch_verify_merge_unfiltered_fn(
    const array& gathered,
    const array& draft_tokens,
    int vocab_size) {
  if (gathered.ndim() != 3 || gathered.shape(0) <= 0 ||
      gathered.shape(0) > 32 || gathered.shape(2) != 5 ||
      draft_tokens.ndim() != 1 || draft_tokens.shape(0) != gathered.shape(1) ||
      vocab_size <= 0) {
    throw std::invalid_argument(
        "dsv41_stoch_verify_merge_unfiltered: expected [W<=32, M, 5] gathered and [M] draft_tokens");
  }
  const int m_rows = static_cast<int>(gathered.shape(1));
  if (m_rows == 0) {
    return {zeros({0}, float32), zeros({0}, float32), zeros({0}, int32)};
  }
  auto s = default_stream(Device::gpu);
  array g_in = (gathered.dtype() == float32)
      ? contiguous_if_needed(gathered)
      : contiguous_if_needed(astype(gathered, float32, s));
  array dt_in = (draft_tokens.dtype() == int32)
      ? contiguous_if_needed(draft_tokens)
      : contiguous_if_needed(astype(draft_tokens, int32, s));
  auto prim =
      std::make_shared<DSV41StochVerifyMergeUnfilteredPrimitive>(s, vocab_size);
  auto outputs = array::make_arrays(
      {Shape{m_rows}, Shape{m_rows}, Shape{m_rows}},
      {float32, float32, int32},
      std::move(prim),
      {std::move(g_in), std::move(dt_in)});
  return {outputs[0], outputs[1], outputs[2]};
}

array dsv41_stoch_verify_shard_topk_packet_fn(
    const array& local_logits,
    const array& draft_tokens,
    const array& temperatures,
    int vocab_offset,
    int vocab_size) {
  if (local_logits.ndim() != 2 || local_logits.shape(1) <= 0 ||
      draft_tokens.ndim() != 1 ||
      draft_tokens.shape(0) != local_logits.shape(0) ||
      temperatures.ndim() != 1 ||
      temperatures.shape(0) != local_logits.shape(0) ||
      vocab_offset < 0 || vocab_size <= 0) {
    throw std::invalid_argument(
        "dsv41_stoch_verify_shard_topk_packet: invalid input shapes or vocab bounds");
  }
  const std::string suffix = dsv41_kernel_suffix(local_logits.dtype(), true);
  const int m_rows = static_cast<int>(local_logits.shape(0));
  constexpr int kPktStride = 596;
  if (m_rows == 0) {
    return zeros({0, kPktStride}, float32);
  }
  auto s = default_stream(Device::gpu);
  array dt_in = (draft_tokens.dtype() == int32)
      ? contiguous_if_needed(draft_tokens)
      : contiguous_if_needed(astype(draft_tokens, int32, s));
  array t_in = (temperatures.dtype() == float32)
      ? contiguous_if_needed(temperatures)
      : contiguous_if_needed(astype(temperatures, float32, s));
  auto prim = std::make_shared<DSV41StochVerifyShardTopkPacketPrimitive>(
      s, suffix, vocab_offset, vocab_size);
  return array(
      {m_rows, kPktStride},
      float32,
      std::move(prim),
      {contiguous_if_needed(local_logits), std::move(dt_in), std::move(t_in)});
}

std::tuple<array, array, array, array> dsv41_stoch_verify_merge_tp2_fn(
    const array& gathered,
    const array& draft_tokens,
    const array& top_k,
    const array& top_p,
    const array& min_p,
    int vocab_size,
    uint64_t seed) {
  constexpr int kPktStride = 596;
  if (gathered.ndim() != 3 || gathered.shape(0) != 2 ||
      gathered.shape(2) != kPktStride || draft_tokens.ndim() != 1 ||
      top_k.ndim() != 1 || top_p.ndim() != 1 || min_p.ndim() != 1 ||
      vocab_size <= 0) {
    throw std::invalid_argument(
        "dsv41_stoch_verify_merge_tp2: expected [2, M, 596] gathered and 1-D per-row controls");
  }
  const int m_rows = static_cast<int>(gathered.shape(1));
  if (draft_tokens.shape(0) != m_rows || top_k.shape(0) != m_rows ||
      top_p.shape(0) != m_rows || min_p.shape(0) != m_rows) {
    throw std::invalid_argument(
        "dsv41_stoch_verify_merge_tp2: mismatched M row count across inputs");
  }
  if (m_rows == 0) {
    return {
        zeros({0}, float32),
        zeros({0}, float32),
        zeros({0}, int32),
        zeros({0}, int32)};
  }
  auto s = default_stream(Device::gpu);
  array g_in = (gathered.dtype() == float32)
      ? contiguous_if_needed(gathered)
      : contiguous_if_needed(astype(gathered, float32, s));
  array dt_in = (draft_tokens.dtype() == int32)
      ? contiguous_if_needed(draft_tokens)
      : contiguous_if_needed(astype(draft_tokens, int32, s));
  array tk_in = (top_k.dtype() == int32)
      ? contiguous_if_needed(top_k)
      : contiguous_if_needed(astype(top_k, int32, s));
  array tp_in = (top_p.dtype() == float32)
      ? contiguous_if_needed(top_p)
      : contiguous_if_needed(astype(top_p, float32, s));
  array mp_in = (min_p.dtype() == float32)
      ? contiguous_if_needed(min_p)
      : contiguous_if_needed(astype(min_p, float32, s));
  const uint32_t seed_lo = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
  const uint32_t seed_hi = static_cast<uint32_t>((seed >> 32) & 0xFFFFFFFFULL);
  auto prim = std::make_shared<DSV41StochVerifyMergeTp2Primitive>(
      s, vocab_size, seed_lo, seed_hi);
  auto outputs = array::make_arrays(
      {Shape{m_rows}, Shape{m_rows}, Shape{m_rows}, Shape{m_rows}},
      {float32, float32, int32, int32},
      std::move(prim),
      {std::move(g_in),
       std::move(dt_in),
       std::move(tk_in),
       std::move(tp_in),
       std::move(mp_in)});
  return {outputs[0], outputs[1], outputs[2], outputs[3]};
}
