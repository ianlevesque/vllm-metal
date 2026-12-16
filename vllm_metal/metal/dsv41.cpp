// SPDX-License-Identifier: Apache-2.0
// MLX Metal primitives for DeepSeek-V4.1 quantized hybrid paged KV & sparse MLA.
#include "ops_internal.h"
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

static inline array contiguous_if_needed(const array& a) {
  // Only trust row_contiguous once evaluated; unscheduled lazy Slice ops can
  // still report row_contiguous=true before Slice::eval_gpu sets strides.
  return (a.status() != array::Status::unscheduled && a.flags().row_contiguous)
      ? a
      : contiguous(a);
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
    const std::string kname =
        "dsv41_paged_indexer_scores_" + dsv41_kernel_suffix(q.dtype());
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
    enc.dispatch_threadgroups(
        MTL::Size::Make(tiles_x, total_tokens, 1),
        MTL::Size::Make(256, 1, 1));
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
      bool has_replay_starts)
      : UnaryPrimitive(stream),
        sliding_window_(sliding_window),
        full_entries_per_block_(full_entries_per_block),
        scale_(scale),
        has_full_(has_full),
        heads_per_tg_(heads_per_tg),
        has_rope_inv_(has_rope_inv),
        rope_scale_(rope_scale),
        rope_inv_mscale_(rope_inv_mscale),
        has_replay_starts_(has_replay_starts) {}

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
        rhs->has_replay_starts_ == has_replay_starts_;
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
      bool has_replay_starts)
      : UnaryPrimitive(stream),
        k_draft_(k_draft),
        sliding_window_(sliding_window),
        scale_(scale),
        heads_per_tg_(heads_per_tg),
        has_rope_inv_(has_rope_inv),
        rope_scale_(rope_scale),
        rope_inv_mscale_(rope_inv_mscale),
        has_replay_starts_(has_replay_starts) {}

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
        rhs->has_replay_starts_ == has_replay_starts_;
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

class DSV41MoeGroupRoutesPrimitive : public Primitive {
 public:
  DSV41MoeGroupRoutesPrimitive(Stream stream, int p, int num_experts)
      : Primitive(stream), p_(p), num_experts_(num_experts) {}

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

    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(outputs[0], 0);
    enc.set_output_array(outputs[1], 1);
    enc.set_output_array(outputs[2], 2);
    enc.set_input_array(inputs[0], 3);
    enc.set_bytes(p_, 4);
    enc.set_bytes(num_experts_, 5);
    enc.dispatch_threadgroups(
        MTL::Size::Make(1, 1, 1),
        MTL::Size::Make(512, 1, 1));
  }

  const char* name() const override { return "DSV41MoeGroupRoutes"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41MoeGroupRoutesPrimitive*>(&other);
    return rhs && rhs->p_ == p_ && rhs->num_experts_ == num_experts_;
  }

 private:
  int p_;
  int num_experts_;
};

class DSV41Mxfp4MoeGateUpSwigluPrimitive : public UnaryPrimitive {
 public:
  DSV41Mxfp4MoeGateUpSwigluPrimitive(Stream stream, int top_k, float limit)
      : UnaryPrimitive(stream), top_k_(top_k), limit_(limit) {}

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
    if (p == 0) {
      return;
    }
    const int k = static_cast<int>(x.shape(1));
    const int n = static_cast<int>(gate_w.shape(1));

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname =
        "dsv41_mxfp4_moe_gate_up_swiglu_" + dsv41_kernel_suffix(x.dtype());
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

    const int tiles_x = (n + 7) / 8;
    enc.dispatch_threadgroups(
        MTL::Size::Make(tiles_x, p, 1),
        MTL::Size::Make(64, 1, 1));
  }

  const char* name() const override { return "DSV41Mxfp4MoeGateUpSwiglu"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41Mxfp4MoeGateUpSwigluPrimitive*>(&other);
    return rhs && rhs->top_k_ == top_k_ && rhs->limit_ == limit_;
  }

 private:
  int top_k_;
  float limit_;
};

class DSV41Mxfp4MoeDownPrimitive : public UnaryPrimitive {
 public:
  explicit DSV41Mxfp4MoeDownPrimitive(Stream stream) : UnaryPrimitive(stream) {}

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

    auto s = stream();
    auto& d = metal::device(s.device);
    const std::string kname =
        "dsv41_mxfp4_moe_down_" + dsv41_kernel_suffix(inter.dtype());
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

    const int tiles_x = (n + 7) / 8;
    enc.dispatch_threadgroups(
        MTL::Size::Make(tiles_x, p, 1),
        MTL::Size::Make(64, 1, 1));
  }

  const char* name() const override { return "DSV41Mxfp4MoeDown"; }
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

    const int tiles_x = (d_dim + 255) / 256;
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
  DSV41Top2ArgmaxPrimitive(Stream stream, int v_eff, int vocab_offset)
      : UnaryPrimitive(stream), v_eff_(v_eff), vocab_offset_(vocab_offset) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("DSV41Top2Argmax only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    const array& logits = inputs[0];
    const int b = static_cast<int>(logits.shape(0));
    const int v_stride = static_cast<int>(logits.shape(1));
    if (b == 0) {
      return;
    }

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
    enc.set_bytes(v_stride, 2);
    enc.set_bytes(v_eff_, 3);
    enc.set_bytes(vocab_offset_, 4);
    enc.dispatch_threadgroups(
        MTL::Size::Make(b, 1, 1),
        MTL::Size::Make(256, 1, 1));
  }

  const char* name() const override { return "DSV41Top2Argmax"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const DSV41Top2ArgmaxPrimitive*>(&other);
    return rhs && rhs->v_eff_ == v_eff_ && rhs->vocab_offset_ == vocab_offset_;
  }

 private:
  int v_eff_;
  int vocab_offset_;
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
    const array* replay_starts) {
  if (q.ndim() != 3 || q.shape(2) != 512) {
    throw std::invalid_argument(
        "dsv41_paged_sparse_mla: q must be [T, num_heads, 512]");
  }
  dsv41_kernel_suffix(q.dtype());
  const int t = static_cast<int>(q.shape(0));
  const int num_heads = static_cast<int>(q.shape(1));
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
      has_replay_starts);
  return array(
      q.shape(),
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
    const array* replay_starts) {
  if (q.ndim() != 3 || q.shape(2) != 512) {
    throw std::invalid_argument(
        "dsv41_paged_mtp_draft_mla: q must be [B * K, num_heads, 512]");
  }
  dsv41_kernel_suffix(q.dtype());
  const int t = static_cast<int>(q.shape(0));
  const int num_heads = static_cast<int>(q.shape(1));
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
      has_replay_starts);
  return array(
      q.shape(),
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
      {window_cache, contiguous_if_needed(kv_raw), nw,
       contiguous_if_needed(slot_mapping), contiguous_if_needed(query_pos),
       contiguous_if_needed(freqs)});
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

array dsv41_mxfp4_moe_gate_up_swiglu_fn(
    const array& x,
    const array& gate_w,
    const array& gate_s,
    const array& up_w,
    const array& up_s,
    const array& chunk_expert,
    const array& chunk_pairs,
    int top_k,
    float limit) {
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
  if (p == 0 || x.shape(0) == 0 || n == 0) {
    return zeros({p, n}, x.dtype());
  }
  auto prim = std::make_shared<DSV41Mxfp4MoeGateUpSwigluPrimitive>(
      default_stream(Device::gpu), top_k, limit);
  return array(
      {p, n},
      x.dtype(),
      std::move(prim),
      {contiguous_if_needed(x),
       contiguous_if_needed(gate_w),
       contiguous_if_needed(gate_s),
       contiguous_if_needed(up_w),
       contiguous_if_needed(up_s),
       contiguous_if_needed(chunk_expert),
       contiguous_if_needed(chunk_pairs)});
}

array dsv41_mxfp4_moe_down_fn(
    const array& inter,
    const array& down_w,
    const array& down_s,
    const array& chunk_expert,
    const array& chunk_pairs) {
  if (inter.ndim() != 2 || inter.shape(1) <= 0 || (inter.shape(1) % 32) != 0) {
    throw std::invalid_argument(
        "dsv41_mxfp4_moe_down: inter must be [P, K] with K > 0 and K % 32 == 0");
  }
  dsv41_kernel_suffix(inter.dtype());
  const int p = static_cast<int>(chunk_expert.shape(0));
  const int k = static_cast<int>(inter.shape(1));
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
  if (p == 0 || n == 0) {
    return zeros({p, n}, inter.dtype());
  }
  auto prim = std::make_shared<DSV41Mxfp4MoeDownPrimitive>(
      default_stream(Device::gpu));
  return array(
      {p, n},
      inter.dtype(),
      std::move(prim),
      {contiguous_if_needed(inter),
       contiguous_if_needed(down_w),
       contiguous_if_needed(down_s),
       contiguous_if_needed(chunk_expert),
       contiguous_if_needed(chunk_pairs)});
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
    return zeros({t, d_dim}, float32);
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
      float32,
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
    const array& logits, int vocab_offset, int valid_cols) {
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
  auto prim = std::make_shared<DSV41Top2ArgmaxPrimitive>(
      default_stream(Device::gpu), v_eff, vocab_offset);
  return array(
      {b, 3},
      int32,
      std::move(prim),
      {contiguous_if_needed(logits)});
}
