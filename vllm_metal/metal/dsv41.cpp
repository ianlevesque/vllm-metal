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
      int heads_per_tg)
      : UnaryPrimitive(stream),
        sliding_window_(sliding_window),
        full_entries_per_block_(full_entries_per_block),
        scale_(scale),
        has_full_(has_full),
        heads_per_tg_(heads_per_tg) {}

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
    const array& full_cache = has_full_ ? inputs[6] : window_cache;
    const array& full_block_tables = has_full_ ? inputs[7] : win_block_tables;
    const array& topk_indices = has_full_ ? inputs[8] : query_pos;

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
        rhs->heads_per_tg_ == heads_per_tg_;
  }

 private:
  int sliding_window_;
  int full_entries_per_block_;
  float scale_;
  bool has_full_;
  int heads_per_tg_;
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
    int heads_per_tg) {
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

  if (heads_per_tg <= 0) {
    if (t > 8 && num_heads % 4 == 0) {
      heads_per_tg = 4;
    } else if (t > 2 && num_heads % 2 == 0) {
      heads_per_tg = 2;
    } else {
      heads_per_tg = 1;
    }
  }
  if ((heads_per_tg != 1 && heads_per_tg != 2 && heads_per_tg != 4) ||
      num_heads % heads_per_tg != 0) {
    throw std::invalid_argument(
        "dsv41_paged_sparse_mla: heads_per_tg must divide num_heads and be in {1, 2, 4}");
  }

  std::vector<array> prim_inputs = {
      contiguous(q),
      contiguous(sinks),
      window_cache,
      contiguous(win_block_tables),
      contiguous(req_ids_per_tok),
      contiguous(query_pos),
  };
  if (has_full) {
    prim_inputs.push_back(*full_cache);
    prim_inputs.push_back(contiguous(*full_block_tables));
    prim_inputs.push_back(contiguous(*topk_indices));
  }
  auto prim = std::make_shared<DSV41PagedSparseMLAPrimitive>(
      default_stream(Device::gpu),
      sliding_window,
      full_entries_per_block,
      scale,
      has_full,
      heads_per_tg);
  return array(
      q.shape(),
      q.dtype(),
      std::move(prim),
      std::move(prim_inputs));
}
