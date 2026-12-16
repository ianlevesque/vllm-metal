// SPDX-License-Identifier: Apache-2.0
// Keeps the shared KV pool resident from its first use while a cache storage
// binds it.

#include "ops_internal.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace {

// One set for every live pool, created by the first bind and kept for the
// process. MLX encodes on the thread that evaluates, with the GIL released, so
// binds, releases and dispatches share one lock.
std::mutex kv_mutex;
std::condition_variable kv_refresh_cv;
std::thread kv_refresh_thread;
bool kv_refresh_stop = false;
NS::SharedPtr<MTL::ResidencySet> kv_set;
size_t kv_owners = 0;
bool kv_requested = false;
bool kv_shutting_down = false;
uint64_t kv_epoch = 1;
std::atomic<uint64_t> kv_ready_epoch{0};
std::vector<MTL::CommandQueue*> kv_attached_queues;

constexpr auto kKVResidencyRefreshInterval = std::chrono::milliseconds(5000);

bool pin_weights_enabled() {
  const char* env = std::getenv("VLLM_METAL_PIN_WEIGHTS");
  return env == nullptr || std::string_view(env) != "0";
}

void ensure_kv_refresh_thread_locked() {
  if (!pin_weights_enabled() || kv_refresh_thread.joinable()) {
    return;
  }
  kv_refresh_stop = false;
  kv_refresh_thread = std::thread([] {
    std::unique_lock lock(kv_mutex);
    while (!kv_refresh_cv.wait_for(lock, kKVResidencyRefreshInterval, [] {
      return kv_refresh_stop || kv_owners == 0;
    })) {
      if (kv_owners > 0 && kv_requested && kv_set) {
        kv_set->requestResidency();
      }
    }
  });
}

void stop_kv_refresh_thread(std::unique_lock<std::mutex>& lock) {
  if (!kv_refresh_thread.joinable()) {
    return;
  }
  kv_refresh_stop = true;
  kv_refresh_cv.notify_all();
  std::thread t = std::move(kv_refresh_thread);
  lock.unlock();
  t.join();
}

struct KVResidencyThreadGuard {
  ~KVResidencyThreadGuard() {
    std::unique_lock lock(kv_mutex);
    kv_shutting_down = true;
    kv_ready_epoch.store(0, std::memory_order_release);
    kv_attached_queues.clear();
    stop_kv_refresh_thread(lock);
  }
} kv_refresh_guard;

void shutdown_kv_residency() {
  std::unique_lock lock(kv_mutex);
  if (kv_shutting_down) {
    return;
  }
  kv_shutting_down = true;
  kv_ready_epoch.store(0, std::memory_order_release);
  ++kv_epoch;
  if (kv_set) {
    for (auto* q : kv_attached_queues) {
      q->removeResidencySet(kv_set.get());
    }
    kv_attached_queues.clear();
    if (kv_requested) {
      kv_set->endResidency();
      kv_requested = false;
    }
    kv_set.reset();
  }
  kv_owners = 0;
  stop_kv_refresh_thread(lock);
}

MTL::Buffer* buffer_of(array& region) {
  return static_cast<MTL::Buffer*>(region.buffer().ptr());
}

NS::SharedPtr<MTL::ResidencySet> new_residency_set() {
  auto desc = NS::TransferPtr(MTL::ResidencySetDescriptor::alloc()->init());
  NS::Error* error = nullptr;
  auto set = NS::TransferPtr(
      metal::device(Device::gpu).mtl_device()->newResidencySet(desc.get(), &error));
  if (!set) {
    throw std::runtime_error(
        std::string("Metal could not create the KV residency set: ") +
        (error ? error->localizedDescription()->utf8String() : "unknown error"));
  }
  return set;
}

// Adds the given regions to the set. Every command buffer that declares the
// set needs all of it resident, so the worker refuses a KV cache that does not
// fit Metal's working set (MetalWorker.initialize_from_config).
class KVCacheResidency {
 public:
  explicit KVCacheResidency(std::vector<array> regions) {
    if (regions.empty() || !metal::device(Device::gpu).residency_sets().enabled()) {
      return;
    }
    std::lock_guard lock(kv_mutex);
    if (kv_shutting_down) {
      return;
    }
    if (!kv_set) {
      kv_set = new_residency_set();
    }
    // Owners remove their own buffers on release, so a buffer must not be
    // registered twice.
    for (size_t i = 0; i < regions.size(); ++i) {
      auto* buffer = buffer_of(regions[i]);
      if (kv_set->containsAllocation(buffer)) {
        for (size_t j = 0; j < i; ++j) {
          kv_set->removeAllocation(buffer_of(regions[j]));
        }
        throw std::invalid_argument("KV cache regions must be distinct Metal buffers");
      }
      kv_set->addAllocation(buffer);
    }
    kv_set->commit();
    // A pool bound after the first request joins the live residency.
    if (kv_requested) {
      kv_set->requestResidency();
    }
    ++kv_owners;
    ensure_kv_refresh_thread_locked();
    regions_ = std::move(regions);
  }

  ~KVCacheResidency() {
    if (regions_.empty()) {
      return;
    }
    std::unique_lock lock(kv_mutex);
    if (kv_shutting_down || !kv_set) {
      return;
    }
    for (auto& region : regions_) {
      kv_set->removeAllocation(buffer_of(region));
    }
    kv_set->commit();
    if (--kv_owners == 0) {
      kv_ready_epoch.store(0, std::memory_order_release);
      ++kv_epoch;
      for (auto* q : kv_attached_queues) {
        q->removeResidencySet(kv_set.get());
      }
      kv_attached_queues.clear();
      if (kv_requested) {
        kv_set->endResidency();
        kv_requested = false;
      }
      stop_kv_refresh_thread(lock);
    }
  }

  KVCacheResidency(const KVCacheResidency&) = delete;
  KVCacheResidency& operator=(const KVCacheResidency&) = delete;

  bool active() const { return !regions_.empty(); }

 private:
  // Holding the imports keeps their buffers alive while they are in the set.
  std::vector<array> regions_;
};

size_t kv_residency_allocation_count() {
  std::lock_guard lock(kv_mutex);
  return kv_set ? kv_set->allocationCount() : 0;
}

bool kv_residency_requested() {
  std::lock_guard lock(kv_mutex);
  return kv_requested;
}

void request_kv_residency() {
  std::lock_guard lock(kv_mutex);
  if (kv_owners && !kv_requested) {
    kv_set->requestResidency();
    kv_requested = true;
    kv_ready_epoch.store(kv_epoch, std::memory_order_release);
    ensure_kv_refresh_thread_locked();
  }
}

}  // namespace

// Attaches the shared KV residency set to each CommandQueue once per lifecycle
// and declares it on the in-progress CommandBuffer, keeping steady-state
// kernel encoding lock-free.
metal::CommandEncoder& kv_cache_command_encoder(Stream stream) {
  static thread_local int tl_stream_idx = -1;
  static thread_local uint64_t tl_epoch = 0;
  auto& encoder = metal::get_command_encoder(stream);
  uint64_t ready = kv_ready_epoch.load(std::memory_order_acquire);
  if (ready != 0 && tl_epoch == ready && tl_stream_idx == stream.index) {
    return encoder;
  }
  std::lock_guard lock(kv_mutex);
  if (kv_owners) {
    if (!kv_requested) {
      kv_set->requestResidency();
      kv_requested = true;
      kv_ready_epoch.store(kv_epoch, std::memory_order_release);
    }
    auto* cbuf = encoder.get_command_buffer();
    auto* q = cbuf->commandQueue();
    bool found = false;
    for (auto* aq : kv_attached_queues) {
      if (aq == q) {
        found = true;
        break;
      }
    }
    if (!found) {
      q->addResidencySet(kv_set.get());
      cbuf->useResidencySet(kv_set.get());
      kv_attached_queues.push_back(q);
    }
    tl_stream_idx = stream.index;
    tl_epoch = kv_epoch;
  }
  return encoder;
}

void register_kv_residency(nb::module_& m) {
  nb::class_<KVCacheResidency>(m, "KVCacheResidency")
      .def(nb::init<std::vector<array>>(), nb::arg("regions"))
      .def_prop_ro("active", &KVCacheResidency::active);
  m.def("kv_residency_allocation_count", &kv_residency_allocation_count,
        "Buffers in the shared KV residency set across all bound pools.");
  m.def("request_kv_residency", &request_kv_residency,
        "Make the bound KV pools resident; does nothing once requested.");
  m.def("kv_residency_requested", &kv_residency_requested,
        "Whether residency has been requested since the first pool was bound.");
  nb::module_::import_("atexit").attr("register")(
      nb::cpp_function(&shutdown_kv_residency));
}
