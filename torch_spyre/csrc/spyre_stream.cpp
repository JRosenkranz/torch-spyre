/*
 * Copyright 2025 The Torch-Spyre Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "spyre_stream.h"

#include <ATen/record_function.h>
#include <c10/core/Device.h>
#include <c10/core/Stream.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <flex/flex.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "job_plan.h"
#include "logging.h"
#include "module.h"
#include "spyre_allocator.h"
#include "spyre_composite_address.h"
#include "spyre_error.h"
#include "spyre_guard.h"
#include "spyre_mem.h"
#include "spyre_pinned_allocator.h"
#include "spyre_tensor_impl.h"

namespace spyre {

namespace {

// Test observers belong only to the invoking native caller. Neither params
// nor runtime workers retain them, and the scoped guard restores TLS on exit.
struct AdmissionTestProbe {
  std::mutex mutex;
  std::condition_variable cv;
  bool pause_first_host = false;
  bool first_host_paused = false;
  bool resume_host = false;
  bool gate_before_groups = false;
  bool allow_groups = false;
  bool abort_groups = false;
  bool producer_waiting = false;
  bool producer_entered = false;
  bool finished = false;
  bool reject_h2d = false;
  bool reject_d2h = false;
  std::weak_ptr<LaunchResources> resources;
  std::weak_ptr<flex::HostAdmissionReservation> ticket;
  size_t requested_tasks = 0;
  size_t requested_bytes = 0;
  size_t compound_computes = 0;
  size_t separate_h2d = 0;

  void recordProducerWait() {
    std::lock_guard<std::mutex> lock(mutex);
    producer_waiting = true;
    cv.notify_all();
  }
  void enterProducer() {
    std::unique_lock<std::mutex> lock(mutex);
    producer_entered = true;
    cv.notify_all();
    if (gate_before_groups) {
      cv.wait(lock, [&] { return allow_groups || abort_groups; });
      if (abort_groups)
        throw std::runtime_error("test aborted competing admission");
    }
  }
  void afterHost() {
    std::unique_lock<std::mutex> lock(mutex);
    if (!pause_first_host || first_host_paused) return;
    first_host_paused = true;
    cv.notify_all();
    cv.wait(lock, [&] { return resume_host; });
  }
  void finish() {
    std::lock_guard<std::mutex> lock(mutex);
    finished = true;
    cv.notify_all();
  }
  void release(bool abort) {
    std::lock_guard<std::mutex> lock(mutex);
    resume_host = true;
    allow_groups = !abort;
    abort_groups = abort;
    cv.notify_all();
  }
};
thread_local AdmissionTestProbe* admission_test_probe = nullptr;
thread_local flex::H2DSourcePolicy h2d_source_policy =
    flex::H2DSourcePolicy::Borrowed;

class ScopedAdmissionTestProbe {
 public:
  explicit ScopedAdmissionTestProbe(AdmissionTestProbe* probe)
      : previous_(admission_test_probe) {
    admission_test_probe = probe;
  }
  ~ScopedAdmissionTestProbe() {
    admission_test_probe = previous_;
  }

 private:
  AdmissionTestProbe* previous_;
};

// Both turns use only short physical mutex holds. Caller-side waits occur
// with those mutexes unlocked, and workers acquire neither logical turn.
class LaunchAdmissionTurn {
 public:
  explicit LaunchAdmissionTurn(std::shared_ptr<LaunchAdmissionState> state,
                               bool producer = false)
      : state_(std::move(state)) {
    std::unique_lock<std::mutex> lock(state_->admission_mutex);
    if (producer && state_->admission_active && admission_test_probe) {
      admission_test_probe->recordProducerWait();
    }
    state_->admission_cv.wait(lock, [&] { return !state_->admission_active; });
    state_->admission_active = true;
  }
  ~LaunchAdmissionTurn() {
    {
      std::lock_guard<std::mutex> lock(state_->admission_mutex);
      state_->admission_active = false;
    }
    state_->admission_cv.notify_all();
  }
  LaunchAdmissionTurn(const LaunchAdmissionTurn&) = delete;
  LaunchAdmissionTurn& operator=(const LaunchAdmissionTurn&) = delete;

 private:
  std::shared_ptr<LaunchAdmissionState> state_;
};

std::shared_ptr<LaunchAdmissionState> producerAdmissionState(
    const SpyreStream& stream, flex::RuntimeStream* handle);

struct PendingCorrectionCleanup {
  LaunchContext& ctx;
  ~PendingCorrectionCleanup() {
    ctx.correction_reservation.reset();
    ctx.program_corrections.clear();
  }
};

}  // namespace

H2DSourcePolicyScope::H2DSourcePolicyScope(flex::H2DSourcePolicy policy)
    : previous_(h2d_source_policy) {
  h2d_source_policy = policy;
}

H2DSourcePolicyScope::~H2DSourcePolicyScope() {
  h2d_source_policy = previous_;
}

namespace {

// Bound the device descriptor to the whole sticks covering the view, then
// rebase DCI onto that staging buffer. When Flex's transfer spans this range
// from offset zero, it can reuse the DCI instead of constructing another
// compact conversion. Flex can still compact strided selections within the
// bounded descriptor. For a final-token logits view, the range is one row
// even when the tensor owns a complete prefill allocation.
std::optional<flex::CompositeAddress> narrowD2HRange(
    DataConversionInfo& dci, const SpyreTensorLayout& layout,
    const flex::CompositeAddress& allocation) {
  if (!allocation.is_single_chunk() ||
      layout.element_arrangement != ElementArrangement::STANDARD ||
      (layout.device_dtype != DataFormats::SEN169_FP16 &&
       layout.device_dtype != DataFormats::IEEE_FP32 &&
       layout.device_dtype != DataFormats::IEEE_INT32) ||
      dci.dcsi_.empty() || dci.input_shape_.empty()) {
    return std::nullopt;
  }

  const int64_t stick_elements = layout.elems_per_stick();
  const int64_t element_bytes = 128 / stick_elements;
  const int64_t allocation_elements = allocation.total_size() / element_bytes;
  int64_t first = allocation_elements;
  int64_t last = 0;
  for (const auto& stride : dci.dcsi_) {
    int64_t end = stride.offset_src_;
    if (end < 0 || end >= allocation_elements) {
      return std::nullopt;
    }
    for (size_t i = 0; i < stride.size_.size(); ++i) {
      const int64_t count = stride.size_[i];
      const int64_t step = stride.stride_src_[i];
      // Check against the allocation before multiplying to avoid overflow.
      if (count <= 0 || step < 0 ||
          (step > 0 && count - 1 > (allocation_elements - 1 - end) / step)) {
        return std::nullopt;
      }
      end += (count - 1) * step;
    }
    first = std::min(first, stride.offset_src_);
    last = std::max(last, end + 1);
  }
  first = first / stick_elements * stick_elements;
  last = (last + stick_elements - 1) / stick_elements * stick_elements;
  if (last > allocation_elements || last <= first ||
      (first == 0 && last == allocation_elements)) {
    return std::nullopt;
  }

  // Single-chunk STANDARD storage is a dense sequence of 128-byte sticks.
  // get_device_stride_infos builds contiguous physical device strides, so DCI
  // offsets already include layout padding; no extra inter-stick/tile gaps
  // need to be added when converting physical element offsets to byte offsets.
  auto chunk = allocation.chunks().front();
  chunk.addr.offset += first * element_bytes;
  chunk.size = (last - first) * element_bytes;
  for (auto& stride : dci.dcsi_) {
    stride.offset_src_ -= first;
  }
  // Describe the flat staged range while preserving the original DCI rank.
  // Shapes are innermost-first: collapse the outer dimensions to 1 so the
  // product remains the staged element count. dcsi_ retains the view strides.
  auto& shape = dci.input_shape_;
  std::fill(shape.begin() + 1, shape.end(), 1);
  shape.front() = last - first;
  return flex::CompositeAddress(chunk);
}

// TODO(tmhoangt): torch-spyre manages the pool and mapping; flex runtime just
// creates/destroys individual streams when asked.

// Global stream pool (shared across all threads)
struct StreamPool {
  mutable std::shared_mutex mutex;

  // Per-device stream pools
  std::unordered_map<c10::DeviceIndex, std::vector<c10::StreamId>>
      low_priority_streams;
  std::unordered_map<c10::DeviceIndex, std::vector<c10::StreamId>>
      high_priority_streams;
  std::unordered_map<c10::DeviceIndex, std::vector<c10::StreamId>>
      host_compute_streams;

  // Round-robin indices
  std::unordered_map<c10::DeviceIndex, size_t> next_low_priority_idx;
  std::unordered_map<c10::DeviceIndex, size_t> next_high_priority_idx;
  std::unordered_map<c10::DeviceIndex, size_t> next_host_compute_idx;

  // Mapping from c10::StreamId to flex::RuntimeStream*.
  // NOTE: this assumes one Spyre device per process (PyTorch's model for
  // multi-device use is one process per device), so the map is keyed by stream
  // id only. Supporting multiple devices in a single process would require
  // keying by (c10::DeviceIndex, c10::StreamId) so each device has its own
  // handles.
  std::unordered_map<c10::StreamId, flex::RuntimeStream*> stream_handle_map;
  // Bounded by the registered stream pool; these states own no runtime handles.
  std::unordered_map<c10::StreamId, std::shared_ptr<LaunchAdmissionState>>
      producer_admission_states;

  // Per-device initialization flags
  std::unordered_map<c10::DeviceIndex, std::once_flag> device_init_flags;

  // Set to true once initializeStreamPoolImpl has been called.
  bool initialized = false;
  // Records the device_index passed to initializeStreamPoolImpl (valid only
  // when initialized == true), used in error messages.
  c10::DeviceIndex initialized_device_index = -1;
};

StreamPool& getStreamPool() {
  static StreamPool pool;
  return pool;
}

std::shared_ptr<LaunchAdmissionState> producerAdmissionState(
    const SpyreStream& stream, flex::RuntimeStream* handle) {
  auto& pool = getStreamPool();
  std::unique_lock<std::shared_mutex> lock(pool.mutex);
  const auto registered = pool.stream_handle_map.find(stream.id());
  TORCH_CHECK(registered != pool.stream_handle_map.end() &&
                  registered->second == handle,
              "Producer admission requires the registered runtime stream");
  auto& state = pool.producer_admission_states[stream.id()];
  if (!state) state = std::make_shared<LaunchAdmissionState>();
  return state;
}

thread_local std::unordered_map<c10::DeviceIndex, c10::StreamId>
    current_streams;

}  // anonymous namespace

// Stream pool configuration
// Per device:
// - Stream 0: Default stream (always available, priority 0)
// - Streams 1-32: Low priority streams (priority 0)
// - Streams 33-64: High priority streams (priority -1)
// - Stream 65+: Host compute streams (priority -1)
constexpr int kStreamsPerDevice = 32;
constexpr int kHighPriorityStreamsPerDevice = 32;
constexpr int kHostComputeStreamStartPerDevice = 65;
constexpr int kDefaultHostComputeStreams = 4;
constexpr int kMaxHostComputeStreams = 8;

// Read from environment variable, defaulting to kDefaultHostComputeStreams when
// unset. An explicit value less than 1 (including malformed input, which parses
// to 0) is an error; values above kMaxHostComputeStreams are capped.
inline int getNumHostComputeStreams() {
  const char* env = std::getenv("TORCH_SPYRE_NUM_HOST_COMPUTE_STREAMS");
  int n = env ? std::atoi(env) : kDefaultHostComputeStreams;
  TORCH_CHECK(n >= 1,
              "TORCH_SPYRE_NUM_HOST_COMPUTE_STREAMS must be at least 1, got '",
              env, "'");
  if (n > kMaxHostComputeStreams) n = kMaxHostComputeStreams;
  return n;
}

// Constructor
SpyreStream::SpyreStream()
    : stream_(getCurrentStream(c10::Device(c10::DeviceType::PrivateUse1,
                                           SpyreGuardImpl::tls_idx))
                  .unwrap()) {}
SpyreStream::SpyreStream(c10::Stream stream) : stream_(stream) {
  TORCH_CHECK(stream_.device_type() == c10::DeviceType::PrivateUse1,
              "SpyreStream requires PrivateUse1 device type, got ",
              stream_.device_type());
}

c10::StreamId SpyreStream::id() const {
  return stream_.id();
}

c10::Device SpyreStream::device() const {
  return stream_.device();
}

int SpyreStream::priority() const {
  // Determine priority from stream ID
  if (id() <= kStreamsPerDevice) {
    return 0;  // Low priority: stream 0 (default) and streams 1-32
  } else {
    return -1;
  }
}

bool SpyreStream::query() const {
  c10::DeviceGuard guard(stream_.device());

  SPYRE_RUNTIME_DEBUG() << "stream " << id() << " on device "
                        << static_cast<int>(device().index());

  flex::RuntimeStream* handle = resolveRuntimeHandle();
  return handle->query();
}

void SpyreStream::synchronize() const {
  RECORD_FUNCTION("host::synchronize", {});
  c10::DeviceGuard device_guard(stream_.device());

  SPYRE_RUNTIME_DEBUG() << "stream " << id() << " on device "
                        << static_cast<int>(device().index());

  resolveRuntimeHandle()->synchronize();
}

c10::Stream SpyreStream::unwrap() const {
  return stream_;
}

void SpyreStream::copyProgramAsync(
    void* prog_cpu_ptr, const flex::CompositeAddress* device_address) const {
  // NOTE: the assumption is that the size of the program match the size of
  // device_address
  copyAsyncImpl(prog_cpu_ptr, /*host_capacity=*/0, device_address, nullptr,
                /*host2device=*/true);
}

void SpyreStream::copyAsync(const at::Tensor& src, const at::Tensor& dst,
                            bool stage_pageable_h2d) const {
  SPYRE_RUNTIME_DEBUG() << "src (" << src.scalar_type()
                        << ") is on:" << src.device();
  SPYRE_RUNTIME_DEBUG() << "dst (" << dst.scalar_type()
                        << ") on:" << dst.device();

  // Determine copy direction
  bool host2device = src.is_cpu() && dst.is_privateuseone();
  bool device2host = src.is_privateuseone() && dst.is_cpu();

  const at::Tensor* dev_tensor = host2device ? &dst : &src;
  const at::Tensor* cpu_tensor = host2device ? &src : &dst;

  if (host2device || device2host) {
    // DCI offsets are relative to storage, so pass the storage base and its
    // complete accessible extent rather than the tensor's logical view.
    void* cpu_ptr = const_cast<void*>(cpu_tensor->storage().data());
    const size_t host_capacity = cpu_tensor->storage().nbytes();
    auto source_policy = flex::H2DSourcePolicy::Borrowed;
    if (host2device) {
      source_policy = h2d_source_policy;
      const auto* allocator =
          static_cast<SpyrePinnedAllocator*>(GetSpyrePinnedAllocator());
      if (stage_pageable_h2d && !allocator->isPinnedPtr(cpu_ptr)) {
        // This higher-level pageable nonblocking CPU-value entry point
        // explicitly requires ready bytes, preserving its post-return
        // mutation/drop contract. Stream-produced inputs use Borrowed copies.
        source_policy = flex::H2DSourcePolicy::SnapshotReady;
      }
    }

    // Get SpyreTensorLayout using the public API
    SpyreTensorLayout stl = get_spyre_tensor_layout(*dev_tensor);

    DataConversionInfo dci =
        generate_dci(cpu_tensor, dev_tensor, stl, host2device);

    // A DCI that describes a dense same-format copy is a no-op conversion.
    // Dropping it skips flex's host-side staging (deeptools::ConvertData runs
    // a per-element strided loop even for identical formats) and, on H2D,
    // keeps a pinned source buffer attached -- attachStagedSource discards it
    // when a conversion stages into a fresh pageable buffer.
    //
    // The skip is only safe when the copied region is the whole device
    // allocation: the raw DMA is sized from the allocation's total_size(),
    // so a dense leading slice (e.g. d[:64].cpu()) would otherwise transfer
    // past the end of the smaller host buffer. Comparing the host storage
    // size is not sufficient either -- a same-sized host buffer backing a
    // slice view (y[:4096].copy_(d[:4096]) on an 8192-element y) would let
    // the whole-allocation DMA overwrite the rest of y. Require the copied
    // region extents themselves to match the allocation on both sides.
    // Slices keep their DCI and go through the conversion path, which
    // carries the region extents.
    //
    // The host-side and device-side extent checks are currently equivalent:
    // spyre_copy_ rejects mismatched region sizes up front
    // (TORCH_CHECK(cpu_sizes == dev_sizes)), and dci_is_identity_copy
    // requires matching data formats (hence equal element sizes), so the
    // two products are always equal here. Both halves are kept anyway as
    // defense-in-depth, in case the size precondition is ever relaxed or
    // copyAsync gains a caller that bypasses spyre_copy_'s check.
    //
    // On big-endian hosts the device is little-endian, and a raw DMA skips
    // the byte-order conversion that deeptools::ConvertData performs, so
    // multi-byte elements would arrive byte-swapped. Single-byte elements
    // have no byte order, so they may still take the raw-DMA fast path.
    // dci_is_identity_copy requires matching data formats, so the CPU and
    // device element sizes are equal here.
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    const bool byte_order_safe = cpu_tensor->element_size() == 1;
#else
    const bool byte_order_safe = true;
#endif
    const auto* allocation = get_composite_address(*dev_tensor);
    const size_t dev_total_size = static_cast<size_t>(allocation->total_size());
    const DataConversionInfo* dci_arg =
        (byte_order_safe && dci_is_identity_copy(dci) &&
         static_cast<size_t>(cpu_tensor->numel() *
                             cpu_tensor->element_size()) == dev_total_size &&
         static_cast<size_t>(dev_tensor->numel() *
                             dev_tensor->element_size()) == dev_total_size)
            ? nullptr
            : &dci;

    // Flex captures explicitly ready input before return; borrowed CPU reads
    // wait for stream predecessors. Native owners cover either lifetime.
    struct TensorCopyResources {
      c10::Storage device_storage;
      std::shared_ptr<const flex::CompositeAddress> address;
    };
    auto resources = std::make_shared<TensorCopyResources>(TensorCopyResources{
        dev_tensor->storage(), std::make_shared<flex::CompositeAddress>(
                                   allocation->clone_non_owning())});

    // The narrowed-range path is a conversion-path optimization: it rebases
    // the DCI onto the sticks covering the view. It has nothing to offer a
    // stripped identity copy (the region is the whole allocation by then),
    // so only take it when the DCI is kept.
    if (device2host && dci_arg != nullptr) {
      if (auto range = narrowD2HRange(dci, stl, *allocation)) {
        // Flex clones the descriptor when enqueuing; the tensor continues to
        // own the underlying allocation, just as in the full-storage path.
        resources->address =
            std::make_shared<flex::CompositeAddress>(range->clone_non_owning());
        copyAsyncImpl(
            cpu_ptr, host_capacity, resources->address.get(), &dci, host2device,
            std::make_shared<c10::Storage>(cpu_tensor->storage()), resources);
        return;
      }
    }

    // Native storage owners survive TensorImpl resize_/set_ and can be
    // released by DMA completion workers without Python destructors. The
    // pinned branches replace the host token with the pinned-buffer owner.
    auto host_lifetime = std::make_shared<c10::Storage>(cpu_tensor->storage());
    copyAsyncImpl(cpu_ptr, host_capacity, resources->address.get(), dci_arg,
                  host2device, std::move(host_lifetime), resources,
                  source_policy);

  } else {
    TORCH_CHECK(false, "Unsupported copy types: src on ", src.device(),
                " dst on ", dst.device());
  }
}

flex::RuntimeStream* SpyreStream::resolveRuntimeHandle() const {
  auto& pool = getStreamPool();
  std::shared_lock<std::shared_mutex> lock(pool.mutex);

  auto it = pool.stream_handle_map.find(id());
  TORCH_CHECK(it != pool.stream_handle_map.end(),
              "SpyreStream: no flex handle for stream id ", id(),
              " — was the stream pool initialized for this device?");
  return it->second;
}

SpyreStreamError SpyreStream::getError() const {
  return resolveRuntimeHandle()->needsShutdown() ? SpyreStreamError::Shutdown
                                                 : SpyreStreamError::Success;
}

void SpyreStream::copyAsyncImpl(void* cpu_ptr, size_t host_capacity,
                                const flex::CompositeAddress* device_address,
                                const DataConversionInfo* dci, bool host2device,
                                std::shared_ptr<void> host_lifetime,
                                std::shared_ptr<void> resource_owner,
                                flex::H2DSourcePolicy source_policy) const {
  // Wrap dci in shared_ptr for flex API
  auto dci_ptr = dci ? std::make_shared<data_conversion_info>(*dci) : nullptr;

  // Borrowed raw pinned input keeps the pre-mapped direct path. Explicitly
  // ready input can instead be captured by Flex. Retain the allocation state
  // through any read or DMA that still uses its mapping.
  auto* allocator =
      static_cast<SpyrePinnedAllocator*>(GetSpyrePinnedAllocator());
  const auto pinned_allocation = allocator->retain(cpu_ptr);

  // Create and launch operation through SpyreStream's typed launch methods.
  if (host2device) {
    flex::DmaParams* params = nullptr;
    if (pinned_allocation) {
      TORCH_CHECK(host_capacity <= pinned_allocation.capacity,
                  "H2D host storage exceeds pinned allocation capacity: ",
                  host_capacity, " vs ", pinned_allocation.capacity, " bytes");
      host_lifetime = std::static_pointer_cast<void>(pinned_allocation.owner);
      params = flex::createDmaParamsWithPinnedBuffer(
          pinned_allocation.buffer, pinned_allocation.offset, host_capacity,
          device_address->total_size(), host2device, device_address,
          std::move(dci_ptr),
          /*use_compute_pipeline=*/false,
          /*pipeline_barrier=*/false,
          /*skip_hazard=*/false, std::move(host_lifetime));
    } else if (host_capacity > 0) {
      params = flex::createDmaParamsWithHostCapacity(
          cpu_ptr, device_address->total_size(), host2device, device_address,
          host_capacity, std::move(dci_ptr),
          /*iova=*/nullptr,
          /*use_compute_pipeline=*/false,
          /*pipeline_barrier=*/false,
          /*skip_hazard=*/false, std::move(host_lifetime));
    } else {
      // host_capacity == 0 means the caller cannot state the accessible
      // extent (program uploads assume the buffer matches the device
      // allocation); skip the bounds-checked factory, as before.
      params = flex::createDmaParams(cpu_ptr, device_address->total_size(),
                                     host2device, device_address,
                                     std::move(dci_ptr));
    }
    params->host_endpoint.source_policy = source_policy;
    params->resource_owner = std::move(resource_owner);
    try {
      launchH2D(params);
    }
    catch (...) {
      flex::destroyDmaParams(params);
      throw;
    }
    flex::destroyDmaParams(params);
  } else {
    flex::DmaParams* params = nullptr;
    if (pinned_allocation) {
      TORCH_CHECK(host_capacity <= pinned_allocation.capacity,
                  "D2H host storage exceeds pinned allocation capacity: ",
                  host_capacity, " vs ", pinned_allocation.capacity, " bytes");
      host_lifetime = std::static_pointer_cast<void>(pinned_allocation.owner);
      params = flex::createDmaParamsWithPinnedBuffer(
          pinned_allocation.buffer, pinned_allocation.offset, host_capacity,
          device_address->total_size(), host2device, device_address,
          std::move(dci_ptr),
          /*use_compute_pipeline=*/false,
          /*pipeline_barrier=*/false,
          /*skip_hazard=*/false, std::move(host_lifetime));
    } else {
      params = flex::createDmaParamsWithHostCapacity(
          cpu_ptr, device_address->total_size(), host2device, device_address,
          host_capacity, std::move(dci_ptr),
          /*iova=*/nullptr,
          /*use_compute_pipeline=*/false,
          /*pipeline_barrier=*/false,
          /*skip_hazard=*/false, std::move(host_lifetime));
    }
    params->resource_owner = std::move(resource_owner);
    try {
      launchD2H(params);
    }
    catch (...) {
      flex::destroyDmaParams(params);
      throw;
    }
    flex::destroyDmaParams(params);
  }
}

void SpyreStream::launchH2D(flex::DmaParams* params) const {
  if (admission_test_probe && admission_test_probe->reject_h2d) {
    throw std::runtime_error("injected DMA admission rejection");
  }
  TORCH_DCHECK_EQ(static_cast<int>(params->getType()),
                  static_cast<int>(flex::RuntimeOperationType::H2D))
      << "launchH2D called with params tagged as D2H — check createDmaParams' "
         "to_device argument";
  RECORD_FUNCTION("launch::H2D", {});
  resolveRuntimeHandle()->launchOperation(params);
  if (admission_test_probe) ++admission_test_probe->separate_h2d;
}

void SpyreStream::launchD2H(flex::DmaParams* params) const {
  if (admission_test_probe && admission_test_probe->reject_d2h) {
    throw std::runtime_error("injected DMA admission rejection");
  }
  TORCH_DCHECK_EQ(static_cast<int>(params->getType()),
                  static_cast<int>(flex::RuntimeOperationType::D2H))
      << "launchD2H called with params tagged as H2D — check createDmaParams' "
         "to_device argument";
  RECORD_FUNCTION("launch::D2H", {});
  resolveRuntimeHandle()->launchOperation(params);
}

void SpyreStream::launchCompute(flex::ComputeParams* params) const {
  RECORD_FUNCTION("launch::Compute", {});
  resolveRuntimeHandle()->launchOperation(params);
  if (admission_test_probe && !params->program_corrections.empty()) {
    ++admission_test_probe->compound_computes;
  }
}

void SpyreStream::launchHostCallback(flex::HostCallbackParams* params) const {
  RECORD_FUNCTION("launch::HostCallback", {});
  resolveRuntimeHandle()->launchOperation(params);
}

void SpyreStream::launchFillAsync(flex::FillAsyncParams* params) const {
  RECORD_FUNCTION("launch::Memset", {});
  resolveRuntimeHandle()->launchOperation(params);
}

void SpyreStream::launchCopyRaw(flex::CopyRawParams* params) const {
  RECORD_FUNCTION("launch::CopyRaw", {});
  resolveRuntimeHandle()->launchOperation(params);
}

flex::HostComputeBuffer* SpyreStream::launchHostCompute(
    flex::HostComputeParams* params) const {
  RECORD_FUNCTION("launch::HostCompute", {});
  return resolveRuntimeHandle()->launchOperation(params);
}

flex::HostAdmissionHandle SpyreStream::reserveHostAdmission(
    size_t max_tasks, size_t max_bytes) const {
  return resolveRuntimeHandle()->reserveHostAdmission(max_tasks, max_bytes);
}

LaunchContext SpyreStream::captureLaunchInputs(
    const JobPlan& plan, const std::vector<at::Tensor>& args,
    std::vector<SymbolicArg> symbolic_args) {
  LaunchContext ctx;
  ctx.resources = std::make_shared<LaunchResources>();
  ctx.resources->program = plan.program_storage;
  ctx.symbolic_args = std::move(symbolic_args);
  for (size_t i = 0; i < args.size(); ++i) {
    TORCH_CHECK(args[i].is_privateuseone(), "SpyreStream::launch: argument ", i,
                " must be on Spyre device, got ", args[i].device());
    // Storage remains stable even if the caller changes the TensorImpl after
    // admission. Address descriptors are copied; the allocation stays owned
    // by this native Storage token through its final consumer.
    ctx.resources->tensor_storage.push_back(args[i].storage());
    ctx.resources->tensor_addresses.push_back(
        std::make_shared<flex::CompositeAddress>(
            get_composite_address(args[i])->clone_non_owning()));
  }
  if (ctx.symbolic_args.empty()) {
    for (const auto& address : ctx.resources->tensor_addresses) {
      ctx.resolved_symbolic_args.push_back(address.get());
    }
  } else {
    ctx.resolved_symbolic_args =
        JobPlanStepHostCompute::resolveSymbolicArgs(args, ctx.symbolic_args);
    for (size_t i = 0; i < ctx.symbolic_args.size(); ++i) {
      const auto& arg = ctx.symbolic_args[i];
      if (arg.kind == SymbolicArgKind::kAddress) {
        ctx.resolved_symbolic_args[i] =
            ctx.resources->tensor_addresses.at(arg.tensor_id).get();
      }
    }
  }
  return ctx;
}

void SpyreStream::launch(const JobPlan& plan,
                         const std::vector<at::Tensor>& args,
                         std::vector<SymbolicArg> symbolic_args) const {
  launch(plan, captureLaunchInputs(plan, args, std::move(symbolic_args)));
}

void SpyreStream::launch(const JobPlan& plan, LaunchContext ctx) const {
  // Two-stream overlap topology:
  //   S_dev  = this stream (the default) — Compute (+ D2H).
  //   S_prep = the persistent host-compute stream — HostCompute + separate H2D.
  // Batched correction uploads instead travel with their compute on S_dev.
  // HostCompute and its consumer retain owned inputs and correction state.
  // S_dev compute can overlap preparation for subsequent launches. Every op
  // keeps pipeline_barrier=true (per-stream FIFO). S_prep must be the same
  // persistent flex handle each launch: getHostComputeStreamById is a pure
  // lookup of the handle registered once in initializeStreamPoolImpl.
  const SpyreStream& s_dev = *this;
  const SpyreStream s_prep =
      getHostComputeStreamById(kHostComputeStreamStartPerDevice, device());

  const size_t max_corrections =
      s_dev.resolveRuntimeHandle()->maxProgramCorrections();

  // Allocate the job's dynamic region for this execution only. Unlike
  // plan.job_allocation (allocated during PrepareKernel, alive for the
  // JobPlan's lifetime), this is carved fresh per launch and released once the
  // device is done with it — each Compute step keeps a refcount through its
  // flex completion callback, so the last one to finish frees it.
  //
  // CompilerReserved selects flex's dedicated segment-6 region, which holds the
  // dynamic program; Program uses the separate segment-7 region.
  if (plan.dynamic_size > 0) {
    auto& allocator = SpyreAllocator::instance();
    flex::AllocationDirective directive(flex::PlacementPolicy::Bind, {},
                                        std::nullopt,
                                        flex::MemoryType::CompilerReserved);
    ctx.dynamic_alloc = std::make_shared<c10::DataPtr>(
        allocator.allocate(plan.dynamic_size, directive));
    ctx.resources->dynamic_alloc = ctx.dynamic_alloc;
  }

  // Split Prep-role steps onto S_prep only when the flex tracker is on; flex
  // then inserts the cross-stream edges. Off = every step on S_dev (the
  // single-stream floor). Routing keys on role(), so all-Dev plans never split.
  // This switch controls stream splitting only: eligible correction batching is
  // enabled in both topologies, including the single-stream path.
  const bool should_split = get_hazard_tracker_enabled();
  const SpyreStream& producer = should_split ? s_prep : s_dev;
  auto* producer_handle = producer.resolveRuntimeHandle();
  const size_t arena_capacity = producer_handle->correctionArenaCapacity();
  struct CorrectionAdmission {
    bool batch = false;
    size_t upload_bytes = 0;
  };
  std::vector<CorrectionAdmission> admissions(plan.steps.size());
  // Validate every size before reserving or submitting anything. An oversized
  // compound group uses separate uploads, each with a supported reservation.
  size_t host_tasks = 0;
  size_t staging_bytes = 0;
  for (const auto& step : plan.steps) {
    size_t bytes = 0;
    if (const auto* host =
            dynamic_cast<const JobPlanStepHostCompute*>(step.get())) {
      producer_handle->validateCorrectionSizes({host->correctionSize()});
      bytes = host->correctionSize();
      ++host_tasks;
    } else if (const auto* h2d =
                   dynamic_cast<const JobPlanStepH2D*>(step.get())) {
      const size_t extent = h2d->transferSize();
      TORCH_CHECK(extent <= std::numeric_limits<size_t>::max() / 2,
                  "JobPlan raw H2D staging size overflow");
      bytes = 2 * extent;
      ++host_tasks;
    }
    TORCH_CHECK(bytes <= std::numeric_limits<size_t>::max() - staging_bytes,
                "JobPlan host staging size overflow");
    staging_bytes += bytes;
  }
  // One complete quota reservation covers corrections and any standalone raw
  // H2D preparation. Typed correction uploads require no CPU preparation.
  const auto groups =
      planCorrectionGroups(plan, max_corrections, arena_capacity);
  for (const auto& group : groups) {
    for (size_t index = 0; index < group.sizes.size(); ++index) {
      auto& admission = admissions[group.begin + index];
      admission.batch = group.batch;
      admission.upload_bytes = static_cast<const JobPlanStepHostCompute*>(
                                   plan.steps[group.begin + index].get())
                                   ->prepareUploadSize(ctx, group.batch);
    }
  }
  ctx.host_admission = reserveHostAdmission(host_tasks, staging_bytes);
  // Claim a logical transaction with only a short physical mutex hold.
  // Groups are acquired just in time: earlier consumers have already been
  // admitted before a later group can wait for their leases to become free.
  if (admission_test_probe) {
    admission_test_probe->resources = ctx.resources;
    admission_test_probe->ticket = ctx.host_admission;
    admission_test_probe->requested_tasks = host_tasks;
    admission_test_probe->requested_bytes = staging_bytes;
  }
  LaunchAdmissionTurn program_turn(plan.program_storage->admission);
  LaunchAdmissionTurn producer_turn(
      producerAdmissionState(producer, producer_handle), true);
  PendingCorrectionCleanup pending_cleanup{ctx};
  if (admission_test_probe) admission_test_probe->enterProducer();
  size_t next_group = 0;
  size_t group_begin = 0;
  size_t group_end = 0;
  flex::CorrectionReservationHandle active_group;
  for (size_t i = 0; i < plan.steps.size(); ++i) {
    const auto& step = plan.steps[i];
    const auto kind = classifyStep(*step);
    TORCH_INTERNAL_ASSERT_DEBUG_ONLY(kind != StepKind::HostCompute ||
                                     step->role() == StreamRole::Prep);
    TORCH_INTERNAL_ASSERT_DEBUG_ONLY(kind != StepKind::Compute ||
                                     step->role() == StreamRole::Dev);
    if (next_group < groups.size() && groups[next_group].begin == i) {
      const auto& group = groups[next_group++];
      active_group = producer_handle->reserveCorrections(group.sizes);
      group_begin = group.begin;
      group_end = group.begin + group.sizes.size();
    }
    if (kind == StepKind::HostCompute) {
      ctx.batch_program_corrections = admissions[i].batch;
      ctx.correction_reservation = active_group;
      ctx.correction_index = i - group_begin;
      ctx.correction_upload_bytes = admissions[i].upload_bytes;
    }
    const SpyreStream& target =
        (should_split && step->role() == StreamRole::Prep) ? s_prep : s_dev;
    step->construct(ctx, target);
    if (kind == StepKind::HostCompute && admission_test_probe) {
      admission_test_probe->afterHost();
    }
    ctx.correction_reservation.reset();
    if (i + 1 == group_end) active_group.reset();
  }
  TORCH_CHECK(ctx.program_corrections.empty(),
              "Program correction has no consuming compute step");
}

DmaRejectionTestResult testRejectedDmaLifetimes(
    const JobPlan& backing_plan, const std::string& kind,
    const std::vector<at::Tensor>& args) {
  JobPlan plan;
  const JobPlan* target = &plan;
  plan.program_storage = backing_plan.program_storage;
  auto host = std::make_shared<HostBuffer>(128);
  const auto& address = backing_plan.job_allocation.at(0);
  const auto& chunk = address.chunks().at(0);
  auto view = [&] {
    return flex::CompositeAddress(
        flex::Chunk(chunk.addr, 128, chunk.domain_id));
  };
  if (kind == "H2D") {
    plan.steps.push_back(std::make_unique<JobPlanStepH2D>(host, view()));
  } else if (kind == "D2HProgram") {
    plan.steps.push_back(std::make_unique<JobPlanStepD2H>(view(), host, 128));
  } else if (kind == "D2HTensor") {
    plan.steps.push_back(
        std::make_unique<JobPlanStepD2H>(uint64_t{0}, host, 128));
  } else {
    TORCH_CHECK(kind == "FinalD2H", "Unknown DMA rejection test kind");
    TORCH_CHECK(std::getenv("FLEX_COMPUTE") &&
                    std::string(std::getenv("FLEX_COMPUTE")) == "NULL" &&
                    std::getenv("FLEX_DEVICE") &&
                    std::string(std::getenv("FLEX_DEVICE")) == "MOCK1p0",
                "Synthetic admission tests require MOCK1p0 and NULL compute");
    target = &backing_plan;
  }
  // D2H itself has no host-preparation quota; the later H2D ensures its
  // rejected params carry the same nonempty whole-launch ticket.
  if (kind != "H2D") {
    plan.steps.push_back(std::make_unique<JobPlanStepH2D>(host, view()));
  }
  AdmissionTestProbe probe;
  probe.reject_h2d = kind != "FinalD2H";
  probe.reject_d2h = true;
  DmaRejectionTestResult result;
  const auto stream = getCurrentStream();
  {
    ScopedAdmissionTestProbe observer(&probe);
    try {
      stream.launch(*target, args);
    }
    catch (const std::exception& error) {
      result.error = error.what();
    }
  }
  stream.synchronize();
  if (get_hazard_tracker_enabled()) {
    getHostComputeStreamById(kHostComputeStreamStartPerDevice, stream.device())
        .synchronize();
  }
  result.resources_released = probe.resources.expired();
  result.ticket_released = probe.ticket.expired();
  result.ticket_reacquired = false;
  // Avoid converting the expected pre-fix leak into a hanging regression.
  if (result.ticket_released) {
    auto replacement = stream.reserveHostAdmission(probe.requested_tasks,
                                                   probe.requested_bytes);
    result.ticket_reacquired = static_cast<bool>(replacement);
  }
  return result;
}

CrossProgramAdmissionTestResult testCrossProgramAdmission(
    const JobPlan& first, const JobPlan& second) {
  TORCH_CHECK(std::getenv("FLEX_COMPUTE") &&
                  std::string(std::getenv("FLEX_COMPUTE")) == "NULL" &&
                  std::getenv("FLEX_DEVICE") &&
                  std::string(std::getenv("FLEX_DEVICE")) == "MOCK1p0",
              "Synthetic admission tests require MOCK1p0 and NULL compute");
  const auto stream = getCurrentStream();
  const auto producer =
      get_hazard_tracker_enabled()
          ? getHostComputeStreamById(kHostComputeStreamStartPerDevice,
                                     stream.device())
          : stream;
  flex::RuntimeStream* producer_handle;
  size_t backend_capacity;
  {
    auto& pool = getStreamPool();
    std::shared_lock<std::shared_mutex> lock(pool.mutex);
    producer_handle = pool.stream_handle_map.at(producer.id());
    backend_capacity =
        pool.stream_handle_map.at(stream.id())->maxProgramCorrections();
  }
  stream.synchronize();
  producer.synchronize();
  CrossProgramAdmissionTestResult result{};
  result.backend_capacity = backend_capacity;
  result.arena_capacity = producer_handle->correctionArenaCapacity();
  result.arena_busy_slots_before =
      producer_handle->correctionArenaUsage().busy_slots;
  AdmissionTestProbe first_probe, second_probe;
  first_probe.pause_first_host = true;
  second_probe.gate_before_groups = true;
  auto first_ctx = SpyreStream::captureLaunchInputs(first, {});
  auto second_ctx = SpyreStream::captureLaunchInputs(second, {});
  std::thread first_thread, second_thread;
  auto join = [&] {
    first_probe.release(false);
    second_probe.release(!result.producer_serialized);
    if (first_thread.joinable()) first_thread.join();
    if (second_thread.joinable()) second_thread.join();
  };
  try {
    first_thread = std::thread([&] {
      ScopedAdmissionTestProbe observer(&first_probe);
      try {
        stream.launch(first, std::move(first_ctx));
      }
      catch (const std::exception& error) {
        result.first_error = error.what();
      }
      first_probe.finish();
    });
    {
      std::unique_lock<std::mutex> lock(first_probe.mutex);
      TORCH_CHECK(
          first_probe.cv.wait_for(lock, std::chrono::seconds(10),
                                  [&] {
                                    return first_probe.first_host_paused ||
                                           first_probe.finished;
                                  }) &&
              first_probe.first_host_paused,
          "First launch did not reach the producer pause");
    }
    second_thread = std::thread([&] {
      ScopedAdmissionTestProbe observer(&second_probe);
      try {
        stream.launch(second, std::move(second_ctx));
      }
      catch (const std::exception& error) {
        result.second_error = error.what();
      }
      second_probe.finish();
    });
    {
      std::unique_lock<std::mutex> lock(second_probe.mutex);
      TORCH_CHECK(
          second_probe.cv.wait_for(lock, std::chrono::seconds(10),
                                   [&] {
                                     return second_probe.producer_waiting ||
                                            second_probe.producer_entered ||
                                            second_probe.finished;
                                   }),
          "Second launch did not reach the producer turn");
      result.producer_serialized =
          second_probe.producer_waiting && !second_probe.producer_entered;
    }
    // The pre-fix B caller is gated before creating any arena request. Abort
    // it on the expected red path so the test exposes ordering without hang.
    join();
  }
  catch (...) {
    join();
    throw;
  }
  stream.synchronize();
  producer.synchronize();
  result.compound_computes =
      first_probe.compound_computes + second_probe.compound_computes;
  result.separate_h2d = first_probe.separate_h2d + second_probe.separate_h2d;
  for (const JobPlan* plan : {&first, &second}) {
    const auto* readback =
        dynamic_cast<const JobPlanStepD2H*>(plan->steps.back().get());
    TORCH_CHECK(readback, "Admission test plan requires a final D2H readback");
    const auto buffer = readback->hostBuffer();
    result.readbacks.emplace_back(static_cast<const char*>(buffer->data()),
                                  buffer->size());
  }
  const auto usage = producer_handle->correctionArenaUsage();
  result.arena_busy_slots = usage.busy_slots;
  result.arena_waiting_groups = usage.waiting_groups;
  result.scheduler_pending_tasks = flex::RuntimeContext::getInstance()
                                       ->asyncHostStats()
                                       .scheduler_pending_tasks;
  return result;
}

void initializeStreamPoolImpl(c10::DeviceIndex device_index) {
  auto& pool = getStreamPool();
  std::unique_lock<std::shared_mutex> lock(pool.mutex);

  // Check that this is the first and only device initialization
  TORCH_CHECK(!pool.initialized,
              "initializeStreamPoolImpl already called with device_index ",
              static_cast<int>(pool.initialized_device_index),
              "; cannot reinitialize with device_index ",
              static_cast<int>(device_index));
  pool.initialized = true;
  pool.initialized_device_index = device_index;

  // Initialize mapping from StreamId → RuntimeStream*.
  // RuntimeStream instances are owned by GlobalRuntime.
  // StreamPool only stores non-owning pointers for lookup.
  auto runtime = GlobalRuntime::get();

  // Register default stream (ID 0).
  pool.stream_handle_map[0] = runtime->getDefaultStream();

  // Register host compute streams (IDs 65+)
  int num_host_streams = getNumHostComputeStreams();
  pool.host_compute_streams[device_index].reserve(num_host_streams);
  for (int i = 0; i < num_host_streams; ++i) {
    c10::StreamId sid = kHostComputeStreamStartPerDevice + i;
    // Create the flex handle only if this stream id has not been registered
    // yet. stream_handle_map is keyed by stream id, not device, so when the
    // pool is initialized under more than one device index in the same process
    // (all mapping to the same runtime) the handle is created once and reused.
    TORCH_CHECK(
        pool.stream_handle_map.find(sid) == pool.stream_handle_map.end(),
        "Host compute stream id ", sid,
        " is already registered; only one Spyre device per process is "
        "supported.");
    pool.stream_handle_map[sid] =
        runtime->createStream(flex::RuntimeStreamPriority::NORMAL,
                              flex::RuntimeStreamMode::STRICT_ORDERING,
                              /*track_hazards=*/get_hazard_tracker_enabled());
    pool.host_compute_streams[device_index].push_back(sid);
  }
  pool.next_host_compute_idx[device_index] = 0;

  // Initialize low priority streams (IDs 1 to kStreamsPerDevice)
  pool.low_priority_streams[device_index].reserve(kStreamsPerDevice);
  for (int i = 1; i <= kStreamsPerDevice; ++i) {
    pool.low_priority_streams[device_index].push_back(i);
  }
  pool.next_low_priority_idx[device_index] = 0;

  pool.high_priority_streams[device_index].reserve(
      kHighPriorityStreamsPerDevice);
  for (int i = 1; i <= kHighPriorityStreamsPerDevice; ++i) {
    pool.high_priority_streams[device_index].push_back(kStreamsPerDevice + i);
  }
  pool.next_high_priority_idx[device_index] = 0;
}

void initializeStreamPool(c10::DeviceIndex device_index) {
  auto& pool = getStreamPool();
  std::call_once(pool.device_init_flags[device_index], initializeStreamPoolImpl,
                 device_index);
}

SpyreStream getDefaultStream(c10::Device device) {
  if (device.index() == -1) {
    device = c10::Device(c10::DeviceType::PrivateUse1, SpyreGuardImpl::tls_idx);
  }
  initializeStreamPool(device.index());
  return SpyreStream(c10::Stream(c10::Stream::DEFAULT, device));
}

flex::RuntimeStream* getDefaultStreamRuntimeHandle(c10::Device device) {
  if (device.index() == -1) {
    device = c10::Device(c10::DeviceType::PrivateUse1, SpyreGuardImpl::tls_idx);
  }
  initializeStreamPool(device.index());

  auto& pool = getStreamPool();
  std::shared_lock<std::shared_mutex> lock(pool.mutex);
  auto it = pool.stream_handle_map.find(0);
  TORCH_CHECK(it != pool.stream_handle_map.end(),
              "Default stream handle not initialized for device ",
              device.index());
  return it->second;
}

SpyreStream getCurrentStream(c10::Device device) {
  if (device.index() == -1) {
    device = c10::Device(c10::DeviceType::PrivateUse1, SpyreGuardImpl::tls_idx);
  }

  auto it = current_streams.find(device.index());
  if (it == current_streams.end()) {
    return getDefaultStream(device);
  }

  return SpyreStream(c10::Stream(c10::Stream::UNSAFE, device, it->second));
}

SpyreStream setCurrentStream(SpyreStream stream) {
  auto device = stream.device();
  auto old_stream = getCurrentStream(device);
  current_streams[device.index()] = stream.id();
  return old_stream;
}

SpyreStream getHostComputeStream(c10::Device device) {
  if (device.index() == -1) {
    device = c10::Device(c10::DeviceType::PrivateUse1, SpyreGuardImpl::tls_idx);
  }

  // Ensure runtime is initialized before creating streams
  // This is critical when this is called before any tensor operations
  startRuntime();

  initializeStreamPool(device.index());

  auto& pool = getStreamPool();
  std::unique_lock<std::shared_mutex> lock(pool.mutex);

  auto& streams = pool.host_compute_streams[device.index()];
  auto& idx = pool.next_host_compute_idx[device.index()];

  c10::StreamId stream_id = streams[idx];
  idx = (idx + 1) % streams.size();

  return SpyreStream(c10::Stream(c10::Stream::UNSAFE, device, stream_id));
}

SpyreStream getHostComputeStreamById(c10::StreamId id, c10::Device device) {
  if (device.index() == -1) {
    device = c10::Device(c10::DeviceType::PrivateUse1, SpyreGuardImpl::tls_idx);
  }

  // Ensure runtime is initialized before creating streams
  // This is critical when this is called before any tensor operations
  startRuntime();

  initializeStreamPool(device.index());

  const c10::StreamId end =
      kHostComputeStreamStartPerDevice + getNumHostComputeStreams();
  TORCH_CHECK(id >= kHostComputeStreamStartPerDevice && id < end,
              "getHostComputeStreamById: stream id ", id,
              " is not a host compute stream id (valid range [",
              kHostComputeStreamStartPerDevice, ", ", end, "))");

  return SpyreStream(c10::Stream(c10::Stream::UNSAFE, device, id));
}

SpyreStream getStreamFromPool(c10::Device device, int priority) {
  if (device.index() == -1) {
    device = c10::Device(c10::DeviceType::PrivateUse1, SpyreGuardImpl::tls_idx);
  }

  // Ensure runtime is initialized before creating streams
  // This is critical when torch.Stream() is called before any tensor operations
  startRuntime();

  initializeStreamPool(device.index());

  auto& pool = getStreamPool();
  std::unique_lock<std::shared_mutex> lock(pool.mutex);

  c10::StreamId stream_id;
  if (priority == 0) {
    // Low priority stream - round-robin from low priority pool
    auto& streams = pool.low_priority_streams[device.index()];
    auto& idx = pool.next_low_priority_idx[device.index()];

    stream_id = streams[idx];
    idx = (idx + 1) % streams.size();

  } else {
    // High priority stream - round-robin from high priority pool
    auto& streams = pool.high_priority_streams[device.index()];
    auto& idx = pool.next_high_priority_idx[device.index()];

    stream_id = streams[idx];
    idx = (idx + 1) % streams.size();
  }

  // Create corresponding flex stream handle (if not exists)
  if (pool.stream_handle_map.find(stream_id) == pool.stream_handle_map.end()) {
    auto runtime = GlobalRuntime::get();
    flex::RuntimeStreamPriority streamPriority =
        priority < 0 ? flex::RuntimeStreamPriority::HIGH
                     : flex::RuntimeStreamPriority::NORMAL;
    flex::RuntimeStream* flex_handle = runtime->createStream(
        streamPriority, flex::RuntimeStreamMode::STRICT_ORDERING,
        /*track_hazards=*/get_hazard_tracker_enabled());
    pool.stream_handle_map[stream_id] = flex_handle;
  }

  return SpyreStream(c10::Stream(c10::Stream::UNSAFE, device, stream_id));
}

void synchronizeDevice(c10::optional<c10::Device> device) {
  auto sync_one_device = [](c10::Device dev) {
    if (dev.index() == -1) {
      dev = c10::Device(c10::DeviceType::PrivateUse1, SpyreGuardImpl::tls_idx);
    }
    const auto device_index = dev.index();

    std::vector<flex::RuntimeStream*> handles_to_sync;
    {
      auto& pool = getStreamPool();
      std::shared_lock<std::shared_mutex> lock(pool.mutex);

      // Default stream (ID 0) is always present when the pool is initialized
      auto default_it = pool.stream_handle_map.find(0);
      if (default_it != pool.stream_handle_map.end()) {
        handles_to_sync.push_back(default_it->second);
      }

      auto collect = [&](auto& stream_map) {
        auto it = stream_map.find(device_index);
        if (it == stream_map.end()) return;
        for (auto sid : it->second) {
          auto h = pool.stream_handle_map.find(sid);
          if (h != pool.stream_handle_map.end()) {
            handles_to_sync.push_back(h->second);
          }
        }
      };
      collect(pool.low_priority_streams);
      collect(pool.high_priority_streams);
      collect(pool.host_compute_streams);
    }  // lock released

    c10::DeviceGuard guard(dev);
    for (auto handle : handles_to_sync) {
      handle->synchronize();
    }
  };
  if (device.has_value()) {
    sync_one_device(device.value());
  } else {
    sync_one_device(
        c10::Device(c10::DeviceType::PrivateUse1, SpyreGuardImpl::tls_idx));
  }
}

const char* SpyreStreamGetErrorString(SpyreStreamError error) noexcept {
  switch (error) {
    case SpyreStreamError::Success:
      return "Success";
    case SpyreStreamError::Shutdown:
      return "Shutdown";
    default:
      return "Unknown";
  }
}

SpyreStreamError SpyreStreamGetError(const SpyreStream& stream) {
  return stream.getError();
}

SpyreDeviceState SpyreGetDeviceState() {
  auto runtime = GlobalRuntime::get();
  if (!runtime) {
    return SpyreDeviceState::NotInitialized;
  }
  // NOTE: intentionally uses RuntimeContext::hasStreamError() (one locked
  // iteration) instead of rolling up SpyreStreamGetError per stream. These
  // agree only while both reduce to needsShutdown().
  // TODO(#3365): once flex exposes typed per-stream codes, roll up via
  // SpyreStreamGetError so the aggregate (and the pytest skip reason) can
  // surface the actual fault class.
  if (runtime->hasStreamError()) {
    return SpyreDeviceState::StreamError;
  }
  return SpyreDeviceState::Ok;
}

}  // namespace spyre
