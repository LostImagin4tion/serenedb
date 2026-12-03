////////////////////////////////////////////////////////////////////////////////
/// DISCLAIMER
///
/// Copyright 2026 SereneDB GmbH, Berlin, Germany
/// Licensed under the Apache License, Version 2.0 (the "License");
/// you may not use this file except in compliance with the License.
/// You may obtain a copy of the License at
///     http://www.apache.org/licenses/LICENSE-2.0
/// Unless required by applicable law or agreed to in writing, software
/// distributed under the License is distributed on an "AS IS" BASIS,
/// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
/// See the License for the specific language governing permissions and
/// limitations under the License.
///
/// Copyright holder is SereneDB GmbH, Berlin, Germany
////////////////////////////////////////////////////////////////////////////////

#include "bridge.hpp"

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string_view>
#include <utility>

#include "faiss/gpu/GpuIndexFlat.h"
#include "faiss/gpu/GpuResources.h"
#include "faiss/gpu/StandardGpuResources.h"
#include "faiss/gpu/utils/DeviceUtils.h"
#include "faiss/impl/FaissAssert.h"
#include "gather.hpp"
#include "panorama.hpp"

namespace {

constexpr size_t kMiB = 1024 * 1024;
constexpr size_t kLargeSampleCacheBytes = 3072 * kMiB;
std::atomic<size_t> large_sample_bytes{0};

std::shared_ptr<faiss::gpu::GpuResources> MakeResources(
  size_t temporary = 64 * kMiB, size_t pinned = 16 * kMiB) {
  faiss::gpu::StandardGpuResources resources;
  resources.setTempMemory(temporary);
  resources.setPinnedMemory(pinned);
  return resources.getResources();
}

void CheckRuntime(cudaError_t status, const char* operation) {
  FAISS_THROW_IF_NOT_FMT(status == cudaSuccess, "%s: %s", operation,
                         cudaGetErrorString(status));
}

void CheckBlas(cublasStatus_t status, const char* operation) {
  FAISS_THROW_IF_NOT_FMT(status == CUBLAS_STATUS_SUCCESS, "%s: %s", operation,
                         cublasGetStatusString(status));
}

class LargeTrainingSample {
 public:
  LargeTrainingSample() = default;
  LargeTrainingSample(const LargeTrainingSample&) = delete;
  LargeTrainingSample& operator=(const LargeTrainingSample&) = delete;
  ~LargeTrainingSample() { Release(); }

  bool Allocate(int device, size_t bytes) {
    FAISS_ASSERT(!_data);
    auto used = large_sample_bytes.load(std::memory_order_relaxed);
    do {
      if (bytes > kLargeSampleCacheBytes - used) {
        return false;
      }
    } while (!large_sample_bytes.compare_exchange_weak(
      used, used + bytes, std::memory_order_relaxed));

    void* data = nullptr;
    const auto status = cudaMalloc(&data, bytes);
    if (status != cudaSuccess) {
      large_sample_bytes.fetch_sub(bytes, std::memory_order_relaxed);
      if (status == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return false;
      }
      CheckRuntime(status, "Allocating the large IVF training sample");
    }
    _data = data;
    _device = device;
    _bytes = bytes;
    return true;
  }

  void Release() noexcept {
    if (_data) {
      faiss::gpu::DeviceScope scope{_device};
      const auto status = cudaFree(_data);
      FAISS_ASSERT_FMT(status == cudaSuccess,
                       "Releasing IVF training sample: %s",
                       cudaGetErrorString(status));
      large_sample_bytes.fetch_sub(_bytes, std::memory_order_relaxed);
      _data = nullptr;
    }
  }

  void* Get() const noexcept { return _data; }

 private:
  void* _data = nullptr;
  size_t _bytes = 0;
  int _device = 0;
};

void SetError(sdb_ivf_cuda_error& error, std::string_view message) noexcept {
  const auto size = std::min(message.size(), sizeof(error.message) - 1);
  std::copy_n(message.data(), size, error.message);
  error.message[size] = '\0';
}

auto Call(sdb_ivf_cuda_error& error, auto operation) noexcept
  -> decltype(operation()) {
  try {
    return operation();
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
  } catch (...) {
    SetError(error, "Unknown FAISS GPU error");
  }
  return {};
}

}  // namespace

struct sdb_ivf_cuda_index {
  explicit sdb_ivf_cuda_index(int32_t dimensions)
    : index{MakeResources(), dimensions} {}

  const float* SearchVectors(int64_t count, const float* vectors) {
    if (!training_host || vectors != training_host || count != training_count ||
        count <= 0) {
      return vectors;
    }
    if (const auto* cached = static_cast<const float*>(large_sample.Get())) {
      return cached;
    }
    if (const auto* cached = static_cast<const float*>(training_device.get())) {
      return cached;
    }
    const auto bytes = static_cast<size_t>(count) * index.d * sizeof(float);
    if (training_paged) {
      training_stats.paged_sample_bytes += bytes;
      return vectors;
    }
    const auto resources = index.getResources();
    const auto device = index.getDevice();
    const bool large = bytes >= index.getMinPagingSize();
    static const bool cache_large =
      std::getenv("SDB_IVF_CUDA_LARGE_TRAIN_CACHE") != nullptr;
    faiss::gpu::DeviceScope scope{device};
    const auto stream = resources->getDefaultStream(device);
    void* destination;
    if (large) {
      training_stats.largest_sample_bytes =
        std::max<uint64_t>(training_stats.largest_sample_bytes, bytes);
      if (!cache_large || !large_sample.Allocate(device, bytes)) {
        training_stats.large_cache_fallbacks += cache_large ? 1 : 0;
        training_paged = true;
        training_stats.paged_sample_bytes += bytes;
        return vectors;
      }
      destination = large_sample.Get();
      training_stats.large_sample_bytes += bytes;
      ++training_stats.large_sample_uploads;
    } else {
      training_device = resources->allocMemoryHandle(
        {faiss::gpu::AllocType::Other, device,
         faiss::gpu::MemorySpace::Temporary, stream, bytes});
      destination = training_device.get();
      training_stats.small_sample_bytes += bytes;
    }
    CheckRuntime(cudaMemcpyAsync(destination, vectors, bytes,
                                 cudaMemcpyHostToDevice, stream),
                 "Uploading IVF training sample");
    return static_cast<const float*>(destination);
  }

  faiss::gpu::GpuIndexFlatIP index;
  const float* training_host = nullptr;
  int64_t training_count = 0;
  bool training_paged = false;
  faiss::gpu::GpuMemoryReservation training_device;
  LargeTrainingSample large_sample;
  sdb_ivf_cuda_training_stats training_stats{};
};

struct sdb_ivf_cuda_pca {
  sdb_ivf_cuda_pca(int32_t dimensions, int32_t capacity, const float* rotation)
    : dimensions{dimensions},
      capacity{capacity},
      resources{MakeResources(0, 0)} {
    FAISS_THROW_IF_NOT(dimensions > 0 && capacity > 0 && rotation);
    faiss::gpu::DeviceScope scope{kDevice};
    stream = resources->getDefaultStream(kDevice);
    handle = resources->getBlasHandle(kDevice);
    CheckBlas(cublasSetStream(handle, stream), "Setting PCA stream");
    CheckBlas(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH),
              "Setting PCA FP32 math mode");
    matrix = Allocate(dimensions);
    input = Allocate(capacity);
    output = Allocate(capacity);
    CheckRuntime(cudaMemcpyAsync(matrix.get(), rotation, Bytes(dimensions),
                                 cudaMemcpyHostToDevice, stream),
                 "Uploading PCA matrix");
    CheckRuntime(cudaStreamSynchronize(stream),
                 "Waiting for PCA matrix upload");
  }

  void Apply(int32_t count, const float* vectors, float* result) {
    FAISS_THROW_IF_NOT(count > 0 && count <= capacity && vectors && result);
    faiss::gpu::DeviceScope scope{kDevice};
    const auto bytes = Bytes(count);
    constexpr float one = 1.f;
    constexpr float zero = 0.f;
    CheckRuntime(cudaMemcpyAsync(input.get(), vectors, bytes,
                                 cudaMemcpyHostToDevice, stream),
                 "Uploading PCA vectors");
    try {
      CheckBlas(
        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, dimensions, count,
                    dimensions, &one, static_cast<const float*>(matrix.get()),
                    dimensions, static_cast<const float*>(input.get()),
                    dimensions, &zero, static_cast<float*>(output.get()),
                    dimensions),
        "Applying PCA rotation");
      CheckRuntime(cudaMemcpyAsync(result, output.get(), bytes,
                                   cudaMemcpyDeviceToHost, stream),
                   "Downloading PCA vectors");
    } catch (...) {
      cudaStreamSynchronize(stream);
      throw;
    }
    CheckRuntime(cudaStreamSynchronize(stream), "Waiting for PCA vectors");
  }

 private:
  static constexpr int kDevice = 0;

  size_t Bytes(int32_t count) const {
    return static_cast<size_t>(count) * dimensions * sizeof(float);
  }

  faiss::gpu::GpuMemoryReservation Allocate(int32_t count) {
    return resources->allocMemoryHandle({faiss::gpu::AllocType::Other, kDevice,
                                         faiss::gpu::MemorySpace::Device,
                                         stream, Bytes(count)});
  }

  int32_t dimensions;
  int32_t capacity;
  std::shared_ptr<faiss::gpu::GpuResources> resources;
  cudaStream_t stream = nullptr;
  cublasHandle_t handle = nullptr;
  faiss::gpu::GpuMemoryReservation matrix;
  faiss::gpu::GpuMemoryReservation input;
  faiss::gpu::GpuMemoryReservation output;
};

struct sdb_ivf_cuda_vectors {
  sdb_ivf_cuda_vectors(int32_t dimensions, int64_t capacity, int32_t batch)
    : dimensions{dimensions},
      capacity{capacity},
      batch{batch},
      resources{MakeResources(0, 0)} {
    FAISS_THROW_IF_NOT(dimensions > 0 && capacity > 0 && batch > 0);
    faiss::gpu::DeviceScope scope{kDevice};
    stream = resources->getDefaultStream(kDevice);
    handle = resources->getBlasHandle(kDevice);
    CheckBlas(cublasSetStream(handle, stream), "Setting resident stream");
    CheckBlas(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH),
              "Setting resident FP32 math mode");
    order = Allocate(static_cast<size_t>(batch) * sizeof(uint32_t));
    gathered = Allocate(Bytes(batch));
    rotated = Allocate(Bytes(batch));
    const auto status = cudaMalloc(&rows, Bytes(capacity));
    if (status == cudaErrorMemoryAllocation) {
      cudaGetLastError();
      rows = nullptr;
      return;
    }
    CheckRuntime(status, "Allocating resident IVF vectors");
  }

  sdb_ivf_cuda_vectors(const sdb_ivf_cuda_vectors&) = delete;
  sdb_ivf_cuda_vectors& operator=(const sdb_ivf_cuda_vectors&) = delete;

  ~sdb_ivf_cuda_vectors() {
    faiss::gpu::DeviceScope scope{kDevice};
    if (rows) {
      cudaFree(rows);
    }
    if (host_packed) {
      cudaFreeHost(host_packed);
    }
  }

  void Append(int64_t count, const float* host) {
    FAISS_THROW_IF_NOT(count > 0 && host && size + count <= capacity);
    faiss::gpu::DeviceScope scope{kDevice};
    CheckRuntime(
      cudaMemcpyAsync(static_cast<float*>(rows) + size * dimensions, host,
                      Bytes(count), cudaMemcpyHostToDevice, stream),
      "Uploading resident IVF vectors");
    CheckRuntime(cudaStreamSynchronize(stream),
                 "Waiting for resident IVF vectors");
    size += count;
  }

  void SetRotation(const float* host) {
    FAISS_THROW_IF_NOT(host);
    faiss::gpu::DeviceScope scope{kDevice};
    matrix = Allocate(Bytes(dimensions));
    CheckRuntime(cudaMemcpyAsync(matrix.get(), host, Bytes(dimensions),
                                 cudaMemcpyHostToDevice, stream),
                 "Uploading resident rotation");
    CheckRuntime(cudaStreamSynchronize(stream),
                 "Waiting for resident rotation");
  }

  void Gather(int32_t count, const uint32_t* host_order, float* host_output) {
    FAISS_THROW_IF_NOT(host_output);
    faiss::gpu::DeviceScope scope{kDevice};
    Synchronized(
      [&] {
        const auto* result = Prepare(count, host_order);
        CheckRuntime(cudaMemcpyAsync(host_output, result, Bytes(count),
                                     cudaMemcpyDeviceToHost, stream),
                     "Downloading resident IVF vectors");
      },
      "Waiting for resident IVF vectors");
  }

  void SetPanorama(sdb_ivf_cuda_panorama_layout layout) {
    FAISS_THROW_IF_NOT(matrix.get() && panorama.batch_size == 0 &&
                       layout.batch_size > 0 && layout.levels > 0 &&
                       layout.level_width > 0);
    faiss::gpu::DeviceScope scope{kDevice};
    panorama = layout;
    tail = Allocate(Bytes(layout.batch_size));
    const auto bytes = PanoramaBytes(MaxPackedRows());
    packed = Allocate(bytes);
    CheckRuntime(cudaHostAlloc(reinterpret_cast<void**>(&host_packed), bytes,
                               cudaHostAllocDefault),
                 "Allocating the pinned Panorama payload");
  }

  void GatherPanorama(int32_t count, const uint32_t* host_order,
                      const float** payload, int32_t* batches) {
    FAISS_THROW_IF_NOT(panorama.batch_size > 0 && payload && batches);
    faiss::gpu::DeviceScope scope{kDevice};
    const int32_t total = pending + count;
    const int32_t complete = total - total % panorama.batch_size;
    Synchronized(
      [&] {
        const auto* result = Prepare(count, host_order);
        if (complete != 0) {
          Pack(result, complete, complete);
        }
        const int32_t consumed = complete == 0 ? 0 : complete - pending;
        const int32_t kept = count - consumed;
        if (kept != 0) {
          const int32_t at = complete == 0 ? pending : 0;
          CheckRuntime(
            cudaMemcpyAsync(Tail() + static_cast<size_t>(at) * dimensions,
                            result + static_cast<size_t>(consumed) * dimensions,
                            Bytes(kept), cudaMemcpyDeviceToDevice, stream),
            "Retaining the partial Panorama batch");
        }
      },
      "Waiting for Panorama batches");
    pending = total % panorama.batch_size;
    *payload = host_packed;
    *batches = complete / panorama.batch_size;
  }

  void FinishPanorama(const float** payload, int32_t* batches) {
    FAISS_THROW_IF_NOT(panorama.batch_size > 0 && payload && batches);
    *payload = host_packed;
    *batches = 0;
    if (pending == 0) {
      return;
    }
    faiss::gpu::DeviceScope scope{kDevice};
    Synchronized([&] { Pack(nullptr, pending, panorama.batch_size); },
                 "Waiting for the final Panorama batch");
    pending = 0;
    *batches = 1;
  }

  static constexpr int kDevice = 0;

  size_t Bytes(int64_t count) const {
    return static_cast<size_t>(count) * dimensions * sizeof(float);
  }

  size_t PanoramaBytes(int64_t count) const {
    return static_cast<size_t>(count) *
           (size_t{1} + panorama.levels + dimensions) * sizeof(float);
  }

  int32_t MaxPackedRows() const {
    return (panorama.batch_size - 1 + batch) / panorama.batch_size *
           panorama.batch_size;
  }

  float* Tail() { return static_cast<float*>(tail.get()); }

  void Synchronized(auto&& operation, const char* waiting) {
    try {
      operation();
    } catch (...) {
      cudaStreamSynchronize(stream);
      throw;
    }
    CheckRuntime(cudaStreamSynchronize(stream), waiting);
  }

  const float* Prepare(int32_t count, const uint32_t* host_order) {
    FAISS_THROW_IF_NOT(count > 0 && count <= batch && host_order);
    CheckRuntime(
      cudaMemcpyAsync(order.get(), host_order, count * sizeof(uint32_t),
                      cudaMemcpyHostToDevice, stream),
      "Uploading resident order");
    irs::cuda::GatherRows(static_cast<const float*>(rows),
                          static_cast<const uint32_t*>(order.get()), count,
                          dimensions, static_cast<float*>(gathered.get()),
                          stream);
    CheckRuntime(cudaGetLastError(), "Gathering resident IVF vectors");
    if (!matrix.get()) {
      return static_cast<const float*>(gathered.get());
    }
    constexpr float one = 1.f;
    constexpr float zero = 0.f;
    CheckBlas(cublasSgemm(
                handle, CUBLAS_OP_T, CUBLAS_OP_N, dimensions, count, dimensions,
                &one, static_cast<const float*>(matrix.get()), dimensions,
                static_cast<const float*>(gathered.get()), dimensions, &zero,
                static_cast<float*>(rotated.get()), dimensions),
              "Rotating resident IVF vectors");
    return static_cast<const float*>(rotated.get());
  }

  void Pack(const float* source, int32_t valid_rows, int32_t output_rows) {
    irs::cuda::PackPanorama(panorama, dimensions, Tail(), pending, source,
                            valid_rows, output_rows,
                            static_cast<float*>(packed.get()), stream);
    CheckRuntime(cudaGetLastError(), "Packing Panorama batches");
    CheckRuntime(
      cudaMemcpyAsync(host_packed, packed.get(), PanoramaBytes(output_rows),
                      cudaMemcpyDeviceToHost, stream),
      "Downloading Panorama batches");
  }

  faiss::gpu::GpuMemoryReservation Allocate(size_t bytes) {
    return resources->allocMemoryHandle({faiss::gpu::AllocType::Other, kDevice,
                                         faiss::gpu::MemorySpace::Device,
                                         stream, bytes});
  }

  int32_t dimensions;
  int64_t capacity;
  int32_t batch;
  int64_t size = 0;
  std::shared_ptr<faiss::gpu::GpuResources> resources;
  cudaStream_t stream = nullptr;
  cublasHandle_t handle = nullptr;
  void* rows = nullptr;
  faiss::gpu::GpuMemoryReservation order;
  faiss::gpu::GpuMemoryReservation gathered;
  faiss::gpu::GpuMemoryReservation rotated;
  faiss::gpu::GpuMemoryReservation matrix;
  sdb_ivf_cuda_panorama_layout panorama{};
  int32_t pending = 0;
  faiss::gpu::GpuMemoryReservation tail;
  faiss::gpu::GpuMemoryReservation packed;
  float* host_packed = nullptr;
};

sdb_ivf_cuda_index* sdb_ivf_cuda_create(int32_t dimensions,
                                        sdb_ivf_cuda_error* error) {
  return Call(*error, [&] {
    return std::make_unique<sdb_ivf_cuda_index>(dimensions).release();
  });
}

void sdb_ivf_cuda_destroy(sdb_ivf_cuda_index* index) { delete index; }

void sdb_ivf_cuda_begin_training(sdb_ivf_cuda_index* index, int64_t count,
                                 const float* vectors) {
  index->training_host = vectors;
  index->training_count = count;
}

void sdb_ivf_cuda_end_training(sdb_ivf_cuda_index* index) {
  index->training_device.release();
  index->large_sample.Release();
  index->training_host = nullptr;
  index->training_count = 0;
  index->training_paged = false;
}

sdb_ivf_cuda_training_stats sdb_ivf_cuda_get_training_stats(
  const sdb_ivf_cuda_index* index) {
  return index->training_stats;
}

int sdb_ivf_cuda_add(sdb_ivf_cuda_index* index, int64_t count,
                     const float* vectors, sdb_ivf_cuda_error* error) {
  return Call(*error, [&] {
    index->index.add(count, vectors);
    return 1;
  });
}

int sdb_ivf_cuda_reset(sdb_ivf_cuda_index* index, sdb_ivf_cuda_error* error) {
  return Call(*error, [&] {
    index->index.reset();
    return 1;
  });
}

int sdb_ivf_cuda_search(sdb_ivf_cuda_index* index, int64_t count,
                        const float* vectors, int64_t k, float* distances,
                        int64_t* labels, sdb_ivf_cuda_error* error) {
  return Call(*error, [&] {
    index->index.search(count, index->SearchVectors(count, vectors), k,
                        distances, labels);
    return 1;
  });
}

sdb_ivf_cuda_pca* sdb_ivf_cuda_pca_create(int32_t dimensions, int32_t capacity,
                                          const float* matrix,
                                          sdb_ivf_cuda_error* error) {
  return Call(*error, [&] {
    return std::make_unique<sdb_ivf_cuda_pca>(dimensions, capacity, matrix)
      .release();
  });
}

void sdb_ivf_cuda_pca_destroy(sdb_ivf_cuda_pca* pca) { delete pca; }

int sdb_ivf_cuda_pca_apply(sdb_ivf_cuda_pca* pca, int32_t count,
                           const float* vectors, float* output,
                           sdb_ivf_cuda_error* error) {
  return Call(*error, [&] {
    pca->Apply(count, vectors, output);
    return 1;
  });
}

sdb_ivf_cuda_vectors* sdb_ivf_cuda_vectors_create(int32_t dimensions,
                                                  int64_t capacity,
                                                  int32_t batch,
                                                  sdb_ivf_cuda_error* error) {
  error->message[0] = '\0';
  return Call(*error, [&]() -> sdb_ivf_cuda_vectors* {
    auto vectors =
      std::make_unique<sdb_ivf_cuda_vectors>(dimensions, capacity, batch);
    return vectors->rows ? vectors.release() : nullptr;
  });
}

void sdb_ivf_cuda_vectors_destroy(sdb_ivf_cuda_vectors* vectors) {
  delete vectors;
}

int sdb_ivf_cuda_vectors_append(sdb_ivf_cuda_vectors* vectors, int64_t count,
                                const float* rows, sdb_ivf_cuda_error* error) {
  return Call(*error, [&] {
    vectors->Append(count, rows);
    return 1;
  });
}

int sdb_ivf_cuda_vectors_set_rotation(sdb_ivf_cuda_vectors* vectors,
                                      const float* matrix,
                                      sdb_ivf_cuda_error* error) {
  return Call(*error, [&] {
    vectors->SetRotation(matrix);
    return 1;
  });
}

int sdb_ivf_cuda_vectors_gather(sdb_ivf_cuda_vectors* vectors, int32_t count,
                                const uint32_t* order, float* output,
                                sdb_ivf_cuda_error* error) {
  return Call(*error, [&] {
    vectors->Gather(count, order, output);
    return 1;
  });
}

int sdb_ivf_cuda_vectors_set_panorama(sdb_ivf_cuda_vectors* vectors,
                                      sdb_ivf_cuda_panorama_layout layout,
                                      sdb_ivf_cuda_error* error) {
  return Call(*error, [&] {
    vectors->SetPanorama(layout);
    return 1;
  });
}

int sdb_ivf_cuda_vectors_gather_panorama(sdb_ivf_cuda_vectors* vectors,
                                         int32_t count, const uint32_t* order,
                                         const float** payload,
                                         int32_t* batches,
                                         sdb_ivf_cuda_error* error) {
  return Call(*error, [&] {
    vectors->GatherPanorama(count, order, payload, batches);
    return 1;
  });
}

int sdb_ivf_cuda_vectors_finish_panorama(sdb_ivf_cuda_vectors* vectors,
                                         const float** payload,
                                         int32_t* batches,
                                         sdb_ivf_cuda_error* error) {
  return Call(*error, [&] {
    vectors->FinishPanorama(payload, batches);
    return 1;
  });
}

int sdb_ivf_cuda_host_register(void* data, uint64_t bytes,
                               sdb_ivf_cuda_error* error) {
  error->message[0] = '\0';
  faiss::gpu::DeviceScope scope{sdb_ivf_cuda_vectors::kDevice};
  const auto status = cudaHostRegister(data, bytes, cudaHostRegisterDefault);
  if (status != cudaSuccess) {
    cudaGetLastError();
    SetError(*error, cudaGetErrorString(status));
    return 0;
  }
  return 1;
}

void sdb_ivf_cuda_host_unregister(void* data) {
  faiss::gpu::DeviceScope scope{sdb_ivf_cuda_vectors::kDevice};
  cudaHostUnregister(data);
}
