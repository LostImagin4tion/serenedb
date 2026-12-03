////////////////////////////////////////////////////////////////////////////////
/// DISCLAIMER
///
/// Copyright 2026 SereneDB GmbH, Berlin, Germany
/// Licensed under the Apache License, Version 2.0 (the "License");
/// you may not use this file except in compliance with the License.
/// You may obtain a copy of the License at
///
///     http://www.apache.org/licenses/LICENSE-2.0
///
/// Unless required by applicable law or agreed to in writing, software
/// distributed under the License is distributed on an "AS IS" BASIS,
/// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
/// See the License for the specific language governing permissions and
/// limitations under the License.
///
/// Copyright holder is SereneDB GmbH, Berlin, Germany
////////////////////////////////////////////////////////////////////////////////

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "faiss/Clustering.h"
#include "faiss/Index.h"
#include "iresearch/formats/ivf/cuda/bridge.hpp"

namespace irs {

class IvfCudaIndex : public faiss::Index {
 public:
  explicit IvfCudaIndex(uint32_t dimensions)
    : Index{dimensions, faiss::METRIC_INNER_PRODUCT} {}

  virtual void TrainClustering(faiss::Clustering& clustering,
                               faiss::idx_t count, const float* vectors) = 0;
  virtual sdb_ivf_cuda_training_stats TrainingStats() const = 0;
};

std::unique_ptr<IvfCudaIndex> MakeIvfCudaIndex(uint32_t dimensions,
                                               size_t* gpu_batches);

class IvfCudaPca {
 public:
  IvfCudaPca(int32_t dimensions, int32_t capacity, const float* matrix);
  void Apply(int32_t count, const float* vectors, float* output) const;

 private:
  std::unique_ptr<sdb_ivf_cuda_pca, decltype(&sdb_ivf_cuda_pca_destroy)> _pca;
};

class IvfCudaVectors {
 public:
  static std::unique_ptr<IvfCudaVectors> TryCreate(int32_t dimensions,
                                                   int64_t capacity,
                                                   int32_t batch);

  IvfCudaVectors(sdb_ivf_cuda_vectors* vectors, int32_t dimensions)
    : _vectors{vectors, sdb_ivf_cuda_vectors_destroy},
      _dimensions{dimensions} {}

  void Append(int64_t count, const float* rows);
  void SetRotation(const float* matrix);
  void Gather(std::span<const uint32_t> order, float* output);

  void SetPanorama(sdb_ivf_cuda_panorama_layout layout);
  std::span<const float> GatherPanorama(std::span<const uint32_t> order);
  std::span<const float> FinishPanorama();

 private:
  std::span<const float> Batches(const float* payload, int32_t batches) const;

  std::unique_ptr<sdb_ivf_cuda_vectors, decltype(&sdb_ivf_cuda_vectors_destroy)>
    _vectors;
  int32_t _dimensions;
  sdb_ivf_cuda_panorama_layout _panorama{};
};

class IvfCudaPinned {
 public:
  static std::unique_ptr<IvfCudaPinned> TryCreate(void* data, size_t bytes);

  explicit IvfCudaPinned(void* data) : _data{data} {}
  IvfCudaPinned(const IvfCudaPinned&) = delete;
  IvfCudaPinned& operator=(const IvfCudaPinned&) = delete;
  ~IvfCudaPinned() { sdb_ivf_cuda_host_unregister(_data); }

 private:
  void* _data;
};

}  // namespace irs
