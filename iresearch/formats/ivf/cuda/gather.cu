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

#include "gather.hpp"

namespace irs::cuda {
namespace {

constexpr int kThreads = 256;

__global__ void GatherRowsKernel(const float* __restrict__ rows,
                                 const uint32_t* __restrict__ order,
                                 int32_t dimensions,
                                 float* __restrict__ output) {
  const auto* in = rows + static_cast<size_t>(order[blockIdx.x]) * dimensions;
  auto* out = output + static_cast<size_t>(blockIdx.x) * dimensions;
  for (int32_t i = threadIdx.x; i < dimensions; i += blockDim.x) {
    out[i] = in[i];
  }
}

}  // namespace

void GatherRows(const float* rows, const uint32_t* order, int32_t count,
                int32_t dimensions, float* output, cudaStream_t stream) {
  GatherRowsKernel<<<count, kThreads, 0, stream>>>(rows, order, dimensions,
                                                   output);
}

}  // namespace irs::cuda
