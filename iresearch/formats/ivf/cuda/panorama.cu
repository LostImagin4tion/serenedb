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

#include <cstddef>

#include "panorama.hpp"

namespace irs::cuda {
namespace {

constexpr int32_t kRowsPerTile = 32;
constexpr int32_t kWarpSize = 32;
constexpr int32_t kWarps = 4;

__global__ void PackPanoramaKernel(sdb_ivf_cuda_panorama_layout layout,
                                   int32_t dimensions, const float* tail,
                                   int32_t pending, const float* rotated,
                                   int32_t valid_rows, float* payload) {
  __shared__ float components[kRowsPerTile][kWarpSize + 1];
  const int32_t thread = threadIdx.x;
  const int32_t warp = thread / kWarpSize;
  const int32_t lane = thread % kWarpSize;
  const int32_t first_row = blockIdx.x * kRowsPerTile;
  const int32_t norm_row = first_row + thread;
  const size_t record_size = size_t{1} + layout.levels + dimensions;
  const int32_t block_first = blockIdx.y * layout.batch_size;
  auto* const batch = payload + block_first * record_size;
  float sum = 0.0f;

  for (int32_t level = layout.levels - 1; level >= 0; --level) {
    const int32_t offset = level * layout.level_width;
    const int32_t width = min(layout.level_width, dimensions - offset);
    auto* const codes =
      batch +
      (static_cast<size_t>(layout.levels) + 1 + offset) * layout.batch_size;
    if (lane < width) {
      for (int32_t local = warp; local < kRowsPerTile; local += kWarps) {
        const int32_t batch_row = first_row + local;
        if (batch_row < layout.batch_size) {
          const int32_t row = block_first + batch_row;
          float value = 0.0f;
          if (row < valid_rows) {
            const float* vector =
              row < pending
                ? tail + static_cast<size_t>(row) * dimensions
                : rotated + static_cast<size_t>(row - pending) * dimensions;
            value = vector[offset + lane];
          }
          codes[batch_row * width + lane] = value;
          components[local][lane] = value;
        }
      }
    }
    __syncthreads();
    if (thread < kRowsPerTile && norm_row < layout.batch_size) {
      for (int32_t col = 0; col < width; ++col) {
        const float value = components[thread][col];
        sum = __fmaf_rn(value, value, sum);
      }
      batch[level * layout.batch_size + norm_row] = __fsqrt_rn(sum);
      if (level == 0) {
        batch[layout.levels * layout.batch_size + norm_row] = 0.0f;
      }
    }
    __syncthreads();
  }
}

}  // namespace

void PackPanorama(sdb_ivf_cuda_panorama_layout layout, int32_t dimensions,
                  const float* tail, int32_t pending, const float* rotated,
                  int32_t valid_rows, int32_t output_rows, float* payload,
                  cudaStream_t stream) {
  const dim3 blocks((layout.batch_size + kRowsPerTile - 1) / kRowsPerTile,
                    output_rows / layout.batch_size);
  PackPanoramaKernel<<<blocks, kWarps * kWarpSize, 0, stream>>>(
    layout, dimensions, tail, pending, rotated, valid_rows, payload);
}

}  // namespace irs::cuda
