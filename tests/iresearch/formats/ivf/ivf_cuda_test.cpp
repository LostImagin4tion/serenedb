////////////////////////////////////////////////////////////////////////////////
/// DISCLAIMER
///
/// Copyright 2026 SereneDB GmbH, Berlin, Germany
///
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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <duckdb/common/serializer/memory_stream.hpp>
#include <iresearch/formats/ivf/clustering.hpp>
#include <iresearch/formats/ivf/ivf_cuda.hpp>
#include <iresearch/formats/ivf/quantizer.hpp>
#include <numeric>
#include <random>
#include <span>
#include <vector>

#include "memory_output.hpp"
#include "tests_shared.hpp"

using namespace irs;

namespace {

constexpr int32_t kBatch = 2048;

std::vector<float> MakeRows(uint32_t d, size_t n, uint32_t seed) {
  std::mt19937 rng{seed};
  std::normal_distribution<float> nd{0.f, 1.f};
  std::vector<float> out(n * d);
  for (size_t i = 0; i < n; ++i) {
    for (uint32_t j = 0; j < d; ++j) {
      out[i * d + j] = nd(rng) / static_cast<float>(j + 1);
    }
  }
  return out;
}

std::vector<uint32_t> Shuffled(size_t n, uint32_t seed) {
  std::vector<uint32_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), std::mt19937{seed});
  return order;
}

std::unique_ptr<IvfCudaVectors> Resident(uint32_t d,
                                         const std::vector<float>& rows) {
  const auto n = static_cast<int64_t>(rows.size() / d);
  auto vectors = IvfCudaVectors::TryCreate(static_cast<int32_t>(d), n, kBatch);
  if (vectors) {
    const auto half = n / 2;
    vectors->Append(half, rows.data());
    vectors->Append(n - half, rows.data() + half * d);
  }
  return vectors;
}

}  // namespace

TEST(ivf_cuda_vectors_test, gather_returns_rows_in_order) {
  constexpr uint32_t d = 64;
  constexpr size_t n = 3000;
  const auto rows = MakeRows(d, n, 1);
  auto vectors = Resident(d, rows);
  ASSERT_NE(vectors, nullptr);

  const auto order = Shuffled(n, 2);
  std::vector<float> got(size_t{kBatch} * d);
  for (size_t b = 0; b < n; b += kBatch) {
    const auto slice =
      std::span{order}.subspan(b, std::min<size_t>(kBatch, n - b));
    vectors->Gather(slice, got.data());
    for (size_t i = 0; i < slice.size(); ++i) {
      ASSERT_EQ(
        std::memcmp(got.data() + i * d, rows.data() + size_t{slice[i]} * d,
                    d * sizeof(float)),
        0)
        << "row " << slice[i];
    }
  }
}

TEST(ivf_cuda_vectors_test, gather_rotates_rows) {
  constexpr uint32_t d = 64;
  constexpr size_t n = 1000;
  const auto rows = MakeRows(d, n, 3);
  const auto rotation = MakeRotation(d, 4);
  auto vectors = Resident(d, rows);
  ASSERT_NE(vectors, nullptr);
  vectors->SetRotation(rotation.data());

  const auto order = Shuffled(n, 5);
  std::vector<float> got(n * d);
  vectors->Gather(order, got.data());
  for (size_t i = 0; i < n; ++i) {
    const float* x = rows.data() + size_t{order[i]} * d;
    for (uint32_t r = 0; r < d; ++r) {
      double want = 0;
      for (uint32_t c = 0; c < d; ++c) {
        want += double{rotation[size_t{r} * d + c]} * x[c];
      }
      ASSERT_NEAR(got[i * d + r], want, 1e-5 * (1 + std::fabs(want)))
        << "row " << order[i] << " dimension " << r;
    }
  }
}

// Clusters cut Panorama batches anywhere, so the chunks straddle batch
// boundaries, end exactly on one, and leave a padded tail for FinishPanorama.
TEST(ivf_cuda_vectors_test, panorama_matches_cpu_layout) {
  constexpr uint32_t d = 64;
  constexpr size_t n = 3000;
  constexpr std::array<size_t, 6> kChunks{5, 1019, 1, 300, 1023, 652};
  const auto rows = MakeRows(d, n, 6);

  auto staged = MakeQuantizerWriter({.kind = VectorQuantization::None}, d,
                                    VectorMetric::InnerProduct);
  auto packed = MakeQuantizerWriter({.kind = VectorQuantization::None}, d,
                                    VectorMetric::InnerProduct);
  ASSERT_NE(staged, nullptr);
  ASSERT_NE(packed, nullptr);
  staged->Train(rows.data(), n);
  packed->Train(rows.data(), n);
  const float* rotation = staged->Rotation();
  ASSERT_NE(rotation, nullptr);
  const auto* layout = packed->PackedLayout();
  ASSERT_NE(layout, nullptr);

  auto rotating = Resident(d, rows);
  auto packing = Resident(d, rows);
  ASSERT_NE(rotating, nullptr);
  ASSERT_NE(packing, nullptr);
  rotating->SetRotation(rotation);
  packing->SetRotation(rotation);
  packing->SetPanorama({
    .batch_size = static_cast<int32_t>(layout->batch_size),
    .levels = static_cast<int32_t>(layout->levels),
    .level_width = static_cast<int32_t>(layout->level_width),
  });

  const auto order = Shuffled(n, 7);
  duckdb::MemoryStream want;
  duckdb::MemoryStream got;
  std::vector<float> rotated(size_t{kBatch} * d);
  size_t off = 0;
  for (const size_t m : kChunks) {
    const auto slice = std::span{order}.subspan(off, m);
    rotating->Gather(slice, rotated.data());
    staged->EncodeRotated(want, rotated.data(), m);
    packed->WritePacked(got, packing->GatherPanorama(slice), m);
    ASSERT_EQ(packed->PendingLanes(), staged->PendingLanes()) << off;
    off += m;
  }
  ASSERT_EQ(off, n);
  staged->Finish(want);
  packed->FinishPacked(got, packing->FinishPanorama());

  const auto want_bytes = tests::Bytes(want);
  const auto got_bytes = tests::Bytes(got);
  ASSERT_EQ(want_bytes.size(), got_bytes.size());
  for (size_t i = 0; i < want_bytes.size(); ++i) {
    ASSERT_EQ(want_bytes[i], got_bytes[i]) << "byte " << i;
  }
}
