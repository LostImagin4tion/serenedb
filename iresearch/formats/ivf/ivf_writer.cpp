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

#include "iresearch/formats/ivf/ivf_writer.hpp"

#include <absl/random/random.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <duckdb/common/serializer/write_stream.hpp>
#include <duckdb/common/types/vector.hpp>
#include <duckdb/common/vector/array_vector.hpp>
#include <pcg_random.hpp>
#include <span>
#include <string_view>
#include <utility>

#include "iresearch/analysis/token_attributes.hpp"
#include "iresearch/formats/column/col_writer.hpp"
#include "iresearch/formats/column/column_reader.hpp"
#include "iresearch/formats/column/internal/gather_arms.hpp"
#include "iresearch/formats/column/read_context.hpp"
#include "iresearch/formats/index/index_writer.hpp"
#include "iresearch/formats/ivf/centroids.hpp"
#include "iresearch/formats/ivf/clustering.hpp"
#include "iresearch/formats/ivf/ivf_cuda.hpp"
#include "iresearch/formats/ivf/ivf_reader.hpp"
#include "iresearch/formats/ivf/quantizer.hpp"
#include "iresearch/index/index_features.hpp"
#include "iresearch/utils/assert.hpp"
#include "iresearch/utils/log.hpp"
#include "iresearch/utils/memory.hpp"
#include "iresearch/utils/pg/sql_exception_macro.hpp"
#include "iresearch/utils/type_limits.hpp"

namespace irs {
namespace {

constexpr uint32_t kDefaultClusterIters = 25;
constexpr uint64_t kMinCentroidTrainSample = 256;
constexpr uint32_t kTrainSeed = 0x51ED270Bu;

struct DocRowView {
  const doc_id_t* docs;
  size_t n;
  size_t size() const noexcept { return n; }
  uint64_t operator[](size_t i) const noexcept {
    return static_cast<uint64_t>(docs[i]) - doc_limits::min();
  }
};

enum class ResidentMode : uint8_t {
  None,
  Host,
  Device,
};

ResidentMode ResidentModeFromEnv() {
  const auto* mode = std::getenv("SDB_IVF_RESIDENT_VECTORS");
  if (!mode) {
    return ResidentMode::None;
  }
  if (std::string_view{mode} == "host") {
    return ResidentMode::Host;
  }
  if (std::string_view{mode} == "device") {
    return ResidentMode::Device;
  }
  return ResidentMode::None;
}

class HostResidentVectors final : public ResidentVectors {
 public:
  HostResidentVectors(uint32_t d, uint64_t rows) : _d{d} {
    _rows.reserve(rows * d);
  }

  void Append(const float* rows, size_t n) final {
    _rows.insert(_rows.end(), rows, rows + n * _d);
  }

  void Gather(std::span<const uint32_t> order, float* out) final {
    for (const auto row : order) {
      std::memcpy(out, _rows.data() + size_t{row} * _d,
                  size_t{_d} * sizeof(float));
      out += _d;
    }
  }

  std::string_view Kind() const noexcept final { return "host"; }

 private:
  uint32_t _d;
  std::vector<float> _rows;
};

#ifdef SDB_IVF_BUILD_CUDA
class DeviceResidentVectors final : public ResidentVectors {
 public:
  explicit DeviceResidentVectors(std::unique_ptr<IvfCudaVectors> vectors)
    : _vectors{std::move(vectors)} {}

  void Append(const float* rows, size_t n) final {
    _vectors->Append(static_cast<int64_t>(n), rows);
  }

  void SetRotation(const float* matrix) final {
    _vectors->SetRotation(matrix);
    _rotates = true;
  }

  bool Rotates() const noexcept final { return _rotates; }

  void Gather(std::span<const uint32_t> order, float* out) final {
    _vectors->Gather(order, out);
  }

  void SetPacking(const PanoramaLayout& layout) final {
    _vectors->SetPanorama({
      .batch_size = static_cast<int32_t>(layout.batch_size),
      .levels = static_cast<int32_t>(layout.levels),
      .level_width = static_cast<int32_t>(layout.level_width),
    });
    _packs = true;
  }

  bool Packs() const noexcept final { return _packs; }

  std::span<const float> GatherPacked(std::span<const uint32_t> order) final {
    return _vectors->GatherPanorama(order);
  }

  std::span<const float> FinishPacked() final {
    return _vectors->FinishPanorama();
  }

  std::string_view Kind() const noexcept final {
    return _packs ? "panorama" : "device";
  }

 private:
  std::unique_ptr<IvfCudaVectors> _vectors;
  bool _rotates = false;
  bool _packs = false;
};
#endif

std::unique_ptr<ResidentVectors> MakeResidentVectors(ResidentMode mode,
                                                     uint32_t d,
                                                     uint64_t rows) {
  switch (mode) {
    case ResidentMode::None:
      return nullptr;
    case ResidentMode::Host:
      return std::make_unique<HostResidentVectors>(d, rows);
    case ResidentMode::Device:
#ifdef SDB_IVF_BUILD_CUDA
      if (auto vectors = IvfCudaVectors::TryCreate(static_cast<int32_t>(d),
                                                   static_cast<int64_t>(rows),
                                                   STANDARD_VECTOR_SIZE)) {
        return std::make_unique<DeviceResidentVectors>(std::move(vectors));
      }
#endif
      return nullptr;
  }
  return nullptr;
}

}  // namespace

BuiltIvf IvfBuilder::Compute(const ColumnReader& vector_column,
                             ReadContext& ctx, QuantizerWriter* qw) const {
  SDB_ASSERT(qw);
  const auto d = static_cast<uint32_t>(vector_column.ArraySize());
  const auto rows = vector_column.RowCount();

  BuiltIvf result;
  result.d = d;
  if (rows == 0 || d == 0) {
    return result;
  }

  const bool needs_centroid = QuantizerNeedsCentroid(_info.quant.kind);
  const bool normalize = _info.metric == VectorMetric::Cosine;
  const size_t train_cap = qw->TrainSamples(rows);
  const bool stream_train = train_cap == QuantizerWriter::kTrainStreaming;
  const bool sample_train = train_cap != 0 && !stream_train;
  const bool train_residuals = sample_train && needs_centroid;

  using Clock = std::chrono::steady_clock;
  static const bool profile =
    static_cast<bool>(std::getenv("SDB_IVF_BUILD_PROFILE"));
  Clock::duration training_time{};
  Clock::duration assignment_time{};
  size_t gpu_batches = 0;
  std::unique_ptr<IvfCudaIndex> assignment;
  IvfCudaIndex* root_assignment = nullptr;
#ifdef SDB_IVF_BUILD_CUDA
  static const bool cpu_training =
    static_cast<bool>(std::getenv("SDB_IVF_CPU_TRAINING"));
  static const bool assign_root_on_cuda = [] {
    const auto* mode = std::getenv("SDB_IVF_FINAL_ASSIGNMENT_CUDA");
    return mode && std::string_view{mode} == "root";
  }();
  if (!cpu_training && _info.metric == VectorMetric::InnerProduct &&
      _info.quant.kind == VectorQuantization::None) {
    assignment = MakeIvfCudaIndex(d, profile ? &gpu_batches : nullptr);
    if (assign_root_on_cuda) {
      root_assignment = assignment.get();
    }
  }
#endif
  static const auto kResidentMode = ResidentModeFromEnv();
  std::unique_ptr<ResidentVectors> resident;
  bool resident_fallback = false;
  if (kResidentMode != ResidentMode::None &&
      _info.metric == VectorMetric::InnerProduct &&
      _info.quant.kind == VectorQuantization::None) {
    resident = MakeResidentVectors(kResidentMode, d, rows);
    resident_fallback = !resident;
  }
  Clock::duration resident_time{};
  static const bool kPanoramaCuda =
    static_cast<bool>(std::getenv("SDB_IVF_PANORAMA_CUDA"));
  bool pinned_gather = false;
  auto centroids = CentroidsBuilder::Create(
    vector_column, ctx, rows, _info.metric, d,
    CentroidsBuildParams{
      .posting_size = _info.posting_size,
      .sample_factor = _info.sample_factor,
      .min_train_sample = needs_centroid ? kMinCentroidTrainSample : 0,
      .assignment = assignment.get(),
      .training_time = profile ? &training_time : nullptr,
    });
  const size_t n_clusters = centroids.NumClusters();

  std::vector<float> train;
  size_t train_seen = 0;
  pcg32 train_rng{kTrainSeed};

  std::vector<uint32_t> doc_cluster;
  doc_cluster.reserve(rows);
  std::vector<doc_id_t> valid_rows;
  valid_rows.reserve(rows);

  {
    std::vector<float> gather;
    gather.reserve(STANDARD_VECTOR_SIZE * d);
#ifdef SDB_IVF_BUILD_CUDA
    static const bool kPinned =
      static_cast<bool>(std::getenv("SDB_IVF_CUDA_PINNED"));
    std::unique_ptr<IvfCudaPinned> pinned;
    if (kPinned && assignment) {
      pinned = IvfCudaPinned::TryCreate(gather.data(),
                                        gather.capacity() * sizeof(float));
      pinned_gather = static_cast<bool>(pinned);
    }
#endif
    std::vector<std::span<const float>> cents(
      needs_centroid ? STANDARD_VECTOR_SIZE : 0);
    size_t gathered = 0;
    const auto reservoir = [&] -> float* {
      size_t slot = train_seen;
      if (train_seen >= train_cap) {
        slot = absl::Uniform<size_t>(train_rng, 0, train_seen + 1);
      } else {
        train.insert(train.end(), d, 0.f);
      }
      ++train_seen;
      return slot < train_cap ? train.data() + slot * d : nullptr;
    };
    const auto flush = [&] {
      if (gathered == 0) {
        return;
      }
      if (normalize) {
        NormalizeRows(gather.data(), gathered, d);
      }
      if (resident) {
        const auto append_start = profile ? Clock::now() : Clock::time_point{};
        resident->Append(gather.data(), gathered);
        if (profile) {
          resident_time += Clock::now() - append_start;
        }
      }
      const auto start = profile ? Clock::now() : Clock::time_point{};
      auto assigned = centroids.AssignCentroids(
        {gather.data(), gathered * d}, d,
        needs_centroid ? std::span{cents.data(), gathered}
                       : std::span<std::span<const float>>{},
        root_assignment);
      if (profile) {
        assignment_time += Clock::now() - start;
      }
      SDB_ASSERT(assigned.ids.size() == gathered);
      const size_t base = doc_cluster.size();
      doc_cluster.resize(base + gathered);
      for (size_t j = 0; j < gathered; ++j) {
        const auto cluster = static_cast<uint32_t>(assigned.ids[j]);
        doc_cluster[base + assigned.perm[j]] = cluster;
        if (needs_centroid) {
          SDB_ASSERT(!cents[j].empty());
          result.cluster_centroids.try_emplace(cluster, cents[j]);
        }
        if (sample_train) {
          if (float* dst = reservoir()) {
            const float* v = gather.data() + j * d;
            if (train_residuals) {
              const auto c = cents[j];
              for (uint32_t t = 0; t < d; ++t) {
                dst[t] = v[t] - c[t];
              }
            } else {
              std::memcpy(dst, v, size_t{d} * sizeof(float));
            }
          }
        }
      }
      if (stream_train) {
        qw->Train(gather.data(), gathered);
      }
      gather.clear();
      gathered = 0;
    };
    StreamRowBatches(vector_column, rows, ctx,
                     [&](uint64_t first, duckdb::idx_t n, const float* p,
                         const duckdb::ValidityMask& mask) {
                       for (duckdb::idx_t k = 0; k < n; ++k) {
                         if (!mask.RowIsValid(k)) {
                           continue;
                         }
                         valid_rows.push_back(static_cast<doc_id_t>(
                           first + k + doc_limits::min()));
                         const float* v = p + static_cast<size_t>(k) * d;
                         gather.insert(gather.end(), v, v + d);
                         if (++gathered >= STANDARD_VECTOR_SIZE) {
                           flush();
                         }
                       }
                     });
    flush();
    SDB_ASSERT(doc_cluster.size() == valid_rows.size());
  }
  if (valid_rows.empty()) {
    return result;
  }

  if (sample_train && train_seen != 0) {
    qw->Train(train.data(), train.size() / d);
  }
  if (resident) {
    if (const auto* rotation = qw->Rotation()) {
      resident->SetRotation(rotation);
      if (const auto* layout = qw->PackedLayout(); layout && kPanoramaCuda) {
        resident->SetPacking(*layout);
      }
    }
  }

  result.cluster_offsets.assign(n_clusters + 1, 0);
  for (const uint32_t c : doc_cluster) {
    ++result.cluster_offsets[c + 1];
  }
  for (size_t c = 0; c < n_clusters; ++c) {
    result.cluster_offsets[c + 1] += result.cluster_offsets[c];
  }
  result.cluster_docs.resize(valid_rows.size());
  if (resident) {
    result.cluster_rows.resize(valid_rows.size());
  }
  {
    std::vector<uint64_t> cursor(result.cluster_offsets.begin(),
                                 result.cluster_offsets.begin() + n_clusters);
    for (size_t i = 0; i < valid_rows.size(); ++i) {
      const auto at = cursor[doc_cluster[i]]++;
      result.cluster_docs[at] = valid_rows[i];
      if (resident) {
        result.cluster_rows[at] = static_cast<uint32_t>(i);
      }
    }
  }

  const auto resident_kind = resident            ? resident->Kind()
                             : resident_fallback ? std::string_view{"fallback"}
                                                 : std::string_view{"none"};
  result.resident = std::move(resident);
  result.centroids = std::move(centroids);
  result.empty = false;
  if (profile) {
    using std::chrono::duration_cast;
    using std::chrono::microseconds;
    const auto stats =
      assignment ? assignment->TrainingStats() : sdb_ivf_cuda_training_stats{};
    SDB_DEBUG(
      IRESEARCH, "IVF build profile rows=", valid_rows.size(),
      " train_us=", duration_cast<microseconds>(training_time).count(),
      " assign_us=", duration_cast<microseconds>(assignment_time).count(),
      " gpu_batches=", gpu_batches,
      " small_sample_bytes=", stats.small_sample_bytes,
      " large_sample_bytes=", stats.large_sample_bytes,
      " large_sample_uploads=", stats.large_sample_uploads,
      " paged_sample_bytes=", stats.paged_sample_bytes,
      " largest_sample_bytes=", stats.largest_sample_bytes,
      " large_cache_fallbacks=", stats.large_cache_fallbacks,
      " resident=", resident_kind, " resident_append_us=",
      duration_cast<microseconds>(resident_time).count(),
      " pinned_gather=", pinned_gather ? 1 : 0);
  }
  return result;
}

class IvfTermIterator final : public TermOnlyIterator {
 public:
  static constexpr size_t kWidth = kCentroidTermWidth;

  IvfTermIterator(std::span<const doc_id_t> cluster_docs,
                  std::span<const uint64_t> cluster_offsets)
    : _cluster_docs{cluster_docs},
      _cluster_offsets{cluster_offsets},
      _count{cluster_offsets.empty() ? 0 : cluster_offsets.size() - 1},
      _terms(_count * kWidth) {
    for (size_t c = 0; c < _count; ++c) {
      EncodeCentroidTerm(static_cast<uint32_t>(c), _terms.data() + c * kWidth);
    }
  }

  bytes_view value() const noexcept final {
    return {_terms.data() + _cur * kWidth, kWidth};
  }

  bool next() final {
    if (_next >= _count) {
      return false;
    }
    _cur = _next++;
    return true;
  }

  TermPostings::ptr postings(IndexFeatures /*features*/) const final {
    const doc_id_t* p = _cluster_docs.data() + _cluster_offsets[_cur];
    const size_t len = _cluster_offsets[_cur + 1] - _cluster_offsets[_cur];
    _doc_itr.Reset({p, len});
    return memory::to_managed<TermPostings>(_doc_itr);
  }

  Attribute* GetMutable(TypeInfo::type_id) noexcept final { return nullptr; }

  size_t NextTermsWithPostings(std::span<bytes_view> terms,
                               std::span<PostingRows> postings,
                               IndexFeatures /*features*/) final {
    const auto n = std::min({terms.size(), postings.size(), _count - _next});
    if (n == 0) {
      return 0;
    }
    const auto first = _next;
    for (size_t i = 0; i < n; ++i) {
      // a cluster's docs are one contiguous slice: always a single span
      const auto b = _cluster_offsets[first + i];
      const auto e = _cluster_offsets[first + i + 1];
      postings[i] = {.span = {.docs = _cluster_docs.data() + b,
                              .pos = nullptr,
                              .offs_start = nullptr,
                              .offs_end = nullptr,
                              .count = static_cast<size_t>(e - b)}};
      terms[i] = bytes_view{_terms.data() + (first + i) * kWidth, kWidth};
    }
    _next += n;
    _cur = _next == 0 ? 0 : _next - 1;
    return n;
  }

 private:
  class DocIter final : public TermPostings {
   public:
    void Reset(std::span<const doc_id_t> docs) noexcept { _docs = docs; }

    uint32_t NextDocs(doc_id_t* docs, uint32_t* /*freqs*/) noexcept final {
      const auto n = static_cast<uint32_t>(
        std::min<size_t>(_docs.size(), doc_limits::kBlockSize));
      std::copy_n(_docs.data(), n, docs);
      _docs = _docs.subspan(n);
      return n;
    }

   private:
    std::span<const doc_id_t> _docs;
  };

  std::span<const doc_id_t> _cluster_docs;
  std::span<const uint64_t> _cluster_offsets;
  size_t _count;
  std::vector<byte_type> _terms;
  size_t _cur = 0;
  size_t _next = 0;
  mutable DocIter _doc_itr;
};

IvfTermReader::IvfTermReader(
  field_id postings_id, std::span<const doc_id_t> cluster_docs,
  std::span<const uint64_t> cluster_offsets, QuantizerWriter* qw,
  const ColumnReader* vectors, ReadContext* ctx, uint32_t d,
  const irs::containers::FlatHashMap<uint32_t, std::span<const float>>*
    cluster_centroids,
  bool normalize, std::span<const uint32_t> cluster_rows,
  ResidentVectors* resident)
  : _cluster_docs{cluster_docs},
    _cluster_offsets{cluster_offsets},
    _qw{qw},
    _vectors{vectors},
    _ctx{ctx},
    _d{d},
    _cluster_centroids{cluster_centroids},
    _normalize{normalize},
    _count{cluster_offsets.empty() ? 0 : cluster_offsets.size() - 1},
    _cluster_rows{cluster_rows},
    _resident{resident},
    _meta{postings_id, IndexFeatures::Vec} {
  SDB_ASSERT(qw->BlockSetting().record_size != 0);
  SDB_ASSERT(!resident || cluster_rows.size() == cluster_docs.size());
  key_width = kCentroidTermWidth;
}

IvfTermReader::~IvfTermReader() {
  static const bool kProfile =
    static_cast<bool>(std::getenv("SDB_IVF_BUILD_PROFILE"));
  if (!kProfile || _payload_rows == 0) {
    return;
  }
  using std::chrono::duration_cast;
  using std::chrono::microseconds;
  SDB_DEBUG(IRESEARCH, "IVF payload profile rows=", _payload_rows,
            " resident=", _resident ? _resident->Kind() : "none",
            " gather_us=", duration_cast<microseconds>(_gather_time).count(),
            " encode_us=", duration_cast<microseconds>(_encode_time).count());
}

TermOnlyIterator::ptr IvfTermReader::iterator() const {
  _it = std::make_unique<IvfTermIterator>(_cluster_docs, _cluster_offsets);
  return memory::to_managed<TermOnlyIterator>(*_it);
}

void IvfTermReader::WriteTermPayload(duckdb::WriteStream& out,
                                     std::span<const doc_id_t> docs) {
  SDB_ASSERT(_qw && _vectors && _vectors->Child() && _ctx);
  const size_t cluster = _term_idx++;
  if (_cluster_centroids != nullptr) {
    const auto it = _cluster_centroids->find(static_cast<uint32_t>(cluster));
    if (it != _cluster_centroids->end()) {
      SDB_ASSERT(it->second.size() == _d);
      _qw->SetClusterCentroid(it->second.data());
    }
  }
  const size_t n = docs.size();
  if (n == 0) {
    return;
  }
  using Clock = std::chrono::steady_clock;
  if (_resident) {
    SDB_ASSERT(!_normalize);
    const auto first = _cluster_offsets[cluster];
    SDB_ASSERT(_cluster_offsets[cluster + 1] - first == n);
    SDB_ASSERT(_cluster_docs[first] == docs.front());
    const auto rows = _cluster_rows.subspan(first, n);
    const bool packs = _resident->Packs();
    if (!packs) {
      _gathered.resize(std::min<size_t>(STANDARD_VECTOR_SIZE, n) * _d);
    }
    for (size_t b = 0; b < n;) {
      const auto m = std::min<size_t>(STANDARD_VECTOR_SIZE, n - b);
      const auto slice = rows.subspan(b, m);
      const auto gather_start = Clock::now();
      if (packs) {
        const auto payload = _resident->GatherPacked(slice);
        const auto encode_start = Clock::now();
        _gather_time += encode_start - gather_start;
        _qw->WritePacked(out, payload, m);
        _encode_time += Clock::now() - encode_start;
      } else {
        _resident->Gather(slice, _gathered.data());
        const auto encode_start = Clock::now();
        _gather_time += encode_start - gather_start;
        if (_resident->Rotates()) {
          _qw->EncodeRotated(out, _gathered.data(), m);
        } else {
          _qw->Encode(out, _gathered.data(), m);
        }
        _encode_time += Clock::now() - encode_start;
      }
      b += m;
    }
    _payload_rows += n;
    return;
  }
  ColumnReader::VectorScratch scratch{_vectors->Type()};
  auto scan = _vectors->InitScan(*_ctx);
  for (size_t b = 0; b < n;) {
    const auto m = std::min<size_t>(STANDARD_VECTOR_SIZE, n - b);
    auto& out_vec = scratch.Reset();
    const auto gather_start = Clock::now();
    column_internal::GatherRows(*_vectors, scan, DocRowView{docs.data() + b, m},
                                out_vec, /*out_offset=*/0,
                                /*whole_output=*/true);
    float* vecs = duckdb::FlatVector::GetDataMutable<float>(
      duckdb::ArrayVector::GetChildMutable(out_vec));
    if (_normalize) {
      NormalizeRows(vecs, m, _d);
    }
    const auto encode_start = Clock::now();
    _gather_time += encode_start - gather_start;
    _qw->Encode(out, vecs, m);
    _encode_time += Clock::now() - encode_start;
    b += m;
  }
  _payload_rows += n;
}

void IvfTermReader::Finish(duckdb::WriteStream& out) {
  SDB_ASSERT(_qw);
  if (_resident && _resident->Packs()) {
    _qw->FinishPacked(out, _resident->FinishPacked());
  } else {
    _qw->Finish(out);
  }
}

void IvfWriter::Compute(const ColumnReader& col, ReadContext& ctx) {
  const auto d = static_cast<uint32_t>(col.ArraySize());
  auto qw = MakeQuantizerWriter(
    _info.quant, d, EffectiveQuantMetric(_info.metric), kDefaultClusterIters);

  IvfBuilder builder{_info};
  auto built = builder.Compute(col, ctx, qw.get());
  if (built.empty) {
    return;
  }
  _result = Result{.qw = std::move(qw), .data = std::move(built)};
  _built = true;
}

void IvfWriter::Flush(IndexWriter& index) {
  if (!_built) {
    return;
  }
  auto& out = index.BlocksOut();
  const auto tree_span = _result.data.centroids.Serialize(out);
  const uint64_t stats_offset = out.Position();
  _result.qw->Serialize(out);
  index.AddIvf(_info.index_id, term_dict::IvfHead{
                                 .tree = tree_span.offset,
                                 .stats = stats_offset,
                                 .root_size = tree_span.root_byte_size,
                               });
}

const BasicTermReader* IvfWriter::ClusterReader(
  ReadContext& ctx, const SegmentColumns& col_reader) {
  if (!_built) {
    return nullptr;
  }
  if (!_reader) {
    _reader = std::make_unique<IvfTermReader>(
      _info.index_id, _result.data.cluster_docs, _result.data.cluster_offsets,
      _result.qw.get(), col_reader.Column(_info.column_id), &ctx,
      _result.data.d, &_result.data.cluster_centroids,
      _info.metric == VectorMetric::Cosine, _result.data.cluster_rows,
      _result.data.resident.get());
  }
  return _reader.get();
}

IvfWriter::IvfWriter(AnnInfo info) : _info{std::move(info)} {}

IvfWriter::~IvfWriter() = default;

}  // namespace irs
