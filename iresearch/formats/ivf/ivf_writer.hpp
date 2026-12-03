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

#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "iresearch/formats/basic_term_reader.hpp"
#include "iresearch/formats/column/read_context.hpp"
#include "iresearch/formats/column/segment_columns.hpp"
#include "iresearch/formats/ivf/centroids.hpp"
#include "iresearch/formats/ivf/quantizer.hpp"
#include "iresearch/index/column_info.hpp"
#include "iresearch/index/field_meta.hpp"
#include "iresearch/index/iterators.hpp"
#include "iresearch/types.hpp"
#include "iresearch/utils/containers/flat_hash_map.hpp"
#include "iresearch/utils/string.hpp"

namespace duckdb {

class Vector;
}

namespace irs {

class ColumnReader;
class ReadContext;
class IndexWriter;
class IvfTermIterator;

class ResidentVectors {
 public:
  virtual ~ResidentVectors() = default;

  virtual void Append(const float* rows, size_t n) = 0;
  virtual void SetRotation(const float* /*matrix*/) {}
  virtual bool Rotates() const noexcept { return false; }
  virtual void Gather(std::span<const uint32_t> order, float* out) = 0;
  virtual void SetPacking(const PanoramaLayout& /*layout*/) {}
  virtual bool Packs() const noexcept { return false; }
  virtual std::span<const float> GatherPacked(
    std::span<const uint32_t> /*order*/) {
    SDB_ASSERT(false);
    return {};
  }
  virtual std::span<const float> FinishPacked() {
    SDB_ASSERT(false);
    return {};
  }
  virtual std::string_view Kind() const noexcept = 0;
};

struct BuiltIvf {
  bool empty = true;
  uint32_t d = 0;
  std::vector<doc_id_t> cluster_docs;
  std::vector<uint32_t> cluster_rows;
  std::vector<uint64_t> cluster_offsets;
  irs::containers::FlatHashMap<uint32_t, std::span<const float>>
    cluster_centroids;
  CentroidsBuilder centroids;
  std::unique_ptr<ResidentVectors> resident;
};

class QuantizerWriter;

class IvfBuilder {
 public:
  explicit IvfBuilder(AnnInfo info) : _info{std::move(info)} {}

  BuiltIvf Compute(const ColumnReader& vector_column, ReadContext& ctx,
                   QuantizerWriter* qw) const;

 private:
  AnnInfo _info;
};

class IvfTermReader final : public BasicTermReader, public TermPayloadWriter {
 public:
  IvfTermReader(
    field_id postings_id, std::span<const doc_id_t> cluster_docs,
    std::span<const uint64_t> cluster_offsets, QuantizerWriter* qw,
    const ColumnReader* vectors, ReadContext* ctx, uint32_t d,
    const irs::containers::FlatHashMap<uint32_t, std::span<const float>>*
      cluster_centroids,
    bool normalize, std::span<const uint32_t> cluster_rows,
    ResidentVectors* resident);
  ~IvfTermReader() final;

  TermOnlyIterator::ptr iterator() const final;
  field_id id() const final { return _meta.id; }
  FieldProperties properties() const final { return _meta; }

  TermPayloadWriter* PayloadWriter() const final {
    SDB_ASSERT(_qw);
    return const_cast<IvfTermReader*>(this);
  }

  void WriteTermPayload(duckdb::WriteStream& out,
                        std::span<const doc_id_t> docs) final;
  void Finish(duckdb::WriteStream& out) final;

  uint32_t PendingLanes() const noexcept final {
    SDB_ASSERT(_qw);
    return _qw->PendingLanes();
  }

  uint32_t Alignment() const noexcept final {
    SDB_ASSERT(_qw);
    return _qw->BlockSetting().alignment;
  }

 private:
  std::span<const doc_id_t> _cluster_docs;
  std::span<const uint64_t> _cluster_offsets;
  QuantizerWriter* _qw;
  const ColumnReader* _vectors;
  ReadContext* _ctx;
  uint32_t _d;
  const irs::containers::FlatHashMap<uint32_t, std::span<const float>>*
    _cluster_centroids;
  bool _normalize;
  size_t _count;
  size_t _term_idx = 0;
  std::span<const uint32_t> _cluster_rows;
  ResidentVectors* _resident;
  std::vector<float> _gathered;
  size_t _payload_rows = 0;
  std::chrono::steady_clock::duration _gather_time{};
  std::chrono::steady_clock::duration _encode_time{};
  FieldMeta _meta;
  mutable std::unique_ptr<IvfTermIterator> _it;
};

class IvfWriter final {
 public:
  explicit IvfWriter(AnnInfo info);

  ~IvfWriter();

  void Compute(const ColumnReader& col, ReadContext& ctx);

  void Flush(IndexWriter& index);

  const BasicTermReader* ClusterReader(ReadContext& ctx,
                                       const SegmentColumns& col_reader);

 private:
  struct Result {
    std::unique_ptr<QuantizerWriter> qw;
    BuiltIvf data;
  };

  AnnInfo _info;
  Result _result;
  bool _built = false;
  std::unique_ptr<IvfTermReader> _reader;
};

}  // namespace irs
