/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <IGLU/texture_loader/DataReader.h>

#include <type_traits>
#include <igl/Macros.h>

static_assert(std::is_trivially_copyable_v<iglu::textureloader::DataReader>);

namespace iglu::textureloader {

std::optional<DataReader> DataReader::tryCreate(const uint8_t* FOLLY_NONNULL data,
                                                uint32_t size,
                                                igl::Result* IGL_NULLABLE outResult) {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  if (data == nullptr) {
    igl::Result::setResult(outResult, igl::Result::Code::ArgumentInvalid, "data is nullptr.");
    return {};
  }

  return DataReader(data, size);
}

DataReader::DataReader(const uint8_t* FOLLY_NONNULL data, uint32_t size) noexcept :
  data_(data), size_{size} {}

const uint8_t* DataReader::data() const noexcept {
  return data_;
}

uint32_t DataReader::size() const noexcept {
  return size_;
}

const uint8_t* IGL_NULLABLE DataReader::tryAt(uint32_t offset,
                                              igl::Result* IGL_NULLABLE outResult) const noexcept {
  IGL_PROFILER_FUNCTION();
  if (!ensureLength(0, offset, outResult)) {
    return nullptr;
  }
  return at(offset);
}

const uint8_t* IGL_NONNULL DataReader::at(uint32_t offset) const noexcept {
  IGL_DEBUG_ASSERT(size_ >= offset);
  return data_ + offset;
}

bool DataReader::tryAdvance(uint32_t bytesToAdvance, igl::Result* IGL_NULLABLE outResult) noexcept {
  IGL_PROFILER_FUNCTION();
  if (!ensureLength(bytesToAdvance, 0, outResult)) {
    return false;
  }
  advance(bytesToAdvance);
  return true;
}

// NOLINTNEXTLINE(bugprone-exception-escape)
bool DataReader::ensureLength(uint32_t requestedLength,
                              uint32_t offset,
                              igl::Result* IGL_NULLABLE outResult) const noexcept {
  IGL_PROFILER_FUNCTION();
  if (offset > size_ || requestedLength > size_ - offset) {
    igl::Result::setResult(
        outResult, igl::Result::Code::InvalidOperation, "data size is too small.");
    return false;
  }

  return true;
}

void DataReader::advance(uint32_t bytesToAdvance) noexcept {
  IGL_DEBUG_ASSERT(size_ >= bytesToAdvance);

  data_ += bytesToAdvance;
  size_ -= bytesToAdvance;
}

} // namespace iglu::textureloader
