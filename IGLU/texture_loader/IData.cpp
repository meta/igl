/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <IGLU/texture_loader/IData.h>

#include <type_traits>
#include <igl/Macros.h>

static_assert(std::is_trivially_copyable_v<iglu::textureloader::IData::ExtractedData>);

namespace iglu::textureloader {
namespace {
class ByteData final : public IData {
 public:
  ByteData(std::unique_ptr<uint8_t[]> data, uint64_t size) noexcept;

  ~ByteData() final = default;

  [[nodiscard]] const uint8_t* IGL_NONNULL data() const noexcept final;
  [[nodiscard]] uint64_t size() const noexcept final;

  [[nodiscard]] ExtractedData extractData() noexcept final;

 private:
  std::unique_ptr<uint8_t[]> data_;
  uint64_t size_{0};
};

ByteData::ByteData(std::unique_ptr<uint8_t[]> data, uint64_t size) noexcept :
  data_{std::move(data)}, size_{size} {}

const uint8_t* IGL_NONNULL ByteData::data() const noexcept {
  IGL_DEBUG_ASSERT(data_ != nullptr);
  return data_.get();
}

uint64_t ByteData::size() const noexcept {
  return size_;
}

IData::ExtractedData ByteData::extractData() noexcept {
  return {
      .data = data_.release(),
      .size = size_,
      .deleter = [](void* d) { delete[] reinterpret_cast<uint8_t*>(d); },
  };
}
} // namespace

std::unique_ptr<IData> IData::tryCreate(std::unique_ptr<uint8_t[]> data,
                                        uint64_t size,
                                        igl::Result* IGL_NULLABLE outResult) {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  if (data == nullptr) {
    igl::Result::setResult(outResult, igl::Result::Code::ArgumentNull, "data is nullptr");
    return nullptr;
  }

  if (size == 0u) {
    igl::Result::setResult(outResult, igl::Result::Code::ArgumentInvalid, "size is 0");
    return nullptr;
  }

  return std::make_unique<ByteData>(std::move(data), size);
}

} // namespace iglu::textureloader
