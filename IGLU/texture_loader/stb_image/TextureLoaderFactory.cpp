/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <IGLU/texture_loader/stb_image/TextureLoaderFactory.h>

#include <igl/Macros.h>

#ifdef WIN32
#define STBI_MSC_SECURE_CRT
#endif

// Do not use #define STB_IMAGE_IMPLEMENTATION
// Instead rely on //arvr/third-party/stb:stb_image to provide the implementation
#include <stb_image.h>

namespace iglu::textureloader::stb::image {
struct StbImageDeleter {
  void operator()(void* p) const {
    stbi_image_free(p);
  }
};

namespace {
class StbImageData : public IData {
 public:
  StbImageData(uint8_t* data, uint64_t size);

  [[nodiscard]] const uint8_t* IGL_NONNULL data() const noexcept final;
  [[nodiscard]] uint64_t size() const noexcept final;

  [[nodiscard]] ExtractedData extractData() noexcept final;

 private:
  std::unique_ptr<uint8_t, StbImageDeleter> data_;
  uint64_t size_;
};

StbImageData::StbImageData(uint8_t* data, uint64_t size) :
  data_(std::unique_ptr<uint8_t, StbImageDeleter>(data)), size_{size} {}

[[nodiscard]] const uint8_t* IGL_NONNULL StbImageData::data() const noexcept {
  IGL_DEBUG_ASSERT(data_ != nullptr);
  return data_.get();
}

[[nodiscard]] uint64_t StbImageData::size() const noexcept {
  return size_;
}

IData::ExtractedData StbImageData::extractData() noexcept {
  return {
      .data = data_.release(),
      .size = size_,
      .deleter = &stbi_image_free,
  };
}

class TextureLoader : public ITextureLoader {
  using Super = ITextureLoader;

 public:
  explicit TextureLoader(DataReader reader,
                         int width,
                         int height,
                         bool isFloatFormat,
                         igl::TextureFormat preferredFormat) noexcept;

  [[nodiscard]] bool canUploadSourceData() const noexcept final;
  [[nodiscard]] bool shouldGenerateMipmaps() const noexcept final;

 private:
  std::unique_ptr<IData> loadInternal(igl::Result* IGL_NULLABLE outResult) const noexcept final;

  bool isFloatFormat_;
};

TextureLoader::TextureLoader(DataReader reader,
                             int width,
                             int height,
                             bool isFloatFormat,
                             igl::TextureFormat preferredFormat) noexcept :
  Super(reader), isFloatFormat_{isFloatFormat} {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  auto& desc = mutableDescriptor();
  desc.format =
      preferredFormat != igl::TextureFormat::Invalid
          ? preferredFormat
          : (isFloatFormat ? igl::TextureFormat::RGBA_F32 : igl::TextureFormat::RGBA_UNorm8);
  desc.numLayers = 1;
  desc.width = static_cast<uint32_t>(width);
  desc.height = static_cast<uint32_t>(height);
  desc.depth = 1;
  desc.type = igl::TextureType::TwoD;

  // Floating point mipmaps not always supported
  desc.numMipLevels = isFloatFormat ? 1
                                    : igl::TextureDesc::calcNumMipLevels(desc.width, desc.height);
}

bool TextureLoader::canUploadSourceData() const noexcept {
  return false;
}

bool TextureLoader::shouldGenerateMipmaps() const noexcept {
  return descriptor().numMipLevels > 1;
}

// NOLINTNEXTLINE(bugprone-exception-escape)
std::unique_ptr<IData> TextureLoader::loadInternal(
    igl::Result* IGL_NULLABLE outResult) const noexcept {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  const auto r = reader();
  const int length = r.size() > std::numeric_limits<int>::max() ? std::numeric_limits<int>::max()
                                                                : static_cast<int>(r.size());

  int x = 0, y = 0, comp = 0;
  void* data = nullptr;
  // Pass 4 for desired_channels to force RGBA instead of RGB.
  if (isFloatFormat_) {
    data = stbi_loadf_from_memory(r.data(), static_cast<int>(length), &x, &y, &comp, 4);
  } else {
    data = stbi_load_from_memory(r.data(), static_cast<int>(length), &x, &y, &comp, 4);
  }
  if (data == nullptr) {
    igl::Result::setResult(outResult, igl::Result::Code::RuntimeError, "Could not load image daa.");
    return nullptr;
  }

  return std::make_unique<StbImageData>(reinterpret_cast<uint8_t*>(data), memorySizeInBytes());
}
} // namespace

TextureLoaderFactory::TextureLoaderFactory(bool isFloatFormat) noexcept :
  isFloatFormat_{isFloatFormat} {}

// NOLINTNEXTLINE(bugprone-exception-escape)
bool TextureLoaderFactory::canCreateInternal(DataReader headerReader,
                                             igl::Result* IGL_NULLABLE outResult) const noexcept {
  IGL_PROFILER_FUNCTION();
  if (!isIdentifierValid(headerReader)) {
    igl::Result::setResult(outResult, igl::Result::Code::InvalidOperation, "Incorrect identifier.");
    return false;
  }

  return true;
}

// NOLINTNEXTLINE(bugprone-exception-escape)
std::unique_ptr<ITextureLoader> TextureLoaderFactory::tryCreateInternal(
    DataReader reader,
    igl::TextureFormat preferredFormat,
    igl::Result* IGL_NULLABLE outResult) const noexcept {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  const int length = reader.size() > std::numeric_limits<int>::max()
                         ? std::numeric_limits<int>::max()
                         : static_cast<int>(reader.size());

  int x = 0, y = 0, comp = 0;
  if (stbi_info_from_memory(reader.data(), length, &x, &y, &comp) == 0) {
    igl::Result::setResult(
        outResult, igl::Result::Code::InvalidOperation, "Could not get HDR metadata.");
    return nullptr;
  }

  if (x < 0 || y < 0 || comp < 0 || comp > 4) {
    igl::Result::setResult(outResult, igl::Result::Code::InvalidOperation, "Invalid HDR metadata.");
    return nullptr;
  }

  // Ensure the raw decompressed data size won't overflow signed int range when stb_image computes
  // it internally. PNG depth can be up to 16 bits, making the worst-case raw data size
  // approximately 2 * x * y * comp + y bytes. stb_image passes this value as int to
  // stbi_zlib_decode_malloc_guesssize_headerflag, so it must fit within INT_MAX to avoid
  // sign-extension to a huge size_t in malloc.
  const auto rawSizeEstimate =
      static_cast<uint64_t>(x) * static_cast<uint64_t>(y) * static_cast<uint64_t>(comp) * 2 +
      static_cast<uint64_t>(y);
  if (rawSizeEstimate > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
    igl::Result::setResult(outResult, igl::Result::Code::InvalidOperation, "Image is too large.");
    return nullptr;
  }

  return std::make_unique<TextureLoader>(reader, x, y, isFloatFormat_, preferredFormat);
}

} // namespace iglu::textureloader::stb::image
