/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <IGLU/texture_loader/ktx/TextureLoaderFactory.h>

#include <ktx.h>
#include <igl/IGLSafeC.h>
#include <igl/Macros.h>

// @fb-only
// @fb-only
// @fb-only

namespace iglu::textureloader::ktx {
namespace {

struct KtxDeleter {
  void operator()(void* p) const {
    ktxTexture_Destroy(ktxTexture(p));
  }
};

class TextureLoader : public ITextureLoader {
  using Super = ITextureLoader;

 public:
  TextureLoader(DataReader reader,
                const igl::TextureRangeDesc& range,
                igl::TextureFormat format,
                std::unique_ptr<ktxTexture, KtxDeleter> texture) noexcept;

  [[nodiscard]] bool canUploadSourceData() const noexcept final;
  [[nodiscard]] bool shouldGenerateMipmaps() const noexcept final;

  [[nodiscard]] size_t getMemorySizeInBytesFromFile(uint32_t miplevel) const noexcept final {
    // Structure to hold the data for the callback function
    struct Data {
      uint32_t mipLevel{0};
      ktx_uint64_t size = 0;
    };

    // Store the mip level in the userData struct
    Data userData = {
        .mipLevel = miplevel,
    };

    // Callback function to iterate over the mip levels and calculate the total size
    // Passed to the ktxTexture_IterateLevelFaces function
    PFNKTXITERCB iterCb = [](int miplevel,
                             int face,
                             int width,
                             int height,
                             int depth,
                             ktx_uint64_t faceLodSize,
                             void* pixels,
                             void* userdata) -> ktx_error_code_e {
      Data* data = static_cast<Data*>(userdata);
      data->size += (data->mipLevel == miplevel) ? faceLodSize : 0;
      return KTX_SUCCESS;
    };
    const auto result = ktxTexture_IterateLevelFaces(texture_.get(), iterCb, &userData);
    if (result == KTX_SUCCESS) {
      return userData.size;
    }

    return 0;
  }

  // NOLINTNEXTLINE(bugprone-exception-escape)
  [[nodiscard]] std::vector<uint32_t> mipLevelBytes() const noexcept override {
    std::vector<uint32_t> mipLevelBytes;
    mipLevelBytes.reserve(descriptor().numMipLevels);
    for (uint32_t i = 0; i < descriptor().numMipLevels; ++i) {
      mipLevelBytes.push_back(static_cast<uint32_t>(getMemorySizeInBytesFromFile(i)));
    }
    return mipLevelBytes;
  }

 private:
  void uploadInternal(igl::ITexture& texture,
                      igl::Result* IGL_NULLABLE outResult) const noexcept final;
  void loadToExternalMemoryInternal(uint8_t* IGL_NONNULL data,
                                    uint32_t length,
                                    igl::Result* IGL_NULLABLE outResult) const noexcept final;

  std::unique_ptr<ktxTexture, KtxDeleter> texture_;
};

TextureLoader::TextureLoader(DataReader reader,
                             const igl::TextureRangeDesc& range,
                             igl::TextureFormat format,
                             std::unique_ptr<ktxTexture, KtxDeleter> texture) noexcept :
  Super(reader), texture_(std::move(texture)) {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  auto& desc = mutableDescriptor();
  desc.format = format;
  desc.numLayers = range.numLayers;
  desc.width = range.width;
  desc.height = range.height;
  desc.depth = range.depth;
  desc.numMipLevels = shouldGenerateMipmaps()
                          ? igl::TextureDesc::calcNumMipLevels(desc.width, desc.height, desc.depth)
                          : range.numMipLevels;

  if (range.numFaces == 6u) {
    desc.type = igl::TextureType::Cube;
  } else if (desc.depth > 1) {
    desc.type = igl::TextureType::ThreeD;
  } else if (desc.numLayers > 1) {
    desc.type = igl::TextureType::TwoDArray;
  } else {
    desc.type = igl::TextureType::TwoD;
  }
}

bool TextureLoader::canUploadSourceData() const noexcept {
  return true;
}

bool TextureLoader::shouldGenerateMipmaps() const noexcept {
  return texture_->generateMipmaps;
}

// NOLINTNEXTLINE(bugprone-exception-escape)
void TextureLoader::uploadInternal(igl::ITexture& texture,
                                   igl::Result* IGL_NULLABLE outResult) const noexcept {
  IGL_PROFILER_FUNCTION();
  const auto& desc = descriptor();

  size_t offset = 0;
  for (uint32_t mipLevel = 0; mipLevel < desc.numMipLevels && mipLevel < texture_->numLevels;
       ++mipLevel) {
    const auto ktxResult =
        ktxTexture_GetImageOffset(ktxTexture(texture_.get()), mipLevel, 0, 0, &offset);
    if (ktxResult != KTX_SUCCESS) {
      IGL_LOG_ERROR(
          "Error getting KTX texture data: %d %s\n", ktxResult, ktxErrorString(ktxResult));
      igl::Result::setResult(
          outResult, igl::Result::Code::RuntimeError, "Error getting KTX texture data.");
    }
    texture.upload(texture.getFullRange(mipLevel), texture_->pData + offset);
  }

  igl::Result::setOk(outResult);
}

// NOLINTNEXTLINE(bugprone-exception-escape)
void TextureLoader::loadToExternalMemoryInternal(uint8_t* IGL_NONNULL data,
                                                 uint32_t length,
                                                 igl::Result* IGL_NULLABLE
                                                     outResult) const noexcept {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  const auto& desc = descriptor();

  size_t offsetDestination = 0;
  size_t offsetSource = 0;
  for (uint32_t mipLevel = 0; mipLevel < desc.numMipLevels && mipLevel < texture_->numLevels;
       ++mipLevel) {
    auto ktxResult =
        ktxTexture_GetImageOffset(ktxTexture(texture_.get()), mipLevel, 0, 0, &offsetSource);
    if (ktxResult != KTX_SUCCESS) {
      IGL_LOG_ERROR(
          "Error getting KTX texture data: %d %s\n", ktxResult, ktxErrorString(ktxResult));
      igl::Result::setResult(
          outResult, igl::Result::Code::RuntimeError, "Error getting KTX texture data.");
    }

    ktx_size_t mipLevelLength = 0;
// @fb-only
    // @fb-only
    // @fb-only
    // @fb-only
    // @fb-only
    // @fb-only
    // @fb-only
        // @fb-only
            // @fb-only
            // @fb-only
            // @fb-only
            // @fb-only
    // @fb-only
// @fb-only
      mipLevelLength = ktxTexture_GetImageSize(ktxTexture(texture_.get()), mipLevel);
// @fb-only
    // @fb-only
      // @fb-only
    // @fb-only
// @fb-only

    // Naively, we could just check mipmapLength > length - offset. However,
    // if offset is very large, e.g. size_t(-1), then destination_size - offset
    // will overflow `size_t` and hence act additive to destination_size.
    //
    // To avoid this, we properly compute the available_size and then check that.
    const size_t availableSize = offsetSource > length ? 0 : length - offsetSource;
    if (mipLevelLength > availableSize) {
      igl::Result::setResult(
          outResult, igl::Result::Code::InvalidOperation, "data length is too small.");
      return;
    }

    checked_memcpy_offset(
        data, length, offsetDestination, texture_->pData + offsetSource, mipLevelLength);
    offsetDestination += mipLevelLength;
  }
}
} // namespace

// NOLINTNEXTLINE(bugprone-exception-escape)
std::unique_ptr<ITextureLoader> TextureLoaderFactory::tryCreateInternal(
    DataReader reader,
    igl::TextureFormat /*preferredFormat*/,
    igl::Result* IGL_NULLABLE outResult) const noexcept {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  const auto range = textureRange(reader);
  auto result = range.validate();
  if (!result.isOk()) {
    igl::Result::setResult(outResult, std::move(result));
    return nullptr;
  }

  if (!validate(reader, range, outResult)) {
    return nullptr;
  }

  ktxTexture* rawTexture = nullptr;
  const auto ktxResult = ktxTexture_CreateFromMemory(
      reader.data(), reader.size(), KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT, &rawTexture);

  if (ktxResult != KTX_SUCCESS || rawTexture == nullptr) {
    IGL_LOG_ERROR("Error loading KTX texture: %d %s\n", ktxResult, ktxErrorString(ktxResult));
    igl::Result::setResult(
        outResult, igl::Result::Code::RuntimeError, "Error loading KTX texture.");
    if (rawTexture != nullptr) {
      ktxTexture_Destroy(rawTexture);
    }
    return nullptr;
  }

  auto texture = std::unique_ptr<ktxTexture, KtxDeleter>(rawTexture);

  if (ktxTexture_NeedsTranscoding(rawTexture)) {
#if IGL_PLATFORM_ANDROID || IGL_PLATFORM_IOS
    constexpr ktx_transcode_fmt_e transcodeFormat = KTX_TTF_ASTC_4x4_RGBA;
#else
    constexpr ktx_transcode_fmt_e transcodeFormat = KTX_TTF_BC7_RGBA;
#endif
    const auto transcodingResult =
        ktxTexture2_TranscodeBasis(reinterpret_cast<ktxTexture2*>(rawTexture), transcodeFormat, 0);
    if (transcodingResult != KTX_SUCCESS) {
      IGL_LOG_ERROR("Error transcoding KTX texture: %d %s\n",
                    transcodingResult,
                    ktxErrorString(transcodingResult));
      igl::Result::setResult(
          outResult, igl::Result::Code::RuntimeError, "Error transcoding KTX texture.");
      return nullptr;
    }
  }

  const auto format = textureFormat(rawTexture);
  if (format == igl::TextureFormat::Invalid) {
    igl::Result::setResult(
        outResult, igl::Result::Code::RuntimeError, "Unsupported KTX texture format.");
    return nullptr;
  }

  if (texture->numFaces == 6u && texture->numLayers > 1u) {
    igl::Result::setResult(
        outResult, igl::Result::Code::InvalidOperation, "Texture cube arrays not supported.");
    return nullptr;
  }

  if (texture->numLayers > 1 && texture->baseDepth > 1u) {
    igl::Result::setResult(
        outResult, igl::Result::Code::InvalidOperation, "3D texture arrays not supported.");
    return nullptr;
  }

  if (texture->numFaces != 1u && texture->numFaces != 6u) {
    igl::Result::setResult(outResult, igl::Result::Code::InvalidOperation, "faces must be 1 or 6.");
    return nullptr;
  }

  if (texture->numFaces == 6u && texture->baseDepth != 1u) {
    igl::Result::setResult(
        outResult, igl::Result::Code::InvalidOperation, "depth must be 1 for cube textures.");
    return nullptr;
  }

  if (texture->numFaces == 6u && texture->baseWidth != texture->baseHeight) {
    igl::Result::setResult(outResult,
                           igl::Result::Code::InvalidOperation,
                           "pixelWidth must match pixelHeight for cube textures.");
    return nullptr;
  }

  return std::make_unique<TextureLoader>(reader, range, format, std::move(texture));
}
} // namespace iglu::textureloader::ktx
