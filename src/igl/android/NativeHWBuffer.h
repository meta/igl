/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// @fb-only
// @fb-only

#include <cstddef>
#include <cstdint>
#include <igl/Config.h>
#include <igl/IGLFolly.h>

#if defined(IGL_ANDROID_HWBUFFER_SUPPORTED)

#if !defined(AHARDWAREBUFFER_FORMAT_YCbCr_420_SP_VENUS)
#define AHARDWAREBUFFER_FORMAT_YCbCr_420_SP_VENUS 0x7FA30C06
#endif

#if !defined(COLOR_QCOM_FORMATYUV420PackedSemiPlanar32m)
#define COLOR_QCOM_FORMATYUV420PackedSemiPlanar32m 0x7FA30C04
#endif

#include <android/hardware_buffer.h>
#include <igl/Texture.h>
#include <igl/TextureFormat.h>

namespace igl::android {

class INativeHWTextureBuffer {
 public:
  struct LockGuard {
   public:
    ~LockGuard();

    LockGuard(const LockGuard&) = delete;
    LockGuard(LockGuard&& g) noexcept;

   private:
    friend class INativeHWTextureBuffer;

    LockGuard(const INativeHWTextureBuffer* hwBufferOwner = nullptr);

    const INativeHWTextureBuffer* hwBufferOwner_;
  };

  struct RangeDesc : TextureRangeDesc {
    size_t stride = 0;
  };

  virtual ~INativeHWTextureBuffer() {
    if (hwBuffer_ != nullptr) {
      AHardwareBuffer_release(hwBuffer_);
      hwBuffer_ = nullptr;
    }
  }

  Result createWithHWBuffer(AHardwareBuffer* buffer);
  /// `dataSpace` is the buffer's Android dataspace as AImage_getDataSpace() reports it, or 0 when
  /// unknown.
  Result createWithHWBuffer(AHardwareBuffer* buffer, int32_t dataSpace);

  Result createHWBuffer(const TextureDesc& desc, bool hasStorageAlready, bool surfaceComposite);

  [[nodiscard]] LockGuard lockHWBuffer(std::byte * IGL_NULLABLE * IGL_NONNULL dst,
                                       RangeDesc& outRange,
                                       Result* outResult) const;

  Result lockHWBuffer(std::byte * IGL_NULLABLE * IGL_NONNULL dst, RangeDesc& outRange) const;
  Result unlockHWBuffer() const;

  [[nodiscard]] AHardwareBuffer* getHardwareBuffer() const;

  [[nodiscard]] TextureDesc getTextureDesc() const;

 protected:
  Result uploadToHWBuffer(const TextureFormatProperties& props,
                          const TextureRangeDesc& range,
                          const void* IGL_NULLABLE data,
                          size_t bytesPerRow) const;
  virtual Result createTextureInternal(AHardwareBuffer* buffer) = 0;
  AHardwareBuffer* hwBuffer_ = nullptr;
  TextureDesc textureDesc_;
  // The dataspace passed to createWithHWBuffer(), for createTextureInternal(); 0 when unknown.
  int32_t dataSpace_{0};
};

// utils

uint32_t getNativeHWFormat(TextureFormat iglFormat);
uint32_t getNativeHWBufferUsage(const TextureDesc& desc);

TextureFormat getIglFormat(uint32_t nativeFormat);
TextureDesc::TextureUsage getIglBufferUsage(uint64_t nativeUsage);

Result allocateNativeHWBuffer(const TextureDesc& desc,
                              bool surfaceComposite,
                              AHardwareBuffer** buffer);

} // namespace igl::android

#endif // defined(IGL_ANDROID_HWBUFFER_SUPPORTED)
