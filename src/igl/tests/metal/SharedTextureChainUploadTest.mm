/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#import <Metal/Metal.h>
#include <algorithm>
#include <string>
#include <vector>
#include <igl/IGL.h>
#include <igl/metal/Texture.h>
#include <igl/tests/util/Common.h>

namespace igl::tests {

/// Uploads a mip chain in one call, mostly to a texture in CPU-visible storage, where Metal writes
/// each level with `replaceRegion()`, and reads each level back.
class SharedTextureChainUploadTest : public ::testing::Test {
 public:
  void SetUp() override {
    setDebugBreakEnabled(false);
    util::createDeviceAndQueue(device_, cmdQueue_);
    ASSERT_NE(device_, nullptr);
  }

 protected:
  std::shared_ptr<IDevice> device_;
  std::shared_ptr<ICommandQueue> cmdQueue_;
};

namespace {
/// Returns `packed` followed by as many `sentinel` elements again. A level read at a larger level's
/// row pitch stays inside the buffer and fails the comparison instead of reading past the end.
template<typename T>
std::vector<T> withSentinelPadding(const std::vector<T>& packed, T sentinel) {
  std::vector<T> padded = packed;
  padded.resize(packed.size() * 2, sentinel);
  return padded;
}

/// Reads level `level` of slice `slice` of a square 2D RGBA8 texture, `side` texels wide, through a
/// blit into a CPU-visible buffer, which works in every storage mode.
std::vector<uint32_t> readLevel(id<MTLTexture> texture,
                                NSUInteger slice,
                                NSUInteger level,
                                NSUInteger side) {
  const NSUInteger bytesPerRow = side * sizeof(uint32_t);
  const id<MTLBuffer> buffer = [texture.device newBufferWithLength:bytesPerRow * side
                                                           options:MTLResourceStorageModeShared];
  if (buffer == nil) {
    ADD_FAILURE() << "no readback buffer";
    return {};
  }
  const id<MTLCommandBuffer> commandBuffer = [[texture.device newCommandQueue] commandBuffer];
  const id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
  [blit copyFromTexture:texture
                   sourceSlice:slice
                   sourceLevel:level
                  sourceOrigin:MTLOriginMake(0, 0, 0)
                    sourceSize:MTLSizeMake(side, side, 1)
                      toBuffer:buffer
             destinationOffset:0
        destinationBytesPerRow:bytesPerRow
      destinationBytesPerImage:bytesPerRow * side];
  [blit endEncoding];
  [commandBuffer commit];
  [commandBuffer waitUntilCompleted];
  const auto* texels = static_cast<const uint32_t*>(buffer.contents);
  return {texels, texels + side * side};
}
} // namespace

// A 3D chain uploaded in one call to CPU-visible storage is read level by level, each level at its
// own row and image pitch.
TEST_F(SharedTextureChainUploadTest, ThreeDChainReadsEachLevelAtItsPitch) {
  const TextureDesc desc{
      .width = 4,
      .height = 4,
      .depth = 4,
      .usage = TextureDesc::TextureUsageBits::Sampled,
      .numMipLevels = 3,
      .type = TextureType::ThreeD,
      .format = TextureFormat::RGBA_UNorm8,
  };
  Result result;
  auto texture = device_->createTexture(desc, &result);
  ASSERT_TRUE(result.isOk()) << result.message;
  ASSERT_NE(texture, nullptr);
  const id<MTLTexture> nativeTexture = static_cast<metal::Texture&>(*texture).get();
  ASSERT_NE(nativeTexture.storageMode, MTLStorageModePrivate);
  std::vector<std::vector<uint32_t>> levels;
  std::vector<uint32_t> chain;
  for (uint32_t level = 0; level < desc.numMipLevels; ++level) {
    const uint32_t side = desc.width >> level;
    std::vector<uint32_t> texels(static_cast<size_t>(side) * side * side);
    for (size_t i = 0; i < texels.size(); ++i) {
      texels[i] = 0x01000000u * (level + 1) + static_cast<uint32_t>(i);
    }
    chain.insert(chain.end(), texels.begin(), texels.end());
    levels.push_back(std::move(texels));
  }
  result =
      texture->upload(texture->getFullMipRange(), withSentinelPadding(chain, 0xeeeeeeeeu).data());
  ASSERT_TRUE(result.isOk()) << result.message;
  for (uint32_t level = 0; level < desc.numMipLevels; ++level) {
    const uint32_t side = desc.width >> level;
    std::vector<uint32_t> actual(levels[level].size());
    [nativeTexture getBytes:actual.data()
                bytesPerRow:side * sizeof(uint32_t)
              bytesPerImage:side * side * sizeof(uint32_t)
                 fromRegion:MTLRegionMake3D(0, 0, 0, side, side, side)
                mipmapLevel:level
                      slice:0];
    EXPECT_EQ(actual, levels[level]) << "level " << level;
  }
}

// A cube chain uploaded in one call to CPU-visible storage is read face by face and level by level,
// each level at its own row pitch. No two rows of the chain share a value.
TEST_F(SharedTextureChainUploadTest, CubeChainReadsEachFaceAtItsLevelPitch) {
  const TextureDesc desc{
      .width = 8,
      .height = 8,
      .usage = TextureDesc::TextureUsageBits::Sampled,
      .numMipLevels = 3,
      .type = TextureType::Cube,
      .format = TextureFormat::RGBA_UNorm8,
  };
  Result result;
  auto texture = device_->createTexture(desc, &result);
  ASSERT_TRUE(result.isOk()) << result.message;
  ASSERT_NE(texture, nullptr);
  const id<MTLTexture> nativeTexture = static_cast<metal::Texture&>(*texture).get();
  ASSERT_NE(nativeTexture.storageMode, MTLStorageModePrivate);
  // The chain holds each level's six faces in turn.
  std::vector<std::vector<std::vector<uint32_t>>> faces(desc.numMipLevels);
  std::vector<uint32_t> chain;
  for (uint32_t level = 0; level < desc.numMipLevels; ++level) {
    const uint32_t side = desc.width >> level;
    for (uint32_t face = 0; face < 6; ++face) {
      std::vector<uint32_t> texels;
      for (uint32_t row = 0; row < side; ++row) {
        texels.insert(texels.end(), side, 0x01000000u * (level + 1) + 0x10000u * face + row);
      }
      chain.insert(chain.end(), texels.begin(), texels.end());
      faces[level].push_back(std::move(texels));
    }
  }

  result = texture->upload(texture->getFullRange(0, desc.numMipLevels),
                           withSentinelPadding(chain, 0xeeeeeeeeu).data());

  ASSERT_TRUE(result.isOk()) << result.message;
  for (uint32_t level = 0; level < desc.numMipLevels; ++level) {
    const uint32_t side = desc.width >> level;
    for (uint32_t face = 0; face < 6; ++face) {
      std::vector<uint32_t> actual(faces[level][face].size());
      [nativeTexture getBytes:actual.data()
                  bytesPerRow:side * sizeof(uint32_t)
                bytesPerImage:0
                   fromRegion:MTLRegionMake2D(0, 0, side, side)
                  mipmapLevel:level
                        slice:face];
      EXPECT_EQ(actual, faces[level][face]) << "level " << level << ", face " << face;
    }
  }
}

// A chain uploaded in one call with `bytesPerRow` set to the packed pitch of the range's first
// level, the one nonzero pitch `upload()` accepts for a chain, is read at each level's own pitch:
// 2D chains from level 0 and from level 1, and a 2D array chain, in CPU-visible storage and in
// Private storage, which Metal fills through a staging buffer.
TEST_F(SharedTextureChainUploadTest, ChainWithFirstLevelPitchReadsEachLevelAtItsPitch) {
  const auto uploadAndRead = [this](ResourceStorage storage,
                                    TextureType type,
                                    uint32_t numLayers,
                                    uint32_t firstLevel,
                                    uint32_t numLevels) {
    SCOPED_TRACE(std::string(storage == ResourceStorage::Private ? "Private" : "default") +
                 " storage, " + std::to_string(numLayers) + " layers, levels " +
                 std::to_string(firstLevel) + " to " + std::to_string(firstLevel + numLevels - 1));
    TextureDesc desc{
        .width = 8,
        .height = 8,
        .usage = TextureDesc::TextureUsageBits::Sampled,
        .numMipLevels = 4,
        .type = type,
        .format = TextureFormat::RGBA_UNorm8,
        .storage = storage,
    };
    desc.numLayers = numLayers;
    Result result;
    auto texture = device_->createTexture(desc, &result);
    ASSERT_TRUE(result.isOk()) << result.message;
    ASSERT_NE(texture, nullptr);
    const id<MTLTexture> nativeTexture = static_cast<metal::Texture&>(*texture).get();
    ASSERT_EQ(nativeTexture.storageMode == MTLStorageModePrivate,
              storage == ResourceStorage::Private);
    // The chain holds each level's layers in turn. No two rows of it share a value.
    std::vector<std::vector<std::vector<uint32_t>>> slices;
    std::vector<uint32_t> chain;
    for (uint32_t level = firstLevel; level < firstLevel + numLevels; ++level) {
      const uint32_t side = desc.width >> level;
      slices.emplace_back();
      for (uint32_t layer = 0; layer < numLayers; ++layer) {
        std::vector<uint32_t> texels;
        for (uint32_t row = 0; row < side; ++row) {
          texels.insert(
              texels.end(), side, 0xff000000u | ((level + 1) << 16) | ((row + 1) << 8) | layer);
        }
        chain.insert(chain.end(), texels.begin(), texels.end());
        slices.back().push_back(std::move(texels));
      }
    }
    const auto range = texture->getFullRange(firstLevel, numLevels);
    const size_t firstLevelPitch = texture->getProperties().getBytesPerRow(range);
    ASSERT_EQ(firstLevelPitch, (desc.width >> firstLevel) * sizeof(uint32_t));

    result =
        texture->upload(range, withSentinelPadding(chain, 0xeeeeeeeeu).data(), firstLevelPitch);

    ASSERT_TRUE(result.isOk()) << result.message;
    for (uint32_t i = 0; i < numLevels; ++i) {
      const uint32_t level = firstLevel + i;
      for (uint32_t layer = 0; layer < numLayers; ++layer) {
        EXPECT_EQ(readLevel(nativeTexture, layer, level, desc.width >> level), slices[i][layer])
            << "level " << level << ", layer " << layer;
      }
    }
  };
  for (const auto storage : {ResourceStorage::Invalid, ResourceStorage::Private}) {
    uploadAndRead(storage, TextureType::TwoD, 1, 0, 4);
    uploadAndRead(storage, TextureType::TwoD, 1, 1, 2);
    uploadAndRead(storage, TextureType::TwoDArray, 2, 0, 4);
  }
}

#if IGL_PLATFORM_MACOSX
// A compressed chain uploaded in one call to CPU-visible storage is read level by level, each level
// at its own pitch of block rows. macOS only: the iOS simulator reads back level 0 for the other
// levels of a compressed texture.
TEST_F(SharedTextureChainUploadTest, CompressedChainReadsEachLevel) {
  size_t checkedFormats = 0;
  for (const auto format : {TextureFormat::RGBA_BC7_UNORM_4x4,
                            TextureFormat::RGBA_ASTC_4x4,
                            TextureFormat::RGBA8_EAC_ETC2}) {
    if ((device_->getTextureFormatCapabilities(format) &
         ICapabilities::TextureFormatCapabilityBits::Sampled) == 0) {
      continue;
    }
    ++checkedFormats;
    // 16 x 16 texels in 4 x 4 blocks of 16 bytes: 4 x 4, 2 x 2 and 1 x 1 blocks.
    const TextureDesc desc{
        .width = 16,
        .height = 16,
        .usage = TextureDesc::TextureUsageBits::Sampled,
        .numMipLevels = 3,
        .type = TextureType::TwoD,
        .format = format,
    };
    Result result;
    auto texture = device_->createTexture(desc, &result);
    ASSERT_TRUE(result.isOk()) << result.message << " format " << static_cast<int>(format);
    ASSERT_NE(texture, nullptr);
    const id<MTLTexture> nativeTexture = static_cast<metal::Texture&>(*texture).get();
    ASSERT_NE(nativeTexture.storageMode, MTLStorageModePrivate);
    std::vector<std::vector<uint8_t>> levels;
    std::vector<uint8_t> chain;
    for (uint32_t level = 0; level < desc.numMipLevels; ++level) {
      const uint32_t blocks = 4 >> level;
      std::vector<uint8_t> bytes(static_cast<size_t>(blocks) * blocks * 16);
      for (size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<uint8_t>(i * 3 + level * 101);
      }
      chain.insert(chain.end(), bytes.begin(), bytes.end());
      levels.push_back(std::move(bytes));
    }
    result = texture->upload(texture->getFullRange(0, desc.numMipLevels),
                             withSentinelPadding(chain, static_cast<uint8_t>(0xee)).data());
    ASSERT_TRUE(result.isOk()) << result.message << " format " << static_cast<int>(format);
    for (uint32_t level = 0; level < desc.numMipLevels; ++level) {
      const uint32_t blocks = 4 >> level;
      std::vector<uint8_t> actual(levels[level].size());
      [nativeTexture getBytes:actual.data()
                  bytesPerRow:blocks * 16
                   fromRegion:MTLRegionMake2D(0, 0, blocks * 4, blocks * 4)
                  mipmapLevel:level];
      EXPECT_EQ(actual, levels[level])
          << "format " << static_cast<int>(format) << ", level " << level;
    }
  }
  EXPECT_GT(checkedFormats, 0u) << "the device samples a 16-byte-block compressed format";
}

// A block-compressed 3D chain uploaded in one call to CPU-visible storage is read slice by slice,
// each depth slice at its level's pitch of block rows. macOS only, as above.
TEST_F(SharedTextureChainUploadTest, Compressed3DChainReadsEachSlice) {
  constexpr auto kFormat = TextureFormat::RGBA_BC7_UNORM_4x4;
  ASSERT_NE(device_->getTextureFormatCapabilities(kFormat) &
                ICapabilities::TextureFormatCapabilityBits::Sampled,
            0)
      << "macOS samples BC7";
  // 16 x 16 x 4 texels in 4 x 4 blocks of 16 bytes: 4 slices of 4 x 4 blocks, then 2 of 2 x 2.
  const TextureDesc desc{
      .width = 16,
      .height = 16,
      .depth = 4,
      .usage = TextureDesc::TextureUsageBits::Sampled,
      .numMipLevels = 2,
      .type = TextureType::ThreeD,
      .format = kFormat,
  };
  Result result;
  auto texture = device_->createTexture(desc, &result);
  ASSERT_TRUE(result.isOk()) << result.message;
  ASSERT_NE(texture, nullptr);
  const id<MTLTexture> nativeTexture = static_cast<metal::Texture&>(*texture).get();
  ASSERT_NE(nativeTexture.storageMode, MTLStorageModePrivate);
  std::vector<std::vector<uint8_t>> levels;
  std::vector<uint8_t> chain;
  // Where a level's last slice ends if its slices are read the row pitch times the height in texels
  // apart, 4 times their packed spacing: byte 3328 for level 0, past the 1152 bytes of packed data.
  size_t texelRowsReadEnd = 0;
  for (uint32_t level = 0; level < desc.numMipLevels; ++level) {
    const uint32_t blocks = 4 >> level;
    const uint32_t depth = desc.depth >> level;
    const size_t rowPitch = static_cast<size_t>(blocks) * 16;
    const size_t sliceBytes = rowPitch * blocks;
    texelRowsReadEnd =
        std::max(texelRowsReadEnd, chain.size() + (depth - 1) * rowPitch * blocks * 4 + sliceBytes);
    std::vector<uint8_t> bytes(sliceBytes * depth);
    // The slice index is in each byte, so no two slices of a level hold the same bytes.
    for (size_t i = 0; i < bytes.size(); ++i) {
      bytes[i] = static_cast<uint8_t>(i * 7 + (i / sliceBytes) * 31 + level * 53);
    }
    chain.insert(chain.end(), bytes.begin(), bytes.end());
    levels.push_back(std::move(bytes));
  }
  // Sentinel bytes after the packed data keep a slice read from such an offset inside the buffer,
  // so it fails the comparison below instead of reading past the end.
  ASSERT_GT(texelRowsReadEnd, chain.size());
  chain.resize(texelRowsReadEnd, 0xEE);

  result = texture->upload(texture->getFullMipRange(), chain.data());

  ASSERT_TRUE(result.isOk()) << result.message;
  for (uint32_t level = 0; level < desc.numMipLevels; ++level) {
    const uint32_t blocks = 4 >> level;
    const uint32_t depth = desc.depth >> level;
    std::vector<uint8_t> actual(levels[level].size());
    [nativeTexture getBytes:actual.data()
                bytesPerRow:blocks * 16
              bytesPerImage:blocks * blocks * 16
                 fromRegion:MTLRegionMake3D(0, 0, 0, blocks * 4, blocks * 4, depth)
                mipmapLevel:level
                      slice:0];
    EXPECT_EQ(actual, levels[level]) << "level " << level;
  }
}
#endif // IGL_PLATFORM_MACOSX

} // namespace igl::tests
