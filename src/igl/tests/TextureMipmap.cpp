/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "Texture.h"
#include "util/TextureValidationHelpers.h"

#include <algorithm>
#include <cstdarg>
#include <cstddef>
#include <string>
#include <vector>
#include <igl/CommandBuffer.h>

namespace igl::tests {

//
// Test render to mip
//
// Create a square output texture with a mip chain and render several different colors into each
// mip level. Read back individual mips to make sure they were written to correctly.
//

TEST_F(TextureTest, RenderToMip) {
  Result ret;
  std::shared_ptr<IRenderPipelineState> pipelineState;

  // Use a square output texture with mips
  constexpr uint32_t kNumMipLevels = 4;
  constexpr uint32_t kOutputTexWidth = 8u;
  constexpr uint32_t kOutputTexHeight = 8u;
  static_assert(kOutputTexWidth > 1);
  static_assert(1 << (kNumMipLevels - 1) == kOutputTexWidth);
  static_assert(kOutputTexWidth == kOutputTexHeight);

  static constexpr std::array<uint32_t, kNumMipLevels> kColors = {
      0xdeadbeef, 0x8badf00d, 0xc00010ff, 0xbaaaaaad};

  std::vector<std::vector<uint32_t>> inputTexData{
      std::vector(64 /* 8 * 8 */, kColors[0]),
      std::vector(16 /* 4 * 4 */, kColors[1]),
      std::vector(4 /* 2 * 2 */, kColors[2]),
      std::vector(1 /* 1 * 1 */, kColors[3]),
  };

  //---------------------------------------------------------------------
  // Create output texture with mip levels and attach it to a framebuffer
  //---------------------------------------------------------------------
  TextureDesc texDesc = TextureDesc::new2D(TextureFormat::RGBA_UNorm8,
                                           kOutputTexWidth,
                                           kOutputTexHeight,
                                           TextureDesc::TextureUsageBits::Sampled |
                                               TextureDesc::TextureUsageBits::Attachment);
  texDesc.numMipLevels = kNumMipLevels;

  auto outputTex = iglDev_->createTexture(texDesc, &ret);
  ASSERT_EQ(ret.code, Result::Code::Ok);
  ASSERT_TRUE(outputTex != nullptr);

  // Create framebuffer using the output texture
  const FramebufferDesc framebufferDesc{.colorAttachments = {{.texture = outputTex}}};
  auto fb = iglDev_->createFramebuffer(framebufferDesc, &ret);
  ASSERT_EQ(ret.code, Result::Code::Ok);
  ASSERT_TRUE(fb != nullptr);

  //----------------
  // Create Pipeline
  //----------------
  pipelineState = iglDev_->createRenderPipeline(renderPipelineDesc_, &ret);
  ASSERT_EQ(ret.code, Result::Code::Ok);
  ASSERT_TRUE(pipelineState != nullptr);

  //-------------------------
  // Render to each mip level
  //-------------------------
  for (auto mipLevel = 0; mipLevel < kNumMipLevels; mipLevel++) {
    //---------------------
    // Create input texture
    //---------------------
    const int inTexWidth = kOutputTexWidth >> mipLevel;
    texDesc = TextureDesc::new2D(
        TextureFormat::RGBA_UNorm8, inTexWidth, inTexWidth, TextureDesc::TextureUsageBits::Sampled);
    inputTexture_ = iglDev_->createTexture(texDesc, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(inputTexture_ != nullptr);

    // Initialize the input texture's color
    auto rangeDesc = TextureRangeDesc::new2D(0, 0, inTexWidth, inTexWidth);
    inputTexture_->upload(rangeDesc, inputTexData[mipLevel].data());

    cmdBuf_ = cmdQueue_->createCommandBuffer(cbDesc_, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(cmdBuf_ != nullptr);

    // Modify render pass to only draw to nth mip level
    renderPass_.colorAttachments[0].mipLevel = mipLevel;

    auto cmds = cmdBuf_->createRenderCommandEncoder(renderPass_, fb);
    cmds->bindVertexBuffer(data::shader::kSimplePosIndex, *vb_);
    cmds->bindVertexBuffer(data::shader::kSimpleUvIndex, *uv_);

    cmds->bindRenderPipelineState(pipelineState);

    cmds->bindTexture(textureUnit_, BindTarget::kFragment, inputTexture_.get());
    cmds->bindSamplerState(textureUnit_, BindTarget::kFragment, samp_.get());

    cmds->bindIndexBuffer(*ib_, IndexFormat::UInt16);
    cmds->drawIndexed(6);

    cmds->endEncoding();

    cmdQueue_->submit(*cmdBuf_);

    cmdBuf_->waitUntilCompleted();
  }

  // Do readback in a separate loop to ensure all mip levels have been rendered.
  for (size_t mipLevel = 0; mipLevel < kNumMipLevels; mipLevel++) {
    //----------------
    // Validate output
    //----------------
    util::validateFramebufferTextureRange(*iglDev_,
                                          *cmdQueue_,
                                          *fb,
                                          outputTex->getFullRange(mipLevel),
                                          inputTexData[mipLevel].data(),
                                          (std::string("Mip ") + std::to_string(mipLevel)).c_str());
  }
}

namespace {
/// How `testUploadToMip()` uploads the chain.
enum class MipUpload : uint8_t {
  /// One `upload()` per level.
  LevelByLevel,
  /// One `upload()` of the whole chain, `bytesPerRow` 0.
  Single,
  /// One `upload()` of the whole chain, `bytesPerRow` the tightly packed row pitch of level 0, the
  /// first mip level in the range.
  SingleWithBasePitch,
  /// One `upload()` of the base level, then one `upload()` of every other level.
  BaseThenRest,
  /// As `BaseThenRest`, with `bytesPerRow` of the second call the tightly packed row pitch of
  /// level 1, the first mip level in its range.
  BaseThenRestWithPitch,
};

/// Counts the IGL debug aborts raised while it exists, in builds that raise them.
class DebugAbortCounter final {
 public:
  DebugAbortCounter() noexcept : previous_(iglGetDebugAbortListener()) {
    abortCount = 0;
    iglSetDebugAbortListener(&record);
  }
  ~DebugAbortCounter() noexcept {
    iglSetDebugAbortListener(previous_);
  }
  DebugAbortCounter(const DebugAbortCounter&) = delete;
  DebugAbortCounter& operator=(const DebugAbortCounter&) = delete;
  DebugAbortCounter(DebugAbortCounter&&) = delete;
  DebugAbortCounter& operator=(DebugAbortCounter&&) = delete;

  [[nodiscard]] size_t aborts() const noexcept {
    return abortCount;
  }

 private:
  static void record(const char* /*category*/,
                     const char* /*reason*/,
                     const char* /*file*/,
                     const char* /*func*/,
                     int /*line*/,
                     const char* /*format*/,
                     va_list /*ap*/) {
    ++abortCount;
  }

  // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
  inline static size_t abortCount = 0;
  IGLErrorHandlerFunc previous_;
};

/// Uploads a `width` x `height` RGBA8 chain of `numMipLevels` levels, packed level after level
/// with each level's rows at that level's own pitch, and reads each level back. No two rows of the
/// chain share a color, so a level read at another level's pitch reads the wrong rows. The accepted
/// uploads raise no IGL debug abort.
void testUploadToMip(IDevice& device,
                     ICommandQueue& cmdQueue,
                     MipUpload mode,
                     uint32_t width = 8,
                     uint32_t height = 8,
                     uint32_t numMipLevels = 4) {
  SCOPED_TRACE("mode " + std::to_string(static_cast<int>(mode)) + ", " + std::to_string(width) +
               " x " + std::to_string(height) + ", " + std::to_string(numMipLevels) + " levels");
  Result ret;
  const TextureDesc texDesc = [&] {
    TextureDesc desc = TextureDesc::new2D(TextureFormat::RGBA_UNorm8,
                                          width,
                                          height,
                                          TextureDesc::TextureUsageBits::Sampled |
                                              TextureDesc::TextureUsageBits::Attachment);
    desc.numMipLevels = numMipLevels;
    return desc;
  }();
  auto tex = device.createTexture(texDesc, &ret);
  ASSERT_EQ(ret.code, Result::Code::Ok) << ret.message;
  ASSERT_TRUE(tex != nullptr);

  std::vector<std::vector<uint32_t>> levels;
  std::vector<uint32_t> chain;
  for (uint32_t mipLevel = 0; mipLevel < numMipLevels; ++mipLevel) {
    const uint32_t mipWidth = std::max(width >> mipLevel, 1u);
    const uint32_t mipHeight = std::max(height >> mipLevel, 1u);
    std::vector<uint32_t> level;
    for (uint32_t row = 0; row < mipHeight; ++row) {
      // RGBA8 read as a little-endian word: A opaque, B the level, G the row, R a constant 0x40.
      const uint32_t color = 0xff000000u | ((mipLevel + 1) << 16) | ((row + 1) << 8) | 0x40u;
      level.insert(level.end(), mipWidth, color);
    }
    chain.insert(chain.end(), level.begin(), level.end());
    levels.push_back(std::move(level));
  }
  const auto fullRange = tex->getFullRange(0, numMipLevels);
  ASSERT_EQ(chain.size() * sizeof(uint32_t), tex->getProperties().getBytesPerRange(fullRange));
  // The uploads read the chain followed by as many sentinel texels again, so a level read at a
  // larger level's row pitch stays inside the buffer and fails the readback instead of reading
  // past the end.
  const std::vector<uint32_t> source = [&] {
    std::vector<uint32_t> padded = chain;
    padded.resize(chain.size() * 2, 0xeeeeeeeeu);
    return padded;
  }();

  const size_t basePitch = tex->getProperties().getBytesPerRow(tex->getFullRange(0));
  {
    const DebugAbortCounter debugAborts;
    switch (mode) {
    case MipUpload::LevelByLevel:
      for (uint32_t mipLevel = 0; mipLevel < numMipLevels; ++mipLevel) {
        ret = tex->upload(tex->getFullRange(mipLevel), levels[mipLevel].data());
        EXPECT_EQ(ret.code, Result::Code::Ok) << ret.message;
      }
      break;
    case MipUpload::Single:
      ret = tex->upload(fullRange, source.data());
      EXPECT_EQ(ret.code, Result::Code::Ok) << ret.message;
      break;
    case MipUpload::SingleWithBasePitch:
      ret = tex->upload(fullRange, source.data(), basePitch);
      EXPECT_EQ(ret.code, Result::Code::Ok) << ret.message;
      break;
    case MipUpload::BaseThenRest:
      ret = tex->upload(tex->getFullRange(0), levels[0].data());
      EXPECT_EQ(ret.code, Result::Code::Ok) << ret.message;
      ret = tex->upload(tex->getFullRange(1, numMipLevels - 1), source.data() + levels[0].size());
      EXPECT_EQ(ret.code, Result::Code::Ok) << ret.message;
      break;
    case MipUpload::BaseThenRestWithPitch:
      ret = tex->upload(tex->getFullRange(0), levels[0].data());
      EXPECT_EQ(ret.code, Result::Code::Ok) << ret.message;
      ret = tex->upload(tex->getFullRange(1, numMipLevels - 1),
                        source.data() + levels[0].size(),
                        tex->getProperties().getBytesPerRow(tex->getFullRange(1)));
      EXPECT_EQ(ret.code, Result::Code::Ok) << ret.message;
      break;
    }
    EXPECT_EQ(debugAborts.aborts(), 0u);
  }
  const auto expectEveryLevel = [&](const char* when) {
    for (uint32_t mipLevel = 0; mipLevel < numMipLevels; ++mipLevel) {
      util::validateUploadedTextureRange(
          device,
          cmdQueue,
          tex,
          tex->getFullRange(mipLevel),
          levels[mipLevel].data(),
          (std::string(when) + ", mip " + std::to_string(mipLevel)).c_str());
    }
  };
  expectEveryLevel("Uploaded");

  // A refused upload writes nothing: its texels differ from the chain's in every bit, so any write
  // of them shows in the readback. The sentinel texels follow them, as in `source`.
  std::vector<uint32_t> inverted(source.size(), 0xeeeeeeeeu);
  for (size_t i = 0; i < chain.size(); ++i) {
    inverted[i] = ~chain[i];
  }
  const auto expectRefused =
      [&](const TextureRangeDesc& range, size_t firstTexel, size_t pitch, const char* when) {
        const Result refused = tex->upload(range, inverted.data() + firstTexel, pitch);
        EXPECT_EQ(refused.code, Result::Code::ArgumentInvalid) << when;
        expectEveryLevel(when);
      };
  if (mode == MipUpload::SingleWithBasePitch) {
    // Any other nonzero pitch is refused for a chain.
    expectRefused(fullRange, 0, basePitch + 4, "After a refused pitch");
  }
  if (mode == MipUpload::BaseThenRestWithPitch && numMipLevels > 2) {
    // A chain that starts at level 1 refuses level 0's pitch: its first mip level is level 1.
    expectRefused(tex->getFullRange(1, numMipLevels - 1),
                  levels[0].size(),
                  basePitch,
                  "After a refused level 0 pitch");
  }
}
} // namespace

/// A chain uploaded one level per call, or as level 0 and then every other level in one call (with
/// `bytesPerRow` 0 or the tightly packed row pitch of level 1, the first level in that range), is
/// read back level by level. That range refuses level 0's pitch.
TEST_F(TextureTest, UploadToMipLevelByLevel) {
  testUploadToMip(*iglDev_, *cmdQueue_, MipUpload::LevelByLevel);
  testUploadToMip(*iglDev_, *cmdQueue_, MipUpload::BaseThenRest);
  testUploadToMip(*iglDev_, *cmdQueue_, MipUpload::BaseThenRestWithPitch);
}

/// A chain uploaded in one call is read level by level at each level's own row pitch: with
/// `bytesPerRow` 0, with the tightly packed row pitch of its first level (the only other value a
/// chain accepts), for a 2-level chain, and for levels that are not powers of two (7 x 5, 3 x 2,
/// 1 x 1), where level 1's pitch is not level 0's halved.
TEST_F(TextureTest, UploadToMipSingleUpload) {
  testUploadToMip(*iglDev_, *cmdQueue_, MipUpload::Single);
  testUploadToMip(*iglDev_, *cmdQueue_, MipUpload::SingleWithBasePitch);
  testUploadToMip(*iglDev_, *cmdQueue_, MipUpload::SingleWithBasePitch, 8, 8, 2);
  if (iglDev_->hasFeature(DeviceFeatures::TextureNotPot)) {
    testUploadToMip(*iglDev_, *cmdQueue_, MipUpload::Single, 7, 5, 3);
  }
}

namespace {
void testGenerateMipmap(IDevice& device, ICommandQueue& cmdQueue, bool withCommandQueue) {
  Result ret;

  // Use a square output texture with mips
  constexpr uint32_t kNumMipLevels = 2;
  constexpr uint32_t kTexWidth = 2u;
  constexpr uint32_t kTexHeight = 2u;
  static_assert(kTexWidth > 1);
  static_assert(1 << (kNumMipLevels - 1) == kTexWidth);
  static_assert(kTexWidth == kTexHeight);

  constexpr uint32_t kColor = 0xdeadbeef;
  constexpr std::array<uint32_t, 4> kBaseMipData = {kColor, kColor, kColor, kColor};
  constexpr std::array<uint32_t, 1> kInitialMip1Data = {0};
  constexpr std::array<uint32_t, 1> kGeneratedMip1Data = {kColor};

  //---------------------------------------------------------------------
  // Create texture with mip levels
  //---------------------------------------------------------------------
  TextureDesc texDesc = TextureDesc::new2D(
      TextureFormat::RGBA_UNorm8, kTexWidth, kTexWidth, TextureDesc::TextureUsageBits::Sampled);
  texDesc.numMipLevels = kNumMipLevels;
  auto tex = device.createTexture(texDesc, &ret);
  ASSERT_EQ(ret.code, Result::Code::Ok) << ret.message;
  ASSERT_TRUE(tex != nullptr);

  //---------------------------------------------------------------------
  // Validate initial state, upload pixel data, and generate mipmaps
  //---------------------------------------------------------------------
  ret = tex->upload(tex->getFullRange(0), kBaseMipData.data());
  ASSERT_EQ(ret.code, Result::Code::Ok) << ret.message;

  ret = tex->upload(tex->getFullRange(1), kInitialMip1Data.data());
  ASSERT_EQ(ret.code, Result::Code::Ok) << ret.message;

  util::validateUploadedTextureRange(
      device, cmdQueue, tex, tex->getFullRange(0), kBaseMipData.data(), "Initial (level 0)");

  util::validateUploadedTextureRange(
      device, cmdQueue, tex, tex->getFullRange(1), kInitialMip1Data.data(), "Initial (level 1)");

  if (withCommandQueue) {
    tex->generateMipmap(cmdQueue);

    // Dummy command buffer to wait for completion.
    auto cmdBuf = cmdQueue.createCommandBuffer({}, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(cmdBuf != nullptr);
    cmdQueue.submit(*cmdBuf);
    cmdBuf->waitUntilCompleted();
  } else {
    auto cmdBuffer = cmdQueue.createCommandBuffer({}, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok) << ret.message;
    tex->generateMipmap(*cmdBuffer);
    cmdQueue.submit(*cmdBuffer);
    cmdBuffer->waitUntilCompleted();
  }

  util::validateUploadedTextureRange(
      device, cmdQueue, tex, tex->getFullRange(0), kBaseMipData.data(), "Final (level 0)");

  util::validateUploadedTextureRange(
      device, cmdQueue, tex, tex->getFullRange(1), kGeneratedMip1Data.data(), "Final (level 1)");
}
} // namespace

//
// Test generating mipmaps
//
// Create a texture and upload a solid color into the base mip level, verify the base and 1st mip
// level colors. Then generate mipmaps and verify again.
//
TEST_F(TextureTest, GenerateMipmapWithCommandQueue) {
  testGenerateMipmap(*iglDev_, *cmdQueue_, true);
}

TEST_F(TextureTest, GenerateMipmapWithCommandBuffer) {
  testGenerateMipmap(*iglDev_, *cmdQueue_, false);
}

TEST_F(TextureTest, GetTextureBytesPerRow) {
  const auto properties = TextureFormatProperties::fromTextureFormat(TextureFormat::RGBA_UNorm8);
  const auto range = TextureRangeDesc::new2D(0, 0, 10, 10);
  ASSERT_EQ(properties.getBytesPerRow(range.atMipLevel(0)), 40);
  ASSERT_EQ(properties.getBytesPerRow(range.atMipLevel(1)), 20);
  ASSERT_EQ(properties.getBytesPerRow(range.atMipLevel(2)), 8);
  ASSERT_EQ(properties.getBytesPerRow(range.atMipLevel(3)), 4);
  ASSERT_EQ(properties.getBytesPerRow(range.atMipLevel(4)), 4);
}

TEST_F(TextureTest, GetTextureBytesPerLayer) {
  const auto range = TextureRangeDesc::new2D(0, 0, 10, 10);
  {
    // Uncompressed
    const auto properties = TextureFormatProperties::fromTextureFormat(TextureFormat::RGBA_UNorm8);
    EXPECT_EQ(properties.getBytesPerLayer(range.atMipLevel(0)), 400);
    EXPECT_EQ(properties.getBytesPerLayer(range.atMipLevel(1)), 100);
    EXPECT_EQ(properties.getBytesPerLayer(range.atMipLevel(2)), 16);
    EXPECT_EQ(properties.getBytesPerLayer(range.atMipLevel(3)), 4);
    EXPECT_EQ(properties.getBytesPerLayer(range.atMipLevel(4)), 4);
  }
  {
    // Compressed
    // 16 bytes per 5x5 block
    const auto properties =
        TextureFormatProperties::fromTextureFormat(TextureFormat::RGBA_ASTC_5x5);
    EXPECT_EQ(properties.getBytesPerLayer(range.atMipLevel(0)), 64);
    EXPECT_EQ(properties.getBytesPerLayer(range.atMipLevel(1)), 16);
    EXPECT_EQ(properties.getBytesPerLayer(range.atMipLevel(2)), 16);
    EXPECT_EQ(properties.getBytesPerLayer(range.atMipLevel(3)), 16);
    EXPECT_EQ(properties.getBytesPerLayer(range.atMipLevel(4)), 16);
  }
  {
    // Compressed
    // 8 bytes per 4x4 block
    const auto properties = TextureFormatProperties::fromTextureFormat(TextureFormat::RGB8_ETC2);
    EXPECT_EQ(properties.getBytesPerLayer(range.atMipLevel(0)), 72);
    EXPECT_EQ(properties.getBytesPerLayer(range.atMipLevel(1)), 32);
    EXPECT_EQ(properties.getBytesPerLayer(range.atMipLevel(2)), 8);
    EXPECT_EQ(properties.getBytesPerLayer(range.atMipLevel(3)), 8);
    EXPECT_EQ(properties.getBytesPerLayer(range.atMipLevel(4)), 8);
  }
}

//
// Test ITexture::getEstimatedSizeInBytes
//
TEST_F(TextureTest, GetEstimatedSizeInBytes) {
  auto calcSize =
      [&](size_t width, size_t height, TextureFormat format, size_t numMipLevels) -> size_t {
    Result ret;
    TextureDesc texDesc = TextureDesc::new2D(format,
                                             width,
                                             height,
                                             TextureDesc::TextureUsageBits::Sampled |
                                                 TextureDesc::TextureUsageBits::Attachment);
    texDesc.numMipLevels = numMipLevels;
    auto texture = iglDev_->createTexture(texDesc, &ret);
    if (ret.code != Result::Code::Ok || texture == nullptr) {
      return 0;
    }
    return texture->getEstimatedSizeInBytes();
  };

  const auto format = iglDev_->getBackendType() == BackendType::OpenGL
                          ? TextureFormat::R5G5B5A1_UNorm
                          : TextureFormat::RGBA_UNorm8;
  const size_t formatBytes = iglDev_->getBackendType() == BackendType::OpenGL ? 2 : 4;

  size_t bytes = 0;
  bytes = (12 * 34 * formatBytes);
  ASSERT_EQ(calcSize(12, 34, format, 1), bytes);
  bytes = static_cast<size_t>((16 + 8 + 4 + 2 + 1) * formatBytes);
  ASSERT_EQ(calcSize(16, 1, format, 5), bytes);
  if (iglDev_->hasFeature(DeviceFeatures::TextureNotPot)) {
    if (!iglDev_->hasFeature(DeviceFeatures::TexturePartialMipChain)) {
      // ES 2.0 generates maximum mip levels
      bytes = static_cast<size_t>(
          (128 * 333 + 64 * 166 + 32 * 83 + 16 * 41 + 8 * 20 + 4 * 10 + 2 * 5 + 1 * 2 + 1 * 1) *
          formatBytes);
      ASSERT_EQ(calcSize(128, 333, format, 9), bytes);
    } else {
      bytes = static_cast<size_t>((128 * 333 + 64 * 166) * formatBytes);
      ASSERT_EQ(calcSize(128, 333, format, 2), bytes);
    }

    if (iglDev_->hasFeature(DeviceFeatures::TextureFormatRG)) {
      const size_t rBytes = 1;
      const size_t rgBytes = 2;
      bytes = static_cast<size_t>((16 + 8 + 4 + 2 + 1) * rBytes);
      ASSERT_EQ(calcSize(16, 1, TextureFormat::R_UNorm8, 5), bytes);
      if (!iglDev_->hasFeature(DeviceFeatures::TexturePartialMipChain)) {
        // ES 2.0 generates maximum mip levels
        bytes = static_cast<size_t>(
            (128 * 333 + 64 * 166 + 32 * 83 + 16 * 41 + 8 * 20 + 4 * 10 + 2 * 5 + 1 * 2 + 1 * 1) *
            rgBytes);
        ASSERT_EQ(calcSize(128, 333, TextureFormat::RG_UNorm8, 9), bytes);
      } else {
        bytes = static_cast<size_t>((128 * 333 + 64 * 166) * rgBytes);
        ASSERT_EQ(calcSize(128, 333, TextureFormat::RG_UNorm8, 2), bytes);
      }
    }
  }
}

//
// Test ITexture::getFullRange and ITexture::getFullMipRange
//
TEST_F(TextureTest, GetRange) {
  auto createTexture = [&](size_t width,
                           size_t height,
                           TextureFormat format,
                           // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
                           size_t numMipLevels) -> std::shared_ptr<ITexture> {
    Result ret;
    TextureDesc texDesc = TextureDesc::new2D(format,
                                             width,
                                             height,
                                             TextureDesc::TextureUsageBits::Sampled |
                                                 TextureDesc::TextureUsageBits::Attachment);
    texDesc.numMipLevels = numMipLevels;
    auto texture = iglDev_->createTexture(texDesc, &ret);
    if (ret.code != Result::Code::Ok || texture == nullptr) {
      return {};
    }
    return texture;
  };
  auto getFullRange = [&](size_t width,
                          size_t height,
                          TextureFormat format,
                          // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
                          size_t numMipLevels,
                          size_t rangeMipLevel = 0,
                          size_t rangeNumMipLevels = 0) -> TextureRangeDesc {
    auto tex = createTexture(width, height, format, numMipLevels);
    return tex ? tex->getFullRange(rangeMipLevel,
                                   rangeNumMipLevels ? rangeNumMipLevels : numMipLevels)
               : TextureRangeDesc{};
  };
  auto getFullMipRange = [&](size_t width,
                             size_t height,
                             TextureFormat format,
                             // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
                             size_t numMipLevels) -> TextureRangeDesc {
    auto tex = createTexture(width, height, format, numMipLevels);
    return tex ? tex->getFullMipRange() : TextureRangeDesc{};
  };
  auto rangesAreEqual = [&](const TextureRangeDesc& a, const TextureRangeDesc& b) -> bool {
    return std::memcmp(&a, &b, sizeof(TextureRangeDesc)) == 0;
  };
  const auto format = iglDev_->getBackendType() == BackendType::OpenGL
                          ? TextureFormat::R5G5B5A1_UNorm
                          : TextureFormat::RGBA_UNorm8;

  TextureRangeDesc range;
  range = TextureRangeDesc::new2D(0, 0, 12, 34, 0, 1);
  ASSERT_TRUE(rangesAreEqual(getFullRange(12, 34, format, 1), range));
  range = TextureRangeDesc::new2D(0, 0, 16, 1, 0, 4);
  ASSERT_TRUE(rangesAreEqual(getFullRange(16, 1, format, 4), range));

  // Test subset of mip levels
  ASSERT_TRUE(rangesAreEqual(getFullRange(16, 1, format, 4, 1, 1), range.atMipLevel(1)));

  // Test all mip levels
  ASSERT_TRUE(rangesAreEqual(getFullMipRange(16, 1, format, 4), range.withNumMipLevels(4)));

  if (iglDev_->hasFeature(DeviceFeatures::TextureNotPot)) {
    if (!iglDev_->hasFeature(DeviceFeatures::TexturePartialMipChain)) {
      // ES 2.0 generates maximum mip levels
      range = TextureRangeDesc::new2D(0, 0, 128, 333, 0, 9);
      ASSERT_TRUE(rangesAreEqual(getFullRange(128, 333, format, 9), range));

      // Test all mip levels
      ASSERT_TRUE(rangesAreEqual(getFullMipRange(128, 333, format, 9), range.withNumMipLevels(9)));
    } else {
      range = TextureRangeDesc::new2D(0, 0, 128, 333, 0, 2);
      ASSERT_TRUE(rangesAreEqual(getFullRange(128, 333, format, 2), range));

      // Test all mip levels
      ASSERT_TRUE(rangesAreEqual(getFullMipRange(128, 333, format, 2), range.withNumMipLevels(2)));
    }
  }
}

//
// Test the functionality of TextureDesc::calcMipmapLevelCount
//
TEST(TextureDescStaticTest, CalcMipmapLevelCount) {
  ASSERT_EQ(TextureDesc::calcNumMipLevels(1, 1), 1);
  ASSERT_EQ(TextureDesc::calcNumMipLevels(4, 8), 4);
  ASSERT_EQ(TextureDesc::calcNumMipLevels(8, 4), 4);
  ASSERT_EQ(TextureDesc::calcNumMipLevels(10, 10), 4);
  ASSERT_EQ(TextureDesc::calcNumMipLevels(10, 10, 10), 4);
  ASSERT_EQ(TextureDesc::calcNumMipLevels(8, 4, 4), 4);
  ASSERT_EQ(TextureDesc::calcNumMipLevels(4, 8, 4), 4);
  ASSERT_EQ(TextureDesc::calcNumMipLevels(4, 4, 8), 4);
}

//
// Test the edge cases of TextureDesc::calcNumMipLevels: a zero in any dimension
// has no valid base level and must yield zero mip levels, and the mip count is
// driven by the largest dimension up to large power-of-two sizes.
//
TEST(TextureDescStaticTest, CalcMipmapLevelCountEdgeCases) {
  // A zero in any dimension yields zero mip levels.
  EXPECT_EQ(TextureDesc::calcNumMipLevels(0, 4), 0);
  EXPECT_EQ(TextureDesc::calcNumMipLevels(4, 0), 0);
  EXPECT_EQ(TextureDesc::calcNumMipLevels(4, 4, 0), 0);

  // The largest dimension drives the mip count, even when the others are 1.
  EXPECT_EQ(TextureDesc::calcNumMipLevels(1024, 1024), 11);
  EXPECT_EQ(TextureDesc::calcNumMipLevels(1, 1024), 11);
  EXPECT_EQ(TextureDesc::calcNumMipLevels(1, 1, 1024), 11);
}

//
// Test TextureFormatProperties::getNumMipLevels
//
TEST_F(TextureTest, GetNumMipLevels) {
  {
    auto properties = TextureFormatProperties::fromTextureFormat(TextureFormat::RGBA_UNorm8);
    EXPECT_EQ(properties.getNumMipLevels(1, 1, 4), 1);
    EXPECT_EQ(properties.getNumMipLevels(2, 2, 4 * 4 + 4), 2);
    EXPECT_EQ(properties.getNumMipLevels(5, 5, 25 * 4 + 4 * 4 + 4), 3);

    auto range = TextureRangeDesc::new2D(0, 0, 100, 50, 0);
    range.numMipLevels = 5;
    EXPECT_EQ(properties.getNumMipLevels(100, 50, properties.getBytesPerRange(range)), 5);
  }

  {
    // Compressed
    // 16 bytes per 5x5 block
    auto properties = TextureFormatProperties::fromTextureFormat(TextureFormat::RGBA_ASTC_5x5);
    EXPECT_EQ(properties.getNumMipLevels(1, 1, 16), 1);
    EXPECT_EQ(properties.getNumMipLevels(2, 2, 16 + 16), 2);
    EXPECT_EQ(properties.getNumMipLevels(5, 5, 16 + 16 + 16), 3);

    auto range = TextureRangeDesc::new2D(0, 0, 100, 50, 0);
    range.numMipLevels = 5;
    EXPECT_EQ(properties.getNumMipLevels(100, 50, properties.getBytesPerRange(range)), 5);
  }
}

} // namespace igl::tests
