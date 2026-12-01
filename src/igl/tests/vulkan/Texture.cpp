/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <igl/vulkan/Texture.h>

#include <array>
#include <igl/Device.h>
#include <igl/tests/util/TestDevice.h>
#include <igl/tests/util/TextureValidationHelpers.h>

namespace igl::tests {

class TextureVulkanTest : public ::testing::Test {
 public:
  TextureVulkanTest() = default;

  // Set up common resources. This will create a device
  void SetUp() override {
    // Turn off debug break so unit tests can run
    setDebugBreakEnabled(false);

    iglDev_ = util::createTestDevice();
    ASSERT_NE(iglDev_, nullptr);
  }

  void TearDown() override {}

  // Member variables
 protected:
  static constexpr std::array<uint32_t, 4> kBaseData = {0x11223344,
                                                        0x11223344,
                                                        0x11223344,
                                                        0x11223344};
  static constexpr std::array<uint32_t, 4> kViewData = {0xdeadbeef,
                                                        0xdeadbeef,
                                                        0xdeadbeef,
                                                        0xdeadbeef};

  // Uploads `kBaseData` to level 0 and layer 0 of a 2 x 2 texture made from `textureDesc`, then
  // `kViewData` through a view of it made from `viewDesc`. Checks that the upload through the view
  // returns `expectedCode`, and that level 0 and layer 0 of the texture then hold `expectedData`.
  void uploadThroughView(const TextureDesc& textureDesc,
                         const TextureViewDesc& viewDesc,
                         Result::Code expectedCode,
                         const std::array<uint32_t, 4>& expectedData,
                         const char* label) {
    Result ret;
    auto texture = iglDev_->createTexture(textureDesc, &ret);
    ASSERT_TRUE(ret.isOk()) << label << ": " << ret.message;
    ASSERT_NE(texture, nullptr) << label;
    const TextureRangeDesc levelZeroLayerZero = texture->getFullRange(0).atLayer(0);
    ret = texture->upload(levelZeroLayerZero, kBaseData.data());
    ASSERT_TRUE(ret.isOk()) << label << ": " << ret.message;

    auto view = iglDev_->createTextureView(texture, viewDesc, &ret);
    ASSERT_TRUE(ret.isOk()) << label << ": " << ret.message;
    ASSERT_NE(view, nullptr) << label;
    EXPECT_TRUE(texture->supportsUpload()) << label;
    EXPECT_EQ(view->supportsUpload(), expectedCode == Result::Code::Ok) << label;

    ret = view->upload(view->getFullRange(0), kViewData.data());
    EXPECT_EQ(ret.code, expectedCode) << label << ": " << ret.message;

    auto cmdQueue = iglDev_->createCommandQueue({}, &ret);
    ASSERT_TRUE(ret.isOk()) << label << ": " << ret.message;
    ASSERT_NE(cmdQueue, nullptr) << label;
    util::validateUploadedTextureRange(
        *iglDev_, *cmdQueue, texture, levelZeroLayerZero, expectedData.data(), label);
  }

  std::shared_ptr<IDevice> iglDev_;
};

TEST_F(TextureVulkanTest, MipmapGenerationFlagInitialization) {
  // Create a texture with default TextureDesc
  const TextureDesc texDesc =
      TextureDesc::new2D(TextureFormat::RGBA_UNorm8, 2, 2, TextureDesc::TextureUsageBits::Sampled);

  Result result;
  auto texture = iglDev_->createTexture(texDesc, &result);
  ASSERT_EQ(result.code, igl::Result::Code::Ok);
  ASSERT_NE(texture, nullptr);

  // Cast to Vulkan texture to access the getMipmapGeneration method
  auto* vulkanTexture = static_cast<vulkan::Texture*>(texture.get());
  ASSERT_NE(vulkanTexture, nullptr);

  // Test that the mipmapGeneration flag is initialized to Manual by default
  ASSERT_EQ(vulkanTexture->getMipmapGeneration(), TextureDesc::TextureMipmapGeneration::Manual);
}

TEST_F(TextureVulkanTest, AutoGenerateMipmapOnUpload) {
  Result ret;

  // Create a texture with AutoGenerateOnUpload flag - similar to existing mipmap tests
  constexpr uint32_t kNumMipLevels = 2u;
  constexpr uint32_t kTexWidth = 2u;
  constexpr uint32_t kTexHeight = 2u;

  constexpr uint32_t kColor = 0xdeadbeef;
  constexpr std::array<uint32_t, 4> kBaseMipData = {kColor, kColor, kColor, kColor};
  constexpr std::array<uint32_t, 1> kExpectedMip1Data = {kColor}; // Should be same color after
                                                                  // generation

  // Create texture with AutoGenerateOnUpload flag
  TextureDesc textureDesc = TextureDesc::new2D(TextureFormat::RGBA_UNorm8,
                                               kTexWidth,
                                               kTexHeight,
                                               TextureDesc::TextureUsageBits::Sampled |
                                                   TextureDesc::TextureUsageBits::Attachment);
  textureDesc.numMipLevels = kNumMipLevels;
  textureDesc.mipmapGeneration = TextureDesc::TextureMipmapGeneration::AutoGenerateOnUpload;

  auto texture = iglDev_->createTexture(textureDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(texture, nullptr);

  // Cast to Vulkan texture to access Vulkan-specific methods
  auto* vulkanTexture = static_cast<vulkan::Texture*>(texture.get());
  ASSERT_NE(vulkanTexture, nullptr);

  // Verify the texture was created with the correct mipmap generation flag
  ASSERT_EQ(vulkanTexture->getMipmapGeneration(),
            TextureDesc::TextureMipmapGeneration::AutoGenerateOnUpload);

  // Verify the texture has the expected number of mip levels
  ASSERT_EQ(vulkanTexture->getNumMipLevels(), kNumMipLevels);

  // Get command queue for validation
  CommandQueueDesc cmdQueueDesc{};
  auto cmdQueue = iglDev_->createCommandQueue(cmdQueueDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(cmdQueue, nullptr);

  // Upload data to mip level 0 - this should trigger automatic mipmap generation
  ret = texture->upload(texture->getFullRange(0), kBaseMipData.data());
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  // Validate that mip level 0 contains the uploaded data
  util::validateUploadedTextureRange(*iglDev_,
                                     *cmdQueue,
                                     texture,
                                     texture->getFullRange(0),
                                     kBaseMipData.data(),
                                     "AutoGen: Base level (0)");

  // Validate that mip level 1 was auto-generated with expected content
  // The auto-generated mip should contain the same solid color (averaged from base level)
  util::validateUploadedTextureRange(*iglDev_,
                                     *cmdQueue,
                                     texture,
                                     texture->getFullRange(1),
                                     kExpectedMip1Data.data(),
                                     "AutoGen: Generated level (1)");
}

TEST_F(TextureVulkanTest, UploadThroughAViewOfAnotherMipLevelIsRefused) {
  TextureDesc textureDesc = TextureDesc::new2D(TextureFormat::RGBA_UNorm8,
                                               2,
                                               2,
                                               TextureDesc::TextureUsageBits::Sampled |
                                                   TextureDesc::TextureUsageBits::Attachment);
  textureDesc.numMipLevels = 2;
  uploadThroughView(textureDesc,
                    TextureViewDesc{.mipLevel = 1},
                    Result::Code::InvalidOperation,
                    kBaseData,
                    "Level 0 after an upload through a view of level 1");
}

TEST_F(TextureVulkanTest, UploadThroughAViewOfAnotherLayerIsRefused) {
  uploadThroughView(TextureDesc::new2DArray(TextureFormat::RGBA_UNorm8,
                                            2,
                                            2,
                                            2,
                                            TextureDesc::TextureUsageBits::Sampled |
                                                TextureDesc::TextureUsageBits::Attachment),
                    TextureViewDesc{.layer = 1},
                    Result::Code::InvalidOperation,
                    kBaseData,
                    "Layer 0 after an upload through a view of layer 1");
}

TEST_F(TextureVulkanTest, UploadThroughAViewOfLevelZeroWritesTheTexture) {
  TextureDesc textureDesc = TextureDesc::new2D(TextureFormat::RGBA_UNorm8,
                                               2,
                                               2,
                                               TextureDesc::TextureUsageBits::Sampled |
                                                   TextureDesc::TextureUsageBits::Attachment);
  textureDesc.numMipLevels = 2;
  uploadThroughView(textureDesc,
                    TextureViewDesc{},
                    Result::Code::Ok,
                    kViewData,
                    "Level 0 after an upload through a view of level 0");
}

TEST_F(TextureVulkanTest, ManualMipmapGeneration) {
  Result ret;

  constexpr uint32_t kColor = 0xdeadbeef;
  constexpr std::array<uint32_t, 4> kBaseMipData = {kColor, kColor, kColor, kColor};
  constexpr std::array<uint32_t, 1> kExpectedMip1Data = {kColor}; // Should be same color after
                                                                  // generation

  // Create a texture with Manual mipmap generation for comparison
  constexpr uint32_t textureSize = 2;
  const uint32_t expectedMipLevels = TextureDesc::calcNumMipLevels(textureSize, textureSize);

  TextureDesc textureDesc = TextureDesc::new2D(TextureFormat::RGBA_UNorm8,
                                               textureSize,
                                               textureSize,
                                               TextureDesc::TextureUsageBits::Sampled |
                                                   TextureDesc::TextureUsageBits::Attachment);
  textureDesc.numMipLevels = expectedMipLevels;
  textureDesc.mipmapGeneration = TextureDesc::TextureMipmapGeneration::Manual;

  auto texture = iglDev_->createTexture(textureDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(texture, nullptr);

  auto* vulkanTexture = static_cast<vulkan::Texture*>(texture.get());
  ASSERT_NE(vulkanTexture, nullptr);

  // Verify the texture was created with Manual mipmap generation
  ASSERT_EQ(vulkanTexture->getMipmapGeneration(), TextureDesc::TextureMipmapGeneration::Manual);

  const TextureRangeDesc range = TextureRangeDesc::new2D(0, 0, textureSize, textureSize);
  ret = texture->upload(range, kBaseMipData.data());
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  // With Manual mode, we should be able to call generateMipmap explicitly
  CommandQueueDesc cmdQueueDesc{};
  auto cmdQueue = iglDev_->createCommandQueue(cmdQueueDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  // Validate that mip level 0 contains the uploaded data
  util::validateUploadedTextureRange(*iglDev_,
                                     *cmdQueue,
                                     texture,
                                     texture->getFullRange(0),
                                     kBaseMipData.data(),
                                     "AutoGen: Base level (0)");

  // This should work with Manual mode
  const auto fullRange = texture->getFullRange(0, 2);
  vulkanTexture->generateMipmap(*cmdQueue, &fullRange);

  // Validate that mip level 1 was auto-generated with expected content
  // The auto-generated mip should contain the same solid color (averaged from base level)
  util::validateUploadedTextureRange(*iglDev_,
                                     *cmdQueue,
                                     texture,
                                     texture->getFullRange(1),
                                     kExpectedMip1Data.data(),
                                     "AutoGen: Generated level (1)");
}

// Exercises the NoExport branch of Texture::create() where the width/height/depth
// and numMipLevels are cast to uint32_t to build the VkExtent3D passed to
// createImage(). Distinct extents (and a >1 mip count) make a dropped or swapped
// cast observable through the created texture's reported dimensions.
TEST_F(TextureVulkanTest, VolumeTextureExtentCasts) {
  constexpr uint32_t kWidth = 8u;
  constexpr uint32_t kHeight = 4u;
  constexpr uint32_t kDepth = 2u;
  const uint32_t expectedMipLevels = TextureDesc::calcNumMipLevels(kWidth, kHeight, kDepth);

  TextureDesc textureDesc = TextureDesc::new3D(
      TextureFormat::RGBA_UNorm8, kWidth, kHeight, kDepth, TextureDesc::TextureUsageBits::Sampled);
  textureDesc.numMipLevels = expectedMipLevels;

  Result ret;
  auto texture = iglDev_->createTexture(textureDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(texture, nullptr);

  const Dimensions dims = texture->getDimensions();
  EXPECT_EQ(dims.width, kWidth) << "width extent cast";
  EXPECT_EQ(dims.height, kHeight) << "height extent cast";
  EXPECT_EQ(dims.depth, kDepth) << "depth extent cast";
  EXPECT_EQ(texture->getType(), TextureType::ThreeD) << "3D image type";
  EXPECT_EQ(texture->getNumMipLevels(), expectedMipLevels) << "numMipLevels cast";
  EXPECT_EQ(texture->getFormat(), TextureFormat::RGBA_UNorm8) << "format";
}

TEST_F(TextureVulkanTest, MultiplanarUploadRefusesBytesPerRow) {
  constexpr uint32_t kWidth = 8u;
  constexpr uint32_t kHeight = 8u;
  // A 4:2:0 image is a full-size luma plane and half as many bytes again of chroma.
  const std::array<uint8_t, kWidth * kHeight * 3 / 2> pixels{};
  for (const TextureFormat format : {TextureFormat::YUV_NV12, TextureFormat::YUV_420p}) {
    Result ret;
    auto texture = iglDev_->createTexture(
        TextureDesc::new2D(format, kWidth, kHeight, TextureDesc::TextureUsageBits::Sampled), &ret);
    ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
    ASSERT_NE(texture, nullptr);
    const TextureRangeDesc range = texture->getFullRange();

    ret = texture->upload(range, pixels.data());
    EXPECT_TRUE(ret.isOk()) << ret.message.c_str();

    ret = texture->upload(range, pixels.data(), kWidth);
    EXPECT_EQ(ret.code, Result::Code::ArgumentInvalid) << ret.message.c_str();
  }
}

// Exercises the Exportable branch of Texture::create() where the width/height/depth
// and numMipLevels casts feed the VkExtent3D passed to createWithExportMemory().
// Exportable textures are only supported on Windows/Linux/Android (see the platform
// gate in vulkan/Texture.cpp); elsewhere (e.g. Mac) create() returns Unimplemented,
// so the extent-cast assertions only apply on the supported platforms.
TEST_F(TextureVulkanTest, ExportableTextureExtentCasts) {
#if IGL_PLATFORM_WINDOWS || IGL_PLATFORM_LINUX || IGL_PLATFORM_ANDROID
  constexpr uint32_t kWidth = 8u;
  constexpr uint32_t kHeight = 4u;

  TextureDesc textureDesc = TextureDesc::new2D(
      TextureFormat::RGBA_UNorm8, kWidth, kHeight, TextureDesc::TextureUsageBits::Sampled);
  textureDesc.exportability = TextureDesc::TextureExportability::Exportable;

  Result ret;
  auto texture = iglDev_->createTexture(textureDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(texture, nullptr);

  const Dimensions dims = texture->getDimensions();
  EXPECT_EQ(dims.width, kWidth) << "exportable width extent cast";
  EXPECT_EQ(dims.height, kHeight) << "exportable height extent cast";
  EXPECT_EQ(dims.depth, 1u) << "exportable depth extent cast";
  EXPECT_EQ(texture->getNumMipLevels(), 1u) << "exportable numMipLevels cast";
#else
  GTEST_SKIP() << "Exportable textures are not supported on this platform.";
#endif
}

} // namespace igl::tests
