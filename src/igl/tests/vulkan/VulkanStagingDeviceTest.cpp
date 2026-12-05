/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <igl/vulkan/VulkanStagingDevice.h>

#include "../util/TestDevice.h"

#if !IGL_PLATFORM_WINDOWS
#include <IGLU/texture_accessor/VulkanTextureAccessor.h>
#include <sys/mman.h>
#include <unistd.h> // NOLINT(facebook-unused-include-check): sysconf()
#endif
#include <algorithm>
#include <array>
#include <cstdarg>
#include <cstddef>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include <igl/Buffer.h>
#include <igl/CommandBuffer.h>
#include <igl/Framebuffer.h>
#include <igl/Texture.h>
#include <igl/tests/util/device/vulkan/TestDevice.h>
#include <igl/vulkan/Common.h>
#include <igl/vulkan/Device.h>
#include <igl/vulkan/Texture.h>
#include <igl/vulkan/VulkanBuffer.h>
#include <igl/vulkan/VulkanContext.h>
#include <igl/vulkan/VulkanHelpers.h>
#include <igl/vulkan/VulkanTexture.h>

#if IGL_PLATFORM_WINDOWS || IGL_PLATFORM_ANDROID || IGL_PLATFORM_MACOSX || IGL_PLATFORM_LINUX

namespace igl::tests {

class VulkanStagingDeviceTest : public ::testing::Test {
 public:
  VulkanStagingDeviceTest() = default;

  void SetUp() override {
    setDebugBreakEnabled(false);
    iglDev_ = util::createTestDevice();
    ASSERT_NE(iglDev_, nullptr);
    ASSERT_EQ(iglDev_->getBackendType(), BackendType::Vulkan) << "Test requires Vulkan backend";
  }

  void TearDown() override {}

 protected:
  std::shared_ptr<IDevice> iglDev_;

  vulkan::VulkanContext& getVulkanContext() {
    auto& device = static_cast<vulkan::Device&>(*iglDev_);
    return device.getVulkanContext();
  }
};

TEST_F(VulkanStagingDeviceTest, BufferSubDataSmallUpload) {
  auto& ctx = getVulkanContext();
  ASSERT_NE(ctx.stagingDevice_, nullptr);

  Result ret;
  const BufferDesc bufferDesc{
      .type = BufferDesc::BufferTypeBits::Storage,
      .length = 256,
      .storage = ResourceStorage::Private,
  };
  auto buffer = iglDev_->createBuffer(bufferDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(buffer, nullptr);

  std::vector<uint8_t> srcData(256);
  for (size_t i = 0; i < srcData.size(); ++i) {
    srcData[i] = static_cast<uint8_t>(i & 0xFF);
  }

  ret = buffer->upload(srcData.data(), BufferRange(256, 0));
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  const auto* downloadedData = static_cast<uint8_t*>(buffer->map(BufferRange(256, 0), &ret));
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  for (size_t i = 0; i < 256; ++i) {
    EXPECT_EQ(downloadedData[i], srcData[i]);
  }

  buffer->unmap();
}

TEST_F(VulkanStagingDeviceTest, BufferSubDataLargerThanStaging) {
  auto& ctx = getVulkanContext();
  ASSERT_NE(ctx.stagingDevice_, nullptr);

  const VkDeviceSize maxStagingSize = ctx.stagingDevice_->getMaxStagingBufferSize();

  size_t maxBufferLength = 0;
  iglDev_->getFeatureLimits(DeviceFeatureLimits::MaxStorageBufferBytes, maxBufferLength);

  const VkDeviceSize desiredSize = std::min<VkDeviceSize>(maxStagingSize * 2, maxBufferLength);

  if (desiredSize < maxStagingSize) {
    GTEST_SKIP() << "Max buffer size is smaller than staging buffer, cannot test chunked upload.";
  }

  Result ret;
  const BufferDesc bufferDesc{
      .type = BufferDesc::BufferTypeBits::Storage,
      .length = static_cast<size_t>(desiredSize),
      .storage = ResourceStorage::Private,
  };
  auto buffer = iglDev_->createBuffer(bufferDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(buffer, nullptr);

  std::vector<uint16_t> srcData(desiredSize / 2);
  for (size_t i = 0; i < srcData.size(); ++i) {
    srcData[i] = static_cast<uint16_t>(i & 0xFFFF);
  }

  ret = buffer->upload(srcData.data(), BufferRange(desiredSize, 0));
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  const auto* downloadedData =
      static_cast<uint16_t*>(buffer->map(BufferRange(desiredSize, 0), &ret));
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  for (size_t i = 0; i < srcData.size(); ++i) {
    ASSERT_EQ(downloadedData[i], srcData[i]) << "Mismatch at index " << i;
  }

  buffer->unmap();
}

TEST_F(VulkanStagingDeviceTest, ImageDataUpload) {
  Result ret;

  const TextureDesc texDesc =
      TextureDesc::new2D(TextureFormat::RGBA_UNorm8, 4, 4, TextureDesc::TextureUsageBits::Sampled);
  auto texture = iglDev_->createTexture(texDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(texture, nullptr);

  const size_t dataSize = 4 * 4 * 4;
  std::vector<uint8_t> pixelData(dataSize);
  for (size_t i = 0; i < dataSize; ++i) {
    pixelData[i] = static_cast<uint8_t>(i % 256);
  }

  ret = texture->upload(texture->getFullRange(0), pixelData.data());
  EXPECT_TRUE(ret.isOk()) << ret.message.c_str();
}

TEST_F(VulkanStagingDeviceTest, Private3DUploadRoundTripAfter2DUpload) {
  ASSERT_TRUE(iglDev_->hasFeature(DeviceFeatures::Texture3D)) << "3D textures are unavailable";
  auto& ctx = getVulkanContext();
  ASSERT_NE(ctx.stagingDevice_, nullptr);
  constexpr uint32_t kWidth = 3;
  constexpr uint32_t kHeight = 2;
  constexpr uint32_t kDepth = 3;
  constexpr size_t kBytesPerSlice = kWidth * kHeight * 4;
  constexpr size_t kDataSize = kBytesPerSlice * kDepth;
  VkImageFormatProperties formatProperties{};
  ASSERT_EQ(ctx.vf_.vkGetPhysicalDeviceImageFormatProperties(ctx.getVkPhysicalDevice(),
                                                             VK_FORMAT_R8G8B8A8_UNORM,
                                                             VK_IMAGE_TYPE_3D,
                                                             VK_IMAGE_TILING_OPTIMAL,
                                                             VK_IMAGE_USAGE_SAMPLED_BIT |
                                                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                                             0,
                                                             &formatProperties),
            VK_SUCCESS)
      << "Private RGBA8 3D upload/readback is unsupported";
  ASSERT_GE(formatProperties.maxExtent.width, kWidth);
  ASSERT_GE(formatProperties.maxExtent.height, kHeight);
  ASSERT_GE(formatProperties.maxExtent.depth, kDepth);

  Result result;
  const TextureDesc primeDesc{
      .width = 1,
      .height = 1,
      .usage = TextureDesc::TextureUsageBits::Sampled,
      .type = TextureType::TwoD,
      .format = TextureFormat::RGBA_UNorm8,
      .storage = ResourceStorage::Private,
  };
  const auto prime = iglDev_->createTexture(primeDesc, &result);
  ASSERT_TRUE(result.isOk()) << result.message;
  ASSERT_NE(prime, nullptr);
  const std::array<uint8_t, 4> primePixels = {0xA1, 0xB2, 0xC3, 0xD4};
  result = prime->upload(prime->getFullRange(), primePixels.data());
  ASSERT_TRUE(result.isOk()) << result.message;
  const VkDeviceSize freeAfterPrime = ctx.stagingDevice_->getFreeStagingBufferSize();
  ASSERT_GT(freeAfterPrime, kDataSize + 256);

  const TextureDesc desc{
      .width = kWidth,
      .height = kHeight,
      .depth = kDepth,
      .usage = TextureDesc::TextureUsageBits::Sampled,
      .type = TextureType::ThreeD,
      .format = TextureFormat::RGBA_UNorm8,
      .storage = ResourceStorage::Private,
  };
  const auto texture = iglDev_->createTexture(desc, &result);
  ASSERT_TRUE(result.isOk()) << result.message;
  ASSERT_NE(texture, nullptr);
  ASSERT_EQ(texture->getStorage(), ResourceStorage::Private);
  std::array<uint8_t, kDataSize> pixels{};
  for (size_t i = 0; i < pixels.size(); ++i) {
    pixels[i] = static_cast<uint8_t>(1 + i % kBytesPerSlice + 64 * (i / kBytesPerSlice));
  }
  result = texture->upload(texture->getFullRange(), pixels.data());
  ASSERT_TRUE(result.isOk()) << result.message;
  EXPECT_LT(ctx.stagingDevice_->getFreeStagingBufferSize(), freeAfterPrime);

  auto& image = static_cast<vulkan::Texture&>(*texture).getVulkanTexture().image;
  ASSERT_EQ(image.type_, VK_IMAGE_TYPE_3D);
  ASSERT_FALSE(image.isMappedPtrAccessible());
  const auto readback = ctx.createBuffer(kDataSize,
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                         &result,
                                         "3D staging round-trip readback");
  ASSERT_TRUE(result.isOk()) << result.message;
  ASSERT_NE(readback, nullptr);
  ASSERT_NE(readback->getMappedPtr(), nullptr);
  const auto& commands = ctx.stagingDevice_->immediate->acquire();
  const VkImageSubresourceRange subresources{
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
  };
  ivkImageMemoryBarrier(&ctx.vf_,
                        commands.cmdBuf,
                        image.getVkImage(),
                        VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT,
                        image.imageLayout_,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        subresources);
  image.imageLayout_ = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  const VkBufferImageCopy copy{
      .bufferOffset = 0,
      .bufferRowLength = 0,
      .bufferImageHeight = 0,
      .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                           .mipLevel = 0,
                           .baseArrayLayer = 0,
                           .layerCount = 1},
      .imageOffset = {.x = 0, .y = 0, .z = 0},
      .imageExtent = {.width = kWidth, .height = kHeight, .depth = kDepth},
  };
  ctx.vf_.vkCmdCopyImageToBuffer(commands.cmdBuf,
                                 image.getVkImage(),
                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 readback->getVkBuffer(),
                                 1,
                                 &copy);
  const VkBufferMemoryBarrier hostBarrier{
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = readback->getVkBuffer(),
      .offset = 0,
      .size = VK_WHOLE_SIZE,
  };
  ctx.vf_.vkCmdPipelineBarrier(commands.cmdBuf,
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_HOST_BIT,
                               0,
                               0,
                               nullptr,
                               1,
                               &hostBarrier,
                               0,
                               nullptr);
  ASSERT_EQ(ctx.stagingDevice_->immediate->wait(ctx.stagingDevice_->immediate->submit(commands),
                                                ctx.config_.fenceTimeoutNanoseconds),
            VK_SUCCESS);
  if (!readback->isCoherentMemory()) {
    readback->invalidateMappedMemory(0, kDataSize);
  }
  for (size_t i = 0; i < pixels.size(); ++i) {
    EXPECT_EQ(readback->getMappedPtr()[i], pixels[i])
        << "byte " << i << ", slice " << i / kBytesPerSlice;
  }
}

TEST_F(VulkanStagingDeviceTest, GetImageData2D) {
  Result ret;

  const TextureDesc texDesc = TextureDesc::new2D(TextureFormat::RGBA_UNorm8,
                                                 2,
                                                 2,
                                                 TextureDesc::TextureUsageBits::Sampled |
                                                     TextureDesc::TextureUsageBits::Attachment);
  auto texture = iglDev_->createTexture(texDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(texture, nullptr);

  constexpr uint32_t kColor = 0xAABBCCDD;
  const std::array<uint32_t, 4> srcData = {kColor, kColor, kColor, kColor};

  ret = texture->upload(texture->getFullRange(0), srcData.data());
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  auto cmdQueue = iglDev_->createCommandQueue({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  auto cmdBuf = cmdQueue->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk());
  cmdQueue->submit(*cmdBuf);

  std::array<uint32_t, 4> downloadedData = {};
  const FramebufferDesc fbDesc{.colorAttachments = {{.texture = texture}}};
  auto fb = iglDev_->createFramebuffer(fbDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  fb->copyBytesColorAttachment(*cmdQueue, 0, downloadedData.data(), texture->getFullRange(0));

  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(downloadedData[i], kColor);
  }
}

TEST_F(VulkanStagingDeviceTest, PartialBufferUpdate) {
  Result ret;

  const BufferDesc bufferDesc{
      .type = BufferDesc::BufferTypeBits::Storage,
      .length = 256,
      .storage = ResourceStorage::Private,
  };
  auto buffer = iglDev_->createBuffer(bufferDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(buffer, nullptr);

  std::vector<uint8_t> zeros(256, 0);
  ret = buffer->upload(zeros.data(), BufferRange(256, 0));
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  std::vector<uint8_t> partialData(64, 0xAB);
  const size_t offset = 64;
  ret = buffer->upload(partialData.data(), BufferRange(64, offset));
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  const auto* downloadedData = static_cast<uint8_t*>(buffer->map(BufferRange(256, 0), &ret));
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  for (size_t i = 0; i < offset; ++i) {
    EXPECT_EQ(downloadedData[i], 0) << "Non-zero before offset at index " << i;
  }
  for (size_t i = offset; i < offset + 64; ++i) {
    EXPECT_EQ(downloadedData[i], 0xAB) << "Mismatch in partial update region at index " << i;
  }

  buffer->unmap();
}

TEST_F(VulkanStagingDeviceTest, PrivateMultiplanarUploadRoundTripAfter2DUpload) {
  auto& ctx = getVulkanContext();
  ASSERT_NE(ctx.stagingDevice_, nullptr);
  constexpr uint32_t kWidth = 4;
  constexpr uint32_t kHeight = 4;
  constexpr size_t kDataSize = kWidth * kHeight * 3 / 2;
  Result result;
  const TextureDesc primeDesc{
      .width = 1,
      .height = 1,
      .usage = TextureDesc::TextureUsageBits::Sampled,
      .type = TextureType::TwoD,
      .format = TextureFormat::RGBA_UNorm8,
      .storage = ResourceStorage::Private,
  };
  const auto prime = iglDev_->createTexture(primeDesc, &result);
  ASSERT_TRUE(result.isOk()) << result.message;
  ASSERT_NE(prime, nullptr);
  const std::array<uint8_t, 4> primePixels = {0xA1, 0xB2, 0xC3, 0xD4};
  result = prime->upload(prime->getFullRange(), primePixels.data());
  ASSERT_TRUE(result.isOk()) << result.message;
  ASSERT_GT(ctx.stagingDevice_->getFreeStagingBufferSize(), kDataSize + 256);

  std::array<uint8_t, kDataSize> pixels{};
  for (size_t i = 0; i < pixels.size(); ++i) {
    pixels[i] = static_cast<uint8_t>(17 + 7 * i);
  }
  for (const TextureFormat format : {TextureFormat::YUV_NV12, TextureFormat::YUV_420p}) {
    const VkFormat vkFormat = vulkan::textureFormatToVkFormat(format);
    const auto properties = TextureFormatProperties::fromTextureFormat(format);
    VkImageFormatProperties formatProperties{};
    ASSERT_EQ(ctx.vf_.vkGetPhysicalDeviceImageFormatProperties(ctx.getVkPhysicalDevice(),
                                                               vkFormat,
                                                               VK_IMAGE_TYPE_2D,
                                                               VK_IMAGE_TILING_OPTIMAL,
                                                               VK_IMAGE_USAGE_SAMPLED_BIT |
                                                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                                               0,
                                                               &formatProperties),
              VK_SUCCESS)
        << "Private multiplanar upload/readback is unsupported for format "
        << static_cast<uint32_t>(format);
    ASSERT_GE(formatProperties.maxExtent.width, kWidth);
    ASSERT_GE(formatProperties.maxExtent.height, kHeight);
    ASSERT_GE(formatProperties.maxExtent.depth, 1u);
    ASSERT_GE(formatProperties.maxMipLevels, 1u);
    ASSERT_GE(formatProperties.maxArrayLayers, 1u);
    ASSERT_NE(formatProperties.sampleCounts & VK_SAMPLE_COUNT_1_BIT, 0u);
    auto image = ctx.createImage(VK_IMAGE_TYPE_2D,
                                 VkExtent3D{.width = kWidth, .height = kHeight, .depth = 1},
                                 vkFormat,
                                 1,
                                 1,
                                 VK_IMAGE_TILING_OPTIMAL,
                                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                 0,
                                 VK_SAMPLE_COUNT_1_BIT,
                                 &result,
                                 "Multiplanar staging round-trip image");
    ASSERT_TRUE(result.isOk()) << result.message;
    ASSERT_NE(image.getVkImage(), VK_NULL_HANDLE);
    ASSERT_FALSE(image.isMappedPtrAccessible());
    ASSERT_TRUE(ctx.stagingDevice_->imageData(image,
                                              TextureType::TwoD,
                                              TextureRangeDesc::new2D(0, 0, kWidth, kHeight),
                                              properties,
                                              0,
                                              VK_IMAGE_ASPECT_COLOR_BIT,
                                              pixels.data()));

    const auto readback = ctx.createBuffer(kDataSize,
                                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                           &result,
                                           "Multiplanar staging round-trip readback");
    ASSERT_TRUE(result.isOk()) << result.message;
    ASSERT_NE(readback, nullptr);
    ASSERT_NE(readback->getMappedPtr(), nullptr);
    const auto& commands = ctx.stagingDevice_->immediate->acquire();
    ivkImageMemoryBarrier(&ctx.vf_,
                          commands.cmdBuf,
                          image.getVkImage(),
                          VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_ACCESS_TRANSFER_READ_BIT,
                          image.imageLayout_,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VkImageSubresourceRange{.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                                  .levelCount = 1,
                                                  .layerCount = 1});
    const std::array<VkBufferImageCopy, 3> copies = {{
        {.bufferOffset = 0,
         .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_PLANE_0_BIT, .layerCount = 1},
         .imageExtent = {.width = kWidth, .height = kHeight, .depth = 1}},
        {.bufferOffset = kWidth * kHeight,
         .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT, .layerCount = 1},
         .imageExtent = {.width = kWidth / 2, .height = kHeight / 2, .depth = 1}},
        {.bufferOffset = kWidth * kHeight * 5 / 4,
         .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_PLANE_2_BIT, .layerCount = 1},
         .imageExtent = {.width = kWidth / 2, .height = kHeight / 2, .depth = 1}},
    }};
    ctx.vf_.vkCmdCopyImageToBuffer(commands.cmdBuf,
                                   image.getVkImage(),
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   readback->getVkBuffer(),
                                   properties.numPlanes,
                                   copies.data());
    const VkBufferMemoryBarrier hostBarrier{
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = readback->getVkBuffer(),
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    ctx.vf_.vkCmdPipelineBarrier(commands.cmdBuf,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT,
                                 0,
                                 0,
                                 nullptr,
                                 1,
                                 &hostBarrier,
                                 0,
                                 nullptr);
    ASSERT_EQ(ctx.stagingDevice_->immediate->wait(ctx.stagingDevice_->immediate->submit(commands),
                                                  ctx.config_.fenceTimeoutNanoseconds),
              VK_SUCCESS);
    if (!readback->isCoherentMemory()) {
      readback->invalidateMappedMemory(0, kDataSize);
    }
    for (size_t i = 0; i < pixels.size(); ++i) {
      EXPECT_EQ(readback->getMappedPtr()[i], pixels[i])
          << "format " << static_cast<uint32_t>(format) << ", byte " << i;
    }
  }
}

TEST_F(VulkanStagingDeviceTest, ImageCopyAlignmentIncludesColorTexelBlockSize) {
  auto& ctx = getVulkanContext();
  ASSERT_NE(ctx.stagingDevice_, nullptr);
  constexpr VkDeviceSize kBaseAlignment = 16;
  const VkDeviceSize deviceAlignment =
      ctx.getVkPhysicalDeviceProperties().limits.optimalBufferCopyOffsetAlignment;
  const VkDeviceSize baseAlignment = std::max(kBaseAlignment, deviceAlignment);
  const auto rgbaProperties =
      TextureFormatProperties::fromTextureFormat(TextureFormat::RGBA_UNorm8);
  EXPECT_EQ(ctx.stagingDevice_->getImageCopyAlignment(rgbaProperties), baseAlignment);
  const auto rgbProperties = TextureFormatProperties::fromTextureFormat(TextureFormat::RGB_F16);
  ASSERT_EQ(rgbProperties.bytesPerBlock, 6u);
  EXPECT_EQ(ctx.stagingDevice_->getImageCopyAlignment(rgbProperties), baseAlignment * 3);
}

TEST_F(VulkanStagingDeviceTest, ImageCopyAlignmentUsesFourByteDepthStencilUnits) {
  auto& ctx = getVulkanContext();
  ASSERT_NE(ctx.stagingDevice_, nullptr);
  constexpr VkDeviceSize kBaseAlignment = 16;
  const VkDeviceSize deviceAlignment =
      ctx.getVkPhysicalDeviceProperties().limits.optimalBufferCopyOffsetAlignment;
  const VkDeviceSize expectedAlignment = std::max(kBaseAlignment, deviceAlignment);
  const auto depthProperties = TextureFormatProperties::fromTextureFormat(TextureFormat::Z_UNorm24);
  ASSERT_EQ(depthProperties.bytesPerBlock, 3u);
  EXPECT_EQ(ctx.stagingDevice_->getImageCopyAlignment(depthProperties), expectedAlignment);
  const auto stencilProperties = TextureFormatProperties::fromTextureFormat(TextureFormat::S_UInt8);
  EXPECT_EQ(ctx.stagingDevice_->getImageCopyAlignment(stencilProperties), expectedAlignment);
}

TEST_F(VulkanStagingDeviceTest, ImageCopyAlignmentIsNonzeroForMultiplanarFormats) {
  auto& ctx = getVulkanContext();
  ASSERT_NE(ctx.stagingDevice_, nullptr);
  constexpr VkDeviceSize kBaseAlignment = 16;
  const VkDeviceSize deviceAlignment =
      ctx.getVkPhysicalDeviceProperties().limits.optimalBufferCopyOffsetAlignment;
  const VkDeviceSize expectedAlignment = std::max(kBaseAlignment, deviceAlignment);
  for (const TextureFormat format : {TextureFormat::YUV_NV12, TextureFormat::YUV_420p}) {
    const auto properties = TextureFormatProperties::fromTextureFormat(format);
    ASSERT_GT(properties.numPlanes, 1u);
    ASSERT_EQ(properties.bytesPerBlock, 0u);
    EXPECT_EQ(ctx.stagingDevice_->getImageCopyAlignment(properties), expectedAlignment);
  }
}

TEST_F(VulkanStagingDeviceTest, MaxStagingBufferSizePositive) {
  auto& ctx = getVulkanContext();
  ASSERT_NE(ctx.stagingDevice_, nullptr);

  EXPECT_GT(ctx.stagingDevice_->getMaxStagingBufferSize(), 0u);
}

TEST_F(VulkanStagingDeviceTest, FreeStagingBufferSizeInvariant) {
  auto& ctx = getVulkanContext();
  ASSERT_NE(ctx.stagingDevice_, nullptr);

  const VkDeviceSize freeSize = ctx.stagingDevice_->getFreeStagingBufferSize();
  const VkDeviceSize maxSize = ctx.stagingDevice_->getMaxStagingBufferSize();
  EXPECT_LE(freeSize, maxSize);
}

TEST_F(VulkanStagingDeviceTest, MergeRegionsRecoversFreeSpace) {
  auto& ctx = getVulkanContext();
  ASSERT_NE(ctx.stagingDevice_, nullptr);

  // Use a payload > 64KB to bypass the `vkCmdUpdateBuffer()` fast path in
  // `bufferSubData()` and force the upload through the staging device, so
  // `mergeRegionsAndFreeBuffers()` has actual regions to process.
  constexpr size_t kPayloadSize = 128 * 1024;

  Result ret;
  const BufferDesc bufferDesc{
      .type = BufferDesc::BufferTypeBits::Storage,
      .length = kPayloadSize,
      .storage = ResourceStorage::Private,
  };
  auto buffer = iglDev_->createBuffer(bufferDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(buffer, nullptr);

  std::vector<uint8_t> data(kPayloadSize, 0xAB);
  ret = buffer->upload(data.data(), BufferRange(kPayloadSize, 0));
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  // Drain GPU work, then merge: must run cleanly and leave the device in a
  // self-consistent state where free space does not exceed the configured
  // max staging pool size.
  ctx.waitDeferredTasks();
  ctx.stagingDevice_->mergeRegionsAndFreeBuffers();

  EXPECT_LE(ctx.stagingDevice_->getFreeStagingBufferSize(),
            ctx.stagingDevice_->getMaxStagingBufferSize());

  // Device must remain usable for further uploads after merge.
  std::vector<uint8_t> data2(kPayloadSize, 0xCD);
  ret = buffer->upload(data2.data(), BufferRange(kPayloadSize, 0));
  EXPECT_TRUE(ret.isOk()) << ret.message.c_str();
}

TEST_F(VulkanStagingDeviceTest, MultipleSequentialUploads) {
  Result ret;

  const BufferDesc bufferDesc{
      .type = BufferDesc::BufferTypeBits::Storage,
      .length = 512,
      .storage = ResourceStorage::Private,
  };
  auto buffer = iglDev_->createBuffer(bufferDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(buffer, nullptr);

  for (uint8_t round = 0; round < 3; ++round) {
    std::vector<uint8_t> srcData(512, round * 50);
    ret = buffer->upload(srcData.data(), BufferRange(512, 0));
    ASSERT_TRUE(ret.isOk()) << "Upload failed on round " << static_cast<int>(round);

    const auto* downloaded = static_cast<uint8_t*>(buffer->map(BufferRange(512, 0), &ret));
    ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

    for (size_t i = 0; i < 512; ++i) {
      EXPECT_EQ(downloaded[i], round * 50)
          << "Mismatch on round " << static_cast<int>(round) << " at index " << i;
    }
    buffer->unmap();
  }
}

TEST_F(VulkanStagingDeviceTest, ImageDataUploadWithMipLevel) {
  Result ret;

  const uint32_t width = 8;
  const uint32_t height = 8;
  const uint32_t numMipLevels = 4;

  TextureDesc texDesc = TextureDesc::new2D(
      TextureFormat::RGBA_UNorm8, width, height, TextureDesc::TextureUsageBits::Sampled);
  texDesc.numMipLevels = numMipLevels;
  auto texture = iglDev_->createTexture(texDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(texture, nullptr);

  for (uint32_t mip = 0; mip < numMipLevels; ++mip) {
    const uint32_t mipWidth = std::max(1u, width >> mip);
    const uint32_t mipHeight = std::max(1u, height >> mip);
    const size_t dataSize = mipWidth * mipHeight * 4;
    const std::vector<uint8_t> pixelData(dataSize, static_cast<uint8_t>(mip * 60));

    ret = texture->upload(texture->getFullRange(mip), pixelData.data());
    EXPECT_TRUE(ret.isOk()) << "Upload failed for mip level " << mip << ": " << ret.message.c_str();
  }
}

TEST_F(VulkanStagingDeviceTest, BufferSubDataZeroOffset) {
  Result ret;

  const BufferDesc bufferDesc{
      .type = BufferDesc::BufferTypeBits::Storage,
      .length = 128,
      .storage = ResourceStorage::Private,
  };
  auto buffer = iglDev_->createBuffer(bufferDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  const std::vector<uint8_t> srcData(128, 0xFF);
  ret = buffer->upload(srcData.data(), BufferRange(128, 0));
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  const auto* downloaded = static_cast<uint8_t*>(buffer->map(BufferRange(128, 0), &ret));
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  for (size_t i = 0; i < 128; ++i) {
    EXPECT_EQ(downloaded[i], 0xFF);
  }
  buffer->unmap();
}

TEST_F(VulkanStagingDeviceTest, ABlockReusedAfterItsSubmissionRetiredCountsAsFreeOnce) {
  auto& ctx = getVulkanContext();
  ASSERT_NE(ctx.stagingDevice_, nullptr);
  auto& staging = *ctx.stagingDevice_;
  constexpr VkDeviceSize kMiB = 1024 * 1024;
  constexpr VkDeviceSize kHalf = kMiB / 2;
  // Device-local memory that is not mapped, so that copies go through the staging device.
  Result ret;
  const auto target =
      ctx.createBuffer(kMiB,
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                       &ret,
                       "Buffer: reused staging block target");
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(target, nullptr);
  ASSERT_FALSE(target->isMapped());
  // Waits for every staging copy and releases the staging buffers they no longer use.
  const auto drainStaging = [&staging] {
    staging.immediate->waitAll();
    staging.mergeRegionsAndFreeBuffers();
    staging.mergeRegionsAndFreeBuffers();
    EXPECT_EQ(staging.getFreeStagingBufferSize(), 0u);
  };
  drainStaging();

  // An upload takes a whole new staging buffer and returns its block with its submission. A 512 KiB
  // readback finds nothing free: it allocates a second staging buffer, which goes to the front of
  // the list, and takes half of it. A 1 MiB readback then copies two 512 KiB chunks: the first
  // takes the rest of the second buffer, the second splits the upload's block, whose submission has
  // finished, and that block counts as free once. When both readbacks are done, both staging
  // buffers are free, and the merges release them.
  const std::vector<uint8_t> data(kMiB, 0x5a);
  std::vector<uint8_t> readBack(kMiB);
  staging.bufferSubData(*target, 0, kMiB, data.data());
  EXPECT_EQ(staging.getFreeStagingBufferSize(), 0u);
  staging.getBufferSubData(*target, 0, kHalf, readBack.data());
  EXPECT_EQ(staging.getFreeStagingBufferSize(), kMiB);
  staging.getBufferSubData(*target, 0, kMiB, readBack.data());
  EXPECT_EQ(staging.getFreeStagingBufferSize(), 2 * kMiB);
  EXPECT_EQ(readBack, data);
  drainStaging();
}

// ---------------------------------------------------------------------------------------------
// Copies with an explicit `bytesPerRow`. `VkBufferImageCopy::bufferRowLength` counts texels, so a
// row of N blocks is N * blockWidth texels long. An uncompressed texel is a 1 x 1 block.
// ---------------------------------------------------------------------------------------------

namespace {

// Formats with different block widths, heights and sizes. Lavapipe samples only BC7 among the
// compressed ones; `CommonTest.GetBufferRowLengthCountsTexels` checks the row length of the others
// on Linux, Windows and Android.
constexpr std::array<TextureFormat, 6> kRowLengthFormats = {
    TextureFormat::RGBA_BC7_UNORM_4x4,
    TextureFormat::RGB8_ETC2,
    TextureFormat::RGBA_ASTC_5x5,
    TextureFormat::RGBA_ASTC_8x6,
    TextureFormat::R_UNorm8,
    TextureFormat::RGBA_F32,
};

// A texture `blocksX` x `blocksY` blocks wide and high at level 0.
TextureDesc blocksDesc(TextureFormat format,
                       uint32_t blocksX,
                       uint32_t blocksY,
                       uint32_t numMipLevels = 1) {
  const auto properties = TextureFormatProperties::fromTextureFormat(format);
  TextureDesc desc = TextureDesc::new2D(format,
                                        blocksX * properties.blockWidth,
                                        blocksY * properties.blockHeight,
                                        TextureDesc::TextureUsageBits::Sampled);
  desc.numMipLevels = numMipLevels;
  return desc;
}

// Bytes in which no 256-byte run equals another within 64 KiB, so a block read from the wrong
// place does not compare equal.
std::vector<uint8_t> makeBlocks(size_t count) {
  std::vector<uint8_t> bytes(count);
  for (size_t i = 0; i < count; ++i) {
    bytes[i] = static_cast<uint8_t>(1 + 7 * i + 13 * (i / 256));
  }
  return bytes;
}

// Puts the rows of `packed`, `rowBytes` long each, `bytesPerRow` apart, with 0xEE in between.
std::vector<uint8_t> padRows(const std::vector<uint8_t>& packed,
                             size_t rowBytes,
                             size_t bytesPerRow) {
  const size_t numRows = packed.size() / rowBytes;
  std::vector<uint8_t> padded(numRows * bytesPerRow, 0xEE);
  for (size_t row = 0; row < numRows; ++row) {
    std::copy(packed.begin() + static_cast<std::ptrdiff_t>(row * rowBytes),
              packed.begin() + static_cast<std::ptrdiff_t>((row + 1) * rowBytes),
              padded.begin() + static_cast<std::ptrdiff_t>(row * bytesPerRow));
  }
  return padded;
}

int gNumDebugAborts = 0;

void countDebugAbort(const char* /*category*/,
                     const char* /*reason*/,
                     const char* /*file*/,
                     const char* /*func*/,
                     int /*line*/,
                     const char* /*format*/,
                     va_list /*ap*/) {
  ++gNumDebugAborts;
}

bool samples(IDevice& device, TextureFormat format) {
  return contains(device.getTextureFormatCapabilities(format),
                  ICapabilities::TextureFormatCapabilityBits::Sampled);
}

// On POSIX, holds a copy of `bytes` that ends where an inaccessible page starts, so reading past
// the end faults. On Windows it holds an ordinary copy.
class BytesBeforeAGuardPage {
 public:
  explicit BytesBeforeAGuardPage(const std::vector<uint8_t>& bytes) {
#if !IGL_PLATFORM_WINDOWS
    const auto pageSize = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t dataPagesSize = (bytes.size() + pageSize - 1) / pageSize * pageSize;
    mappingSize_ = dataPagesSize + pageSize;
    void* const mapping =
        mmap(nullptr, mappingSize_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping != MAP_FAILED) {
      mapping_ = static_cast<uint8_t*>(mapping);
      if (mprotect(mapping_ + dataPagesSize, pageSize, PROT_NONE) == 0) {
        data_ = mapping_ + dataPagesSize - bytes.size();
        std::copy(bytes.begin(), bytes.end(), data_);
      }
    }
#endif
    if (data_ == nullptr) {
      copy_ = bytes;
      data_ = copy_.data();
    }
  }
  ~BytesBeforeAGuardPage() {
#if !IGL_PLATFORM_WINDOWS
    if (mapping_ != nullptr) {
      munmap(mapping_, mappingSize_);
    }
#endif
  }
  BytesBeforeAGuardPage(const BytesBeforeAGuardPage&) = delete;
  BytesBeforeAGuardPage& operator=(const BytesBeforeAGuardPage&) = delete;

  [[nodiscard]] const uint8_t* data() const {
    return data_;
  }
  // Whether the bytes end at an inaccessible page (always false on Windows).
  [[nodiscard]] bool guarded() const {
    return data_ != copy_.data();
  }

 private:
  [[maybe_unused]] uint8_t* mapping_{};
  [[maybe_unused]] size_t mappingSize_{};
  uint8_t* data_{};
  std::vector<uint8_t> copy_;
};

// Copies `level` of `layer` of `image`, all of `extent`, into a tightly packed buffer
// (`bufferRowLength` 0), independently of the staging device.
void readBackLevel(vulkan::VulkanContext& ctx,
                   vulkan::VulkanImage& image,
                   uint32_t level,
                   uint32_t layer,
                   const VkExtent3D& extent,
                   std::vector<uint8_t>& bytes) {
  Result result;
  const auto readback = ctx.createBuffer(bytes.size(),
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                         &result,
                                         "Block readback");
  ASSERT_TRUE(result.isOk()) << result.message;
  ASSERT_NE(readback, nullptr);
  ASSERT_NE(readback->getMappedPtr(), nullptr);
  const auto& commands = ctx.stagingDevice_->immediate->acquire();
  ivkImageMemoryBarrier(&ctx.vf_,
                        commands.cmdBuf,
                        image.getVkImage(),
                        VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT,
                        image.imageLayout_,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VkImageSubresourceRange{
                            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                            .baseMipLevel = 0,
                            .levelCount = VK_REMAINING_MIP_LEVELS,
                            .baseArrayLayer = 0,
                            .layerCount = VK_REMAINING_ARRAY_LAYERS,
                        });
  image.imageLayout_ = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  const VkBufferImageCopy copy{
      .bufferOffset = 0,
      .bufferRowLength = 0,
      .bufferImageHeight = 0,
      .imageSubresource =
          {
              .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
              .mipLevel = level,
              .baseArrayLayer = layer,
              .layerCount = 1,
          },
      .imageOffset =
          {
              .x = 0,
              .y = 0,
              .z = 0,
          },
      .imageExtent = extent,
  };
  ctx.vf_.vkCmdCopyImageToBuffer(commands.cmdBuf,
                                 image.getVkImage(),
                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 readback->getVkBuffer(),
                                 1,
                                 &copy);
  const VkBufferMemoryBarrier hostBarrier{
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = readback->getVkBuffer(),
      .offset = 0,
      .size = VK_WHOLE_SIZE,
  };
  ctx.vf_.vkCmdPipelineBarrier(commands.cmdBuf,
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_HOST_BIT,
                               0,
                               0,
                               nullptr,
                               1,
                               &hostBarrier,
                               0,
                               nullptr);
  ASSERT_EQ(ctx.stagingDevice_->immediate->wait(ctx.stagingDevice_->immediate->submit(commands),
                                                ctx.config_.fenceTimeoutNanoseconds),
            VK_SUCCESS);
  if (!readback->isCoherentMemory()) {
    readback->invalidateMappedMemory(0, bytes.size());
  }
  std::copy(readback->getMappedPtr(), readback->getMappedPtr() + bytes.size(), bytes.begin());
}

// Uploads `source`, rows `bytesPerRow` apart, to all of `level` of a new texture made from `desc`,
// and reads that level back.
void uploadAndReadBack(IDevice& device,
                       vulkan::VulkanContext& ctx,
                       const TextureDesc& desc,
                       uint32_t level,
                       const std::vector<uint8_t>& source,
                       size_t bytesPerRow,
                       std::vector<uint8_t>& actual) {
  Result ret;
  const auto texture = device.createTexture(desc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(texture, nullptr);
  const auto range = texture->getFullRange(level);
  ret = texture->upload(range, source.data(), bytesPerRow);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  readBackLevel(ctx,
                static_cast<vulkan::Texture&>(*texture).getVulkanTexture().image,
                level,
                0,
                VkExtent3D{
                    .width = range.width,
                    .height = range.height,
                    .depth = range.depth,
                },
                actual);
}

// Reads back the rows of `texture`, 64 texels of R_UNorm8 wide, with `bytesPerRow` into `actual`.
bool readBackRows(vulkan::VulkanContext& ctx,
                  const ITexture& texture,
                  uint32_t bytesPerRow,
                  std::vector<uint8_t>& actual) {
  const auto& vkTexture = static_cast<const vulkan::Texture&>(texture);
  return ctx.stagingDevice_->getImageData2D(vkTexture.getVkImage(),
                                            0,
                                            0,
                                            VkRect2D{
                                                .offset =
                                                    {
                                                        .x = 0,
                                                        .y = 0,
                                                    },
                                                .extent =
                                                    {
                                                        .width = 64,
                                                        .height = texture.getDimensions().height,
                                                    },
                                            },
                                            texture.getProperties(),
                                            vkTexture.getVkFormat(),
                                            vkTexture.getVulkanTexture().image.imageLayout_,
                                            VK_IMAGE_ASPECT_COLOR_BIT,
                                            actual.data(),
                                            bytesPerRow,
                                            false);
}

} // namespace

// An upload whose source rows are `bytesPerRow` apart, tight or padded, puts every block where a
// tightly packed upload would.
TEST_F(VulkanStagingDeviceTest, UploadWithBytesPerRowReadsEachBlockRow) {
  std::string compressedFormatsRun;
  for (const TextureFormat format : kRowLengthFormats) {
    if (!samples(*iglDev_, format)) {
      continue;
    }
    const auto properties = TextureFormatProperties::fromTextureFormat(format);
    if (properties.isCompressed()) {
      compressedFormatsRun += std::string(properties.name) + " ";
    }
    const size_t rowBytes = 2u * properties.bytesPerBlock;
    const auto blocks = makeBlocks(2u * rowBytes);
    // `rowBytes + 8` is not a whole number of 16-byte blocks, so those sources are repacked first.
    for (const size_t bytesPerRow : {rowBytes,
                                     rowBytes + properties.bytesPerBlock,
                                     rowBytes + 2u * properties.bytesPerBlock,
                                     rowBytes + 8}) {
      std::vector<uint8_t> actual(blocks.size());
      ASSERT_NO_FATAL_FAILURE(uploadAndReadBack(*iglDev_,
                                                getVulkanContext(),
                                                blocksDesc(format, 2, 2),
                                                0,
                                                padRows(blocks, rowBytes, bytesPerRow),
                                                bytesPerRow,
                                                actual));
      EXPECT_EQ(actual, blocks) << "format " << properties.name << ", bytesPerRow " << bytesPerRow;
    }
  }
  RecordProperty("compressedFormatsRun", compressedFormatsRun);
  if (compressedFormatsRun.empty()) {
    GTEST_SKIP() << "The device samples none of the block-compressed formats";
  }
}

// The same holds for an upload of a level other than the first.
TEST_F(VulkanStagingDeviceTest, UploadOfALevelWithBytesPerRowReadsEachBlockRow) {
  std::string compressedFormatsRun;
  for (const TextureFormat format : kRowLengthFormats) {
    if (!samples(*iglDev_, format)) {
      continue;
    }
    const auto properties = TextureFormatProperties::fromTextureFormat(format);
    if (properties.isCompressed()) {
      compressedFormatsRun += std::string(properties.name) + " ";
    }
    // Level 1 of a texture 4 x 4 blocks wide and high is 2 x 2 blocks.
    const size_t rowBytes = 2u * properties.bytesPerBlock;
    const auto blocks = makeBlocks(2u * rowBytes);
    for (const size_t bytesPerRow : {rowBytes, rowBytes + properties.bytesPerBlock}) {
      std::vector<uint8_t> actual(blocks.size());
      ASSERT_NO_FATAL_FAILURE(uploadAndReadBack(*iglDev_,
                                                getVulkanContext(),
                                                blocksDesc(format, 4, 4, 2),
                                                1,
                                                padRows(blocks, rowBytes, bytesPerRow),
                                                bytesPerRow,
                                                actual));
      EXPECT_EQ(actual, blocks) << "format " << properties.name << ", bytesPerRow " << bytesPerRow;
    }
  }
  RecordProperty("compressedFormatsRun", compressedFormatsRun);
  if (compressedFormatsRun.empty()) {
    GTEST_SKIP() << "The device samples none of the block-compressed formats";
  }
}

// The same holds for each depth slice of a 3D texture.
TEST_F(VulkanStagingDeviceTest, Upload3DWithBytesPerRowReadsEachBlockRow) {
  if (!iglDev_->hasFeature(DeviceFeatures::Texture3D)) {
    GTEST_SKIP() << "3D textures are unavailable";
  }
  auto& ctx = getVulkanContext();
  std::string compressedFormatsRun;
  for (const TextureFormat format : kRowLengthFormats) {
    VkImageFormatProperties limits{};
    if (!samples(*iglDev_, format) ||
        ctx.vf_.vkGetPhysicalDeviceImageFormatProperties(ctx.getVkPhysicalDevice(),
                                                         vulkan::textureFormatToVkFormat(format),
                                                         VK_IMAGE_TYPE_3D,
                                                         VK_IMAGE_TILING_OPTIMAL,
                                                         VK_IMAGE_USAGE_SAMPLED_BIT |
                                                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                                             VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                                         0,
                                                         &limits) != VK_SUCCESS) {
      continue;
    }
    const auto properties = TextureFormatProperties::fromTextureFormat(format);
    if (properties.isCompressed()) {
      compressedFormatsRun += std::string(properties.name) + " ";
    }
    const size_t rowBytes = 2u * properties.bytesPerBlock;
    // 2 x 2 blocks in each of 2 depth slices.
    const auto blocks = makeBlocks(2u * 2u * rowBytes);
    const TextureDesc desc = TextureDesc::new3D(format,
                                                2u * properties.blockWidth,
                                                2u * properties.blockHeight,
                                                2,
                                                TextureDesc::TextureUsageBits::Sampled);
    for (const size_t bytesPerRow : {rowBytes, rowBytes + properties.bytesPerBlock}) {
      std::vector<uint8_t> actual(blocks.size());
      ASSERT_NO_FATAL_FAILURE(uploadAndReadBack(
          *iglDev_, ctx, desc, 0, padRows(blocks, rowBytes, bytesPerRow), bytesPerRow, actual));
      EXPECT_EQ(actual, blocks) << "format " << properties.name << ", bytesPerRow " << bytesPerRow;
    }
  }
  RecordProperty("compressedFormatsRun", compressedFormatsRun);
  if (compressedFormatsRun.empty()) {
    GTEST_SKIP() << "The device has no 3D texture of the block-compressed formats";
  }
}

// An upload of several levels given the first level's own row pitch, which `ITexture::upload()`
// accepts, reads the levels packed, as an upload with `bytesPerRow` 0 does, for chains of 2 and 3
// levels. On POSIX the source ends where an inaccessible page starts, so reading past the packed
// chain faults.
TEST_F(VulkanStagingDeviceTest, UploadOfAChainWithBytesPerRowReadsEachLevelPacked) {
  auto& ctx = getVulkanContext();
  std::string compressedFormatsRun;
  for (const TextureFormat format : kRowLengthFormats) {
    if (!samples(*iglDev_, format)) {
      continue;
    }
    const auto properties = TextureFormatProperties::fromTextureFormat(format);
    if (properties.isCompressed()) {
      compressedFormatsRun += std::string(properties.name) + " ";
    }
    // Levels 0, 1 and 2 are 8 x 8, 4 x 4 and 2 x 2 blocks.
    const std::array<size_t, 3> levelBytes = {
        64u * properties.bytesPerBlock,
        16u * properties.bytesPerBlock,
        4u * properties.bytesPerBlock,
    };
    for (const uint32_t numLevels : {2u, 3u}) {
      size_t chainBytes = 0;
      for (uint32_t level = 0; level < numLevels; ++level) {
        chainBytes += levelBytes[level];
      }
      const auto chain = makeBlocks(chainBytes);
      const BytesBeforeAGuardPage source(chain);
#if !IGL_PLATFORM_WINDOWS
      ASSERT_TRUE(source.guarded()) << "No inaccessible page could be placed after the source";
#endif
      Result ret;
      const auto texture = iglDev_->createTexture(blocksDesc(format, 8, 8, numLevels), &ret);
      ASSERT_TRUE(ret.isOk()) << ret.message;
      ASSERT_NE(texture, nullptr);
      ret =
          texture->upload(texture->getFullMipRange(), source.data(), 8u * properties.bytesPerBlock);
      ASSERT_TRUE(ret.isOk()) << ret.message;

      auto& image = static_cast<vulkan::Texture&>(*texture).getVulkanTexture().image;
      size_t offset = 0;
      for (uint32_t level = 0; level < numLevels; ++level) {
        const auto range = texture->getFullRange(level);
        std::vector<uint8_t> actual(levelBytes[level]);
        ASSERT_NO_FATAL_FAILURE(
            readBackLevel(ctx,
                          image,
                          level,
                          0,
                          VkExtent3D{.width = range.width, .height = range.height, .depth = 1},
                          actual));
        EXPECT_EQ(actual,
                  std::vector<uint8_t>(
                      chain.begin() + static_cast<std::ptrdiff_t>(offset),
                      chain.begin() + static_cast<std::ptrdiff_t>(offset + levelBytes[level])))
            << "format " << properties.name << ", " << numLevels << " levels, level " << level;
        offset += levelBytes[level];
      }
    }
  }
  RecordProperty("compressedFormatsRun", compressedFormatsRun);
  if (compressedFormatsRun.empty()) {
    GTEST_SKIP() << "The device samples none of the block-compressed formats";
  }
}

// Every layer of a block-compressed 2D array is read with the padded `bytesPerRow`.
TEST_F(VulkanStagingDeviceTest, UploadOfLayersWithBytesPerRowReadsEachBlockRow) {
  if (!samples(*iglDev_, TextureFormat::RGBA_BC7_UNORM_4x4)) {
    GTEST_SKIP() << "The device does not sample BC7";
  }
  constexpr size_t kBlockBytes = 16;
  constexpr size_t kRowBytes = 2 * kBlockBytes;
  constexpr size_t kBytesPerRow = kRowBytes + kBlockBytes;
  constexpr size_t kLayerBytes = 2 * kRowBytes;
  // 2 layers of 2 x 2 blocks.
  const auto blocks = makeBlocks(2 * kLayerBytes);
  Result ret;
  const auto texture = iglDev_->createTexture(
      TextureDesc::new2DArray(
          TextureFormat::RGBA_BC7_UNORM_4x4, 8, 8, 2, TextureDesc::TextureUsageBits::Sampled),
      &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(texture, nullptr);
  const auto source = padRows(blocks, kRowBytes, kBytesPerRow);
  ret = texture->upload(texture->getFullRange(), source.data(), kBytesPerRow);
  ASSERT_TRUE(ret.isOk()) << ret.message;

  auto& image = static_cast<vulkan::Texture&>(*texture).getVulkanTexture().image;
  for (uint32_t layer = 0; layer < 2; ++layer) {
    std::vector<uint8_t> actual(kLayerBytes);
    ASSERT_NO_FATAL_FAILURE(readBackLevel(getVulkanContext(),
                                          image,
                                          0,
                                          layer,
                                          VkExtent3D{.width = 8, .height = 8, .depth = 1},
                                          actual));
    EXPECT_EQ(actual,
              std::vector<uint8_t>(
                  blocks.begin() + static_cast<std::ptrdiff_t>(layer * kLayerBytes),
                  blocks.begin() + static_cast<std::ptrdiff_t>((layer + 1) * kLayerBytes)))
        << "layer " << layer;
  }
}

// Every face of a block-compressed cube is read with the padded `bytesPerRow`.
TEST_F(VulkanStagingDeviceTest, UploadOfCubeFacesWithBytesPerRowReadsEachBlockRow) {
  if (!samples(*iglDev_, TextureFormat::RGBA_BC7_UNORM_4x4)) {
    GTEST_SKIP() << "The device does not sample BC7";
  }
  constexpr size_t kBlockBytes = 16;
  constexpr size_t kRowBytes = 2 * kBlockBytes;
  constexpr size_t kBytesPerRow = kRowBytes + kBlockBytes;
  constexpr size_t kFaceBytes = 2 * kRowBytes;
  // 6 faces of 2 x 2 blocks.
  const auto blocks = makeBlocks(6 * kFaceBytes);
  Result ret;
  const auto texture = iglDev_->createTexture(
      TextureDesc::newCube(
          TextureFormat::RGBA_BC7_UNORM_4x4, 8, 8, TextureDesc::TextureUsageBits::Sampled),
      &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(texture, nullptr);
  const auto source = padRows(blocks, kRowBytes, kBytesPerRow);
  ret = texture->upload(texture->getFullRange(), source.data(), kBytesPerRow);
  ASSERT_TRUE(ret.isOk()) << ret.message;

  auto& image = static_cast<vulkan::Texture&>(*texture).getVulkanTexture().image;
  for (uint32_t face = 0; face < 6; ++face) {
    std::vector<uint8_t> actual(kFaceBytes);
    ASSERT_NO_FATAL_FAILURE(readBackLevel(getVulkanContext(),
                                          image,
                                          0,
                                          face,
                                          VkExtent3D{.width = 8, .height = 8, .depth = 1},
                                          actual));
    EXPECT_EQ(
        actual,
        std::vector<uint8_t>(blocks.begin() + static_cast<std::ptrdiff_t>(face * kFaceBytes),
                             blocks.begin() + static_cast<std::ptrdiff_t>((face + 1) * kFaceBytes)))
        << "face " << face;
  }
}

// A block-aligned region away from the origin, given with a padded `bytesPerRow`, writes its own
// blocks. Only the region is compared: the upload transitions the image from
// `VK_IMAGE_LAYOUT_UNDEFINED`, so the rest of the level is not kept.
TEST_F(VulkanStagingDeviceTest, UploadOfARegionWithBytesPerRowReadsEachBlockRow) {
  if (!samples(*iglDev_, TextureFormat::RGBA_BC7_UNORM_4x4)) {
    GTEST_SKIP() << "The device does not sample BC7";
  }
  constexpr size_t kBlockBytes = 16;
  constexpr size_t kLevelRowBytes = 4 * kBlockBytes;
  Result ret;
  const auto texture =
      iglDev_->createTexture(blocksDesc(TextureFormat::RGBA_BC7_UNORM_4x4, 4, 4), &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(texture, nullptr);

  // Texels (4, 4) to (11, 11) are blocks (1, 1) to (2, 2).
  constexpr size_t kRegionRowBytes = 2 * kBlockBytes;
  // 8 blocks: a row length counted in blocks would be 8, valid for the copy but 4 times too short.
  constexpr size_t kBytesPerRow = 8 * kBlockBytes;
  std::vector<uint8_t> region(2 * kRegionRowBytes);
  for (size_t i = 0; i < region.size(); ++i) {
    region[i] = static_cast<uint8_t>(200 + 3 * i);
  }
  const auto source = padRows(region, kRegionRowBytes, kBytesPerRow);
  ret = texture->upload(TextureRangeDesc::new2D(4, 4, 8, 8), source.data(), kBytesPerRow);
  ASSERT_TRUE(ret.isOk()) << ret.message;

  std::vector<uint8_t> level(4 * kLevelRowBytes);
  ASSERT_NO_FATAL_FAILURE(
      readBackLevel(getVulkanContext(),
                    static_cast<vulkan::Texture&>(*texture).getVulkanTexture().image,
                    0,
                    0,
                    VkExtent3D{.width = 16, .height = 16, .depth = 1},
                    level));
  std::vector<uint8_t> actual;
  for (size_t row = 0; row < 2; ++row) {
    const auto rowStart =
        level.begin() + static_cast<std::ptrdiff_t>((1 + row) * kLevelRowBytes + kBlockBytes);
    actual.insert(actual.end(), rowStart, rowStart + kRegionRowBytes);
  }
  EXPECT_EQ(actual, region);
}

// A readback of any level with an explicit `bytesPerRow`, tight or padded, writes each row of
// blocks `bytesPerRow` apart.
TEST_F(VulkanStagingDeviceTest, ReadbackWithBytesPerRowWritesEachBlockRow) {
  auto& ctx = getVulkanContext();
  std::string compressedFormatsRun;
  for (const TextureFormat format : kRowLengthFormats) {
    if (!samples(*iglDev_, format)) {
      continue;
    }
    const auto properties = TextureFormatProperties::fromTextureFormat(format);
    if (properties.isCompressed()) {
      compressedFormatsRun += std::string(properties.name) + " ";
    }
    // Level 0 is 4 x 4 blocks and level 1 is 2 x 2 blocks.
    const size_t level0Bytes = 16u * properties.bytesPerBlock;
    const auto chain = makeBlocks(level0Bytes + 4u * properties.bytesPerBlock);
    Result ret;
    const auto texture = iglDev_->createTexture(blocksDesc(format, 4, 4, 2), &ret);
    ASSERT_TRUE(ret.isOk()) << ret.message;
    ASSERT_NE(texture, nullptr);
    ret = texture->upload(texture->getFullMipRange(), chain.data());
    ASSERT_TRUE(ret.isOk()) << ret.message;

    const auto& vkTexture = static_cast<vulkan::Texture&>(*texture);
    for (const uint32_t level : {0u, 1u}) {
      const auto range = texture->getFullRange(level);
      const uint32_t numBlockRows = 4u >> level;
      const size_t rowBytes = numBlockRows * properties.bytesPerBlock;
      const auto expected = std::vector<uint8_t>(
          chain.begin() + static_cast<std::ptrdiff_t>(level == 0 ? 0 : level0Bytes),
          chain.begin() + static_cast<std::ptrdiff_t>(level == 0 ? level0Bytes : chain.size()));
      for (const size_t bytesPerRow : {rowBytes, rowBytes + properties.bytesPerBlock}) {
        for (const bool flip : {false, true}) {
          std::vector<uint8_t> actual(numBlockRows * bytesPerRow, 0xEE);
          ASSERT_TRUE(ctx.stagingDevice_->getImageData2D(
              vkTexture.getVkImage(),
              level,
              0,
              VkRect2D{.offset = {.x = 0, .y = 0},
                       .extent = {.width = range.width, .height = range.height}},
              properties,
              vkTexture.getVkFormat(),
              vkTexture.getVulkanTexture().image.imageLayout_,
              VK_IMAGE_ASPECT_COLOR_BIT,
              actual.data(),
              static_cast<uint32_t>(bytesPerRow),
              flip));

          // Flipped, the rows of blocks come in the reverse order.
          std::vector<uint8_t> rows;
          for (size_t row = 0; row < numBlockRows; ++row) {
            const size_t sourceRow = flip ? numBlockRows - 1 - row : row;
            rows.insert(
                rows.end(),
                actual.begin() + static_cast<std::ptrdiff_t>(sourceRow * bytesPerRow),
                actual.begin() + static_cast<std::ptrdiff_t>(sourceRow * bytesPerRow + rowBytes));
          }
          EXPECT_EQ(rows, expected) << "format " << properties.name << ", level " << level
                                    << ", bytesPerRow " << bytesPerRow << ", flip " << flip;
        }
      }
    }
  }
  RecordProperty("compressedFormatsRun", compressedFormatsRun);
  if (compressedFormatsRun.empty()) {
    GTEST_SKIP() << "The device samples none of the block-compressed formats";
  }
}

// A readback whose row at `bytesPerRow` needs one byte more than the largest staging buffer is
// refused before anything is copied, and one that needs exactly that much is copied.
TEST_F(VulkanStagingDeviceTest, ReadbackLargerThanAStagingBufferIsRefused) {
  auto& ctx = getVulkanContext();
  const VkDeviceSize maxStagingBufferSize = ctx.stagingDevice_->getMaxStagingBufferSize();
  ASSERT_LT(maxStagingBufferSize, std::numeric_limits<uint32_t>::max());
  Result ret;
  const auto texture = iglDev_->createTexture(
      TextureDesc::new2D(TextureFormat::R_UNorm8, 64, 1, TextureDesc::TextureUsageBits::Sampled),
      &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(texture, nullptr);
  const auto texels = makeBlocks(64);
  ret = texture->upload(texture->getFullRange(), texels.data());
  ASSERT_TRUE(ret.isOk()) << ret.message;

  std::vector<uint8_t> refused(texels.size(), 0xEE);
  const IGLErrorHandlerFunc previousListener = iglGetDebugAbortListener();
  gNumDebugAborts = 0;
  iglSetDebugAbortListener(countDebugAbort);
  EXPECT_FALSE(
      readBackRows(ctx, *texture, static_cast<uint32_t>(maxStagingBufferSize + 1), refused));
  iglSetDebugAbortListener(previousListener);
  EXPECT_EQ(refused, std::vector<uint8_t>(texels.size(), 0xEE));
  // The refusal asserts where debug aborts are enabled.
  EXPECT_EQ(gNumDebugAborts, IGL_DEBUG_ABORT_ENABLED ? 1 : 0);

  std::vector<uint8_t> copied(static_cast<size_t>(maxStagingBufferSize), 0xEE);
  ASSERT_TRUE(readBackRows(ctx, *texture, static_cast<uint32_t>(maxStagingBufferSize), copied));
  EXPECT_EQ(std::vector<uint8_t>(copied.begin(), copied.begin() + 64), texels);
}

// A readback whose footprint is 2^32 bytes or more is refused too: two rows 2^31 bytes apart.
TEST_F(VulkanStagingDeviceTest, ReadbackOfFourGigabytesIsRefused) {
  auto& ctx = getVulkanContext();
  Result ret;
  const auto texture = iglDev_->createTexture(
      TextureDesc::new2D(TextureFormat::R_UNorm8, 64, 2, TextureDesc::TextureUsageBits::Sampled),
      &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(texture, nullptr);
  const auto texels = makeBlocks(128);
  ret = texture->upload(texture->getFullRange(), texels.data());
  ASSERT_TRUE(ret.isOk()) << ret.message;

  std::vector<uint8_t> refused(texels.size(), 0xEE);
  EXPECT_FALSE(readBackRows(ctx, *texture, 0x80000000u, refused));
  EXPECT_EQ(refused, std::vector<uint8_t>(texels.size(), 0xEE));
}

// A readback whose `bytesPerRow` is not a whole number of texels goes through tightly packed
// staging rows, so it is accepted when those fit in a staging buffer, even if rows at
// `bytesPerRow` would not. At 6 bytes past a whole row, `bytesPerRow` also counts one texel more
// than a row, so only the repacked copy puts every row in its place.
TEST_F(VulkanStagingDeviceTest, ReadbackRepackedFromPackedRowsFitsWhenThosePackedRowsFit) {
  auto& ctx = getVulkanContext();
  constexpr uint32_t kWidth = 4096;
  constexpr size_t kRowBytes = kWidth * 4;
  constexpr uint32_t kBytesPerRow = kRowBytes + 6;
  const VkDeviceSize maxStagingBufferSize = ctx.stagingDevice_->getMaxStagingBufferSize();
  // The most rows whose packed size, with room for the copy's alignment, fits.
  const VkDeviceSize numRows = (maxStagingBufferSize - 4096) / kRowBytes;
  if (numRows * kBytesPerRow <= maxStagingBufferSize) {
    GTEST_SKIP() << "Rows at `bytesPerRow` fit in a staging buffer too";
  }
  size_t maxDimension = 0;
  ASSERT_TRUE(
      iglDev_->getFeatureLimits(DeviceFeatureLimits::MaxTextureDimension1D2D, maxDimension));
  if (numRows > maxDimension) {
    GTEST_SKIP() << "A texture of a staging buffer's size is not supported";
  }
  const auto height = static_cast<uint32_t>(numRows);
  Result ret;
  const auto texture = iglDev_->createTexture(
      TextureDesc::new2D(
          TextureFormat::RGBA_UNorm8, kWidth, height, TextureDesc::TextureUsageBits::Sampled),
      &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(texture, nullptr);
  // Every row starts with its own number, so no two rows are equal; uploaded in one piece.
  std::vector<uint8_t> texels(static_cast<size_t>(numRows) * kRowBytes);
  for (size_t i = 0; i < texels.size(); ++i) {
    texels[i] = static_cast<uint8_t>(i * 7u);
  }
  for (size_t row = 0; row < numRows; ++row) {
    texels[row * kRowBytes] = static_cast<uint8_t>(row);
    texels[row * kRowBytes + 1] = static_cast<uint8_t>(row >> 8);
  }
  ret = texture->upload(texture->getFullRange(), texels.data());
  ASSERT_TRUE(ret.isOk()) << ret.message;

  const auto& vkTexture = static_cast<const vulkan::Texture&>(*texture);
  std::vector<uint8_t> actual(static_cast<size_t>(numRows) * kBytesPerRow, 0xEE);
  ASSERT_TRUE(ctx.stagingDevice_->getImageData2D(vkTexture.getVkImage(),
                                                 0,
                                                 0,
                                                 VkRect2D{
                                                     .offset = {.x = 0, .y = 0},
                                                     .extent = {.width = kWidth, .height = height},
                                                 },
                                                 texture->getProperties(),
                                                 vkTexture.getVkFormat(),
                                                 vkTexture.getVulkanTexture().image.imageLayout_,
                                                 VK_IMAGE_ASPECT_COLOR_BIT,
                                                 actual.data(),
                                                 kBytesPerRow,
                                                 false));
  for (size_t row = 0; row < numRows; ++row) {
    const auto actualRow = actual.begin() + static_cast<std::ptrdiff_t>(row * kBytesPerRow);
    const auto expectedRow = texels.begin() + static_cast<std::ptrdiff_t>(row * kRowBytes);
    if (!std::equal(expectedRow, expectedRow + kRowBytes, actualRow)) {
      ADD_FAILURE() << "row " << row << " differs";
      break;
    }
  }
}

namespace {

// Reads `rect` of `level` of layer `layer` of `texture` with `getImageData2D()`.
bool readBack2D(vulkan::VulkanContext& ctx,
                const ITexture& texture,
                uint32_t level,
                uint32_t layer,
                const VkRect2D& rect,
                uint32_t bytesPerRow,
                std::vector<uint8_t>& actual) {
  const auto& vkTexture = static_cast<const vulkan::Texture&>(texture);
  return ctx.stagingDevice_->getImageData2D(vkTexture.getVkImage(),
                                            level,
                                            layer,
                                            rect,
                                            texture.getProperties(),
                                            vkTexture.getVkFormat(),
                                            vkTexture.getVulkanTexture().image.imageLayout_,
                                            VK_IMAGE_ASPECT_COLOR_BIT,
                                            actual.data(),
                                            bytesPerRow,
                                            false);
}

} // namespace

// A readback of a layer above 0 writes that layer's block rows `bytesPerRow` apart.
TEST_F(VulkanStagingDeviceTest, ReadbackOfALayerWithBytesPerRowWritesEachBlockRow) {
  if (!samples(*iglDev_, TextureFormat::RGBA_BC7_UNORM_4x4)) {
    GTEST_SKIP() << "The device does not sample BC7";
  }
  constexpr size_t kRowBytes = 2 * 16;
  constexpr uint32_t kBytesPerRow = kRowBytes + 16;
  constexpr size_t kLayerBytes = 2 * kRowBytes;
  Result ret;
  const auto texture = iglDev_->createTexture(
      TextureDesc::new2DArray(
          TextureFormat::RGBA_BC7_UNORM_4x4, 8, 8, 2, TextureDesc::TextureUsageBits::Sampled),
      &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(texture, nullptr);
  const auto blocks = makeBlocks(2 * kLayerBytes);
  ASSERT_TRUE(texture->upload(texture->getFullRange(), blocks.data()).isOk());

  std::vector<uint8_t> actual(2 * kBytesPerRow, 0xEE);
  ASSERT_TRUE(readBack2D(getVulkanContext(),
                         *texture,
                         0,
                         1,
                         VkRect2D{
                             .offset = {.x = 0, .y = 0},
                             .extent = {.width = 8, .height = 8},
                         },
                         kBytesPerRow,
                         actual));
  for (size_t row = 0; row < 2; ++row) {
    EXPECT_EQ(
        std::vector<uint8_t>(
            actual.begin() + static_cast<std::ptrdiff_t>(row * kBytesPerRow),
            actual.begin() + static_cast<std::ptrdiff_t>(row * kBytesPerRow + kRowBytes)),
        std::vector<uint8_t>(
            blocks.begin() + static_cast<std::ptrdiff_t>(kLayerBytes + row * kRowBytes),
            blocks.begin() + static_cast<std::ptrdiff_t>(kLayerBytes + (row + 1) * kRowBytes)))
        << "row " << row;
  }
}

// A readback of a block-aligned region away from the origin writes exactly its blocks, a row of
// them every `bytesPerRow`.
TEST_F(VulkanStagingDeviceTest, ReadbackOfARegionWithBytesPerRowWritesEachBlockRow) {
  if (!samples(*iglDev_, TextureFormat::RGBA_BC7_UNORM_4x4)) {
    GTEST_SKIP() << "The device does not sample BC7";
  }
  constexpr size_t kBlockBytes = 16;
  constexpr size_t kLevelRowBytes = 4 * kBlockBytes;
  constexpr size_t kRegionRowBytes = 2 * kBlockBytes;
  constexpr uint32_t kBytesPerRow = kRegionRowBytes + kBlockBytes;
  Result ret;
  const auto texture =
      iglDev_->createTexture(blocksDesc(TextureFormat::RGBA_BC7_UNORM_4x4, 4, 4), &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(texture, nullptr);
  const auto level = makeBlocks(4 * kLevelRowBytes);
  ASSERT_TRUE(texture->upload(texture->getFullRange(), level.data()).isOk());

  // Texels (4, 4) to (11, 11) are blocks (1, 1) to (2, 2).
  std::vector<uint8_t> actual(2 * kBytesPerRow, 0xEE);
  ASSERT_TRUE(readBack2D(getVulkanContext(),
                         *texture,
                         0,
                         0,
                         VkRect2D{
                             .offset = {.x = 4, .y = 4},
                             .extent = {.width = 8, .height = 8},
                         },
                         kBytesPerRow,
                         actual));
  for (size_t row = 0; row < 2; ++row) {
    const size_t levelOffset = (1 + row) * kLevelRowBytes + kBlockBytes;
    EXPECT_EQ(std::vector<uint8_t>(actual.begin() + static_cast<std::ptrdiff_t>(row * kBytesPerRow),
                                   actual.begin() + static_cast<std::ptrdiff_t>(row * kBytesPerRow +
                                                                                kRegionRowBytes)),
              std::vector<uint8_t>(
                  level.begin() + static_cast<std::ptrdiff_t>(levelOffset),
                  level.begin() + static_cast<std::ptrdiff_t>(levelOffset + kRegionRowBytes)))
        << "row " << row;
  }
}

// A readback with `bytesPerRow` 0 writes the level tightly packed.
TEST_F(VulkanStagingDeviceTest, ReadbackWithBytesPerRowZeroWritesPackedBlocks) {
  if (!samples(*iglDev_, TextureFormat::RGBA_BC7_UNORM_4x4)) {
    GTEST_SKIP() << "The device does not sample BC7";
  }
  Result ret;
  const auto texture =
      iglDev_->createTexture(blocksDesc(TextureFormat::RGBA_BC7_UNORM_4x4, 4, 4), &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(texture, nullptr);
  const auto level = makeBlocks(4 * 4 * 16);
  ASSERT_TRUE(texture->upload(texture->getFullRange(), level.data()).isOk());

  std::vector<uint8_t> actual(level.size(), 0xEE);
  ASSERT_TRUE(readBack2D(getVulkanContext(),
                         *texture,
                         0,
                         0,
                         VkRect2D{
                             .offset = {.x = 0, .y = 0},
                             .extent = {.width = 16, .height = 16},
                         },
                         0,
                         actual));
  EXPECT_EQ(actual, level);
}

// A readback whose `bytesPerRow` is shorter than a tightly packed row is refused and writes
// nothing.
TEST_F(VulkanStagingDeviceTest, ReadbackWithBytesPerRowShorterThanARowIsRefused) {
  Result ret;
  const auto texture = iglDev_->createTexture(
      TextureDesc::new2D(TextureFormat::RGBA_UNorm8, 64, 2, TextureDesc::TextureUsageBits::Sampled),
      &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(texture, nullptr);
  const auto texels = makeBlocks(64 * 2 * 4);
  ASSERT_TRUE(texture->upload(texture->getFullRange(), texels.data()).isOk());

  std::vector<uint8_t> refused(texels.size(), 0xEE);
  EXPECT_FALSE(readBack2D(getVulkanContext(),
                          *texture,
                          0,
                          0,
                          VkRect2D{
                              .offset = {.x = 0, .y = 0},
                              .extent = {.width = 64, .height = 2},
                          },
                          128,
                          refused));
  EXPECT_EQ(refused, std::vector<uint8_t>(texels.size(), 0xEE));
}

#if !IGL_PLATFORM_WINDOWS
// IGLU's Vulkan texture accessor reports a readback that the staging device refuses as nothing
// copied.
TEST_F(VulkanStagingDeviceTest, TextureAccessorCopiesNothingWhenTheReadbackIsRefused) {
  auto& ctx = getVulkanContext();
  // 4096 RGBA8 texels make 16 KiB rows; the texture has one row more than the largest staging
  // buffer holds.
  constexpr uint32_t kWidth = 4096;
  const VkDeviceSize numRows = ctx.stagingDevice_->getMaxStagingBufferSize() / (kWidth * 4) + 1;
  size_t maxDimension = 0;
  ASSERT_TRUE(
      iglDev_->getFeatureLimits(DeviceFeatureLimits::MaxTextureDimension1D2D, maxDimension));
  if (numRows > maxDimension) {
    GTEST_SKIP() << "A texture taller than the largest staging buffer is not supported";
  }
  Result ret;
  // As an attachment the texture is cleared when it is created, so its layout is defined.
  const TextureDesc desc = TextureDesc::new2D(TextureFormat::RGBA_UNorm8,
                                              kWidth,
                                              static_cast<uint32_t>(numRows),
                                              TextureDesc::TextureUsageBits::Sampled |
                                                  TextureDesc::TextureUsageBits::Attachment);
  const auto texture = iglDev_->createTexture(desc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(texture, nullptr);

  iglu::textureaccessor::VulkanTextureAccessor accessor(texture);
  std::vector<unsigned char> bytes(static_cast<size_t>(numRows) * kWidth * 4);
  EXPECT_EQ(accessor.copyBytes(bytes.data(), bytes.size()), 0u);
}

// The accessor copies a readback that fits, and reports its full size.
TEST_F(VulkanStagingDeviceTest, TextureAccessorCopiesAReadbackThatFits) {
  Result ret;
  const auto texture = iglDev_->createTexture(
      TextureDesc::new2D(TextureFormat::RGBA_UNorm8, 4, 4, TextureDesc::TextureUsageBits::Sampled),
      &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(texture, nullptr);
  const auto texels = makeBlocks(4 * 4 * 4);
  ret = texture->upload(texture->getFullRange(), texels.data());
  ASSERT_TRUE(ret.isOk()) << ret.message;

  iglu::textureaccessor::VulkanTextureAccessor accessor(texture);
  std::vector<unsigned char> bytes(texels.size(), 0xEE);
  EXPECT_EQ(accessor.copyBytes(bytes.data(), bytes.size()), texels.size());
  EXPECT_EQ(std::vector<uint8_t>(bytes.begin(), bytes.end()), texels);
}

// The accessor reads a block-compressed texture at its packed row pitch, a row of blocks at a time.
TEST_F(VulkanStagingDeviceTest, TextureAccessorReadsBlockCompressedTextures) {
  if (!samples(*iglDev_, TextureFormat::RGBA_BC7_UNORM_4x4)) {
    GTEST_SKIP() << "The device does not sample BC7";
  }
  Result ret;
  const auto texture =
      iglDev_->createTexture(blocksDesc(TextureFormat::RGBA_BC7_UNORM_4x4, 4, 4), &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(texture, nullptr);
  const auto blocks = makeBlocks(4 * 4 * 16);
  ret = texture->upload(texture->getFullRange(), blocks.data());
  ASSERT_TRUE(ret.isOk()) << ret.message;

  iglu::textureaccessor::VulkanTextureAccessor accessor(texture);
  std::vector<unsigned char> bytes(blocks.size(), 0xEE);
  EXPECT_EQ(accessor.copyBytes(bytes.data(), bytes.size()), blocks.size());
  EXPECT_EQ(std::vector<uint8_t>(bytes.begin(), bytes.end()), blocks);
}
#endif

// ---------------------------------------------------------------------------------------------
// Staging allocation failures. The device is built by `FaultingDevice`, which fails chosen
// allocation calls.
// ---------------------------------------------------------------------------------------------

namespace {

constexpr VkDeviceSize kMiB = 1024u * 1024u;

} // namespace

class VulkanStagingFaultTest : public ::testing::Test {
 protected:
  using Call = util::device::vulkan::FaultingDevice::Call;

  void SetUp() override {
    setDebugBreakEnabled(false);
    if (!IGL_VULKAN_USE_VMA) {
      GTEST_SKIP() << "The allocation tests run on the VMA path";
    }
    fd_ = std::make_unique<util::device::vulkan::FaultingDevice>(
        util::device::vulkan::getContextConfig());
    ASSERT_NE(fd_->device(), nullptr) << fd_->creationResult().message.c_str();
  }

  [[nodiscard]] vulkan::VulkanContext& ctx() const {
    return fd_->context();
  }
  [[nodiscard]] vulkan::VulkanStagingDevice& staging() const {
    return *ctx().stagingDevice_;
  }

  // Waits for the staging pool, returns every block and releases every fully recovered staging
  // buffer (the context's own dummy upload used one), leaving no free bytes and no region.
  void drainStaging() const {
    fd_->drainStaging();
    ASSERT_EQ(staging().getFreeStagingBufferSize(), 0u);
  }

  // A device-local buffer that staging uploads can target.
  [[nodiscard]] std::unique_ptr<vulkan::VulkanBuffer> makeTarget(VkDeviceSize size) const {
    Result result;
    auto buffer =
        ctx().createBuffer(size,
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                           &result,
                           "Buffer: staging fault target");
    EXPECT_TRUE(result.isOk()) << result.message.c_str();
    return buffer;
  }

  std::unique_ptr<util::device::vulkan::FaultingDevice> fd_;
};

TEST_F(VulkanStagingFaultTest, StagingAllocationFailurePublishesNothingAndRecordsNoCopy) {
  drainStaging();
  const auto target = makeTarget(kMiB);
  ASSERT_NE(target, nullptr);
  const std::vector<uint8_t> data(128 * 1024, 0x33);

  fd_->resetCounters();
  fd_->arm(Call::CreateBuffer, VK_ERROR_OUT_OF_DEVICE_MEMORY, /*skip=*/0, /*count=*/UINT32_MAX);
  EXPECT_FALSE(staging().bufferSubData(*target, 0, data.size(), data.data()));

  // No region was published (no free bytes).
  EXPECT_EQ(staging().getFreeStagingBufferSize(), 0u);
  EXPECT_GE(fd_->failed(Call::CreateBuffer), 2u);
}

TEST_F(VulkanStagingFaultTest, StagingRecoversWhenALaterAllocationSucceeds) {
  drainStaging();
  const auto target = makeTarget(kMiB);
  ASSERT_NE(target, nullptr);
  std::vector<uint8_t> data(128 * 1024);
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = static_cast<uint8_t>(i * 7u + 3u);
  }

  // The first allocation (and its retry) fails, the one after the staging device's wait works.
  fd_->resetCounters();
  fd_->arm(Call::CreateBuffer, VK_ERROR_OUT_OF_DEVICE_MEMORY, /*skip=*/0, /*count=*/2);
  ASSERT_TRUE(staging().bufferSubData(*target, 0, data.size(), data.data()));
  EXPECT_EQ(fd_->failed(Call::CreateBuffer), 2u);

  std::vector<uint8_t> readBack(data.size(), 0);
  ASSERT_TRUE(staging().getBufferSubData(*target, 0, readBack.size(), readBack.data()));
  EXPECT_EQ(readBack, data);
}

TEST_F(VulkanStagingFaultTest, RepeatedStagingFailureNeverLoopsWithoutProgress) {
  drainStaging();
  const auto target = makeTarget(kMiB);
  ASSERT_NE(target, nullptr);
  const std::vector<uint8_t> data(512 * 1024, 0x44);

  fd_->resetCounters();
  fd_->arm(Call::CreateBuffer, VK_ERROR_OUT_OF_DEVICE_MEMORY, /*skip=*/0, /*count=*/UINT32_MAX);
  constexpr uint32_t kCalls = 3;
  for (uint32_t i = 0; i < kCalls; ++i) {
    EXPECT_FALSE(staging().bufferSubData(*target, 0, data.size(), data.data()));
  }
  // Each call tries to allocate before and after its one wait, each try being a creation and its
  // drain retry: bounded work, no zero-progress iteration.
  EXPECT_LE(fd_->reached(Call::CreateBuffer), 4u * kCalls);
  EXPECT_GE(fd_->reached(Call::CreateBuffer), kCalls);
  EXPECT_EQ(staging().getFreeStagingBufferSize(), 0u);
}

} // namespace igl::tests

#endif // IGL_PLATFORM_WINDOWS || IGL_PLATFORM_ANDROID || IGL_PLATFORM_MACOSX || IGL_PLATFORM_LINUX
