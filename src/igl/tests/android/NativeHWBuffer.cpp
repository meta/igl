/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <igl/Config.h>
#include <igl/NameHandle.h>
#include <igl/RenderPipelineState.h>
#include <igl/SamplerState.h>

#if defined(IGL_ANDROID_HWBUFFER_SUPPORTED)

#include "../data/ShaderData.h"
#include "../data/TextureData.h"
#include "../data/VertexIndexData.h"
#include "../util/Common.h"
#include "../util/TextureValidationHelpers.h"
#include "../util/device/TestDevice.h"

#include <android/hardware_buffer.h>
#include <igl/android/NativeHWBuffer.h>
#include <igl/opengl/Device.h>
#include <igl/opengl/egl/PlatformDevice.h>
#include <igl/vulkan/Device.h>
#include <igl/vulkan/PlatformDevice.h>
#include <igl/vulkan/android/NativeHWBuffer.h>

namespace igl::tests {

using namespace igl::android;

constexpr uint32_t kOffscreenTexWidth = 10u;
constexpr uint32_t kOffscreenTexHeight = 10u;
// Knuth's multiplicative hash constant: spreads consecutive indices over all four bytes.
constexpr uint32_t kPixelPatternMultiplier = 2654435761u;

class NativeHWBufferTest : public ::testing::Test {
 public:
  NativeHWBufferTest() = default;
};

class NativeHWTextureBufferTest : public igl::android::INativeHWTextureBuffer {
 protected:
  Result createTextureInternal(AHardwareBuffer* buffer) override {
    return Result();
  }
};

TEST_F(NativeHWBufferTest, BasicGetNativeHWFormat) {
  EXPECT_EQ(getNativeHWFormat(TextureFormat::RGBX_UNorm8), AHARDWAREBUFFER_FORMAT_R8G8B8_UNORM);
  EXPECT_EQ(getNativeHWFormat(TextureFormat::RGBA_UNorm8), AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM);
  EXPECT_EQ(getNativeHWFormat(TextureFormat::R5G6B5_UNorm), AHARDWAREBUFFER_FORMAT_R5G6B5_UNORM);
  EXPECT_EQ(getNativeHWFormat(TextureFormat::RGBA_F16), AHARDWAREBUFFER_FORMAT_R16G16B16A16_FLOAT);
  EXPECT_EQ(getNativeHWFormat(TextureFormat::RGB10_A2_UNorm_Rev),
            AHARDWAREBUFFER_FORMAT_R10G10B10A2_UNORM);
  EXPECT_EQ(getNativeHWFormat(TextureFormat::Z_UNorm16), AHARDWAREBUFFER_FORMAT_D16_UNORM);
  EXPECT_EQ(getNativeHWFormat(TextureFormat::Z_UNorm24), AHARDWAREBUFFER_FORMAT_D24_UNORM);
  EXPECT_EQ(getNativeHWFormat(TextureFormat::Z_UNorm32), AHARDWAREBUFFER_FORMAT_D32_FLOAT);
  EXPECT_EQ(getNativeHWFormat(TextureFormat::S8_UInt_Z24_UNorm),
            AHARDWAREBUFFER_FORMAT_D24_UNORM_S8_UINT);
  EXPECT_EQ(getNativeHWFormat(TextureFormat::S_UInt8), AHARDWAREBUFFER_FORMAT_S8_UINT);
  EXPECT_EQ(getNativeHWFormat(igl::TextureFormat::YUV_NV12),
            AHARDWAREBUFFER_FORMAT_YCbCr_420_SP_VENUS);
  EXPECT_EQ(getNativeHWFormat(igl::TextureFormat::Invalid), 0);
#if __ANDROID_MIN_SDK_VERSION__ >= 30
  EXPECT_EQ(getNativeHWFormat(igl::TextureFormat::YUV_420p), AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420);
#endif
}

TEST_F(NativeHWBufferTest, BasicGetIglFormat) {
  EXPECT_EQ(igl::android::getIglFormat(AHARDWAREBUFFER_FORMAT_R8G8B8_UNORM),
            TextureFormat::RGBX_UNorm8);
  EXPECT_EQ(igl::android::getIglFormat(AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM),
            TextureFormat::RGBA_UNorm8);
  EXPECT_EQ(igl::android::getIglFormat(AHARDWAREBUFFER_FORMAT_R5G6B5_UNORM),
            TextureFormat::R5G6B5_UNorm);
  EXPECT_EQ(igl::android::getIglFormat(AHARDWAREBUFFER_FORMAT_R16G16B16A16_FLOAT),
            TextureFormat::RGBA_F16);
  EXPECT_EQ(igl::android::getIglFormat(AHARDWAREBUFFER_FORMAT_R10G10B10A2_UNORM),
            TextureFormat::RGB10_A2_UNorm_Rev);
  EXPECT_EQ(igl::android::getIglFormat(AHARDWAREBUFFER_FORMAT_D16_UNORM), TextureFormat::Z_UNorm16);
  EXPECT_EQ(igl::android::getIglFormat(AHARDWAREBUFFER_FORMAT_D24_UNORM), TextureFormat::Z_UNorm24);
  EXPECT_EQ(igl::android::getIglFormat(AHARDWAREBUFFER_FORMAT_D32_FLOAT), TextureFormat::Z_UNorm32);
  EXPECT_EQ(igl::android::getIglFormat(AHARDWAREBUFFER_FORMAT_D24_UNORM_S8_UINT),
            TextureFormat::S8_UInt_Z24_UNorm);
  EXPECT_EQ(igl::android::getIglFormat(AHARDWAREBUFFER_FORMAT_S8_UINT), TextureFormat::S_UInt8);
  EXPECT_EQ(igl::android::getIglFormat(AHARDWAREBUFFER_FORMAT_YCbCr_420_SP_VENUS),
            TextureFormat::YUV_NV12);
#if __ANDROID_MIN_SDK_VERSION__ >= 30
  EXPECT_EQ(igl::android::getIglFormat(AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420),
            TextureFormat::YUV_420p);
#endif
}

TEST_F(NativeHWBufferTest, getNativeHWBufferUsage) {
  EXPECT_EQ(getNativeHWBufferUsage(TextureDesc{.usage = TextureDesc::TextureUsageBits::Sampled}),
            AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE);
  EXPECT_EQ(getNativeHWBufferUsage(TextureDesc{.usage = TextureDesc::TextureUsageBits::Storage}),
            AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER);
  EXPECT_EQ(getNativeHWBufferUsage(TextureDesc{.usage = TextureDesc::TextureUsageBits::Attachment}),
            AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT);
}

TEST_F(NativeHWBufferTest, getIglBufferUsage) {
  EXPECT_EQ(getIglBufferUsage(AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE),
            TextureDesc::TextureUsageBits::Sampled);
  EXPECT_EQ(getIglBufferUsage(AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER),
            TextureDesc::TextureUsageBits::Storage);
  EXPECT_EQ(getIglBufferUsage(AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT),
            TextureDesc::TextureUsageBits::Attachment);
}

// resolveAHBImportUsage is protected; expose it to the test through a subclass.
// No instance is ever created, so no Device is required.
class TestableHWTextureBuffer : public igl::vulkan::android::NativeHWTextureBuffer {
 public:
  using NativeHWTextureBuffer::resolveAHBImportUsage;
};

TEST_F(NativeHWBufferTest, ResolveAHBImportUsageStripsAttachmentForExternalFormat) {
  // Camera-style producer usage (sampled + color output), color aspect, external YUV format
  // (e.g. 506): VUID-VkImageCreateInfo-pNext-09457 forbids attachment usage, so both
  // contracts must come back sampled-only.
  const auto external = TestableHWTextureBuffer::resolveAHBImportUsage(
      AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT,
      VK_IMAGE_ASPECT_COLOR_BIT,
      /*externalFormat=*/506);
  EXPECT_EQ(external.imageUsage, static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT));
  EXPECT_EQ(external.textureUsage,
            static_cast<TextureDesc::TextureUsage>(TextureDesc::TextureUsageBits::Sampled));

  // Defined-format path keeps the attachment contract on both sides.
  const auto defined = TestableHWTextureBuffer::resolveAHBImportUsage(
      AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT,
      VK_IMAGE_ASPECT_COLOR_BIT,
      /*externalFormat=*/0);
  EXPECT_NE(defined.imageUsage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0u);
  EXPECT_NE(defined.textureUsage & TextureDesc::TextureUsageBits::Attachment, 0);
}

TEST_F(NativeHWBufferTest, ResolveAHBImportUsageMakesADepthBufferADepthAttachment) {
  // A depth buffer need not advertise GPU_COLOR_OUTPUT; its aspect alone makes it an attachment.
  const auto depth = TestableHWTextureBuffer::resolveAHBImportUsage(
      AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE, VK_IMAGE_ASPECT_DEPTH_BIT, /*externalFormat=*/0);

  EXPECT_EQ(depth.imageUsage,
            static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT |
                                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT));
}

TEST_F(NativeHWBufferTest, ResolveAHBImportUsageMakesADataBufferStorage) {
  const auto data = TestableHWTextureBuffer::resolveAHBImportUsage(
      AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER, VK_IMAGE_ASPECT_COLOR_BIT, /*externalFormat=*/0);

  EXPECT_EQ(data.imageUsage, static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT));
}

TEST_F(NativeHWBufferTest, allocateNativeHWBuffer) {
  AHardwareBuffer* hwBuffer = nullptr;
  auto allocationResult = allocateNativeHWBuffer(
      TextureDesc::newNativeHWBufferImage(
          TextureFormat::RGBA_UNorm8, TextureDesc::TextureUsageBits::Sampled, 100, 100),
      false,
      &hwBuffer);

  ASSERT_TRUE(allocationResult.isOk()) << allocationResult.message;
  ASSERT_NE(hwBuffer, nullptr);

  AHardwareBuffer_Desc hwbDesc;
  AHardwareBuffer_describe(hwBuffer, &hwbDesc);

  AHardwareBuffer_release(hwBuffer);

  EXPECT_EQ(hwbDesc.format, AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM);
  EXPECT_EQ(hwbDesc.width, 100);
  EXPECT_EQ(hwbDesc.height, 100);
  EXPECT_EQ(hwbDesc.layers, 1);
  EXPECT_EQ(hwbDesc.usage,
            AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN);
}

TEST_F(NativeHWBufferTest, LockBuffer) {
  AHardwareBuffer* hwBuffer = nullptr;

  auto allocationResult = allocateNativeHWBuffer(
      TextureDesc::newNativeHWBufferImage(
          TextureFormat::RGBA_UNorm8, TextureDesc::TextureUsageBits::Sampled, 100, 100),
      false,
      &hwBuffer);

  ASSERT_TRUE(allocationResult.isOk()) << allocationResult.message;
  ASSERT_NE(hwBuffer, nullptr);

  {
    NativeHWTextureBufferTest testTxBuffer;

    EXPECT_TRUE(testTxBuffer.createWithHWBuffer(hwBuffer).isOk());

    std::byte* bytes = nullptr;
    INativeHWTextureBuffer::RangeDesc outRange;
    Result outResult;
    auto lockGuard = testTxBuffer.lockHWBuffer(&bytes, outRange, &outResult);

    EXPECT_TRUE(outResult.isOk());
    EXPECT_NE(bytes, nullptr);
    EXPECT_EQ(outRange.width, 100);
    EXPECT_EQ(outRange.height, 100);
    EXPECT_EQ(outRange.layer, 1);
    EXPECT_EQ(outRange.mipLevel, 1);
  }

  AHardwareBuffer_release(hwBuffer);
}

template<igl::BackendType TBackendType>
class NativeHWBufferTextureTest : public ::testing::Test {
 public:
  NativeHWBufferTextureTest() = default;

  //
  // This function sets up a render pass and a graphics pipeline descriptor
  // so it is ready to render a simple quad with an input texture to an
  // offscreen texture.
  //
  // The actual creation of the graphics pipeline state object is left
  // to each test so that tests can replace the default settings with
  // something more appropriate.
  //
  void SetUp() override {
    setDebugBreakEnabled(false);

    Result ret;

    // Create Device
    if (TBackendType == igl::BackendType::OpenGL) {
      iglDev_ = util::device::createTestDevice(igl::BackendType::OpenGL);
    } else if (TBackendType == igl::BackendType::Vulkan) {
      iglDev_ = util::device::createTestDevice(igl::BackendType::Vulkan);
    } else {
      static_assert(TBackendType == igl::BackendType::OpenGL ||
                        TBackendType == igl::BackendType::Vulkan,
                    "Unsupported backend");
    }
    ASSERT_TRUE(iglDev_ != nullptr);

    // Create Command Queue
    const CommandQueueDesc cqDesc = {};
    cmdQueue_ = iglDev_->createCommandQueue(cqDesc, &ret);
    ASSERT_TRUE(cmdQueue_ != nullptr);

    // Create an offscreen texture to render to
    const TextureDesc texDesc = TextureDesc::new2D(TextureFormat::RGBA_UNorm8,
                                                   kOffscreenTexWidth,
                                                   kOffscreenTexHeight,
                                                   TextureDesc::TextureUsageBits::Sampled |
                                                       TextureDesc::TextureUsageBits::Attachment,
                                                   "test");

    offscreenTexture_ = iglDev_->createTexture(texDesc, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok) << ret.message;
    ASSERT_TRUE(offscreenTexture_ != nullptr);

    // Create framebuffer using the offscreen texture
    const FramebufferDesc framebufferDesc{.colorAttachments = {{.texture = offscreenTexture_}}};
    framebuffer_ = iglDev_->createFramebuffer(framebufferDesc, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(framebuffer_ != nullptr);

    // Initialize render pass descriptor
    renderPass_ = {
        .colorAttachments = {{.loadAction = LoadAction::Clear,
                              .storeAction = StoreAction::Store,
                              .clearColor = {0.0, 0.0, 0.0, 1.0}}},
    };

    // Initialize shader stages
    std::unique_ptr<IShaderStages> stages;
    igl::tests::util::createSimpleShaderStages(iglDev_, stages);
    shaderStages_ = std::move(stages);

    // Initialize input to vertex shader
    // numAttributes has to equal numInputBindings when using more than one buffer
    const VertexInputStateDesc inputDesc{
        .numAttributes = 2,
        .attributes = {{.bufferIndex = data::shader::kSimplePosIndex,
                        .format = VertexAttributeFormat::Float4,
                        .offset = 0,
                        .name = std::string(data::shader::kSimplePos),
                        .location = 0},
                       {.bufferIndex = data::shader::kSimpleUvIndex,
                        .format = VertexAttributeFormat::Float2,
                        .offset = 0,
                        .name = std::string(data::shader::kSimpleUv),
                        .location = 1}},
        .numInputBindings = 2,
        .inputBindings = {{.stride = sizeof(float) * 4}, {.stride = sizeof(float) * 2}},
    };

    vertexInputState_ = iglDev_->createVertexInputState(inputDesc, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(vertexInputState_ != nullptr);

    // Initialize index buffer
    BufferDesc bufDesc;

    bufDesc.type = BufferDesc::BufferTypeBits::Index;
    bufDesc.data = data::vertex_index::kQuadInd.data();
    bufDesc.length = sizeof(data::vertex_index::kQuadInd);

    ib_ = iglDev_->createBuffer(bufDesc, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(ib_ != nullptr);

    // Initialize vertex and sampler buffers
    bufDesc.type = BufferDesc::BufferTypeBits::Vertex;
    bufDesc.data = data::vertex_index::kQuadVert.data();
    bufDesc.length = sizeof(data::vertex_index::kQuadVert);

    vb_ = iglDev_->createBuffer(bufDesc, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(vb_ != nullptr);

    bufDesc.type = BufferDesc::BufferTypeBits::Vertex;
    bufDesc.data = data::vertex_index::kQuadUv.data();
    bufDesc.length = sizeof(data::vertex_index::kQuadUv);

    uv_ = iglDev_->createBuffer(bufDesc, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(uv_ != nullptr);

    // Initialize sampler state
    const SamplerStateDesc samplerDesc;
    samp_ = iglDev_->createSamplerState(samplerDesc, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(samp_ != nullptr);

    // Initialize Graphics Pipeline Descriptor, but leave the creation
    // to the individual tests in case further customization is required
    renderPipelineDesc_ = {
        .vertexInputState = vertexInputState_,
        .shaderStages = shaderStages_,
        .targetDesc = {.colorAttachments = {{.textureFormat = offscreenTexture_->getFormat()}}},
        .cullMode = igl::CullMode::Disabled,
        .fragmentUnitSamplerMap = {{textureUnit_, IGL_NAMEHANDLE(data::shader::kSimpleSampler)}},
    };

    auto allocationResult = allocateNativeHWBuffer(
        TextureDesc::newNativeHWBufferImage(TextureFormat::RGBA_UNorm8,
                                            TextureDesc::TextureUsageBits::Sampled,
                                            kOffscreenTexWidth,
                                            kOffscreenTexHeight),
        false,
        &hwBuffer_);

    ASSERT_TRUE(allocationResult.isOk());
    ASSERT_NE(hwBuffer_, nullptr);

    for (uint32_t i = 0; i < pixels_.size(); ++i) {
      // Distinct bytes in every pixel, the same on every run.
      pixels_[i] = (i + 1) * kPixelPatternMultiplier;
    }

    AHardwareBuffer_Desc hwbDesc;
    AHardwareBuffer_describe(hwBuffer_, &hwbDesc);

    std::byte* bytes;

    auto lock_result = AHardwareBuffer_lock(hwBuffer_,
                                            AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN,
                                            -1,
                                            nullptr,
                                            reinterpret_cast<void**>(&bytes));
    ASSERT_EQ(lock_result, 0);

    for (int i = 0; i < hwbDesc.stride; ++i) {
      for (int j = 0; j < hwbDesc.height; ++j) {
        uint32_t color = 0x00000000;
        if (i < hwbDesc.width && j < hwbDesc.height) {
          color = pixels_[i + j * hwbDesc.width];
        }
        reinterpret_cast<uint32_t*>(bytes)[i + j * hwbDesc.stride] = color;
      }
    }

    ASSERT_EQ(AHardwareBuffer_unlock(hwBuffer_, nullptr), 0);
  }

  void TearDown() override {
    // SetUp() can stop before the allocation.
    if (hwBuffer_ != nullptr) {
      AHardwareBuffer_release(hwBuffer_);
    }
  }

  // Member variables
 public:
  std::shared_ptr<IDevice> iglDev_;
  std::shared_ptr<ICommandQueue> cmdQueue_;
  std::shared_ptr<ICommandBuffer> cmdBuf_;
  CommandBufferDesc cbDesc_ = {};

  RenderPassDesc renderPass_;
  std::shared_ptr<ITexture> offscreenTexture_;
  std::shared_ptr<IFramebuffer> framebuffer_;

  std::shared_ptr<IShaderStages> shaderStages_;

  std::shared_ptr<IVertexInputState> vertexInputState_;
  std::shared_ptr<IBuffer> vb_, uv_, ib_;

  std::shared_ptr<ISamplerState> samp_;

  RenderPipelineDesc renderPipelineDesc_;
  size_t textureUnit_ = 0;

  std::array<uint32_t, kOffscreenTexWidth * kOffscreenTexHeight> pixels_;
  AHardwareBuffer* hwBuffer_ = nullptr;
};

using NativeHWBufferTextureTestOpenGL3 = NativeHWBufferTextureTest<igl::BackendType::OpenGL>;

TEST_F(NativeHWBufferTextureTestOpenGL3, SharedMemoryTexture) {
  Result outResult;

  auto* platformDevice = iglDev_->getPlatformDevice<igl::opengl::egl::PlatformDevice>();
  ASSERT_NE(platformDevice, nullptr);
  auto texture = platformDevice->createTextureWithSharedMemory(hwBuffer_, &outResult);

  ASSERT_TRUE(outResult.isOk()) << outResult.message;
  ASSERT_NE(texture, nullptr);

  util::validateUploadedTexture(
      *iglDev_, *cmdQueue_, texture, pixels_.data(), "HWBufferTextureOpenGL3");
}

using NativeHWBufferTextureTestVulkan = NativeHWBufferTextureTest<igl::BackendType::Vulkan>;

TEST_F(NativeHWBufferTextureTestVulkan, SharedMemoryTexture) {
  Result outResult;

  auto* platformDevice = iglDev_->getPlatformDevice<igl::vulkan::PlatformDevice>();
  ASSERT_NE(platformDevice, nullptr);
  auto texture = platformDevice->createTextureWithSharedMemory(hwBuffer_, &outResult);

  ASSERT_TRUE(outResult.isOk()) << outResult.message;
  ASSERT_NE(texture, nullptr);

  util::validateUploadedTexture(
      *iglDev_, *cmdQueue_, texture, pixels_.data(), "HWBufferTextureVulkan");
}

// Camera YUV buffers need a sampler YCbCr conversion on import.
TEST_F(NativeHWBufferTextureTestVulkan, AYuvBufferImportsWithAYcbcrConversion) {
  auto* platformDevice = iglDev_->getPlatformDevice<igl::vulkan::PlatformDevice>();
  ASSERT_NE(platformDevice, nullptr);
  const AHardwareBuffer_Desc yuvDesc = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .format = AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420,
      .usage = AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE,
  };
  AHardwareBuffer* yuvBuffer = nullptr;
  if (AHardwareBuffer_allocate(&yuvDesc, &yuvBuffer) != 0) {
    // @fb-only
    GTEST_SKIP() << "Y8Cb8Cr8_420 is not supported on this device";
  }
  Result outResult;

  const auto texture = platformDevice->createTextureWithSharedMemory(yuvBuffer, &outResult);
  AHardwareBuffer_release(yuvBuffer);

  ASSERT_TRUE(outResult.isOk()) << outResult.message;
  ASSERT_NE(texture, nullptr);
  const auto& imported = static_cast<const vulkan::android::NativeHWTextureBuffer&>(*texture);
  EXPECT_NE(imported.getVkSamplerYcbcrConversion(), VK_NULL_HANDLE);
}

} // namespace igl::tests

#endif // defined(IGL_ANDROID_HWBUFFER_SUPPORTED)
