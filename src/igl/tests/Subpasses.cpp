/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <array>
#include <string>
#include <igl/Buffer.h>
#include <igl/CommandBuffer.h>
#include <igl/Framebuffer.h>
#include <igl/NameHandle.h>
#include <igl/RenderPass.h>
#include <igl/RenderPipelineState.h>
#include <igl/SamplerState.h>
#include <igl/Shader.h>
#include <igl/ShaderCreator.h>
#include <igl/Texture.h>
#include <igl/tests/util/Common.h>

namespace igl::tests {

namespace {

constexpr uint32_t kSize = 4; // width and height of the test textures

// The Vulkan vertex shader of the GPU tests: a triangle that covers the framebuffer
constexpr const char* kVulkanVertexShader = R"(#version 460
out gl_PerVertex { vec4 gl_Position; };
void main() {
  vec2 uv = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
  gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
})";

// The Metal vertex function of the GPU tests, which precedes the fragment function of each
// FragmentShader::metal
constexpr const char* kMetalVertexShader = R"(#include <metal_stdlib>
using namespace metal;

struct VertexOut {
  float4 position [[position]];
};

vertex VertexOut vertexMain(uint vid [[vertex_id]]) {
  const float2 uv = float2(float((vid << 1) & 2), float(vid & 2));
  VertexOut out;
  out.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
  return out;
}
)";

// The OpenGL ES vertex shader of the GPU tests
constexpr const char* kOpenGLVertexShader = R"(#version 300 es
void main() {
  vec2 uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
})";

// A fragment shader of the GPU tests for each backend that runs them
struct FragmentShader {
  const char* vulkan = nullptr; // GLSL
  const char* metal = nullptr; // MSL with a `fragmentMain` function
  const char* opengl = nullptr; // GLSL ES 3.00 with GL_EXT_shader_framebuffer_fetch for inputs
};

// Writes (100, 20, 0, 255) to color attachment 1 and (0, 50, 30, 255) to color attachment 2
constexpr FragmentShader kWriteAttachments1And2 = {
    .vulkan = R"(#version 460
layout(location = 1) out vec4 outA;
layout(location = 2) out vec4 outB;
void main() {
  outA = vec4(100.0 / 255.0, 20.0 / 255.0, 0.0, 1.0);
  outB = vec4(0.0, 50.0 / 255.0, 30.0 / 255.0, 1.0);
})",
    .metal = R"(
struct FragmentOut {
  float4 a [[color(1)]];
  float4 b [[color(2)]];
};

fragment FragmentOut fragmentMain() {
  FragmentOut out;
  out.a = float4(100.0 / 255.0, 20.0 / 255.0, 0.0, 1.0);
  out.b = float4(0.0, 50.0 / 255.0, 30.0 / 255.0, 1.0);
  return out;
}
)",
    .opengl = R"(#version 300 es
precision highp float;
layout(location = 1) out vec4 outA;
layout(location = 2) out vec4 outB;
void main() {
  outA = vec4(100.0 / 255.0, 20.0 / 255.0, 0.0, 1.0);
  outB = vec4(0.0, 50.0 / 255.0, 30.0 / 255.0, 1.0);
})",
};

// Writes the sum of input attachments 1 and 2 to color attachment 0
constexpr FragmentShader kSumInputs1And2 = {
    .vulkan = R"(#version 460
layout(input_attachment_index = 1, set = 2, binding = 17) uniform subpassInput inA;
layout(input_attachment_index = 2, set = 2, binding = 18) uniform subpassInput inB;
layout(location = 0) out vec4 outColor;
void main() {
  outColor = vec4(subpassLoad(inA).rgb + subpassLoad(inB).rgb, 1.0);
})",
    .metal = R"(
fragment float4 fragmentMain(float4 a [[color(1)]], float4 b [[color(2)]]) {
  return float4(a.rgb + b.rgb, 1.0);
}
)",
    .opengl = R"(#version 300 es
#extension GL_EXT_shader_framebuffer_fetch : require
precision highp float;
layout(location = 0) out vec4 outColor;
layout(location = 1) inout vec4 inA;
layout(location = 2) inout vec4 inB;
void main() {
  outColor = vec4(inA.rgb + inB.rgb, 1.0);
})",
};

// pack(100, 70, 30, 255): kSumInputs1And2 after kWriteAttachments1And2
constexpr uint32_t kSumOfAttachments1And2 = 0xFF1E4664;

// Writes input attachment 1 with red and green swapped to color attachment 3
constexpr FragmentShader kSwapInput1To3 = {
    .vulkan = R"(#version 460
layout(input_attachment_index = 1, set = 2, binding = 17) uniform subpassInput inA;
layout(location = 3) out vec4 outColor;
void main() {
  vec4 a = subpassLoad(inA);
  outColor = vec4(a.g, a.r, 0.0, 1.0);
})",
    .metal = R"(
struct FragmentOut {
  float4 color [[color(3)]];
};

fragment FragmentOut fragmentMain(float4 a [[color(1)]]) {
  FragmentOut out;
  out.color = float4(a.g, a.r, 0.0, 1.0);
  return out;
}
)",
    .opengl = R"(#version 300 es
#extension GL_EXT_shader_framebuffer_fetch : require
precision highp float;
layout(location = 1) inout vec4 inA;
layout(location = 3) out vec4 outColor;
void main() {
  outColor = vec4(inA.g, inA.r, 0.0, 1.0);
})",
};

// Writes the sum of input attachments 2 and 3 to color attachment 0
constexpr FragmentShader kSumInputs2And3 = {
    .vulkan = R"(#version 460
layout(input_attachment_index = 2, set = 2, binding = 18) uniform subpassInput inB;
layout(input_attachment_index = 3, set = 2, binding = 19) uniform subpassInput inC;
layout(location = 0) out vec4 outColor;
void main() {
  outColor = vec4(subpassLoad(inB).rgb + subpassLoad(inC).rgb, 1.0);
})",
    .metal = R"(
fragment float4 fragmentMain(float4 b [[color(2)]], float4 c [[color(3)]]) {
  return float4(b.rgb + c.rgb, 1.0);
}
)",
    .opengl = R"(#version 300 es
#extension GL_EXT_shader_framebuffer_fetch : require
precision highp float;
layout(location = 0) out vec4 outColor;
layout(location = 2) inout vec4 inB;
layout(location = 3) inout vec4 inC;
void main() {
  outColor = vec4(inB.rgb + inC.rgb, 1.0);
})",
};

// Writes red, green and blue to color attachments 0, 1 and 2
constexpr FragmentShader kWriteRgb = {
    .vulkan = R"(#version 460
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
layout(location = 2) out vec4 out2;
void main() {
  out0 = vec4(1.0, 0.0, 0.0, 1.0);
  out1 = vec4(0.0, 1.0, 0.0, 1.0);
  out2 = vec4(0.0, 0.0, 1.0, 1.0);
})",
    .metal = R"(
struct FragmentOut {
  float4 out0 [[color(0)]];
  float4 out1 [[color(1)]];
  float4 out2 [[color(2)]];
};

fragment FragmentOut fragmentMain() {
  FragmentOut out;
  out.out0 = float4(1.0, 0.0, 0.0, 1.0);
  out.out1 = float4(0.0, 1.0, 0.0, 1.0);
  out.out2 = float4(0.0, 0.0, 1.0, 1.0);
  return out;
}
)",
    .opengl = R"(#version 300 es
precision highp float;
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
layout(location = 2) out vec4 out2;
void main() {
  out0 = vec4(1.0, 0.0, 0.0, 1.0);
  out1 = vec4(0.0, 1.0, 0.0, 1.0);
  out2 = vec4(0.0, 0.0, 1.0, 1.0);
})",
};

// Writes red to color attachment 0
constexpr FragmentShader kWriteRed = {
    .vulkan = R"(#version 460
layout(location = 0) out vec4 out0;
void main() {
  out0 = vec4(1.0, 0.0, 0.0, 1.0);
})",
    .metal = R"(
fragment float4 fragmentMain() {
  return float4(1.0, 0.0, 0.0, 1.0);
}
)",
    .opengl = R"(#version 300 es
precision highp float;
layout(location = 0) out vec4 out0;
void main() {
  out0 = vec4(1.0, 0.0, 0.0, 1.0);
})",
};

constexpr uint32_t kRed = 0xFF0000FF; // pack(255, 0, 0, 255)
constexpr uint32_t kBlue = 0xFFFF0000; // pack(0, 0, 255, 255)

} // namespace

class SubpassesTest : public ::testing::Test {
 protected:
  void SetUp() override {
    setDebugBreakEnabled(false);
    util::createDeviceAndQueue(iglDev_, cmdQueue_);
    ASSERT_NE(iglDev_, nullptr);
    ASSERT_NE(cmdQueue_, nullptr);
  }

  std::shared_ptr<IDevice> iglDev_;
  std::shared_ptr<ICommandQueue> cmdQueue_;

  [[nodiscard]] std::shared_ptr<ITexture> createColorTexture(
      TextureDesc::TextureUsage usage,
      ResourceStorage storage = ResourceStorage::Invalid) const {
    const TextureDesc desc{
        .width = kSize,
        .height = kSize,
        .usage = usage,
        .type = TextureType::TwoD,
        .format = TextureFormat::RGBA_UNorm8,
        .storage = storage,
    };
    Result ret;
    const auto tex = iglDev_->createTexture(desc, &ret);
    EXPECT_TRUE(ret.isOk()) << ret.message;
    EXPECT_NE(tex, nullptr);
    return tex;
  }

  [[nodiscard]] std::shared_ptr<IFramebuffer> createFramebuffer(
      const std::vector<std::shared_ptr<ITexture>>& colorAttachments) const {
    FramebufferDesc desc;
    for (size_t i = 0; i < colorAttachments.size() && i < IGL_COLOR_ATTACHMENTS_MAX; ++i) {
      desc.colorAttachments[i].texture = colorAttachments[i];
    }
    Result ret;
    const auto fb = iglDev_->createFramebuffer(desc, &ret);
    EXPECT_TRUE(ret.isOk()) << ret.message;
    EXPECT_NE(fb, nullptr);
    return fb;
  }

  [[nodiscard]] static RenderPassDesc makeRenderPass(
      size_t numColorAttachments,
      std::vector<RenderPassDesc::SubpassDesc> subpasses) {
    RenderPassDesc renderPass;
    renderPass.colorAttachments.resize(numColorAttachments);
    for (size_t i = 0; i < numColorAttachments; ++i) {
      renderPass.colorAttachments[i].loadAction = LoadAction::Clear;
      renderPass.colorAttachments[i].storeAction = StoreAction::Store;
    }
    renderPass.subpasses = std::move(subpasses);
    return renderPass;
  }

  // Returns why the GPU tests cannot run on this device, or nullptr if they can
  [[nodiscard]] const char* IGL_NULLABLE gpuTestSkipReason() const {
    if (!iglDev_->hasFeature(DeviceFeatures::Subpasses)) {
      return "Subpasses are not supported";
    }
    if (!iglDev_->hasFeature(DeviceFeatures::MultipleRenderTargets)) {
      return "Multiple render targets are not supported";
    }
    const BackendType backend = iglDev_->getBackendType();
    if (backend == BackendType::OpenGL) {
      const BackendVersion version = iglDev_->getBackendVersion();
      if (version.flavor != BackendFlavor::OpenGL_ES || version.majorVersion < 3) {
        return "The GPU tests have OpenGL ES 3.0 shaders only";
      }
    } else if (backend != BackendType::Vulkan && backend != BackendType::Metal) {
      return "The GPU tests have no shaders for this backend";
    }
    return nullptr;
  }

  // Creates a pipeline with the vertex shader of the backend, the backend's `fragmentShader`, and
  // an RGBA_UNorm8 format for each of the `numColorAttachments` color attachments. If
  // `additiveBlendMask` has bit i set, attachment i uses additive blending (BlendOp::Add with all
  // blend factors set to BlendFactor::One).
  [[nodiscard]] std::shared_ptr<IRenderPipelineState> createPipeline(
      const FragmentShader& fragmentShader,
      size_t numColorAttachments,
      const char* debugName,
      uint8_t additiveBlendMask = 0) const {
    Result ret;
    const BackendType backend = iglDev_->getBackendType();
    const bool isMetal = backend == BackendType::Metal;
    const bool isOpenGL = backend == BackendType::OpenGL;
    const char* source = isOpenGL ? fragmentShader.opengl
                                  : (isMetal ? fragmentShader.metal : fragmentShader.vulkan);
    if (source == nullptr) {
      ADD_FAILURE() << "No fragment shader for this backend";
      return nullptr;
    }
    std::unique_ptr<IShaderStages> stages;
    if (isMetal) {
      const std::string metalSource = std::string(kMetalVertexShader) + source;
      stages = ShaderStagesCreator::fromLibraryStringInput(
          *iglDev_, metalSource.c_str(), "vertexMain", "fragmentMain", "", &ret);
    } else if (isOpenGL) {
      stages = ShaderStagesCreator::fromModuleStringInput(
          *iglDev_, kOpenGLVertexShader, "main", "", source, "main", "", &ret);
    } else {
      stages = ShaderStagesCreator::fromModuleStringInput(
          *iglDev_, kVulkanVertexShader, "main", "", source, "main", "", &ret);
    }
    EXPECT_TRUE(ret.isOk()) << ret.message;
    RenderPipelineDesc::TargetDesc targetDesc;
    targetDesc.colorAttachments.resize(numColorAttachments);
    for (size_t i = 0; i < numColorAttachments; ++i) {
      auto& attachment = targetDesc.colorAttachments[i];
      attachment.textureFormat = TextureFormat::RGBA_UNorm8;
      if ((additiveBlendMask & (1u << i)) != 0) {
        attachment.blendEnabled = true;
        attachment.rgbBlendOp = BlendOp::Add;
        attachment.alphaBlendOp = BlendOp::Add;
        attachment.srcRGBBlendFactor = BlendFactor::One;
        attachment.srcAlphaBlendFactor = BlendFactor::One;
        attachment.dstRGBBlendFactor = BlendFactor::One;
        attachment.dstAlphaBlendFactor = BlendFactor::One;
      }
    }
    const RenderPipelineDesc desc{
        .shaderStages = std::move(stages),
        .targetDesc = std::move(targetDesc),
        .debugName = genNameHandle(debugName),
    };
    auto pipeline = iglDev_->createRenderPipeline(desc, &ret);
    EXPECT_TRUE(ret.isOk()) << ret.message;
    EXPECT_NE(pipeline, nullptr);
    return pipeline;
  }

  // Encodes `renderPass` with one draw of a triangle per subpass, using the pipeline of that
  // subpass, then submits it and waits for it to complete
  void renderSubpasses(
      const RenderPassDesc& renderPass,
      const std::shared_ptr<IFramebuffer>& framebuffer,
      const std::vector<std::shared_ptr<IRenderPipelineState>>& subpassPipelines) const {
    Result ret;
    const auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
    ASSERT_TRUE(ret.isOk()) << ret.message;
    const auto encoder = cmdBuf->createRenderCommandEncoder(renderPass, framebuffer, &ret);
    ASSERT_TRUE(ret.isOk()) << ret.message;
    ASSERT_NE(encoder, nullptr);
    for (size_t i = 0; i != subpassPipelines.size(); ++i) {
      if (i != 0) {
        encoder->nextSubpass();
      }
      encoder->bindRenderPipelineState(subpassPipelines[i]);
      encoder->draw(3);
    }
    encoder->endEncoding();
    cmdQueue_->submit(*cmdBuf);
    cmdBuf->waitUntilCompleted();
  }

  // Reads every pixel of `texture` the way expectPixels() does
  [[nodiscard]] std::array<uint32_t, kSize * kSize> readPixels(
      const std::shared_ptr<ITexture>& texture) const {
    const auto framebuffer = createFramebuffer({texture});
    std::array<uint32_t, kSize * kSize> pixels{};
    if (framebuffer) {
      framebuffer->copyBytesColorAttachment(*cmdQueue_, 0, pixels.data(), texture->getFullRange(0));
    }
    return pixels;
  }

  // Expects every pixel of `texture` to be `expected`. Reads `texture` through a framebuffer that
  // has it as its only color attachment, because some backends can only read color attachment 0.
  void expectPixels(const std::shared_ptr<ITexture>& texture, uint32_t expected) const {
    const auto pixels = readPixels(texture);
    for (const uint32_t pixel : pixels) {
      EXPECT_EQ(pixel, expected) << std::hex << pixel;
    }
  }
};

TEST_F(SubpassesTest, ValidateAcceptsDeferredLayout) {
  const auto att0 = createColorTexture(TextureDesc::TextureUsageBits::Attachment);
  const auto att1 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::InputAttachment);
  const auto att2 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::InputAttachment);
  const auto fb = createFramebuffer({att0, att1, att2});
  ASSERT_NE(fb, nullptr);

  const RenderPassDesc renderPass =
      makeRenderPass(3,
                     {{.colorAttachmentMask = 0b110},
                      {.colorAttachmentMask = 0b001, .inputAttachmentMask = 0b110}});

  const Result ret = renderPass.validate(*fb);
  EXPECT_TRUE(ret.isOk());
}

TEST_F(SubpassesTest, ValidateRejectsStereoFramebuffer) {
  if (!iglDev_->hasFeature(DeviceFeatures::MultipleRenderTargets)) {
    GTEST_SKIP() << "Device does not support multiple render targets";
  }

  FramebufferDesc fbDesc;
  fbDesc.colorAttachments[0].texture =
      createColorTexture(TextureDesc::TextureUsageBits::Attachment);
  fbDesc.mode = FramebufferMode::Stereo;
  Result ret;
  const auto fb = iglDev_->createFramebuffer(fbDesc, &ret);
  ASSERT_TRUE(ret.isOk());
  ASSERT_NE(fb, nullptr);

  const RenderPassDesc renderPass =
      makeRenderPass(1, {{.colorAttachmentMask = 0b001}, {.colorAttachmentMask = 0b001}});

  // A Stereo framebuffer needs attachments with 2 layers, and createColorTexture() has 1
  const Result validateRet = renderPass.validate(*fb);
  EXPECT_EQ(validateRet.code, Result::Code::ArgumentInvalid);
}

TEST_F(SubpassesTest, ValidateRejectsInputWithoutUsageBit) {
  if (!iglDev_->hasFeature(DeviceFeatures::MultipleRenderTargets)) {
    GTEST_SKIP() << "Device does not support multiple render targets";
  }

  const auto att0 = createColorTexture(TextureDesc::TextureUsageBits::Attachment);
  const auto att1 = createColorTexture(TextureDesc::TextureUsageBits::Attachment);
  const auto fb = createFramebuffer({att0, att1});
  ASSERT_NE(fb, nullptr);

  const RenderPassDesc renderPass = makeRenderPass(
      2,
      {{.colorAttachmentMask = 0b01}, {.colorAttachmentMask = 0b10, .inputAttachmentMask = 0b01}});

  const Result ret = renderPass.validate(*fb);
  EXPECT_EQ(ret.code, Result::Code::ArgumentInvalid);
}

TEST_F(SubpassesTest, ValidateRejectsMultisampled) {
  if (!iglDev_->hasFeature(DeviceFeatures::MultipleRenderTargets)) {
    GTEST_SKIP() << "Device does not support multiple render targets";
  }

  if (!iglDev_->hasFeature(DeviceFeatures::MultiSample)) {
    GTEST_SKIP() << "MultiSample feature not supported";
  }

  TextureDesc msaaDesc = TextureDesc::new2D(
      TextureFormat::RGBA_UNorm8, 4, 4, TextureDesc::TextureUsageBits::Attachment);
  msaaDesc.numSamples = 4;

  Result ret;
  const auto msTex = iglDev_->createTexture(msaaDesc, &ret);
  ASSERT_TRUE(ret.isOk());
  ASSERT_NE(msTex, nullptr);

  const auto fb = createFramebuffer({msTex});
  ASSERT_NE(fb, nullptr);

  const RenderPassDesc renderPass =
      makeRenderPass(1, {{.colorAttachmentMask = 0b001}, {.colorAttachmentMask = 0b001}});

  const Result validateRet = renderPass.validate(*fb);
  EXPECT_EQ(validateRet.code, Result::Code::Unsupported);
}

TEST_F(SubpassesTest, EncoderRejectsSubpassesWhenUnsupported) {
  if (iglDev_->hasFeature(DeviceFeatures::Subpasses)) {
    GTEST_SKIP() << "Device supports subpasses";
  }

  const auto att0 = createColorTexture(TextureDesc::TextureUsageBits::Attachment);
  const auto fb = createFramebuffer({att0});
  ASSERT_NE(fb, nullptr);

  const RenderPassDesc renderPass =
      makeRenderPass(1, {{.colorAttachmentMask = 0b001}, {.colorAttachmentMask = 0b001}});

  Result ret;
  const auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk());
  ASSERT_NE(cmdBuf, nullptr);

  const auto encoder = cmdBuf->createRenderCommandEncoder(renderPass, fb, &ret);
  EXPECT_EQ(ret.code, Result::Code::Unsupported);
  EXPECT_EQ(encoder, nullptr);
}

TEST_F(SubpassesTest, EncoderRejectsStereoSubpassesWithoutTheFeature) {
  if (!iglDev_->hasFeature(DeviceFeatures::Subpasses) ||
      !iglDev_->hasFeature(DeviceFeatures::MultipleRenderTargets) ||
      !iglDev_->hasFeature(DeviceFeatures::Texture2DArray)) {
    GTEST_SKIP() << "Subpasses, multiple render targets or 2D array textures are not supported";
  }
  if (iglDev_->hasFeature(DeviceFeatures::MultiviewSubpasses)) {
    GTEST_SKIP() << "Device supports stereo subpasses";
  }

  const TextureDesc textureDesc = TextureDesc::new2DArray(
      TextureFormat::RGBA_UNorm8,
      kSize,
      kSize,
      2,
      TextureDesc::TextureUsageBits::Attachment | TextureDesc::TextureUsageBits::InputAttachment);
  Result ret;
  const auto att0 = iglDev_->createTexture(textureDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(att0, nullptr);
  const auto att1 = iglDev_->createTexture(textureDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(att1, nullptr);

  FramebufferDesc fbDesc;
  fbDesc.colorAttachments[0].texture = att0;
  fbDesc.colorAttachments[1].texture = att1;
  fbDesc.mode = FramebufferMode::Stereo;
  const auto fb = iglDev_->createFramebuffer(fbDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(fb, nullptr);

  const RenderPassDesc renderPass = makeRenderPass(
      2,
      {{.colorAttachmentMask = 0b10}, {.colorAttachmentMask = 0b01, .inputAttachmentMask = 0b10}});

  // Nothing but the missing feature makes this render pass invalid
  const Result validateRet = renderPass.validate(*fb);
  EXPECT_TRUE(validateRet.isOk()) << validateRet.message;

  const auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(cmdBuf, nullptr);

  const auto encoder = cmdBuf->createRenderCommandEncoder(renderPass, fb, &ret);
  EXPECT_EQ(ret.code, Result::Code::Unsupported);
  EXPECT_EQ(encoder, nullptr);
  if (encoder) {
    // Metal aborts the process if an encoder that is still encoding is released
    encoder->endEncoding();
  }
}

TEST_F(SubpassesTest, EncoderRejectsSubpassesWithNullFramebuffer) {
  if (!iglDev_->hasFeature(DeviceFeatures::Subpasses)) {
    GTEST_SKIP() << "Subpasses are not supported";
  }

  const RenderPassDesc renderPass =
      makeRenderPass(1, {{.colorAttachmentMask = 0b1}, {.colorAttachmentMask = 0b1}});

  Result ret;
  const auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(cmdBuf, nullptr);

  const auto encoder = cmdBuf->createRenderCommandEncoder(renderPass, nullptr, &ret);
  EXPECT_EQ(ret.code, Result::Code::ArgumentNull);
  EXPECT_EQ(encoder, nullptr);
}

TEST_F(SubpassesTest, EncoderRejectsInvalidSubpasses) {
  if (!iglDev_->hasFeature(DeviceFeatures::Subpasses) ||
      !iglDev_->hasFeature(DeviceFeatures::MultipleRenderTargets)) {
    GTEST_SKIP() << "Subpasses or multiple render targets are not supported";
  }

  const auto att0 = createColorTexture(TextureDesc::TextureUsageBits::Attachment);
  const auto att1 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::InputAttachment);
  const auto fb = createFramebuffer({att0, att1});
  ASSERT_NE(fb, nullptr);

  // Subpass 0 reads attachment 1 before any subpass writes it
  const RenderPassDesc renderPass = makeRenderPass(
      2,
      {{.colorAttachmentMask = 0b01, .inputAttachmentMask = 0b10}, {.colorAttachmentMask = 0b10}});

  Result ret;
  const auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(cmdBuf, nullptr);

  const auto encoder = cmdBuf->createRenderCommandEncoder(renderPass, fb, &ret);
  EXPECT_EQ(ret.code, Result::Code::ArgumentInvalid);
  EXPECT_EQ(encoder, nullptr);
}

// GPU tests

TEST_F(SubpassesTest, TwoSubpassesReadInputAttachments) {
  if (const char* reason = gpuTestSkipReason()) {
    GTEST_SKIP() << reason;
  }

  const auto att0 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::Sampled);
  const auto att1 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::InputAttachment);
  const auto att2 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::InputAttachment);
  const auto fb = createFramebuffer({att0, att1, att2});
  ASSERT_NE(fb, nullptr);

  const auto p0 = createPipeline(kWriteAttachments1And2, 3, "subpass 0");
  ASSERT_NE(p0, nullptr);
  const auto p1 = createPipeline(kSumInputs1And2, 3, "subpass 1");
  ASSERT_NE(p1, nullptr);

  const RenderPassDesc renderPass{
      .colorAttachments = {{.loadAction = LoadAction::Clear, .storeAction = StoreAction::Store},
                           {.loadAction = LoadAction::Clear, .storeAction = StoreAction::Store},
                           {.loadAction = LoadAction::Clear, .storeAction = StoreAction::DontCare}},
      .subpasses = std::vector<RenderPassDesc::SubpassDesc>{
          {.colorAttachmentMask = 0b110, .inputAttachmentMask = 0},
          {.colorAttachmentMask = 0b001, .inputAttachmentMask = 0b110}}};

  renderSubpasses(renderPass, fb, {p0, p1});
  expectPixels(att0, kSumOfAttachments1And2);
}

TEST_F(SubpassesTest, TwoSubpassesWithMemorylessInputs) {
  if (const char* reason = gpuTestSkipReason()) {
    GTEST_SKIP() << reason;
  }

  const auto att0 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::Sampled);
  const auto att1 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                           TextureDesc::TextureUsageBits::InputAttachment,
                                       ResourceStorage::Memoryless);
  const auto att2 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                           TextureDesc::TextureUsageBits::InputAttachment,
                                       ResourceStorage::Memoryless);
  const auto fb = createFramebuffer({att0, att1, att2});
  ASSERT_NE(fb, nullptr);

  const auto p0 = createPipeline(kWriteAttachments1And2, 3, "sp0_mem");
  ASSERT_NE(p0, nullptr);
  const auto p1 = createPipeline(kSumInputs1And2, 3, "sp1_mem");
  ASSERT_NE(p1, nullptr);

  const RenderPassDesc renderPass{
      .colorAttachments = {{.loadAction = LoadAction::Clear, .storeAction = StoreAction::Store},
                           {.loadAction = LoadAction::Clear, .storeAction = StoreAction::DontCare},
                           {.loadAction = LoadAction::Clear, .storeAction = StoreAction::DontCare}},
      .subpasses = std::vector<RenderPassDesc::SubpassDesc>{
          {.colorAttachmentMask = 0b110, .inputAttachmentMask = 0},
          {.colorAttachmentMask = 0b001, .inputAttachmentMask = 0b110}}};

  // Render two frames: the memoryless attachments are cleared in each frame
  for (int frame = 0; frame != 2; ++frame) {
    SCOPED_TRACE(frame);
    renderSubpasses(renderPass, fb, {p0, p1});
    expectPixels(att0, kSumOfAttachments1And2);
  }
}

TEST_F(SubpassesTest, ThreeSubpassChainPreservesAttachment) {
  if (const char* reason = gpuTestSkipReason()) {
    GTEST_SKIP() << reason;
  }

  const auto att0 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::Sampled);
  const auto att1 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::InputAttachment);
  const auto att2 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::InputAttachment);
  const auto att3 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::InputAttachment);
  const auto fb = createFramebuffer({att0, att1, att2, att3});
  ASSERT_NE(fb, nullptr);

  const auto p0 = createPipeline(kWriteAttachments1And2, 4, "chain_sp0");
  ASSERT_NE(p0, nullptr);
  const auto p1 = createPipeline(kSwapInput1To3, 4, "chain_sp1");
  ASSERT_NE(p1, nullptr);
  const auto p2 = createPipeline(kSumInputs2And3, 4, "chain_sp2");
  ASSERT_NE(p2, nullptr);

  const RenderPassDesc renderPass{
      .colorAttachments = {{.loadAction = LoadAction::Clear, .storeAction = StoreAction::Store},
                           {.loadAction = LoadAction::Clear, .storeAction = StoreAction::DontCare},
                           {.loadAction = LoadAction::Clear, .storeAction = StoreAction::DontCare},
                           {.loadAction = LoadAction::Clear, .storeAction = StoreAction::DontCare}},
      .subpasses = std::vector<RenderPassDesc::SubpassDesc>{
          {.colorAttachmentMask = 0b0110, .inputAttachmentMask = 0},
          {.colorAttachmentMask = 0b1000, .inputAttachmentMask = 0b0010},
          {.colorAttachmentMask = 0b0001, .inputAttachmentMask = 0b1100}}};

  renderSubpasses(renderPass, fb, {p0, p1, p2});
  expectPixels(att0, 0xFF1E9614); // pack(20, 150, 30, 255)
}

TEST_F(SubpassesTest, FramebufferReusedAcrossSingleAndMultiSubpassPasses) {
  if (const char* reason = gpuTestSkipReason()) {
    GTEST_SKIP() << reason;
  }

  const auto att0 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::Sampled);
  const auto att1 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::InputAttachment);
  const auto att2 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::InputAttachment);
  const auto fb = createFramebuffer({att0, att1, att2});
  ASSERT_NE(fb, nullptr);

  const auto pSingle = createPipeline(kWriteRgb, 3, "single subpass");
  ASSERT_NE(pSingle, nullptr);
  const auto p0 = createPipeline(kWriteAttachments1And2, 3, "reuse_sp0");
  ASSERT_NE(p0, nullptr);
  const auto p1 = createPipeline(kSumInputs1And2, 3, "reuse_sp1");
  ASSERT_NE(p1, nullptr);

  const RenderPassDesc singlePass{
      .colorAttachments = {{.loadAction = LoadAction::Clear, .storeAction = StoreAction::Store},
                           {.loadAction = LoadAction::Clear, .storeAction = StoreAction::Store},
                           {.loadAction = LoadAction::Clear, .storeAction = StoreAction::Store}},
      .subpasses = {}};

  const RenderPassDesc multiPass{
      .colorAttachments = {{.loadAction = LoadAction::Clear, .storeAction = StoreAction::Store},
                           {.loadAction = LoadAction::Clear, .storeAction = StoreAction::DontCare},
                           {.loadAction = LoadAction::Clear, .storeAction = StoreAction::DontCare}},
      .subpasses = std::vector<RenderPassDesc::SubpassDesc>{
          {.colorAttachmentMask = 0b110, .inputAttachmentMask = 0},
          {.colorAttachmentMask = 0b001, .inputAttachmentMask = 0b110}}};

  // Single-pass render
  renderSubpasses(singlePass, fb, {pSingle});
  expectPixels(att0, kRed);

  // Multi-pass render
  renderSubpasses(multiPass, fb, {p0, p1});
  expectPixels(att0, kSumOfAttachments1And2);

  // Single-pass render again
  renderSubpasses(singlePass, fb, {pSingle});
  expectPixels(att0, kRed);
}

TEST_F(SubpassesTest, EndEncodingCompletesMultiSubpassRenderPass) {
  if (const char* reason = gpuTestSkipReason()) {
    GTEST_SKIP() << reason;
  }

  const auto att0 = createColorTexture(TextureDesc::TextureUsageBits::Attachment);
  const auto att1 = createColorTexture(TextureDesc::TextureUsageBits::Attachment);
  const auto fb = createFramebuffer({att0, att1});
  ASSERT_NE(fb, nullptr);
  const auto pipeline = createPipeline(kWriteRed, 2, "subpass 0");
  ASSERT_NE(pipeline, nullptr);

  const RenderPassDesc renderPass{
      .colorAttachments = {{.loadAction = LoadAction::Clear,
                            .storeAction = StoreAction::Store,
                            .clearColor = {0.0f, 0.0f, 0.0f, 1.0f}},
                           {.loadAction = LoadAction::Clear,
                            .storeAction = StoreAction::Store,
                            .clearColor = {0.0f, 0.0f, 1.0f, 1.0f}}},
      .subpasses = {{.colorAttachmentMask = 0b01}, {.colorAttachmentMask = 0b10}},
  };

  Result ret;
  const auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  const auto encoder = cmdBuf->createRenderCommandEncoder(renderPass, fb, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(encoder, nullptr);
  encoder->bindRenderPipelineState(pipeline);
  encoder->draw(3);
  // No nextSubpass(): endEncoding() still ends the render pass in its last subpass. Debug builds
  // report the missing call.
  encoder->endEncoding();
  cmdQueue_->submit(*cmdBuf);
  cmdBuf->waitUntilCompleted();

  expectPixels(att0, kRed);
  expectPixels(att1, kBlue);
}

TEST_F(SubpassesTest, BindGroupsPersistAcrossSubpasses) {
  if (const char* reason = gpuTestSkipReason()) {
    GTEST_SKIP() << reason;
  }

  // Tests how the Vulkan backend keeps the descriptor sets of bind groups across subpasses
  if (iglDev_->getBackendType() != BackendType::Vulkan) {
    GTEST_SKIP() << "Vulkan only";
  }

  const auto att0 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::Sampled);
  const auto att1 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::Sampled);
  const auto att2 = createColorTexture(TextureDesc::TextureUsageBits::Attachment |
                                       TextureDesc::TextureUsageBits::Sampled);
  const auto fb = createFramebuffer({att0, att1, att2});
  ASSERT_NE(fb, nullptr);

  // Create texture with pixels (50, 0, 0)
  TextureDesc texDesc = TextureDesc::new2D(
      TextureFormat::RGBA_UNorm8, kSize, kSize, TextureDesc::TextureUsageBits::Sampled);
  Result ret;
  auto texResource = iglDev_->createTexture(texDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  const std::vector<uint32_t> texPixels(kSize * kSize, 0xFF000032); // pack(50, 0, 0, 255)
  ret = texResource->upload(texResource->getFullRange(0), texPixels.data());
  ASSERT_TRUE(ret.isOk()) << ret.message;

  // Create uniform buffer with color (0, 60, 0)
  const std::array<float, 4> bufferData = {0.0f, 60.0f / 255.0f, 0.0f, 1.0f};
  auto bufferResourceUnique =
      iglDev_->createBuffer(BufferDesc{.type = BufferDesc::BufferTypeBits::Uniform,
                                       .data = bufferData.data(),
                                       .length = sizeof(bufferData),
                                       .storage = ResourceStorage::Shared},
                            &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  std::shared_ptr<IBuffer> bufferResource(bufferResourceUnique.release());

  // Create sampler
  auto sampler =
      iglDev_->createSamplerState(SamplerStateDesc{.minFilter = SamplerMinMagFilter::Nearest,
                                                   .magFilter = SamplerMinMagFilter::Nearest},
                                  &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;

  // Create bind groups
  auto textureGroup = iglDev_->createBindGroup(BindGroupTextureDesc{.textures = {texResource},
                                                                    .samplers = {sampler},
                                                                    .debugName = "textureGroup"},
                                               nullptr,
                                               &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;

  auto bufferGroup = iglDev_->createBindGroup(
      BindGroupBufferDesc{
          .buffers = {bufferResource}, .offset = {0}, .size = {16}, .debugName = "bufferGroup"},
      &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;

  // One pipeline serves both subpasses because Vulkan discards the writes to the attachments that
  // are outside a subpass's color mask. Other backends need a pipeline per subpass.
  const char* fs = R"(#version 460
layout(set = 0, binding = 0) uniform sampler2D uTex;
layout(std140, set = 1, binding = 0) uniform UniformBlock {
  vec4 color;
} ub;
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
layout(location = 2) out vec4 out2;
void main() {
  vec4 c = texture(uTex, vec2(0.5)) + ub.color;
  out0 = c;
  out1 = c;
  out2 = c;
})";

  auto pipeline = createPipeline(FragmentShader{.vulkan = fs}, 3, "bind groups");
  ASSERT_NE(pipeline, nullptr);

  const RenderPassDesc renderPass{
      .colorAttachments = {{.loadAction = LoadAction::Clear, .storeAction = StoreAction::Store},
                           {.loadAction = LoadAction::Clear, .storeAction = StoreAction::Store},
                           {.loadAction = LoadAction::Clear, .storeAction = StoreAction::Store}},
      .subpasses = std::vector<RenderPassDesc::SubpassDesc>{
          {.colorAttachmentMask = 0b110, .inputAttachmentMask = 0},
          {.colorAttachmentMask = 0b001, .inputAttachmentMask = 0}}};

  const auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk());
  auto encoder = cmdBuf->createRenderCommandEncoder(renderPass, fb, &ret);
  ASSERT_TRUE(ret.isOk());
  ASSERT_NE(encoder, nullptr);

  encoder->bindRenderPipelineState(pipeline);
  encoder->bindBindGroup(textureGroup);
  encoder->bindBindGroup(bufferGroup);
  encoder->draw(3); // subpass 0: writes att1, att2
  encoder->nextSubpass();
  encoder->draw(3); // subpass 1: writes att0 (groups persist, no re-bind needed)
  encoder->endEncoding();

  cmdQueue_->submit(*cmdBuf);
  cmdBuf->waitUntilCompleted();

  const uint32_t expected = 0xFF003C32; // pack(50, 60, 0, 255)
  expectPixels(att0, expected);
  expectPixels(att1, expected);
  expectPixels(att2, expected);
}

// Writes blue to color attachment 0 and green to color attachment 1
constexpr FragmentShader kWriteBlueGreen = {
    .vulkan = R"(#version 460
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
void main() {
  out0 = vec4(0.0, 0.0, 1.0, 1.0);
  out1 = vec4(0.0, 1.0, 0.0, 1.0);
})",
    .opengl = R"(#version 300 es
precision highp float;
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
void main() {
  out0 = vec4(0.0, 0.0, 1.0, 1.0);
  out1 = vec4(0.0, 1.0, 0.0, 1.0);
})",
};

// Writes red to color attachment 0 and yellow to color attachment 1
constexpr FragmentShader kWriteRedYellow = {
    .vulkan = R"(#version 460
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
void main() {
  out0 = vec4(1.0, 0.0, 0.0, 1.0);
  out1 = vec4(1.0, 1.0, 0.0, 1.0);
})",
    .opengl = R"(#version 300 es
precision highp float;
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
void main() {
  out0 = vec4(1.0, 0.0, 0.0, 1.0);
  out1 = vec4(1.0, 1.0, 0.0, 1.0);
})",
};

// Writes red (1,0,0,1) to color attachment 0 and green (0,1,0,1) to color attachment 1
constexpr FragmentShader kWriteRedGreen = {
    .vulkan = R"(#version 460
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
void main() {
  out0 = vec4(1.0, 0.0, 0.0, 1.0);
  out1 = vec4(0.0, 1.0, 0.0, 1.0);
})",
    .opengl = R"(#version 300 es
precision highp float;
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
void main() {
  out0 = vec4(1.0, 0.0, 0.0, 1.0);
  out1 = vec4(0.0, 1.0, 0.0, 1.0);
})",
};

// Writes dark red (64/255, 0, 0, 1) to color attachment 0 and blue (0, 0, 1, 1) to color
// attachment 1
constexpr FragmentShader kBlendDarkRedWriteBlue = {
    .vulkan = R"(#version 460
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
void main() {
  out0 = vec4(64.0 / 255.0, 0.0, 0.0, 1.0);
  out1 = vec4(0.0, 0.0, 1.0, 1.0);
})",
    .metal = R"(
struct FragmentOut {
  float4 out0 [[color(0)]];
  float4 out1 [[color(1)]];
};

fragment FragmentOut fragmentMain() {
  FragmentOut out;
  out.out0 = float4(64.0 / 255.0, 0.0, 0.0, 1.0);
  out.out1 = float4(0.0, 0.0, 1.0, 1.0);
  return out;
}
)",
    .opengl = R"(#version 300 es
precision highp float;
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
void main() {
  out0 = vec4(64.0 / 255.0, 0.0, 0.0, 1.0);
  out1 = vec4(0.0, 0.0, 1.0, 1.0);
})",
};

// Writes red (1, 0, 0, 0) to color attachment 1 only
constexpr FragmentShader kAddRedToAttachment1 = {
    .vulkan = R"(#version 460
layout(location = 1) out vec4 out1;
void main() {
  out1 = vec4(1.0, 0.0, 0.0, 0.0);
})",
    .metal = R"(
struct FragmentOut {
  float4 out1 [[color(1)]];
};

fragment FragmentOut fragmentMain() {
  FragmentOut out;
  out.out1 = float4(1.0, 0.0, 0.0, 0.0);
  return out;
}
)",
    .opengl = R"(#version 300 es
precision highp float;
layout(location = 1) out vec4 out1;
void main() {
  out1 = vec4(1.0, 0.0, 0.0, 0.0);
})",
};

constexpr uint32_t kGreen = 0xFF00FF00; // pack(0, 255, 0, 255)

TEST_F(SubpassesTest, SubpassesWriteOnlyTheirColorAttachments) {
  if (const char* reason = gpuTestSkipReason()) {
    GTEST_SKIP() << reason;
  }
  // Metal does not mask the writes to color attachments outside colorAttachmentMask
  if (iglDev_->getBackendType() == BackendType::Metal) {
    GTEST_SKIP() << "Metal does not mask writes";
  }

  const auto att0 = createColorTexture(TextureDesc::TextureUsageBits::Attachment);
  const auto att1 = createColorTexture(TextureDesc::TextureUsageBits::Attachment);
  const auto fb = createFramebuffer({att0, att1});
  ASSERT_NE(fb, nullptr);
  const auto p0 = createPipeline(kWriteBlueGreen, 2, "subpass 0");
  ASSERT_NE(p0, nullptr);
  const auto p1 = createPipeline(kWriteRedYellow, 2, "subpass 1");
  ASSERT_NE(p1, nullptr);

  // Both pipelines write both attachments: subpass 0 keeps only the write to attachment 1, and
  // subpass 1 only the write to attachment 0
  const RenderPassDesc renderPass =
      makeRenderPass(2, {{.colorAttachmentMask = 0b10}, {.colorAttachmentMask = 0b01}});
  renderSubpasses(renderPass, fb, {p0, p1});
  expectPixels(att0, kRed);
  expectPixels(att1, 0xFF00FF00); // pack(0, 255, 0, 255)
}

TEST_F(SubpassesTest, MasksFollowNextSubpassWithoutPipelineRebind) {
  if (const char* reason = gpuTestSkipReason()) {
    GTEST_SKIP() << reason;
  }
  // Metal does not mask writes to color attachments outside colorAttachmentMask
  if (iglDev_->getBackendType() == BackendType::Metal) {
    GTEST_SKIP() << "Metal does not mask writes";
  }

  const auto att0 = createColorTexture(TextureDesc::TextureUsageBits::Attachment);
  const auto att1 = createColorTexture(TextureDesc::TextureUsageBits::Attachment);
  const auto fb = createFramebuffer({att0, att1});
  ASSERT_NE(fb, nullptr);

  const auto pipeline = createPipeline(kWriteRedGreen, 2, "both subpasses");
  ASSERT_NE(pipeline, nullptr);

  const RenderPassDesc renderPass =
      makeRenderPass(2, {{.colorAttachmentMask = 0b10}, {.colorAttachmentMask = 0b01}});

  Result ret;
  const auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  const auto encoder = cmdBuf->createRenderCommandEncoder(renderPass, fb, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(encoder, nullptr);

  encoder->bindRenderPipelineState(pipeline);
  encoder->draw(3); // subpass 0: colorAttachmentMask = 0b10, only writes attachment 1
  encoder->nextSubpass();
  encoder->bindScissorRect({.x = 0, .y = 0, .width = kSize / 2, .height = kSize});
  encoder->draw(3); // subpass 1: colorAttachmentMask = 0b01, only writes attachment 0
  encoder->endEncoding();
  cmdQueue_->submit(*cmdBuf);
  cmdBuf->waitUntilCompleted();

  // Attachment 1 should be entirely green
  expectPixels(att1, kGreen);

  // Attachment 0: pixels with x < kSize/2 should be red, x >= kSize/2 should be (0,0,0,0)
  const auto att0Pixels = readPixels(att0);
  for (size_t y = 0; y < kSize; ++y) {
    for (size_t x = 0; x < kSize; ++x) {
      const size_t index = y * kSize + x;
      const uint32_t expectedPixel = x < kSize / 2 ? kRed : 0x00000000;
      EXPECT_EQ(att0Pixels[index], expectedPixel) << "at (" << x << ", " << y << ")";
    }
  }
}

TEST_F(SubpassesTest, SubpassesBlendPerAttachment) {
  if (const char* reason = gpuTestSkipReason()) {
    GTEST_SKIP() << reason;
  }

  const auto att0 = createColorTexture(TextureDesc::TextureUsageBits::Attachment);
  const auto att1 = createColorTexture(TextureDesc::TextureUsageBits::Attachment);
  const auto fb = createFramebuffer({att0, att1});
  ASSERT_NE(fb, nullptr);

  const auto p0 = createPipeline(kBlendDarkRedWriteBlue, 2, "blend attachment 0", 0b01);
  ASSERT_NE(p0, nullptr);
  const auto p1 = createPipeline(kAddRedToAttachment1, 2, "blend attachment 1", 0b10);
  ASSERT_NE(p1, nullptr);

  RenderPassDesc renderPass =
      makeRenderPass(2, {{.colorAttachmentMask = 0b11}, {.colorAttachmentMask = 0b10}});
  renderPass.colorAttachments[0].clearColor = {0.0f, 128.0f / 255.0f, 0.0f, 0.0f};

  renderSubpasses(renderPass, fb, {p0, p1});

  // Attachment 0: clear color (0, 128, 0, 0) + (64, 0, 0, 255) blended = (64, 128, 0, 255)
  expectPixels(att0, 0xFF008040);
  // Attachment 1: blue (0, 0, 255, 255) + red (255, 0, 0, 255) blended = (255, 0, 255, 255)
  expectPixels(att1, 0xFFFF00FF);
}

} // namespace igl::tests
