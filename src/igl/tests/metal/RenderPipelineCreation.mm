/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <igl/IGL.h>
#include <igl/metal/Device.h>
#import <igl/tests/data/ShaderData.h>
#import <igl/tests/util/Common.h>
#import <igl/tests/util/TestDevice.h>

namespace igl::tests {

//
// MetalRenderPipelineCreationTest
//
// This test covers creation of Metal render pipeline states.
// Tests various configurations including blending, null stages, and depth formats.
//
class MetalRenderPipelineCreationTest : public ::testing::Test {
 public:
  MetalRenderPipelineCreationTest() = default;

  void SetUp() override {
    setDebugBreakEnabled(false);
    util::createDeviceAndQueue(device_, cmdQueue_);
    ASSERT_NE(device_, nullptr);
  }

  void TearDown() override {}

 protected:
  std::shared_ptr<IDevice> device_;
  std::shared_ptr<ICommandQueue> cmdQueue_;
};

//
// CreateBasicPipeline
//
// Test creating a basic render pipeline with simple vertex and fragment shaders.
//
TEST_F(MetalRenderPipelineCreationTest, CreateBasicPipeline) {
  Result res;

  std::unique_ptr<IShaderStages> stages;
  util::createSimpleShaderStages(device_, stages);
  ASSERT_NE(stages, nullptr);

  const RenderPipelineDesc pipelineDesc{
      .shaderStages = std::move(stages),
      .targetDesc = {.colorAttachments = {{.textureFormat = TextureFormat::RGBA_UNorm8}}}};

  auto pipeline = device_->createRenderPipeline(pipelineDesc, &res);
  ASSERT_TRUE(res.isOk()) << res.message;
  ASSERT_NE(pipeline, nullptr);
}

//
// CreatePipelineWithBlending
//
// Test creating a render pipeline with alpha blending enabled.
//
TEST_F(MetalRenderPipelineCreationTest, CreatePipelineWithBlending) {
  Result res;

  std::unique_ptr<IShaderStages> stages;
  util::createSimpleShaderStages(device_, stages);
  ASSERT_NE(stages, nullptr);

  const RenderPipelineDesc pipelineDesc{
      .shaderStages = std::move(stages),
      .targetDesc = {.colorAttachments = {{.textureFormat = TextureFormat::RGBA_UNorm8,
                                           .blendEnabled = true,
                                           .srcRGBBlendFactor = BlendFactor::SrcAlpha,
                                           .srcAlphaBlendFactor = BlendFactor::One,
                                           .dstRGBBlendFactor = BlendFactor::OneMinusSrcAlpha,
                                           .dstAlphaBlendFactor = BlendFactor::Zero}}}};

  auto pipeline = device_->createRenderPipeline(pipelineDesc, &res);
  ASSERT_TRUE(res.isOk()) << res.message;
  ASSERT_NE(pipeline, nullptr);
}

//
// CreatePipelineNullStages
//
// Test that creating a pipeline with null shader stages returns an error.
//
TEST_F(MetalRenderPipelineCreationTest, CreatePipelineNullStages) {
  Result res;

  const RenderPipelineDesc pipelineDesc{
      .shaderStages = nullptr,
      .targetDesc = {.colorAttachments = {{.textureFormat = TextureFormat::RGBA_UNorm8}}}};

  auto pipeline = device_->createRenderPipeline(pipelineDesc, &res);
  ASSERT_FALSE(res.isOk());
}

//
// CreatePipelineWithDepthFormat
//
// Test creating a render pipeline with a depth attachment format.
//
TEST_F(MetalRenderPipelineCreationTest, CreatePipelineWithDepthFormat) {
  Result res;

  std::unique_ptr<IShaderStages> stages;
  util::createSimpleShaderStages(device_, stages);
  ASSERT_NE(stages, nullptr);

  const RenderPipelineDesc pipelineDesc{
      .shaderStages = std::move(stages),
      .targetDesc = {.colorAttachments = {{.textureFormat = TextureFormat::RGBA_UNorm8}},
                     .depthAttachmentFormat = TextureFormat::Z_UNorm32}};

  auto pipeline = device_->createRenderPipeline(pipelineDesc, &res);
  ASSERT_TRUE(res.isOk()) << res.message;
  ASSERT_NE(pipeline, nullptr);
}

//
// CreatePipelineWithAlphaToCoverage
//
// Test creating a render pipeline with alpha-to-coverage enabled.
// A2C is meaningful only when MSAA is active, so we set sampleCount = 4.
//
TEST_F(MetalRenderPipelineCreationTest, CreatePipelineWithAlphaToCoverage) {
  Result res;

  std::unique_ptr<IShaderStages> stages;
  util::createSimpleShaderStages(device_, stages);
  ASSERT_NE(stages, nullptr);

  const RenderPipelineDesc pipelineDesc{
      .shaderStages = std::move(stages),
      .targetDesc = {.colorAttachments = {{.textureFormat = TextureFormat::RGBA_UNorm8}}},
      .sampleCount = 4,
      .alphaToCoverageEnabled = true,
  };

  auto pipeline = device_->createRenderPipeline(pipelineDesc, &res);
  ASSERT_TRUE(res.isOk()) << res.message;
  ASSERT_NE(pipeline, nullptr);
}

//
// CreatePipelineAlphaToCoverageDefaultsOff
//
// Test that alpha-to-coverage is disabled by default and a pipeline created
// without explicitly enabling it still creates successfully.
//
TEST_F(MetalRenderPipelineCreationTest, CreatePipelineAlphaToCoverageDefaultsOff) {
  Result res;

  std::unique_ptr<IShaderStages> stages;
  util::createSimpleShaderStages(device_, stages);
  ASSERT_NE(stages, nullptr);

  const RenderPipelineDesc pipelineDesc{
      .shaderStages = std::move(stages),
      .targetDesc = {.colorAttachments = {{.textureFormat = TextureFormat::RGBA_UNorm8}}},
  };

  // The default value should be false; verify here so the default is locked down.
  ASSERT_FALSE(pipelineDesc.alphaToCoverageEnabled);

  auto pipeline = device_->createRenderPipeline(pipelineDesc, &res);
  ASSERT_TRUE(res.isOk()) << res.message;
  ASSERT_NE(pipeline, nullptr);
}

} // namespace igl::tests
