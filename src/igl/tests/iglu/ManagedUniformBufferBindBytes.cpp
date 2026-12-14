/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Device-free (RecordingDevice), so iglHostTests runs these on every host.

#include <gtest/gtest.h>

#include "RecordingDevice.h"

#include <IGLU/managedUniformBuffer/ManagedUniformBuffer.h>

namespace igl::tests {

TEST(ManagedUniformBufferBindBytesTest, UsesBindBytesWhenTheDeviceSupportsTheSize) {
  RecordingDevice device;
  device.reportsBindBytes = true;
  device.maxBindBytesBytes = 4096;
  iglu::ManagedUniformBuffer buffer(device, {.index = 0, .length = 20});

  // bindBytes() takes the CPU copy, so no buffer is created to upload into.
  EXPECT_EQ(device.createBufferCount, 0u);
  // The copy is rounded up to 16 bytes and zero-filled past the requested length.
  ASSERT_NE(buffer.getData(), nullptr);
  const auto* bytes = static_cast<const uint8_t*>(buffer.getData());
  for (size_t i = 0; i < 32; ++i) {
    EXPECT_EQ(bytes[i], 0u) << i;
  }
}

TEST(ManagedUniformBufferBindBytesTest, CreatesABufferWhenTooLargeForBindBytes) {
  RecordingDevice device;
  device.reportsBindBytes = true;
  device.maxBindBytesBytes = 16;
  const iglu::ManagedUniformBuffer buffer(device, {.index = 0, .length = 32});

  EXPECT_EQ(device.createBufferCount, 1u);
  EXPECT_EQ(device.recordedType, BufferDesc::BufferTypeBits::Uniform);
}

TEST(ManagedUniformBufferBindBytesTest, ComparesTheRoundedSizeWithTheBindBytesLimit) {
  RecordingDevice device;
  device.reportsBindBytes = true;
  device.maxBindBytesBytes = 20;
  const iglu::ManagedUniformBuffer buffer(device, {.index = 0, .length = 20});

  EXPECT_EQ(device.createBufferCount, 1u);
}

TEST(ManagedUniformBufferBindBytesTest, CreatesABufferWithoutTheBindBytesFeature) {
  RecordingDevice device;
  device.maxBindBytesBytes = 4096;
  const iglu::ManagedUniformBuffer buffer(device, {.index = 0, .length = 16});

  EXPECT_EQ(device.createBufferCount, 1u);
}

TEST(ManagedUniformBufferBindBytesTest, CreatesABufferWithoutABindBytesLimit) {
  RecordingDevice device;
  device.reportsBindBytes = true;
  const iglu::ManagedUniformBuffer buffer(device, {.index = 0, .length = 16});

  EXPECT_EQ(device.createBufferCount, 1u);
}

namespace {

// Shader reflection for the bind tests: a name resolves to the location a linked
// program would assign it, so a stale cached handle (old name) would select the old
// location or miss entirely.
class RecordingComputePipeline final : public IComputePipelineState {
 public:
  std::shared_ptr<IComputePipelineReflection> computePipelineReflection() override {
    return nullptr;
  }
  [[nodiscard]] int getIndexByName(const NameHandle& name) const override {
    if (name.toString() == "before") {
      return 10;
    }
    if (name.toString() == "after") {
      return 20;
    }
    return -1;
  }
};

class RecordingComputeEncoder final : public IComputeCommandEncoder {
 public:
  struct BoundUniform {
    std::string name;
    int location;
  };
  std::vector<BoundUniform> boundUniforms;

  void bindUniform(const UniformDesc& uniformDesc, const void* /*data*/) override {
    boundUniforms.push_back({uniformDesc.name, uniformDesc.location});
  }
  void bindTexture(uint32_t /*index*/, ITexture* /*texture*/) override {}
  void bindImageTexture(uint32_t /*index*/,
                        ITexture* /*texture*/,
                        TextureFormat /*format*/) override {}
  void bindSamplerState(uint32_t /*index*/, ISamplerState* /*samplerState*/) override {}
  void bindBuffer(uint32_t /*index*/,
                  IBuffer* /*buffer*/,
                  size_t /*offset*/,
                  size_t /*bufferSize*/) override {}
  void bindBytes(uint32_t /*index*/, const void* /*data*/, size_t /*length*/) override {}
  void bindPushConstants(const void* /*data*/, size_t /*length*/, size_t /*offset*/) override {}
  void bindComputePipelineState(
      const std::shared_ptr<IComputePipelineState>& /*pipelineState*/) override {}
  void dispatchThreadGroups(const Dimensions& /*threadgroupCount*/,
                            const Dimensions& /*threadgroupSize*/,
                            const Dependencies& /*dependencies*/) override {}
  void dispatchThreadGroupsIndirect(IBuffer& /*indirectBuffer*/,
                                    size_t /*indirectBufferOffset*/,
                                    const Dimensions& /*threadgroupSize*/,
                                    const Dependencies& /*dependencies*/) override {}
  void endEncoding() override {}
  void pushDebugGroupLabel(const char* /*label*/, const Color& /*color*/) const override {}
  void insertDebugEventLabel(const char* /*label*/, const Color& /*color*/) const override {}
  void popDebugGroupLabel() const override {}
};

} // namespace

// These mutation tests are device-free so iglHostTests can run them in
// validation-disabled builds (IGL_DEBUG_ABORT_ENABLED=0), where the published
// string-free lookup resolved "kept" to the appended descriptor's slot and wrote
// to its offset. They must pass identically in every build.
TEST(ManagedUniformBufferBindBytesTest, SameSizeReplacementResolvesCurrentDescriptors) {
  RecordingDevice device;
  iglu::ManagedUniformBuffer buffer(device,
                                    {.index = 0,
                                     .length = 16,
                                     .uniforms = {{.name = "first",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0},
                                                  {.name = "erased",
                                                   .location = 1,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = sizeof(float),
                                                   .elementStride = 0},
                                                  {.name = "kept",
                                                   .location = 2,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 2 * sizeof(float),
                                                   .elementStride = 0}}});
  const float sentinel = -7.0f;
  static_cast<float*>(buffer.getData())[1] = sentinel;
  static_cast<float*>(buffer.getData())[2] = -9.0f;
  buffer.uniformInfo.uniforms.erase(buffer.uniformInfo.uniforms.begin() + 1);
  buffer.uniformInfo.uniforms.push_back({.name = "appended",
                                         .location = 1,
                                         .type = UniformType::Float,
                                         .numElements = 1,
                                         .offset = sizeof(float),
                                         .elementStride = 0});
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("kept")), 1);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("appended")), 2);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("erased")), -1);

  const float keptValue = 6.0f;
  EXPECT_TRUE(buffer.updateData(IGL_NAMEHANDLE("kept"), &keptValue, sizeof(float)));
  EXPECT_EQ(static_cast<float*>(buffer.getData())[2], keptValue);
  // The appended descriptor's slot keeps its sentinel: the write went to "kept",
  // not to the slot a stale lookup would have resolved.
  EXPECT_EQ(static_cast<float*>(buffer.getData())[1], sentinel);
}

TEST(ManagedUniformBufferBindBytesTest, SwappedDescriptorNamesResolveToTheirOwnSlots) {
  // Swapping two names of the same length is the sharpest same-size edit: each
  // name's CRC differs, so the stale slots must be detected and refreshed.
  RecordingDevice device;
  iglu::ManagedUniformBuffer buffer(device,
                                    {.index = 0,
                                     .length = 16,
                                     .uniforms = {{.name = "uniformA_param_P",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0},
                                                  {.name = "uniformF_param_A",
                                                   .location = 1,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = sizeof(float),
                                                   .elementStride = 0}}});
  buffer.uniformInfo.uniforms[0].name = "uniformF_param_A";
  buffer.uniformInfo.uniforms[1].name = "uniformA_param_P";
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("uniformA_param_P")), 1);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("uniformF_param_A")), 0);
  const float aValue = 3.0f;
  EXPECT_TRUE(buffer.updateData(IGL_NAMEHANDLE("uniformA_param_P"), &aValue, sizeof(float)));
  EXPECT_EQ(static_cast<float*>(buffer.getData())[1], aValue);
  const float fValue = 5.0f;
  EXPECT_TRUE(buffer.updateData(IGL_NAMEHANDLE("uniformF_param_A"), &fValue, sizeof(float)));
  EXPECT_EQ(static_cast<float*>(buffer.getData())[0], fValue);
}

TEST(ManagedUniformBufferBindBytesTest, RenameResolvesCurrentDescriptor) {
  RecordingDevice device;
  iglu::ManagedUniformBuffer buffer(device,
                                    {.index = 0,
                                     .length = 16,
                                     .uniforms = {{.name = "before",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0}}});
  buffer.uniformInfo.uniforms[0].name = "after";
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("after")), 0);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("before")), -1);
  const float value = 4.0f;
  EXPECT_TRUE(buffer.updateData(IGL_NAMEHANDLE("after"), &value, sizeof(float)));
  EXPECT_EQ(*static_cast<float*>(buffer.getData()), value);
}

TEST(ManagedUniformBufferBindBytesTest, ComputeBindRefreshesStaleHandlesAfterRename) {
  RecordingDevice device;
  device.backendType = BackendType::OpenGL;
  iglu::ManagedUniformBuffer buffer(device,
                                    {.index = 0,
                                     .length = 16,
                                     .uniforms = {{.name = "before",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0}}});
  // Same-size rename after construction: bind must pair the current descriptor with
  // its own handle, so the pipeline resolves "after" (location 20), not the stale
  // "before" handle (location 10).
  buffer.uniformInfo.uniforms[0].name = "after";
  RecordingComputePipeline pipeline;
  RecordingComputeEncoder encoder;
  buffer.bind(device, pipeline, encoder);
  ASSERT_EQ(encoder.boundUniforms.size(), 1u);
  EXPECT_EQ(encoder.boundUniforms[0].name, "after");
  EXPECT_EQ(encoder.boundUniforms[0].location, 20);
}

} // namespace igl::tests
