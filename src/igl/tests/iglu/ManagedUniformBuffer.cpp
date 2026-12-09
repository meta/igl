/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <IGLU/managedUniformBuffer/ManagedUniformBuffer.h>

#include "../util/Common.h"
#include "RecordingDevice.h"

namespace igl::tests {

//
// ManagedUniformBufferTest
//
// Test fixture for all the tests in this file. Takes care of common
// initialization and allocating of common resources.
//
class ManagedUniformBufferTest : public ::testing::Test {
 public:
  ManagedUniformBufferTest() = default;

  // Set up common resources. This will create a device and a command queue
  void SetUp() override {
    // Turn off debug break so unit tests can run
    setDebugBreakEnabled(false);

    util::createDeviceAndQueue(iglDev_, cmdQueue_);
  }

  void TearDown() override {}

  // Member variables
 protected:
  std::shared_ptr<IDevice> iglDev_;
  std::shared_ptr<ICommandQueue> cmdQueue_;
};

TEST_F(ManagedUniformBufferTest, Construction) {
  iglu::ManagedUniformBuffer buffer(*iglDev_, {.index = 0, .length = 10});
  EXPECT_TRUE(buffer.getData() != nullptr);
}

TEST_F(ManagedUniformBufferTest, ConstructionWithBlockName) {
  // When a block name is supplied, the uniforms are backed by an interface block. Construction must
  // succeed on every backend and expose writable data; on OpenGL it also allocates a uniform-block
  // buffer used by the native-UBO bind path (GLSL ES 3.x).
  iglu::ManagedUniformBuffer buffer(*iglDev_,
                                    {.index = 12,
                                     .length = 16,
                                     .uniforms = {{.name = "params.color",
                                                   .location = 0,
                                                   .type = UniformType::Float4,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0}},
                                     .blockName = "params"});
  EXPECT_TRUE(buffer.result.isOk());
  EXPECT_TRUE(buffer.getData() != nullptr);
  EXPECT_EQ(buffer.uniformInfo.blockName, "params");
}

TEST_F(ManagedUniformBufferTest, RequestsAPlainUniformBuffer) {
  RecordingDevice device;
  const iglu::ManagedUniformBuffer buffer(device, {.index = 0, .length = 256});

  ASSERT_EQ(device.createBufferCount, 1u);
  // BufferAPIHintBits::NoCopy and BufferTypeBits::Command are both bit 5, so an API hint ORed into
  // desc.type lands in the type mask: it is dropped as a hint and misreports the uniforms as a
  // command buffer (Uniform|Command == 0x24).
  EXPECT_EQ(device.recordedType, BufferDesc::BufferTypeBits::Uniform);
  // NoCopy would alias the allocation this object frees in its destructor; see the comment in
  // ManagedUniformBuffer's constructor.
  EXPECT_EQ(device.recordedHint & BufferDesc::BufferAPIHintBits::NoCopy, 0);
}

TEST_F(ManagedUniformBufferTest, RequestsARingBufferWhenTheDeviceReportsOne) {
  RecordingDevice device;
  device.reportsBufferRing = true;
  const iglu::ManagedUniformBuffer buffer(device, {.index = 0, .length = 256});

  ASSERT_EQ(device.createBufferCount, 1u);
  EXPECT_NE(device.recordedHint & BufferDesc::BufferAPIHintBits::Ring, 0);
  EXPECT_EQ(device.recordedType, BufferDesc::BufferTypeBits::Uniform);
}

TEST_F(ManagedUniformBufferTest, AsksForNoRingBufferWithoutTheCapability) {
  RecordingDevice device;
  ASSERT_FALSE(device.hasFeature(DeviceFeatures::BufferRing));
  const iglu::ManagedUniformBuffer buffer(device, {.index = 0, .length = 256});

  // A device that does not implement the hint keeps the single-slot descriptor it got before.
  ASSERT_EQ(device.createBufferCount, 1u);
  EXPECT_EQ(device.recordedHint & BufferDesc::BufferAPIHintBits::Ring, 0);
  EXPECT_EQ(device.recordedType, BufferDesc::BufferTypeBits::Uniform);
}

TEST_F(ManagedUniformBufferTest, UpdateData) {
  // Using LUT to update data
  {
    iglu::ManagedUniformBuffer buffer(*iglDev_,
                                      {.index = 0,
                                       .length = 10,
                                       .uniforms = {{.name = "myUniform",
                                                     .location = 0,
                                                     .type = UniformType::Float,
                                                     .numElements = 1,
                                                     .offset = 0,
                                                     .elementStride = 0}}});
    float data = 1000.0f;

    buffer.buildUniformLUT();
    buffer.updateData(IGL_NAMEHANDLE("myUniform"), &data, sizeof(float));
    EXPECT_TRUE(*static_cast<float*>(buffer.getData()) == data);
  }

  // Without an explicit buildUniformLUT() call: the constructor already built the LUT, so the
  // same lookup must succeed with no extra setup.
  {
    iglu::ManagedUniformBuffer buffer(*iglDev_,
                                      {.index = 0,
                                       .length = 10,
                                       .uniforms = {{.name = "myUniform",
                                                     .location = 0,
                                                     .type = UniformType::Float,
                                                     .numElements = 1,
                                                     .offset = 0,
                                                     .elementStride = 0}}});
    float data = 1000.0f;

    buffer.updateData(IGL_NAMEHANDLE("myUniform"), &data, sizeof(float));
    EXPECT_TRUE(*static_cast<float*>(buffer.getData()) == data);
  }

  // Capped data size
  {
    iglu::ManagedUniformBuffer buffer(*iglDev_,
                                      {.index = 0,
                                       .length = 10,
                                       .uniforms = {{.name = "myUniform",
                                                     .location = 0,
                                                     .type = UniformType::Float,
                                                     .numElements = 1,
                                                     .offset = 0,
                                                     .elementStride = 0}}});
    float data[2] = {1000.0f, 1.0f};
    const float sentinel = -7.0f;
    static_cast<float*>(buffer.getData())[1] = sentinel;

    buffer.updateData(IGL_NAMEHANDLE("myUniform"), &data, 2 * sizeof(float));
    EXPECT_TRUE(*static_cast<float*>(buffer.getData()) == data[0]);
    // The oversized write is capped at the uniform's size, so the next float is untouched.
    EXPECT_EQ(static_cast<float*>(buffer.getData())[1], sentinel);
  }

  // Wrong index
  {
    iglu::ManagedUniformBuffer buffer(*iglDev_,
                                      {.index = 0,
                                       .length = 10,
                                       .uniforms = {{.name = "nonExistingUniform",
                                                     .location = -1,
                                                     .type = UniformType::Float,
                                                     .numElements = 1,
                                                     .offset = 0,
                                                     .elementStride = 0}}});
    float data = 1000.0f;

    EXPECT_FALSE(buffer.updateData(IGL_NAMEHANDLE("myUniform"), &data, sizeof(float)));
  }
}

TEST_F(ManagedUniformBufferTest, GetUniformDataSize) {
  iglu::ManagedUniformBuffer buffer(*iglDev_,
                                    {.index = 0,
                                     .length = 10,
                                     .uniforms = {{.name = "myUniform",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0}}});
  EXPECT_EQ(buffer.getUniformDataSize(IGL_NAMEHANDLE("myUniform")), sizeof(float));
  EXPECT_EQ(buffer.getUniformDataSize(IGL_NAMEHANDLE("nonExistingUniform")), 0);
}

TEST_F(ManagedUniformBufferTest, GetUniformType) {
  iglu::ManagedUniformBuffer buffer(*iglDev_,
                                    {.index = 0,
                                     .length = 64,
                                     .uniforms = {{.name = "floatUniform",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0},
                                                  {.name = "int3Uniform",
                                                   .location = 1,
                                                   .type = UniformType::Int3,
                                                   .numElements = 1,
                                                   .offset = sizeof(float),
                                                   .elementStride = 0}}});
  EXPECT_EQ(buffer.getUniformType(IGL_NAMEHANDLE("floatUniform")), UniformType::Float);
  EXPECT_EQ(buffer.getUniformType(IGL_NAMEHANDLE("int3Uniform")), UniformType::Int3);
  EXPECT_EQ(buffer.getUniformType(IGL_NAMEHANDLE("nonExistingUniform")), UniformType::Invalid);
}

// @fb-only
TEST_F(ManagedUniformBufferTest, GetIndexWithoutExplicitLUTBuild) {
  // Without calling buildUniformLUT(), getIndex() still resolves every name: the constructor
  // always builds the lookup table, even for a two-uniform buffer.
  iglu::ManagedUniformBuffer buffer(*iglDev_,
                                    {.index = 0,
                                     .length = 64,
                                     .uniforms = {{.name = "first",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0},
                                                  {.name = "second",
                                                   .location = 1,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = sizeof(float),
                                                   .elementStride = 0}}});
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("first")), 0);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("second")), 1);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("missing")), -1);
}

TEST_F(ManagedUniformBufferTest, GetIndexWithLUT) {
  // An explicit buildUniformLUT() call is idempotent: getIndex() returns the same indices
  // before and after it.
  iglu::ManagedUniformBuffer buffer(*iglDev_,
                                    {.index = 0,
                                     .length = 64,
                                     .uniforms = {{.name = "first",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0},
                                                  {.name = "second",
                                                   .location = 1,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = sizeof(float),
                                                   .elementStride = 0}}});
  buffer.buildUniformLUT();
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("first")), 0);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("second")), 1);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("missing")), -1);
}

TEST_F(ManagedUniformBufferTest, LargeUniformListAutoBuildsLUTForSizeTypeAndIndex) {
  std::vector<UniformDesc> uniforms;
  uniforms.reserve(12);
  for (int i = 0; i < 12; ++i) {
    uniforms.push_back({.name = "param_" + std::to_string(i),
                        .location = i,
                        .type = (i % 2 == 0) ? UniformType::Float : UniformType::Float4,
                        .numElements = 1,
                        .offset = static_cast<size_t>(i) * 16,
                        .elementStride = 0});
  }
  const iglu::ManagedUniformBufferInfo info{
      .index = 0,
      .length = 256,
      .uniforms = uniforms,
  };
  iglu::ManagedUniformBuffer buffer(*iglDev_, info);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("param_0")), 0);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("param_11")), 11);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("missing")), -1);
  EXPECT_EQ(buffer.getUniformDataSize(IGL_NAMEHANDLE("param_0")), sizeof(float));
  EXPECT_EQ(buffer.getUniformDataSize(IGL_NAMEHANDLE("param_11")), 4 * sizeof(float));
  EXPECT_EQ(buffer.getUniformDataSize(IGL_NAMEHANDLE("missing")), 0u);
  EXPECT_EQ(buffer.getUniformType(IGL_NAMEHANDLE("param_0")), UniformType::Float);
  EXPECT_EQ(buffer.getUniformType(IGL_NAMEHANDLE("param_11")), UniformType::Float4);
  EXPECT_EQ(buffer.getUniformType(IGL_NAMEHANDLE("missing")), UniformType::Invalid);
}

// @fb-only
// @fb-only
TEST_F(ManagedUniformBufferTest, GetIndexWithNameHandle) {
  iglu::ManagedUniformBuffer buffer(*iglDev_,
                                    {.index = 0,
                                     .length = 64,
                                     .uniforms = {{.name = "first",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0},
                                                  {.name = "second",
                                                   .location = 1,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = sizeof(float),
                                                   .elementStride = 0}}});
  // Compile-time handles (zero runtime CRC) and runtime handles must resolve identically.
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("first")), 0);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("second")), 1);
  EXPECT_EQ(buffer.getIndex(igl::genNameHandle(std::string("first"))), 0);
  const std::string runtimeName = "second";
  EXPECT_EQ(buffer.getIndex(igl::genNameHandle(runtimeName)), 1);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("missing")), -1);
  EXPECT_EQ(buffer.getIndex(igl::genNameHandle(std::string("missing"))), -1);
}

// @fb-only
TEST_F(ManagedUniformBufferTest, GetIndexWithPrefixedNameHandle) {
  // Handles are derived from the final, SPIRV-Cross-prefixed names: the prefixed name must
  // resolve and the unprefixed member name must not.
  const auto info = iglu::getSpirvCrossCompatibleManagedUniformBufferInfo(
      "params",
      {.index = 0,
       .length = 16,
       .uniforms = {{.name = "color",
                     .location = 0,
                     .type = UniformType::Float4,
                     .numElements = 1,
                     .offset = 0,
                     .elementStride = 0}}});
  iglu::ManagedUniformBuffer buffer(*iglDev_, info);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("params.color")), 0);
  EXPECT_EQ(buffer.getIndex(igl::genNameHandle(std::string("params.color"))), 0);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("color")), -1);
}

// @fb-only
TEST_F(ManagedUniformBufferTest, UpdateDataWithNameHandle) {
  iglu::ManagedUniformBuffer buffer(*iglDev_,
                                    {.index = 0,
                                     .length = 16,
                                     .uniforms = {{.name = "alpha",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0},
                                                  {.name = "beta",
                                                   .location = 1,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = sizeof(float),
                                                   .elementStride = 0}}});
  const float alphaValue = 42.0f;
  EXPECT_TRUE(buffer.updateData(IGL_NAMEHANDLE("alpha"), &alphaValue, sizeof(float)));
  EXPECT_EQ(static_cast<float*>(buffer.getData())[0], alphaValue);

  const float betaValue = 7.0f;
  EXPECT_TRUE(
      buffer.updateData(igl::genNameHandle(std::string("beta")), &betaValue, sizeof(float)));
  EXPECT_EQ(static_cast<float*>(buffer.getData())[1], betaValue);

  EXPECT_FALSE(buffer.updateData(IGL_NAMEHANDLE("missing"), &alphaValue, sizeof(float)));
  EXPECT_FALSE(
      buffer.updateData(igl::genNameHandle(std::string("missing")), &alphaValue, sizeof(float)));
}

// @fb-only
TEST_F(ManagedUniformBufferTest, GetUniformDataSizeAndTypeWithNameHandle) {
  iglu::ManagedUniformBuffer buffer(*iglDev_,
                                    {.index = 0,
                                     .length = 64,
                                     .uniforms = {{.name = "scalar",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0},
                                                  {.name = "vector",
                                                   .location = 1,
                                                   .type = UniformType::Float4,
                                                   .numElements = 1,
                                                   .offset = sizeof(float),
                                                   .elementStride = 0}}});
  EXPECT_EQ(buffer.getUniformDataSize(IGL_NAMEHANDLE("scalar")), sizeof(float));
  EXPECT_EQ(buffer.getUniformDataSize(IGL_NAMEHANDLE("vector")), 4 * sizeof(float));
  EXPECT_EQ(buffer.getUniformDataSize(igl::genNameHandle(std::string("vector"))),
            4 * sizeof(float));
  EXPECT_EQ(buffer.getUniformDataSize(IGL_NAMEHANDLE("missing")), 0u);
  EXPECT_EQ(buffer.getUniformDataSize(igl::genNameHandle(std::string("missing"))), 0u);

  EXPECT_EQ(buffer.getUniformType(IGL_NAMEHANDLE("scalar")), UniformType::Float);
  EXPECT_EQ(buffer.getUniformType(IGL_NAMEHANDLE("vector")), UniformType::Float4);
  EXPECT_EQ(buffer.getUniformType(igl::genNameHandle(std::string("scalar"))), UniformType::Float);
  EXPECT_EQ(buffer.getUniformType(IGL_NAMEHANDLE("missing")), UniformType::Invalid);
  EXPECT_EQ(buffer.getUniformType(igl::genNameHandle(std::string("missing"))),
            UniformType::Invalid);
}

// @fb-only
TEST_F(ManagedUniformBufferTest, SmallUniformCountUsesLUTWithoutExplicitBuild) {
  // A single-uniform buffer never gets an explicit buildUniformLUT() call here: every
  // NameHandle lookup below is served by the constructor-built lookup table. If the
  // constructor only built the table for large uniform counts, these lookups would miss.
  iglu::ManagedUniformBuffer buffer(*iglDev_,
                                    {.index = 0,
                                     .length = 16,
                                     .uniforms = {{.name = "only",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0}}});
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("only")), 0);
  EXPECT_EQ(buffer.getUniformDataSize(IGL_NAMEHANDLE("only")), sizeof(float));
  EXPECT_EQ(buffer.getUniformType(IGL_NAMEHANDLE("only")), UniformType::Float);
  const float value = 3.0f;
  EXPECT_TRUE(buffer.updateData(IGL_NAMEHANDLE("only"), &value, sizeof(float)));
  EXPECT_EQ(*static_cast<float*>(buffer.getData()), value);

  // A rename without an explicit rebuild is detected from the stale cached entry and
  // refreshed lazily: the new name resolves and the old name no longer does.
  buffer.uniformInfo.uniforms[0].name = "renamed";
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("renamed")), 0);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("only")), -1);
}

// @fb-only
TEST_F(ManagedUniformBufferTest, TransitionalConstCharWrappers) {
  iglu::ManagedUniformBuffer buffer(*iglDev_,
                                    {.index = 0,
                                     .length = 16,
                                     .uniforms = {{.name = "myUniform",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0}}});
  // The transitional const char* wrappers reject nullptr instead of dereferencing it.
  EXPECT_EQ(buffer.getIndex(nullptr), -1);
  EXPECT_EQ(buffer.getUniformDataSize(nullptr), 0u);
  EXPECT_EQ(buffer.getUniformType(nullptr), UniformType::Invalid);
  const float value = 1.0f;
  EXPECT_FALSE(buffer.updateData(nullptr, &value, sizeof(float)));

  // Valid C-string lookups keep working through the wrappers.
  EXPECT_EQ(buffer.getIndex("myUniform"), 0);
  EXPECT_EQ(buffer.getUniformDataSize("myUniform"), sizeof(float));
  EXPECT_EQ(buffer.getUniformType("myUniform"), UniformType::Float);
  const float sentinel = 2.0f;
  EXPECT_TRUE(buffer.updateData(IGL_NAMEHANDLE("myUniform"), &sentinel, sizeof(float)));
  EXPECT_EQ(*static_cast<float*>(buffer.getData()), sentinel);
  EXPECT_TRUE(buffer.updateData("myUniform", &value, sizeof(float)));
  EXPECT_EQ(*static_cast<float*>(buffer.getData()), value);
}

// @fb-only
TEST_F(ManagedUniformBufferTest, DuplicateUniformNameResolvesToFirst) {
  // Duplicate names keep the historical first-wins behavior: the second descriptor with the
  // same name is unreachable by name, and updates land on the first descriptor's offset.
  iglu::ManagedUniformBuffer buffer(*iglDev_,
                                    {.index = 0,
                                     .length = 16,
                                     .uniforms = {{.name = "dup",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0},
                                                  {.name = "dup",
                                                   .location = 1,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = sizeof(float),
                                                   .elementStride = 0}}});
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("dup")), 0);
  const float value = 9.0f;
  EXPECT_TRUE(buffer.updateData(IGL_NAMEHANDLE("dup"), &value, sizeof(float)));
  EXPECT_EQ(static_cast<float*>(buffer.getData())[0], value);
}

// @fb-only
TEST_F(ManagedUniformBufferTest, BuildUniformLUTRegeneratesHandlesAfterRename) {
  // uniformInfo is publicly mutable; an explicit rebuild must derive handles from the
  // current descriptors, not retain handles from the construction-time names.
  iglu::ManagedUniformBuffer buffer(*iglDev_,
                                    {.index = 0,
                                     .length = 16,
                                     .uniforms = {{.name = "before",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0}}});
  buffer.uniformInfo.uniforms[0].name = "after";
  buffer.buildUniformLUT();
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("after")), 0);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("before")), -1);
  const float value = 5.0f;
  EXPECT_TRUE(buffer.updateData(IGL_NAMEHANDLE("after"), &value, sizeof(float)));
  EXPECT_EQ(*static_cast<float*>(buffer.getData()), value);
}

// @fb-only
TEST_F(ManagedUniformBufferTest, DescriptorRemovalRebuildsLookupsLazily) {
  // Removing a descriptor without an explicit rebuild refreshes the lookup table on the
  // next lookup: the removed name misses on every API and the kept name still resolves,
  // instead of a stale cached index being dereferenced past the descriptor list.
  iglu::ManagedUniformBuffer buffer(*iglDev_,
                                    {.index = 0,
                                     .length = 16,
                                     .uniforms = {{.name = "kept",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0},
                                                  {.name = "removed",
                                                   .location = 1,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = sizeof(float),
                                                   .elementStride = 0}}});
  buffer.uniformInfo.uniforms.pop_back();
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("removed")), -1);
  EXPECT_EQ(buffer.getUniformDataSize(IGL_NAMEHANDLE("removed")), 0u);
  EXPECT_EQ(buffer.getUniformType(IGL_NAMEHANDLE("removed")), UniformType::Invalid);
  const float value = 1.0f;
  EXPECT_FALSE(buffer.updateData(IGL_NAMEHANDLE("removed"), &value, sizeof(float)));
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("kept")), 0);
}

// @fb-only
TEST_F(ManagedUniformBufferTest, AppendDescriptorThenLookupBeforeBind) {
  // Appending a descriptor and immediately looking it up (before any bind or explicit
  // rebuild) must resolve through the lazily refreshed table, including writes.
  iglu::ManagedUniformBuffer buffer(*iglDev_,
                                    {.index = 0,
                                     .length = 16,
                                     .uniforms = {{.name = "first",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0}}});
  buffer.uniformInfo.uniforms.push_back({.name = "added",
                                         .location = 1,
                                         .type = UniformType::Float,
                                         .numElements = 1,
                                         .offset = sizeof(float),
                                         .elementStride = 0});
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("added")), 1);
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("first")), 0);
  EXPECT_EQ(buffer.getUniformDataSize(IGL_NAMEHANDLE("added")), sizeof(float));
  const float value = 6.0f;
  EXPECT_TRUE(buffer.updateData(IGL_NAMEHANDLE("added"), &value, sizeof(float)));
  EXPECT_EQ(static_cast<float*>(buffer.getData())[1], value);
}

// @fb-only
TEST_F(ManagedUniformBufferTest, SameSizeReplacementRefreshesLookups) {
  // Erasing one descriptor and appending another keeps the count unchanged; lookups must
  // still resolve against the current descriptors, not the stale cached indices, so a
  // write to "kept" cannot land on the appended descriptor's offset.
  iglu::ManagedUniformBuffer buffer(*iglDev_,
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

  const float appendedValue = 9.0f;
  EXPECT_TRUE(buffer.updateData(IGL_NAMEHANDLE("appended"), &appendedValue, sizeof(float)));
  EXPECT_EQ(static_cast<float*>(buffer.getData())[1], appendedValue);
  EXPECT_EQ(static_cast<float*>(buffer.getData())[2], keptValue);
}

// @fb-only
TEST_F(ManagedUniformBufferTest, RenameAcrossCrcCollisionRefreshesBeforeLookup) {
  // "plumless" and "buckeroo" share CRC 0x4ddb0c25. Renaming the sole descriptor across
  // that collision must refresh the stale cached handle before the lookup compares keys,
  // instead of tripping the debug CRC collision check on a name no longer in the schema.
  iglu::ManagedUniformBuffer buffer(*iglDev_,
                                    {.index = 0,
                                     .length = 16,
                                     .uniforms = {{.name = "plumless",
                                                   .location = 0,
                                                   .type = UniformType::Float,
                                                   .numElements = 1,
                                                   .offset = 0,
                                                   .elementStride = 0}}});
  buffer.uniformInfo.uniforms[0].name = "buckeroo";
  EXPECT_EQ(buffer.getIndex(IGL_NAMEHANDLE("buckeroo")), 0);
  EXPECT_EQ(buffer.getIndex(igl::genNameHandle(std::string("buckeroo"))), 0);
  const float value = 4.0f;
  EXPECT_TRUE(buffer.updateData(IGL_NAMEHANDLE("buckeroo"), &value, sizeof(float)));
  EXPECT_EQ(*static_cast<float*>(buffer.getData()), value);
}

} // namespace igl::tests
