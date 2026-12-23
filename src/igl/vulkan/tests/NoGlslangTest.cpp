/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdarg>
#include <cstdint>
#include <memory>
#include <string>
#include <igl/Common.h>
#include <igl/ShaderCreator.h>
#include <igl/tests/util/device/vulkan/TestDevice.h>
#include <igl/vulkan/Device.h>

namespace igl::vulkan::tests {

namespace {

// A fragment shader "main" that writes vec4(1.0) to location 0.
constexpr std::array<uint32_t, 66> kFragmentSpirv = {
    0x07230203, 0x00010000, 0x00000000, 0x0000000b, 0x00000000, 0x00020011, 0x00000001, 0x0003000e,
    0x00000000, 0x00000001, 0x0006000f, 0x00000004, 0x00000001, 0x6e69616d, 0x00000000, 0x00000002,
    0x00030010, 0x00000001, 0x00000007, 0x00040047, 0x00000002, 0x0000001e, 0x00000000, 0x00020013,
    0x00000003, 0x00030021, 0x00000004, 0x00000003, 0x00030016, 0x00000005, 0x00000020, 0x00040017,
    0x00000006, 0x00000005, 0x00000004, 0x00040020, 0x00000007, 0x00000003, 0x00000006, 0x0004003b,
    0x00000007, 0x00000002, 0x00000003, 0x0004002b, 0x00000005, 0x00000008, 0x3f800000, 0x0007002c,
    0x00000006, 0x00000009, 0x00000008, 0x00000008, 0x00000008, 0x00000008, 0x00050036, 0x00000003,
    0x00000001, 0x00000000, 0x00000004, 0x000200f8, 0x0000000a, 0x0003003e, 0x00000002, 0x00000009,
    0x000100fd, 0x00010038,
};

constexpr const char* kFragmentGlsl = R"(#version 460
layout(location = 0) out vec4 outColor;
void main() {
  outColor = vec4(1.0);
}
)";

int& debugAbortCount() {
  static int count = 0;
  return count;
}

void countDebugAbort(const char* /*category*/,
                     const char* /*reason*/,
                     const char* /*file*/,
                     const char* /*func*/,
                     int /*line*/,
                     const char* /*format*/,
                     va_list /*ap*/) {
  ++debugAbortCount();
}

bool mentionsSpirv(const Result& result) {
  return result.message.find("SPIR-V") != std::string::npos;
}

} // namespace

class NoGlslangTest : public ::testing::Test {
 protected:
  void SetUp() override {
    previousListener_ = iglGetDebugAbortListener();
    previousDebugBreak_ = isDebugBreakEnabled();
    iglSetDebugAbortListener(countDebugAbort);
    setDebugBreakEnabled(false);

    device_ = igl::tests::util::device::vulkan::createTestDevice();
    ASSERT_NE(device_, nullptr);
    debugAbortCount() = 0;
  }

  void TearDown() override {
    device_.reset();
    setDebugBreakEnabled(previousDebugBreak_);
    iglSetDebugAbortListener(previousListener_);
  }

  std::unique_ptr<Device> device_;

 private:
  IGLErrorHandlerFunc previousListener_{nullptr};
  bool previousDebugBreak_{false};
};

TEST_F(NoGlslangTest, BinaryModuleLoads) {
  ASSERT_NE(device_, nullptr);
  Result ret;
  auto module = ShaderModuleCreator::fromBinaryInput(*device_,
                                                     kFragmentSpirv.data(),
                                                     sizeof(kFragmentSpirv),
                                                     {
                                                         .stage = ShaderStage::Fragment,
                                                         .entryPoint = "main",
                                                     },
                                                     "BinaryModuleLoads",
                                                     &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  EXPECT_NE(module, nullptr);
  EXPECT_EQ(debugAbortCount(), 0);
}

TEST_F(NoGlslangTest, BinaryLibraryLoads) {
  ASSERT_NE(device_, nullptr);
  Result ret;
  auto library = ShaderLibraryCreator::fromBinaryInput(*device_,
                                                       kFragmentSpirv.data(),
                                                       sizeof(kFragmentSpirv),
                                                       {{
                                                           .stage = ShaderStage::Fragment,
                                                           .entryPoint = "main",
                                                       }},
                                                       "BinaryLibraryLoads",
                                                       &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  EXPECT_NE(library, nullptr);
  EXPECT_EQ(debugAbortCount(), 0);
}

TEST_F(NoGlslangTest, SourceModuleIsUnsupported) {
  ASSERT_NE(device_, nullptr);
  Result ret;
  auto module = ShaderModuleCreator::fromStringInput(*device_,
                                                     kFragmentGlsl,
                                                     {
                                                         .stage = ShaderStage::Fragment,
                                                         .entryPoint = "main",
                                                     },
                                                     "SourceModuleIsUnsupported",
                                                     &ret);
  EXPECT_EQ(module, nullptr);
  EXPECT_EQ(ret.code, Result::Code::Unsupported);
  EXPECT_TRUE(mentionsSpirv(ret)) << ret.message;
  EXPECT_EQ(debugAbortCount(), 0);
}

TEST_F(NoGlslangTest, SourceLibraryWithOneEntryIsUnsupported) {
  ASSERT_NE(device_, nullptr);
  Result ret;
  auto library = ShaderLibraryCreator::fromStringInput(*device_,
                                                       kFragmentGlsl,
                                                       {{
                                                           .stage = ShaderStage::Fragment,
                                                           .entryPoint = "main",
                                                       }},
                                                       "SourceLibraryWithOneEntryIsUnsupported",
                                                       &ret);
  EXPECT_EQ(library, nullptr);
  EXPECT_EQ(ret.code, Result::Code::Unsupported);
  EXPECT_TRUE(mentionsSpirv(ret)) << ret.message;
  EXPECT_EQ(debugAbortCount(), 0);
}

TEST_F(NoGlslangTest, SourceLibraryWithVertexAndFragmentIsUnsupported) {
  ASSERT_NE(device_, nullptr);
  Result ret;
  auto library =
      ShaderLibraryCreator::fromStringInput(*device_,
                                            kFragmentGlsl,
                                            "vertexMain",
                                            "fragmentMain",
                                            "SourceLibraryWithVertexAndFragmentIsUnsupported",
                                            &ret);
  EXPECT_EQ(library, nullptr);
  EXPECT_EQ(ret.code, Result::Code::Unsupported);
  EXPECT_TRUE(mentionsSpirv(ret)) << ret.message;
  EXPECT_EQ(debugAbortCount(), 0);
}

} // namespace igl::vulkan::tests
