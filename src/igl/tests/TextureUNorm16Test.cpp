/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <igl/Device.h>
#include <igl/Texture.h>
#include <igl/tests/util/Common.h>
#include <igl/tests/util/TextureValidationHelpers.h>

namespace igl::tests {

namespace {
constexpr uint32_t kTexWidth = 2;
constexpr uint32_t kTexHeight = 2;

// Every sample has distinct high and low bytes, so a readback that drops, truncates or reorders
// bytes fails.
// clang-format off
// NOLINTBEGIN(clang-diagnostic-global-constructors)
const std::array<uint16_t, 4> kTextureDataR = {0x1234, 0x5678, 0x9abc, 0xdef0};
const std::array<glm::u16vec2, 4> kTextureDataRG = {
    glm::u16vec2(0x1234, 0x5678), glm::u16vec2(0x9abc, 0xdef0),
    glm::u16vec2(0x0f1e, 0x2d3c), glm::u16vec2(0x4b5a, 0x6978),
};
const std::array<glm::u16vec4, 4> kTextureDataRGBA = {
    glm::u16vec4(0x1234, 0x5678, 0x9abc, 0xdef0), glm::u16vec4(0x0f1e, 0x2d3c, 0x4b5a, 0x6978),
    glm::u16vec4(0x8796, 0xa5b4, 0xc3d2, 0xe1f0), glm::u16vec4(0x0102, 0x0304, 0x0506, 0x0708),
};
// NOLINTEND(clang-diagnostic-global-constructors)
// clang-format on
} // namespace

//
// TextureUNorm16Test
//
// Uploads 16-bit unsigned normalized textures and reads them back with
// copyBytesColorAttachment(), which must return the uploaded samples unchanged.
//
class TextureUNorm16Test : public ::testing::Test {
 public:
  void SetUp() override {
    setDebugBreakEnabled(false);

    util::createDeviceAndQueue(iglDev_, cmdQueue_);
    ASSERT_NE(iglDev_, nullptr);
    ASSERT_NE(cmdQueue_, nullptr);
  }

 protected:
  template<typename ColorType>
  void runUploadAndReadback(TextureFormat format, const ColorType* data) {
    if ((iglDev_->getTextureFormatCapabilities(format) &
         ICapabilities::TextureFormatCapabilityBits::Sampled) == 0) {
      GTEST_SKIP() << "Texture format is unsupported on this device";
    }

    Result ret;
    const TextureDesc texDesc =
        TextureDesc::new2D(format, kTexWidth, kTexHeight, TextureDesc::TextureUsageBits::Sampled);
    auto tex = iglDev_->createTexture(texDesc, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok) << ret.message;
    ASSERT_NE(tex, nullptr);

    const auto range = TextureRangeDesc::new2D(0, 0, kTexWidth, kTexHeight);
    ASSERT_TRUE(tex->upload(range, data).isOk());

    util::validateUploadedTextureRange(*iglDev_, *cmdQueue_, tex, range, data, "UNorm16 readback");
  }

  std::shared_ptr<IDevice> iglDev_;
  std::shared_ptr<ICommandQueue> cmdQueue_;
};

TEST_F(TextureUNorm16Test, UploadAndReadbackR16) {
  runUploadAndReadback(TextureFormat::R_UNorm16, kTextureDataR.data());
}

TEST_F(TextureUNorm16Test, UploadAndReadbackRG16) {
  runUploadAndReadback(TextureFormat::RG_UNorm16, kTextureDataRG.data());
}

TEST_F(TextureUNorm16Test, UploadAndReadbackRGBA16) {
  runUploadAndReadback(TextureFormat::RGBA_UNorm16, kTextureDataRGBA.data());
}

} // namespace igl::tests
