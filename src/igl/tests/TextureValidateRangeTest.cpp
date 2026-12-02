/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <memory>
#include <igl/CommandQueue.h>
#include <igl/Device.h>
#include <igl/Texture.h>
#include <igl/tests/util/Common.h>

namespace igl::tests {

class TextureValidateRangeTest : public ::testing::Test {
 public:
  void SetUp() override {
    setDebugBreakEnabled(false);

    util::createDeviceAndQueue(iglDev_, cmdQueue_);
    ASSERT_NE(iglDev_, nullptr);
    ASSERT_NE(cmdQueue_, nullptr);

    if (!iglDev_->hasFeature(DeviceFeatures::TextureNotPot)) {
      GTEST_SKIP() << "Non power-of-two textures not supported. Skipping.";
    }
  }

 protected:
  std::shared_ptr<IDevice> iglDev_;
  std::shared_ptr<ICommandQueue> cmdQueue_;
};

//
// Texture Validate Range Mip Levels
//
// This test validates that a range covering several mip levels fits each of them.
//
TEST_F(TextureValidateRangeTest, ValidateRangeChecksEachMipLevel) {
  Result ret;
  auto texDesc =
      TextureDesc::new2D(TextureFormat::RGBA_UNorm8, 9, 9, TextureDesc::TextureUsageBits::Sampled);
  texDesc.numMipLevels = 2;
  auto tex = iglDev_->createTexture(texDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(tex, nullptr);

  // Level 1 is 4 x 4. Column 8 of level 0 is column 4 of level 1, past its edge.
  ret = tex->validateRange(TextureRangeDesc::new2D(8, 0, 1, 9, 0, 2));
  EXPECT_EQ(ret.code, Result::Code::ArgumentOutOfRange);

  // Row 8 of level 0 is row 4 of level 1, past its edge.
  ret = tex->validateRange(TextureRangeDesc::new2D(0, 8, 9, 1, 0, 2));
  EXPECT_EQ(ret.code, Result::Code::ArgumentOutOfRange);

  // Column 6 of level 0 is column 3 of level 1, inside it.
  ret = tex->validateRange(TextureRangeDesc::new2D(6, 0, 1, 9, 0, 2));
  EXPECT_TRUE(ret.isOk()) << ret.message;
}

} // namespace igl::tests
