/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <memory>
#include <igl/CommandQueue.h>
#include <igl/Common.h>
#include <igl/Device.h>
#include <igl/Texture.h>
#include <igl/tests/util/Common.h>

namespace igl::tests {

class TextureValidateRangeCompressedTest : public ::testing::Test {
 public:
  void SetUp() override {
    setDebugBreakEnabled(false);

    util::createDeviceAndQueue(iglDev_, cmdQueue_);
    ASSERT_NE(iglDev_, nullptr);
    ASSERT_NE(cmdQueue_, nullptr);

    for (const TextureFormat candidate :
         {TextureFormat::RGB8_ETC2, TextureFormat::RGBA_BC7_UNORM_4x4}) {
      if (contains(iglDev_->getTextureFormatCapabilities(candidate),
                   ICapabilities::TextureFormatCapabilityBits::Sampled)) {
        format_ = candidate;
        break;
      }
    }
    if (format_ == TextureFormat::Invalid) {
      GTEST_SKIP() << "The device samples neither ETC2 nor BC7";
    }
  }

 protected:
  std::shared_ptr<IDevice> iglDev_;
  std::shared_ptr<ICommandQueue> cmdQueue_;
  TextureFormat format_{TextureFormat::Invalid};
};

//
// Texture Validate Range Compressed
//
// This test validates that a range of a block-compressed texture covers whole blocks, or ends
// at the edge of its mip level.
//
TEST_F(TextureValidateRangeCompressedTest, ValidateRangeCoversWholeBlocks) {
  Result ret;
  auto texDesc = TextureDesc::new2D(format_, 12, 12, TextureDesc::TextureUsageBits::Sampled);
  texDesc.numMipLevels = 2;
  auto tex = iglDev_->createTexture(texDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(tex, nullptr);

  // Blocks are 4 x 4; level 0 is 12 x 12 and level 1 is 6 x 6.
  ret = tex->validateRange(TextureRangeDesc::new2D(4, 4, 4, 4));
  EXPECT_TRUE(ret.isOk()) << ret.message;

  ret = tex->validateRange(TextureRangeDesc::new2D(1, 0, 4, 4));
  EXPECT_EQ(ret.code, Result::Code::ArgumentInvalid);

  ret = tex->validateRange(TextureRangeDesc::new2D(0, 2, 4, 4));
  EXPECT_EQ(ret.code, Result::Code::ArgumentInvalid);

  ret = tex->validateRange(TextureRangeDesc::new2D(0, 0, 3, 4));
  EXPECT_EQ(ret.code, Result::Code::ArgumentInvalid);

  ret = tex->validateRange(TextureRangeDesc::new2D(0, 0, 4, 3));
  EXPECT_EQ(ret.code, Result::Code::ArgumentInvalid);

  // A partial block is allowed where the range ends at the edge of the level.
  ret = tex->validateRange(TextureRangeDesc::new2D(4, 4, 2, 2, 1));
  EXPECT_TRUE(ret.isOk()) << ret.message;

  ret = tex->validateRange(TextureRangeDesc::new2D(4, 0, 1, 4, 1));
  EXPECT_EQ(ret.code, Result::Code::ArgumentInvalid);
}

} // namespace igl::tests
