/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>
#include <igl/Texture.h>

namespace igl::tests {

TEST(TextureRepackTest, FlippedSingleRowPreservesPaddingAndCanaries) {
  const auto properties = TextureFormatProperties::fromTextureFormat(TextureFormat::RGBA_UNorm8);
  const auto range = TextureRangeDesc::new2D(0, 0, 2, 1);
  const std::array<uint8_t, 12> source{1, 2, 3, 4, 5, 6, 7, 8, 90, 91, 92, 93};
  std::vector<uint8_t> destination(20, 0xA5);
  const std::vector<uint8_t> expected{0xA5, 0xA5, 0xA5, 0xA5, 1,    2,    3,    4,    5,    6,
                                      7,    8,    0xA5, 0xA5, 0xA5, 0xA5, 0xA5, 0xA5, 0xA5, 0xA5};

  ITexture::repackData(properties, range, source.data(), 12, destination.data() + 4, 12, true);

  EXPECT_EQ(destination, expected);
}

TEST(TextureRepackTest, FlippedTwoRowsPreservePaddingAndCanaries) {
  const auto properties = TextureFormatProperties::fromTextureFormat(TextureFormat::RGBA_UNorm8);
  const auto range = TextureRangeDesc::new2D(0, 0, 2, 2);
  const std::array<uint8_t, 24> source{1, 2,  3,  4,  5,  6,  7,  8,  90, 91, 92, 93,
                                       9, 10, 11, 12, 13, 14, 15, 16, 94, 95, 96, 97};
  std::vector<uint8_t> destination(32, 0xA5);
  const std::vector<uint8_t> expected{0xA5, 0xA5, 0xA5, 0xA5, 9,    10,   11,   12,   13,   14,  15,
                                      16,   0xA5, 0xA5, 0xA5, 0xA5, 1,    2,    3,    4,    5,   6,
                                      7,    8,    0xA5, 0xA5, 0xA5, 0xA5, 0xA5, 0xA5, 0xA5, 0xA5};

  ITexture::repackData(properties, range, source.data(), 12, destination.data() + 4, 12, true);

  EXPECT_EQ(destination, expected);
}

} // namespace igl::tests
