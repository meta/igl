/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <igl/IGLFolly.h>

namespace igl {

/**
 * @brief struct to represent a linear color value.
 */
struct Color {
  float r{0.0f};
  float g{0.0f};
  float b{0.0f};
  float a{0.0f};

  /**
   * @brief Default constructor producing transparent black.
   */
  constexpr Color() = default;

  /**
   * @brief Constructor ingesting red, green, blue. Alpha is assumed to be 1.0f.
   *
   * @param red - red channel
   * @param green - green channel
   * @param blue - blue channel
   */
  constexpr Color(float red, float green, float blue) : r{red}, g{green}, b{blue}, a{1.0f} {}

  /**
   * @brief Constructor ingesting red, green, blue and alpha.
   *
   * @param red - red channel
   * @param green - green channel
   * @param blue - blue channel
   * @param alpha - alpha channel
   */
  constexpr Color(float red, float green, float blue, float alpha) :
    r{red}, g{green}, b{blue}, a{alpha} {}

  [[nodiscard]] const float* IGL_NONNULL toFloatPtr() const {
    return &r;
  }
};

static_assert(sizeof(Color) == 4 * sizeof(float));

} // namespace igl
