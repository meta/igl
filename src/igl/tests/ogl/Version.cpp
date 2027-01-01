/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <igl/opengl/Version.h>

#include <igl/opengl/Config.h>

namespace igl::tests {

class VersionOGLTest : public ::testing::Test {
 public:
  // Set up VertexInputStateDesc for the different test cases
  void SetUp() override {
    setDebugBreakEnabled(false);
  }

  void TearDown() override {}
};

TEST_F(VersionOGLTest, GetGLVersionEnum) {
#if IGL_OPENGL_ES
  EXPECT_EQ(opengl::getGLVersion("OpenGL ES 2.0", false), opengl::GLVersion::v2_0_ES);
  EXPECT_EQ(opengl::getGLVersion("OpenGL ES 2.1", false), opengl::GLVersion::v2_0_ES);
  EXPECT_EQ(opengl::getGLVersion("OpenGL ES 3.0", false), opengl::GLVersion::v3_0_ES);
  EXPECT_EQ(opengl::getGLVersion("OpenGL ES 3.1", false), opengl::GLVersion::v3_1_ES);
  EXPECT_EQ(opengl::getGLVersion("OpenGL ES 3.2", false), opengl::GLVersion::v3_2_ES);
  EXPECT_EQ(opengl::getGLVersion("OpenGL ES 3.3", false), opengl::GLVersion::v3_0_ES);
  EXPECT_EQ(opengl::getGLVersion("OpenGL ES 4.0", false), opengl::GLVersion::v2_0_ES);

  EXPECT_EQ(opengl::getGLVersion("OpenGL ES 2.0", true), opengl::GLVersion::v2_0_ES);
  EXPECT_EQ(opengl::getGLVersion("OpenGL ES 4.0", true), opengl::GLVersion::v3_0_ES);
  EXPECT_EQ(opengl::getGLVersion(nullptr, false), opengl::GLVersion::v2_0_ES);
#else
  EXPECT_EQ(opengl::getGLVersion("1.1", false), opengl::GLVersion::v1_1);
  EXPECT_EQ(opengl::getGLVersion("2.0", false), opengl::GLVersion::v2_0);
  EXPECT_EQ(opengl::getGLVersion("2.1", false), opengl::GLVersion::v2_1);
  EXPECT_EQ(opengl::getGLVersion("2.2", false), opengl::GLVersion::v2_0);

  EXPECT_EQ(opengl::getGLVersion("3.0", false), opengl::GLVersion::v3_0);
  EXPECT_EQ(opengl::getGLVersion("3.1", false), opengl::GLVersion::v3_1);
  EXPECT_EQ(opengl::getGLVersion("3.2", false), opengl::GLVersion::v3_2);
  EXPECT_EQ(opengl::getGLVersion("3.3", false), opengl::GLVersion::v3_3);
  EXPECT_EQ(opengl::getGLVersion("3.4", false), opengl::GLVersion::v3_0);

  EXPECT_EQ(opengl::getGLVersion("4.0", false), opengl::GLVersion::v4_0);
  EXPECT_EQ(opengl::getGLVersion("4.1", false), opengl::GLVersion::v4_1);
  EXPECT_EQ(opengl::getGLVersion("4.2", false), opengl::GLVersion::v4_2);
  EXPECT_EQ(opengl::getGLVersion("4.3", false), opengl::GLVersion::v4_3);
  EXPECT_EQ(opengl::getGLVersion("4.4", false), opengl::GLVersion::v4_4);
  EXPECT_EQ(opengl::getGLVersion("4.5", false), opengl::GLVersion::v4_5);
  EXPECT_EQ(opengl::getGLVersion("4.6", false), opengl::GLVersion::v4_6);
  EXPECT_EQ(opengl::getGLVersion("4.7", false), opengl::GLVersion::v4_0);

  EXPECT_EQ(opengl::getGLVersion("5.0", false), opengl::GLVersion::v2_0);
  EXPECT_EQ(opengl::getGLVersion(nullptr, false), opengl::GLVersion::v2_0);

  EXPECT_EQ(opengl::getGLVersion("2.0", true), opengl::GLVersion::v2_0);
#endif
}

TEST_F(VersionOGLTest, ParseVersionString) {
#if IGL_OPENGL_ES
  {
    const auto version = opengl::parseVersionString("OpenGL ES 2.0");
    EXPECT_EQ(version.first, 2u);
    EXPECT_EQ(version.second, 0u);
  }
  {
    const auto version = opengl::parseVersionString("OpenGL ES 3.2");
    EXPECT_EQ(version.first, 3u);
    EXPECT_EQ(version.second, 2u);
  }
  {
    // Real driver strings carry a vendor suffix after the version numbers.
    const auto version = opengl::parseVersionString("OpenGL ES 3.2 V@0.0 (GIT@abcdef)");
    EXPECT_EQ(version.first, 3u);
    EXPECT_EQ(version.second, 2u);
  }
  {
    // Unparseable string falls back to 2.0.
    const auto version = opengl::parseVersionString("not a version");
    EXPECT_EQ(version.first, 2u);
    EXPECT_EQ(version.second, 0u);
  }
#else
  {
    const auto version = opengl::parseVersionString("2.0");
    EXPECT_EQ(version.first, 2u);
    EXPECT_EQ(version.second, 0u);
  }
  {
    const auto version = opengl::parseVersionString("4.6");
    EXPECT_EQ(version.first, 4u);
    EXPECT_EQ(version.second, 6u);
  }
  {
    // Real driver strings carry a vendor suffix after the version numbers.
    const auto version = opengl::parseVersionString("4.6.0 NVIDIA 535.86.05");
    EXPECT_EQ(version.first, 4u);
    EXPECT_EQ(version.second, 6u);
  }
  {
    // Unparseable string falls back to 2.0.
    const auto version = opengl::parseVersionString("not a version");
    EXPECT_EQ(version.first, 2u);
    EXPECT_EQ(version.second, 0u);
  }
#endif
  {
    // A null version string falls back to 2.0 on every platform.
    const auto version = opengl::parseVersionString(nullptr);
    EXPECT_EQ(version.first, 2u);
    EXPECT_EQ(version.second, 0u);
  }
}

TEST_F(VersionOGLTest, GetShaderVersion) {
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v2_0_ES);
    EXPECT_EQ(version.family, ShaderFamily::GlslEs);
    EXPECT_EQ(version.majorVersion, 1);
    EXPECT_EQ(version.minorVersion, 0);
  }
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v3_0_ES);
    EXPECT_EQ(version.family, ShaderFamily::GlslEs);
    EXPECT_EQ(version.majorVersion, 3);
    EXPECT_EQ(version.minorVersion, 0);
  }
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v3_1_ES);
    EXPECT_EQ(version.family, ShaderFamily::GlslEs);
    EXPECT_EQ(version.majorVersion, 3);
    EXPECT_EQ(version.minorVersion, 10);
  }
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v3_2_ES);
    EXPECT_EQ(version.family, ShaderFamily::GlslEs);
    EXPECT_EQ(version.majorVersion, 3);
    EXPECT_EQ(version.minorVersion, 20);
  }
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v2_0);
    EXPECT_EQ(version.family, ShaderFamily::Glsl);
    EXPECT_EQ(version.majorVersion, 1);
    EXPECT_EQ(version.minorVersion, 10);
  }
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v2_1);
    EXPECT_EQ(version.family, ShaderFamily::Glsl);
    EXPECT_EQ(version.majorVersion, 1);
    EXPECT_EQ(version.minorVersion, 20);
  }
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v3_0);
    EXPECT_EQ(version.family, ShaderFamily::Glsl);
    EXPECT_EQ(version.majorVersion, 1);
    EXPECT_EQ(version.minorVersion, 30);
  }
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v3_1);
    EXPECT_EQ(version.family, ShaderFamily::Glsl);
    EXPECT_EQ(version.majorVersion, 1);
    EXPECT_EQ(version.minorVersion, 40);
  }
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v3_2);
    EXPECT_EQ(version.family, ShaderFamily::Glsl);
    EXPECT_EQ(version.majorVersion, 1);
    EXPECT_EQ(version.minorVersion, 50);
  }
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v3_3);
    EXPECT_EQ(version.family, ShaderFamily::Glsl);
    EXPECT_EQ(version.majorVersion, 3);
    EXPECT_EQ(version.minorVersion, 30);
  }
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v4_0);
    EXPECT_EQ(version.family, ShaderFamily::Glsl);
    EXPECT_EQ(version.majorVersion, 4);
    EXPECT_EQ(version.minorVersion, 0);
  }
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v4_1);
    EXPECT_EQ(version.family, ShaderFamily::Glsl);
    EXPECT_EQ(version.majorVersion, 4);
    EXPECT_EQ(version.minorVersion, 10);
  }
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v4_2);
    EXPECT_EQ(version.family, ShaderFamily::Glsl);
    EXPECT_EQ(version.majorVersion, 4);
    EXPECT_EQ(version.minorVersion, 20);
  }
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v4_3);
    EXPECT_EQ(version.family, ShaderFamily::Glsl);
    EXPECT_EQ(version.majorVersion, 4);
    EXPECT_EQ(version.minorVersion, 30);
  }
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v4_4);
    EXPECT_EQ(version.family, ShaderFamily::Glsl);
    EXPECT_EQ(version.majorVersion, 4);
    EXPECT_EQ(version.minorVersion, 40);
  }
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v4_5);
    EXPECT_EQ(version.family, ShaderFamily::Glsl);
    EXPECT_EQ(version.majorVersion, 4);
    EXPECT_EQ(version.minorVersion, 50);
  }
  {
    const auto version = opengl::getShaderVersion(opengl::GLVersion::v4_6);
    EXPECT_EQ(version.family, ShaderFamily::Glsl);
    EXPECT_EQ(version.majorVersion, 4);
    EXPECT_EQ(version.minorVersion, 60);
  }
}

TEST_F(VersionOGLTest, GetStringFromShaderVersion) {
  EXPECT_EQ(opengl::getStringFromShaderVersion(ShaderVersion{
                .family = ShaderFamily::GlslEs, .majorVersion = 1, .minorVersion = 0}),
            "#version 100");
  EXPECT_EQ(opengl::getStringFromShaderVersion(ShaderVersion{
                .family = ShaderFamily::GlslEs, .majorVersion = 3, .minorVersion = 0}),
            "#version 300 es");
  EXPECT_EQ(opengl::getStringFromShaderVersion(ShaderVersion{
                .family = ShaderFamily::GlslEs, .majorVersion = 3, .minorVersion = 10}),
            "#version 310 es");
  EXPECT_EQ(opengl::getStringFromShaderVersion(ShaderVersion{
                .family = ShaderFamily::GlslEs, .majorVersion = 3, .minorVersion = 20}),
            "#version 320 es");

  EXPECT_EQ(opengl::getStringFromShaderVersion(
                ShaderVersion{.family = ShaderFamily::Glsl, .majorVersion = 1, .minorVersion = 10}),
            "#version 110");
  EXPECT_EQ(opengl::getStringFromShaderVersion(
                ShaderVersion{.family = ShaderFamily::Glsl, .majorVersion = 1, .minorVersion = 20}),
            "#version 120");
  EXPECT_EQ(opengl::getStringFromShaderVersion(
                ShaderVersion{.family = ShaderFamily::Glsl, .majorVersion = 1, .minorVersion = 30}),
            "#version 130");
  EXPECT_EQ(opengl::getStringFromShaderVersion(
                ShaderVersion{.family = ShaderFamily::Glsl, .majorVersion = 1, .minorVersion = 40}),
            "#version 140");
  EXPECT_EQ(opengl::getStringFromShaderVersion(
                ShaderVersion{.family = ShaderFamily::Glsl, .majorVersion = 1, .minorVersion = 50}),
            "#version 150");

  EXPECT_EQ(opengl::getStringFromShaderVersion(
                ShaderVersion{.family = ShaderFamily::Glsl, .majorVersion = 3, .minorVersion = 30}),
            "#version 330");

  EXPECT_EQ(opengl::getStringFromShaderVersion(
                ShaderVersion{.family = ShaderFamily::Glsl, .majorVersion = 4, .minorVersion = 0}),
            "#version 400");
  EXPECT_EQ(opengl::getStringFromShaderVersion(
                ShaderVersion{.family = ShaderFamily::Glsl, .majorVersion = 4, .minorVersion = 10}),
            "#version 410");
  EXPECT_EQ(opengl::getStringFromShaderVersion(
                ShaderVersion{.family = ShaderFamily::Glsl, .majorVersion = 4, .minorVersion = 20}),
            "#version 420");
  EXPECT_EQ(opengl::getStringFromShaderVersion(
                ShaderVersion{.family = ShaderFamily::Glsl, .majorVersion = 4, .minorVersion = 30}),
            "#version 430");
  EXPECT_EQ(opengl::getStringFromShaderVersion(
                ShaderVersion{.family = ShaderFamily::Glsl, .majorVersion = 4, .minorVersion = 40}),
            "#version 440");
  EXPECT_EQ(opengl::getStringFromShaderVersion(
                ShaderVersion{.family = ShaderFamily::Glsl, .majorVersion = 4, .minorVersion = 50}),
            "#version 450");
  EXPECT_EQ(opengl::getStringFromShaderVersion(
                ShaderVersion{.family = ShaderFamily::Glsl, .majorVersion = 4, .minorVersion = 60}),
            "#version 460");
}
} // namespace igl::tests
