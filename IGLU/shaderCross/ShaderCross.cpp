/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <IGLU/shaderCross/ShaderCross.h>

#include <algorithm>
#include <spirv_glsl.hpp>
#include <spirv_msl.hpp>
#include <vector>
#include <igl/Macros.h>
#include <igl/glslang/GlslCompiler.h>
#include <igl/glslang/GlslangHelpers.h>

namespace iglu {

namespace {

// May throw spirv_cross::CompilerError.
bool hasSubpassInputs(const spirv_cross::Compiler& compiler) {
  return !compiler.get_shader_resources().subpass_inputs.empty();
}

constexpr const char* kSubpassInputsUnsupported =
    "Shaders that read subpass inputs cannot be cross-compiled; write the shader for this "
    "backend: Metal reads input attachment i as [[color(i)]], OpenGL ES with "
    "GL_EXT_shader_framebuffer_fetch as layout(location = i) inout";

} // namespace

ShaderCross::ShaderCross(igl::IDevice& device, ShaderCrossOptions options) noexcept :
  device_(device), options_{options} {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  igl::glslang::initializeCompiler();
}

ShaderCross::~ShaderCross() noexcept {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_DESTROY);
  igl::glslang::finalizeCompiler();
}

// NOLINTNEXTLINE(bugprone-exception-escape)
std::string ShaderCross::entryPointName(igl::ShaderStage /*stage*/) const noexcept {
  if (device_.getBackendType() == igl::BackendType::Metal) {
    return "main0";
  }
  if (device_.getBackendType() == igl::BackendType::OpenGL) {
    return "main";
  }
  return {};
}

// NOLINTNEXTLINE(bugprone-exception-escape)
std::string ShaderCross::crossCompileFromVulkanSource(const char* source,
                                                      igl::ShaderStage stage,
                                                      igl::Result* IGL_NULLABLE
                                                          outResult) const noexcept {
  IGL_PROFILER_FUNCTION();
  if (device_.getBackendType() == igl::BackendType::Vulkan) {
    return source;
  }

  // Compile to SPIR-V.
  std::vector<uint32_t> spirvCode;
  glslang_resource_t resource{};
  glslangGetDefaultResource(&resource);
  const auto result = igl::glslang::compileShader(stage, source, spirvCode, &resource);
  if (!result.isOk()) {
    if (outResult) {
      *outResult = result;
    }
    return {};
  }

  // Cross-compile to MSL.
  if (device_.getBackendType() == igl::BackendType::Metal) {
    spirv_cross::CompilerMSL mslCompiler(std::move(spirvCode));
    spirv_cross::CompilerMSL::Options options;
#if IGL_PLATFORM_MACOSX
    options.platform = spirv_cross::CompilerMSL::Options::macOS;
#else
    options.platform = spirv_cross::CompilerMSL::Options::iOS;
#endif
    // 2.3 is the floor for SPIR-V subgroup ops beyond broadcast/ballot/shuffle on
    // iOS; below it SPIRV-Cross hard-fails instead of degrading. Metal 2.3 ships in
    // iOS 14 / macOS 11, well under any supported deployment target.
    options.set_msl_version(2, 3);
    options.ios_use_simdgroup_functions = options_.iosUseSimdgroupFunctions;
    options.enable_decoration_binding = true;
    mslCompiler.set_msl_options(options);
    try {
      if (hasSubpassInputs(mslCompiler)) {
        if (outResult) {
          *outResult = igl::Result(igl::Result::Code::Unsupported, kSubpassInputsUnsupported);
        }
        return {};
      }
      return mslCompiler.compile();
    } catch (const spirv_cross::CompilerError& e) {
      if (outResult) {
        *outResult = igl::Result(igl::Result::Code::RuntimeError, e.what());
      }
      return {};
    }
  }

  // Cross-compile to GLSL.
  if (device_.getBackendType() == igl::BackendType::OpenGL) {
    const auto shaderVersion = device_.getShaderVersion();

    spirv_cross::CompilerGLSL glslCompiler(std::move(spirvCode));
    spirv_cross::CompilerGLSL::Options options;
    options.version =
        static_cast<uint32_t>(shaderVersion.majorVersion * 100) + shaderVersion.minorVersion;
    options.es = (shaderVersion.family == igl::ShaderFamily::GlslEs);
    options.emit_push_constant_as_uniform_buffer = true;
    options.emit_uniform_buffer_as_plain_uniforms = true;
    options.enable_420pack_extension = device_.hasFeature(igl::DeviceFeatures::ExplicitBindingExt);

    // In multiview mode in IGL, 2 views are always used.
    const auto& exts = glslCompiler.get_declared_extensions();
    const auto& caps = glslCompiler.get_declared_capabilities();
    if (stage == igl::ShaderStage::Vertex &&
        (std::any_of(std::begin(exts),
                     std::end(exts),
                     [](const std::string& ext) { return ext == "GL_OVR_multiview2"; }) ||
         std::any_of(std::begin(caps), std::end(caps), [](const spv::Capability cap) {
           return cap == spv::Capability::CapabilityMultiView;
         }))) {
      options.ovr_multiview_view_count = 2;
    }

    glslCompiler.set_common_options(options);

    try {
      if (hasSubpassInputs(glslCompiler)) {
        if (outResult) {
          *outResult = igl::Result(igl::Result::Code::Unsupported, kSubpassInputsUnsupported);
        }
        return {};
      }
      return glslCompiler.compile();
    } catch (const spirv_cross::CompilerError& e) {
      if (outResult) {
        *outResult = igl::Result(igl::Result::Code::RuntimeError, e.what());
      }
      return {};
    }
  }

  if (outResult) {
    *outResult =
        igl::Result(igl::Result::Code::Unimplemented, "Cross-compilation is not implemented.");
  }
  return {};
}

} // namespace iglu
