/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <IGLU/texture_loader/TextureLoaderFactory.h>

#include <algorithm>
#include <igl/Macros.h>

namespace iglu::textureloader {

TextureLoaderFactory::TextureLoaderFactory(
    std::vector<std::unique_ptr<ITextureLoaderFactory>>&& factories) :
  factories_(std::move(factories)), minHeaderLength_{0}, maxHeaderLength_{0} {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  bool first = true;
  for (const auto& factory : factories_) {
    if (first) {
      minHeaderLength_ = factory->minHeaderLength();
    } else {
      minHeaderLength_ = std::min(minHeaderLength_, factory->minHeaderLength());
    }
    maxHeaderLength_ = std::max(maxHeaderLength_, factory->maxHeaderLength());
    first = false;
  }
}

// NOLINTNEXTLINE(bugprone-exception-escape)
bool TextureLoaderFactory::canCreateInternalImpl(DataReader headerReader,
                                                 igl::Result* IGL_NULLABLE
                                                     outResult) const noexcept {
  IGL_PROFILER_FUNCTION();
  for (const auto& factory : factories_) {
    if (factory->canCreate(headerReader, nullptr)) {
      return true;
    }
  }

  igl::Result::setResult(outResult, igl::Result::Code::RuntimeError, "No factory found.");
  return false;
}

// NOLINTNEXTLINE(bugprone-exception-escape)
std::unique_ptr<ITextureLoader> TextureLoaderFactory::tryCreateInternalImpl(
    DataReader reader,
    igl::TextureFormat preferredFormat,
    igl::Result* IGL_NULLABLE outResult) const noexcept {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  for (const auto& factory : factories_) {
    auto loader = factory->tryCreate(reader, preferredFormat, nullptr);
    if (loader) {
      return loader;
    }
  }
  igl::Result::setResult(outResult, igl::Result::Code::RuntimeError, "No factory found.");
  return nullptr;
}

} // namespace iglu::textureloader
