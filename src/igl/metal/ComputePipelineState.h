/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <Metal/Metal.h>
#include <memory>
#include <igl/ComputePipelineState.h>
#include <igl/Macros.h>

namespace igl::metal {

class ComputePipelineState final : public IComputePipelineState {
  friend class Device;

 public:
  explicit ComputePipelineState(id<MTLComputePipelineState> value,
                                MTLComputePipelineReflection* reflection);
  ~ComputePipelineState() override = default;

  IGL_INLINE id<MTLComputePipelineState> get() {
    return value_;
  }

  inline std::shared_ptr<IComputePipelineReflection> computePipelineReflection() override;

 private:
  id<MTLComputePipelineState> value_;
  MTLComputePipelineReflection* reflection_;
};

inline std::shared_ptr<ComputePipelineState::IComputePipelineReflection>
ComputePipelineState::computePipelineReflection() {
  return nullptr;
}

} // namespace igl::metal
