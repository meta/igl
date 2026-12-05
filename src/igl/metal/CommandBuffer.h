/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <igl/CommandBuffer.h>

@protocol MTLCommandBuffer;

namespace igl::metal {

class Device;

class CommandBuffer final : public ICommandBuffer,
                            public std::enable_shared_from_this<CommandBuffer> {
 public:
  CommandBuffer(Device& device, id<MTLCommandBuffer> value, CommandBufferDesc desc);
  ~CommandBuffer() override = default;

  std::unique_ptr<IComputeCommandEncoder> createComputeCommandEncoder() override;
  std::unique_ptr<IComputeCommandEncoder> createComputeCommandEncoder(
      const ComputePassDesc& computePass) override;

  std::unique_ptr<IRenderCommandEncoder> createRenderCommandEncoder(
      const RenderPassDesc& renderPass,
      const std::shared_ptr<IFramebuffer>& framebuffer,
      const Dependencies& dependencies,
      Result* outResult) override;

  void present(const std::shared_ptr<ITexture>& surface) const override;

  void pushDebugGroupLabel(const char* label, const Color& color) const override;

  void popDebugGroupLabel() const override;

  void copyBuffer(IBuffer& src,
                  IBuffer& dst,
                  uint64_t srcOffset,
                  uint64_t dstOffset,
                  uint64_t size) override;
  void fillBuffer(IBuffer& buffer, const BufferRange& range, uint8_t value) override;
  void copyTextureToBuffer(ITexture& src,
                           IBuffer& dst,
                           uint64_t dstOffset,
                           uint32_t level,
                           uint32_t layer) override;

  void waitUntilScheduled() override;

  void waitUntilCompleted() override;

  IGL_INLINE id<MTLCommandBuffer> get() const {
    return value_;
  }

  Device& device();

 private:
  Device& device_;
  id<MTLCommandBuffer> value_;

  friend class CommandQueue;
};

inline Device& CommandBuffer::device() {
  return device_;
}

} // namespace igl::metal
