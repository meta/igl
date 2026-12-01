/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <igl/metal/CommandBuffer.h>

#import <Foundation/NSRange.h>
#import <Foundation/NSString.h>
#import <Metal/MTLBlitCommandEncoder.h>
#import <Metal/MTLCommandBuffer.h>
#include <igl/Framebuffer.h>
#include <igl/Macros.h>
#include <igl/RenderPass.h>
#include <igl/metal/Buffer.h>
#include <igl/metal/ComputeCommandEncoder.h>
#include <igl/metal/Device.h>
#include <igl/metal/RenderCommandEncoder.h>
#include <igl/metal/Texture.h>
namespace igl::metal {

CommandBuffer::CommandBuffer(Device& device, id<MTLCommandBuffer> value, CommandBufferDesc desc) :
  ICommandBuffer(std::move(desc)), device_(device), value_(value) {
#if IGL_LOGGING_ENABLED
  [value_ addCompletedHandler:^(id<MTLCommandBuffer> commandBuffer) {
    if (@available(macOS 11.0, iOS 10.0, *)) {
      NSError* error = commandBuffer.error;
      if ([error.domain isEqualToString:MTLCommandBufferErrorDomain] &&
          static_cast<MTLCommandBufferError>(error.code) == MTLCommandBufferErrorMemoryless) {
        IGL_LOG_ERROR(
            "Command buffer failed with MTLCommandBufferErrorMemoryless: the memoryless "
            "attachments don't fit in tile memory.\n");
      }
    }
  }];
#endif
}

std::unique_ptr<IComputeCommandEncoder> CommandBuffer::createComputeCommandEncoder() {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  return std::make_unique<ComputeCommandEncoder>(value_);
}

std::unique_ptr<IComputeCommandEncoder> CommandBuffer::createComputeCommandEncoder(
    const ComputePassDesc& computePass) {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  return std::make_unique<ComputeCommandEncoder>(value_, computePass);
}

std::unique_ptr<IRenderCommandEncoder> CommandBuffer::createRenderCommandEncoder(
    const RenderPassDesc& renderPass,
    const std::shared_ptr<IFramebuffer>& framebuffer,
    const Dependencies& /*dependencies*/,
    Result* outResult) {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  const bool hasSubpasses = !renderPass.subpasses.empty();
  if (hasSubpasses) {
    if (!device_.hasFeature(DeviceFeatures::Subpasses)) {
      Result::setResult(outResult, Result::Code::Unsupported, "Subpasses are not supported");
      return nullptr;
    }
    if (!framebuffer) {
      Result::setResult(outResult, Result::Code::ArgumentNull, "The framebuffer is null");
      return nullptr;
    }
    // The Metal backend has no multiview
    if (framebuffer->getMode() != FramebufferMode::Mono) {
      Result::setResult(
          outResult, Result::Code::Unsupported, "Subpasses support only mono framebuffers");
      return nullptr;
    }
    const Result validation = renderPass.validate(*framebuffer);
    if (!validation.isOk()) {
      Result::setResult(outResult, validation);
      return nullptr;
    }
  }
#if IGL_DEBUG_ABORT_ENABLED
  if (!hasSubpasses && framebuffer) {
    const Result validation = renderPass.validate(*framebuffer);
    if (!validation.isOk()) {
      IGL_LOG_ERROR_ONCE("Invalid RenderPassDesc: %s\n", validation.message.c_str());
    }
  }
#endif
  return RenderCommandEncoder::create(shared_from_this(), renderPass, framebuffer, outResult);
}

void CommandBuffer::present(const std::shared_ptr<ITexture>& surface) const {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_PRESENT);
  IGL_DEBUG_ASSERT(surface);
  if (!surface) {
    return;
  }
  const auto drawable = static_cast<Texture&>(*surface).getDrawable();
  if (drawable != nullptr) {
    [value_ presentDrawable:drawable];
  }
}

void CommandBuffer::pushDebugGroupLabel(const char* label, const Color& /*color*/) const {
  IGL_PROFILER_FUNCTION();
  IGL_DEBUG_ASSERT(label != nullptr && *label);
  [value_ pushDebugGroup:[NSString stringWithUTF8String:label] ?: @""];
}

void CommandBuffer::popDebugGroupLabel() const {
  [value_ popDebugGroup];
}

void CommandBuffer::copyBuffer(IBuffer& src,
                               IBuffer& dst,
                               uint64_t srcOffset,
                               uint64_t dstOffset,
                               uint64_t size) {
  IGL_PROFILER_FUNCTION();
  auto srcBuffer = static_cast<Buffer&>(src).get();
  auto dstBuffer = static_cast<Buffer&>(dst).get();

  auto blitCommandEncoder = [value_ blitCommandEncoder];
  [blitCommandEncoder copyFromBuffer:srcBuffer
                        sourceOffset:srcOffset
                            toBuffer:dstBuffer
                   destinationOffset:dstOffset
                                size:size];
  [blitCommandEncoder endEncoding];
}

void CommandBuffer::fillBuffer(IBuffer& buffer, const BufferRange& range, uint8_t value) {
  IGL_PROFILER_FUNCTION();
  auto metalBuffer = static_cast<Buffer&>(buffer).get();
  IGL_DEBUG_ASSERT(range.offset % 4u == 0u && range.size % 4u == 0u);
  IGL_DEBUG_ASSERT(range.offset + range.size <= metalBuffer.length);

  auto blitCommandEncoder = [value_ blitCommandEncoder];
  [blitCommandEncoder fillBuffer:metalBuffer
                           range:NSMakeRange(range.offset, range.size)
                           value:value];
  [blitCommandEncoder endEncoding];
}

void CommandBuffer::copyTextureToBuffer(ITexture& src,
                                        IBuffer& dst,
                                        uint64_t dstOffset,
                                        uint32_t level,
                                        uint32_t layer) {
  (void)src;
  (void)dst;
  (void)dstOffset;
  (void)level;
  (void)layer;

  // TODO:
  // https://developer.apple.com/documentation/metal/mtlblitcommandencoder#Copying-Texture-Data-to-a-Buffer
  IGL_DEBUG_ASSERT_NOT_IMPLEMENTED();
}

void CommandBuffer::waitUntilScheduled() {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_WAIT);
  [value_ waitUntilScheduled];
}

void CommandBuffer::waitUntilCompleted() {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_WAIT);
  [value_ waitUntilCompleted];
}

} // namespace igl::metal
