/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <array>
#include <igl/Common.h>
#include <igl/RenderCommandEncoder.h>
#include <igl/TimestampQueries.h>
#include <igl/opengl/Framebuffer.h>
#include <igl/opengl/GLIncludes.h>
#include <igl/opengl/IContext.h>
#include <igl/opengl/UniformAdapter.h>

namespace igl {
class IDepthStencilState;
class IRenderPipelineState;
class ISamplerState;
namespace opengl {

class CommandBuffer;

class RenderCommandEncoder final : public IRenderCommandEncoder, public WithContext {
 public:
  static std::unique_ptr<RenderCommandEncoder> create(
      const std::shared_ptr<CommandBuffer>& commandBuffer,
      const RenderPassDesc& renderPass,
      const std::shared_ptr<IFramebuffer>& framebuffer,
      const Dependencies& dependencies,
      Result* outResult);

  ~RenderCommandEncoder() override;

 private:
  explicit RenderCommandEncoder(const std::shared_ptr<CommandBuffer>& commandBuffer);
  void beginEncoding(const RenderPassDesc& renderPass,
                     const std::shared_ptr<IFramebuffer>& framebuffer,
                     Result* outResult);
  void resolveAdditionalColorAttachments(int width, int height, Result& outResult);

 public:
  void endEncoding() override;

  void nextSubpass() override;

  void pushDebugGroupLabel(const char* label, const Color& color) const override;
  void insertDebugEventLabel(const char* label, const Color& color) const override;
  void popDebugGroupLabel() const override;

  void bindViewport(const Viewport& viewport) override;
  void bindScissorRect(const ScissorRect& rect) override;

  void bindRenderPipelineState(const std::shared_ptr<IRenderPipelineState>& pipelineState) override;
  void bindDepthStencilState(const std::shared_ptr<IDepthStencilState>& depthStencilState) override;

  // Binds a non-block uniform (eg. opengl 2.0 shader)
  // The data pointer must remain valid until the commandBuffer's execution has been completed by
  // CommandQueue::submit()
  void bindUniform(const UniformDesc& uniformDesc, const void* data) override;
  void bindBuffer(uint32_t index,
                  uint8_t target,
                  IBuffer* buffer,
                  size_t bufferOffset,
                  size_t bufferSize) override;
  void bindBuffer(uint32_t index, IBuffer* buffer, size_t bufferOffset, size_t bufferSize) override;
  void bindVertexBuffer(uint32_t index,
                        IBuffer& buffer,
                        size_t bufferOffset,
                        size_t attributeStride) override;
  void bindIndexBuffer(IBuffer& buffer, IndexFormat format, size_t bufferOffset) override;
  void bindBytes(size_t index, uint8_t target, const void* data, size_t length) override;
  void bindPushConstants(const void* data, size_t length, size_t offset) override;
  void bindSamplerState(size_t index, uint8_t target, ISamplerState* samplerState) override;
  void bindTexture(size_t index, uint8_t target, ITexture* texture) override;
  void bindTexture(size_t index, ITexture* texture) override;

  void bindBindGroup(BindGroupTextureHandle handle) override;
  void bindBindGroup(BindGroupBufferHandle handle,
                     uint32_t numDynamicOffsets,
                     const uint32_t* dynamicOffsets) override;

  void draw(size_t vertexCount,
            uint32_t instanceCount,
            uint32_t firstVertex,
            uint32_t baseInstance) override;
  void drawIndexed(size_t indexCount,
                   uint32_t instanceCount,
                   uint32_t firstIndex,
                   int32_t vertexOffset,
                   uint32_t baseInstance) override;
  void drawMeshTasks(const Dimensions& threadgroupsPerGrid,
                     const Dimensions& threadsPerTaskThreadgroup,
                     const Dimensions& threadsPerMeshThreadgroup) override;
  void multiDrawIndirect(IBuffer& indirectBuffer,
                         size_t indirectBufferOffset,
                         uint32_t drawCount,
                         uint32_t stride) override;
  void multiDrawIndexedIndirect(IBuffer& indirectBuffer,
                                size_t indirectBufferOffset,
                                uint32_t drawCount,
                                uint32_t stride) override;

  void setStencilReferenceValue(uint32_t value) override;
  void setBlendColor(const Color& color) override;
  void setCullMode(CullMode cullMode) override;
  void setDepthBias(float depthBias, float slopeScale, float clamp) override;
  void setFrontFacingWinding(WindingMode frontFaceWinding) override;

 private:
  std::unique_ptr<RenderCommandAdapter> adapter_;
  bool scissorEnabled_ = false;
  GLenum indexType_ = 0;
  void* indexBufferOffset_ = nullptr;
  std::shared_ptr<Framebuffer> resolveFramebuffer_;
  std::shared_ptr<Framebuffer> framebuffer_;

  // A render pass without subpasses has 1 subpass, which writes every color attachment
  std::array<uint8_t, IGL_SUBPASSES_MAX> subpassColorMasks_{}; // SubpassDesc::colorAttachmentMask
  uint32_t numSubpasses_ = 1;
  uint32_t currentSubpass_ = 0;

  /// GPU timing: descriptor-based elapsed query from RenderPassDesc.
  /// When set, GL_TIME_ELAPSED query is started in beginEncoding()
  /// and ended in endEncoding().
  std::shared_ptr<ITimestampQueries> timestampQueries_;
};

} // namespace opengl
} // namespace igl
