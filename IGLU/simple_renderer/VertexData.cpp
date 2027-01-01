/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// @MARK:COVERAGE_EXCLUDE_FILE

#include "VertexData.h"

#include <type_traits>
#include <utility>
#include <igl/Macros.h>

static_assert(std::is_trivially_copyable_v<iglu::vertexdata::PrimitiveDesc>);

namespace iglu::vertexdata {

VertexData::VertexData(std::shared_ptr<igl::IVertexInputState> vis,
                       std::shared_ptr<igl::IBuffer> vertexBuffer,
                       std::shared_ptr<igl::IBuffer> indexBuffer,
                       igl::IndexFormat indexBufferFormat,
                       const PrimitiveDesc& primitiveDesc,
                       igl::PrimitiveType topology) :
  vis_{std::move(vis)},
  vb_{std::move(vertexBuffer)},
  ib_{std::move(indexBuffer)},
  ibFormat_{indexBufferFormat},
  primitiveDesc_{primitiveDesc},
  usedBytes_(vb_->getSizeInBytes()),
  topology_(topology) {}

VertexData::VertexData(igl::IDevice& device,
                       const std::shared_ptr<igl::IVertexInputState>& vis,
                       size_t bufferSize) :
  VertexData(vis,
             device.createBuffer(igl::BufferDesc{.type = igl::BufferDesc::BufferTypeBits::Vertex,
                                                 .data = nullptr,
                                                 .length = bufferSize,
                                                 .storage = igl::ResourceStorage::Shared},
                                 nullptr),
             nullptr,
             igl::IndexFormat::UInt16,
             {},
             igl::PrimitiveType::Point) {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  usedBytes_ = 0;
}

void VertexData::populatePipelineDescriptor(igl::RenderPipelineDesc& pipelineDesc) const {
  IGL_PROFILER_FUNCTION();
  pipelineDesc.vertexInputState = vis_;
  pipelineDesc.topology = topology_;
  pipelineDesc.frontFaceWinding = primitiveDesc_.frontFaceWinding;
}

bool VertexData::appendData(const void* data, size_t size, size_t numPrimitives) {
  IGL_PROFILER_FUNCTION();
  IGL_DEBUG_ASSERT(vb_);

  if (!vb_) {
    return false;
  }

  if (usedBytes_ + size > vb_->getSizeInBytes()) {
    return false;
  }

  vb_->upload(data, {size, usedBytes_});

  primitiveDesc_.numEntries += numPrimitives;
  usedBytes_ += size;

  return true;
}

void VertexData::draw(igl::IRenderCommandEncoder& commandEncoder) {
  IGL_PROFILER_FUNCTION();
  if (primitiveDesc_.numEntries == 0) {
    return;
  }
  // Assumption: we don't need buffer offset
  if (vb_) {
    commandEncoder.bindVertexBuffer(0, *vb_);
  }

  if (ib_) {
    commandEncoder.bindIndexBuffer(*ib_, ibFormat_, primitiveDesc_.offset);
    commandEncoder.drawIndexed(primitiveDesc_.numEntries);
  } else {
    commandEncoder.draw(primitiveDesc_.numEntries, 1, static_cast<uint32_t>(primitiveDesc_.offset));
  }
}

PrimitiveDesc& VertexData::primitiveDesc() {
  return primitiveDesc_;
}

std::shared_ptr<igl::IVertexInputState> VertexData::vertexInputState() {
  return vis_;
}

} // namespace iglu::vertexdata
