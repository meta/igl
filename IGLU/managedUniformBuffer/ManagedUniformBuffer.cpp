/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <IGLU/managedUniformBuffer/ManagedUniformBuffer.h>

#include <cstdlib>
#include <cstring>
#include <igl/Macros.h>

#if defined(IGL_CMAKE_BUILD)
#include <igl/IGLSafeC.h>
#else
#include <secure_lib/secure_string.h>
#endif

#if IGL_PLATFORM_APPLE
#include <unistd.h>
#if IGL_PLATFORM_IOS_SIMULATOR
#include <mach/mach_init.h>
#include <mach/mach_types.h>
#include <mach/vm_map.h>
#endif
#endif

namespace iglu {
namespace {
size_t getMaxBindBytesBytes(const igl::IDevice& device) {
  size_t maxBytes = 0;
  return device.getFeatureLimits(igl::DeviceFeatureLimits::MaxBindBytesBytes, maxBytes) ? maxBytes
                                                                                        : 0;
}
} // namespace

// NOLINTNEXTLINE(bugprone-exception-escape)
ManagedUniformBufferInfo getSpirvCrossCompatibleManagedUniformBufferInfo(
    const std::string& uboBlockName,
    ManagedUniformBufferInfo info) noexcept {
  const std::string prefix = uboBlockName + ".";
  for (auto& uniform : info.uniforms) {
    uniform.name = prefix + uniform.name;
  }
  // Record the block name so the OpenGL bind path can fall back to a real UBO buffer binding when
  // the program keeps the block native (GLSL ES 3.x) instead of flattening it to the plain
  // `<block>.<member>` uniforms named above.
  info.blockName = uboBlockName;
  return info;
}

ManagedUniformBuffer::ManagedUniformBuffer(igl::IDevice& device,
                                           const ManagedUniformBufferInfo& info) :
  uniformInfo(info) {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  igl::BufferDesc desc;
  desc.length = info.length;

  if (!IGL_DEBUG_VERIFY(desc.length != 0)) {
    result.code = igl::Result::Code::ArgumentInvalid;
    return;
  }

  // Currently, the OpenGL code path always uses individual uniforms so no need to allocate a
  // buffer.
  bool createBuffer = device.getBackendType() != igl::BackendType::OpenGL;
  // Allocate memory
  if (device.getBackendType() == igl::BackendType::Metal) {
#if IGL_PLATFORM_APPLE

    // Metal must be page aligned
    auto pageSize = getpagesize();

    length_ = desc.length;
    const int roundVal = 16;
    // bindBytes requires specific alignment. Algin to 16b is a safe bet.
    length_ = ((length_ + roundVal - 1) / roundVal) * roundVal;
    useBindBytes_ = (length_ < pageSize);
    if (useBindBytes_) {
      data_ = std::malloc(length_);
      createBuffer = false;
    } else {
      auto pagesRequired = desc.length / pageSize;
      if (desc.length % pageSize != 0) {
        pagesRequired++;
      }
      desc.length = pagesRequired * pageSize;

#if IGL_PLATFORM_IOS_SIMULATOR
      // The simulator will crash if we use memory created with posix_memalign, so we use this
      // per what documentation says here
      // https://developer.apple.com/documentation/metal/gpu_selection_in_macos/selecting_device_objects_for_compute_processing?language=objc#3544751
      vmAllocLength_ = desc.length;
      kern_return_t err = vm_allocate(static_cast<vm_map_t>(mach_task_self()),
                                      reinterpret_cast<vm_address_t*>(&data_),
                                      vmAllocLength_,
                                      VM_FLAGS_ANYWHERE);
      if (err != KERN_SUCCESS) {
        data_ = nullptr;
      }
#else
      auto failure = posix_memalign(&data_, pageSize, desc.length);
      if (failure) {
        data_ = nullptr;
      }
#endif
    }

#endif
  } else if (const size_t roundedLength = (desc.length + 15) / 16 * 16;
             device.hasFeature(igl::DeviceFeatures::BindBytes) &&
             roundedLength <= getMaxBindBytesBytes(device)) {
    // Small enough for bindBytes(): no buffer to upload into and nothing in flight to stomp.
    length_ = static_cast<int>(roundedLength);
    useBindBytes_ = true;
    data_ = std::calloc(1, length_);
    createBuffer = false;
  } else {
    data_ = std::malloc(desc.length);
  }
  if (data_ == nullptr) {
    result.code = igl::Result::Code::RuntimeError;
    return;
  }
  if (createBuffer) {
    desc.data = data_;
    desc.type = igl::BufferDesc::BufferTypeBits::Uniform;
    desc.storage = igl::ResourceStorage::Shared;

    // bind() uploads the whole block into this buffer on every bind, so without a ring the CPU
    // overwrites bytes the GPU may still be reading for a frame that is in flight. A device that
    // implements the hint hands out one sub-allocation per in-flight frame instead; one that does
    // not keeps the single-slot behavior, so the hint is gated on the capability.
    if (device.hasFeature(igl::DeviceFeatures::BufferRing)) {
      desc.hint = igl::BufferDesc::BufferAPIHintBits::Ring;
    }

    // NoCopy is a BufferAPIHintBits value; it must never be ORed into desc.type, where its bit
    // aliases an unrelated BufferTypeBits entry. Routing it to desc.hint is not safe here either:
    // createBufferNoCopy() aliases desc.data with a nil deallocator, while ~ManagedUniformBuffer()
    // frees data_ with no queue to wait on, so a buffer still in flight would read freed memory.
    buffer_ = device.createBuffer(desc, &result);
  } else if (device.getBackendType() == igl::BackendType::OpenGL && !info.blockName.empty() &&
             device.hasFeature(igl::DeviceFeatures::UniformBlocks)) {
    // The OpenGL path normally binds each uniform individually, because SPIRV-Cross flattens
    // uniform blocks into plain uniforms. On GLSL ES 3.x the block is kept as a native UBO whose
    // members are NOT addressable via glGetUniformLocation() -- they must be bound through a
    // buffer. Create a uniform-block buffer so bind() can upload + bind the block as a UBO when the
    // linked program exposes it natively. It is left unused (per-uniform binding is used instead)
    // when the block was flattened. Gated on UniformBlocks so UBO-less contexts (e.g. GLES2) issue
    // no GL_UNIFORM_BUFFER calls and use the per-uniform fallback in bind() instead.
    const igl::BufferDesc uboBufferDesc{
        .type = igl::BufferDesc::BufferTypeBits::Uniform,
        .data = data_,
        .length = info.length,
        .storage = igl::ResourceStorage::Shared,
        .hint = igl::BufferDesc::BufferAPIHintBits::UniformBlock,
    };
    buffer_ = device.createBuffer(uboBufferDesc, &result);
  }
  if (uniformInfo.uniforms.size() > 8) {
    buildUniformLUT();
  }
}

ManagedUniformBuffer::~ManagedUniformBuffer() {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_DESTROY);
#if IGL_PLATFORM_IOS_SIMULATOR
  if (vmAllocLength_) {
    // if vmAllocLength_ is nonzero it implies we used vm_alloc to allocate the memory
    vm_deallocate(static_cast<vm_map_t>(mach_task_self()),
                  reinterpret_cast<vm_address_t>(data_),
                  vmAllocLength_);
  } else {
#endif
    std::free(data_);
#if IGL_PLATFORM_IOS_SIMULATOR
  }
#endif
}

bool ManagedUniformBuffer::bindOpenGLUniformBlock(int blockBindingPoint) {
  IGL_PROFILER_FUNCTION();
  if (blockBindingPoint < 0 || buffer_ == nullptr) {
    return false;
  }
  buffer_->upload(data_, igl::BufferRange(buffer_->getSizeInBytes(), 0));
  return true;
}

void ManagedUniformBuffer::bind(const igl::IDevice& device,
                                const igl::IRenderPipelineState& pipelineState,
                                igl::IRenderCommandEncoder& encoder) {
  IGL_PROFILER_FUNCTION();
  if (data_ == nullptr) {
    IGL_LOG_ERROR_ONCE("ManagedUniformBuffer::bind called with null data\n");
    return;
  }
  if (device.getBackendType() == igl::BackendType::OpenGL) {
#if IGL_BACKEND_OPENGL && !IGL_PLATFORM_MACCATALYST
    // When the linked program keeps `blockName` as a native uniform block (GLSL ES 3.x), its
    // members have no individual glGetUniformLocation; upload + bind the whole block as a UBO.
    // Otherwise (SPIRV-Cross flattened it to plain uniforms) fall through to per-uniform binding
    // below.
    const int blockBindingPoint =
        uniformInfo.blockName.empty()
            ? -1
            : pipelineState.getIndexByName(igl::genNameHandle(uniformInfo.blockName),
                                           igl::ShaderStage::Fragment);
    if (bindOpenGLUniformBlock(blockBindingPoint)) {
      encoder.bindBuffer(static_cast<uint32_t>(blockBindingPoint), buffer_.get());
      return;
    }
    for (auto& uniform : uniformInfo.uniforms) {
      // Since the backend is opengl, getIndexByName's igl::ShaderStage parameter is ignored and
      // will work when binding vertex/fragment
      // Might be optimized to use NameHandle
      uniform.location = pipelineState.getIndexByName(igl::genNameHandle(uniform.name),
                                                      igl::ShaderStage::Fragment);

      if (uniform.location >= 0) {
        encoder.bindUniform(uniform, data_);
      } else {
        IGL_LOG_ERROR_ONCE("The uniform %s was not found in shader\n", uniform.name.c_str());
      }
    }
#else
    IGL_DEBUG_ABORT("Should not use OpenGL backend on Mac Catalyst, use Metal instead\n");
#endif
  } else {
    if (useBindBytes_) {
      encoder.bindBytes(uniformInfo.index, igl::BindTarget::kAllGraphics, data_, length_);
    } else {
      // Need to ensure the latest data is present in the buffer
      // TODO: Have callers handle this when data has changed.
      void* data = data_;
      if (buffer_->acceptedApiHints() & igl::BufferDesc::BufferAPIHintBits::NoCopy) {
        data = nullptr;
      }
      buffer_->upload(data, {buffer_->getSizeInBytes(), 0});
      encoder.bindBuffer(uniformInfo.index, buffer_.get());
    }
  }
}

void ManagedUniformBuffer::bind(const igl::IDevice& device,
                                const igl::IComputePipelineState& pipelineState,
                                igl::IComputeCommandEncoder& encoder) {
  IGL_PROFILER_FUNCTION();
  if (device.getBackendType() == igl::BackendType::OpenGL) {
    // Bind a native uniform block (GLSL ES 3.x) as a UBO; otherwise bind per-uniform (see the
    // render-stage bind() above for details).
    const int blockBindingPoint = uniformInfo.blockName.empty()
                                      ? -1
                                      : static_cast<int>(pipelineState.getIndexByName(
                                            igl::genNameHandle(uniformInfo.blockName)));
    if (bindOpenGLUniformBlock(blockBindingPoint)) {
      encoder.bindBuffer(static_cast<uint32_t>(blockBindingPoint), buffer_.get());
      return;
    }
    for (auto& uniform : uniformInfo.uniforms) {
      uniform.location = pipelineState.getIndexByName(igl::genNameHandle(uniform.name));
      if (uniform.location >= 0) {
        encoder.bindUniform(uniform, data_);
      } else {
        IGL_LOG_ERROR_ONCE("The uniform %s was not found in shader\n", uniform.name.c_str());
      }
    }
  } else {
    if (useBindBytes_) {
      encoder.bindBytes(uniformInfo.index, data_, length_);
    } else {
      // Need to ensure the latest data is present in the buffer
      // TODO: Have callers handle this when data has changed.
      void* data = data_;
      if (buffer_->acceptedApiHints() & igl::BufferDesc::BufferAPIHintBits::NoCopy) {
        data = nullptr;
      }
      buffer_->upload(data, {buffer_->getSizeInBytes(), 0});
      encoder.bindBuffer(static_cast<uint32_t>(uniformInfo.index), buffer_.get());
    }
  }
}

void* ManagedUniformBuffer::getData() {
  return data_;
}

void ManagedUniformBuffer::buildUniformLUT() {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
  uniformLUT_ = std::make_unique<std::unordered_map<std::string,
                                                    size_t,
                                                    detail::TransparentStringHash,
                                                    detail::TransparentStringEqual>>();
  uniformLUT_->reserve(uniformInfo.uniforms.size());
  for (size_t i = 0; i < uniformInfo.uniforms.size(); ++i) {
    auto& uniform = uniformInfo.uniforms[i];
    uniformLUT_->emplace(uniform.name, i);
  }
}

namespace {
int findUniformByName(const std::vector<igl::UniformDesc>& uniforms, const char* name) {
  for (size_t i = 0; i < uniforms.size(); ++i) {
    if (std::strcmp(name, uniforms[i].name.c_str()) == 0) {
      return static_cast<int>(i);
    }
  }
  return -1;
}
} // namespace

int ManagedUniformBuffer::getIndex(const char* name) const {
  IGL_PROFILER_FUNCTION();
  if (uniformLUT_) {
    const auto search = uniformLUT_->find(std::string_view(name));
    return search != uniformLUT_->end() ? static_cast<int>(search->second) : -1;
  } else {
    return findUniformByName(uniformInfo.uniforms, name);
  }
}

bool ManagedUniformBuffer::updateData(const char* name, const void* data, size_t dataSize) {
  IGL_PROFILER_FUNCTION();
  IGL_DEBUG_ASSERT(name);

  const int index = getIndex(name);

  if (index >= 0) {
    auto& uniform = uniformInfo.uniforms[index];
    if (std::strcmp(name, uniform.name.c_str()) == 0) {
      // If dataSize is smaller than the expected size, we will just update as client requested.
      // This could mean the user knows only a portion of the uniform data needs updating
      // However, if dataSize is larger than or equal to what we expect for this uniform, we will
      // only copy data up to the expected data size for this uniform
      const size_t uniformDataSize = getUniformDataSizeInternal(uniform);
      if (dataSize > uniformDataSize) {
        dataSize = uniformDataSize;
#if IGL_DEBUG
        IGL_LOG_INFO_ONCE(
            "IGLU/ManagedBufferBuffer/updateData: dataSize is larger than expected. This could be "
            "benign. See comments in updateData for more details. \n");
#endif
      }
      char* ptr = reinterpret_cast<char*>(data_);
      checked_memcpy(ptr + uniform.offset, uniformDataSize, data, dataSize);
      return true;
    }
  }
#ifndef GTEST
  IGL_DEBUG_ABORT("call to updateData: uniform with name %s not found, skipping update\n", name);
#endif
  return false;
}

size_t ManagedUniformBuffer::getUniformDataSize(const char* name) {
  IGL_PROFILER_FUNCTION();
  const int index = getIndex(name);
  if (index >= 0) {
    return getUniformDataSizeInternal(uniformInfo.uniforms[index]);
  }
  return 0;
}

// return the type of the uniform
// return igl::UniformType::Invalid if name invalid
igl::UniformType ManagedUniformBuffer::getUniformType(const char* name) const {
  IGL_PROFILER_FUNCTION();
  const int index = getIndex(name);
  if (index >= 0) {
    return uniformInfo.uniforms[index].type;
  }
  return igl::UniformType::Invalid;
}

size_t ManagedUniformBuffer::getUniformDataSizeInternal(igl::UniformDesc& uniform) {
  IGL_PROFILER_FUNCTION();
  const size_t uniformDataSize = uniform.elementStride != 0
                                     ? uniform.numElements * uniform.elementStride
                                     : uniform.numElements * igl::sizeForUniformType(uniform.type);
  return uniformDataSize;
}

} // namespace iglu
