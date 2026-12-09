/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// @fb-only

#include <cmath>
#include <emscripten/html5.h>
#include <glm/ext.hpp>
#include <glm/glm.hpp>
#include <glm/gtc/random.hpp>
#include <samples/wasm/Common.h>
#include <igl/FPSCounter.h>
#include <igl/IGL.h>
#include <igl/ShaderCreator.h>
#include <igl/opengl/Device.h>
#include <igl/opengl/TextureBufferExternal.h>
#include <igl/opengl/webgl/Context.h>
#include <igl/opengl/webgl/Device.h>
#include <igl/opengl/webgl/PlatformDevice.h>

using namespace igl;
using glm::mat4;
using glm::vec2;
using glm::vec3;
using glm::vec4;

constexpr uint32_t kNumCubes = 16;
constexpr uint32_t kNumBufferedFrames = 3;
constexpr const char* codeVS = R"(#version 300 es
precision mediump float;

layout (location=0) in vec3 pos;
layout (location=1) in vec3 col;
layout (location=2) in vec2 st;
out vec3 color;
out vec2 uv;

layout(std140) uniform perFrame {
  mat4 proj;
  mat4 view;
};

layout(std140) uniform perObject {
  mat4 model;
};

void main() {
  mat4 proj = proj;
  mat4 view = view;
  mat4 model = model;
  gl_Position = proj * view * model * vec4(pos, 1.0);
  color = col;
  uv = st;
}
)";

constexpr const char* codeFS = R"(#version 300 es
precision mediump float;

in vec3 color;
in vec2 uv;
out vec4 out_FragColor;

uniform sampler2D texture0;
uniform sampler2D texture1;

void main() {

  vec4 t0 = texture(texture0, 2.0*uv);
  vec4 t1 = texture(texture1, uv);
  out_FragColor = vec4(color * (t0.rgb + t1.rgb), 1.0);
}
)";

vec3 axis_[kNumCubes];
std::shared_ptr<igl::opengl::webgl::Device> device_;
const char* canvas = "#canvas";
int width_ = 1024;
int height_ = 768;
igl::FPSCounter fps_;

std::shared_ptr<igl::IFramebuffer> framebuffer_;
std::shared_ptr<ICommandQueue> commandQueue_;
RenderPassDesc renderPass_;
FramebufferDesc framebufferDesc_;
std::shared_ptr<IRenderPipelineState> renderPipelineState_Mesh_;
std::shared_ptr<IBuffer> vb0_, ib0_;
std::vector<std::shared_ptr<IBuffer>> ubPerFrame_, ubPerObject_;
std::shared_ptr<IVertexInputState> vertexInput0_;
std::shared_ptr<IDepthStencilState> depthStencilState_;
std::shared_ptr<ITexture> texture0_, texture1_;
std::shared_ptr<ISamplerState> sampler_;

struct VertexPosUvw {
  vec3 position;
  vec3 color;
  vec2 uv;
};

struct UniformsPerFrame {
  mat4 proj;
  mat4 view;
};
struct alignas(256) UniformsPerObject {
  mat4 model;
};

const float half = 1.0f;

// UV-mapped cube with indices: 24 vertices, 36 indices
static VertexPosUvw vertexData0[] = {
    // top
    {.position = {-half, -half, +half}, .color = {0.0, 0.0, 1.0}, .uv = {0, 0}}, // 0
    {.position = {+half, -half, +half}, .color = {1.0, 0.0, 1.0}, .uv = {1, 0}}, // 1
    {.position = {+half, +half, +half}, .color = {1.0, 1.0, 1.0}, .uv = {1, 1}}, // 2
    {.position = {-half, +half, +half}, .color = {0.0, 1.0, 1.0}, .uv = {0, 1}}, // 3
    // bottom
    {.position = {-half, -half, -half}, .color = {1.0, 1.0, 1.0}, .uv = {0, 0}}, // 4
    {.position = {-half, +half, -half}, .color = {0.0, 1.0, 0.0}, .uv = {0, 1}}, // 5
    {.position = {+half, +half, -half}, .color = {1.0, 1.0, 0.0}, .uv = {1, 1}}, // 6
    {.position = {+half, -half, -half}, .color = {1.0, 0.0, 0.0}, .uv = {1, 0}}, // 7
    // left
    {.position = {+half, +half, -half}, .color = {1.0, 1.0, 0.0}, .uv = {1, 0}}, // 8
    {.position = {-half, +half, -half}, .color = {0.0, 1.0, 0.0}, .uv = {0, 0}}, // 9
    {.position = {-half, +half, +half}, .color = {0.0, 1.0, 1.0}, .uv = {0, 1}}, // 10
    {.position = {+half, +half, +half}, .color = {1.0, 1.0, 1.0}, .uv = {1, 1}}, // 11
    // right
    {.position = {-half, -half, -half}, .color = {1.0, 1.0, 1.0}, .uv = {0, 0}}, // 12
    {.position = {+half, -half, -half}, .color = {1.0, 0.0, 0.0}, .uv = {1, 0}}, // 13
    {.position = {+half, -half, +half}, .color = {1.0, 0.0, 1.0}, .uv = {1, 1}}, // 14
    {.position = {-half, -half, +half}, .color = {0.0, 0.0, 1.0}, .uv = {0, 1}}, // 15
    // front
    {.position = {+half, -half, -half}, .color = {1.0, 0.0, 0.0}, .uv = {0, 0}}, // 16
    {.position = {+half, +half, -half}, .color = {1.0, 1.0, 0.0}, .uv = {1, 0}}, // 17
    {.position = {+half, +half, +half}, .color = {1.0, 1.0, 1.0}, .uv = {1, 1}}, // 18
    {.position = {+half, -half, +half}, .color = {1.0, 0.0, 1.0}, .uv = {0, 1}}, // 19
    // back
    {.position = {-half, +half, -half}, .color = {0.0, 1.0, 0.0}, .uv = {1, 0}}, // 20
    {.position = {-half, -half, -half}, .color = {1.0, 1.0, 1.0}, .uv = {0, 0}}, // 21
    {.position = {-half, -half, +half}, .color = {0.0, 0.0, 1.0}, .uv = {0, 1}}, // 22
    {.position = {-half, +half, +half}, .color = {0.0, 1.0, 1.0}, .uv = {1, 1}}, // 23
};

static uint16_t indexData[] = {0,  1,  2,  2,  3,  0,  4,  5,  6,  6,  7,  4,
                               8,  9,  10, 10, 11, 8,  12, 13, 14, 14, 15, 12,
                               16, 17, 18, 18, 19, 16, 20, 21, 22, 22, 23, 20};

UniformsPerFrame perFrame;
UniformsPerObject perObject[kNumCubes];

static std::shared_ptr<ITexture> getNativeDrawable() {
  Result ret;
  auto platformDevice = static_cast<igl::IDevice*>(device_.get())
                            ->getPlatformDevice<igl::opengl::webgl::PlatformDevice>();

  IGL_DEBUG_ASSERT(platformDevice != nullptr);

  getRenderingBufferSize(width_, height_);
  std::shared_ptr<ITexture> drawable =
      platformDevice->createTextureFromNativeDrawable(width_, height_, &ret);

  IGL_DEBUG_ASSERT(ret.isOk(), ret.message.c_str());
  IGL_DEBUG_ASSERT(drawable != nullptr);

  return drawable;
}

static void createFramebuffer(const std::shared_ptr<ITexture>& nativeDrawable) {
  const FramebufferDesc framebufferDesc{.colorAttachments = {{.texture = nativeDrawable}}};
  framebuffer_ = device_->createFramebuffer(framebufferDesc, nullptr);

  IGL_DEBUG_ASSERT(framebuffer_);
}

bool initialize() {
  EmscriptenWebGLContextAttributes attrs;
  emscripten_webgl_init_context_attributes(&attrs);
  attrs.majorVersion = 3;
  attrs.minorVersion = 0;
  attrs.premultipliedAlpha = false;
  attrs.alpha = false;
  attrs.powerPreference = EM_WEBGL_POWER_PREFERENCE_DEFAULT;
  device_ = std::make_unique<igl::opengl::webgl::Device>(
      std::make_unique<::igl::opengl::webgl::Context>(attrs, canvas));

  auto platformDevice = static_cast<igl::IDevice*>(device_.get())
                            ->getPlatformDevice<igl::opengl::webgl::PlatformDevice>();

  getRenderingBufferSize(width_, height_);

  igl::TextureDesc depthDesc =
      igl::TextureDesc::new2D(igl::TextureFormat::Z_UNorm24, width_, height_, 0);
  depthDesc.usage = igl::TextureDesc::TextureUsageBits::Attachment;
  depthDesc.storage = igl::ResourceStorage::Private;
  auto depthTexture = device_->createTexture(depthDesc, nullptr);

  createFramebuffer(getNativeDrawable());

  renderPass_.colorAttachments.resize(1);
  renderPass_.colorAttachments[0] = igl::RenderPassDesc::ColorAttachmentDesc{};
  renderPass_.colorAttachments[0].loadAction = LoadAction::Clear;
  renderPass_.colorAttachments[0].storeAction = StoreAction::Store;
  renderPass_.colorAttachments[0].clearColor = {1.0f, 0.0f, 1.0f, 1.0f};
  renderPass_.depthAttachment.clearDepth = 1.0;

  renderPass_.depthAttachment.loadAction = LoadAction::DontCare;

  CommandQueueDesc desc{};
  commandQueue_ = device_->createCommandQueue(desc, nullptr);

  // Vertex buffer, Index buffer and Vertex Input. Buffers are allocated in GPU memory.
  vb0_ = device_->createBuffer(BufferDesc{.type = BufferDesc::BufferTypeBits::Vertex,
                                          .data = vertexData0,
                                          .length = sizeof(vertexData0),
                                          .storage = ResourceStorage::Private,
                                          .hint = 0,
                                          .debugName = "Buffer: vertex"},
                               nullptr);
  ib0_ = device_->createBuffer(BufferDesc{.type = BufferDesc::BufferTypeBits::Index,
                                          .data = indexData,
                                          .length = sizeof(indexData),
                                          .storage = ResourceStorage::Private,
                                          .hint = 0,
                                          .debugName = "Buffer: index"},
                               nullptr);

  // create Uniform buffers to store uniforms for 2 objects
  for (uint32_t i = 0; i != kNumBufferedFrames; i++) {
    ubPerFrame_.push_back(
        device_->createBuffer(BufferDesc{.type = BufferDesc::BufferTypeBits::Uniform,
                                         .data = &perFrame,
                                         .length = sizeof(UniformsPerFrame),
                                         .storage = ResourceStorage::Shared,
                                         .hint = BufferDesc::BufferAPIHintBits::UniformBlock,
                                         .debugName = "Buffer: uniforms (per frame)"},
                              nullptr));

    ubPerObject_.push_back(
        device_->createBuffer(BufferDesc{.type = BufferDesc::BufferTypeBits::Uniform,
                                         .data = perObject,
                                         .length = kNumCubes * sizeof(UniformsPerObject),
                                         .storage = ResourceStorage::Shared,
                                         .hint = BufferDesc::BufferAPIHintBits::UniformBlock,
                                         .debugName = "Buffer: uniforms (per object)"},
                              nullptr));
  }

  {
    const VertexInputStateDesc desc = {
        .numAttributes = 3,
        .attributes = {{.bufferIndex = 0,
                        .format = VertexAttributeFormat::Float3,
                        .offset = offsetof(VertexPosUvw, position),
                        .name = "pos",
                        .location = 0},
                       {.bufferIndex = 0,
                        .format = VertexAttributeFormat::Float3,
                        .offset = offsetof(VertexPosUvw, color),
                        .name = "col",
                        .location = 1},
                       {.bufferIndex = 0,
                        .format = VertexAttributeFormat::Float2,
                        .offset = offsetof(VertexPosUvw, uv),
                        .name = "st",
                        .location = 2}},
        .numInputBindings = 1,
        .inputBindings = {{.stride = sizeof(VertexPosUvw)}},
    };
    vertexInput0_ = device_->createVertexInputState(desc, nullptr);
  }

  {
    const DepthStencilStateDesc desc{
        .compareFunction = igl::CompareFunction::Less,
        .isDepthWriteEnabled = true,
    };
    depthStencilState_ = device_->createDepthStencilState(desc, nullptr);
  }

  {
    const uint32_t texWidth = 256;
    const uint32_t texHeight = 256;
    const TextureDesc desc = TextureDesc::new2D(igl::TextureFormat::RGBA_UNorm8,
                                                texWidth,
                                                texHeight,
                                                TextureDesc::TextureUsageBits::Sampled,
                                                "XOR pattern 1");
    texture0_ = device_->createTexture(desc, nullptr);
    std::vector<uint32_t> pixels(texWidth * texHeight);
    for (uint32_t y = 0; y != texHeight; y++) {
      for (uint32_t x = 0; x != texWidth; x++) {
        // create a XOR pattern 1
        pixels[y * texWidth + x] = 0xFF000000 + ((x ^ y) << 16) + ((x ^ y) << 8) + (x ^ y);
      }
    }
    texture0_->upload(TextureRangeDesc::new2D(0, 0, texWidth, texHeight), pixels.data());
  }

  {
    const uint32_t texWidth = 256;
    const uint32_t texHeight = 256;
    const TextureDesc desc = TextureDesc::new2D(igl::TextureFormat::RGBA_UNorm8,
                                                texWidth,
                                                texHeight,
                                                TextureDesc::TextureUsageBits::Sampled,
                                                "XOR pattern 2");
    texture1_ = device_->createTexture(desc, nullptr);
    std::vector<uint32_t> pixels(texWidth * texHeight);
    for (uint32_t y = 0; y != texHeight; y++) {
      for (uint32_t x = 0; x != texWidth; x++) {
        // create a XOR pattern 2
        pixels[y * texWidth + x] = 0x00FF0000 + ((x ^ y) << 16) + ((x ^ y) << 8) + (x ^ y);
      }
    }
    texture1_->upload(TextureRangeDesc::new2D(0, 0, texWidth, texHeight), pixels.data());
  }

  {
    igl::SamplerStateDesc desc = igl::SamplerStateDesc::newLinear();
    desc.addressModeU = igl::SamplerAddressMode::Repeat;
    desc.addressModeV = igl::SamplerAddressMode::Repeat;
    desc.debugName = "Sampler: linear";
    sampler_ = device_->createSamplerState(desc, nullptr);
  }

  // initialize random rotation axes for all cubes
  for (uint32_t i = 0; i != kNumCubes; i++) {
    axis_[i] = glm::sphericalRand(1.0f);
  }

  return true;
}

static void createRenderPipeline() {
  if (renderPipelineState_Mesh_) {
    return;
  }

  IGL_DEBUG_ASSERT(framebuffer_);
  RenderPipelineDesc desc;

  desc.targetDesc.colorAttachments.resize(1);
  desc.targetDesc.colorAttachments[0].textureFormat =
      framebuffer_->getColorAttachment(0)->getFormat();

  if (framebuffer_->getDepthAttachment()) {
    desc.targetDesc.depthAttachmentFormat = framebuffer_->getDepthAttachment()->getFormat();
  }

  desc.vertexInputState = vertexInput0_;
  desc.shaderStages = ShaderStagesCreator::fromModuleStringInput(
      *device_, codeVS, "main", "", codeFS, "main", "", nullptr);

  desc.frontFaceWinding = igl::WindingMode::Clockwise;
  desc.debugName = igl::genNameHandle("Pipeline: mesh");
  desc.fragmentUnitSamplerMap[0] = IGL_NAMEHANDLE("texture0");
  desc.fragmentUnitSamplerMap[1] = IGL_NAMEHANDLE("texture1");
  desc.uniformBlockBindingMap[0] = {std::make_pair(IGL_NAMEHANDLE("PerFrame"), igl::NameHandle{})};
  desc.uniformBlockBindingMap[1] = {std::make_pair(IGL_NAMEHANDLE("PerObject"), igl::NameHandle{})};

  renderPipelineState_Mesh_ = device_->createRenderPipeline(desc, nullptr);
}

void onDraw(void*) {
  static uint32_t frameIndex = 0;
  static float time_ = 0.0f;
  // from igl/shell/renderSessions/Textured3DCubeSession.cpp
  const float fov = float(45.0f * (M_PI / 180.0f));
  const float aspectRatio = static_cast<float>(width_) / static_cast<float>(height_);
  perFrame.proj = glm::perspectiveLH(fov, aspectRatio, 0.1f, 500.0f);
  // place a "camera" behind the cubes, the distance depends on the total number of cubes
  perFrame.view =
      glm::translate(mat4(1.0f), vec3(0.0f, 0.0f, std::sqrt(kNumCubes / 16) * 20.0f * half));
  ubPerFrame_[frameIndex]->upload(&perFrame, igl::BufferRange(sizeof(perFrame)));

  // rotate cubes around random axes
  for (uint32_t i = 0; i != kNumCubes; i++) {
    const float direction = std::pow(-1, static_cast<float>(i + 1));
    const uint32_t cubesInLine = static_cast<uint32_t>(std::sqrt(kNumCubes));
    const vec3 offset = vec3(-1.5f * std::sqrt(kNumCubes) + 4.0f * (i % cubesInLine),
                             -1.5f * std::sqrt(kNumCubes) + 4.0f * (i / cubesInLine),
                             0);
    perObject[i].model =
        glm::rotate(glm::translate(mat4(1.0f), offset), direction * time_, axis_[i]);
  }

  ubPerObject_[frameIndex]->upload(&perObject, igl::BufferRange(sizeof(perObject)));

  // Command buffers (1-N per thread): create, submit and forget
  CommandBufferDesc cbDesc;
  std::shared_ptr<ICommandBuffer> buffer = commandQueue_->createCommandBuffer(cbDesc, nullptr);

  const igl::Viewport viewport = {.x = 0.0f,
                                  .y = 0.0f,
                                  .width = static_cast<float>(width_),
                                  .height = static_cast<float>(height_),
                                  .minDepth = 0.0f,
                                  .maxDepth = +1.0f};
  const igl::ScissorRect scissor = {.x = 0,
                                    .y = 0,
                                    .width = static_cast<uint32_t>(width_),
                                    .height = static_cast<uint32_t>(height_)};

  // This will clear the framebuffer
  const auto commands = buffer->createRenderCommandEncoder(renderPass_, framebuffer_);

  commands->bindRenderPipelineState(renderPipelineState_Mesh_);
  commands->bindViewport(viewport);
  commands->bindScissorRect(scissor);
  commands->pushDebugGroupLabel("Render Mesh", igl::Color(1, 0, 0));
  commands->bindVertexBuffer(0, *vb0_);
  commands->bindDepthStencilState(depthStencilState_);
  commands->bindBuffer(0, ubPerFrame_[frameIndex].get());
  commands->bindTexture(0, igl::BindTarget::kFragment, texture0_.get());
  commands->bindTexture(1, igl::BindTarget::kFragment, texture1_.get());
  commands->bindSamplerState(0, igl::BindTarget::kFragment, sampler_.get());
  commands->bindIndexBuffer(*ib0_, IndexFormat::UInt16);
  // Draw 2 cubes: we use uniform buffer to update matrices
  for (uint32_t i = 0; i != kNumCubes; i++) {
    commands->bindBuffer(1, ubPerObject_[frameIndex].get(), i * sizeof(UniformsPerObject));
    commands->drawIndexed(3u * 6u * 2u);
  }
  commands->popDebugGroupLabel();
  commands->endEncoding();

  buffer->present(getNativeDrawable());

  commandQueue_->submit(*buffer);

  frameIndex = (frameIndex + 1) % kNumBufferedFrames;
  time_ += 0.001;
}

int main(int argc, char* argv[]) {
  if (initialize()) {
    createRenderPipeline();
    auto context = static_cast<igl::opengl::webgl::Context*>(&device_->getContext());
    context->setCanvasBufferSize(width_, height_);
    emscripten_set_main_loop_arg(onDraw, 0, 0, 1);
    while (1) {
      onDraw(0);
    }
  }
  return EXIT_FAILURE; // not reached
}
