/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include "data/ShaderData.h"
#include "data/VertexIndexData.h"
#include "util/Common.h"
#include "util/TextureValidationHelpers.h"

#include <IGLU/managedUniformBuffer/ManagedUniformBuffer.h>
#include <array>
#include <cstring>
#include <glm/ext/vector_float4.hpp>
#include <string>
#include <vector>
#include <igl/NameHandle.h>

namespace igl::tests {

// Picking this just to match the texture we will use. If you use a different
// size texture, then you will have to either create a new offscreenTexture_
// and the framebuffer object in your test, so know exactly what the end result
// would be after sampling
constexpr size_t kOffscreenTexWidth = 2;
constexpr size_t kOffscreenTexHeight = 2;

struct VertexUniforms {
  glm::vec4 viewDirection = glm::vec4(0.0);
};
//
// TextureTest
//
// Test fixture for all the tests in this file. Takes care of common
// initialization and allocating of common resources.
//
class TextureCubeTest : public ::testing::Test {
 private:
 public:
  TextureCubeTest() = default;

  std::shared_ptr<iglu::ManagedUniformBuffer> createVertexUniformBuffer(IDevice& device,
                                                                        Result* /*result*/) {
    std::shared_ptr<iglu::ManagedUniformBuffer> vertUniformBuffer = nullptr;

    const iglu::ManagedUniformBufferInfo info = {
        .index = 1,
        .length = sizeof(VertexUniforms),
        .uniforms = {
            UniformDesc{
                .name = "view",
                .type = UniformType::Float4,
                .offset = offsetof(VertexUniforms, viewDirection),
            },
        }};

    vertUniformBuffer = std::make_shared<iglu::ManagedUniformBuffer>(device, info);

    IGL_DEBUG_ASSERT(vertUniformBuffer->result.isOk());

    return vertUniformBuffer;
  }

  //
  // SetUp()
  //
  // This function sets up a render pass and a graphics pipeline descriptor
  // so it is ready to render a simple quad with an input texture to an
  // offscreen texture.
  //
  // The actual creation of the graphics pipeline state object is left
  // to each test so that tests can replace the default settings with
  // something more appropriate.
  //
  void SetUp() override {
    setDebugBreakEnabled(false);

    util::createDeviceAndQueue(iglDev_, cmdQueue_);
    ASSERT_TRUE(iglDev_ != nullptr);
    ASSERT_TRUE(cmdQueue_ != nullptr);

    const TextureDesc texDesc = TextureDesc::new2D(TextureFormat::RGBA_UNorm8,
                                                   kOffscreenTexWidth,
                                                   kOffscreenTexHeight,
                                                   TextureDesc::TextureUsageBits::Sampled |
                                                       TextureDesc::TextureUsageBits::Attachment,
                                                   "TextureCubeTest::SetUp::offscreenTexture");
    Result ret;
    offscreenTexture_ = iglDev_->createTexture(texDesc, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(offscreenTexture_ != nullptr);

    // Create framebuffer using the offscreen texture
    const FramebufferDesc framebufferDesc{.colorAttachments = {{.texture = offscreenTexture_}}};
    framebuffer_ = iglDev_->createFramebuffer(framebufferDesc, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(framebuffer_ != nullptr);

    // Initialize render pass descriptor
    renderPass_ = {
        .colorAttachments = {{.loadAction = LoadAction::Clear,
                              .storeAction = StoreAction::Store,
                              .clearColor = {0.0, 0.0, 0.0, 1.0}}},
    };

    // Initialize shader stages
    std::unique_ptr<IShaderStages> stages;
    if (iglDev_->getBackendType() == BackendType::OpenGL) {
      util::createShaderStages(iglDev_,
                               data::shader::kOglSimpleVertShaderCube,
                               data::shader::kShaderFunc,
                               data::shader::kOglSimpleFragShaderCube,
                               data::shader::kShaderFunc,
                               stages);
    } else if (iglDev_->getBackendType() == BackendType::Metal) {
      util::createShaderStages(iglDev_,
                               data::shader::kMtlSimpleShaderCube,
                               data::shader::kSimpleVertFunc,
                               data::shader::kSimpleFragFunc,
                               stages);
    } else if (iglDev_->getBackendType() == BackendType::Vulkan) {
      util::createShaderStages(iglDev_,
                               data::shader::kVulkanSimpleVertShaderCube,
                               data::shader::kShaderFunc,
                               data::shader::kVulkanSimpleFragShaderCube,
                               data::shader::kShaderFunc,
                               stages);
    } else if (iglDev_->getBackendType() == BackendType::D3D12) {
      util::createShaderStages(iglDev_,
                               data::shader::kD3D12SimpleVertShaderCube,
                               data::shader::kShaderFunc,
                               data::shader::kD3D12SimpleFragShaderCube,
                               data::shader::kShaderFunc,
                               stages);
    } else if (iglDev_->getBackendType() == BackendType::WebGPU) {
      util::createShaderStages(iglDev_,
                               data::shader::kWgslSimpleVertShaderCube,
                               data::shader::kShaderFunc,
                               data::shader::kWgslSimpleFragShaderCube,
                               data::shader::kShaderFunc,
                               stages);
    } else {
      ASSERT_TRUE(false);
    }

    shaderStages_ = std::move(stages);

    // Initialize input to vertex shader
    // numAttributes has to equal numInputBindings when using more than one buffer
    const VertexInputStateDesc inputDesc{
        .numAttributes = 2,
        .attributes = {{.bufferIndex = data::shader::kSimplePosIndex,
                        .format = VertexAttributeFormat::Float4,
                        .offset = 0,
                        .name = std::string(data::shader::kSimplePos),
                        .location = 0},
                       {.bufferIndex = data::shader::kSimpleUvIndex,
                        .format = VertexAttributeFormat::Float2,
                        .offset = 0,
                        .name = std::string(data::shader::kSimpleUv),
                        .location = 1}},
        .numInputBindings = 2,
        .inputBindings = {{.stride = sizeof(float) * 4}, {.stride = sizeof(float) * 2}},
    };

    vertexInputState_ = iglDev_->createVertexInputState(inputDesc, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(vertexInputState_ != nullptr);

    // Initialize index buffer
    BufferDesc bufDesc;

    bufDesc.type = BufferDesc::BufferTypeBits::Index;
    bufDesc.data = data::vertex_index::kQuadInd.data();
    bufDesc.length = sizeof(data::vertex_index::kQuadInd);

    ib_ = iglDev_->createBuffer(bufDesc, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(ib_ != nullptr);

    // Initialize vertex and sampler buffers
    bufDesc.type = BufferDesc::BufferTypeBits::Vertex;
    bufDesc.data = data::vertex_index::kQuadVert.data();
    bufDesc.length = sizeof(data::vertex_index::kQuadVert);

    vb_ = iglDev_->createBuffer(bufDesc, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(vb_ != nullptr);

    // Initialize UV data and sampler buffer
    bufDesc.type = BufferDesc::BufferTypeBits::Vertex;
    bufDesc.data = data::vertex_index::kQuadUv.data();
    bufDesc.length = sizeof(data::vertex_index::kQuadUv);

    uv_ = iglDev_->createBuffer(bufDesc, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(uv_ != nullptr);

    // Initialize sampler state
    const SamplerStateDesc samplerDesc;
    samp_ = iglDev_->createSamplerState(samplerDesc, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(samp_ != nullptr);

    // Initialize Graphics Pipeline Descriptor, but leave the creation
    // to the individual tests in case further customization is required
    renderPipelineDesc_ = {
        .vertexInputState = vertexInputState_,
        .shaderStages = shaderStages_,
        .targetDesc = {.colorAttachments = {{.textureFormat = offscreenTexture_->getFormat()}}},
        .cullMode = CullMode::Disabled,
        .fragmentUnitSamplerMap = {{textureUnit_, IGL_NAMEHANDLE(data::shader::kSimpleSampler)}},
    };
  }

  void TearDown() override {}

  // Member variables
 protected:
  std::shared_ptr<IDevice> iglDev_;
  std::shared_ptr<ICommandQueue> cmdQueue_;
  std::shared_ptr<ICommandBuffer> cmdBuf_;
  CommandBufferDesc cbDesc_ = {};

  RenderPassDesc renderPass_;
  std::shared_ptr<ITexture> offscreenTexture_;
  std::shared_ptr<IFramebuffer> framebuffer_;

  // Currently it is left to individual tests to initialize this
  std::shared_ptr<ITexture> inputTexture_;

  std::shared_ptr<IShaderStages> shaderStages_;

  std::shared_ptr<IVertexInputState> vertexInputState_;
  std::shared_ptr<IBuffer> vb_, uv_, ib_;

  std::shared_ptr<ISamplerState> samp_;

  RenderPipelineDesc renderPipelineDesc_;

  VertexUniforms vertexUniforms_;

  size_t textureUnit_ = 0;
};

constexpr uint32_t kR = 0x1F00001F;
constexpr uint32_t kG = 0x002F002F;
constexpr uint32_t kB = 0x00003F4F;
constexpr uint32_t kC = 0x004F5F3F;
constexpr uint32_t kM = 0x6F007F4F;
constexpr uint32_t kY = 0x8F9F005F;

// clang-format off
constexpr std::array<uint32_t, 30> kTextureData = {
  kR, kR, kR, kR,                     // Base Mip, Face 0
  kG, kG, kG, kG,                     // Base Mip, Face 1
  kB, kB, kB, kB,                     // Base Mip, Face 2
  kR | kB, kR | kB, kR | kB, kR | kB, // Base Mip, Face 3
  kR | kG, kR | kG, kR | kG, kR | kG, // Base Mip, Face 4
  kB | kG, kB | kG, kB | kG, kB | kG, // Base Mip, Face 5
  kC,                                 // Mip 1, Face 0
  kM,                                 // Mip 1, Face 1
  kY,                                 // Mip 1, Face 2
  kC | kM,                            // Mip 1, Face 3
  kC | kY,                            // Mip 1, Face 4
  kM | kY,                            // Mip 1, Face 5
};
// clang-format on

constexpr std::array<const uint32_t*, 6> kBaseMipTextureFaceData{
    kTextureData.data() + 0,
    kTextureData.data() + 4,
    kTextureData.data() + 8,
    kTextureData.data() + 12,
    kTextureData.data() + 16,
    kTextureData.data() + 20,
};

constexpr std::array<const uint32_t*, 6> kMip1TextureFaceData{
    kTextureData.data() + 24,
    kTextureData.data() + 25,
    kTextureData.data() + 26,
    kTextureData.data() + 27,
    kTextureData.data() + 28,
    kTextureData.data() + 29,
};

//
// Test uploading cube maps
//
// Create a cube map texture and upload different solid color into each face. Then verify the color
// of each face.
//
namespace {

const std::array<glm::vec4, 6> kViewDirection = {glm::vec4{1.0f, 0.0f, 0.0f, 0.0f},
                                                 glm::vec4{-1.0f, 0.0f, 0.0f, 0.0f},
                                                 glm::vec4{0.0f, 1.0f, 0.0f, 0.0f},
                                                 glm::vec4{0.0f, -1.0f, 0.0f, 0.0f},
                                                 glm::vec4{0.0f, 0.0f, 1.0f, 0.0f},
                                                 glm::vec4{0.0f, 0.0f, -1.0f, 0.0f}};
void runUploadTest(IDevice& device, ICommandQueue& cmdQueue, bool singleUpload) {
  Result ret;

  //--------------------
  // Create cube texture
  //--------------------
  const TextureDesc texDesc = TextureDesc::newCube(TextureFormat::RGBA_UNorm8,
                                                   kOffscreenTexWidth,
                                                   kOffscreenTexHeight,
                                                   TextureDesc::TextureUsageBits::Sampled |
                                                       TextureDesc::TextureUsageBits::Attachment,
                                                   "runUploadTest()::tex");
  auto tex = device.createTexture(texDesc, &ret);
  ASSERT_EQ(ret.code, Result::Code::Ok) << ret.message;
  ASSERT_TRUE(tex != nullptr);

  //---------------------------------------------------------------------
  // Upload pixel data and validate faces
  //---------------------------------------------------------------------
  if (singleUpload) {
    for (size_t face = 0; face < 6; ++face) {
      ASSERT_TRUE(tex->upload(tex->getFullRange(0), kTextureData.data()).isOk());
    }
  } else {
    for (size_t face = 0; face < 6; ++face) {
      ASSERT_TRUE(
          tex->upload(tex->getCubeFaceRange(face, 0), kBaseMipTextureFaceData[face]).isOk());
    }
  }

  for (size_t face = 0; face < 6; ++face) {
    const auto faceStr = "Face " + std::to_string(face);
    util::validateUploadedTextureRange(device,
                                       cmdQueue,
                                       tex,
                                       tex->getCubeFaceRange(face),
                                       kBaseMipTextureFaceData[face],
                                       faceStr.c_str());
  }
}
} // namespace

TEST_F(TextureCubeTest, UploadSingleUpload) {
  runUploadTest(*iglDev_, *cmdQueue_, true);
}

TEST_F(TextureCubeTest, UploadFaceByFace) {
  runUploadTest(*iglDev_, *cmdQueue_, false);
}

//
// Test uploading cube maps including mipmaps
//
namespace {
void runUploadToMipTest(IDevice& device, ICommandQueue& cmdQueue, bool singleUpload) {
  Result ret;

  //------------------------------------
  // Create cube texture with mip levels
  //------------------------------------
  TextureDesc texDesc = TextureDesc::newCube(TextureFormat::RGBA_UNorm8,
                                             kOffscreenTexWidth,
                                             kOffscreenTexWidth,
                                             TextureDesc::TextureUsageBits::Sampled |
                                                 TextureDesc::TextureUsageBits::Attachment,
                                             "runUploadToMipTest()::tex");
  texDesc.numMipLevels = 2;
  auto tex = device.createTexture(texDesc, &ret);
  ASSERT_EQ(ret.code, Result::Code::Ok) << ret.message;
  ASSERT_TRUE(tex != nullptr);

  //---------------------------------------------------------------------
  // Upload pixel data and validate faces
  //---------------------------------------------------------------------
  if (singleUpload) {
    ASSERT_TRUE(tex->upload(tex->getFullRange(0, 2), kTextureData.data()).isOk());
  } else {
    ASSERT_TRUE(tex->upload(tex->getFullRange(0, 1), kTextureData.data()).isOk());
    ASSERT_TRUE(tex->upload(tex->getFullRange(1, 1), kMip1TextureFaceData[0]).isOk());
  }

  for (size_t mipLevel = 0; mipLevel < 2; ++mipLevel) {
    for (size_t face = 0; face < 6; ++face) {
      const auto faceStr = "MipLevel " + std::to_string(mipLevel) + ";Face " + std::to_string(face);
      util::validateUploadedTextureRange(device,
                                         cmdQueue,
                                         tex,
                                         tex->getCubeFaceRange(face, mipLevel),
                                         mipLevel == 0 ? kBaseMipTextureFaceData[face]
                                                       : kMip1TextureFaceData[face],
                                         faceStr.c_str());
    }
  }
}
} // namespace

TEST_F(TextureCubeTest, UploadToMipSingleUpload) {
  runUploadToMipTest(*iglDev_, *cmdQueue_, true);
}

TEST_F(TextureCubeTest, UploadToMipLevelByLevel) {
  runUploadToMipTest(*iglDev_, *cmdQueue_, false);
}

//
// Test uploading a block-compressed cube map one region at a time
//
// Each 8 x 8 face is first written whole in its own color, and every face is checked. Then the
// faces get their regions, in the reverse face order: a 4 x 4 region at (4, 4), one at (4, 0), and
// a 4 x 8 region of two blocks at (0, 0). After each face, every face is checked again: the faces
// done so far show their regions, the others still their whole-face color. Each 4 x 4 block is
// sampled at its texel (1, 2).
//
namespace {

struct Rgb {
  uint8_t r{};
  uint8_t g{};
  uint8_t b{};
};

// Each value is 17 * n + 2 for an odd 4-bit n: the value an ETC2 block decodes to, and odd, the
// value a BC7 block decodes to.
constexpr std::array<uint8_t, 6> kChannelValues = {19, 53, 87, 155, 189, 223};

// The color of block `block` (0 to 3, row by row) of face `face` once its regions are written.
// Its green is one of the first four values, so no region color has the green of faceColor().
Rgb regionColor(size_t face, size_t block) {
  return Rgb{
      .r = kChannelValues[face],
      .g = kChannelValues[block],
      .b = kChannelValues[(face + block) % kChannelValues.size()],
  };
}

// The color face `face` is written in whole: green 189, which no region color has.
Rgb faceColor(size_t face) {
  return Rgb{
      .r = kChannelValues[face],
      .g = kChannelValues[4],
      .b = kChannelValues[face],
  };
}

// One 4 x 4 block that decodes to `color`, opaque, at every texel. An ETC2 block is the first 8
// bytes. A BC7 block uses all 16: its endpoints are `color` - 2 and `color` + 2, and index 7
// (weight 30 of 64) between them decodes to `color` exactly, so a block whose last 8 bytes are lost
// decodes to another color.
std::array<uint8_t, 16> colorBlock(TextureFormat format, Rgb color) {
  std::array<uint8_t, 16> block{};
  if (format == TextureFormat::RGB8_ETC2) {
    // Individual mode, both halves with base color (n_r, n_g, n_b) and modifier table 0; every
    // pixel index is 0, which adds 2 to each expanded channel 17 * n.
    const auto nibbles = [](uint8_t value) {
      const uint8_t n = (value - 2) / 17;
      return static_cast<uint8_t>((n << 4) | n);
    };
    block[0] = nibbles(color.r);
    block[1] = nibbles(color.g);
    block[2] = nibbles(color.b);
    return block;
  }
  // BC7 mode 6: 7 bits per channel and endpoint, both p-bits 1 (every value is odd), every index
  // 7: (34 * (c - 2) + 30 * (c + 2) + 32) / 64 = c. Alpha is 255 at both endpoints.
  uint64_t low = uint64_t{1} << 6;
  int bit = 7;
  for (const uint8_t value : {color.r, color.g, color.b}) {
    low |= static_cast<uint64_t>((value - 2) >> 1) << bit;
    low |= static_cast<uint64_t>((value + 2) >> 1) << (bit + 7);
    bit += 14;
  }
  low |= uint64_t{127} << bit;
  low |= uint64_t{127} << (bit + 7);
  low |= uint64_t{1} << 63;
  // Bit 64 is the p-bit of endpoint 1, bits 65-67 the anchor index and bits 68-127 the other 15.
  uint64_t high = 1 | (uint64_t{7} << 1);
  for (int texel = 1; texel < 16; ++texel) {
    high |= uint64_t{7} << (4 * texel);
  }
  for (size_t i = 0; i < 8; ++i) {
    block[i] = static_cast<uint8_t>(low >> (8 * i));
    block[8 + i] = static_cast<uint8_t>(high >> (8 * i));
  }
  return block;
}

// A direction that samples the center of texel (x, y) of `face` of an 8 x 8 cube, from the cube
// map face selection table: s = (sc / |ma| + 1) / 2 and t = (tc / |ma| + 1) / 2.
glm::vec4 directionToTexel(size_t face, uint32_t x, uint32_t y) {
  const float u = (2.0f * static_cast<float>(x) + 1.0f) / 8.0f - 1.0f;
  const float v = (2.0f * static_cast<float>(y) + 1.0f) / 8.0f - 1.0f;
  switch (face) {
  case 0: // +X: sc = -z, tc = -y
    return {1.0f, -v, -u, 0.0f};
  case 1: // -X: sc = +z, tc = -y
    return {-1.0f, -v, u, 0.0f};
  case 2: // +Y: sc = +x, tc = +z
    return {u, 1.0f, v, 0.0f};
  case 3: // -Y: sc = +x, tc = -z
    return {u, -1.0f, -v, 0.0f};
  case 4: // +Z: sc = +x, tc = -y
    return {u, -v, 1.0f, 0.0f};
  default: // -Z: sc = -x, tc = -y
    return {-u, -v, -1.0f, 0.0f};
  }
}

} // namespace

// @fb-only
// @fb-only
TEST_F(TextureCubeTest, UploadCompressedFaceRegions) {
  if (iglDev_->getBackendType() == BackendType::D3D12) {
    // D3D12 sizes a block-compressed region upload from the whole subresource.
    // @fb-only
    GTEST_SKIP() << "D3D12 region uploads of block-compressed textures are not supported";
  }
  TextureFormat format = TextureFormat::Invalid;
  for (const TextureFormat candidate :
       {TextureFormat::RGB8_ETC2, TextureFormat::RGBA_BC7_UNORM_4x4}) {
    if (contains(iglDev_->getTextureFormatCapabilities(candidate),
                 ICapabilities::TextureFormatCapabilityBits::Sampled)) {
      format = candidate;
      break;
    }
  }
  if (format == TextureFormat::Invalid) {
    GTEST_SKIP() << "The device samples neither ETC2 nor BC7";
  }
  const size_t blockBytes = TextureFormatProperties::fromTextureFormat(format).bytesPerBlock;

  // With Storage, the OpenGL backend allocates the cube with glTexStorage2D(), and every upload,
  // whole faces included, is a sub-image upload. Without it, a device that cannot create empty
  // compressed levels (OpenGL ES here) gives a face its storage with its first whole-face upload.
  std::vector<TextureDesc::TextureUsage> usages = {TextureDesc::TextureUsageBits::Sampled};
  if (contains(iglDev_->getTextureFormatCapabilities(format),
               ICapabilities::TextureFormatCapabilityBits::Storage)) {
    usages.push_back(TextureDesc::TextureUsageBits::Sampled |
                     TextureDesc::TextureUsageBits::Storage);
  }

  Result ret;
  const auto pipelineState = iglDev_->createRenderPipeline(renderPipelineDesc_, &ret);
  ASSERT_EQ(ret.code, Result::Code::Ok);
  ASSERT_TRUE(pipelineState != nullptr);

  // Samples texel (1, 2) of block `block` of `face` and expects `color`.
  const auto expectBlock = [&](size_t face, size_t block, Rgb color, const std::string& when) {
    const uint32_t x = static_cast<uint32_t>(block % 2) * 4;
    const uint32_t y = static_cast<uint32_t>(block / 2) * 4;
    Result result;
    cmdBuf_ = cmdQueue_->createCommandBuffer(cbDesc_, &result);
    ASSERT_EQ(result.code, Result::Code::Ok);
    ASSERT_TRUE(cmdBuf_ != nullptr);

    auto cmds = cmdBuf_->createRenderCommandEncoder(renderPass_, framebuffer_);
    cmds->bindVertexBuffer(data::shader::kSimplePosIndex, *vb_);
    cmds->bindVertexBuffer(data::shader::kSimpleUvIndex, *uv_);
    cmds->bindRenderPipelineState(pipelineState);
    cmds->bindTexture(textureUnit_, BindTarget::kFragment, inputTexture_.get());
    cmds->bindSamplerState(textureUnit_, BindTarget::kFragment, samp_.get());

    auto vertUniformBuffer = createVertexUniformBuffer(*iglDev_, &result);
    ASSERT_TRUE(result.isOk());
    vertexUniforms_.viewDirection = directionToTexel(face, x + 1, y + 2);
    *static_cast<VertexUniforms*>(vertUniformBuffer->getData()) = vertexUniforms_;
    vertUniformBuffer->bind(*iglDev_, *pipelineState, *cmds);

    cmds->bindIndexBuffer(*ib_, IndexFormat::UInt16);
    cmds->drawIndexed(6);
    cmds->endEncoding();
    cmdQueue_->submit(*cmdBuf_);
    cmdBuf_->waitUntilCompleted();

    const uint32_t texel =
        0xFF000000u | (uint32_t{color.b} << 16) | (uint32_t{color.g} << 8) | uint32_t{color.r};
    const std::array<uint32_t, kOffscreenTexWidth * kOffscreenTexHeight> expected = {
        texel, texel, texel, texel};
    const auto what = when + ": face " + std::to_string(face) + ", block (" + std::to_string(x) +
                      ", " + std::to_string(y) + ")";
    util::validateFramebufferTexture(
        *iglDev_, *cmdQueue_, *framebuffer_, expected.data(), what.c_str());
  };
  // Expects the faces from `firstRegionFace` on to show their regions, the others their color.
  const auto expectFaces = [&](size_t firstRegionFace, const std::string& when) {
    for (size_t face = 0; face < 6; ++face) {
      for (size_t block = 0; block < 4; ++block) {
        expectBlock(face,
                    block,
                    face >= firstRegionFace ? regionColor(face, block) : faceColor(face),
                    when);
      }
    }
  };

  for (const TextureDesc::TextureUsage usage : usages) {
    SCOPED_TRACE("usage " + std::to_string(usage));
    inputTexture_ = iglDev_->createTexture(TextureDesc::newCube(format, 8, 8, usage), &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok) << ret.message;
    ASSERT_TRUE(inputTexture_ != nullptr);

    for (size_t face = 0; face < 6; ++face) {
      const auto block = colorBlock(format, faceColor(face));
      std::vector<uint8_t> faceBlocks(4 * blockBytes);
      for (size_t i = 0; i < faceBlocks.size(); ++i) {
        faceBlocks[i] = block[i % blockBytes];
      }
      ret = inputTexture_->upload(inputTexture_->getCubeFaceRange(face), faceBlocks.data());
      ASSERT_EQ(ret.code, Result::Code::Ok) << "face " << face << ": " << ret.message;
    }
    expectFaces(6, "whole faces");

    for (size_t face = 6; face-- > 0;) {
      // Block 3, then block 1, then blocks 0 and 2 as one 4 x 8 region.
      for (const size_t block : {size_t{3}, size_t{1}}) {
        const uint32_t x = static_cast<uint32_t>(block % 2) * 4;
        const uint32_t y = static_cast<uint32_t>(block / 2) * 4;
        const auto data = colorBlock(format, regionColor(face, block));
        ret = inputTexture_->upload(TextureRangeDesc::new2D(x, y, 4, 4).atFace(face), data.data());
        ASSERT_EQ(ret.code, Result::Code::Ok)
            << "face " << face << ", region (" << x << ", " << y << "): " << ret.message;
      }
      const auto top = colorBlock(format, regionColor(face, 0));
      const auto bottom = colorBlock(format, regionColor(face, 2));
      std::vector<uint8_t> column(top.begin(),
                                  top.begin() + static_cast<std::ptrdiff_t>(blockBytes));
      column.insert(
          column.end(), bottom.begin(), bottom.begin() + static_cast<std::ptrdiff_t>(blockBytes));
      ret = inputTexture_->upload(TextureRangeDesc::new2D(0, 0, 4, 8).atFace(face), column.data());
      ASSERT_EQ(ret.code, Result::Code::Ok)
          << "face " << face << ", region (0, 0) of 4 x 8: " << ret.message;
      expectFaces(face, "after the regions of face " + std::to_string(face));
    }
  }
}

//
// Texture Passthrough Test - Sample From Cube
//
// This test uses a simple shader to copy a face of the input cube texture to an
// output texture that matches the size of the input texture face
//
TEST_F(TextureCubeTest, PassthroughSampleFromCube) {
  Result ret;
  std::shared_ptr<IRenderPipelineState> pipelineState;

  //-------------------------------------
  // Create input texture and upload data
  //-------------------------------------
  const TextureDesc texDesc =
      TextureDesc::newCube(TextureFormat::RGBA_UNorm8,
                           kOffscreenTexWidth,
                           kOffscreenTexHeight,
                           TextureDesc::TextureUsageBits::Sampled,
                           "TextureCubeTest::Passthrough_SampleFromCube::inputTexture_");
  inputTexture_ = iglDev_->createTexture(texDesc, &ret);
  ASSERT_EQ(ret.code, Result::Code::Ok);
  ASSERT_TRUE(inputTexture_ != nullptr);

  const auto rangeDesc = TextureRangeDesc::new2D(0, 0, kOffscreenTexWidth, kOffscreenTexHeight);

  ASSERT_TRUE(inputTexture_
                  ->upload(rangeDesc.atFace(igl::TextureCubeFace::PosX), kBaseMipTextureFaceData[0])
                  .isOk());
  ASSERT_TRUE(inputTexture_
                  ->upload(rangeDesc.atFace(igl::TextureCubeFace::NegX), kBaseMipTextureFaceData[1])
                  .isOk());
  ASSERT_TRUE(inputTexture_
                  ->upload(rangeDesc.atFace(igl::TextureCubeFace::PosY), kBaseMipTextureFaceData[2])
                  .isOk());
  ASSERT_TRUE(inputTexture_
                  ->upload(rangeDesc.atFace(igl::TextureCubeFace::NegY), kBaseMipTextureFaceData[3])
                  .isOk());
  ASSERT_TRUE(inputTexture_
                  ->upload(rangeDesc.atFace(igl::TextureCubeFace::PosZ), kBaseMipTextureFaceData[4])
                  .isOk());
  ASSERT_TRUE(inputTexture_
                  ->upload(rangeDesc.atFace(igl::TextureCubeFace::NegZ), kBaseMipTextureFaceData[5])
                  .isOk());
  //----------------
  // Create Pipeline
  //----------------
  pipelineState = iglDev_->createRenderPipeline(renderPipelineDesc_, &ret);
  ASSERT_EQ(ret.code, Result::Code::Ok);
  ASSERT_TRUE(pipelineState != nullptr);

  for (size_t face = 0; face < 6; ++face) {
    //-------
    // Render
    //-------
    cmdBuf_ = cmdQueue_->createCommandBuffer(cbDesc_, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(cmdBuf_ != nullptr);

    auto cmds = cmdBuf_->createRenderCommandEncoder(renderPass_, framebuffer_);
    cmds->bindVertexBuffer(data::shader::kSimplePosIndex, *vb_);
    cmds->bindVertexBuffer(data::shader::kSimpleUvIndex, *uv_);

    cmds->bindRenderPipelineState(pipelineState);

    cmds->bindTexture(textureUnit_, BindTarget::kFragment, inputTexture_.get());
    cmds->bindSamplerState(textureUnit_, BindTarget::kFragment, samp_.get());

    Result result{};
    auto vertUniformBuffer = createVertexUniformBuffer(*iglDev_, &result);
    ASSERT_TRUE(result.isOk());

    vertexUniforms_.viewDirection = kViewDirection[face];

    *static_cast<VertexUniforms*>(vertUniformBuffer->getData()) = vertexUniforms_;
    vertUniformBuffer->bind(*iglDev_, *pipelineState, *cmds);

    cmds->bindIndexBuffer(*ib_, IndexFormat::UInt16);
    cmds->drawIndexed(6);

    cmds->endEncoding();

    cmdQueue_->submit(*cmdBuf_);

    cmdBuf_->waitUntilCompleted();

    //----------------
    // Validate output
    //----------------
    const auto faceStr = std::string("Face ") + std::to_string(face);
    util::validateFramebufferTexture(
        *iglDev_, *cmdQueue_, *framebuffer_, kBaseMipTextureFaceData[face], faceStr.c_str());
  }
}

//
// Texture Passthrough Test - Render To Cube
//
// This test uses a simple shader to copy a non-cube input texture to an
// a single face of the cube output texture. The size of the input texture matches the size of a
// single face in the output texture.
//
TEST_F(TextureCubeTest, PassthroughRenderToCube) {
  Result ret;
  std::shared_ptr<IRenderPipelineState> pipelineState;

  //---------------------------------
  // Create input and output textures
  //---------------------------------
  TextureDesc texDesc =
      TextureDesc::new2D(TextureFormat::RGBA_UNorm8,
                         kOffscreenTexWidth,
                         kOffscreenTexHeight,
                         TextureDesc::TextureUsageBits::Sampled,
                         "TextureCubeTest::Passthrough_RenderToCube::inputTexture_");
  inputTexture_ = iglDev_->createTexture(texDesc, &ret);
  ASSERT_EQ(ret.code, Result::Code::Ok);
  ASSERT_TRUE(inputTexture_ != nullptr);

  texDesc = TextureDesc::newCube(
      TextureFormat::RGBA_UNorm8,
      kOffscreenTexWidth,
      kOffscreenTexHeight,
      TextureDesc::TextureUsageBits::Sampled | TextureDesc::TextureUsageBits::Attachment,
      "TextureCubeTest::Passthrough_RenderToCube::customOffscreenTexture");
  auto customOffscreenTexture = iglDev_->createTexture(texDesc, &ret);
  ASSERT_EQ(ret.code, Result::Code::Ok);
  ASSERT_TRUE(customOffscreenTexture != nullptr);

  const auto rangeDesc = TextureRangeDesc::new2D(0, 0, kOffscreenTexWidth, kOffscreenTexHeight);
  const size_t bytesPerRow = kOffscreenTexWidth * 4;

  //--------------------------
  // Create custom framebuffer
  //--------------------------
  const FramebufferDesc framebufferDesc{.colorAttachments = {{.texture = customOffscreenTexture}}};
  auto customFramebuffer = iglDev_->createFramebuffer(framebufferDesc, &ret);
  ASSERT_EQ(ret.code, Result::Code::Ok);
  ASSERT_TRUE(customFramebuffer != nullptr);

  //----------------------------
  // Create custom shader stages
  //----------------------------
  std::unique_ptr<IShaderStages> customStages;
  igl::tests::util::createSimpleShaderStages(iglDev_, customStages);
  renderPipelineDesc_.shaderStages = std::move(customStages);

  //----------------
  // Create Pipeline
  //----------------
  pipelineState = iglDev_->createRenderPipeline(renderPipelineDesc_, &ret);
  ASSERT_EQ(ret.code, Result::Code::Ok);
  ASSERT_TRUE(pipelineState != nullptr);

  for (size_t face = 0; face < 6; ++face) {
    //------------------
    // Upload layer data
    //------------------
    ASSERT_TRUE(
        inputTexture_->upload(rangeDesc, kBaseMipTextureFaceData[face], bytesPerRow).isOk());

    //-------
    // Render
    //-------
    cmdBuf_ = cmdQueue_->createCommandBuffer(cbDesc_, &ret);
    ASSERT_EQ(ret.code, Result::Code::Ok);
    ASSERT_TRUE(cmdBuf_ != nullptr);

    renderPass_.colorAttachments[0].face = face;
    auto cmds = cmdBuf_->createRenderCommandEncoder(renderPass_, customFramebuffer);
    cmds->bindVertexBuffer(data::shader::kSimplePosIndex, *vb_);
    cmds->bindVertexBuffer(data::shader::kSimpleUvIndex, *uv_);

    cmds->bindRenderPipelineState(pipelineState);

    cmds->bindTexture(textureUnit_, BindTarget::kFragment, inputTexture_.get());
    cmds->bindSamplerState(textureUnit_, BindTarget::kFragment, samp_.get());

    cmds->bindIndexBuffer(*ib_, IndexFormat::UInt16);
    cmds->drawIndexed(6);

    cmds->endEncoding();

    cmdQueue_->submit(*cmdBuf_);

    cmdBuf_->waitUntilCompleted();
  }

  // Validate in a separate loop to ensure all faces are already written
  for (size_t face = 0; face < 6; ++face) {
    //----------------
    // Validate output
    //----------------
    const auto faceStr = "Face " + std::to_string(face);
    util::validateFramebufferTextureRange(*iglDev_,
                                          *cmdQueue_,
                                          *customFramebuffer,
                                          customOffscreenTexture->getCubeFaceRange(face),
                                          kBaseMipTextureFaceData[face],
                                          faceStr.c_str());
  }
}

//
// Test ITexture::getEstimatedSizeInBytes
//
TEST_F(TextureCubeTest, GetEstimatedSizeInBytes) {
  auto calcSize =
      [&](size_t width, size_t height, TextureFormat format, size_t numMipLevels) -> size_t {
    Result ret;
    TextureDesc texDesc = TextureDesc::newCube(format,
                                               width,
                                               height,
                                               TextureDesc::TextureUsageBits::Sampled |
                                                   TextureDesc::TextureUsageBits::Attachment,
                                               "TextureCubeTest::GetEstimatedSizeInBytes::texture");
    texDesc.numMipLevels = numMipLevels;
    auto texture = iglDev_->createTexture(texDesc, &ret);
    if (ret.code != Result::Code::Ok || texture == nullptr) {
      return 0;
    }
    return texture->getEstimatedSizeInBytes();
  };

  const auto format = iglDev_->getBackendType() == BackendType::OpenGL
                          ? TextureFormat::R5G5B5A1_UNorm
                          : TextureFormat::RGBA_UNorm8;
  const uint32_t formatBytes = iglDev_->getBackendType() == BackendType::OpenGL ? 2u : 4u;

  uint32_t bytes = 0;
  bytes = 34u * 34u * formatBytes * 6u;
  ASSERT_EQ(calcSize(34, 34, format, 1), bytes);
  bytes = (16u * 16u + 8u * 8u + 4u * 4u + 2u * 2u + 1u) * formatBytes * 6u;
  ASSERT_EQ(calcSize(16, 16, format, 5), bytes);
}

//
// Test ITexture::getFullRange, ITexture::getFullMipRange, and ITexture::getCubeFaceRange and
//
TEST_F(TextureCubeTest, GetRange) {
  auto createTexture = [&](size_t width,
                           size_t height,
                           TextureFormat format,
                           size_t numMipLevels) -> std::shared_ptr<ITexture> {
    Result ret;
    TextureDesc texDesc = TextureDesc::newCube(format,
                                               width,
                                               height,
                                               TextureDesc::TextureUsageBits::Sampled |
                                                   TextureDesc::TextureUsageBits::Attachment,
                                               "TextureCubeTest::GetRange::texture");
    texDesc.numMipLevels = numMipLevels;
    auto texture = iglDev_->createTexture(texDesc, &ret);
    if (ret.code != Result::Code::Ok || texture == nullptr) {
      return {};
    }
    return texture;
  };
  auto getFullRange = [&](size_t width,
                          size_t height,
                          TextureFormat format,
                          // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
                          size_t numMipLevels,
                          size_t rangeMipLevel = 0,
                          size_t rangeNumMipLevels = 0) -> TextureRangeDesc {
    auto tex = createTexture(width, height, format, numMipLevels);
    return tex ? tex->getFullRange(rangeMipLevel,
                                   rangeNumMipLevels ? rangeNumMipLevels : numMipLevels)
               : TextureRangeDesc{};
  };
  auto getFullMipRange = [&](size_t width,
                             size_t height,
                             TextureFormat format,
                             // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
                             size_t numMipLevels) -> TextureRangeDesc {
    auto tex = createTexture(width, height, format, numMipLevels);
    return tex ? tex->getFullMipRange() : TextureRangeDesc{};
  };
  auto getCubeFaceRangeEnum = [&](size_t width,
                                  size_t height,
                                  TextureFormat format,
                                  size_t numMipLevels,
                                  TextureCubeFace face,
                                  size_t rangeMipLevel = 0,
                                  size_t rangeNumMipLevels = 0) -> TextureRangeDesc {
    auto tex = createTexture(width, height, format, numMipLevels);
    return tex ? tex->getCubeFaceRange(
                     face, rangeMipLevel, rangeNumMipLevels ? rangeNumMipLevels : numMipLevels)
               : TextureRangeDesc{};
  };
  auto getCubeFaceRangeNum = [&](size_t width,
                                 size_t height,
                                 TextureFormat format,
                                 size_t numMipLevels,
                                 size_t face,
                                 size_t rangeMipLevel = 0,
                                 size_t rangeNumMipLevels = 0) -> TextureRangeDesc {
    auto tex = createTexture(width, height, format, numMipLevels);
    return tex ? tex->getCubeFaceRange(
                     face, rangeMipLevel, rangeNumMipLevels ? rangeNumMipLevels : numMipLevels)
               : TextureRangeDesc{};
  };
  auto rangesAreEqual = [&](const TextureRangeDesc& a, const TextureRangeDesc& b) -> bool {
    return std::memcmp(&a, &b, sizeof(TextureRangeDesc)) == 0;
  };
  const auto format = iglDev_->getBackendType() == BackendType::OpenGL
                          ? TextureFormat::R5G5B5A1_UNorm
                          : TextureFormat::RGBA_UNorm8;

  TextureRangeDesc range;
  range = TextureRangeDesc::newCube(0, 0, 34, 34, 0, 1);
  ASSERT_TRUE(rangesAreEqual(getFullRange(34, 34, format, 1), range));
  ASSERT_TRUE(rangesAreEqual(getCubeFaceRangeEnum(34, 34, format, 1, TextureCubeFace::NegX),
                             range.atFace(TextureCubeFace::NegX)));
  ASSERT_TRUE(rangesAreEqual(getCubeFaceRangeNum(34, 34, format, 1, 1), range.atFace(1)));

  range = TextureRangeDesc::newCube(0, 0, 16, 16, 0, 5);
  ASSERT_TRUE(rangesAreEqual(getFullRange(16, 16, format, 5), range));
  ASSERT_TRUE(rangesAreEqual(getCubeFaceRangeEnum(16, 16, format, 5, TextureCubeFace::NegX),
                             range.atFace(TextureCubeFace::NegX)));
  ASSERT_TRUE(rangesAreEqual(getCubeFaceRangeNum(16, 16, format, 5, 1), range.atFace(1)));

  // Subset of mip levels
  ASSERT_TRUE(rangesAreEqual(getFullRange(16, 16, format, 5, 1, 1), range.atMipLevel(1)));
  ASSERT_TRUE(rangesAreEqual(getCubeFaceRangeEnum(16, 16, format, 5, TextureCubeFace::NegX, 1, 1),
                             range.atFace(TextureCubeFace::NegX).atMipLevel(1)));
  ASSERT_TRUE(rangesAreEqual(getCubeFaceRangeNum(16, 16, format, 5, 1, 1, 1),
                             range.atFace(1).atMipLevel(1)));

  ASSERT_TRUE(rangesAreEqual(getFullMipRange(16, 16, format, 5), range.withNumMipLevels(5)));
}

} // namespace igl::tests
