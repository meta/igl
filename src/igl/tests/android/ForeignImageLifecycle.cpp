/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <igl/Config.h>

#if defined(IGL_ANDROID_HWBUFFER_SUPPORTED)
#include <array>
#include <cstdint>
#include <memory>
#include <vector>
#include <igl/android/NativeHWBuffer.h>
#include <igl/tests/util/SwapchainTestFixture.h>
#include <igl/vulkan/CommandBuffer.h>
#include <igl/vulkan/Common.h>
#include <igl/vulkan/PlatformDevice.h>
#include <igl/vulkan/Texture.h>
#include <igl/vulkan/VulkanHelpers.h>

namespace igl::tests {
namespace {

constexpr uint64_t kSubmitTimeoutNanoseconds = 5'000'000'000;

// Trace ownership barriers and buffer ends while forwarding to the phone's driver. A failed
// submit reports VK_ERROR_OUT_OF_DEVICE_MEMORY without reaching the driver, so the queue,
// semaphores and fence stay untouched and no image commands run.
class ForeignImageTrace {
 public:
  struct Event {
    VkCommandBuffer commands{VK_NULL_HANDLE};
    VkImageMemoryBarrier barrier{};
  };

  explicit ForeignImageTrace(vulkan::VulkanContext& ctx) :
    table_(const_cast<VulkanFunctionTable&>(ctx.vf_)), original_(table_) {
    active_ = this;
    table_.vkCmdPipelineBarrier = pipelineBarrier;
    table_.vkEndCommandBuffer = endCommandBuffer;
    table_.vkQueueSubmit = queueSubmit;
    if (table_.vkQueueSubmit2KHR != nullptr) {
      table_.vkQueueSubmit2KHR = queueSubmit2;
    }
  }
  ~ForeignImageTrace() {
    table_ = original_;
    active_ = nullptr;
  }

  std::vector<Event> events_;
  bool failNextSubmit_{false};

 private:
  static VKAPI_ATTR void VKAPI_CALL pipelineBarrier(VkCommandBuffer commands,
                                                    VkPipelineStageFlags src,
                                                    VkPipelineStageFlags dst,
                                                    VkDependencyFlags flags,
                                                    uint32_t memoryCount,
                                                    const VkMemoryBarrier* memory,
                                                    uint32_t bufferCount,
                                                    const VkBufferMemoryBarrier* buffers,
                                                    uint32_t imageCount,
                                                    const VkImageMemoryBarrier* images) {
    for (uint32_t i = 0; i < imageCount; ++i) {
      if (images[i].srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT ||
          images[i].dstQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT) {
        active_->events_.push_back({.commands = commands, .barrier = images[i]});
      }
    }
    active_->original_.vkCmdPipelineBarrier(
        commands, src, dst, flags, memoryCount, memory, bufferCount, buffers, imageCount, images);
  }
  static VKAPI_ATTR VkResult VKAPI_CALL endCommandBuffer(VkCommandBuffer commands) {
    active_->events_.push_back({.commands = commands});
    return active_->original_.vkEndCommandBuffer(commands);
  }
  template<typename SubmitInfo, typename SubmitFunction>
  static VkResult submit(VkQueue queue,
                         uint32_t count,
                         const SubmitInfo* submits,
                         VkFence fence,
                         SubmitFunction realSubmit) {
    if (!active_->failNextSubmit_) {
      return realSubmit(queue, count, submits, fence);
    }
    active_->failNextSubmit_ = false;
    EXPECT_EQ(count, 1u);
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  }
  static VKAPI_ATTR VkResult VKAPI_CALL queueSubmit(VkQueue queue,
                                                    uint32_t count,
                                                    const VkSubmitInfo* submits,
                                                    VkFence fence) {
    return submit(queue, count, submits, fence, active_->original_.vkQueueSubmit);
  }
  static VKAPI_ATTR VkResult VKAPI_CALL queueSubmit2(VkQueue queue,
                                                     uint32_t count,
                                                     const VkSubmitInfo2* submits,
                                                     VkFence fence) {
    return submit(queue, count, submits, fence, active_->original_.vkQueueSubmit2KHR);
  }

  inline static thread_local ForeignImageTrace* active_ = nullptr;
  VulkanFunctionTable& table_;
  VulkanFunctionTable original_;
};

std::shared_ptr<ITexture> importSampledAHB(const vulkan::PlatformDevice& platform,
                                           uint32_t size,
                                           Result& result) {
  AHardwareBuffer* buffer = nullptr;
  result = igl::android::allocateNativeHWBuffer(
      TextureDesc::newNativeHWBufferImage(
          TextureFormat::RGBA_UNorm8, TextureDesc::TextureUsageBits::Sampled, size, size),
      false,
      &buffer);
  if (!result.isOk()) {
    return nullptr;
  }
  const std::unique_ptr<AHardwareBuffer, decltype(&AHardwareBuffer_release)> owner(
      buffer, AHardwareBuffer_release);
  return platform.createTextureWithSharedMemory(buffer, &result);
}

} // namespace

class ForeignImageLifecycleTest : public VulkanSwapchainRecoveryTest {};

TEST_P(ForeignImageLifecycleTest, ImportedAHBCommandBufferLifecycle) {
  auto& ctx = device_->getVulkanContext();
  ASSERT_TRUE(ctx.features().has_VK_EXT_queue_family_foreign);
  auto* platform = static_cast<IDevice&>(*device_).getPlatformDevice<vulkan::PlatformDevice>();
  ASSERT_NE(platform, nullptr);
  std::array<std::shared_ptr<ITexture>, 3> textures;
  std::array<const vulkan::VulkanImage*, 3> imported{};
  std::array<VkImageLayout, 3> initialLayouts{};
  size_t imageCount = 0;
  Result result;
  const auto importImage = [&] {
    auto& texture = textures[imageCount];
    texture = importSampledAHB(*platform, kSize, result);
    ASSERT_TRUE(result.isOk()) << result.message;
    ASSERT_NE(texture, nullptr);
    const auto& image = static_cast<vulkan::Texture&>(*texture).getVulkanTexture().image;
    ASSERT_TRUE(image.isForeignQueueManaged_);
    imported[imageCount] = &image;
    initialLayouts[imageCount] = VK_IMAGE_LAYOUT_UNDEFINED;
    ++imageCount;
  };
  ASSERT_NO_FATAL_FAILURE(importImage());
  ASSERT_NO_FATAL_FAILURE(importImage());
  auto queue = device_->createCommandQueue({}, &result);
  ASSERT_NE(queue, nullptr);
  ForeignImageTrace trace(ctx);
  enum class Outcome { Unsubmitted, Discarded, Failed, Submitted };
  vulkan::VulkanImmediateCommands::SubmitHandle lastAccepted;
  for (const auto outcome : {Outcome::Unsubmitted,
                             Outcome::Discarded,
                             Outcome::Submitted,
                             Outcome::Failed,
                             Outcome::Submitted}) {
    SCOPED_TRACE(static_cast<int>(outcome));
    if (outcome == Outcome::Failed) {
      ASSERT_NO_FATAL_FAILURE(importImage());
    }
    trace.events_.clear();
    debugAborts_ = 0;
    auto commands = queue->createCommandBuffer({}, &result);
    ASSERT_NE(commands, nullptr);
    auto& vkCommands = static_cast<vulkan::CommandBuffer&>(*commands);
    const auto handle = vkCommands.getVkCommandBuffer();
    for (size_t i = 0; i < imageCount; ++i) {
      vulkan::transitionToShaderReadOnly(handle, textures[i].get());
      EXPECT_FALSE(imported[i]->isForeignOwned_);
    }
    ASSERT_EQ(trace.events_.size(), imageCount);
    for (size_t i = 0; i < imageCount; ++i) {
      EXPECT_EQ(trace.events_[i].barrier.image, imported[i]->vkImage_);
      EXPECT_EQ(trace.events_[i].barrier.oldLayout, initialLayouts[i]);
      EXPECT_EQ(trace.events_[i].barrier.srcQueueFamilyIndex, VK_QUEUE_FAMILY_FOREIGN_EXT);
      EXPECT_EQ(trace.events_[i].barrier.dstQueueFamilyIndex,
                ctx.deviceQueues_.graphicsQueueFamilyIndex);
    }
    // A second transition updates the release layout without acquiring the image twice.
    imported[1]->transitionLayout(
        handle,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1});
    if (outcome == Outcome::Unsubmitted) {
      commands.reset();
    } else if (outcome == Outcome::Discarded) {
      EXPECT_EQ(platform->createTextureFromNativeDrawable(&result), nullptr);
      ASSERT_TRUE(ctx.swapchain_->acquireNextImage().isOk());
      auto drawable = platform->createTextureFromNativeDrawable(&result);
      ASSERT_NE(drawable, nullptr);
      commands->present(drawable);
      for (uint32_t i = 0; i < vulkan::VulkanImmediateCommands::kMaxInjectedSemaphores; ++i) {
        ASSERT_TRUE(GetParam() ? ctx.immediate_->signalSemaphore(VK_NULL_HANDLE, i)
                               : ctx.immediate_->waitSemaphore(VK_NULL_HANDLE));
      }
      const auto listener = iglGetDebugAbortListener();
      iglSetDebugAbortListener(recordDebugAbort);
      EXPECT_EQ(queue->submit(*commands), 0u);
      iglSetDebugAbortListener(listener);
      EXPECT_EQ(debugAborts_, 0);
      EXPECT_TRUE(vkCommands.getAcceptedSubmitHandle().empty());
    } else {
      const bool failed = outcome == Outcome::Failed;
      const auto recordingHandle = ctx.immediate_->getNextSubmitHandle();
      ASSERT_FALSE(recordingHandle.empty());
      trace.failNextSubmit_ = failed;
      const auto listener = iglGetDebugAbortListener();
      iglSetDebugAbortListener(recordDebugAbort);
      queue->submit(*commands);
      iglSetDebugAbortListener(listener);
      EXPECT_EQ(debugAborts_, failed && IGL_DEBUG_ABORT_ENABLED ? 1 : 0);
      ASSERT_FALSE(trace.failNextSubmit_);
      if (failed) {
        ASSERT_FALSE(lastAccepted.empty());
        ASSERT_NE(recordingHandle, lastAccepted);
        EXPECT_TRUE(vkCommands.getAcceptedSubmitHandle().empty());
        EXPECT_EQ(ctx.immediate_->getLastSubmitHandle(), lastAccepted);
        EXPECT_EQ(platform->getVkFenceFromSubmitHandle(recordingHandle.handle()), VK_NULL_HANDLE);
        EXPECT_FALSE(ctx.immediate_->isReady(recordingHandle));
        EXPECT_EQ(ctx.immediate_->wait(recordingHandle, kSubmitTimeoutNanoseconds),
                  VK_ERROR_UNKNOWN);
      } else {
        lastAccepted = vkCommands.getAcceptedSubmitHandle();
        ASSERT_EQ(lastAccepted, recordingHandle);
        ASSERT_EQ(ctx.immediate_->wait(lastAccepted, kSubmitTimeoutNanoseconds), VK_SUCCESS);
      }
      ASSERT_EQ(trace.events_.size(), 2 * imageCount + 1);
      for (size_t i = 0; i < imageCount; ++i) {
        const auto& release = trace.events_[imageCount + i];
        EXPECT_EQ(release.commands, handle);
        EXPECT_EQ(release.barrier.image, imported[i]->vkImage_);
        EXPECT_EQ(release.barrier.oldLayout,
                  i == 1 ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        EXPECT_EQ(release.barrier.newLayout, VK_IMAGE_LAYOUT_GENERAL);
        EXPECT_EQ(release.barrier.srcQueueFamilyIndex, ctx.deviceQueues_.graphicsQueueFamilyIndex);
        EXPECT_EQ(release.barrier.dstQueueFamilyIndex, VK_QUEUE_FAMILY_FOREIGN_EXT);
      }
      EXPECT_EQ(trace.events_.back().commands, handle);
      EXPECT_EQ(trace.events_.back().barrier.image, VK_NULL_HANDLE);
    }
    if (outcome == Outcome::Submitted) {
      initialLayouts.fill(VK_IMAGE_LAYOUT_GENERAL);
    } else if (outcome != Outcome::Failed) {
      EXPECT_EQ(trace.events_.size(), imageCount); // no releases and no vkEndCommandBuffer
    }
    for (size_t i = 0; i < imageCount; ++i) {
      const auto* image = imported[i];
      EXPECT_TRUE(image->isForeignOwned_);
      EXPECT_EQ(image->imageLayout_, initialLayouts[i]);
      EXPECT_EQ(image->foreignImageLayout_, initialLayouts[i]);
    }
  }
  trace.events_.clear();
  const std::array<uint32_t, kSize * kSize> pixels = {};
  ASSERT_TRUE(textures[0]->upload(textures[0]->getFullRange(), pixels.data()).isOk());
  ctx.immediate_->waitAll();
  ASSERT_EQ(trace.events_.size(), 3u);
  EXPECT_EQ(trace.events_[0].barrier.oldLayout, VK_IMAGE_LAYOUT_GENERAL);
  EXPECT_EQ(trace.events_[1].barrier.image, imported[0]->vkImage_);
  EXPECT_EQ(trace.events_[1].barrier.dstQueueFamilyIndex, VK_QUEUE_FAMILY_FOREIGN_EXT);
  EXPECT_EQ(trace.events_[1].barrier.newLayout, VK_IMAGE_LAYOUT_GENERAL);
  EXPECT_EQ(trace.events_[2].barrier.image, VK_NULL_HANDLE);
  EXPECT_TRUE(imported[0]->isForeignOwned_);
  EXPECT_EQ(imported[0]->imageLayout_, VK_IMAGE_LAYOUT_GENERAL);
}

TEST_P(ForeignImageLifecycleTest, LayoutOverrideLeavesAHBOwnershipWithCaller) {
  auto& ctx = device_->getVulkanContext();
  ASSERT_TRUE(ctx.features().has_VK_EXT_queue_family_foreign);
  auto* platform = static_cast<IDevice&>(*device_).getPlatformDevice<vulkan::PlatformDevice>();
  ASSERT_NE(platform, nullptr);
  Result result;
  auto texture = importSampledAHB(*platform, kSize, result);
  ASSERT_TRUE(result.isOk()) << result.message;
  ASSERT_NE(texture, nullptr);
  const auto& image = static_cast<vulkan::Texture&>(*texture).getVulkanTexture().image;
  ASSERT_TRUE(image.isForeignQueueManaged_);

  auto queue = device_->createCommandQueue({}, &result);
  ASSERT_NE(queue, nullptr);
  auto commands = queue->createCommandBuffer({}, &result);
  ASSERT_NE(commands, nullptr);
  const auto& vkCommands = static_cast<const vulkan::CommandBuffer&>(*commands);
  const auto handle = vkCommands.getVkCommandBuffer();
  ASSERT_NE(handle, VK_NULL_HANDLE);

  ForeignImageTrace trace(ctx);
  const VkImageSubresourceRange range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .levelCount = 1,
      .layerCount = 1,
  };
  const auto recordOwnershipTransfer = [&](VkImageLayout oldLayout,
                                           IvkImageOwnershipTransfer transfer) {
    const auto params =
        ivkGetImageBarrierParams(image.vkImage_,
                                 0,
                                 VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                 oldLayout,
                                 VK_IMAGE_LAYOUT_GENERAL,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 range,
                                 ctx.deviceQueues_.graphicsQueueFamilyIndex,
                                 transfer);
    ctx.vf_.vkCmdPipelineBarrier(handle,
                                 params.srcStageMask,
                                 params.dstStageMask,
                                 0,
                                 0,
                                 nullptr,
                                 0,
                                 nullptr,
                                 1,
                                 &params.imageBarrier);
  };

  vulkan::overrideImageLayout(texture.get(), VK_IMAGE_LAYOUT_GENERAL);
  recordOwnershipTransfer(VK_IMAGE_LAYOUT_UNDEFINED, kIvkImageOwnershipAcquire);
  ASSERT_EQ(trace.events_.size(), 1u);
  image.transitionLayout(handle,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         range);
  EXPECT_EQ(image.imageLayout_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  ASSERT_EQ(trace.events_.size(), 1u);
  recordOwnershipTransfer(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kIvkImageOwnershipRelease);
  queue->submit(*commands);
  const auto accepted = vkCommands.getAcceptedSubmitHandle();
  ASSERT_FALSE(accepted.empty());
  ASSERT_EQ(ctx.immediate_->wait(accepted, kSubmitTimeoutNanoseconds), VK_SUCCESS);

  ASSERT_EQ(trace.events_.size(), 3u);
  EXPECT_EQ(trace.events_.back().commands, handle);
  EXPECT_EQ(trace.events_.back().barrier.image, VK_NULL_HANDLE);
}

INSTANTIATE_TEST_SUITE_P(LegacyAndTimeline,
                         ForeignImageLifecycleTest,
                         ::testing::Values(false, true));

} // namespace igl::tests
#endif // defined(IGL_ANDROID_HWBUFFER_SUPPORTED)
