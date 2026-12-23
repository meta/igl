/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <igl/vulkan/Common.h>

#if IGL_PLATFORM_WINDOWS || IGL_PLATFORM_ANDROID || IGL_PLATFORM_MACOSX || IGL_PLATFORM_LINUX
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>
#include <igl/tests/util/SwapchainTestFixture.h>
#include <igl/tests/util/device/vulkan/TestDevice.h> // IWYU pragma: export
#include <igl/vulkan/PlatformDevice.h>
#include <igl/vulkan/VulkanContext.h>
#include <igl/vulkan/VulkanSwapchain.h> // IWYU pragma: keep

#if IGL_PLATFORM_MACOSX
#include <igl/vulkan/moltenvk/MoltenVkHelpers.h>
#endif

namespace igl::tests {

namespace {
[[maybe_unused]] constexpr uint32_t kWidth = 1024;
[[maybe_unused]] constexpr uint32_t kHeight = 1024;
} // namespace

//
// VulkanSwapchainTest
//
// Unit tests for igl::vulkan::VulkanSwapchain
//
#if !IGL_PLATFORM_MACOSX
class VulkanSwapchainTest : public ::testing::Test {
 public:
  // Set up common resources.
  void SetUp() override {
#if IGL_PLATFORM_WINDOWS || IGL_PLATFORM_ANDROID
    // @fb-only
    GTEST_SKIP() << "Fix these tests on Windows and Android, no headless surface support there.";
#else
    igl::setDebugBreakEnabled(false);

    // Add headless config for creating swapchains without a window
    igl::vulkan::VulkanContextConfig config = util::device::vulkan::getContextConfig(true);
    config.headless = true;

    device_ = igl::tests::util::device::vulkan::createTestDevice(config);
    ASSERT_TRUE(device_ != nullptr);
    auto& device = static_cast<igl::vulkan::Device&>(*device_);
    context_ = &device.getVulkanContext();
    ASSERT_TRUE(context_ != nullptr);
#endif
  }

 protected:
  std::shared_ptr<IDevice> device_;
  vulkan::VulkanContext* context_{nullptr};
};

TEST_F(VulkanSwapchainTest, CreateVulkanSwapchain) {
#if IGL_PLATFORM_WINDOWS || IGL_PLATFORM_ANDROID
  // @fb-only
  GTEST_SKIP() << "Fix these tests on Windows and Android, no headless surface support there.";
#else
  auto swapchain = std::make_unique<igl::vulkan::VulkanSwapchain>(*context_, kWidth, kHeight);
  ASSERT_NE(swapchain, nullptr);

  ASSERT_EQ(swapchain->getWidth(), kWidth);
  ASSERT_EQ(swapchain->getHeight(), kHeight);

  const VkExtent2D extent = swapchain->getExtent();
  ASSERT_EQ(extent.width, kWidth);
  ASSERT_EQ(extent.height, kHeight);

  ASSERT_NE(swapchain->getFormatColor(), VK_FORMAT_UNDEFINED);

  ASSERT_GT(swapchain->getNumSwapchainImages(), 0);

  ASSERT_EQ(swapchain->getCurrentImageIndex(), 0);
#endif
}

TEST_F(VulkanSwapchainTest, DepthTextureIsLazilyAllocated) {
#if IGL_PLATFORM_WINDOWS || IGL_PLATFORM_ANDROID
  GTEST_SKIP() << "Fix these tests on Windows and Android, no headless surface support there.";
#else
  auto swapchain = std::make_unique<igl::vulkan::VulkanSwapchain>(*context_, kWidth, kHeight);
  ASSERT_NE(swapchain, nullptr);

  const auto depthTexture = swapchain->getCurrentDepthTexture();
  ASSERT_NE(depthTexture, nullptr);
  EXPECT_NE(depthTexture->image.getVkImage(), VK_NULL_HANDLE);
#endif
}

TEST_F(VulkanSwapchainTest, AcquireNextImage) {
#if IGL_PLATFORM_WINDOWS || IGL_PLATFORM_ANDROID
  GTEST_SKIP() << "Fix these tests on Windows and Android, no headless surface support there.";
#else
  auto swapchain = std::make_unique<igl::vulkan::VulkanSwapchain>(*context_, kWidth, kHeight);
  ASSERT_NE(swapchain, nullptr);

  const Result result = swapchain->acquireNextImage();
  EXPECT_TRUE(result.isOk()) << result.message.c_str();

  EXPECT_NE(swapchain->getCurrentVkImage(), VK_NULL_HANDLE);
  EXPECT_NE(swapchain->getCurrentVkImageView(), VK_NULL_HANDLE);
#endif
}

TEST_F(VulkanSwapchainTest, NoStorageImages) {
  vulkan::VulkanContextConfig config = util::device::vulkan::getContextConfig(true);
  config.headless = true;
  config.swapchainNoStorage = true;
  const std::shared_ptr<IDevice> device = util::device::vulkan::createTestDevice(config);
  ASSERT_NE(device, nullptr);
  auto& context = static_cast<vulkan::Device&>(*device).getVulkanContext();

  auto swapchain = std::make_unique<vulkan::VulkanSwapchain>(context, kWidth, kHeight);
  ASSERT_NE(swapchain, nullptr);

  const auto texture = swapchain->getCurrentVulkanTexture();
  ASSERT_NE(texture, nullptr);
  EXPECT_EQ(texture->image.getVkImageUsageFlags(),
            static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_DST_BIT));
}
#endif // !IGL_PLATFORM_MACOSX

TEST_P(VulkanSwapchainRecoveryTest, OutOfDateAcquirePreservesImageAndRecovers) {
  auto& ctx = device_->getVulkanContext();
  auto& swapchain = *ctx.swapchain_;
  auto* const platformDevice =
      static_cast<IDevice&>(*device_).getPlatformDevice<vulkan::PlatformDevice>();
  ASSERT_NE(platformDevice, nullptr);
  const uint32_t initialIndex = swapchain.getCurrentImageIndex();
  const auto listener = iglGetDebugAbortListener();
  iglSetDebugAbortListener(recordDebugAbort);
  Result failed;
  const auto failedDrawable = platformDevice->createTextureFromNativeDrawable(&failed);
  iglSetDebugAbortListener(listener);
  EXPECT_EQ(failedDrawable, nullptr);
  EXPECT_EQ(failed.code, Result::Code::InvalidOperation);
  EXPECT_EQ(failed.message, "Swapchain has no valid texture");
  EXPECT_EQ(debugAborts_, 0);
  EXPECT_EQ(acquireCalls_, 1);
  ASSERT_EQ(swapchain.getCurrentImageIndex(), initialIndex);
  ASSERT_FALSE(ctx.immediate_->hasPendingInjectedSemaphores());
  if (!GetParam()) {
    ASSERT_TRUE(swapchain.acquireFences[initialIndex].wait(0));
  }

  const Result recovered = swapchain.acquireNextImage();
  ASSERT_TRUE(recovered.isOk()) << recovered.message;
  EXPECT_EQ(swapchain.getCurrentImageIndex(), 1);
  EXPECT_EQ(acquireCalls_, 2);
  const auto& wrapper = ctx.immediate_->acquire();
  if (!GetParam()) {
    ASSERT_TRUE(ctx.immediate_->waitSemaphore(swapchain.getSemaphore()));
    EXPECT_TRUE(swapchain.acquireFences[initialIndex].wait(1'000'000'000));
  }
  const auto handle = ctx.immediate_->submit(wrapper);
  EXPECT_EQ(ctx.immediate_->wait(handle, 1'000'000'000), VK_SUCCESS);
  EXPECT_FALSE(ctx.immediate_->hasPendingInjectedSemaphores());
}

TEST_P(VulkanSwapchainRecoveryTest, ASuboptimalAcquireKeepsTheImage) {
  auto& ctx = device_->getVulkanContext();
  auto& swapchain = *ctx.swapchain_;
  firstAcquire_ = VK_SUBOPTIMAL_KHR;

  const Result acquired = swapchain.acquireNextImage();

  ASSERT_TRUE(acquired.isOk()) << acquired.message;
  EXPECT_EQ(swapchain.getCurrentImageIndex(), 1);
  EXPECT_EQ(acquireCalls_, 1);
  // The frame waits on the acquire semaphore, which the suboptimal acquire signaled.
  const auto& wrapper = ctx.immediate_->acquire();
  if (!GetParam()) {
    ASSERT_TRUE(ctx.immediate_->waitSemaphore(swapchain.getSemaphore()));
  }
  EXPECT_EQ(ctx.immediate_->wait(ctx.immediate_->submit(wrapper), 1'000'000'000), VK_SUCCESS);
}

TEST_P(VulkanSwapchainRecoveryTest, ASuboptimalPresentSucceeds) {
  auto& swapchain = *device_->getVulkanContext().swapchain_;
  const uint64_t frame = swapchain.getFrameNumber();
  presentResult_ = VK_SUBOPTIMAL_KHR;

  const Result presented = swapchain.present(VK_NULL_HANDLE);

  EXPECT_TRUE(presented.isOk()) << presented.message;
  EXPECT_EQ(swapchain.getFrameNumber(), frame + 1);
}

TEST_P(VulkanSwapchainRecoveryTest, AnOutOfDatePresentFails) {
  auto& swapchain = *device_->getVulkanContext().swapchain_;
  const uint64_t frame = swapchain.getFrameNumber();
  presentResult_ = VK_ERROR_OUT_OF_DATE_KHR;
  const auto listener = iglGetDebugAbortListener();
  iglSetDebugAbortListener(recordDebugAbort);

  const Result presented = swapchain.present(VK_NULL_HANDLE);

  iglSetDebugAbortListener(listener);
  EXPECT_FALSE(presented.isOk());
  // The frame is over either way; the next one acquires again.
  EXPECT_EQ(swapchain.getFrameNumber(), frame + 1);
}

namespace {
VKAPI_ATTR VkResult VKAPI_CALL failingCreateImageView(VkDevice /*unused*/,
                                                      const VkImageViewCreateInfo* /*unused*/,
                                                      const VkAllocationCallbacks* /*unused*/,
                                                      VkImageView* /*unused*/) {
  return VK_ERROR_OUT_OF_HOST_MEMORY;
}
} // namespace

TEST_P(VulkanSwapchainRecoveryTest, AnImageViewFailureRefusesTheSwapchain) {
  auto& ctx = device_->getVulkanContext();
  auto& table = const_cast<VulkanFunctionTable&>(ctx.vf_);

  table.vkCreateImageView = failingCreateImageView;
  const Result refused = ctx.initSwapchain(kSize, kSize);
  table.vkCreateImageView = original_.vkCreateImageView;

  EXPECT_FALSE(refused.isOk());
  EXPECT_FALSE(ctx.hasSwapchain());

  // The same request succeeds once views can be created again.
  EXPECT_TRUE(ctx.initSwapchain(kSize, kSize).isOk());
  EXPECT_TRUE(ctx.hasSwapchain());
}

namespace {
PFN_vkCreateImageView realCreateImageView = nullptr;
PFN_vkDestroyImageView realDestroyImageView = nullptr;
uint32_t viewCreations = 0;
uint32_t viewDestructions = 0;
uint32_t firstFailingCreation = 0;

VKAPI_ATTR VkResult VKAPI_CALL laterCreateImageViewFails(VkDevice device,
                                                         const VkImageViewCreateInfo* info,
                                                         const VkAllocationCallbacks* allocator,
                                                         VkImageView* view) {
  if (viewCreations++ >= firstFailingCreation) {
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  }
  return realCreateImageView(device, info, allocator, view);
}

VKAPI_ATTR void VKAPI_CALL countingDestroyImageView(VkDevice device,
                                                    VkImageView view,
                                                    const VkAllocationCallbacks* allocator) {
  ++viewDestructions;
  realDestroyImageView(device, view, allocator);
}
} // namespace

TEST_P(VulkanSwapchainRecoveryTest, ViewsCreatedBeforeAFailureAreDestroyedAtOnce) {
  auto& ctx = device_->getVulkanContext();
  auto& table = const_cast<VulkanFunctionTable&>(ctx.vf_);
  realCreateImageView = original_.vkCreateImageView;
  realDestroyImageView = original_.vkDestroyImageView;
  viewCreations = 0;
  viewDestructions = 0;
  firstFailingCreation = 1; // the first image's view works, the second one's fails

  table.vkCreateImageView = laterCreateImageViewFails;
  table.vkDestroyImageView = countingDestroyImageView;
  auto refused = std::make_unique<vulkan::VulkanSwapchain>(ctx, kSize, kSize);
  const uint32_t destroyedBeforeAnyDrain = viewDestructions;
  table.vkCreateImageView = original_.vkCreateImageView;
  table.vkDestroyImageView = original_.vkDestroyImageView;

  EXPECT_FALSE(refused->valid());
  // The view that was created is destroyed by the failing constructor itself, not left to a
  // deferred task that a later drain would have to run.
  EXPECT_EQ(destroyedBeforeAnyDrain, 1u);
  refused.reset();
}

TEST_P(VulkanSwapchainRecoveryTest, ADepthBufferFailureLeavesNoDepthTextureAndCanBeRetried) {
  auto& ctx = device_->getVulkanContext();
  auto& table = const_cast<VulkanFunctionTable&>(ctx.vf_);

  table.vkCreateImageView = failingCreateImageView;
  EXPECT_EQ(ctx.swapchain_->getCurrentDepthTexture(), nullptr);
  EXPECT_EQ(ctx.swapchain_->getDepthVkImage(), VK_NULL_HANDLE);
  EXPECT_EQ(ctx.swapchain_->getDepthVkImageView(), VK_NULL_HANDLE);
  table.vkCreateImageView = original_.vkCreateImageView;

  // Once views can be created again the same swapchain provides its depth buffer.
  EXPECT_NE(ctx.swapchain_->getCurrentDepthTexture(), nullptr);
  EXPECT_NE(ctx.swapchain_->getDepthVkImageView(), VK_NULL_HANDLE);
}

class VulkanSwapchainFormatTest : public VulkanSwapchainRecoveryTest {
 public:
  VulkanSwapchainFormatTest() {
    surfaceFormats_ = {
        {.format = VK_FORMAT_R8G8B8A8_UNORM, .colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
        {.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32,
         .colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
        {.format = VK_FORMAT_A2R10G10B10_UNORM_PACK32,
         .colorSpace = VK_COLOR_SPACE_HDR10_ST2084_EXT},
    };
  }
};

TEST_P(VulkanSwapchainFormatTest, A10BitRequestKeepsItsColorSpaceInTheOtherChannelOrder) {
  auto& ctx = device_->getVulkanContext();
  ctx.config_.requestedSwapChainTextureFormat = TextureFormat::RGB10_A2_UNorm_Rev;
  ctx.config_.swapChainColorSpace = ColorSpace::HDR10St2084;

  ASSERT_TRUE(ctx.initSwapchain(kSize, kSize).isOk());

  EXPECT_EQ(ctx.swapchain_->getFormatColor(), VK_FORMAT_A2R10G10B10_UNORM_PACK32);
}

INSTANTIATE_TEST_SUITE_P(LegacyAndTimeline, VulkanSwapchainFormatTest, ::testing::Bool());

INSTANTIATE_TEST_SUITE_P(LegacyAndTimeline,
                         VulkanSwapchainRecoveryTest,
                         ::testing::Values(false, true));

} // namespace igl::tests

#endif // IGL_PLATFORM_WINDOWS || IGL_PLATFORM_ANDROID || IGL_PLATFORM_MACOSX || IGL_PLATFORM_LINUX
