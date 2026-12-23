/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>
#include <igl/tests/util/device/vulkan/TestDevice.h>
#include <igl/vulkan/HWDevice.h>
#include <igl/vulkan/VulkanContext.h>
#include <igl/vulkan/VulkanSwapchain.h>
#if IGL_PLATFORM_MACOSX
#include <igl/vulkan/moltenvk/MoltenVkHelpers.h>
#endif

namespace igl::tests {

// @fb-only
// @fb-only
// @fb-only
// @fb-only
class VulkanSwapchainRecoveryTest : public ::testing::TestWithParam<bool> {
 public:
  void SetUp() override {
    setDebugBreakEnabled(false);
#if IGL_PLATFORM_MACOSX && !defined(IGL_USE_STATIC_KOSMICKRISP)
    vulkan::setupMoltenVKEnvironment();
#endif
    active = this;
    auto config = util::device::vulkan::getContextConfig();
    config.enableValidationOnAndroid = true;
    config.enableGPUAssistedValidation = false;
    auto context = vulkan::HWDevice::createContext(config, nullptr);
    ASSERT_NE(context, nullptr);
    auto& table = const_cast<VulkanFunctionTable&>(context->vf_);
    table.vkCreateHeadlessSurfaceEXT = mockCreateHeadlessSurface;
    table.vkDestroySurfaceKHR = mockDestroySurface;
    table.vkGetPhysicalDeviceSurfaceSupportKHR = mockGetSurfaceSupport;
    table.vkGetPhysicalDeviceSurfaceCapabilitiesKHR = mockGetSurfaceCapabilities;
    table.vkGetPhysicalDeviceSurfaceFormatsKHR = mockGetSurfaceFormats;
    table.vkGetPhysicalDeviceSurfacePresentModesKHR = mockGetSurfacePresentModes;
    context->createHeadlessSurface();
    Result result;
    const auto devices =
        vulkan::HWDevice::queryDevices(*context, HWDeviceQueryDesc(HWDeviceType::Unknown), &result);
    ASSERT_TRUE(result.isOk()) << result.message;
    ASSERT_FALSE(devices.empty());
    device_ = vulkan::HWDevice::create(std::move(context),
                                       devices.front(),
                                       0,
                                       0,
                                       0,
                                       nullptr,
                                       nullptr,
                                       "Swapchain recovery",
                                       &result);
    ASSERT_TRUE(result.isOk()) << result.message;
    ASSERT_NE(device_, nullptr);
    auto& ctx = device_->getVulkanContext();
    auto& deviceTable = const_cast<VulkanFunctionTable&>(ctx.vf_);
    original_ = deviceTable;
    deviceTable.vkCreateSwapchainKHR = mockCreateSwapchain;
    deviceTable.vkDestroySwapchainKHR = mockDestroySwapchain;
    deviceTable.vkGetSwapchainImagesKHR = mockGetSwapchainImages;
    deviceTable.vkSetDebugUtilsObjectNameEXT = mockSetDebugUtilsObjectName;
    deviceTable.vkAcquireNextImageKHR = mockAcquireNextImage;
    deviceTable.vkQueuePresentKHR = mockQueuePresent;
    for (uint32_t index = 0; index < kImageCount; ++index) {
      images_.push_back(ctx.createImage(VK_IMAGE_TYPE_2D,
                                        {.width = kSize, .height = kSize, .depth = 1},
                                        VK_FORMAT_R8G8B8A8_UNORM,
                                        1,
                                        1,
                                        VK_IMAGE_TILING_OPTIMAL,
                                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                            VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                        // Views may take any offered 32-bit surface format.
                                        VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
                                        VK_SAMPLE_COUNT_1_BIT,
                                        &result,
                                        "Swapchain recovery image"));
      ASSERT_TRUE(result.isOk()) << result.message;
      ASSERT_NE(images_.back().getVkImage(), VK_NULL_HANDLE);
    }
    ASSERT_TRUE(ctx.initSwapchain(kSize, kSize).isOk());
    if (!GetParam()) {
      ctx.timelineSemaphore_.reset();
      // The legacy acquire path indexes these fences by image.
      ASSERT_EQ(ctx.swapchain_->acquireFences.size(), kImageCount);
    } else if (ctx.timelineSemaphore_ == nullptr) {
      GTEST_SKIP() << "Timeline semaphores are unavailable on this device";
    }
    RecordProperty("validation_layers", ctx.areValidationLayersEnabled());
  }

  void TearDown() override {
    if (device_ != nullptr) {
      auto& ctx = device_->getVulkanContext();
      if (ctx.swapchain_ != nullptr) {
        for (auto& fence : ctx.swapchain_->acquireFences) {
          if (!fence.wait(0)) {
            EXPECT_TRUE(fence.signal(ctx.deviceQueues_.graphicsQueue));
          }
        }
        ctx.swapchain_.reset();
      }
      images_.clear();
      device_.reset();
    }
    active = nullptr;
  }

 protected:
  static VKAPI_ATTR VkResult VKAPI_CALL
  mockCreateHeadlessSurface(VkInstance /*unused*/,
                            const VkHeadlessSurfaceCreateInfoEXT* /*unused*/,
                            const VkAllocationCallbacks* /*unused*/,
                            VkSurfaceKHR* surface) {
    *surface = mockHandle<VkSurfaceKHR>();
    return VK_SUCCESS;
  }

  static VKAPI_ATTR void VKAPI_CALL mockDestroySurface(VkInstance /*unused*/,
                                                       VkSurfaceKHR /*unused*/,
                                                       const VkAllocationCallbacks* /*unused*/) {}

  static VKAPI_ATTR VkResult VKAPI_CALL mockGetSurfaceSupport(VkPhysicalDevice /*unused*/,
                                                              uint32_t /*unused*/,
                                                              VkSurfaceKHR /*unused*/,
                                                              VkBool32* supported) {
    *supported = VK_TRUE;
    return VK_SUCCESS;
  }

  static VKAPI_ATTR VkResult VKAPI_CALL mockGetSurfaceCapabilities(VkPhysicalDevice /*unused*/,
                                                                   VkSurfaceKHR /*unused*/,
                                                                   VkSurfaceCapabilitiesKHR* caps) {
    *caps = {.minImageCount = kImageCount,
             .maxImageCount = kImageCount,
             .currentExtent = {kSize, kSize},
             .maxImageArrayLayers = 1,
             .currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
             .supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
             .supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
    return VK_SUCCESS;
  }

  static VKAPI_ATTR VkResult VKAPI_CALL mockGetSurfaceFormats(VkPhysicalDevice /*unused*/,
                                                              VkSurfaceKHR /*unused*/,
                                                              uint32_t* count,
                                                              VkSurfaceFormatKHR* formats) {
    const auto& offered = active->surfaceFormats_;
    *count = static_cast<uint32_t>(offered.size());
    if (formats != nullptr) {
      std::copy(offered.begin(), offered.end(), formats);
    }
    return VK_SUCCESS;
  }

  static VKAPI_ATTR VkResult VKAPI_CALL mockGetSurfacePresentModes(VkPhysicalDevice /*unused*/,
                                                                   VkSurfaceKHR /*unused*/,
                                                                   uint32_t* count,
                                                                   VkPresentModeKHR* modes) {
    *count = 1;
    if (modes != nullptr) {
      *modes = VK_PRESENT_MODE_FIFO_KHR;
    }
    return VK_SUCCESS;
  }

  static VKAPI_ATTR VkResult VKAPI_CALL
  mockCreateSwapchain(VkDevice /*unused*/,
                      const VkSwapchainCreateInfoKHR* /*unused*/,
                      const VkAllocationCallbacks* /*unused*/,
                      VkSwapchainKHR* swapchain) {
    *swapchain = mockHandle<VkSwapchainKHR>();
    return VK_SUCCESS;
  }

  static VKAPI_ATTR void VKAPI_CALL mockDestroySwapchain(VkDevice /*unused*/,
                                                         VkSwapchainKHR /*unused*/,
                                                         const VkAllocationCallbacks* /*unused*/) {}

  static VKAPI_ATTR VkResult VKAPI_CALL mockGetSwapchainImages(VkDevice /*unused*/,
                                                               VkSwapchainKHR /*unused*/,
                                                               uint32_t* count,
                                                               VkImage* images) {
    *count = kImageCount;
    if (images != nullptr) {
      for (uint32_t index = 0; index < kImageCount; ++index) {
        images[index] = active->images_[index].getVkImage();
      }
    }
    return VK_SUCCESS;
  }

  static VKAPI_ATTR VkResult VKAPI_CALL
  mockSetDebugUtilsObjectName(VkDevice device, const VkDebugUtilsObjectNameInfoEXT* info) {
    if (info->objectType == VK_OBJECT_TYPE_SWAPCHAIN_KHR ||
        active->original_.vkSetDebugUtilsObjectNameEXT == nullptr) {
      return VK_SUCCESS;
    }
    return active->original_.vkSetDebugUtilsObjectNameEXT(device, info);
  }

  static VKAPI_ATTR VkResult VKAPI_CALL mockAcquireNextImage(VkDevice device,
                                                             VkSwapchainKHR /*unused*/,
                                                             uint64_t /*unused*/,
                                                             VkSemaphore semaphore,
                                                             VkFence fence,
                                                             uint32_t* imageIndex) {
    const bool first = ++active->acquireCalls_ == 1;
    if (first && active->firstAcquire_ < 0) {
      *imageIndex = UINT32_MAX;
      if (fence != VK_NULL_HANDLE) {
        EXPECT_EQ(active->original_.vkGetFenceStatus(device, fence), VK_NOT_READY);
      }
      return active->firstAcquire_;
    }
    *imageIndex = 1;
    const VkSubmitInfo signal = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                                 .signalSemaphoreCount = 1,
                                 .pSignalSemaphores = &semaphore};
    const VkResult submitted = active->original_.vkQueueSubmit(
        active->device_->getVulkanContext().deviceQueues_.graphicsQueue, 1, &signal, fence);
    return submitted == VK_SUCCESS && first ? active->firstAcquire_ : submitted;
  }

  static VKAPI_ATTR VkResult VKAPI_CALL mockQueuePresent(VkQueue /*unused*/,
                                                         const VkPresentInfoKHR* /*unused*/) {
    return active->presentResult_;
  }

  static void recordDebugAbort(const char* /*unused*/,
                               const char* /*unused*/,
                               const char* /*unused*/,
                               const char* /*unused*/,
                               int /*unused*/,
                               const char* /*unused*/,
                               va_list /*unused*/) {
    ++active->debugAborts_;
  }

  template<typename Handle>
  static Handle mockHandle() {
    if constexpr (std::is_pointer_v<Handle>) {
      return reinterpret_cast<Handle>(active);
    } else {
      return static_cast<Handle>(reinterpret_cast<uintptr_t>(active));
    }
  }

  static constexpr uint32_t kImageCount = 2;
  static constexpr uint32_t kSize = 32;
  inline static thread_local VulkanSwapchainRecoveryTest* active = nullptr;
  std::unique_ptr<vulkan::Device> device_;
  std::vector<vulkan::VulkanImage> images_;
  VulkanFunctionTable original_{};
  uint32_t acquireCalls_ = 0;
  // The first acquire's result: an error acquires nothing, a success code acquires image 1.
  VkResult firstAcquire_ = VK_ERROR_OUT_OF_DATE_KHR;
  VkResult presentResult_ = VK_SUCCESS;
  // What the surface offers, read once when the device is created.
  std::vector<VkSurfaceFormatKHR> surfaceFormats_{
      {.format = VK_FORMAT_R8G8B8A8_UNORM, .colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}};
  uint32_t debugAborts_ = 0;
};
// @fb-only
// @fb-only
// @fb-only
// @fb-only

} // namespace igl::tests
