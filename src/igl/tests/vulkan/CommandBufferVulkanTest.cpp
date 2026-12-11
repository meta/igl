/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include "../util/TestDevice.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <tuple>
#include <vector>
#include <igl/ComputeCommandEncoder.h>
#include <igl/Framebuffer.h>
#include <igl/RenderCommandEncoder.h>
#include <igl/RenderPass.h>
#include <igl/Texture.h>
#include <igl/Timer.h>
#include <igl/tests/util/device/vulkan/TestDevice.h> // IWYU pragma: keep
#include <igl/vulkan/Buffer.h>
#include <igl/vulkan/CommandBuffer.h>
#include <igl/vulkan/Device.h>
#include <igl/vulkan/PlatformDevice.h>
#include <igl/vulkan/Texture.h>
#include <igl/vulkan/Timer.h>
#include <igl/vulkan/VulkanContext.h>
#include <igl/vulkan/VulkanFunctionTable.h>
#include <igl/vulkan/VulkanImage.h>
#include <igl/vulkan/VulkanImmediateCommands.h>
#include <igl/vulkan/VulkanSemaphore.h>
#include <igl/vulkan/VulkanSwapchain.h>

#if IGL_PLATFORM_WINDOWS || IGL_PLATFORM_ANDROID || IGL_PLATFORM_MACOSX || IGL_PLATFORM_LINUX

namespace igl::tests {

class CommandBufferVulkanTest : public ::testing::Test {
 public:
  CommandBufferVulkanTest() = default;

  void SetUp() override {
    setDebugBreakEnabled(false);
    iglDev_ = util::createTestDevice();
    ASSERT_NE(iglDev_, nullptr);
    ASSERT_EQ(iglDev_->getBackendType(), BackendType::Vulkan) << "Test requires Vulkan backend";

    Result ret;
    cmdQueue_ = iglDev_->createCommandQueue({}, &ret);
    ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
    ASSERT_NE(cmdQueue_, nullptr);
  }

  void TearDown() override {}

 protected:
  std::shared_ptr<IDevice> iglDev_;
  std::shared_ptr<ICommandQueue> cmdQueue_;
};

TEST_F(CommandBufferVulkanTest, GetVkCommandBuffer) {
  Result ret;
  auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(cmdBuf, nullptr);

  auto* vulkanCmdBuf = static_cast<vulkan::CommandBuffer*>(cmdBuf.get());
  EXPECT_TRUE(vulkanCmdBuf->getVkCommandBuffer() != nullptr);

  cmdQueue_->submit(*cmdBuf);
}

TEST_F(CommandBufferVulkanTest, DebugGroupLabels) {
  Result ret;
  auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk());
  ASSERT_NE(cmdBuf, nullptr);

  cmdBuf->pushDebugGroupLabel("TestGroup", Color(1.0f, 0.0f, 0.0f, 1.0f));
  cmdBuf->popDebugGroupLabel();

  cmdQueue_->submit(*cmdBuf);
}

TEST_F(CommandBufferVulkanTest, CopyBuffer) {
  Result ret;

  const BufferDesc srcDesc{.type = BufferDesc::BufferTypeBits::Storage,
                           .length = 128,
                           .storage = ResourceStorage::Shared};
  auto srcBuffer = iglDev_->createBuffer(srcDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  const BufferDesc dstDesc{.type = BufferDesc::BufferTypeBits::Storage,
                           .length = 128,
                           .storage = ResourceStorage::Shared};
  auto dstBuffer = iglDev_->createBuffer(dstDesc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  std::vector<uint32_t> srcData(32, 0xCAFEBABE);
  ret = srcBuffer->upload(srcData.data(), BufferRange(128, 0));
  ASSERT_TRUE(ret.isOk());

  auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk());

  cmdBuf->copyBuffer(*srcBuffer, *dstBuffer, 0, 0, 128);
  cmdQueue_->submit(*cmdBuf);

  auto& device = static_cast<vulkan::Device&>(*iglDev_);
  device.getVulkanContext().waitIdle();

  const auto* downloadedData = static_cast<uint32_t*>(dstBuffer->map(BufferRange(128, 0), &ret));
  ASSERT_TRUE(ret.isOk());
  for (size_t i = 0; i < 32; ++i) {
    EXPECT_EQ(downloadedData[i], 0xCAFEBABE);
  }
  dstBuffer->unmap();
}

TEST_F(CommandBufferVulkanTest, FillBuffer) {
  Result ret;
  const uint32_t initialData[] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
  const BufferDesc desc{
      .type = BufferDesc::BufferTypeBits::Storage,
      .data = initialData,
      .length = sizeof(initialData),
      .storage = ResourceStorage::Shared,
  };
  auto buffer = iglDev_->createBuffer(desc, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();

  auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  cmdBuf->fillBuffer(*buffer, BufferRange(2 * sizeof(uint32_t), sizeof(uint32_t)), 0x7Fu);
  cmdQueue_->submit(*cmdBuf);
  cmdBuf->waitUntilCompleted();

  auto* mapped = static_cast<uint32_t*>(buffer->map(BufferRange(sizeof(initialData), 0), &ret));
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(mapped, nullptr);
  EXPECT_EQ(mapped[0], 0xFFFFFFFFu);
  EXPECT_EQ(mapped[1], 0x7F7F7F7Fu);
  EXPECT_EQ(mapped[2], 0x7F7F7F7Fu);
  EXPECT_EQ(mapped[3], 0xFFFFFFFFu);
  buffer->unmap();
}

namespace {
std::shared_ptr<IBuffer> createStorageBuffer(IDevice& device, size_t length, uint32_t fill) {
  const std::vector<uint32_t> initialData(length / sizeof(uint32_t), fill);
  const BufferDesc desc{
      .type = BufferDesc::BufferTypeBits::Storage,
      .data = initialData.data(),
      .length = length,
      .storage = ResourceStorage::Shared,
  };
  Result ret;
  auto buffer = device.createBuffer(desc, &ret);
  EXPECT_TRUE(ret.isOk()) << ret.message.c_str();
  return buffer;
}

std::vector<uint32_t> readBuffer(IBuffer& buffer) {
  Result ret;
  const size_t length = buffer.getSizeInBytes();
  const auto* mapped = static_cast<const uint32_t*>(buffer.map(BufferRange(length, 0), &ret));
  EXPECT_TRUE(ret.isOk()) << ret.message.c_str();
  if (mapped == nullptr) {
    return {};
  }
  std::vector<uint32_t> contents(mapped, mapped + length / sizeof(uint32_t));
  buffer.unmap();
  return contents;
}

// While in scope, every vkQueueSubmit() and vkQueueSubmit2KHR() call with command buffers reports
// VK_ERROR_OUT_OF_DEVICE_MEMORY without reaching the driver, which, as the Vulkan specification
// requires of an out-of-memory submit, leaves the queue, the semaphores and the fence untouched. A
// submission without command buffers (a fence queued alone, which IGL does not make after a
// failure) reaches the driver. There is one QueueSubmitFailure at a time.
class QueueSubmitFailure {
 public:
  explicit QueueSubmitFailure(vulkan::VulkanContext& ctx) :
    // VulkanContext exposes its function table as a const reference to a table that it owns
    table_(const_cast<VulkanFunctionTable&>(ctx.vf_)) {
    state() = {
        .submit = table_.vkQueueSubmit,
        .submit2 = table_.vkQueueSubmit2KHR,
    };
    table_.vkQueueSubmit = submit;
    if (table_.vkQueueSubmit2KHR != nullptr) {
      table_.vkQueueSubmit2KHR = submit2;
    }
  }

  ~QueueSubmitFailure() {
    table_.vkQueueSubmit = state().submit;
    table_.vkQueueSubmit2KHR = state().submit2;
  }

  QueueSubmitFailure(const QueueSubmitFailure&) = delete;
  QueueSubmitFailure& operator=(const QueueSubmitFailure&) = delete;
  QueueSubmitFailure(QueueSubmitFailure&&) = delete;
  QueueSubmitFailure& operator=(QueueSubmitFailure&&) = delete;

  static constexpr VkResult kFailure = VK_ERROR_OUT_OF_DEVICE_MEMORY;

 private:
  struct State {
    PFN_vkQueueSubmit submit = nullptr;
    PFN_vkQueueSubmit2KHR submit2 = nullptr;
  };

  static State& state() {
    static State state;
    return state;
  }

  static VkResult VKAPI_CALL submit(VkQueue queue,
                                    uint32_t submitCount,
                                    const VkSubmitInfo* submits,
                                    VkFence fence) {
    if (submitCount == 0 && state().submit != nullptr) {
      return state().submit(queue, submitCount, submits, fence);
    }
    return kFailure;
  }

  static VkResult VKAPI_CALL submit2(VkQueue queue,
                                     uint32_t submitCount,
                                     const VkSubmitInfo2* submits,
                                     VkFence fence) {
    if (submitCount == 0 && state().submit2 != nullptr) {
      return state().submit2(queue, submitCount, submits, fence);
    }
    return kFailure;
  }

  VulkanFunctionTable& table_;
};

// While in scope, counts vkBeginCommandBuffer(), vkGetFenceFdKHR() and vkQueuePresentKHR() calls,
// fails vkResetCommandBuffer() while `failResets` is set, and fails every vkGetFenceFdKHR() call.
// A scenario that repeats a failing reset `kResetLimit` times waits for something that cannot
// happen: it ends the process instead of hanging. There is one VulkanCallSpy at a time.
class VulkanCallSpy {
 public:
  explicit VulkanCallSpy(vulkan::VulkanContext& ctx) :
    // VulkanContext exposes its function table as a const reference to a table that it owns
    table_(const_cast<VulkanFunctionTable&>(ctx.vf_)) {
    state() = {
        .begin = table_.vkBeginCommandBuffer,
        .reset = table_.vkResetCommandBuffer,
        .getFenceFd = table_.vkGetFenceFdKHR,
        .present = table_.vkQueuePresentKHR,
        .acquire = table_.vkAcquireNextImageKHR,
        .submit = table_.vkQueueSubmit,
        .submit2 = table_.vkQueueSubmit2KHR,
    };
    table_.vkBeginCommandBuffer = begin;
    table_.vkResetCommandBuffer = reset;
    table_.vkGetFenceFdKHR = getFenceFd;
    table_.vkQueuePresentKHR = present;
    table_.vkAcquireNextImageKHR = acquire;
    table_.vkQueueSubmit = submit;
    if (table_.vkQueueSubmit2KHR != nullptr) {
      table_.vkQueueSubmit2KHR = submit2;
    }
  }

  ~VulkanCallSpy() noexcept {
    table_.vkBeginCommandBuffer = state().begin;
    table_.vkResetCommandBuffer = state().reset;
    table_.vkGetFenceFdKHR = state().getFenceFd;
    table_.vkQueuePresentKHR = state().present;
    table_.vkAcquireNextImageKHR = state().acquire;
    table_.vkQueueSubmit = state().submit;
    table_.vkQueueSubmit2KHR = state().submit2;
  }

  VulkanCallSpy(const VulkanCallSpy&) = delete;
  VulkanCallSpy& operator=(const VulkanCallSpy&) = delete;
  VulkanCallSpy(VulkanCallSpy&&) = delete;
  VulkanCallSpy& operator=(VulkanCallSpy&&) = delete;

  void failResets(bool fail) {
    state().failResets = fail;
  }
  [[nodiscard]] int begins() const {
    return state().begins;
  }
  [[nodiscard]] int fenceFdExports() const {
    return state().fenceFdExports;
  }
  [[nodiscard]] int presents() const {
    return state().presents;
  }
  // The semaphore of each vkAcquireNextImageKHR() call.
  [[nodiscard]] const std::vector<VkSemaphore>& acquireSemaphores() const {
    return state().acquireSemaphores;
  }
  // The wait semaphores of each batch that reached the driver.
  [[nodiscard]] const std::vector<std::vector<VkSemaphore>>& submittedWaits() const {
    return state().submittedWaits;
  }

 private:
  static constexpr int kResetLimit = 100000;

  struct State {
    PFN_vkBeginCommandBuffer begin = nullptr;
    PFN_vkResetCommandBuffer reset = nullptr;
    PFN_vkGetFenceFdKHR getFenceFd = nullptr;
    PFN_vkQueuePresentKHR present = nullptr;
    PFN_vkAcquireNextImageKHR acquire = nullptr;
    PFN_vkQueueSubmit submit = nullptr;
    PFN_vkQueueSubmit2KHR submit2 = nullptr;
    std::vector<VkSemaphore> acquireSemaphores;
    std::vector<std::vector<VkSemaphore>> submittedWaits;
    bool failResets{false};
    int begins{0};
    int failedResets{0};
    int fenceFdExports{0};
    int presents{0};
  };

  // Never destroyed: the spy's hooks may run while other static objects are destroyed.
  static State& state() {
    static State* const kState = new State();
    return *kState;
  }

  static VkResult VKAPI_CALL begin(VkCommandBuffer commandBuffer,
                                   const VkCommandBufferBeginInfo* info) {
    ++state().begins;
    return state().begin != nullptr ? state().begin(commandBuffer, info)
                                    : VK_ERROR_INITIALIZATION_FAILED;
  }

  static VkResult VKAPI_CALL reset(VkCommandBuffer commandBuffer, VkCommandBufferResetFlags flags) {
    if (!state().failResets) {
      return state().reset != nullptr ? state().reset(commandBuffer, flags)
                                      : VK_ERROR_INITIALIZATION_FAILED;
    }
    if (++state().failedResets >= kResetLimit) {
      std::fprintf(stderr, "FAILURE: a failing reset was retried %d times\n", kResetLimit);
      std::fflush(stderr);
      std::_Exit(1);
    }
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  }

  static VkResult VKAPI_CALL getFenceFd(VkDevice /*device*/,
                                        const VkFenceGetFdInfoKHR* /*info*/,
                                        int* fd) {
    ++state().fenceFdExports;
    *fd = -1;
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  }

  static VkResult VKAPI_CALL acquire(VkDevice device,
                                     VkSwapchainKHR swapchain,
                                     uint64_t timeout,
                                     VkSemaphore semaphore,
                                     VkFence fence,
                                     uint32_t* imageIndex) {
    state().acquireSemaphores.push_back(semaphore);
    return state().acquire != nullptr
               ? state().acquire(device, swapchain, timeout, semaphore, fence, imageIndex)
               : VK_ERROR_INITIALIZATION_FAILED;
  }

  static VkResult VKAPI_CALL submit(VkQueue queue,
                                    uint32_t count,
                                    const VkSubmitInfo* submits,
                                    VkFence fence) {
    for (uint32_t i = 0; i < count; ++i) {
      state().submittedWaits.emplace_back(
          submits[i].pWaitSemaphores, submits[i].pWaitSemaphores + submits[i].waitSemaphoreCount);
    }
    return state().submit != nullptr ? state().submit(queue, count, submits, fence)
                                     : VK_ERROR_INITIALIZATION_FAILED;
  }

  static VkResult VKAPI_CALL submit2(VkQueue queue,
                                     uint32_t count,
                                     const VkSubmitInfo2* submits,
                                     VkFence fence) {
    for (uint32_t i = 0; i < count; ++i) {
      std::vector<VkSemaphore>& waits = state().submittedWaits.emplace_back();
      for (uint32_t k = 0; k < submits[i].waitSemaphoreInfoCount; ++k) {
        waits.push_back(submits[i].pWaitSemaphoreInfos[k].semaphore);
      }
    }
    return state().submit2 != nullptr ? state().submit2(queue, count, submits, fence)
                                      : VK_ERROR_INITIALIZATION_FAILED;
  }

  static VkResult VKAPI_CALL present(VkQueue queue, const VkPresentInfoKHR* info) {
    ++state().presents;
    return state().present != nullptr ? state().present(queue, info)
                                      : VK_ERROR_INITIALIZATION_FAILED;
  }

  VulkanFunctionTable& table_;
};
} // namespace

TEST_F(CommandBufferVulkanTest, UpdateBuffer) {
  ASSERT_TRUE(iglDev_->hasFeature(DeviceFeatures::UpdateBuffer));
  auto buffer = createStorageBuffer(*iglDev_, 4 * sizeof(uint32_t), 0xFFFFFFFFu);
  ASSERT_NE(buffer, nullptr);

  Result ret;
  auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  const uint32_t data[] = {0x11111111u, 0x22222222u};
  cmdBuf->updateBuffer(*buffer, BufferRange(sizeof(data), sizeof(uint32_t)), data);
  cmdQueue_->submit(*cmdBuf);
  cmdBuf->waitUntilCompleted();

  EXPECT_EQ(readBuffer(*buffer),
            (std::vector<uint32_t>{0xFFFFFFFFu, 0x11111111u, 0x22222222u, 0xFFFFFFFFu}));
}

// vkCmdUpdateBuffer() takes at most 64 KB per call, so larger ranges are split.
TEST_F(CommandBufferVulkanTest, UpdateBufferLargerThan64KB) {
  constexpr size_t kLength = 2 * 65536 + 16;
  auto buffer = createStorageBuffer(*iglDev_, kLength, 0u);
  ASSERT_NE(buffer, nullptr);

  std::vector<uint32_t> data(kLength / sizeof(uint32_t));
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = static_cast<uint32_t>(i) * 0x01000193u;
  }

  Result ret;
  auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  cmdBuf->updateBuffer(*buffer, BufferRange(kLength, 0), data.data());
  cmdQueue_->submit(*cmdBuf);
  cmdBuf->waitUntilCompleted();

  EXPECT_EQ(readBuffer(*buffer), data);
}

// Commands recorded before an update read the old contents; commands recorded after read the new.
TEST_F(CommandBufferVulkanTest, UpdateBufferIsOrderedWithOtherCommands) {
  constexpr size_t kLength = 4 * sizeof(uint32_t);
  auto buffer = createStorageBuffer(*iglDev_, kLength, 0u);
  auto copyBefore = createStorageBuffer(*iglDev_, kLength, 0u);
  auto copyAfter = createStorageBuffer(*iglDev_, kLength, 0u);
  ASSERT_NE(buffer, nullptr);
  ASSERT_NE(copyBefore, nullptr);
  ASSERT_NE(copyAfter, nullptr);

  const std::vector<uint32_t> first(4, 0xAAAAAAAAu);
  const std::vector<uint32_t> second(4, 0x55555555u);

  Result ret;
  auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  cmdBuf->updateBuffer(*buffer, BufferRange(kLength, 0), first.data());
  cmdBuf->copyBuffer(*buffer, *copyBefore, 0, 0, kLength);
  cmdBuf->updateBuffer(*buffer, BufferRange(kLength, 0), second.data());
  cmdBuf->copyBuffer(*buffer, *copyAfter, 0, 0, kLength);
  cmdQueue_->submit(*cmdBuf);
  cmdBuf->waitUntilCompleted();

  EXPECT_EQ(readBuffer(*copyBefore), first);
  EXPECT_EQ(readBuffer(*copyAfter), second);
}

// A command buffer submitted while an earlier one is still pending writes the same buffer without
// changing what the earlier one reads.
TEST_F(CommandBufferVulkanTest, UpdateBufferAcrossCommandBuffersInFlight) {
  constexpr size_t kLength = 4 * sizeof(uint32_t);
  auto buffer = createStorageBuffer(*iglDev_, kLength, 0u);
  auto copy1 = createStorageBuffer(*iglDev_, kLength, 0u);
  auto copy2 = createStorageBuffer(*iglDev_, kLength, 0u);
  ASSERT_NE(buffer, nullptr);
  ASSERT_NE(copy1, nullptr);
  ASSERT_NE(copy2, nullptr);

  const std::vector<uint32_t> first(4, 0x01020304u);
  const std::vector<uint32_t> second(4, 0x0A0B0C0Du);

  Result ret;
  auto cmdBuf1 = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  cmdBuf1->updateBuffer(*buffer, BufferRange(kLength, 0), first.data());
  cmdBuf1->copyBuffer(*buffer, *copy1, 0, 0, kLength);
  cmdQueue_->submit(*cmdBuf1);

  auto cmdBuf2 = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  cmdBuf2->updateBuffer(*buffer, BufferRange(kLength, 0), second.data());
  cmdBuf2->copyBuffer(*buffer, *copy2, 0, 0, kLength);
  cmdQueue_->submit(*cmdBuf2);

  cmdBuf1->waitUntilCompleted();
  cmdBuf2->waitUntilCompleted();

  EXPECT_EQ(readBuffer(*copy1), first);
  EXPECT_EQ(readBuffer(*copy2), second);
}

// Uniform buffers get TRANSFER_DST so updateBuffer() can write them whatever their storage.
TEST_F(CommandBufferVulkanTest, UniformBuffersAcceptUpdateBuffer) {
  for (const ResourceStorage storage : {ResourceStorage::Shared, ResourceStorage::Private}) {
    const BufferDesc desc{
        .type = BufferDesc::BufferTypeBits::Uniform,
        .length = 64,
        .storage = storage,
    };
    Result ret;
    auto buffer = iglDev_->createBuffer(desc, &ret);
    ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
    const auto& vulkanBuffer = static_cast<vulkan::Buffer&>(*buffer);
    EXPECT_NE(vulkanBuffer.getBufferUsageFlags() & VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0u);
  }
}

TEST_F(CommandBufferVulkanTest, WaitUntilCompleted) {
  Result ret;
  auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk());
  ASSERT_NE(cmdBuf, nullptr);

  cmdQueue_->submit(*cmdBuf);
  cmdBuf->waitUntilCompleted();
}

TEST_F(CommandBufferVulkanTest, CreateComputeCommandEncoder) {
  Result ret;
  auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk());
  ASSERT_NE(cmdBuf, nullptr);

  auto encoder = cmdBuf->createComputeCommandEncoder();
  EXPECT_NE(encoder, nullptr);
  encoder->endEncoding();

  cmdQueue_->submit(*cmdBuf);
}

TEST_F(CommandBufferVulkanTest, GetNextSubmitHandle) {
  Result ret;
  auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk());

  auto* vulkanCmdBuf = static_cast<vulkan::CommandBuffer*>(cmdBuf.get());
  auto handle = vulkanCmdBuf->getNextSubmitHandle();
  EXPECT_FALSE(handle.empty());

  cmdQueue_->submit(*cmdBuf);
}

TEST_F(CommandBufferVulkanTest, AcceptedSubmitHandleFollowsTheSubmitAndSurvivesWaits) {
  Result ret;
  auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk());
  ASSERT_NE(cmdBuf, nullptr);

  const auto* vulkanCmdBuf = static_cast<const vulkan::CommandBuffer*>(cmdBuf.get());
  EXPECT_TRUE(vulkanCmdBuf->getAcceptedSubmitHandle().empty());

  const SubmitHandle submitted = cmdQueue_->submit(*cmdBuf);
  ASSERT_NE(submitted, 0u);
  EXPECT_EQ(vulkanCmdBuf->getAcceptedSubmitHandle().handle(), submitted);

  cmdBuf->waitUntilCompleted();
  EXPECT_EQ(vulkanCmdBuf->getAcceptedSubmitHandle().handle(), submitted);
  cmdBuf->waitUntilCompleted();
  EXPECT_EQ(vulkanCmdBuf->getAcceptedSubmitHandle().handle(), submitted);
}

TEST_F(CommandBufferVulkanTest, AcceptedSubmitHandleSurvivesAWaitThatTimesOut) {
  auto& ctx = static_cast<vulkan::Device&>(*iglDev_).getVulkanContext();
  if (!ctx.features().has_VK_KHR_timeline_semaphore || !ctx.vf_.vkSignalSemaphoreKHR) {
    GTEST_SKIP() << "Timeline semaphores are not supported";
  }
  Result ret;
  auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk());
  ASSERT_NE(cmdBuf, nullptr);
  const auto* vulkanCmdBuf = static_cast<const vulkan::CommandBuffer*>(cmdBuf.get());

  // The submission waits for a timeline semaphore that only the host signals, so it cannot
  // complete until then, and a bounded wait times out
  const vulkan::VulkanSemaphore semaphore(ctx.vf_, ctx.getVkDevice(), 0, false, "Pending submit");
  ASSERT_TRUE(ctx.immediate_->waitSemaphore(semaphore.getVkSemaphore(), 1));
  const SubmitHandle submitted = cmdQueue_->submit(*cmdBuf);
  ASSERT_NE(submitted, 0u);
  const uint64_t fenceTimeout = ctx.config_.fenceTimeoutNanoseconds;
  ctx.config_.fenceTimeoutNanoseconds = 10'000'000;
  cmdBuf->waitUntilCompleted();
  ctx.config_.fenceTimeoutNanoseconds = fenceTimeout;
  EXPECT_EQ(vulkanCmdBuf->getAcceptedSubmitHandle().handle(), submitted);
  // the handle identifies the submission; it is not evidence that it completed
  const vulkan::VulkanImmediateCommands::SubmitHandle pending(submitted);
  EXPECT_FALSE(ctx.immediate_->isReady(pending));

  const VkSemaphoreSignalInfo signalInfo = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = semaphore.getVkSemaphore(),
      .value = 1,
  };
  ASSERT_EQ(ctx.vf_.vkSignalSemaphoreKHR(ctx.getVkDevice(), &signalInfo), VK_SUCCESS);
  EXPECT_EQ(ctx.immediate_->wait(pending), VK_SUCCESS);
  EXPECT_EQ(vulkanCmdBuf->getAcceptedSubmitHandle().handle(), submitted);
}

TEST_F(CommandBufferVulkanTest, AFailedVulkanSubmitLeavesNoAcceptedSubmitHandle) {
  auto& ctx = static_cast<vulkan::Device&>(*iglDev_).getVulkanContext();
  Result ret;
  auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk());
  ASSERT_NE(cmdBuf, nullptr);
  const auto* vulkanCmdBuf = static_cast<const vulkan::CommandBuffer*>(cmdBuf.get());

  SubmitHandle submitted = 0;
  {
    const QueueSubmitFailure failure(ctx);
    submitted = cmdQueue_->submit(*cmdBuf);
  }
  // submit() still returns its handle; the accepted handle stays empty
  ASSERT_NE(submitted, 0u);
  EXPECT_TRUE(vulkanCmdBuf->getAcceptedSubmitHandle().empty());
  // nothing ran: a wait returns once the work submitted before it is done, and says so
  EXPECT_EQ(ctx.immediate_->wait(vulkan::VulkanImmediateCommands::SubmitHandle(submitted)),
            VK_ERROR_UNKNOWN);
}

// A submission that Vulkan rejects queues nothing, its fence included: its fence never signals, so
// the handle is refused before any Vulkan call that would wait on or export it.
TEST_F(CommandBufferVulkanTest, AHandleWhoseFenceNeverSignalsIsNotExported) {
  auto& ctx = static_cast<vulkan::Device&>(*iglDev_).getVulkanContext();
  Result ret;
  auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk());
  ASSERT_NE(cmdBuf, nullptr);
  SubmitHandle submitted = 0;
  {
    const QueueSubmitFailure failure(ctx);
    submitted = cmdQueue_->submit(*cmdBuf);
  }
  ASSERT_NE(submitted, 0u);
  const auto* platformDevice = iglDev_->getPlatformDevice<vulkan::PlatformDevice>();
  ASSERT_NE(platformDevice, nullptr);
  const VulkanCallSpy spy(ctx);
  EXPECT_EQ(platformDevice->getVkFenceFromSubmitHandle(submitted), VK_NULL_HANDLE);
  Result exportResult;
  EXPECT_EQ(platformDevice->getFenceFdFromSubmitHandle(submitted, &exportResult), -1);
  EXPECT_EQ(exportResult.code, Result::Code::ArgumentInvalid);
  EXPECT_EQ(spy.fenceFdExports(), 0);
  // A bounded wait, so that a wait on the fence would time out instead of hanging.
  EXPECT_EQ(
      ctx.immediate_->wait(vulkan::VulkanImmediateCommands::SubmitHandle(submitted), 1'000'000),
      VK_ERROR_UNKNOWN);
}

// The handle of a submission that Vulkan rejects never reads ready, before or after the earlier
// work completes, as master's never-signaled fence: no consumer of readiness (deferred destruction,
// timers, sync points) takes it for completed work. A wait on it times out while the earlier work
// runs, and says the submission never completes once that work is done.
TEST_F(CommandBufferVulkanTest, TheHandleOfARejectedSubmissionNeverReadsReady) {
  auto& ctx = static_cast<vulkan::Device&>(*iglDev_).getVulkanContext();
  if (!ctx.features().has_VK_KHR_timeline_semaphore) {
    GTEST_SKIP() << "Timeline semaphores are not supported";
  }
  ctx.immediate_->waitAll();
  // The earlier submission waits for a timeline value the test signals from the host.
  const vulkan::VulkanSemaphore gate(
      ctx.vf_, ctx.getVkDevice(), uint64_t{0}, false, "Semaphore: earlier work gate");
  ASSERT_EQ(gate.initResult(), VK_SUCCESS);
  Result ret;
  auto earlier = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(earlier, nullptr);
  ASSERT_TRUE(ctx.immediate_->waitSemaphore(gate.getVkSemaphore(), 1));
  const SubmitHandle earlierHandle = cmdQueue_->submit(*earlier);
  ASSERT_NE(earlierHandle, 0u);

  auto failed = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(failed, nullptr);
  SubmitHandle failedHandle = 0;
  {
    const QueueSubmitFailure failure(ctx);
    failedHandle = cmdQueue_->submit(*failed);
  }
  ASSERT_NE(failedHandle, 0u);
  const vulkan::VulkanImmediateCommands::SubmitHandle rejected(failedHandle);
  EXPECT_FALSE(ctx.immediate_->isReady(rejected));
  EXPECT_EQ(ctx.immediate_->wait(rejected, 1'000'000), VK_TIMEOUT);

  const VkSemaphoreSignalInfo signal = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = gate.getVkSemaphore(),
      .value = 1,
  };
  ASSERT_EQ(ctx.vf_.vkSignalSemaphore(ctx.getVkDevice(), &signal), VK_SUCCESS);
  EXPECT_EQ(ctx.immediate_->wait(rejected, UINT64_MAX), VK_ERROR_UNKNOWN);
  EXPECT_TRUE(
      ctx.immediate_->isReady(vulkan::VulkanImmediateCommands::SubmitHandle(earlierHandle)));
  EXPECT_FALSE(ctx.immediate_->isReady(rejected));
}

// A deferred deletion keyed to a rejected submission runs once the work published before it is
// done, and not before; a later deletion queued behind it then runs too. The rejected handle still
// never reads ready.
TEST_F(CommandBufferVulkanTest, ADeferredDeletionOfARejectedSubmissionRunsAfterTheEarlierWork) {
  auto& ctx = static_cast<vulkan::Device&>(*iglDev_).getVulkanContext();
  if (!ctx.features().has_VK_KHR_timeline_semaphore) {
    GTEST_SKIP() << "Timeline semaphores are not supported";
  }
  ctx.immediate_->waitAll();
  // The earlier submission waits for a timeline value the test signals from the host.
  const vulkan::VulkanSemaphore gate(
      ctx.vf_, ctx.getVkDevice(), uint64_t{0}, false, "Semaphore: deferred deletion gate");
  ASSERT_EQ(gate.initResult(), VK_SUCCESS);
  Result ret;
  auto earlier = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(earlier, nullptr);
  ASSERT_TRUE(ctx.immediate_->waitSemaphore(gate.getVkSemaphore(), 1));
  const SubmitHandle earlierHandle = cmdQueue_->submit(*earlier);
  ASSERT_NE(earlierHandle, 0u);

  // Queued while the rejected command buffer records, deletion A is keyed to its handle; its
  // submission runs the deferred tasks that are ready, while the earlier work is not done.
  auto failed = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(failed, nullptr);
  const auto ranA = std::make_shared<bool>(false);
  ctx.deferredTask(std::packaged_task<void()>([ranA]() { *ranA = true; }));
  SubmitHandle failedHandle = 0;
  {
    const QueueSubmitFailure failure(ctx);
    failedHandle = cmdQueue_->submit(*failed);
  }
  ASSERT_NE(failedHandle, 0u);
  EXPECT_FALSE(*ranA);
  const VkSemaphoreSignalInfo signal = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = gate.getVkSemaphore(),
      .value = 1,
  };
  // With no recording open after the rejection, a task queued without a handle (deletion C) is
  // keyed to the last published submission: the earlier one.
  const auto ranC = std::make_shared<bool>(false);
  ctx.deferredTask(std::packaged_task<void()>([ranC]() { *ranC = true; }));
  ASSERT_FALSE(ctx.deferredTasks.empty());
  EXPECT_EQ(ctx.deferredTasks.back().handle.handle(), earlierHandle);

  ASSERT_EQ(ctx.vf_.vkSignalSemaphore(ctx.getVkDevice(), &signal), VK_SUCCESS);
  ASSERT_EQ(ctx.immediate_->wait(vulkan::VulkanImmediateCommands::SubmitHandle(earlierHandle),
                                 UINT64_MAX),
            VK_SUCCESS);
  // Deletion B is keyed to a later accepted submission, which waits for a second host-signaled
  // gate. Its submission runs the deferred tasks that are ready: A and C, whose earlier work is
  // done, and not B, whose submission is pending.
  const vulkan::VulkanSemaphore laterGate(
      ctx.vf_, ctx.getVkDevice(), uint64_t{0}, false, "Semaphore: later deletion gate");
  ASSERT_EQ(laterGate.initResult(), VK_SUCCESS);
  auto later = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(later, nullptr);
  const auto ranB = std::make_shared<bool>(false);
  ctx.deferredTask(std::packaged_task<void()>([ranB]() { *ranB = true; }));
  ASSERT_TRUE(ctx.immediate_->waitSemaphore(laterGate.getVkSemaphore(), 1));
  const SubmitHandle laterHandle = cmdQueue_->submit(*later);
  ASSERT_NE(laterHandle, 0u);
  EXPECT_TRUE(*ranA);
  EXPECT_TRUE(*ranC);
  EXPECT_FALSE(*ranB);

  const VkSemaphoreSignalInfo laterSignal = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = laterGate.getVkSemaphore(),
      .value = 1,
  };
  ASSERT_EQ(ctx.vf_.vkSignalSemaphore(ctx.getVkDevice(), &laterSignal), VK_SUCCESS);
  later->waitUntilCompleted();
  // `CommandQueue::submit()` runs the deferred tasks that are ready after each submission.
  auto next = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(next, nullptr);
  cmdQueue_->submit(*next);
  next->waitUntilCompleted();
  EXPECT_TRUE(*ranB);
  EXPECT_FALSE(
      ctx.immediate_->isReady(vulkan::VulkanImmediateCommands::SubmitHandle(failedHandle)));
}

// A completed submission A whose command buffer reset fails (its fence reset succeeds) is
// quarantined: a deferred deletion keyed to A runs, and so does one keyed to a rejected submission
// published after A (its predecessor), instead of both waiting for ever.
TEST_F(CommandBufferVulkanTest, DeferredDeletionsRunAfterACompletedRowIsQuarantined) {
  auto& ctx = static_cast<vulkan::Device&>(*iglDev_).getVulkanContext();
  // a bounded wait at teardown, should a deletion still be waiting
  ctx.config_.fenceTimeoutNanoseconds = 100'000'000;
  ctx.immediate_->waitAll();
  Result ret;
  auto first = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(first, nullptr);
  const SubmitHandle completed = cmdQueue_->submit(*first);
  ASSERT_NE(completed, 0u);
  {
    VulkanCallSpy spy(ctx);
    spy.failResets(true);
    // the purge after the wait frees the completed row: its command buffer reset fails, its fence
    // reset succeeds
    first->waitUntilCompleted();
    ctx.immediate_->waitAll();
    spy.failResets(false);
  }
  const vulkan::VulkanImmediateCommands::SubmitHandle completedHandle(completed);
  EXPECT_TRUE(ctx.immediate_->isReady(completedHandle));
  const auto ranA = std::make_shared<bool>(false);
  ctx.deferredTask(std::packaged_task<void()>([ranA]() { *ranA = true; }), completedHandle);

  // A rejected submission published after A: A is the submission published before it.
  auto failed = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(failed, nullptr);
  SubmitHandle failedHandle = 0;
  {
    const QueueSubmitFailure failure(ctx);
    failedHandle = cmdQueue_->submit(*failed);
  }
  ASSERT_NE(failedHandle, 0u);
  const auto ranB = std::make_shared<bool>(false);
  ctx.deferredTask(std::packaged_task<void()>([ranB]() { *ranB = true; }),
                   vulkan::VulkanImmediateCommands::SubmitHandle(failedHandle));

  // `CommandQueue::submit()` runs the deferred tasks that are ready after each submission.
  auto next = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(next, nullptr);
  cmdQueue_->submit(*next);
  next->waitUntilCompleted();
  EXPECT_TRUE(*ranA);
  EXPECT_TRUE(*ranB);
  EXPECT_FALSE(
      ctx.immediate_->isReady(vulkan::VulkanImmediateCommands::SubmitHandle(failedHandle)));
}

// A timed submission that Vulkan does not accept (out of memory) publishes no measurement: its
// query resets and timestamps never ran, so the slot's queries still hold an earlier measurement,
// which must never be read as the newest one.
TEST_F(CommandBufferVulkanTest, ARejectedTimedSubmissionPublishesNoMeasurement) {
  if (!iglDev_->hasFeature(DeviceFeatures::Timers)) {
    GTEST_SKIP() << "Timers are not supported";
  }
  auto& ctx = static_cast<vulkan::Device&>(*iglDev_).getVulkanContext();
  Result ret;
  const std::shared_ptr<ITimer> timer = iglDev_->createTimer(&ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(timer, nullptr);
  const std::shared_ptr<ITexture> texture = iglDev_->createTexture(
      TextureDesc::new2D(
          TextureFormat::RGBA_UNorm8, 512, 512, TextureDesc::TextureUsageBits::Attachment),
      &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(texture, nullptr);
  const std::shared_ptr<IFramebuffer> framebuffer =
      iglDev_->createFramebuffer({.colorAttachments = {{.texture = texture}}}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message;
  ASSERT_NE(framebuffer, nullptr);
  // Measures `passes` clears with a new command buffer; Vulkan rejects it when `reject` is set.
  const auto measure = [&](uint32_t passes, bool reject) {
    Result result;
    const std::shared_ptr<ICommandBuffer> cmdBuf =
        cmdQueue_->createCommandBuffer({.timer = timer}, &result);
    ASSERT_TRUE(result.isOk()) << result.message;
    ASSERT_NE(cmdBuf, nullptr);
    for (uint32_t i = 0; i < passes; ++i) {
      const RenderPassDesc renderPass{.colorAttachments = {{.loadAction = LoadAction::Clear,
                                                            .storeAction = StoreAction::Store}}};
      auto encoder = cmdBuf->createRenderCommandEncoder(renderPass, framebuffer, {}, &result);
      ASSERT_TRUE(result.isOk()) << result.message;
      ASSERT_NE(encoder, nullptr);
      encoder->endEncoding();
    }
    std::optional<QueueSubmitFailure> failure;
    if (reject) {
      failure.emplace(ctx);
    }
    EXPECT_NE(cmdQueue_->submit(*cmdBuf), 0u);
    failure.reset();
    ctx.immediate_->waitAll();
  };
  // The first slot holds a long measurement; the other slots, in turn, short ones.
  ASSERT_NO_FATAL_FAILURE(measure(64, false));
  ASSERT_TRUE(timer->resultsAvailable());
  const uint64_t longMeasurement = timer->getElapsedTimeNanos();
  for (uint32_t slot = 1; slot < vulkan::Timer::kNumSlots; ++slot) {
    ASSERT_NO_FATAL_FAILURE(measure(1, false)) << slot;
  }
  const uint64_t newest = timer->getElapsedTimeNanos();
  ASSERT_NE(newest, longMeasurement);

  // The first slot again, in a submission Vulkan rejects.
  ASSERT_NO_FATAL_FAILURE(measure(1, true));
  EXPECT_EQ(timer->getElapsedTimeNanos(), newest);
}

TEST_F(CommandBufferVulkanTest, CreateRenderCommandEncoder) {
  Result ret;

  const TextureDesc texDesc = TextureDesc::new2D(TextureFormat::RGBA_UNorm8,
                                                 4,
                                                 4,
                                                 TextureDesc::TextureUsageBits::Attachment |
                                                     TextureDesc::TextureUsageBits::Sampled);
  const auto colorTex = iglDev_->createTexture(texDesc, &ret);
  ASSERT_TRUE(ret.isOk());
  ASSERT_NE(colorTex, nullptr);

  const FramebufferDesc fbDesc{.colorAttachments = {{.texture = colorTex}}};
  const auto fb = iglDev_->createFramebuffer(fbDesc, &ret);
  ASSERT_TRUE(ret.isOk());
  ASSERT_NE(fb, nullptr);

  const auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk());
  ASSERT_NE(cmdBuf, nullptr);

  const RenderPassDesc rpDesc{
      .colorAttachments = {{.loadAction = LoadAction::Clear, .storeAction = StoreAction::Store}}};

  const auto encoder = cmdBuf->createRenderCommandEncoder(rpDesc, fb, {}, &ret);
  ASSERT_TRUE(ret.isOk());
  ASSERT_NE(encoder, nullptr);
  encoder->endEncoding();

  cmdQueue_->submit(*cmdBuf);
  cmdBuf->waitUntilCompleted();
}

TEST_F(CommandBufferVulkanTest, MultipleSequentialSubmits) {
  for (int i = 0; i < 3; ++i) {
    Result ret;
    const auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
    ASSERT_TRUE(ret.isOk()) << "Failed on iteration " << i;
    ASSERT_NE(cmdBuf, nullptr);

    cmdQueue_->submit(*cmdBuf);
    cmdBuf->waitUntilCompleted();
  }
}

TEST_F(CommandBufferVulkanTest, NestedDebugGroupLabels) {
  Result ret;
  const auto cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk());
  ASSERT_NE(cmdBuf, nullptr);

  cmdBuf->pushDebugGroupLabel("Outer", Color(1.0f, 0.0f, 0.0f, 1.0f));
  cmdBuf->pushDebugGroupLabel("Inner", Color(0.0f, 1.0f, 0.0f, 1.0f));
  cmdBuf->popDebugGroupLabel();
  cmdBuf->popDebugGroupLabel();

  cmdQueue_->submit(*cmdBuf);
  cmdBuf->waitUntilCompleted();
}

#if IGL_PLATFORM_LINUX
// A headless surface on Linux, for a swapchain whose image a command buffer presents
class CommandBufferSwapchainVulkanTest : public CommandBufferVulkanTest {
 public:
  void SetUp() override {
    setDebugBreakEnabled(false);
    vulkan::VulkanContextConfig config = util::device::vulkan::getContextConfig();
    config.headless = true;
    iglDev_ = util::device::vulkan::createTestDevice(config);
    ASSERT_NE(iglDev_, nullptr);
    Result ret;
    cmdQueue_ = iglDev_->createCommandQueue({}, &ret);
    ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
    ASSERT_NE(cmdQueue_, nullptr);
    ASSERT_TRUE(context().initSwapchain(kSwapchainSize, kSwapchainSize).isOk());
  }

 protected:
  static constexpr uint32_t kSwapchainSize = 4;

  [[nodiscard]] vulkan::VulkanContext& context() const {
    return static_cast<vulkan::Device&>(*iglDev_).getVulkanContext();
  }

  // Presents the swapchain image from a command buffer whose submission finds the injected
  // semaphores full: with the timeline semaphore the queue cannot signal it, without it the queue
  // cannot wait for the swapchain's semaphore, and either way it discards the command buffer.
  // Presents the current swapchain image from a new command buffer, whose submission Vulkan fails
  // with out of memory when `failSubmit` is set, and waits for it.
  void presentFrame(bool failSubmit) const;
  // Submits an empty command buffer and waits for it.
  void submitEmptyCommandBuffer() const;
  // Presents from a command buffer whose submission Vulkan fails with out of memory, then presents
  // the same image from the next one.
  void expectAnUnacceptedSubmissionPresentsNothing(bool useTimelineSemaphore) const;

  void expectNoAcceptedHandleForARefusedPresentation(bool useTimelineSemaphore) const {
    vulkan::VulkanContext& ctx = context();
    if (!useTimelineSemaphore) {
      ctx.timelineSemaphore_.reset();
    } else if (!ctx.timelineSemaphore_) {
      GTEST_SKIP() << "Timeline semaphores are not supported";
    }
    Result ret;
    const std::shared_ptr<ITexture> drawable =
        iglDev_->getPlatformDevice<vulkan::PlatformDevice>()->createTextureFromNativeDrawable(&ret);
    ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
    ASSERT_NE(drawable, nullptr);
    const std::shared_ptr<ICommandBuffer> cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
    ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
    ASSERT_NE(cmdBuf, nullptr);
    const auto* vulkanCmdBuf = static_cast<const vulkan::CommandBuffer*>(cmdBuf.get());
    const vulkan::VulkanImmediateCommands::SubmitHandle recording =
        vulkanCmdBuf->getNextSubmitHandle();
    cmdBuf->present(drawable);

    // timeline semaphores to signal, binary ones to wait for
    std::vector<std::unique_ptr<vulkan::VulkanSemaphore>> semaphores;
    for (uint32_t i = 0; i != vulkan::VulkanImmediateCommands::kMaxInjectedSemaphores; ++i) {
      semaphores.push_back(
          useTimelineSemaphore
              ? std::make_unique<vulkan::VulkanSemaphore>(
                    ctx.vf_, ctx.getVkDevice(), uint64_t{0}, false, "Injected semaphore")
              : std::make_unique<vulkan::VulkanSemaphore>(
                    ctx.vf_, ctx.getVkDevice(), false, "Injected semaphore"));
      ASSERT_EQ(semaphores.back()->initResult(), VK_SUCCESS);
      ASSERT_NE(semaphores.back()->getVkSemaphore(), VK_NULL_HANDLE);
      ASSERT_TRUE(useTimelineSemaphore
                      ? ctx.immediate_->signalSemaphore(semaphores.back()->getVkSemaphore(), 1)
                      : ctx.immediate_->waitSemaphore(semaphores.back()->getVkSemaphore(), 0));
    }
    EXPECT_EQ(cmdQueue_->submit(*cmdBuf), 0u);
    EXPECT_TRUE(vulkanCmdBuf->getAcceptedSubmitHandle().empty());
    // nothing was submitted
    EXPECT_TRUE(ctx.immediate_->isReady(recording));
  }
};

// A presenting submission that Vulkan does not accept (out of memory) signals no presentation
// semaphore, so nothing is presented, and the acquire wait of the image goes into the next
// submission.
TEST_F(CommandBufferSwapchainVulkanTest, AnUnacceptedSubmissionPresentsNothing) {
  expectAnUnacceptedSubmissionPresentsNothing(true);
}

TEST_F(CommandBufferSwapchainVulkanTest,
       AnUnacceptedSubmissionPresentsNothingWithBinarySemaphores) {
  expectAnUnacceptedSubmissionPresentsNothing(false);
}

void CommandBufferSwapchainVulkanTest::presentFrame(const bool failSubmit) const {
  Result ret;
  const std::shared_ptr<ITexture> drawable =
      iglDev_->getPlatformDevice<vulkan::PlatformDevice>()->createTextureFromNativeDrawable(&ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(drawable, nullptr);
  const std::shared_ptr<ICommandBuffer> cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(cmdBuf, nullptr);
  cmdBuf->present(drawable);
  std::optional<QueueSubmitFailure> failure;
  if (failSubmit) {
    failure.emplace(context());
  }
  EXPECT_NE(cmdQueue_->submit(*cmdBuf), 0u);
  failure.reset();
  cmdBuf->waitUntilCompleted();
}

void CommandBufferSwapchainVulkanTest::submitEmptyCommandBuffer() const {
  Result ret;
  const std::shared_ptr<ICommandBuffer> cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(cmdBuf, nullptr);
  EXPECT_NE(cmdQueue_->submit(*cmdBuf), 0u);
  cmdBuf->waitUntilCompleted();
}

void CommandBufferSwapchainVulkanTest::expectAnUnacceptedSubmissionPresentsNothing(
    bool useTimelineSemaphore) const {
  vulkan::VulkanContext& ctx = context();
  if (!useTimelineSemaphore) {
    ctx.timelineSemaphore_.reset();
  } else if (!ctx.timelineSemaphore_) {
    GTEST_SKIP() << "Timeline semaphores are not supported";
  }
  const VulkanCallSpy spy(ctx);
  ASSERT_NO_FATAL_FAILURE(presentFrame(true));
  EXPECT_EQ(spy.presents(), 0);
  ASSERT_EQ(spy.acquireSemaphores().size(), 1u);
  const VkSemaphore acquired = spy.acquireSemaphores().front();
  // With timeline semaphores the acquire wait of the image was injected when it was acquired; as
  // nothing was queued, it goes into the next submission. Without them, every presenting submission
  // injects it.
  EXPECT_EQ(ctx.immediate_->hasPendingInjectedSemaphores(), useTimelineSemaphore);

  // The next frame presents the same image, without a new acquire, after waiting for the semaphore
  // that acquire signaled, from a layout the GPU really left (the validation layers fail the test
  // otherwise).
  const size_t batches = spy.submittedWaits().size();
  ASSERT_NO_FATAL_FAILURE(presentFrame(false));
  EXPECT_EQ(spy.presents(), 1);
  EXPECT_EQ(spy.acquireSemaphores().size(), 1u);
  ASSERT_EQ(spy.submittedWaits().size(), batches + 1);
  const std::vector<VkSemaphore>& waits = spy.submittedWaits().back();
  EXPECT_NE(std::find(waits.begin(), waits.end(), acquired), waits.end());
  EXPECT_FALSE(ctx.immediate_->hasPendingInjectedSemaphores());
}

// With timeline semaphores, a submission that does not present, carries the acquire wait injected
// when the image was acquired, and queues nothing (out of memory) leaves that wait to the next
// submission: the next frame presents the image after waiting on the exact semaphore the acquire
// signaled.
TEST_F(CommandBufferSwapchainVulkanTest,
       AnUnacceptedSubmissionThatDoesNotPresentKeepsTheAcquireWait) {
  vulkan::VulkanContext& ctx = context();
  if (!ctx.timelineSemaphore_) {
    GTEST_SKIP() << "Timeline semaphores are not supported";
  }
  const VulkanCallSpy spy(ctx);
  Result ret;
  const std::shared_ptr<ITexture> drawable =
      iglDev_->getPlatformDevice<vulkan::PlatformDevice>()->createTextureFromNativeDrawable(&ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(drawable, nullptr);
  ASSERT_EQ(spy.acquireSemaphores().size(), 1u);
  const VkSemaphore acquired = spy.acquireSemaphores().front();
  {
    const std::shared_ptr<ICommandBuffer> cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
    ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
    ASSERT_NE(cmdBuf, nullptr);
    const QueueSubmitFailure failure(ctx);
    EXPECT_NE(cmdQueue_->submit(*cmdBuf), 0u);
  }
  EXPECT_TRUE(ctx.immediate_->hasPendingInjectedSemaphores());
  const size_t batches = spy.submittedWaits().size();
  ASSERT_NO_FATAL_FAILURE(presentFrame(false));
  EXPECT_EQ(spy.presents(), 1);
  EXPECT_EQ(spy.acquireSemaphores().size(), 1u);
  ASSERT_EQ(spy.submittedWaits().size(), batches + 1);
  const std::vector<VkSemaphore>& waits = spy.submittedWaits().back();
  EXPECT_NE(std::find(waits.begin(), waits.end(), acquired), waits.end());
  EXPECT_FALSE(ctx.immediate_->hasPendingInjectedSemaphores());
}

// A kept acquire wait does not outlive its swapchain: after a submission that queued nothing kept
// it, recreating the swapchain destroys the acquire semaphore, and the next submission does not
// wait on it (the validation layers fail the test on a wait on a destroyed semaphore).
TEST_F(CommandBufferSwapchainVulkanTest, AKeptAcquireWaitIsDroppedWhenTheSwapchainIsRecreated) {
  vulkan::VulkanContext& ctx = context();
  if (!ctx.timelineSemaphore_) {
    GTEST_SKIP() << "Timeline semaphores are not supported";
  }
  const VulkanCallSpy spy(ctx);
  Result ret;
  const std::shared_ptr<ITexture> drawable =
      iglDev_->getPlatformDevice<vulkan::PlatformDevice>()->createTextureFromNativeDrawable(&ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(drawable, nullptr);
  ASSERT_EQ(spy.acquireSemaphores().size(), 1u);
  const VkSemaphore acquired = spy.acquireSemaphores().front();
  {
    const std::shared_ptr<ICommandBuffer> cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
    ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
    ASSERT_NE(cmdBuf, nullptr);
    const QueueSubmitFailure failure(ctx);
    EXPECT_NE(cmdQueue_->submit(*cmdBuf), 0u);
  }
  ASSERT_TRUE(ctx.immediate_->hasPendingInjectedSemaphores());

  ASSERT_TRUE(ctx.initSwapchain(kSwapchainSize, kSwapchainSize).isOk());
  EXPECT_FALSE(ctx.immediate_->hasPendingInjectedSemaphores());
  const size_t batches = spy.submittedWaits().size();
  ASSERT_NO_FATAL_FAILURE(submitEmptyCommandBuffer());
  ASSERT_EQ(spy.submittedWaits().size(), batches + 1);
  const std::vector<VkSemaphore>& waits = spy.submittedWaits().back();
  EXPECT_EQ(std::find(waits.begin(), waits.end(), acquired), waits.end());
}

TEST_F(CommandBufferSwapchainVulkanTest,
       AnAcceptedSubmissionBetweenTwoUnacceptedPresentsWaitsOnce) {
  vulkan::VulkanContext& ctx = context();
  if (!ctx.timelineSemaphore_) {
    GTEST_SKIP() << "Timeline semaphores are not supported";
  }
  const VulkanCallSpy spy(ctx);
  ASSERT_NO_FATAL_FAILURE(presentFrame(true));
  ASSERT_EQ(spy.acquireSemaphores().size(), 1u);
  const VkSemaphore acquired = spy.acquireSemaphores().front();
  const auto waitsOnAcquire = [&](const std::vector<VkSemaphore>& waits) {
    return std::find(waits.begin(), waits.end(), acquired) != waits.end();
  };
  // An accepted submission that does not present takes the carried acquire wait.
  ASSERT_NO_FATAL_FAILURE(submitEmptyCommandBuffer());
  ASSERT_FALSE(spy.submittedWaits().empty());
  EXPECT_TRUE(waitsOnAcquire(spy.submittedWaits().back()));
  // The next unaccepted present did not carry that wait, so nothing is carried again.
  ASSERT_NO_FATAL_FAILURE(presentFrame(true));
  EXPECT_FALSE(ctx.immediate_->hasPendingInjectedSemaphores());
  // The present after it waits on no consumed semaphore (a wait on a binary semaphore nothing
  // signals would never end).
  ASSERT_NO_FATAL_FAILURE(presentFrame(false));
  EXPECT_EQ(spy.presents(), 1);
  EXPECT_FALSE(waitsOnAcquire(spy.submittedWaits().back()));
}

// A command buffer that does not present but renders into the acquired swapchain image, and whose
// submission Vulkan rejects (out of memory): the recording's layout transitions never ran, so the
// image's tracked layout is undefined afterwards, and the next present's barrier starts from it,
// not from the attachment layout the GPU never reached (the validation layers fail the test
// otherwise).
TEST_F(CommandBufferSwapchainVulkanTest,
       ARejectedRenderToTheDrawableLeavesNoLayoutTheGpuNeverReached) {
  vulkan::VulkanContext& ctx = context();
  const VulkanCallSpy spy(ctx);
  Result ret;
  const std::shared_ptr<ITexture> drawable =
      iglDev_->getPlatformDevice<vulkan::PlatformDevice>()->createTextureFromNativeDrawable(&ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(drawable, nullptr);
  const std::shared_ptr<IFramebuffer> framebuffer =
      iglDev_->createFramebuffer({.colorAttachments = {{.texture = drawable}}}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(framebuffer, nullptr);
  const vulkan::VulkanImage& image =
      static_cast<const vulkan::Texture&>(*drawable).getVulkanTexture().image;
  {
    const std::shared_ptr<ICommandBuffer> cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
    ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
    ASSERT_NE(cmdBuf, nullptr);
    const RenderPassDesc renderPass{
        .colorAttachments = {{.loadAction = LoadAction::Clear, .storeAction = StoreAction::Store}}};
    auto encoder = cmdBuf->createRenderCommandEncoder(renderPass, framebuffer, {}, &ret);
    ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
    ASSERT_NE(encoder, nullptr);
    encoder->endEncoding();
    ASSERT_NE(image.imageLayout_, VK_IMAGE_LAYOUT_UNDEFINED);
    const QueueSubmitFailure failure(ctx);
    EXPECT_NE(cmdQueue_->submit(*cmdBuf), 0u);
  }
  EXPECT_EQ(image.imageLayout_, VK_IMAGE_LAYOUT_UNDEFINED);
  ASSERT_NO_FATAL_FAILURE(presentFrame(false));
  EXPECT_EQ(spy.presents(), 1);
}

// A recording that is discarded (its submission finds the injected semaphores full) and whose
// command buffer cannot be reset: its row stays out of the pool, and its handle, whose fence was
// never submitted, reads as recycled, as a discarded recording's handle does when its row is freed,
// so a wait on it returns at once.
TEST_F(CommandBufferSwapchainVulkanTest, ARecordingDiscardedWithAFailedResetReadsReady) {
  vulkan::VulkanContext& ctx = context();
  if (!ctx.timelineSemaphore_) {
    GTEST_SKIP() << "Timeline semaphores are not supported";
  }
  Result ret;
  const std::shared_ptr<ITexture> drawable =
      iglDev_->getPlatformDevice<vulkan::PlatformDevice>()->createTextureFromNativeDrawable(&ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(drawable, nullptr);
  const std::shared_ptr<ICommandBuffer> cmdBuf = cmdQueue_->createCommandBuffer({}, &ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(cmdBuf, nullptr);
  const vulkan::VulkanImmediateCommands::SubmitHandle recording =
      static_cast<const vulkan::CommandBuffer&>(*cmdBuf).getNextSubmitHandle();
  cmdBuf->present(drawable);
  std::vector<std::unique_ptr<vulkan::VulkanSemaphore>> semaphores;
  for (uint32_t i = 0; i != vulkan::VulkanImmediateCommands::kMaxInjectedSemaphores; ++i) {
    semaphores.push_back(std::make_unique<vulkan::VulkanSemaphore>(
        ctx.vf_, ctx.getVkDevice(), uint64_t{0}, false, "Injected semaphore"));
    ASSERT_EQ(semaphores.back()->initResult(), VK_SUCCESS);
    ASSERT_TRUE(ctx.immediate_->signalSemaphore(semaphores.back()->getVkSemaphore(), 1));
  }
  {
    VulkanCallSpy spy(ctx);
    spy.failResets(true);
    EXPECT_EQ(cmdQueue_->submit(*cmdBuf), 0u);
    spy.failResets(false);
  }
  EXPECT_TRUE(ctx.immediate_->isReady(recording));
  // A bounded wait, so that a wait on the never-submitted fence would time out instead of hanging.
  EXPECT_EQ(ctx.immediate_->wait(recording, 100'000'000), VK_SUCCESS);
  EXPECT_FALSE(ctx.isDeviceLost());
}

// With timeline semaphores, a presenting submission that Vulkan does not queue (out of memory)
// signals no timeline value, so the image's next acquire does not wait for it: the wait value of
// the image stays the one an accepted submission signals. The next frame presents the same image,
// and the acquire after it waits only for a value the timeline already reached (checked before the
// acquire, so a regression fails instead of blocking).
TEST_F(CommandBufferSwapchainVulkanTest,
       ARejectedPresentLeavesNoTimelineWaitValueThatNeverSignals) {
  vulkan::VulkanContext& ctx = context();
  if (!ctx.timelineSemaphore_ || ctx.vf_.vkGetSemaphoreCounterValueKHR == nullptr) {
    GTEST_SKIP() << "Timeline semaphores are not supported";
  }
  const auto timelineValue = [&ctx]() {
    uint64_t value = 0;
    EXPECT_EQ(ctx.vf_.vkGetSemaphoreCounterValueKHR(
                  ctx.getVkDevice(), ctx.timelineSemaphore_->getVkSemaphore(), &value),
              VK_SUCCESS);
    return value;
  };
  const VulkanCallSpy spy(ctx);
  ASSERT_NO_FATAL_FAILURE(presentFrame(true));
  EXPECT_EQ(spy.presents(), 0);
  const uint32_t image = ctx.swapchain_->getCurrentImageIndex();
  // nothing was queued, so nothing will signal the value the rejected submission carried
  EXPECT_LE(ctx.swapchain_->timelineWaitValues[image], timelineValue());

  ASSERT_NO_FATAL_FAILURE(presentFrame(false));
  EXPECT_EQ(spy.presents(), 1);
  EXPECT_EQ(ctx.swapchain_->getCurrentImageIndex(), image);
  // the accepted submission completed: the value the next acquire waits for is reached
  EXPECT_LE(ctx.swapchain_->timelineWaitValues[image], timelineValue());
  ASSERT_LE(ctx.swapchain_->timelineWaitValues[ctx.swapchain_->getCurrentImageIndex()],
            timelineValue());
  Result ret;
  const std::shared_ptr<ITexture> next =
      iglDev_->getPlatformDevice<vulkan::PlatformDevice>()->createTextureFromNativeDrawable(&ret);
  ASSERT_TRUE(ret.isOk()) << ret.message.c_str();
  ASSERT_NE(next, nullptr);
  ASSERT_NO_FATAL_FAILURE(presentFrame(false));
  EXPECT_EQ(spy.presents(), 2);
}

TEST_F(CommandBufferSwapchainVulkanTest, ASubmitRefusedForInjectedSemaphoresHasNoAcceptedHandle) {
  expectNoAcceptedHandleForARefusedPresentation(true);
}

TEST_F(CommandBufferSwapchainVulkanTest, ADiscardedCommandBufferHasNoAcceptedSubmitHandle) {
  expectNoAcceptedHandleForARefusedPresentation(false);
}
#endif // IGL_PLATFORM_LINUX

} // namespace igl::tests

#endif // IGL_PLATFORM_WINDOWS || IGL_PLATFORM_ANDROID || IGL_PLATFORM_MACOSX || IGL_PLATFORM_LINUX
