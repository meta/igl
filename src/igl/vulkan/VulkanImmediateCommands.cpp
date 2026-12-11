/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "VulkanImmediateCommands.h"

#include <algorithm>
#include <array>
#include <type_traits>
#include <igl/vulkan/Common.h>

namespace igl::vulkan {

static_assert(std::is_trivially_copyable_v<VulkanImmediateCommands::SubmitHandle>);

VulkanImmediateCommands::VulkanImmediateCommands(const VulkanFunctionTable& vf,
                                                 VkDevice device,
                                                 uint32_t queueFamilyIndex,
                                                 bool exportableFences,
                                                 bool useTimelineSemaphore,
                                                 bool useSynchronization2,
                                                 const char* debugName,
                                                 bool chainSubmitsWithSemaphores) :
  vf_(vf),
  device_(device),
  debugName_(debugName),
  lastSubmitSemaphore_({
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = VK_NULL_HANDLE,
      .value = 0ULL,
      .stageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      .deviceIndex = 0UL,
  }),
  useTimelineSemaphore_(useTimelineSemaphore),
  useTimelineSemaphoreAndSynchronization2_(useTimelineSemaphore && useSynchronization2),
  chainSubmitsWithSemaphores_(chainSubmitsWithSemaphores) {
  IGL_PROFILER_FUNCTION();

  vf_.vkGetDeviceQueue(device_, queueFamilyIndex, 0, &queue_);

  initResult_ = ivkCreateCommandPool(&vf_,
                                     device_,
                                     VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT |
                                         VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
                                     queueFamilyIndex,
                                     &commandPool_);
  if (initResult_ != VK_SUCCESS) {
    // The handle a failed `vkCreateCommandPool()` writes is undefined: the destructor must not use
    // it.
    commandPool_ = VK_NULL_HANDLE;
    IGL_LOG_ERROR("VulkanImmediateCommands (%s): cannot create the command pool (VkResult %d)\n",
                  debugName,
                  static_cast<int>(initResult_));
    return;
  }

  ivkSetDebugObjectName(&vf_,
                        device,
                        VK_OBJECT_TYPE_COMMAND_POOL,
                        (uint64_t)commandPool_,
                        IGL_FORMAT("Command Pool: {}", debugName).c_str());

  buffers_.reserve(kMaxCommandBuffers);

  for (uint32_t i = 0; i != kMaxCommandBuffers; i++) {
    buffers_.emplace_back(
        VulkanFence(vf_,
                    device_,
                    VkFenceCreateFlagBits{},
                    exportableFences,
                    IGL_FORMAT("Fence: commandBuffer #{}", i).c_str()),
        VulkanSemaphore(
            vf_, device_, false, IGL_FORMAT("Semaphore: {} ({})", debugName, i).c_str()));
    // A row that cannot be created ends the construction: the rows made so far, and the pool, are
    // destroyed by the destructor, and `valid()` is false.
    initResult_ = buffers_[i].fence.initResult();
    if (initResult_ == VK_SUCCESS) {
      initResult_ = buffers_[i].semaphore.initResult();
    }
    if (initResult_ == VK_SUCCESS) {
      initResult_ =
          ivkAllocateCommandBuffer(&vf_, device_, commandPool_, &buffers_[i].cmdBufAllocated);
    }
    if (initResult_ != VK_SUCCESS) {
      IGL_LOG_ERROR(
          "VulkanImmediateCommands (%s): cannot create command buffer row %u (VkResult %d)\n",
          debugName,
          i,
          static_cast<int>(initResult_));
      return;
    }
    ivkSetDebugObjectName(&vf_,
                          device_,
                          VK_OBJECT_TYPE_COMMAND_BUFFER,
                          (uint64_t)buffers_[i].cmdBufAllocated,
                          IGL_FORMAT("Command Buffer: {} ({})", debugName, i).c_str());
    buffers_[i].handle.bufferIndex = i;
  }
  IGL_DEBUG_ASSERT(buffers_.size() == kMaxCommandBuffers);
}

VulkanImmediateCommands::~VulkanImmediateCommands() {
  waitAll();

  for (VkFence fence : unqueuedFences_) {
    if (fence != VK_NULL_HANDLE) {
      vf_.vkDestroyFence(device_, fence, nullptr);
    }
  }
  vf_.vkDestroyCommandPool(device_, commandPool_, nullptr);
}

void VulkanImmediateCommands::purge() {
  IGL_PROFILER_FUNCTION();

  for (auto& buf : buffers_) {
    IGL_DEBUG_ASSERT(rowAgreesWithWrapper(buf));
    if (buf.state != RowState::Submitted) {
      continue;
    }

    const VkResult result = vf_.vkWaitForFences(device_, 1, &buf.fence.vkFence_, VK_TRUE, 0);

    if (result == VK_SUCCESS) {
      recycleRow(buf, true);
    } else if (result != VK_TIMEOUT && !checkDeviceLost(result)) {
      VK_ASSERT(result);
    }
  }
}

const VulkanImmediateCommands::CommandBufferWrapper& VulkanImmediateCommands::acquire() {
  IGL_PROFILER_FUNCTION();
  if (!numAvailableCommandBuffers_) {
    purge();
  }

  // the turns in a row in which no row was submitted, so that `purge()` could free none
  uint32_t turnsWithoutSubmittedRow = 0;
  while (!numAvailableCommandBuffers_) {
    // Reset a quarantined row again before waiting for a submitted one.
    if (reclaimQuarantinedRow()) {
      break;
    }
    if (std::none_of(buffers_.begin(), buffers_.end(), [](const CommandBufferWrapper& buf) {
          return buf.state == RowState::Submitted;
        })) {
      if (++turnsWithoutSubmittedRow >= kMaxQuarantineReclaimRounds && reuseQuarantinedRow()) {
        break;
      }
    } else {
      turnsWithoutSubmittedRow = 0;
    }
    IGL_LOG_INFO("Waiting for command buffers...\n");
    IGL_PROFILER_ZONE("Waiting for command buffers...", IGL_PROFILER_COLOR_WAIT);
    purge();
    IGL_PROFILER_ZONE_END();
  }

  return startRecording();
}

VulkanImmediateCommands::CommandBufferWrapper& VulkanImmediateCommands::startRecording() {
  VulkanImmediateCommands::CommandBufferWrapper* current = nullptr;

  // we are ok with any available buffer
  for (auto& buf : buffers_) {
    IGL_DEBUG_ASSERT(rowAgreesWithWrapper(buf));
    if (buf.state == RowState::Free) {
      current = &buf;
      break;
    }
  }

  // make clang happy
  assert(current);

  IGL_DEBUG_ASSERT(numAvailableCommandBuffers_, "No available command buffers");
  IGL_DEBUG_ASSERT(current, "No available command buffers");
  IGL_DEBUG_ASSERT(current->cmdBufAllocated != VK_NULL_HANDLE);

  current->handle.submitId = submitCounter_;
  numAvailableCommandBuffers_--;

  setRowState(*current, RowState::Encoding);
  current->fd = -1;

  const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
  };
  VK_ASSERT(vf_.vkBeginCommandBuffer(current->cmdBuf, &bi));

  if (!chainSubmitsWithSemaphores_) {
    // Orders this command buffer after all work submitted earlier to the queue, which is what the
    // submit-semaphore chain provides otherwise.
    const VkMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };
    vf_.vkCmdPipelineBarrier(current->cmdBuf,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0,
                             1,
                             &barrier,
                             0,
                             nullptr,
                             0,
                             nullptr);
  }

  nextSubmitHandle_ = current->handle;
  return *current;
}

void VulkanImmediateCommands::forgetSwapchainAcquireWait() noexcept {
  if (swapchainAcquireWait_ == VK_NULL_HANDLE) {
    return;
  }
  VkSemaphoreSubmitInfo* const end =
      std::remove_if(waitSemaphores_,
                     waitSemaphores_ + numWaitSemaphores_,
                     [this](const VkSemaphoreSubmitInfo& wait) {
                       return wait.semaphore == swapchainAcquireWait_;
                     });
  numWaitSemaphores_ = static_cast<uint32_t>(end - waitSemaphores_);
  swapchainAcquireWait_ = VK_NULL_HANDLE;
}

VkResult VulkanImmediateCommands::wait(const SubmitHandle handle, uint64_t timeoutNanoseconds) {
  if (isReady(handle)) {
    return VK_SUCCESS;
  }

  if (!IGL_DEBUG_VERIFY(buffers_[handle.bufferIndex].state != RowState::Encoding)) {
    // we are waiting for a buffer which has not been submitted - this is probably a logic error
    // somewhere in the calling code
    return VK_ERROR_UNKNOWN;
  }
  if (buffers_[handle.bufferIndex].state == RowState::NeverSignaled) {
    // That submission never runs. Waiting for the submission published before it waits for all
    // earlier work on the queue, which may use what the failed recording used; the result then
    // says that the submission itself never completes.
    const CommandBufferWrapper* const earlier = liveRow(neverSignaledAfter_[handle.bufferIndex]);
    if (earlier == nullptr) {
      return VK_ERROR_UNKNOWN;
    }
    const VkResult earlierResult = waitForRowFence(*earlier, timeoutNanoseconds);
    return earlierResult == VK_SUCCESS ? VK_ERROR_UNKNOWN : earlierResult;
  }

  return waitForRowFence(buffers_[handle.bufferIndex], timeoutNanoseconds);
}

VkResult VulkanImmediateCommands::waitForRowFence(const CommandBufferWrapper& row,
                                                  uint64_t timeoutNanoseconds) {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_WAIT);

  const VkResult fenceResult =
      vf_.vkWaitForFences(device_, 1, &row.fence.vkFence_, VK_TRUE, timeoutNanoseconds);

  if (fenceResult == VK_TIMEOUT) {
    return VK_TIMEOUT;
  }

  if (fenceResult != VK_SUCCESS) {
    checkDeviceLost(fenceResult);
    IGL_LOG_ERROR_ONCE(
        "VulkanImmediateCommands::wait - Waiting for command buffer fence failed with error %i",
        static_cast<int>(fenceResult));
    // Intentional fallthrough: we must purge so that we can release command buffers.
  }

  purge();

  return fenceResult;
}

void VulkanImmediateCommands::waitAll() {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_WAIT);

  VkFence fences[kMaxCommandBuffers] = {};

  uint32_t numFences = 0;

  for (const auto& buf : buffers_) {
    IGL_DEBUG_ASSERT(rowAgreesWithWrapper(buf));
    if (buf.state == RowState::Submitted) {
      fences[numFences++] = buf.fence.vkFence_;
    }
  }

  if (numFences) {
    const VkResult result = vf_.vkWaitForFences(device_, numFences, fences, VK_TRUE, UINT64_MAX);
    if (!checkDeviceLost(result)) {
      VK_ASSERT(result);
    }
  }

  purge();
}

bool VulkanImmediateCommands::isRecycled(SubmitHandle handle) const {
  IGL_DEBUG_ASSERT(handle.bufferIndex < kMaxCommandBuffers);

  if (handle.empty()) {
    // a null handle
    return true;
  }

  // already recycled and reused by another command buffer
  return buffers_[handle.bufferIndex].handle.submitId != handle.submitId;
}

const VulkanImmediateCommands::CommandBufferWrapper* IGL_NULLABLE
VulkanImmediateCommands::liveRow(const SubmitHandle handle) const {
  IGL_DEBUG_ASSERT(handle.bufferIndex < kMaxCommandBuffers);

  if (handle.empty()) {
    // a null handle
    return nullptr;
  }

  const CommandBufferWrapper& buf = buffers_[handle.bufferIndex];
  IGL_DEBUG_ASSERT(rowAgreesWithWrapper(buf));

  if (buf.state == RowState::Free) {
    // already recycled and not yet reused
    return nullptr;
  }

  if (buf.handle.submitId != handle.submitId) {
    // already recycled and reused by another command buffer
    return nullptr;
  }

  return &buf;
}

bool VulkanImmediateCommands::isReady(const SubmitHandle handle) const {
  IGL_DEBUG_ASSERT(handle.bufferIndex < kMaxCommandBuffers);

  if (handle.empty()) {
    // a null handle
    return true;
  }

  const CommandBufferWrapper& buf = buffers_[handle.bufferIndex];
  IGL_DEBUG_ASSERT(rowAgreesWithWrapper(buf));

  if (buf.state == RowState::Free) {
    // already recycled and not yet reused
    return true;
  }

  if (buf.handle.submitId != handle.submitId) {
    // already recycled and reused by another command buffer
    return true;
  }

  if (buf.state == RowState::NeverSignaled) {
    // its submission never runs, and the row keeps no fence
    return false;
  }

  const VkResult result = vf_.vkWaitForFences(device_, 1, &buf.fence.vkFence_, VK_TRUE, 0);
  checkDeviceLost(result);
  return result == VK_SUCCESS;
}

void VulkanImmediateCommands::setRowState(CommandBufferWrapper& wrapper, RowState state) noexcept {
  if (state == RowState::Submitted && wrapper.state == RowState::Free) {
    // A stale wrapper (its row was freed): submitting it leaves the row free, and its fields, which
    // already say so, are not touched.
    return;
  }
  wrapper.state = state;
  switch (state) {
  case RowState::Free:
    wrapper.cmdBuf = VK_NULL_HANDLE;
    wrapper.isEncoding = false;
    break;
  case RowState::Encoding:
    // A pool whose construction failed is never used, so every row owns a command buffer.
    IGL_DEBUG_ASSERT(wrapper.cmdBufAllocated != VK_NULL_HANDLE);
    wrapper.cmdBuf = wrapper.cmdBufAllocated;
    wrapper.isEncoding = true;
    break;
  case RowState::Submitted:
  case RowState::Quarantined:
  case RowState::NeverSignaled:
    wrapper.isEncoding = false;
    break;
  }
}

void VulkanImmediateCommands::recycleRow(CommandBufferWrapper& wrapper,
                                         const bool resetFence) noexcept {
  // Both resets run, each whatever the other's result, so that a row kept out of the pool for a
  // failed command buffer reset does not keep a signaled fence.
  const VkResult cmdBufResult =
      vf_.vkResetCommandBuffer(wrapper.cmdBuf, VkCommandBufferResetFlags{0});
  const VkResult fenceResult = resetFence ? vf_.vkResetFences(device_, 1, &wrapper.fence.vkFence_)
                                          : VK_SUCCESS;
  if (cmdBufResult == VK_SUCCESS && fenceResult == VK_SUCCESS) {
    setRowState(wrapper, RowState::Free);
    ++numAvailableCommandBuffers_;
    return;
  }
  const VkResult result = cmdBufResult != VK_SUCCESS ? cmdBufResult : fenceResult;
  cmdBufResetPending_[wrapper.handle.bufferIndex] = cmdBufResult != VK_SUCCESS;
  // Only a fence reset that ran says anything about the fence: a recording given back without a
  // submission keeps what is known (a row reused with a fence whose reset failed keeps it pending).
  if (resetFence) {
    fenceResetPending_[wrapper.handle.bufferIndex] = fenceResult != VK_SUCCESS;
  }
  checkDeviceLost(result);
  IGL_LOG_ERROR_ONCE(
      "VulkanImmediateCommands (%s): a command buffer or fence reset failed (VkResult %d); the row "
      "is kept out of the pool\n",
      debugName_.c_str(),
      static_cast<int>(result));
  setRowState(wrapper, RowState::Quarantined);
  // The row's work is done: `purge()` saw its fence signaled, or it was a recording given back
  // without a submission (`discard()`, `release()`). Its handle reads as recycled (ready; `wait()`
  // succeeds), as after a successful recycle, instead of polling a fence that the reset may have
  // unsignaled, or that was never submitted. A failed end or an out-of-memory submit is different:
  // its row is `NeverSignaled`, and its handle never reads ready.
  wrapper.handle.submitId = 0;
}

bool VulkanImmediateCommands::reuseQuarantinedRow() {
  // A row whose fence is reset first; then one whose fence reset now succeeds; then any, as master.
  CommandBufferWrapper* reused = nullptr;
  for (auto& buf : buffers_) {
    if (buf.state == RowState::Quarantined && !fenceResetPending_[buf.handle.bufferIndex]) {
      reused = &buf;
      break;
    }
  }
  for (auto& buf : buffers_) {
    if (reused != nullptr) {
      break;
    }
    if (buf.state == RowState::Quarantined &&
        vf_.vkResetFences(device_, 1, &buf.fence.vkFence_) == VK_SUCCESS) {
      fenceResetPending_[buf.handle.bufferIndex] = false;
      reused = &buf;
    }
  }
  for (auto& buf : buffers_) {
    if (reused != nullptr) {
      break;
    }
    if (buf.state == RowState::Quarantined) {
      reused = &buf;
    }
  }
  if (reused == nullptr) {
    return false;
  }
  const uint32_t row = reused->handle.bufferIndex;
  IGL_LOG_ERROR_ONCE(
      "VulkanImmediateCommands (%s): the required resets did not all succeed and no row is "
      "submitted; a quarantined row is reused (command buffer reset pending: %d, fence reset "
      "pending: %d)\n",
      debugName_.c_str(),
      static_cast<int>(cmdBufResetPending_[row]),
      static_cast<int>(fenceResetPending_[row]));
  if (fenceResetPending_[row]) {
    IGL_LOG_ERROR_ONCE(
        "VulkanImmediateCommands (%s): no fence reset succeeds; the reused row's fence may read "
        "signaled\n",
        debugName_.c_str());
  }
  setRowState(*reused, RowState::Free);
  ++numAvailableCommandBuffers_;
  return true;
}

bool VulkanImmediateCommands::isRejectedAfterEarlierWorkDone(const SubmitHandle handle) const {
  const CommandBufferWrapper& buf = buffers_[handle.bufferIndex];
  if (buf.state != RowState::NeverSignaled || buf.handle.submitId != handle.submitId) {
    return false;
  }
  // The submission published before it is never itself `NeverSignaled`.
  return isReady(neverSignaledAfter_[handle.bufferIndex]);
}

bool VulkanImmediateCommands::reclaimQuarantinedRow() {
  // A quarantined row holds no pending work of its own, whatever the other rows do: its fence
  // signaled before the failed reset, or it was never submitted. A `NeverSignaled` row is not
  // quarantined: its handle must never read ready.
  for (auto& buf : buffers_) {
    if (buf.state != RowState::Quarantined) {
      continue;
    }
    // Only what failed is reset again.
    const uint32_t row = buf.handle.bufferIndex;
    if (cmdBufResetPending_[row] &&
        vf_.vkResetCommandBuffer(buf.cmdBuf, VkCommandBufferResetFlags{0}) == VK_SUCCESS) {
      cmdBufResetPending_[row] = false;
    }
    if (fenceResetPending_[row] &&
        vf_.vkResetFences(device_, 1, &buf.fence.vkFence_) == VK_SUCCESS) {
      fenceResetPending_[row] = false;
    }
    const bool reset = !cmdBufResetPending_[row] && !fenceResetPending_[row];
    // On a lost device no work runs any more, so the row goes back to the pool even when its reset
    // fails, as master freed it.
    if (reset || isDeviceLost()) {
      setRowState(buf, RowState::Free);
      ++numAvailableCommandBuffers_;
      return true;
    }
  }
  return false;
}

bool VulkanImmediateCommands::rowAgreesWithWrapper(const CommandBufferWrapper& wrapper) noexcept {
  return (wrapper.state == RowState::Encoding) == wrapper.isEncoding &&
         (wrapper.state == RowState::Free) == (wrapper.cmdBuf == VK_NULL_HANDLE);
}

bool VulkanImmediateCommands::checkDeviceLost(VkResult result) const noexcept {
  if (result != VK_ERROR_DEVICE_LOST) {
    return false;
  }
  if (!deviceLost_.exchange(true)) {
    IGL_LOG_ERROR("VulkanImmediateCommands: the Vulkan device was lost (%s)\n", debugName_.c_str());
  }
  return true;
}

VulkanImmediateCommands::SubmitHandle VulkanImmediateCommands::submit(
    const CommandBufferWrapper& wrapper) {
  return submit(wrapper, VK_NULL_HANDLE);
}

VulkanImmediateCommands::SubmitHandle VulkanImmediateCommands::submit(
    const CommandBufferWrapper& wrapper,
    VkSemaphore presentationSemaphore,
    VkCommandBuffer nextCmdBuf) {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_SUBMIT);

  IGL_DEBUG_ASSERT(wrapper.isEncoding);
  const VkResult endResult = vf_.vkEndCommandBuffer(wrapper.cmdBuf);
  VK_ASSERT(endResult);
  if (endResult != VK_SUCCESS) {
    // A recording that could not be ended is not queued.
    return failSubmission(const_cast<CommandBufferWrapper&>(wrapper), endResult);
  }
  VkResult submitResult = VK_SUCCESS;

  const std::array<VkCommandBuffer, 2> cmdBufs = {wrapper.cmdBuf, nextCmdBuf};
  const uint32_t numCmdBufs = nextCmdBuf != VK_NULL_HANDLE ? 2u : 1u;

  // The submission chain and presentation signals have capacity separate from injected signals.
  constexpr size_t kSubmitSemaphoreCapacity = kMaxInjectedSemaphores + 2;
  // Without the full chain, a submission that waits on injected semaphores still signals its chain
  // semaphore so that the next submission is ordered after those waits.
  const bool signalChainSemaphore = chainSubmitsWithSemaphores_ || numWaitSemaphores_ != 0;
  if (useTimelineSemaphoreAndSynchronization2_) {
    // @lint-ignore CLANGTIDY
    VkSemaphoreSubmitInfo waitSemaphores[kSubmitSemaphoreCapacity] = {};
    for (uint32_t i = 0; i < numWaitSemaphores_; ++i) {
      waitSemaphores[i] = waitSemaphores_[i];
    }
    uint32_t numWaitSemaphores = numWaitSemaphores_;
    if (lastSubmitSemaphore_.semaphore) {
      waitSemaphores[numWaitSemaphores++] = lastSubmitSemaphore_;
    }
    // @lint-ignore CLANGTIDY
    VkSemaphoreSubmitInfo signalSemaphores[kSubmitSemaphoreCapacity] = {};
    for (uint32_t i = 0; i < numSignalSemaphores_; ++i) {
      signalSemaphores[i] = signalSemaphores_[i];
    }
    uint32_t numSignalSemaphores = numSignalSemaphores_;
    if (signalChainSemaphore) {
      signalSemaphores[numSignalSemaphores++] = VkSemaphoreSubmitInfo{
          .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
          .semaphore = wrapper.semaphore.getVkSemaphore(),
          .stageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      };
    }
    if (presentationSemaphore != VK_NULL_HANDLE) {
      signalSemaphores[numSignalSemaphores++] = VkSemaphoreSubmitInfo{
          .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
          .semaphore = presentationSemaphore,
          .stageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      };
    }

    const std::array<VkCommandBufferSubmitInfo, 2> bufferSIs = {{
        {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmdBufs[0]},
        {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmdBufs[1]},
    }};
    const VkSubmitInfo2 si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount = numWaitSemaphores,
        .pWaitSemaphoreInfos = waitSemaphores,
        .commandBufferInfoCount = numCmdBufs,
        .pCommandBufferInfos = bufferSIs.data(),
        .signalSemaphoreInfoCount = numSignalSemaphores,
        .pSignalSemaphoreInfos = signalSemaphores,
    };

    IGL_PROFILER_ZONE("vkQueueSubmit2KHR()", IGL_PROFILER_COLOR_SUBMIT);
#if IGL_VULKAN_PRINT_COMMANDS
    IGL_LOG_INFO("%p vkQueueSubmit2KHR()\n\n", wrapper.cmdBuf);
#endif // IGL_VULKAN_PRINT_COMMANDS
    const VkResult result = vf_.vkQueueSubmit2KHR(queue_, 1u, &si, wrapper.fence.vkFence_);
    if (!checkDeviceLost(result)) {
      VK_ASSERT(result);
    }
    submitResult = result;
    IGL_PROFILER_ZONE_END();
  } else {
    // @lint-ignore CLANGTIDY
    VkPipelineStageFlags waitStageMasks[kSubmitSemaphoreCapacity] = {};
    // @lint-ignore CLANGTIDY
    VkSemaphore waitSemaphores[kSubmitSemaphoreCapacity] = {};
    std::array<uint64_t, kSubmitSemaphoreCapacity> waitValues = {};
    std::array<uint64_t, kSubmitSemaphoreCapacity> signalValues = {};
    uint32_t numWaitSemaphores = numWaitSemaphores_;
    for (uint32_t i = 0; i < numWaitSemaphores_; ++i) {
      waitStageMasks[i] = static_cast<VkPipelineStageFlags>(waitSemaphores_[i].stageMask);
      waitSemaphores[i] = waitSemaphores_[i].semaphore;
      waitValues[i] = waitSemaphores_[i].value;
    }
    if (lastSubmitSemaphore_.semaphore) {
      waitStageMasks[numWaitSemaphores] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
      waitSemaphores[numWaitSemaphores++] = lastSubmitSemaphore_.semaphore;
    }

    // @lint-ignore CLANGTIDY
    VkSemaphore signalSemaphores[kSubmitSemaphoreCapacity] = {};
    for (uint32_t i = 0; i < numSignalSemaphores_; ++i) {
      signalSemaphores[i] = signalSemaphores_[i].semaphore;
      signalValues[i] = signalSemaphores_[i].value;
    }
    uint32_t numSignalSemaphores = numSignalSemaphores_;
    if (signalChainSemaphore) {
      signalSemaphores[numSignalSemaphores++] = wrapper.semaphore.vkSemaphore_;
    }
    if (presentationSemaphore != VK_NULL_HANDLE) {
      signalSemaphores[numSignalSemaphores++] = presentationSemaphore;
    }
    // Values align with all semaphore entries, including zero-valued binary chain/presentation.
    const VkTimelineSemaphoreSubmitInfo timelineInfo = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .waitSemaphoreValueCount = numWaitSemaphores,
        .pWaitSemaphoreValues = waitValues.data(),
        .signalSemaphoreValueCount = numSignalSemaphores,
        .pSignalSemaphoreValues = signalValues.data(),
    };
    const VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = useTimelineSemaphore_ ? &timelineInfo : nullptr,
        .waitSemaphoreCount = numWaitSemaphores,
        .pWaitSemaphores = numWaitSemaphores ? waitSemaphores : nullptr,
        .pWaitDstStageMask = waitStageMasks,
        .commandBufferCount = numCmdBufs,
        .pCommandBuffers = cmdBufs.data(),
        .signalSemaphoreCount = numSignalSemaphores,
        .pSignalSemaphores = signalSemaphores,
    };
    // @lint-ignore CLANGTIDY
    const VkFence vkFence = wrapper.fence.vkFence_;
    IGL_PROFILER_ZONE("vkQueueSubmit()", IGL_PROFILER_COLOR_SUBMIT);
#if IGL_VULKAN_PRINT_COMMANDS
    IGL_LOG_INFO("%p vkQueueSubmit()\n\n", wrapper.cmdBuf);
#endif // IGL_VULKAN_PRINT_COMMANDS
    const VkResult result = vf_.vkQueueSubmit(queue_, 1u, &si, vkFence);
    if (!checkDeviceLost(result)) {
      VK_ASSERT(result);
    }
    submitResult = result;
    IGL_PROFILER_ZONE_END();
  }

  if (submitResult != VK_SUCCESS) {
    if (submitResult == VK_ERROR_OUT_OF_HOST_MEMORY ||
        submitResult == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
      // Out of memory left the queue, the semaphores and the fence as they were (Vulkan spec).
      return failSubmission(const_cast<CommandBufferWrapper&>(wrapper), submitResult);
    }
    if (submitResult != VK_ERROR_DEVICE_LOST) {
      IGL_LOG_ERROR_ONCE(
          "VulkanImmediateCommands (%s): vkQueueSubmit() returned %d, which the Vulkan "
          "specification does not list for it; the submission is treated as queued\n",
          debugName_.c_str(),
          static_cast<int>(submitResult));
    }
  }

  lastSubmitSemaphore_.semaphore = signalChainSemaphore ? wrapper.semaphore.vkSemaphore_
                                                        : VK_NULL_HANDLE;
  lastSubmitHandle_ = wrapper.handle;
  lastSubmitResult_ = endResult != VK_SUCCESS ? endResult : submitResult;
  numWaitSemaphores_ = 0;
  numSignalSemaphores_ = 0;

  // reset
  setRowState(const_cast<CommandBufferWrapper&>(wrapper), RowState::Submitted);
  submitCounter_++;

  if (!submitCounter_) {
    // skip the 0 value - when uint32_t wraps around (null SubmitHandle)
    submitCounter_++;
  }

  nextSubmitHandle_ = {};

  return lastSubmitHandle_;
}

VulkanImmediateCommands::SubmitHandle VulkanImmediateCommands::failSubmission(
    CommandBufferWrapper& wrapper,
    const VkResult result) {
  IGL_LOG_ERROR_ONCE(
      "VulkanImmediateCommands (%s): a submission failed (VkResult %d); it is not queued, no later "
      "submission waits on it, and its handle never reads ready\n",
      debugName_.c_str(),
      static_cast<int>(result));
  const SubmitHandle handle = wrapper.handle;
  lastSubmitResult_ = result;
  unqueuedSubmission_ = handle;
  // The swapchain's acquire wait goes into a submission once, when its image is acquired: as this
  // submission queued nothing, the next one carries it.
  const VkSemaphoreSubmitInfo* const acquireWait =
      swapchainAcquireWait_ == VK_NULL_HANDLE
          ? nullptr
          : std::find_if(waitSemaphores_,
                         waitSemaphores_ + numWaitSemaphores_,
                         [this](const VkSemaphoreSubmitInfo& wait) {
                           return wait.semaphore == swapchainAcquireWait_;
                         });
  const bool keepsAcquireWait = acquireWait != nullptr &&
                                acquireWait != waitSemaphores_ + numWaitSemaphores_;
  if (keepsAcquireWait) {
    waitSemaphores_[0] = *acquireWait;
  }
  numWaitSemaphores_ = keepsAcquireWait ? 1 : 0;
  numSignalSemaphores_ = 0;
  // A stale wrapper's row is not touched.
  if (wrapper.state == RowState::Encoding) {
    // Nothing of it was queued, its fence included: its handle never reads ready, as a fence that
    // is never signaled, and the row is never reset or reused. The row keeps no fence, so none is
    // waited on, reset or exported; the pool destroys it, never queued, with itself.
    unqueuedFences_[handle.bufferIndex] = wrapper.fence.vkFence_;
    wrapper.fence.vkFence_ = VK_NULL_HANDLE;
    neverSignaledAfter_[handle.bufferIndex] = lastSubmitHandle_;
    setRowState(wrapper, RowState::NeverSignaled);
    ++numNeverSignaledRows_;
  }
  ++submitCounter_;
  if (!submitCounter_) {
    // skip the 0 value - when uint32_t wraps around (null SubmitHandle)
    ++submitCounter_;
  }
  nextSubmitHandle_ = {};
  return handle;
}

void VulkanImmediateCommands::discard(const CommandBufferWrapper& wrapper) {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_SUBMIT);
  IGL_DEBUG_ASSERT(wrapper.isEncoding);
  if (!IGL_DEBUG_VERIFY(wrapper.handle == nextSubmitHandle_,
                        "Only the current command buffer can be discarded")) {
    return;
  }
  auto& mutableWrapper = const_cast<CommandBufferWrapper&>(wrapper);
  recycleRow(mutableWrapper, false);
  numWaitSemaphores_ = 0;
  numSignalSemaphores_ = 0;
  nextSubmitHandle_ = {};
}

void VulkanImmediateCommands::release(const CommandBufferWrapper& wrapper) {
  IGL_PROFILER_FUNCTION();
  if (!IGL_DEBUG_VERIFY(wrapper.isEncoding)) {
    return;
  }
  auto& mutableWrapper = const_cast<CommandBufferWrapper&>(wrapper);
  // before `recycleRow()`, which retires the handle when the reset fails
  const bool isCurrent = nextSubmitHandle_ == wrapper.handle;
  recycleRow(mutableWrapper, false);
  if (isCurrent) {
    nextSubmitHandle_ = {};
  }
}

bool VulkanImmediateCommands::waitSemaphore(VkSemaphore semaphore, uint64_t waitValue) {
  return waitSemaphore(semaphore, waitValue, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
}

bool VulkanImmediateCommands::waitSemaphore(VkSemaphore semaphore,
                                            uint64_t waitValue,
                                            VkPipelineStageFlags waitStageMask) {
  if (numWaitSemaphores_ >= kMaxInjectedSemaphores) {
    IGL_LOG_ERROR("VulkanImmediateCommands::waitSemaphore(): too many injected semaphores\n");
    return false;
  }
  if (waitStageMask == 0) {
    IGL_LOG_ERROR("VulkanImmediateCommands::waitSemaphore(): destination stage mask is empty\n");
    return false;
  }
  waitSemaphores_[numWaitSemaphores_++] = VkSemaphoreSubmitInfo{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = semaphore,
      .value = waitValue,
      .stageMask = waitStageMask,
  };
  return true;
}

bool VulkanImmediateCommands::signalSemaphore(VkSemaphore semaphore, uint64_t signalValue) {
  if (numSignalSemaphores_ >= kMaxInjectedSemaphores) {
    IGL_LOG_ERROR("VulkanImmediateCommands::signalSemaphore(): too many injected semaphores\n");
    return false;
  }
  signalSemaphores_[numSignalSemaphores_++] = VkSemaphoreSubmitInfo{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = semaphore,
      .value = signalValue,
      .stageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
  };
  return true;
}

VulkanImmediateCommands::SubmitHandle VulkanImmediateCommands::getLastSubmitHandle() const {
  return lastSubmitHandle_;
}

bool VulkanImmediateCommands::isAnyCommandBufferEncoding() const noexcept {
  return std::any_of(buffers_.begin(), buffers_.end(), [](const CommandBufferWrapper& buf) {
    return buf.isEncoding;
  });
}

VulkanImmediateCommands::SubmitHandle VulkanImmediateCommands::getNextSubmitHandle() const {
  return nextSubmitHandle_.empty() ? lastSubmitHandle_ : nextSubmitHandle_;
}

// @fb-only
VkFence VulkanImmediateCommands::getVkFenceFromSubmitHandle(SubmitHandle handle) {
  IGL_DEBUG_ASSERT(handle.bufferIndex < buffers_.size());

  if (isRecycled(handle)) {
    return VK_NULL_HANDLE;
  }

  return buffers_[handle.bufferIndex].fence.vkFence_;
}

void VulkanImmediateCommands::storeFDInSubmitHandle(SubmitHandle handle, int fd) noexcept {
  IGL_DEBUG_ASSERT(handle.bufferIndex < buffers_.size());
  buffers_[handle.bufferIndex].fd = fd;
}

int VulkanImmediateCommands::cachedFDFromSubmitHandle(SubmitHandle handle) const noexcept {
  IGL_DEBUG_ASSERT(handle.bufferIndex < buffers_.size());
  return buffers_[handle.bufferIndex].fd;
}

} // namespace igl::vulkan
