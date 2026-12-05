/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#import <Metal/MTLCommandQueue.h>
#include <igl/CommandQueue.h>
#include <igl/metal/Device.h>

namespace igl::metal {

class BufferSynchronizationManager;

class CommandQueue final : public ICommandQueue {
 public:
  CommandQueue(Device& device,
               id<MTLCommandQueue> value,
               const std::shared_ptr<BufferSynchronizationManager>& syncManager,
               DeviceStatistics& deviceStatistics) noexcept;
  std::shared_ptr<ICommandBuffer> createCommandBuffer(const CommandBufferDesc& desc,
                                                      Result* outResult) override;
  SubmitHandle submit(const ICommandBuffer& commandBuffer, bool endOfFrame = false) override;

  IGL_INLINE id<MTLCommandQueue> get() const {
    return value_;
  }

  Device& getDevice();

 private:
  void startCapture(id<MTLCommandQueue> queue);
  void stopCapture();

  id<MTLCommandQueue> value_;
  std::shared_ptr<BufferSynchronizationManager> bufferSyncManager_;
  DeviceStatistics& deviceStatistics_;
  Device& device_;
  // Set when a frame is submitted with endOfFrame; the triple-buffering wait is then performed
  // at the start of the next frame (in createCommandBuffer) instead of at frame end.
  bool frameBoundaryPending_ = false;
};

inline Device& CommandQueue::getDevice() {
  return device_;
}

} // namespace igl::metal
