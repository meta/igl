/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <igl/vulkan/VulkanQueuePool.h>

#include <map>
#include <type_traits>

namespace igl::vulkan {

static_assert(sizeof(VulkanQueueDescriptor) == 12);
static_assert(std::is_trivially_copyable_v<VulkanQueueDescriptor>);

namespace {

std::set<VulkanQueueDescriptor> enumerateQueues(const VulkanFunctionTable& vf,
                                                VkPhysicalDevice physicalDevice) {
  uint32_t queueFamilyCount = 0;
  vf.vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, nullptr);
  std::vector<VkQueueFamilyProperties> properties(queueFamilyCount);
  vf.vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, properties.data());

  std::set<VulkanQueueDescriptor> descriptors;
  for (uint32_t i = 0; i != properties.size(); i++) {
    for (uint32_t j = 0; j != properties[i].queueCount; j++) {
      const VulkanQueueDescriptor descriptor = {
          .queueFlags = properties[i].queueFlags,
          .queueIndex = j,
          .familyIndex = i,
      };
      descriptors.insert(descriptor);
    }
  }
  return descriptors;
}

} // namespace

VulkanQueuePool::VulkanQueuePool(const VulkanFunctionTable& vf, VkPhysicalDevice physicalDevice) :
  VulkanQueuePool(enumerateQueues(vf, physicalDevice)) {}

VulkanQueuePool::VulkanQueuePool(std::set<VulkanQueueDescriptor> availableDescriptors) :
  availableDescriptors_(std::move(availableDescriptors)) {}

VulkanQueueDescriptor VulkanQueuePool::findQueueDescriptor(VkQueueFlags flags) const {
  IGL_PROFILER_FUNCTION();

  auto findDedicatedQueue = [&](VkQueueFlags required,
                                VkQueueFlags avoid) -> VulkanQueueDescriptor {
    if ((flags & required) != 0) {
      for (const auto& queueDescriptor : availableDescriptors_) {
        const bool isSuitable = (queueDescriptor.queueFlags & flags) != 0;
        const bool isDedicated = (queueDescriptor.queueFlags & avoid) == 0;
        if (isSuitable && isDedicated) {
          return queueDescriptor;
        }
      }
    }
    return {};
  };

  VulkanQueueDescriptor queueDescriptor;

  // try to find a dedicated queue for compute
  queueDescriptor = findDedicatedQueue(VK_QUEUE_COMPUTE_BIT, VK_QUEUE_GRAPHICS_BIT);
  if (queueDescriptor.isValid()) {
    // NOLINTNEXTLINE(clang-diagnostic-nrvo)
    return queueDescriptor;
  }
  // try to find a dedicated queue for transfer operations
  queueDescriptor = findDedicatedQueue(VK_QUEUE_TRANSFER_BIT, VK_QUEUE_GRAPHICS_BIT);
  if (queueDescriptor.isValid()) {
    // NOLINTNEXTLINE(clang-diagnostic-nrvo)
    return queueDescriptor;
  }
  // any suitable queue
  queueDescriptor = findDedicatedQueue(flags, 0);
  if (queueDescriptor.isValid()) {
    // NOLINTNEXTLINE(clang-diagnostic-nrvo)
    return queueDescriptor;
  }

  // Compute and graphics queues support transfer operations, and it is optional to report
  // VK_QUEUE_TRANSFER_BIT on those. So let's check them if no result is found
  if ((flags & VK_QUEUE_TRANSFER_BIT) != 0) {
    const VkQueueFlags clearFlags = flags & ~VK_QUEUE_TRANSFER_BIT;
    queueDescriptor = findDedicatedQueue(clearFlags | VK_QUEUE_COMPUTE_BIT, 0);
    if (queueDescriptor.isValid()) {
      // NOLINTNEXTLINE(clang-diagnostic-nrvo)
      return queueDescriptor;
    }

    queueDescriptor = findDedicatedQueue(clearFlags | VK_QUEUE_GRAPHICS_BIT, 0);
    if (queueDescriptor.isValid()) {
      // NOLINTNEXTLINE(clang-diagnostic-nrvo)
      return queueDescriptor;
    }
  }

  IGL_LOG_ERROR("No suitable queue found");

  return {};
}

void VulkanQueuePool::reserveQueue(const VulkanQueueDescriptor& queueDescriptor) {
  IGL_PROFILER_FUNCTION();

  if (availableDescriptors_.erase(queueDescriptor) != 0) {
    reservedDescriptors_.insert(queueDescriptor);
  }
}

std::vector<VkDeviceQueueCreateInfo> VulkanQueuePool::getQueueCreationInfos() const {
  IGL_PROFILER_FUNCTION();

  std::map<uint32_t, std::vector<VulkanQueueDescriptor>> queues;
  for (const auto& queue : reservedDescriptors_) {
    queues[queue.familyIndex].push_back(queue);
  }

  static constexpr float kQueuePriority = 1.0f;
  std::vector<VkDeviceQueueCreateInfo> qcis;
  qcis.reserve(queues.size());
  for (const auto& [family, descriptors] : queues) {
    qcis.emplace_back(VkDeviceQueueCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family,
        .queueCount = static_cast<uint32_t>(descriptors.size()),
        .pQueuePriorities = &kQueuePriority,
    });
  }
  return qcis;
}

} // namespace igl::vulkan
