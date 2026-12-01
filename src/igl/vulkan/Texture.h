/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <vector>
#include <igl/Common.h>
#include <igl/Framebuffer.h>
#include <igl/Texture.h>
#include <igl/vulkan/Common.h>
#include <igl/vulkan/VulkanImageView.h>

namespace igl::vulkan {

class Device;
class VulkanTexture;
class PlatformDevice;

/// @brief Implements the igl::ITexture interface
class Texture : public ITexture {
  friend class Device;
  friend class PlatformDevice;

 public:
  /// @brief Initializes an instance of the class, but does not create the resource on the device
  /// until `create()` is called
  Texture(Device& device, TextureFormat format);

  /// @brief Initializes an instance of the class with an existing VulkanTexture object.
  Texture(Device& device, std::shared_ptr<VulkanTexture> vkTexture, TextureDesc desc) :
    Texture(device, desc.format) {
    texture_ = std::move(vkTexture);
    requestedStorage_ = desc.storage;
    desc_ = std::move(desc);
  }

  // Accessors
  Dimensions getDimensions() const override;
  uint32_t getNumLayers() const override;
  TextureType getType() const override;
  TextureDesc::TextureUsage getUsage() const override;
  [[nodiscard]] ResourceStorage getStorage() const override;
  uint32_t getSamples() const override;
  uint32_t getNumMipLevels() const override;
  [[nodiscard]] bool supportsUpload() const override;
  void generateMipmap(ICommandQueue& cmdQueue,
                      const TextureRangeDesc* IGL_NULLABLE range = nullptr) const override;
  void generateMipmap(ICommandBuffer& cmdBuffer,
                      const TextureRangeDesc* IGL_NULLABLE range = nullptr) const override;
  bool isRequiredGenerateMipmap() const override;
  uint64_t getTextureId() const override;
  bool isSwapchainTexture() const override;
  [[nodiscard]] TextureDesc::TextureMipmapGeneration getMipmapGeneration() const;
  [[nodiscard]] VkFormat getVkFormat() const;
  [[nodiscard]] uint32_t getVkExtendedFormat() const;
  [[nodiscard]] VkImageUsageFlags getVkUsageFlags() const;

  [[nodiscard]] VkImageView getVkImageView() const;

  // IAttachmentInterop interface
  [[nodiscard]] void* IGL_NULLABLE getNativeImage() const override;
  [[nodiscard]] void* IGL_NULLABLE getNativeImageView() const override;
  [[nodiscard]] const base::AttachmentInteropDesc& getDesc() const override;

  /// @brief Specialization of `getVkImageView()` that returns an image view specific to a mip level
  /// and layer of an image. Used to retrieve image views to be used with framebuffers
  [[nodiscard]] VkImageView getVkImageViewForFramebuffer(
      uint32_t mipLevel,
      uint32_t layer,
      FramebufferMode mode) const; // framebuffers can render only into 1 mip-level
  [[nodiscard]] VkImage getVkImage() const;
  [[nodiscard]] VulkanTexture& getVulkanTexture() const;

  [[nodiscard]] uint32_t getNumVkLayers() const;

 private:
  [[nodiscard]] bool needsRepacking(const TextureRangeDesc& range, size_t bytesPerRow) const final;

  void clearColorTexture(const Color& rgba);

 protected:
  /// @brief Uploads the texture's data to the device using the staging device in the context. This
  /// function is not synchronous and the data may or may not be available to the GPU upon return.
  /// Subclasses (e.g. AHardwareBuffer-backed texture) may override this to use a synchronous CPU
  /// path instead of the staging device.
  Result uploadInternal(TextureType type,
                        const TextureRangeDesc& range,
                        const void* data,
                        size_t bytesPerRow,
                        const uint32_t* IGL_NULLABLE mipLevelBytes) const override;

  Device& device_;
  TextureDesc desc_;
  // desc_.storage is rewritten by create(); this is what the caller asked for.
  ResourceStorage requestedStorage_ = ResourceStorage::Invalid;
  // Set by createView(): the first mip level and layer of the base texture that the view shows.
  uint32_t viewMipLevel_{0};
  uint32_t viewLayer_{0};
  mutable base::AttachmentInteropDesc attachmentDesc_; // Cached for IAttachmentInterop::getDesc()

  std::shared_ptr<VulkanTexture> texture_;
  mutable std::vector<VulkanImageView> imageViewsForFramebufferMono_;
  mutable std::vector<VulkanImageView> imageViewsForFramebufferStereo_;

  /// @brief Creates the resource on the device given the properties in `desc`. This function should
  /// only be called by the `Device` class, from its `vulkan::Device::createTexture()`
  virtual Result create(const TextureDesc& desc);
  virtual Result createView(const Texture& baseTexture, const TextureViewDesc& desc);

  /// @brief To record whether mipmaps are available and uploaded to the GPU. This is used by the
  /// `isRequiredGenerateMipmap()` function
  mutable bool mipmapsAreAvailableAndUploaded_ = false;
};

} // namespace igl::vulkan
