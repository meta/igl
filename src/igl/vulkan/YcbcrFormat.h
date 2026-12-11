/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>

#if !defined(VK_NO_PROTOTYPES)
#define VK_NO_PROTOTYPES
#endif // !defined(VK_NO_PROTOTYPES)
#include <vulkan/vulkan_core.h>

namespace igl::vulkan {

/// Whether an image view of `format` needs a VkSamplerYcbcrConversion: the packed 4:2:2 formats and
/// every multi-planar format of Vulkan 1.1. The single-plane R10X6 and R12X4 formats and the Vulkan
/// 1.3 two-plane 4:4:4 formats are not listed.
inline bool vkFormatRequiresYcbcrConversion(VkFormat format) {
  // NOLINTNEXTLINE(clang-diagnostic-switch-enum)
  switch (format) {
  case VK_FORMAT_G8B8G8R8_422_UNORM:
  case VK_FORMAT_B8G8R8G8_422_UNORM:
  case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM:
  case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM:
  case VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM:
  case VK_FORMAT_G8_B8R8_2PLANE_422_UNORM:
  case VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM:
  case VK_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16:
  case VK_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16:
  case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16:
  case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16:
  case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16:
  case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16:
  case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16:
  case VK_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16:
  case VK_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16:
  case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16:
  case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16:
  case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16:
  case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16:
  case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16:
  case VK_FORMAT_G16B16G16R16_422_UNORM:
  case VK_FORMAT_B16G16R16G16_422_UNORM:
  case VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM:
  case VK_FORMAT_G16_B16R16_2PLANE_420_UNORM:
  case VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM:
  case VK_FORMAT_G16_B16R16_2PLANE_422_UNORM:
  case VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM:
    return true;
  default:
    return false;
  }
}

/// Whether the features a driver lists for a format allow a linear chroma filter in its sampler
/// YCbCr conversion, for both regular and external formats. Without
/// VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT the conversion's chroma
/// filter must be nearest (VUID-VkSamplerYcbcrConversionCreateInfo-chromaFilter-01657).
inline bool formatFeaturesAllowLinearChromaFilter(VkFormatFeatureFlags formatFeatures) {
  return (formatFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT) != 0;
}

inline VkFilter chromaFilterForFormatFeatures(VkFormatFeatureFlags formatFeatures) {
  return formatFeaturesAllowLinearChromaFilter(formatFeatures) ? VK_FILTER_LINEAR
                                                               : VK_FILTER_NEAREST;
}

/// Min and mag filters must match the chroma filter unless the format supports separate
/// reconstruction filters (VUID-VkSamplerCreateInfo-minFilter-01645).
inline VkFilter samplerFilterForYcbcrConversion(VkFormatFeatureFlags formatFeatures,
                                                VkFilter requestedFilter) {
  if ((formatFeatures &
       VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT) != 0) {
    return requestedFilter;
  }
  return chromaFilterForFormatFeatures(formatFeatures);
}

/// The standard, transfer and range fields of an Android dataspace (the ADataSpace integer that
/// AImage_getDataSpace() reports), each shifted down to bit 0.
struct DataSpaceFields {
  uint32_t standard{0};
  uint32_t transfer{0};
  uint32_t range{0};

  bool operator==(const DataSpaceFields& other) const = default;
};

/// Field values of <android/data_space.h>, shifted down to bit 0.
inline constexpr uint32_t kDataSpaceStandardBT709 = 1;
inline constexpr uint32_t kDataSpaceStandardBT601Lines625 = 2;
inline constexpr uint32_t kDataSpaceStandardBT601Lines525 = 4;
inline constexpr uint32_t kDataSpaceStandardBT2020 = 6;
inline constexpr uint32_t kDataSpaceTransferST2084 = 7;
inline constexpr uint32_t kDataSpaceTransferHLG = 8;
inline constexpr uint32_t kDataSpaceRangeFull = 1;
inline constexpr uint32_t kDataSpaceRangeLimited = 2;

/// Splits an Android dataspace into its standard (bits 16-21), transfer (bits 22-26) and range
/// (bits 27-29) fields; 0, no dataspace, gives all zeros.
constexpr DataSpaceFields decodeDataSpace(int32_t dataSpace) {
  const auto bits = static_cast<uint32_t>(dataSpace);
  return {
      .standard = (bits >> 16) & 63u,
      .transfer = (bits >> 22) & 31u,
      .range = (bits >> 27) & 7u,
  };
}

struct YcbcrModelAndRange {
  VkSamplerYcbcrModelConversion model{VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY};
  VkSamplerYcbcrRange range{VK_SAMPLER_YCBCR_RANGE_ITU_FULL};

  bool operator==(const YcbcrModelAndRange& other) const = default;
};

/// The model and range of an external-format sampler YCbCr conversion for a buffer with Android
/// dataspace `dataSpace` (0 when unknown), given the driver's suggestion. Unless the suggested
/// model is RGB_IDENTITY, the dataspace standard picks the model and the dataspace range picks the
/// range, each on its own; a field value the switches below do not list keeps the suggestion.
constexpr YcbcrModelAndRange ycbcrModelAndRangeForDataSpace(int32_t dataSpace,
                                                            YcbcrModelAndRange suggested) {
  if (suggested.model == VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY) {
    return suggested;
  }
  const DataSpaceFields fields = decodeDataSpace(dataSpace);
  YcbcrModelAndRange result = suggested;
  switch (fields.standard) {
  case kDataSpaceStandardBT709:
    result.model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709;
    break;
  case kDataSpaceStandardBT601Lines625:
  case kDataSpaceStandardBT601Lines525:
    result.model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601;
    break;
  case kDataSpaceStandardBT2020:
    result.model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020;
    break;
  default:
    break;
  }
  switch (fields.range) {
  case kDataSpaceRangeFull:
    result.range = VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
    break;
  case kDataSpaceRangeLimited:
    result.range = VK_SAMPLER_YCBCR_RANGE_ITU_NARROW;
    break;
  default:
    break;
  }
  return result;
}

} // namespace igl::vulkan
