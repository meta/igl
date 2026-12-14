/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <igl/vulkan/VulkanPipelineBuilder.h>

namespace igl::vulkan {

uint32_t VulkanPipelineBuilder::numPipelinesCreated = 0;
uint32_t VulkanComputePipelineBuilder::numPipelinesCreated = 0;

VulkanPipelineBuilder::VulkanPipelineBuilder() :
  vertexInputState_({.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO}),
  inputAssembly_({
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      .primitiveRestartEnable = VK_FALSE,
  }),
  rasterizationState_({
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
  }),
  multisampleState_({
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      .minSampleShading = 1.0f,
  }),
  depthStencilState_({
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthCompareOp = VK_COMPARE_OP_LESS,
      .front =
          {
              .failOp = VK_STENCIL_OP_KEEP,
              .passOp = VK_STENCIL_OP_KEEP,
              .depthFailOp = VK_STENCIL_OP_KEEP,
              .compareOp = VK_COMPARE_OP_NEVER,
          },
      .back =
          {
              .failOp = VK_STENCIL_OP_KEEP,
              .passOp = VK_STENCIL_OP_KEEP,
              .depthFailOp = VK_STENCIL_OP_KEEP,
              .compareOp = VK_COMPARE_OP_NEVER,
          },
      .maxDepthBounds = 1.0f,
  }) {
  IGL_PROFILER_FUNCTION_COLOR(IGL_PROFILER_COLOR_CREATE);
}

VulkanPipelineBuilder& VulkanPipelineBuilder::depthBiasEnable(bool enable) {
  rasterizationState_.depthBiasEnable = enable ? VK_TRUE : VK_FALSE;
  return *this;
}

VulkanPipelineBuilder& VulkanPipelineBuilder::depthWriteEnable(bool enable) {
  depthStencilState_.depthWriteEnable = enable ? VK_TRUE : VK_FALSE;
  return *this;
}

VulkanPipelineBuilder& VulkanPipelineBuilder::depthCompareOp(VkCompareOp compareOp,
                                                             bool writeDepthEnable) {
  depthStencilState_.depthTestEnable =
      static_cast<VkBool32>(compareOp != VK_COMPARE_OP_ALWAYS || writeDepthEnable);
  depthStencilState_.depthCompareOp = compareOp;
  return *this;
}

VulkanPipelineBuilder& VulkanPipelineBuilder::dynamicState(VkDynamicState state) {
  dynamicStates_.push_back(state);
  return *this;
}

VulkanPipelineBuilder& VulkanPipelineBuilder::dynamicStates(
    const std::vector<VkDynamicState>& states) {
  dynamicStates_.insert(std::end(dynamicStates_), std::begin(states), std::end(states));
  return *this;
}

VulkanPipelineBuilder& VulkanPipelineBuilder::primitiveTopology(VkPrimitiveTopology topology) {
  inputAssembly_.topology = topology;
  return *this;
}

VulkanPipelineBuilder& VulkanPipelineBuilder::rasterizationSamples(VkSampleCountFlagBits samples) {
  multisampleState_.rasterizationSamples = samples;
  return *this;
}

VulkanPipelineBuilder& VulkanPipelineBuilder::alphaToCoverageEnable(bool enable) {
  multisampleState_.alphaToCoverageEnable = enable ? VK_TRUE : VK_FALSE;
  return *this;
}

VulkanPipelineBuilder& VulkanPipelineBuilder::cullMode(VkCullModeFlags mode) {
  rasterizationState_.cullMode = mode;
  return *this;
}

VulkanPipelineBuilder& VulkanPipelineBuilder::frontFace(VkFrontFace mode) {
  rasterizationState_.frontFace = mode;
  return *this;
}

VulkanPipelineBuilder& VulkanPipelineBuilder::polygonMode(VkPolygonMode mode) {
  rasterizationState_.polygonMode = mode;
  return *this;
}

VulkanPipelineBuilder& VulkanPipelineBuilder::vertexInputState(
    const VkPipelineVertexInputStateCreateInfo& state) {
  vertexInputState_ = state;
  return *this;
}

VulkanPipelineBuilder& VulkanPipelineBuilder::colorBlendAttachmentStates(
    std::vector<VkPipelineColorBlendAttachmentState>& states) {
  colorBlendAttachmentStates_ = std::move(states);
  return *this;
}

VulkanPipelineBuilder& VulkanPipelineBuilder::subpass(uint32_t subpassIndex) {
  subpass_ = subpassIndex;
  return *this;
}

VulkanPipelineBuilder& VulkanPipelineBuilder::shaderStage(VkPipelineShaderStageCreateInfo stage) {
  shaderStages_.push_back(stage);
  return *this;
}

VulkanPipelineBuilder& VulkanPipelineBuilder::shaderStages(
    const std::vector<VkPipelineShaderStageCreateInfo>& stages) {
  shaderStages_.insert(std::end(shaderStages_), std::begin(stages), std::end(stages));
  return *this;
}

VulkanPipelineBuilder& VulkanPipelineBuilder::stencilStateOps(VkStencilFaceFlags faceMask,
                                                              VkStencilOp failOp,
                                                              VkStencilOp passOp,
                                                              VkStencilOp depthFailOp,
                                                              VkCompareOp compareOp) {
  depthStencilState_.stencilTestEnable =
      static_cast<VkBool32>(static_cast<bool>(depthStencilState_.stencilTestEnable) ||
                            failOp != VK_STENCIL_OP_KEEP || passOp != VK_STENCIL_OP_KEEP ||
                            depthFailOp != VK_STENCIL_OP_KEEP || compareOp != VK_COMPARE_OP_ALWAYS);

  if ((faceMask & VK_STENCIL_FACE_FRONT_BIT) != 0) {
    VkStencilOpState& front = depthStencilState_.front;
    front.failOp = failOp;
    front.passOp = passOp;
    front.depthFailOp = depthFailOp;
    front.compareOp = compareOp;
  }
  if ((faceMask & VK_STENCIL_FACE_BACK_BIT) != 0) {
    VkStencilOpState& back = depthStencilState_.back;
    back.failOp = failOp;
    back.passOp = passOp;
    back.depthFailOp = depthFailOp;
    back.compareOp = compareOp;
  }
  return *this;
}

VkResult VulkanPipelineBuilder::build(const VulkanFunctionTable& vf,
                                      VkDevice device,
                                      VkPipelineCreateFlags flags,
                                      VkPipelineCache pipelineCache,
                                      VkPipelineLayout pipelineLayout,
                                      VkRenderPass renderPass,
                                      VkPipeline* outPipeline,
                                      const char* debugName) noexcept {
  const VkPipelineDynamicStateCreateInfo dynamicState = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = static_cast<uint32_t>(dynamicStates_.size()),
      .pDynamicStates = dynamicStates_.data(),
  };
  // viewport and scissor are always dynamic
  const VkPipelineViewportStateCreateInfo viewportState = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .scissorCount = 1,
  };
  const VkPipelineColorBlendStateCreateInfo colorBlendState = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = static_cast<uint32_t>(colorBlendAttachmentStates_.size()),
      .pAttachments = colorBlendAttachmentStates_.data(),
  };

  const auto result = ivkCreateGraphicsPipeline(&vf,
                                                device,
                                                pipelineCache,
                                                flags,
                                                static_cast<uint32_t>(shaderStages_.size()),
                                                shaderStages_.data(),
                                                &vertexInputState_,
                                                &inputAssembly_,
                                                nullptr,
                                                &viewportState,
                                                &rasterizationState_,
                                                &multisampleState_,
                                                &depthStencilState_,
                                                &colorBlendState,
                                                &dynamicState,
                                                pipelineLayout,
                                                renderPass,
                                                subpass_,
                                                outPipeline);

  if (!IGL_DEBUG_VERIFY(result == VK_SUCCESS)) {
    return result;
  }

  numPipelinesCreated++;

  // set debug name
  return ivkSetDebugObjectName(
      &vf, device, VK_OBJECT_TYPE_PIPELINE, (uint64_t)*outPipeline, debugName);
}

VulkanComputePipelineBuilder& VulkanComputePipelineBuilder::shaderStage(
    VkPipelineShaderStageCreateInfo stage) {
  shaderStage_ = stage;
  return *this;
}

VkResult VulkanComputePipelineBuilder::build(const VulkanFunctionTable& vf,
                                             VkDevice device,
                                             VkPipelineCreateFlags flags,
                                             VkPipelineCache pipelineCache,
                                             VkPipelineLayout pipelineLayout,
                                             VkPipeline* outPipeline,
                                             const char* debugName) noexcept {
  const VkComputePipelineCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .flags = flags,
      .stage = shaderStage_,
      .layout = pipelineLayout,
  };
  const VkResult result =
      vf.vkCreateComputePipelines(device, pipelineCache, 1, &ci, nullptr, outPipeline);

  if (!IGL_DEBUG_VERIFY(result == VK_SUCCESS)) {
    return result;
  }

  numPipelinesCreated++;

  // set debug name
  return ivkSetDebugObjectName(
      &vf, device, VK_OBJECT_TYPE_PIPELINE, (uint64_t)*outPipeline, debugName);
}

} // namespace igl::vulkan
