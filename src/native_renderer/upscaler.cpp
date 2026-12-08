// ssx - Native renderer backend-neutral scene-to-output upscaler (P0 bilinear placeholder).

#include "native_renderer/upscaler.h"

#include <rex/logging.h>
#include <rex/ui/vulkan/instance.h>
#include <rex/ui/vulkan/util.h>

#include "native_renderer/vk_extra_functions.h"

REXCVAR_DEFINE_STRING(
    ssx_native_upscaler, "auto", "SSX",
    "Native renderer: scene-to-output upscaler when --ssx_native_scene_scale splits scene and "
    "post resolutions (auto|bilinear|dlss; auto uses DLSS when compiled and available, else "
    "bilinear). Init-only.")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);

REXCVAR_DEFINE_STRING(
    ssx_native_dlss_preset, "default", "SSX",
    "Native renderer: DLSS Super Resolution render preset hint (default|j|k|l|m; default lets NGX "
    "pick the recommended transformer preset for each quality mode). Init-only.")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);

namespace ssx::native {

namespace {

void StageAndAccessForOldLayout(VkImageLayout layout, VkPipelineStageFlags& stage,
                                VkAccessFlags& access) noexcept {
  switch (layout) {
    case VK_IMAGE_LAYOUT_UNDEFINED:
      stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
      access = 0;
      break;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
      stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
      access = VK_ACCESS_TRANSFER_READ_BIT;
      break;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
      stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
      access = VK_ACCESS_TRANSFER_WRITE_BIT;
      break;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
      stage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      access = VK_ACCESS_SHADER_READ_BIT;
      break;
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
      stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
      access = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
      break;
    default:
      stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
      access = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
      break;
  }
}

}  // namespace

bool BilinearUpscaler::Initialize(const rex::ui::vulkan::VulkanDevice* vulkan_device) {
  vulkan_device_ = vulkan_device;
  cached_linear_format_ = VK_FORMAT_UNDEFINED;
  cached_linear_supported_ = false;
  return vulkan_device_ != nullptr;
}

void BilinearUpscaler::Shutdown() {
  vulkan_device_ = nullptr;
  cached_linear_format_ = VK_FORMAT_UNDEFINED;
  cached_linear_supported_ = false;
}

bool BilinearUpscaler::Execute(UpscaleInputs& inputs) {
  if (!vulkan_device_ || inputs.cmd == VK_NULL_HANDLE || inputs.color_in == VK_NULL_HANDLE ||
      inputs.color_out == VK_NULL_HANDLE || inputs.input_extent.width == 0 ||
      inputs.input_extent.height == 0 || inputs.output_extent.width == 0 ||
      inputs.output_extent.height == 0) {
    return false;
  }

  const auto& dfn = vulkan_device_->functions();
  VkImageMemoryBarrier pre_barriers[2]{};
  uint32_t pre_count = 0;
  VkPipelineStageFlags pre_src_stages = 0;

  if (inputs.color_in_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
    VkPipelineStageFlags src_stage = 0;
    VkAccessFlags src_access = 0;
    StageAndAccessForOldLayout(inputs.color_in_layout, src_stage, src_access);
    pre_src_stages |= src_stage;
    VkImageMemoryBarrier& b = pre_barriers[pre_count++];
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = src_access;
    b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    b.oldLayout = inputs.color_in_layout;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = inputs.color_in;
    b.subresourceRange = rex::ui::vulkan::util::InitializeSubresourceRange();
  }

  {
    VkPipelineStageFlags src_stage = 0;
    VkAccessFlags src_access = 0;
    StageAndAccessForOldLayout(inputs.color_out_layout, src_stage, src_access);
    pre_src_stages |= src_stage;
    VkImageMemoryBarrier& b = pre_barriers[pre_count++];
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = src_access;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.oldLayout = inputs.color_out_layout;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = inputs.color_out;
    b.subresourceRange = rex::ui::vulkan::util::InitializeSubresourceRange();
  }

  if (pre_src_stages == 0) {
    pre_src_stages = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
  }
  dfn.vkCmdPipelineBarrier(inputs.cmd, pre_src_stages, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                           nullptr, 0, nullptr, pre_count, pre_barriers);

  bool linear_ok = cached_linear_supported_;
  if (inputs.color_in_format != cached_linear_format_) {
    linear_ok = false;
    if (inputs.color_in_format != VK_FORMAT_UNDEFINED) {
      VkFormatProperties props{};
      vulkan_device_->vulkan_instance()->functions().vkGetPhysicalDeviceFormatProperties(
          vulkan_device_->physical_device(), inputs.color_in_format, &props);
      linear_ok =
          (props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
    }
    cached_linear_format_ = inputs.color_in_format;
    cached_linear_supported_ = linear_ok;
  }

  VkImageBlit blit{};
  blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  blit.srcOffsets[0] = {0, 0, 0};
  blit.srcOffsets[1] = {int32_t(inputs.input_extent.width), int32_t(inputs.input_extent.height),
                        1};
  blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  blit.dstOffsets[0] = {0, 0, 0};
  blit.dstOffsets[1] = {int32_t(inputs.output_extent.width), int32_t(inputs.output_extent.height),
                        1};
  ExtraVk().vkCmdBlitImage(inputs.cmd, inputs.color_in, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           inputs.color_out, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
                           linear_ok ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);

  VkImageMemoryBarrier to_read{};
  to_read.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  to_read.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  to_read.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  to_read.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  to_read.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  to_read.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  to_read.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  to_read.image = inputs.color_out;
  to_read.subresourceRange = rex::ui::vulkan::util::InitializeSubresourceRange();
  dfn.vkCmdPipelineBarrier(inputs.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, 0, nullptr, 0, nullptr, 1, &to_read);
  inputs.color_in_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  return true;
}

}  // namespace ssx::native
