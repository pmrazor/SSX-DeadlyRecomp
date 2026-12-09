// ssx - Native renderer backend-neutral scene-to-output upscaler interface.
//
// P0 (docs/native-renderer.md §6 M5) inserts BilinearUpscaler at the end-of-3D
// boundary (scene scale S_in -> output scale S_out). Later phases swap in DLSS
// on Windows NVIDIA without rewriting the phase-split orchestration.

#pragma once

#include <cstdint>
#include <string>

#include <rex/cvar.h>
#include <rex/ui/vulkan/device.h>

REXCVAR_DECLARE(std::string, ssx_native_upscaler);
REXCVAR_DECLARE(std::string, ssx_native_dlss_preset);

namespace ssx::native {

struct UpscaleInputs {
  VkCommandBuffer cmd = VK_NULL_HANDLE;

  // Scene-scale color input (S_in). Caller passes its current layout; after
  // Execute() only the resolved destination (`color_out`) has a guaranteed
  // exit layout (VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL).
  VkImage color_in = VK_NULL_HANDLE;
  VkImageView color_in_view = VK_NULL_HANDLE;
  VkFormat color_in_format = VK_FORMAT_UNDEFINED;
  VkImageLayout color_in_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkExtent2D input_extent{0, 0};

  // Optional scene-scale depth input (S_in, unused by BilinearUpscaler; wired
  // for future temporal upscalers such as DLSS / MetalFX).
  VkImage depth_in = VK_NULL_HANDLE;
  VkImageView depth_in_view = VK_NULL_HANDLE;
  VkFormat depth_in_format = VK_FORMAT_UNDEFINED;
  VkImageLayout depth_in_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  // True when stored depth is reversed-Z (near = 1, far = 0; sets DLSS DepthInverted).
  bool depth_inverted = false;

  // Output-scale destination texture (S_out). Caller passes its current layout;
  // Execute() guarantees it ends in VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
  // visible to vertex / fragment / compute shader reads.
  VkImage color_out = VK_NULL_HANDLE;
  VkImageView color_out_view = VK_NULL_HANDLE;
  VkFormat color_out_format = VK_FORMAT_UNDEFINED;
  VkImageLayout color_out_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkExtent2D output_extent{0, 0};

  // Future temporal upscaler fields (unused in P0).
  float jitter_x = 0.0f;
  float jitter_y = 0.0f;
  bool reset = false;
  VkImage motion_vectors = VK_NULL_HANDLE;
  VkImageView motion_vectors_view = VK_NULL_HANDLE;
  VkFormat motion_vectors_format = VK_FORMAT_UNDEFINED;
  VkImageLayout motion_vectors_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImage reactive_mask = VK_NULL_HANDLE;
  VkImageView reactive_mask_view = VK_NULL_HANDLE;
};

class Upscaler {
 public:
  virtual ~Upscaler() = default;

  virtual const char* Name() const noexcept = 0;
  virtual bool WantsTemporalInputs() const noexcept { return false; }
  virtual bool Initialize(const rex::ui::vulkan::VulkanDevice* vulkan_device) = 0;
  virtual void Shutdown() = 0;
  // Must be recorded outside dynamic rendering. Updates input image layouts that were
  // transitioned internally so callers can keep layout tracking accurate.
  virtual bool Execute(UpscaleInputs& inputs) = 0;
};

class BilinearUpscaler final : public Upscaler {
 public:
  const char* Name() const noexcept override { return "bilinear"; }
  bool Initialize(const rex::ui::vulkan::VulkanDevice* vulkan_device) override;
  void Shutdown() override;
  bool Execute(UpscaleInputs& inputs) override;

 private:
  const rex::ui::vulkan::VulkanDevice* vulkan_device_ = nullptr;
  VkFormat cached_linear_format_ = VK_FORMAT_UNDEFINED;
  bool cached_linear_supported_ = false;
};

}  // namespace ssx::native
