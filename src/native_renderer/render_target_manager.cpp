// ssx - Native Vulkan render target manager (Milestone M1 part C / M2 aliasing).

#include "native_renderer/render_target_manager.h"

#include <algorithm>
#include <cstdio>
#include <vector>

#include <rex/logging.h>
#include <rex/ui/vulkan/util.h>

#include "native_renderer/alias_transfer_shaders.h"
#include "native_renderer/gpu_timer.h"
#include "native_renderer/state_decoder.h"
#include "native_renderer/vk_extra_functions.h"

REXCVAR_DEFINE_BOOL(
    ssx_native_edram_transfers, true, "SSX",
    "Native renderer: copy overlapping EDRAM tile contents between aliased host render targets "
    "(false logs warnings only).");
REXCVAR_DEFINE_INT32(
    ssx_native_edram_transfer_opt, -1, "SSX",
    "Native renderer: EDRAM alias transfer reductions (bit mask, init-only; -1 = default 31, "
    "0 = previous behaviour): 1 skip stencil-tested draws that cannot write anything, 2 sync "
    "/ claim only the tiles under the draw's scissor when a pass begins on a target needing a "
    "transfer, 4 one transfer per source with its render area limited to the dirty rectangles "
    "(LOAD_OP_DONT_CARE when they cover the image), 8 skip color format reinterpretation "
    "transfers into tiles the pass's first draw overwrites (no blend / depth / stencil / alpha "
    "test / kill), 16 also when that draw is depth or stencil tested, 256 debug: fill the "
    "tiles skipped by 8 / 16 with magenta.");

namespace ssx::native {

namespace xenos = rex::graphics::xenos;

namespace {

constexpr uint32_t kTileCount = xenos::kEdramTileCount;
constexpr uint32_t kTileMask = kTileCount - 1u;

struct AliasTransferPushConstants {
  uint32_t src_base_tiles;
  uint32_t dst_base_tiles;
  uint32_t pitch_tiles;
  uint32_t src_scale_x;
  uint32_t src_scale_y;
  uint32_t dst_scale_x;
  uint32_t dst_scale_y;
  uint32_t src_msaa_x;
  uint32_t src_msaa_y;
  uint32_t dst_msaa_x;
  uint32_t dst_msaa_y;
  uint32_t tile_width_samples_x;
  uint32_t src_fmt;
  uint32_t dst_fmt;
  uint32_t fixed_sample_id;
  uint32_t extra;
};
static_assert(sizeof(AliasTransferPushConstants) == 64);

const char* AliasCategoryName(AliasCategory cat) noexcept {
  switch (cat) {
    case AliasCategory::kColor1xToMsaa:
      return "color_1x_to_msaa";
    case AliasCategory::kColorMsaaTo1x:
      return "color_msaa_to_1x";
    case AliasCategory::kSameLayoutColorFormat:
      return "color_format_reinterpret";
    case AliasCategory::kDepth1xToMsaa:
      return "depth_1x_to_msaa";
    case AliasCategory::kDepthMsaaTo1x:
      return "depth_msaa_to_1x";
    case AliasCategory::kSameLayoutDepthFormat:
      return "depth_format_reinterpret";
    case AliasCategory::kColorDepthMismatch:
      return "color_depth_mismatch";
    case AliasCategory::kDifferentPitch:
      return "different_pitch";
    default:
      return "unsupported_layout";
  }
}

const char* AliasOpName(AliasOp op) noexcept {
  switch (op) {
    case AliasOp::kDrawRead:
      return "draw_read";
    case AliasOp::kDrawPossibleOverwrite:
      return "draw_overwrite";
    case AliasOp::kClearPartial:
      return "clear_partial";
    case AliasOp::kResolve:
      return "resolve";
    default:
      return "unknown";
  }
}

const char* FormatNameForKey(const RenderTargetKey& k) noexcept {
  if (k.is_depth) {
    return xenos::GetDepthRenderTargetFormatName(xenos::DepthRenderTargetFormat(k.format));
  }
  return xenos::GetColorRenderTargetFormatName(xenos::ColorRenderTargetFormat(k.format));
}

uint32_t NormalizeColorTransferFormat(uint32_t raw_fmt) noexcept {
  const auto storage = xenos::GetStorageColorFormat(xenos::ColorRenderTargetFormat(raw_fmt));
  if (storage == xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA) {
    return uint32_t(xenos::ColorRenderTargetFormat::k_8_8_8_8);
  }
  return uint32_t(storage);
}

std::string FormatSurfaceDesc(const RenderTargetKey& k, const EdramSurfaceLayout& layout) {
  const uint32_t msaa_x = 1u << std::min(k.msaa, 2u);
  const uint32_t end_tile = layout.base_tiles + layout.tile_count;
  char scale_tag[16] = "";
  if (k.scale > 0u) {
    std::snprintf(scale_tag, sizeof(scale_tag), " [%ux]", k.scale);
  }
  char buf[208];
  if (layout.clipped_to_edram) {
    std::snprintf(buf, sizeof(buf),
                  "%s%s base=%u [%u..%u) (%ut of %ut, clipped to EDRAM) pitch=%upx(%ut) %ux%u "
                  "%uxMSAA %s",
                  k.is_depth ? "DS" : "RT", scale_tag, layout.base_tiles, layout.base_tiles,
                  end_tile, layout.tile_count, layout.declared_tile_count, k.pitch,
                  layout.pitch_tiles, k.width, k.height, msaa_x, FormatNameForKey(k));
  } else {
    std::snprintf(buf, sizeof(buf),
                  "%s%s base=%u [%u..%u) (%ut) pitch=%upx(%ut) %ux%u %uxMSAA %s",
                  k.is_depth ? "DS" : "RT", scale_tag, layout.base_tiles, layout.base_tiles,
                  end_tile, layout.tile_count, k.pitch, layout.pitch_tiles, k.width, k.height,
                  msaa_x, FormatNameForKey(k));
  }
  return std::string(buf);
}

// Emits up to 3 guest-pixel rectangles covering local tile range [local_start, local_end)
// within `layout`, clamped to [0, guest_limit_w] x [0, guest_limit_h].
uint32_t GetTileRangeGuestRects(const EdramSurfaceLayout& layout, uint32_t guest_limit_w,
                                uint32_t guest_limit_h, uint32_t local_start, uint32_t local_end,
                                GuestRect2D out[3]) noexcept {
  if (local_start >= local_end || layout.pitch_tiles == 0 || !layout.tile_width_guest_px ||
      !layout.tile_height_guest_px) {
    return 0;
  }
  const uint32_t pitch = layout.pitch_tiles;
  const uint32_t tw = layout.tile_width_guest_px;
  const uint32_t th = layout.tile_height_guest_px;
  const uint32_t rows_start = local_start / pitch;
  const uint32_t rows_end = (local_end + pitch - 1u) / pitch;
  const uint32_t row_first_start = local_start - rows_start * pitch;
  const uint32_t row_last_end = pitch - (rows_end * pitch - local_end);
  const uint32_t rows = rows_end - rows_start;

  uint32_t count = 0;
  auto push_rect = [&](uint32_t tx1, uint32_t ty1, uint32_t tx2, uint32_t ty2) {
    const int32_t x1 = std::min(int32_t(tx1 * tw), int32_t(guest_limit_w));
    const int32_t y1 = std::min(int32_t(ty1 * th), int32_t(guest_limit_h));
    const int32_t x2 = std::min(int32_t(tx2 * tw), int32_t(guest_limit_w));
    const int32_t y2 = std::min(int32_t(ty2 * th), int32_t(guest_limit_h));
    if (x2 > x1 && y2 > y1) {
      out[count++] = {x1, y1, x2, y2};
    }
  };

  if (rows == 1u || row_first_start != 0u) {
    push_rect(row_first_start, rows_start, rows == 1u ? row_last_end : pitch, rows_start + 1u);
    if (rows == 1u) {
      return count;
    }
  }
  uint32_t mid_rows_start = rows_start + 1u;
  uint32_t mid_rows = rows - 2u;
  if (row_first_start == 0u) {
    --mid_rows_start;
    ++mid_rows;
  }
  if (row_last_end == pitch) {
    ++mid_rows;
  }
  if (mid_rows > 0u) {
    push_rect(0u, mid_rows_start, pitch, mid_rows_start + mid_rows);
  }
  if (row_last_end != pitch) {
    push_rect(0u, rows_end - 1u, row_last_end, rows_end);
  }
  return count;
}

bool ComputeRectTileBounds(const RenderTarget& rt, int32_t gx1, int32_t gy1, int32_t gx2,
                           int32_t gy2, uint32_t& tx1_out, uint32_t& ty1_out, uint32_t& tx2_out,
                           uint32_t& ty2_out) noexcept {
  const int32_t cx1 = std::clamp(gx1, 0, int32_t(rt.guest_width));
  const int32_t cy1 = std::clamp(gy1, 0, int32_t(rt.guest_height));
  const int32_t cx2 = std::clamp(gx2, cx1, int32_t(rt.guest_width));
  const int32_t cy2 = std::clamp(gy2, cy1, int32_t(rt.guest_height));
  const auto& layout = rt.edram_layout;
  if (cx2 <= cx1 || cy2 <= cy1 || !layout.pitch_tiles || !layout.tile_width_guest_px ||
      !layout.tile_height_guest_px) {
    return false;
  }
  tx1_out = std::min(uint32_t(cx1) / layout.tile_width_guest_px, layout.pitch_tiles);
  tx2_out = std::min((uint32_t(cx2) - 1u) / layout.tile_width_guest_px + 1u, layout.pitch_tiles);
  ty1_out = std::min(uint32_t(cy1) / layout.tile_height_guest_px, layout.tile_rows);
  ty2_out = std::min((uint32_t(cy2) - 1u) / layout.tile_height_guest_px + 1u, layout.tile_rows);
  return tx2_out > tx1_out && ty2_out > ty1_out;
}

uint32_t VkSampleCountToInt(VkSampleCountFlagBits samples) noexcept {
  switch (samples) {
    case VK_SAMPLE_COUNT_4_BIT:
      return 4u;
    case VK_SAMPLE_COUNT_2_BIT:
      return 2u;
    default:
      return 1u;
  }
}

void StageAndAccessForLayout(VkImageLayout layout, bool is_depth, VkPipelineStageFlags& stage,
                              VkAccessFlags& access) noexcept {
  switch (layout) {
    case VK_IMAGE_LAYOUT_UNDEFINED:
      stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
      access = 0;
      break;
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
      stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
      access = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
      break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
      stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
      access =
          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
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
      stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      access = VK_ACCESS_SHADER_READ_BIT;
      break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
      stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
              VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
              VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      access = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
      break;
    default:
      stage = is_depth
                  ? (VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT)
                  : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
      access = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
      break;
  }
}

}  // namespace

EdramSurfaceLayout ComputeEdramLayout(const RenderTargetKey& key) noexcept {
  EdramSurfaceLayout layout{};
  const auto msaa = xenos::MsaaSamples(key.msaa);
  const bool is_64bpp =
      !key.is_depth && xenos::IsColorRenderTargetFormat64bpp(xenos::ColorRenderTargetFormat(key.format));
  layout.is_64bpp = is_64bpp;
  layout.base_tiles = key.edram_base & kTileMask;
  layout.pitch_tiles = xenos::GetSurfacePitchTiles(key.pitch, msaa, is_64bpp);
  const uint32_t height_samples = key.height << uint32_t(msaa >= xenos::MsaaSamples::k2X);
  layout.tile_rows =
      (height_samples + xenos::kEdramTileHeightSamples - 1u) / xenos::kEdramTileHeightSamples;
  const uint64_t total_tiles = uint64_t(layout.pitch_tiles) * uint64_t(layout.tile_rows);
  layout.declared_tile_count = uint32_t(std::min<uint64_t>(total_tiles, kTileCount));
  // A guest surface may declare a range past the end of EDRAM: with the 3D scene
  // at 1280x720 the race post-FX depth at base 1440 requests 720 tiles but only
  // 2048-1440 = 608 exist, so the last 112 tiles would wrap onto the base-0 scene
  // color. Its draws have depth writes off and d3d_hooks keeps only the color
  // part of its full-surface clear (the depth/stencil part would write the
  // wrapped tail), so track only the addressable tiles instead of claiming a
  // wrapped tail that would alias the scene color.
  const uint32_t available_tiles = kTileCount - layout.base_tiles;
  layout.tile_count = std::min(layout.declared_tile_count, available_tiles);
  layout.clipped_to_edram = layout.tile_count < layout.declared_tile_count;
  layout.tile_width_guest_px =
      xenos::kEdramTileWidthSamples >>
      (uint32_t(msaa >= xenos::MsaaSamples::k4X) + uint32_t(is_64bpp));
  layout.tile_height_guest_px =
      xenos::kEdramTileHeightSamples >> uint32_t(msaa >= xenos::MsaaSamples::k2X);
  return layout;
}

RenderTargetManager::~RenderTargetManager() { Shutdown(); }

bool RenderTargetManager::Initialize(const rex::ui::vulkan::VulkanDevice* vulkan_device,
                                     uint32_t resolution_scale) {
  vulkan_device_ = vulkan_device;
  resolution_scale_ = std::clamp(resolution_scale, 1u, 3u);
  edram_tiles_.fill({});
  alias_pairs_.clear();
  alias_transfers_ = 0;
  alias_unhandled_warnings_ = 0;
  alias_clear_overwrites_ = 0;
  transfer_tiles_ = 0;
  scissor_limited_syncs_ = 0;
  overwrite_skipped_tiles_ = 0;
  {
    const int32_t opt = REXCVAR_GET(ssx_native_edram_transfer_opt);
    opt_ = opt < 0 ? uint32_t(kEdramOptDefault) : uint32_t(opt);
    REXLOG_INFO("RenderTargetManager: EDRAM transfer opt mask {} (no-effect stencil draws {}, "
                "scissor sync {}, batched transfers {}, overwritten reinterpret skip {}{}{})",
                opt_, (opt_ & kEdramOptSkipNoEffectStencilDraws) ? "on" : "off",
                (opt_ & kEdramOptScissorSync) ? "on" : "off",
                (opt_ & kEdramOptBatchedTransfers) ? "on" : "off",
                (opt_ & kEdramOptSkipOverwrittenReinterpret) ? "on" : "off",
                (opt_ & kEdramOptSkipOverwrittenReinterpretTested) ? " incl. depth/stencil tested"
                                                                    : "",
                (opt_ & kEdramOptPoisonSkipped) ? ", POISON skipped tiles" : "");
  }
  if (!vulkan_device_) {
    return false;
  }
  transfer_ready_ = InitTransferResources();
  return true;
}

bool RenderTargetManager::InitTransferResources() {
  const auto& dfn = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();

  VkDescriptorSetLayoutBinding binding{};
  binding.binding = 0;
  binding.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  binding.descriptorCount = 1;
  binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
  VkDescriptorSetLayoutCreateInfo set_info{};
  set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  set_info.bindingCount = 1;
  set_info.pBindings = &binding;
  if (dfn.vkCreateDescriptorSetLayout(device, &set_info, nullptr, &transfer_set_layout_) !=
      VK_SUCCESS) {
    REXLOG_ERROR("RenderTargetManager: failed to create transfer descriptor set layout");
    return false;
  }

  VkPushConstantRange pc_range{};
  pc_range.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
  pc_range.offset = 0;
  pc_range.size = sizeof(AliasTransferPushConstants);
  VkPipelineLayoutCreateInfo layout_info{};
  layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  layout_info.setLayoutCount = 1;
  layout_info.pSetLayouts = &transfer_set_layout_;
  layout_info.pushConstantRangeCount = 1;
  layout_info.pPushConstantRanges = &pc_range;
  if (dfn.vkCreatePipelineLayout(device, &layout_info, nullptr, &transfer_pipeline_layout_) !=
      VK_SUCCESS) {
    REXLOG_ERROR("RenderTargetManager: failed to create transfer pipeline layout");
    return false;
  }

  auto make_mod = [&](std::span<const uint32_t> spirv) -> VkShaderModule {
    return rex::ui::vulkan::util::CreateShaderModule(vulkan_device_, spirv.data(),
                                                     spirv.size_bytes());
  };

  transfer_vs_ = make_mod(kAliasFullscreenVs());
  if (transfer_vs_ == VK_NULL_HANDLE) {
    REXLOG_ERROR("RenderTargetManager: failed to create transfer vertex shader");
    return false;
  }

  const bool srs = vulkan_device_->properties().sampleRateShading;
  transfer_fs_[size_t(TransferShaderKind::kColor1xTo1x)] = make_mod(kAliasColor1xTo1xFs());
  transfer_fs_[size_t(TransferShaderKind::kColorMsaaTo1x)] = make_mod(kAliasColorMsaaTo1xFs());
  transfer_fs_[size_t(TransferShaderKind::kColor1xToMsaa)] =
      make_mod(srs ? kAliasColor1xToMsaaSrsFs() : kAliasColor1xToMsaaFixedFs());
  transfer_fs_[size_t(TransferShaderKind::kColorMsaaToMsaa)] =
      make_mod(srs ? kAliasColorMsaaToMsaaSrsFs() : kAliasColorMsaaToMsaaFixedFs());
  transfer_fs_[size_t(TransferShaderKind::kDepth1xTo1x)] = make_mod(kAliasDepth1xTo1xFs());
  transfer_fs_[size_t(TransferShaderKind::kDepthMsaaTo1x)] = make_mod(kAliasDepthMsaaTo1xFs());
  transfer_fs_[size_t(TransferShaderKind::kDepth1xToMsaa)] =
      make_mod(srs ? kAliasDepth1xToMsaaSrsFs() : kAliasDepth1xToMsaaFixedFs());
  transfer_fs_[size_t(TransferShaderKind::kDepthMsaaToMsaa)] =
      make_mod(srs ? kAliasDepthMsaaToMsaaSrsFs() : kAliasDepthMsaaToMsaaFixedFs());
  transfer_fs_[size_t(TransferShaderKind::kStencil1xTo1x)] = make_mod(kAliasStencil1xTo1xFs());
  transfer_fs_[size_t(TransferShaderKind::kStencilMsaaTo1x)] = make_mod(kAliasStencilMsaaTo1xFs());
  transfer_fs_[size_t(TransferShaderKind::kStencil1xToMsaa)] =
      make_mod(srs ? kAliasStencil1xToMsaaSrsFs() : kAliasStencil1xToMsaaFixedFs());
  transfer_fs_[size_t(TransferShaderKind::kStencilMsaaToMsaa)] =
      make_mod(srs ? kAliasStencilMsaaToMsaaSrsFs() : kAliasStencilMsaaToMsaaFixedFs());

  for (VkShaderModule mod : transfer_fs_) {
    if (mod == VK_NULL_HANDLE) {
      REXLOG_ERROR("RenderTargetManager: failed to create transfer fragment shader");
      return false;
    }
  }
  return true;
}

void RenderTargetManager::ShutdownTransferResources() {
  if (!vulkan_device_) {
    return;
  }
  const auto& dfn = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();
  for (auto& [k, p] : transfer_pipelines_) {
    if (p != VK_NULL_HANDLE) {
      dfn.vkDestroyPipeline(device, p, nullptr);
    }
  }
  transfer_pipelines_.clear();
  for (VkShaderModule& m : transfer_fs_) {
    rex::ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device, m);
  }
  rex::ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device, transfer_vs_);
  rex::ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                              transfer_pipeline_layout_);
  rex::ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device,
                                              transfer_set_layout_);
  transfer_ready_ = false;
}

void RenderTargetManager::Shutdown() {
  if (vulkan_device_) {
    const auto& dfn = vulkan_device_->functions();
    const VkDevice device = vulkan_device_->device();
    ShutdownTransferResources();
    for (auto& [key, rt] : targets_) {
      rex::ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImageView, device,
                                                  rt->stencil_only_view);
      rex::ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImageView, device,
                                                  rt->depth_only_view);
      rex::ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImageView, device, rt->view);
      rex::ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImage, device, rt->image);
      rex::ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device, rt->memory);
    }
  }
  targets_.clear();
  edram_tiles_.fill({});
}

VkPipeline RenderTargetManager::GetTransferPipeline(const TransferPipelineKey& key) {
  if (auto it = transfer_pipelines_.find(key); it != transfer_pipelines_.end()) {
    return it->second;
  }
  if (!transfer_ready_ || key.shader_kind >= uint32_t(TransferShaderKind::kCount)) {
    return VK_NULL_HANDLE;
  }
  const auto kind = TransferShaderKind(key.shader_kind);
  const bool is_color = kind <= TransferShaderKind::kColorMsaaToMsaa;
  const bool is_depth =
      kind >= TransferShaderKind::kDepth1xTo1x && kind <= TransferShaderKind::kDepthMsaaToMsaa;
  const bool is_stencil = kind >= TransferShaderKind::kStencil1xTo1x;

  std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
  stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  stages[0].module = transfer_vs_;
  stages[0].pName = "main";
  stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  stages[1].module = transfer_fs_[key.shader_kind];
  stages[1].pName = "main";

  VkPipelineVertexInputStateCreateInfo vertex_input{};
  vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

  VkPipelineInputAssemblyStateCreateInfo input_assembly{};
  input_assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
  input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

  VkPipelineViewportStateCreateInfo viewport_state{};
  viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
  viewport_state.viewportCount = 1;
  viewport_state.scissorCount = 1;

  VkPipelineRasterizationStateCreateInfo raster{};
  raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
  raster.polygonMode = VK_POLYGON_MODE_FILL;
  raster.cullMode = VK_CULL_MODE_NONE;
  raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  raster.lineWidth = 1.0f;

  const uint32_t sample_mask_val = key.sample_mask;
  VkPipelineMultisampleStateCreateInfo multisample{};
  multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
  multisample.rasterizationSamples = VkSampleCountFlagBits(key.dst_samples);
  if (key.dst_samples != VK_SAMPLE_COUNT_1_BIT && vulkan_device_->properties().sampleRateShading) {
    multisample.sampleShadingEnable = VK_TRUE;
    multisample.minSampleShading = 1.0f;
  }
  if (sample_mask_val != 0u) {
    multisample.pSampleMask = &sample_mask_val;
  }

  VkPipelineDepthStencilStateCreateInfo depth_stencil{};
  depth_stencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
  depth_stencil.maxDepthBounds = 1.0f;
  if (is_depth) {
    depth_stencil.depthTestEnable = VK_TRUE;
    depth_stencil.depthWriteEnable = VK_TRUE;
    depth_stencil.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    // Clear stencil to 0 while transferring depth; stencil-bit passes below restore non-zero bits.
    depth_stencil.stencilTestEnable = VK_TRUE;
    const VkStencilOpState zero_stencil{
        VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_REPLACE,
        VK_COMPARE_OP_ALWAYS, 0xFFu, 0xFFu, 0u};
    depth_stencil.front = zero_stencil;
    depth_stencil.back = zero_stencil;
  } else if (is_stencil) {
    depth_stencil.stencilTestEnable = VK_TRUE;
    const VkStencilOpState bit_stencil{
        VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP,
        VK_COMPARE_OP_ALWAYS, 0xFFu, 0xFFu, 0xFFu};
    depth_stencil.front = bit_stencil;
    depth_stencil.back = bit_stencil;
  }

  VkPipelineColorBlendAttachmentState blend_att{};
  blend_att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                             VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  VkPipelineColorBlendStateCreateInfo blend{};
  blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
  blend.attachmentCount = is_color ? 1u : 0u;
  blend.pAttachments = is_color ? &blend_att : nullptr;

  std::array<VkDynamicState, 3> dyn_states{
      VK_DYNAMIC_STATE_VIEWPORT,
      VK_DYNAMIC_STATE_SCISSOR,
      VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
  };
  VkPipelineDynamicStateCreateInfo dynamic{};
  dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
  dynamic.dynamicStateCount = is_stencil ? 3u : 2u;
  dynamic.pDynamicStates = dyn_states.data();

  const VkFormat fmt = VkFormat(key.dst_format);
  VkPipelineRenderingCreateInfo rendering{};
  rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
  rendering.colorAttachmentCount = is_color ? 1u : 0u;
  rendering.pColorAttachmentFormats = is_color ? &fmt : nullptr;
  rendering.depthAttachmentFormat = is_color ? VK_FORMAT_UNDEFINED : fmt;
  rendering.stencilAttachmentFormat = is_color ? VK_FORMAT_UNDEFINED : fmt;

  VkGraphicsPipelineCreateInfo pipeline_info{};
  pipeline_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
  pipeline_info.pNext = &rendering;
  pipeline_info.stageCount = uint32_t(stages.size());
  pipeline_info.pStages = stages.data();
  pipeline_info.pVertexInputState = &vertex_input;
  pipeline_info.pInputAssemblyState = &input_assembly;
  pipeline_info.pViewportState = &viewport_state;
  pipeline_info.pRasterizationState = &raster;
  pipeline_info.pMultisampleState = &multisample;
  pipeline_info.pDepthStencilState = &depth_stencil;
  pipeline_info.pColorBlendState = &blend;
  pipeline_info.pDynamicState = &dynamic;
  pipeline_info.layout = transfer_pipeline_layout_;

  VkPipeline pipeline = VK_NULL_HANDLE;
  if (vulkan_device_->functions().vkCreateGraphicsPipelines(
          vulkan_device_->device(), VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline) !=
      VK_SUCCESS) {
    REXLOG_ERROR("RenderTargetManager: vkCreateGraphicsPipelines failed for transfer kind {}",
                 key.shader_kind);
    pipeline = VK_NULL_HANDLE;
  }
  transfer_pipelines_.emplace(key, pipeline);
  return pipeline;
}

RtScale RenderTargetManager::GetRenderTargetScale(const RenderTargetKey& key) const noexcept {
  if (!IsScreenProportionalSize(key.width, key.height)) {
    return {1u, 1u};
  }
  if (key.scale > 0u) {
    const uint32_t s = std::clamp(key.scale, 1u, 3u);
    return {s, s};
  }
  if (resolution_scale_ <= 1u) {
    return {1u, 1u};
  }
  return {resolution_scale_, resolution_scale_};
}

RenderTarget* RenderTargetManager::GetOrCreate(const RenderTargetKey& key, VkCommandBuffer cmd) {
  if (auto it = targets_.find(key); it != targets_.end()) {
    return it->second.get();
  }
  const auto& dfn = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();

  auto rt = std::make_unique<RenderTarget>();
  rt->key = key;
  rt->edram_layout = ComputeEdramLayout(key);
  const RtScale scale = GetRenderTargetScale(key);
  rt->guest_width = key.width;
  rt->guest_height = key.height;
  rt->scale_x = std::max(scale.x, 1u);
  rt->scale_y = std::max(scale.y, 1u);
  rt->width = rt->guest_width * rt->scale_x;
  rt->height = rt->guest_height * rt->scale_y;
  rt->samples = key.msaa == uint32_t(xenos::MsaaSamples::k4X)   ? VK_SAMPLE_COUNT_4_BIT
                : key.msaa == uint32_t(xenos::MsaaSamples::k2X) ? VK_SAMPLE_COUNT_2_BIT
                                                                 : VK_SAMPLE_COUNT_1_BIT;
  if (key.is_depth) {
    rt->format = GetHostDepthFormat(vulkan_device_, xenos::DepthRenderTargetFormat(key.format));
    rt->aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
  } else {
    rt->format = GetHostColorFormat(xenos::ColorRenderTargetFormat(key.format));
    rt->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
  }

  VkImageCreateInfo image_info{};
  image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  image_info.imageType = VK_IMAGE_TYPE_2D;
  image_info.format = rt->format;
  image_info.extent = {rt->width, rt->height, 1};
  image_info.mipLevels = 1;
  image_info.arrayLayers = 1;
  image_info.samples = rt->samples;
  image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
  image_info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT |
                     (key.is_depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                   : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
  image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (!rex::ui::vulkan::util::CreateDedicatedAllocationImage(
          vulkan_device_, image_info, rex::ui::vulkan::util::MemoryPurpose::kDeviceLocal,
          rt->image, rt->memory)) {
    REXLOG_ERROR("RenderTargetManager: failed to create {}x{} {} target (vk_fmt={})", rt->width,
                 rt->height, key.is_depth ? "depth" : "color", uint32_t(rt->format));
    return nullptr;
  }

  VkImageViewCreateInfo view_info{};
  view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  view_info.image = rt->image;
  view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
  view_info.format = rt->format;
  view_info.subresourceRange = rex::ui::vulkan::util::InitializeSubresourceRange(rt->aspect);
  if (dfn.vkCreateImageView(device, &view_info, nullptr, &rt->view) != VK_SUCCESS) {
    REXLOG_ERROR("RenderTargetManager: vkCreateImageView failed");
    dfn.vkDestroyImage(device, rt->image, nullptr);
    dfn.vkFreeMemory(device, rt->memory, nullptr);
    return nullptr;
  }

  if (key.is_depth) {
    view_info.subresourceRange =
        rex::ui::vulkan::util::InitializeSubresourceRange(VK_IMAGE_ASPECT_DEPTH_BIT);
    if (dfn.vkCreateImageView(device, &view_info, nullptr, &rt->depth_only_view) != VK_SUCCESS) {
      REXLOG_ERROR("RenderTargetManager: failed to create depth-only image view");
      dfn.vkDestroyImageView(device, rt->view, nullptr);
      dfn.vkDestroyImage(device, rt->image, nullptr);
      dfn.vkFreeMemory(device, rt->memory, nullptr);
      return nullptr;
    }
    if ((vulkan_device_->properties().sampledImageStencilSampleCounts & rt->samples) != 0) {
      view_info.subresourceRange =
          rex::ui::vulkan::util::InitializeSubresourceRange(VK_IMAGE_ASPECT_STENCIL_BIT);
      if (dfn.vkCreateImageView(device, &view_info, nullptr, &rt->stencil_only_view) !=
          VK_SUCCESS) {
        rt->stencil_only_view = VK_NULL_HANDLE;
      }
    }
  }

  // Clear to zero so EDRAM contents start deterministic.
  TransitionLayout(*rt, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, cmd);
  const VkImageSubresourceRange full_range =
      rex::ui::vulkan::util::InitializeSubresourceRange(rt->aspect);
  if (key.is_depth) {
    VkClearDepthStencilValue clear{};
    clear.depth = 0.0f;
    clear.stencil = 0;
    ExtraVk().vkCmdClearDepthStencilImage(cmd, rt->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                          &clear, 1, &full_range);
  } else {
    VkClearColorValue clear{};
    dfn.vkCmdClearColorImage(cmd, rt->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1,
                             &full_range);
  }
  TransitionToAttachment(*rt, cmd);

  if (rt->scale_x > 1u || rt->scale_y > 1u) {
    REXLOG_INFO("RenderTargetManager: created {} -> host {}x{} ({}x{})",
                FormatSurfaceDesc(key, rt->edram_layout), rt->width, rt->height, rt->scale_x,
                rt->scale_y);
  } else {
    REXLOG_INFO("RenderTargetManager: created {}", FormatSurfaceDesc(key, rt->edram_layout));
  }
  if (rt->edram_layout.clipped_to_edram) {
    REXLOG_INFO(
        "RenderTargetManager: surface range clamped at the end of EDRAM (declared {} tiles at "
        "base {}, only {} addressable); the wrapped tail is not tracked",
        rt->edram_layout.declared_tile_count, rt->edram_layout.base_tiles,
        rt->edram_layout.tile_count);
  }
  RenderTarget* out = rt.get();
  targets_.emplace(key, std::move(rt));
  return out;
}

AliasCategory RenderTargetManager::ClassifyAlias(const RenderTargetKey& src,
                                                 const EdramSurfaceLayout& src_layout,
                                                 const RenderTargetKey& dst,
                                                 const EdramSurfaceLayout& dst_layout) noexcept {
  if (src.is_depth != dst.is_depth) {
    return AliasCategory::kColorDepthMismatch;
  }
  if (src_layout.pitch_tiles != dst_layout.pitch_tiles) {
    return AliasCategory::kDifferentPitch;
  }
  if (src_layout.is_64bpp != dst_layout.is_64bpp) {
    return AliasCategory::kUnsupportedLayout;
  }
  const auto src_msaa = xenos::MsaaSamples(src.msaa);
  const auto dst_msaa = xenos::MsaaSamples(dst.msaa);
  if (!dst.is_depth) {
    if (src_msaa == xenos::MsaaSamples::k1X && dst_msaa != xenos::MsaaSamples::k1X) {
      return AliasCategory::kColor1xToMsaa;
    }
    if (src_msaa != xenos::MsaaSamples::k1X && dst_msaa == xenos::MsaaSamples::k1X) {
      return AliasCategory::kColorMsaaTo1x;
    }
    if (src_msaa == dst_msaa) {
      return AliasCategory::kSameLayoutColorFormat;
    }
    return AliasCategory::kUnsupportedLayout;
  }
  if (src_msaa == xenos::MsaaSamples::k1X && dst_msaa != xenos::MsaaSamples::k1X) {
    return AliasCategory::kDepth1xToMsaa;
  }
  if (src_msaa != xenos::MsaaSamples::k1X && dst_msaa == xenos::MsaaSamples::k1X) {
    return AliasCategory::kDepthMsaaTo1x;
  }
  if (src_msaa == dst_msaa) {
    return AliasCategory::kSameLayoutDepthFormat;
  }
  return AliasCategory::kUnsupportedLayout;
}

bool RenderTargetManager::IsAliasCategoryHandled(AliasCategory cat) noexcept {
  switch (cat) {
    case AliasCategory::kColor1xToMsaa:
    case AliasCategory::kColorMsaaTo1x:
    case AliasCategory::kSameLayoutColorFormat:
    case AliasCategory::kDepth1xToMsaa:
    case AliasCategory::kDepthMsaaTo1x:
    case AliasCategory::kSameLayoutDepthFormat:
      return true;
    default:
      return false;
  }
}

void RenderTargetManager::RecordAliasObservation(const RenderTarget& src, const RenderTarget& dst,
                                                 AliasCategory cat, bool handled, AliasOp op,
                                                 uint32_t overlap_tiles) {
  AliasPairKey pkey{src.key, dst.key};
  auto& stats = alias_pairs_[pkey];
  const bool first = (stats.count == 0);
  ++stats.count;
  if (first) {
    stats.category = cat;
    stats.handled = handled;
    stats.first_op = op;
    stats.overlap_tiles = overlap_tiles;
    if (handled) {
      REXLOG_INFO("RenderTargetManager: EDRAM alias [{}] ({}, {}t): {} -> {}",
                  AliasCategoryName(cat), AliasOpName(op), overlap_tiles,
                  FormatSurfaceDesc(src.key, src.edram_layout),
                  FormatSurfaceDesc(dst.key, dst.edram_layout));
    } else {
      ++alias_unhandled_warnings_;
      REXLOG_WARN("RenderTargetManager: UNHANDLED EDRAM alias [{}] ({}, {}t): {} -> {}",
                  AliasCategoryName(cat), AliasOpName(op), overlap_tiles,
                  FormatSurfaceDesc(src.key, src.edram_layout),
                  FormatSurfaceDesc(dst.key, dst.edram_layout));
    }
  }
}

bool RenderTargetManager::NeedsSync(const RenderTarget& rt) const noexcept {
  if (rt.no_sync_seq == write_seq_counter_) {
    return false;
  }
  const uint32_t base = rt.edram_layout.base_tiles;
  const uint32_t count = rt.edram_layout.tile_count;
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t t = (base + i) & kTileMask;
    const EdramTileOwner& owner = edram_tiles_[t];
    if (owner.writer && owner.writer != &rt && owner.write_seq > rt.synced_tile_seq[t]) {
      return true;
    }
  }
  rt.no_sync_seq = write_seq_counter_;
  return false;
}

bool RenderTargetManager::NeedsSyncRect(const RenderTarget& rt,
                                        const GuestRect2D& rect) const noexcept {
  if (rt.no_sync_seq == write_seq_counter_) {
    return false;
  }
  if (rt.no_sync_rect_seq == write_seq_counter_ && GuestRectContains(rt.no_sync_rect, rect)) {
    return false;
  }
  uint32_t tx1 = 0, ty1 = 0, tx2 = 0, ty2 = 0;
  if (!ComputeRectTileBounds(rt, rect.x1, rect.y1, rect.x2, rect.y2, tx1, ty1, tx2, ty2)) {
    return false;
  }
  const uint32_t base = rt.edram_layout.base_tiles;
  const uint32_t pitch = rt.edram_layout.pitch_tiles;
  const uint32_t count = rt.edram_layout.tile_count;
  for (uint32_t ty = ty1; ty < ty2; ++ty) {
    for (uint32_t tx = tx1; tx < tx2; ++tx) {
      const uint32_t local_t = ty * pitch + tx;
      if (local_t >= count) {
        break;
      }
      const uint32_t t = (base + local_t) & kTileMask;
      const EdramTileOwner& owner = edram_tiles_[t];
      if (owner.writer && owner.writer != &rt && owner.write_seq > rt.synced_tile_seq[t]) {
        return true;
      }
    }
  }
  rt.no_sync_rect_seq = write_seq_counter_;
  rt.no_sync_rect = rect;
  return false;
}

bool RenderTargetManager::HasDirtyStencilInRange(const RenderTarget& dst) const noexcept {
  const uint32_t base = dst.edram_layout.base_tiles;
  const uint32_t count = dst.edram_layout.tile_count;
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t t = (base + i) & kTileMask;
    const EdramTileOwner& owner = edram_tiles_[t];
    if (owner.writer && owner.writer != &dst && owner.write_seq > dst.synced_tile_seq[t] &&
        owner.writer->stencil_ever_written) {
      return true;
    }
  }
  return false;
}

bool RenderTargetManager::NeedsPartialClearSync(const RenderTarget& rt, int32_t gx1, int32_t gy1,
                                                int32_t gx2, int32_t gy2, bool clear_depth,
                                                bool clear_stencil) const noexcept {
  if (!NeedsSync(rt)) {
    return false;
  }
  const bool full_rect =
      gx1 <= 0 && gy1 <= 0 && gx2 >= int32_t(rt.guest_width) && gy2 >= int32_t(rt.guest_height);
  if (!full_rect) {
    return true;
  }
  if (!rt.key.is_depth) {
    return false;
  }
  if (!clear_depth) {
    return true;
  }
  if (!clear_stencil && HasDirtyStencilInRange(rt)) {
    return true;
  }
  return false;
}

bool RenderTargetManager::ExecuteTransfer(RenderTarget& src, RenderTarget& dst,
                                          uint32_t local_start, uint32_t local_end,
                                          VkCommandBuffer cmd, VkDescriptorPool transient_pool) {
  GuestRect2D guest_rects[3];
  const uint32_t rect_count = GetTileRangeGuestRects(dst.edram_layout, dst.guest_width,
                                                     dst.guest_height, local_start, local_end,
                                                     guest_rects);
  return ExecuteTransferRects(src, dst, guest_rects, rect_count, local_end - local_start, cmd,
                              transient_pool);
}

bool RenderTargetManager::ExecuteTransferRects(RenderTarget& src, RenderTarget& dst,
                                               const GuestRect2D* guest_rects,
                                               uint32_t rect_count, uint32_t tile_count,
                                               VkCommandBuffer cmd,
                                               VkDescriptorPool transient_pool) {
  const auto& dfn = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();

  if (rect_count == 0) {
    return true;
  }

  std::vector<HostRect2D>& host_rects = transfer_host_rects_;
  host_rects.clear();
  uint32_t area_x1 = UINT32_MAX, area_y1 = UINT32_MAX, area_x2 = 0, area_y2 = 0;
  uint64_t covered_pixels = 0;
  for (uint32_t i = 0; i < rect_count; ++i) {
    const HostRect2D hr = ScaleGuestRectToRenderTarget(dst, guest_rects[i].x1, guest_rects[i].y1,
                                                       guest_rects[i].x2, guest_rects[i].y2);
    if (hr.width > 0 && hr.height > 0) {
      host_rects.push_back(hr);
      area_x1 = std::min(area_x1, uint32_t(hr.x));
      area_y1 = std::min(area_y1, uint32_t(hr.y));
      area_x2 = std::max(area_x2, uint32_t(hr.x) + hr.width);
      area_y2 = std::max(area_y2, uint32_t(hr.y) + hr.height);
      covered_pixels += uint64_t(hr.width) * hr.height;
    }
  }
  const uint32_t host_rect_count = uint32_t(host_rects.size());
  if (host_rect_count == 0) {
    return true;
  }
  transfer_tiles_ += tile_count;
  if (log_frame_ != UINT64_MAX) {
    REXLOG_INFO("xfer f{} {} -> {} tiles={} rects={} area=({},{})-({},{}) host {}x{}", log_frame_,
                FormatSurfaceDesc(src.key, src.edram_layout),
                FormatSurfaceDesc(dst.key, dst.edram_layout), tile_count, host_rect_count,
                area_x1, area_y1, area_x2, area_y2, dst.width, dst.height);
  }
  const bool batched = (opt_ & kEdramOptBatchedTransfers) != 0;
  // The rectangles never overlap (distinct tiles), so equal area means full coverage.
  const bool covers_image = batched && area_x1 == 0 && area_y1 == 0 && area_x2 >= dst.width &&
                            area_y2 >= dst.height &&
                            covered_pixels >= uint64_t(dst.width) * dst.height;

  // EDRAM alias transfer (copy-image fast path or the transfer-draw render
  // pass). The caller has already ended any draw pass.
  std::string gpu_label;
  if (GpuTiming().enabled()) {
    // e.g. "k_8_8_8_8>k_2_10_10_10_FLOAT 720t", "ds kD24FS8>kD24FS8/4x 720t".
    gpu_label = fmt::format("{}{}{}>{}{} {}t", dst.key.is_depth ? "ds " : "",
                            FormatNameForKey(src.key),
                            src.samples != VK_SAMPLE_COUNT_1_BIT ? "/4x" : "",
                            FormatNameForKey(dst.key),
                            dst.samples != VK_SAMPLE_COUNT_1_BIT ? "/4x" : "", tile_count);
  }
  GpuTimerScope gpu_scope(cmd, GpuCategory::kTransfer, std::move(gpu_label));

  // Fast path: 1x -> 1x same-base same-VkFormat color copy with identical guest/host scale.
  if (!src.key.is_depth && !dst.key.is_depth && src.samples == VK_SAMPLE_COUNT_1_BIT &&
      dst.samples == VK_SAMPLE_COUNT_1_BIT && src.format == dst.format &&
      src.edram_layout.base_tiles == dst.edram_layout.base_tiles && src.scale_x == dst.scale_x &&
      src.scale_y == dst.scale_y) {
    bool in_src_bounds = true;
    for (uint32_t i = 0; i < host_rect_count; ++i) {
      const HostRect2D& r = host_rects[i];
      if (uint32_t(r.x) + r.width > src.width || uint32_t(r.y) + r.height > src.height) {
        in_src_bounds = false;
        break;
      }
    }
    if (in_src_bounds) {
      TransitionLayout(src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cmd);
      TransitionLayout(dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, cmd);
      std::vector<VkImageCopy> copies(host_rect_count);
      for (uint32_t i = 0; i < host_rect_count; ++i) {
        const HostRect2D& r = host_rects[i];
        copies[i].srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copies[i].srcOffset = {r.x, r.y, 0};
        copies[i].dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copies[i].dstOffset = {r.x, r.y, 0};
        copies[i].extent = {r.width, r.height, 1};
      }
      ExtraVk().vkCmdCopyImage(cmd, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, host_rect_count,
                               copies.data());
      TransitionToAttachment(dst, cmd);
      ++alias_transfers_;
      return true;
    }
  }

  if (!transfer_ready_ || transient_pool == VK_NULL_HANDLE) {
    return false;
  }

  const bool src_is_msaa = src.samples != VK_SAMPLE_COUNT_1_BIT;
  const bool dst_is_msaa = dst.samples != VK_SAMPLE_COUNT_1_BIT;
  const uint32_t layout_idx = (src_is_msaa ? 1u : 0u) + (dst_is_msaa ? 2u : 0u);
  const auto main_kind = TransferShaderKind(
      (dst.key.is_depth ? uint32_t(TransferShaderKind::kDepth1xTo1x)
                        : uint32_t(TransferShaderKind::kColor1xTo1x)) +
      layout_idx);
  const bool copy_stencil =
      dst.key.is_depth && src.stencil_ever_written && src.stencil_only_view != VK_NULL_HANDLE;
  const auto stencil_kind =
      TransferShaderKind(uint32_t(TransferShaderKind::kStencil1xTo1x) + layout_idx);

  const uint32_t desc_count = copy_stencil ? 2u : 1u;
  VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  VkDescriptorSetLayout set_layouts[2] = {transfer_set_layout_, transfer_set_layout_};
  VkDescriptorSetAllocateInfo alloc_info{};
  alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  alloc_info.descriptorPool = transient_pool;
  alloc_info.descriptorSetCount = desc_count;
  alloc_info.pSetLayouts = set_layouts;
  if (dfn.vkAllocateDescriptorSets(device, &alloc_info, sets) != VK_SUCCESS) {
    REXLOG_WARN("RenderTargetManager: failed to allocate transfer descriptor set");
    return false;
  }

  VkDescriptorImageInfo img_infos[2]{};
  img_infos[0].imageView = dst.key.is_depth ? src.depth_only_view : src.view;
  img_infos[0].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  img_infos[1].imageView = src.stencil_only_view;
  img_infos[1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  VkWriteDescriptorSet writes[2]{};
  for (uint32_t i = 0; i < desc_count; ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = sets[i];
    writes[i].dstBinding = 0;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[i].pImageInfo = &img_infos[i];
  }
  dfn.vkUpdateDescriptorSets(device, desc_count, writes, 0, nullptr);

  TransitionLayout(src, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, cmd);
  TransitionToAttachment(dst, cmd);

  const RtScale src_msaa_scale = MsaaSampleScale(src.key.msaa);
  const RtScale dst_msaa_scale = MsaaSampleScale(dst.key.msaa);
  AliasTransferPushConstants pc{};
  pc.src_base_tiles = src.edram_layout.base_tiles;
  pc.dst_base_tiles = dst.edram_layout.base_tiles;
  pc.pitch_tiles = dst.edram_layout.pitch_tiles;
  pc.src_scale_x = src.scale_x;
  pc.src_scale_y = src.scale_y;
  pc.dst_scale_x = dst.scale_x;
  pc.dst_scale_y = dst.scale_y;
  pc.src_msaa_x = src_msaa_scale.x;
  pc.src_msaa_y = src_msaa_scale.y;
  pc.dst_msaa_x = dst_msaa_scale.x;
  pc.dst_msaa_y = dst_msaa_scale.y;
  pc.tile_width_samples_x = dst.edram_layout.is_64bpp ? 40u : 80u;
  pc.src_fmt = dst.key.is_depth ? src.key.format : NormalizeColorTransferFormat(src.key.format);
  pc.dst_fmt = dst.key.is_depth ? dst.key.format : NormalizeColorTransferFormat(dst.key.format);

  const uint32_t pass_samples =
      (dst_is_msaa && !vulkan_device_->properties().sampleRateShading)
          ? VkSampleCountToInt(dst.samples)
          : 1u;

  VkRenderingAttachmentInfo color_att{};
  color_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
  color_att.imageView = dst.view;
  color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  // Every pixel / sample of the rectangles is written (the depth transfer also replaces
  // stencil), so a transfer covering the whole image does not need the old contents.
  const VkAttachmentLoadOp load_op =
      covers_image ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD;
  color_att.loadOp = load_op;
  color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

  VkRenderingAttachmentInfo ds_att{};
  ds_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
  ds_att.imageView = dst.view;
  ds_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
  ds_att.loadOp = load_op;
  ds_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

  VkRenderingInfo render_info{};
  render_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
  render_info.renderArea = {{0, 0}, {dst.width, dst.height}};
  if (batched) {
    // Only the transferred rectangles: a tile-based GPU loads / stores just this area.
    const uint32_t x2 = std::min(area_x2, dst.width);
    const uint32_t y2 = std::min(area_y2, dst.height);
    render_info.renderArea = {{int32_t(area_x1), int32_t(area_y1)}, {x2 - area_x1, y2 - area_y1}};
  }
  render_info.layerCount = 1;
  if (dst.key.is_depth) {
    render_info.pDepthAttachment = &ds_att;
    render_info.pStencilAttachment = &ds_att;
  } else {
    render_info.colorAttachmentCount = 1;
    render_info.pColorAttachments = &color_att;
  }

  dfn.vkCmdBeginRendering(cmd, &render_info);

  VkViewport vp{0.0f, 0.0f, float(dst.width), float(dst.height), 0.0f, 1.0f};
  dfn.vkCmdSetViewport(cmd, 0, 1, &vp);

  auto draw_rects = [&]() {
    for (uint32_t i = 0; i < host_rect_count; ++i) {
      const HostRect2D& r = host_rects[i];
      VkRect2D sc{{r.x, r.y}, {r.width, r.height}};
      dfn.vkCmdSetScissor(cmd, 0, 1, &sc);
      dfn.vkCmdDraw(cmd, 3, 1, 0, 0);
    }
  };

  dfn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, transfer_pipeline_layout_, 0, 1,
                              &sets[0], 0, nullptr);
  for (uint32_t s = 0; s < pass_samples; ++s) {
    TransferPipelineKey pkey{};
    pkey.shader_kind = uint32_t(main_kind);
    pkey.dst_format = uint32_t(dst.format);
    pkey.dst_samples = uint32_t(dst.samples);
    pkey.sample_mask = (pass_samples > 1u) ? (1u << s) : 0u;
    const VkPipeline pipeline = GetTransferPipeline(pkey);
    if (pipeline == VK_NULL_HANDLE) {
      dfn.vkCmdEndRendering(cmd);
      return false;
    }
    pc.fixed_sample_id = s;
    dfn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    dfn.vkCmdPushConstants(cmd, transfer_pipeline_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(pc), &pc);
    draw_rects();
  }

  if (copy_stencil) {
    dfn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, transfer_pipeline_layout_, 0,
                                1, &sets[1], 0, nullptr);
    for (uint32_t s = 0; s < pass_samples; ++s) {
      TransferPipelineKey pkey{};
      pkey.shader_kind = uint32_t(stencil_kind);
      pkey.dst_format = uint32_t(dst.format);
      pkey.dst_samples = uint32_t(dst.samples);
      pkey.sample_mask = (pass_samples > 1u) ? (1u << s) : 0u;
      const VkPipeline pipeline = GetTransferPipeline(pkey);
      if (pipeline == VK_NULL_HANDLE) {
        dfn.vkCmdEndRendering(cmd);
        return false;
      }
      pc.fixed_sample_id = s;
      dfn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
      for (uint32_t bit = 0; bit < 8u; ++bit) {
        pc.extra = 1u << bit;
        dfn.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, 1u << bit);
        dfn.vkCmdPushConstants(cmd, transfer_pipeline_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(pc), &pc);
        draw_rects();
      }
    }
    dst.stencil_ever_written = true;
  }

  dfn.vkCmdEndRendering(cmd);
  InsertAttachmentWriteBarrier(dst, cmd);
  ++alias_transfers_;
  return true;
}

void RenderTargetManager::SyncLocalRange(RenderTarget& dst, uint32_t local_start,
                                         uint32_t local_end, AliasOp op, VkCommandBuffer cmd,
                                         VkDescriptorPool transient_pool) {
  const uint32_t pitch = dst.edram_layout.pitch_tiles;
  if ((opt_ & kEdramOptBatchedTransfers) && pitch && local_start % pitch == 0u &&
      (local_end % pitch == 0u || local_end >= dst.edram_layout.tile_count)) {
    // Whole tile rows (the full surface or a resolve's row span).
    SyncTileRect(dst, 0u, local_start / pitch, pitch, (local_end + pitch - 1u) / pitch, op, cmd,
                 transient_pool);
    return;
  }
  const uint32_t base = dst.edram_layout.base_tiles;
  const uint32_t clamped_end = std::min(local_end, dst.edram_layout.tile_count);
  uint32_t cur = local_start;
  const bool transfers_enabled = REXCVAR_GET(ssx_native_edram_transfers);

  while (cur < clamped_end) {
    const uint32_t g0 = (base + cur) & kTileMask;
    const EdramTileOwner owner0 = edram_tiles_[g0];
    if (!owner0.writer || owner0.writer == &dst || owner0.write_seq <= dst.synced_tile_seq[g0]) {
      ++cur;
      continue;
    }
    RenderTarget* src = owner0.writer;
    uint32_t run_end = cur + 1u;
    while (run_end < clamped_end) {
      const uint32_t g = (base + run_end) & kTileMask;
      const EdramTileOwner& own = edram_tiles_[g];
      if (own.writer != src || own.write_seq <= dst.synced_tile_seq[g]) {
        break;
      }
      ++run_end;
    }

    const AliasCategory cat =
        ClassifyAlias(src->key, src->edram_layout, dst.key, dst.edram_layout);
    const bool handled = IsAliasCategoryHandled(cat);
    RecordAliasObservation(*src, dst, cat, handled, op, run_end - cur);
    if (handled && transfers_enabled) {
      ExecuteTransfer(*src, dst, cur, run_end, cmd, transient_pool);
    }
    for (uint32_t i = cur; i < run_end; ++i) {
      const uint32_t g = (base + i) & kTileMask;
      dst.synced_tile_seq[g] = edram_tiles_[g].write_seq;
    }
    cur = run_end;
  }
}

void RenderTargetManager::SyncTileRect(RenderTarget& dst, uint32_t tx1, uint32_t ty1,
                                       uint32_t tx2, uint32_t ty2, AliasOp op,
                                       VkCommandBuffer cmd, VkDescriptorPool transient_pool) {
  const EdramSurfaceLayout& layout = dst.edram_layout;
  const uint32_t base = layout.base_tiles;
  const uint32_t pitch = layout.pitch_tiles;
  const uint32_t count = layout.tile_count;
  tx2 = std::min(tx2, pitch);
  ty2 = std::min(ty2, layout.tile_rows);
  if (!pitch || tx1 >= tx2 || ty1 >= ty2) {
    return;
  }
  // Collect dirty runs row by row (a run = consecutive tiles of one row with one writer).
  std::vector<DirtyRun>& runs = dirty_runs_;
  runs.clear();
  for (uint32_t ty = ty1; ty < ty2; ++ty) {
    uint32_t tx = tx1;
    while (tx < tx2) {
      const uint32_t local_t = ty * pitch + tx;
      if (local_t >= count) {
        break;
      }
      const uint32_t g = (base + local_t) & kTileMask;
      const EdramTileOwner& owner = edram_tiles_[g];
      if (!owner.writer || owner.writer == &dst || owner.write_seq <= dst.synced_tile_seq[g]) {
        ++tx;
        continue;
      }
      RenderTarget* src = owner.writer;
      uint32_t run_end = tx + 1u;
      while (run_end < tx2 && ty * pitch + run_end < count) {
        const EdramTileOwner& own = edram_tiles_[(base + ty * pitch + run_end) & kTileMask];
        if (own.writer != src ||
            own.write_seq <= dst.synced_tile_seq[(base + ty * pitch + run_end) & kTileMask]) {
          break;
        }
        ++run_end;
      }
      runs.push_back({src, ty, tx, run_end});
      tx = run_end;
    }
  }
  if (runs.empty()) {
    return;
  }
  const bool transfers_enabled = REXCVAR_GET(ssx_native_edram_transfers);
  // One transfer per source; runs of the same source are disjoint, and different sources
  // write disjoint destination tiles, so the order between sources does not matter.
  for (size_t first = 0; first < runs.size(); ++first) {
    RenderTarget* src = runs[first].src;
    if (!src) {
      continue;  // already handled with an earlier source
    }
    uint32_t tiles = 0;
    std::vector<GuestRect2D>& rects = transfer_rects_;
    rects.clear();
    const uint32_t tw = layout.tile_width_guest_px;
    const uint32_t th = layout.tile_height_guest_px;
    // Merge each run with the previous rectangle when it continues it vertically.
    uint32_t prev_tx1 = UINT32_MAX, prev_tx2 = UINT32_MAX, prev_ty = UINT32_MAX;
    for (size_t i = first; i < runs.size(); ++i) {
      DirtyRun& run = runs[i];
      if (run.src != src) {
        continue;
      }
      tiles += run.tx2 - run.tx1;
      for (uint32_t tx = run.tx1; tx < run.tx2; ++tx) {
        const uint32_t g = (base + run.ty * pitch + tx) & kTileMask;
        dst.synced_tile_seq[g] = edram_tiles_[g].write_seq;
      }
      const int32_t x1 = std::min(int32_t(run.tx1 * tw), int32_t(dst.guest_width));
      const int32_t x2 = std::min(int32_t(run.tx2 * tw), int32_t(dst.guest_width));
      const int32_t y1 = std::min(int32_t(run.ty * th), int32_t(dst.guest_height));
      const int32_t y2 = std::min(int32_t((run.ty + 1u) * th), int32_t(dst.guest_height));
      if (x2 > x1 && y2 > y1) {
        if (!rects.empty() && prev_tx1 == run.tx1 && prev_tx2 == run.tx2 &&
            prev_ty + 1u == run.ty) {
          rects.back().y2 = y2;
        } else {
          rects.push_back({x1, y1, x2, y2});
        }
        prev_tx1 = run.tx1;
        prev_tx2 = run.tx2;
        prev_ty = run.ty;
      }
      run.src = nullptr;
    }
    const AliasCategory cat =
        ClassifyAlias(src->key, src->edram_layout, dst.key, dst.edram_layout);
    const bool handled = IsAliasCategoryHandled(cat);
    RecordAliasObservation(*src, dst, cat, handled, op, tiles);
    if (handled && transfers_enabled && !rects.empty()) {
      ExecuteTransferRects(*src, dst, rects.data(), uint32_t(rects.size()), tiles, cmd,
                           transient_pool);
    }
  }
}

void RenderTargetManager::SyncGuestRect(RenderTarget& dst, int32_t gx1, int32_t gy1, int32_t gx2,
                                        int32_t gy2, AliasOp op, VkCommandBuffer cmd,
                                        VkDescriptorPool transient_pool) {
  uint32_t tx1 = 0, ty1 = 0, tx2 = 0, ty2 = 0;
  if (!ComputeRectTileBounds(dst, gx1, gy1, gx2, gy2, tx1, ty1, tx2, ty2)) {
    return;
  }
  const uint32_t pitch = dst.edram_layout.pitch_tiles;
  if (opt_ & kEdramOptBatchedTransfers) {
    SyncTileRect(dst, tx1, ty1, tx2, ty2, op, cmd, transient_pool);
    return;
  }
  if (tx1 == 0u && tx2 == pitch) {
    SyncLocalRange(dst, ty1 * pitch, ty2 * pitch, op, cmd, transient_pool);
    return;
  }
  for (uint32_t ty = ty1; ty < ty2; ++ty) {
    SyncLocalRange(dst, ty * pitch + tx1, ty * pitch + tx2, op, cmd, transient_pool);
  }
}

void RenderTargetManager::PrepareForRender(RenderTarget& rt, bool will_write, bool writes_stencil,
                                           AliasOp op, VkCommandBuffer cmd,
                                           VkDescriptorPool transient_pool,
                                           const GuestRect2D* rect,
                                           const GuestRect2D* overwrite_rect) {
  if (will_write && rt.edram_layout.clipped_to_edram && !rt.clipped_write_warned) {
    rt.clipped_write_warned = true;
    REXLOG_INFO(
        "RenderTargetManager: clipped surface is bound as a potential write attachment ({}); its "
        "{} wrapped tiles past the end of EDRAM are not tracked",
        FormatSurfaceDesc(rt.key, rt.edram_layout),
        rt.edram_layout.declared_tile_count - rt.edram_layout.tile_count);
  }
  if (overwrite_rect && !rt.key.is_depth) {
    SkipOverwrittenTiles(rt, *overwrite_rect, cmd);
  }
  if (rect) {
    ++scissor_limited_syncs_;
    SyncGuestRect(rt, rect->x1, rect->y1, rect->x2, rect->y2, op, cmd, transient_pool);
    if (will_write) {
      MarkTilesWritten(rt, writes_stencil, rect);
    }
    return;
  }
  if (rt.edram_layout.tile_count > 0u) {
    SyncLocalRange(rt, 0u, rt.edram_layout.tile_count, op, cmd, transient_pool);
  }
  if (will_write) {
    MarkTilesWritten(rt, writes_stencil);
  }
}

void RenderTargetManager::SkipOverwrittenTiles(RenderTarget& rt,
                                               const GuestRect2D& overwrite_rect,
                                               VkCommandBuffer cmd) {
  const EdramSurfaceLayout& layout = rt.edram_layout;
  const uint32_t tw = layout.tile_width_guest_px;
  const uint32_t th = layout.tile_height_guest_px;
  if (!tw || !th || !layout.pitch_tiles) {
    return;
  }
  const int32_t x1 = std::max(overwrite_rect.x1, 0);
  const int32_t y1 = std::max(overwrite_rect.y1, 0);
  const int32_t x2 = std::min(overwrite_rect.x2, int32_t(rt.guest_width));
  const int32_t y2 = std::min(overwrite_rect.y2, int32_t(rt.guest_height));
  if (x2 <= x1 || y2 <= y1) {
    return;
  }
  // Only tiles entirely inside the rectangle (and inside the surface).
  const uint32_t tx1 = (uint32_t(x1) + tw - 1u) / tw;
  const uint32_t ty1 = (uint32_t(y1) + th - 1u) / th;
  const uint32_t tx2 = std::min(uint32_t(x2) / tw, layout.pitch_tiles);
  const uint32_t ty2 = std::min(uint32_t(y2) / th, layout.tile_rows);
  if (tx1 >= tx2 || ty1 >= ty2) {
    return;
  }
  const bool poison = (opt_ & kEdramOptPoisonSkipped) != 0;
  std::vector<GuestRect2D>& poison_rects = transfer_rects_;
  poison_rects.clear();
  const uint32_t base = layout.base_tiles;
  const uint32_t pitch = layout.pitch_tiles;
  const uint32_t count = layout.tile_count;
  RenderTarget* last_writer = nullptr;
  bool last_reinterpret = false;
  for (uint32_t ty = ty1; ty < ty2; ++ty) {
    for (uint32_t tx = tx1; tx < tx2; ++tx) {
      const uint32_t local_t = ty * pitch + tx;
      if (local_t >= count) {
        break;
      }
      const uint32_t g = (base + local_t) & kTileMask;
      const EdramTileOwner owner = edram_tiles_[g];
      if (!owner.writer || owner.writer == &rt || owner.write_seq <= rt.synced_tile_seq[g]) {
        continue;
      }
      if (owner.writer != last_writer) {
        last_writer = owner.writer;
        last_reinterpret = ClassifyAlias(owner.writer->key, owner.writer->edram_layout, rt.key,
                                         layout) == AliasCategory::kSameLayoutColorFormat;
        if (last_reinterpret) {
          AliasPairStats& stats = alias_pairs_[AliasPairKey{owner.writer->key, rt.key}];
          if (stats.count == 0 && stats.overwrite_skips == 0) {
            stats.category = AliasCategory::kSameLayoutColorFormat;
            stats.handled = true;
            stats.first_op = AliasOp::kDrawPossibleOverwrite;
          }
          if (stats.overwrite_skips++ == 0) {
            REXLOG_INFO("RenderTargetManager: EDRAM alias [{}] transfer skipped, the destination "
                        "draw overwrites the tiles: {} -> {}",
                        AliasCategoryName(AliasCategory::kSameLayoutColorFormat),
                        FormatSurfaceDesc(owner.writer->key, owner.writer->edram_layout),
                        FormatSurfaceDesc(rt.key, layout));
          }
        }
      }
      if (!last_reinterpret) {
        continue;
      }
      rt.synced_tile_seq[g] = owner.write_seq;
      ++overwrite_skipped_tiles_;
      ++alias_pairs_[AliasPairKey{owner.writer->key, rt.key}].overwrite_skipped_tiles;
      if (poison) {
        const int32_t px1 = int32_t(tx * tw);
        const int32_t py1 = int32_t(ty * th);
        if (!poison_rects.empty() && poison_rects.back().y1 == py1 &&
            poison_rects.back().x2 == px1) {
          poison_rects.back().x2 = px1 + int32_t(tw);
        } else {
          poison_rects.push_back({px1, py1, px1 + int32_t(tw), py1 + int32_t(th)});
        }
      }
    }
  }
  if (poison && !poison_rects.empty()) {
    PoisonRects(rt, poison_rects, cmd);
  }
}

void RenderTargetManager::PoisonRects(RenderTarget& rt, const std::vector<GuestRect2D>& rects,
                                      VkCommandBuffer cmd) {
  const auto& dfn = vulkan_device_->functions();
  std::vector<VkClearRect> clear_rects;
  clear_rects.reserve(rects.size());
  for (const GuestRect2D& r : rects) {
    const HostRect2D hr = ScaleGuestRectToRenderTarget(rt, r.x1, r.y1, r.x2, r.y2);
    if (hr.width && hr.height) {
      clear_rects.push_back({{{hr.x, hr.y}, {hr.width, hr.height}}, 0, 1});
    }
  }
  if (clear_rects.empty()) {
    return;
  }
  TransitionToAttachment(rt, cmd);
  VkRenderingAttachmentInfo color_att{};
  color_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
  color_att.imageView = rt.view;
  color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  color_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
  color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  VkRenderingInfo info{};
  info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
  info.renderArea = {{0, 0}, {rt.width, rt.height}};
  info.layerCount = 1;
  info.colorAttachmentCount = 1;
  info.pColorAttachments = &color_att;
  dfn.vkCmdBeginRendering(cmd, &info);
  VkClearAttachment clear{};
  clear.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  clear.colorAttachment = 0;
  // Bright magenta (also after tonemapping a float target).
  clear.clearValue.color.float32[0] = 16.0f;
  clear.clearValue.color.float32[1] = 0.0f;
  clear.clearValue.color.float32[2] = 16.0f;
  clear.clearValue.color.float32[3] = 1.0f;
  dfn.vkCmdClearAttachments(cmd, 1, &clear, uint32_t(clear_rects.size()), clear_rects.data());
  dfn.vkCmdEndRendering(cmd);
  InsertAttachmentWriteBarrier(rt, cmd);
}

void RenderTargetManager::MarkTilesWritten(RenderTarget& rt, bool writes_stencil,
                                           const GuestRect2D* rect) {
  if (rect) {
    uint32_t tx1 = 0, ty1 = 0, tx2 = 0, ty2 = 0;
    if (!ComputeRectTileBounds(rt, rect->x1, rect->y1, rect->x2, rect->y2, tx1, ty1, tx2, ty2)) {
      return;
    }
    const uint64_t seq = ++write_seq_counter_;
    rt.write_seq = seq;
    if (writes_stencil) {
      rt.stencil_ever_written = true;
    }
    const uint32_t base = rt.edram_layout.base_tiles;
    const uint32_t pitch = rt.edram_layout.pitch_tiles;
    const uint32_t count = rt.edram_layout.tile_count;
    for (uint32_t ty = ty1; ty < ty2; ++ty) {
      for (uint32_t tx = tx1; tx < tx2; ++tx) {
        const uint32_t local_t = ty * pitch + tx;
        if (local_t >= count) {
          break;
        }
        const uint32_t t = (base + local_t) & kTileMask;
        edram_tiles_[t] = {&rt, seq};
        rt.synced_tile_seq[t] = seq;
      }
    }
    return;
  }
  const uint64_t seq = ++write_seq_counter_;
  rt.write_seq = seq;
  if (writes_stencil) {
    rt.stencil_ever_written = true;
  }
  const uint32_t base = rt.edram_layout.base_tiles;
  const uint32_t count = rt.edram_layout.tile_count;
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t t = (base + i) & kTileMask;
    edram_tiles_[t] = {&rt, seq};
    rt.synced_tile_seq[t] = seq;
  }
}

void RenderTargetManager::PrepareForClear(RenderTarget& rt, int32_t gx1, int32_t gy1, int32_t gx2,
                                          int32_t gy2, bool clear_depth, bool clear_stencil,
                                          bool stencil_nonzero, VkCommandBuffer cmd,
                                          VkDescriptorPool transient_pool) {
  const bool full_rect =
      gx1 <= 0 && gy1 <= 0 && gx2 >= int32_t(rt.guest_width) && gy2 >= int32_t(rt.guest_height);
  if (!NeedsPartialClearSync(rt, gx1, gy1, gx2, gy2, clear_depth, clear_stencil)) {
    if (NeedsSync(rt)) {
      ++alias_clear_overwrites_;
    }
    if (full_rect) {
      if (rt.key.is_depth && clear_stencil && !stencil_nonzero) {
        rt.stencil_ever_written = false;
      }
      MarkTilesWritten(rt, rt.key.is_depth && clear_stencil && stencil_nonzero);
      return;
    }
  } else {
    // Sync surrounding / preserved pixels in `rt` before ClearAttachments overwrites the rect.
    SyncLocalRange(rt, 0u, rt.edram_layout.tile_count, AliasOp::kClearPartial, cmd, transient_pool);
  }

  uint32_t tx1 = 0, ty1 = 0, tx2 = 0, ty2 = 0;
  if (!ComputeRectTileBounds(rt, gx1, gy1, gx2, gy2, tx1, ty1, tx2, ty2)) {
    return;
  }
  const uint64_t seq = ++write_seq_counter_;
  rt.write_seq = seq;
  if (rt.key.is_depth && clear_stencil && stencil_nonzero) {
    rt.stencil_ever_written = true;
  }
  const uint32_t base = rt.edram_layout.base_tiles;
  const uint32_t pitch = rt.edram_layout.pitch_tiles;
  const uint32_t count = rt.edram_layout.tile_count;
  for (uint32_t ty = ty1; ty < ty2; ++ty) {
    for (uint32_t tx = tx1; tx < tx2; ++tx) {
      const uint32_t local_t = ty * pitch + tx;
      if (local_t < count) {
        const uint32_t t = (base + local_t) & kTileMask;
        edram_tiles_[t] = {&rt, seq};
        rt.synced_tile_seq[t] = seq;
      }
    }
  }
}

void RenderTargetManager::PrepareForResolve(RenderTarget& src_rt, int32_t gx1, int32_t gy1,
                                            int32_t gx2, int32_t gy2, VkCommandBuffer cmd,
                                            VkDescriptorPool transient_pool,
                                            RenderTarget*& direct_1x_color_alias_out) {
  direct_1x_color_alias_out = nullptr;
  uint32_t tx1 = 0, ty1 = 0, tx2 = 0, ty2 = 0;
  if (!ComputeRectTileBounds(src_rt, gx1, gy1, gx2, gy2, tx1, ty1, tx2, ty2)) {
    return;
  }

  if (!src_rt.key.is_depth && src_rt.samples != VK_SAMPLE_COUNT_1_BIT &&
      REXCVAR_GET(ssx_native_edram_transfers)) {
    const uint32_t base = src_rt.edram_layout.base_tiles;
    const uint32_t pitch = src_rt.edram_layout.pitch_tiles;
    const uint32_t count = src_rt.edram_layout.tile_count;
    RenderTarget* candidate = nullptr;
    bool uniform_alias = true;
    uint32_t tile_hits = 0;
    for (uint32_t ty = ty1; ty < ty2 && uniform_alias; ++ty) {
      for (uint32_t tx = tx1; tx < tx2; ++tx) {
        const uint32_t local_t = ty * pitch + tx;
        if (local_t >= count) {
          continue;
        }
        const uint32_t t = (base + local_t) & kTileMask;
        const EdramTileOwner& own = edram_tiles_[t];
        if (!own.writer || own.writer == &src_rt || own.write_seq <= src_rt.synced_tile_seq[t]) {
          uniform_alias = false;
          break;
        }
        if (!candidate) {
          candidate = own.writer;
        } else if (own.writer != candidate) {
          uniform_alias = false;
          break;
        }
        ++tile_hits;
      }
    }
    if (uniform_alias && candidate != nullptr &&
        candidate->scale_x == src_rt.scale_x && candidate->scale_y == src_rt.scale_y &&
        ClassifyAlias(candidate->key, candidate->edram_layout, src_rt.key, src_rt.edram_layout) ==
            AliasCategory::kColor1xToMsaa &&
        candidate->format == src_rt.format &&
        candidate->edram_layout.base_tiles == src_rt.edram_layout.base_tiles &&
        candidate->write_seq > src_rt.write_seq) {
      RecordAliasObservation(*candidate, src_rt, AliasCategory::kColor1xToMsaa, true,
                             AliasOp::kResolve, tile_hits);
      direct_1x_color_alias_out = candidate;
      return;
    }
  }

  SyncGuestRect(src_rt, gx1, gy1, gx2, gy2, AliasOp::kResolve, cmd, transient_pool);
}

void RenderTargetManager::TransitionLayout(RenderTarget& rt, VkImageLayout target,
                                           VkCommandBuffer cmd) {
  if (rt.layout == target) {
    return;
  }
  const auto& dfn = vulkan_device_->functions();
  VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
  VkAccessFlags src_access = 0;
  StageAndAccessForLayout(rt.layout, rt.key.is_depth != 0, src_stage, src_access);
  VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
  VkAccessFlags dst_access = 0;
  StageAndAccessForLayout(target, rt.key.is_depth != 0, dst_stage, dst_access);

  VkImageMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  barrier.srcAccessMask = src_access;
  barrier.dstAccessMask = dst_access;
  barrier.oldLayout = rt.layout;
  barrier.newLayout = target;
  barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.image = rt.image;
  barrier.subresourceRange = rex::ui::vulkan::util::InitializeSubresourceRange(rt.aspect);
  dfn.vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
  rt.layout = target;
}

void RenderTargetManager::InsertAttachmentWriteBarrier(RenderTarget& rt, VkCommandBuffer cmd) {
  const auto& dfn = vulkan_device_->functions();
  VkImageMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  barrier.oldLayout = rt.layout;
  barrier.newLayout = rt.layout;
  barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.image = rt.image;
  barrier.subresourceRange = rex::ui::vulkan::util::InitializeSubresourceRange(rt.aspect);
  VkPipelineStageFlags src_stage;
  VkPipelineStageFlags dst_stage;
  if (rt.key.is_depth) {
    src_stage =
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    dst_stage = src_stage;
    barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask =
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  } else {
    src_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dst_stage = src_stage;
    barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask =
        VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  }
  dfn.vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

void RenderTargetManager::TransitionToAttachment(RenderTarget& rt, VkCommandBuffer cmd) {
  const VkImageLayout target = rt.key.is_depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                                               : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  TransitionLayout(rt, target, cmd);
}

void RenderTargetManager::TransitionToTransferSrc(RenderTarget& rt, VkCommandBuffer cmd) {
  TransitionLayout(rt, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cmd);
}

void RenderTargetManager::TransitionToShaderRead(RenderTarget& rt, VkCommandBuffer cmd) {
  TransitionLayout(rt, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, cmd);
}

void RenderTargetManager::TransitionToDepthStencilReadOnly(RenderTarget& rt, VkCommandBuffer cmd) {
  TransitionLayout(rt, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, cmd);
}

void RenderTargetManager::LogSummary() const {
  REXLOG_INFO("RenderTargetManager: {} host render targets (resolution_scale={}x)",
              targets_.size(), resolution_scale_);
  for (const auto& [key, rt] : targets_) {
    if (rt->scale_x > 1u || rt->scale_y > 1u) {
      REXLOG_INFO("  {} -> host {}x{} ({}x{})", FormatSurfaceDesc(key, rt->edram_layout),
                  rt->width, rt->height, rt->scale_x, rt->scale_y);
    } else {
      REXLOG_INFO("  {}", FormatSurfaceDesc(key, rt->edram_layout));
    }
  }
}

void RenderTargetManager::LogAliasSummary() const {
  REXLOG_INFO(
      "  edram alias transfers={} tiles={} unhandled_warnings={} clear_overwrites={} "
      "overwrite_skipped_tiles={} scissor_limited_syncs={} distinct_pairs={}",
      alias_transfers_, transfer_tiles_, alias_unhandled_warnings_, alias_clear_overwrites_,
      overwrite_skipped_tiles_, scissor_limited_syncs_, alias_pairs_.size());
  if (alias_pairs_.empty()) {
    return;
  }
  std::vector<std::pair<AliasPairKey, AliasPairStats>> sorted(alias_pairs_.begin(),
                                                              alias_pairs_.end());
  std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
    if (a.second.count != b.second.count) {
      return a.second.count > b.second.count;
    }
    return std::memcmp(&a.first, &b.first, sizeof(a.first)) < 0;
  });
  for (const auto& [k, s] : sorted) {
    const EdramSurfaceLayout src_l = ComputeEdramLayout(k.src);
    const EdramSurfaceLayout dst_l = ComputeEdramLayout(k.dst);
    REXLOG_INFO("    [{}x] {} {} ({}, {}t){}: {} -> {}", s.count,
                s.handled ? "HANDLED" : "UNHANDLED", AliasCategoryName(s.category),
                AliasOpName(s.first_op), s.overlap_tiles,
                s.overwrite_skips ? fmt::format(" overwrite-skipped {}x ({} tiles)",
                                                s.overwrite_skips, s.overwrite_skipped_tiles)
                                  : std::string(),
                FormatSurfaceDesc(k.src, src_l), FormatSurfaceDesc(k.dst, dst_l));
  }
}

}  // namespace ssx::native
