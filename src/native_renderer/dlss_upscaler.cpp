// ssx - NVIDIA DLSS Super Resolution backend using NGX Vulkan.

#include "native_renderer/dlss_upscaler.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <string>
#include <vector>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <nvsdk_ngx.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_vk.h>

#include <rex/logging.h>
#include <rex/ui/vulkan/instance.h>
#include <rex/ui/vulkan/util.h>

namespace ssx::native {

namespace {

constexpr const char* kSsxNgxProjectId = "7c3e9a14-5b28-4d61-9f0a-2e8b41c7d305";
constexpr const char* kSsxNgxEngineVersion = "1.0";

std::string ToLowerAscii(std::string s) {
  for (char& c : s) {
    c = char(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

void NVSDK_CONV NgxLogCallback(const char* message, NVSDK_NGX_Logging_Level logging_level,
                               NVSDK_NGX_Feature /*source_component*/) {
  if (!message || !message[0]) {
    return;
  }
  if (logging_level == NVSDK_NGX_LOGGING_LEVEL_VERBOSE) {
    REXLOG_DEBUG("NGX: {}", message);
  } else {
    REXLOG_INFO("NGX: {}", message);
  }
}

std::wstring GetExecutableDir() {
  std::wstring buf(MAX_PATH, L'\0');
  for (;;) {
    const DWORD len = GetModuleFileNameW(nullptr, buf.data(), DWORD(buf.size()));
    if (len == 0) {
      return L".";
    }
    if (len < buf.size() - 1) {
      buf.resize(len);
      break;
    }
    buf.resize(buf.size() * 2u);
  }
  std::error_code ec;
  const std::filesystem::path dir = std::filesystem::path(buf).parent_path();
  return dir.empty() ? std::wstring(L".") : dir.wstring();
}

std::wstring GetNgxAppDataPath() {
  std::error_code ec;
  std::filesystem::path p = std::filesystem::temp_directory_path(ec) / L"ssx_ngx";
  std::filesystem::create_directories(p, ec);
  if (ec) {
    return std::wstring(L".");
  }
  return p.wstring();
}

struct DiscoveryContext {
  std::wstring exe_dir;
  std::wstring app_data_path;
  const wchar_t* path_list[1] = {};
  NVSDK_NGX_FeatureCommonInfo common_info{};
  NVSDK_NGX_FeatureDiscoveryInfo discovery{};
};

void PopulateDiscoveryContext(DiscoveryContext& ctx) {
  ctx.exe_dir = GetExecutableDir();
  ctx.app_data_path = GetNgxAppDataPath();
  ctx.path_list[0] = ctx.exe_dir.c_str();

  ctx.common_info.PathListInfo.Path = ctx.path_list;
  ctx.common_info.PathListInfo.Length = 1;
  ctx.common_info.LoggingInfo.LoggingCallback = &NgxLogCallback;
  ctx.common_info.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_OFF;
  ctx.common_info.LoggingInfo.DisableOtherLoggingSinks = true;

  ctx.discovery.SDKVersion = NVSDK_NGX_Version_API;
  ctx.discovery.FeatureID = NVSDK_NGX_Feature_SuperSampling;
  ctx.discovery.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
  ctx.discovery.Identifier.v.ProjectDesc.ProjectId = kSsxNgxProjectId;
  ctx.discovery.Identifier.v.ProjectDesc.EngineType = NVSDK_NGX_ENGINE_TYPE_CUSTOM;
  ctx.discovery.Identifier.v.ProjectDesc.EngineVersion = kSsxNgxEngineVersion;
  ctx.discovery.ApplicationDataPath = ctx.app_data_path.c_str();
  ctx.discovery.FeatureInfo = &ctx.common_info;
}

bool IsDepthFormat(VkFormat fmt) noexcept {
  switch (fmt) {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
      return true;
    default:
      return false;
  }
}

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
    case VK_IMAGE_LAYOUT_GENERAL:
      stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      break;
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
      stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
      access = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
      break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
      stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
      access = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
      break;
    default:
      stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
      access = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
      break;
  }
}

NVSDK_NGX_PerfQuality_Value MapRatioToQuality(VkExtent2D in_ext, VkExtent2D out_ext,
                                              const char*& mode_name_out) noexcept {
  const double ratio = double(in_ext.width) / double(std::max(out_ext.width, 1u));
  if (ratio >= 0.99) {
    mode_name_out = "DLAA";
    return NVSDK_NGX_PerfQuality_Value_DLAA;
  }
  if (ratio >= 0.62) {
    mode_name_out = "Quality";
    return NVSDK_NGX_PerfQuality_Value_MaxQuality;
  }
  if (ratio >= 0.54) {
    mode_name_out = "Balanced";
    return NVSDK_NGX_PerfQuality_Value_Balanced;
  }
  if (ratio >= 0.42) {
    mode_name_out = "Performance";
    return NVSDK_NGX_PerfQuality_Value_MaxPerf;
  }
  mode_name_out = "UltraPerformance";
  return NVSDK_NGX_PerfQuality_Value_UltraPerformance;
}

const char* RenderPresetParamForQuality(NVSDK_NGX_PerfQuality_Value q) noexcept {
  switch (q) {
    case NVSDK_NGX_PerfQuality_Value_DLAA:
      return NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA;
    case NVSDK_NGX_PerfQuality_Value_MaxQuality:
      return NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality;
    case NVSDK_NGX_PerfQuality_Value_Balanced:
      return NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced;
    case NVSDK_NGX_PerfQuality_Value_MaxPerf:
      return NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance;
    case NVSDK_NGX_PerfQuality_Value_UltraPerformance:
      return NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance;
    default:
      return NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced;
  }
}

NVSDK_NGX_DLSS_Hint_Render_Preset ParsePresetCvar(const std::string& raw,
                                                  const char*& name_out) {
  const std::string v = ToLowerAscii(raw);
  if (v.empty() || v == "default") {
    name_out = "default";
    return NVSDK_NGX_DLSS_Hint_Render_Preset_Default;
  }
  if (v == "j") {
    name_out = "J";
    return NVSDK_NGX_DLSS_Hint_Render_Preset_J;
  }
  if (v == "k") {
    name_out = "K";
    return NVSDK_NGX_DLSS_Hint_Render_Preset_K;
  }
  if (v == "l") {
    name_out = "L";
    return NVSDK_NGX_DLSS_Hint_Render_Preset_L;
  }
  if (v == "m") {
    name_out = "M";
    return NVSDK_NGX_DLSS_Hint_Render_Preset_M;
  }
  REXLOG_WARN("DlssUpscaler: unknown --ssx_native_dlss_preset='{}', using 'default'", raw);
  name_out = "default";
  return NVSDK_NGX_DLSS_Hint_Render_Preset_Default;
}

class DlssUpscaler final : public Upscaler {
 public:
  const char* Name() const noexcept override { return "dlss"; }
  // Once CreateFeature failed (latched per extent pair) every frame goes to the bilinear
  // fallback, so stop jittering and biasing the scene.
  bool WantsTemporalInputs() const noexcept override { return failed_in_.width == 0; }
  bool Initialize(const rex::ui::vulkan::VulkanDevice* vulkan_device) override;
  void Shutdown() override;
  bool Execute(UpscaleInputs& inputs) override;

 private:
  bool EnsureFeature(VkCommandBuffer cmd, VkExtent2D in_ext, VkExtent2D out_ext,
                     bool depth_inverted, bool& created_out);
  bool FallbackToBilinear(UpscaleInputs& inputs, const char* reason);

  const rex::ui::vulkan::VulkanDevice* vulkan_device_ = nullptr;
  PFN_vkDeviceWaitIdle vk_device_wait_idle_ = nullptr;
  NVSDK_NGX_Parameter* params_ = nullptr;
  NVSDK_NGX_Handle* handle_ = nullptr;
  bool ngx_initialized_ = false;
  VkExtent2D feature_in_{0, 0};
  VkExtent2D feature_out_{0, 0};
  bool feature_depth_inverted_ = false;
  // Extents/depth polarity of the last failed CreateFeature, so a failure is not retried every frame.
  VkExtent2D failed_in_{0, 0};
  VkExtent2D failed_out_{0, 0};
  bool failed_depth_inverted_ = false;
  NVSDK_NGX_DLSS_Hint_Render_Preset preset_enum_ = NVSDK_NGX_DLSS_Hint_Render_Preset_Default;
  const char* preset_name_ = "default";
  BilinearUpscaler fallback_bilinear_;
  bool logged_eval_fallback_ = false;
};

bool DlssUpscaler::Initialize(const rex::ui::vulkan::VulkanDevice* vulkan_device) {
  Shutdown();
  if (!vulkan_device || !vulkan_device->vulkan_instance()) {
    return false;
  }
  vulkan_device_ = vulkan_device;

  DiscoveryContext ctx;
  PopulateDiscoveryContext(ctx);
  const auto& ifn = vulkan_device_->vulkan_instance()->functions();

  NVSDK_NGX_Result res = NVSDK_NGX_VULKAN_Init_with_ProjectID(
      kSsxNgxProjectId, NVSDK_NGX_ENGINE_TYPE_CUSTOM, kSsxNgxEngineVersion,
      ctx.app_data_path.c_str(), vulkan_device_->vulkan_instance()->instance(),
      vulkan_device_->physical_device(), vulkan_device_->device(), ifn.vkGetInstanceProcAddr,
      ifn.vkGetDeviceProcAddr, &ctx.common_info, NVSDK_NGX_Version_API);
  if (NVSDK_NGX_FAILED(res)) {
    REXLOG_WARN("DlssUpscaler: NGX initialization failed (0x{:08X}); falling back to bilinear",
                uint32_t(res));
    vulkan_device_ = nullptr;
    return false;
  }
  ngx_initialized_ = true;

  NVSDK_NGX_Parameter* cap_params = nullptr;
  res = NVSDK_NGX_VULKAN_GetCapabilityParameters(&cap_params);
  if (NVSDK_NGX_FAILED(res) || !cap_params) {
    REXLOG_WARN("DlssUpscaler: capability query failed (0x{:08X}); falling back to bilinear",
                uint32_t(res));
    if (cap_params) {
      NVSDK_NGX_VULKAN_DestroyParameters(cap_params);
    }
    Shutdown();
    return false;
  }

  int needs_driver_update = 0;
  unsigned int min_driver_major = 0;
  unsigned int min_driver_minor = 0;
  NVSDK_NGX_Parameter_GetI(cap_params, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver,
                           &needs_driver_update);
  NVSDK_NGX_Parameter_GetUI(cap_params, NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMajor,
                            &min_driver_major);
  NVSDK_NGX_Parameter_GetUI(cap_params, NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMinor,
                            &min_driver_minor);

  int ss_available = 0;
  const NVSDK_NGX_Result avail_res = NVSDK_NGX_Parameter_GetI(
      cap_params, NVSDK_NGX_Parameter_SuperSampling_Available, &ss_available);
  int feat_init_res = 0;
  NVSDK_NGX_Parameter_GetI(cap_params, NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult,
                           &feat_init_res);
  NVSDK_NGX_VULKAN_DestroyParameters(cap_params);

  if (needs_driver_update) {
    REXLOG_WARN(
        "DlssUpscaler: NVIDIA driver update required for DLSS (min {}.{}, available={}, "
        "feature_init=0x{:08X}); falling back to bilinear",
        min_driver_major, min_driver_minor, ss_available, uint32_t(feat_init_res));
    Shutdown();
    return false;
  }
  if (NVSDK_NGX_FAILED(avail_res) || ss_available == 0) {
    const std::filesystem::path dll_path = std::filesystem::path(ctx.exe_dir) / "nvngx_dlss.dll";
    std::error_code ec;
    const bool dll_exists = std::filesystem::exists(dll_path, ec);
    REXLOG_WARN(
        "DlssUpscaler: DLSS unavailable (available={}, feature_init=0x{:08X}, "
        "nvngx_dlss.dll_present={}); falling back to bilinear",
        ss_available, uint32_t(feat_init_res), dll_exists);
    Shutdown();
    return false;
  }

  res = NVSDK_NGX_VULKAN_AllocateParameters(&params_);
  if (NVSDK_NGX_FAILED(res) || !params_) {
    REXLOG_WARN(
        "DlssUpscaler: parameter allocation failed (0x{:08X}); falling back to bilinear",
        uint32_t(res));
    Shutdown();
    return false;
  }

  vk_device_wait_idle_ = reinterpret_cast<PFN_vkDeviceWaitIdle>(
      ifn.vkGetDeviceProcAddr(vulkan_device_->device(), "vkDeviceWaitIdle"));
  fallback_bilinear_.Initialize(vulkan_device_);
  preset_enum_ = ParsePresetCvar(REXCVAR_GET(ssx_native_dlss_preset), preset_name_);
  REXLOG_INFO("DlssUpscaler: NGX initialized (preset={})", preset_name_);
  return true;
}

void DlssUpscaler::Shutdown() {
  if (handle_) {
    NVSDK_NGX_VULKAN_ReleaseFeature(handle_);
    handle_ = nullptr;
  }
  if (params_) {
    NVSDK_NGX_VULKAN_DestroyParameters(params_);
    params_ = nullptr;
  }
  if (ngx_initialized_ && vulkan_device_) {
    NVSDK_NGX_VULKAN_Shutdown1(vulkan_device_->device());
    ngx_initialized_ = false;
  }
  fallback_bilinear_.Shutdown();
  feature_in_ = {0, 0};
  feature_out_ = {0, 0};
  feature_depth_inverted_ = false;
  failed_in_ = {0, 0};
  failed_out_ = {0, 0};
  failed_depth_inverted_ = false;
  vk_device_wait_idle_ = nullptr;
  vulkan_device_ = nullptr;
  logged_eval_fallback_ = false;
}

bool DlssUpscaler::EnsureFeature(VkCommandBuffer cmd, VkExtent2D in_ext, VkExtent2D out_ext,
                                 bool depth_inverted, bool& created_out) {
  created_out = false;
  if (handle_ && feature_in_.width == in_ext.width && feature_in_.height == in_ext.height &&
      feature_out_.width == out_ext.width && feature_out_.height == out_ext.height &&
      feature_depth_inverted_ == depth_inverted) {
    return true;
  }
  if (failed_in_.width == in_ext.width && failed_in_.height == in_ext.height &&
      failed_out_.width == out_ext.width && failed_out_.height == out_ext.height &&
      failed_depth_inverted_ == depth_inverted) {
    return false;
  }
  if (handle_) {
    if (vk_device_wait_idle_) {
      size_t total_queues = 0;
      for (const auto& family : vulkan_device_->queue_families()) {
        total_queues += family.queues.size();
      }
      std::vector<rex::ui::vulkan::VulkanDevice::Queue::Acquisition> queue_locks;
      queue_locks.reserve(total_queues);
      for (const auto& family : vulkan_device_->queue_families()) {
        for (const auto& q : family.queues) {
          if (q) {
            queue_locks.emplace_back(*q);
          }
        }
      }
      vk_device_wait_idle_(vulkan_device_->device());
    }
    NVSDK_NGX_VULKAN_ReleaseFeature(handle_);
    handle_ = nullptr;
  }

  const char* mode_name = "Unknown";
  const NVSDK_NGX_PerfQuality_Value quality = MapRatioToQuality(in_ext, out_ext, mode_name);
  if (preset_enum_ != NVSDK_NGX_DLSS_Hint_Render_Preset_Default) {
    NVSDK_NGX_Parameter_SetUI(params_, RenderPresetParamForQuality(quality),
                              static_cast<unsigned int>(preset_enum_));
  }

  NVSDK_NGX_DLSS_Create_Params create_params{};
  create_params.Feature.InWidth = in_ext.width;
  create_params.Feature.InHeight = in_ext.height;
  create_params.Feature.InTargetWidth = out_ext.width;
  create_params.Feature.InTargetHeight = out_ext.height;
  create_params.Feature.InPerfQualityValue = quality;
  create_params.InFeatureCreateFlags =
      NVSDK_NGX_DLSS_Feature_Flags_MVLowRes |
      (depth_inverted ? NVSDK_NGX_DLSS_Feature_Flags_DepthInverted : 0);
  create_params.InEnableOutputSubrects = false;

  const NVSDK_NGX_Result res = NGX_VULKAN_CREATE_DLSS_EXT1(
      vulkan_device_->device(), cmd, 1, 1, &handle_, params_, &create_params);
  if (NVSDK_NGX_FAILED(res) || !handle_) {
    if (!logged_eval_fallback_) {
      logged_eval_fallback_ = true;
      REXLOG_WARN("DlssUpscaler: CreateFeature failed for {}x{} -> {}x{} (0x{:08X}); using bilinear",
                  in_ext.width, in_ext.height, out_ext.width, out_ext.height, uint32_t(res));
    }
    handle_ = nullptr;
    feature_in_ = {0, 0};
    feature_out_ = {0, 0};
    feature_depth_inverted_ = false;
    failed_in_ = in_ext;
    failed_out_ = out_ext;
    failed_depth_inverted_ = depth_inverted;
    return false;
  }

  failed_in_ = {0, 0};
  failed_out_ = {0, 0};
  failed_depth_inverted_ = false;
  feature_in_ = in_ext;
  feature_out_ = out_ext;
  feature_depth_inverted_ = depth_inverted;
  created_out = true;
  REXLOG_INFO(
      "DlssUpscaler: created feature {}x{} -> {}x{} (mode={}, preset={}, depth_inverted={})",
      in_ext.width, in_ext.height, out_ext.width, out_ext.height, mode_name, preset_name_,
      depth_inverted);
  return true;
}

bool DlssUpscaler::FallbackToBilinear(UpscaleInputs& inputs, const char* reason) {
  if (!logged_eval_fallback_) {
    logged_eval_fallback_ = true;
    REXLOG_WARN("DlssUpscaler: {} — using bilinear fallback", reason);
  }
  return fallback_bilinear_.Execute(inputs);
}

bool DlssUpscaler::Execute(UpscaleInputs& inputs) {
  if (!vulkan_device_ || !ngx_initialized_ || inputs.cmd == VK_NULL_HANDLE ||
      inputs.color_in == VK_NULL_HANDLE || inputs.color_in_view == VK_NULL_HANDLE ||
      inputs.color_out == VK_NULL_HANDLE || inputs.color_out_view == VK_NULL_HANDLE ||
      inputs.input_extent.width == 0 || inputs.input_extent.height == 0 ||
      inputs.output_extent.width == 0 || inputs.output_extent.height == 0) {
    return false;
  }

  if (inputs.depth_in == VK_NULL_HANDLE || inputs.depth_in_view == VK_NULL_HANDLE ||
      inputs.motion_vectors == VK_NULL_HANDLE || inputs.motion_vectors_view == VK_NULL_HANDLE) {
    return FallbackToBilinear(inputs, "missing depth or motion vectors");
  }

  bool feature_created = false;
  if (!EnsureFeature(inputs.cmd, inputs.input_extent, inputs.output_extent, inputs.depth_inverted,
                     feature_created)) {
    return fallback_bilinear_.Execute(inputs);
  }

  const auto& dfn = vulkan_device_->functions();
  const VkImageAspectFlags depth_aspect =
      IsDepthFormat(inputs.depth_in_format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;

  VkImageMemoryBarrier pre_barriers[4]{};
  uint32_t pre_count = 0;
  VkPipelineStageFlags pre_src_stages = 0;

  auto push_barrier = [&](VkImage img, VkImageAspectFlags aspect, VkImageLayout old_layout,
                          VkImageLayout new_layout, VkAccessFlags dst_access) {
    if (old_layout == new_layout) {
      return;
    }
    VkPipelineStageFlags src_stage = 0;
    VkAccessFlags src_access = 0;
    StageAndAccessForOldLayout(old_layout, src_stage, src_access);
    pre_src_stages |= src_stage;
    VkImageMemoryBarrier& b = pre_barriers[pre_count++];
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.oldLayout = old_layout;
    b.newLayout = new_layout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = rex::ui::vulkan::util::InitializeSubresourceRange(aspect);
  };

  push_barrier(inputs.color_in, VK_IMAGE_ASPECT_COLOR_BIT, inputs.color_in_layout,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT);
  push_barrier(inputs.depth_in, depth_aspect, inputs.depth_in_layout,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT);
  push_barrier(inputs.motion_vectors, VK_IMAGE_ASPECT_COLOR_BIT, inputs.motion_vectors_layout,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT);
  push_barrier(inputs.color_out, VK_IMAGE_ASPECT_COLOR_BIT, inputs.color_out_layout,
               VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

  if (pre_count > 0) {
    if (pre_src_stages == 0) {
      pre_src_stages = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    }
    dfn.vkCmdPipelineBarrier(inputs.cmd, pre_src_stages, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             0, nullptr, 0, nullptr, pre_count, pre_barriers);
  }

  NVSDK_NGX_Resource_VK color_res = NVSDK_NGX_Create_ImageView_Resource_VK(
      inputs.color_in_view, inputs.color_in,
      rex::ui::vulkan::util::InitializeSubresourceRange(VK_IMAGE_ASPECT_COLOR_BIT),
      inputs.color_in_format, inputs.input_extent.width, inputs.input_extent.height, false);
  NVSDK_NGX_Resource_VK depth_res = NVSDK_NGX_Create_ImageView_Resource_VK(
      inputs.depth_in_view, inputs.depth_in,
      rex::ui::vulkan::util::InitializeSubresourceRange(depth_aspect), inputs.depth_in_format,
      inputs.input_extent.width, inputs.input_extent.height, false);
  NVSDK_NGX_Resource_VK mv_res = NVSDK_NGX_Create_ImageView_Resource_VK(
      inputs.motion_vectors_view, inputs.motion_vectors,
      rex::ui::vulkan::util::InitializeSubresourceRange(VK_IMAGE_ASPECT_COLOR_BIT),
      inputs.motion_vectors_format, inputs.input_extent.width, inputs.input_extent.height, false);
  NVSDK_NGX_Resource_VK out_res = NVSDK_NGX_Create_ImageView_Resource_VK(
      inputs.color_out_view, inputs.color_out,
      rex::ui::vulkan::util::InitializeSubresourceRange(VK_IMAGE_ASPECT_COLOR_BIT),
      inputs.color_out_format, inputs.output_extent.width, inputs.output_extent.height, true);

  NVSDK_NGX_VK_DLSS_Eval_Params eval{};
  eval.Feature.pInColor = &color_res;
  eval.Feature.pInOutput = &out_res;
  eval.Feature.InSharpness = 0.0f;
  eval.pInDepth = &depth_res;
  eval.pInMotionVectors = &mv_res;
  eval.InJitterOffsetX = inputs.jitter_x;
  eval.InJitterOffsetY = inputs.jitter_y;
  eval.InRenderSubrectDimensions = {inputs.input_extent.width, inputs.input_extent.height};
  eval.InReset = (inputs.reset || feature_created) ? 1 : 0;
  eval.InMVScaleX = 1.0f;
  eval.InMVScaleY = 1.0f;
  eval.InPreExposure = 1.0f;
  eval.InExposureScale = 1.0f;

  const NVSDK_NGX_Result res = NGX_VULKAN_EVALUATE_DLSS_EXT(inputs.cmd, handle_, params_, &eval);

  inputs.color_in_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  inputs.depth_in_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  inputs.motion_vectors_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  inputs.color_out_layout = VK_IMAGE_LAYOUT_GENERAL;

  if (NVSDK_NGX_FAILED(res)) {
    return FallbackToBilinear(inputs, "EvaluateFeature failed");
  }

  VkImageMemoryBarrier to_read{};
  to_read.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  to_read.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  to_read.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  to_read.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
  to_read.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  to_read.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  to_read.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  to_read.image = inputs.color_out;
  to_read.subresourceRange =
      rex::ui::vulkan::util::InitializeSubresourceRange(VK_IMAGE_ASPECT_COLOR_BIT);
  dfn.vkCmdPipelineBarrier(inputs.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, 0, nullptr, 0, nullptr, 1, &to_read);
  inputs.color_out_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  return true;
}

}  // namespace

void RegisterDlssVulkanHooks() {
  DiscoveryContext ctx;
  PopulateDiscoveryContext(ctx);

  uint32_t inst_ext_count = 0;
  VkExtensionProperties* inst_ext_props = nullptr;
  const NVSDK_NGX_Result inst_res = NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(
      &ctx.discovery, &inst_ext_count, &inst_ext_props);
  std::vector<std::string> inst_exts;
  if (NVSDK_NGX_SUCCEED(inst_res) && inst_ext_props && inst_ext_count > 0) {
    inst_exts.reserve(inst_ext_count);
    for (uint32_t i = 0; i < inst_ext_count; ++i) {
      inst_exts.emplace_back(inst_ext_props[i].extensionName);
    }
  } else {
    REXLOG_WARN("DlssUpscaler: GetFeatureInstanceExtensionRequirements returned 0x{:08X}",
                uint32_t(inst_res));
  }
  rex::ui::vulkan::VulkanInstance::SetExtraInstanceExtensions(std::move(inst_exts));

  rex::ui::vulkan::VulkanDevice::SetExtraDeviceExtensionsCallback(
      [](VkInstance instance, VkPhysicalDevice physical_device) -> std::vector<std::string> {
        DiscoveryContext local_ctx;
        PopulateDiscoveryContext(local_ctx);
        uint32_t dev_ext_count = 0;
        VkExtensionProperties* dev_ext_props = nullptr;
        const NVSDK_NGX_Result dev_res = NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(
            instance, physical_device, &local_ctx.discovery, &dev_ext_count, &dev_ext_props);
        std::vector<std::string> exts;
        if (NVSDK_NGX_SUCCEED(dev_res) && dev_ext_props && dev_ext_count > 0) {
          exts.reserve(dev_ext_count);
          for (uint32_t i = 0; i < dev_ext_count; ++i) {
            exts.emplace_back(dev_ext_props[i].extensionName);
          }
        }
        return exts;
      });

  rex::ui::vulkan::VulkanDevice::SetConfigureDeviceFeaturesCallback(
      [](rex::ui::vulkan::VulkanDevice::DeviceCreateFeatureContext& feature_ctx) {
        if (feature_ctx.supported_features_1_2 && feature_ctx.enabled_features_1_2 &&
            feature_ctx.supported_features_1_2->bufferDeviceAddress) {
          feature_ctx.enabled_features_1_2->bufferDeviceAddress = VK_TRUE;
        }
      });
}

void ClearDlssVulkanHooks() {
  rex::ui::vulkan::VulkanInstance::SetExtraInstanceExtensions({});
  rex::ui::vulkan::VulkanDevice::SetExtraDeviceExtensionsCallback(nullptr);
  rex::ui::vulkan::VulkanDevice::SetConfigureDeviceFeaturesCallback(nullptr);
}

std::unique_ptr<Upscaler> CreateDlssUpscaler() {
  return std::make_unique<DlssUpscaler>();
}

}  // namespace ssx::native
