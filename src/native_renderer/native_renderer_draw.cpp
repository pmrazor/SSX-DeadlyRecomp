// ssx - Native Vulkan D3D9 HLE renderer: draws, clears and resolves (Milestone M1 part C).
//
// Per draw:
//   1. StateDecoder copies the D3DDevice shadow registers into a RegisterFile.
//   2. ShaderManager returns the patched VS / PS SPIR-V (+ SQ_PROGRAM_CNTL etc.).
//   3. Render targets are looked up from RB_SURFACE_INFO / RB_COLOR_INFO /
//      RB_DEPTH_INFO + the bound D3DSurface size.
//   4. Textures are resolved through TextureManager (uploads may end dynamic
//      rendering), samplers / descriptor sets are built.
//   5. Vertex ranges referenced by the VS vertex fetch constants are copied into
//      the per-submission ring (bound as xe_shared_memory) and the fetch
//      constants rewritten to ring offsets; indices are byte-swapped / expanded.
//   6. Constant UBOs are written, dynamic rendering begun and the draw recorded.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>

#include <rex/graphics/pipeline/texture/util.h>
#include <rex/graphics/util/draw.h>
#include <rex/logging.h>
#include <rex/math.h>
#include <rex/memory/utils.h>
#include <rex/ui/vulkan/util.h>

#include "native_renderer/gpu_timer.h"
#include "native_renderer/motion_vector_shaders.h"
#include "native_renderer/native_graphics_system.h"
#include "native_renderer/native_renderer.h"

namespace ssx::native {

namespace xenos = rex::graphics::xenos;
namespace reg = rex::graphics::reg;
namespace draw_util = rex::graphics::draw_util;
namespace texture_util = rex::graphics::texture_util;
using rex::graphics::SpirvShader;
using rex::graphics::SpirvShaderTranslator;

namespace {

inline bool IsPlausibleGuestAddr(uint32_t addr) noexcept { return addr >= 0x10000u; }

inline uint32_t LoadGuestU32(uint8_t* base, uint32_t addr) noexcept {
  return rex::memory::load_and_swap<uint32_t>(rex::memory::GuestPtr<const void*>(base, addr));
}

inline float LoadGuestF32(uint8_t* base, uint32_t addr) noexcept {
  return std::bit_cast<float>(LoadGuestU32(base, addr));
}

// Guest texture extent from a fetch constant. The size_* fields of a fetch constant are
// dimension-specific: reading size_2d from a 3D fetch constant prints garbage (and hides
// which volume slice a resolve targets), so decode the right union member here.
struct FetchExtent {
  uint32_t width;
  uint32_t height;
  uint32_t depth;
};

inline FetchExtent GetFetchExtent(const xenos::xe_gpu_texture_fetch_t& fetch) noexcept {
  switch (fetch.dimension) {
    case xenos::DataDimension::k1D:
      return {fetch.size_1d.width + 1u, 1u, 1u};
    case xenos::DataDimension::k3D:
      return {fetch.size_3d.width + 1u, fetch.size_3d.height + 1u, fetch.size_3d.depth + 1u};
    default:
      return {fetch.size_2d.width + 1u, fetch.size_2d.height + 1u,
              fetch.size_2d.stack_depth + 1u};
  }
}

// Guest virtual (0xA0000000+ / 0xE0000000+) or physical address -> physical.
inline uint32_t GuestToPhysical(uint32_t addr) noexcept {
  return (addr & 0x1FFFFFFFu) + (((addr >> 20) >= 0xE00u) ? 0x1000u : 0u);
}

// Peeks the resolution scale of the currently bound RT/DS before full RT lookup so
// ShaderManager resolves SPIR-V for the matching scale on the first call.
RtScale PeekBoundDrawScale(uint8_t* base, uint32_t dev, const rex::graphics::RegisterFile& regs,
                           uint32_t render_scale) {
  if (render_scale <= 1u) {
    return {1u, 1u};
  }
  const uint32_t pitch = regs.Get<reg::RB_SURFACE_INFO>().surface_pitch;
  auto is_scaled = [&](uint32_t surf_addr) -> bool {
    if (!IsPlausibleGuestAddr(surf_addr)) {
      return false;
    }
    SurfaceSize sz = StateDecoder::ReadSurfaceSize(base, surf_addr);
    if (sz.width == 0 || sz.width > 8192u) {
      sz.width = pitch;
    }
    if (sz.height == 0 || sz.height > 8192u) {
      sz.height = 720u;
    }
    return IsScreenProportionalSize(sz.width, sz.height);
  };
  const uint32_t rt0 = LoadGuestU32(base, dev + dev_offsets::kRenderTarget0);
  if (IsPlausibleGuestAddr(rt0)) {
    return is_scaled(rt0) ? RtScale{render_scale, render_scale} : RtScale{1u, 1u};
  }
  const uint32_t ds = LoadGuestU32(base, dev + dev_offsets::kDepthStencil);
  if (IsPlausibleGuestAddr(ds)) {
    return is_scaled(ds) ? RtScale{render_scale, render_scale} : RtScale{1u, 1u};
  }
  return {1u, 1u};
}

VkPrimitiveTopology HostTopology(xenos::PrimitiveType prim) {
  switch (prim) {
    case xenos::PrimitiveType::kPointList:
      return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    case xenos::PrimitiveType::kLineList:
      return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case xenos::PrimitiveType::kLineStrip:
      return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case xenos::PrimitiveType::kTriangleStrip:
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    default:
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  }
}

bool IsPrimitiveSupported(xenos::PrimitiveType prim) {
  switch (prim) {
    case xenos::PrimitiveType::kLineList:
    case xenos::PrimitiveType::kLineStrip:
    case xenos::PrimitiveType::kLineLoop:
    case xenos::PrimitiveType::kTriangleList:
    case xenos::PrimitiveType::kTriangleFan:
    case xenos::PrimitiveType::kTriangleStrip:
    case xenos::PrimitiveType::kQuadList:
      return true;
    default:
      // Point sprites and rectangle lists need geometry expansion (M2+).
      return false;
  }
}

VkBlendFactor ToVkBlendFactor(xenos::BlendFactor f) {
  static const VkBlendFactor kMap[32] = {
      VK_BLEND_FACTOR_ZERO,
      VK_BLEND_FACTOR_ONE,
      VK_BLEND_FACTOR_ZERO,
      VK_BLEND_FACTOR_ZERO,
      VK_BLEND_FACTOR_SRC_COLOR,
      VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
      VK_BLEND_FACTOR_SRC_ALPHA,
      VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
      VK_BLEND_FACTOR_DST_COLOR,
      VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
      VK_BLEND_FACTOR_DST_ALPHA,
      VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
      VK_BLEND_FACTOR_CONSTANT_COLOR,
      VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR,
      VK_BLEND_FACTOR_CONSTANT_ALPHA,
      VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
      VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
  };
  return kMap[uint32_t(f) & 31];
}

VkBlendOp ToVkBlendOp(xenos::BlendOp op) {
  switch (op) {
    case xenos::BlendOp::kSubtract:
      return VK_BLEND_OP_SUBTRACT;
    case xenos::BlendOp::kMin:
      return VK_BLEND_OP_MIN;
    case xenos::BlendOp::kMax:
      return VK_BLEND_OP_MAX;
    case xenos::BlendOp::kRevSubtract:
      return VK_BLEND_OP_REVERSE_SUBTRACT;
    default:
      return VK_BLEND_OP_ADD;
  }
}

SamplerKey BuildSamplerKey(const xenos::xe_gpu_texture_fetch_t& fetch,
                           const SpirvShader::SamplerBinding& binding,
                           const rex::ui::vulkan::VulkanDevice::Properties& props,
                           int32_t aniso_override, uint32_t mip_min_level,
                           uint32_t mip_max_level, uint32_t neg_lod_bias_q8 = 0u) noexcept {
  xenos::ClampMode cx, cy, cz;
  texture_util::GetClampModesForDimension(fetch, cx, cy, cz);
  auto normalize = [&](xenos::ClampMode m) {
    if (m == xenos::ClampMode::kClampToHalfway) {
      return xenos::ClampMode::kClampToEdge;
    }
    if (m == xenos::ClampMode::kMirrorClampToEdge || m == xenos::ClampMode::kMirrorClampToHalfway ||
        m == xenos::ClampMode::kMirrorClampToBorder) {
      return props.samplerMirrorClampToEdge ? xenos::ClampMode::kMirrorClampToEdge
                                            : xenos::ClampMode::kMirroredRepeat;
    }
    return m;
  };
  cx = normalize(cx);
  cy = normalize(cy);
  cz = normalize(cz);
  const uint32_t border_color =
      (xenos::ClampModeUsesBorder(cx) || xenos::ClampModeUsesBorder(cy) ||
       xenos::ClampModeUsesBorder(cz))
          ? uint32_t(fetch.border_color)
          : uint32_t(xenos::BorderColor::k_ABGR_Black);
  const xenos::TextureFilter mag = binding.mag_filter == xenos::TextureFilter::kUseFetchConst
                                       ? fetch.mag_filter
                                       : binding.mag_filter;
  const xenos::TextureFilter min = binding.min_filter == xenos::TextureFilter::kUseFetchConst
                                       ? fetch.min_filter
                                       : binding.min_filter;
  const xenos::TextureFilter mip = binding.mip_filter == xenos::TextureFilter::kUseFetchConst
                                       ? fetch.mip_filter
                                       : binding.mip_filter;
  xenos::AnisoFilter aniso = binding.aniso_filter == xenos::AnisoFilter::kUseFetchConst
                                 ? fetch.aniso_filter
                                 : binding.aniso_filter;
  bool mag_linear = mag == xenos::TextureFilter::kLinear;
  bool min_linear = min == xenos::TextureFilter::kLinear;
  bool mip_linear = mip == xenos::TextureFilter::kLinear;
  const bool mip_base_map = mip == xenos::TextureFilter::kBaseMap;
  // Same forced anisotropic filtering as the SDK xenos texture caches (`anisotropic_override`,
  // which lives in the xenos plugin and is not registered in native mode): eligible mipmapped,
  // bilinear/trilinear textures get the override instead of the game's own aniso setting.
  if (aniso_override > -1 && aniso_override < 6 && mip_max_level > mip_min_level &&
      !mip_base_map && mag_linear && min_linear &&
      (mip == xenos::TextureFilter::kPoint || mip == xenos::TextureFilter::kLinear)) {
    aniso = xenos::AnisoFilter(aniso_override);
  }
  if (!props.samplerAnisotropy) {
    aniso = xenos::AnisoFilter::kDisabled;
  }
  if (aniso != xenos::AnisoFilter::kDisabled && !mip_base_map) {
    mag_linear = min_linear = mip_linear = true;
  } else {
    aniso = xenos::AnisoFilter::kDisabled;
  }
  return PackSamplerKey(uint32_t(cx), uint32_t(cy), uint32_t(cz), border_color, mag_linear,
                        min_linear, mip_linear, mip_base_map, mip_min_level, uint32_t(aniso),
                        neg_lod_bias_q8);
}

bool IsFiniteMatrix4x4(const std::array<float, 4>* rows) noexcept {
  bool any_nonzero = false;
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      const float v = rows[r][c];
      if (!std::isfinite(v)) {
        return false;
      }
      if (v != 0.0f) {
        any_nonzero = true;
      }
    }
  }
  return any_nonzero;
}

void Multiply4x4(const double a[4][4], const double b[4][4], double out[4][4]) noexcept {
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] +
                  a[r][3] * b[3][c];
    }
  }
}

bool Invert4x4(const double m[4][4], double inv_out[4][4]) noexcept {
  double aug[4][8]{};
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      aug[r][c] = m[r][c];
      aug[r][4 + c] = (r == c) ? 1.0 : 0.0;
    }
  }
  for (int col = 0; col < 4; ++col) {
    int pivot_row = col;
    double max_val = std::abs(aug[col][col]);
    for (int r = col + 1; r < 4; ++r) {
      const double v = std::abs(aug[r][col]);
      if (v > max_val) {
        max_val = v;
        pivot_row = r;
      }
    }
    if (max_val < 1e-12 || !std::isfinite(max_val)) {
      return false;
    }
    if (pivot_row != col) {
      for (int c = 0; c < 8; ++c) {
        std::swap(aug[col][c], aug[pivot_row][c]);
      }
    }
    const double inv_piv = 1.0 / aug[col][col];
    for (int c = 0; c < 8; ++c) {
      aug[col][c] *= inv_piv;
    }
    for (int r = 0; r < 4; ++r) {
      if (r == col) {
        continue;
      }
      const double factor = aug[r][col];
      if (factor != 0.0) {
        for (int c = 0; c < 8; ++c) {
          aug[r][c] -= factor * aug[col][c];
        }
      }
    }
  }
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      if (!std::isfinite(aug[r][4 + c])) {
        return false;
      }
      inv_out[r][c] = aug[r][4 + c];
    }
  }
  return true;
}

bool ExtractEyeAndForward(const double inv_vp[4][4], double eye_out[3],
                          double fwd_out[3]) noexcept {
  // For right-handed standard-Z perspective (P[2][3] = -1, P[3][2] = -n*f/(f-n)),
  // clip = (0, 0, 1, 0) unprojects to (1/p32) * (eye_world, 1).
  if (std::abs(inv_vp[2][3]) < 1e-9) {
    return false;
  }
  for (int i = 0; i < 3; ++i) {
    eye_out[i] = inv_vp[2][i] / inv_vp[2][3];
  }
  const double pw = 0.5 * inv_vp[2][3] + inv_vp[3][3];
  if (std::abs(pw) < 1e-9) {
    return false;
  }
  double len_sq = 0.0;
  for (int i = 0; i < 3; ++i) {
    const double pt = (0.5 * inv_vp[2][i] + inv_vp[3][i]) / pw;
    fwd_out[i] = pt - eye_out[i];
    len_sq += fwd_out[i] * fwd_out[i];
  }
  if (len_sq < 1e-12 || !std::isfinite(len_sq)) {
    return false;
  }
  const double inv_len = 1.0 / std::sqrt(len_sq);
  for (int i = 0; i < 3; ++i) {
    fwd_out[i] *= inv_len;
  }
  return true;
}

bool IsCameraCut(const double cur_vp[4][4], const double cur_inv_vp[4][4],
                 const double prev_vp[4][4], const double prev_inv_vp[4][4],
                 const double reproj[4][4]) noexcept {
  double eye_cur[3], fwd_cur[3], eye_prev[3], fwd_prev[3];
  if (ExtractEyeAndForward(cur_inv_vp, eye_cur, fwd_cur) &&
      ExtractEyeAndForward(prev_inv_vp, eye_prev, fwd_prev)) {
    const double dx = eye_cur[0] - eye_prev[0];
    const double dy = eye_cur[1] - eye_prev[1];
    const double dz = eye_cur[2] - eye_prev[2];
    if (dx * dx + dy * dy + dz * dz > 15.0 * 15.0) {
      return true;
    }
    const double dot =
        fwd_cur[0] * fwd_prev[0] + fwd_cur[1] * fwd_prev[1] + fwd_cur[2] * fwd_prev[2];
    if (dot < 0.7) {
      return true;
    }
  }
  const double cw = 0.5 * reproj[2][3] + reproj[3][3];
  if (cw <= 1e-5) {
    return true;
  }
  const double cx = (0.5 * reproj[2][0] + reproj[3][0]) / cw;
  const double cy = (0.5 * reproj[2][1] + reproj[3][1]) / cw;
  if (std::abs(cx) > 0.8 || std::abs(cy) > 0.8) {
    return true;
  }
  const double s_cur = std::sqrt(cur_vp[0][0] * cur_vp[0][0] + cur_vp[1][0] * cur_vp[1][0] +
                                 cur_vp[2][0] * cur_vp[2][0]);
  const double s_prev = std::sqrt(prev_vp[0][0] * prev_vp[0][0] + prev_vp[1][0] * prev_vp[1][0] +
                                  prev_vp[2][0] * prev_vp[2][0]);
  if (s_prev > 1e-6 && s_cur > 1e-6) {
    const double ratio = s_cur / s_prev;
    if (ratio < 0.85 || ratio > 1.18) {
      return true;
    }
  }
  return false;
}

bool IsHdrColorFormat(xenos::ColorRenderTargetFormat fmt) noexcept {
  switch (fmt) {
    case xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT:
    case xenos::ColorRenderTargetFormat::k_16_16_FLOAT:
    case xenos::ColorRenderTargetFormat::k_16_16_16_16_FLOAT:
    case xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16:
      return true;
    default:
      return false;
  }
}

SurfaceSize ReadClampedSurfaceSize(uint8_t* base, uint32_t pitch, uint32_t surf_addr) noexcept {
  SurfaceSize sz = StateDecoder::ReadSurfaceSize(base, surf_addr);
  if (sz.width == 0 || sz.width > 8192u) {
    sz.width = pitch;
  }
  if (sz.height == 0 || sz.height > 8192u) {
    sz.height = 720u;
  }
  return sz;
}

}  // namespace

const NativeRenderer::DrawShaderEntry* NativeRenderer::ResolveCachedDrawShadersLocked(
    uint8_t* base, uint32_t dev, xenos::PrimitiveType prim,
    std::optional<uint8_t> override_stride, const rex::graphics::RegisterFile& regs,
    uint32_t draw_scale_x, uint32_t draw_scale_y) {
  const uint32_t vs_addr = LoadGuestU32(base, dev + 13072u);
  if (!IsPlausibleGuestAddr(vs_addr)) {
    return nullptr;
  }
  const uint32_t ps_addr = LoadGuestU32(base, dev + 13068u);
  const uint32_t vdecl_addr = LoadGuestU32(base, dev + 12240u);

  std::array<uint8_t, 16> strides{};
  std::memcpy(strides.data(), rex::memory::GuestPtr<const uint8_t*>(base, dev + 12904u), 16);
  if (override_stride.has_value()) {
    strides[0] = *override_stride;
  }
  uint64_t strides_lo = 0, strides_hi = 0;
  std::memcpy(&strides_lo, strides.data(), 8);
  std::memcpy(&strides_hi, strides.data() + 8, 8);

  const auto surface_info = regs.Get<reg::RB_SURFACE_INFO>();
  const auto color_control = regs.Get<reg::RB_COLORCONTROL>();
  const auto clip_cntl = regs.Get<reg::PA_CL_CLIP_CNTL>();
  const uint32_t state_bits =
      (prim == xenos::PrimitiveType::kPointList ? 1u : 0u) |
      ((uint32_t(surface_info.msaa_samples) & 3u) << 1) |
      ((color_control.alpha_test_enable != 0 || color_control.alpha_to_mask_enable != 0) ? 8u
                                                                                         : 0u) |
      (uint32_t(clip_cntl.clip_disable) << 4) |
      (uint32_t(clip_cntl.ucp_ena & 0x3Fu) << 5) |
      (uint32_t(clip_cntl.ucp_cull_only_ena) << 11) |
      (uint32_t(clip_cntl.ps_ucp_mode & 3u) << 12) |
      (uint32_t(clip_cntl.vtx_kill_or) << 14) |
      // The translated shaders depend on the draw's resolution scale.
      ((draw_scale_x & 3u) << 16) | ((draw_scale_y & 3u) << 18);

  const uint64_t reg_gen = ShaderManager::Get().registry_generation();
  DrawShaderCacheKey key{};
  key.registry_gen = reg_gen;
  key.strides_lo = strides_lo;
  key.strides_hi = strides_hi;
  key.vs_addr = vs_addr;
  key.ps_addr = ps_addr;
  key.vdecl_addr = vdecl_addr;
  key.state_bits = state_bits;

  DrawShaderEntry& slot = draw_shader_cache_[key.Hash() & (kDrawShaderCacheSize - 1u)];
  if (slot.valid && slot.key == key) {
    return &slot;
  }

  TranslatedShader vs, ps;
  if (!ShaderManager::Get().ResolveDrawShaders(base, dev, prim, override_stride, vs, ps,
                                               draw_scale_x, draw_scale_y) ||
      !vs.valid() || !vs.shader || !ps.valid()) {
    return nullptr;
  }

  const uint16_t vs_mod = pipeline_cache_->GetShaderModuleId(vs.spirv_words);
  const uint16_t ps_mod = pipeline_cache_->GetShaderModuleId(ps.spirv_words);
  const uint32_t vs_imgs = uint32_t(vs.shader->GetTextureBindingsAfterTranslation().size());
  const uint32_t vs_smps = uint32_t(vs.shader->GetSamplerBindingsAfterTranslation().size());
  const uint32_t ps_imgs =
      ps.shader ? uint32_t(ps.shader->GetTextureBindingsAfterTranslation().size()) : 0u;
  const uint32_t ps_smps =
      ps.shader ? uint32_t(ps.shader->GetSamplerBindingsAfterTranslation().size()) : 0u;
  const PipelineLayoutEntry* layout =
      pipeline_cache_->GetPipelineLayout(vs_imgs, vs_smps, ps_imgs, ps_smps);
  if (!vs_mod || !ps_mod || !layout) {
    return nullptr;
  }

  slot.key = key;
  slot.plan_id = next_draw_plan_id_++;
  slot.vs = vs;
  slot.ps = ps;
  slot.layout = layout;
  slot.vs_module_id = vs_mod;
  slot.ps_module_id = ps_mod;

  // Precompute vertex fetch metadata (set bits of vertex_fetch_bitmap + boundability).
  slot.vfetch_specs.clear();
  const auto& vs_map = vs.shader->constant_register_map();
  const auto& vbindings = vs.shader->vertex_bindings();
  for (uint32_t i = 0; i < 3u; ++i) {
    uint32_t bits = vs_map.vertex_fetch_bitmap[i];
    uint32_t j = 0;
    while (rex::bit_scan_forward(bits, &j)) {
      bits &= ~(uint32_t(1) << j);
      const uint32_t fc = i * 32u + j;
      VFetchSpec spec{};
      spec.fetch_constant = uint8_t(fc);
      bool boundable = true;
      int64_t min_s0 = INT64_MAX, max_s1 = INT64_MIN;
      int64_t min_off = INT64_MAX, max_off = INT64_MIN;
      bool has_attr = false;
      for (const auto& vb : vbindings) {
        if (vb.fetch_constant != fc) {
          continue;
        }
        for (const auto& attr : vb.attributes) {
          has_attr = true;
          const auto& fi = attr.fetch_instr;
          const auto& op = fi.operands[0];
          if (op.storage_source != rex::graphics::InstructionStorageSource::kRegister ||
              op.storage_index != 0 ||
              op.storage_addressing_mode !=
                  rex::graphics::InstructionStorageAddressingMode::kAbsolute ||
              op.is_negated || op.is_absolute_value ||
              op.GetComponent(0) != rex::graphics::SwizzleSource::kX) {
            boundable = false;
            break;
          }
          const int64_t s0 = std::min<int64_t>(fi.attributes.stride, vb.stride_words);
          const int64_t s1 = std::max<int64_t>(fi.attributes.stride, vb.stride_words);
          const int64_t off = fi.attributes.offset;
          min_s0 = std::min(min_s0, s0);
          max_s1 = std::max(max_s1, s1);
          min_off = std::min(min_off, off);
          max_off = std::max(max_off, off);
        }
        if (!boundable) {
          break;
        }
      }
      if (boundable && has_attr) {
        spec.range_boundable = true;
        spec.min_stride_words = min_s0;
        spec.max_stride_words = max_s1;
        spec.min_offset_words = min_off;
        spec.max_offset_words = max_off;
      }
      slot.vfetch_specs.push_back(spec);
    }
  }

  auto build_float_plan = [](const rex::graphics::Shader* shader,
                             const std::vector<LiteralConstantSpan>* literals,
                             uint32_t literal_base, FloatPackPlan& plan) {
    plan.dynamic_addressing = false;
    plan.packed_count = 0;
    plan.used_mask = {};
    plan.spans.clear();
    plan.literals.clear();
    if (!shader) {
      return;
    }
    const auto& map = shader->constant_register_map();
    if (map.float_dynamic_addressing) {
      plan.dynamic_addressing = true;
      plan.packed_count = 256u;
      plan.used_mask = {~0ull, ~0ull, ~0ull, ~0ull};
      plan.spans.push_back({0u, 0u, 256u});
    } else {
      uint32_t cur_pos = 0;
      for (uint32_t w = 0; w < 4u; ++w) {
        uint64_t bits = map.float_bitmap[w];
        plan.used_mask[w] = bits;
        uint32_t index = 0;
        while (rex::bit_scan_forward(bits, &index)) {
          bits &= ~(uint64_t(1) << index);
          const uint16_t reg = uint16_t(w * 64u + index);
          if (!plan.spans.empty() &&
              plan.spans.back().src_reg + plan.spans.back().reg_count == reg) {
            ++plan.spans.back().reg_count;
          } else {
            plan.spans.push_back({reg, uint16_t(cur_pos), 1u});
          }
          ++cur_pos;
        }
      }
      plan.packed_count = cur_pos;
    }
    if (literals) {
      for (auto it = literals->rbegin(); it != literals->rend(); ++it) {
        const LiteralConstantSpan& span = *it;
        if (span.start_vec4_reg < literal_base) {
          continue;
        }
        const uint32_t start = span.start_vec4_reg - literal_base;
        const uint32_t span_count = uint32_t(span.values.size() / 4u);
        for (uint32_t k = 0; k < span_count && start + k < 256u; ++k) {
          const uint32_t reg_index = start + k;
          uint32_t pos = reg_index;
          if (!map.float_dynamic_addressing) {
            const uint32_t word = reg_index >> 6;
            const uint64_t bit = uint64_t(1) << (reg_index & 63u);
            if (!(map.float_bitmap[word] & bit)) {
              continue;
            }
            pos = uint32_t(std::popcount(map.float_bitmap[word] & (bit - 1u)));
            for (uint32_t w = 0; w < word; ++w) {
              pos += uint32_t(std::popcount(map.float_bitmap[w]));
            }
          }
          PackedLiteralOverride lit{};
          lit.dst_pos = uint16_t(pos);
          std::memcpy(lit.value.data(), &span.values[k * 4u], 4 * sizeof(float));
          plan.literals.push_back(lit);
        }
      }
    }
  };
  build_float_plan(vs.shader, vs.literal_constants, 0u, slot.vs_float_plan);
  build_float_plan(ps.shader, ps.literal_constants, 256u, slot.ps_float_plan);
  slot.valid = true;
  return &slot;
}

// ---------------------------------------------------------------------------
// Public entry points (called from d3d_hooks.cpp)
// ---------------------------------------------------------------------------

void NativeRenderer::DrawIndexed(uint8_t* base, uint32_t dev, uint32_t prim, int32_t base_vertex,
                                 uint32_t start_index, uint32_t index_count) {
  DrawRequest req;
  req.base = base;
  req.dev = dev;
  req.kind = DrawKind::kIndexed;
  req.prim = xenos::PrimitiveType(prim & 0x3Fu);
  req.base_vertex = base_vertex;
  req.start = start_index;
  req.count = index_count;
  const uint64_t enter_ns = perf_on_ ? PerfNowNs() : 0;
  std::lock_guard lock(gpu_mutex_);
  ExecuteDrawLocked(req, enter_ns);
}

void NativeRenderer::DrawAuto(uint8_t* base, uint32_t dev, uint32_t prim, uint32_t start_vertex,
                              uint32_t vertex_count) {
  DrawRequest req;
  req.base = base;
  req.dev = dev;
  req.kind = DrawKind::kAuto;
  req.prim = xenos::PrimitiveType(prim & 0x3Fu);
  req.base_vertex = int32_t(start_vertex);
  req.start = start_vertex;
  req.count = vertex_count;
  const uint64_t enter_ns = perf_on_ ? PerfNowNs() : 0;
  std::lock_guard lock(gpu_mutex_);
  ExecuteDrawLocked(req, enter_ns);
}

void NativeRenderer::DrawUP(uint8_t* base, uint32_t dev, uint32_t prim, uint32_t vertex_count,
                            uint32_t data_addr, uint32_t stride) {
  DrawRequest req;
  req.base = base;
  req.dev = dev;
  req.kind = DrawKind::kUP;
  req.prim = xenos::PrimitiveType(prim & 0x3Fu);
  req.count = vertex_count;
  req.up_data = data_addr;
  req.up_stride = stride;
  const uint64_t enter_ns = perf_on_ ? PerfNowNs() : 0;
  std::lock_guard lock(gpu_mutex_);
  ExecuteDrawLocked(req, enter_ns);
}

bool NativeRenderer::ShouldLogDrawsLocked() const {
  const int32_t frames = REXCVAR_GET(ssx_native_draw_log_frames);
  if (frames <= 0 || log_start_frame_ == UINT64_MAX || frame_index_ < log_start_frame_) {
    return false;
  }
  const uint64_t stride = uint64_t(std::max(REXCVAR_GET(ssx_native_draw_log_stride), 1));
  const uint64_t offset = frame_index_ - log_start_frame_;
  return offset % stride == 0 && offset / stride < uint64_t(frames);
}

void NativeRenderer::ExecuteDrawLocked(const DrawRequest& req, uint64_t enter_ns) {
  struct HookTimer {
    NativeRenderer& r;
    uint64_t enter_ns;
    ~HookTimer() {
      if (r.perf_on_) {
        r.perf_.draw_hook_ns += PerfNowNs() - enter_ns;
        ++r.perf_.draw_calls;
      }
    }
  } hook_timer{*this, enter_ns};
  if (perf_on_) {
    perf_.stage_ns[size_t(PerfStage::kMutexWait)].fetch_add(PerfNowNs() - enter_ns,
                                                            std::memory_order_relaxed);
  }
  PerfLap lap(perf_on_, perf_);
  ++stats_.draws_total;
  ++stats_.prim_counts[uint32_t(req.prim) & 31u];
  ++frame_draws_;
  const uint32_t dev = ResolveDeviceAddr(req.base, req.dev);
  if (req.base && IsPlausibleGuestAddr(dev)) {
    SyncDirtyFloatConstants(req.base, dev);
  }
  lap.Mark(PerfStage::kConstSync);
  if (!initialized_ || !draws_supported_ || !REXCVAR_GET(ssx_native_draws) || !req.base ||
      !req.count) {
    return;
  }
  if (!memory_) {
    if (auto* gs = NativeGraphicsSystem::Instance()) {
      AttachMemoryLocked(gs->memory());
    }
    if (!memory_) {
      return;
    }
  }
  if (!IsPlausibleGuestAddr(dev)) {
    return;
  }
  for (uint32_t attempt = 0; attempt < 2; ++attempt) {
    const DrawResult result = TryDrawLocked(req, dev);
    if (result == DrawResult::kOutOfSpace) {
      if (attempt == 0) {
        ++perf_.oos_submits;
        SubmitLocked();
        continue;
      }
      ++stats_.draws_out_of_space;
    } else if (result == DrawResult::kDone) {
      ++stats_.draws_done;
      ++perf_.draws_done;
    } else if (result == DrawResult::kFailed) {
      ++stats_.draws_failed;
    }
    break;
  }
}

uint32_t NativeRenderer::ActiveScreenScaleLocked() const noexcept {
  return (scene_split_active_ && frame_phase_ == FramePhase::kScene) ? scene_scale_
                                                                     : render_scale_;
}

void NativeRenderer::OnEnterScenePhaseLocked() noexcept {
  frame_phase_ = FramePhase::kScene;
  if (object_mv_diag_frames_ > 0) {
    diag_scene_start_submissions_ = stats_.submissions;
    diag_scene_start_slot_ = current_slot_;
    diag_scene_3d_draws_ = 0;
    diag_scene_all_draws_ = 0;
    diag_scene_depth_last_write_draw_ = 0;
    diag_scene_depth_last_write_seq_ = 0;
    diag_scene_depth_last_3d_draw_ = 0;
    diag_scene_depth_resolve_draw_ = 0;
    diag_scene_depth_resolve_seq_ = 0;
    diag_scene_depth_rts_.clear();
    diag_depth_post_events_.clear();
  }
}

void NativeRenderer::MaybeEnterScenePhaseForClearOrResolveLocked(uint8_t* base, uint32_t dev,
                                                                 bool check_depth,
                                                                 bool check_color) {
  if (!scene_split_active_ || frame_phase_ != FramePhase::kPreScene) {
    return;
  }
  const auto& regs = state_decoder_->regs();
  const uint32_t pitch = regs.Get<reg::RB_SURFACE_INFO>().surface_pitch;
  if (pitch == 0) {
    return;
  }
  if (check_depth) {
    const uint32_t ds = LoadGuestU32(base, dev + dev_offsets::kDepthStencil);
    if (IsPlausibleGuestAddr(ds)) {
      const SurfaceSize sz = ReadClampedSurfaceSize(base, pitch, ds);
      if (IsScreenProportionalSize(sz.width, sz.height)) {
        OnEnterScenePhaseLocked();
        return;
      }
    }
  }
  if (check_color) {
    const uint32_t rt0 = LoadGuestU32(base, dev + dev_offsets::kRenderTarget0);
    if (IsPlausibleGuestAddr(rt0)) {
      const SurfaceSize sz = ReadClampedSurfaceSize(base, pitch, rt0);
      if (IsScreenProportionalSize(sz.width, sz.height)) {
        const bool is_hdr = IsHdrColorFormat(regs.Get<reg::RB_COLOR_INFO>().color_format);
        const bool is_sub_output = (sz.width < 1280u || sz.height < 720u);
        if (is_hdr || is_sub_output) {
          OnEnterScenePhaseLocked();
          if (is_hdr) {
            seen_hdr_in_frame_ = true;
          }
        }
      }
    }
  }
}

void NativeRenderer::UpdatePhaseForDrawLocked(
    uint8_t* base, uint32_t dev, const StateDecoder& sd,
    const rex::graphics::SpirvShader* ps_shader, bool need_color, bool need_depth,
    const rex::graphics::reg::RB_DEPTHCONTROL& normalized_depth, VkCommandBuffer cmd) {
  if (!scene_split_active_) {
    return;
  }
  const auto& regs = sd.regs();
  const bool color_is_hdr =
      need_color && IsHdrColorFormat(regs.Get<reg::RB_COLOR_INFO>().color_format);

  if (frame_phase_ == FramePhase::kPreScene) {
    const uint32_t pitch = regs.Get<reg::RB_SURFACE_INFO>().surface_pitch;
    if (pitch == 0) {
      return;
    }
    const uint32_t rt0 = LoadGuestU32(base, dev + dev_offsets::kRenderTarget0);
    const uint32_t ds = LoadGuestU32(base, dev + dev_offsets::kDepthStencil);
    const uint32_t check_addr =
        (need_color && IsPlausibleGuestAddr(rt0)) ? rt0 : (IsPlausibleGuestAddr(ds) ? ds : 0u);
    if (!check_addr) {
      return;
    }
    const SurfaceSize sz = ReadClampedSurfaceSize(base, pitch, check_addr);
    if (!IsScreenProportionalSize(sz.width, sz.height)) {
      return;
    }
    const bool is_depth_3d = need_depth && normalized_depth.z_enable != 0;
    const bool is_sub_output = (sz.width < 1280u || sz.height < 720u);
    if (color_is_hdr || is_depth_3d || is_sub_output) {
      OnEnterScenePhaseLocked();
      if (color_is_hdr) {
        seen_hdr_in_frame_ = true;
      }
    }
    return;
  }

  if (frame_phase_ == FramePhase::kScene) {
    if (color_is_hdr) {
      seen_hdr_in_frame_ = true;
    }
    if (has_pending_scene_color_ && !need_depth && ps_shader) {
      for (const auto& tb : ps_shader->GetTextureBindingsAfterTranslation()) {
        const xenos::xe_gpu_texture_fetch_t fetch = sd.GetTextureFetch(tb.fetch_constant);
        if (fetch.type == xenos::FetchConstantType::kTexture &&
            fetch.base_address == pending_scene_color_base_) {
          RunEndOfSceneUpscaleLocked(cmd);
          break;
        }
      }
    }
  }
}

bool NativeRenderer::RunEndOfSceneUpscaleLocked(VkCommandBuffer cmd) {
  if (!scene_split_active_ || !upscaler_ || !texture_manager_ || !has_pending_scene_color_) {
    return false;
  }
  EndRenderingLocked(PassEnd::kTargets);
  frame_phase_ = FramePhase::kPost;

  UpscaleInputs inputs{};
  inputs.cmd = cmd;
  if (!texture_manager_->PrepareUpscale(pending_scene_color_key_, {render_scale_, render_scale_},
                                        has_scene_depth_ ? &last_scene_depth_key_ : nullptr,
                                        inputs)) {
    has_pending_scene_color_ = false;
    ++stats_.upscale_failures;
    return false;
  }
  const char* diag_depth_src = (inputs.depth_in != VK_NULL_HANDLE) ? "resolved_tex" : "none";
  if (inputs.depth_in == VK_NULL_HANDLE && last_scene_depth_rt_ &&
      last_scene_depth_rt_->samples == VK_SAMPLE_COUNT_1_BIT &&
      last_scene_depth_rt_->depth_only_view != VK_NULL_HANDLE &&
      last_scene_depth_rt_->width == inputs.input_extent.width &&
      last_scene_depth_rt_->height == inputs.input_extent.height) {
    render_target_manager_->TransitionToShaderRead(*last_scene_depth_rt_, cmd);
    inputs.depth_in = last_scene_depth_rt_->image;
    inputs.depth_in_view = last_scene_depth_rt_->depth_only_view;
    inputs.depth_in_format = last_scene_depth_rt_->format;
    inputs.depth_in_layout = last_scene_depth_rt_->layout;
    diag_depth_src = "depth_rt";
  }

  const bool gpu_timing = GpuTiming().enabled();
  const auto& dfn = vulkan_device_->functions();

  auto log_objmv_frame = [&](const char* vp_src, const double (*cur_vp)[4], bool has_cur_vp,
                             bool reset) {
    if (!ShouldLogObjectMvDiagLocked()) {
      return;
    }
    std::string cam_vp_str = "none";
    if (has_cur_vp && cur_vp) {
      cam_vp_str.clear();
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
          if (r || c) cam_vp_str += ',';
          cam_vp_str += fmt::format("{:.9g}", cur_vp[r][c]);
        }
      }
    }
    std::string depth_rt_str = "none";
    uint32_t needs_sync = 0;
    uint64_t wseq_upscale = 0;
    if (last_scene_depth_rt_) {
      const RenderTarget* drt = last_scene_depth_rt_;
      depth_rt_str = fmt::format(
          "0x{:X}:{}:{}:{}x{}@{}x{}:{}x{}:vkfmt={}:samples={}:layout={}:clipped={}",
          drt->key.edram_base, drt->key.format, drt->key.msaa, drt->guest_width,
          drt->guest_height, drt->scale_x, drt->scale_y, drt->width, drt->height,
          uint32_t(drt->format), uint32_t(drt->samples), uint32_t(drt->layout),
          drt->edram_layout.clipped_to_edram ? 1u : 0u);
      wseq_upscale = drt->write_seq;
      needs_sync = render_target_manager_->NeedsSync(*drt) ? 1u : 0u;
    }
    std::string post_ev_str;
    for (const std::string& ev : diag_depth_post_events_) {
      if (!post_ev_str.empty()) post_ev_str += ',';
      post_ev_str += ev;
    }
    REXLOG_INFO(
        "objmv_frame f={} scene3d={} scene_all={} frame_draws={} sub_start={} sub_upscale={} "
        "sub_delta={} slot_start={} slot_upscale={} oos={} vp_src={} reset={} "
        "jit={:.6f},{:.6f} in={}x{} out={}x{} cam_vp={} depth_src={} depth_fmt={} "
        "depth_layout={} depth_rt={} depth_rt_count={} wseq_last3d={} wseq_resolve={} "
        "wseq_upscale={} needs_sync={} last3d_draw={} last_write_draw={} resolve_draw={} "
        "post_events=[{}]",
        frame_index_, diag_scene_3d_draws_, diag_scene_all_draws_, frame_draws_,
        diag_scene_start_submissions_, stats_.submissions,
        stats_.submissions - diag_scene_start_submissions_, diag_scene_start_slot_, current_slot_,
        perf_.oos_submits, vp_src, reset ? 1u : 0u, frame_jitter_x_, frame_jitter_y_,
        inputs.input_extent.width, inputs.input_extent.height, inputs.output_extent.width,
        inputs.output_extent.height, cam_vp_str, diag_depth_src,
        uint32_t(inputs.depth_in_format), uint32_t(inputs.depth_in_layout), depth_rt_str,
        diag_scene_depth_rts_.size(), diag_scene_depth_last_write_seq_,
        diag_scene_depth_resolve_seq_, wseq_upscale, needs_sync, diag_scene_depth_last_3d_draw_,
        diag_scene_depth_last_write_draw_, diag_scene_depth_resolve_draw_, post_ev_str);
  };

  if (upscaler_->WantsTemporalInputs()) {
    bool has_cur_vp = has_frame_scene_vp_ || has_frame_scene_vp_fallback_;
    const char* vp_src =
        has_frame_scene_vp_ ? "c192" : (has_frame_scene_vp_fallback_ ? "c164x160" : "none");
    const double (*cur_vp)[4] = has_frame_scene_vp_ ? frame_scene_vp_ : frame_scene_vp_fallback_;
    double cur_inv_vp[4][4]{};
    if (has_cur_vp && !Invert4x4(cur_vp, cur_inv_vp)) {
      has_cur_vp = false;
    }
    double reproj[4][4]{};
    bool reset = !had_scene_last_frame_ || !has_cur_vp || !has_prev_scene_vp_ ||
                 prev_scene_extent_.width != inputs.input_extent.width ||
                 prev_scene_extent_.height != inputs.input_extent.height;
    if (!reset) {
      Multiply4x4(cur_inv_vp, prev_scene_vp_, reproj);
      if (IsCameraCut(cur_vp, cur_inv_vp, prev_scene_vp_, prev_scene_inv_vp_, reproj)) {
        reset = true;
      }
    }
    if (reset) {
      ++stats_.upscale_resets;
      if (!has_cur_vp) {
        ++stats_.upscale_resets_no_vp;
      } else if (!had_scene_last_frame_ || !has_prev_scene_vp_ ||
                 prev_scene_extent_.width != inputs.input_extent.width ||
                 prev_scene_extent_.height != inputs.input_extent.height) {
        ++stats_.upscale_resets_no_history;
      } else {
        ++stats_.upscale_resets_cut;
      }
    }
    log_objmv_frame(has_cur_vp ? vp_src : "none", cur_vp, has_cur_vp, reset);

    if (inputs.depth_in_view != VK_NULL_HANDLE && mv_pipeline_ != VK_NULL_HANDLE &&
        EnsureCameraMvImageLocked(inputs.input_extent)) {
      if (inputs.depth_in_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        const VkImageAspectFlags depth_aspect =
            (inputs.depth_in_format == VK_FORMAT_R32_SFLOAT) ? VK_IMAGE_ASPECT_COLOR_BIT
                                                             : VK_IMAGE_ASPECT_DEPTH_BIT;
        VkImageMemoryBarrier depth_to_read{};
        depth_to_read.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        depth_to_read.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        depth_to_read.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        depth_to_read.oldLayout = inputs.depth_in_layout;
        depth_to_read.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        depth_to_read.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        depth_to_read.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        depth_to_read.image = inputs.depth_in;
        depth_to_read.subresourceRange =
            rex::ui::vulkan::util::InitializeSubresourceRange(depth_aspect);
        dfn.vkCmdPipelineBarrier(cmd,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT |
                                     VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                                 &depth_to_read);
        inputs.depth_in_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      }

      VkDescriptorSet mv_set = VK_NULL_HANDLE;
      VkDescriptorSetAllocateInfo alloc_info{};
      alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
      alloc_info.descriptorPool = slots_[current_slot_].transient_pool;
      alloc_info.descriptorSetCount = 1;
      alloc_info.pSetLayouts = &mv_set_layout_;
      if (dfn.vkAllocateDescriptorSets(vulkan_device_->device(), &alloc_info, &mv_set) ==
          VK_SUCCESS) {
        VkDescriptorImageInfo src_info{mv_sampler_, inputs.depth_in_view,
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo dst_info{VK_NULL_HANDLE, mv_view_, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet writes[2]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = mv_set;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[0].pImageInfo = &src_info;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = mv_set;
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[1].pImageInfo = &dst_info;
        dfn.vkUpdateDescriptorSets(vulkan_device_->device(), 2, writes, 0, nullptr);

        VkImageMemoryBarrier mv_to_gen{};
        mv_to_gen.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        mv_to_gen.srcAccessMask =
            (mv_layout_ == VK_IMAGE_LAYOUT_UNDEFINED) ? 0u : VK_ACCESS_SHADER_READ_BIT;
        mv_to_gen.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mv_to_gen.oldLayout = mv_layout_;
        mv_to_gen.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        mv_to_gen.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        mv_to_gen.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        mv_to_gen.image = mv_image_;
        mv_to_gen.subresourceRange =
            rex::ui::vulkan::util::InitializeSubresourceRange(VK_IMAGE_ASPECT_COLOR_BIT);
        dfn.vkCmdPipelineBarrier(cmd,
                                 mv_layout_ == VK_IMAGE_LAYOUT_UNDEFINED
                                     ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                                     : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                                 &mv_to_gen);

        CameraMvPushConstants pc{};
        if (!reset) {
          for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
              pc.reproj[r][c] = float(reproj[r][c]);
            }
          }
          pc.zero_mode = 0u;
        } else {
          pc.zero_mode = 1u;
        }
        pc.extent[0] = float(inputs.input_extent.width);
        pc.extent[1] = float(inputs.input_extent.height);
        pc.inv_extent[0] = 1.0f / float(inputs.input_extent.width);
        pc.inv_extent[1] = 1.0f / float(inputs.input_extent.height);
        // The shader unjitters with (px + 0.5 + jitter_px); geometry moved by +jitter.
        pc.jitter_px[0] = -frame_jitter_x_;
        pc.jitter_px[1] = -frame_jitter_y_;
        pc.u_extent[0] = inputs.input_extent.width;
        pc.u_extent[1] = inputs.input_extent.height;

        if (gpu_timing) {
          GpuTiming().Begin(cmd, GpuCategory::kUpscale, "camera_mv");
        }
        dfn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mv_pipeline_);
        dfn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mv_pipeline_layout_, 0, 1,
                                    &mv_set, 0, nullptr);
        dfn.vkCmdPushConstants(cmd, mv_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               sizeof(pc), &pc);
        dfn.vkCmdDispatch(cmd, (inputs.input_extent.width + 15u) / 16u,
                          (inputs.input_extent.height + 7u) / 8u, 1u);
        if (gpu_timing) {
          GpuTiming().End(cmd);
        }

        VkImageMemoryBarrier mv_to_read = mv_to_gen;
        mv_to_read.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mv_to_read.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        mv_to_read.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        mv_to_read.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                                 &mv_to_read);
        mv_layout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        inputs.motion_vectors = mv_image_;
        inputs.motion_vectors_view = mv_view_;
        inputs.motion_vectors_format = VK_FORMAT_R16G16_SFLOAT;
        inputs.motion_vectors_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      }
    }

    inputs.jitter_x = frame_jitter_x_;
    inputs.jitter_y = frame_jitter_y_;
    inputs.reset = reset;

    if (has_cur_vp) {
      std::memcpy(prev_scene_vp_, cur_vp, sizeof(prev_scene_vp_));
      std::memcpy(prev_scene_inv_vp_, cur_inv_vp, sizeof(prev_scene_inv_vp_));
      has_prev_scene_vp_ = true;
      prev_scene_extent_ = inputs.input_extent;
    } else {
      has_prev_scene_vp_ = false;
    }
  } else {
    log_objmv_frame("none", nullptr, false, true);
  }

  if (gpu_timing) {
    GpuTiming().Begin(cmd, GpuCategory::kUpscale, upscaler_->Name());
  }
  const bool ok = upscaler_->Execute(inputs);
  if (gpu_timing) {
    GpuTiming().End(cmd);
  }

  // NGX / external upscaler backends modify Vulkan command buffer pipeline, descriptor set,
  // and dynamic state bindings (DLSS Programming Guide §5.4).
  recorded_ = RecordedDrawState{};
  bound_index_buffer_ = VK_NULL_HANDLE;
  bound_index_type_ = VK_INDEX_TYPE_MAX_ENUM;

  if (ok) {
    texture_manager_->FinishUpscale(pending_scene_color_key_, open_submission_,
                                    inputs.color_in_layout);
    ++stats_.upscales;
    ran_upscale_this_frame_ = true;
    had_scene_last_frame_ = true;
    if (ShouldLogDrawsLocked()) {
      REXLOG_INFO("upscale f{} {}x{} -> {}x{} ({} jit=({:.3f},{:.3f}) reset={})", frame_index_,
                  inputs.input_extent.width, inputs.input_extent.height,
                  inputs.output_extent.width, inputs.output_extent.height, upscaler_->Name(),
                  inputs.jitter_x, inputs.jitter_y, inputs.reset);
    }
  } else {
    ++stats_.upscale_failures;
  }
  has_pending_scene_color_ = false;
  return ok;
}

bool NativeRenderer::GetBoundRenderTargetsLocked(uint8_t* base, uint32_t dev, bool need_color,
                                                 bool need_depth, RenderTarget*& color_out,
                                                 RenderTarget*& depth_out) {
  color_out = nullptr;
  depth_out = nullptr;
  if (!need_color && !need_depth) {
    return false;
  }
  const auto& regs = state_decoder_->regs();
  const auto surface_info = regs.Get<reg::RB_SURFACE_INFO>();
  const uint32_t pitch = surface_info.surface_pitch;
  if (pitch == 0) {
    return false;
  }
  VkCommandBuffer cmd = slots_[current_slot_].cmd;
  auto get_or_create = [&](const RenderTargetKey& key, RenderTargetKey& mru_key,
                           RenderTarget*& mru_rt) -> RenderTarget* {
    if (mru_rt && mru_key == key) {
      return mru_rt;
    }
    if (RenderTarget* rt = render_target_manager_->Find(key)) {
      mru_key = key;
      mru_rt = rt;
      return rt;
    }
    EndRenderingLocked(PassEnd::kRtCreate);
    RenderTarget* rt = render_target_manager_->GetOrCreate(key, cmd);
    if (rt) {
      mru_key = key;
      mru_rt = rt;
    }
    return rt;
  };
  auto clamp_size = [&](SurfaceSize size) {
    if (size.width == 0 || size.width > 8192u) {
      size.width = pitch;
    }
    if (size.height == 0 || size.height > 8192u) {
      size.height = 720u;
    }
    return size;
  };
  const uint32_t active_scale = ActiveScreenScaleLocked();
  if (need_color) {
    const uint32_t rt0 = LoadGuestU32(base, dev + dev_offsets::kRenderTarget0);
    if (IsPlausibleGuestAddr(rt0)) {
      const SurfaceSize size = clamp_size(StateDecoder::ReadSurfaceSize(base, rt0));
      const auto color_info = regs.Get<reg::RB_COLOR_INFO>();
      RenderTargetKey key;
      key.edram_base = color_info.color_base;
      key.pitch = pitch;
      key.format = uint32_t(color_info.color_format);
      key.msaa = uint32_t(surface_info.msaa_samples);
      key.is_depth = 0;
      key.width = size.width;
      key.height = size.height;
      key.scale = (scene_split_active_ && IsScreenProportionalSize(size.width, size.height))
                      ? active_scale
                      : 0u;
      color_out = get_or_create(key, last_color_rt_key_, last_color_rt_);
    }
  }
  if (need_depth) {
    const uint32_t ds = LoadGuestU32(base, dev + dev_offsets::kDepthStencil);
    if (IsPlausibleGuestAddr(ds)) {
      const SurfaceSize size = clamp_size(StateDecoder::ReadSurfaceSize(base, ds));
      const auto depth_info = regs.Get<reg::RB_DEPTH_INFO>();
      RenderTargetKey key;
      key.edram_base = depth_info.depth_base;
      key.pitch = pitch;
      key.format = uint32_t(depth_info.depth_format);
      key.msaa = uint32_t(surface_info.msaa_samples);
      key.is_depth = 1;
      key.width = size.width;
      key.height = size.height;
      key.scale = (scene_split_active_ && IsScreenProportionalSize(size.width, size.height))
                      ? active_scale
                      : 0u;
      depth_out = get_or_create(key, last_depth_rt_key_, last_depth_rt_);
    }
  }
  if (color_out && depth_out &&
      (color_out->samples != depth_out->samples || depth_out->width < color_out->width ||
       depth_out->height < color_out->height || color_out->scale_x != depth_out->scale_x ||
       color_out->scale_y != depth_out->scale_y)) {
    // A stale / differently-sized DS from another pass can't share the render
    // area with this color target: render color only.
    if (warned_keys_.insert(0x200000000ull | (uint64_t(color_out->width) << 16) |
                            depth_out->width).second) {
      REXLOG_WARN(
          "NativeRenderer: RT {}x{} ({}x, scale {}x{}) / DS {}x{} ({}x, scale {}x{}) mismatch, "
          "ignoring DS",
          color_out->width, color_out->height, uint32_t(color_out->samples), color_out->scale_x,
          color_out->scale_y, depth_out->width, depth_out->height, uint32_t(depth_out->samples),
          depth_out->scale_x, depth_out->scale_y);
    }
    depth_out = nullptr;
  }
  return color_out || depth_out;
}

NativeRenderer::DrawResult NativeRenderer::TryDrawLocked(const DrawRequest& req, uint32_t dev) {
  uint8_t* base = req.base;
  StateDecoder& sd = *state_decoder_;
  const auto& props = vulkan_device_->properties();
  const auto& dfn = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();
  const bool log_draw = ShouldLogDrawsLocked();
  const bool log_obj_mv = ShouldLogObjectMvDiagLocked();
  PerfLap lap(perf_on_, perf_);

  if (!IsPrimitiveSupported(req.prim)) {
    ++stats_.draws_unsupported_prim;
    if (warned_keys_.insert(0x100000000ull | uint32_t(req.prim)).second) {
      REXLOG_WARN("NativeRenderer: unsupported primitive type {} (draw skipped)",
                  uint32_t(req.prim));
    }
    return DrawResult::kSkipped;
  }

  sd.Load(base, dev);
  RtScale draw_scale = PeekBoundDrawScale(base, dev, sd.regs(), ActiveScreenScaleLocked());
  lap.Mark(PerfStage::kStateDecode);

  std::optional<uint8_t> override_stride;
  if (req.kind == DrawKind::kUP) {
    override_stride = uint8_t((req.up_stride >> 2) & 0xFFu);
  }
  const DrawShaderEntry* dse = ResolveCachedDrawShadersLocked(
      base, dev, req.prim, override_stride, sd.regs(), draw_scale.x, draw_scale.y);
  if (!dse) {
    ++stats_.draws_no_shader;
    return DrawResult::kSkipped;
  }
  // Copies (small): a draw-scale mismatch below switches dse to another cache entry.
  TranslatedShader vs = dse->vs;
  TranslatedShader ps = dse->ps;
  lap.Mark(PerfStage::kShaderResolve);

  // Index buffer header (needed for the index size in VGT_DRAW_INITIATOR).
  bool index_32bit = false;
  uint32_t ib_common = 0, ib_addr = 0;
  if (req.kind == DrawKind::kIndexed) {
    const uint32_t ib = LoadGuestU32(base, dev + dev_offsets::kIndexBuffer);
    if (!IsPlausibleGuestAddr(ib)) {
      ++stats_.draws_failed;
      return DrawResult::kSkipped;
    }
    ib_common = LoadGuestU32(base, ib);
    ib_addr = LoadGuestU32(base, ib + 24u);
    index_32bit = (ib_common & 0x80000000u) != 0;
  }
  const int32_t vertex_base_index =
      req.kind == DrawKind::kUP ? 0
      : req.kind == DrawKind::kAuto ? int32_t(req.start)
                                    : req.base_vertex;
  sd.SetDrawRegisters(req.prim, index_32bit, vertex_base_index, vs.sq_program_cntl,
                      vs.sq_context_misc, vs.sq_interpolator_cntl);
  const rex::graphics::RegisterFile& regs = sd.regs();
  lap.Mark(PerfStage::kStateDecode);

  const bool primitive_polygonal = draw_util::IsPrimitivePolygonal(regs);
  if (!draw_util::IsRasterizationPotentiallyDone(regs, primitive_polygonal)) {
    ++stats_.draws_no_rasterization;
    return DrawResult::kSkipped;
  }
  const reg::RB_DEPTHCONTROL normalized_depth = draw_util::GetNormalizedDepthControl(regs);
  const uint32_t color_mask =
      ps.shader ? draw_util::GetNormalizedColorMask(regs, ps.shader->writes_color_targets()) : 0;
  const bool need_color = (color_mask & 0xFu) != 0;
  const bool need_depth = normalized_depth.z_enable || normalized_depth.stencil_enable;
  if (!need_color && !need_depth) {
    ++stats_.draws_no_rasterization;
    return DrawResult::kSkipped;
  }
  // A depth-test-only draw with color writes masked, no depth / stencil writes and no
  // visibility query (a guest occlusion-style test the native renderer has no query
  // for) changes nothing; skipping it avoids a depth-only render pass and the pass
  // break back to the color target.
  // kEdramOptSkipNoEffectStencilDraws extends this to stencil-tested draws whose stencil
  // ops or write masks keep every value (races: a Hi-Stencil style EQUAL test on the
  // half-res 4x MSAA depth that otherwise forces a full depth + stencil EDRAM transfer).
  bool stencil_may_write = normalized_depth.stencil_enable != 0;
  if (stencil_may_write &&
      (render_target_manager_->opt() & kEdramOptSkipNoEffectStencilDraws)) {
    auto face_may_write = [](rex::graphics::xenos::StencilOp fail,
                             rex::graphics::xenos::StencilOp zpass,
                             rex::graphics::xenos::StencilOp zfail, uint32_t write_mask) {
      using rex::graphics::xenos::StencilOp;
      return write_mask != 0u && (fail != StencilOp::kKeep || zpass != StencilOp::kKeep ||
                                  zfail != StencilOp::kKeep);
    };
    const auto ref_front = regs.Get<reg::RB_STENCILREFMASK>();
    stencil_may_write = face_may_write(normalized_depth.stencilfail, normalized_depth.stencilzpass,
                                       normalized_depth.stencilzfail, ref_front.stencilwritemask);
    if (!stencil_may_write && primitive_polygonal && normalized_depth.backface_enable) {
      const auto ref_back =
          regs.Get<reg::RB_STENCILREFMASK>(rex::graphics::XE_GPU_REG_RB_STENCILREFMASK_BF);
      stencil_may_write =
          face_may_write(normalized_depth.stencilfail_bf, normalized_depth.stencilzpass_bf,
                         normalized_depth.stencilzfail_bf, ref_back.stencilwritemask);
    }
  }
  if (pass_merge_ && !need_color && !(normalized_depth.z_enable && normalized_depth.z_write_enable) &&
      !stencil_may_write && !regs.Get<reg::PA_SC_VIZ_QUERY>().viz_query_ena) {
    ++stats_.draws_no_effect;
    if (perf_on_) {
      ++perf_.no_effect_draws;
    }
    return DrawResult::kSkipped;
  }

  lap.Mark(PerfStage::kDrawOther);
  if (!BeginCommandsLocked()) {
    return DrawResult::kFailed;
  }
  render_target_manager_->set_log_frame(log_draw ? frame_index_ : UINT64_MAX);
  lap.Mark(PerfStage::kDrawOther);
  SubmissionSlot& slot = slots_[current_slot_];
  VkCommandBuffer cmd = slot.cmd;

  UpdatePhaseForDrawLocked(base, dev, sd, ps.shader, need_color, need_depth, normalized_depth, cmd);
  if (log_obj_mv && frame_phase_ == FramePhase::kScene) {
    ++diag_scene_all_draws_;
  }

  RenderTarget* color_rt = nullptr;
  RenderTarget* depth_rt = nullptr;
  if (!GetBoundRenderTargetsLocked(base, dev, need_color, need_depth, color_rt, depth_rt)) {
    ++stats_.draws_no_rasterization;
    return DrawResult::kSkipped;
  }
  RenderTarget* ref_rt = color_rt ? color_rt : depth_rt;
  const RtScale actual_scale{ref_rt->scale_x, ref_rt->scale_y};
  if (actual_scale.x != draw_scale.x || actual_scale.y != draw_scale.y) {
    draw_scale = actual_scale;
    dse = ResolveCachedDrawShadersLocked(base, dev, req.prim, override_stride, sd.regs(),
                                         draw_scale.x, draw_scale.y);
    if (!dse) {
      ++stats_.draws_no_shader;
      return DrawResult::kSkipped;
    }
    vs = dse->vs;
    ps = dse->ps;
    sd.SetDrawRegisters(req.prim, index_32bit, vertex_base_index, vs.sq_program_cntl,
                        vs.sq_context_misc, vs.sq_interpolator_cntl);
  }
  lap.Mark(PerfStage::kRenderTargets);

  const uint64_t vs_m2 = dse->vs_float_plan.used_mask[2];
  const uint64_t vs_m3 = dse->vs_float_plan.used_mask[3];
  const bool vs_uses_vp = (vs_m3 & 0xFull) == 0xFull;
  const bool vs_uses_proj = (vs_m2 & (0xFull << 32)) == (0xFull << 32);
  const bool vs_uses_view = (vs_m2 & (0xFull << 36)) == (0xFull << 36);
  const bool vs_uses_wvp = (vs_m2 & (0xFull << 28)) == (0xFull << 28);
  const bool vs_uses_camera = vs_uses_vp || vs_uses_proj || vs_uses_wvp;
  const bool clip_enabled = !regs.Get<reg::PA_CL_CLIP_CNTL>().clip_disable;
  if (scene_split_active_ && frame_phase_ == FramePhase::kScene &&
      ref_rt->guest_width >= 1120u && ref_rt->guest_height >= 584u &&
      ref_rt->scale_x == scene_scale_ && ref_rt->scale_y == scene_scale_) {
    scene_host_extent_ = {ref_rt->width, ref_rt->height};
    if (!has_frame_scene_vp_ && vs_uses_vp && IsFiniteMatrix4x4(&vs_float_consts_[192])) {
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
          frame_scene_vp_[r][c] = double(vs_float_consts_[192 + r][c]);
        }
      }
      has_frame_scene_vp_ = true;
    } else if (!has_frame_scene_vp_ && !has_frame_scene_vp_fallback_ && vs_uses_proj &&
               vs_uses_view && IsFiniteMatrix4x4(&vs_float_consts_[164]) &&
               IsFiniteMatrix4x4(&vs_float_consts_[160])) {
      double v[4][4], p[4][4];
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
          v[r][c] = double(vs_float_consts_[164 + r][c]);
          p[r][c] = double(vs_float_consts_[160 + r][c]);
        }
      }
      Multiply4x4(v, p, frame_scene_vp_fallback_);
      has_frame_scene_vp_fallback_ = true;
    }
  }
  const bool is_scene_3d_draw =
      temporal_active_ && frame_phase_ == FramePhase::kScene && clip_enabled &&
      IsScreenProportionalSize(ref_rt->guest_width, ref_rt->guest_height) && vs_uses_camera;

  // --- Textures and samplers -------------------------------------------------
  struct StageBindings {
    std::array<VkDescriptorImageInfo, 32> images;
    std::array<VkDescriptorImageInfo, 32> samplers;
    uint32_t image_count = 0;
    uint32_t sampler_count = 0;
  };
  StageBindings stage_bindings[2];
  uint32_t used_texture_mask = 0;
  uint32_t resolved_valid_mask = 0;
  uint8_t resolved_mip_min[32];
  uint8_t resolved_mip_max[32];
  bool has_ps_tex0 = false;
  uint32_t ps_tex0_fmt = 99, ps_tex0_w = 0, ps_tex0_h = 0, ps_tex0_fetch_swz = 0,
           ps_tex0_host_swz = 0;
  StateDecoder::SystemConstantInputs sys_in;
  sys_in.image_view_format_swizzle = props.imageViewFormatSwizzle;
  const TranslatedShader* stages[2] = {&vs, &ps};
  for (uint32_t s = 0; s < 2; ++s) {
    const SpirvShader* shader = stages[s]->shader;
    if (!shader) {
      continue;
    }
    for (const auto& tb : shader->GetTextureBindingsAfterTranslation()) {
      const xenos::xe_gpu_texture_fetch_t fetch = sd.GetTextureFetch(tb.fetch_constant);
      used_texture_mask |= uint32_t(1) << tb.fetch_constant;
      VkImageView view = VK_NULL_HANDLE;
      TextureManager::FetchDiagContext fetch_diag{};
      fetch_diag.stage = uint8_t(s);
      fetch_diag.slot = uint8_t(tb.fetch_constant);
      fetch_diag.vs_hash = vs.ucode_hash;
      fetch_diag.ps_hash = ps.ucode_hash;
      const TextureHandle h =
          texture_manager_->ResolveFetchConstant(fetch, cmd, open_submission_, &fetch_diag);
      ++perf_.texture_bindings;
      if (log_draw) {
        const FetchExtent extent = GetFetchExtent(fetch);
        REXLOG_INFO(
            "  tex {} fc{} base=0x{:08X} fmt={} dim={} {}x{}x{} mips={} exp_adj={} signs={}{}{}{} "
            "swz=0x{:X} pitch={} mip_addr=0x{:05X} mip_min={} tiled={} packed={} stacked={} "
            "-> {} host_fmt={}",
            s ? "ps" : "vs", tb.fetch_constant, fetch.base_address << 12, uint32_t(fetch.format),
            uint32_t(fetch.dimension), extent.width, extent.height, extent.depth,
            fetch.mip_max_level, int32_t(fetch.exp_adjust), uint32_t(fetch.sign_x),
            uint32_t(fetch.sign_y), uint32_t(fetch.sign_z), uint32_t(fetch.sign_w),
            fetch.swizzle, uint32_t(fetch.pitch), uint32_t(fetch.mip_address),
            uint32_t(fetch.mip_min_level), uint32_t(fetch.tiled), uint32_t(fetch.packed_mips),
            uint32_t(fetch.stacked), h.is_valid ? "ok" : "INVALID", int(h.host_format_unsigned));
        if (!h.is_valid) {
          REXLOG_INFO("    raw type={} dwords={:08X} {:08X} {:08X} {:08X} {:08X} {:08X}",
                      uint32_t(fetch.type), fetch.dword_0, fetch.dword_1, fetch.dword_2,
                      fetch.dword_3, fetch.dword_4, fetch.dword_5);
        }
      }
      if (log_draw && s == 1 && !has_ps_tex0) {
        has_ps_tex0 = true;
        ps_tex0_fmt = uint32_t(fetch.format);
        ps_tex0_fetch_swz = fetch.swizzle;
        if (h.is_valid) {
          ps_tex0_w = h.width;
          ps_tex0_h = h.height;
          ps_tex0_host_swz = h.host_swizzle;
        }
      }
      if (h.is_valid) {
        bool dim_ok = false;
        switch (tb.dimension) {
          case xenos::FetchOpDimension::k1D:
          case xenos::FetchOpDimension::k2D:
            dim_ok = h.dimension == xenos::DataDimension::k1D ||
                     h.dimension == xenos::DataDimension::k2DOrStacked;
            break;
          case xenos::FetchOpDimension::k3DOrStacked:
            dim_ok = h.dimension == xenos::DataDimension::k3D;
            break;
          case xenos::FetchOpDimension::kCube:
            dim_ok = h.dimension == xenos::DataDimension::kCube;
            break;
        }
        if (dim_ok) {
          view = tb.is_signed ? (h.view_signed ? h.view_signed : h.view_unsigned)
                              : (h.view_unsigned ? h.view_unsigned : h.view_signed);
          sys_in.texture_host_swizzles[tb.fetch_constant] = uint16_t(h.host_swizzle);
          sys_in.texture_swizzled_signs[tb.fetch_constant] = h.swizzled_signs;
          resolved_valid_mask |= uint32_t(1) << tb.fetch_constant;
          resolved_mip_min[tb.fetch_constant] = h.mip_min_level;
          resolved_mip_max[tb.fetch_constant] = h.mip_max_level;
          if (h.scale_x > 1u || h.scale_y > 1u) {
            sys_in.textures_resolution_scaled |= uint32_t(1) << tb.fetch_constant;
          }
        }
      }
      if (view == VK_NULL_HANDLE) {
        sys_in.texture_swizzled_signs[tb.fetch_constant] = texture_util::SwizzleSigns(fetch);
        switch (tb.dimension) {
          case xenos::FetchOpDimension::k3DOrStacked:
            view = null_3d_.view;
            break;
          case xenos::FetchOpDimension::kCube:
            view = null_cube_.view;
            break;
          default:
            view = null_2d_array_.view;
            break;
        }
      }
      if (stage_bindings[s].image_count < 32u) {
        stage_bindings[s].images[stage_bindings[s].image_count++] = {
            VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      }
    }
    lap.Mark(PerfStage::kTextures);
    for (const auto& sb : shader->GetSamplerBindingsAfterTranslation()) {
      const xenos::xe_gpu_texture_fetch_t fetch = sd.GetTextureFetch(sb.fetch_constant);
      uint32_t mip_min = 0, mip_max = 0;
      if (resolved_valid_mask & (uint32_t(1) << sb.fetch_constant)) {
        mip_min = resolved_mip_min[sb.fetch_constant];
        mip_max = resolved_mip_max[sb.fetch_constant];
      } else {
        texture_util::GetSubresourcesFromFetchConstant(fetch, nullptr, nullptr, nullptr, nullptr,
                                                       nullptr, &mip_min, &mip_max);
      }
      const VkSampler sampler = pipeline_cache_->GetSampler(
          BuildSamplerKey(fetch, sb, props, aniso_override_, mip_min, mip_max,
                          (is_scene_3d_draw && s == 1u) ? scene_mip_lod_bias_q8_ : 0u));
      if (sampler == VK_NULL_HANDLE) {
        return DrawResult::kFailed;
      }
      if (stage_bindings[s].sampler_count < 32u) {
        stage_bindings[s].samplers[stage_bindings[s].sampler_count++] = {
            sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
      }
    }
    lap.Mark(PerfStage::kSamplers);
  }
  sys_in.used_texture_mask = used_texture_mask;

  const PipelineLayoutEntry* layout = dse->layout;

  VkDescriptorSet texture_sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  for (uint32_t s = 0; s < 2; ++s) {
    const StageBindings& b = stage_bindings[s];
    if (b.image_count == 0u && b.sampler_count == 0u) {
      continue;
    }
    VkDescriptorSetLayout set_layout = s ? layout->textures_pixel : layout->textures_vertex;
    uint64_t h1 = uint64_t(set_layout) ^ (uint64_t(b.image_count) << 32) ^ uint64_t(b.sampler_count);
    uint64_t h2 = h1 * 0x9E3779B97F4A7C15ull + 0xBF58476D1CE4E5B9ull;
    for (uint32_t i = 0; i < b.image_count; ++i) {
      const uint64_t v = uint64_t(b.images[i].imageView);
      h1 = (h1 ^ v) * 0xBF58476D1CE4E5B9ull;
      h1 ^= h1 >> 27;
      h2 = (h2 ^ (v + uint64_t(i))) * 0x94D049BB133111EBull;
      h2 ^= h2 >> 31;
    }
    for (uint32_t i = 0; i < b.sampler_count; ++i) {
      const uint64_t v = uint64_t(b.samplers[i].sampler);
      h1 = (h1 ^ v) * 0xBF58476D1CE4E5B9ull;
      h1 ^= h1 >> 27;
      h2 = (h2 ^ (v + uint64_t(i) * 17u)) * 0x94D049BB133111EBull;
      h2 ^= h2 >> 31;
    }
    h1 ^= h1 >> 31;
    h2 ^= h2 >> 31;

    const uint32_t base_idx = uint32_t(h1) & (kTexSetCacheSize - 1u);
    uint32_t insert_slot = base_idx;
    bool hit = false;
    for (uint32_t p = 0; p < 4u; ++p) {
      TexSetCacheEntry& e = tex_set_cache_[(base_idx + p) & (kTexSetCacheSize - 1u)];
      if (e.gen != tex_set_cache_gen_) {
        insert_slot = (base_idx + p) & (kTexSetCacheSize - 1u);
        break;
      }
      if (e.h1 == h1 && e.h2 == h2) {
        texture_sets[s] = e.set;
        hit = true;
        break;
      }
    }
    if (hit) {
      continue;
    }

    VkDescriptorSetAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc_info.descriptorPool = slot.transient_pool;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &set_layout;
    const VkResult res = dfn.vkAllocateDescriptorSets(device, &alloc_info, &texture_sets[s]);
    if (res != VK_SUCCESS) {
      return DrawResult::kOutOfSpace;
    }
    VkWriteDescriptorSet writes[2] = {};
    uint32_t write_count = 0;
    if (b.image_count > 0u) {
      VkWriteDescriptorSet& w = writes[write_count++];
      w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w.dstSet = texture_sets[s];
      w.dstBinding = 0;
      w.descriptorCount = b.image_count;
      w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
      w.pImageInfo = b.images.data();
    }
    if (b.sampler_count > 0u) {
      VkWriteDescriptorSet& w = writes[write_count++];
      w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w.dstSet = texture_sets[s];
      w.dstBinding = b.image_count;
      w.descriptorCount = b.sampler_count;
      w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
      w.pImageInfo = b.samplers.data();
    }
    dfn.vkUpdateDescriptorSets(device, write_count, writes, 0, nullptr);
    tex_set_cache_[insert_slot] = {h1, h2, tex_set_cache_gen_, texture_sets[s]};
  }
  lap.Mark(PerfStage::kDescriptors);

  // --- Indices -----------------------------------------------------------------
  ResolvedIndexBuffer ib{};
  bool host_indexed = false;
  if (req.kind == DrawKind::kIndexed) {
    const auto mode_cntl = regs.Get<reg::PA_SU_SC_MODE_CNTL>();
    const xenos::Endian endian = xenos::Endian((ib_common >> 29) & 3u);
    const uint32_t phys =
        GuestToPhysical(ib_addr) + req.start * (index_32bit ? 4u : 2u);
    const uint8_t* src = memory_->TranslatePhysical<const uint8_t*>(phys);
    if (!buffer_manager_->ResolveIndexedDraw(
            src, phys, index_32bit, endian, req.count, req.prim, mode_cntl.multi_prim_ib_ena != 0,
            regs[rex::graphics::XE_GPU_REG_VGT_MULTI_PRIM_IB_RESET_INDX], ib)) {
      return DrawResult::kOutOfSpace;
    }
    host_indexed = true;
  } else if (PrimitiveNeedsHostIndices(req.prim)) {
    if (!buffer_manager_->ResolveAutoIndices(req.count, req.prim, ib)) {
      return DrawResult::kOutOfSpace;
    }
    host_indexed = true;
  } else {
    ib.conv.host_index_count = req.count;
    ib.conv.host_prim = req.prim;
    ib.conv.min_index = 0;
    ib.conv.max_index = req.count - 1u;
  }
  const IndexConversionResult& conv = ib.conv;
  if (host_indexed) {
    perf_.index_bytes +=
        uint64_t(conv.host_index_count) * (ib.index_type == VK_INDEX_TYPE_UINT16 ? 2u : 4u);
  }
  lap.Mark(PerfStage::kIndexConvert);
  if (!conv.host_index_count) {
    return DrawResult::kSkipped;
  }
  ++stats_.host_topology_counts[uint32_t(HostTopology(conv.host_prim)) & 31u];
  if (conv.restart) {
    ++stats_.restart_draws;
  }
  if (conv.reset_index_seen) {
    ++stats_.reset_index_seen_draws;
  }

  // --- Vertex data --------------------------------------------------------------
  VkDeviceSize up_offset = UINT64_MAX;
  uint32_t up_bytes = 0;
  // Guest vertices [vertex_min, vertex_max] referenced by this draw: the translated VS
  // fetches clamp(index + vertex_base_index, VGT_MIN_VTX_INDX, VGT_MAX_VTX_INDX), so only
  // that part of each dynamic vertex buffer has to be copied into the transient ring.
  bool have_vertex_range = false;
  uint32_t vertex_min = 0, vertex_max = 0;
  if (conv.min_index <= conv.max_index) {
    const int64_t lo = int64_t(conv.min_index) + vertex_base_index;
    const int64_t hi = int64_t(conv.max_index) + vertex_base_index;
    if (lo >= 0 && hi <= int64_t(UINT32_MAX)) {
      const uint32_t max_reg = regs[rex::graphics::XE_GPU_REG_VGT_MAX_VTX_INDX];
      const uint32_t clamp_max = max_reg ? max_reg : 0xFFFFFFu;
      const uint32_t clamp_min =
          std::min(regs[rex::graphics::XE_GPU_REG_VGT_MIN_VTX_INDX], clamp_max);
      vertex_min = std::clamp(uint32_t(lo), clamp_min, clamp_max);
      vertex_max = std::clamp(uint32_t(hi), clamp_min, clamp_max);
      have_vertex_range = true;
    }
  }
  struct DiagVbInfo {
    uint8_t fc = 0;
    uint32_t guest_phys = 0;
    uint32_t stride_bytes = 0;
    uint32_t size_bytes = 0;
    bool is_static = false;
    uint64_t vhash = 0;
  };
  std::array<DiagVbInfo, 16> diag_vbs{};
  uint32_t diag_vb_count = 0;
  auto fnv1a_64 = [](const uint8_t* ptr, uint32_t len) noexcept -> uint64_t {
    uint64_t h = 14695981039346656037ull;
    if (!ptr || len == 0u) {
      return h;
    }
    for (uint32_t i = 0; i < len; ++i) {
      h ^= ptr[i];
      h *= 1099511628211ull;
    }
    return h;
  };
  for (const VFetchSpec& spec : dse->vfetch_specs) {
    const uint32_t vfetch_index = spec.fetch_constant;
    xenos::xe_gpu_vertex_fetch_t f = sd.GetVertexFetch(vfetch_index);
    if (req.kind == DrawKind::kUP && vfetch_index == 95u) {
      if (up_offset == UINT64_MAX) {
        up_bytes = req.count * req.up_stride;
        uint8_t* dst =
            buffer_manager_->AllocateVbTransient(std::max(up_bytes, 4u), 256, up_offset);
        if (!dst) {
          return DrawResult::kOutOfSpace;
        }
        std::memcpy(dst, rex::memory::GuestPtr<const uint8_t*>(base, req.up_data), up_bytes);
      }
      if (log_obj_mv && is_scene_3d_draw && diag_vb_count < diag_vbs.size()) {
        const uint8_t* up_src = rex::memory::GuestPtr<const uint8_t*>(base, req.up_data);
        diag_vbs[diag_vb_count++] = {
            uint8_t(vfetch_index),
            req.up_data,
            req.up_stride,
            up_bytes,
            false,
            fnv1a_64(up_src, std::min(up_bytes, 4096u)),
        };
      }
      f.type = xenos::FetchConstantType::kVertex;
      f.address = uint32_t(up_offset >> 2);
      f.endian = xenos::Endian::k8in32;
      f.size = ((up_bytes + 3u) >> 2) & 0xFFFFFFu;
    } else {
      if (f.type != xenos::FetchConstantType::kVertex) {
        if (warned_keys_.insert(0x300000000ull | f.dword_0).second) {
          REXLOG_WARN("NativeRenderer: vertex fetch {} has type {} ({:08X} {:08X}), skipping",
                      vfetch_index, uint32_t(f.type), f.dword_0, f.dword_1);
        }
        ++stats_.draws_failed;
        return DrawResult::kSkipped;
      }
      const uint32_t phys = (f.address << 2) & 0x1FFFFFFFu;
      uint32_t bytes = f.size << 2;
      bytes = std::min<uint32_t>(bytes, 16u * 1024u * 1024u);
      bytes = std::min<uint32_t>(bytes, 0x20000000u - phys);
      VkDeviceSize off = 0;
      if (bytes) {
        const uint8_t* src = memory_->TranslatePhysical<const uint8_t*>(phys);
        uint32_t range_start = 0, range_end = 0;
        bool in_range = false;
        ++perf_.vertex_streams;
        perf_.vertex_full_bytes += bytes;
        if (have_vertex_range && spec.range_boundable) {
          const int64_t lo = int64_t(vertex_min) * spec.min_stride_words + spec.min_offset_words;
          const int64_t hi =
              int64_t(vertex_max) * spec.max_stride_words + spec.max_offset_words + 4;
          if (lo <= hi && lo >= 0 && hi * 4 <= int64_t(UINT32_MAX) &&
              uint32_t(lo * 4) < bytes) {
            range_start = uint32_t(lo * 4);
            range_end = std::min(uint32_t(hi * 4), bytes);
            in_range = true;
            ++perf_.vertex_range_streams;
          }
        }
        if (!buffer_manager_->ResolveVertexBuffer(src, phys, bytes, in_range, range_start,
                                                  range_end, off)) {
          return DrawResult::kOutOfSpace;
        }
        if (log_obj_mv && is_scene_3d_draw && diag_vb_count < diag_vbs.size()) {
          uint32_t stride_bytes =
              spec.max_stride_words > 0 ? uint32_t(spec.max_stride_words * 4) : 0u;
          if (vs.shader) {
            for (const auto& vb : vs.shader->vertex_bindings()) {
              if (vb.fetch_constant == vfetch_index && vb.stride_words > 0) {
                stride_bytes = vb.stride_words * 4u;
                break;
              }
            }
          }
          const uint32_t start_off = in_range ? range_start : 0u;
          const uint32_t avail =
              in_range ? (range_end > range_start ? range_end - range_start : 0u) : bytes;
          const uint32_t sample_len = std::min(avail, 4096u);
          diag_vbs[diag_vb_count++] = {
              uint8_t(vfetch_index),
              phys,
              stride_bytes,
              bytes,
              off < BufferManager::kVbStaticSize,
              fnv1a_64(src + start_off, sample_len),
          };
        }
      } else if (log_obj_mv && is_scene_3d_draw && diag_vb_count < diag_vbs.size()) {
        uint32_t stride_bytes =
            spec.max_stride_words > 0 ? uint32_t(spec.max_stride_words * 4) : 0u;
        if (vs.shader) {
          for (const auto& vb : vs.shader->vertex_bindings()) {
            if (vb.fetch_constant == vfetch_index && vb.stride_words > 0) {
              stride_bytes = vb.stride_words * 4u;
              break;
            }
          }
        }
        diag_vbs[diag_vb_count++] = {uint8_t(vfetch_index), phys, stride_bytes, 0u, true,
                                     14695981039346656037ull};
      }
      f.address = uint32_t(off >> 2);
    }
    sd.SetVertexFetch(vfetch_index, f);
  }

  lap.Mark(PerfStage::kVertexUpload);

  // --- Constants ---------------------------------------------------------------
  draw_util::ViewportInfo viewport_info;
  draw_util::GetHostViewportInfo(regs, draw_scale.x, draw_scale.y, false,
                                 props.maxViewportDimensions[0], props.maxViewportDimensions[1],
                                 true, normalized_depth, false, false,
                                 ps.shader && ps.shader->writes_depth(), viewport_info);
  sys_in.primitive_polygonal = primitive_polygonal;
  sys_in.primitive_line = draw_util::IsPrimitiveLine(regs);
  sys_in.vertex_base_index = vertex_base_index;
  sys_in.draw_scale_x = draw_scale.x;
  sys_in.draw_scale_y = draw_scale.y;
  sys_in.viewport = viewport_info;
  sys_in.normalized_depth_control = normalized_depth;
  if (is_scene_3d_draw && scene_host_extent_.width > 0u && scene_host_extent_.height > 0u) {
    ++stats_.jittered_draws;
    // DLSS convention (Programming Guide 3.7.2/3.7.3): the jitter passed to the upscaler is the
    // displacement applied to the projection, in input pixels with +Y down. Host Vulkan NDC is
    // Y-down too, so geometry moves by +jitter pixels and pixel centers sample the unjittered
    // scene at (center - jitter).
    sys_in.jitter_ndc_x = 2.0f * frame_jitter_x_ / float(scene_host_extent_.width);
    sys_in.jitter_ndc_y = 2.0f * frame_jitter_y_ / float(scene_host_extent_.height);
  }
  SpirvShaderTranslator::SystemConstants system_constants;
  sd.BuildSystemConstants(sys_in, system_constants);

  uint32_t dynamic_offsets[SpirvShaderTranslator::kConstantBufferCount] = {};
  auto upload_float_stage = [&](uint32_t stage_idx, const FloatPackPlan& plan,
                                const std::array<std::array<float, 4>, 256>& bank,
                                std::array<uint64_t, 4>& dirty_bits,
                                uint32_t& out_offset) -> bool {
    FloatBankUploadCache& fcache = last_float_upload_[stage_idx];
    if (fcache.submission == open_submission_ && fcache.plan_id == dse->plan_id) {
      const uint64_t dirty_overlap =
          (dirty_bits[0] & plan.used_mask[0]) | (dirty_bits[1] & plan.used_mask[1]) |
          (dirty_bits[2] & plan.used_mask[2]) | (dirty_bits[3] & plan.used_mask[3]);
      if (dirty_overlap == 0ull) {
        out_offset = fcache.offset;
        return true;
      }
    }
    const uint32_t byte_size = std::max<uint32_t>(plan.packed_count, 1u) * 16u;
    VkDeviceSize off = 0;
    uint8_t* dst = buffer_manager_->Allocate(byte_size, uniform_alignment_, off);
    if (!dst) {
      return false;
    }
    if (plan.packed_count == 0u) {
      std::memset(dst, 0, 16u);
    } else {
      for (const FloatCopySpan& sp : plan.spans) {
        std::memcpy(dst + size_t(sp.dst_pos) * 16u, bank[sp.src_reg].data(),
                    size_t(sp.reg_count) * 16u);
      }
      for (const PackedLiteralOverride& lit : plan.literals) {
        std::memcpy(dst + size_t(lit.dst_pos) * 16u, lit.value.data(), 16u);
      }
    }
    perf_.constant_bytes += byte_size;
    dirty_bits = {};
    fcache.plan_id = dse->plan_id;
    fcache.submission = open_submission_;
    fcache.offset = uint32_t(off);
    fcache.byte_size = byte_size;
    out_offset = uint32_t(off);
    return true;
  };
  if (!upload_float_stage(0u, dse->vs_float_plan, vs_float_consts_, vs_float_dirty_,
                          dynamic_offsets[SpirvShaderTranslator::kConstantBufferFloatVertex]) ||
      !upload_float_stage(1u, dse->ps_float_plan, ps_float_consts_, ps_float_dirty_,
                          dynamic_offsets[SpirvShaderTranslator::kConstantBufferFloatPixel])) {
    return DrawResult::kOutOfSpace;
  }

  lap.Mark(PerfStage::kConstantPack);

  if (!UploadConstantLocked(constant_caches_[SpirvShaderTranslator::kConstantBufferSystem],
                            &system_constants, sizeof(system_constants),
                            dynamic_offsets[SpirvShaderTranslator::kConstantBufferSystem]) ||
      !UploadConstantLocked(constant_caches_[SpirvShaderTranslator::kConstantBufferBoolLoop],
                            sd.bool_loop_constants().data(), sizeof(uint32_t) * 40,
                            dynamic_offsets[SpirvShaderTranslator::kConstantBufferBoolLoop]) ||
      !UploadConstantLocked(constant_caches_[SpirvShaderTranslator::kConstantBufferFetch],
                            sd.fetch_constants().data(), sizeof(uint32_t) * 192,
                            dynamic_offsets[SpirvShaderTranslator::kConstantBufferFetch])) {
    return DrawResult::kOutOfSpace;
  }
  lap.Mark(PerfStage::kConstantUpload);

  // --- Pass attachments -------------------------------------------------------------
  // With --ssx_native_pass_merge a draw that needs only some of the active pass's
  // attachments (depth test off, or color writes masked) stays in that pass; the unused
  // attachment is carried along with depth test off / color write mask 0. The pipeline
  // formats must match the pass's attachments.
  RenderTarget* pass_color = color_rt;
  RenderTarget* pass_depth = depth_rt;
  if (pass_merge_ && WidenToCurrentPassLocked(pass_color, pass_depth) && perf_on_) {
    ++perf_.merged_draws;
  }

  // --- Pipeline ------------------------------------------------------------------
  const auto pa_su_sc_mode_cntl = regs.Get<reg::PA_SU_SC_MODE_CNTL>();
  uint32_t polygon_mode = VK_POLYGON_MODE_FILL;
  uint32_t cull_mode = 0;
  bool front_face_cw = false;
  if (primitive_polygonal) {
    cull_mode = (pa_su_sc_mode_cntl.cull_front ? VK_CULL_MODE_FRONT_BIT : 0u) |
                (pa_su_sc_mode_cntl.cull_back ? VK_CULL_MODE_BACK_BIT : 0u);
    front_face_cw = pa_su_sc_mode_cntl.face != 0;
    if (props.fillModeNonSolid &&
        pa_su_sc_mode_cntl.poly_mode == xenos::PolygonModeEnable::kDualMode) {
      xenos::PolygonType polygon_type = xenos::PolygonType::kTriangles;
      if (!pa_su_sc_mode_cntl.cull_front) {
        polygon_type = std::min(polygon_type, pa_su_sc_mode_cntl.polymode_front_ptype);
      }
      if (!pa_su_sc_mode_cntl.cull_back) {
        polygon_type = std::min(polygon_type, pa_su_sc_mode_cntl.polymode_back_ptype);
      }
      if (polygon_type != xenos::PolygonType::kTriangles) {
        polygon_mode = VK_POLYGON_MODE_LINE;
      }
    }
  }
  const bool depth_clamp = props.depthClamp && regs.Get<reg::PA_CL_CLIP_CNTL>().clip_disable;
  bool depth_test = false;
  bool depth_write = false;
  uint32_t depth_compare = uint32_t(VK_COMPARE_OP_ALWAYS);
  bool stencil_test = false;
  uint32_t stencil_front_ops[4] = {};
  uint32_t stencil_back_ops[4] = {};
  uint32_t depth_format = 0;
  if (depth_rt) {
    depth_test = true;
    if (normalized_depth.z_enable) {
      depth_write = normalized_depth.z_write_enable != 0;
      depth_compare = uint32_t(normalized_depth.zfunc);
    }
    if (normalized_depth.stencil_enable) {
      stencil_test = true;
      stencil_front_ops[0] = uint32_t(normalized_depth.stencilfail);
      stencil_front_ops[1] = uint32_t(normalized_depth.stencilzpass);
      stencil_front_ops[2] = uint32_t(normalized_depth.stencilzfail);
      stencil_front_ops[3] = uint32_t(normalized_depth.stencilfunc);
      if (primitive_polygonal && normalized_depth.backface_enable) {
        stencil_back_ops[0] = uint32_t(normalized_depth.stencilfail_bf);
        stencil_back_ops[1] = uint32_t(normalized_depth.stencilzpass_bf);
        stencil_back_ops[2] = uint32_t(normalized_depth.stencilzfail_bf);
        stencil_back_ops[3] = uint32_t(normalized_depth.stencilfunc_bf);
      } else {
        std::memcpy(stencil_back_ops, stencil_front_ops, sizeof(stencil_back_ops));
      }
    }
  }
  if (pass_depth) {
    depth_format = uint32_t(pass_depth->format);
  }
  uint32_t color_format = 0;
  uint32_t color_write_mask = 0;
  bool blend_enable = false;
  uint32_t blend_params[6] = {};
  if (pass_color) {
    color_format = uint32_t(pass_color->format);
  }
  if (color_rt) {
    color_write_mask = color_mask & 0xFu;
    if (color_write_mask) {
      const auto blend = regs.Get<reg::RB_BLENDCONTROL>(reg::RB_BLENDCONTROL::rt_register_indices[0]);
      blend_params[0] = uint32_t(ToVkBlendFactor(blend.color_srcblend));
      blend_params[1] = uint32_t(ToVkBlendFactor(blend.color_destblend));
      blend_params[2] = uint32_t(ToVkBlendOp(blend.color_comb_fcn));
      blend_params[3] = uint32_t(ToVkBlendFactor(blend.alpha_srcblend));
      blend_params[4] = uint32_t(ToVkBlendFactor(blend.alpha_destblend));
      blend_params[5] = uint32_t(ToVkBlendOp(blend.alpha_comb_fcn));
      blend_enable =
          !(blend_params[0] == VK_BLEND_FACTOR_ONE && blend_params[1] == VK_BLEND_FACTOR_ZERO &&
            blend_params[2] == VK_BLEND_OP_ADD && blend_params[3] == VK_BLEND_FACTOR_ONE &&
            blend_params[4] == VK_BLEND_FACTOR_ZERO && blend_params[5] == VK_BLEND_OP_ADD);
    }
  }
  const uint32_t samples = uint32_t(color_rt ? color_rt->samples : depth_rt->samples);
  const PipelineKey key = PipelineKey::Pack(
      dse->vs_module_id, dse->ps_module_id, dse->layout->id, uint32_t(HostTopology(conv.host_prim)),
      conv.restart, polygon_mode, cull_mode, front_face_cw, depth_clamp, false, depth_test,
      depth_write, stencil_test, blend_enable, depth_compare, stencil_front_ops, stencil_back_ops,
      blend_params, color_write_mask, samples, color_format, depth_format);
  const VkPipeline pipeline = pipeline_cache_->GetPipeline(key);
  if (pipeline == VK_NULL_HANDLE) {
    return DrawResult::kFailed;
  }
  lap.Mark(PerfStage::kPipeline);

  // --- Record ------------------------------------------------------------------
  const auto stencil_front = regs.Get<reg::RB_STENCILREFMASK>();
  const auto stencil_back =
      (primitive_polygonal && normalized_depth.backface_enable)
          ? regs.Get<reg::RB_STENCILREFMASK>(rex::graphics::XE_GPU_REG_RB_STENCILREFMASK_BF)
          : stencil_front;
  auto face_writes_stencil = [](const uint32_t ops[4], uint32_t write_mask) {
    return write_mask != 0u &&
           (ops[0] != VK_STENCIL_OP_KEEP || ops[1] != VK_STENCIL_OP_KEEP ||
            ops[2] != VK_STENCIL_OP_KEEP);
  };
  const bool stencil_written =
      depth_rt && normalized_depth.stencil_enable &&
      (face_writes_stencil(stencil_front_ops, stencil_front.stencilwritemask) ||
       (primitive_polygonal && normalized_depth.backface_enable &&
        face_writes_stencil(stencil_back_ops, stencil_back.stencilwritemask)));
  const bool depth_written =
      depth_rt && normalized_depth.z_enable && normalized_depth.z_write_enable;
  draw_util::Scissor scissor;
  draw_util::GetScissor(regs, scissor);
  scissor.offset[0] *= draw_scale.x;
  scissor.offset[1] *= draw_scale.y;
  scissor.extent[0] *= draw_scale.x;
  scissor.extent[1] *= draw_scale.y;
  bool full_color_overwrite = false;
  if (color_rt && !blend_enable && color_write_mask == 0xFu &&
      viewport_info.xy_offset[0] <= 0 && viewport_info.xy_offset[1] <= 0 &&
      viewport_info.xy_offset[0] + int32_t(viewport_info.xy_extent[0]) >=
          int32_t(color_rt->width) &&
      viewport_info.xy_offset[1] + int32_t(viewport_info.xy_extent[1]) >=
          int32_t(color_rt->height) &&
      scissor.offset[0] == 0u && scissor.offset[1] == 0u &&
      scissor.extent[0] >= color_rt->width && scissor.extent[1] >= color_rt->height) {
    full_color_overwrite = true;
  }
  const AliasOp color_op =
      full_color_overwrite ? AliasOp::kDrawPossibleOverwrite : AliasOp::kDrawRead;
  // kEdramOptScissorSync: guest pixels of the color target this draw can touch (the
  // scissor bounds rasterization); an empty rectangle when it does not use color.
  GuestRect2D color_touch{};
  const GuestRect2D* color_touch_ptr = nullptr;
  if (pass_color && (render_target_manager_->opt() & kEdramOptScissorSync)) {
    if (!color_rt) {
      color_touch_ptr = &color_touch;
    } else if (draw_scale.x == color_rt->scale_x && draw_scale.y == color_rt->scale_y) {
      const uint32_t sx = std::max(color_rt->scale_x, 1u);
      const uint32_t sy = std::max(color_rt->scale_y, 1u);
      color_touch.x1 = int32_t(std::min(scissor.offset[0] / sx, color_rt->guest_width));
      color_touch.y1 = int32_t(std::min(scissor.offset[1] / sy, color_rt->guest_height));
      color_touch.x2 = int32_t(std::min((scissor.offset[0] + scissor.extent[0] + sx - 1u) / sx,
                                        color_rt->guest_width));
      color_touch.y2 = int32_t(std::min((scissor.offset[1] + scissor.extent[1] + sy - 1u) / sy,
                                        color_rt->guest_height));
      color_touch_ptr = &color_touch;
    }
  }
  // kEdramOptSkipOverwrittenReinterpret(Tested): guest pixels this draw overwrites when it
  // begins a pass (viewport and scissor; no blending, all channels, nothing that can drop
  // pixels besides, with the second bit, the depth / stencil test).
  GuestRect2D color_overwrite{};
  const GuestRect2D* color_overwrite_ptr = nullptr;
  const uint32_t edram_opt = render_target_manager_->opt();
  if (color_rt &&
      (edram_opt & (kEdramOptSkipOverwrittenReinterpret |
                    kEdramOptSkipOverwrittenReinterpretTested)) &&
      !blend_enable && color_write_mask == 0xFu &&
      draw_scale.x == color_rt->scale_x && draw_scale.y == color_rt->scale_y &&
      !(ps.shader && ps.shader->kills_pixels())) {
    const auto color_control = regs.Get<reg::RB_COLORCONTROL>();
    const bool alpha_drops =
        (color_control.alpha_test_enable &&
         color_control.alpha_func != rex::graphics::xenos::CompareFunction::kAlways) ||
        color_control.alpha_to_mask_enable;
    // depth_test is set whenever a depth target is bound; only a real compare drops pixels.
    const bool tested =
        stencil_test ||
        (depth_rt && normalized_depth.z_enable &&
         normalized_depth.zfunc != rex::graphics::xenos::CompareFunction::kAlways);
    if (!alpha_drops &&
        (edram_opt & (tested ? kEdramOptSkipOverwrittenReinterpretTested
                             : kEdramOptSkipOverwrittenReinterpret))) {
      const int64_t hx1 = std::max<int64_t>(viewport_info.xy_offset[0], scissor.offset[0]);
      const int64_t hy1 = std::max<int64_t>(viewport_info.xy_offset[1], scissor.offset[1]);
      const int64_t hx2 = std::min<int64_t>(
          int64_t(viewport_info.xy_offset[0]) + int64_t(viewport_info.xy_extent[0]),
          int64_t(scissor.offset[0]) + int64_t(scissor.extent[0]));
      const int64_t hy2 = std::min<int64_t>(
          int64_t(viewport_info.xy_offset[1]) + int64_t(viewport_info.xy_extent[1]),
          int64_t(scissor.offset[1]) + int64_t(scissor.extent[1]));
      if (hx2 > hx1 && hy2 > hy1 && hx1 >= 0 && hy1 >= 0) {
        // Inward rounding to guest pixels.
        const int64_t sx = std::max(color_rt->scale_x, 1u);
        const int64_t sy = std::max(color_rt->scale_y, 1u);
        color_overwrite.x1 = int32_t((hx1 + sx - 1) / sx);
        color_overwrite.y1 = int32_t((hy1 + sy - 1) / sy);
        color_overwrite.x2 = int32_t(hx2 / sx);
        color_overwrite.y2 = int32_t(hy2 / sy);
        if (color_overwrite.x2 > color_overwrite.x1 && color_overwrite.y2 > color_overwrite.y1) {
          color_overwrite_ptr = &color_overwrite;
        }
      }
    }
  }
  lap.Mark(PerfStage::kRecord);
  if (!BeginRenderingLocked(pass_color, color_rt != nullptr, color_op, pass_depth, depth_written,
                            stencil_written, color_touch_ptr, color_overwrite_ptr)) {
    return DrawResult::kFailed;
  }
  if (scene_split_active_ && frame_phase_ == FramePhase::kScene && depth_written && depth_rt &&
      depth_rt->samples == VK_SAMPLE_COUNT_1_BIT && depth_rt->guest_width >= 1120u &&
      depth_rt->guest_height >= 584u && depth_rt->scale_x == scene_scale_ &&
      depth_rt->scale_y == scene_scale_) {
    last_scene_depth_rt_ = depth_rt;
  }
  if (log_obj_mv && frame_phase_ == FramePhase::kScene) {
    if (depth_rt && (depth_written || stencil_written)) {
      if (std::find(diag_scene_depth_rts_.begin(), diag_scene_depth_rts_.end(), depth_rt) ==
          diag_scene_depth_rts_.end()) {
        diag_scene_depth_rts_.push_back(depth_rt);
      }
      if (is_scene_3d_draw && depth_rt == last_scene_depth_rt_) {
        diag_scene_depth_last_write_draw_ = frame_draws_;
        diag_scene_depth_last_write_seq_ = depth_rt->write_seq;
        diag_depth_post_events_.clear();
      } else if (!is_scene_3d_draw && depth_rt == last_scene_depth_rt_ &&
                 diag_scene_depth_last_write_draw_ > 0) {
        char buf[48];
        std::snprintf(buf, sizeof(buf), "draw(%s%s)@d%llu", depth_written ? "D" : "",
                      stencil_written ? "S" : "", static_cast<unsigned long long>(frame_draws_));
        diag_depth_post_events_.emplace_back(buf);
      }
    }
    if (is_scene_3d_draw) {
      diag_scene_depth_last_3d_draw_ = frame_draws_;
      ++diag_scene_3d_draws_;
      if (diag_logged_vs_hashes_.insert(vs.ucode_hash).second) {
        std::string reg_str;
        int run_start = -1;
        for (uint32_t r = 0; r <= 256u; ++r) {
          const bool set =
              (r < 256u) &&
              ((dse->vs_float_plan.used_mask[r >> 6] & (1ull << (r & 63u))) != 0ull);
          if (set && run_start < 0) {
            run_start = int(r);
          } else if (!set && run_start >= 0) {
            if (!reg_str.empty()) reg_str += ',';
            if (int(r) - 1 == run_start) {
              reg_str += fmt::format("c{}", run_start);
            } else {
              reg_str += fmt::format("c{}..{}", run_start, int(r) - 1);
            }
            run_start = -1;
          }
        }
        std::string vb_spec_str;
        if (vs.shader) {
          for (const auto& vb : vs.shader->vertex_bindings()) {
            if (!vb_spec_str.empty()) vb_spec_str += ',';
            vb_spec_str += fmt::format("{}:{}", vb.fetch_constant, vb.stride_words * 4u);
          }
        }
        REXLOG_INFO("objmv_vs vs={:016X} dyn={} regs=[{}] vbs=[{}]", vs.ucode_hash,
                    dse->vs_float_plan.dynamic_addressing ? 1u : 0u, reg_str, vb_spec_str);
      }

      const uint64_t vs_m0 = dse->vs_float_plan.used_mask[0];
      const uint64_t vs_m1 = dse->vs_float_plan.used_mask[1];
      const bool vs_uses_w244 = (vs_m3 & (0x7ull << 52)) == (0x7ull << 52);
      const bool vs_uses_w180 = (vs_m2 & (0x7ull << 52)) == (0x7ull << 52);
      const uint64_t c150_200 = (vs_m2 >> 22) | ((vs_m3 & 0x1FFull) << 42);
      std::string cam_str;
      if (vs_uses_wvp) cam_str += 'W';
      if (vs_uses_proj) cam_str += 'P';
      if (vs_uses_view) cam_str += 'V';
      if (vs_uses_vp) cam_str += 'C';
      if (vs_uses_w244) cam_str += 'O';
      if (vs_uses_w180) cam_str += 'D';
      if (cam_str.empty()) cam_str = "-";

      auto fmt_float = [](float v) -> std::string {
        return std::isfinite(v) ? fmt::format("{:.7g}", v) : std::string("nan");
      };
      auto fmt_mat4 = [&](const std::array<float, 4>* rows) -> std::string {
        std::string s;
        s.reserve(160);
        for (int r = 0; r < 4; ++r) {
          for (int c = 0; c < 4; ++c) {
            if (r || c) s += ',';
            s += fmt_float(rows[r][c]);
          }
        }
        return s;
      };
      auto fmt_rt_tag = [](const RenderTarget* rt) -> std::string {
        if (!rt) {
          return "none";
        }
        return fmt::format("{:X}:{}:{}:{}x{}@{}", rt->key.edram_base, rt->key.format,
                           rt->key.msaa, rt->guest_width, rt->guest_height, rt->scale_x);
      };

      const char draw_kind = (req.kind == DrawKind::kIndexed) ? 'I'
                             : (req.kind == DrawKind::kAuto ? 'A' : 'U');
      const uint32_t ib_fmt =
          (req.kind == DrawKind::kIndexed) ? (index_32bit ? 32u : 16u) : 0u;
      const char ib_store =
          !host_indexed ? 'N' : (ib.buffer == buffer_manager_->current_buffer() ? 'T' : 'S');
      std::string vbs_str;
      for (uint32_t i = 0; i < diag_vb_count; ++i) {
        const DiagVbInfo& v = diag_vbs[i];
        if (i > 0) vbs_str += ',';
        vbs_str += fmt::format("{}:{:08X}:{}:{}:{}:{:016X}", v.fc, v.guest_phys, v.stride_bytes,
                               v.size_bytes, v.is_static ? 'S' : 'T', v.vhash);
      }

      std::string extras;
      extras += fmt::format(" c156={}", fmt_mat4(&vs_float_consts_[156]));
      if (vs_uses_w244) {
        extras += fmt::format(" c244={}", fmt_mat4(&vs_float_consts_[244]));
      }
      if (vs_uses_w180) {
        extras += fmt::format(" c180={}", fmt_mat4(&vs_float_consts_[180]));
      }
      if (vs_uses_proj) {
        extras += fmt::format(" c160={}", fmt_mat4(&vs_float_consts_[160]));
      }
      if (vs_uses_view) {
        extras += fmt::format(" c164={}", fmt_mat4(&vs_float_consts_[164]));
      }
      if (vs_uses_vp) {
        bool same_as_frame_vp = false;
        if (has_frame_scene_vp_) {
          same_as_frame_vp = true;
          for (int r = 0; r < 4 && same_as_frame_vp; ++r) {
            for (int c = 0; c < 4; ++c) {
              if (!(std::fabs(double(vs_float_consts_[192 + r][c]) - frame_scene_vp_[r][c]) <
                    1e-5)) {
                same_as_frame_vp = false;
                break;
              }
            }
          }
        }
        if (same_as_frame_vp) {
          extras += " vp=same";
        } else {
          extras += fmt::format(" c192={}", fmt_mat4(&vs_float_consts_[192]));
        }
      }
      if (vs_m0 & 1ull) {
        extras += fmt::format(" c0={},{},{},{}", fmt_float(vs_float_consts_[0][0]),
                              fmt_float(vs_float_consts_[0][1]),
                              fmt_float(vs_float_consts_[0][2]),
                              fmt_float(vs_float_consts_[0][3]));
      }
      if (dse->vs_float_plan.dynamic_addressing) {
        const uint64_t bhash =
            fnv1a_64(reinterpret_cast<const uint8_t*>(vs_float_consts_.data()), 150u * 16u);
        extras += fmt::format(" bhash={:016X}", bhash);
      } else {
        auto has_reg4 = [&](uint32_t r) {
          const uint32_t w = r >> 6;
          const uint32_t b = r & 63u;
          if (b <= 60u) {
            return (dse->vs_float_plan.used_mask[w] & (0xFull << b)) == (0xFull << b);
          }
          for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t rk = r + k;
            if (!(dse->vs_float_plan.used_mask[rk >> 6] & (1ull << (rk & 63u)))) {
              return false;
            }
          }
          return true;
        };
        auto is_affine_4x4 = [&](uint32_t r) {
          const auto* m = &vs_float_consts_[r];
          for (uint32_t i = 0; i < 4u; ++i) {
            for (uint32_t j = 0; j < 4u; ++j) {
              if (!std::isfinite(m[i][j])) {
                return false;
              }
            }
          }
          const bool col3_affine = std::fabs(m[0][3]) < 1e-3f && std::fabs(m[1][3]) < 1e-3f &&
                                   std::fabs(m[2][3]) < 1e-3f && std::fabs(m[3][3] - 1.0f) < 1e-3f;
          const bool row3_affine = std::fabs(m[3][0]) < 1e-3f && std::fabs(m[3][1]) < 1e-3f &&
                                   std::fabs(m[3][2]) < 1e-3f && std::fabs(m[3][3] - 1.0f) < 1e-3f;
          return col3_affine || row3_affine;
        };
        uint32_t extra_mats = 0;
        for (uint32_t r = 0; r <= 252u && extra_mats < 2u; ++r) {
          if ((r >= 156u && r <= 159u) || (r >= 160u && r <= 167u) ||
              (r >= 180u && r <= 183u) || (r >= 192u && r <= 195u) ||
              (r >= 244u && r <= 247u)) {
            continue;
          }
          if (has_reg4(r) && is_affine_4x4(r)) {
            extras += fmt::format(" cm{}={}", r, fmt_mat4(&vs_float_consts_[r]));
            ++extra_mats;
            r += 3u;
          }
        }
      }

      REXLOG_INFO(
          "objmv_draw f={} d={} sd={} sub={} vs={:016X} ps={:016X} dyn={} cam={} "
          "c150_200={:013X} cmask={:016X},{:016X},{:016X},{:016X} prim={} kind={} "
          "ib={:08X}/{}/{}/{}/{}/{} rt={} ds={} z={}{}{} bl={} vbs=[{}]{}",
          frame_index_, frame_draws_, diag_scene_3d_draws_, open_submission_, vs.ucode_hash,
          ps.ucode_hash, dse->vs_float_plan.dynamic_addressing ? 1u : 0u, cam_str, c150_200, vs_m0,
          vs_m1, vs_m2, vs_m3, uint32_t(req.prim), draw_kind, ib_addr, ib_fmt, req.count,
          req.start, vertex_base_index, ib_store, fmt_rt_tag(color_rt), fmt_rt_tag(depth_rt),
          normalized_depth.z_enable ? 1u : 0u, normalized_depth.z_write_enable ? 1u : 0u,
          uint32_t(normalized_depth.zfunc), blend_enable ? 1u : 0u, vbs_str, extras);
    } else if (clip_enabled && IsScreenProportionalSize(ref_rt->guest_width, ref_rt->guest_height) &&
               !vs_uses_camera &&
               (depth_written || (depth_rt && normalized_depth.z_enable))) {
      const uint64_t vs_m0 = dse->vs_float_plan.used_mask[0];
      const uint64_t vs_m1 = dse->vs_float_plan.used_mask[1];
      const uint64_t c150_200 = (vs_m2 >> 22) | ((vs_m3 & 0x1FFull) << 42);
      auto fmt_rt_tag = [](const RenderTarget* rt) -> std::string {
        if (!rt) {
          return "none";
        }
        return fmt::format("{:X}:{}:{}:{}x{}@{}", rt->key.edram_base, rt->key.format,
                           rt->key.msaa, rt->guest_width, rt->guest_height, rt->scale_x);
      };
      REXLOG_INFO(
          "objmv_noncam f={} d={} vs={:016X} ps={:016X} dyn={} c150_200={:013X} "
          "cmask={:016X},{:016X},{:016X},{:016X} rt={} ds={} z={}{}{} bl={}",
          frame_index_, frame_draws_, vs.ucode_hash, ps.ucode_hash,
          dse->vs_float_plan.dynamic_addressing ? 1u : 0u, c150_200, vs_m0, vs_m1, vs_m2, vs_m3,
          fmt_rt_tag(color_rt), fmt_rt_tag(depth_rt), normalized_depth.z_enable ? 1u : 0u,
          normalized_depth.z_write_enable ? 1u : 0u, uint32_t(normalized_depth.zfunc),
          blend_enable ? 1u : 0u);
    }
  }
  lap.Mark(PerfStage::kBeginRendering);
  RecordedDrawState& rec = recorded_;
  if (!rec.valid) {
    rec = RecordedDrawState{};
  }
  if (!rec.valid || rec.pipeline != pipeline) {
    dfn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    rec.pipeline = pipeline;
  }
  if (!rec.valid || !rec.shared_memory_bound) {
    dfn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout->layout, 0, 1,
                                &slot.shared_memory_set, 0, nullptr);
    rec.shared_memory_bound = true;
  }
  if (!rec.valid || !rec.constants_bound ||
      std::memcmp(rec.dynamic_offsets.data(), dynamic_offsets, sizeof(dynamic_offsets)) != 0) {
    dfn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout->layout, 1, 1,
                                &slot.constants_set, SpirvShaderTranslator::kConstantBufferCount,
                                dynamic_offsets);
    std::memcpy(rec.dynamic_offsets.data(), dynamic_offsets, sizeof(dynamic_offsets));
    rec.constants_bound = true;
  }
  if (!rec.valid || rec.textures_vertex_layout != layout->textures_vertex) {
    rec.textures_vertex_layout = layout->textures_vertex;
    rec.textures_pixel_layout = VK_NULL_HANDLE;
    rec.texture_sets[0] = VK_NULL_HANDLE;
    rec.texture_sets[1] = VK_NULL_HANDLE;
  }
  if (rec.textures_pixel_layout != layout->textures_pixel) {
    rec.textures_pixel_layout = layout->textures_pixel;
    rec.texture_sets[1] = VK_NULL_HANDLE;
  }
  for (uint32_t s = 0; s < 2u; ++s) {
    if (texture_sets[s] != VK_NULL_HANDLE && rec.texture_sets[s] != texture_sets[s]) {
      dfn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout->layout,
                                  SpirvShaderTranslator::kDescriptorSetTexturesVertex + s, 1,
                                  &texture_sets[s], 0, nullptr);
      rec.texture_sets[s] = texture_sets[s];
    }
  }

  VkViewport viewport;
  if (viewport_info.xy_extent[0] && viewport_info.xy_extent[1]) {
    viewport.x = float(viewport_info.xy_offset[0]);
    viewport.y = float(viewport_info.xy_offset[1]);
    viewport.width = float(viewport_info.xy_extent[0]);
    viewport.height = float(viewport_info.xy_extent[1]);
  } else {
    viewport.x = -1.0f;
    viewport.y = -1.0f;
    viewport.width = 1.0f;
    viewport.height = 1.0f;
  }
  viewport.minDepth = viewport_info.z_min;
  viewport.maxDepth = viewport_info.z_max;
  if (!rec.valid || std::memcmp(&rec.viewport, &viewport, sizeof(viewport)) != 0) {
    dfn.vkCmdSetViewport(cmd, 0, 1, &viewport);
    rec.viewport = viewport;
  }

  VkRect2D scissor_rect;
  scissor_rect.offset.x = int32_t(std::min(scissor.offset[0], render_area_.extent.width));
  scissor_rect.offset.y = int32_t(std::min(scissor.offset[1], render_area_.extent.height));
  scissor_rect.extent.width =
      std::min(scissor.extent[0], render_area_.extent.width - uint32_t(scissor_rect.offset.x));
  scissor_rect.extent.height =
      std::min(scissor.extent[1], render_area_.extent.height - uint32_t(scissor_rect.offset.y));
  if (debug_tiny_viewport_) {
    scissor_rect.offset = {0, 0};
    scissor_rect.extent = {1u, 1u};
  }
  if (!rec.valid || std::memcmp(&rec.scissor, &scissor_rect, sizeof(scissor_rect)) != 0) {
    dfn.vkCmdSetScissor(cmd, 0, 1, &scissor_rect);
    rec.scissor = scissor_rect;
  }

  float depth_bias_constant = 0.0f, depth_bias_slope = 0.0f;
  if (depth_rt &&
      (pa_su_sc_mode_cntl.poly_offset_front_enable ||
       pa_su_sc_mode_cntl.poly_offset_back_enable ||
       pa_su_sc_mode_cntl.poly_offset_para_enable)) {
    draw_util::GetPreferredFacePolygonOffset(regs, primitive_polygonal, depth_bias_slope,
                                             depth_bias_constant);
    depth_bias_constant *= regs.Get<reg::RB_DEPTH_INFO>().depth_format ==
                                   xenos::DepthRenderTargetFormat::kD24S8
                               ? draw_util::kD3D10PolygonOffsetFactorUnorm24
                               : draw_util::kD3D10PolygonOffsetFactorFloat24;
    depth_bias_slope *=
        xenos::kPolygonOffsetScaleSubpixelUnit * float(std::max(depth_rt->scale_x, depth_rt->scale_y));
  }
  const float depth_bias[2] = {depth_bias_constant, depth_bias_slope};
  if (!rec.valid || std::memcmp(rec.depth_bias, depth_bias, sizeof(depth_bias)) != 0) {
    dfn.vkCmdSetDepthBias(cmd, depth_bias_constant, 0.0f, depth_bias_slope);
    std::memcpy(rec.depth_bias, depth_bias, sizeof(depth_bias));
  }
  const float blend_constants[4] = {
      regs.Get<float>(rex::graphics::XE_GPU_REG_RB_BLEND_RED),
      regs.Get<float>(rex::graphics::XE_GPU_REG_RB_BLEND_GREEN),
      regs.Get<float>(rex::graphics::XE_GPU_REG_RB_BLEND_BLUE),
      regs.Get<float>(rex::graphics::XE_GPU_REG_RB_BLEND_ALPHA)};
  if (!rec.valid ||
      std::memcmp(rec.blend_constants, blend_constants, sizeof(blend_constants)) != 0) {
    dfn.vkCmdSetBlendConstants(cmd, blend_constants);
    std::memcpy(rec.blend_constants, blend_constants, sizeof(blend_constants));
  }
  const uint32_t stencil[6] = {stencil_front.stencilref,       stencil_back.stencilref,
                               stencil_front.stencilmask,      stencil_back.stencilmask,
                               stencil_front.stencilwritemask, stencil_back.stencilwritemask};
  if (!rec.valid || std::memcmp(rec.stencil, stencil, sizeof(stencil)) != 0) {
    if (stencil[0] == stencil[1] && stencil[2] == stencil[3] && stencil[4] == stencil[5]) {
      dfn.vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencil[0]);
      dfn.vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencil[2]);
      dfn.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencil[4]);
    } else {
      dfn.vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_BIT, stencil[0]);
      dfn.vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_BACK_BIT, stencil[1]);
      dfn.vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_BIT, stencil[2]);
      dfn.vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_BACK_BIT, stencil[3]);
      dfn.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_BIT, stencil[4]);
      dfn.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_BACK_BIT, stencil[5]);
    }
    std::memcpy(rec.stencil, stencil, sizeof(stencil));
  }
  rec.valid = true;

  if (host_indexed) {
    if (bound_index_buffer_ != ib.buffer || bound_index_type_ != ib.index_type) {
      dfn.vkCmdBindIndexBuffer(cmd, ib.buffer, 0, ib.index_type);
      bound_index_buffer_ = ib.buffer;
      bound_index_type_ = ib.index_type;
    }
    dfn.vkCmdDrawIndexed(cmd, conv.host_index_count, 1, ib.first_index, 0, 0);
  } else {
    dfn.vkCmdDraw(cmd, conv.host_index_count, 1, 0, 0);
  }
  ++current_pass_draws_;
  lap.Mark(PerfStage::kRecord);

  if (log_draw) {
    REXLOG_INFO(
        "draw f{} kind={} prim={} count={} host={} vs=0x{:016X} ps=0x{:016X} rt={}x{} fmt={} "
        "ds={} tex(vs={},ps={}) ps_tex0(fmt={},{}x{},fswz=0x{:X},hswz=0x{:X}) vp=({},{} {}x{}) "
        "sc=({},{} {}x{}) mask=0x{:X} blend={}({}/{}/{} a:{}/{}/{}) depth={}/{} vfetch_up={} "
        "stencil={} dctl=0x{:08X} hiz=0x{:08X} vizq=0x{:08X} sref={} smask=0x{:02X} swmask=0x{:02X}",
        frame_index_, int(req.kind), uint32_t(req.prim), req.count, conv.host_index_count,
        vs.ucode_hash, ps.ucode_hash, color_rt ? color_rt->width : 0,
        color_rt ? color_rt->height : 0, color_rt ? color_rt->key.format : 99,
        depth_rt ? 1 : 0, stage_bindings[0].image_count, stage_bindings[1].image_count,
        ps_tex0_fmt, ps_tex0_w, ps_tex0_h, ps_tex0_fetch_swz, ps_tex0_host_swz,
        viewport_info.xy_offset[0], viewport_info.xy_offset[1], viewport_info.xy_extent[0],
        viewport_info.xy_extent[1], scissor_rect.offset.x, scissor_rect.offset.y,
        scissor_rect.extent.width, scissor_rect.extent.height, color_write_mask,
        blend_enable ? 1 : 0, blend_params[0], blend_params[1], blend_params[2], blend_params[3],
        blend_params[4], blend_params[5], depth_test ? 1 : 0, depth_write ? 1 : 0, up_bytes,
        stencil_test ? 1 : 0, regs[rex::graphics::XE_GPU_REG_RB_DEPTHCONTROL],
        regs[rex::graphics::XE_GPU_REG_RB_HIZCONTROL],
        regs[rex::graphics::XE_GPU_REG_PA_SC_VIZ_QUERY], stencil_front.stencilref,
        stencil_front.stencilmask, stencil_front.stencilwritemask);
  }
  return DrawResult::kDone;
}

// ---------------------------------------------------------------------------
// ClearF / Resolve
// ---------------------------------------------------------------------------

void NativeRenderer::ClearF(uint8_t* base, uint32_t dev, uint32_t flags, uint32_t rect_addr,
                            uint32_t color_addr, float z, uint32_t stencil) {
  PerfScope perf_scope(perf_on_, perf_, PerfStage::kClear);
  std::lock_guard lock(gpu_mutex_);
  ++stats_.clears;
  ++perf_.clear_calls;
  if (!initialized_ || !draws_supported_ || !REXCVAR_GET(ssx_native_draws) || !base) {
    return;
  }
  dev = ResolveDeviceAddr(base, dev);
  if (!IsPlausibleGuestAddr(dev)) {
    return;
  }
  render_target_manager_->set_log_frame(ShouldLogDrawsLocked() ? frame_index_ : UINT64_MAX);
  state_decoder_->LoadRenderTargetInfo(base, dev);
  if (!BeginCommandsLocked()) {
    return;
  }
  const bool want_color = (flags & 0xFu) != 0;
  const bool want_depth = (flags & 0x30u) != 0;
  MaybeEnterScenePhaseForClearOrResolveLocked(base, dev, (flags & 0x10u) != 0, want_color);
  RenderTarget* color_rt = nullptr;
  RenderTarget* depth_rt = nullptr;
  if (!GetBoundRenderTargetsLocked(base, dev, want_color, want_depth, color_rt, depth_rt)) {
    return;
  }
  const bool clear_color = want_color && color_rt;
  const bool clear_depth = (flags & 0x10u) && depth_rt;
  const bool clear_stencil = (flags & 0x20u) && depth_rt;
  if (!clear_color && !clear_depth && !clear_stencil) {
    return;
  }

  // Rectangle: explicit or the whole surface, clipped to the viewport and the
  // scissor (matches sub_82334860 / sub_82334120).
  RenderTarget* size_rt = color_rt ? color_rt : depth_rt;
  int32_t x1 = 0, y1 = 0, x2 = int32_t(size_rt->guest_width), y2 = int32_t(size_rt->guest_height);
  if (IsPlausibleGuestAddr(rect_addr)) {
    x1 = int32_t(LoadGuestU32(base, rect_addr + 0));
    y1 = int32_t(LoadGuestU32(base, rect_addr + 4));
    x2 = int32_t(LoadGuestU32(base, rect_addr + 8));
    y2 = int32_t(LoadGuestU32(base, rect_addr + 12));
  }
  const int32_t vx = int32_t(LoadGuestF32(base, dev + dev_offsets::kViewport + 0));
  const int32_t vy = int32_t(LoadGuestF32(base, dev + dev_offsets::kViewport + 4));
  const int32_t vw = int32_t(LoadGuestF32(base, dev + dev_offsets::kViewport + 8));
  const int32_t vh = int32_t(LoadGuestF32(base, dev + dev_offsets::kViewport + 12));
  x1 = std::max(x1, vx);
  y1 = std::max(y1, vy);
  x2 = std::min(x2, vx + vw);
  y2 = std::min(y2, vy + vh);
  if (LoadGuestU32(base, dev + dev_offsets::kScissorEnable) != 0) {
    x1 = std::max(x1, int32_t(LoadGuestU32(base, dev + dev_offsets::kScissorRect + 0)));
    y1 = std::max(y1, int32_t(LoadGuestU32(base, dev + dev_offsets::kScissorRect + 4)));
    x2 = std::min(x2, int32_t(LoadGuestU32(base, dev + dev_offsets::kScissorRect + 8)));
    y2 = std::min(y2, int32_t(LoadGuestU32(base, dev + dev_offsets::kScissorRect + 12)));
  }
  VkClearColorValue color_value{};
  if (clear_color && IsPlausibleGuestAddr(color_addr)) {
    for (uint32_t c = 0; c < 4; ++c) {
      color_value.float32[c] = LoadGuestF32(base, color_addr + c * 4u);
    }
  }
  ClearTargetsLocked(clear_color ? color_rt : nullptr,
                     (clear_depth || clear_stencil) ? depth_rt : nullptr, clear_color,
                     clear_depth, clear_stencil, x1, y1, x2, y2, color_value, z, stencil, flags);
}

void NativeRenderer::ClearTargetsLocked(RenderTarget* color_rt, RenderTarget* depth_rt,
                                        bool clear_color, bool clear_depth, bool clear_stencil,
                                        int32_t x1, int32_t y1, int32_t x2, int32_t y2,
                                        const VkClearColorValue& color_value, float z,
                                        uint32_t stencil, uint32_t log_flags) {
  RenderTarget* size_rt = clear_color ? color_rt : depth_rt;
  if (!size_rt) {
    return;
  }
  const HostRect2D host_clear = ScaleGuestRectToRenderTarget(*size_rt, x1, y1, x2, y2);
  if (host_clear.width == 0 || host_clear.height == 0) {
    return;
  }
  const bool stencil_nonzero = (stencil & 0xFFu) != 0u;
  const bool need_end_for_sync =
      (clear_color && render_target_manager_->NeedsPartialClearSync(*color_rt, x1, y1, x2, y2,
                                                                    false, false)) ||
      ((clear_depth || clear_stencil) &&
       render_target_manager_->NeedsPartialClearSync(*depth_rt, x1, y1, x2, y2, clear_depth,
                                                     clear_stencil));
  if (need_end_for_sync) {
    EndRenderingLocked(PassEnd::kClear);
  }
  VkCommandBuffer cmd = slots_[current_slot_].cmd;
  VkDescriptorPool pool = slots_[current_slot_].transient_pool;
  if (clear_color) {
    render_target_manager_->PrepareForClear(*color_rt, x1, y1, x2, y2, false, false, false, cmd,
                                            pool);
  }
  if (clear_depth || clear_stencil) {
    render_target_manager_->PrepareForClear(*depth_rt, x1, y1, x2, y2, clear_depth, clear_stencil,
                                            stencil_nonzero, cmd, pool);
    if (ShouldLogObjectMvDiagLocked() && frame_phase_ == FramePhase::kScene &&
        depth_rt == last_scene_depth_rt_ && diag_scene_depth_last_write_draw_ > 0) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "clear(%s%s:%dx%d@%d,%d)@d%llu", clear_depth ? "D" : "",
                    clear_stencil ? "S" : "", x2 - x1, y2 - y1, x1, y1,
                    static_cast<unsigned long long>(frame_draws_));
      diag_depth_post_events_.emplace_back(buf);
    }
  }
  RenderTarget* active_c = clear_color ? color_rt : nullptr;
  RenderTarget* active_d = (clear_depth || clear_stencil) ? depth_rt : nullptr;
  VkClearDepthStencilValue ds_value{};
  ds_value.depth = std::clamp(z, 0.0f, 1.0f);
  ds_value.stencil = stencil & 0xFFu;
  const bool log_clear = ShouldLogDrawsLocked();

  if (pass_merge_) {
    RenderTarget* pass_c = active_c;
    RenderTarget* pass_d = active_d;
    const bool in_active_pass =
        rendering_active_ && ((pass_c == active_color_ && pass_d == active_depth_) ||
                              WidenToCurrentPassLocked(pass_c, pass_d));
    if (!in_active_pass) {
      // Defer the clear: the next draw pass on these targets begins with it
      // (LOAD_OP_CLEAR when it covers the whole attachment), anything else gives it
      // its own pass first (EndRenderingLocked).
      EndRenderingLocked(PassEnd::kClear);
      const VkExtent2D area = {std::min(active_c ? active_c->width : UINT32_MAX,
                                        active_d ? active_d->width : UINT32_MAX),
                               std::min(active_c ? active_c->height : UINT32_MAX,
                                        active_d ? active_d->height : UINT32_MAX)};
      const int32_t hx1 = std::min(host_clear.x, int32_t(area.width));
      const int32_t hy1 = std::min(host_clear.y, int32_t(area.height));
      const int32_t hx2 =
          std::min(host_clear.x + int32_t(host_clear.width), int32_t(area.width));
      const int32_t hy2 =
          std::min(host_clear.y + int32_t(host_clear.height), int32_t(area.height));
      if (hx2 <= hx1 || hy2 <= hy1) {
        return;
      }
      PendingClear& pc = pending_clear_;
      pc = PendingClear{};
      pc.valid = true;
      pc.color = active_c;
      pc.depth = active_d;
      pc.clear_color = clear_color;
      pc.clear_depth = clear_depth;
      pc.clear_stencil = clear_stencil;
      pc.stencil_written = clear_stencil && stencil_nonzero;
      pc.color_value = color_value;
      pc.ds_value = ds_value;
      pc.rect.offset = {hx1, hy1};
      pc.rect.extent = {uint32_t(hx2 - hx1), uint32_t(hy2 - hy1)};
      if (perf_on_) {
        ++perf_.deferred_clears;
      }
      if (log_clear) {
        REXLOG_INFO(
            "clear f{} flags=0x{:X} rect=({},{})-({},{}) color=({:.3f},{:.3f},{:.3f},{:.3f}) "
            "z={} (deferred)",
            frame_index_, log_flags, hx1, hy1, hx2, hy2, color_value.float32[0],
            color_value.float32[1], color_value.float32[2], color_value.float32[3], z);
      }
      return;
    }
    // The active pass has the cleared attachments: clear inside it.
    active_c = pass_c;
    active_d = pass_d;
    if (perf_on_) {
      ++perf_.inpass_clears;
    }
  }
  if (!BeginRenderingLocked(active_c, clear_color, AliasOp::kDrawPossibleOverwrite, active_d,
                            clear_depth, clear_stencil && stencil_nonzero)) {
    return;
  }
  const int32_t hx1 = std::min(host_clear.x, int32_t(render_area_.extent.width));
  const int32_t hy1 = std::min(host_clear.y, int32_t(render_area_.extent.height));
  const int32_t hx2 =
      std::min(host_clear.x + int32_t(host_clear.width), int32_t(render_area_.extent.width));
  const int32_t hy2 =
      std::min(host_clear.y + int32_t(host_clear.height), int32_t(render_area_.extent.height));
  if (hx2 <= hx1 || hy2 <= hy1) {
    return;
  }

  VkClearAttachment attachments[2] = {};
  uint32_t attachment_count = 0;
  if (clear_color) {
    VkClearAttachment& a = attachments[attachment_count++];
    a.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    a.colorAttachment = 0;
    a.clearValue.color = color_value;
  }
  if (clear_depth || clear_stencil) {
    VkClearAttachment& a = attachments[attachment_count++];
    a.aspectMask = (clear_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : 0u) |
                   (clear_stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0u);
    a.clearValue.depthStencil = ds_value;
  }
  VkClearRect clear_rect{};
  clear_rect.rect.offset = {hx1, hy1};
  clear_rect.rect.extent = {uint32_t(hx2 - hx1), uint32_t(hy2 - hy1)};
  clear_rect.baseArrayLayer = 0;
  clear_rect.layerCount = 1;
  vulkan_device_->functions().vkCmdClearAttachments(slots_[current_slot_].cmd, attachment_count,
                                                    attachments, 1, &clear_rect);
  if (log_clear) {
    REXLOG_INFO("clear f{} flags=0x{:X} rect=({},{})-({},{}) color=({:.3f},{:.3f},{:.3f},{:.3f}) z={}",
                frame_index_, log_flags, hx1, hy1, hx2, hy2, color_value.float32[0],
                color_value.float32[1], color_value.float32[2], color_value.float32[3], z);
  }
}

void NativeRenderer::Resolve(uint8_t* base, uint32_t dev, uint32_t flags, uint32_t src_rect_addr,
                             uint32_t dest_texture, uint32_t dest_point_addr, uint32_t level,
                             uint32_t slice, uint32_t clear_color_addr, float clear_z,
                             uint32_t clear_stencil) {
  PerfScope perf_scope(perf_on_, perf_, PerfStage::kResolve);
  std::lock_guard lock(gpu_mutex_);
  ++stats_.resolves;
  ++perf_.resolve_calls;
  if (!initialized_ || !draws_supported_ || !REXCVAR_GET(ssx_native_draws) || !base) {
    return;
  }
  render_target_manager_->set_log_frame(ShouldLogDrawsLocked() ? frame_index_ : UINT64_MAX);
  const bool has_dest = IsPlausibleGuestAddr(dest_texture);
  const bool clear_color = (flags & 0x100u) != 0;
  const bool clear_ds = (flags & 0x200u) != 0;
  if (!has_dest && !clear_color && !clear_ds) {
    return;
  }
  const bool is_depth = (flags & 0x4u) != 0;
  auto record_resolve_fail = [&](TextureManager::ResolveFailureReason reason,
                                 const RenderTarget* src_rt) {
    ++stats_.resolves_failed;
    if (!texture_manager_) {
      return;
    }
    TextureManager::ResolveFailureKey fkey{};
    fkey.reason = uint32_t(reason);
    fkey.src_is_depth = is_depth ? 1u : 0u;
    if (src_rt) {
      fkey.src_multisampled = (src_rt->samples != VK_SAMPLE_COUNT_1_BIT) ? 1u : 0u;
      fkey.src_vk_format = uint32_t(src_rt->format);
      fkey.src_width = src_rt->guest_width;
      fkey.src_height = src_rt->guest_height;
    }
    if (has_dest) {
      const xenos::xe_gpu_texture_fetch_t fetch =
          TextureManager::ReadFetchConstantFromD3DTexture(base, dest_texture);
      fkey.dst_guest_format = uint32_t(rex::graphics::GetBaseFormat(fetch.format));
      if (fetch.dimension == xenos::DataDimension::k1D) {
        fkey.dst_width = fetch.size_1d.width + 1u;
        fkey.dst_height = 1u;
      } else if (fetch.dimension == xenos::DataDimension::k3D) {
        fkey.dst_width = fetch.size_3d.width + 1u;
        fkey.dst_height = fetch.size_3d.height + 1u;
      } else {
        fkey.dst_width = fetch.size_2d.width + 1u;
        fkey.dst_height = fetch.size_2d.height + 1u;
      }
      fkey.level = level;
    }
    texture_manager_->RecordResolveFailure(fkey);
  };

  dev = ResolveDeviceAddr(base, dev);
  if (!IsPlausibleGuestAddr(dev)) {
    if (has_dest) {
      record_resolve_fail(TextureManager::ResolveFailureReason::kMissingSourceRt, nullptr);
    }
    return;
  }
  state_decoder_->LoadRenderTargetInfo(base, dev);
  if (!BeginCommandsLocked()) {
    if (has_dest) {
      record_resolve_fail(TextureManager::ResolveFailureReason::kCommandBufferFailure, nullptr);
    }
    return;
  }
  if ((flags & 0x300u) == 0u) {
    MaybeEnterScenePhaseForClearOrResolveLocked(base, dev, is_depth, has_dest && !is_depth);
  }
  const bool unsupported_color_rt = !is_depth && (flags & 0x3u) != 0;
  if (unsupported_color_rt &&
      warned_keys_.insert(0x410000000ull | (flags & 0x3u)).second) {
    REXLOG_WARN("NativeRenderer: Resolve requested color RT {} (M1 supports RT0 only)",
                flags & 0x3u);
  }
  const bool need_color = (!is_depth && !unsupported_color_rt && has_dest) || clear_color;
  const bool need_depth = (is_depth && has_dest) || clear_ds;
  RenderTarget* color_rt = nullptr;
  RenderTarget* depth_rt = nullptr;
  GetBoundRenderTargetsLocked(base, dev, need_color, need_depth, color_rt, depth_rt);
  RenderTarget* src = unsupported_color_rt ? nullptr : (is_depth ? depth_rt : color_rt);
  RenderTarget* size_rt = src ? src : (color_rt ? color_rt : depth_rt);
  if (!size_rt) {
    if (has_dest) {
      record_resolve_fail(unsupported_color_rt
                              ? TextureManager::ResolveFailureReason::kUnsupportedColorRtIndex
                              : TextureManager::ResolveFailureReason::kMissingSourceRt,
                          nullptr);
    }
    return;
  }

  int32_t raw_x1 = 0, raw_y1 = 0;
  int32_t raw_x2 = int32_t(size_rt->guest_width), raw_y2 = int32_t(size_rt->guest_height);
  if (IsPlausibleGuestAddr(src_rect_addr)) {
    raw_x1 = int32_t(LoadGuestU32(base, src_rect_addr + 0));
    raw_y1 = int32_t(LoadGuestU32(base, src_rect_addr + 4));
    raw_x2 = int32_t(LoadGuestU32(base, src_rect_addr + 8));
    raw_y2 = int32_t(LoadGuestU32(base, src_rect_addr + 12));
  }

  if (has_dest) {
    if (!src) {
      record_resolve_fail(unsupported_color_rt
                              ? TextureManager::ResolveFailureReason::kUnsupportedColorRtIndex
                              : TextureManager::ResolveFailureReason::kMissingSourceRt,
                          nullptr);
    } else {
      const int32_t gx1 = std::clamp(raw_x1, 0, int32_t(src->guest_width));
      const int32_t gy1 = std::clamp(raw_y1, 0, int32_t(src->guest_height));
      const int32_t gx2 = std::clamp(raw_x2, gx1, int32_t(src->guest_width));
      const int32_t gy2 = std::clamp(raw_y2, gy1, int32_t(src->guest_height));
      int32_t dx = 0, dy = 0;
      if (IsPlausibleGuestAddr(dest_point_addr)) {
        dx = int32_t(LoadGuestU32(base, dest_point_addr + 0));
        dy = int32_t(LoadGuestU32(base, dest_point_addr + 4));
      }
      if (gx2 <= gx1 || gy2 <= gy1) {
        record_resolve_fail(TextureManager::ResolveFailureReason::kSourceRectOutOfBounds, src);
      } else {
        const xenos::xe_gpu_texture_fetch_t fetch =
            TextureManager::ReadFetchConstantFromD3DTexture(base, dest_texture);
        const FetchExtent fetch_extent = GetFetchExtent(fetch);
        EndRenderingLocked(PassEnd::kResolve);
        VkCommandBuffer cmd = slots_[current_slot_].cmd;
        // EDRAM aliasing: transfer any newer overlapping tiles into `src`, or resolve directly
        // from a 1x color alias when the whole source rect was last written there.
        RenderTarget* copy_src = src;
        RenderTarget* alias_1x = nullptr;
        // The copy reads only what fits in the destination mip from the dest point
        // (TextureManager::RecordResolveCopy); with kEdramOptScissorSync only those source
        // tiles are synced (races resolve a 320x180 corner of a 1280x720 surface).
        int32_t sync_x2 = gx2, sync_y2 = gy2;
        if ((render_target_manager_->opt() & kEdramOptScissorSync) && dx >= 0 && dy >= 0 &&
            fetch_extent.width && fetch_extent.height) {
          const uint32_t mip_w = std::max(fetch_extent.width >> level, 1u);
          const uint32_t mip_h = std::max(fetch_extent.height >> level, 1u);
          if (uint32_t(dx) < mip_w && uint32_t(dy) < mip_h) {
            sync_x2 = std::min(gx2, gx1 + int32_t(mip_w - uint32_t(dx)));
            sync_y2 = std::min(gy2, gy1 + int32_t(mip_h - uint32_t(dy)));
          }
        }
        const uint64_t xfer_before =
            ShouldLogObjectMvDiagLocked() ? render_target_manager_->alias_transfers() : 0;
        render_target_manager_->PrepareForResolve(*src, gx1, gy1, sync_x2, sync_y2, cmd,
                                                  slots_[current_slot_].transient_pool, alias_1x);
        if (ShouldLogObjectMvDiagLocked() && frame_phase_ == FramePhase::kScene &&
            src == last_scene_depth_rt_ && diag_scene_depth_last_write_draw_ > 0 &&
            render_target_manager_->alias_transfers() > xfer_before) {
          char buf[48];
          std::snprintf(buf, sizeof(buf), "xfer_resolve@d%llu",
                        static_cast<unsigned long long>(frame_draws_));
          diag_depth_post_events_.emplace_back(buf);
        }
        if (alias_1x != nullptr) {
          copy_src = alias_1x;
        }
        render_target_manager_->TransitionToTransferSrc(*copy_src, cmd);
        TextureManager::ResolveCopyRequest req{};
        req.fetch = fetch;
        req.level = level;
        req.slice = slice;
        req.src_image = copy_src->image;
        req.src_format = copy_src->format;
        req.src_aspect = copy_src->aspect;
        req.src_multisampled = copy_src->samples != VK_SAMPLE_COUNT_1_BIT;
        req.src_guest_width = copy_src->guest_width;
        req.src_guest_height = copy_src->guest_height;
        req.src_scale = {copy_src->scale_x, copy_src->scale_y};
        if (copy_src != src) {
          req.sample_scale = MsaaSampleScale(src->key.msaa);
          req.sample_select = (flags >> 4) & 7u;
        }
        if (scene_split_active_) {
          if (frame_phase_ == FramePhase::kScene && !is_depth &&
              IsHdrColorFormat(xenos::ColorRenderTargetFormat(src->key.format))) {
            seen_hdr_in_frame_ = true;
          }
          if (fetch.dimension != xenos::DataDimension::k2DOrStacked || fetch_extent.depth != 1u ||
              !IsScreenProportionalSize(fetch_extent.width, fetch_extent.height)) {
            req.dst_scale = {1u, 1u};
          } else if (frame_phase_ == FramePhase::kScene) {
            req.dst_scale = {scene_scale_, scene_scale_};
          } else if (fetch_extent.width < 1120u || fetch_extent.height < 584u) {
            // Post-phase bloom blur ping-pong (320x180 / 280x146): keep at scene_scale_ to avoid
            // recreating the texture image every frame while linear-blitting across scales.
            req.dst_scale = {scene_scale_, scene_scale_};
          } else {
            req.dst_scale = {render_scale_, render_scale_};
          }
        }
        req.guest_src_x = gx1;
        req.guest_src_y = gy1;
        req.guest_width = uint32_t(gx2 - gx1);
        req.guest_height = uint32_t(gy2 - gy1);
        req.guest_dst_x = dx;
        req.guest_dst_y = dy;
        const bool stage_scene_color =
            scene_split_active_ && frame_phase_ == FramePhase::kScene && seen_hdr_in_frame_ &&
            !is_depth && (flags & 0x300u) == 0u && level == 0u && slice == 0u &&
            fetch.dimension == xenos::DataDimension::k2DOrStacked && fetch_extent.depth == 1u &&
            fetch_extent.width >= 1120u && fetch_extent.height >= 584u &&
            fetch_extent.width == src->guest_width && fetch_extent.height == src->guest_height &&
            (src->key.format == uint32_t(xenos::ColorRenderTargetFormat::k_8_8_8_8) ||
             src->key.format == uint32_t(xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA));
        // GPU timestamp around the resolve copy / blit (the command buffer has
        // no active render pass here).
        const bool gpu_timing = GpuTiming().enabled();
        if (gpu_timing) {
          GpuTiming().Begin(cmd, GpuCategory::kResolve, "resolve");
        }
        bool ok = false;
        TextureKey staged_key{};
        if (stage_scene_color) {
          ok = texture_manager_->RecordSceneColorStagingResolve(req, {scene_scale_, scene_scale_},
                                                                cmd, staged_key);
        } else {
          ok = texture_manager_->RecordResolveCopy(req, cmd, open_submission_);
        }
        if (gpu_timing) {
          GpuTiming().End(cmd);
        }
        if (ok && stage_scene_color) {
          has_pending_scene_color_ = true;
          pending_scene_color_key_ = staged_key;
          pending_scene_color_base_ = fetch.base_address;
        } else if (ok && scene_split_active_ && frame_phase_ == FramePhase::kScene && is_depth &&
                   level == 0u && slice == 0u && fetch_extent.width >= 1120u &&
                   fetch_extent.height >= 584u) {
          TextureKey depth_key{};
          if (texture_manager_->TryBuildTextureKey(fetch, depth_key)) {
            last_scene_depth_key_ = depth_key;
            has_scene_depth_ = true;
          }
          last_scene_depth_rt_ = src;
          if (ShouldLogObjectMvDiagLocked()) {
            diag_scene_depth_resolve_draw_ = frame_draws_;
            diag_scene_depth_resolve_seq_ = src->write_seq;
            char buf[48];
            std::snprintf(buf, sizeof(buf), "resolve@d%llu",
                          static_cast<unsigned long long>(frame_draws_));
            diag_depth_post_events_.emplace_back(buf);
          }
        } else if (scene_split_active_ && frame_phase_ == FramePhase::kScene &&
                   (flags & 0x300u) != 0u) {
          frame_phase_ = FramePhase::kPost;
        }
        if (!pass_merge_) {
          // Otherwise the source stays in TRANSFER_SRC until the next pass that binds it
          // (BeginRenderingCoreLocked / EDRAM transfers transition it on use), so
          // back-to-back resolves of one target skip two layout barriers each.
          render_target_manager_->TransitionToAttachment(*copy_src, cmd);
        }
        if (!ok) {
          ++stats_.resolves_failed;
        }
        const std::string& dump_dir = REXCVAR_GET(ssx_native_resolve_dump);
        if (ok && !dump_dir.empty() && ShouldLogDrawsLocked()) {
          // Debug readback: submit, wait, read the destination back, then reopen commands.
          if (SubmitLocked()) {
            submission_tracker_->AwaitSubmissionCompletion(
                slots_[current_slot_].submission_index);
            char name[64];
            std::snprintf(name, sizeof(name), "f%05llu_r%03u_%s_%08X",
                          static_cast<unsigned long long>(frame_index_), resolve_dump_seq_++,
                          is_depth ? "DS" : "RT", dest_texture);
            texture_manager_->DumpResolvedTexture(fetch, level, slice, dump_dir, name);
          }
          if (!BeginCommandsLocked()) {
            return;
          }
        }
        if (ShouldLogDrawsLocked() ||
            (!ok && warned_keys_.insert(0x400000000ull | flags).second)) {
          REXLOG_INFO(
              "resolve f{} flags=0x{:X} src={} {}x{} rect=({},{})-({},{}) dst_pt=({},{}) "
              "dest=0x{:08X} {}x{}x{} fmt={} level={} slice={} base=0x{:08X} pitch={} "
              "mip_addr=0x{:05X} mips={}-{} "
              "{}-> {}",
              frame_index_, flags, is_depth ? "DS" : "RT", src->guest_width, src->guest_height,
              gx1, gy1, gx2, gy2, dx, dy, dest_texture, fetch_extent.width, fetch_extent.height,
              fetch_extent.depth, uint32_t(fetch.format), level, slice,
              fetch.base_address << 12,
              uint32_t(fetch.pitch), uint32_t(fetch.mip_address), uint32_t(fetch.mip_min_level),
              uint32_t(fetch.mip_max_level), copy_src != src ? "(1x EDRAM alias) " : "",
              ok ? "ok" : "FAILED");
        }
      }
    }
  }

  // Handle D3DRESOLVE_CLEARCOLOR (0x100) and D3DRESOLVE_CLEARDEPTHSTENCIL (0x200) over the
  // resolved region after the copy completes (confirmed from sub_823407C8).
  const bool do_clear_color = clear_color && (color_rt != nullptr);
  const bool do_clear_ds = clear_ds && (depth_rt != nullptr);
  if (do_clear_color || do_clear_ds) {
    RenderTarget* clear_rt = do_clear_color ? color_rt : depth_rt;
    const int32_t cgx1 = std::clamp(raw_x1, 0, int32_t(clear_rt->guest_width));
    const int32_t cgy1 = std::clamp(raw_y1, 0, int32_t(clear_rt->guest_height));
    const int32_t cgx2 = std::clamp(raw_x2, cgx1, int32_t(clear_rt->guest_width));
    const int32_t cgy2 = std::clamp(raw_y2, cgy1, int32_t(clear_rt->guest_height));
    if (cgx2 > cgx1 && cgy2 > cgy1) {
      VkClearColorValue color_value{};
      if (do_clear_color && IsPlausibleGuestAddr(clear_color_addr)) {
        for (uint32_t c = 0; c < 4; ++c) {
          color_value.float32[c] = LoadGuestF32(base, clear_color_addr + c * 4u);
        }
      }
      ClearTargetsLocked(do_clear_color ? color_rt : nullptr, do_clear_ds ? depth_rt : nullptr,
                         do_clear_color, do_clear_ds, do_clear_ds, cgx1, cgy1, cgx2, cgy2,
                         color_value, clear_z, clear_stencil, flags);
    }
  }
}

}  // namespace ssx::native
