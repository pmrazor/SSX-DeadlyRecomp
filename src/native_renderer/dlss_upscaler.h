// ssx - Optional NVIDIA DLSS Super Resolution backend (Windows x64, SSX_HAS_DLSS).

#pragma once

#include <memory>

#include "native_renderer/upscaler.h"

namespace ssx::native {

#ifdef SSX_HAS_DLSS

constexpr bool IsDlssCompiledIn() noexcept { return true; }
void RegisterDlssVulkanHooks();
void ClearDlssVulkanHooks();
std::unique_ptr<Upscaler> CreateDlssUpscaler();

#else

constexpr bool IsDlssCompiledIn() noexcept { return false; }
inline void RegisterDlssVulkanHooks() {}
inline void ClearDlssVulkanHooks() {}
inline std::unique_ptr<Upscaler> CreateDlssUpscaler() { return nullptr; }

#endif  // SSX_HAS_DLSS

}  // namespace ssx::native
