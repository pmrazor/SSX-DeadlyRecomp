// ssx - gpu log filtering.
//
// MoltenVK reports "Metal does not support disabling primitive restart" for
// every strip pipeline that leaves primitive restart disabled. Vulkan requires
// restart to be disabled for list topologies, so the warning is harmless but
// floods the log (and its formatting costs CPU). The filter below replaces the
// gpu logger's sink list with one wrapper that forwards every message except
// repeats of a small set of known-harmless patterns; the first occurrence and
// a shutdown count are still logged.

#pragma once

namespace ssx {

// Wrap the gpu logger's sinks. Call once after logging and presentation are
// initialized (SsxApp::OnPostSetup) and before the guest starts.
void InstallGpuLogFilter();

// Log how many repeated messages the filter dropped. Safe to call more than
// once; only the first call logs. Call from shutdown diagnostics.
void LogGpuLogFilterSummary();

}  // namespace ssx
