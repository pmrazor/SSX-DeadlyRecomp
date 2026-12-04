#include "log_filter.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <rex/logging.h>
#include <spdlog/sinks/sink.h>

namespace ssx {
namespace {

// Known-harmless messages that can repeat thousands of times per run. Add a
// pattern (and the phrase to use in the shutdown summary) to filter more.
struct SuppressedPattern {
  std::string_view needle;
  std::string_view summary;
};

constexpr SuppressedPattern kSuppressedPatterns[] = {
    {"does not support disabling primitive restart", "MoltenVK primitive-restart warnings"},
};
constexpr size_t kPatternCount = std::size(kSuppressedPatterns);

using CountArray = std::array<std::atomic<uint64_t>, kPatternCount>;

CountArray& SuppressedCounts() {
  static CountArray counts{};
  return counts;
}

// Single fan-out sink owning all of the gpu logger's original sinks. Seeing
// each message once (instead of wrapping every sink separately) keeps the
// "first occurrence" and the suppressed count exact even with several sinks.
class GpuFilteringSink final : public spdlog::sinks::sink {
 public:
  explicit GpuFilteringSink(std::vector<spdlog::sink_ptr> targets)
      : targets_(std::move(targets)) {}

  void log(const spdlog::details::log_msg& msg) override {
    std::string_view payload;
    if (msg.payload.size() != 0) {
      payload = std::string_view(msg.payload.data(), msg.payload.size());
    }

    for (size_t i = 0; i < kPatternCount; ++i) {
      if (payload.find(kSuppressedPatterns[i].needle) == std::string_view::npos) {
        continue;
      }
      // The logger serializes sink calls, but the count can be read from the
      // shutdown thread while a straggler logs, so keep it atomic.
      const uint64_t seen = SuppressedCounts()[i].fetch_add(1, std::memory_order_relaxed);
      if (seen != 0) {
        return;  // Repetition: drop it (the increment counts it).
      }
      break;  // First occurrence: forward like any other message.
    }

    for (const spdlog::sink_ptr& target : targets_) {
      if (target->should_log(msg.level)) {
        target->log(msg);
      }
    }
  }

  void flush() override {
    for (const spdlog::sink_ptr& target : targets_) {
      target->flush();
    }
  }

  void set_pattern(const std::string& pattern) override {
    for (const spdlog::sink_ptr& target : targets_) {
      target->set_pattern(pattern);
    }
  }

  void set_formatter(std::unique_ptr<spdlog::formatter> formatter) override {
    if (targets_.empty()) {
      return;
    }
    for (size_t i = 0; i < targets_.size(); ++i) {
      if (i + 1 == targets_.size()) {
        targets_[i]->set_formatter(std::move(formatter));
      } else {
        targets_[i]->set_formatter(formatter->clone());
      }
    }
  }

 private:
  std::vector<spdlog::sink_ptr> targets_;
};

std::mutex g_install_mutex;
std::weak_ptr<spdlog::logger> g_filtered_logger;

}  // namespace

void InstallGpuLogFilter() {
  std::shared_ptr<spdlog::logger> logger = rex::GetLogger(rex::log::gpu());
  if (!logger) {
    return;
  }
  std::lock_guard lock(g_install_mutex);
  if (g_filtered_logger.lock() == logger) {
    return;
  }
  std::vector<spdlog::sink_ptr>& sinks = logger->sinks();
  if (sinks.empty()) {
    return;  // Retry on a later call; never replace the list with nothing.
  }
  std::vector<spdlog::sink_ptr> targets(sinks.begin(), sinks.end());
  sinks.clear();
  sinks.push_back(std::make_shared<GpuFilteringSink>(std::move(targets)));
  g_filtered_logger = logger;
}

void LogGpuLogFilterSummary() {
  static std::atomic<bool> summary_logged{false};
  if (summary_logged.exchange(true, std::memory_order_relaxed)) {
    return;
  }
  CountArray& counts = SuppressedCounts();
  for (size_t i = 0; i < kPatternCount; ++i) {
    const uint64_t matched = counts[i].load(std::memory_order_relaxed);
    if (matched <= 1) {
      continue;  // Nothing was suppressed (the first occurrence is forwarded).
    }
    REXLOG_INFO("suppressed {} repeated {}", matched - 1, kSuppressedPatterns[i].summary);
  }
}

}  // namespace ssx
