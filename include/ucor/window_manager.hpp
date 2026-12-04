#pragma once

#include "ucor/llm_engine.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <stop_token>
#include <string>
#include <vector>

namespace ucor {

namespace engine {
struct EngineLimits;
struct SegmentPlan;
}

class Model;
class Runtime;
class Tokenizer;

struct PageRgb8 {
    std::uint32_t page_index, width, height, row_bytes;
    std::vector<std::uint8_t> pixels;
};

enum class PageStatus : std::uint8_t { ok, recovered, degraded };

struct PageResult {
    std::uint32_t page_index;
    std::string markdown;
    PageStatus status = PageStatus::ok;
    std::uint32_t output_tokens = 0;
    std::uint32_t trimmed_tokens = 0;
    bool retried = false;
    std::string warning{};
};

using PageSource = std::function<PageRgb8(std::uint32_t)>;
using PageSize = std::array<std::uint32_t, 2>;
using PageSink = std::function<void(PageResult, PageSize)>;
using SegmentPlanner = std::function<engine::SegmentPlan(std::uint32_t start, const engine::EngineLimits&)>;

struct WindowConfig {
    std::uint32_t pages_per_window = 2;
    std::uint32_t lookahead_pages = 1;
    std::uint32_t max_new_tokens = 4096;
    std::uint32_t batch_pages = 0;
    bool strict_serial = false;
    bool enable_speculative = true;
    NumericBackend numeric_backend = NumericBackend::W4A16;
    bool enable_command_buffer = true;

    std::uint32_t batch_pages_for(const Model& model) const;
};

struct DocumentPages {
    std::uint32_t page_count;
    PageSource source;
};

class WindowManager {
public:
    WindowManager(Runtime& runtime, const Model& model, const Tokenizer& tokenizer);
    WindowManager(Runtime& runtime, const Model& model, const Tokenizer& tokenizer,
                  WindowConfig config);
    ~WindowManager();

    const Runtime& runtime() const noexcept;
    const WindowConfig& config() const noexcept;

    static DocumentPages open_document(const std::filesystem::path& path, std::stop_token stop = {});
    void parse(std::uint32_t page_count, std::uint32_t document_pages, PageSource source,
               const SegmentPlanner& planner, const PageSink& sink, std::stop_token stop, bool golden = false);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
