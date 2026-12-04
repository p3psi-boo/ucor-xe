#pragma once

#include "resource_budget.hpp"
#include "ucor/mineru_server.hpp"
#include "ucor/window_manager.hpp"

#include <nlohmann/json_fwd.hpp>

#include <array>
#include <utility>

namespace ucor::engine {

struct Failure : std::runtime_error {
    mineru::ErrorCode code;
    Failure(mineru::ErrorCode code, std::string message)
        : std::runtime_error(std::move(message)), code(code) {}
};

std::string_view trim_view(std::string_view text);
std::string trim(std::string_view text);
std::string lowercase(std::string text);
std::string dump(const nlohmann::json& json);

using Ranges = std::vector<std::array<std::int64_t, 2>>;
Ranges page_ranges(std::string_view text);

class PageSelection {
public:
    PageSelection(const Ranges& ranges, std::int64_t page_count);
    std::uint32_t total_count() const noexcept { return total_count_; }
    std::uint32_t page_at(std::uint32_t index) const;

private:
    struct Interval {
        std::uint32_t start, end, offset;
    };
    std::vector<Interval> intervals_;
    std::uint32_t total_count_ = 0;
};

struct RasterDocument;
std::shared_ptr<RasterDocument> open_raster_document(const std::filesystem::path& path, std::size_t store);
std::uint32_t raster_page_count(const RasterDocument& document);
SegmentPlan plan_document_segment(const std::filesystem::path& path, const EngineLimits& limits,
                                 std::uint32_t start, std::uint32_t remaining);

class TemporaryDirectory {
public:
    explicit TemporaryDirectory(const std::filesystem::path& parent);
    ~TemporaryDirectory();
    TemporaryDirectory(const TemporaryDirectory&) = delete;
    TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;
    const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

class OutputFile {
public:
    explicit OutputFile(const std::filesystem::path& path);
    ~OutputFile();
    void append(std::string_view data);
    void close();

private:
    void flush();
    [[noreturn]] static void fail_write(const char* message);

    DiskReservation disk_;
    std::array<char, 64 * 1024> buffer_;
    std::size_t buffered_ = 0;
    int fd_;
};

class JsonArrayFile {
public:
    JsonArrayFile(const std::filesystem::path& path, std::string_view prefix, std::string_view suffix);
    void append(const nlohmann::json& entry);
    void close();

private:
    OutputFile file_;
    std::string_view suffix_;
    bool first_ = true;
};

class ResultWriter {
public:
    ResultWriter(const std::filesystem::path& path, std::string_view input_name, const PageSelection& selected,
                 const mineru::ParseOptions& options, RasterDocument& document, std::stop_token stop);
    ~ResultWriter();

    void append_page(const PageResult& page, PageSize size);
    void finish(const std::function<void()>& packaging = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

void parse_document(WindowManager& windows, RasterDocument& document, const PageSelection& selected,
                    ResultWriter& writer, const std::filesystem::path& work_dir, std::stop_token stop,
                    const std::function<void(std::uint32_t, std::uint32_t, const SegmentPlan*)>& progress = {},
                    const std::filesystem::path& golden = {});

}
