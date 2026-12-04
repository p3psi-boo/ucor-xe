#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace ucor {

class WindowManager;

namespace mineru {

inline constexpr std::string_view kSubmitUrl = "/api/v4/extract/task";
inline constexpr std::string_view kGetTask = "/api/v4/extract/task/{task_id}";
inline constexpr std::string_view kPrepareUploads = "/api/v4/file-urls/batch";
inline constexpr std::string_view kSubmitUrls = "/api/v4/extract/task/batch";
inline constexpr std::string_view kGetBatch = "/api/v4/extract-results/batch/{batch_id}";
inline constexpr std::string_view kPutUpload = "/uploads/{upload_token}";
inline constexpr std::string_view kGetZip = "/results/{download_token}.zip";
inline constexpr std::string_view kZipMarkdown = "full.md";
inline constexpr std::string_view kZipLayout = "layout.json";
inline constexpr std::string_view kZipContentListSuffix = "_content_list.json";
inline constexpr std::string_view kZipModelSuffix = "_model.json";
inline constexpr std::string_view kZipImages = "images/";
inline constexpr std::string_view kInvalidToken = "A0202";
inline constexpr std::string_view kExpiredToken = "A0211";
inline constexpr std::size_t kMaxBatchFiles = 50;
inline constexpr std::uint64_t kMaxFileBytes = 200ULL * 1024 * 1024;
inline constexpr auto kUploadLifetime = std::chrono::hours{24};
inline constexpr std::uint32_t kWebhookRetries = 5;

enum class ErrorCode : std::int32_t {
    ok = 0,
    invalid_content_type = -500,
    internal_error = -10001,
    invalid_argument = -10002,
    upload_url_failed = -60001,
    invalid_format = -60002,
    read_failed = -60003,
    empty_file = -60004,
    file_too_large = -60005,
    too_many_pages = -60006,
    model_unavailable = -60007,
    read_timeout = -60008,
    queue_full = -60009,
    parse_failed = -60010,
    no_valid_file = -60011,
    task_not_found = -60012,
    access_denied = -60013,
    task_running = -60014,
    input_conversion_failed = -60015,
    export_conversion_failed = -60016,
    retry_limit = -60017,
    daily_quota_exhausted = -60018,
    html_quota_exhausted = -60019,
    split_failed = -60020,
    page_count_failed = -60021,
    web_read_failed = -60022
};

enum class TaskState : std::uint8_t { waiting_file, pending, converting, running, done, failed };

constexpr std::string_view state_name(TaskState state) noexcept {
    constexpr std::array<std::string_view, 6> names{
        "waiting-file", "pending", "converting", "running", "done", "failed"
    };
    return names[static_cast<std::size_t>(state)];
}

struct FileOptions {
    bool is_ocr = false;
    std::optional<std::string> data_id;
    std::optional<std::string> page_ranges;
};

struct ParseOptions {
    bool enable_formula = true;
    bool enable_table = true;
    std::string language = "ch";
    std::string model_version = "pipeline";
    std::vector<std::string> extra_formats;
    std::string callback;
    std::string seed;
};

struct UrlCache {
    bool no_cache = false;
    std::int64_t cache_tolerance = 900;
};

struct UrlFile : FileOptions {
    std::string url;
};

struct LocalFile : FileOptions {
    std::string name;
};

struct SingleRequest : UrlFile, ParseOptions, UrlCache {};

struct UploadRequest : ParseOptions {
    std::vector<LocalFile> files;
};

struct UrlBatchRequest : ParseOptions, UrlCache {
    std::vector<UrlFile> files;
};

template<class Data>
struct SuccessEnvelope {
    static constexpr std::int32_t code = 0;
    static constexpr std::string_view msg = "ok";
    std::string trace_id;
    Data data;
};

struct TaskId {
    std::string task_id;
};

struct BatchId {
    std::string batch_id;
};

struct Progress {
    std::uint32_t extracted_pages;
    std::uint32_t total_pages;
    std::string start_time;
    std::optional<std::uint32_t> current_segment;
    std::optional<std::uint32_t> segment_pages;
    std::optional<std::string> phase;
};

struct ResultFields {
    TaskState state;
    std::string err_msg;
    std::optional<std::string> data_id;
    std::optional<std::string> full_zip_url;
    std::optional<Progress> extract_progress;
};

struct TaskResult : TaskId, ResultFields {};

struct BatchItem : ResultFields {
    std::string file_name;
};

struct BatchResult : BatchId {
    std::vector<BatchItem> extract_result;
};

struct UploadResult : BatchId {
    std::vector<std::string> file_urls;
};

struct Webhook {
    std::string checksum;
    std::string content;
};

}

struct ServerConfig {
    std::string host = "::";
    std::uint16_t port = 8000;
    std::string public_base_url;
    std::string bearer_token;
    std::string webhook_uid;
    std::filesystem::path work_dir = "tasks";
    std::filesystem::path web_dir;
    std::uint32_t retention_seconds = 86400;
    std::uint64_t max_file_bytes = mineru::kMaxFileBytes;
    bool allow_insecure_no_auth = false;
    bool allow_private_urls = false;

    void validate() const;
};

class MinerUServer {
public:
    MinerUServer(WindowManager& windows, ServerConfig config);
    ~MinerUServer();

    void serve(std::stop_token stop = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
