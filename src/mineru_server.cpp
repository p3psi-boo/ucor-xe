#include "ucor/mineru_server.hpp"
#include "ucor/ocl_runtime.hpp"
#include "ucor/window_manager.hpp"

#include "result_writer.hpp"

#include <curl/curl.h>
#include <httplib.h>
#include <nlohmann/json.hpp>
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <openssl/rand.h>

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <charconv>
#include <cctype>
#include <cstdio>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <strings.h>
#include <syncstream>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>
#include <unistd.h>
#include <utility>

namespace ucor {

namespace {

using namespace mineru;
using namespace engine;
using Json = nlohmann::json;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr auto max_json_bytes = 1U << 20;

std::string normalize_header_token(std::string_view value) {
    const auto first = value.find_first_not_of(" \t");
    return first == value.npos ? std::string{} :
        lowercase(std::string(value.substr(first, value.find_last_not_of(" \t") - first + 1)));
}

std::string hex(std::span<const unsigned char> bytes) {
    std::string result;
    result.reserve(bytes.size() * 2);
    for (const auto byte : bytes) {
        result += "0123456789abcdef"[byte >> 4];
        result += "0123456789abcdef"[byte & 15];
    }
    return result;
}

std::string random_id() {
    std::array<unsigned char, 16> bytes{};
    if (RAND_bytes(bytes.data(), bytes.size()) != 1) {
        throw Failure(ErrorCode::internal_error, "could not generate ID");
    }
    return hex(bytes);
}

void answer(httplib::Response& response, const Json& body, int status = 200) {
    response.status = status;
    response.set_content(dump(body), "application/json; charset=utf-8");
}

void reply(httplib::Response& response, Json data) {
    answer(response, {{"code", 0}, {"msg", "ok"}, {"trace_id", random_id()},
                      {"data", std::move(data)}});
}

Json reject(httplib::Response& response, ErrorCode code, const char* message, int status = 200) {
    Json body{{"code", static_cast<int>(code)}, {"msg", message}, {"trace_id", random_id()}};
    answer(response, body, status);
    return body;
}

using FileDescriptor = std::unique_ptr<int, decltype([](int* fd) {
    if (*fd >= 0) ::close(*fd);
    delete fd;
})>;

void serve_static(int root, const httplib::Request& request, httplib::Response& response) {
    response.set_header("X-Content-Type-Options", "nosniff");
    response.status = 404;
    const std::string_view path = request.path;
    if (!path.starts_with('/') || (path.size() > 1 && path[1] == '/') ||
        path.find('\0') != path.npos || path.find('\\') != path.npos) return;

    const auto target = std::string_view(request.target).substr(0, request.target.find('?'));
    for (auto pos = target.find('%'); pos != target.npos; pos = target.find('%', pos + 3)) {
        if (target.size() - pos < 3 || !std::isxdigit(static_cast<unsigned char>(target[pos + 1])) ||
            !std::isxdigit(static_cast<unsigned char>(target[pos + 2]))) return;
    }
    auto remaining = path == "/" ? std::string_view("index.html") : path.substr(1);
    FileDescriptor file;
    for (;;) {
        const auto slash = remaining.find('/');
        const auto segment = remaining.substr(0, slash);
        if (segment.empty() || segment == "." || segment == "..") return;
        const auto last = slash == remaining.npos;
        file.reset(new int(::openat(file ? *file : root, std::string(segment).c_str(),
                                    O_RDONLY | O_NOFOLLOW | O_CLOEXEC | (last ? O_NONBLOCK : O_DIRECTORY))));
        if (*file < 0) return;
        if (last) break;
        remaining.remove_prefix(slash + 1);
    }
    struct stat info{};
    if (::fstat(*file, &info) != 0 || !S_ISREG(info.st_mode) || !std::in_range<std::size_t>(info.st_size)) return;

    static const std::map<std::string_view, const char*> mime_types{
        {".html", "text/html; charset=utf-8"}, {".js", "text/javascript; charset=utf-8"},
        {".mjs", "text/javascript; charset=utf-8"}, {".css", "text/css; charset=utf-8"},
        {".json", "application/json; charset=utf-8"}, {".svg", "image/svg+xml"},
        {".png", "image/png"}, {".jpg", "image/jpeg"}, {".jpeg", "image/jpeg"},
        {".webp", "image/webp"}, {".ico", "image/x-icon"}, {".woff2", "font/woff2"},
        {".woff", "font/woff"}, {".ttf", "font/ttf"}, {".wasm", "application/wasm"},
        {".txt", "text/plain; charset=utf-8"}, {".map", "text/plain; charset=utf-8"}
    };
    const auto extension = fs::path(remaining).extension().string();
    const auto mime = mime_types.find(extension);
    const auto* mime_type = mime == mime_types.end() ? "application/octet-stream" : mime->second;
    response.set_header("Cache-Control", path.starts_with("/_app/immutable/") ?
        "public, max-age=31536000, immutable" : extension == ".html" || path == "/openapi.json" ?
        "no-cache" : "public, max-age=3600");
    if (extension == ".html") {
        response.set_header("Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; font-src 'self' data:; worker-src 'self' blob:; connect-src 'self' blob:; "
            "object-src 'none'; base-uri 'self'; frame-ancestors 'self'");
    }
    response.status = 200;
    if (request.method == "HEAD") {
        response.set_content_provider(static_cast<std::size_t>(info.st_size), mime_type, {});
        response.set_header("Content-Length", std::to_string(info.st_size));
        return;
    }
    response.set_content_provider(static_cast<std::size_t>(info.st_size), mime_type,
        [file = std::shared_ptr<int>(std::move(file))](std::size_t offset, std::size_t length, httplib::DataSink& sink) {
            std::array<char, 64 * 1024> buffer;
            while (length > 0) {
                const auto count = ::pread(*file, buffer.data(), std::min(length, buffer.size()), static_cast<off_t>(offset));
                if (count < 0 && errno == EINTR) continue;
                if (count <= 0 || !sink.write(buffer.data(), static_cast<std::size_t>(count))) return false;
                offset += static_cast<std::size_t>(count);
                length -= static_cast<std::size_t>(count);
            }
            return true;
        });
}

std::string name_only(std::string_view value) {
    auto name = std::string(value.substr(value.find_last_of("/\\") + 1));
    if (name.empty() || name == "." || name == "..") {
        return "document";
    }
    if (name.size() > 255 || std::ranges::any_of(name, [](unsigned char ch) {
            return ch < 32 || ch == 127;
        })) {
        throw Failure(ErrorCode::invalid_argument, "invalid file name");
    }
    return name;
}

using Url = std::unique_ptr<CURLU, decltype(&curl_url_cleanup)>;

Url http_url(const std::string& value) {
    const auto prefix = value.find(':');
    if (prefix == value.npos || value.substr(prefix + 1, 2) != std::string(2, '/') ||
        value.find('\0') != value.npos) {
        throw Failure(ErrorCode::invalid_argument, "expected HTTP(S) URL");
    }
    const auto scheme = lowercase(value.substr(0, prefix));
    Url parsed(curl_url(), curl_url_cleanup);
    if (!parsed || (scheme != "http" && scheme != "https") ||
        curl_url_set(parsed.get(), CURLUPART_URL, value.c_str(), CURLU_DISALLOW_USER) != CURLUE_OK) {
        throw Failure(ErrorCode::invalid_argument, "expected HTTP(S) URL");
    }
    return parsed;
}

std::string url_name(const std::string& value) {
    const auto url = http_url(value);
    char* path = nullptr;
    if (curl_url_get(url.get(), CURLUPART_PATH, &path, CURLU_URLDECODE) != CURLUE_OK) {
        throw Failure(ErrorCode::invalid_argument, "invalid URL path");
    }
    const std::unique_ptr<char, decltype(&curl_free)> owned(path, curl_free);
    return name_only(path);
}

bool identifier(std::string_view value, std::size_t limit, std::string_view punctuation) {
    return value.size() <= limit && std::ranges::all_of(value, [&](unsigned char ch) {
        return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'z') ||
            (ch >= 'A' && ch <= 'Z') || punctuation.find(ch) != punctuation.npos;
    });
}

ParseOptions parse_options(const Json& json) {
    ParseOptions options;
    options.enable_formula = json.value("enable_formula", options.enable_formula);
    options.enable_table = json.value("enable_table", options.enable_table);
    options.language = json.value("language", options.language);
    options.model_version = json.value("model_version", options.model_version);
    options.extra_formats = json.value("extra_formats", options.extra_formats);
    options.callback = json.value("callback", options.callback);
    options.seed = json.value("seed", options.seed);
    if (!options.extra_formats.empty()) {
        throw Failure(ErrorCode::invalid_argument, "extra_formats are not supported");
    }
    if (options.model_version != "pipeline" && options.model_version != "vlm") {
        throw Failure(ErrorCode::invalid_argument, "model_version must be pipeline or vlm");
    }
    if (!identifier(options.seed, 64, "_") || (!options.callback.empty() && options.seed.empty())) {
        throw Failure(ErrorCode::invalid_argument, "callback requires an alphanumeric seed of up to 64 characters");
    }
    if (!options.callback.empty()) {
        http_url(options.callback);
    }
    return options;
}

struct Input {
    std::string name;
    std::string url;
    FileOptions options;
    Ranges ranges;
};

Input parse_input(const Json& json, bool upload) {
    Input input;
    input.options.is_ocr = json.value("is_ocr", false);
    if (json.contains("data_id")) {
        input.options.data_id = json.at("data_id").get<std::string>();
        if (!identifier(*input.options.data_id, 128, "_.-")) {
            throw Failure(ErrorCode::invalid_argument, "invalid data_id");
        }
    }
    if (json.contains("page_ranges")) {
        input.options.page_ranges = json.at("page_ranges").get<std::string>();
        input.ranges = page_ranges(*input.options.page_ranges);
    }
    if (upload) {
        const auto name = json.at("name").get<std::string>();
        if (name.empty()) {
            throw Failure(ErrorCode::invalid_argument, "name is required");
        }
        input.name = name_only(name);
    } else {
        input.url = json.at("url").get<std::string>();
        input.name = url_name(input.url);
    }
    return input;
}

struct CurlEnvironment {
    CurlEnvironment() {
        if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) {
            throw Failure(ErrorCode::internal_error, "could not initialize HTTP client");
        }
    }
    ~CurlEnvironment() { curl_global_cleanup(); }
};

struct WorkDirectoryLock {
    explicit WorkDirectoryLock(const fs::path& directory) {
        fs::create_directories(directory);
        fd = open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (fd == -1) throw std::runtime_error("could not open work directory");
        if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
            close(fd);
            throw std::runtime_error("could not lock work directory");
        }
    }

    ~WorkDirectoryLock() { close(fd); }
    WorkDirectoryLock(const WorkDirectoryLock&) = delete;
    WorkDirectoryLock& operator=(const WorkDirectoryLock&) = delete;

private:
    int fd;
};

using Curl = std::unique_ptr<CURL, decltype(&curl_easy_cleanup)>;

bool public_ipv4(std::uint32_t ip) {
    const auto first = ip >> 24;
    const auto second = (ip >> 16) & 255;
    return first != 0 && first != 10 && first != 127 && first < 224 &&
        !(first == 100 && second >= 64 && second <= 127) &&
        !(first == 169 && second == 254) &&
        !(first == 172 && second >= 16 && second <= 31) &&
        !(first == 192 && second == 168);
}

curl_socket_t open_public_socket(void*, curlsocktype purpose, struct curl_sockaddr* peer) {
    if (purpose != CURLSOCKTYPE_IPCXN) return CURL_SOCKET_BAD;
    bool allowed = false;
    if (peer->family == AF_INET && peer->addrlen >= sizeof(sockaddr_in)) {
        const auto& address = reinterpret_cast<const sockaddr_in&>(peer->addr);
        allowed = public_ipv4(ntohl(address.sin_addr.s_addr));
    } else if (peer->family == AF_INET6 && peer->addrlen >= sizeof(sockaddr_in6)) {
        const auto& address = reinterpret_cast<const sockaddr_in6&>(peer->addr).sin6_addr;
        if (IN6_IS_ADDR_V4MAPPED(&address)) {
            std::uint32_t ipv4;
            std::memcpy(&ipv4, address.s6_addr + 12, sizeof(ipv4));
            allowed = public_ipv4(ntohl(ipv4));
        } else {
            allowed = (address.s6_addr[0] & 0xe0) == 0x20;
        }
    }
    return allowed ? socket(peer->family, peer->socktype | SOCK_CLOEXEC, peer->protocol) : CURL_SOCKET_BAD;
}

Curl http_client(const std::string& url, std::stop_token& stop, long seconds, bool allow_private_urls) {
    Curl curl(curl_easy_init(), curl_easy_cleanup);
    if (!curl) {
        throw Failure(ErrorCode::internal_error, "could not create HTTP client");
    }
    curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
    if (curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, "http,https") != CURLE_OK ||
        curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS_STR, "http,https") != CURLE_OK ||
        (!allow_private_urls &&
         (curl_easy_setopt(curl.get(), CURLOPT_PROXY, "") != CURLE_OK ||
          curl_easy_setopt(curl.get(), CURLOPT_OPENSOCKETFUNCTION, open_public_socket) != CURLE_OK))) {
        throw Failure(ErrorCode::internal_error, "could not configure HTTP client");
    }
    curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 10L);
    curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, seconds);
    curl_easy_setopt(curl.get(), CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(curl.get(), CURLOPT_XFERINFODATA, &stop);
    curl_easy_setopt(curl.get(), CURLOPT_XFERINFOFUNCTION,
                     +[](void* token, curl_off_t, curl_off_t, curl_off_t, curl_off_t) -> int {
                         return static_cast<std::stop_token*>(token)->stop_requested();
                     });
    return curl;
}

struct InputFile {
    DiskReservation disk;
    FileDescriptor file;
    const std::uint64_t limit;
    std::uint64_t size = 0;
    std::exception_ptr failure;

    InputFile(const fs::path& path, std::uint64_t maximum)
        : disk(path.parent_path()),
          file(new int(::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600))), limit(maximum) {
        if (*file < 0) fail_write();
    }

    void expect(std::uint64_t length) {
        if (length > limit) throw Failure(ErrorCode::file_too_large, "input exceeds configured byte limit");
        if (length > size) disk.ensure(length - size, 0);
    }

    bool append(const char* data, std::size_t length) noexcept {
        try {
            if (length > limit - size) throw Failure(ErrorCode::file_too_large, "input exceeds configured byte limit");
            disk.ensure(length, std::min(kMiB, limit - size));
            while (length) {
                const auto count = ::write(*file, data, length);
                if (count < 0 && errno == EINTR) continue;
                if (count <= 0) fail_write();
                size += count;
                disk.consume(count);
                data += count;
                length -= count;
            }
            return true;
        } catch (...) {
            failure = std::current_exception();
            return false;
        }
    }

    void close() {
        if (failure) std::rethrow_exception(failure);
        if (::close(std::exchange(*file, -1)) != 0) fail_write();
        disk.release();
    }

    [[noreturn]] static void fail_write() {
        if (errno == ENOSPC || errno == EDQUOT)
            throw DiskFull("insufficient disk space for input file");
        throw Failure(ErrorCode::read_failed, "could not write input file");
    }
};

void download(const std::string& url, const fs::path& path, std::stop_token stop, const ServerConfig& config) {
    InputFile file(path, config.max_file_bytes);
    constexpr long minimum_rate = 16 * 1024;
    const auto seconds = 120L + static_cast<long>((config.max_file_bytes + kMiB - 1) / kMiB);
    auto curl = http_client(url, stop, seconds, config.allow_private_urls);
    curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_MAXREDIRS, 5L);
    curl_easy_setopt(curl.get(), CURLOPT_LOW_SPEED_LIMIT, minimum_rate);
    curl_easy_setopt(curl.get(), CURLOPT_LOW_SPEED_TIME, 30L);
    curl_easy_setopt(curl.get(), CURLOPT_MAXFILESIZE_LARGE, static_cast<curl_off_t>(config.max_file_bytes));
    struct Headers {
        InputFile& file;
        bool successful = false;
    } headers{file};
    curl_easy_setopt(curl.get(), CURLOPT_HEADERDATA, &headers);
    curl_easy_setopt(curl.get(), CURLOPT_HEADERFUNCTION,
                     (+[](char* data, std::size_t size, std::size_t count, void* state) -> std::size_t {
                         const std::string_view header(data, size * count);
                         auto& [input, successful] = *static_cast<Headers*>(state);
                         if (header.starts_with("HTTP/")) {
                             const auto space = header.find(' ');
                             successful = space != header.npos && header.substr(space + 1).starts_with('2');
                         }
                         constexpr std::string_view key = "Content-Length:";
                         if (!successful || header.size() < key.size() ||
                             strncasecmp(data, key.data(), key.size())) return header.size();
                         const auto value = trim_view(header.substr(key.size()));
                         std::uint64_t length{};
                         const auto [end, status] = std::from_chars(value.data(), value.data() + value.size(), length);
                         if (status != std::errc{} || end != value.data() + value.size()) return header.size();
                         try {
                             input.expect(length);
                             return header.size();
                         } catch (...) {
                             input.failure = std::current_exception();
                             return 0;
                         }
                     }));
    curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &file);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION,
                     +[](char* data, std::size_t size, std::size_t count, void* output) -> std::size_t {
                         const auto length = size * count;
                         return static_cast<InputFile*>(output)->append(data, length) ? length : 0;
                     });
    const auto status = curl_easy_perform(curl.get());
    file.close();
    if (status == CURLE_FILESIZE_EXCEEDED)
        throw Failure(ErrorCode::file_too_large, "input exceeds configured byte limit");
    if (status == CURLE_OPERATION_TIMEDOUT)
        throw Failure(ErrorCode::read_timeout, "input download timed out");
    long http = 0;
    curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &http);
    if (status != CURLE_OK || http < 200 || http >= 300)
        throw Failure(ErrorCode::read_failed, "input download failed");
}

struct Delivery {
    std::string url;
    std::string seed;
    std::string content;
    std::uint32_t retries = 0;
};

bool deliver(const Delivery& delivery, const std::string& uid, std::stop_token stop, bool allow_private_urls) {
    const auto input = uid + delivery.seed + delivery.content;
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int size = 0;
    if (EVP_Digest(input.data(), input.size(), digest.data(), &size, EVP_sha256(), nullptr) != 1) {
        throw Failure(ErrorCode::internal_error, "could not sign webhook");
    }
    const auto body = dump({{"checksum", hex(std::span(digest.data(), size))}, {"content", delivery.content}});
    const std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers(
        curl_slist_append(nullptr, "Content-Type: application/json; charset=utf-8"), curl_slist_free_all);
    if (!headers) {
        throw Failure(ErrorCode::internal_error, "could not create webhook headers");
    }
    auto curl = http_client(delivery.url, stop, 15L, allow_private_urls);
    curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
    curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDS, body.data());
    curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(body.size()));
    curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION,
                     +[](char*, std::size_t size, std::size_t count, void*) { return size * count; });
    long http = 0;
    return curl_easy_perform(curl.get()) == CURLE_OK &&
        curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &http) == CURLE_OK && http == 200;
}

std::string now() {
    const auto epoch = std::time(nullptr);
    std::tm time{};
    gmtime_r(&epoch, &time);
    std::ostringstream out;
    out << std::put_time(&time, "%Y-%m-%d %H:%M:%S");
    return out.str();
}

constexpr auto upload_prefix = kPutUpload.substr(0, kPutUpload.find('{'));
constexpr auto download_prefix = kGetZip.substr(0, kGetZip.find('{'));
constexpr auto download_suffix = kGetZip.substr(kGetZip.find('}') + 1);
constexpr std::string_view id_pattern = "([a-f0-9]{32})";
const auto upload_route = std::string(upload_prefix) + std::string(id_pattern);
const auto download_route = std::string(download_prefix) + std::string(id_pattern) + "\\" + std::string(download_suffix);

std::string_view log_route(const httplib::Request* request) {
    if (!request) return "<connection>";
    const std::string_view path = request->path;
    if (request->method == "PUT" && path.starts_with(upload_prefix)) return "PUT /uploads/:token";
    if (request->method == "GET" || request->method == "HEAD") {
        if (path.starts_with(download_prefix)) return "GET /results/:token.zip";
        if (path.starts_with(kGetBatch.substr(0, kGetBatch.find('{')))) return "GET /api/v4/extract-results/batch/:id";
        if (path.starts_with(kGetTask.substr(0, kGetTask.find('{')))) return "GET /api/v4/extract/task/:id";
        if (path == "/health") return "GET /health";
    }
    if (request->method == "POST") {
        if (path == kPrepareUploads) return "POST /api/v4/file-urls/batch";
        if (path == kSubmitUrl) return "POST /api/v4/extract/task";
        if (path == kSubmitUrls) return "POST /api/v4/extract/task/batch";
    }
    return "<unmatched>";
}

struct UploadProgress {
    Clock::time_point started = Clock::now();
    std::uint64_t received_bytes = 0;
};

void log_http_error(const httplib::Request* request, Json entry, const UploadProgress* upload = nullptr) {
    entry["route"] = log_route(request);
    if (request && request->has_header("Content-Length")) {
        entry["content_length"] = request->get_header_value_u64("Content-Length");
    }
    if (upload) {
        entry["received_bytes"] = upload->received_bytes;
        entry["elapsed_ms"] = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - upload->started).count();
    }
    std::osyncstream(std::cerr) << "mineru_http_error " << dump(entry) << std::endl;
}

void reject_http(const httplib::Request& request, httplib::Response& response, ErrorCode code,
                 const char* message, int status, const UploadProgress* upload = nullptr) {
    auto entry = reject(response, code, message, status);
    entry["status"] = status;
    log_http_error(&request, std::move(entry), upload);
}

struct Task {
    std::string id;
    std::string batch_id;
    Input input;
    std::shared_ptr<const ParseOptions> options;
    fs::path directory;
    std::string base_url;
    ResultFields result;
    std::string upload_token;
    std::string download_token;
    std::optional<Clock::time_point> completed_at;
    bool uploading = false;
    ErrorCode error = ErrorCode::ok;
};

struct Batch {
    std::vector<std::shared_ptr<Task>> tasks;
    Clock::time_point expires;
    std::size_t unfinished;
    std::optional<Clock::time_point> completed_at;
};

Json fields(const Task& task) {
    const auto& result = task.result;
    Json data{{"state", state_name(result.state)}, {"err_msg", result.err_msg}};
    if (task.error != ErrorCode::ok) data["err_code"] = static_cast<int>(task.error);
    if (result.data_id) data["data_id"] = *result.data_id;
    if (result.full_zip_url) data["full_zip_url"] = *result.full_zip_url;
    if (result.extract_progress) {
        const auto& progress = *result.extract_progress;
        auto& value = data["extract_progress"];
        value = {{"extracted_pages", progress.extracted_pages}, {"total_pages", progress.total_pages},
                 {"start_time", progress.start_time}};
        if (progress.current_segment) value["current_segment"] = *progress.current_segment;
        if (progress.segment_pages) value["segment_pages"] = *progress.segment_pages;
        if (progress.phase) value["phase"] = *progress.phase;
    }
    return data;
}

Json task_result(const Task& task) {
    auto data = fields(task);
    data["task_id"] = task.id;
    return data;
}

Json batch_result(std::string_view id, const Batch& batch) {
    Json items = Json::array();
    for (const auto& task : batch.tasks) {
        auto item = fields(*task);
        item["file_name"] = task->input.name;
        items.push_back(std::move(item));
    }
    return {{"batch_id", id}, {"extract_result", std::move(items)}};
}

}

void ServerConfig::validate() const {
    if (bearer_token.empty() && !allow_insecure_no_auth &&
        host != "127.0.0.1" && host != "::1" && host != "localhost") {
        throw std::invalid_argument("non-loopback listening requires --token or --allow-insecure-no-auth");
    }
    if (!retention_seconds) throw std::invalid_argument("retention must be greater than zero");
    if (!max_file_bytes || max_file_bytes > std::numeric_limits<std::size_t>::max() ||
        max_file_bytes > std::numeric_limits<curl_off_t>::max() || max_file_bytes > 64 * 1024 * kMiB)
        throw std::invalid_argument("--max-file-bytes must be between 1 and 64 GiB in bytes");
}

struct MinerUServer::Impl {
    WindowManager& windows;
    ServerConfig config;
    CurlEnvironment curl;
    httplib::Server http;
    std::mutex mutex;
    std::condition_variable_any changed;
    std::unordered_map<std::string, std::shared_ptr<Task>> tasks;
    std::unordered_map<std::string, std::shared_ptr<Task>> uploads;
    std::unordered_map<std::string, std::shared_ptr<Task>> downloads;
    std::unordered_map<std::string, Batch> batches;
    static constexpr std::size_t kMaxPendingTasks = 256;
    static constexpr std::size_t kMaxWaitingUploads = 256;
    std::deque<std::shared_ptr<Task>> pending;
    std::multimap<Clock::time_point, Delivery> callbacks;
    std::set<std::string> active_callback_urls;

    Impl(WindowManager& windows, ServerConfig config)
        : windows(windows), config(std::move(config)) {
        this->config.validate();
        auto& base = this->config.public_base_url;
        if (!base.empty()) {
            const auto url = http_url(base);
            char* field = nullptr;
            for (const auto part : {CURLUPART_QUERY, CURLUPART_FRAGMENT}) {
                if (curl_url_get(url.get(), part, &field, 0) == CURLUE_OK) {
                    curl_free(field);
                    throw Failure(ErrorCode::invalid_argument, "public base URL cannot contain a query or fragment");
                }
            }
            while (base.ends_with('/')) base.pop_back();
        }
    }

    std::string base_url(const httplib::Request& request) const {
        if (!config.public_base_url.empty()) return config.public_base_url;
        auto host = request.get_header_value("Host");
        if (host.empty()) host = "localhost:" + std::to_string(config.port);
        if (host.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-:[]") != host.npos) {
            throw Failure(ErrorCode::invalid_argument, "invalid Host header");
        }
        auto base = "http:" + std::string(2, '/') + host;
        http_url(base);
        return base;
    }

    std::shared_ptr<Task> make_task(Input input, std::shared_ptr<const ParseOptions> options,
                                    const std::string& batch, const std::string& base, bool upload) {
        auto id = random_id();
        auto directory = config.work_dir / id;
        auto data_id = input.options.data_id;
        return std::make_shared<Task>(Task{
            std::move(id), batch, std::move(input), std::move(options), std::move(directory), base,
            {upload ? TaskState::waiting_file : TaskState::pending, "", std::move(data_id), {}, {}},
            upload ? random_id() : std::string{}, random_id(), {}
        });
    }

    void submit(const httplib::Request& request, httplib::Response& response,
                const httplib::ContentReader& read, bool batch, bool upload) {
        const auto content_type = request.get_header_value("Content-Type");
        if (lowercase(trim(std::string_view(content_type).substr(0, content_type.find(';')))) != "application/json") {
            reject(response, ErrorCode::invalid_content_type, "expected application/json");
            return;
        }
        std::string body;
        bool oversized = false;
        if (!read([&](const char* data, std::size_t size) {
                oversized = size > max_json_bytes - body.size();
                if (oversized) return false;
                body.append(data, size);
                return true;
            })) {
            reject(response, ErrorCode::invalid_argument, oversized ? "request JSON exceeds 1 MiB" : "could not read request JSON");
            return;
        }
        try {
            const auto json = Json::parse(body);
            auto options = std::make_shared<const ParseOptions>(parse_options(json));
            if (!options->callback.empty() && config.webhook_uid.empty()) {
                throw Failure(ErrorCode::invalid_argument, "callback requires a configured webhook UID");
            }
            if (!upload) {
                static_cast<void>(json.value("no_cache", false));
                if (json.contains("cache_tolerance") && !json.at("cache_tolerance").is_number_integer()) {
                    throw Failure(ErrorCode::invalid_argument, "cache_tolerance must be an integer");
                }
            }
            const auto base = base_url(request);
            const auto id = batch ? random_id() : std::string{};
            std::vector<std::shared_ptr<Task>> new_tasks;
            if (batch) {
                const auto& files = json.at("files");
                if (!files.is_array() || files.empty() || files.size() > kMaxBatchFiles) {
                    throw Failure(ErrorCode::invalid_argument, "files must contain 1 to 50 entries");
                }
                for (const auto& file : files) {
                    new_tasks.push_back(make_task(parse_input(file, upload), options, id, base, upload));
                }
            } else {
                new_tasks.push_back(make_task(parse_input(json, false), options, id, base, false));
            }
            Json data;
            if (batch) {
                data["batch_id"] = id;
                if (upload) {
                    auto urls = Json::array();
                    for (const auto& task : new_tasks) {
                        urls.push_back(base + std::string(upload_prefix) + task->upload_token);
                    }
                    data["file_urls"] = std::move(urls);
                }
            } else {
                data["task_id"] = new_tasks.front()->id;
            }
            {
                std::lock_guard lock(mutex);
                const auto now = Clock::now();
                if (upload) {
                    for (auto& entry : batches) expire_uploads(entry.second, now);
                    if (new_tasks.size() + static_cast<std::size_t>(std::ranges::count_if(uploads, [](const auto& entry) {
                            return entry.second->result.state == TaskState::waiting_file;
                        })) > kMaxWaitingUploads) {
                        throw Failure(ErrorCode::queue_full, "waiting upload queue is full");
                    }
                } else if (new_tasks.size() > kMaxPendingTasks - pending.size()) {
                    throw Failure(ErrorCode::queue_full, "OCR task queue is full");
                }
                if (batch) {
                    batches.emplace(id, Batch{new_tasks, now + kUploadLifetime, new_tasks.size(), {}});
                }
                for (const auto& task : new_tasks) {
                    tasks.emplace(task->id, task);
                    if (upload) uploads.emplace(task->upload_token, task);
                    else pending.push_back(task);
                }
            }
            changed.notify_all();
            reply(response, std::move(data));
        } catch (const Json::exception& failure) {
            reject(response, ErrorCode::invalid_argument, failure.what());
        } catch (const Failure& failure) {
            reject(response, failure.code, failure.what());
        }
    }

    void put(const httplib::Request& request, httplib::Response& response, const httplib::ContentReader& read) {
        UploadProgress progress;
        const auto fail = [&](ErrorCode code, const char* message, int status) {
            response.set_header("Connection", "close");
            reject_http(request, response, code, message, status, &progress);
        };
        const auto content_length = request.get_header_value_u64("Content-Length");
        if (content_length > config.max_file_bytes) {
            fail(ErrorCode::file_too_large, "input exceeds configured byte limit", 413);
            return;
        }
        const auto [type, types_end] = request.headers.equal_range("Content-Type");
        if (std::any_of(type, types_end, [](const auto& header) {
                const std::string_view value = header.second;
                return normalize_header_token(value.substr(0, value.find(';'))) == "multipart/form-data";
            })) {
            fail(ErrorCode::invalid_content_type, "multipart/form-data is not supported for raw uploads", 415);
            return;
        }
        const auto [encoding, encodings_end] = request.headers.equal_range("Content-Encoding");
        if (std::any_of(encoding, encodings_end, [](const auto& header) {
                std::string_view value = header.second;
                for (;;) {
                    const auto comma = value.find(',');
                    const auto token = normalize_header_token(value.substr(0, comma));
                    if (!token.empty() && token != "identity") return true;
                    if (comma == value.npos) return false;
                    value.remove_prefix(comma + 1);
                }
            })) {
            fail(ErrorCode::invalid_content_type, "unsupported Content-Encoding", 415);
            return;
        }
        std::shared_ptr<Task> task;
        fs::path path;
        {
            std::lock_guard lock(mutex);
            const auto target = uploads.find(request.matches[1].str());
            if (target == uploads.end()) {
                fail(ErrorCode::task_not_found, "upload not found", 404);
                return;
            }
            task = target->second;
            if (Clock::now() >= batches.at(task->batch_id).expires) {
                fail(ErrorCode::access_denied, "upload URL expired", 403);
                return;
            }
            if (task->uploading) {
                fail(ErrorCode::task_running, "upload in progress", 409);
                return;
            }
            if (task->result.state != TaskState::waiting_file) {
                response.status = 200;
                return;
            }
            path = task->directory / "input";
            task->uploading = true;
        }
        try {
            fs::create_directories(task->directory);
            InputFile file(path, config.max_file_bytes);
            file.expect(content_length);
            const auto received = read([&](const char* data, std::size_t size) {
                progress.received_bytes += size;
                return file.append(data, size);
            });
            file.close();
            if (response.status == 413) throw Failure(ErrorCode::file_too_large, "input exceeds configured byte limit");
            if (response.status == 415) throw Failure(ErrorCode::invalid_content_type, "unsupported Content-Encoding");
            if (!received) throw Failure(ErrorCode::read_failed, "upload did not finish");
            if (file.size == 0) throw Failure(ErrorCode::empty_file, "empty upload");
            {
                std::lock_guard lock(mutex);
                auto& batch = batches.at(task->batch_id);
                expire_uploads(batch, Clock::now());
                if (task->result.state != TaskState::waiting_file) {
                    throw Failure(ErrorCode::access_denied, "upload URL expired");
                }
                if (pending.size() == kMaxPendingTasks) {
                    throw Failure(ErrorCode::queue_full, "OCR task queue is full");
                }
                pending.push_back(task);
                task->result.state = TaskState::pending;
                task->uploading = false;
            }
            changed.notify_all();
            response.status = 200;
        } catch (...) {
            std::error_code ignored;
            fs::remove(path, ignored);
            {
                std::lock_guard lock(mutex);
                task->uploading = false;
            }
            if (response.status == 413) {
                response.set_header("Connection", "close");
                response.user_data.set("upload_progress", progress);
                return;
            }
            try {
                throw;
            } catch (const Failure& failure) {
                const auto code = failure.code;
                fail(code, failure.what(), code == ErrorCode::access_denied ? 403 :
                     code == ErrorCode::file_too_large ? 413 : code == ErrorCode::invalid_content_type ? 415 : 400);
            } catch (const DiskFull&) {
                fail(ErrorCode::internal_error, "insufficient disk space for input file", 507);
            } catch (const fs::filesystem_error& failure) {
                if (failure.code() == std::errc::no_space_on_device || failure.code().value() == EDQUOT) {
                    fail(ErrorCode::internal_error, "insufficient disk space for input file", 507);
                } else {
                    fail(ErrorCode::internal_error, "could not prepare input file", 500);
                }
            } catch (...) {
                fail(ErrorCode::internal_error, "internal server error", 500);
            }
        }
    }

    void finish(const std::shared_ptr<Task>& task, ErrorCode code, std::string message) {
        task->error = code;
        task->result.state = code == ErrorCode::ok ? TaskState::done : TaskState::failed;
        task->result.err_msg = std::move(message);
        if (task->result.state == TaskState::done) {
            task->result.full_zip_url = task->base_url + std::string(download_prefix) +
                task->download_token + std::string(download_suffix);
            downloads.emplace(task->download_token, task);
        }
        std::optional<Json> result;
        if (task->batch_id.empty()) {
            task->completed_at = Clock::now();
            if (!task->options->callback.empty()) result = task_result(*task);
        } else {
            auto& batch = batches.at(task->batch_id);
            if (--batch.unfinished == 0) {
                batch.completed_at = Clock::now();
                if (!task->options->callback.empty()) result = batch_result(task->batch_id, batch);
            }
        }
        if (result) {
            callbacks.emplace(Clock::now(), Delivery{task->options->callback, task->options->seed, dump(*result)});
            changed.notify_all();
        }
    }

    void expire_uploads(Batch& batch, Clock::time_point now) {
        if (!batch.unfinished || now < batch.expires) return;
        for (const auto& task : batch.tasks) {
            if (task->result.state == TaskState::waiting_file) {
                finish(task, ErrorCode::no_valid_file, "upload url expired (-60011)");
            }
        }
    }

    void cleanup(std::stop_token stop) {
        const auto retention = std::chrono::seconds{config.retention_seconds};
        const auto interval = std::min(retention, std::chrono::seconds{60});
        while (!stop.stop_requested()) {
            std::vector<fs::path> directories;
            {
                std::unique_lock lock(mutex);
                changed.wait_for(lock, stop, interval, [] { return false; });
                if (stop.stop_requested()) return;
                const auto now = Clock::now();
                for (auto& [id, batch] : batches) expire_uploads(batch, now);
                const auto expired = [&](const auto& completed_at) {
                    return completed_at && now - *completed_at >= retention;
                };
                const auto retire = [&](const Task& task) {
                    uploads.erase(task.upload_token);
                    downloads.erase(task.download_token);
                    directories.push_back(task.directory);
                };
                std::erase_if(batches, [&](const auto& entry) {
                    const auto& batch = entry.second;
                    if (!expired(batch.completed_at) ||
                        std::ranges::any_of(batch.tasks, [](const auto& task) { return task->uploading; })) return false;
                    for (const auto& task : batch.tasks) {
                        retire(*task);
                        tasks.erase(task->id);
                    }
                    return true;
                });
                std::erase_if(tasks, [&](const auto& entry) {
                    if (!expired(entry.second->completed_at)) return false;
                    retire(*entry.second);
                    return true;
                });
            }
            for (const auto& directory : directories) {
                std::error_code error;
                fs::remove_all(directory, error);
                if (error) std::fprintf(stderr, "could not remove expired MinerU result: %s\n", error.message().c_str());
            }
        }
    }

    void execute(std::stop_token stop) {
        while (!stop.stop_requested()) {
            std::shared_ptr<Task> task;
            {
                std::unique_lock lock(mutex);
                changed.wait(lock, stop, [&] { return !pending.empty(); });
                if (stop.stop_requested()) return;
                task = std::move(pending.front());
                pending.pop_front();
                task->result.state = TaskState::converting;
            }
            auto code = ErrorCode::ok;
            std::string error;
            const auto input = task->directory / "input";
            try {
                fs::create_directories(task->directory);
                if (!task->input.url.empty()) download(task->input.url, input, stop, config);
                const auto initial = plan_document_segment(task->directory, {1, true, 0, 0, 0}, 0, 1);
                const auto document = open_raster_document(input, initial.mupdf_store_bytes);
                const PageSelection selected(task->input.ranges, raster_page_count(*document));
                {
                    std::lock_guard lock(mutex);
                    task->result.state = TaskState::running;
                    task->result.extract_progress = Progress{0, selected.total_count(), now(), {}, {}, "parsing"};
                }
                ResultWriter writer(task->directory / "full.zip", task->input.name, selected, *task->options, *document, stop);
                parse_document(windows, *document, selected, writer, task->directory, stop,
                               [&](std::uint32_t count, std::uint32_t segment, const SegmentPlan* plan) {
                    std::lock_guard lock(mutex);
                    auto& progress = *task->result.extract_progress;
                    progress.extracted_pages = count;
                    if (plan) {
                        progress.current_segment = segment;
                        progress.segment_pages = plan->segment_pages;
                    }
                });
                writer.finish([&] {
                    std::lock_guard lock(mutex);
                    task->result.extract_progress->phase = "packaging";
                });
            } catch (const Failure& failure) {
                code = failure.code;
                error = failure.what();
            } catch (const std::exception& failure) {
                code = ErrorCode::parse_failed;
                error = failure.what();
                if (error.empty()) error = "parsing failed";
            }
            std::error_code ignored;
            if (code == ErrorCode::ok) fs::remove(input, ignored);
            else fs::remove_all(task->directory, ignored);
            std::lock_guard lock(mutex);
            finish(task, code, std::move(error));
        }
    }

    void send_callbacks(std::stop_token stop) {
        const auto next_delivery = [&] {
            return std::ranges::find_if(callbacks, [&](const auto& entry) {
                return !active_callback_urls.contains(entry.second.url);
            });
        };
        while (!stop.stop_requested()) {
            Delivery delivery;
            {
                std::unique_lock lock(mutex);
                auto next = callbacks.end();
                changed.wait(lock, stop, [&] {
                    next = next_delivery();
                    return next != callbacks.end();
                });
                if (stop.stop_requested()) return;
                const auto due = next->first;
                if (Clock::now() < due) {
                    changed.wait_until(lock, stop, due, [&] {
                        const auto candidate = next_delivery();
                        return candidate == callbacks.end() || candidate->first < due;
                    });
                    continue;
                }
                active_callback_urls.insert(next->second.url);
                delivery = std::move(callbacks.extract(next).mapped());
            }
            bool retry = false;
            try {
                retry = !deliver(delivery, config.webhook_uid, stop, config.allow_private_urls);
            } catch (const std::exception& failure) {
                std::fprintf(stderr, "webhook failed: %s\n", failure.what());
            }
            {
                std::lock_guard lock(mutex);
                active_callback_urls.erase(delivery.url);
                if (retry && !stop.stop_requested() && delivery.retries < kWebhookRetries) {
                    const auto due = Clock::now() + std::chrono::seconds(1U << delivery.retries++);
                    callbacks.emplace(due, std::move(delivery));
                }
            }
            changed.notify_all();
        }
    }

    void serve(std::stop_token stop) {
        if (stop.stop_requested()) return;
        const WorkDirectoryLock work(config.work_dir);
        const std::regex task_directory{std::string(id_pattern)};
        for (const auto& entry : fs::directory_iterator(config.work_dir)) {
            if (fs::is_directory(entry.symlink_status()) &&
                std::regex_match(entry.path().filename().string(), task_directory)) {
                fs::remove_all(entry.path());
            }
        }
        const std::regex upload_pattern(upload_route);
        const std::regex download_pattern(download_route);
        const auto token = "Bearer " + config.bearer_token;
        const FileDescriptor web_root(config.web_dir.empty() ? nullptr :
            new int(::open(config.web_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)));
        http.set_read_timeout(60, 0);
        http.set_write_timeout(60, 0);
        http.set_payload_max_length(static_cast<std::size_t>(config.max_file_bytes));
        http.set_ipv6_v6only(false);
        http.set_pre_routing_handler([&](const httplib::Request& request, httplib::Response& response) {
            const std::string_view path = request.path;
            const auto prefix = path.substr(0, path.find('/', 1));
            const auto read = request.method == "GET" || request.method == "HEAD";
            if (read && prefix != "/health" && prefix != "/api" && prefix != "/uploads" && prefix != "/results") {
                if (!web_root || *web_root < 0) return httplib::Server::HandlerResponse::Unhandled;
                serve_static(*web_root, request, response);
                return httplib::Server::HandlerResponse::Handled;
            }
            if (config.bearer_token.empty() ||
                (read && path == "/health") ||
                (request.method == "PUT" && std::regex_match(request.path, upload_pattern)) ||
                (read && std::regex_match(request.path, download_pattern))) {
                return httplib::Server::HandlerResponse::Unhandled;
            }
            const auto auth = request.get_header_value("Authorization");
            if (auth.size() == token.size() && CRYPTO_memcmp(auth.data(), token.data(), auth.size()) == 0) {
                return httplib::Server::HandlerResponse::Unhandled;
            }
            response.set_header("WWW-Authenticate", "Bearer");
            response.set_header("Connection", "close");
            answer(response, {{"success", false}, {"msgCode", kInvalidToken}, {"msg", "user authenticate failed"}}, 401);
            return httplib::Server::HandlerResponse::Handled;
        });
        http.set_pre_request_handler([&](const httplib::Request& request, httplib::Response& response) {
            if (request.method == "POST" &&
                (request.path == kSubmitUrl || request.path == kSubmitUrls || request.path == kPrepareUploads) &&
                request.get_header_value_u64("Content-Length") > max_json_bytes) {
                response.set_header("Connection", "close");
                reject(response, ErrorCode::invalid_argument, "request JSON exceeds 1 MiB");
                return httplib::Server::HandlerResponse::Handled;
            }
            return httplib::Server::HandlerResponse::Unhandled;
        });
        http.set_error_handler([&](const httplib::Request& request, httplib::Response& response) {
            if (!response.body.empty() || request.method != "PUT" || !std::regex_match(request.path, upload_pattern)) return;
            const auto* progress = response.user_data.get<UploadProgress>("upload_progress");
            if (response.status == 413) {
                reject_http(request, response, ErrorCode::file_too_large, "input exceeds configured byte limit", 413, progress);
            } else {
                reject_http(request, response, ErrorCode::read_failed, httplib::status_message(response.status), response.status);
            }
        });
        http.set_exception_handler([](const httplib::Request& request, httplib::Response& response, std::exception_ptr) {
            if (request.method == "PUT") response.set_header("Connection", "close");
            reject_http(request, response, ErrorCode::internal_error, "internal server error", 500);
        });
        http.set_error_logger([](const httplib::Error& error, const httplib::Request* request) {
            log_http_error(request, {{"status", nullptr}, {"code", static_cast<int>(error)},
                                     {"msg", httplib::to_string(error)}, {"trace_id", nullptr}});
        });
        http.Post(std::string(kSubmitUrl), [&](const auto& req, auto& res, const auto& read) {
            submit(req, res, read, false, false);
        });
        http.Post(std::string(kSubmitUrls), [&](const auto& req, auto& res, const auto& read) {
            submit(req, res, read, true, false);
        });
        http.Post(std::string(kPrepareUploads), [&](const auto& req, auto& res, const auto& read) {
            submit(req, res, read, true, true);
        });
        http.Put(upload_route, [&](const httplib::Request& req, httplib::Response& res,
                                   const httplib::ContentReader& read) { put(req, res, read); });
        http.Get(std::string(kGetTask.substr(0, kGetTask.find('{'))) + "([^/]+)", [&](const auto& req, auto& res) {
            std::lock_guard lock(mutex);
            const auto task = tasks.find(req.matches[1].str());
            if (task == tasks.end() || task->second->result.state == TaskState::waiting_file) {
                reject(res, ErrorCode::task_not_found, "task not found");
            } else {
                reply(res, task_result(*task->second));
            }
        });
        const auto batch_route = std::string(kGetBatch.substr(0, kGetBatch.find('{'))) + "([^/]+)";
        http.Get(batch_route, [&](const auto& req, auto& res) {
            std::lock_guard lock(mutex);
            const auto batch = batches.find(req.matches[1].str());
            if (batch == batches.end()) {
                reject(res, ErrorCode::task_not_found, "batch not found");
            } else {
                expire_uploads(batch->second, Clock::now());
                reply(res, batch_result(batch->first, batch->second));
            }
        });
        http.Get(download_route, [&](const auto& req, auto& res) {
            std::shared_ptr<std::ifstream> file;
            std::string name;
            {
                std::lock_guard lock(mutex);
                const auto task = downloads.find(req.matches[1].str());
                if (task == downloads.end()) {
                    reject_http(req, res, ErrorCode::task_not_found, "result ZIP not found", 404);
                    return;
                }
                file = std::make_shared<std::ifstream>(task->second->directory / "full.zip",
                                                      std::ios::binary | std::ios::ate);
                name = fs::path(task->second->input.name).stem().string();
            }
            const auto size = file->tellg();
            if (size < 0) {
                reject_http(req, res, ErrorCode::read_failed, "could not open result ZIP", 404);
                return;
            }
            for (auto& ch : name) {
                if (!identifier(std::string_view(&ch, 1), 1, "._-")) ch = '_';
            }
            if (name.empty() || name == "." || name == "..") name = "document";
            res.set_header("Content-Disposition", "attachment; filename=\"" + name + ".zip\"");
            res.set_content_provider(static_cast<std::size_t>(size), "application/zip",
                [file = std::move(file)](std::size_t offset, std::size_t length, httplib::DataSink& sink) {
                    std::array<char, 64 * 1024> buffer{};
                    file->seekg(static_cast<std::streamoff>(offset));
                    while (length > 0) {
                        const auto chunk = std::min(length, buffer.size());
                        if (!file->read(buffer.data(), static_cast<std::streamsize>(chunk)) ||
                            !sink.write(buffer.data(), chunk)) return false;
                        length -= chunk;
                    }
                    return true;
                });
        });
        http.Get("/health", [&](const auto&, auto& res) {
            res.set_header("Accept-Ranges", "none");
            std::array<std::size_t, static_cast<std::size_t>(TaskState::failed) + 1> counts{};
            {
                std::lock_guard lock(mutex);
                for (const auto& entry : tasks) ++counts[static_cast<std::size_t>(entry.second->result.state)];
            }
            const auto count = [&](TaskState state) { return counts[static_cast<std::size_t>(state)]; };
            const auto& runtime = windows.runtime();
            answer(res, {{"ready", true}, {"status", "ok"}, {"device", runtime.device_name()},
                         {"backend", runtime.backend_name()}, {"model", "Unlimited-OCR-2"},
                         {"auth_required", !config.bearer_token.empty()}, {"queued_tasks", count(TaskState::pending)},
                         {"processing_tasks", count(TaskState::converting) + count(TaskState::running)},
                         {"completed_tasks", count(TaskState::done)}, {"failed_tasks", count(TaskState::failed)},
                         {"waiting_upload_tasks", count(TaskState::waiting_file)}, {"max_queue_size", kMaxPendingTasks},
                         {"max_batch_files", kMaxBatchFiles}, {"max_file_bytes", config.max_file_bytes},
                         {"max_pages", nullptr},
                         {"task_ttl_sec", static_cast<std::uint64_t>(config.retention_seconds)}});
        });

        if (stop.stop_requested()) return;
        const auto host = config.bearer_token.empty() && !config.allow_insecure_no_auth &&
            config.host == "localhost" ? "127.0.0.1" : config.host;
        if (!http.bind_to_port(host, config.port)) {
            throw Failure(ErrorCode::internal_error, "could not bind MinerU HTTP server");
        }
        std::jthread worker([&](std::stop_token token) { execute(token); });
        std::jthread sweeper([&](std::stop_token token) { cleanup(token); });
        std::array<std::jthread, 4> webhooks;
        for (auto& webhook : webhooks) webhook = std::jthread([&](std::stop_token token) { send_callbacks(token); });
        const std::stop_callback shutdown(stop, [&] {
            worker.request_stop();
            sweeper.request_stop();
            for (auto& webhook : webhooks) webhook.request_stop();
            http.stop();
        });
        if (!stop.stop_requested() && !http.listen_after_bind() && !stop.stop_requested()) {
            throw Failure(ErrorCode::internal_error, "MinerU HTTP listener failed");
        }
    }
};

MinerUServer::MinerUServer(WindowManager& windows, ServerConfig config)
    : impl_(std::make_unique<Impl>(windows, std::move(config))) {}

MinerUServer::~MinerUServer() = default;

void MinerUServer::serve(std::stop_token stop) {
    impl_->serve(stop);
}

}
