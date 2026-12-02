#include "ucor/mineru_server.hpp"
#include "ucor/ocl_runtime.hpp"
#include "ucor/window_manager.hpp"

#include <curl/curl.h>
#include <httplib.h>
#include <mupdf/fitz.h>
#include <nlohmann/json.hpp>
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <zip.h>

#include <algorithm>
#include <arpa/inet.h>
#include <cassert>
#include <cerrno>
#include <charconv>
#include <cctype>
#include <cstdio>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <future>
#include <iomanip>
#include <map>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>
#include <unistd.h>
#include <utility>

namespace ucor {

namespace engine {
PageSource raster_page_source(PageSource serial, PageSource concurrent, std::uint32_t document_page_count);
}

namespace {

using namespace mineru;
using Json = nlohmann::json;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr auto max_json_bytes = 1U << 20;

struct Failure : std::runtime_error {
    ErrorCode code;

    Failure(ErrorCode code, std::string message)
        : std::runtime_error(std::move(message)), code(code) {}
};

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

std::string dump(const Json& json) {
    return json.dump(-1, ' ', false, Json::error_handler_t::replace);
}

void answer(httplib::Response& response, const Json& body, int status = 200) {
    response.status = status;
    response.set_content(dump(body), "application/json; charset=utf-8");
}

void reply(httplib::Response& response, Json data) {
    answer(response, {{"code", 0}, {"msg", "ok"}, {"trace_id", random_id()},
                      {"data", std::move(data)}});
}

void reject(httplib::Response& response, ErrorCode code, const char* message, int status = 200) {
    answer(response, {{"code", static_cast<int>(code)}, {"msg", message},
                      {"trace_id", random_id()}}, status);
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

std::string_view trim_view(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    return first == text.npos ? std::string_view{} :
        text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

std::string trim(std::string_view text) {
    return std::string(trim_view(text));
}

std::string lowercase(std::string text) {
    for (auto& ch : text) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch + ('a' - 'A'));
        }
    }
    return text;
}

int number(std::string_view text) {
    int value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value == 0) {
        throw Failure(ErrorCode::invalid_argument, "invalid page_ranges");
    }
    return value;
}

using Ranges = std::vector<std::array<int, 2>>;

Ranges page_ranges(std::string_view text) {
    Ranges ranges;
    if (text.empty() || text.size() > 4096) {
        throw Failure(ErrorCode::invalid_argument, "invalid page_ranges");
    }
    for (;;) {
        const auto comma = text.find(',');
        const auto part = trim(text.substr(0, comma));
        const auto dash = part.find('-', 1);
        const auto first = number(std::string_view(part).substr(0, dash));
        const auto last = dash == part.npos ? first :
            number(std::string_view(part).substr(dash + 1));
        if ((first < 0) == (last < 0) && first > last) {
            throw Failure(ErrorCode::invalid_argument, "invalid page_ranges");
        }
        ranges.push_back({first, last});
        if (comma == text.npos) {
            return ranges;
        }
        text.remove_prefix(comma + 1);
    }
}

std::vector<std::uint32_t> selected_pages(const Ranges& ranges, std::uint32_t count) {
    std::set<std::uint32_t> selected;
    const auto resolve = [count](int page) -> std::int64_t {
        return page < 0 ? static_cast<std::int64_t>(count) + page + 1 : page;
    };
    const Ranges all = ranges.empty() ? Ranges{{1, static_cast<int>(count)}} : Ranges{};
    for (const auto& [first, last] : ranges.empty() ? all : ranges) {
        const auto begin = resolve(first);
        const auto end = resolve(last);
        if (begin < 1 || end > count || begin > end) {
            throw Failure(ErrorCode::invalid_argument, "page_ranges outside document");
        }
        for (auto page = begin; page <= end; ++page) {
            selected.insert(static_cast<std::uint32_t>(page - 1));
        }
    }
    return {selected.begin(), selected.end()};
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

const char* document_type(const fs::path& path) {
    std::error_code error;
    const auto size = fs::file_size(path, error);
    if (error) {
        throw Failure(ErrorCode::read_failed, "could not read input file");
    }
    if (size == 0) {
        throw Failure(ErrorCode::empty_file, "empty input file");
    }
    if (size > kMaxFileBytes) {
        throw Failure(ErrorCode::file_too_large, "input exceeds 200 MiB");
    }
    std::array<char, 1024> bytes{};
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw Failure(ErrorCode::read_failed, "could not read input file");
    }
    input.read(bytes.data(), bytes.size());
    const std::string_view sample(bytes.data(), static_cast<std::size_t>(input.gcount()));
    if (sample.starts_with("\x89PNG\r\n\x1a\n")) return "image/png";
    if (sample.starts_with("\xff\xd8\xff")) return "image/jpeg";
    if (sample.starts_with(std::string_view("\x00\x00\x00\x0c\x6a\x50\x20\x20\x0d\x0a\x87\x0a", 12)) ||
        sample.starts_with("\xff\x4f\xff\x51")) return "image/jp2";
    if (sample.starts_with("GIF87a") || sample.starts_with("GIF89a")) return "image/gif";
    if (sample.starts_with("BM")) return "image/bmp";
    if (sample.starts_with("RIFF") && sample.size() >= 12 && sample.substr(8, 4) == "WEBP") {
        return "image/webp";
    }
    if (sample.find("%PDF-") != sample.npos) return "application/pdf";
    throw Failure(ErrorCode::invalid_format, "input must be a PDF or a supported image");
}

struct RasterDocument {
    std::array<std::mutex, FZ_LOCK_MAX> mutexes;
    fz_locks_context locks{
        &mutexes,
        [](void* user, int lock) { (*static_cast<decltype(&mutexes)>(user))[lock].lock(); },
        [](void* user, int lock) { (*static_cast<decltype(&mutexes)>(user))[lock].unlock(); }
    };
    std::unique_ptr<fz_context, decltype(&fz_drop_context)> context{
        fz_new_context(nullptr, &locks, 128 << 20), fz_drop_context
    };
    std::mutex clone_mutex;
    std::string filename;
    const char* mime = nullptr;
    int fd = -1;
    std::uint32_t page_count = 0;

    ~RasterDocument() {
        if (fd >= 0) close(fd);
    }

    auto open(fz_context* ctx, ErrorCode error) const {
        fz_stream* stream = nullptr;
        fz_document* doc = nullptr;
        fz_var(stream);
        fz_var(doc);
        fz_try(ctx) {
            stream = fz_open_file(ctx, filename.c_str());
            doc = fz_open_document_with_stream(ctx, mime, stream);
            if (fz_needs_password(ctx, doc)) {
                fz_throw(ctx, FZ_ERROR_GENERIC, "password-protected PDF is not supported");
            }
        }
        fz_always(ctx) {
            fz_drop_stream(ctx, stream);
        }
        fz_catch(ctx) {
            fz_drop_document(ctx, doc);
            throw Failure(error, fz_caught_message(ctx));
        }
        const auto drop = [ctx](fz_document* doc) { fz_drop_document(ctx, doc); };
        return std::unique_ptr<fz_document, decltype(drop)>(doc, drop);
    }

    auto render_pixmap(fz_context* ctx, std::uint32_t index, std::stop_token stop) const {
        if (stop.stop_requested()) throw Failure(ErrorCode::parse_failed, "parsing stopped");
        const auto document = open(ctx, ErrorCode::input_conversion_failed);
        fz_page* page = nullptr;
        fz_pixmap* raw = nullptr;
        fz_device* device = nullptr;
        fz_cookie cookie{};
        const std::stop_callback cancel(stop, [&] { cookie.abort = 1; });
        fz_var(ctx);
        fz_var(page);
        fz_var(raw);
        fz_var(device);
        fz_try(ctx) {
            page = fz_load_page(ctx, document.get(), static_cast<int>(index));
            const auto bounds = fz_bound_page(ctx, page);
            const auto width = bounds.x1 - bounds.x0;
            const auto height = bounds.y1 - bounds.y0;
            if (!std::isfinite(width) || !std::isfinite(height) || width <= 0 || height <= 0) {
                fz_throw(ctx, FZ_ERROR_GENERIC, "invalid page dimensions");
            }
            const auto scale = std::min(2.0f, 2048.0f / std::max(width, height));
            const auto transform = fz_scale(scale, scale);
            const auto bbox = fz_round_rect(fz_transform_rect(bounds, transform));
            raw = fz_new_pixmap_with_bbox(ctx, fz_device_rgb(ctx), bbox, nullptr, 0);
            fz_clear_pixmap_with_value(ctx, raw, 255);
            device = fz_new_draw_device(ctx, transform, raw);
            fz_run_page(ctx, page, device, fz_identity, &cookie);
            fz_close_device(ctx, device);
        }
        fz_always(ctx) {
            fz_drop_device(ctx, device);
            fz_drop_page(ctx, page);
        }
        fz_catch(ctx) {
            fz_drop_pixmap(ctx, raw);
            if (stop.stop_requested()) throw Failure(ErrorCode::parse_failed, "parsing stopped");
            throw Failure(ErrorCode::input_conversion_failed, fz_caught_message(ctx));
        }
        const auto drop = [ctx](fz_pixmap* pixmap) { fz_drop_pixmap(ctx, pixmap); };
        std::unique_ptr<fz_pixmap, decltype(drop)> pixmap(raw, drop);
        if (stop.stop_requested()) throw Failure(ErrorCode::parse_failed, "parsing stopped");
        return pixmap;
    }

    PageRgb8 render(std::uint32_t index, std::stop_token stop) {
        const std::unique_ptr<fz_context, decltype(&fz_drop_context)> clone([&] {
            std::lock_guard lock(clone_mutex);
            return fz_clone_context(context.get());
        }(), fz_drop_context);
        if (!clone) throw Failure(ErrorCode::input_conversion_failed, "could not clone rasterizer context");
        auto* ctx = clone.get();
        const auto pixmap = render_pixmap(ctx, index, stop);
        auto* raw = pixmap.get();
        PageRgb8 rgb{index, static_cast<std::uint32_t>(fz_pixmap_width(ctx, raw)),
                    static_cast<std::uint32_t>(fz_pixmap_height(ctx, raw)), 0, {}};
        rgb.row_bytes = rgb.width * 3;
        rgb.pixels.resize(static_cast<std::size_t>(rgb.height) * rgb.row_bytes);
        const auto* samples = fz_pixmap_samples(ctx, raw);
        const auto stride = fz_pixmap_stride(ctx, raw);
        for (std::uint32_t row = 0; row < rgb.height; ++row) {
            std::memcpy(rgb.pixels.data() + static_cast<std::size_t>(row) * rgb.row_bytes,
                        samples + static_cast<std::size_t>(row) * stride, rgb.row_bytes);
        }
        return rgb;
    }
};

void write(const fs::path& path, std::string_view contents) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    output.close();
    if (!output) {
        throw Failure(ErrorCode::export_conversion_failed, "could not write output");
    }
}

struct ParsedPage {
    PageResult result;
    std::array<std::uint32_t, 2> size;
};

std::vector<ParsedPage> parse_pages(WindowManager& windows, RasterDocument& document,
                                    const std::vector<std::uint32_t>& selected, std::stop_token stop,
                                    const std::function<void(std::uint32_t)>& progress,
                                    const fs::path& golden = {}) {
    std::vector<std::array<std::uint32_t, 2>> sizes(selected.size());
    std::vector<ParsedPage> pages;
    std::stop_source raster_stop;
    std::array<std::future<PageRgb8>, 15> raster;
    const std::stop_callback cancel(stop, [&] { raster_stop.request_stop(); });
    const auto prepare = [&](PageRgb8 rgb, std::uint32_t index) {
        rgb.page_index = index;
        sizes.at(index) = {rgb.width, rgb.height};
        if (!golden.empty()) {
            const auto prefix = "P6\n" + std::to_string(rgb.width) + " " +
                std::to_string(rgb.height) + "\n255\n";
            write(golden / ("page_" + std::to_string(selected[index]) + ".ppm"),
                  prefix + std::string(reinterpret_cast<const char*>(rgb.pixels.data()), rgb.pixels.size()));
        }
        return rgb;
    };
    const auto render = [&](std::uint32_t index) {
        return prepare(document.render(selected[index], raster_stop.get_token()), index);
    };
    const auto fetch = [&](std::uint32_t index) {
        if (selected.size() == 1) return render(index);
        const auto slot = index % raster.size();
        if (slot == 0) {
            for (std::size_t i = 0; i < raster.size() && index + i < selected.size(); ++i) {
                raster[i] = std::async(std::launch::async, [&document, page = selected[index + i],
                                      token = raster_stop.get_token()] { return document.render(page, token); });
            }
        }
        return prepare(raster[slot].get(), index);
    };
    try {
        windows.parse(static_cast<std::uint32_t>(selected.size()),
                      engine::raster_page_source(fetch, render, document.page_count), [&](PageResult page) {
            const auto size = sizes.at(page.page_index);
            page.page_index = selected.at(page.page_index);
            pages.push_back({std::move(page), size});
            if (progress) {
                progress(static_cast<std::uint32_t>(pages.size()));
            }
        }, stop);
    } catch (...) {
        raster_stop.request_stop();
        throw;
    }
    raster_stop.request_stop();
    if (stop.stop_requested() || pages.size() != selected.size()) {
        throw Failure(ErrorCode::parse_failed, stop.stop_requested() ? "parsing stopped" : "incomplete document parse");
    }
    return pages;
}

struct Block {
    Json fields;
    std::string markdown;
};

std::string table_text(std::string_view html) {
    std::string text;
    while (!html.empty()) {
        const auto tag = html.find('<');
        text += html.substr(0, tag);
        if (tag == html.npos) break;
        html.remove_prefix(tag + 1);
        const auto end = html.find('>');
        if (end == html.npos) break;
        const auto name = lowercase(trim(html.substr(0, end)));
        if (name == "/tr") text += '\n';
        if (name == "/td" || name == "/th") text += '\t';
        html.remove_prefix(end + 1);
    }
    return trim(text);
}

void unmark_inline_math(std::string& text) {
    std::size_t opening = text.npos;
    std::size_t backticks = 0;
    for (std::size_t index = 0; index < text.size(); ++index) {
        const auto ch = text[index];
        if (ch == '\\') {
            if (index + 1 < text.size()) ++index;
            continue;
        }
        if (ch == '`') {
            std::size_t count = 1;
            while (index + count < text.size() && text[index + count] == '`') ++count;
            if (backticks == count) backticks = 0;
            else if (backticks == 0) backticks = count;
            opening = text.npos;
            index += count - 1;
        } else if (ch == '\n') {
            opening = text.npos;
        } else if (ch == '$' && backticks == 0) {
            if (index + 1 < text.size() && text[index + 1] == '$') {
                opening = text.npos;
                ++index;
                continue;
            }
            if (opening != text.npos && index > opening + 1 &&
                !std::isspace(static_cast<unsigned char>(text[index - 1])) &&
                (index + 1 == text.size() || !std::isdigit(static_cast<unsigned char>(text[index + 1])))) {
                text.erase(index, 1);
                text.erase(opening, 1);
                index -= 2;
                opening = text.npos;
            } else if (index + 1 < text.size() && !std::isspace(static_cast<unsigned char>(text[index + 1]))) {
                opening = index;
            }
        }
    }
}

Block text_block(std::string value, const ParseOptions& options, std::size_t level = 0) {
    if (!options.enable_formula && !value.starts_with("```") && !value.starts_with("~~~")) unmark_inline_math(value);
    Json fields{{"type", "text"}, {"text", value}};
    if (level > 0) {
        fields["text_level"] = level;
        value = std::string(level, '#') + " " + value;
    }
    return {std::move(fields), std::move(value)};
}

Block table_block(std::string html, const ParseOptions& options) {
    if (!options.enable_table) return text_block(table_text(html), options);
    return {{{"type", "table"}, {"img_path", ""}, {"table_caption", Json::array()},
             {"table_footnote", Json::array()}, {"table_body", html}}, std::move(html)};
}

Block equation_block(std::string formula, const ParseOptions& options) {
    const std::string_view delimiter = formula.starts_with("$$") ? "$$" : "$";
    const bool marked = formula.size() >= delimiter.size() * 2 && formula.starts_with(delimiter) &&
                        formula.ends_with(delimiter);
    if (!options.enable_formula && options.model_version != "vlm") {
        if (marked) formula = trim(std::string_view(formula).substr(delimiter.size(), formula.size() - 2 * delimiter.size()));
        return text_block(std::move(formula), options);
    }
    if (!marked) formula = "$$\n" + formula + "\n$$";
    return {{{"type", "equation"}, {"img_path", ""}, {"text", formula}, {"text_format", "latex"}},
            std::move(formula)};
}

std::vector<Block> markdown_blocks(std::string_view markdown, const ParseOptions& options) {
    std::vector<Block> blocks;
    const auto text = [&](std::string value, std::size_t level = 0) {
        if (!value.empty()) blocks.push_back(text_block(std::move(value), options, level));
    };
    const auto lower = lowercase(std::string(markdown));
    std::string paragraph;
    std::string fence;
    const auto flush = [&] {
        text(trim(paragraph));
        paragraph.clear();
    };
    std::size_t pos = 0;
    while (pos < markdown.size()) {
        const auto newline = markdown.find('\n', pos);
        const auto line = trim(markdown.substr(pos, newline == markdown.npos ? newline : newline - pos));
        const auto end = newline == markdown.npos ? markdown.size() : newline + 1;
        if (!fence.empty()) {
            paragraph += markdown.substr(pos, end - pos);
            pos = end;
            if (line.starts_with(fence)) {
                fence.clear();
                flush();
            }
            continue;
        }
        if (line.starts_with("```") || line.starts_with("~~~")) {
            flush();
            fence = line.substr(0, line.find_first_not_of(line.front()));
            paragraph += markdown.substr(pos, end - pos);
            pos = end;
            continue;
        }
        const auto lead = markdown.find_first_not_of(" \t\r", pos);
        if (line.starts_with("$$")) {
            const auto close = markdown.find("$$", lead + 2);
            if (close != markdown.npos) {
                flush();
                auto block = equation_block(std::string(markdown.substr(lead, close + 2 - lead)), options);
                if (!block.markdown.empty()) blocks.push_back(std::move(block));
                pos = close + 2;
                continue;
            }
        }
        const auto table = lower.find("<table", pos);
        if (table < end && table + 6 < lower.size() &&
            (lower[table + 6] == '>' || std::isspace(static_cast<unsigned char>(lower[table + 6])))) {
            const auto close = lower.find("</table>", table + 6);
            if (close != lower.npos) {
                paragraph += markdown.substr(pos, table - pos);
                flush();
                auto block = table_block(std::string(markdown.substr(table, close + 8 - table)), options);
                if (!block.markdown.empty()) blocks.push_back(std::move(block));
                pos = close + 8;
                continue;
            }
        }
        const auto level = line.find_first_not_of('#');
        if (level > 0 && level <= 6 && level < line.size() && line[level] == ' ') {
            flush();
            text(trim(std::string_view(line).substr(level)), level);
        } else if (line.empty()) {
            flush();
        } else {
            paragraph += markdown.substr(pos, end - pos);
        }
        pos = end;
    }
    flush();
    return blocks;
}

using ModelBox = std::array<double, 4>;

constexpr double native_coord_max = 1000.0;
constexpr double legacy_coord_max = 999.0;

std::vector<ModelBox> model_boxes(std::string_view coords, double coord_max) {
    coords = trim_view(coords);
    if (coords.size() < 2 || !coords.starts_with('[') || !coords.ends_with(']')) return {};
    coords = trim_view(coords.substr(1, coords.size() - 2));
    std::vector<ModelBox> boxes;
    const auto add_box = [&](std::string_view values) {
        ModelBox box;
        for (std::size_t i = 0; i < box.size(); ++i) {
            auto comma = values.find(',');
            std::size_t separator = 1;
            if (const auto fullwidth = values.find("，"); fullwidth < comma) {
                comma = fullwidth;
                separator = std::string_view("，").size();
            }
            if ((comma == values.npos) != (i + 1 == box.size())) return false;
            auto value = trim_view(values.substr(0, comma));
            if (value.starts_with('+')) {
                value.remove_prefix(1);
                if (value.starts_with('-')) return false;
            }
            if (value.empty()) return false;
            const auto end = value.data() + value.size();
            const auto [ptr, ec] = std::from_chars(value.data(), end, box[i]);
            if (ec != std::errc{} || ptr != end || !std::isfinite(box[i])) return false;
            box[i] = std::clamp(box[i], 0.0, coord_max) * (native_coord_max / coord_max);
            if (comma != values.npos) values.remove_prefix(comma + separator);
        }
        if (box[2] > box[0] && box[3] > box[1]) boxes.push_back(box);
        return true;
    };
    if (!coords.starts_with('[')) {
        add_box(coords);
        return boxes;
    }
    while (coords.starts_with('[')) {
        const auto end = coords.find(']');
        if (end == coords.npos || !add_box(coords.substr(1, end - 1))) return {};
        coords = trim_view(coords.substr(end + 1));
        if (coords.empty()) return boxes;
        if (coords.starts_with(',')) coords.remove_prefix(1);
        else if (coords.starts_with("，")) coords.remove_prefix(std::string_view("，").size());
        else break;
        coords = trim_view(coords);
    }
    return {};
}

struct LayoutTag {
    std::string_view category;
    std::vector<ModelBox> boxes;
    std::string_view body;
    int level = 0;
};

std::optional<LayoutTag> native_layout(std::string_view text, bool child) {
    static const std::regex level_marker(R"(^<\s*LEVEL\s*([0-9]+)\s*>)");
    static const std::regex fork_marker(R"(^<\s*FORK\s*>)");
    constexpr std::string_view letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_";
    auto tail = trim_view(text);
    LayoutTag tag;
    if (!tail.empty() && letters.find(tail.front()) != letters.npos) {
        const auto end = tail.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_0123456789");
        tag.category = tail.substr(0, end);
        tail = end == tail.npos ? std::string_view{} : trim_view(tail.substr(end));
    }
    const auto read_level = [&] {
        std::match_results<std::string_view::const_iterator> match;
        if (tail.empty() || !std::regex_search(tail.begin(), tail.end(), match, level_marker)) return false;
        int level = 0;
        const auto [ptr, ec] = std::from_chars(match[1].first, match[1].second, level);
        if (ec == std::errc{} && ptr == match[1].second && level >= 1 && level <= 6) tag.level = level;
        tail = trim_view(tail.substr(match.length()));
        return true;
    };
    const bool has_level = read_level();
    const bool has_coords = tail.starts_with('[');
    if (has_coords) {
        std::size_t depth = 0;
        auto end = tail.npos;
        for (std::size_t i = 0; i < tail.size(); ++i) {
            if (tail[i] == '<') break;
            if (tail[i] == '[') ++depth;
            if (tail[i] == ']' && --depth == 0) {
                end = i;
                break;
            }
        }
        if (end != tail.npos) {
            tag.boxes = model_boxes(tail.substr(0, end + 1), native_coord_max);
            tail = trim_view(tail.substr(end + 1));
        } else {
            const auto marker = tail.find('<');
            tail = marker == tail.npos ? std::string_view{} : tail.substr(marker);
        }
    }
    if (!has_level) read_level();
    std::match_results<std::string_view::const_iterator> fork;
    if (!tail.empty() && std::regex_search(tail.begin(), tail.end(), fork, fork_marker)) {
        tail.remove_prefix(fork.length());
        if (child && !has_coords && tag.category.empty()) return std::nullopt;
    } else if (child && !has_coords) {
        return std::nullopt;
    }
    tag.body = tail;
    return tag;
}

std::vector<LayoutTag> layout_tags(std::string_view text) {
    if (text.empty()) return {};
    constexpr std::string_view ref_open = "<|ref|>", ref_close = "<|/ref|>";
    constexpr std::string_view det_open = "<|det|>", det_close = "<|/det|>";
    static const std::regex opening(R"(<\s*(BLOCK|CHILD)\s*>|<\|(?:ref|det)\|>)");
    using Iterator = std::regex_iterator<std::string_view::const_iterator>;
    auto marker = Iterator(text.begin(), text.end(), opening);
    const Iterator end;
    const auto is_child = [](const Iterator& item) {
        return (*item)[1].matched && *(*item)[1].first == 'C';
    };
    const auto skip_connections = [&](Iterator& item) {
        while (item != end && is_child(item) &&
               !native_layout(text.substr(item->position() + item->length()), true)) {
            ++item;
        }
    };
    skip_connections(marker);
    const auto start = [&] { return marker == end ? text.size() : static_cast<std::size_t>(marker->position()); };
    if (marker == end) return {};
    std::vector<LayoutTag> tags{{{}, {}, text.substr(0, start())}};
    while (marker != end) {
        const auto pos = start();
        const auto open = text.substr(pos, marker->length());
        const bool native = (*marker)[1].matched;
        const bool child = is_child(marker);
        ++marker;
        skip_connections(marker);
        auto remaining = text.substr(pos + open.size(), start() - pos - open.size());
        if (native) {
            if (auto tag = native_layout(remaining, child)) {
                if (child && tag->category.empty()) {
                    tag->category = tags.back().category;
                    if (!tag->level) tag->level = tags.back().level;
                }
                tags.push_back(std::move(*tag));
            }
            continue;
        }
        LayoutTag tag;
        const auto close = open == ref_open ? ref_close : det_close;
        const auto closing = remaining.find(close);
        if (closing == remaining.npos) continue;
        const auto payload = trim_view(remaining.substr(0, closing));
        remaining.remove_prefix(closing + close.size());
        if (open == ref_open) {
            tag.category = payload;
            if (text.substr(start()).starts_with(det_open) && trim_view(remaining).empty()) {
                auto next = std::next(marker);
                skip_connections(next);
                const auto paired_end = next == end ? text.size() : static_cast<std::size_t>(next->position());
                const auto coords_and_body = text.substr(start() + det_open.size(), paired_end - start() - det_open.size());
                const auto det_end = coords_and_body.find(det_close);
                if (det_end != coords_and_body.npos) {
                    tag.boxes = model_boxes(coords_and_body.substr(0, det_end), legacy_coord_max);
                    if (!tag.boxes.empty()) {
                        marker = next;
                        remaining = coords_and_body.substr(det_end + det_close.size());
                    }
                }
            }
        } else {
            const auto coords = payload.find('[');
            tag.category = trim_view(payload.substr(0, coords));
            if (coords != payload.npos) tag.boxes = model_boxes(payload.substr(coords), legacy_coord_max);
        }
        tag.body = remaining;
        tags.push_back(std::move(tag));
    }
    return tags;
}

std::string clean_layout_text(std::string_view raw) {
    static const std::regex controls(
        R"(<\s*/?\s*(?:(?:BLOCK|FORK|CHILD|MERGE|image)\s*|(?:PAGE|LEVEL)\s*[0-9]*\s*)>|<\|/?(?:ref|det|grounding|EOT)\|>)");
    auto text = std::regex_replace(std::string(raw), controls, "");
    constexpr std::array<std::pair<std::string_view, std::string_view>, 2> replacements{{
        {"\\coloneqq", ":="}, {"\\eqqcolon", "=:"}
    }};
    for (const auto& [from, to] : replacements) {
        for (std::size_t pos = 0; (pos = text.find(from, pos)) != text.npos; pos += to.size()) {
            text.replace(pos, from.size(), to);
        }
    }
    return text;
}

std::string layout_category(std::string_view category) {
    auto kind = lowercase(std::string(category));
    if (kind.starts_with("cross_")) kind.erase(0, 6);
    if (kind.starts_with("append_")) kind.erase(0, 7);
    return kind;
}

bool image_layout(std::string_view category) {
    return category == "image" || category == "figure" || category == "chart" ||
           category == "picture" || category == "img" || category == "seal";
}

bool discarded_layout(std::string_view category) {
    return category == "header" || category == "footer" || category == "page_number";
}

std::array<int, 4> mineru_bbox(const ModelBox& box) {
    std::array<int, 4> bbox;
    for (std::size_t i = 0; i < box.size(); ++i) {
        bbox[i] = std::clamp(static_cast<int>(i < 2 ? std::floor(box[i]) : std::ceil(box[i])), 0, 1000);
    }
    assert(bbox[2] > bbox[0] && bbox[3] > bbox[1]);
    return bbox;
}

int title_level(std::string& text, int explicit_level) {
    const auto marks = text.find_first_not_of('#');
    if (marks != 0) {
        text = marks == text.npos ? std::string{} : trim(std::string_view(text).substr(marks));
        return explicit_level ? explicit_level : std::min<std::size_t>(marks, 6);
    }
    if (explicit_level) return explicit_level;
    constexpr std::string_view digits = "0123456789";
    auto end = text.find_first_not_of(digits);
    int level = 1;
    while (level < 3 && end != 0 && end < text.size() && text[end] == '.' &&
           end + 1 < text.size() && digits.find(text[end + 1]) != digits.npos) {
        ++level;
        end = text.find_first_not_of(digits, end + 1);
    }
    return level;
}

void crop_png(fz_context* ctx, fz_pixmap* page, const ModelBox& box, const fs::path& path) {
    const int width = fz_pixmap_width(ctx, page), height = fz_pixmap_height(ctx, page);
    const fz_irect bounds{
        std::clamp(static_cast<int>(std::floor(box[0] * width / native_coord_max)), 0, width),
        std::clamp(static_cast<int>(std::floor(box[1] * height / native_coord_max)), 0, height),
        std::clamp(static_cast<int>(std::ceil(box[2] * width / native_coord_max)), 0, width),
        std::clamp(static_cast<int>(std::ceil(box[3] * height / native_coord_max)), 0, height)
    };
    fz_pixmap* crop = nullptr;
    fz_var(crop);
    fz_try(ctx) {
        crop = fz_new_pixmap_with_bbox(ctx, fz_device_rgb(ctx), bounds, nullptr, 0);
        const auto* src = fz_pixmap_samples(ctx, page);
        auto* dst = fz_pixmap_samples(ctx, crop);
        const auto src_stride = fz_pixmap_stride(ctx, page);
        const auto dst_stride = fz_pixmap_stride(ctx, crop);
        for (int y = bounds.y0; y < bounds.y1; ++y) {
            std::memcpy(dst + (y - bounds.y0) * dst_stride, src + y * src_stride + bounds.x0 * 3,
                        (bounds.x1 - bounds.x0) * 3);
        }
        fz_save_pixmap_as_png(ctx, crop, path.c_str());
    }
    fz_always(ctx) {
        fz_drop_pixmap(ctx, crop);
    }
    fz_catch(ctx) {
        throw Failure(ErrorCode::export_conversion_failed, fz_caught_message(ctx));
    }
}

void write_result(const fs::path& path, std::string_view input_name, const std::vector<ParsedPage>& pages,
                  const ParseOptions& options, const RasterDocument& document, std::stop_token stop) {
    const bool zipped = path.extension() == ".zip";
    std::string markdown;
    Json content = Json::array();
    Json layout = Json::array();
    Json model = Json::array();
    auto* ctx = document.context.get();
    fs::path crop_dir;
    std::unique_ptr<fs::path, decltype([](fs::path* dir) {
        std::error_code ec;
        fs::remove_all(*dir, ec);
    })> crop_cleanup;
    std::vector<std::pair<std::string, fs::path>> images;
    for (const auto& parsed : pages) {
        const auto& page = parsed.result;
        Json blocks = Json::array();
        Json discarded = Json::array();
        const auto tags = layout_tags(page.markdown);
        const auto append = [&](Block block) {
            if (!block.markdown.empty()) markdown += block.markdown + "\n\n";
            if (!zipped) return;
            auto& fields = block.fields;
            fields["page_idx"] = page.page_index;
            if (tags.empty()) {
                blocks.push_back(fields);
            } else {
                const auto& type = fields.at("type").get_ref<const std::string&>();
                Json para{{"type", fields.contains("text_level") ? "title" : type},
                          {"content", fields.value(type == "table" ? "table_body" : "text", "")}};
                for (const auto* key : {"category", "bbox", "text_level", "img_path"}) {
                    if (const auto item = fields.find(key); item != fields.end()) para[key] = *item;
                }
                blocks.push_back(std::move(para));
            }
            content.push_back(std::move(fields));
        };
        if (tags.empty()) {
            const auto cleaned = clean_layout_text(page.markdown);
            const bool preserve_markdown = options.enable_formula && options.enable_table;
            if (preserve_markdown) markdown += cleaned + "\n\n";
            if (zipped || !preserve_markdown) {
                for (auto& block : markdown_blocks(cleaned, options)) {
                    if (preserve_markdown) block.markdown.clear();
                    append(std::move(block));
                }
            }
        } else {
            std::size_t image_index = 0;
            std::optional<decltype(document.render_pixmap(ctx, page.page_index, stop))> pixmap;
            for (const auto& tag : tags) {
                auto body = trim(clean_layout_text(tag.body));
                const auto category = layout_category(tag.category);
                Json fields{{"category", tag.category.empty() ? std::string_view("text") : tag.category}};
                if (image_layout(category)) {
                    if (zipped && !tag.boxes.empty()) {
                        if (!crop_cleanup) {
                            crop_dir = path.parent_path() / ("crop_images-" + random_id());
                            if (!fs::create_directory(crop_dir)) {
                                throw Failure(ErrorCode::export_conversion_failed, "could not create crop directory");
                            }
                            crop_cleanup.reset(&crop_dir);
                        }
                        if (!pixmap) pixmap.emplace(document.render_pixmap(ctx, page.page_index, stop));
                        for (const auto& box : tag.boxes) {
                            if (stop.stop_requested()) throw Failure(ErrorCode::parse_failed, "parsing stopped");
                            const auto filename = "p" + std::to_string(page.page_index + 1) +
                                                  "_" + std::to_string(image_index++) + ".png";
                            const auto name = std::string(kZipImages) + filename;
                            auto crop_path = crop_dir / filename;
                            crop_png(ctx, pixmap->get(), box, crop_path);
                            images.emplace_back(name, std::move(crop_path));
                            auto image = fields;
                            image["type"] = "image";
                            image["img_path"] = name;
                            image["image_caption"] = Json::array();
                            image["bbox"] = mineru_bbox(box);
                            append({std::move(image), "![](" + name + ")"});
                        }
                    }
                    if (body == "[image]" || body == "[figure]") continue;
                }
                if (!tag.boxes.empty()) {
                    auto box = tag.boxes.front();
                    for (const auto& part : tag.boxes) {
                        box = {std::min(box[0], part[0]), std::min(box[1], part[1]),
                               std::max(box[2], part[2]), std::max(box[3], part[3])};
                    }
                    fields["bbox"] = mineru_bbox(box);
                }
                if (discarded_layout(category)) {
                    fields["type"] = category;
                    fields["content"] = std::move(body);
                    discarded.push_back(std::move(fields));
                    continue;
                }
                if (body.empty()) continue;
                Block block;
                if (category == "title" || category == "doc_title" || category == "paragraph_title" ||
                    category == "section_title") {
                    const auto level = title_level(body, tag.level);
                    if (body.empty()) continue;
                    block = text_block(std::move(body), options, level);
                } else if (category == "table") {
                    block = table_block(std::move(body), options);
                } else if (category == "formula" || category == "equation" || category == "interline_equation") {
                    block = equation_block(std::move(body), options);
                } else {
                    if (category.empty() || category == "text") {
                        static const std::regex display_math(R"(\$\$([\s\S]*?)\$\$)");
                        if (!options.enable_table && lowercase(body).find("<table") != body.npos) body = table_text(body);
                        if (!options.enable_formula && options.model_version != "vlm")
                            body = std::regex_replace(body, display_math, "$1");
                    }
                    block = text_block(std::move(body), options);
                }
                if (block.markdown.empty()) continue;
                block.fields.update(fields);
                append(std::move(block));
            }
        }
        if (!zipped) continue;
        constexpr std::array status_names{"ok", "recovered", "degraded"};
        layout.push_back({{"page_idx", page.page_index}, {"page_size", parsed.size},
                          {"status", status_names[static_cast<std::size_t>(page.status)]},
                          {"output_tokens", page.output_tokens}, {"trimmed_tokens", page.trimmed_tokens},
                          {"retried", page.retried}, {"warning", page.warning},
                          {"para_blocks", std::move(blocks)}, {"discarded_blocks", std::move(discarded)}});
        model.push_back({{"page_idx", page.page_index}, {"markdown", page.markdown}});
    }
    if (!zipped) {
        write(path, markdown);
        return;
    }

    const auto stem = fs::path(input_name).stem().string();
    const std::array<std::pair<std::string, std::string>, 4> entries{{
        {std::string(kZipMarkdown), std::move(markdown)},
        {stem + std::string(kZipContentListSuffix), dump(content)},
        {std::string(kZipLayout), dump({{"pdf_info", layout}, {"_backend", "ucor-xe"}, {"_version_name", "0.1.0"}})},
        {stem + std::string(kZipModelSuffix), dump(model)}
    }};
    std::unique_ptr<zip_t, decltype(&zip_discard)> archive(
        zip_open(path.c_str(), ZIP_CREATE | ZIP_TRUNCATE, nullptr), zip_discard);
    if (!archive || zip_dir_add(archive.get(), kZipImages.data(), ZIP_FL_ENC_UTF_8) < 0) {
        throw Failure(ErrorCode::export_conversion_failed, "could not create result ZIP");
    }
    const auto add_entry = [&](const std::string& name, zip_source_t* source) {
        if (!source || zip_file_add(archive.get(), name.c_str(), source, ZIP_FL_ENC_UTF_8) < 0) {
            if (source) zip_source_free(source);
            throw Failure(ErrorCode::export_conversion_failed, "could not add ZIP entry");
        }
    };
    for (const auto& [name, bytes] : entries) {
        add_entry(name, zip_source_buffer(archive.get(), bytes.data(), bytes.size(), 0));
    }
    for (const auto& [name, image] : images) {
        add_entry(name, zip_source_file(archive.get(), image.c_str(), 0, 0));
    }
    if (zip_close(archive.get()) < 0) {
        throw Failure(ErrorCode::export_conversion_failed, "could not finalize result ZIP");
    }
    static_cast<void>(archive.release());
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
    std::ofstream stream;
    std::uint64_t size = 0;
    bool oversized = false;

    explicit InputFile(const fs::path& path) : stream(path, std::ios::binary | std::ios::trunc) {
        if (!stream) {
            throw Failure(ErrorCode::read_failed, "could not open input destination");
        }
    }

    bool append(const char* data, std::size_t length) {
        if (length > kMaxFileBytes - size) {
            oversized = true;
            return false;
        }
        stream.write(data, static_cast<std::streamsize>(length));
        size += length;
        return static_cast<bool>(stream);
    }
};

void download(const std::string& url, const fs::path& path, std::stop_token stop, bool allow_private_urls) {
    InputFile file(path);
    auto curl = http_client(url, stop, 120L, allow_private_urls);
    curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_MAXREDIRS, 5L);
    curl_easy_setopt(curl.get(), CURLOPT_MAXFILESIZE_LARGE, static_cast<curl_off_t>(kMaxFileBytes));
    curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &file);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION,
                     +[](char* data, std::size_t size, std::size_t count, void* output) -> std::size_t {
                         const auto length = size * count;
                         return static_cast<InputFile*>(output)->append(data, length) ? length : 0;
                     });
    const auto status = curl_easy_perform(curl.get());
    long http = 0;
    curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &http);
    file.stream.close();
    if (file.oversized || status == CURLE_FILESIZE_EXCEEDED) {
        throw Failure(ErrorCode::file_too_large, "input exceeds 200 MiB");
    }
    if (status == CURLE_OPERATION_TIMEDOUT) {
        throw Failure(ErrorCode::read_timeout, "input download timed out");
    }
    if (status != CURLE_OK || http < 200 || http >= 300 || !file.stream) {
        throw Failure(ErrorCode::read_failed, "input download failed");
    }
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
        data["extract_progress"] = {{"extracted_pages", progress.extracted_pages},
                                    {"total_pages", progress.total_pages}, {"start_time", progress.start_time}};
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

namespace engine {

std::size_t layout_content_size(std::string_view raw) {
    const auto measure = [](std::string_view body, std::string_view category) -> std::size_t {
        auto text = trim(clean_layout_text(body));
        static const std::regex table_tags(R"(</?(?:table|caption|colgroup|col|thead|tbody|tfoot|tr|td|th)\b[^>]*>)", std::regex::icase);
        if (category == "table" || std::regex_search(text, table_tags)) text = table_text(text);
        static const std::regex placeholders(R"((?:[[:space:][:punct:]]|&nbsp;|&#160;| |　|。|，|、|；|：|！|？|…|—|－|·)*)");
        if (std::regex_match(text, placeholders)) return 0;
        if (text == "[non-text]" || text == "[unreadable]" || text == "[image]" || text == "[figure]") return 0;
        if (text.starts_with('[') && text.find_first_not_of("[]0123456789+-.eE,， \t\r\n") == text.npos)
            return 0;
        if (std::ranges::none_of(text, [](unsigned char ch) { return ch >= 128 || std::isalnum(ch); })) return 0;
        return std::ranges::count_if(text, [](unsigned char ch) { return !std::isspace(ch); });
    };
    const auto tags = layout_tags(raw);
    if (tags.empty()) return measure(raw, {});
    std::size_t size = 0;
    for (const auto& tag : tags) {
        const auto category = layout_category(tag.category);
        if (discarded_layout(category)) continue;
        size += measure(tag.body, category);
        if (image_layout(category)) size += tag.boxes.size();
    }
    return size;
}

}

std::shared_ptr<RasterDocument> open_raster_document(const fs::path& path) {
    const auto* mime = document_type(path);
    auto handle = std::make_shared<RasterDocument>();
    auto* ctx = handle->context.get();
    if (!ctx) {
        throw Failure(ErrorCode::input_conversion_failed, "could not initialize rasterizer");
    }
    handle->fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (handle->fd < 0) {
        throw Failure(ErrorCode::page_count_failed, "could not open input file");
    }
    handle->filename = "/proc/self/fd/" + std::to_string(handle->fd);
    handle->mime = mime;
    fz_try(ctx) {
        fz_register_document_handlers(ctx);
    }
    fz_catch(ctx) {
        throw Failure(ErrorCode::page_count_failed, fz_caught_message(ctx));
    }
    const auto document = handle->open(ctx, ErrorCode::page_count_failed);
    int count = 0;
    fz_var(count);
    fz_try(ctx) {
        count = fz_count_pages(ctx, document.get());
    }
    fz_catch(ctx) {
        throw Failure(ErrorCode::page_count_failed, fz_caught_message(ctx));
    }
    if (count <= 0) {
        throw Failure(ErrorCode::page_count_failed, "document has no pages");
    }
    if (static_cast<std::uint32_t>(count) > kMaxPages) {
        throw Failure(ErrorCode::too_many_pages, "document exceeds 200 pages");
    }
    handle->page_count = static_cast<std::uint32_t>(count);
    return handle;
}

DocumentPages WindowManager::open_document(const fs::path& path, std::stop_token stop) {
    auto handle = open_raster_document(path);
    const auto page_count = handle->page_count;
    const PageSource render = [handle = std::move(handle), stop](std::uint32_t index) {
        return handle->render(index, stop);
    };
    return {page_count, engine::raster_page_source(render, render, page_count)};
}

void parse_local_document(WindowManager& windows, const fs::path& input, const fs::path& output,
                          const fs::path& golden, std::stop_token stop) {
    if (!golden.empty()) fs::create_directories(golden);
    const auto document = open_raster_document(input);
    const auto pages = parse_pages(windows, *document, selected_pages({}, document->page_count), stop, {}, golden);
    if (!golden.empty()) {
        Json entries = Json::array();
        for (const auto& page : pages) {
            entries.push_back({{"page_idx", page.result.page_index}, {"page_size", page.size},
                               {"image", "page_" + std::to_string(page.result.page_index) + ".ppm"},
                               {"markdown", page.result.markdown}});
        }
        write(golden / "manifest.json", dump({{"model_revision", kModelRevision}, {"pages", entries}}));
    }
    write_result(output, input.filename().string(), pages, {}, *document, stop);
}

void ServerConfig::validate() const {
    if (bearer_token.empty() && !allow_insecure_no_auth &&
        host != "127.0.0.1" && host != "::1" && host != "localhost") {
        throw std::invalid_argument("non-loopback listening requires --token or --allow-insecure-no-auth");
    }
    if (!retention_seconds) throw std::invalid_argument("retention must be greater than zero");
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
                if (!upload && new_tasks.size() > kMaxPendingTasks - pending.size()) {
                    throw Failure(ErrorCode::queue_full, "OCR task queue is full");
                }
                if (batch) {
                    batches.emplace(id, Batch{new_tasks, Clock::now() + kUploadLifetime, new_tasks.size(), {}});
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
        std::shared_ptr<Task> task;
        {
            std::lock_guard lock(mutex);
            const auto target = uploads.find(request.matches[1].str());
            if (target == uploads.end()) {
                reject(response, ErrorCode::task_not_found, "upload not found", 404);
                return;
            }
            task = target->second;
            if (Clock::now() >= batches.at(task->batch_id).expires) {
                reject(response, ErrorCode::access_denied, "upload URL expired", 403);
                return;
            }
            if (task->uploading) {
                reject(response, ErrorCode::task_running, "upload in progress", 409);
                return;
            }
            if (task->result.state != TaskState::waiting_file) {
                response.status = 200;
                return;
            }
            task->uploading = true;
        }
        const auto path = task->directory / "input";
        try {
            fs::create_directories(task->directory);
            InputFile file(path);
            const auto received = read([&](const char* data, std::size_t size) { return file.append(data, size); });
            file.stream.close();
            if (file.oversized) throw Failure(ErrorCode::file_too_large, "input exceeds 200 MiB");
            if (!received || !file.stream) throw Failure(ErrorCode::read_failed, "upload did not finish");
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
        } catch (const std::exception& failure) {
            std::error_code ignored;
            fs::remove(path, ignored);
            {
                std::lock_guard lock(mutex);
                task->uploading = false;
            }
            const auto* api = dynamic_cast<const Failure*>(&failure);
            const auto code = api ? api->code : ErrorCode::internal_error;
            reject(response, code, failure.what(), code == ErrorCode::access_denied ? 403 :
                   code == ErrorCode::file_too_large ? 413 : api ? 400 : 500);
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
                if (!task->input.url.empty()) download(task->input.url, input, stop, config.allow_private_urls);
                const auto document = open_raster_document(input);
                const auto selected = selected_pages(task->input.ranges, document->page_count);
                {
                    std::lock_guard lock(mutex);
                    task->result.state = TaskState::running;
                    task->result.extract_progress = Progress{0, static_cast<std::uint32_t>(selected.size()), now()};
                }
                const auto pages = parse_pages(windows, *document, selected, stop, [&](std::uint32_t count) {
                    std::lock_guard lock(mutex);
                    task->result.extract_progress->extracted_pages = count;
                });
                write_result(task->directory / "full.zip", task->input.name, pages, *task->options, *document, stop);
            } catch (const Failure& failure) {
                code = failure.code;
                error = failure.what();
            } catch (const std::exception& failure) {
                code = ErrorCode::parse_failed;
                error = failure.what();
                if (error.empty()) error = "parsing failed";
            }
            std::error_code ignored;
            fs::remove(input, ignored);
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
        http.set_payload_max_length(kMaxFileBytes);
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
        http.set_pre_request_handler([](const httplib::Request& request, httplib::Response& response) {
            if (request.method == "POST" &&
                (request.path == kSubmitUrl || request.path == kSubmitUrls || request.path == kPrepareUploads) &&
                request.get_header_value_u64("Content-Length") > max_json_bytes) {
                response.set_header("Connection", "close");
                reject(response, ErrorCode::invalid_argument, "request JSON exceeds 1 MiB");
                return httplib::Server::HandlerResponse::Handled;
            }
            return httplib::Server::HandlerResponse::Unhandled;
        });
        http.set_exception_handler([](const httplib::Request&, httplib::Response& response, std::exception_ptr) {
            reject(response, ErrorCode::internal_error, "internal server error", 500);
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
            {
                std::lock_guard lock(mutex);
                const auto task = downloads.find(req.matches[1].str());
                if (task == downloads.end()) {
                    reject(res, ErrorCode::task_not_found, "result ZIP not found", 404);
                    return;
                }
                file = std::make_shared<std::ifstream>(task->second->directory / "full.zip",
                                                      std::ios::binary | std::ios::ate);
            }
            const auto size = file->tellg();
            if (size < 0) {
                reject(res, ErrorCode::read_failed, "could not open result ZIP", 404);
                return;
            }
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
                         {"max_batch_files", kMaxBatchFiles}, {"max_file_bytes", kMaxFileBytes},
                         {"max_pages", static_cast<std::size_t>(kMaxPages)},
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
