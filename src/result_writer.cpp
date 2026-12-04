#include "result_writer.hpp"

#include "ucor/format.hpp"
#include "ucor/vision_encoder.hpp"

#include <mupdf/fitz.h>
#include <nlohmann/json.hpp>
#include <zip.h>

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <list>
#include <mutex>
#include <unistd.h>

namespace ucor::engine {

using namespace mineru;
using Json = nlohmann::json;
namespace fs = std::filesystem;

std::string dump(const Json& json) {
    return json.dump(-1, ' ', false, Json::error_handler_t::replace);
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

static std::int64_t number(std::string_view text) {
    std::int64_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value == 0) {
        throw Failure(ErrorCode::invalid_argument, "invalid page_ranges");
    }
    return value;
}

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

PageSelection::PageSelection(const Ranges& ranges, std::int64_t page_count) {
    if (page_count <= 0 || !std::in_range<std::uint32_t>(page_count))
        throw Failure(ErrorCode::page_count_failed, "invalid document page count");
    const auto count = static_cast<std::uint32_t>(page_count);
    if (ranges.empty()) {
        intervals_.push_back({0, count, 0});
        total_count_ = count;
        return;
    }
    const auto resolve = [count](std::int64_t page) {
        return page < 0 ? page + static_cast<std::int64_t>(count) + 1 : page;
    };
    for (const auto& [first, last] : ranges) {
        const auto start = resolve(first);
        const auto end = resolve(last);
        if (start < 1 || end > count || start > end)
            throw Failure(ErrorCode::invalid_argument, "page_ranges outside document");
        intervals_.push_back({static_cast<std::uint32_t>(start - 1), static_cast<std::uint32_t>(end), 0});
    }
    std::ranges::sort(intervals_, {}, &Interval::start);
    std::size_t merged = 0;
    for (const auto interval : intervals_) {
        if (merged && interval.start <= intervals_[merged - 1].end)
            intervals_[merged - 1].end = std::max(interval.end, intervals_[merged - 1].end);
        else intervals_[merged++] = interval;
    }
    intervals_.resize(merged);
    for (auto& interval : intervals_) {
        interval.offset = total_count_;
        total_count_ += interval.end - interval.start;
    }
}

std::uint32_t PageSelection::page_at(std::uint32_t index) const {
    if (index >= total_count_) throw std::out_of_range("selected page index outside document");
    const auto& interval = *std::prev(std::ranges::upper_bound(intervals_, index, {}, &Interval::offset));
    return interval.start + (index - interval.offset);
}

struct RasterDocument {
    using Context = std::unique_ptr<fz_context, decltype(&fz_drop_context)>;
    struct Reader {
        Context context;
        fz_document* document = nullptr;

        explicit Reader(Context ctx) : context(std::move(ctx)) {}
        ~Reader() { fz_drop_document(context.get(), document); }
    };

    std::array<std::mutex, FZ_LOCK_MAX> mutexes;
    fz_locks_context locks{
        &mutexes,
        [](void* user, int lock) { (*static_cast<decltype(&mutexes)>(user))[lock].lock(); },
        [](void* user, int lock) { (*static_cast<decltype(&mutexes)>(user))[lock].unlock(); }
    };
    Context context{nullptr, fz_drop_context};
    std::size_t store_bytes = 0;
    std::uint64_t store_generation = 0;
    std::mutex pool_mutex;
    std::list<Reader> idle;
    std::string filename;
    const char* mime = nullptr;
    int fd = -1;
    std::uint32_t page_count = 0;

    ~RasterDocument() {
        idle.clear();
        if (fd >= 0) close(fd);
    }

    struct Lease {
        RasterDocument& owner;
        std::list<Reader> reader;
        std::uint64_t generation;

        explicit Lease(RasterDocument& raster, ErrorCode error = ErrorCode::input_conversion_failed) : owner(raster) {
            std::lock_guard lock(owner.pool_mutex);
            generation = owner.store_generation;
            if (!owner.idle.empty()) {
                reader.splice(reader.begin(), owner.idle, owner.idle.begin());
            } else {
                Context clone(fz_clone_context(owner.context.get()), fz_drop_context);
                if (!clone) throw Failure(error, "could not clone rasterizer context");
                reader.emplace_back(std::move(clone));
            }
        }

        ~Lease() {
            std::lock_guard lock(owner.pool_mutex);
            if (generation == owner.store_generation) owner.idle.splice(owner.idle.begin(), reader);
        }

        fz_context* context() const { return reader.front().context.get(); }

        fz_document* document(ErrorCode error) {
            auto& doc = reader.front().document;
            if (!doc) doc = owner.open(context(), error);
            return doc;
        }
    };

    void set_store(std::size_t bytes) {
        std::lock_guard lock(pool_mutex);
        if (context && bytes == store_bytes) return;
        Context next(fz_new_context(nullptr, &locks, bytes), fz_drop_context);
        if (!next) throw Failure(ErrorCode::input_conversion_failed, "could not initialize rasterizer");
        auto* ctx = next.get();
        fz_try(ctx) {
            fz_register_document_handlers(ctx);
        }
        fz_catch(ctx) {
            throw Failure(ErrorCode::page_count_failed, fz_caught_message(ctx));
        }
        idle.clear();
        context.swap(next);
        store_bytes = bytes;
        ++store_generation;
    }

    fz_document* open(fz_context* ctx, ErrorCode error) const {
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
        return doc;
    }

    auto render_pixmap(Lease& reader, std::uint32_t index, std::stop_token stop,
                       std::uint32_t max_side = kRasterSide) const try {
        if (stop.stop_requested()) throw Failure(ErrorCode::parse_failed, "parsing stopped");
        auto* ctx = reader.context();
        auto* document = reader.document(ErrorCode::input_conversion_failed);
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
            page = fz_load_page(ctx, document, static_cast<int>(index));
            const auto bounds = fz_bound_page(ctx, page);
            const auto width = bounds.x1 - bounds.x0;
            const auto height = bounds.y1 - bounds.y0;
            if (!std::isfinite(width) || !std::isfinite(height) || width <= 0 || height <= 0) {
                fz_throw(ctx, FZ_ERROR_GENERIC, "invalid page dimensions");
            }
            const auto scale = std::min(2.0f, static_cast<float>(max_side) / std::max(width, height));
            const auto rounded = static_cast<int>(max_side == kRasterSide ? kRasterRoundedSide : max_side);
            const auto transform = fz_concat(fz_translate(-bounds.x0, -bounds.y0), fz_scale(scale, scale));
            const auto bbox = fz_make_irect(0, 0,
                std::clamp(static_cast<int>(std::ceil(width * scale)), 1, rounded),
                std::clamp(static_cast<int>(std::ceil(height * scale)), 1, rounded));
            raw = fz_new_pixmap_with_bbox(ctx, fz_device_rgb(ctx), bbox, nullptr, 0);
            fz_clear_pixmap_with_value(ctx, raw, 255);
            device = fz_new_draw_device(ctx, transform, raw);
            fz_run_page(ctx, page, device, fz_identity, &cookie);
            fz_close_device(ctx, device);
            if (cookie.errors || cookie.incomplete) fz_throw(ctx, FZ_ERROR_GENERIC, "page rendering was incomplete");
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
    } catch (const Failure& failure) {
        if (stop.stop_requested()) throw;
        throw Failure(failure.code, "page " + std::to_string(index + 1) + ": " + failure.what());
    }

    PageRgb8 render(std::uint32_t index, std::stop_token stop, std::uint32_t max_side) {
        if (stop.stop_requested()) throw Failure(ErrorCode::parse_failed, "parsing stopped");
        Lease reader(*this);
        auto* ctx = reader.context();
        const auto pixmap = render_pixmap(reader, index, stop, max_side);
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

namespace {

const char* document_type(const fs::path& path) {
    std::error_code error;
    const auto size = fs::file_size(path, error);
    if (error) {
        throw Failure(ErrorCode::read_failed, "could not read input file");
    }
    if (size == 0) {
        throw Failure(ErrorCode::empty_file, "empty input file");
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

struct Block {
    Json fields;
    std::string markdown;
};

bool ascii_iequal(std::string_view left, std::string_view right) {
    return std::ranges::equal(left, right, [](char a, char b) {
        return (a >= 'A' && a <= 'Z' ? a + ('a' - 'A') : a) == b;
    });
}

bool has_table_tag(std::string_view text) {
    constexpr std::array names{"table", "caption", "colgroup", "col", "thead", "tbody", "tfoot", "tr", "td", "th"};
    constexpr std::string_view word = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_";
    for (auto start = text.find('<'); start != text.npos; start = text.find('<', start + 1)) {
        auto name = text.substr(start + 1);
        if (name.starts_with('/')) name.remove_prefix(1);
        const auto end = name.find_first_not_of(word);
        if (end == name.npos) return false;
        if (std::ranges::any_of(names, [&](std::string_view tag) { return ascii_iequal(name.substr(0, end), tag); }))
            return name.find('>', end) != name.npos;
    }
    return false;
}

std::string table_text(std::string_view html) {
    std::string text;
    while (!html.empty()) {
        const auto tag = html.find('<');
        text += html.substr(0, tag);
        if (tag == html.npos) break;
        html.remove_prefix(tag + 1);
        const auto end = html.find('>');
        if (end == html.npos) break;
        const auto name = trim_view(html.substr(0, end));
        if (ascii_iequal(name, "/tr")) text += '\n';
        if (ascii_iequal(name, "/td") || ascii_iequal(name, "/th")) text += '\t';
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

std::string_view skip_space(std::string_view text) {
    const auto start = text.find_first_not_of(" \t\r\n\f\v");
    return start == text.npos ? text.substr(text.size()) : text.substr(start);
}

std::size_t native_marker(std::string_view text, std::string_view name) {
    if (!text.starts_with('<')) return 0;
    auto tail = skip_space(text.substr(1));
    if (!tail.starts_with(name)) return 0;
    tail = skip_space(tail.substr(name.size()));
    return tail.starts_with('>') ? text.size() - tail.size() + 1 : 0;
}

std::optional<LayoutTag> native_layout(std::string_view text, bool child) {
    constexpr std::string_view letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_";
    auto tail = trim_view(text);
    LayoutTag tag;
    if (!tail.empty() && letters.find(tail.front()) != letters.npos) {
        const auto end = tail.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_0123456789");
        tag.category = tail.substr(0, end);
        tail = end == tail.npos ? std::string_view{} : trim_view(tail.substr(end));
    }
    const auto read_level = [&] {
        if (!tail.starts_with('<')) return false;
        auto marker = skip_space(tail.substr(1));
        if (!marker.starts_with("LEVEL")) return false;
        marker = skip_space(marker.substr(5));
        const auto end = marker.find_first_not_of("0123456789");
        if (!end || end == marker.npos) return false;
        const auto closing = skip_space(marker.substr(end));
        if (!closing.starts_with('>')) return false;
        int level = 0;
        const auto [ptr, ec] = std::from_chars(marker.data(), marker.data() + end, level);
        if (ec == std::errc{} && ptr == marker.data() + end && level >= 1 && level <= 6) tag.level = level;
        tail = trim_view(closing.substr(1));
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
    if (const auto fork = native_marker(tail, "FORK")) {
        tail.remove_prefix(fork);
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
    enum Kind { block, child_block, ref, det };
    struct Marker {
        std::size_t pos, end;
        Kind kind;
    };
    const auto next_marker = [&](std::size_t from) -> Marker {
        for (auto pos = text.find('<', from); pos != text.npos; pos = text.find('<', pos + 1)) {
            const auto tail = text.substr(pos);
            if (tail.starts_with(ref_open)) return {pos, pos + ref_open.size(), ref};
            if (tail.starts_with(det_open)) return {pos, pos + det_open.size(), det};
            if (const auto size = native_marker(tail, "BLOCK")) return {pos, pos + size, block};
            if (const auto size = native_marker(tail, "CHILD"); size && native_layout(tail.substr(size), true))
                return {pos, pos + size, child_block};
        }
        return {text.size(), text.size(), block};
    };
    auto marker = next_marker(0);
    if (marker.pos == text.size()) return {};
    std::vector<LayoutTag> tags{{{}, {}, text.substr(0, marker.pos)}};
    while (marker.pos != text.size()) {
        const auto current = marker;
        marker = next_marker(current.end);
        const bool native = current.kind == block || current.kind == child_block;
        const bool child = current.kind == child_block;
        auto remaining = text.substr(current.end, marker.pos - current.end);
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
        const auto close = current.kind == ref ? ref_close : det_close;
        const auto closing = remaining.find(close);
        if (closing == remaining.npos) continue;
        const auto payload = trim_view(remaining.substr(0, closing));
        remaining.remove_prefix(closing + close.size());
        if (current.kind == ref) {
            tag.category = payload;
            if (marker.pos != text.size() && marker.kind == det && trim_view(remaining).empty()) {
                const auto next = next_marker(marker.end);
                const auto coords_and_body = text.substr(marker.end, next.pos - marker.end);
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

std::size_t control_marker(std::string_view text) {
    auto tail = text.substr(1);
    if (tail.starts_with('|')) {
        tail.remove_prefix(1);
        if (tail.starts_with('/')) tail.remove_prefix(1);
        for (std::string_view marker : {"ref|>", "det|>", "grounding|>", "EOT|>"}) {
            if (tail.starts_with(marker)) return text.size() - tail.size() + marker.size();
        }
        return 0;
    }
    tail = skip_space(tail);
    if (tail.starts_with('/')) tail = skip_space(tail.substr(1));
    const auto name_end = tail.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz");
    const auto name = tail.substr(0, name_end);
    if (name_end == tail.npos) return 0;
    tail = skip_space(tail.substr(name_end));
    if (name == "PAGE" || name == "LEVEL") {
        const auto end = tail.find_first_not_of("0123456789");
        if (end == tail.npos) return 0;
        tail = skip_space(tail.substr(end));
    } else if (name != "BLOCK" && name != "FORK" && name != "CHILD" && name != "MERGE" && name != "image") {
        return 0;
    }
    return tail.starts_with('>') ? text.size() - tail.size() + 1 : 0;
}

std::string clean_layout_text(std::string_view raw) {
    std::string text;
    text.reserve(raw.size());
    std::size_t start = 0;
    for (auto pos = raw.find('<'); pos != raw.npos; pos = raw.find('<', pos)) {
        if (const auto size = control_marker(raw.substr(pos))) {
            text.append(raw.substr(start, pos - start));
            start = pos += size;
        } else {
            ++pos;
        }
    }
    text.append(raw.substr(start));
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

bool only_placeholders(std::string_view text) {
    constexpr std::array<std::string_view, 15> markers{
        "&nbsp;", "&#160;", " ", "　", "。", "，", "、", "；", "：", "！", "？", "…", "—", "－", "·"
    };
    while (!text.empty()) {
        const auto ch = static_cast<unsigned char>(text.front());
        if (ch == '&' || ch >= 128) {
            const auto found = std::ranges::find_if(markers, [&](auto marker) { return text.starts_with(marker); });
            if (found != markers.end()) {
                text.remove_prefix(found->size());
                continue;
            }
        }
        if (!std::isspace(ch) && !std::ispunct(ch)) return false;
        text.remove_prefix(1);
    }
    return true;
}

void unmark_display_math(std::string& text) {
    auto read = text.find("$$");
    if (read == text.npos) return;
    auto write = read;
    auto opening = read;
    while (opening != text.npos) {
        const auto closing = text.find("$$", opening + 2);
        if (closing == text.npos) break;
        const auto prefix = opening - read;
        const auto body = closing - opening - 2;
        std::memmove(text.data() + write, text.data() + read, prefix);
        std::memmove(text.data() + write + prefix, text.data() + opening + 2, body);
        write += prefix + body;
        read = closing + 2;
        opening = text.find("$$", read);
    }
    std::memmove(text.data() + write, text.data() + read, text.size() - read);
    text.resize(write + text.size() - read);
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
    const auto row_bytes = std::uint64_t{static_cast<unsigned>(bounds.x1 - bounds.x0)} * 3 + 1;
    const auto raw_bytes = row_bytes * (bounds.y1 - bounds.y0);
    DiskReservation disk(path.parent_path());
    disk.grow(raw_bytes + raw_bytes / 8 + 1024);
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

fs::path parent_directory(const fs::path& path) {
    return path.has_parent_path() ? path.parent_path() : fs::path(".");
}

struct TemporaryMarkdown {
    fs::path path;

    explicit TemporaryMarkdown(const fs::path& parent) {
        auto name = (parent / ".ucor-XXXXXX.md").string();
        const int fd = mkstemps(name.data(), 3);
        if (fd < 0) throw Failure(ErrorCode::export_conversion_failed, "could not create temporary Markdown file");
        ::close(fd);
        path = name;
    }

    ~TemporaryMarkdown() {
        std::error_code error;
        fs::remove(path, error);
    }
};

}

std::size_t layout_content_size(std::string_view raw) {
    const auto measure = [](std::string_view body, std::string_view category) -> std::size_t {
        auto text = trim(clean_layout_text(body));
        if (category == "table" || has_table_tag(text)) text = table_text(text);
        if (only_placeholders(text)) return 0;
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
std::shared_ptr<RasterDocument> open_raster_document(const fs::path& path, std::size_t store) {
    const auto* mime = document_type(path);
    auto handle = std::make_shared<RasterDocument>();
    handle->set_store(store);
    handle->fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (handle->fd < 0) {
        throw Failure(ErrorCode::page_count_failed, "could not open input file");
    }
    handle->filename = "/proc/self/fd/" + std::to_string(handle->fd);
    handle->mime = mime;
    RasterDocument::Lease reader(*handle, ErrorCode::page_count_failed);
    auto* ctx = reader.context();
    auto* document = reader.document(ErrorCode::page_count_failed);
    int count = 0;
    fz_var(count);
    fz_try(ctx) {
        count = fz_count_pages(ctx, document);
    }
    fz_catch(ctx) {
        throw Failure(ErrorCode::page_count_failed, fz_caught_message(ctx));
    }
    if (count <= 0) {
        throw Failure(ErrorCode::page_count_failed, "document has no pages");
    }
    handle->page_count = static_cast<std::uint32_t>(count);
    return handle;
}

std::uint32_t raster_page_count(const RasterDocument& document) {
    return document.page_count;
}

SegmentPlan plan_document_segment(const fs::path& path, const EngineLimits& limits,
                                 std::uint32_t start, std::uint32_t remaining) {
    SystemResources snapshot{};
    try {
        snapshot = probe_system_resources(path, DiskReservation::reserved(path));
        const auto result = plan_segment(snapshot, limits, remaining);
        if (const auto* failure = std::get_if<ResourceFailure>(&result)) throw *failure;
        const auto plan = std::get<SegmentPlan>(result);
        std::fprintf(stderr, "ocr_segment H=%llu D=%llu C=%u start=%u n=%u r=%u store=%zu\n",
                     static_cast<unsigned long long>(snapshot.memory_bytes),
                     static_cast<unsigned long long>(snapshot.disk_bytes), snapshot.cpu_count, start,
                     plan.segment_pages, plan.raster_concurrency, plan.mupdf_store_bytes);
        return plan;
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "ocr_segment H=%llu D=%llu C=%u start=%u failure=%s\n",
                     static_cast<unsigned long long>(snapshot.memory_bytes),
                     static_cast<unsigned long long>(snapshot.disk_bytes), snapshot.cpu_count, start, failure.what());
        throw;
    }
}

TemporaryDirectory::TemporaryDirectory(const fs::path& parent) {
    auto name = (parent / ".ucor-XXXXXX").string();
    if (!mkdtemp(name.data()))
        throw Failure(ErrorCode::export_conversion_failed, "could not create private staging directory");
    path_ = name;
}

TemporaryDirectory::~TemporaryDirectory() {
    std::error_code error;
    fs::remove_all(path_, error);
}

OutputFile::OutputFile(const fs::path& path)
    : disk_(parent_directory(path)), fd_(::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666)) {
    if (fd_ < 0) fail_write("could not open staged output");
}

OutputFile::~OutputFile() {
    if (fd_ >= 0) {
        try {
            close();
        } catch (...) {
            if (fd_ >= 0) ::close(fd_);
        }
    }
}

void OutputFile::fail_write(const char* message) {
    if (errno == ENOSPC || errno == EDQUOT) throw DiskFull(message);
    throw Failure(ErrorCode::export_conversion_failed, message);
}

void OutputFile::append(std::string_view data) {
    if (fd_ < 0) throw Failure(ErrorCode::export_conversion_failed, "staged output is closed");
    while (!data.empty()) {
        const auto size = std::min(data.size(), buffer_.size() - buffered_);
        disk_.ensure(buffered_ + size, kMiB);
        std::memcpy(buffer_.data() + buffered_, data.data(), size);
        buffered_ += size;
        data.remove_prefix(size);
        if (buffered_ == buffer_.size()) flush();
    }
}

void OutputFile::flush() {
    const char* data = buffer_.data();
    auto remaining = std::exchange(buffered_, 0);
    while (remaining) {
        const auto written = ::write(fd_, data, remaining);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) fail_write("could not write staged output");
        disk_.consume(written);
        data += written;
        remaining -= written;
    }
}

void OutputFile::close() {
    flush();
    if (::close(std::exchange(fd_, -1)) != 0) fail_write("could not close staged output");
    disk_.release();
}

JsonArrayFile::JsonArrayFile(const fs::path& path, std::string_view prefix, std::string_view suffix)
    : file_(path), suffix_(suffix) {
    file_.append(prefix);
}

void JsonArrayFile::append(const Json& entry) {
    if (!first_) file_.append(",");
    first_ = false;
    file_.append(dump(entry));
}

void JsonArrayFile::close() {
    file_.append(suffix_);
    file_.close();
}

struct ResultWriter::Impl {
    fs::path output;
    bool zipped;
    const PageSelection& selection;
    const ParseOptions& options;
    RasterDocument& document;
    std::stop_token stop;
    std::uint32_t submitted = 0;
    std::optional<TemporaryDirectory> stage;
    std::optional<TemporaryMarkdown> temporary;
    std::optional<OutputFile> markdown_file, images;
    std::optional<JsonArrayFile> content, layout, model;
    fs::path crop_dir;
    std::array<std::string, 4> entries;
    static constexpr std::array staged_names{"full.md", "content.json", "layout.json", "model.json"};
    std::uint64_t image_count = 0;

    Impl(const fs::path& path, std::string_view input_name, const PageSelection& selected,
         const ParseOptions& parse_options, RasterDocument& doc, std::stop_token token)
        : output(path), zipped(path.extension() == ".zip"), selection(selected), options(parse_options),
          document(doc), stop(token) {
        const auto parent = parent_directory(path);
        if (!zipped) {
            markdown_file.emplace(temporary.emplace(parent).path);
            return;
        }
        const auto& dir = stage.emplace(parent).path();
        const auto stem = fs::path(input_name).stem().string();
        entries = {std::string(kZipMarkdown), stem + std::string(kZipContentListSuffix),
                   std::string(kZipLayout), stem + std::string(kZipModelSuffix)};
        markdown_file.emplace(dir / staged_names[0]);
        content.emplace(dir / staged_names[1], "[", "]");
        layout.emplace(dir / staged_names[2], R"({"_backend":"ucor-xe","_version_name":"0.1.0","pdf_info":[)", "]}");
        model.emplace(dir / staged_names[3], "[", "]");
        crop_dir = dir / "crop_images";
    }

    void append_page(const PageResult& page, PageSize size) {
        auto& markdown = *markdown_file;
        Json blocks = Json::array();
        Json discarded = Json::array();
        const auto tags = layout_tags(page.markdown);
        const auto append = [&](Block block) {
            if (!block.markdown.empty()) {
                markdown.append(block.markdown);
                markdown.append("\n\n");
            }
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
            content->append(fields);
        };
        if (tags.empty()) {
            const auto cleaned = clean_layout_text(page.markdown);
            const bool preserve_markdown = options.enable_formula && options.enable_table;
            if (preserve_markdown) {
                markdown.append(cleaned);
                markdown.append("\n\n");
            }
            if (zipped || !preserve_markdown) {
                for (auto& block : markdown_blocks(cleaned, options)) {
                    if (preserve_markdown) block.markdown.clear();
                    append(std::move(block));
                }
            }
        } else {
            std::size_t image_index = 0;
            std::optional<RasterDocument::Lease> reader;
            std::optional<decltype(document.render_pixmap(*reader, page.page_index, stop))> pixmap;
            for (const auto& tag : tags) {
                auto body = trim(clean_layout_text(tag.body));
                const auto category = layout_category(tag.category);
                Json fields{{"category", tag.category.empty() ? std::string_view("text") : tag.category}};
                if (image_layout(category)) {
                    if (zipped && !tag.boxes.empty()) {
                        if (!images) {
                            fs::create_directory(crop_dir);
                            images.emplace(stage->path() / "images.list");
                        }
                        if (!pixmap) pixmap.emplace(document.render_pixmap(reader.emplace(document), page.page_index, stop));
                        for (const auto& box : tag.boxes) {
                            if (stop.stop_requested()) throw Failure(ErrorCode::parse_failed, "parsing stopped");
                            const auto filename = "p" + std::to_string(page.page_index + 1) +
                                                  "_" + std::to_string(image_index++) + ".png";
                            const auto name = std::string(kZipImages) + filename;
                            auto crop_path = crop_dir / filename;
                            crop_png(reader->context(), pixmap->get(), box, crop_path);
                            images->append(filename + '\n');
                            ++image_count;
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
                        if (!options.enable_table && lowercase(body).find("<table") != body.npos) body = table_text(body);
                        if (!options.enable_formula && options.model_version != "vlm")
                            unmark_display_math(body);
                    }
                    block = text_block(std::move(body), options);
                }
                if (block.markdown.empty()) continue;
                block.fields.update(fields);
                append(std::move(block));
            }
        }
        if (!zipped) return;
        constexpr std::array status_names{"ok", "recovered", "degraded"};
        layout->append({{"page_idx", page.page_index}, {"page_size", size},
                          {"status", status_names[static_cast<std::size_t>(page.status)]},
                          {"output_tokens", page.output_tokens}, {"trimmed_tokens", page.trimmed_tokens},
                          {"retried", page.retried}, {"warning", page.warning},
                          {"para_blocks", std::move(blocks)}, {"discarded_blocks", std::move(discarded)}});
        model->append({{"page_idx", page.page_index}, {"markdown", page.markdown}});
    }

    void package() {
        const auto& dir = stage->path();
        const auto temporary_zip = dir / "full.zip";
        if (images) images->close();
        const auto resources = probe_system_resources(dir, DiskReservation::reserved(dir));
        constexpr std::uint64_t entry_metadata = 2048 + 4 * (255 + 4096);
        if (resources.memory_bytes < 4 * kPageRgbBytes ||
            image_count + entries.size() + 1 > (resources.memory_bytes / 2) / entry_metadata)
            throw ResourceFailure("insufficient memory for result ZIP entry metadata");
        DiskReservation disk(dir);
        disk.grow(4096);
        const auto for_each_file = [&](const auto& visit) {
            for (std::size_t i = 0; i < entries.size(); ++i) visit(entries[i], dir / staged_names[i]);
            if (!images) return;
            std::ifstream listing(dir / "images.list");
            for (std::string file; std::getline(listing, file);) visit(std::string(kZipImages) + file, crop_dir / file);
            if (!listing.eof()) throw Failure(ErrorCode::export_conversion_failed, "could not read staged image index");
        };
        std::uint64_t bytes = 0;
        for_each_file([&](const std::string&, const fs::path& path) {
            if (stop.stop_requested()) throw Failure(ErrorCode::parse_failed, "packaging stopped");
            const auto size = fs::file_size(path);
            const auto overhead = size / 8 + 1024;
            if (size > std::numeric_limits<std::uint64_t>::max() - overhead ||
                size + overhead > std::numeric_limits<std::uint64_t>::max() - bytes)
                throw ResourceFailure("result ZIP size is not representable");
            bytes += size + overhead;
        });
        disk.grow(bytes);
        std::unique_ptr<zip_t, decltype(&zip_discard)> archive(
            zip_open(temporary_zip.c_str(), ZIP_CREATE | ZIP_TRUNCATE, nullptr), zip_discard);
        if (!archive || zip_dir_add(archive.get(), kZipImages.data(), ZIP_FL_ENC_UTF_8) < 0 ||
            zip_register_cancel_callback_with_state(archive.get(), +[](zip_t*, void* state) -> int {
                return static_cast<std::stop_token*>(state)->stop_requested();
            }, nullptr, &stop) < 0)
            throw Failure(ErrorCode::export_conversion_failed, "could not create result ZIP");

        for_each_file([&](const std::string& name, const fs::path& path) {
            if (stop.stop_requested()) throw Failure(ErrorCode::parse_failed, "packaging stopped");
            auto* source = zip_source_file(archive.get(), path.c_str(), 0, 0);
            if (!source || zip_file_add(archive.get(), name.c_str(), source, ZIP_FL_ENC_UTF_8) < 0) {
                if (source) zip_source_free(source);
                throw Failure(ErrorCode::export_conversion_failed, "could not add ZIP entry");
            }
        });
        if (stop.stop_requested()) throw Failure(ErrorCode::parse_failed, "packaging stopped");
        if (zip_close(archive.get()) < 0) {
            if (stop.stop_requested()) throw Failure(ErrorCode::parse_failed, "packaging stopped");
            throw Failure(ErrorCode::export_conversion_failed, zip_strerror(archive.get()));
        }
        static_cast<void>(archive.release());
        if (stop.stop_requested()) throw Failure(ErrorCode::parse_failed, "packaging stopped");
        fs::rename(temporary_zip, output);
    }
};

ResultWriter::ResultWriter(const fs::path& path, std::string_view input_name, const PageSelection& selected,
                           const ParseOptions& options, RasterDocument& document, std::stop_token stop)
    : impl_(std::make_unique<Impl>(path, input_name, selected, options, document, stop)) {}

ResultWriter::~ResultWriter() = default;

void ResultWriter::append_page(const PageResult& page, PageSize size) {
    auto& s = *impl_;
    if (s.stop.stop_requested()) throw Failure(ErrorCode::parse_failed, "parsing stopped");
    if (s.submitted >= s.selection.total_count() || page.page_index != s.selection.page_at(s.submitted))
        throw Failure(ErrorCode::parse_failed, "incomplete or out-of-order OCR results");
    s.append_page(page, size);
    ++s.submitted;
}

void ResultWriter::finish(const std::function<void()>& packaging) {
    auto& s = *impl_;
    if (s.stop.stop_requested()) throw Failure(ErrorCode::parse_failed, "parsing stopped");
    if (s.submitted != s.selection.total_count())
        throw Failure(ErrorCode::parse_failed, "incomplete document parse");
    s.markdown_file->close();
    if (!s.zipped) {
        fs::rename(s.temporary->path, s.output);
        return;
    }
    s.content->close();
    s.layout->close();
    s.model->close();
    if (packaging) packaging();
    s.package();
}

void parse_document(WindowManager& windows, RasterDocument& document, const PageSelection& selected,
                    ResultWriter& writer, const fs::path& work_dir, std::stop_token stop,
                    const std::function<void(std::uint32_t, std::uint32_t, const SegmentPlan*)>& progress,
                    const fs::path& golden) {
    std::optional<JsonArrayFile> manifest;
    const auto prefix = "{\"model_revision\":" + dump(kModelRevision) + ",\"pages\":[";
    if (!golden.empty()) manifest.emplace(golden / "manifest.json", prefix, "]}");
    std::uint32_t submitted = 0;
    std::uint32_t segment = 0;
    const auto max_side = document.page_count > 1 ? VisionEncoder::kGlobalImageSize : kRasterSide;
    windows.parse(selected.total_count(), document.page_count, [&](std::uint32_t index) {
        auto rgb = document.render(selected.page_at(index), stop, max_side);
        if (!golden.empty()) {
            OutputFile image(golden / ("page_" + std::to_string(rgb.page_index) + ".ppm"));
            image.append("P6\n" + std::to_string(rgb.width) + " " + std::to_string(rgb.height) + "\n255\n");
            image.append({reinterpret_cast<const char*>(rgb.pixels.data()), rgb.pixels.size()});
            image.close();
        }
        return rgb;
    }, [&](std::uint32_t start, EngineLimits limits) {
        if (max_side != kRasterSide) {
            limits.raster_page_bytes = raster_rgb_bytes(max_side);
            limits.carry_bytes = limits.carry_bytes / kPageRgbBytes * limits.raster_page_bytes;
        }
        const auto plan = plan_document_segment(work_dir, limits, start + 1, selected.total_count() - start);
        document.set_store(plan.mupdf_store_bytes);
        ++segment;
        if (progress) progress(submitted, segment, &plan);
        return plan;
    }, [&](PageResult page, PageSize size) {
        if (page.page_index != submitted)
            throw Failure(ErrorCode::parse_failed, "incomplete or out-of-order OCR results");
        page.page_index = selected.page_at(page.page_index);
        writer.append_page(page, size);
        if (manifest) {
            const auto name = "page_" + std::to_string(page.page_index) + ".ppm";
            manifest->append({{"page_idx", page.page_index}, {"page_size", size},
                              {"image", name}, {"markdown", page.markdown}});
        }
        ++submitted;
        if (progress) progress(submitted, segment, nullptr);
    }, stop, manifest.has_value());
    if (stop.stop_requested() || submitted != selected.total_count())
        throw Failure(ErrorCode::parse_failed, stop.stop_requested() ? "parsing stopped" : "incomplete document parse");
    if (manifest) manifest->close();
}

}

namespace ucor {

DocumentPages WindowManager::open_document(const std::filesystem::path& path, std::stop_token stop) {
    const auto plan = engine::plan_document_segment(".", {1, true, 0, 0, 0}, 0, 1);
    const auto document = engine::open_raster_document(path, plan.mupdf_store_bytes);
    const auto side = document->page_count > 1 ? VisionEncoder::kGlobalImageSize : engine::kRasterSide;
    return {document->page_count, [document, stop, side](std::uint32_t index) { return document->render(index, stop, side); }};
}

void parse_local_document(WindowManager& windows, const std::filesystem::path& input,
                          const std::filesystem::path& output, const std::filesystem::path& golden,
                          std::stop_token stop, const std::function<void()>& finish_golden) {
    const auto dir = output.has_parent_path() ? output.parent_path() : std::filesystem::path(".");
    const auto initial = engine::plan_document_segment(dir, {1, true, 0, 0, 0}, 0, 1);
    const auto document = engine::open_raster_document(input, initial.mupdf_store_bytes);
    const engine::PageSelection selected({}, document->page_count);
    const mineru::ParseOptions options;
    engine::ResultWriter writer(output, input.filename().string(), selected, options, *document, stop);
    engine::parse_document(windows, *document, selected, writer, dir, stop, {}, golden);
    if (finish_golden) finish_golden();
    writer.finish();
}

}
