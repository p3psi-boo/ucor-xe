#include "ucor/vision_encoder.hpp"

#include "resource_budget.hpp"

#include "ucor/kernels.hpp"
#include "ucor/llm_engine.hpp"
#include "ucor/uocr_loader.hpp"
#include "ucor/window_manager.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ucor {

namespace engine {
std::shared_ptr<const GoldenSink> vision_golden(Runtime&, std::shared_ptr<const GoldenSink>* = nullptr);
}

namespace {

using U = std::uint32_t;
using Half = _Float16;
static_assert(sizeof(Half) == 2);

struct Filter {
    U first;
    std::vector<double> weights;
};

double cubic(double x) {
    x = std::abs(x);
    if (x < 1) {
        return ((1.5 * x - 2.5) * x) * x + 1;
    }
    return x < 2 ? (((x - 5) * x + 8) * x - 4) * -0.5 : 0;
}

std::vector<Filter> filters(U source, U target) {
    const double scale = double(source) / target;
    const double spread = std::max(scale, 1.0);
    const double inverse_spread = 1 / spread;
    std::vector<Filter> result;
    result.reserve(target);
    for (U i = 0; i < target; ++i) {
        const double center = (i + 0.5) * scale;
        const auto first = std::max<std::int64_t>(0, static_cast<std::int64_t>(center - 2 * spread + 0.5));
        const auto end = std::min<std::int64_t>(source, static_cast<std::int64_t>(center + 2 * spread + 0.5));
        auto& filter = result.emplace_back(Filter{static_cast<U>(first), {}});
        double total = 0;
        for (auto j = first; j < end; ++j) {
            total += filter.weights.emplace_back(cubic((j - center + 0.5) * inverse_spread));
        }
        for (auto& weight : filter.weights) {
            weight /= total;
        }
    }
    return result;
}

void resize_axis(const std::uint8_t* input, U width, U height, std::size_t stride,
                 std::uint8_t* output, std::size_t out_stride, U target, bool horizontal) {
    constexpr int precision = 22, round = 1 << (precision - 1);
    const auto clip = [](int sum) {
        return static_cast<std::uint8_t>(std::clamp(sum >> precision, 0, 255));
    };
    const auto taps = filters(horizontal ? width : height, target);
    if (horizontal) {
        std::vector<int> weights;
        std::vector<std::size_t> offsets{0};
        offsets.reserve(taps.size() + 1);
        for (const auto& tap : taps) {
            for (const auto weight : tap.weights) {
                weights.push_back(static_cast<int>(std::round(weight * (1 << precision))));
            }
            offsets.push_back(weights.size());
        }
        for (U y = 0; y < height; ++y) {
            auto* dest = output + y * out_stride;
            const auto* row = input + y * stride;
            for (U x = 0; x < target; ++x) {
                auto* source = row + std::size_t{taps[x].first} * 3;
                int r = round, g = round, b = round;
                for (auto j = offsets[x]; j < offsets[x + 1]; ++j, source += 3) {
                    r += source[0] * weights[j];
                    g += source[1] * weights[j];
                    b += source[2] * weights[j];
                }
                *dest++ = clip(r);
                *dest++ = clip(g);
                *dest++ = clip(b);
            }
        }
        return;
    }
    std::vector<int> sums(std::size_t{width} * 3);
    for (U y = 0; y < target; ++y) {
        const auto& tap = taps[y];
        std::ranges::fill(sums, round);
        for (std::size_t j = 0; j < tap.weights.size(); ++j) {
            const int weight = static_cast<int>(std::round(tap.weights[j] * (1 << precision)));
            const auto* source = input + (tap.first + j) * stride;
            for (std::size_t c = 0; c < sums.size(); ++c) {
                sums[c] += source[c] * weight;
            }
        }
        std::ranges::transform(sums, output + y * out_stride, clip);
    }
}

void resize_rgb(const PageRgb8& page, U width, U height, std::uint8_t* output, std::size_t stride) {
    const auto row_bytes = std::size_t{width} * 3;
    if (page.width == width && page.height == height) {
        for (U y = 0; y < height; ++y) {
            std::copy_n(page.pixels.data() + std::size_t{y} * page.row_bytes, row_bytes, output + y * stride);
        }
    } else if (page.width == width) {
        resize_axis(page.pixels.data(), width, page.height, page.row_bytes, output, stride, height, false);
    } else if (page.height == height) {
        resize_axis(page.pixels.data(), page.width, height, page.row_bytes, output, stride, width, true);
    } else {
        std::vector<std::uint8_t> horizontal(row_bytes * page.height);
        resize_axis(page.pixels.data(), page.width, page.height, page.row_bytes,
                    horizontal.data(), row_bytes, width, true);
        resize_axis(horizontal.data(), width, page.height, row_bytes, output, stride, height, false);
    }
}

std::array<U, 2> grid(const Model& model, const PageRgb8& page, U page_count) {
    if (page_count != 1 || (page.width <= VisionEncoder::kLocalImageSize &&
                            page.height <= VisionEncoder::kLocalImageSize)) {
        return {};
    }
    std::array<U, 2> best{};
    double error = std::numeric_limits<double>::infinity();
    for (const auto& candidate : model.preprocess_candidates()) {
        const double diff = std::abs(double(page.width) / page.height - double(candidate[0]) / candidate[1]);
        if (diff < error || (diff == error && double(page.width) * page.height >
                0.5 * VisionEncoder::kLocalImageSize * VisionEncoder::kLocalImageSize *
                candidate[0] * candidate[1])) {
            best = candidate;
            error = diff;
        }
    }
    return best;
}

DeviceSpan slice(DeviceSpan span, std::uint64_t offset, std::uint64_t size) {
    return {span.pool, span.byte_offset + offset, size};
}

constexpr U kHidden = LlmEngine::kHiddenSize;
constexpr U kWindow = 14;
constexpr U kWindowTokens = kWindow * kWindow;
constexpr U kMaxSamRows = 70 * 70;

}

struct VisionEncoder::Impl {
    Runtime& runtime;
    const Model& model;
    DeviceSpan rgb, x, norm, packed, fused, attn, merged, wide, sam, concat;
    DeviceSpan global, local, sam_pos, clip_pos, im2col;
    std::array<std::array<DeviceSpan, 2>, 12> local_rel{};
    std::uint64_t p0_output_begin;
    const std::uint64_t p3_output_begin;
    std::vector<Half> pixels;
    Event last;
    bool positions_ready = false;

    Impl(Runtime& rt, const Model& weights)
        : runtime(rt), model(weights), p3_output_begin(LlmEngine::p3_workspace_end(weights)),
          pixels(std::size_t{kGlobalImageSize} * kGlobalImageSize * 3) {
        auto offset = model.pool_weight_bytes(PoolId::P0);
        auto alloc = [&](std::uint64_t elements) {
            const DeviceSpan result{0, offset, elements * sizeof(Half)};
            offset = *align_up(offset + result.byte_size, kTensorAlignment);
            return result;
        };
        rgb = alloc(pixels.size());
        x = alloc(kMaxSamRows * 768);
        norm = alloc(kMaxSamRows * 768);
        packed = alloc(kMaxSamRows * 768);
        fused = alloc(kMaxSamRows * 3 * 768);
        attn = alloc(kMaxSamRows * 768);
        merged = alloc(kMaxSamRows * 768);
        wide = alloc(kMaxSamRows * 3072);
        sam = alloc(256 * 1024);
        concat = alloc(256 * 2048);
        global = alloc(256 * kHidden);
        local = alloc(16 * 100 * kHidden);
        sam_pos = alloc(40 * 40 * 768);
        clip_pos = alloc(101 * 1024);
        for (const U layer : kSamGlobalLayers) {
            for (auto& axis : local_rel[layer]) {
                axis = alloc(79 * 64);
            }
        }
        p0_output_begin = offset;
        const auto p3 = static_cast<U>(PoolId::P3);
        const auto p3_bytes = runtime.pool(p3).byte_size;
        const auto im2col_floor = model.is_v2() ? p3_output_begin : model.pool_weight_bytes(PoolId::P3);
        if (p3_bytes < im2col_floor + kIm2colBytes) {
            throw std::runtime_error("P3 does not fit the vision im2col workspace");
        }
        im2col = {p3, p3_bytes - kIm2colBytes, kIm2colBytes};
        const auto p0_reserved = model.is_v2() ? kV2P0VisionOutReserve
            : std::uint64_t{LlmEngine::kPhysicalSlots} * kHidden * sizeof(Half);
        if (runtime.pool(0).byte_size < p0_reserved || offset > runtime.pool(0).byte_size - p0_reserved) {
            throw std::runtime_error("P0 does not fit the vision workspace");
        }
    }

    std::span<const Event> wait() const {
        return {&last, last ? 1U : 0U};
    }

    void op(KernelId id, U elements, std::initializer_list<Runtime::KernelArg> args) {
        last = runtime.launch_kernel(id, 64, (elements + 63) / 64, wait(), args);
    }

    void residual(DeviceSpan x, DeviceSpan add, U elements) {
        op(KernelId::residual_add_f16, elements, {x, add, x, elements});
    }

    void gemm(DeviceSpan from, DeviceSpan weights, DeviceSpan bias, DeviceSpan to,
              U rows, U out, U in) {
        last = bias.byte_size ? kernels::xmx_gemm_bias_f16(runtime, from, weights, bias, to, rows, out, in, wait())
                             : kernels::xmx_gemm_f16(runtime, from, weights, to, rows, out, in, wait());
    }

    void linear(DeviceSpan from, const std::string& name, DeviceSpan to, U rows, U out, U in) {
        gemm(from, model.tensor(name + ".weight"), model.tensor(name + ".bias"), to, rows, out, in);
    }

    void normalize(DeviceSpan from, const std::string& name, DeviceSpan to, U rows, U width, float eps) {
        last = kernels::norm_rows(runtime, from, model.tensor(name + ".weight"), model.tensor(name + ".bias"),
                                  to, rows, width, 0, eps, wait());
    }

    void convolution(DeviceSpan from, const std::string& name, DeviceSpan to, U side,
                     U in, U out, U size, U stride, U pad, bool bias = false) {
        const U out_side = (side + 2 * pad - size) / stride + 1;
        const U rows = out_side * out_side;
        const U width = in * size * size;
        if (size != 1) {
            const auto bytes = std::uint64_t{rows} * width * sizeof(Half);
            if (bytes > im2col.byte_size) {
                throw std::runtime_error("vision convolution exceeds the im2col workspace");
            }
            const auto expanded = slice(im2col, 0, bytes);
            const U elements = size == 3 ? rows * in : rows * width / 4;
            op(KernelId::im2col_f16, elements, {from, expanded, side, out_side, in, size, stride, pad});
            from = expanded;
        }
        gemm(from, model.tensor(name + ".weight"), bias ? model.tensor(name + ".bias") : DeviceSpan{},
             to, rows, out, width);
    }

    void spatial_positions(DeviceSpan source, DeviceSpan target, U in, U out, U width, U prefix_rows) {
        std::vector<Half> input(source.byte_size / sizeof(Half));
        std::vector<Half> output(target.byte_size / sizeof(Half));
        runtime.download_staged(source, std::as_writable_bytes(std::span{input})).wait();
        const auto taps = filters(in, out);
        const U prefix = width * prefix_rows;
        std::copy_n(input.begin(), prefix, output.begin());
        std::vector<float> horizontal(std::size_t{in} * out * width);
        for (U y = 0; y < in; ++y) {
            for (U x = 0; x < out; ++x) {
                const auto& tap = taps[x];
                auto* row = horizontal.data() + (y * out + x) * width;
                for (U j = 0; j < tap.weights.size(); ++j) {
                    const auto* src = input.data() + prefix + (y * in + tap.first + j) * width;
                    for (U c = 0; c < width; ++c) {
                        row[c] += static_cast<float>(tap.weights[j]) * static_cast<float>(src[c]);
                    }
                }
            }
        }
        for (U y = 0; y < out; ++y) {
            const auto& tap = taps[y];
            for (U x = 0; x < out; ++x) {
                for (U c = 0; c < width; ++c) {
                    float sum = 0;
                    for (U j = 0; j < tap.weights.size(); ++j) {
                        sum += static_cast<float>(tap.weights[j]) *
                               horizontal[((tap.first + j) * out + x) * width + c];
                    }
                    output[prefix + (y * out + x) * width + c] = static_cast<Half>(sum);
                }
            }
        }
        runtime.upload_staged(target, std::as_bytes(std::span{output})).wait();
    }

    void prepare_positions() {
        if (positions_ready) {
            return;
        }
        spatial_positions(model.tensor("model.sam_model.pos_embed"), sam_pos, 64, 40, 768, 0);
        spatial_positions(model.tensor("model.vision_model.embeddings.position_embedding.weight"),
                          clip_pos, 16, 10, 1024, 1);
        for (const U layer : kSamGlobalLayers) {
            for (U axis = 0; axis < 2; ++axis) {
                const auto source = model.tensor("model.sam_model.blocks." + std::to_string(layer) +
                                                 (axis == 0 ? ".attn.rel_pos_h" : ".attn.rel_pos_w"));
                std::array<Half, 127 * 64> input{};
                std::array<Half, 79 * 64> output{};
                runtime.download_staged(source, std::as_writable_bytes(std::span{input})).wait();
                for (U j = 0; j < 79; ++j) {
                    const float p = std::max(0.0f, (j + 0.5f) * (127.0f / 79.0f) - 0.5f);
                    const U a = static_cast<U>(p);
                    const float f = p - a;
                    for (U c = 0; c < 64; ++c) {
                        output[j * 64 + c] = static_cast<Half>((1 - f) * input[a * 64 + c] +
                                                              f * input[std::min(a + 1, 126U) * 64 + c]);
                    }
                }
                runtime.upload_staged(local_rel[layer][axis], std::as_bytes(std::span{output})).wait();
            }
        }
        positions_ready = true;
    }

    void transformer(U side, bool clip) {
        const U heads = clip ? 16 : 12;
        const U width = heads * 64;
        const U rows = side * side + static_cast<U>(clip);
        const U intermediate = width * 4;
        const auto root = clip ? "model.vision_model.transformer.layers." : "model.sam_model.blocks.";
        const auto attention = clip ? ".self_attn." : ".attn.";
        const float eps = clip ? 1e-5f : 1e-6f;
        for (U i = 0; i < (clip ? 24U : 12U); ++i) {
            const std::string layer = root + std::to_string(i);
            const bool windows = !clip && std::ranges::find(kSamGlobalLayers, i) == kSamGlobalLayers.end();
            const U across = (side + kWindow - 1) / kWindow;
            const U batches = windows ? across * across : 1;
            const U tokens = windows ? kWindowTokens : rows;
            const U attn_rows = batches * tokens;
            normalize(x, layer + (clip ? ".layer_norm1" : ".norm1"), norm, rows, width, eps);
            if (windows) {
                op(KernelId::sam_pack_windows, attn_rows * width, {norm, packed, 1U, side, side, width});
            }
            linear(windows ? packed : norm, layer + attention + (clip ? "qkv_proj" : "qkv"),
                   wide, attn_rows, 3 * width, width);
            const auto plane = std::uint64_t{attn_rows} * width * sizeof(Half);
            const auto q = slice(fused, 0, plane), k = slice(fused, plane, plane), v = slice(fused, 2 * plane, plane);
            op(KernelId::vision_pack_qkv, attn_rows * width, {wide, q, k, v, batches, tokens, heads});
            if (clip) {
                last = kernels::clip_flash_attn(runtime, q, k, v, attn, batches, tokens, wait());
            } else {
                const bool interpolated = !windows && side == 40;
                const auto rh = interpolated ? local_rel[i][0] : model.tensor(layer + ".attn.rel_pos_h");
                const auto rw = interpolated ? local_rel[i][1] : model.tensor(layer + ".attn.rel_pos_w");
                const U axis = windows ? kWindow : side;
                last = kernels::sam_global_flash_attn(runtime, q, k, v, rh, rw, attn, batches, axis, axis, wait());
            }
            op(KernelId::vision_merge_heads, attn_rows * width, {attn, merged, batches, tokens, heads});
            linear(merged, layer + attention + (clip ? "out_proj" : "proj"), packed, attn_rows, width, width);
            if (windows) {
                op(KernelId::sam_unpad_windows, rows * width, {packed, norm, 1U, side, side, width});
            }
            residual(x, windows ? norm : packed, rows * width);
            normalize(x, layer + (clip ? ".layer_norm2" : ".norm2"), norm, rows, width, eps);
            linear(norm, layer + (clip ? ".mlp.fc1" : ".mlp.lin1"), wide, rows, intermediate, width);
            op(clip ? KernelId::quickgelu_f16 : KernelId::gelu_f16, rows * intermediate,
               {wide, wide, rows * intermediate});
            linear(wide, layer + (clip ? ".mlp.fc2" : ".mlp.lin2"), norm, rows, width, intermediate);
            residual(x, norm, rows * width);
        }
    }

    void normalize_pixels(const std::uint8_t* image, std::size_t stride, U size,
                          U width, U height, U left = 0, U top = 0) {
        static const auto normalized = [] {
            std::array<Half, 256> values{};
            for (U i = 0; i < values.size(); ++i) {
                values[i] = static_cast<Half>((static_cast<float>(i) / 255.0f - 0.5f) / 0.5f);
            }
            return values;
        }();
        const auto lookup = [](std::uint8_t p) { return normalized[p]; };
        const auto row_bytes = std::size_t{size} * 3;
        const auto valid_bytes = std::size_t{width} * 3;
        auto* dst = pixels.data();
        if (width == size && height == size && stride == row_bytes) {
            std::transform(image, image + size * row_bytes, dst, lookup);
            return;
        }
        dst = std::fill_n(dst, top * row_bytes, normalized[kPadRgb]);
        for (U y = 0; y < height; ++y) {
            dst = std::fill_n(dst, left * 3, normalized[kPadRgb]);
            const auto* row = image + y * stride;
            dst = std::transform(row, row + valid_bytes, dst, lookup);
            dst = std::fill_n(dst, row_bytes - valid_bytes - left * 3, normalized[kPadRgb]);
        }
        std::fill_n(dst, (size - top - height) * row_bytes, normalized[kPadRgb]);
    }

    void encode_view(U size, DeviceSpan output, std::span<const Event> incoming) {
        const auto bytes = std::as_bytes(std::span{pixels}.first(std::size_t{size} * size * 3));
        last = runtime.upload_staged(slice(rgb, 0, bytes.size()), bytes, last ? wait() : incoming);
        U side = size / 16;
        convolution(rgb, "model.sam_model.patch_embed.proj", x, size, 3, 768, 16, 16, 0, true);
        const DeviceSpan pos = side == 64 ? model.tensor("model.sam_model.pos_embed") : sam_pos;
        const U patch_elements = side * side * 768;
        residual(x, pos, patch_elements);
        transformer(side, false);
        convolution(x, "model.sam_model.neck.0", norm, side, 768, 256, 1, 1, 0);
        normalize(norm, "model.sam_model.neck.1", x, side * side, 256, 1e-6f);
        convolution(x, "model.sam_model.neck.2", norm, side, 256, 256, 3, 1, 1);
        normalize(norm, "model.sam_model.neck.3", x, side * side, 256, 1e-6f);
        convolution(x, "model.sam_model.net_2", norm, side, 256, 512, 3, 2, 1);
        side /= 2;
        convolution(norm, "model.sam_model.net_3", sam, side, 512, 1024, 3, 2, 1);
        side /= 2;
        const U spatial = side * side;
        op(KernelId::clip_embed_tokens, (spatial + 1) * 1024,
           {sam, model.tensor("model.vision_model.embeddings.class_embedding"),
            side == 16 ? model.tensor("model.vision_model.embeddings.position_embedding.weight") : clip_pos,
            norm, 1U, spatial});
        normalize(norm, "model.vision_model.pre_layrnorm", x, spatial + 1, 1024, 1e-5f);
        transformer(side, true);
        op(KernelId::vision_concat_clip_sam, spatial * 2048, {x, sam, concat, 1U, spatial});
        linear(concat, "model.projector.layers", output, spatial, kHidden, 2048);
    }
};

VisionEncoder::VisionEncoder(Runtime& runtime, const Model& model)
    : impl_(std::make_unique<Impl>(runtime, model)) {}

VisionEncoder::~VisionEncoder() = default;

std::uint32_t VisionEncoder::max_token_count(U document_pages) const {
    U count = kGlobalTokens;
    if (document_pages == 1) {
        for (const auto& [cols, rows] : impl_->model.preprocess_candidates())
            count = std::max(count, kGlobalTokens + kLocalGridSide * rows * (kLocalGridSide * cols + 1));
    }
    return count;
}

std::uint64_t VisionEncoder::transient_host_bytes(U document_pages, bool golden) const {
    constexpr auto rgb = std::uint64_t{3};
    constexpr auto input = engine::kRasterRoundedSide;
    const auto resize_bytes = [&](U width, U height) {
        const auto size = std::max(width, height);
        const auto taps = 2 * (4 * (static_cast<std::uint64_t>(input) + size) + size);
        return rgb * width * input + size * (sizeof(Filter) + sizeof(std::size_t)) +
               taps * (sizeof(double) + sizeof(int)) + rgb * width * sizeof(int);
    };
    const auto canvas = rgb * kGlobalImageSize * kGlobalImageSize;
    auto bytes = canvas + std::max(resize_bytes(kGlobalImageSize, kGlobalImageSize),
                                  golden ? std::uint64_t{max_token_count(document_pages)} * kHidden * sizeof(Half) : 0);
    if (document_pages == 1) {
        for (const auto& [cols, rows] : impl_->model.preprocess_candidates()) {
            const auto width = cols * kLocalImageSize;
            const auto height = rows * kLocalImageSize;
            const auto tiles = rgb * width * height;
            bytes = std::max(bytes, tiles + std::max(resize_bytes(width, height), golden ? tiles : 0));
        }
        constexpr auto positions = (64 * 64 + 40 * 40) * 768ULL * sizeof(Half) +
                                   64 * 40 * 768ULL * sizeof(float);
        bytes = std::max<std::uint64_t>(bytes, positions + resize_bytes(40, 40));
    }
    return bytes;
}

std::uint32_t VisionEncoder::token_count(const PageRgb8& page, U document_page_count) const {
    if (!page.width || !page.height || page.row_bytes < std::uint64_t{page.width} * 3 ||
        page.pixels.size() < std::uint64_t{page.row_bytes} * page.height || !document_page_count ||
        page.page_index >= document_page_count) {
        throw std::invalid_argument("invalid RGB8 page");
    }
    const auto [cols, rows] = grid(impl_->model, page, document_page_count);
    return kGlobalTokens + kLocalGridSide * rows * (kLocalGridSide * cols + 1);
}

VisionOutput VisionEncoder::encode(const PageRgb8& page, U document_page_count, DeviceSpan output,
                                   std::span<const Event> wait) try {
    auto& s = *impl_;
    const U count = token_count(page, document_page_count);
    const auto [cols, rows] = grid(s.model, page, document_page_count);
    const auto bytes = std::uint64_t{count} * kHidden * sizeof(Half);
    const auto p0 = static_cast<U>(PoolId::P0);
    const auto p3 = static_cast<U>(PoolId::P3);
    if (output.pool != p0 && output.pool != p3) {
        throw std::invalid_argument("vision output must use a free region in P0 or P3");
    }
    const auto begin = output.pool == p0 ? s.p0_output_begin : s.p3_output_begin;
    const auto end = output.pool == p0 ? s.runtime.pool(p0).byte_size : s.im2col.byte_offset;
    if (output.byte_offset < begin || output.byte_offset > end || output.byte_offset % alignof(Half) != 0 ||
        output.byte_size < bytes || output.byte_size > end - output.byte_offset) {
        throw std::invalid_argument("vision output cannot hold the page embeddings within a free region");
    }
    output.byte_size = bytes;
    const auto golden = engine::vision_golden(s.runtime);
    std::string prefix;
    if (golden) {
        prefix = "page_" + std::string(page.page_index < 10 ? "0" : "") + std::to_string(page.page_index);
    }
    constexpr U side = kGlobalImageSize;
    constexpr U tile = kLocalImageSize;
    if (cols) {
        s.prepare_positions();
        const std::size_t tile_row = std::size_t{tile} * 3, stride = tile_row * cols;
        const std::size_t tile_bytes = tile_row * tile;
        std::vector<std::uint8_t> canvas(tile_bytes * cols * rows);
        resize_rgb(page, tile * cols, tile * rows, canvas.data(), stride);
        std::vector<std::uint8_t> crops(golden ? canvas.size() : 0);
        for (U i = 0; i < cols * rows; ++i) {
            const auto* crop = canvas.data() + (i / cols * tile) * stride + i % cols * tile_row;
            if (golden) {
                for (U y = 0; y < tile; ++y) {
                    std::copy_n(crop + y * stride, tile_row, crops.data() + i * tile_bytes + y * tile_row);
                }
            }
            constexpr auto feature_bytes = std::uint64_t{kLocalGridSide} * kLocalGridSide * kHidden * sizeof(Half);
            s.normalize_pixels(crop, stride, tile, tile, tile);
            s.encode_view(tile, slice(s.local, i * feature_bytes, feature_bytes), wait);
        }
        if (golden) {
            (*golden)(prefix + "_local_rgb8", "u8", std::array<U, 4>{cols * rows, tile, tile, 3},
                      std::as_bytes(std::span{crops}));
        }
    }

    const auto width = page.width >= page.height ? side :
        static_cast<U>(std::nearbyint(double(page.width) / page.height * side));
    const auto height = page.height >= page.width ? side :
        static_cast<U>(std::nearbyint(double(page.height) / page.width * side));
    if (!width || !height) {
        throw std::invalid_argument("image aspect ratio cannot fit the global canvas");
    }
    const auto left = static_cast<U>(std::nearbyint((side - width) * 0.5));
    const auto top = static_cast<U>(std::nearbyint((side - height) * 0.5));
    const std::size_t image_stride = std::size_t{golden ? side : width} * 3;
    std::vector<std::uint8_t> canvas(image_stride * (golden ? side : height), kPadRgb);
    auto* image = canvas.data() + (golden ? top * image_stride + left * 3 : 0);
    resize_rgb(page, width, height, image, image_stride);
    if (golden) {
        (*golden)(prefix + "_global_rgb8", "u8", std::array<U, 3>{side, side, 3},
                  std::as_bytes(std::span{canvas}));
    }
    s.normalize_pixels(image, image_stride, side, width, height, left, top);
    s.encode_view(side, s.global, wait);
    s.last = s.runtime.launch_kernel(KernelId::vision_assemble_features, 64, (count * kHidden + 63) / 64, s.wait(),
        std::array<Runtime::KernelArg, 8>{s.global, s.local, s.model.tensor("model.image_newline"),
            s.model.tensor("model.view_seperator"), output, cols, rows, kHidden}, true);
    if (golden) {
        std::vector<Half> features(std::size_t{count} * kHidden);
        s.runtime.download_staged(output, std::as_writable_bytes(std::span{features}), s.wait()).wait();
        (*golden)(prefix + "_visual_embedding", "f16", std::array<U, 2>{count, kHidden},
                  std::as_bytes(std::span{features}));
    }
    return {output, count, std::move(s.last)};
} catch (...) {
    impl_->last = {};
    throw;
}

}
