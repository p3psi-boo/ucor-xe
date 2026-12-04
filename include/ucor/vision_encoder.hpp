#pragma once

#include "ucor/ocl_runtime.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ucor {

class Model;
struct PageRgb8;

struct VisionOutput {
    DeviceSpan embeddings;
    std::uint32_t token_count;
    Event ready;
};

class VisionEncoder {
public:
    static constexpr std::uint32_t kMaxBatchViews = 8;
    static constexpr std::uint32_t kGlobalImageSize = 1024;
    static constexpr std::uint32_t kLocalImageSize = 640;
    static constexpr std::uint64_t kIm2colBytes =
        std::uint64_t{kGlobalImageSize / 16} * (kGlobalImageSize / 16) * 256 * 9 * 2;
    static constexpr std::uint8_t kPadRgb = 127;
    static constexpr std::uint32_t kGlobalGridSide = 16;
    static constexpr std::uint32_t kLocalGridSide = 10;
    static constexpr std::uint32_t kGlobalTokens = kGlobalGridSide * (kGlobalGridSide + 1) + 1;
    static constexpr std::array<std::uint32_t, 4> kSamGlobalLayers{2, 5, 8, 11};

    VisionEncoder(Runtime& runtime, const Model& model);
    ~VisionEncoder();

    void set_command_buffer_enabled(bool enabled) noexcept;
    bool command_buffer_enabled() const noexcept;
    std::uint32_t max_token_count(std::uint32_t document_page_count) const;
    std::uint64_t transient_host_bytes(std::uint32_t document_page_count, bool golden) const;
    std::uint32_t token_count(const PageRgb8& page, std::uint32_t document_page_count) const;
    VisionOutput encode(const PageRgb8& page, std::uint32_t document_page_count, DeviceSpan output,
                        std::span<const Event> wait = {});

    std::vector<VisionOutput> encode_batch(std::span<const PageRgb8> pages, std::uint32_t document_page_count,
                                           std::span<const DeviceSpan> outputs, std::span<const Event> wait = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
