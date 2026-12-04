#pragma once

#include "ucor/ocl_runtime.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string_view>
#include <vector>

namespace ucor {

class Model;
struct VisionOutput;

struct WindowState {
    std::uint64_t document_id = 0;
    std::uint32_t page_base = 0;
    std::uint32_t next_page = 0;
    std::optional<std::uint32_t> lookahead_page;
    std::vector<std::uint32_t> block_map;
    std::vector<std::int32_t> prompt_ids;
    std::vector<std::int32_t> output_ids;
    std::vector<std::uint32_t> prefill_page_counts;
    std::uint32_t decode_page = 0;
    std::uint32_t decode_token = 0;
    std::uint32_t marker_count = 0;
    std::uint32_t prompt_pages = 0;
    std::uint32_t token_count = 0;
};

enum class NumericBackend : std::uint8_t { W4A16 = 0, W4A8 = 1 };

struct Draft {
    std::array<std::int32_t, 8> ids{};
    std::uint32_t count = 0;
};

struct VerifyResult {
    std::array<std::int32_t, 8> ids{};
    std::uint32_t emitted = 0;
    std::uint32_t accepted = 0;
    bool finished = false;
    bool truncated = false;
    std::uint32_t draft_accepted = 0;
};

struct SwappedSlotData {
    std::vector<std::byte> k8;
    std::vector<std::byte> kscale;
    std::vector<std::byte> v8;
    std::vector<std::byte> vscale;
    std::vector<std::byte> index_k;
    std::vector<std::byte> kbar;
    std::uint32_t block_count = 0;
    std::uint32_t tok_pos = 0;
    std::uint32_t output_count = 0;
    std::uint32_t marker_count = 0;
    std::uint32_t decode_page = 0;
    std::uint32_t decode_token = 0;
    std::int32_t next_id = -1;
};

struct BatchSlotState {
    std::uint64_t document_id = 0;
    std::uint32_t page_id = 0;
    std::uint32_t slot_id = 0;
    std::uint32_t generation = 0;
    std::uint32_t tok_pos = 0;
    std::uint32_t output_count = 0;
    std::uint32_t marker_count = 0;
    std::uint32_t decode_page = 0;
    std::uint32_t decode_token = 0;
    std::uint32_t prompt_page_count = 1;
    std::uint32_t max_output_tokens = 4096;
    std::int32_t next_id = -1;
    std::uint32_t kv_slots = kV2KvSlots;
    bool started = false;
    bool finished = false;
    bool truncated = false;
    bool swapped_out = false;
    bool ignore_eos = false;
    std::vector<std::uint32_t> physical_blocks;
    std::array<std::uint32_t, kV3KvBlocks / 32> image_block_mask{};
    std::vector<std::uint32_t> block_page_id;
    std::vector<std::int32_t> generated_tokens;
    std::unique_ptr<SwappedSlotData> swapped;

    void finish_if_done() noexcept;
};

struct PrefillSlotRequest {
    BatchSlotState* slot = nullptr;
    std::span<const std::int32_t> token_ids;
    std::span<const std::uint32_t> rope_tok;
    std::span<const std::uint32_t> rope_page;
    DeviceSpan vision_tokens{};
    std::uint32_t image_token_offset = 0;
    std::uint32_t image_token_count = 0;
};

struct PrefillCursor {
    PrefillSlotRequest request;
    std::uint32_t offset = 0;
    bool initialized = false;
    bool done() const noexcept { return offset >= request.token_ids.size(); }
};

using GoldenSink = std::function<void(std::string_view name, std::string_view dtype,
                                      std::span<const std::uint32_t> shape,
                                      std::span<const std::byte> bytes)>;

class LlmEngine {
public:
    static constexpr std::uint32_t kLayers = 12;
    static constexpr std::uint32_t kHeads = 10;
    static constexpr std::uint32_t kHeadDim = 128;
    static constexpr std::uint32_t kHiddenSize = kHeads * kHeadDim;
    static constexpr std::uint32_t kBlockSize = 32;
    static constexpr std::uint32_t kPhysicalSlots = 16384;
    static constexpr std::uint32_t kPhysicalBlocks = kPhysicalSlots / kBlockSize;
    static constexpr std::uint32_t kLocalTokens = 128;
    static constexpr std::uint32_t kEntmaxBlocks = 16;
    static constexpr std::uint32_t kRoutedBlocks = 12;
    static constexpr std::uint32_t kDenseIntermediateSize = 6848;
    static constexpr std::uint32_t kExpertIntermediateSize = 896;
    static constexpr std::uint32_t kSharedIntermediateSize = 2 * kExpertIntermediateSize;
    static constexpr std::uint32_t kRoutedExperts = 64;
    static constexpr std::uint32_t kExpertsPerToken = 6;
    static constexpr std::uint32_t kVocabSize = 129280;
    static constexpr std::uint32_t kMainKvRowBytes = kHiddenSize * 2;
    static constexpr std::uint32_t kIndexKvRowBytes = kHeadDim * 4;
    static constexpr std::uint64_t kMainKvPlaneBytes =
        std::uint64_t{kLayers} * kPhysicalSlots * kMainKvRowBytes;
    static constexpr std::uint64_t kIndexKPlaneBytes =
        std::uint64_t{kLayers} * kPhysicalSlots * kIndexKvRowBytes;
    static constexpr std::uint64_t kKBarPlaneBytes =
        std::uint64_t{kLayers} * kPhysicalBlocks * kIndexKvRowBytes;

    static std::uint64_t p3_workspace_end(const Model& model);

    LlmEngine(Runtime& runtime, const Model& model);
    ~LlmEngine();

    std::int32_t prefill(WindowState& window, std::span<const std::int32_t> prompt_ids,
                         std::span<const VisionOutput> vision, std::uint32_t max_new_tokens,
                         std::stop_token stop, const WindowState* previous = nullptr,
                         const std::function<void()>& encode_lookahead = {});
    std::int32_t decode(WindowState& window, std::int32_t token, std::stop_token stop);
    void release(WindowState& window);
    void set_golden_sink(GoldenSink sink);

    void set_numeric_backend(NumericBackend backend);
    NumericBackend numeric_backend() const noexcept;
    void set_command_buffer_enabled(bool enabled) noexcept;
    bool command_buffer_enabled() const noexcept;
    std::uint64_t slot_host_eviction_bytes(std::uint32_t max_tokens) const noexcept;
    std::uint32_t free_kv_blocks() const noexcept;
    std::uint32_t total_kv_blocks() const noexcept;
    std::uint32_t max_batch_slots() const noexcept;
    std::uint32_t max_kv_slots() const noexcept;
    bool is_v3() const noexcept;

    BatchSlotState allocate_batch_slot(std::uint64_t document_id, std::uint32_t page_id,
                                       std::uint32_t max_output_tokens = 4096);
    void release_batch_slot(BatchSlotState& slot);
    void evict_slot_to_host(BatchSlotState& slot);
    void restore_slot_from_host(BatchSlotState& slot);
    void prefill_batch_slot(BatchSlotState& slot, std::span<const std::int32_t> token_ids,
                            std::span<const std::uint32_t> rope_tok,
                            std::span<const std::uint32_t> rope_page, DeviceSpan vision_tokens,
                            std::uint32_t image_token_offset, std::uint32_t image_token_count,
                            std::stop_token stop = {});
    void prefill_batch_slots(std::span<const PrefillSlotRequest> requests, std::stop_token stop = {});
    void prefill_batch_step(std::span<PrefillCursor> cursors, std::uint32_t max_rows, std::stop_token stop = {});
    void decode_batch(std::span<BatchSlotState*> active, std::stop_token stop = {});
    std::optional<std::int32_t> decode_solo_with_penalties(BatchSlotState& slot,
                                                          std::span<const std::int32_t> banned_tokens,
                                                          std::stop_token stop);
    void verify_tokens(std::span<BatchSlotState*> active, std::span<const Draft> drafts,
                       std::span<VerifyResult> out, std::stop_token stop = {});
    void verify_after_next(std::span<BatchSlotState*> active, std::span<const Draft> suffixes,
                           std::span<VerifyResult> out, std::stop_token stop = {});
    DeviceSpan vision_batch_slot_span(std::uint32_t slot_index, std::size_t bytes) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
