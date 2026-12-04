#include "ucor/llm_engine.hpp"

#include "ucor/kernels.hpp"
#include "ucor/tokenizer.hpp"
#include "ucor/uocr_loader.hpp"
#include "ucor/vision_encoder.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ucor {

namespace engine {

std::shared_ptr<const GoldenSink> vision_golden(Runtime& runtime, std::shared_ptr<const GoldenSink>* sink) {
    static std::mutex mutex;
    static std::map<const Runtime*, std::shared_ptr<const GoldenSink>> sinks;
    const std::lock_guard lock(mutex);
    if (sink && *sink) {
        sinks[&runtime] = *sink;
    } else if (sink) {
        sinks.erase(&runtime);
    }
    const auto it = sinks.find(&runtime);
    return it == sinks.end() ? nullptr : it->second;
}

}

namespace {

using U = std::uint32_t;
using I = std::int32_t;
using E = LlmEngine;
constexpr U kMaxPrefillRows = 768;
constexpr U kHeadTile = 32;
static_assert(E::kVocabSize % kHeadTile == 0 && E::kHiddenSize % 64 == 0 &&
              E::kExpertIntermediateSize % 128 == 0 && E::kDenseIntermediateSize % 64 == 0);
constexpr U kMaskWords = E::kPhysicalBlocks / 32;
constexpr U kJobs = kMaxPrefillRows * E::kExpertsPerToken;
constexpr U kMoeTileRows = 16;
constexpr U kIdentityRows = std::max(kMaxPrefillRows, E::kPhysicalBlocks);
constexpr U kSpliceRows = E::kLocalTokens + E::kBlockSize + VisionEncoder::kGlobalTokens + 1;
constexpr U kNoPage = UINT32_MAX;
constexpr U kNoBlock = UINT32_MAX;
constexpr U kBatchSlots = 16;
constexpr U kInt8AttentionSplits = 4;

constexpr bool use_int8_attention_splitk(U rows) {
    return rows <= kBatchSlots;
}
constexpr std::array kHostPlaneBlockBytes{
    E::kBlockSize * E::kHiddenSize,
    E::kBlockSize * kV2ScaleCols * 2,
    E::kBlockSize * E::kHiddenSize,
    E::kBlockSize * kV2ScaleCols * 2,
    E::kBlockSize * E::kHeadDim * 2,
    E::kIndexKvRowBytes
};
constexpr U kV2MaskWords = kV2KvBlocks / 32;
constexpr auto kGlobalVisionBytes = std::uint64_t{VisionEncoder::kGlobalTokens} * E::kMainKvRowBytes;
constexpr std::size_t kEmbedStagingBytes = kMaxPrefillRows * E::kMainKvRowBytes;
static_assert(kV2K8End - kV2K8Off == std::uint64_t{E::kLayers} * kV2KvSlots * E::kHiddenSize &&
              kV2V8End - kV2V8Off == kV2K8End - kV2K8Off &&
              kV2KScaleEnd - kV2KScaleOff == std::uint64_t{E::kLayers} * kV2KvSlots * kV2ScaleCols * 2 &&
              kV2VScaleEnd - kV2VScaleOff == kV2KScaleEnd - kV2KScaleOff &&
              kV2IndexKEnd - kV2IndexKOff == std::uint64_t{E::kLayers} * kV2KvSlots * E::kHeadDim * 2 &&
              kV2KBarEnd - kV2KBarOff == std::uint64_t{E::kLayers} * kV2KvBlocks * E::kIndexKvRowBytes);
static_assert(kV2P0VisionOutReserve >= kBatchSlots * kGlobalVisionBytes);
using SpliceSlots = std::array<U, kSpliceRows>;
using DecodeIds = std::array<I, kBatchSlots>;

U next_workspace_gen() {
    static std::atomic<U> last{0};
    U gen = last.load(std::memory_order_relaxed);
    do {
        if (gen == UINT32_MAX) {
            throw std::overflow_error("LLM workspace generation exhausted");
        }
    } while (!last.compare_exchange_weak(gen, gen + 1, std::memory_order_relaxed));
    return gen + 1;
}

constexpr U ceil_div(U n, U d) {
    return (n + d - 1) / d;
}

DeviceSpan subspan(DeviceSpan s, std::uint64_t offset, std::uint64_t bytes) {
    return {s.pool, s.byte_offset + offset, bytes};
}

U physical_slot(const WindowState& window, U logical) {
    return window.block_map[logical / E::kBlockSize] * E::kBlockSize + logical % E::kBlockSize;
}

struct ImageRun {
    U marker;
    U end;
};

ImageRun image_run(std::span<const I> ids, U ordinal) {
    for (U i = 0; i < ids.size(); ++i) {
        if (ids[i] == Tokenizer::kPageId && ordinal-- == 0) {
            U end = i + 1;
            while (end < ids.size() && ids[end] == Tokenizer::kImageId) {
                ++end;
            }
            return {i, end};
        }
    }
    return {static_cast<U>(ids.size()), static_cast<U>(ids.size())};
}

struct Splice {
    U marker = 0;
    U image_tail = 0;
    U image_end = 0;
    U lookahead_start = 0;
    U lookahead_count = 0;
    U text_start = 0;
    U text_count = 0;

    U prefix() const { return 1 + image_end - image_tail; }
};

std::optional<Splice> plan_splice(const WindowState& window, std::span<const I> prompt,
                                  const WindowState* previous, U max_new_tokens) {
    if (!previous || previous->document_id != window.document_id ||
        previous->next_page != window.page_base || previous->page_base >= window.page_base ||
        previous->prompt_ids.empty() || previous->block_map.empty() ||
        previous->token_count < previous->output_ids.size()) {
        return std::nullopt;
    }
    const auto tail_marker = std::find(previous->output_ids.rbegin(), previous->output_ids.rend(), Tokenizer::kPageId);
    const U retained = previous->prompt_ids.front() == Tokenizer::kPageId;
    if (!retained && tail_marker == previous->output_ids.rend()) {
        return std::nullopt;
    }
    const U text_count = std::min<U>(E::kLocalTokens, tail_marker - previous->output_ids.rbegin());
    if ((text_count && text_count + 2 >= max_new_tokens) ||
        std::ranges::any_of(std::span{previous->output_ids}.last(text_count), [](I id) {
            return id == Tokenizer::kImageId || id == Tokenizer::kBosId || id == Tokenizer::kEosId;
        })) {
        return std::nullopt;
    }

    const U owned = previous->next_page - previous->page_base;
    const auto old = image_run(previous->prompt_ids, retained + owned - 1);
    const U aligned = old.end - old.end % E::kBlockSize;
    if (aligned < E::kLocalTokens || aligned - E::kLocalTokens <= old.marker) {
        return std::nullopt;
    }
    Splice plan{old.marker, aligned - E::kLocalTokens, old.end, 0, 0,
                previous->token_count - text_count, text_count};
    if (previous->lookahead_page == window.page_base) {
        const auto src = image_run(previous->prompt_ids, retained + owned);
        const auto dst = image_run(prompt, 0);
        const U count = src.end - src.marker;
        if (count <= 1 || count > VisionEncoder::kGlobalTokens + 1 || count != dst.end - dst.marker ||
            !std::ranges::equal(std::span{previous->prompt_ids}.subspan(src.marker, count),
                                prompt.subspan(dst.marker, count))) {
            return std::nullopt;
        }
        plan.lookahead_start = src.marker;
        plan.lookahead_count = count;
    }
    return plan;
}

struct MlpWeights {
    DeviceSpan gate, up, down;
};

struct LayerWeights {
    DeviceSpan norm1, norm2, query, key, value, out, index_query, index_key, query_norm, key_norm, cls;
    MlpWeights dense;
    DeviceSpan gate;
    std::array<MlpWeights, E::kRoutedExperts> experts{};
};

struct BatchMetadata {
    std::array<I, kMaxPrefillRows> ids{};
    std::array<U, kMaxPrefillRows> tok{}, page{}, qpos{}, dst{};
    std::array<U, E::kPhysicalBlocks> map{}, changed{}, lengths{};
    std::array<U, kMaxPrefillRows * kMaskWords> allow{};
};

struct DecodeMetadata {
    std::array<U, 3> coords{};
    U qpos, dst;
    std::array<U, kMaskWords> allow{};
};

static_assert(sizeof(DecodeMetadata) <= offsetof(BatchMetadata, map));

struct ExpertJobs {
    std::array<std::array<U, 2>, 1 + E::kRoutedExperts + (kJobs - E::kRoutedExperts) / kMoeTileRows> tiles;
    std::array<U, E::kRoutedExperts + 1> offsets;
    std::array<U, kJobs> gathered_src_row, slot_remap;
};

struct LlmWorkspace {
    DeviceSpan x, n, q, k, v, attention, projection, small, index_half, index_float, query_float;
    DeviceSpan gate, up, shared, routed, moe_gate, moe_up, gate_logits, experts, probs;
    DeviceSpan metadata, job_metadata, identity, copy_src, copy_dst, logits, result, route_ids, route_bias;
    DeviceSpan head_offset, golden_kbar, attention_partials;
    std::array<std::array<DeviceSpan, 3>, E::kLayers> expert_offsets{};
    std::uint64_t p3_end;

    constexpr explicit LlmWorkspace(std::uint64_t start) : p3_end(start) {
        auto alloc = [&](std::uint64_t bytes) {
            const DeviceSpan s{static_cast<U>(PoolId::P3), p3_end, bytes};
            p3_end = *align_up(p3_end + bytes, kTensorAlignment);
            return s;
        };
        auto half = [&](U rows, U width) { return alloc(std::uint64_t{rows} * width * 2); };
        x = half(kMaxPrefillRows, E::kHiddenSize);
        n = half(kMaxPrefillRows, E::kHiddenSize);
        q = half(kMaxPrefillRows, E::kHiddenSize);
        k = half(kMaxPrefillRows, E::kHiddenSize);
        v = half(kMaxPrefillRows, E::kHiddenSize);
        attention = half(kMaxPrefillRows, E::kHiddenSize);
        projection = half(kMaxPrefillRows, E::kHiddenSize);
        small = half(kMaxPrefillRows, E::kHeadDim);
        index_half = half(kMaxPrefillRows, E::kHeadDim);
        index_float = alloc(kMaxPrefillRows * E::kIndexKvRowBytes);
        query_float = alloc(kMaxPrefillRows * E::kIndexKvRowBytes);
        gate = half(kMaxPrefillRows, E::kDenseIntermediateSize);
        up = half(kMaxPrefillRows, E::kDenseIntermediateSize);
        shared = half(kMaxPrefillRows, E::kHiddenSize);
        routed = half(kJobs, E::kHiddenSize);
        moe_gate = half(kJobs, E::kExpertIntermediateSize);
        moe_up = half(kJobs, E::kExpertIntermediateSize);
        gate_logits = alloc(kMaxPrefillRows * E::kRoutedExperts * sizeof(float));
        experts = alloc(kJobs * sizeof(U));
        probs = alloc(kJobs * sizeof(float));
        metadata = alloc(sizeof(BatchMetadata));
        job_metadata = alloc(sizeof(ExpertJobs));
        identity = alloc(kIdentityRows * sizeof(U));
        copy_src = alloc(sizeof(SpliceSlots));
        copy_dst = alloc(sizeof(SpliceSlots));
        logits = half(1, E::kVocabSize);
        result = alloc(sizeof(I));
        route_ids = alloc(kMaxPrefillRows * E::kRoutedBlocks * sizeof(I));
        route_bias = alloc(kMaxPrefillRows * E::kRoutedBlocks * sizeof(float));
        attention_partials = alloc(kernels::kSrSwaDecodeScratchBytes);
        head_offset = alloc(sizeof(std::uint64_t));
        golden_kbar = alloc(E::kPhysicalBlocks * E::kIndexKvRowBytes);
        for (U i = 1; i < E::kLayers; ++i) {
            for (auto& span : expert_offsets[i]) {
                span = alloc(E::kRoutedExperts * sizeof(std::uint64_t));
            }
        }
    }
};

static_assert(LlmWorkspace(kFp16HeadPoolBytes[3]).p3_end + VisionEncoder::kIm2colBytes <= kPoolCapacities[3]);
static_assert(LlmWorkspace(kW4HeadPoolBytes[3]).p3_end + VisionEncoder::kIm2colBytes <= kPoolCapacities[3]);

struct V2Host {
    std::array<BatchRowMeta, kMaxPrefillRows> rows;
    std::array<std::array<U, kV2MaskWords>, kMaxPrefillRows> allow;
    std::array<std::array<U, kV2KvBlocks>, kBatchSlots> table;
    std::array<U, kV2KvBlocks> kbar_ids;
    std::array<U, kV2KvBlocks> kbar_lens;
    std::array<I, kMaxPrefillRows> result;
};

struct V2Workspace {
    DeviceSpan rows, allow, table, kbar_ids, scores, ids, result, a8, a_scale;
    DeviceSpan kbar_lens, attention_partials, active_experts, active_count;
    std::uint64_t end;

    constexpr explicit V2Workspace(std::uint64_t start) : end(start) {
        auto alloc = [&](std::uint64_t bytes) {
            const DeviceSpan span{3, end, bytes};
            end = *align_up(end + bytes, kTensorAlignment);
            return span;
        };
        rows = alloc(sizeof(V2Host::rows));
        allow = alloc(sizeof(V2Host::allow));
        table = alloc(sizeof(V2Host::table));
        kbar_ids = alloc(sizeof(V2Host::kbar_ids));
        kbar_lens = alloc(sizeof(V2Host::kbar_lens));
        scores = alloc(kMaxPrefillRows * ceil_div(E::kVocabSize, 64) * sizeof(float));
        ids = alloc(kMaxPrefillRows * ceil_div(E::kVocabSize, 64) * sizeof(I));
        result = alloc(sizeof(V2Host::result));
        a8 = alloc(kMaxPrefillRows * std::max(E::kDenseIntermediateSize,
                  E::kExpertsPerToken * E::kExpertIntermediateSize + E::kSharedIntermediateSize));
        a_scale = alloc((kJobs + kMaxPrefillRows) * sizeof(float));
        attention_partials = alloc(kernels::sr_swa_int8_splitk_scratch_bytes(kBatchSlots, kInt8AttentionSplits));
        active_experts = alloc(E::kRoutedExperts * sizeof(U));
        active_count = alloc(sizeof(U));
    }
};

constexpr auto kV2WorkspaceEnd = V2Workspace(LlmWorkspace(kV2P3WorkspaceOff).p3_end).end;
static_assert(kV2WorkspaceEnd <= kV2PoolCapacities[3] - kV2P3Im2ColReserve);
static_assert(sizeof(BatchSlotState::image_block_mask) == kV2MaskWords * sizeof(U));

struct V2Slot {
    U generation = 0;
    bool active = false;
    const WindowState* window = nullptr;
    std::vector<std::pair<U, U>> image_pages;
    std::vector<U> page_tokens;
    U rope_base = 0;
};

struct V2BlockOwner {
    U slot = kBatchSlots;
    U generation = 0;
};

struct ImageCopy {
    DeviceSpan src;
    U row;
};

struct DecodeCursor {
    U page, token, markers, output;
    bool started, finished, leading_marker;
};

DecodeCursor cursor(const BatchSlotState& slot) {
    return {slot.decode_page, slot.decode_token, slot.marker_count, slot.output_count, slot.started, slot.finished,
            !slot.generated_tokens.empty() && slot.generated_tokens.front() == Tokenizer::kPageId};
}

bool terminal(const BatchSlotState& slot, const DecodeCursor& state, I id) {
    return !slot.ignore_eos && (id == Tokenizer::kEosId || (id == Tokenizer::kPageId && state.started &&
        state.markers + 1 >= 2 * slot.prompt_page_count + state.leading_marker));
}

std::optional<I> best_finite_unbanned_token(std::span<const std::uint16_t> scores, std::span<const I> banned_tokens) {
    std::bitset<LlmEngine::kVocabSize> banned;
    banned.set(Tokenizer::kBosId);
    for (const I token : banned_tokens) banned.set(token);
    constexpr int half_infinity = 0x7c00;
    int best = -half_infinity;
    std::optional<I> id;
    for (U token = 0; token < scores.size(); ++token) {
        if (banned.test(token)) continue;
        const int magnitude = scores[token] & 0x7fff;
        if (magnitude >= half_infinity) continue;
        const int rank = scores[token] & 0x8000 ? -magnitude : magnitude;
        if (rank > best) {
            best = rank;
            id = static_cast<I>(token);
        }
    }
    return id;
}

void check_stop(std::stop_token stop) {
    if (stop.stop_requested()) {
        throw std::runtime_error("OCR cancelled");
    }
}

}

void BatchSlotState::finish_if_done() noexcept {
    if (finished) return;
    const bool ended = terminal(*this, cursor(*this), next_id);
    truncated = !ended && (output_count >= max_output_tokens || tok_pos >= kV2KvSlots);
    finished = ended || truncated;
    if (finished) next_id = -1;
}

std::uint64_t LlmEngine::p3_workspace_end(const Model& model) {
    return model.is_v2() ? kV2WorkspaceEnd : LlmWorkspace(model.pool_weight_bytes(PoolId::P3)).p3_end;
}

struct LlmEngine::Impl : LlmWorkspace {
    Runtime& runtime;
    const Model& model;
    std::shared_ptr<const GoldenSink> golden;
    bool needs_drain = false;
    std::bitset<kPhysicalBlocks> used;
    std::array<LayerWeights, kLayers> weights{};
    DeviceSpan embedding, final_norm, head;
    DeviceSpan key_cache, value_cache, index_cache, kbar_cache;
    const WindowState* image_window = nullptr;
    const WindowState* decode_map_window = nullptr;
    std::size_t decode_mapped_blocks = 0;
    BatchMetadata host;
    DecodeMetadata decode_meta;
    SpliceSlots source_slots{}, target_slots{};
    std::array<U, kV2KvBlocks> first_image{}, last_image{};
    U changed_count = 0;
    V2Workspace v2;
    std::unique_ptr<V2Host> v2_host;
    std::bitset<kBatchSlots> slot_table_dirty;
    std::array<U, kV2KvBlocks> block_lengths{};
    StagingBuffer pinned;
    StagingBuffer out_staging_;
    const U workspace_gen_ = next_workspace_gen();
    bool forward_staging_busy = false;
    bool rebuild_staging_busy = false;
    DeviceSpan key_scale{}, value_scale{};
    std::array<V2Slot, kBatchSlots> slots{};
    std::array<V2BlockOwner, kV2KvBlocks> owners{};
    std::vector<U> free_blocks;
    NumericBackend backend = NumericBackend::W4A16;
    bool use_command_buffer = true;
    I v2_last_id = -1;

    Impl(Runtime& rt, const Model& m)
        : LlmWorkspace(m.is_v2() ? kV2P3WorkspaceOff : m.pool_weight_bytes(PoolId::P3)),
          runtime(rt), model(m), v2(p3_end) {
        if (model.is_v2()) {
            key_cache = {1, kV2K8Off, kV2K8End - kV2K8Off};
            value_cache = {2, kV2V8Off, kV2V8End - kV2V8Off};
            key_scale = {1, kV2KScaleOff, kV2KScaleEnd - kV2KScaleOff};
            value_scale = {2, kV2VScaleOff, kV2VScaleEnd - kV2VScaleOff};
            index_cache = {3, kV2IndexKOff, kV2IndexKEnd - kV2IndexKOff};
            kbar_cache = {3, kV2KBarOff, kV2KBarEnd - kV2KBarOff};
            if (runtime.pool(3).byte_size < kV2P3Im2ColReserve + v2.end ||
                runtime.pool(1).byte_size < kV2KScaleEnd || runtime.pool(2).byte_size < kV2VScaleEnd) {
                throw std::runtime_error("static pools do not fit the v2 LLM workspace");
            }
            v2_host = std::make_unique<V2Host>();
            for (auto& row : v2_host->table) {
                row.fill(kNoBlock);
            }
            free_blocks.reserve(kV2KvBlocks);
            for (U i = kV2KvBlocks; i != 0; --i) {
                free_blocks.push_back(i - 1);
            }
        } else {
            const auto p1 = model.pool_weight_bytes(PoolId::P1);
            const auto p2 = model.pool_weight_bytes(PoolId::P2);
            key_cache = {1, p1, kMainKvPlaneBytes};
            value_cache = {1, p1 + kMainKvPlaneBytes, kMainKvPlaneBytes};
            index_cache = {2, p2, kIndexKPlaneBytes};
            kbar_cache = {2, p2 + kIndexKPlaneBytes, kKBarPlaneBytes};
            if (p3_end > runtime.pool(3).byte_size - VisionEncoder::kIm2colBytes ||
                value_cache.byte_offset + value_cache.byte_size > runtime.pool(1).byte_size ||
                kbar_cache.byte_offset + kbar_cache.byte_size > runtime.pool(2).byte_size) {
                throw std::runtime_error("static pools do not fit the LLM workspace");
            }
            embedding = model.tensor("model.embed_tokens.weight");
            std::array<U, kIdentityRows> rows{};
            for (U i = 0; i < rows.size(); ++i) {
                rows[i] = i;
            }
            upload(identity, std::span{rows});
        }
        final_norm = model.tensor("model.norm.weight");
        head = model.tensor("lm_head.weight");
        if (!model.is_v2()) {
            std::array<std::uint64_t, 1> head_offsets{head.byte_offset};
            upload(head_offset, std::span{head_offsets});
        }
        auto mlp = [&](const std::string& base) {
            return MlpWeights{model.tensor(base + "gate_proj.weight"), model.tensor(base + "up_proj.weight"),
                              model.tensor(base + "down_proj.weight")};
        };
        for (U i = 0; i < kLayers; ++i) {
            const auto layer = "model.layers." + std::to_string(i) + ".";
            const auto attn = layer + "self_attn.";
            const auto dash = attn + "dash_router.";
            auto& w = weights[i];
            w.norm1 = model.tensor(layer + "input_layernorm.weight");
            w.norm2 = model.tensor(layer + "post_attention_layernorm.weight");
            w.query = model.tensor(attn + "q_proj.weight");
            w.key = model.tensor(attn + "k_proj.weight");
            w.value = model.tensor(attn + "v_proj.weight");
            w.out = model.tensor(attn + "o_proj.weight");
            w.index_query = model.tensor(dash + "q_proj.weight");
            w.index_key = model.tensor(dash + "k_proj.weight");
            w.query_norm = model.tensor(dash + "q_norm.weight");
            w.key_norm = model.tensor(dash + "k_norm.weight");
            w.cls = model.tensor(dash + "head_cls");
            w.dense = mlp(layer + (i ? "mlp.shared_experts." : "mlp."));
            if (i) {
                w.gate = model.tensor(layer + "mlp.gate.weight");
                std::array<std::array<std::uint64_t, kRoutedExperts>, 3> offsets{};
                for (U j = 0; j < kRoutedExperts; ++j) {
                    auto& e = w.experts[j];
                    e = mlp(layer + "mlp.experts." + std::to_string(j) + ".");
                    offsets[0][j] = e.gate.byte_offset;
                    offsets[1][j] = e.up.byte_offset;
                    offsets[2][j] = e.down.byte_offset;
                }
                for (U j = 0; j < offsets.size(); ++j) {
                    upload(expert_offsets[i][j], std::span{offsets[j]});
                }
            }
        }
        if (model.is_v2()) {
            pinned = runtime.allocate_pinned_staging(kEmbedStagingBytes + sizeof(V2Host) +
                                                      sizeof(V2Host::kbar_ids) + sizeof(V2Host::kbar_lens));
            if (runtime.actual_backend() == BackendKind::LevelZero) {
                try {
                    out_staging_ = runtime.allocate_pinned_staging(sizeof(DecodeIds));
                    std::construct_at(static_cast<DecodeIds*>(out_staging_.host_ptr));
                } catch (...) {
                    runtime.release_pinned_staging(pinned);
                    throw;
                }
            }
        }
    }

    ~Impl() {
        if (pinned) {
            runtime.invalidate_recorded_graphs();
            if (out_staging_) runtime.release_pinned_staging(out_staging_);
            runtime.release_pinned_staging(pinned);
        }
    }

    template<class T, std::size_t N>
    void upload(DeviceSpan s, std::span<T, N> data, bool synchronous = true) {
        const auto bytes = std::as_bytes(data);
        auto event = runtime.upload_staged(subspan(s, 0, bytes.size()), bytes);
        if (synchronous)
            event.wait();
    }

    template<class T, std::size_t N>
    void download(DeviceSpan s, std::span<T, N> data) {
        const auto bytes = std::as_writable_bytes(data);
        runtime.download_staged(subspan(s, 0, bytes.size()), bytes);
    }

    void op(KernelId id, U groups, std::initializer_list<Runtime::KernelArg> args, U local = 64) {
        runtime.launch_kernel(id, local, groups, {}, args, false);
    }

    void gemm(DeviceSpan src, DeviceSpan w, DeviceSpan dst, U rows, U out, U in) {
        kernels::xmx_gemm_f16(runtime, src, w, dst, rows, out, in, {}, false);
    }

    void norm(DeviceSpan src, DeviceSpan w, DeviceSpan dst, U rows, U width, U mode) {
        kernels::norm_rows(runtime, src, w, w, dst, rows, width, mode, 1e-6f, {}, false);
    }

    void copy(DeviceSpan src, DeviceSpan dst, DeviceSpan src_ids, DeviceSpan dst_ids, U rows, U bytes) {
        kernels::ccs_copy_splice_kv(runtime, src, dst, src_ids, dst_ids, rows, bytes, {}, false);
    }

    static DeviceSpan plane(DeviceSpan s, U layer) {
        const auto bytes = s.byte_size / kLayers;
        return subspan(s, layer * bytes, bytes);
    }

    void require_v2() const {
        if (!model.is_v2()) {
            throw std::logic_error("batched LLM operations require a v2 model");
        }
    }

    U acquire_slot(const WindowState* window = nullptr) {
        for (U id = 0; id < slots.size(); ++id) {
            auto& slot = slots[id];
            if (!slot.active) {
                if (++slot.generation == 0) {
                    ++slot.generation;
                }
                slot.active = true;
                slot.window = window;
                slot.image_pages.clear();
                slot.page_tokens.clear();
                slot.rope_base = 0;
                return id;
            }
        }
        throw std::length_error("all v2 KV slots are occupied");
    }

    V2Slot& live_slot(const BatchSlotState& state) {
        require_v2();
        if (state.slot_id >= slots.size() || !slots[state.slot_id].active ||
            slots[state.slot_id].window || slots[state.slot_id].generation != state.generation) {
            throw std::invalid_argument("stale batch slot");
        }
        return slots[state.slot_id];
    }

    U strict_slot(const WindowState& window) const {
        return std::ranges::find_if(slots, [&](const V2Slot& slot) {
            return slot.active && slot.window == &window;
        }) - slots.begin();
    }

    void require_blocks(U count) const {
        if (count > free_blocks.size()) {
            throw std::length_error("not enough free v2 KV blocks");
        }
    }

    U claim_block(U slot, U index) {
        const U block = free_blocks.back();
        free_blocks.pop_back();
        owners[block] = {slot, slots[slot].generation};
        v2_host->table[slot][index] = block;
        slot_table_dirty.set(slot);
        return block;
    }

    void claim_blocks(U slot, std::vector<U>& blocks, U count) {
        while (blocks.size() < count) {
            blocks.push_back(claim_block(slot, blocks.size()));
        }
    }

    void release_block(U slot, U index) {
        const U block = v2_host->table[slot][index];
        const auto owner = owners[block];
        if (owner.slot != slot || owner.generation != slots[slot].generation) {
            throw std::logic_error("v2 KV block owner mismatch");
        }
        owners[block] = {};
        free_blocks.push_back(block);
        v2_host->table[slot][index] = kNoBlock;
        slot_table_dirty.set(slot);
    }

    void trim_blocks(U slot, std::vector<U>& blocks, U keep) {
        while (blocks.size() > keep) {
            release_block(slot, blocks.size() - 1);
            blocks.pop_back();
        }
    }

    void discard_blocks(U slot, std::vector<U>& blocks) {
        for (U block = 0; block < owners.size(); ++block) {
            if (owners[block].slot == slot && owners[block].generation == slots[slot].generation) {
                owners[block] = {};
                free_blocks.push_back(block);
            }
        }
        blocks.clear();
        v2_host->table[slot].fill(kNoBlock);
        slot_table_dirty.set(slot);
    }

    void drain() {
        if (needs_drain) {
            runtime.finish();
            needs_drain = forward_staging_busy = rebuild_staging_busy = false;
        }
    }

    void fill_staging(std::size_t offset, std::span<const std::byte> bytes) {
        std::memcpy(static_cast<std::byte*>(pinned.host_ptr) + offset, bytes.data(), bytes.size());
    }

    void stage_table() {
        if (slot_table_dirty.none()) return;
        for (U slot = 0; slot < kBatchSlots; ++slot) {
            if (!slot_table_dirty.test(slot)) continue;
            const auto row = std::as_bytes(std::span{v2_host->table[slot]});
            const auto offset = slot * row.size_bytes();
            const auto staging_offset = kEmbedStagingBytes + offsetof(V2Host, table) + offset;
            fill_staging(staging_offset, row);
            runtime.copy_staging_to_pool(pinned, staging_offset, subspan(v2.table, offset, row.size_bytes()),
                                         row.size_bytes(), false);
        }
        runtime.sync_immediate();
        slot_table_dirty.reset();
    }

    void fill_kbar(std::span<const U> blocks, std::size_t ids_offset, std::size_t lens_offset) {
        auto lens = std::span{v2_host->kbar_lens}.first(blocks.size());
        std::ranges::transform(blocks, lens.begin(), [&](U block) {
            return block == kNoBlock ? 0 : block_lengths[block];
        });
        fill_staging(ids_offset, std::as_bytes(blocks));
        fill_staging(lens_offset, std::as_bytes(lens));
    }

    void rebuild_v2(std::span<const U> blocks, bool wait = false) {
        if (blocks.empty()) return;
        if (rebuild_staging_busy) drain();
        needs_drain = rebuild_staging_busy = true;
        constexpr auto ids_offset = kEmbedStagingBytes + sizeof(V2Host);
        constexpr auto lens_offset = ids_offset + sizeof(V2Host::kbar_ids);
        fill_kbar(blocks, ids_offset, lens_offset);
        runtime.copy_staging_to_pool(pinned, ids_offset, v2.kbar_ids, blocks.size_bytes(), false);
        runtime.copy_staging_to_pool(pinned, lens_offset, v2.kbar_lens, blocks.size_bytes(), false);
        const bool need_event = wait && runtime.actual_backend() == BackendKind::OpenCL;
        Event complete;
        for (U layer = 0; layer < kLayers; ++layer) {
            complete = kernels::kbar_update_blocks_int8(runtime, plane(index_cache, layer), plane(kbar_cache, layer),
                weights[layer].cls, v2.kbar_ids, v2.kbar_lens, blocks.size(),
                std::span<const Event>{&complete, complete ? 1U : 0U}, need_event);
        }
        if (wait) {
            if (need_event) complete.wait();
            else runtime.sync_immediate();
            needs_drain = forward_staging_busy = rebuild_staging_busy = false;
        }
    }

    void transfer_slot(std::span<const U> blocks, SwappedSlotData& swap, bool restore) {
        const auto planes = std::array{
            std::pair{key_cache, &swap.k8},
            std::pair{key_scale, &swap.kscale},
            std::pair{value_cache, &swap.v8},
            std::pair{value_scale, &swap.vscale},
            std::pair{index_cache, &swap.index_k},
            std::pair{kbar_cache, &swap.kbar}
        };
        for (std::size_t i = 0; i < planes.size(); ++i) {
            const auto& [cache, host_cache] = planes[i];
            const auto block_bytes = kHostPlaneBlockBytes[i];
            if (!restore) {
                host_cache->resize(kLayers * blocks.size() * block_bytes);
            }
            for (U layer = 0; layer < kLayers; ++layer) {
                const auto cache_layer = plane(cache, layer);
                for (std::size_t first = 0; first < blocks.size();) {
                    auto end = first + 1;
                    while (end < blocks.size() && blocks[end] == blocks[end - 1] + 1) {
                        ++end;
                    }
                    auto data = std::span{*host_cache}.subspan((layer * blocks.size() + first) * block_bytes,
                                                              (end - first) * block_bytes);
                    const U valid = swap.tok_pos % kBlockSize;
                    if (!restore && host_cache != &swap.kbar && valid && end == blocks.size()) {
                        const auto tail = (kBlockSize - valid) * (block_bytes / kBlockSize);
                        std::ranges::fill(data.last(tail), std::byte{0});
                        data = data.first(data.size() - tail);
                    }
                    const auto device = subspan(cache_layer, std::uint64_t{blocks[first]} * block_bytes, data.size());
                    if (restore) {
                        runtime.upload_staged(device, data);
                    } else {
                        runtime.download_staged(device, data).wait();
                    }
                    first = end;
                }
            }
        }
    }

    template<class Preferred>
    void allow_blocks(U row, U pos, U page, Preferred preferred) {
        auto& mask = v2_host->allow[row];
        mask.fill(0);
        const U qblock = pos / kBlockSize;
        if (qblock < 4) {
            return;
        }
        const U visible = qblock - 3;
        bool found = false;
        if (page) {
            const auto& blocks = v2_host->table[v2_host->rows[row].slot];
            for (U b = 0; b < visible; ++b) {
                if (blocks[b] != kNoBlock && preferred(b, page)) {
                    mask[b / 32] |= 1U << (b % 32);
                    found = true;
                }
            }
        }
        if (!found) {
            std::fill_n(mask.begin(), visible / 32, UINT32_MAX);
            if (visible % 32) {
                mask[visible / 32] = (1U << (visible % 32)) - 1;
            }
        }
    }

    void batch_row(const BatchSlotState& slot, U row, U pos, U tok, U page) {
        v2_host->rows[row] = {slot.slot_id, pos, tok, page};
        allow_blocks(row, pos, page, [&](U b, U p) {
            return (slot.image_block_mask[b / 32] & (1U << (b % 32))) &&
                   slots[slot.slot_id].image_pages[b].first <= p && p <= slots[slot.slot_id].image_pages[b].second;
        });
    }

    void consume(const BatchSlotState& slot, DecodeCursor& state, I id) {
        if (id == Tokenizer::kPageId) {
            ++state.markers;
            state.page = std::min(state.page + 1, slot.prompt_page_count);
            state.token = slots[slot.slot_id].page_tokens[state.page];
            state.leading_marker |= !state.started;
        } else {
            ++state.token;
        }
        ++state.output;
        state.started = true;
        state.finished = state.output == slot.max_output_tokens;
    }

    void batch_decode_row(const BatchSlotState& slot, const DecodeCursor& state, U row, U pos) {
        batch_row(slot, row, pos, state.token, state.page ? slots[slot.slot_id].rope_base + state.page : 0);
    }

    void commit(BatchSlotState& slot, const DecodeCursor& state, std::span<const I> ids, I next) {
        slot.decode_page = state.page;
        slot.decode_token = state.token;
        slot.marker_count = state.markers;
        slot.output_count = state.output;
        slot.started = state.started;
        slot.tok_pos += ids.size();
        slot.next_id = next;
        slot.generated_tokens.insert(slot.generated_tokens.end(), ids.begin(), ids.end());
        slot.finish_if_done();
    }

    void v2_head(DeviceSpan input, U rows) {
        if (backend == NumericBackend::W4A8) {
            kernels::rms_norm_quantize_i8_batched(runtime, input, final_norm, n, v2.a8, v2.a_scale,
                rows, kHiddenSize, 1e-6f);
            kernels::w4a8_batched_lm_head_argmax(runtime, v2.a8, v2.a_scale, head, v2.result, rows, kVocabSize,
                kHiddenSize, v2.scores, v2.ids);
        } else {
            kernels::rms_norm_batched(runtime, input, final_norm, n, rows, kHiddenSize, 1e-6f);
            kernels::w4_batched_lm_head_argmax(runtime, n, head, v2.result, rows, kVocabSize, kHiddenSize,
                v2.scores, v2.ids);
        }
    }

    static std::span<const I> checked_v2_ids(std::span<const I> result, bool allow_empty) {
        if (std::ranges::any_of(result, [&](I id) {
                return !(allow_empty && id == -1) && (id < 0 || id >= static_cast<I>(kVocabSize));
            })) {
            throw std::runtime_error("language head did not return a valid token");
        }
        return result;
    }

    std::span<const I> read_v2_head(U rows, bool allow_empty = false) {
        const auto result = std::span{v2_host->result}.first(rows);
        constexpr auto result_offset = kEmbedStagingBytes + offsetof(V2Host, result);
        runtime.copy_pool_to_staging(v2.result, pinned, result_offset, result.size_bytes());
        std::memcpy(result.data(), static_cast<const std::byte*>(pinned.host_ptr) + result_offset,
                    result.size_bytes());
        needs_drain = forward_staging_busy = rebuild_staging_busy = false;
        return checked_v2_ids(result, allow_empty);
    }

    void emit_v2_layers(U rows, U block_count) {
        const bool w4a8 = backend == NumericBackend::W4A8;
        const auto normalize = [&](DeviceSpan weight) {
            if (w4a8) {
                kernels::rms_norm_quantize_i8_batched(runtime, x, weight, n, v2.a8, v2.a_scale,
                    rows, kHiddenSize, 1e-6f);
            } else {
                kernels::rms_norm_batched(runtime, x, weight, n, rows, kHiddenSize, 1e-6f);
            }
        };
        const auto offsets = subspan(job_metadata, offsetof(ExpertJobs, offsets), sizeof(ExpertJobs::offsets));
        const auto src = subspan(job_metadata, offsetof(ExpertJobs, gathered_src_row), sizeof(ExpertJobs::gathered_src_row));
        const auto remap = subspan(job_metadata, offsetof(ExpertJobs, slot_remap), sizeof(ExpertJobs::slot_remap));
        for (U layer = 0; layer < kLayers; ++layer) {
            const auto& w = weights[layer];
            const auto keys = plane(key_cache, layer), values = plane(value_cache, layer);
            const auto ks = plane(key_scale, layer), vs = plane(value_scale, layer);
            const auto index = plane(index_cache, layer), kbar = plane(kbar_cache, layer);
            normalize(w.norm1);
            if (w4a8) {
                kernels::w4a8_fused_qkv_dash_batched(runtime, v2.a8, v2.a_scale, n, w.query, w.key, w.value,
                    w.index_query, w.index_key, q, k, v, query_float, small, rows, kHiddenSize);
            } else {
                kernels::w4_fused_qkv_dash_batched(runtime, n, w.query, w.key, w.value,
                    w.index_query, w.index_key, q, k, v, query_float, small, rows, kHiddenSize);
            }
            kernels::dash_kv_fused_int8(runtime, q, k, v, query_float, small, w.query_norm, w.key_norm,
                projection, index_float, keys, values, ks, vs, index, v2.table, v2.rows, rows, 1e-6f);
            kernels::kbar_update_blocks_int8(runtime, index, kbar, w.cls, v2.kbar_ids, v2.kbar_lens, block_count);
            kernels::dash_route_batched(runtime, index_float, kbar, v2.table, v2.allow, v2.rows,
                route_ids, route_bias, rows);
            if (use_int8_attention_splitk(rows)) {
                kernels::sr_swa_int8_splitk(runtime, projection, keys, values, ks, vs, v2.table,
                    route_ids, route_bias, v2.rows, v2.attention_partials, rows, kInt8AttentionSplits);
                kernels::sr_swa_int8_reduce(runtime, v2.attention_partials, attention, rows, kInt8AttentionSplits);
            } else {
                kernels::sr_swa_int8_batched_decode(runtime, projection, keys, values, ks, vs, v2.table,
                    route_ids, route_bias, v2.rows, attention, rows);
            }
            if (w4a8) {
                kernels::quantize_rows_i8(runtime, attention, v2.a8, v2.a_scale, rows, kHiddenSize);
                kernels::w4a8_batched_xmx_add(runtime, v2.a8, v2.a_scale, w.out, x, rows, kHiddenSize, kHiddenSize);
            } else {
                kernels::w4_batched_xmx_add(runtime, attention, w.out, x, rows, kHiddenSize, kHiddenSize);
            }
            normalize(w.norm2);
            const U width = layer ? kSharedIntermediateSize : kDenseIntermediateSize;
            if (w4a8) {
                kernels::w4a8_fused_gateup_swiglu_batched(runtime, v2.a8, v2.a_scale, w.dense.gate, w.dense.up,
                    gate, rows, width, kHiddenSize);
            } else {
                kernels::w4_fused_gateup_swiglu_batched(runtime, n, w.dense.gate, w.dense.up,
                    gate, rows, width, kHiddenSize);
            }
            if (!layer) {
                if (w4a8) {
                    kernels::quantize_rows_i8(runtime, gate, v2.a8, v2.a_scale, rows, width);
                    kernels::w4a8_batched_xmx_add(runtime, v2.a8, v2.a_scale, w.dense.down, x, rows, kHiddenSize, width);
                } else {
                    kernels::w4_batched_xmx_add(runtime, gate, w.dense.down, x, rows, kHiddenSize, width);
                }
                continue;
            }
            op(KernelId::moe_gate_logits, rows * 8, {n, w.gate, gate_logits, rows, kHiddenSize});
            op(KernelId::moe_route_top6, rows, {gate_logits, experts, probs, rows});
            kernels::moe_bucket_compact_batched(runtime, experts, offsets, src, remap,
                v2.active_experts, v2.active_count, rows);
            const auto pool_id = w.experts.front().gate.pool;
            const DeviceSpan pool{pool_id, 0, runtime.pool(pool_id).byte_size};
            const auto& [gate_offsets, up_offsets, down_offsets] = expert_offsets[layer];
            if (w4a8) {
                kernels::w4a8_moe_compact_gateup_swiglu(runtime, v2.a8, v2.a_scale, pool, gate_offsets, up_offsets,
                    offsets, src, v2.active_experts, v2.active_count, moe_gate, rows, kExpertIntermediateSize, kHiddenSize);
                const U jobs = rows * kExpertsPerToken;
                const auto routed_a8 = subspan(v2.a8, 0, jobs * kExpertIntermediateSize);
                const auto routed_scale = subspan(v2.a_scale, 0, jobs * sizeof(float));
                const auto shared_a8 = subspan(v2.a8, routed_a8.byte_size, rows * width);
                const auto shared_scale = subspan(v2.a_scale, routed_scale.byte_size, rows * sizeof(float));
                kernels::quantize_dual_rows_i8(runtime, gate, shared_a8, shared_scale, rows, width,
                    moe_gate, routed_a8, routed_scale, jobs, kExpertIntermediateSize);
                kernels::w4a8_moe_compact_batched_xmx(runtime, routed_a8, routed_scale, pool, down_offsets, offsets, src,
                    v2.active_experts, v2.active_count, routed, rows, kHiddenSize, kExpertIntermediateSize, 1);
                kernels::w4a8_batched_xmx(runtime, shared_a8, shared_scale, w.dense.down, shared, rows, kHiddenSize, width);
            } else {
                kernels::w4_moe_compact_gateup_swiglu(runtime, n, pool, gate_offsets, up_offsets, offsets, src,
                    v2.active_experts, v2.active_count, moe_gate, rows, kExpertIntermediateSize, kHiddenSize);
                kernels::w4_moe_compact_batched_xmx(runtime, moe_gate, pool, down_offsets, offsets, src,
                    v2.active_experts, v2.active_count, routed, rows, kHiddenSize, kExpertIntermediateSize, 1);
                kernels::w4_batched_xmx(runtime, gate, w.dense.down, shared, rows, kHiddenSize, width);
            }
            kernels::moe_merge_add_residual_batched(runtime, routed, shared, remap, probs, x, rows, kHiddenSize);
        }
    }

    std::span<const I> run_v2_forward_rows(std::span<const I> tokens, bool prefill, bool produce_logits,
                                           std::span<const ImageCopy> images = {}, bool allow_empty_head = false) {
        const U rows = tokens.size();
        if (!rows) {
            return {};
        }
        if (forward_staging_busy) drain();
        needs_drain = forward_staging_busy = true;
        auto& host2 = *v2_host;
        auto* embed = static_cast<std::byte*>(pinned.host_ptr);
        std::bitset<kV2KvBlocks> seen;
        U changed = 0;
        for (U i = 0; i < rows; ++i) {
            const auto embedding_row = model.embedding_row(static_cast<U>(tokens[i]));
            std::memcpy(embed + std::size_t{i} * kMainKvRowBytes, embedding_row.data(), kMainKvRowBytes);
            const auto& r = host2.rows[i];
            const U block = host2.table[r.slot][r.qpos / kBlockSize];
            if (!seen.test(block)) {
                seen.set(block);
                host2.kbar_ids[changed++] = block;
                block_lengths[block] = r.qpos % kBlockSize + 1;
            } else {
                block_lengths[block] = std::max(block_lengths[block], r.qpos % kBlockSize + 1);
            }
        }
        const bool graph = use_command_buffer && !prefill && rows <= kBatchSlots && runtime.supports_command_buffer();
        const auto runtime_backend = runtime.actual_backend();
        const bool end_to_end = graph && runtime_backend == BackendKind::LevelZero;
        const U block_count = graph ? rows : changed;
        constexpr auto rows_offset = kEmbedStagingBytes + offsetof(V2Host, rows);
        constexpr auto allow_offset = kEmbedStagingBytes + offsetof(V2Host, allow);
        constexpr auto ids_offset = kEmbedStagingBytes + offsetof(V2Host, kbar_ids);
        constexpr auto lens_offset = kEmbedStagingBytes + offsetof(V2Host, kbar_lens);
        const auto row_bytes = std::as_bytes(std::span{host2.rows}.first(rows));
        const auto mask_bytes = std::as_bytes(std::span{host2.allow}.first(rows));
        fill_staging(rows_offset, row_bytes);
        fill_staging(allow_offset, mask_bytes);
        std::fill(host2.kbar_ids.begin() + changed, host2.kbar_ids.begin() + block_count, kNoBlock);
        fill_kbar(std::span{host2.kbar_ids}.first(block_count), ids_offset, lens_offset);
        stage_table();

        const auto emit_inputs = [&] {
            runtime.copy_staging_to_pool(pinned, 0, x, std::size_t{rows} * kMainKvRowBytes, false);
            for (const auto& image : images) {
                runtime.enqueue_copy_buffer(image.src,
                    subspan(x, std::uint64_t{image.row} * kMainKvRowBytes, image.src.byte_size), image.src.byte_size);
            }
            runtime.copy_staging_to_pool(pinned, rows_offset, v2.rows, row_bytes.size(), false);
            runtime.copy_staging_to_pool(pinned, allow_offset, v2.allow, mask_bytes.size(), false);
            runtime.copy_staging_to_pool(pinned, ids_offset, v2.kbar_ids, block_count * sizeof(U), false);
            runtime.copy_staging_to_pool(pinned, lens_offset, v2.kbar_lens, block_count * sizeof(U), false);
        };
        const U head_rows = prefill ? 1 : rows;
        const auto emit = [&] {
            emit_v2_layers(rows, block_count);
            if (produce_logits) {
                v2_head(prefill ? subspan(x, std::uint64_t{rows - 1} * kMainKvRowBytes, kMainKvRowBytes) : x,
                        head_rows);
            }
        };
        if (!end_to_end) emit_inputs();
        if (graph) {
            const CommandBufferKey key{reinterpret_cast<std::uintptr_t>(&model), static_cast<U>(backend), rows,
                                       workspace_gen_, 2 * static_cast<U>(runtime_backend) + (produce_logits ? 1U : 0U)};
            bool recorded = runtime.has_recorded_graph(key);
            if (!recorded && runtime.begin_record(key)) {
                try {
                    if (end_to_end) emit_inputs();
                    emit();
                    if (end_to_end && produce_logits) {
                        const auto bytes = rows * sizeof(I);
                        runtime.copy_pool_to_staging(subspan(v2.result, 0, bytes), out_staging_, 0, bytes, false);
                    }
                    recorded = runtime.end_record();
                } catch (...) {
                    runtime.invalidate_recorded_graphs();
                    runtime.end_record();
                    throw;
                }
            }
            if (recorded) {
                runtime.execute_graph(key);
                needs_drain = forward_staging_busy = rebuild_staging_busy = false;
                if (end_to_end) {
                    if (!produce_logits) return {};
                    return checked_v2_ids(std::span{*static_cast<const DecodeIds*>(out_staging_.host_ptr)}.first(rows),
                                          allow_empty_head);
                }
                return produce_logits ? read_v2_head(head_rows, allow_empty_head) : std::span<const I>{};
            }
        }
        if (end_to_end) emit_inputs();
        emit();
        return produce_logits ? read_v2_head(head_rows, allow_empty_head) : std::span<const I>{};
    }

    void reserve(WindowState& window, U count, U max_new_tokens) {
        const U blocks = ceil_div(count, kBlockSize);
        window.block_map.reserve(blocks);
        window.output_ids.reserve(max_new_tokens);
        if (model.is_v2()) {
            require_blocks(blocks);
            claim_blocks(acquire_slot(&window), window.block_map, blocks);
            return;
        }
        for (U i = 0; i < kPhysicalBlocks && window.block_map.size() < blocks; ++i) {
            if (!used[i]) {
                window.block_map.push_back(i);
                used.set(i);
            }
        }
    }

    void rebuild(const WindowState& w, U begin, U end) {
        const U first = begin / kBlockSize;
        changed_count = ceil_div(end, kBlockSize) - first;
        for (U i = 0; i < changed_count; ++i) {
            host.changed[i] = w.block_map[first + i];
            host.lengths[i] = std::min(kBlockSize, end - (first + i) * kBlockSize);
        }
    }

    void summarize(U layer) {
        kernels::dash_kbar_update(runtime, plane(index_cache, layer), weights[layer].cls,
            subspan(metadata, offsetof(BatchMetadata, changed), sizeof(host.changed)),
            subspan(metadata, offsetof(BatchMetadata, lengths), sizeof(host.lengths)),
            plane(kbar_cache, layer), changed_count, {}, false);
    }

    U splice_position(const WindowState& src, U logical) const {
        return model.is_v2() ? logical : physical_slot(src, logical);
    }

    void splice(const WindowState& src, WindowState& dst, U count) {
        if (model.is_v2()) {
            const U from = strict_slot(src), to = strict_slot(dst);
            if (from >= kBatchSlots || to >= kBatchSlots) {
                throw std::invalid_argument("KV splice requires two active windows");
            }
            if (forward_staging_busy) drain();
            needs_drain = forward_staging_busy = true;
            stage_table();
            forward_staging_busy = false;
            for (U layer = 0; layer < kLayers; ++layer) {
                for (U i = 0; i < count;) {
                    U end = i + 1;
                    while (end < count && source_slots[end] == source_slots[end - 1] + 1) {
                        ++end;
                    }
                    kernels::copy_splice_int8_kv(runtime, plane(key_cache, layer), plane(value_cache, layer),
                        plane(key_scale, layer), plane(value_scale, layer), plane(index_cache, layer),
                        v2.table, v2.table, from, to, source_slots[i], dst.token_count + i, end - i);
                    i = end;
                }
            }
            const U end = dst.token_count + count;
            auto& ids = v2_host->kbar_ids;
            U blocks = 0;
            for (U b = dst.token_count / kBlockSize; b < ceil_div(end, kBlockSize); ++b) {
                const U physical = dst.block_map[b];
                ids[blocks++] = physical;
                block_lengths[physical] = std::min(kBlockSize, end - b * kBlockSize);
            }
            rebuild_v2(std::span{ids}.first(blocks));
            dst.token_count = end;
            return;
        }
        needs_drain = true;
        for (U i = 0; i < count; ++i) {
            target_slots[i] = physical_slot(dst, dst.token_count + i);
        }
        upload(copy_src, std::span{source_slots}.first(count), false);
        upload(copy_dst, std::span{target_slots}.first(count), false);
        rebuild(dst, dst.token_count, dst.token_count + count);
        decode_map_window = nullptr;
        upload(metadata, std::span{&host, 1}, false);
        for (U layer = 0; layer < kLayers; ++layer) {
            for (auto [cache, width] : {std::pair{key_cache, kMainKvRowBytes},
                                       std::pair{value_cache, kMainKvRowBytes},
                                       std::pair{index_cache, kIndexKvRowBytes}}) {
                const auto kv = plane(cache, layer);
                copy(kv, kv, copy_src, copy_dst, count, width);
            }
            summarize(layer);
        }
        dst.token_count += count;
    }

    template<class Copy>
    void prefill_images(const WindowState& window, U begin, U rows,
                        std::span<const VisionOutput> vision, U retained, Copy emit_copy) {
        if (vision.empty()) {
            return;
        }
        U marker = image_run(window.prompt_ids, retained).marker;
        for (const auto& view : vision) {
            if (marker >= begin + rows) {
                break;
            }
            const U end = marker + 1 + view.token_count;
            const U first = std::max(begin, marker + 1);
            const U stop = std::min(begin + rows, end);
            if (first < stop) {
                const U length = stop - first;
                const U dest = first - begin;
                const auto source = subspan(view.embeddings, std::uint64_t{first - marker - 1} * kMainKvRowBytes,
                                            std::uint64_t{length} * kMainKvRowBytes);
                emit_copy(source, dest, length);
            }
            marker = end;
        }
    }

    void feed_coordinates(WindowState& window, std::span<const I> ids, U rope_base, U last_image_end,
                          bool prefill, U blocks) {
        const U begin = window.token_count;
        const U words = ceil_div(blocks, 32);
        const bool batch = model.is_v2();
        const U v2_slot = batch ? strict_slot(window) : 0;
        if (v2_slot >= kBatchSlots) {
            throw std::invalid_argument("KV coordinates require an active window");
        }
        for (U j = 0; j < ids.size(); ++j) {
            const U pos = begin + j;
            const auto id = ids[j];
            window.marker_count += id == Tokenizer::kPageId;
            const bool in_prompt_images = prefill && pos < last_image_end;
            const U p = in_prompt_images ? window.marker_count
                         : window.marker_count - window.prompt_pages;
            if (prefill) {
                window.decode_page = p;
                if (in_prompt_images) {
                    window.decode_token = window.prefill_page_counts[p]++;
                } else if (pos == last_image_end) {
                    window.decode_token = window.prefill_page_counts[p];
                } else {
                    ++window.decode_token;
                }
            } else if (id == Tokenizer::kPageId) {
                window.decode_page = std::min(window.decode_page + 1, window.prompt_pages);
                window.decode_token = window.prefill_page_counts[window.decode_page];
            } else {
                ++window.decode_token;
            }
            const U rope_page = window.decode_page ? rope_base + window.decode_page : 0;
            if (batch) {
                v2_host->rows[j] = {v2_slot, pos, window.decode_token, rope_page};
                allow_blocks(j, pos, p ? rope_base + p : 0, [&](U b, U query_page) {
                    return first_image[b] <= query_page && query_page <= last_image[b];
                });
                continue;
            }
            const U slot = physical_slot(window, pos);
            if (prefill) {
                host.ids[j] = id;
                host.tok[j] = window.decode_token;
                host.page[j] = rope_page;
                host.qpos[j] = pos;
                host.dst[j] = slot;
            } else {
                decode_meta.coords = {static_cast<U>(id), window.decode_token, rope_page};
                decode_meta.qpos = pos;
                decode_meta.dst = slot;
            }
            auto* mask = prefill ? host.allow.data() + j * words : decode_meta.allow.data();
            std::fill_n(mask, words, 0U);
            const U qblock = pos / kBlockSize;
            if (p != 0 && qblock >= 4) {
                const U query_page = rope_base + p;
                for (U b = 0; b <= qblock - 4; ++b) {
                    if (first_image[b] <= query_page && query_page <= last_image[b]) {
                        mask[b / 32] |= 1U << (b % 32);
                    }
                }
            }
        }
        if (batch) {
            return;
        }
        if (prefill) {
            decode_map_window = nullptr;
            std::copy_n(window.block_map.begin(), blocks, host.map.begin());
            rebuild(window, begin, begin + ids.size());
            upload(metadata, std::span{&host, 1}, false);
        } else {
            const auto map = std::span{window.block_map};
            if (decode_map_window != &window || decode_mapped_blocks > map.size()) {
                decode_mapped_blocks = 0;
            }
            if (decode_mapped_blocks < map.size()) {
                const auto offset = offsetof(BatchMetadata, map) + decode_mapped_blocks * sizeof(U);
                const auto added = map.subspan(decode_mapped_blocks);
                upload(subspan(metadata, offset, added.size_bytes()), added, false);
                decode_map_window = &window;
                decode_mapped_blocks = map.size();
            }
            const auto bytes = std::as_bytes(std::span{&decode_meta, 1});
            upload(metadata, bytes.first(offsetof(DecodeMetadata, allow) + words * sizeof(U)), false);
        }
    }

    void init_images(const WindowState& window, U rope_base) {
        image_window = &window;
        first_image.fill(kNoPage);
        last_image.fill(0);
        U page = rope_base;
        for (U i = 0; i < window.prompt_ids.size(); ++i) {
            if (window.prompt_ids[i] == Tokenizer::kPageId) {
                ++page;
            } else if (window.prompt_ids[i] == Tokenizer::kImageId) {
                const U b = i / kBlockSize;
                first_image[b] = std::min(first_image[b], page);
                last_image[b] = page;
            }
        }
    }

    void resume_prompt(WindowState& w, U copied) {
        for (U pos = 0; pos < copied; ++pos) {
            w.marker_count += w.prompt_ids[pos] == Tokenizer::kPageId;
            ++w.prefill_page_counts[w.marker_count];
        }
    }

    void dense(const MlpWeights& w, U rows, U width, DeviceSpan dst) {
        gemm(n, w.gate, gate, rows, width, kHiddenSize);
        gemm(n, w.up, up, rows, width, kHiddenSize);
        op(KernelId::swiglu_f16, ceil_div(rows * width, 64), {gate, up, gate, rows * width});
        gemm(gate, w.down, dst, rows, kHiddenSize, width);
    }

    void moe(U layer, U rows) {
        const auto& w = weights[layer];
        dense(w.dense, rows, kSharedIntermediateSize, shared);
        op(KernelId::moe_gate_logits, rows * 8, {n, w.gate, gate_logits, rows, kHiddenSize});
        op(KernelId::moe_route_top6, rows, {gate_logits, experts, probs, rows});
        const U count = rows * kExpertsPerToken;
        const auto offsets = subspan(job_metadata, offsetof(ExpertJobs, offsets), sizeof(ExpertJobs::offsets));
        const auto src = subspan(job_metadata, offsetof(ExpertJobs, gathered_src_row), sizeof(ExpertJobs::gathered_src_row));
        const auto remap = subspan(job_metadata, offsetof(ExpertJobs, slot_remap), sizeof(ExpertJobs::slot_remap));
        const auto tiles = subspan(job_metadata, offsetof(ExpertJobs, tiles), sizeof(ExpertJobs::tiles));
        constexpr U tile_capacity = std::tuple_size_v<decltype(ExpertJobs::tiles)> - 1;
        op(KernelId::moe_bucket_top6, 1, {experts, offsets, src, remap, tiles, count, tile_capacity});
        const U active = std::min(count, kRoutedExperts);
        const U groups = active + (count - active) / kMoeTileRows;
        const auto pool_id = w.experts.front().gate.pool;
        const DeviceSpan pool{pool_id, 0, runtime.pool(pool_id).byte_size};
        op(KernelId::w4_moe_prefill_xmx, groups * (kExpertIntermediateSize / 64),
           {n, pool, expert_offsets[layer][0], expert_offsets[layer][1], offsets, tiles, src, moe_gate, moe_up,
            kExpertIntermediateSize, kHiddenSize, count, groups, 1U});
        op(KernelId::swiglu_f16, ceil_div(count * kExpertIntermediateSize, 64),
           {moe_gate, moe_up, moe_gate, count * kExpertIntermediateSize});
        op(KernelId::w4_moe_prefill_xmx, groups * (kHiddenSize / 64),
           {moe_gate, pool, expert_offsets[layer][2], expert_offsets[layer][2], offsets, tiles, src, routed, routed,
            kHiddenSize, kExpertIntermediateSize, count, groups, 0U});
        op(KernelId::moe_merge_f16, ceil_div(rows * kHiddenSize, 64),
           {routed, shared, remap, probs, projection, rows, kHiddenSize});
    }

    void decode_layer(U layer, U end, U blocks, DeviceSpan map, DeviceSpan allow, DeviceSpan qpos, DeviceSpan dest) {
        const auto& w = weights[layer];
        const auto keys = plane(key_cache, layer);
        const auto values = plane(value_cache, layer);
        const auto index = plane(index_cache, layer);
        const auto kbar = plane(kbar_cache, layer);
        op(KernelId::decode_qkv_index, (2 * kHiddenSize + 2 * kHeadDim) / 16,
           {x, w.norm1, w.query, w.key, w.value, w.index_query, w.index_key, k, dest, q, keys, values, index_half}, 128);
        op(KernelId::dash_route_decode, 2,
           {index_half, w.query_norm, w.key_norm, k, dest, index, w.cls, kbar, map, allow, qpos,
            route_ids, route_bias, blocks}, 128);
        kernels::sr_swa_decode(runtime, q, keys, values, map, route_ids, route_bias, qpos,
                                      attention_partials, attention, end, {}, false);
        op(KernelId::fp16_gemv, kHiddenSize / 8, {attention, w.out, x, kHiddenSize, kHiddenSize, 1U});
        const U width = layer ? kSharedIntermediateSize : kDenseIntermediateSize;
        op(KernelId::fp16_gateup_swiglu, (width + (layer ? kRoutedExperts : 0)) / 16,
           {x, w.norm2, w.dense.gate, w.dense.up, gate, width, layer ? w.gate : w.dense.gate, gate_logits}, 128);
        if (layer == 0) {
            op(KernelId::fp16_gemv, kHiddenSize / 8, {gate, w.dense.down, x, kHiddenSize, width, 1U});
            return;
        }
        op(KernelId::fp16_shared_down_route, kHiddenSize / 8 + 1,
           {gate, w.dense.down, shared, width, gate_logits, experts, probs});
        const auto pool_id = w.experts.front().gate.pool;
        const DeviceSpan pool{pool_id, 0, runtime.pool(pool_id).byte_size};
        op(KernelId::w4_gateup_swiglu, kExpertsPerToken * kExpertIntermediateSize / 128,
           {x, w.norm2, pool, expert_offsets[layer][0], expert_offsets[layer][1], experts, moe_gate,
            kExpertIntermediateSize, kHiddenSize}, 128);
        op(KernelId::w4_decode_down, kHiddenSize / 32,
           {moe_gate, pool, expert_offsets[layer][2], experts, shared, probs, x, kExpertIntermediateSize}, 192);
    }

    template<class T, std::size_t N>
    void capture(const std::string& name, std::string_view dtype, const std::array<U, N>& shape,
                 DeviceSpan src) {
        std::size_t count = 1;
        for (U dim : shape) {
            count *= dim;
        }
        std::vector<T> values(count);
        download(src, std::span{values});
        (*golden)(name, dtype, shape, std::as_bytes(std::span{values}));
    }

    void forward(WindowState& window, std::span<const I> ids, U rope_base, U image_end, U blocks,
                 std::span<const VisionOutput> vision, U retained, bool prefill, bool produce_logits) {
        needs_drain = true;
        const U rows = ids.size();
        const U end = window.token_count + rows;
        feed_coordinates(window, ids, rope_base, image_end, prefill, blocks);
        if (model.is_v2()) {
            std::vector<ImageCopy> images;
            if (prefill) {
                prefill_images(window, window.token_count, rows, vision, retained, [&](DeviceSpan src, U row, U) {
                    images.push_back({src, row});
                });
            }
            const auto result_ids = run_v2_forward_rows(ids, prefill, produce_logits, images);
            if (produce_logits) {
                v2_last_id = result_ids.front();
            }
            window.token_count = end;
            return;
        }
        const auto tok = subspan(metadata, offsetof(BatchMetadata, tok), sizeof(host.tok));
        const auto page = subspan(metadata, offsetof(BatchMetadata, page), sizeof(host.page));
        const auto qpos = prefill ? subspan(metadata, offsetof(BatchMetadata, qpos), sizeof(host.qpos))
                                   : subspan(metadata, offsetof(DecodeMetadata, qpos), sizeof(U));
        const auto map = subspan(metadata, offsetof(BatchMetadata, map), sizeof(host.map));
        const auto allow = prefill ? subspan(metadata, offsetof(BatchMetadata, allow), sizeof(host.allow))
                                    : subspan(metadata, offsetof(DecodeMetadata, allow), sizeof(decode_meta.allow));
        const auto dest = prefill ? subspan(metadata, offsetof(BatchMetadata, dst), sizeof(host.dst))
                                   : subspan(metadata, offsetof(DecodeMetadata, dst), sizeof(U));
        if (prefill) {
            op(KernelId::embedding_lookup_f16, ceil_div(rows * kHiddenSize, 64),
               {embedding, subspan(metadata, offsetof(BatchMetadata, ids), sizeof(host.ids)), x, rows, kHiddenSize});
            prefill_images(window, window.token_count, rows, vision, retained, [&](DeviceSpan src, U dest, U count) {
                copy(src, x, identity, subspan(identity, dest * sizeof(U), count * sizeof(U)), count, kMainKvRowBytes);
            });
        } else {
            op(KernelId::decode_embedding, kHiddenSize / 64,
               {embedding, subspan(metadata, offsetof(DecodeMetadata, coords), sizeof(decode_meta.coords)), x, k});
        }
        for (U layer = 0; layer < kLayers; ++layer) {
            if (!prefill) {
                decode_layer(layer, end, blocks, map, allow, qpos, dest);
            } else {
                const auto& w = weights[layer];
                norm(x, w.norm1, n, rows, kHiddenSize, 1);
                gemm(n, w.query, projection, rows, kHiddenSize, kHiddenSize);
                kernels::page2d_rope(runtime, projection, tok, page, q, rows, kHeads, {}, false);
                gemm(n, w.key, projection, rows, kHiddenSize, kHiddenSize);
                kernels::page2d_rope(runtime, projection, tok, page, k, rows, kHeads, {}, false);
                gemm(n, w.value, v, rows, kHiddenSize, kHiddenSize);
                const auto keys = plane(key_cache, layer);
                const auto values = plane(value_cache, layer);
                copy(k, keys, identity, dest, rows, kMainKvRowBytes);
                copy(v, values, identity, dest, rows, kMainKvRowBytes);
                op(KernelId::dash_sanitize_f16, ceil_div(rows * kHiddenSize, 64), {n, projection, rows * kHiddenSize});
                for (U b = 0; b < 2; ++b) {
                    gemm(projection, b ? w.index_key : w.index_query, small, rows, kHeadDim, kHiddenSize);
                    norm(small, b ? w.key_norm : w.query_norm, index_half, rows, kHeadDim, 2);
                    kernels::page2d_rope(runtime, index_half, tok, page, small, rows, 1, {}, false);
                    op(KernelId::dash_index_to_float, ceil_div(rows * kHeadDim, 64),
                       {small, b ? index_float : query_float, rows * kHeadDim});
                }
                copy(index_float, plane(index_cache, layer), identity, dest, rows, kIndexKvRowBytes);
                summarize(layer);
                kernels::dash_route_top12(runtime, query_float, plane(kbar_cache, layer), map,
                                                 allow, qpos, route_ids, route_bias, rows, blocks, {}, false);
                kernels::sr_swa_sparse_attn(runtime, q, keys, values, map, route_ids, route_bias, qpos,
                                                  attention, rows, end, {}, false);
                gemm(attention, w.out, projection, rows, kHiddenSize, kHiddenSize);
                op(KernelId::residual_add_f16, ceil_div(rows * kHiddenSize, 64), {x, projection, x, rows * kHiddenSize});
                norm(x, w.norm2, n, rows, kHiddenSize, 1);
                if (layer == 0) {
                    dense(w.dense, rows, kDenseIntermediateSize, projection);
                } else {
                    moe(layer, rows);
                }
                op(KernelId::residual_add_f16, ceil_div(rows * kHiddenSize, 64), {x, projection, x, rows * kHiddenSize});
            }
            if (golden) {
                const auto name = "layer_" + std::to_string(layer) + (prefill ? "_prefill_" : "_decode_") +
                                  std::to_string(window.token_count);
                const U written_blocks = ceil_div(end, kBlockSize);
                copy(plane(kbar_cache, layer), golden_kbar, map, identity, written_blocks, kIndexKvRowBytes);
                capture<float>(name + "_kbar", "f32", std::array<U, 2>{written_blocks, kHeadDim}, golden_kbar);
                const auto index = prefill ? index_float : subspan(plane(index_cache, layer),
                    std::uint64_t{decode_meta.dst} * kIndexKvRowBytes, kIndexKvRowBytes);
                capture<float>(name + "_index_k", "f32", std::array<U, 2>{rows, kHeadDim}, index);
                capture<I>(name + "_dash_top12_ids", "i32", std::array<U, 2>{rows, kRoutedBlocks}, route_ids);
                capture<float>(name + "_dash_top12_bias", "f32", std::array<U, 2>{rows, kRoutedBlocks}, route_bias);
                capture<std::uint16_t>(name + "_hidden", "f16", std::array<U, 2>{rows, kHiddenSize}, x);
            }
        }
        window.token_count = end;
    }

    I next_token(U last_row, U qpos, bool decode) {
        if (model.is_v2()) {
            return v2_last_id;
        }
        norm(subspan(x, std::uint64_t{last_row} * kMainKvRowBytes, kMainKvRowBytes), final_norm,
             n, 1, kHiddenSize, 1);
        const bool w4 = model.lm_head_dtype() == DType::W4G64_DG2;
        if (decode && !golden) {
            if (w4) {
                op(KernelId::w4_head_partial_max, kVocabSize / kHeadTile, {n, head, logits, kHiddenSize}, 32);
            } else {
                op(KernelId::fp16_head_partial_max, kVocabSize / kHeadTile, {n, head, logits, kVocabSize, kHiddenSize});
            }
            op(KernelId::argmax_pairs, 1, {logits, result, kVocabSize / kHeadTile}, 128);
        } else if (w4) {
            kernels::w4_moe_decode_gemv(runtime, n, {head.pool, 0, runtime.pool(head.pool).byte_size},
                head_offset, identity, identity, logits, 1, kVocabSize, kHiddenSize, {}, false);
        } else {
            op(KernelId::fp16_lm_head_gemv, ceil_div(kVocabSize, 8), {n, head, logits, kVocabSize, kHiddenSize});
        }
        if (!decode || golden)
            op(KernelId::logits_argmax_f16, 1, {logits, result, kVocabSize}, 128);
        I selected = -1;
        runtime.download(result, std::as_writable_bytes(std::span{&selected, 1}));
        needs_drain = false;
        if (selected < 0 || selected >= static_cast<I>(kVocabSize)) {
            throw std::runtime_error("language head did not return a valid token");
        }
        if (golden) {
            capture<std::uint16_t>("logits_" + std::to_string(qpos), "f16", std::array<U, 1>{kVocabSize}, logits);
        }
        return selected;
    }
};

LlmEngine::LlmEngine(Runtime& runtime, const Model& model)
    : impl_(std::make_unique<Impl>(runtime, model)) {}

LlmEngine::~LlmEngine() {
    if (impl_->golden) {
        impl_->golden.reset();
        engine::vision_golden(impl_->runtime, &impl_->golden);
    }
}

void LlmEngine::set_golden_sink(GoldenSink sink) {
    impl_->golden = sink ? std::make_shared<const GoldenSink>(std::move(sink)) : nullptr;
    engine::vision_golden(impl_->runtime, &impl_->golden);
}

std::int32_t LlmEngine::prefill(WindowState& window, std::span<const I> prompt,
                                std::span<const VisionOutput> vision, U max_new_tokens, std::stop_token stop,
                                const WindowState* previous, const std::function<void()>& encode_lookahead) {
    auto& s = *impl_;
    if (!window.block_map.empty() || prompt.empty() || prompt.size() > kPhysicalSlots ||
        prompt.front() != Tokenizer::kBosId || vision.empty() || !max_new_tokens) {
        throw std::invalid_argument("expected an empty window and a page2d prompt");
    }
    U end = 1;
    for (const auto& view : vision) {
        if (!view.token_count || end >= prompt.size() || prompt[end] != Tokenizer::kPageId ||
            view.token_count > prompt.size() - end - 1 ||
            view.embeddings.byte_size < std::uint64_t{view.token_count} * kMainKvRowBytes ||
            !std::ranges::all_of(prompt.subspan(end + 1, view.token_count),
                                 [](I id) { return id == Tokenizer::kImageId; })) {
            throw std::invalid_argument("page marker or image placeholder does not match the visual features");
        }
        end += 1 + view.token_count;
    }
    if (!std::ranges::all_of(prompt.subspan(end), [](I id) {
            return id >= 0 && id < static_cast<I>(kVocabSize) &&
                   id != Tokenizer::kPageId && id != Tokenizer::kImageId;
        })) {
        throw std::invalid_argument("invalid page2d instruction tokens");
    }

    auto splice = plan_splice(window, prompt, previous, max_new_tokens);
    const U free = free_kv_blocks() * kBlockSize;
    if (splice && std::uint64_t{splice->prefix()} + end + splice->text_count + max_new_tokens > free) {
        splice.reset();
    }
    const bool reuse = splice.has_value();
    const U prompt_end = splice ? splice->prefix() + end - 1 : static_cast<U>(prompt.size());
    const U extras = splice ? splice->text_count + 1 : 0;
    const auto required = std::uint64_t{prompt_end} + extras + max_new_tokens;
    if (required > free) {
        throw std::length_error("not enough free KV slots for the requested window");
    }
    if (stop.stop_requested()) {
        throw std::runtime_error("OCR cancelled");
    }

    try {
        s.reserve(window, required, max_new_tokens);
        if (encode_lookahead && (!splice || splice->lookahead_count != 1 + vision.front().token_count)) {
            encode_lookahead();
        }
        window.prompt_ids.clear();
        window.output_ids.clear();
        window.prompt_pages = vision.size() + reuse;
        window.marker_count = 0;
        window.token_count = 0;
        window.prefill_page_counts.assign(window.prompt_pages + 1, 0);
        U image_end = end;
        if (splice) {
            window.prompt_ids.reserve(prompt_end);
            window.prompt_ids.push_back(previous->prompt_ids[splice->marker]);
            window.prompt_ids.insert(window.prompt_ids.end(), previous->prompt_ids.begin() + splice->image_tail,
                                     previous->prompt_ids.begin() + splice->image_end);
            window.prompt_ids.insert(window.prompt_ids.end(), prompt.begin() + 1, prompt.begin() + end);
            image_end = prompt_end;
        } else {
            window.prompt_ids.assign(prompt.begin(), prompt.end());
        }
        const U rope_base = window.page_base - static_cast<U>(reuse);
        s.init_images(window, rope_base);
        if (splice) {
            U copied = 0;
            s.source_slots[copied++] = s.splice_position(*previous, splice->marker);
            for (U i = splice->image_tail; i < splice->image_end; ++i) {
                s.source_slots[copied++] = s.splice_position(*previous, i);
            }
            for (U i = 0; i < splice->lookahead_count; ++i) {
                s.source_slots[copied++] = s.splice_position(*previous, splice->lookahead_start + i);
            }
            s.splice(*previous, window, copied);
            s.resume_prompt(window, copied);
        }
        for (const auto& view : vision) {
            s.runtime.wait_event(view.ready);
        }
        U last_rows = 0;
        while (window.token_count < prompt_end) {
            if (stop.stop_requested()) {
                throw std::runtime_error("OCR cancelled");
            }
            last_rows = std::min(kMaxPrefillRows, prompt_end - window.token_count);
            s.forward(window, std::span{window.prompt_ids}.subspan(window.token_count, last_rows), rope_base,
                      image_end, ceil_div(prompt_end, kBlockSize), vision, reuse, true,
                      !reuse && window.token_count + last_rows == prompt_end);
        }
        if (splice) {
            if (splice->text_count) {
                for (U i = 0; i < splice->text_count; ++i) {
                    s.source_slots[i] = s.splice_position(*previous, splice->text_start + i);
                }
                s.splice(*previous, window, splice->text_count);
            }
            window.marker_count = window.prompt_pages + 1;
            window.decode_page = 1;
            window.decode_token = window.prefill_page_counts[1] + splice->text_count - 1;
            constexpr I marker = Tokenizer::kPageId;
            s.forward(window, std::span{&marker, 1}, rope_base, 0,
                      ceil_div(window.token_count + 1, kBlockSize), {}, 0, false, true);
            last_rows = 1;
        }
        return s.next_token(last_rows - 1, window.token_count - 1, reuse);
    } catch (...) {
        release(window);
        throw;
    }
}

std::int32_t LlmEngine::decode(WindowState& window, I token, std::stop_token stop) {
    if (token < 0 || token >= static_cast<I>(kVocabSize) || token == Tokenizer::kImageId ||
        !window.token_count || window.token_count >= window.block_map.size() * kBlockSize ||
        window.output_ids.size() == window.output_ids.capacity()) {
        throw std::invalid_argument("invalid decode token or exhausted KV reservation");
    }
    if (stop.stop_requested()) {
        throw std::runtime_error("OCR cancelled");
    }
    auto& s = *impl_;
    const U base = window.page_base - static_cast<U>(window.prompt_ids.front() == Tokenizer::kPageId);
    if (s.image_window != &window) {
        s.init_images(window, base);
    }
    s.forward(window, std::span{&token, 1}, base, 0, ceil_div(window.token_count + 1, kBlockSize), {}, 0, false, true);
    window.output_ids.push_back(token);
    return s.next_token(0, window.token_count - 1, true);
}

void LlmEngine::release(WindowState& window) {
    auto& s = *impl_;
    if (s.model.is_v2()) {
        const U id = s.strict_slot(window);
        if (id < kBatchSlots) {
            s.drain();
            s.trim_blocks(id, window.block_map, 0);
            s.slots[id].window = nullptr;
            s.slots[id].active = false;
        }
    } else {
        s.drain();
        for (U block : window.block_map) {
            s.used.reset(block);
        }
    }
    if (s.image_window == &window) {
        s.image_window = nullptr;
    }
    if (s.decode_map_window == &window) {
        s.decode_map_window = nullptr;
    }
    window.block_map.clear();
    window.token_count = 0;
}

void LlmEngine::set_numeric_backend(NumericBackend backend) {
    if (backend == NumericBackend::W4A8) impl_->runtime.require_w4a8();
    impl_->backend = backend;
}

NumericBackend LlmEngine::numeric_backend() const noexcept {
    return impl_->backend;
}

void LlmEngine::set_command_buffer_enabled(bool enabled) noexcept {
    impl_->use_command_buffer = enabled;
}

bool LlmEngine::command_buffer_enabled() const noexcept {
    return impl_->use_command_buffer;
}

U LlmEngine::total_kv_blocks() const noexcept {
    return impl_->model.is_v2() ? kV2KvBlocks : kPhysicalBlocks;
}

std::uint64_t LlmEngine::slot_host_eviction_bytes(U max_tokens) const noexcept {
    const auto blocks = ceil_div(std::min(max_tokens, kV2KvSlots), kBlockSize);
    std::uint64_t bytes = 0;
    for (const auto block_bytes : kHostPlaneBlockBytes) bytes += std::uint64_t{kLayers} * blocks * block_bytes;
    return bytes;
}

U LlmEngine::free_kv_blocks() const noexcept {
    return impl_->model.is_v2() ? impl_->free_blocks.size() : kPhysicalBlocks - impl_->used.count();
}

DeviceSpan LlmEngine::vision_batch_slot_span(U slot_index, std::size_t bytes) const {
    impl_->require_v2();
    const auto offset = (slot_index ? slot_index - 1 : kBatchSlots - 1) * kGlobalVisionBytes;
    const auto capacity = slot_index ? kGlobalVisionBytes : kV2P0VisionOutReserve - offset;
    if (slot_index >= kBatchSlots || bytes > capacity) {
        throw std::out_of_range("vision output exceeds the v2 P0 batch reserve");
    }
    return {0, kV2PoolCapacities[0] - kV2P0VisionOutReserve + offset, bytes};
}

BatchSlotState LlmEngine::allocate_batch_slot(std::uint64_t document_id, U page_id, U max_output_tokens) {
    auto& s = *impl_;
    s.require_v2();
    if (!max_output_tokens) {
        throw std::invalid_argument("a batch slot requires an output token budget");
    }
    BatchSlotState slot;
    slot.document_id = document_id;
    slot.page_id = page_id;
    slot.max_output_tokens = max_output_tokens;
    slot.slot_id = s.acquire_slot();
    slot.generation = s.slots[slot.slot_id].generation;
    return slot;
}

void LlmEngine::release_batch_slot(BatchSlotState& slot) {
    if (!slot.generation) {
        return;
    }
    auto& s = *impl_;
    auto& owner = s.live_slot(slot);
    std::exception_ptr drain_error;
    try {
        s.drain();
    } catch (...) {
        drain_error = std::current_exception();
    }
    s.discard_blocks(slot.slot_id, slot.physical_blocks);
    owner.active = false;
    slot.swapped.reset();
    slot.swapped_out = false;
    slot.finished = true;
    slot.generation = 0;
    if (drain_error) std::rethrow_exception(drain_error);
}

void LlmEngine::evict_slot_to_host(BatchSlotState& slot) {
    auto& s = *impl_;
    s.live_slot(slot);
    if (slot.swapped_out) {
        return;
    }
    s.drain();
    auto swap = std::make_unique<SwappedSlotData>();
    swap->block_count = slot.physical_blocks.size();
    swap->tok_pos = slot.tok_pos;
    swap->output_count = slot.output_count;
    swap->marker_count = slot.marker_count;
    swap->decode_page = slot.decode_page;
    swap->decode_token = slot.decode_token;
    swap->next_id = slot.next_id;
    s.transfer_slot(slot.physical_blocks, *swap, false);
    s.trim_blocks(slot.slot_id, slot.physical_blocks, 0);
    slot.swapped = std::move(swap);
    slot.swapped_out = true;
}

void LlmEngine::restore_slot_from_host(BatchSlotState& slot) {
    auto& s = *impl_;
    s.live_slot(slot);
    if (!slot.swapped_out) {
        return;
    }
    auto& swap = *slot.swapped;
    try {
        s.require_blocks(swap.block_count);
        slot.physical_blocks.reserve(swap.block_count);
        s.claim_blocks(slot.slot_id, slot.physical_blocks, swap.block_count);
        s.needs_drain = true;
        s.transfer_slot(slot.physical_blocks, swap, true);
    } catch (...) {
        try {
            s.drain();
        } catch (...) {
        }
        s.discard_blocks(slot.slot_id, slot.physical_blocks);
        throw;
    }
    slot.tok_pos = swap.tok_pos;
    slot.output_count = swap.output_count;
    slot.marker_count = swap.marker_count;
    slot.decode_page = swap.decode_page;
    slot.decode_token = swap.decode_token;
    slot.next_id = swap.next_id;
    for (U b = 0; b < slot.physical_blocks.size(); ++b) {
        s.block_lengths[slot.physical_blocks[b]] = std::min(kBlockSize, slot.tok_pos - b * kBlockSize);
    }
    slot.swapped.reset();
    slot.swapped_out = false;
}

void LlmEngine::prefill_batch_slot(BatchSlotState& slot, std::span<const I> token_ids,
                                   std::span<const U> rope_tok, std::span<const U> rope_page,
                                   DeviceSpan vision_tokens, U image_token_offset, U image_token_count,
                                   std::stop_token stop) {
    const PrefillSlotRequest request{&slot, token_ids, rope_tok, rope_page, vision_tokens,
                                     image_token_offset, image_token_count};
    prefill_batch_slots(std::span{&request, 1}, stop);
}

void LlmEngine::prefill_batch_slots(std::span<const PrefillSlotRequest> requests, std::stop_token stop) {
    auto& s = *impl_;
    s.require_v2();
    if (requests.size() > kBatchSlots) {
        throw std::invalid_argument("too many v2 prefill slots");
    }
    check_stop(stop);
    std::bitset<kBatchSlots> seen;
    U required = 0;
    for (const auto& request : requests) {
        const auto tokens = request.token_ids.size();
        const auto image_bytes = std::uint64_t{request.image_token_count} * kMainKvRowBytes;
        if (!request.slot) {
            throw std::invalid_argument("missing v2 prefill slot");
        }
        const auto& slot = *request.slot;
        s.live_slot(slot);
        if (seen.test(slot.slot_id) || slot.swapped_out || slot.finished || slot.tok_pos || !tokens ||
            tokens > kV2KvSlots || request.rope_tok.size() != tokens || request.rope_page.size() != tokens ||
            request.image_token_offset > tokens || request.image_token_count > tokens - request.image_token_offset ||
            (request.image_token_count && (request.vision_tokens.pool != 0 ||
                                           request.vision_tokens.byte_size < image_bytes)) ||
            std::ranges::any_of(request.token_ids, [](I id) { return id < 0 || id >= static_cast<I>(kVocabSize); })) {
            throw std::invalid_argument("invalid v2 batch prompt, coordinates or vision span");
        }
        seen.set(slot.slot_id);
        required += ceil_div(tokens, kBlockSize);
    }
    s.require_blocks(required);

    std::array<U, kBatchSlots> page_counts{};
    std::array<I, kBatchSlots> next_ids{};
    try {
        for (U i = 0; i < requests.size(); ++i) {
            const auto& request = requests[i];
            auto& slot = *request.slot;
            auto& owner = s.slots[slot.slot_id];
            const U tokens = request.token_ids.size();
            const U blocks = ceil_div(tokens, kBlockSize);
            const U pages = std::max<U>(1, std::ranges::count(request.token_ids, Tokenizer::kPageId));
            page_counts[i] = pages;
            slot.physical_blocks.reserve(blocks);
            owner.image_pages.assign(blocks, {kNoPage, 0});
            owner.page_tokens.assign(pages + 1, 0);
            slot.block_page_id.assign(blocks, kNoPage);
            slot.image_block_mask.fill(0);
            const auto first_page = std::ranges::find(request.token_ids, Tokenizer::kPageId);
            owner.rope_base = first_page != request.token_ids.end() &&
                request.rope_page[first_page - request.token_ids.begin()]
                ? request.rope_page[first_page - request.token_ids.begin()] - 1 : 0;
            const U image_end = request.image_token_offset + request.image_token_count;
            for (U pos = 0; pos < tokens; ++pos) {
                const U page = request.rope_page[pos];
                if (page > owner.rope_base && page - owner.rope_base <= pages) {
                    auto& count = owner.page_tokens[page - owner.rope_base];
                    count = std::max(count, request.rope_tok[pos] + 1);
                }
                if (pos >= request.image_token_offset && pos < image_end) {
                    const U b = pos / kBlockSize;
                    auto& [first, last] = owner.image_pages[b];
                    first = std::min(first, page);
                    last = std::max(last, page);
                    slot.image_block_mask[b / 32] |= 1U << (b % 32);
                    slot.block_page_id[b] = first;
                }
            }
            s.claim_blocks(slot.slot_id, slot.physical_blocks, blocks);
        }

        std::array<I, kMaxPrefillRows> tokens;
        for (U i = 0, begin = 0; i < requests.size();) {
            check_stop(stop);
            const U first_request = i;
            U rows = 0, image_count = 0, completed = 0;
            std::array<ImageCopy, kBatchSlots> images;
            std::array<U, kBatchSlots> last_rows;
            while (i < requests.size() && rows < kMaxPrefillRows) {
                const auto& request = requests[i];
                const U remaining = request.token_ids.size() - begin;
                if (rows && (remaining > kMaxPrefillRows - rows ||
                    use_int8_attention_splitk(rows + remaining) != use_int8_attention_splitk(rows) ||
                    use_int8_attention_splitk(rows + remaining) != use_int8_attention_splitk(remaining))) {
                    break;
                }
                const U count = std::min(remaining, kMaxPrefillRows - rows);
                const U end = begin + count;
                std::ranges::copy(request.token_ids.subspan(begin, count), tokens.begin() + rows);
                for (U j = begin; j < end; ++j) {
                    s.batch_row(*request.slot, rows + j - begin, j, request.rope_tok[j], request.rope_page[j]);
                }
                const U image_first = std::max(begin, request.image_token_offset);
                const U image_end = std::min(end, request.image_token_offset + request.image_token_count);
                if (image_first < image_end) {
                    images[image_count++] = {subspan(request.vision_tokens,
                        std::uint64_t{image_first - request.image_token_offset} * kMainKvRowBytes,
                        std::uint64_t{image_end - image_first} * kMainKvRowBytes), rows + image_first - begin};
                }
                rows += count;
                begin = end;
                if (count == remaining) {
                    last_rows[completed++] = rows - 1;
                    ++i;
                    begin = 0;
                }
            }
            s.run_v2_forward_rows(std::span{tokens}.first(rows), true, false, std::span{images}.first(image_count));
            if (completed) {
                for (U j = 0; j < completed; ++j) {
                    s.runtime.enqueue_copy_buffer(
                        subspan(s.x, std::uint64_t{last_rows[j]} * kMainKvRowBytes, kMainKvRowBytes),
                        subspan(s.projection, std::uint64_t{j} * kMainKvRowBytes, kMainKvRowBytes), kMainKvRowBytes);
                }
                s.v2_head(s.projection, completed);
                std::ranges::copy(s.read_v2_head(completed), next_ids.begin() + first_request);
            }
        }
    } catch (...) {
        try {
            s.drain();
        } catch (...) {
        }
        for (const auto& request : requests) {
            auto& slot = *request.slot;
            s.discard_blocks(slot.slot_id, slot.physical_blocks);
            slot.image_block_mask.fill(0);
            slot.block_page_id.clear();
        }
        throw;
    }

    for (U i = 0; i < requests.size(); ++i) {
        const auto& request = requests[i];
        auto& slot = *request.slot;
        const U rope_base = s.slots[slot.slot_id].rope_base;
        slot.tok_pos = request.token_ids.size();
        slot.next_id = next_ids[i];
        slot.prompt_page_count = page_counts[i];
        slot.marker_count = page_counts[i];
        slot.decode_page = request.rope_page.back() > rope_base ? request.rope_page.back() - rope_base : 0;
        slot.decode_token = request.rope_tok.back();
    }
}

void LlmEngine::decode_batch(std::span<BatchSlotState*> active, std::stop_token stop) {
    if (active.size() > kBatchSlots) {
        throw std::invalid_argument("invalid v2 decode batch");
    }
    std::array<Draft, kBatchSlots> suffixes{};
    std::array<VerifyResult, kBatchSlots> out{};
    verify_after_next(active, std::span{suffixes}.first(active.size()), std::span{out}.first(active.size()), stop);
}

std::optional<I> LlmEngine::decode_solo_with_penalties(BatchSlotState& slot, std::span<const I> banned_tokens,
                                                      std::stop_token stop) {
    auto& s = *impl_;
    s.live_slot(slot);
    check_stop(stop);
    I id = slot.next_id;
    if (id == Tokenizer::kBosId || std::ranges::find(banned_tokens, id) != banned_tokens.end()) {
        s.needs_drain = true;
        if (s.backend == NumericBackend::W4A8) {
            kernels::w4a8_batched_xmx(s.runtime, s.v2.a8, s.v2.a_scale, s.head, s.logits, 1,
                                      kVocabSize, kHiddenSize);
        } else {
            kernels::w4_batched_xmx(s.runtime, s.n, s.head, s.logits, 1, kVocabSize, kHiddenSize);
        }
        std::vector<std::uint16_t> scores(kVocabSize);
        s.download(s.logits, std::span{scores});
        const auto selected = best_finite_unbanned_token(scores, banned_tokens);
        if (!selected) return std::nullopt;
        slot.next_id = id = *selected;
        slot.finish_if_done();
        if (slot.finished) return id;
    }
    const U blocks = ceil_div(slot.tok_pos + 1, kBlockSize);
    if (blocks > slot.physical_blocks.size()) {
        s.require_blocks(1);
        slot.physical_blocks.reserve(blocks);
        s.claim_blocks(slot.slot_id, slot.physical_blocks, blocks);
    }
    auto state = cursor(slot);
    s.consume(slot, state, id);
    s.batch_decode_row(slot, state, 0, slot.tok_pos);
    const std::span<const I> token{&id, 1};
    const I next = s.run_v2_forward_rows(token, false, true, {}, true).front();
    s.commit(slot, state, token, next);
    if (next == -1) return std::nullopt;
    return next;
}

void LlmEngine::verify_tokens(std::span<BatchSlotState*> active, std::span<const Draft> drafts,
                              std::span<VerifyResult> out, std::stop_token stop) {
    if (drafts.empty() && out.empty()) {
        decode_batch(active, stop);
        return;
    }
    if (active.size() > kBatchSlots || drafts.size() != active.size() || out.size() != active.size()) {
        throw std::invalid_argument("invalid v2 decode batch");
    }
    std::array<Draft, kBatchSlots> suffixes{};
    for (U i = 0; i < active.size(); ++i) {
        const auto* slot = active[i];
        if (!slot || slot->finished || slot->swapped_out || terminal(*slot, cursor(*slot), slot->next_id)) {
            continue;
        }
        const auto& draft = drafts[i];
        if (draft.count > draft.ids.size() ||
            std::ranges::any_of(std::span{draft.ids}.first(draft.count), [](I id) {
                return id < 0 || id >= static_cast<I>(kVocabSize);
            })) {
            throw std::invalid_argument("decode slot has an invalid draft");
        }
        if (draft.count && draft.ids.front() == slot->next_id) {
            suffixes[i].count = draft.count - 1;
            std::ranges::copy(std::span{draft.ids}.subspan(1, suffixes[i].count), suffixes[i].ids.begin());
        }
    }
    verify_after_next(active, std::span{suffixes}.first(active.size()), out, stop);
    for (U i = 0; i < out.size(); ++i) {
        auto& result = out[i];
        if (result.emitted && drafts[i].count && result.ids.front() == drafts[i].ids.front()) {
            result.accepted = result.emitted;
        }
    }
}

void LlmEngine::verify_after_next(std::span<BatchSlotState*> active, std::span<const Draft> suffixes,
                                  std::span<VerifyResult> out, std::stop_token stop) {
    auto& s = *impl_;
    s.require_v2();
    if (active.size() > kBatchSlots || suffixes.size() != active.size() || out.size() != active.size()) {
        throw std::invalid_argument("invalid v2 verification batch");
    }
    check_stop(stop);
    static_assert(Draft{}.ids.size() <= kBlockSize);
    struct Work {
        BatchSlotState* slot;
        U index, count, first, kept;
        U extra_block = kNoBlock;
        I next;
        std::array<DecodeCursor, Draft{}.ids.size()> after;
        std::array<I, Draft{}.ids.size()> ids;
    };
    std::array<Work, kBatchSlots> work{};
    std::bitset<kBatchSlots> seen;
    U count = 0, rows = 0, required = 0;
    for (U i = 0; i < active.size(); ++i) {
        auto* slot = active[i];
        if (!slot || slot->finished) {
            continue;
        }
        s.live_slot(*slot);
        if (seen.test(slot->slot_id)) {
            throw std::invalid_argument("duplicate slot in v2 verification batch");
        }
        seen.set(slot->slot_id);
        if (slot->swapped_out) {
            continue;
        }
        if (!slot->tok_pos || slot->next_id < 0 || slot->next_id >= static_cast<I>(kVocabSize)) {
            throw std::invalid_argument("verification slot has no authoritative token");
        }

        auto& item = work[count++];
        item.slot = slot;
        item.index = i;
        item.next = slot->next_id;
        auto state = cursor(*slot);
        if (terminal(*slot, state, item.next) ||
            slot->tok_pos >= kV2KvSlots || slot->output_count >= slot->max_output_tokens) {
            continue;
        }

        if (suffixes[i].count >= suffixes[i].ids.size()) {
            throw std::invalid_argument("verification slot has too many suffix tokens");
        }
        const U proposed = 1 + suffixes[i].count;
        for (U j = 0; j < proposed; ++j) {
            const I id = j ? suffixes[i].ids[j - 1] : slot->next_id;
            if (id < 0 || id >= static_cast<I>(kVocabSize)) {
                throw std::invalid_argument("verification slot has an invalid suffix");
            }
            if (terminal(*slot, state, id)) {
                break;
            }
            s.consume(*slot, state, id);
            state.finished |= slot->tok_pos + j + 1 == kV2KvSlots;
            item.ids[j] = id;
            item.after[j] = state;
            ++item.count;
            if (state.finished) {
                break;
            }
        }
        rows += item.count;
        required += ceil_div(slot->tok_pos + item.count, kBlockSize) - slot->physical_blocks.size();
    }
    if (rows > kBatchSlots) {
        throw std::length_error("too many rows in v2 verification packet");
    }
    s.require_blocks(required);

    const auto items = std::span{work}.first(count);
    std::ranges::sort(items, {}, [](const Work& item) { return item.slot->slot_id; });
    for (const auto& item : items) {
        auto& slot = *item.slot;
        if (item.count) {
            slot.physical_blocks.reserve(ceil_div(slot.tok_pos + item.count, kBlockSize));
            slot.generated_tokens.reserve(slot.generated_tokens.size() + item.count);
        }
    }

    std::array<I, kBatchSlots> candidates;
    std::array<U, kBatchSlots> dirty;
    U dirty_count = 0;
    const auto repair_tail = [&](const BatchSlotState& slot, U pos) {
        if (const U valid = pos % kBlockSize) {
            const U block = s.v2_host->table[slot.slot_id][pos / kBlockSize];
            s.block_lengths[block] = valid;
            dirty[dirty_count++] = block;
        }
    };
    const auto release_extra = [&](Work& item) {
        if (item.extra_block != kNoBlock) {
            s.release_block(item.slot->slot_id, item.slot->physical_blocks.size());
            item.extra_block = kNoBlock;
        }
    };

    try {
        U row = 0;
        for (auto& item : items) {
            if (!item.count) continue;
            const auto& slot = *item.slot;
            item.first = row;
            if (ceil_div(slot.tok_pos + item.count, kBlockSize) > slot.physical_blocks.size()) {
                item.extra_block = s.claim_block(slot.slot_id, slot.physical_blocks.size());
            }
            for (U j = 0; j < item.count; ++j, ++row) {
                candidates[row] = item.ids[j];
                s.batch_decode_row(slot, item.after[j], row, slot.tok_pos + j);
            }
        }
        const auto predictions = s.run_v2_forward_rows(std::span{candidates}.first(rows), false, true);
        for (auto& item : items) {
            if (!item.count) continue;
            const auto& slot = *item.slot;
            item.kept = 1;
            item.next = predictions[item.first];
            while (item.kept < item.count && !terminal(slot, item.after[item.kept - 1], item.next) &&
                   item.ids[item.kept] == item.next) {
                item.next = predictions[item.first + item.kept++];
            }
            if (item.kept < item.count) {
                const U pos = slot.tok_pos + item.kept;
                if (ceil_div(pos, kBlockSize) == slot.physical_blocks.size()) {
                    release_extra(item);
                }
                repair_tail(slot, pos);
            }
        }
        s.rebuild_v2(std::span{dirty}.first(dirty_count), true);
    } catch (...) {
        bool drained = false;
        try {
            s.drain();
            drained = true;
        } catch (...) {
        }
        dirty_count = 0;
        for (auto& item : items) {
            release_extra(item);
            if (item.count) repair_tail(*item.slot, item.slot->tok_pos);
        }
        if (drained) s.rebuild_v2(std::span{dirty}.first(dirty_count), true);
        throw;
    }

    std::ranges::fill(out, VerifyResult{});
    for (const auto& item : items) {
        auto& slot = *item.slot;
        if (!item.kept) {
            slot.finish_if_done();
            continue;
        }
        if (item.extra_block != kNoBlock) slot.physical_blocks.push_back(item.extra_block);
        const auto ids = std::span{item.ids}.first(item.kept);
        s.commit(slot, item.after[item.kept - 1], ids, item.next);
        auto& result = out[item.index];
        std::ranges::copy(ids, result.ids.begin());
        result.emitted = item.kept;
        result.accepted = result.draft_accepted = item.kept - 1;
    }
    for (U i = 0; i < out.size(); ++i) {
        if (active[i]) {
            out[i].finished = active[i]->finished;
            out[i].truncated = active[i]->truncated;
        }
    }
}

}
