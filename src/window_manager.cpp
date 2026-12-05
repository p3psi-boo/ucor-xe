#include "ucor/window_manager.hpp"

#include "resource_budget.hpp"

#include "ucor/drafter.hpp"
#include "ucor/tokenizer.hpp"
#include "ucor/uocr_loader.hpp"
#include "ucor/vision_encoder.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <deque>
#include <cstdlib>
#include <exception>
#include <future>
#include <iostream>
#include <list>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace ucor {

namespace {

using U = std::uint32_t;
using I = std::int32_t;

constexpr U kPagePromptTokens = 1 + VisionEncoder::kGlobalTokens;
constexpr U kSpliceBudget = 1 + 2 * LlmEngine::kLocalTokens + LlmEngine::kBlockSize;
constexpr U kSlots = LlmEngine::kPhysicalSlots;
constexpr U kRowBytes = LlmEngine::kMainKvRowBytes;
constexpr U kRetryTokens = 12288;
constexpr U kPrefillRows = 768;
constexpr U kDraftHistoryPages = 64;
thread_local bool parse_stage_stats = [] {
    const auto* stats = std::getenv("UCOR_XE_STATS");
    return stats && std::string_view(stats) == "1";
}();

struct ParseStats {
    using Clock = std::chrono::steady_clock;
    Clock::duration vision{}, prefill{}, decode{};
    std::uint64_t steps = 0, tokens = 0, draft_accepted = 0;

    Clock::time_point start() const {
        return parse_stage_stats ? Clock::now() : Clock::time_point{};
    }

    void add(Clock::duration& stage, Clock::time_point started) const {
        if (parse_stage_stats) stage += Clock::now() - started;
    }

    void print(const Runtime& runtime) const {
        if (!parse_stage_stats) return;
        const auto graph = runtime.graph_stats();
        using Ms = std::chrono::duration<double, std::milli>;
        std::cerr << "stage_ms vision=" << Ms(vision).count() << " prefill=" << Ms(prefill).count()
                  << " decode=" << Ms(decode).count() << " steps=" << steps << " tokens=" << tokens
                  << " draft_acc=" << draft_accepted << " backend=" << runtime.backend_name()
                  << " graph_rec=" << graph.records << " graph_rep=" << graph.replays
                  << " graph_fb=" << graph.fallbacks << '\n';
    }
};

U additional_kv_blocks(U tokens, U allocated) {
    const U block_size = LlmEngine::kBlockSize;
    const U total = (tokens + block_size - 1) / block_size;
    return total > allocated ? total - allocated : 0;
}

U trim_truncated_page(BatchSlotState& slot, U page_count, std::size_t minimum = 256) {
    auto& tokens = slot.generated_tokens;
    U trimmed = 0;
    for (std::size_t period = 1; period <= 64 && period < tokens.size(); ++period) {
        auto loop_start = tokens.size() - period;
        while (loop_start && tokens[loop_start - 1] == tokens[loop_start + period - 1]) --loop_start;
        const auto repeated = tokens.size() - (loop_start + period);
        if (repeated < std::max(minimum, 4 * period)) continue;
        trimmed = repeated;
        tokens.resize(loop_start + period);
        break;
    }
    if (slot.truncated || trimmed) {
        std::cerr << "OCR output shortened: page=" << slot.page_id + 1 << '/' << page_count
                  << " output_count=" << slot.output_count << " tok_pos=" << slot.tok_pos
                  << " trimmed=" << trimmed << " kept=" << tokens.size() << '\n';
    }
    return trimmed;
}

constexpr bool can_ban_for_repetition(I id) {
    return id > 2 && id < Tokenizer::kImageId;
}

static_assert(std::ranges::none_of(std::array<I, 3>{128828, 128829, 128830}, can_ban_for_repetition));

std::vector<I> repetition_bans(std::span<const I> tokens) {
    const auto recent = tokens.last(std::min<std::size_t>(tokens.size(), 256));
    std::vector<I> banned;
    const auto add = [&](I id) {
        if (can_ban_for_repetition(id) && std::ranges::find(banned, id) == banned.end()) banned.push_back(id);
    };
    for (std::size_t i = 0; i + 3 < recent.size(); ++i) {
        if (std::ranges::equal(recent.subspan(i, 3), recent.last(3))) add(recent[i + 3]);
    }
    for (std::size_t period = 1; period <= 3; ++period) {
        if (recent.size() >= 3 * period &&
            std::ranges::equal(recent.last(3 * period).first(2 * period), recent.last(2 * period))) {
            add(recent[recent.size() - period]);
        }
    }
    return banned;
}

struct IndependentPagePrompt {
    static constexpr U image_offset = 2;
    std::vector<I> ids;
    std::vector<U> rope_token, rope_page;

    IndependentPagePrompt(U image_tokens, std::span<const I> instruction)
        : ids{Tokenizer::kBosId, Tokenizer::kPageId} {
        const U instruction_offset = image_offset + image_tokens;
        ids.insert(ids.end(), image_tokens, Tokenizer::kImageId);
        ids.insert(ids.end(), instruction.begin(), instruction.end());
        rope_token.resize(ids.size());
        std::iota(rope_token.begin() + 1, rope_token.begin() + instruction_offset, 0U);
        std::iota(rope_token.begin() + instruction_offset, rope_token.end(), 1U);
        rope_page.resize(ids.size());
        std::fill(rope_page.begin() + 1, rope_page.begin() + instruction_offset, 1U);
    }

    PrefillSlotRequest request(const Runtime& runtime, BatchSlotState& slot, const VisionOutput& features) const {
        runtime.wait_event(features.ready);
        return {&slot, ids, rope_token, rope_page, features.embeddings, image_offset, features.token_count};
    }
};

struct PagePrefill {
    U vision_slot;
    IndependentPagePrompt prompt;
    PrefillCursor cursor;

    PagePrefill(U index, const Runtime& runtime, BatchSlotState& slot, const VisionOutput& features,
                std::span<const I> instruction)
        : vision_slot(index), prompt(features.token_count, instruction),
          cursor{prompt.request(runtime, slot, features)} {}
};

struct BatchPage {
    PageSize size;
    BatchSlotState slot;
    std::optional<PagePrefill> prefill;
};

struct CompletedPage {
    PageResult result;
    PageSize size;
};

struct RetryPage {
    CompletedPage original;
    std::size_t content_size;
};

class RasterQueue {
public:
    RasterQueue(const PageSource& source, U first, U end, U concurrency, std::stop_token stop)
        : source_(source), next_(first), end_(end), concurrency_(concurrency), stop_(stop) {}

    PageRgb8 take() {
        if (stop_.stop_requested()) throw std::runtime_error("OCR cancelled");
        if (concurrency_ == 1) return source_(next_++);
        while (next_ < end_ && pending_.size() < concurrency_) {
            pending_.push_back(std::async(std::launch::async, [this, index = next_++] {
                return source_(index);
            }));
        }
        auto page = pending_.front().get();
        pending_.pop_front();
        return page;
    }

private:
    const PageSource& source_;
    U next_, end_, concurrency_;
    std::stop_token stop_;
    std::deque<std::future<PageRgb8>> pending_;
};

WindowConfig validate(WindowConfig config, const Model& model) {
    if (!config.pages_per_window || config.lookahead_pages > 1 ||
        !config.max_new_tokens || config.max_new_tokens >= kSlots) {
        throw std::invalid_argument("window config requires owned pages, at most one lookahead and a KV token budget");
    }
    config.batch_pages = config.batch_pages_for(model);
    return config;
}

}

U WindowConfig::batch_pages_for(const Model& model) const {
    if (!model.has_batched_kv()) return 0;
    const U capacity = model.is_v3() ? kV3BatchSlots : kV2BatchSlots;
    if (batch_pages > capacity) {
        throw std::invalid_argument(model.is_v3() ? "--batch-pages must be 1..64 for a v3 model"
                                                  : "--batch-pages must be 1..16 for a v2 model");
    }
    return batch_pages ? batch_pages : model.is_v3() ? capacity : capacity - 1;
}

namespace engine {

std::size_t layout_content_size(std::string_view raw);

void enable_parse_stage_stats() {
    parse_stage_stats = true;
}

void prefill_independent_page(const Runtime& runtime, LlmEngine& llm, BatchSlotState& slot, const VisionOutput& features,
                              std::span<const I> instruction, std::stop_token stop) {
    const IndependentPagePrompt prompt(features.token_count, instruction);
    const auto request = prompt.request(runtime, slot, features);
    llm.prefill_batch_slot(slot, request.token_ids, request.rope_tok, request.rope_page,
                          request.vision_tokens, request.image_token_offset, request.image_token_count, stop);
}

}

struct WindowManager::Impl {
    Runtime& runtime;
    const Tokenizer& tokenizer;
    WindowConfig config;
    bool batched_kv;
    VisionEncoder vision;
    LlmEngine llm;
    std::vector<I> instruction;
    std::size_t token_bytes;
    std::uint64_t next_document = 0;
    std::mutex parsing;

    Impl(Runtime& rt, const Model& model, const Tokenizer& tok, WindowConfig settings)
        : runtime(rt), tokenizer(tok), config(validate(settings, model)), batched_kv(model.has_batched_kv()),
          vision(rt, model), llm(rt, model), instruction(tok.encode("Multi page parsing.")),
          token_bytes(tok.max_decoded_token_bytes()) {
        vision.set_command_buffer_enabled(config.enable_command_buffer);
        if (batched_kv) {
            llm.set_numeric_backend(config.numeric_backend);
            llm.set_command_buffer_enabled(config.enable_command_buffer);
        }
    }

    engine::EngineLimits batch_limits(U document_pages, bool golden) const {
        const auto prompt_tokens = vision.max_token_count(document_pages) + instruction.size() +
                                   IndependentPagePrompt::image_offset;
        const auto eviction = llm.slot_host_eviction_bytes(prompt_tokens + config.max_new_tokens + Draft{}.ids.size());
        const auto text_bytes = config.max_new_tokens * token_bytes;
        const auto page_host = eviction + sizeof(SwappedSlotData) +
                              3 * config.max_new_tokens * sizeof(I) + 2 * text_bytes +
                              (config.enable_speculative ? Drafter::page_host_bytes(config.max_new_tokens, text_bytes) : 0);
        const auto retry_host = sizeof(std::uint16_t) * LlmEngine::kVocabSize + sizeof(I) * (kRetryTokens + 2 * 256) +
                                3 * kRetryTokens * token_bytes;
        const auto prompt_host = (2 * sizeof(I) + 2 * sizeof(U)) * prompt_tokens;
        return {config.enable_speculative ? std::min(config.batch_pages, llm.max_batch_slots() - 1) : config.batch_pages,
                false, 0,
                vision.transient_host_bytes(document_pages, golden) + retry_host,
                page_host + prompt_host + sizeof(BatchPage) + sizeof(VisionOutput) + 2 * sizeof(CompletedPage)};
    }

    PageResult decode_page(BatchSlotState& slot) const {
        auto& tokens = slot.generated_tokens;
        std::erase_if(tokens, [](I id) {
            return id == Tokenizer::kBosId || id == Tokenizer::kEosId ||
                   id == Tokenizer::kPageId || id == Tokenizer::kImageId;
        });
        return {slot.page_id, tokenizer.decode(tokens), PageStatus::ok, slot.output_count};
    }

    CompletedPage retry_page(RetryPage retry, BatchSlotState& slot, std::uint64_t document, U page_count,
                             U document_pages, const PageSource& source, std::stop_token stop, ParseStats& stats) {
        const U page_id = retry.original.result.page_index;
        const auto vision_start = stats.start();
        auto page = RasterQueue(source, page_id, page_id + 1, 1, stop).take();
        if (stop.stop_requested()) return std::move(retry.original);
        const auto image_tokens = vision.token_count(page, document_pages);
        const auto reserved_tokens = image_tokens + IndependentPagePrompt::image_offset + instruction.size() + 64;
        const auto kv_slots = llm.free_kv_blocks() * LlmEngine::kBlockSize;
        const U available_kv_slots = kv_slots > reserved_tokens ? kv_slots - reserved_tokens : 0;
        const auto retry_budget = std::min(kRetryTokens, available_kv_slots);
        if (!retry_budget || (!retry.original.result.trimmed_tokens && retry_budget <= config.max_new_tokens)) {
            return std::move(retry.original);
        }

        const auto output = llm.vision_batch_slot_span(0, std::size_t{image_tokens} * kRowBytes);
        const auto features = vision.encode(page, document_pages, output);
        runtime.wait_event(features.ready);
        stats.add(stats.vision, vision_start);
        const auto prefill_start = stats.start();
        slot = llm.allocate_batch_slot(document, page_id, retry_budget);
        engine::prefill_independent_page(runtime, llm, slot, features, instruction, stop);
        stats.add(stats.prefill, prefill_start);
        slot.finish_if_done();
        slot.generated_tokens.reserve(retry_budget);

        const auto decode_start = stats.start();
        bool no_candidate = false;
        while (!slot.finished && !stop.stop_requested()) {
            no_candidate = !llm.decode_solo_with_penalties(slot, repetition_bans(slot.generated_tokens), stop);
            ++stats.steps;
            if (no_candidate) break;
        }
        stats.add(stats.decode, decode_start);
        if (stop.stop_requested()) return std::move(retry.original);
        stats.tokens += slot.output_count;
        const auto trimmed = trim_truncated_page(slot, page_count, 12);
        auto result = decode_page(slot);
        result.trimmed_tokens = trimmed;
        const auto effective = engine::layout_content_size(result.markdown);
        if (!no_candidate && slot.finished && !slot.truncated && !trimmed && effective &&
            effective >= retry.content_size) {
            result.status = PageStatus::recovered;
            std::cerr << "OCR page retry succeeded: page=" << page_id + 1
                      << " output_count=" << slot.output_count << '\n';
        } else {
            if (no_candidate || effective <= retry.content_size) result = std::move(retry.original.result);
            result.status = PageStatus::degraded;
            if (no_candidate) result.warning = "page retry had no finite token candidate";
            else if (!effective) result.warning = "page retry returned no content";
            else if (slot.truncated || trimmed) result.warning = "page truncated after recovery retry";
            else result.warning = "page retry returned less content than the original";
        }
        result.retried = true;
        llm.release_batch_slot(slot);
        return {std::move(result), retry.original.size};
    }

    void decode_ready(std::list<BatchPage>& inflight, Drafter* drafter, U prefill_blocks, bool released,
                      std::stop_token stop, ParseStats& stats) {
        std::array<BatchSlotState*, kV3BatchSlots> residents{};
        U count = 0, base_blocks = prefill_blocks;
        bool has_decoding = false;
        for (auto& page : inflight) {
            if (page.prefill) continue;
            has_decoding = true;
            auto& slot = page.slot;
            if (slot.swapped_out) continue;
            residents[count++] = &slot;
            base_blocks += additional_kv_blocks(slot.tok_pos + 1, slot.physical_blocks.size());
        }
        if (!has_decoding) return;

        if (released || !count) {
            for (auto& page : inflight) {
                auto& slot = page.slot;
                if (!slot.swapped_out) continue;
                const U blocks = slot.swapped->block_count;
                const U extra = additional_kv_blocks(slot.tok_pos + 1, blocks);
                if (base_blocks + blocks + extra > llm.free_kv_blocks()) continue;
                llm.restore_slot_from_host(slot);
                residents[count++] = &slot;
                base_blocks += extra;
            }
        }
        while (count && base_blocks > llm.free_kv_blocks()) {
            auto& slot = *residents[--count];
            base_blocks -= additional_kv_blocks(slot.tok_pos + 1, slot.physical_blocks.size());
            llm.evict_slot_to_host(slot);
        }
        if (!count) {
            if (std::ranges::none_of(inflight, [](const auto& page) { return page.prefill.has_value(); })) {
                throw std::length_error("not enough free KV blocks to resume OCR");
            }
            return;
        }

        const auto decode_start = stats.start();
        const auto active = std::span{residents}.first(count);
        if (drafter) decode_with_drafts(active, *drafter, llm.free_kv_blocks() - base_blocks, stop, stats);
        else llm.decode_batch(active, stop);
        stats.add(stats.decode, decode_start);
        ++stats.steps;
    }

    void parse_batch(U page_count, U document_pages, const PageSource& source, const SegmentPlanner& planner,
                     const PageSink& sink, std::stop_token stop, ParseStats& stats, bool golden) {
        const auto limits = batch_limits(document_pages, golden);
        const auto document = ++next_document;
        const U prompt_blocks = additional_kv_blocks(vision.max_token_count(document_pages) + instruction.size() +
                                                      IndependentPagePrompt::image_offset, 0);
        std::optional<Drafter> drafter;
        if (config.enable_speculative) drafter.emplace(tokenizer).reset_document(llm.max_batch_slots());

        U next_admit = 0, next_emit = 0, max_inflight = limits.max_segment_pages;
        std::list<BatchPage> inflight;
        std::bitset<kV3BatchSlots> vision_slots;
        std::map<U, CompletedPage> completed;
        std::deque<RetryPage> retry_pages;
        BatchSlotState retry_slot;

        const auto emit_completed = [&] {
            const U first = next_emit;
            while (!stop.stop_requested()) {
                const auto page = completed.find(next_emit);
                if (page == completed.end()) break;
                sink(std::move(page->second.result), page->second.size);
                completed.erase(page);
                ++next_emit;
            }
            if (drafter && next_emit > first && next_emit > kDraftHistoryPages) {
                drafter->prune_history(next_emit - kDraftHistoryPages);
            }
        };
        const auto release_slots = [&] {
            const auto release = [&](BatchSlotState& slot) {
                try {
                    llm.release_batch_slot(slot);
                } catch (...) {
                }
            };
            release(retry_slot);
            for (auto& page : inflight) release(page.slot);
        };

        try {
            while (next_emit < page_count && !stop.stop_requested()) {
                bool released = false;
                for (auto it = inflight.begin(); it != inflight.end();) {
                    auto& [size, slot, prefill] = *it;
                    if (prefill) {
                        ++it;
                        continue;
                    }
                    slot.finish_if_done();
                    if (!slot.finished) {
                        ++it;
                        continue;
                    }
                    stats.tokens += slot.output_count;
                    if (drafter) {
                        if (!slot.truncated) drafter->publish_completed_page(slot.page_id, slot.generated_tokens);
                        drafter->clear_slot(slot.slot_id);
                    }

                    const U trimmed = slot.truncated ? trim_truncated_page(slot, page_count) : 0;
                    const auto kept = slot.generated_tokens.size();
                    auto result = decode_page(slot);
                    const bool retry = slot.truncated && (!trimmed || trimmed * 2 >= slot.output_count || kept < 64);
                    if (slot.truncated) {
                        result.status = PageStatus::degraded;
                        result.trimmed_tokens = trimmed;
                        result.warning = trimmed ? "page output truncated after removing trailing repetition loop"
                                                 : "page output truncated at the generation limit";
                    }
                    const auto page_size = size;
                    llm.release_batch_slot(slot);
                    it = inflight.erase(it);
                    released = true;
                    if (retry) {
                        const auto effective = engine::layout_content_size(result.markdown);
                        retry_pages.push_back({{std::move(result), page_size}, effective});
                    } else {
                        completed.emplace(result.page_index, CompletedPage{std::move(result), page_size});
                    }
                }
                emit_completed();
                if (next_emit == page_count || stop.stop_requested()) break;

                if (!retry_pages.empty() && inflight.empty()) {
                    auto result = retry_page(std::move(retry_pages.front()), retry_slot, document, page_count,
                                             document_pages, source, stop, stats);
                    retry_pages.pop_front();
                    completed.emplace(result.result.page_index, std::move(result));
                    continue;
                }

                U prefill_blocks = 0;
                for (const auto& page : inflight) {
                    if (!page.prefill) continue;
                    prefill_blocks += additional_kv_blocks(page.prefill->prompt.ids.size(), page.slot.physical_blocks.size());
                }

                if (retry_pages.empty() && next_admit < page_count && inflight.size() < max_inflight &&
                    next_admit - next_emit < 2 * max_inflight && vision_slots.count() < llm.max_batch_slots() &&
                    prefill_blocks + prompt_blocks <= llm.free_kv_blocks()) {
                    auto admission = limits;
                    admission.max_segment_pages -= inflight.size();
                    admission.fixed_host_bytes += inflight.size() * limits.host_bytes_per_page;
                    std::optional<engine::SegmentPlan> plan;
                    try {
                        plan = planner(next_admit, admission);
                    } catch (const engine::ResourceFailure&) {
                        if (inflight.empty()) throw;
                        max_inflight = inflight.size();
                    }
                    if (plan) {
                        max_inflight = inflight.size() + plan->segment_pages;
                        const U outstanding = next_admit - next_emit;
                        const U count = std::min({
                            document_pages == 1 ? 1U : VisionEncoder::kMaxBatchViews, plan->raster_concurrency,
                            static_cast<U>(llm.max_batch_slots() - vision_slots.count()), plan->segment_pages,
                            (llm.free_kv_blocks() - prefill_blocks) / prompt_blocks,
                            page_count - next_admit
                        });
                        const U admit = std::min(count, outstanding < 2 * max_inflight ? 2 * max_inflight - outstanding : 0);
                        if (admit) {
                            const auto vision_start = stats.start();
                            RasterQueue raster(source, next_admit, next_admit + admit, plan->raster_concurrency, stop);
                            std::vector<PageRgb8> pages;
                            pages.reserve(admit);
                            std::array<U, VisionEncoder::kMaxBatchViews> indices;
                            std::array<DeviceSpan, VisionEncoder::kMaxBatchViews> outputs;
                            U index = 0;
                            for (U i = 0; i < admit; ++i) {
                                while (vision_slots.test(index)) ++index;
                                vision_slots.set(index);
                                indices[i] = index;
                                pages.push_back(raster.take());
                                const auto tokens = vision.token_count(pages.back(), document_pages);
                                outputs[i] = llm.vision_batch_slot_span(index, std::size_t{tokens} * kRowBytes);
                            }
                            if (stop.stop_requested()) break;
                            auto features = vision.encode_batch(pages, document_pages, std::span{outputs}.first(admit));
                            runtime.wait_event(features.back().ready);
                            stats.add(stats.vision, vision_start);
                            for (U i = 0; i < admit; ++i) {
                                auto& page = inflight.emplace_back();
                                page.size = {pages[i].width, pages[i].height};
                                page.slot = llm.allocate_batch_slot(document, next_admit++, config.max_new_tokens);
                                page.prefill.emplace(indices[i], runtime, page.slot, features[i], instruction);
                                prefill_blocks += additional_kv_blocks(page.prefill->prompt.ids.size(), 0);
                            }
                        }
                    }
                }
                if (stop.stop_requested()) break;
                decode_ready(inflight, drafter ? &*drafter : nullptr, prefill_blocks, released, stop, stats);
                if (stop.stop_requested()) break;

                std::array<PrefillCursor, kV3BatchSlots> cursors;
                U count = 0;
                for (const auto& page : inflight) {
                    if (page.prefill) cursors[count++] = page.prefill->cursor;
                }
                if (count) {
                    const auto prefill_start = stats.start();
                    llm.prefill_batch_step(std::span{cursors}.first(count), kPrefillRows, stop);
                    stats.add(stats.prefill, prefill_start);
                    U i = 0;
                    for (auto& page : inflight) {
                        if (!page.prefill) continue;
                        const auto& cursor = cursors[i++];
                        if (!cursor.done()) {
                            page.prefill->cursor = cursor;
                            continue;
                        }
                        if (drafter) drafter->init_slot(page.slot.slot_id, page.slot.page_id);
                        vision_slots.reset(page.prefill->vision_slot);
                        page.prefill.reset();
                    }
                }
                if (inflight.empty() && retry_pages.empty() && !stop.stop_requested()) {
                    throw std::runtime_error("incomplete OCR document");
                }
            }
            if (stop.stop_requested()) runtime.finish();
        } catch (...) {
            try {
                runtime.finish();
            } catch (...) {
            }
            release_slots();
            if (!stop.stop_requested()) throw;
            return;
        }
        release_slots();
    }

    void decode_with_drafts(std::span<BatchSlotState*> active, Drafter& drafter, U spare_blocks,
                            std::stop_token stop, ParseStats& stats) {
        const U count = active.size();
        constexpr U max_suffix = Draft{}.ids.size() - 1;
        const U max_rows = llm.max_batch_slots();
        constexpr U tile_rows = 16;
        const U free_in_tile = std::min(max_rows, (count + tile_rows - 1) / tile_rows * tile_rows) - count;
        const bool can_expand = count >= tile_rows && count <= 2 * tile_rows;
        const U spare = can_expand ? std::min(max_rows - count, 2 * tile_rows) : free_in_tile;
        if (spare) {
            const U per_slot = count < tile_rows ? (spare + count - 1) / count : max_suffix;
            std::array<DraftProposal, kV3BatchSlots> proposals{};
            std::array<U, kV3BatchSlots> ranked{};
            const auto ranks = std::span{ranked}.first(count);
            std::iota(ranks.begin(), ranks.end(), 0U);
            for (U i : ranks) {
                const auto& slot = *active[i];
                proposals[i] = drafter.propose_after(slot.slot_id, slot.next_id, std::min({
                    max_suffix, spare, slot.max_output_tokens - slot.output_count - 1,
                    llm.max_kv_slots() - slot.tok_pos - 1}));
            }
            std::ranges::sort(ranks, [&](U a, U b) {
                if (proposals[a].match_len != proposals[b].match_len) {
                    return proposals[a].match_len > proposals[b].match_len;
                }
                if (proposals[a].source != proposals[b].source) return proposals[a].source > proposals[b].source;
                return active[a]->tok_pos > active[b]->tok_pos;
            });
            std::array<Draft, kV3BatchSlots> suffixes{};
            U allocated = 0, confident_rows = 0;
            for (U i : ranks) {
                const bool confident = proposals[i].match_len >= 3 || proposals[i].source == DraftSource::structure_template;
                const U limit = confident ? spare : free_in_tile;
                if (allocated >= limit) continue;
                const auto& slot = *active[i];
                auto& suffix = suffixes[i];
                suffix = proposals[i].draft;
                suffix.count = std::min({suffix.count, limit - allocated, per_slot});
                if (!suffix.count) continue;
                const U base = additional_kv_blocks(slot.tok_pos + 1, slot.physical_blocks.size());
                const auto extra = [&](U rows) {
                    return additional_kv_blocks(slot.tok_pos + 1 + rows, slot.physical_blocks.size()) - base;
                };
                while (extra(suffix.count) > spare_blocks) --suffix.count;
                spare_blocks -= extra(suffix.count);
                allocated += suffix.count;
                if (confident) confident_rows += suffix.count;
                if (allocated == spare) break;
            }
            if (allocated > free_in_tile && confident_rows < std::max(8U, count / 4)) {
                allocated = free_in_tile;
                U remaining = free_in_tile;
                for (U i : ranks) {
                    auto& length = suffixes[i].count;
                    length = std::min(length, remaining);
                    remaining -= length;
                }
            }
            if (allocated) {
                std::array<VerifyResult, kV3BatchSlots> results{};
                llm.verify_after_next(active, std::span{suffixes}.first(count), std::span{results}.first(count), stop);
                for (U i = 0; i < count; ++i) {
                    const auto& result = results[i];
                    drafter.commit(active[i]->slot_id, std::span{result.ids}.first(result.emitted));
                    stats.draft_accepted += result.draft_accepted;
                }
                return;
            }
        }
        std::array<std::size_t, kV3BatchSlots> before{};
        for (U i = 0; i < count; ++i) before[i] = active[i]->generated_tokens.size();
        llm.decode_batch(active, stop);
        for (U i = 0; i < count; ++i) {
            const auto& slot = *active[i];
            drafter.commit(slot.slot_id, std::span{slot.generated_tokens}.subspan(before[i]));
        }
    }

    void generate(WindowState& window, I token, const PageSink& sink,
                  std::span<const PageSize> sizes, std::stop_token stop) {
        const bool reuse = window.prompt_ids.front() == Tokenizer::kPageId;
        U page = window.page_base;
        std::vector<I> text;
        text.reserve(config.max_new_tokens);
        bool started = reuse;
        auto emit = [&] {
            if (stop.stop_requested()) {
                throw std::runtime_error("OCR cancelled");
            }
            sink(PageResult{page, tokenizer.decode(text), PageStatus::ok, static_cast<U>(text.size())},
                 sizes[page - window.page_base]);
            ++page;
            text.clear();
        };
        for (U step = 0;; ++step) {
            if (stop.stop_requested()) {
                throw std::runtime_error("OCR cancelled");
            }
            if (page + 1 == window.next_page &&
                (token == Tokenizer::kEosId || (token == Tokenizer::kPageId && started))) {
                emit();
                return;
            }
            if (step == config.max_new_tokens) break;
            if (token == Tokenizer::kEosId) {
                throw std::runtime_error("model ended before the last owned page boundary");
            }
            if (token == Tokenizer::kPageId) {
                if (started) emit();
            } else {
                text.push_back(token);
            }
            started = true;
            token = llm.decode(window, token, stop);
        }
        throw std::length_error("generation budget exhausted before the last owned page boundary");
    }
};

WindowManager::WindowManager(Runtime& runtime, const Model& model, const Tokenizer& tokenizer)
    : WindowManager(runtime, model, tokenizer, WindowConfig{}) {}

WindowManager::WindowManager(Runtime& runtime, const Model& model, const Tokenizer& tokenizer,
                             WindowConfig config)
    : impl_(std::make_unique<Impl>(runtime, model, tokenizer, config)) {}

WindowManager::~WindowManager() = default;

const Runtime& WindowManager::runtime() const noexcept {
    return impl_->runtime;
}

const WindowConfig& WindowManager::config() const noexcept {
    return impl_->config;
}

void WindowManager::parse(U page_count, U document_pages, PageSource source, const SegmentPlanner& planner,
                          const PageSink& sink, std::stop_token stop, bool golden) {
    if (!page_count || !source || !planner || !sink) {
        throw std::invalid_argument("OCR requires pages, a page source and a result sink");
    }
    if (stop.stop_requested()) {
        return;
    }
    auto& s = *impl_;
    const std::lock_guard lock(s.parsing);
    if (stop.stop_requested()) {
        return;
    }
    ParseStats stats;
    if (parse_stage_stats) s.runtime.reset_graph_stats();
    if (s.batched_kv && !s.config.strict_serial) {
        s.parse_batch(page_count, document_pages, source, planner, sink, stop, stats, golden);
        stats.print(s.runtime);
        return;
    }
    const auto fixed = 1 + s.instruction.size() + s.config.max_new_tokens;
    const bool ping_pong = page_count > 1 && fixed + kPagePromptTokens + kSpliceBudget <= kSlots / 2;
    const U capacity = ping_pong ? kSlots / 2 : kSlots;
    const auto overhead = fixed + (ping_pong ? kSpliceBudget : 0);
    if (overhead + kPagePromptTokens > capacity) {
        throw std::length_error("one OCR page does not fit the KV token budget");
    }
    const auto document = ++s.next_document;
    const std::uint64_t p0_end = s.runtime.pool(0).byte_size;
    const U available_pages = (capacity - overhead) / kPagePromptTokens;
    const bool can_lookahead = ping_pong && s.config.lookahead_pages;
    const engine::EngineLimits limits{
        std::min(available_pages, s.config.pages_per_window), true,
        can_lookahead ? 2 * engine::kPageRgbBytes : 0,
        s.vision.transient_host_bytes(document_pages, golden) +
            std::uint64_t{capacity} * (6 * sizeof(U) + 4 * sizeof(I)) +
            s.config.max_new_tokens * (2 * sizeof(I) + 3 * s.token_bytes),
        sizeof(PageSize) + sizeof(VisionOutput)
    };
    std::array<WindowState, 2> windows;
    std::optional<PageRgb8> lookahead;
    WindowState* previous = nullptr;
    U active = 0;
    U base = 0;
    try {
        do {
            if (stop.stop_requested()) {
                break;
            }
            auto& window = windows[active];
            window.document_id = document;
            window.page_base = base;
            window.lookahead_page.reset();

            const auto plan = planner(base, limits);
            const U owned = plan.segment_pages;
            window.next_page = base + owned;
            if (can_lookahead && window.next_page < page_count && owned < available_pages) {
                window.lookahead_page = window.next_page;
            }

            const U views = owned + window.lookahead_page.has_value();
            RasterQueue raster(source, base + lookahead.has_value(), base + views, plan.raster_concurrency, stop);
            std::vector<PageSize> sizes(owned);
            std::vector<I> prompt;
            prompt.reserve(1 + views * kPagePromptTokens + s.instruction.size());
            prompt.push_back(Tokenizer::kBosId);
            std::vector<VisionOutput> embeddings;
            embeddings.reserve(views);
            std::optional<PageRgb8> deferred;
            auto offset = p0_end - std::uint64_t{kSlots} * kRowBytes;
            const auto vision_start = stats.start();
            for (U i = 0; i < views; ++i) {
                if (stop.stop_requested()) {
                    throw std::runtime_error("OCR cancelled");
                }
                const U index = base + i;
                auto rgb = lookahead ? std::move(*lookahead) : raster.take();
                lookahead.reset();
                if (i < owned) sizes[i] = {rgb.width, rgb.height};
                const U count = s.vision.token_count(rgb, document_pages);
                if (overhead + prompt.size() - 1 + 1 + count > capacity) {
                    throw std::length_error("page image tokens exceed the KV token budget");
                }
                prompt.push_back(Tokenizer::kPageId);
                prompt.insert(prompt.end(), count, Tokenizer::kImageId);
                const std::uint64_t bytes = std::uint64_t{count} * kRowBytes;
                const DeviceSpan output{0, offset, bytes};
                if (i == 0 && previous && previous->lookahead_page == index) {
                    embeddings.push_back({output, count, {}});
                    deferred.emplace(std::move(rgb));
                } else {
                    embeddings.push_back(s.vision.encode(rgb, document_pages, output));
                }
                offset += bytes;
                if (window.lookahead_page == index) {
                    lookahead.emplace(std::move(rgb));
                }
            }
            if (parse_stage_stats) {
                const auto last = std::find_if(embeddings.rbegin(), embeddings.rend(),
                                               [](const auto& view) { return static_cast<bool>(view.ready); });
                if (last != embeddings.rend()) s.runtime.wait_event(last->ready);
            }
            stats.add(stats.vision, vision_start);
            const auto prefill_start = stats.start();
            const auto vision_before_prefill = stats.vision;
            prompt.insert(prompt.end(), s.instruction.begin(), s.instruction.end());
            std::function<void()> encode_lookahead;
            if (deferred) {
                encode_lookahead = [&] {
                    const auto deferred_start = stats.start();
                    s.runtime.wait_event(s.vision.encode(*deferred, document_pages, embeddings.front().embeddings).ready);
                    stats.add(stats.vision, deferred_start);
                };
            }
            const auto token = s.llm.prefill(window, prompt, embeddings, s.config.max_new_tokens, stop, previous,
                                             encode_lookahead);
            stats.add(stats.prefill, prefill_start);
            stats.prefill -= stats.vision - vision_before_prefill;
            if (previous) {
                s.llm.release(*previous);
            }
            const auto decode_start = stats.start();
            s.generate(window, token, sink, sizes, stop);
            stats.add(stats.decode, decode_start);
            stats.steps += window.output_ids.size();
            stats.tokens += window.output_ids.size();
            base = window.next_page;
            if (ping_pong && base < page_count) {
                previous = &window;
                active ^= 1;
            } else {
                s.llm.release(window);
                previous = nullptr;
            }
        } while (base < page_count);
    } catch (...) {
        for (auto& window : windows) {
            s.llm.release(window);
        }
        if (!stop.stop_requested()) {
            throw;
        }
        return;
    }
    for (auto& window : windows) {
        s.llm.release(window);
    }
    stats.print(s.runtime);
}

}
