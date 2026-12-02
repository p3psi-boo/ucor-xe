#include "ucor/window_manager.hpp"

#include "ucor/drafter.hpp"
#include "ucor/tokenizer.hpp"
#include "ucor/uocr_loader.hpp"
#include "ucor/vision_encoder.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <future>
#include <iostream>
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
constexpr U kMaxBatchPages = 16;
constexpr U kPrefillRows = 768;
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

struct RasterPageSource {
    PageSource serial;
    PageSource concurrent;
    U document_page_count;

    PageRgb8 operator()(U index) const { return serial(index); }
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

    IndependentPagePrompt() = default;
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

class PagePrefetch {
public:
    PagePrefetch(U pages, PageSource source)
        : source_(std::move(source)), pages_(pages), worker_([this](std::stop_token stop) { run(stop); }) {}

    void cancel() noexcept { worker_.request_stop(); }

    PageRgb8 take(U index, std::stop_token stop) {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, stop, [&] { return page_.has_value() || error_; });
        if (stop.stop_requested()) {
            throw std::runtime_error("OCR cancelled");
        }
        if (error_) {
            std::rethrow_exception(error_);
        }
        auto page = std::move(*page_);
        page_.reset();
        if (page.page_index != index) {
            throw std::invalid_argument("page source returned the wrong page index");
        }
        if (index + 1 < pages_) {
            requested_ = index + 1;
            ready_.notify_all();
        }
        return page;
    }

private:
    void run(std::stop_token stop) {
        try {
            while (!stop.stop_requested()) {
                U index;
                {
                    std::unique_lock lock(mutex_);
                    if (!ready_.wait(lock, stop, [&] { return requested_.has_value(); }) ||
                        stop.stop_requested()) {
                        return;
                    }
                    index = *requested_;
                    requested_.reset();
                }
                auto value = source_(index);
                const std::lock_guard lock(mutex_);
                if (stop.stop_requested()) {
                    return;
                }
                page_.emplace(std::move(value));
                ready_.notify_all();
            }
        } catch (...) {
            const std::lock_guard lock(mutex_);
            error_ = std::current_exception();
            ready_.notify_all();
        }
    }

    PageSource source_;
    U pages_;
    std::mutex mutex_;
    std::condition_variable_any ready_;
    std::optional<U> requested_{0};
    std::optional<PageRgb8> page_;
    std::exception_ptr error_;
    std::jthread worker_;
};

WindowConfig validate(WindowConfig config) {
    if (!config.pages_per_window || config.lookahead_pages > 1 ||
        !config.max_new_tokens || config.max_new_tokens >= kSlots) {
        throw std::invalid_argument("window config requires owned pages, at most one lookahead and a KV token budget");
    }
    return config;
}

}

namespace engine {

std::size_t layout_content_size(std::string_view raw);

void enable_parse_stage_stats() {
    parse_stage_stats = true;
}

PageSource raster_page_source(PageSource serial, PageSource concurrent, U document_page_count) {
    return RasterPageSource{std::move(serial), std::move(concurrent), document_page_count};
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
    bool v2;
    VisionEncoder vision;
    LlmEngine llm;
    std::vector<I> instruction;
    std::uint64_t next_document = 0;
    std::mutex parsing;

    Impl(Runtime& rt, const Model& model, const Tokenizer& tok, WindowConfig settings)
        : runtime(rt), tokenizer(tok), config(validate(settings)), v2(model.is_v2()),
          vision(rt, model), llm(rt, model), instruction(tok.encode("Multi page parsing.")) {
        if (v2) {
            llm.set_numeric_backend(config.numeric_backend);
            llm.set_command_buffer_enabled(config.enable_command_buffer);
        }
    }

    void parse_batch(U page_count, const PageSource& source, const PageSink& sink, std::stop_token stop,
                     ParseStats& stats) {
        const auto* raster = source.target<RasterPageSource>();
        const U document_pages = raster ? raster->document_page_count : page_count;
        const U batch_pages = std::clamp(config.batch_pages, 1U, kMaxBatchPages);
        const auto document = ++next_document;
        std::optional<Drafter> drafter;
        if (config.enable_speculative) drafter.emplace(tokenizer).reset_document(kMaxBatchPages);

        for (U next_emit = 0; next_emit < page_count && !stop.stop_requested();) {
            const U base = next_emit;
            const U count = std::min(batch_pages, page_count - base);
            std::array<std::future<PageRgb8>, kMaxBatchPages> rasterized;
            std::vector<std::optional<BatchSlotState>> slots;
            slots.reserve(count);
            std::vector<std::optional<PageResult>> completed(count);
            struct RetryPage {
                PageResult original;
                std::size_t content_size;
            };
            std::vector<RetryPage> retry_pages;
            const auto decode_page = [&](BatchSlotState& slot) {
                auto& tokens = slot.generated_tokens;
                std::erase_if(tokens, [](I id) {
                    return id == Tokenizer::kBosId || id == Tokenizer::kEosId ||
                           id == Tokenizer::kPageId || id == Tokenizer::kImageId;
                });
                return PageResult{slot.page_id, tokenizer.decode(tokens), PageStatus::ok, slot.output_count};
            };
            const auto emit_completed = [&] {
                while (next_emit < base + count && completed[next_emit - base] && !stop.stop_requested()) {
                    sink(std::move(*completed[next_emit - base]));
                    ++next_emit;
                }
            };
            const auto release = [&] {
                for (auto& slot : slots) {
                    if (!slot) continue;
                    try {
                        llm.release_batch_slot(*slot);
                    } catch (...) {
                    }
                }
            };
            try {
                const auto vision_start = stats.start();
                if (raster && count > 1) {
                    for (U i = 0; i < count && !stop.stop_requested(); ++i) {
                        rasterized[i] = std::async(std::launch::async, [raster, index = base + i] {
                            return raster->concurrent(index);
                        });
                    }
                }
                std::vector<VisionOutput> features;
                features.reserve(count);
                for (U i = 0; i < count && !stop.stop_requested(); ++i) {
                    auto page = rasterized[i].valid() ? rasterized[i].get() :
                                raster ? raster->concurrent(base + i) : source(base + i);
                    if (page.page_index != base + i) {
                        throw std::invalid_argument("page source returned the wrong page index");
                    }
                    if (stop.stop_requested()) break;
                    const auto bytes = std::size_t{vision.token_count(page, document_pages)} * kRowBytes;
                    const auto output = llm.vision_batch_slot_span(i, bytes);
                    features.push_back(vision.encode(page, document_pages, output));
                }

                for (const auto& page : features) runtime.wait_event(page.ready);
                stats.add(stats.vision, vision_start);
                const auto prefill_start = stats.start();
                const auto overhead = IndependentPagePrompt::image_offset + instruction.size();
                for (U i = 0; i < features.size() && !stop.stop_requested();) {
                    const U pages = i + 1 < features.size() && features[i].token_count + overhead <= kPrefillRows / 2 &&
                        features[i + 1].token_count + overhead <= kPrefillRows / 2 ? 2 : 1;
                    std::array<IndependentPagePrompt, 2> prompts;
                    std::array<PrefillSlotRequest, 2> requests;
                    const auto group = std::span{requests}.first(pages);
                    for (U j = 0; j < pages; ++j) {
                        const auto& page = features[i + j];
                        auto& slot = *slots.emplace_back(llm.allocate_batch_slot(
                            document, base + i + j, config.max_new_tokens));
                        prompts[j] = IndependentPagePrompt(page.token_count, instruction);
                        group[j] = prompts[j].request(runtime, slot, page);
                    }
                    llm.prefill_batch_slots(group, stop);
                    if (drafter) {
                        for (const auto& request : group) drafter->init_slot(request.slot->slot_id, request.slot->page_id);
                    }
                    i += pages;
                }
                stats.add(stats.prefill, prefill_start);

                auto active_slots = slots.size();
                while (active_slots && !stop.stop_requested()) {
                    bool released = false;
                    for (auto& slot : slots) {
                        if (!slot) continue;
                        slot->finish_if_done();
                        if (!slot->finished) continue;
                        stats.tokens += slot->output_count;
                        if (drafter) {
                            if (!slot->truncated) drafter->publish_completed_page(slot->page_id, slot->generated_tokens);
                            drafter->clear_slot(slot->slot_id);
                        }
                        if (!slot->truncated) {
                            completed[slot->page_id - base] = decode_page(*slot);
                        } else {
                            const auto trimmed = trim_truncated_page(*slot, page_count);
                            const auto kept = slot->generated_tokens.size();
                            auto result = decode_page(*slot);
                            result.status = PageStatus::degraded;
                            result.trimmed_tokens = trimmed;
                            result.warning = trimmed ? "page output truncated after removing trailing repetition loop"
                                                     : "page output truncated at the generation limit";
                            if (!trimmed || trimmed * 2 >= slot->output_count || kept < 64) {
                                const auto effective = engine::layout_content_size(result.markdown);
                                retry_pages.push_back({std::move(result), effective});
                            } else {
                                completed[slot->page_id - base] = std::move(result);
                            }
                        }
                        llm.release_batch_slot(*slot);
                        slot.reset();
                        --active_slots;
                        released = true;
                    }
                    emit_completed();
                    if (!active_slots || stop.stop_requested()) break;

                    std::array<BatchSlotState*, kMaxBatchPages> residents{};
                    std::size_t resident_count = 0;
                    U base_blocks = 0;
                    for (auto& slot : slots) {
                        if (slot && !slot->swapped_out) {
                            residents[resident_count++] = &*slot;
                            base_blocks += additional_kv_blocks(slot->tok_pos + 1, slot->physical_blocks.size());
                        }
                    }
                    if (released || !resident_count) {
                        for (auto& slot : slots) {
                            if (!slot || !slot->swapped_out) continue;
                            const U swapped_blocks = slot->swapped->block_count;
                            const U extra = additional_kv_blocks(slot->swapped->tok_pos + 1, swapped_blocks);
                            if (base_blocks + swapped_blocks + extra > llm.free_kv_blocks()) break;
                            llm.restore_slot_from_host(*slot);
                            residents[resident_count++] = &*slot;
                            base_blocks += extra;
                        }
                    }
                    if (!resident_count) {
                        throw std::length_error("not enough free KV blocks to resume OCR");
                    }
                    auto active = std::span(residents).first(resident_count);
                    while (base_blocks > llm.free_kv_blocks() && active.size() > 1) {
                        base_blocks -= additional_kv_blocks(active.back()->tok_pos + 1,
                                                            active.back()->physical_blocks.size());
                        llm.evict_slot_to_host(*active.back());
                        active = active.first(active.size() - 1);
                    }
                    if (base_blocks > llm.free_kv_blocks()) {
                        throw std::length_error("one OCR page exhausted the KV block budget");
                    }
                    if (stop.stop_requested()) break;

                    const auto decode_start = stats.start();
                    if (drafter) decode_with_drafts(active, *drafter, llm.free_kv_blocks() - base_blocks, stop, stats);
                    else llm.decode_batch(active, stop);
                    stats.add(stats.decode, decode_start);
                    ++stats.steps;
                }
                for (auto& retry : retry_pages) {
                    if (stop.stop_requested()) break;
                    const U page_id = retry.original.page_index;
                    const auto vision_start = stats.start();
                    auto page = raster ? raster->concurrent(page_id) : source(page_id);
                    if (page.page_index != page_id) {
                        throw std::invalid_argument("page source returned the wrong page index");
                    }
                    if (stop.stop_requested()) break;
                    const auto image_tokens = vision.token_count(page, document_pages);
                    const auto reserved_tokens = image_tokens + overhead + 64;
                    const auto kv_slots = llm.free_kv_blocks() * LlmEngine::kBlockSize;
                    const U available_kv_slots = kv_slots > reserved_tokens ? kv_slots - reserved_tokens : 0;
                    const auto retry_budget = std::min(12288U, available_kv_slots);
                    if (!retry_budget || (!retry.original.trimmed_tokens && retry_budget <= config.max_new_tokens)) {
                        completed[page_id - base] = std::move(retry.original);
                        continue;
                    }

                    const auto output = llm.vision_batch_slot_span(0, std::size_t{image_tokens} * kRowBytes);
                    const auto features = vision.encode(page, document_pages, output);
                    runtime.wait_event(features.ready);
                    stats.add(stats.vision, vision_start);
                    const auto prefill_start = stats.start();
                    auto& retry_slot = slots[page_id - base];
                    auto& slot = retry_slot.emplace(llm.allocate_batch_slot(document, page_id, retry_budget));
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
                    if (stop.stop_requested()) break;
                    stats.tokens += slot.output_count;
                    const auto trimmed = trim_truncated_page(slot, page_count, 12);
                    auto result = decode_page(slot);
                    result.trimmed_tokens = trimmed;
                    const auto effective = engine::layout_content_size(result.markdown);
                    if (!no_candidate && slot.finished && !slot.truncated && !trimmed && effective &&
                        effective >= retry.content_size) {
                        result.status = PageStatus::recovered;
                        std::cerr << "OCR page retry succeeded: page=" << slot.page_id + 1
                                  << " output_count=" << slot.output_count << '\n';
                    } else {
                        if (no_candidate || effective <= retry.content_size) result = std::move(retry.original);
                        result.status = PageStatus::degraded;
                        if (no_candidate) result.warning = "page retry had no finite token candidate";
                        else if (!effective) result.warning = "page retry returned no content";
                        else if (slot.truncated || trimmed) result.warning = "page truncated after recovery retry";
                        else result.warning = "page retry returned less content than the original";
                    }
                    result.retried = true;
                    completed[page_id - base] = std::move(result);
                    llm.release_batch_slot(slot);
                    retry_slot.reset();
                }
                emit_completed();
                if (stop.stop_requested()) runtime.finish();
            } catch (...) {
                release();
                try {
                    runtime.finish();
                } catch (...) {
                }
                if (!stop.stop_requested()) throw;
                return;
            }
            release();
        }
    }

    void decode_with_drafts(std::span<BatchSlotState*> active, Drafter& drafter, U spare_blocks,
                            std::stop_token stop, ParseStats& stats) {
        const U count = active.size();
        constexpr U max_suffix = Draft{}.ids.size() - 1;
        const U spare = std::min(kMaxBatchPages - count, count * max_suffix);
        if (spare) {
            const U per_slot = (spare + count - 1) / count;
            std::array<DraftProposal, kMaxBatchPages> proposals{};
            std::array<U, kMaxBatchPages> ranked{};
            const auto ranks = std::span{ranked}.first(count);
            std::iota(ranks.begin(), ranks.end(), 0U);
            for (U i : ranks) {
                const auto& slot = *active[i];
                proposals[i] = drafter.propose_after(slot.slot_id, slot.next_id, std::min({
                    max_suffix, spare, slot.max_output_tokens - slot.output_count - 1}));
            }
            std::ranges::sort(ranks, [&](U a, U b) {
                if (proposals[a].match_len != proposals[b].match_len) {
                    return proposals[a].match_len > proposals[b].match_len;
                }
                if (proposals[a].source != proposals[b].source) return proposals[a].source > proposals[b].source;
                return active[a]->tok_pos > active[b]->tok_pos;
            });
            std::array<Draft, kMaxBatchPages> suffixes{};
            U rows_left = spare;
            for (U i : ranks) {
                const auto& slot = *active[i];
                auto& suffix = suffixes[i];
                suffix = proposals[i].draft;
                suffix.count = std::min({suffix.count, rows_left, per_slot});
                if (!suffix.count) continue;
                const U base = additional_kv_blocks(slot.tok_pos + 1, slot.physical_blocks.size());
                const auto extra = [&](U rows) {
                    return additional_kv_blocks(slot.tok_pos + 1 + rows, slot.physical_blocks.size()) - base;
                };
                while (extra(suffix.count) > spare_blocks) --suffix.count;
                spare_blocks -= extra(suffix.count);
                rows_left -= suffix.count;
                if (!rows_left) break;
            }
            if (rows_left < spare) {
                std::array<VerifyResult, kMaxBatchPages> results{};
                llm.verify_after_next(active, std::span{suffixes}.first(count), std::span{results}.first(count), stop);
                for (U i = 0; i < count; ++i) {
                    const auto& result = results[i];
                    drafter.commit(active[i]->slot_id, std::span{result.ids}.first(result.emitted));
                    stats.draft_accepted += result.draft_accepted;
                }
                return;
            }
        }
        std::array<std::size_t, kMaxBatchPages> before{};
        for (U i = 0; i < count; ++i) before[i] = active[i]->generated_tokens.size();
        llm.decode_batch(active, stop);
        for (U i = 0; i < count; ++i) {
            const auto& slot = *active[i];
            drafter.commit(slot.slot_id, std::span{slot.generated_tokens}.subspan(before[i]));
        }
    }

    void generate(WindowState& window, I token, const PageSink& sink, std::stop_token stop) {
        const bool reuse = window.prompt_ids.front() == Tokenizer::kPageId;
        U page = window.page_base;
        std::vector<I> text;
        text.reserve(config.max_new_tokens);
        bool started = reuse;
        auto emit = [&] {
            if (stop.stop_requested()) {
                throw std::runtime_error("OCR cancelled");
            }
            sink(PageResult{page++, tokenizer.decode(text), PageStatus::ok, static_cast<U>(text.size())});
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

void WindowManager::parse(U page_count, PageSource source, PageSink sink, std::stop_token stop) {
    if (!page_count || !source || !sink) {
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
    if (s.v2 && !s.config.strict_serial) {
        s.parse_batch(page_count, source, sink, stop, stats);
        stats.print(s.runtime);
        return;
    }
    const auto* raster = source.target<RasterPageSource>();
    const U document_pages = raster ? raster->document_page_count : page_count;
    const auto fixed = 1 + s.instruction.size() + s.config.max_new_tokens;
    const bool ping_pong = page_count > 1 && fixed + kPagePromptTokens + kSpliceBudget <= kSlots / 2;
    const U capacity = ping_pong ? kSlots / 2 : kSlots;
    const auto overhead = fixed + (ping_pong ? kSpliceBudget : 0);
    if (overhead + kPagePromptTokens > capacity) {
        throw std::length_error("one OCR page does not fit the KV token budget");
    }
    const auto document = ++s.next_document;
    const std::uint64_t p0_end = s.runtime.pool(0).byte_size;
    PagePrefetch prefetch(page_count, std::move(source));
    const std::stop_callback cancel(stop, [&] { prefetch.cancel(); });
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

            const U available_pages = (capacity - overhead) / kPagePromptTokens;
            const U owned = std::min({page_count - base, available_pages, s.config.pages_per_window});
            window.next_page = base + owned;
            if (ping_pong && s.config.lookahead_pages && window.next_page < page_count && owned < available_pages) {
                window.lookahead_page = window.next_page;
            }

            const U views = owned + window.lookahead_page.has_value();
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
                auto rgb = lookahead ? std::move(*lookahead) : prefetch.take(index, stop);
                lookahead.reset();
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
            s.generate(window, token, sink, stop);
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
