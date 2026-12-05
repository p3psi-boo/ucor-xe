#pragma once

#include "ucor/llm_engine.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace ucor {

class Tokenizer;

enum DraftSource : std::uint8_t { shared_history = 1, local_history, structure_template };

struct DraftProposal {
    Draft draft{};
    std::uint32_t match_len = 0;
    DraftSource source{};
};

class Drafter {
public:
    explicit Drafter(const Tokenizer& tokenizer);
    ~Drafter();

    static std::uint64_t page_host_bytes(std::uint32_t max_tokens, std::size_t max_text_bytes) noexcept;
    void clear_history();
    void reset_document(std::uint32_t max_slots = 16);
    void init_slot(std::uint32_t slot_id, std::uint32_t page_id);
    void publish_completed_page(std::uint32_t page_id, std::span<const std::int32_t> tokens);
    void prune_history(std::uint32_t first_page);
    Draft propose(std::uint32_t slot_id, std::uint32_t limit) const;
    DraftProposal propose_after(std::uint32_t slot_id, std::int32_t next_id, std::uint32_t limit) const;
    void commit(std::uint32_t slot_id, std::span<const std::int32_t> confirmed_tokens);
    void rollback(std::uint32_t slot_id, std::size_t committed_len);
    void clear_slot(std::uint32_t slot_id);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
