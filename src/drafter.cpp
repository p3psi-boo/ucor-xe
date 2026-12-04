#include "ucor/drafter.hpp"
#include "ucor/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ucor {
namespace {

using Token = std::int32_t;
using Key = std::uint64_t;
constexpr std::size_t kMaxSuffix = 16;
constexpr std::size_t kStrongSuffix = 3;
constexpr std::size_t kWeakSuffix = 2;
constexpr std::size_t kWeakCandidates = 16;
constexpr unsigned kTokenBits = 17;
static_assert(LlmEngine::kVocabSize <= (1U << kTokenBits));

enum DraftSource : std::uint8_t { shared_history = 1, local_history, structure_template };

Key suffix_key(std::span<const Token> tokens) {
    Key key = 0;
    for (const auto token : tokens) {
        key = (key << kTokenBits) | static_cast<std::uint32_t>(token);
    }
    return key;
}

struct Structure {
    struct Rows {
        std::size_t cells = 0, columns = 0;
        bool variable = false;

        void complete() {
            if (!cells) return;
            variable |= columns && columns != cells;
            columns = cells;
        }

        std::string_view next_cell(bool closes_cell) const {
            return !variable && columns && cells + closes_cell == columns ? "</tr><tr><td>" : "<td>";
        }
    };

    std::vector<std::string> closers;
    std::string pending;
    std::vector<Rows> tables{1};

    bool close(std::string_view ending) {
        if (closers.empty() || closers.back() != ending) return false;
        closers.pop_back();
        return true;
    }

    void append(std::string_view text) {
        pending += text;
        std::string_view input = pending;
        constexpr std::array tags{"table", "thead", "tbody", "tfoot", "tr", "td", "th", "BLOCK"};
        constexpr std::array delimiters{
            std::pair{R"(\[)", R"(\])"}, std::pair{R"(\left()", R"(\right))"},
            std::pair{R"(\left[)", R"(\right])"}, std::pair{R"(\left\{)", R"(\right\})"}
        };
        while (!input.empty()) {
            const auto start = input.find_first_of("<\\$");
            if (start == input.npos) {
                input = {};
                break;
            }
            input.remove_prefix(start);
            if (input.front() == '<') {
                const auto end = input.find_first_of("<>", 1);
                if (end == input.npos) {
                    if (input.size() <= 128) break;
                    input.remove_prefix(1);
                    continue;
                }
                if (input[end] == '<') {
                    input.remove_prefix(end);
                    continue;
                }
                auto tag = input.substr(1, end - 1);
                const bool closing = tag.starts_with('/');
                if (closing) tag.remove_prefix(1);
                const auto name = tag.substr(0, tag.find_first_of(" \t\r\n/"));
                if (!tag.ends_with('/') && std::ranges::find(tags, name) != tags.end()) {
                    std::string ending = "</" + std::string(name) + '>';
                    if (closing) {
                        if (close(ending)) {
                            if (name == "table") tables.pop_back();
                            else if (name == "tr") tables.back().complete();
                            else if (name == "td" || name == "th") ++tables.back().cells;
                        }
                    } else {
                        if (name == "table") tables.emplace_back();
                        else if (name == "tr") tables.back().cells = 0;
                        else if (name == "thead" || name == "tbody" || name == "tfoot") tables.back() = {};
                        closers.push_back(std::move(ending));
                    }
                }
                input.remove_prefix(end + 1);
            } else if (input.front() == '$') {
                if (input.size() == 1) break;
                if (input.starts_with("$$")) {
                    if (!closers.empty() && closers.back() == "$$") closers.pop_back();
                    else closers.emplace_back("$$");
                    input.remove_prefix(2);
                } else {
                    input.remove_prefix(1);
                }
            } else {
                constexpr std::string_view begin = R"(\begin{)", end = R"(\end{)";
                const bool opening = input.starts_with(begin);
                if (opening || input.starts_with(end)) {
                    const auto prefix = opening ? begin.size() : end.size();
                    const auto length = input.substr(prefix).find_first_not_of(
                        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789*@._-");
                    if (length == input.npos && input.size() <= 128) break;
                    if (length != input.npos && length && input[prefix + length] == '}') {
                        std::string ending = std::string(end) + std::string(input.substr(prefix, length)) + '}';
                        if (opening) closers.push_back(std::move(ending));
                        else close(ending);
                        input.remove_prefix(prefix + length + 1);
                        continue;
                    }
                }
                bool matched = false;
                bool incomplete = begin.starts_with(input) || end.starts_with(input);
                for (const auto& [opener, closer] : delimiters) {
                    if (input.starts_with(opener)) {
                        closers.emplace_back(closer);
                        input.remove_prefix(std::string_view(opener).size());
                        matched = true;
                        break;
                    }
                    if (input.starts_with(closer)) {
                        close(closer);
                        input.remove_prefix(std::string_view(closer).size());
                        matched = true;
                        break;
                    }
                    incomplete |= std::string_view(opener).starts_with(input) ||
                                  std::string_view(closer).starts_with(input);
                }
                if (matched) continue;
                if (incomplete) break;
                input.remove_prefix(input.starts_with(R"(\\)") || input.starts_with(R"(\$)") ||
                                    input.starts_with(R"(\<)") ? 2 : 1);
            }
        }
        if (input.empty()) pending.clear();
        else pending.erase(0, pending.size() - input.size());
    }

    std::string completion(std::string_view text) const {
        if (closers.empty()) return {};
        if (pending.empty()) {
            while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) text.remove_suffix(1);
            const auto latex = text.rfind(R"(\end{)");
            if (!text.ends_with('\n') && !text.ends_with("</td>") && !text.ends_with("</th>") &&
                !text.ends_with("</tr>") && !text.ends_with("</thead>") && !text.ends_with("</tbody>") &&
                !text.ends_with("</table>") &&
                (latex == text.npos || text.find('}', latex) != text.size() - 1)) return {};
        }
        std::string suffix;
        for (auto closer = closers.rbegin(); closer != closers.rend() && suffix.size() < 128; ++closer) {
            if (closer == closers.rbegin()) {
                if (!closer->starts_with(pending)) break;
                suffix = std::string_view(*closer).substr(pending.size());
            } else {
                suffix += *closer;
            }
        }
        return suffix;
    }

    std::string continuation(std::string_view text) const {
        const auto top = closers.empty() ? std::string_view{} : std::string_view(closers.back());
        const auto in_row_cell = [&] {
            return top == "</td>" && closers.size() >= 2 && closers[closers.size() - 2] == "</tr>";
        };
        if (text.ends_with("</td>") && top == "</tr>") return std::string(tables.back().next_cell(false));
        if (text.ends_with("</td") && in_row_cell()) return ">" + std::string(tables.back().next_cell(true));
        if (text.ends_with("</") && top == "</td>") {
            return in_row_cell() ? "td>" + std::string(tables.back().next_cell(true)) : "td>";
        }
        if (text.ends_with("</td><") && top == "</tr>") return "td>";
        if (text.ends_with("</tr>")) return "<tr><td>";
        if (text.ends_with("<tr>")) return "<td>";
        if (text.ends_with(R"(\left)")) return "(";
        if (text.ends_with("<BLOCK>") && top == "</BLOCK>") return "</BLOCK>";
        if (text.ends_with("$$") || text.substr(text.find_last_of('\n') + 1) == "```") return "\n";
        return completion(text);
    }
};

struct Follower {
    std::uint32_t page_id, slot_id;
    std::uint64_t generation;
    std::size_t position;

    bool operator==(const Follower&) const = default;
};

struct Page {
    Follower origin;
    std::vector<Token> tokens;
    Structure structure;
    bool completed = false;
};

}

struct Drafter::Impl {
    const Tokenizer& tokenizer;
    std::vector<std::optional<std::uint32_t>> slots;
    std::unordered_map<std::uint32_t, Page> pages;
    std::unordered_map<Key, std::vector<Follower>> followers;
    std::bitset<LlmEngine::kVocabSize> controls;
    std::uint64_t generation = 0;

    explicit Impl(const Tokenizer& tok) : tokenizer(tok) {
        for (const auto id : {Tokenizer::kBosId, Tokenizer::kEosId, Token{2},
                              Tokenizer::kPageId, Tokenizer::kImageId}) controls.set(id);
        for (const auto text : {"</s>", "<|endoftext|>", "<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|end|>"}) {
            const auto ids = tokenizer.encode(text);
            if (ids.size() == 1 && draftable(ids.front()) && tokenizer.decode(ids) == text) controls.set(ids.front());
        }
    }

    bool draftable(Token id) const {
        return id >= 0 && id < static_cast<Token>(controls.size()) && !controls[id];
    }

    void index(Page& page, std::size_t begin, bool insert) {
        const std::span<const Token> tokens = page.tokens;
        auto ref = page.origin;
        for (std::size_t end = std::max(begin + 1, kWeakSuffix); end <= tokens.size(); ++end) {
            if (!draftable(tokens[end - 1]) || !draftable(tokens[end - 2])) continue;
            ref.position = end;
            for (const auto length : {kWeakSuffix, kStrongSuffix}) {
                if (end < length || !draftable(tokens[end - length])) break;
                const auto key = suffix_key(tokens.subspan(end - length, length));
                if (insert) {
                    auto& refs = followers[key];
                    if (length == kWeakSuffix && refs.size() == kWeakCandidates) refs.erase(refs.begin());
                    refs.push_back(ref);
                } else if (const auto found = followers.find(key); found != followers.end()) {
                    const auto candidate = std::ranges::find(found->second | std::views::reverse, ref);
                    if (candidate == found->second.rend()) continue;
                    found->second.erase(std::prev(candidate.base()));
                    if (found->second.empty()) followers.erase(found);
                }
            }
        }
    }

    void append(Page& page, std::span<const Token> tokens) {
        const auto begin = page.tokens.size();
        page.tokens.insert(page.tokens.end(), tokens.begin(), tokens.end());
        index(page, begin, true);
        const auto control = std::ranges::find_if(tokens | std::views::reverse,
                                                 [this](Token id) { return !draftable(id); });
        if (control != tokens.rend()) {
            page.structure = {};
            tokens = tokens.last(tokens.end() - control.base());
        }
        if (!tokens.empty()) page.structure.append(tokenizer.decode(tokens));
    }

    Draft copy(std::span<const Token> tokens, std::uint32_t limit) const {
        Draft draft;
        for (auto id : tokens.first(std::min<std::size_t>(limit, tokens.size()))) {
            if (!draftable(id)) break;
            draft.ids[draft.count++] = id;
        }
        return draft;
    }

    DraftProposal lookup(std::span<const Token> tail, std::uint32_t page_id,
                         std::size_t seed, std::uint32_t limit) const {
        if (tail.size() < seed) return {};
        const auto found = followers.find(suffix_key(tail.last(seed)));
        if (found == followers.end()) return {};
        DraftProposal best;
        for (const auto& ref : found->second | std::views::reverse) {
            const auto page = pages.find(ref.page_id);
            if (page == pages.end() || page->second.origin.generation != ref.generation) continue;
            const std::span<const Token> tokens = page->second.tokens;
            const auto length = std::min(ref.position, tail.size());
            if (length <= best.match_len || ref.position >= tokens.size() || !draftable(tokens[ref.position])) continue;
            auto match = seed;
            if (seed == kStrongSuffix) {
                while (match < length && tokens[ref.position - match - 1] == tail[tail.size() - match - 1]) ++match;
            }
            if (match <= best.match_len) continue;
            best = {copy(tokens.subspan(ref.position), limit), static_cast<std::uint32_t>(match),
                    ref.page_id == page_id ? local_history : shared_history};
            if (match == tail.size() || seed == kWeakSuffix) break;
        }
        return best;
    }

    DraftProposal propose(std::uint32_t slot_id, std::optional<Token> next_id, std::uint32_t limit) const {
        const auto& page_id = slots.at(slot_id);
        if (!limit || !page_id || (next_id && !draftable(*next_id))) return {};
        const auto& page = pages.at(*page_id);
        std::array<Token, kMaxSuffix> window;
        const auto tokens = std::span<const Token>(page.tokens);
        const auto recent = tokens.last(std::min(tokens.size(), window.size() - next_id.has_value()));
        auto size = std::size_t{0};
        for (auto id : recent | std::views::reverse) {
            if (!draftable(id)) break;
            ++size;
        }
        std::ranges::copy(recent.last(size), window.begin());
        if (next_id) window[size++] = *next_id;
        const std::span<const Token> tail(window.data(), size);
        if (auto proposal = lookup(tail, *page_id, kStrongSuffix, limit); proposal.draft.count) return proposal;
        if (!tail.empty()) {
            auto text = tokenizer.decode(tail);
            auto suffix = [&] {
                if (!next_id) return page.structure.completion(text);
                auto structure = page.structure;
                structure.append(tokenizer.decode(tail.last(1)));
                return structure.continuation(text);
            }();
            if (!suffix.empty()) {
                text += suffix;
                const auto encoded = tokenizer.encode(text);
                if (encoded.size() > tail.size() && std::ranges::equal(std::span{encoded}.first(tail.size()), tail)) {
                    if (auto draft = copy(std::span{encoded}.subspan(tail.size()), limit); draft.count) {
                        return {draft, kWeakSuffix, structure_template};
                    }
                }
            }
        }
        return next_id ? lookup(tail, *page_id, kWeakSuffix, limit) : DraftProposal{};
    }
};

Drafter::Drafter(const Tokenizer& tokenizer) : impl_(std::make_unique<Impl>(tokenizer)) {}

Drafter::~Drafter() = default;

std::uint64_t Drafter::page_host_bytes(std::uint32_t max_tokens, std::size_t max_text_bytes) noexcept {
    constexpr auto node_links = 3 * sizeof(void*);
    constexpr auto index_entry = sizeof(std::pair<const Key, std::vector<Follower>>) + node_links;
    return sizeof(Page) + node_links +
           std::uint64_t{max_tokens} * (3 * sizeof(Token) + 2 * (index_entry + 3 * sizeof(Follower))) +
           max_text_bytes * (sizeof(std::string) + sizeof(Structure::Rows)) + 2 * max_text_bytes;
}

void Drafter::clear_history() {
    std::ranges::fill(impl_->slots, std::nullopt);
    decltype(impl_->pages){}.swap(impl_->pages);
    decltype(impl_->followers){}.swap(impl_->followers);
}

void Drafter::reset_document(std::uint32_t max_slots) {
    clear_history();
    impl_->slots.assign(max_slots, std::nullopt);
    impl_->generation = 0;
}

void Drafter::init_slot(std::uint32_t slot_id, std::uint32_t page_id) {
    clear_slot(slot_id);
    auto& s = *impl_;
    auto& page = s.pages[page_id];
    s.index(page, 0, false);
    page = Page{{page_id, slot_id, ++s.generation, 0}, {}, {}, false};
    s.slots.at(slot_id) = page_id;
}

void Drafter::publish_completed_page(std::uint32_t page_id, std::span<const Token> tokens) {
    auto& s = *impl_;
    auto [it, inserted] = s.pages.try_emplace(page_id);
    auto& page = it->second;
    if (page.completed) return;
    if (inserted) page.origin = {page_id, static_cast<std::uint32_t>(s.slots.size()), ++s.generation, 0};
    if (!std::ranges::equal(page.tokens, tokens)) {
        s.index(page, 0, false);
        page.tokens.assign(tokens.begin(), tokens.end());
        s.index(page, 0, true);
    }
    page.structure = {};
    page.completed = true;
}

Draft Drafter::propose(std::uint32_t slot_id, std::uint32_t limit) const {
    return impl_->propose(slot_id, std::nullopt, std::min<std::uint32_t>(limit, Draft{}.ids.size())).draft;
}

DraftProposal Drafter::propose_after(std::uint32_t slot_id, Token next_id, std::uint32_t limit) const {
    return impl_->propose(slot_id, next_id, std::min<std::uint32_t>(limit, Draft{}.ids.size() - 1));
}

void Drafter::commit(std::uint32_t slot_id, std::span<const Token> confirmed_tokens) {
    if (confirmed_tokens.empty()) return;
    auto& s = *impl_;
    s.append(s.pages.at(s.slots.at(slot_id).value()), confirmed_tokens);
}

void Drafter::rollback(std::uint32_t slot_id, std::size_t committed_len) {
    auto& s = *impl_;
    const auto& page_id = s.slots.at(slot_id);
    if (!page_id) return;
    auto& page = s.pages.at(*page_id);
    if (committed_len >= page.tokens.size()) return;
    s.index(page, committed_len, false);
    page.tokens.resize(committed_len);
    page.structure = {};
    const auto boundary = std::ranges::find_if(page.tokens | std::views::reverse,
                                               [&](Token id) { return !s.draftable(id); });
    page.structure.append(s.tokenizer.decode(std::span{boundary.base(), page.tokens.end()}));
}

void Drafter::clear_slot(std::uint32_t slot_id) {
    auto& s = *impl_;
    auto& page_id = s.slots.at(slot_id);
    if (!page_id) return;
    const auto page = s.pages.find(*page_id);
    if (page != s.pages.end() && page->second.origin.slot_id == slot_id && !page->second.completed) {
        s.index(page->second, 0, false);
        s.pages.erase(page);
    }
    page_id.reset();
}

}
