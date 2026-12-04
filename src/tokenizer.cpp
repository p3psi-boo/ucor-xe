#include "ucor/tokenizer.hpp"

#include <nlohmann/json.hpp>
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <algorithm>
#include <array>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace ucor {
namespace {

using TokenId = std::int32_t;
using Regex = std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)>;
using MatchData = std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)>;

std::string regex_error(int code) {
    std::array<PCRE2_UCHAR, 256> message{};
    if (pcre2_get_error_message(code, message.data(), message.size()) < 0) {
        return std::to_string(code);
    }
    return reinterpret_cast<const char*>(message.data());
}

Regex compile_regex(std::string_view pattern) {
    int error;
    PCRE2_SIZE offset;
    Regex regex(pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern.data()), pattern.size(),
                              PCRE2_UTF | PCRE2_UCP, &error, &offset, nullptr), pcre2_code_free);
    if (!regex) {
        throw std::runtime_error("Tokenizer regex at byte " + std::to_string(offset) + ": " + regex_error(error));
    }
    return regex;
}

bool match(const Regex& regex, std::string_view text, std::size_t start, std::uint32_t options,
           const MatchData& data) {
    const auto result = pcre2_match(regex.get(), reinterpret_cast<PCRE2_SPTR>(text.data()), text.size(), start,
                                    options, data.get(), nullptr);
    if (result < 0 && result != PCRE2_ERROR_NOMATCH) {
        throw std::runtime_error("Tokenizer regex match failed: " + regex_error(result));
    }
    return result >= 0;
}

enum class Behavior { Removed, Isolated, MergedWithPrevious, MergedWithNext, Contiguous };

struct Split {
    Regex regex;
    Behavior behavior;
    bool invert;
};

void split_piece(const Split& split, std::string_view text, const MatchData& data,
                 std::vector<std::string_view>& pieces) {
    auto previous = pieces.size();
    bool previous_delimiter = false;
    const auto emit = [&](std::size_t begin, std::size_t end, bool matched) {
        if (begin == end) {
            return;
        }
        const bool delimiter = matched != split.invert;
        if (split.behavior == Behavior::Removed && delimiter) {
            return;
        }

        if (previous < pieces.size() &&
            ((split.behavior == Behavior::MergedWithPrevious && delimiter && !previous_delimiter) ||
             (split.behavior == Behavior::MergedWithNext && !delimiter && previous_delimiter) ||
             (split.behavior == Behavior::Contiguous && delimiter && previous_delimiter))) {
            pieces.back() = std::string_view(pieces.back().data(), text.data() + end);
        } else {
            pieces.push_back(text.substr(begin, end - begin));
        }
        previous_delimiter = delimiter;
    };

    std::size_t last = 0, start = 0;
    std::uint32_t flags = 0;
    while (match(split.regex, text, start, flags, data)) {
        const auto* range = pcre2_get_ovector_pointer(data.get());
        const auto begin = range[0], end = range[1];
        emit(last, begin, false);
        emit(begin, end, true);
        last = start = end;
        flags = PCRE2_NO_UTF_CHECK;
        if (begin == end) {
            if (start == text.size()) {
                break;
            }
            flags |= PCRE2_ANCHORED | PCRE2_NOTEMPTY_ATSTART;
            if (!match(split.regex, text, start, flags, data)) {
                do {
                    ++start;
                } while (start < text.size() && (static_cast<unsigned char>(text[start]) & 0xc0) == 0x80);
                flags = PCRE2_NO_UTF_CHECK;
            }
        }
    }
    emit(last, text.size(), false);
}

std::uint64_t pair_key(TokenId left, TokenId right) {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
}

bool bytelevel_direct(int byte) {
    return (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || (byte >= 174 && byte <= 255);
}

std::string glyph(int code) {
    if (code < 128) {
        return std::string(1, static_cast<char>(code));
    }
    return {static_cast<char>(0xc0 | (code >> 6)), static_cast<char>(0x80 | (code & 63))};
}

TokenId token_id(const nlohmann::json& value) {
    if (!value.is_number_integer() || value < 0 || value > std::numeric_limits<TokenId>::max()) {
        throw std::runtime_error("Invalid tokenizer token ID");
    }
    return value.get<TokenId>();
}

std::string replace_invalid_utf8(std::string_view bytes) {
    std::string text;
    text.reserve(bytes.size());
    for (std::size_t start = 0; start < bytes.size();) {
        const auto lead = static_cast<unsigned char>(bytes[start]);
        const std::size_t length = lead < 0x80 ? 1 : lead < 0xc2 ? 0 : lead < 0xe0 ? 2 :
                                   lead < 0xf0 ? 3 : lead <= 0xf4 ? 4 : 0;
        std::size_t consumed = 1;
        while (consumed < length && consumed < bytes.size() - start) {
            const auto next = static_cast<unsigned char>(bytes[start + consumed]);
            const int lower = consumed == 1 && lead == 0xe0 ? 0xa0 :
                              consumed == 1 && lead == 0xf0 ? 0x90 : 0x80;
            const int upper = consumed == 1 && lead == 0xed ? 0x9f :
                              consumed == 1 && lead == 0xf4 ? 0x8f : 0xbf;
            if (next < lower || next > upper) {
                break;
            }
            ++consumed;
        }
        if (consumed == length) {
            text.append(bytes.substr(start, length));
        } else {
            text += "\xef\xbf\xbd";
        }
        start += consumed;
    }
    return text;
}

}

struct Tokenizer::Impl {
    struct AddedToken {
        std::string text;
        bool special, single_word, lstrip, rstrip;
    };

    struct Merge {
        std::size_t rank;
        TokenId id;
    };

    std::vector<Split> splits;
    std::unordered_map<std::string, TokenId> vocab;
    std::unordered_map<TokenId, std::string_view> tokens;
    std::unordered_map<TokenId, AddedToken> added;
    std::array<std::vector<TokenId>, 256> added_by_first_byte;
    std::unordered_map<std::uint64_t, Merge> merges;
    std::array<std::string, 256> byte_glyphs;
    std::array<TokenId, 256> byte_ids;
    std::array<int, 512> glyph_bytes;
    Regex previous_word{nullptr, pcre2_code_free};
    Regex next_word{nullptr, pcre2_code_free};
    Regex previous_space{nullptr, pcre2_code_free};
    Regex next_space{nullptr, pcre2_code_free};
    TokenId unknown = -1;
    bool ignore_merges = false, fuse_unknown = false;

    void encode_piece(std::string_view piece, std::vector<TokenId>& out) const {
        if (ignore_merges) {
            std::string encoded;
            for (const unsigned char byte : piece) {
                encoded += byte_glyphs[byte];
            }
            if (const auto token = vocab.find(encoded); token != vocab.end()) {
                out.push_back(token->second);
                return;
            }
        }

        struct Node {
            TokenId id;
            std::size_t prev, next;
        };
        struct Candidate {
            std::size_t rank, left;
            bool operator>(const Candidate& other) const {
                return rank != other.rank ? rank > other.rank : left > other.left;
            }
        };
        constexpr auto none = std::numeric_limits<std::size_t>::max();
        std::vector<Node> nodes;
        nodes.reserve(piece.size());
        bool previous_unknown = false;
        for (const unsigned char byte : piece) {
            const bool missing = byte_ids[byte] < 0;
            if (missing && unknown < 0) {
                throw std::runtime_error("Tokenizer vocabulary is missing byte " + std::to_string(byte));
            }
            if (!missing || !fuse_unknown || !previous_unknown) {
                const auto i = nodes.size();
                nodes.push_back({missing ? unknown : byte_ids[byte], i ? i - 1 : none, i + 1});
            }
            previous_unknown = missing;
        }
        nodes.back().next = none;

        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
        const auto add_pair = [&](std::size_t left) {
            const auto right = nodes[left].next;
            if (right != none) {
                if (const auto found = merges.find(pair_key(nodes[left].id, nodes[right].id)); found != merges.end()) {
                    queue.push({found->second.rank, left});
                }
            }
        };
        for (std::size_t i = 0; i + 1 < nodes.size(); ++i) {
            add_pair(i);
        }
        while (!queue.empty()) {
            const auto [rank, i] = queue.top();
            queue.pop();
            auto& left = nodes[i];
            if (left.id < 0 || left.next == none) {
                continue;
            }
            auto& right = nodes[left.next];
            const auto found = merges.find(pair_key(left.id, right.id));
            if (found == merges.end() || found->second.rank != rank) {
                continue;
            }
            left.id = found->second.id;
            left.next = right.next;
            right.id = -1;
            if (left.next != none) {
                nodes[left.next].prev = i;
            }
            if (left.prev != none) {
                add_pair(left.prev);
            }
            add_pair(i);
        }

        for (std::size_t i = 0; i != none; i = nodes[i].next) {
            out.push_back(nodes[i].id);
        }
    }

    void encode_text(std::string_view text, const MatchData& data, std::vector<TokenId>& out) const {
        if (text.empty()) {
            return;
        }
        std::vector<std::string_view> pieces{text}, next;
        for (const auto& split : splits) {
            next.clear();
            for (const auto piece : pieces) {
                split_piece(split, piece, data, next);
            }
            pieces.swap(next);
        }
        for (const auto piece : pieces) {
            encode_piece(piece, out);
        }
    }
};

Tokenizer::Tokenizer() : impl_(std::make_unique<Impl>()) {}
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

Tokenizer Tokenizer::from_json(const nlohmann::json& json) {
    Tokenizer tokenizer;
    auto& impl = *tokenizer.impl_;
    const auto& model = json.at("model");
    const auto normalizer = json.find("normalizer");
    if (model.at("type") != "BPE" ||
        (normalizer != json.end() && !normalizer->is_null() &&
         (!normalizer->is_object() || normalizer->value("type", "") != "Sequence" ||
          !normalizer->contains("normalizers") || normalizer->at("normalizers") != nlohmann::json::array())) ||
        model.value("byte_fallback", false) ||
        (model.contains("dropout") && !model.at("dropout").is_null() && model.at("dropout") != 0) ||
        (model.contains("continuing_subword_prefix") && !model.at("continuing_subword_prefix").is_null() &&
         model.at("continuing_subword_prefix") != "") ||
        (model.contains("end_of_word_suffix") && !model.at("end_of_word_suffix").is_null() &&
         model.at("end_of_word_suffix") != "")) {
        throw std::runtime_error("Unsupported tokenizer BPE configuration");
    }
    impl.ignore_merges = model.value("ignore_merges", false);
    impl.fuse_unknown = model.value("fuse_unk", false);

    const auto& vocab = model.at("vocab");
    const auto& merges = model.at("merges");
    const auto& added = json.at("added_tokens");
    if (!vocab.is_object() || !merges.is_array() || !added.is_array()) {
        throw std::runtime_error("Invalid tokenizer vocabulary, merges or added tokens");
    }
    impl.vocab.reserve(vocab.size());
    impl.tokens.reserve(vocab.size());
    for (const auto& [text, id] : vocab.items()) {
        const auto value = token_id(id);
        const auto entry = impl.vocab.emplace(text, value).first;
        if (text.empty() || !impl.tokens.emplace(value, entry->first).second) {
            throw std::runtime_error("Empty or duplicate tokenizer vocabulary entry");
        }
    }
    if (model.contains("unk_token") && !model.at("unk_token").is_null()) {
        impl.unknown = impl.vocab.at(model.at("unk_token").get<std::string>());
    }
    impl.glyph_bytes.fill(-1);
    int extended = 256;
    for (int byte = 0; byte < 256; ++byte) {
        const int code = bytelevel_direct(byte) ? byte : extended++;
        impl.glyph_bytes[code] = byte;
        auto& text = impl.byte_glyphs[byte];
        text = glyph(code);
        const auto found = impl.vocab.find(text);
        impl.byte_ids[byte] = found == impl.vocab.end() ? -1 : found->second;
    }

    impl.merges.reserve(merges.size());
    for (std::size_t i = 0; i < merges.size(); ++i) {
        const auto& merge = merges[i];
        std::string left, right;
        if (merge.is_string()) {
            const auto& text = merge.get_ref<const std::string&>();
            const auto separator = text.find(' ');
            if (separator == std::string::npos || text.find(' ', separator + 1) != std::string::npos) {
                throw std::runtime_error("Invalid tokenizer BPE merge");
            }
            left = text.substr(0, separator);
            right = text.substr(separator + 1);
        } else if (merge.is_array() && merge.size() == 2) {
            left = merge[0].get<std::string>();
            right = merge[1].get<std::string>();
        } else {
            throw std::runtime_error("Invalid tokenizer BPE merge");
        }
        if (!impl.merges.emplace(pair_key(impl.vocab.at(left), impl.vocab.at(right)),
                                 Impl::Merge{i, impl.vocab.at(left + right)}).second) {
            throw std::runtime_error("Duplicate tokenizer BPE merge");
        }
    }

    bool single_word = false, lstrip = false, rstrip = false;
    for (const auto& token : added) {
        const auto id = token_id(token.at("id"));
        Impl::AddedToken value{token.at("content").get<std::string>(), token.value("special", false),
                               token.value("single_word", false), token.value("lstrip", false),
                               token.value("rstrip", false)};
        if (value.text.empty()) {
            throw std::runtime_error("Empty added tokenizer token");
        }
        const auto first = static_cast<unsigned char>(value.text.front());
        single_word |= value.single_word;
        lstrip |= value.lstrip;
        rstrip |= value.rstrip;
        if (!impl.added.emplace(id, std::move(value)).second) {
            throw std::runtime_error("Duplicate added tokenizer token ID");
        }
        impl.added_by_first_byte[first].push_back(id);
    }
    for (auto& bucket : impl.added_by_first_byte) {
        std::sort(bucket.begin(), bucket.end(), [&](auto a, auto b) {
            const auto size_a = impl.added.at(a).text.size(), size_b = impl.added.at(b).text.size();
            return size_a != size_b ? size_a > size_b : a < b;
        });
    }
    for (const auto id : {kBosId, kEosId, TokenId{2}, kImageId}) {
        if (!impl.added.contains(id) || !impl.added.at(id).special) {
            throw std::runtime_error("Missing required tokenizer special token " + std::to_string(id));
        }
    }
    if (impl.added.at(kImageId).text != "<image>" || !impl.added.contains(kPageId) ||
        impl.added.at(kPageId).text != "<PAGE>") {
        throw std::runtime_error("Unexpected image or page token");
    }
    if (single_word) {
        impl.previous_word = compile_regex(R"(\w\z)");
        impl.next_word = compile_regex(R"(\w)");
    }
    if (lstrip) {
        impl.previous_space = compile_regex(R"(\s+\z)");
    }
    if (rstrip) {
        impl.next_space = compile_regex(R"(\s+)");
    }

    const auto& pre = json.at("pre_tokenizer");
    const auto& steps = pre.at("pretokenizers");
    if (pre.at("type") != "Sequence" || !steps.is_array() || steps.size() != 4) {
        throw std::runtime_error("Expected three Split pre-tokenizers followed by ByteLevel");
    }
    constexpr std::array behaviors{"Removed", "Isolated", "MergedWithPrevious", "MergedWithNext", "Contiguous"};
    for (std::size_t i = 0; i < 3; ++i) {
        const auto& step = steps[i];
        const auto behavior = step.at("behavior").get<std::string>();
        const auto found = std::find(behaviors.begin(), behaviors.end(), behavior);
        if (step.at("type") != "Split" || found == behaviors.end()) {
            throw std::runtime_error("Unsupported tokenizer Split configuration");
        }
        impl.splits.push_back({compile_regex(step.at("pattern").at("Regex").get_ref<const std::string&>()),
                               static_cast<Behavior>(found - behaviors.begin()), step.value("invert", false)});
    }
    const auto& bytelevel = steps[3];
    if (bytelevel.at("type") != "ByteLevel" || bytelevel.value("add_prefix_space", true)) {
        throw std::runtime_error("Expected ByteLevel without a prefix space");
    }
    if (bytelevel.value("use_regex", true)) {
        impl.splits.push_back({compile_regex(R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)"),
                               Behavior::Isolated, false});
    }
    return tokenizer;
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view utf8) const {
    std::vector<TokenId> result;
    if (utf8.empty()) {
        return result;
    }
    const MatchData data(pcre2_match_data_create(1, nullptr), pcre2_match_data_free);
    if (!data) {
        throw std::bad_alloc();
    }
    const auto& impl = *impl_;
    std::size_t start = 0;
    for (std::size_t pos = 0; pos < utf8.size();) {
        const auto& candidates = impl.added_by_first_byte[static_cast<unsigned char>(utf8[pos])];
        bool matched = false;
        for (const auto id : candidates) {
            const auto& token = impl.added.at(id);
            if (!utf8.substr(pos).starts_with(token.text)) {
                continue;
            }
            auto end = pos + token.text.size();
            auto begin = pos;
            if (token.single_word &&
                ((pos > start && match(impl.previous_word, utf8.substr(start, pos - start), 0, 0, data)) ||
                 (end < utf8.size() && match(impl.next_word, utf8, end, PCRE2_ANCHORED, data)))) {
                continue;
            }
            if (token.lstrip && begin > start &&
                match(impl.previous_space, utf8.substr(start, pos - start), 0, 0, data)) {
                begin = start + pcre2_get_ovector_pointer(data.get())[0];
            }
            if (token.rstrip && end < utf8.size() && match(impl.next_space, utf8, end, PCRE2_ANCHORED, data)) {
                end = pcre2_get_ovector_pointer(data.get())[1];
            }
            impl.encode_text(utf8.substr(start, begin - start), data, result);
            result.push_back(id);
            start = pos = end;
            matched = true;
            break;
        }
        if (!matched) {
            ++pos;
        }
    }
    impl.encode_text(utf8.substr(start), data, result);
    return result;
}

std::size_t Tokenizer::max_decoded_token_bytes() const noexcept {
    std::size_t bytes = 0;
    for (const auto& entry : impl_->tokens) bytes = std::max(bytes, entry.second.size());
    for (const auto& entry : impl_->added) bytes = std::max(bytes, entry.second.text.size());
    return 3 * bytes;
}

std::string Tokenizer::decode(std::span<const std::int32_t> ids) const {
    std::string text;
    for (const auto id : ids) {
        if (const auto added = impl_->added.find(id); added != impl_->added.end()) {
            text += added->second.text;
            continue;
        }
        const auto token = impl_->tokens.find(id);
        if (token == impl_->tokens.end()) {
            continue;
        }
        const auto piece = token->second;
        const auto start = text.size();
        for (std::size_t i = 0; i < piece.size();) {
            int code = static_cast<unsigned char>(piece[i++]);
            if (code >= 128) {
                code = code >= 0xc2 && code <= 0xc7 && i < piece.size() &&
                       (static_cast<unsigned char>(piece[i]) & 0xc0) == 0x80
                    ? ((code & 31) << 6) | (static_cast<unsigned char>(piece[i++]) & 63) : -1;
            }
            const auto byte = code < 0 ? -1 : impl_->glyph_bytes[code];
            if (byte < 0) {
                text.resize(start);
                text += piece;
                break;
            }
            text += static_cast<char>(byte);
        }
    }
    return replace_invalid_utf8(text);
}

}
