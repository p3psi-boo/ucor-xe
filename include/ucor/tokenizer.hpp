#pragma once

#include <nlohmann/json_fwd.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ucor {

class Tokenizer {
public:
    static constexpr std::int32_t kBosId = 0;
    static constexpr std::int32_t kEosId = 1;
    static constexpr std::int32_t kImageId = 128815;
    static constexpr std::int32_t kPageId = 128827;

    static Tokenizer from_json(const nlohmann::json& tokenizer_json);

    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    std::vector<std::int32_t> encode(std::string_view utf8) const;
    std::size_t max_decoded_token_bytes() const noexcept;
    std::string decode(std::span<const std::int32_t> ids) const;

private:
    Tokenizer();

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
