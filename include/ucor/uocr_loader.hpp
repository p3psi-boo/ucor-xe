#pragma once

#include "ucor/ocl_runtime.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ucor {

struct ModelMetadata {
    std::string model_revision;
    nlohmann::json config;
    nlohmann::json tokenizer;
    nlohmann::json tokenizer_config;
    nlohmann::json special_tokens_map;
    std::vector<std::array<std::uint32_t, 2>> grid_candidates;
    DType lm_head_dtype;
    std::string offset_manifest_sha256;
    std::uint32_t format_version = kUocrVersion;
    std::uint32_t kv_slots = 16384;
    std::array<std::uint64_t, kDevicePoolCount> pool_capacities = kPoolCapacities;
    V3Profile v3_profile = V3Profile::None;
};

class Model {
public:
    static Model load(Runtime& runtime, const std::filesystem::path& path);

    ~Model();
    Model(Model&&) noexcept;
    Model& operator=(Model&&) noexcept;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    DeviceSpan tensor(std::string_view hf_name) const;
    bool has_tensor(std::string_view hf_name) const;
    const UocrTensorEntry& tensor_entry(std::string_view hf_name) const;
    const ModelMetadata& metadata() const noexcept;
    const nlohmann::json& tokenizer_json() const noexcept { return metadata().tokenizer; }
    std::span<const std::array<std::uint32_t, 2>> preprocess_candidates() const noexcept {
        return metadata().grid_candidates;
    }
    DType lm_head_dtype() const noexcept { return metadata().lm_head_dtype; }
    std::uint64_t pool_weight_bytes(PoolId pool) const noexcept;
    std::uint32_t format_version() const noexcept { return metadata().format_version; }
    bool is_v2() const noexcept { return format_version() == kUocrV2Version; }
    bool is_v3() const noexcept { return format_version() == kUocrV3Version; }
    bool has_batched_kv() const noexcept { return format_version() >= kUocrV2Version; }
    V3Profile v3_profile() const noexcept { return metadata().v3_profile; }
    std::uint32_t moe_bits() const noexcept { return v3_profile() == V3Profile::Dg2W2Kv4 ? 2 : 4; }
    bool has_int4_kv() const noexcept { return is_v3(); }
    bool has_soa_weights() const noexcept { return is_v3(); }
    std::array<std::uint64_t, kDevicePoolCount> pool_capacities() const noexcept {
        return metadata().pool_capacities;
    }
    std::uint64_t host_weight_bytes() const noexcept;
    std::span<const std::byte, 2560> embedding_row(std::uint32_t token_id) const;

private:
    Model();

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
