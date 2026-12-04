#include "ucor/uocr_loader.hpp"

#include <fcntl.h>
#include <openssl/sha.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include <unordered_map>
#include <utility>

namespace ucor {
namespace {

class Mapping {
public:
    explicit Mapping(const std::filesystem::path& path) {
        const auto fail = [&](const char* operation, int error) {
            throw std::system_error(error, std::generic_category(), std::string(operation) + " " + path.string());
        };

        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            fail("open", errno);
        }
        struct stat info{};
        if (fstat(fd, &info) < 0) {
            const int error = errno;
            close(fd);
            fail("fstat", error);
        }
        if (!S_ISREG(info.st_mode) || info.st_size < static_cast<off_t>(sizeof(UocrHeader)) ||
            static_cast<std::uintmax_t>(info.st_size) > std::numeric_limits<std::size_t>::max()) {
            close(fd);
            throw std::runtime_error("Invalid .uocr file size: " + path.string());
        }

        size_ = static_cast<std::size_t>(info.st_size);
        auto* address = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        if (address == MAP_FAILED) {
            const int error = errno;
            close(fd);
            fail("mmap", error);
        }
        fd_ = fd;
        data_ = static_cast<std::byte*>(address);
    }

    ~Mapping() {
        munmap(data_, size_);
        close(fd_);
    }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;

    std::span<const std::byte> bytes() const { return {data_, size_}; }

    std::span<const std::byte> keep_suffix(std::size_t offset) {
        const auto page_size = sysconf(_SC_PAGESIZE);
        if (page_size <= 0) {
            throw std::runtime_error("Cannot determine memory page size for .uocr mapping");
        }
        const auto prefix = offset - offset % static_cast<std::size_t>(page_size);
        if (prefix != 0 && munmap(data_, prefix) != 0) {
            throw std::system_error(errno, std::generic_category(), "munmap .uocr device weights");
        }
        data_ += prefix;
        size_ -= prefix;
        return bytes().subspan(offset - prefix);
    }

private:
    int fd_;
    std::byte* data_;
    std::size_t size_;
};

void check_padding(std::span<const std::byte> bytes) {
    if (std::any_of(bytes.begin(), bytes.end(), [](auto byte) { return byte != std::byte{}; })) {
        throw std::runtime_error("Nonzero .uocr padding");
    }
}

ModelMetadata parse_metadata(const UocrHeader& header, std::span<const std::byte> file) {
    const std::string_view text(reinterpret_cast<const char*>(file.data() + header.json_off), header.json_bytes);
    if (text.starts_with("\xEF\xBB\xBF") || text.find('\0') != std::string_view::npos) {
        throw std::runtime_error("Invalid .uocr metadata encoding");
    }
    auto json = nlohmann::json::parse(text);
    if (json.at("model_revision") != kModelRevision) {
        throw std::runtime_error("Unsupported .uocr model revision");
    }

    const bool v2 = is_v2_header(header);
    const bool v3 = is_v3_header(header);
    const auto profile = v3_profile(header);
    const bool w2 = profile == V3Profile::Dg2W2Kv4;
    const auto dtype = v3 ? DType::W4G64_SOA_DG2
        : !v2 && std::ranges::equal(header.pool_bytes, kFp16HeadPoolBytes) ? DType::IEEE_F16 : DType::W4G64_DG2;
    const auto manifest = v3 ? (w2 ? kV3W2ManifestSha256 : kV3W4ManifestSha256)
        : v2 ? kV2ManifestSha256
        : (dtype == DType::IEEE_F16 ? kFp16HeadManifestSha256 : kW4HeadManifestSha256);
    if (json.at("lm_head_dtype") != (v3 ? "w4g64_soa" : dtype == DType::IEEE_F16 ? "fp16" : "w4g64") ||
        json.at("offset_manifest_sha256") != manifest) {
        throw std::runtime_error(".uocr metadata does not match the weight layout");
    }

    const auto& grids = json.at("grid_candidates");
    std::size_t expected_grids = 0;
    for (std::uint32_t width = 1; width <= 16; ++width) {
        expected_grids += 16 / width;
    }
    if (!grids.is_array() || grids.size() != expected_grids - 1) {
        throw std::runtime_error("Incomplete .uocr preprocessing grids");
    }

    ModelMetadata metadata{};
    metadata.model_revision = kModelRevision;
    metadata.lm_head_dtype = dtype;
    metadata.offset_manifest_sha256 = manifest;
    metadata.format_version = header.version;
    metadata.v3_profile = profile;
    if (v2 || v3) {
        metadata.kv_slots = v3 ? kV3KvSlots : kV2KvSlots;
        metadata.pool_capacities = v3 ? (w2 ? kV3W2PoolCapacities : kV3W4PoolCapacities) : kV2PoolCapacities;
        const auto& version = json.at("format_version");
        const auto& kv_slots = json.at("kv_slots");
        const auto& capacities = json.at("pool_capacity_mib");
        if (!version.is_number_unsigned() || version != metadata.format_version ||
            !kv_slots.is_number_unsigned() || kv_slots != metadata.kv_slots ||
            !capacities.is_array() || capacities.size() != kDevicePoolCount) {
            throw std::runtime_error("Invalid .uocr batched KV metadata");
        }
        for (std::size_t i = 0; i < kDevicePoolCount; ++i) {
            if (!capacities[i].is_number_unsigned() || capacities[i] != (metadata.pool_capacities[i] >> 20)) {
                throw std::runtime_error("Invalid .uocr pool capacity metadata");
            }
        }
    }
    if (v3) {
        const auto& moe_bits = json.at("moe_bits");
        const auto& kv_bits = json.at("kv_bits");
        const auto& pool_bytes = json.at("pool_bytes");
        if (json.at("v3_profile") != (w2 ? "dg2-w2-kv4" : "dg2-w4-kv4") ||
            !moe_bits.is_number_unsigned() || moe_bits != (w2 ? 2 : 4) ||
            !kv_bits.is_number_unsigned() || kv_bits != 4 ||
            !pool_bytes.is_array() || pool_bytes.size() != kDevicePoolCount) {
            throw std::runtime_error("Invalid .uocr v3 profile metadata");
        }
        for (std::size_t i = 0; i < kDevicePoolCount; ++i) {
            if (!pool_bytes[i].is_number_unsigned() || pool_bytes[i] != header.pool_bytes[i]) {
                throw std::runtime_error("Invalid .uocr v3 pool byte metadata");
            }
        }
    }
    metadata.config = std::move(json.at("config"));
    metadata.tokenizer = std::move(json.at("tokenizer"));
    metadata.tokenizer_config = std::move(json.at("tokenizer_config"));
    metadata.special_tokens_map = std::move(json.at("special_tokens_map"));
    if (!metadata.config.is_object() || !metadata.tokenizer.at("model").is_object() ||
        !metadata.tokenizer_config.is_object() || !metadata.special_tokens_map.is_object()) {
        throw std::runtime_error("Invalid .uocr configuration or tokenizer metadata");
    }

    std::uint32_t previous_area = 0;
    for (const auto& grid : grids) {
        if (!grid.is_array() || grid.size() != 2 || !grid[0].is_number_unsigned() ||
            !grid[1].is_number_unsigned() || grid[0] < 1 || grid[0] > 16 || grid[1] < 1 || grid[1] > 16) {
            throw std::runtime_error("Invalid .uocr preprocessing grid");
        }
        const auto dims = grid.get<std::array<std::uint32_t, 2>>();
        const auto area = dims[0] * dims[1];
        if (area < 2 || area > 16 || area < previous_area ||
            std::find(metadata.grid_candidates.begin(), metadata.grid_candidates.end(), dims) !=
                metadata.grid_candidates.end()) {
            throw std::runtime_error("Invalid .uocr preprocessing grid order");
        }
        metadata.grid_candidates.push_back(dims);
        previous_area = area;
    }
    return metadata;
}

bool valid_model_tensor(const UocrTensorEntry& entry, std::string_view name, const ModelMetadata& metadata) {
    const auto dtype = static_cast<DType>(entry.dtype);
    if (name == "lm_head.weight") {
        return dtype == metadata.lm_head_dtype;
    }
    if (name == "model.vision_model.embeddings.position_ids") {
        return dtype == DType::I64 && entry.rank == 2 && entry.shape[0] == 1 && entry.shape[1] == 257;
    }
    if (metadata.format_version == kUocrV2Version) {
        if (name == "model.embed_tokens.weight") {
            return entry.pool == static_cast<std::uint8_t>(PoolId::HOST) && dtype == DType::IEEE_F16 &&
                entry.rank == 2 && entry.shape[0] == 129280 && entry.shape[1] == 1280 && entry.bytes == kV2HostBytes;
        }
        constexpr std::string_view layers = "model.layers.";
        if (name.starts_with(layers)) {
            const auto layer_end = name.find('.', layers.size());
            if (layer_end == std::string_view::npos) {
                return false;
            }
            const auto layer_tensor = name.substr(layer_end + 1);
            if (layer_tensor.starts_with("self_attn.indexer.")) {
                return false;
            }
            if (layer_tensor == "self_attn.q_proj.weight" || layer_tensor == "self_attn.k_proj.weight" ||
                layer_tensor == "self_attn.v_proj.weight" || layer_tensor == "self_attn.o_proj.weight" ||
                layer_tensor.starts_with("mlp.shared_experts.") || layer_tensor.starts_with("mlp.experts.") ||
                name.starts_with("model.layers.0.mlp.")) {
                return dtype == DType::W4G64_DG2;
            }
        }
        return dtype == DType::IEEE_F16;
    }
    if (entry.pool == static_cast<std::uint8_t>(PoolId::P1) || entry.pool == static_cast<std::uint8_t>(PoolId::P2)) {
        return dtype == DType::W4G64_DG2;
    }
    return dtype == DType::IEEE_F16;
}

}

struct Model::Impl {
    ModelMetadata metadata;
    std::array<std::uint64_t, kDevicePoolCount + 1> weight_bytes{};
    std::vector<UocrTensorEntry> entries;
    std::unordered_map<std::string_view, std::size_t> names;
    std::unique_ptr<Mapping> host_mapping;
    std::span<const std::byte> host_weights;
};

Model::Model() : impl_(std::make_unique<Impl>()) {}
Model::~Model() = default;
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;

Model Model::load(Runtime& runtime, const std::filesystem::path& path) {
    auto mapping = std::make_unique<Mapping>(path);
    const auto file = mapping->bytes();
    UocrHeader header;
    std::memcpy(&header, file.data(), sizeof(header));
    if (!valid_header(header, file.size())) {
        throw std::runtime_error("Invalid .uocr header: " + path.string());
    }

    const auto json_end = header.json_off + header.json_bytes;
    check_padding(file.subspan(json_end, header.data_off - json_end));

    Model model;
    auto& impl = *model.impl_;
    impl.metadata = parse_metadata(header, file);
    std::copy_n(header.pool_bytes, kDevicePoolCount, impl.weight_bytes.begin());
    impl.weight_bytes[static_cast<std::size_t>(PoolId::HOST)] = header.reserved[0];

    decltype(impl.weight_bytes) pool_bases{};
    const auto segment_count = model.has_batched_kv() ? pool_bases.size() : kDevicePoolCount;
    auto base = header.data_off;
    for (std::size_t i = 0; i < segment_count; ++i) {
        const auto bytes = impl.weight_bytes[i];
        if ((i < kDevicePoolCount && bytes > impl.metadata.pool_capacities[i]) || bytes % kSectionAlignment != 0) {
            throw std::runtime_error("Invalid .uocr weight pool size");
        }
        pool_bases[i] = base;
        base += bytes;
    }

    impl.entries.resize(header.tensor_count);
    std::memcpy(impl.entries.data(), file.data() + header.dir_off, impl.entries.size() * sizeof(UocrTensorEntry));
    impl.names.reserve(impl.entries.size());

    decltype(pool_bases) ends{};
    decltype(pool_bases) counts{};
    std::string_view previous;
    std::string manifest;
    if (!model.is_v3()) {
        manifest.reserve(impl.entries.size() * 80);
    }
    for (std::size_t i = 0; i < impl.entries.size(); ++i) {
        const auto& entry = impl.entries[i];
        const auto name = tensor_name(entry);
        if (!valid_tensor_entry(entry, header) || name <= previous ||
            (!model.is_v3() && !valid_model_tensor(entry, name, impl.metadata))) {
            throw std::runtime_error("Invalid or unsorted .uocr tensor entry #" + std::to_string(i));
        }
        auto& end = ends[entry.pool];
        if (align_up(end, kTensorAlignment) != entry.pool_off) {
            throw std::runtime_error("Invalid .uocr tensor offset: " + std::string(name));
        }
        check_padding(file.subspan(pool_bases[entry.pool] + end, entry.pool_off - end));
        if (is_soa_dtype(static_cast<DType>(entry.dtype))) {
            const auto scale_bytes = *dg2_tile_count(entry) * (kW4TileRows * 2);
            check_padding(file.subspan(pool_bases[entry.pool] + entry.pool_off + scale_bytes,
                                       *align_up(scale_bytes, kTensorAlignment) - scale_bytes));
        }
        end = entry.pool_off + entry.bytes;
        ++counts[entry.pool];
        impl.names.emplace(name, i);
        previous = name;

        if (!model.is_v3()) {
            manifest += name;
            manifest += '\t';
            manifest += std::to_string(entry.pool);
            manifest += '\t';
            manifest += std::to_string(entry.pool_off);
            manifest += '\t';
            manifest += std::to_string(entry.bytes);
            manifest += '\n';
        }
    }
    if (model.is_v3() && counts != decltype(counts){477, 960, 1152, 181, 1}) {
        throw std::runtime_error("Invalid .uocr v3 tensor counts");
    }
    for (std::size_t i = 0; i < segment_count; ++i) {
        if (align_up(ends[i], kSectionAlignment) != impl.weight_bytes[i]) {
            throw std::runtime_error("Invalid .uocr tensor directory extent");
        }
        check_padding(file.subspan(pool_bases[i] + ends[i], impl.weight_bytes[i] - ends[i]));
    }

    const auto manifest_data = model.is_v3()
        ? std::string_view{reinterpret_cast<const char*>(file.data() + header.dir_off), header.json_off - header.dir_off}
        : std::string_view{manifest};
    std::array<unsigned char, SHA256_DIGEST_LENGTH> digest{};
    if (!SHA256(reinterpret_cast<const unsigned char*>(manifest_data.data()), manifest_data.size(), digest.data())) {
        throw std::runtime_error("Cannot hash .uocr tensor manifest");
    }
    for (std::size_t i = 0; i < digest.size(); ++i) {
        const auto* hex = "0123456789abcdef";
        if (impl.metadata.offset_manifest_sha256[2 * i] != hex[digest[i] >> 4] ||
            impl.metadata.offset_manifest_sha256[2 * i + 1] != hex[digest[i] & 15]) {
            throw std::runtime_error("Unexpected .uocr tensor manifest");
        }
    }

    runtime.ensure_pools(impl.metadata.pool_capacities);
    Event uploaded;
    for (std::uint32_t i = 0; i < kDevicePoolCount; ++i) {
        const auto bytes = impl.weight_bytes[i];
        uploaded = runtime.upload_staged({i, 0, bytes}, file.subspan(pool_bases[i], bytes),
                                         std::span<const Event>{&uploaded, uploaded ? 1U : 0U});
    }
    uploaded.wait();
    if (model.has_batched_kv()) {
        impl.host_weights = mapping->keep_suffix(pool_bases[static_cast<std::size_t>(PoolId::HOST)]);
        impl.host_mapping = std::move(mapping);
    }
    return model;
}

DeviceSpan Model::tensor(std::string_view hf_name) const {
    const auto& entry = tensor_entry(hf_name);
    if (entry.pool == static_cast<std::uint8_t>(PoolId::HOST)) {
        throw std::logic_error(".uocr tensor resides in host memory: " + std::string(hf_name));
    }
    return {entry.pool, entry.pool_off, entry.bytes};
}

bool Model::has_tensor(std::string_view hf_name) const {
    return impl_->names.contains(hf_name);
}

const UocrTensorEntry& Model::tensor_entry(std::string_view hf_name) const {
    const auto found = impl_->names.find(hf_name);
    if (found == impl_->names.end()) {
        throw std::out_of_range("Unknown .uocr tensor: " + std::string(hf_name));
    }
    return impl_->entries[found->second];
}

const ModelMetadata& Model::metadata() const noexcept {
    return impl_->metadata;
}

std::uint64_t Model::pool_weight_bytes(PoolId pool) const noexcept {
    return impl_->weight_bytes[static_cast<std::size_t>(pool)];
}

std::uint64_t Model::host_weight_bytes() const noexcept {
    return pool_weight_bytes(PoolId::HOST);
}

std::span<const std::byte, 2560> Model::embedding_row(std::uint32_t token_id) const {
    if (!has_batched_kv()) {
        throw std::logic_error(".uocr v1 embeddings reside in device memory");
    }
    constexpr auto row_bytes = std::span<const std::byte, 2560>::extent;
    if (token_id >= impl_->host_weights.size() / row_bytes) {
        throw std::out_of_range(".uocr embedding token ID out of range");
    }
    return std::span<const std::byte, row_bytes>{impl_->host_weights.data() + token_id * row_bytes, row_bytes};
}

}
