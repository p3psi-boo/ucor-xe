#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace ucor {

struct alignas(8) UocrHeader {
    char magic[8];
    std::uint32_t version, header_bytes, entry_bytes, tensor_count;
    std::uint64_t dir_off, json_off, json_bytes, data_off, file_bytes;
    std::uint64_t pool_bytes[4], reserved[4];
};

struct alignas(8) UocrTensorEntry {
    char name[72];
    std::uint8_t rank, dtype, pool, layout;
    std::uint32_t shape[4], reserved32;
    std::uint64_t pool_off, bytes, reserved64[2];
};

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(UocrHeader) == 128 && alignof(UocrHeader) == 8);
static_assert(sizeof(UocrTensorEntry) == 128 && alignof(UocrTensorEntry) == 8);
static_assert(offsetof(UocrHeader, pool_bytes) == 64);
static_assert(offsetof(UocrTensorEntry, pool_off) == 96);

enum class DType : std::uint8_t {
    IEEE_F16 = 1, I64 = 2, W4G64_DG2 = 3, W4G64_SOA_DG2 = 4, W2G64_SOA_DG2 = 5
};
enum class PoolId : std::uint8_t { P0 = 0, P1 = 1, P2 = 2, P3 = 3, HOST = 4 };
enum class Layout : std::uint8_t { C_CONTIGUOUS = 0, DG2_N8_K64 = 1, DG2_N8_K64_SOA = 2 };
enum class V3Profile : std::uint8_t { None = 0, Dg2W4Kv4 = 1, Dg2W2Kv4 = 2 };

inline constexpr std::size_t kDevicePoolCount = 4;
inline constexpr std::string_view kUocrMagic = "UOCRXE01";
inline constexpr std::uint32_t kUocrVersion = 1;
inline constexpr std::uint32_t kUocrTensorCount = 2819;
inline constexpr std::uint64_t kTensorAlignment = 256;
inline constexpr std::uint64_t kSectionAlignment = 4096;
inline constexpr std::uint64_t kW4TileRows = 8;
inline constexpr std::uint64_t kW4GroupSize = 64;
inline constexpr std::uint64_t kW4TileBytes = 272;
inline constexpr std::array<std::uint64_t, kDevicePoolCount> kPoolCapacities{
    1280ULL << 20, 1600ULL << 20, 896ULL << 20, 1224ULL << 20
};
inline constexpr std::array<std::uint64_t, kDevicePoolCount> kFp16HeadPoolBytes{
    802750464, 584908800, 701890560, 1040793600
};
inline constexpr std::array<std::uint64_t, kDevicePoolCount> kW4HeadPoolBytes{
    802750464, 584908800, 701890560, 797745152
};
inline constexpr std::string_view kModelRevision = "cb16b920ec2249c4b280f3aa67942e00b5099122";
inline constexpr std::string_view kFp16HeadManifestSha256 =
    "2e4b44271fd9903002cb52fbdddb84cca92054fba0f7a7c8d385b6d0b760f51f";
inline constexpr std::string_view kW4HeadManifestSha256 =
    "1f379f1e3b72a0612f349b11592c12599932a302d0bf54d1bf281d275224ec3a";

inline constexpr std::string_view kUocrV2Magic = "UOCRXE02";
inline constexpr std::uint32_t kUocrV2Version = 2;
inline constexpr std::uint32_t kUocrV2TensorCount = 2771;
inline constexpr std::array<std::uint64_t, kDevicePoolCount> kV2PoolCapacities{
    960ULL << 20, 1052ULL << 20, 1164ULL << 20, 724ULL << 20
};
inline constexpr std::array<std::uint64_t, kDevicePoolCount> kV2PoolBytes{
    802750464ULL, 584908800ULL, 701890560ULL, 193613824ULL
};
inline constexpr std::uint64_t kV2HostBytes = 330956800ULL;
inline constexpr std::string_view kV2ManifestSha256 =
    "c7611c3cda036b14524ad0d607f9d9076f551b0cfd124f33e1b24a4da9f04b3a";

inline constexpr std::uint32_t kV2KvBlocks = 1024;
inline constexpr std::uint32_t kV2BlockTokens = 32;
inline constexpr std::uint32_t kV2KvSlots = 32768;
inline constexpr std::uint32_t kV2ScaleCols = 16;
inline constexpr std::uint64_t kV2K8Off = 584908800ULL;
inline constexpr std::uint64_t kV2K8End = 1088225280ULL;
inline constexpr std::uint64_t kV2KScaleOff = 1088225280ULL;
inline constexpr std::uint64_t kV2KScaleEnd = 1100808192ULL;
inline constexpr std::uint64_t kV2V8Off = 701890560ULL;
inline constexpr std::uint64_t kV2V8End = 1205207040ULL;
inline constexpr std::uint64_t kV2VScaleOff = 1205207040ULL;
inline constexpr std::uint64_t kV2VScaleEnd = 1217789952ULL;
inline constexpr std::uint64_t kV2IndexKOff = 193613824ULL;
inline constexpr std::uint64_t kV2IndexKEnd = 294277120ULL;
inline constexpr std::uint64_t kV2KBarOff = 294277120ULL;
inline constexpr std::uint64_t kV2KBarEnd = 300568576ULL;
inline constexpr std::uint64_t kV2P3WorkspaceOff = 300568576ULL;
inline constexpr std::uint64_t kV2P3Im2ColReserve = 18ULL << 20;
inline constexpr std::uint64_t kV2P0VisionOutReserve = 16ULL << 20;

static_assert(kDevicePoolCount == static_cast<std::size_t>(PoolId::HOST));
static_assert(kV2KvSlots == kV2KvBlocks * kV2BlockTokens);
static_assert(kV2K8Off == kV2PoolBytes[1] && kV2KScaleOff == kV2K8End &&
              kV2KScaleEnd <= kV2PoolCapacities[1]);
static_assert(kV2V8Off == kV2PoolBytes[2] && kV2VScaleOff == kV2V8End &&
              kV2VScaleEnd <= kV2PoolCapacities[2]);
static_assert(kV2IndexKOff == kV2PoolBytes[3] && kV2KBarOff == kV2IndexKEnd &&
              kV2P3WorkspaceOff == kV2KBarEnd &&
              kV2P3WorkspaceOff + kV2P3Im2ColReserve <= kV2PoolCapacities[3]);
static_assert(kV2PoolBytes[0] + kV2P0VisionOutReserve <= kV2PoolCapacities[0]);

inline constexpr std::string_view kUocrV3Magic = "UOCRXE03";
inline constexpr std::uint32_t kUocrV3Version = 3;
inline constexpr std::uint32_t kUocrV3TensorCount = 2771;
inline constexpr std::uint64_t kV3HostBytes = kV2HostBytes;
inline constexpr std::array<std::uint64_t, kDevicePoolCount> kV3W4PoolBytes{
    230604800ULL, 584908800ULL, 701890560ULL, 193613824ULL
};
inline constexpr std::array<std::uint64_t, kDevicePoolCount> kV3W4PoolCapacities{
    408ULL << 20, 1056ULL << 20, 1168ULL << 20, 512ULL << 20
};
inline constexpr std::array<std::uint64_t, kDevicePoolCount> kV3W2PoolBytes{
    230604800ULL, 309657600ULL, 371589120ULL, 193613824ULL
};
inline constexpr std::array<std::uint64_t, kDevicePoolCount> kV3W2PoolCapacities{
    408ULL << 20, 792ULL << 20, 852ULL << 20, 512ULL << 20
};
inline constexpr std::string_view kV3W4ManifestSha256 =
    "c621dcc9faa5c22aadda2fba1f16f8a113fc0b6a6c56d8a6b9816c44252681d2";
inline constexpr std::string_view kV3W2ManifestSha256 =
    "5d4c62a1a79bf1a33833dcf986703181c2aa41557ef9c1d3014ef853268c5a26";

inline constexpr std::uint32_t kV3KvBlocks = 2048;
inline constexpr std::uint32_t kV3BlockTokens = 32;
inline constexpr std::uint32_t kV3KvSlots = 65536;
inline constexpr std::uint32_t kV3BatchSlots = 64;
inline constexpr std::uint32_t kV3KvScaleCols = 10;
inline constexpr std::uint64_t kV3K4PlaneBytes = 12ULL * kV3KvSlots * kV3KvScaleCols * 64;
inline constexpr std::uint64_t kV3KvScalePlaneBytes = 12ULL * kV3KvSlots * kV3KvScaleCols * 2;
inline constexpr std::uint64_t kV3IndexKOff = 193613824ULL;
inline constexpr std::uint64_t kV3IndexKEnd = 394940416ULL;
inline constexpr std::uint64_t kV3KBarOff = 394940416ULL;
inline constexpr std::uint64_t kV3KBarEnd = 407523328ULL;
inline constexpr std::uint64_t kV3BlockTableOff = 407523328ULL;
inline constexpr std::uint64_t kV3BlockTableEnd = 408047616ULL;
inline constexpr std::uint64_t kV3AllowMaskOff = 408047616ULL;
inline constexpr std::uint64_t kV3AllowMaskEnd = 408244224ULL;
inline constexpr std::uint64_t kV3P3WorkspaceOff = 408244224ULL;
inline constexpr std::uint64_t kV3P3Im2ColOff = 517996544ULL;
inline constexpr std::uint64_t kV3P3Im2ColReserve = 18ULL << 20;
inline constexpr std::uint64_t kV3P0VisionOutOff = 383090688ULL;
inline constexpr std::uint64_t kV3P0VisionOutEnd = 427819008ULL;
inline constexpr std::uint64_t kV3W4K4Off = 584908800ULL;
inline constexpr std::uint64_t kV3W4K4End = 1088225280ULL;
inline constexpr std::uint64_t kV3W4KScaleOff = 1088225280ULL;
inline constexpr std::uint64_t kV3W4KScaleEnd = 1103953920ULL;
inline constexpr std::uint64_t kV3W4V4Off = 701890560ULL;
inline constexpr std::uint64_t kV3W4V4End = 1205207040ULL;
inline constexpr std::uint64_t kV3W4VScaleOff = 1205207040ULL;
inline constexpr std::uint64_t kV3W4VScaleEnd = 1220935680ULL;
inline constexpr std::uint64_t kV3W2K4Off = 309657600ULL;
inline constexpr std::uint64_t kV3W2K4End = 812974080ULL;
inline constexpr std::uint64_t kV3W2KScaleOff = 812974080ULL;
inline constexpr std::uint64_t kV3W2KScaleEnd = 828702720ULL;
inline constexpr std::uint64_t kV3W2V4Off = 371589120ULL;
inline constexpr std::uint64_t kV3W2V4End = 874905600ULL;
inline constexpr std::uint64_t kV3W2VScaleOff = 874905600ULL;
inline constexpr std::uint64_t kV3W2VScaleEnd = 890634240ULL;

static_assert(sizeof(UocrHeader) + sizeof(UocrTensorEntry) * kUocrV3TensorCount == 354816);
static_assert(kV3KvSlots == kV3KvBlocks * kV3BlockTokens &&
              kV3K4PlaneBytes == 503316480ULL && kV3KvScalePlaneBytes == 15728640ULL);
static_assert(kV3IndexKOff == kV3W4PoolBytes[3] && kV3IndexKOff == kV3W2PoolBytes[3] &&
              kV3IndexKEnd == kV3IndexKOff + 12ULL * kV3KvSlots * 128 * 2 &&
              kV3KBarOff == kV3IndexKEnd && kV3KBarEnd == kV3KBarOff + 12ULL * kV3KvBlocks * 128 * 4 &&
              kV3BlockTableOff == kV3KBarEnd && kV3BlockTableEnd == kV3BlockTableOff + kV3BatchSlots * kV3KvBlocks * 4 &&
              kV3AllowMaskOff == kV3BlockTableEnd && kV3AllowMaskEnd == kV3AllowMaskOff + 768ULL * kV3BatchSlots * 4 &&
              kV3P3WorkspaceOff == kV3AllowMaskEnd && kV3P3WorkspaceOff < kV3P3Im2ColOff &&
              kV3P3Im2ColOff + kV3P3Im2ColReserve == kV3W4PoolCapacities[3] &&
              kV3W4PoolCapacities[3] == kV3W2PoolCapacities[3]);
static_assert(kV3P0VisionOutOff >= kV3W4PoolBytes[0] && kV3P0VisionOutOff >= kV3W2PoolBytes[0] &&
              kV3P0VisionOutEnd == kV3P0VisionOutOff + kV3BatchSlots * 273ULL * 1280 * 2 &&
              kV3P0VisionOutEnd == kV3W4PoolCapacities[0] && kV3P0VisionOutEnd == kV3W2PoolCapacities[0]);
static_assert(kV3W4K4Off == kV3W4PoolBytes[1] && kV3W4K4End == kV3W4K4Off + kV3K4PlaneBytes &&
              kV3W4KScaleOff == kV3W4K4End && kV3W4KScaleEnd == kV3W4KScaleOff + kV3KvScalePlaneBytes &&
              kV3W4KScaleEnd <= kV3W4PoolCapacities[1]);
static_assert(kV3W4V4Off == kV3W4PoolBytes[2] && kV3W4V4End == kV3W4V4Off + kV3K4PlaneBytes &&
              kV3W4VScaleOff == kV3W4V4End && kV3W4VScaleEnd == kV3W4VScaleOff + kV3KvScalePlaneBytes &&
              kV3W4VScaleEnd <= kV3W4PoolCapacities[2]);
static_assert(kV3W2K4Off == kV3W2PoolBytes[1] && kV3W2K4End == kV3W2K4Off + kV3K4PlaneBytes &&
              kV3W2KScaleOff == kV3W2K4End && kV3W2KScaleEnd == kV3W2KScaleOff + kV3KvScalePlaneBytes &&
              kV3W2KScaleEnd <= kV3W2PoolCapacities[1]);
static_assert(kV3W2V4Off == kV3W2PoolBytes[2] && kV3W2V4End == kV3W2V4Off + kV3K4PlaneBytes &&
              kV3W2VScaleOff == kV3W2V4End && kV3W2VScaleEnd == kV3W2VScaleOff + kV3KvScalePlaneBytes &&
              kV3W2VScaleEnd <= kV3W2PoolCapacities[2]);

constexpr std::optional<std::uint64_t> checked_add(std::uint64_t a, std::uint64_t b) noexcept {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
        return std::nullopt;
    }
    return a + b;
}

constexpr std::optional<std::uint64_t> checked_mul(std::uint64_t a, std::uint64_t b) noexcept {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        return std::nullopt;
    }
    return a * b;
}

constexpr std::optional<std::uint64_t> align_up(std::uint64_t value, std::uint64_t alignment) noexcept {
    if (alignment == 0) {
        return std::nullopt;
    }
    return checked_add(value, (alignment - value % alignment) % alignment);
}

constexpr std::string_view tensor_name(const UocrTensorEntry& entry) noexcept {
    const std::string_view name{entry.name, sizeof(entry.name)};
    return name.substr(0, name.find('\0'));
}

constexpr bool is_v2_header(const UocrHeader& header) noexcept {
    return header.version == kUocrV2Version &&
        std::string_view{header.magic, sizeof(header.magic)} == kUocrV2Magic;
}

constexpr bool is_v3_header(const UocrHeader& header) noexcept {
    return header.version == kUocrV3Version &&
        std::string_view{header.magic, sizeof(header.magic)} == kUocrV3Magic;
}

constexpr V3Profile v3_profile(const UocrHeader& header) noexcept {
    if (is_v3_header(header)) {
        if (std::ranges::equal(header.pool_bytes, kV3W4PoolBytes)) {
            return V3Profile::Dg2W4Kv4;
        }
        if (std::ranges::equal(header.pool_bytes, kV3W2PoolBytes)) {
            return V3Profile::Dg2W2Kv4;
        }
    }
    return V3Profile::None;
}

constexpr bool valid_header(const UocrHeader& header, std::uint64_t file_size) noexcept {
    const bool v2 = is_v2_header(header);
    const bool v3 = is_v3_header(header);
    if ((!v2 && !v3 && (header.version != kUocrVersion ||
                 std::string_view{header.magic, sizeof(header.magic)} != kUocrMagic)) ||
        header.header_bytes != sizeof(UocrHeader) || header.entry_bytes != sizeof(UocrTensorEntry) ||
        header.tensor_count != (v3 ? kUocrV3TensorCount : v2 ? kUocrV2TensorCount : kUocrTensorCount) ||
        header.dir_off != sizeof(UocrHeader) ||
        header.json_off != header.dir_off + sizeof(UocrTensorEntry) * header.tensor_count ||
        header.json_bytes == 0 || header.file_bytes != file_size) {
        return false;
    }
    const auto json_end = checked_add(header.json_off, header.json_bytes);
    if (!json_end || align_up(*json_end, kSectionAlignment) != header.data_off) {
        return false;
    }
    const auto host_bytes = v3 ? kV3HostBytes : v2 ? kV2HostBytes : 0;
    if ((v3 ? v3_profile(header) == V3Profile::None
            : v2 ? !std::ranges::equal(header.pool_bytes, kV2PoolBytes)
                 : !std::ranges::equal(header.pool_bytes, kFp16HeadPoolBytes) &&
                   !std::ranges::equal(header.pool_bytes, kW4HeadPoolBytes)) ||
        header.reserved[0] != host_bytes || header.reserved[1] != 0 ||
        header.reserved[2] != 0 || header.reserved[3] != 0) {
        return false;
    }
    auto end = header.data_off;
    for (const auto bytes : header.pool_bytes) {
        const auto next = checked_add(end, bytes);
        if (!next) {
            return false;
        }
        end = *next;
    }
    return checked_add(end, host_bytes) == file_size;
}

constexpr bool is_soa_dtype(DType dtype) noexcept {
    return dtype == DType::W4G64_SOA_DG2 || dtype == DType::W2G64_SOA_DG2;
}

constexpr std::optional<std::uint64_t> dg2_tile_count(const UocrTensorEntry& entry) noexcept {
    return checked_mul((entry.shape[0] + kW4TileRows - 1) / kW4TileRows,
                       (entry.shape[1] + kW4GroupSize - 1) / kW4GroupSize);
}

constexpr bool valid_tensor_entry(const UocrTensorEntry& entry, const UocrHeader& header) noexcept {
    const bool v2 = is_v2_header(header);
    const bool v3 = is_v3_header(header);
    if (!v2 && !v3 && (header.version != kUocrVersion ||
                std::string_view{header.magic, sizeof(header.magic)} != kUocrMagic)) {
        return false;
    }
    const auto name = tensor_name(entry);
    const auto dtype = static_cast<DType>(entry.dtype);
    const auto layout = static_cast<Layout>(entry.layout);
    const bool host = entry.pool == static_cast<std::uint8_t>(PoolId::HOST);
    if (entry.pool >= kDevicePoolCount &&
        !((v2 || v3) && host && name == "model.embed_tokens.weight" &&
          dtype == DType::IEEE_F16 && layout == Layout::C_CONTIGUOUS)) {
        return false;
    }
    const auto pool_bytes = host ? header.reserved[0] : header.pool_bytes[entry.pool];
    if (name.empty() || name.size() == sizeof(entry.name) ||
        entry.rank == 0 || entry.rank > 4 ||
        entry.reserved32 != 0 || entry.reserved64[0] != 0 || entry.reserved64[1] != 0 ||
        entry.pool_off % kTensorAlignment != 0 || entry.pool_off > pool_bytes ||
        entry.bytes > pool_bytes - entry.pool_off) {
        return false;
    }
    for (const unsigned char ch : name) {
        if (ch <= 0x20 || ch >= 0x7f) {
            return false;
        }
    }
    for (std::size_t i = name.size() + 1; i < sizeof(entry.name); ++i) {
        if (entry.name[i] != '\0') {
            return false;
        }
    }
    for (std::size_t i = 0; i < 4; ++i) {
        if (entry.shape[i] == 0 || (i >= entry.rank && entry.shape[i] != 1)) {
            return false;
        }
    }
    if (dtype == DType::W4G64_DG2) {
        const auto tiles = dg2_tile_count(entry);
        return !v3 && layout == Layout::DG2_N8_K64 && entry.rank == 2 && tiles &&
            checked_mul(*tiles, kW4TileBytes) == entry.bytes;
    }
    if (is_soa_dtype(dtype)) {
        const auto tiles = dg2_tile_count(entry);
        if (!v3 || layout != Layout::DG2_N8_K64_SOA || entry.rank != 2 || !tiles) {
            return false;
        }
        const auto scale_bytes = checked_mul(*tiles, kW4TileRows * 2);
        const auto payload_bytes = checked_mul(*tiles, kW4GroupSize * (dtype == DType::W4G64_SOA_DG2 ? 4 : 2));
        const auto data = scale_bytes ? align_up(*scale_bytes, kTensorAlignment) : std::nullopt;
        return data && payload_bytes && checked_add(*data, *payload_bytes) == entry.bytes;
    }
    if (layout != Layout::C_CONTIGUOUS || (dtype != DType::IEEE_F16 && dtype != DType::I64)) {
        return false;
    }
    std::uint64_t bytes = dtype == DType::IEEE_F16 ? 2 : 8;
    for (const auto dim : entry.shape) {
        const auto next = checked_mul(bytes, dim);
        if (!next) {
            return false;
        }
        bytes = *next;
    }
    return bytes == entry.bytes;
}

constexpr std::uint64_t tensor_file_offset(const UocrHeader& header,
                                           const UocrTensorEntry& entry) noexcept {
    auto offset = header.data_off;
    for (std::size_t pool = 0; pool < entry.pool; ++pool) {
        offset += header.pool_bytes[pool];
    }
    return offset + entry.pool_off;
}

}
