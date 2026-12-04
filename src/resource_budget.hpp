#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <variant>

namespace ucor::engine {

inline constexpr std::uint64_t kMiB = 1024 * 1024;
inline constexpr std::uint32_t kRasterSide = 2048;
inline constexpr std::uint32_t kRasterRoundedSide = kRasterSide + 1;
constexpr std::uint64_t raster_rgb_bytes(std::uint32_t side) {
    return std::uint64_t{side} * side * 3;
}
inline constexpr std::uint64_t kPageRgbBytes = raster_rgb_bytes(kRasterRoundedSide);

struct ResourceFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct DiskFull : ResourceFailure {
    using ResourceFailure::ResourceFailure;
};

class DiskReservation {
public:
    explicit DiskReservation(const std::filesystem::path& directory);
    ~DiskReservation();
    DiskReservation(const DiskReservation&) = delete;
    DiskReservation& operator=(const DiskReservation&) = delete;

    void grow(std::uint64_t bytes);
    void ensure(std::uint64_t bytes, std::uint64_t preferred_balance);
    void consume(std::uint64_t bytes) noexcept;
    void release() noexcept { consume(bytes_); }

    static std::uint64_t reserved(const std::filesystem::path& directory);

private:
    void reserve(std::uint64_t required, std::uint64_t preferred);

    std::filesystem::path directory_;
    std::uint64_t device_;
    std::uint64_t bytes_ = 0;
};

struct SystemResources {
    std::uint64_t memory_bytes, disk_bytes;
    std::uint32_t cpu_count;
};

struct EngineLimits {
    std::uint32_t max_segment_pages;
    bool natural_window;
    std::uint64_t carry_bytes, fixed_host_bytes, host_bytes_per_page;
    std::uint64_t raster_page_bytes = kPageRgbBytes;
};

struct SegmentPlan {
    std::uint32_t segment_pages, raster_concurrency;
    std::size_t mupdf_store_bytes;
};

SystemResources probe_system_resources(const std::filesystem::path& work_dir, std::uint64_t reserved_disk_bytes);
std::variant<SegmentPlan, ResourceFailure> plan_segment(const SystemResources& snapshot,
    const EngineLimits& limits, std::uint32_t remaining);

}
