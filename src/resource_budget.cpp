#include "resource_budget.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <charconv>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <sched.h>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace ucor::engine {
namespace {

namespace fs = std::filesystem;

std::mutex ledger_mutex;
std::map<std::uint64_t, std::uint64_t> ledger;

std::uint64_t disk_device(const fs::path& path) {
    struct stat info{};
    if (::stat(path.c_str(), &info) != 0)
        throw ResourceFailure("could not identify work filesystem: " + path.string());
    return info.st_dev;
}

std::uint64_t disk_available(const fs::path& path, std::uint64_t reserved) {
    std::error_code error;
    const auto space = fs::space(path, error);
    if (error) throw ResourceFailure("could not probe work filesystem: " + error.message());
    if (space.capacity == std::numeric_limits<std::uintmax_t>::max() ||
        space.available == std::numeric_limits<std::uintmax_t>::max())
        throw ResourceFailure("work filesystem did not report capacity and available space");
    const auto safety = std::max(64 * kMiB, std::min<std::uint64_t>(space.capacity / 100, 1024 * kMiB));
    return space.available > safety && space.available - safety > reserved ? space.available - safety - reserved : 0;
}

std::ifstream required_file(const fs::path& path) {
    std::ifstream file(path);
    if (!file) throw ResourceFailure("could not read resource probe: " + path.string());
    return file;
}

std::uint64_t number(const std::string& text, const fs::path& path) {
    std::uint64_t value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw ResourceFailure("invalid resource value: " + path.string());
    return value;
}

std::string value_at(const fs::path& path) {
    auto file = required_file(path);
    std::string value;
    if (!(file >> value)) throw ResourceFailure("empty resource value: " + path.string());
    return value;
}

bool controller(std::string_view controllers, std::string_view name) {
    while (!controllers.empty()) {
        const auto comma = controllers.find(',');
        if (controllers.substr(0, comma) == name) return true;
        if (comma == controllers.npos) break;
        controllers.remove_prefix(comma + 1);
    }
    return false;
}

fs::path mount_path(std::string text) {
    for (std::size_t index = 0; index < text.size(); ++index) {
        if (text[index] != '\\' || index + 3 >= text.size()) continue;
        unsigned octal{};
        const auto [end, error] = std::from_chars(text.data() + index + 1, text.data() + index + 4, octal, 8);
        if (error == std::errc{} && end == text.data() + index + 4)
            text.replace(index, 4, 1, static_cast<char>(octal));
    }
    return fs::path(text).lexically_normal();
}

struct Hierarchy {
    fs::path group;
    bool unified, memory, cpu;
    bool found = false;
};

std::vector<Hierarchy> hierarchies() {
    auto file = required_file("/proc/self/cgroup");
    std::vector<Hierarchy> result;
    for (std::string line; std::getline(file, line);) {
        const auto first = line.find(':');
        const auto last = line.find(':', first + 1);
        if (first == line.npos || last == line.npos || last + 1 == line.size())
            throw ResourceFailure("invalid process cgroup membership");
        const auto controllers = std::string_view(line).substr(first + 1, last - first - 1);
        const bool unified = first == 1 && line.front() == '0' && controllers.empty();
        const bool memory = unified || controller(controllers, "memory");
        const bool cpu = unified || controller(controllers, "cpu");
        if (memory || cpu) result.push_back({fs::path(line.substr(last + 1)).lexically_normal(), unified, memory, cpu});
    }
    if (!file.eof()) throw ResourceFailure("could not read process cgroup membership");
    return result;
}

void limit_memory(SystemResources& result, const fs::path& limit, const fs::path& usage, bool unified) {
    if (!fs::exists(limit)) {
        if (unified) return;
        throw ResourceFailure("missing cgroup memory limit: " + limit.string());
    }
    const auto raw = value_at(limit);
    if (unified && raw == "max") return;
    const auto maximum = number(raw, limit);
    if (!unified && maximum >= (std::uint64_t{1} << 63) - (std::uint64_t{1} << 20)) return;
    const auto current = number(value_at(usage), usage);
    result.memory_bytes = std::min(result.memory_bytes, maximum > current ? maximum - current : 0);
}

void limit_cpu(SystemResources& result, const fs::path& group, bool unified) {
    const auto path = group / (unified ? "cpu.max" : "cpu.cfs_quota_us");
    if (!fs::exists(path)) {
        if (unified) return;
        throw ResourceFailure("missing cgroup CPU quota: " + path.string());
    }
    auto file = required_file(path);
    std::string quota, period;
    if (!(file >> quota)) throw ResourceFailure("empty cgroup CPU quota: " + path.string());
    if (quota == (unified ? "max" : "-1")) return;
    if (unified) file >> period;
    else period = value_at(group / "cpu.cfs_period_us");
    const auto divisor = number(period, path);
    if (!divisor) throw ResourceFailure("zero cgroup CPU period: " + path.string());
    result.cpu_count = std::min<std::uint64_t>(result.cpu_count, std::max<std::uint64_t>(1, number(quota, path) / divisor));
}

void cgroup_limits(SystemResources& result) {
    auto groups = hierarchies();
    auto file = required_file("/proc/self/mountinfo");
    for (std::string line; std::getline(file, line);) {
        const auto separator = line.find(" - ");
        if (separator == line.npos) throw ResourceFailure("invalid mountinfo entry");
        std::istringstream tail(line.substr(separator + 3));
        std::string type, source, options;
        tail >> type >> source >> options;
        if (type != "cgroup" && type != "cgroup2") continue;
        std::istringstream fields(line.substr(0, separator));
        std::string id, parent, device, root, point;
        if (!(fields >> id >> parent >> device >> root >> point))
            throw ResourceFailure("invalid cgroup mountinfo entry");
        const auto mountpoint = mount_path(point);
        const auto mountroot = mount_path(root);
        for (auto& group : groups) {
            if (group.unified != (type == "cgroup2")) continue;
            const bool memory = group.memory && (group.unified || controller(options, "memory"));
            const bool cpu = group.cpu && (group.unified || controller(options, "cpu"));
            if (!memory && !cpu) continue;
            auto relative = group.group.lexically_relative(mountroot);
            if (relative.empty() || *relative.begin() == "..") {
                if (group.group != "/") continue;
                relative = ".";
            }
            auto directory = relative == "." ? mountpoint : (mountpoint / relative).lexically_normal();
            if (!fs::is_directory(directory)) continue;
            group.found = true;
            for (;;) {
                if (memory) {
                    if (group.unified) {
                        limit_memory(result, directory / "memory.max", directory / "memory.current", true);
                        limit_memory(result, directory / "memory.high", directory / "memory.current", true);
                    } else {
                        limit_memory(result, directory / "memory.limit_in_bytes", directory / "memory.usage_in_bytes", false);
                    }
                }
                if (cpu) limit_cpu(result, directory, group.unified);
                if (directory == mountpoint) break;
                directory = directory.parent_path();
            }
        }
    }
    if (!file.eof() || std::ranges::any_of(groups, [](const auto& group) { return !group.found; }))
        throw ResourceFailure("could not locate process cgroup resource limits");
}

std::uint32_t affinity_count() {
    for (std::size_t size = sizeof(cpu_set_t); size <= 1024 * 1024; size *= 2) {
        std::vector<unsigned long> mask(size / sizeof(unsigned long));
        if (sched_getaffinity(0, size, reinterpret_cast<cpu_set_t*>(mask.data())) != 0) {
            if (errno == EINVAL) continue;
            break;
        }
        std::uint32_t count = 0;
        for (const auto bits : mask) count += std::popcount(bits);
        return std::max(1U, count);
    }
    throw ResourceFailure("could not read CPU affinity");
}

std::uint64_t memory_available() {
    const fs::path path = "/proc/meminfo";
    auto file = required_file(path);
    for (std::string line; std::getline(file, line);) {
        if (!line.starts_with("MemAvailable:")) continue;
        std::istringstream entry(line.substr(13));
        std::string value, unit;
        if (!(entry >> value >> unit) || unit != "kB") break;
        const auto kib = number(value, path);
        if (kib <= std::numeric_limits<std::uint64_t>::max() / 1024) return kib * 1024;
        break;
    }
    throw ResourceFailure("could not read MemAvailable from /proc/meminfo");
}

}

DiskReservation::DiskReservation(const fs::path& directory)
    : directory_(directory), device_(disk_device(directory)) {}

DiskReservation::~DiskReservation() { release(); }

void DiskReservation::grow(std::uint64_t bytes) {
    if (bytes) reserve(bytes, 0);
}

void DiskReservation::ensure(std::uint64_t bytes, std::uint64_t preferred_balance) {
    if (bytes > bytes_) reserve(bytes - bytes_, std::max(bytes, preferred_balance) - bytes_);
}

void DiskReservation::reserve(std::uint64_t required, std::uint64_t preferred) {
    std::lock_guard lock(ledger_mutex);
    const auto it = ledger.find(device_);
    const auto reserved = it == ledger.end() ? 0 : it->second;
    const auto available = disk_available(directory_, reserved);
    if (required > available)
        throw DiskFull("insufficient disk space after accounting for concurrent writes and the safety reserve");
    const auto grant = preferred <= available ? std::max(required, preferred) : required;
    ledger[device_] = reserved + grant;
    bytes_ += grant;
}

void DiskReservation::consume(std::uint64_t bytes) noexcept {
    std::lock_guard lock(ledger_mutex);
    const auto delta = std::min(bytes_, bytes);
    if (!delta) return;
    bytes_ -= delta;
    const auto it = ledger.find(device_);
    if (it == ledger.end()) return;
    it->second -= std::min(it->second, delta);
    if (!it->second) ledger.erase(it);
}

std::uint64_t DiskReservation::reserved(const fs::path& directory) {
    const auto device = disk_device(directory);
    std::lock_guard lock(ledger_mutex);
    const auto it = ledger.find(device);
    return it == ledger.end() ? 0 : it->second;
}

SystemResources probe_system_resources(const fs::path& path, std::uint64_t reserved_disk_bytes) {
    SystemResources result{memory_available(), disk_available(path, reserved_disk_bytes), affinity_count()};
    cgroup_limits(result);
    return result;
}

std::variant<SegmentPlan, ResourceFailure> plan_segment(const SystemResources& snapshot,
    const EngineLimits& limits, std::uint32_t remaining) {
    if (!snapshot.disk_bytes) return ResourceFailure("insufficient disk space for OCR staging");
    const auto headroom = std::max(snapshot.memory_bytes / 4, 4 * kPageRgbBytes);
    const auto budget = snapshot.memory_bytes > headroom ? snapshot.memory_bytes - headroom : 0;
    const auto store = std::min(128 * kMiB, budget / 8);
    if (store < kMiB) return ResourceFailure("insufficient memory for the MuPDF store");
    for (auto pages = std::min(remaining, limits.max_segment_pages); pages; --pages) {
        for (auto raster = std::min(pages, snapshot.cpu_count); raster; --raster) {
            auto left = budget - store;
            const auto fits = [&](std::uint64_t bytes) {
                if (bytes > left) return false;
                left -= bytes;
                return true;
            };
            if (fits(2 * raster * limits.raster_page_bytes) && fits(limits.carry_bytes) && fits(2 * kPageRgbBytes) &&
                fits(limits.fixed_host_bytes) && limits.host_bytes_per_page <= left / pages)
                return SegmentPlan{pages, raster, static_cast<std::size_t>(store)};
        }
        if (limits.natural_window) break;
    }
    return ResourceFailure("insufficient memory for the smallest legal OCR segment");
}

}
