#include "ucor/ocl_runtime.hpp"

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl_ext.h>
#include <level_zero/ze_api.h>
#include <dlfcn.h>
#include <link.h>
#include <openssl/sha.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <limits>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

struct _cl_command_buffer_khr;
struct _cl_mutable_command_khr;

namespace ucor {
namespace {

constexpr std::size_t kStageBytes = 16U << 20;
constexpr std::size_t kProfileEventLimit = 4096;

void check(cl_int status, const char* operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": OpenCL error " + std::to_string(status));
    }
}

template<class Handle, cl_int (*Release)(Handle)>
struct ClRelease {
    void operator()(Handle handle) const noexcept { Release(handle); }
};

template<class Handle, cl_int (*Release)(Handle)>
using ClOwner = std::unique_ptr<std::remove_pointer_t<Handle>, ClRelease<Handle, Release>>;

using Buffer = ClOwner<cl_mem, clReleaseMemObject>;
using Program = ClOwner<cl_program, clReleaseProgram>;

using cl_command_buffer_khr = _cl_command_buffer_khr*;
using cl_mutable_command_khr = _cl_mutable_command_khr*;
using cl_sync_point_khr = cl_uint;
using cl_command_buffer_properties_khr = cl_properties;
using cl_command_properties_khr = cl_properties;

struct CommandBufferApi {
    using Create = cl_command_buffer_khr (CL_API_CALL *)(
        cl_uint, const cl_command_queue*, const cl_command_buffer_properties_khr*, cl_int*);
    using Unary = cl_int (CL_API_CALL *)(cl_command_buffer_khr);
    using Enqueue = cl_int (CL_API_CALL *)(
        cl_uint, cl_command_queue*, cl_command_buffer_khr, cl_uint, const cl_event*, cl_event*);
    using Kernel = cl_int (CL_API_CALL *)(
        cl_command_buffer_khr, cl_command_queue, const cl_command_properties_khr*, cl_kernel, cl_uint,
        const size_t*, const size_t*, const size_t*, cl_uint, const cl_sync_point_khr*,
        cl_sync_point_khr*, cl_mutable_command_khr*);
    using Copy = cl_int (CL_API_CALL *)(
        cl_command_buffer_khr, cl_command_queue, const cl_command_properties_khr*, cl_mem, cl_mem,
        size_t, size_t, size_t, cl_uint, const cl_sync_point_khr*, cl_sync_point_khr*, cl_mutable_command_khr*);
    using Fill = cl_int (CL_API_CALL *)(
        cl_command_buffer_khr, cl_command_queue, const cl_command_properties_khr*, cl_mem, const void*,
        size_t, size_t, size_t, cl_uint, const cl_sync_point_khr*, cl_sync_point_khr*, cl_mutable_command_khr*);

    Create create = nullptr;
    Unary finalize = nullptr;
    Unary retain = nullptr;
    Unary release = nullptr;
    Enqueue enqueue = nullptr;
    Kernel kernel = nullptr;
    Copy copy = nullptr;
    Fill fill = nullptr;
    bool has_pending_state = false;

    explicit operator bool() const noexcept {
        return create && finalize && retain && release && enqueue && kernel && copy && fill;
    }
};

struct CommandBufferRelease {
    CommandBufferApi::Unary release;
    void operator()(cl_command_buffer_khr handle) const noexcept { release(handle); }
};

using CommandBuffer = std::unique_ptr<_cl_command_buffer_khr, CommandBufferRelease>;

struct CommandBufferKeyHash {
    std::size_t operator()(const CommandBufferKey& key) const noexcept {
        std::size_t hash = std::hash<std::uint64_t>{}(key.model_tag);
        for (const auto value : {key.backend_tag, key.rows, key.workspace_gen, key.graph_kind}) {
            hash ^= value + 0x9e3779b9U + (hash << 6) + (hash >> 2);
        }
        return hash;
    }
};

struct StringHash {
    using is_transparent = void;

    std::size_t operator()(std::string_view value) const noexcept {
        return std::hash<std::string_view>{}(value);
    }
};

template<class T>
T device_info(cl_device_id device, cl_device_info field) {
    T value{};
    check(clGetDeviceInfo(device, field, sizeof(value), &value, nullptr), "clGetDeviceInfo");
    return value;
}

std::string device_string(cl_device_id device, cl_device_info field) {
    std::size_t size = 0;
    check(clGetDeviceInfo(device, field, 0, nullptr, &size), "clGetDeviceInfo");
    std::string value(size, '\0');
    if (size) {
        check(clGetDeviceInfo(device, field, size, value.data(), nullptr), "clGetDeviceInfo");
        value.pop_back();
    }
    return value;
}

CommandBufferApi command_buffer_api(cl_platform_id platform, cl_device_id device,
                                    cl_command_queue_properties queue_properties) try {
    constexpr char extension[] = "cl_khr_command_buffer";
    if ((" " + device_string(device, CL_DEVICE_EXTENSIONS) + " ").find(" cl_khr_command_buffer ") ==
        std::string::npos) {
        return {};
    }

    std::size_t size = 0;
    if (clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS_WITH_VERSION, 0, nullptr, &size) != CL_SUCCESS ||
        !size || size % sizeof(cl_name_version)) {
        return {};
    }
    std::vector<cl_name_version> versions(size / sizeof(cl_name_version));
    if (clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS_WITH_VERSION, size, versions.data(), nullptr) != CL_SUCCESS) {
        return {};
    }
    const auto version = std::ranges::find_if(versions, [&](const cl_name_version& version) {
        return std::strncmp(version.name, extension, sizeof(extension)) == 0;
    });
    if (version == versions.end() ||
        !(CL_VERSION_MAJOR(version->version) == 1 ||
          (version->version >= CL_MAKE_VERSION(0, 9, 5) && version->version <= CL_MAKE_VERSION(0, 9, 8)))) {
        return {};
    }

    constexpr cl_device_info capabilities_khr = 0x12A9;
    constexpr cl_device_info required_queue_properties_khr = 0x12AA;
    constexpr cl_device_info supported_queue_properties_khr = 0x129A;
    cl_bitfield capabilities = 0;
    cl_command_queue_properties required = 0;
    cl_command_queue_properties supported = 0;
    if (clGetDeviceInfo(device, capabilities_khr, sizeof(capabilities), &capabilities, nullptr) != CL_SUCCESS ||
        clGetDeviceInfo(device, required_queue_properties_khr, sizeof(required), &required, nullptr) != CL_SUCCESS ||
        (required & ~queue_properties) ||
        (version->version >= CL_MAKE_VERSION(0, 9, 6) &&
         (clGetDeviceInfo(device, supported_queue_properties_khr, sizeof(supported), &supported, nullptr) != CL_SUCCESS ||
          (queue_properties & ~supported)))) {
        return {};
    }

    const auto resolve = [&](const char* function) {
        return clGetExtensionFunctionAddressForPlatform(platform, function);
    };
    return {
        reinterpret_cast<CommandBufferApi::Create>(resolve("clCreateCommandBufferKHR")),
        reinterpret_cast<CommandBufferApi::Unary>(resolve("clFinalizeCommandBufferKHR")),
        reinterpret_cast<CommandBufferApi::Unary>(resolve("clRetainCommandBufferKHR")),
        reinterpret_cast<CommandBufferApi::Unary>(resolve("clReleaseCommandBufferKHR")),
        reinterpret_cast<CommandBufferApi::Enqueue>(resolve("clEnqueueCommandBufferKHR")),
        reinterpret_cast<CommandBufferApi::Kernel>(resolve("clCommandNDRangeKernelKHR")),
        reinterpret_cast<CommandBufferApi::Copy>(resolve("clCommandCopyBufferKHR")),
        reinterpret_cast<CommandBufferApi::Fill>(resolve("clCommandFillBufferKHR")),
        version->version < CL_MAKE_VERSION(0, 9, 8)
    };
} catch (const std::runtime_error&) {
    return {};
}

std::string build_log(cl_program program, cl_device_id device) {
    std::size_t size = 0;
    check(clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size),
          "clGetProgramBuildInfo");
    std::string log(size, '\0');
    if (size) {
        check(clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr),
              "clGetProgramBuildInfo");
        log.pop_back();
    }
    return log;
}

std::filesystem::path cache_dir() {
    if (const auto* cache = std::getenv("XDG_CACHE_HOME"); cache && *cache) {
        return std::filesystem::path(cache) / "ucor-xe";
    }
    if (const auto* home = std::getenv("HOME"); home && *home) {
        return std::filesystem::path(home) / ".cache" / "ucor-xe";
    }
    return {};
}

std::string sha256_hex(std::string_view data) {
    std::array<unsigned char, SHA256_DIGEST_LENGTH> digest{};
    if (!SHA256(reinterpret_cast<const unsigned char*>(data.data()), data.size(), digest.data())) {
        throw std::runtime_error("SHA256 failed");
    }
    std::string hex;
    for (const auto byte : digest) {
        hex += "0123456789abcdef"[byte >> 4];
        hex += "0123456789abcdef"[byte & 15];
    }
    return hex;
}

void cache_binary(std::span<const unsigned char> bytes, const std::filesystem::path& path) {
    std::string temp = path.string() + ".XXXXXX";
    const int fd = mkstemp(temp.data());
    if (fd < 0) {
        return;
    }
    const auto written = write(fd, bytes.data(), bytes.size());
    const auto closed = close(fd);
    std::error_code error;
    if (written == static_cast<ssize_t>(bytes.size()) && closed == 0) {
        std::filesystem::rename(temp, path, error);
        if (!error) {
            return;
        }
    }
    std::filesystem::remove(temp, error);
}

void cache_binary(cl_program program, const std::filesystem::path& path) {
    std::size_t size = 0;
    if (clGetProgramInfo(program, CL_PROGRAM_BINARY_SIZES, sizeof(size), &size, nullptr) != CL_SUCCESS || !size) {
        return;
    }
    std::vector<unsigned char> bytes(size);
    auto* data = bytes.data();
    if (clGetProgramInfo(program, CL_PROGRAM_BINARIES, sizeof(data), &data, nullptr) == CL_SUCCESS) {
        cache_binary(bytes, path);
    }
}

Program load_program(cl_context context, cl_device_id device, const std::filesystem::path& source_path,
                     const std::string& options, const std::filesystem::path& cache, const std::string& driver) {
    std::ifstream file(source_path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open kernel source " + source_path.string());
    }
    const std::string source{std::istreambuf_iterator<char>(file), {}};
    std::filesystem::path binary_path;
    if (!cache.empty()) {
        binary_path = cache / (sha256_hex(driver + '\0' + options + '\0' + source) + ".bin");
        std::ifstream cached(binary_path, std::ios::binary);
        if (cached) {
            const std::vector<unsigned char> binary{std::istreambuf_iterator<char>(cached), {}};
            if (!binary.empty()) {
                const auto size = binary.size();
                const auto* data = binary.data();
                cl_int status, binary_status;
                Program program(clCreateProgramWithBinary(context, 1, &device, &size, &data, &binary_status, &status));
                if (status == CL_SUCCESS && binary_status == CL_SUCCESS &&
                    clBuildProgram(program.get(), 1, &device, options.c_str(), nullptr, nullptr) == CL_SUCCESS) {
                    return program;
                }
            }
        }
    }

    const auto size = source.size();
    const auto* data = source.c_str();
    cl_int status;
    Program program(clCreateProgramWithSource(context, 1, &data, &size, &status));
    check(status, "clCreateProgramWithSource");
    status = clBuildProgram(program.get(), 1, &device, options.c_str(), nullptr, nullptr);
    if (status != CL_SUCCESS) {
        throw std::runtime_error(source_path.string() + ": clBuildProgram returned " + std::to_string(status) +
                                 "\n" + build_log(program.get(), device));
    }
    if (!binary_path.empty()) {
        cache_binary(program.get(), binary_path);
    }
    return program;
}

constexpr std::uint64_t kWaitForever = std::numeric_limits<std::uint64_t>::max();

void check(ze_result_t status, const char* operation) {
    if (status != ZE_RESULT_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": Level Zero error " +
                                 std::to_string(static_cast<std::uint32_t>(status)));
    }
}

template<class Handle, ze_result_t (*Release)(Handle)>
using ZeOwner = std::unique_ptr<std::remove_pointer_t<Handle>, decltype([](Handle handle) { Release(handle); })>;

using ZeContext = std::shared_ptr<std::remove_pointer_t<ze_context_handle_t>>;
using ZeList = ZeOwner<ze_command_list_handle_t, zeCommandListDestroy>;
using ZeModule = ZeOwner<ze_module_handle_t, zeModuleDestroy>;

struct ZeFree {
    ze_context_handle_t context = nullptr;
    void operator()(void* ptr) const noexcept { zeMemFree(context, ptr); }
};
using ZeMemory = std::unique_ptr<void, ZeFree>;

std::uint32_t pci_stepping(ze_device_handle_t device) {
    ze_pci_ext_properties_t pci{};
    pci.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
    if (zeDevicePciGetPropertiesExt(device, &pci) == ZE_RESULT_SUCCESS) {
        char address[32];
        std::snprintf(address, sizeof(address), "%04x:%02x:%02x.%x", pci.address.domain, pci.address.bus,
                      pci.address.device, pci.address.function);
        std::ifstream revision(std::filesystem::path("/sys/bus/pci/devices") / address / "revision");
        std::uint32_t stepping = 0;
        if (revision >> std::hex >> stepping) {
            return stepping;
        }
    }
    ze_device_ip_version_ext_t ip{};
    ip.stype = ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT;
    ze_device_properties_t properties{};
    properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
    properties.pNext = &ip;
    return zeDeviceGetProperties(device, &properties) == ZE_RESULT_SUCCESS ? ip.ipVersion & 0x3fU : 0;
}

struct ZeEventPool {
    static constexpr std::size_t capacity = 64;

    ZeEventPool(const ZeContext& context, ze_device_handle_t device, bool timestamp) : context(context) {
        ze_event_pool_desc_t desc{};
        desc.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
        desc.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
        if (timestamp) {
            desc.flags |= ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP;
        }
        desc.count = capacity;
        ze_event_pool_handle_t handle = nullptr;
        check(zeEventPoolCreate(context.get(), &desc, 1, &device, &handle), "zeEventPoolCreate");
        pool.reset(handle);
    }

    ze_event_handle_t acquire() {
        const std::lock_guard lock(mutex);
        if (available) {
            auto event = free[available - 1];
            check(zeEventHostReset(event), "zeEventHostReset");
            --available;
            return event;
        }
        if (created == capacity) {
            return nullptr;
        }
        ze_event_desc_t desc{};
        desc.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
        desc.index = created;
        desc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
        desc.wait = ZE_EVENT_SCOPE_FLAG_DEVICE;
        ze_event_handle_t event = nullptr;
        check(zeEventCreate(pool.get(), &desc, &event), "zeEventCreate");
        events[created++].reset(event);
        return event;
    }

    void release(ze_event_handle_t event) noexcept {
        const std::lock_guard lock(mutex);
        free[available++] = event;
    }

    ZeContext context;
    ZeOwner<ze_event_pool_handle_t, zeEventPoolDestroy> pool;
    std::array<ZeOwner<ze_event_handle_t, zeEventDestroy>, capacity> events;
    std::array<ze_event_handle_t, capacity> free{};
    std::size_t created = 0;
    std::size_t available = 0;
    std::mutex mutex;
};

struct ZeBackend {
    ZeBackend() {
        check(zeInit(ZE_INIT_FLAG_GPU_ONLY), "zeInit");
        std::uint32_t count = 0;
        check(zeDriverGet(&count, nullptr), "zeDriverGet(count)");
        std::vector<ze_driver_handle_t> drivers(count);
        if (count) {
            check(zeDriverGet(&count, drivers.data()), "zeDriverGet");
            drivers.resize(count);
        }
        for (const auto driver : drivers) {
            std::uint32_t device_count = 0;
            check(zeDeviceGet(driver, &device_count, nullptr), "zeDeviceGet(count)");
            if (!device_count) {
                continue;
            }
            std::vector<ze_device_handle_t> devices(device_count);
            check(zeDeviceGet(driver, &device_count, devices.data()), "zeDeviceGet");
            devices.resize(device_count);
            for (const auto candidate : devices) {
                properties = {};
                properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
                check(zeDeviceGetProperties(candidate, &properties), "zeDeviceGetProperties");
                if (properties.type == ZE_DEVICE_TYPE_GPU && properties.vendorId == 0x8086 &&
                    properties.deviceId == 0x56a5) {
                    device = candidate;
                    init(driver);
                    return;
                }
            }
        }
        throw std::runtime_error("No Intel Arc A380 with Level Zero found (vendor 0x8086, device 0x56a5)");
    }

    void init(ze_driver_handle_t driver) {
        stepping = pci_stepping(device);
        ze_driver_properties_t version{};
        version.stype = ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES;
        check(zeDriverGetProperties(driver, &version), "zeDriverGetProperties");
        driver_version = version.driverVersion;
        compute.stype = ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES;
        check(zeDeviceGetComputeProperties(device, &compute), "zeDeviceGetComputeProperties");

        std::uint32_t count = 0;
        check(zeDeviceGetCommandQueueGroupProperties(device, &count, nullptr),
              "zeDeviceGetCommandQueueGroupProperties(count)");
        std::vector<ze_command_queue_group_properties_t> groups(count);
        for (auto& group : groups) {
            group.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
        }
        if (count) {
            check(zeDeviceGetCommandQueueGroupProperties(device, &count, groups.data()),
                  "zeDeviceGetCommandQueueGroupProperties");
        }
        const auto found = std::ranges::find_if(groups, [](const auto& group) {
            constexpr auto required = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE |
                                      ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY;
            return group.numQueues && (group.flags & required) == required;
        });
        if (found == groups.end()) {
            throw std::runtime_error("Arc A380 has no Level Zero queue group with compute and copy");
        }
        ordinal = static_cast<std::uint32_t>(found - groups.begin());

        count = 0;
        check(zeDeviceGetMemoryProperties(device, &count, nullptr), "zeDeviceGetMemoryProperties(count)");
        std::vector<ze_device_memory_properties_t> memory(count);
        for (auto& bank : memory) bank.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
        if (count) {
            check(zeDeviceGetMemoryProperties(device, &count, memory.data()), "zeDeviceGetMemoryProperties");
            for (const auto& bank : memory) device_memory += bank.totalSize;
        }

        ze_context_desc_t context_desc{};
        context_desc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
        ze_context_handle_t ctx = nullptr;
        check(zeContextCreate(driver, &context_desc, &ctx), "zeContextCreate");
        context = ZeContext(ctx, zeContextDestroy);
        ze_command_queue_desc_t queue_desc{};
        queue_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        queue_desc.ordinal = ordinal;
        queue_desc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
        queue_desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        queue_desc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        ze_command_list_handle_t imm = nullptr;
        check(zeCommandListCreateImmediate(ctx, device, &queue_desc, &imm), "zeCommandListCreateImmediate");
        immediate.reset(imm);
        queue_desc.flags = 0;
        ze_command_queue_handle_t queue = nullptr;
        check(zeCommandQueueCreate(ctx, device, &queue_desc, &queue), "zeCommandQueueCreate");
        regular.reset(queue);
        ze_fence_desc_t fence_desc{};
        fence_desc.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
        ze_fence_handle_t done = nullptr;
        check(zeFenceCreate(queue, &fence_desc, &done), "zeFenceCreate");
        fence.reset(done);
        ze_result_t status;
        const auto probe = create_list(status);
        check(status, "zeCommandListCreate(in-order)");
    }

    ZeList create_list(ze_result_t& status) const {
        ze_command_list_desc_t desc{};
        desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
        desc.commandQueueGroupOrdinal = ordinal;
        desc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
        ze_command_list_handle_t list = nullptr;
        status = zeCommandListCreate(context.get(), device, &desc, &list);
        return ZeList(list);
    }

    ZeMemory allocate(std::size_t bytes, bool host) const {
        void* ptr = nullptr;
        if (host) {
            ze_host_mem_alloc_desc_t desc{};
            desc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
            check(zeMemAllocHost(context.get(), &desc, bytes, 64, &ptr), "zeMemAllocHost");
        } else {
            ze_device_mem_alloc_desc_t desc{};
            desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
            check(zeMemAllocDevice(context.get(), &desc, bytes, 256, device, &ptr), "zeMemAllocDevice");
        }
        return ZeMemory(ptr, {context.get()});
    }

    void wait_regular() {
        if (regular_pending) {
            check(zeFenceHostSynchronize(fence.get(), kWaitForever), "zeFenceHostSynchronize");
            check(zeFenceReset(fence.get()), "zeFenceReset");
            regular_pending = false;
        }
    }

    ZeContext context;
    ZeOwner<ze_command_queue_handle_t, zeCommandQueueDestroy> regular;
    ZeOwner<ze_fence_handle_t, zeFenceDestroy> fence;
    ZeList immediate;
    ze_device_handle_t device = nullptr;
    ze_device_properties_t properties{};
    ze_device_compute_properties_t compute{};
    std::uint64_t device_memory = 0;
    std::uint32_t driver_version = 0;
    std::uint32_t stepping = 0;
    std::uint32_t ordinal = 0;
    bool imm_dirty = false;
    bool regular_pending = false;
};

struct Ocloc {
    using Invoke = int (*)(unsigned int, const char**, std::uint32_t, const std::uint8_t**,
                          const std::uint64_t*, const char**, std::uint32_t, const std::uint8_t**,
                          const std::uint64_t*, const char**, std::uint32_t*, std::uint8_t***,
                          std::uint64_t**, char***);
    using FreeOutput = int (*)(std::uint32_t*, std::uint8_t***, std::uint64_t**, char***);

    Ocloc() {
        for (const auto* candidate : {
#ifdef UCOR_XE_OCLOC_LIB
                 UCOR_XE_OCLOC_LIB,
#endif
                 "/run/opengl-driver/lib/libocloc.so", "libocloc.so"}) {
            library.reset(dlopen(candidate, RTLD_NOW | RTLD_LOCAL));
            if (!library) {
                continue;
            }
            invoke = reinterpret_cast<Invoke>(dlsym(library.get(), "oclocInvoke"));
            free_output = reinterpret_cast<FreeOutput>(dlsym(library.get(), "oclocFreeOutput"));
            if (!invoke || !free_output) {
                continue;
            }
            link_map* loaded = nullptr;
            if (dlinfo(library.get(), RTLD_DI_LINKMAP, &loaded) == 0 && loaded) {
                std::error_code error;
                const auto path = std::filesystem::canonical(loaded->l_name, error);
                if (!error) {
                    const auto size = std::filesystem::file_size(path, error);
                    if (!error) {
                        const auto mtime = std::filesystem::last_write_time(path, error);
                        if (!error) {
                            cache_identity = path.string() + '\0' + std::to_string(size) + '\0' +
                                             std::to_string(mtime.time_since_epoch().count());
                        }
                    }
                }
            }
            return;
        }
        throw std::runtime_error("Cannot load libocloc.so with oclocInvoke and oclocFreeOutput");
    }

    std::vector<std::uint8_t> compile(const std::filesystem::path& path, const std::string& source,
                                      const std::string& options, const char* target, bool exclude_ir) const {
        struct Output {
            FreeOutput release;
            std::uint32_t count = 0;
            std::uint8_t** data = nullptr;
            std::uint64_t* sizes = nullptr;
            char** names = nullptr;

            ~Output() {
                if (data || sizes || names) {
                    release(&count, &data, &sizes, &names);
                }
            }
        } output{free_output};

        const auto filename = path.filename().string();
        const char* source_name = filename.c_str();
        const auto* source_data = reinterpret_cast<const std::uint8_t*>(source.c_str());
        const std::uint64_t source_size = source.size() + 1;
        const char* args[] = {"ocloc", "compile", "-q", "-file", source_name, "-device", target,
                              "-64", "--format", "zebin", "-options", options.c_str(), "-exclude_ir"};
        const auto status = invoke(std::size(args) - !exclude_ir, args, 1, &source_data, &source_size, &source_name,
                                   0, nullptr, nullptr, nullptr,
                                   &output.count, &output.data, &output.sizes, &output.names);
        std::string log;
        for (std::uint32_t i = 0; i < output.count; ++i) {
            const std::string_view name(output.names[i]);
            if (status == 0 && name.ends_with(".bin") && output.sizes[i] != 0) {
                return {output.data[i], output.data[i] + output.sizes[i]};
            }
            if (name == "stdout.log" && output.sizes[i]) {
                log.assign(reinterpret_cast<const char*>(output.data[i]), output.sizes[i]);
                if (!log.empty() && log.back() == '\0') {
                    log.pop_back();
                }
            }
        }
        throw std::runtime_error(path.string() + ": ocloc returned " + std::to_string(status) +
                                 " without a native zebin\n" + log);
    }

    std::unique_ptr<void, decltype([](void* handle) { dlclose(handle); })> library;
    Invoke invoke = nullptr;
    FreeOutput free_output = nullptr;
    std::string cache_identity;
};

ZeModule load_ze_module(const ZeBackend& ze, const Ocloc& ocloc, const std::filesystem::path& source_path,
                        const std::string& options, const std::filesystem::path& cache) {
    std::ifstream file(source_path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open kernel source " + source_path.string());
    }
    const std::string source{std::istreambuf_iterator<char>(file), {}};
    const bool exclude_ir = ze.properties.deviceId == 0x56a5 && ze.stepping >= 4;
    const char* target = exclude_ir ? "dg2-g11-b1" : "0x56a5";
    const auto create = [&](std::span<const std::uint8_t> binary, std::string* error) {
        ze_module_desc_t desc{};
        desc.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
        desc.format = ZE_MODULE_FORMAT_NATIVE;
        desc.inputSize = binary.size();
        desc.pInputModule = binary.data();
        ze_module_handle_t handle = nullptr;
        ze_module_build_log_handle_t output = nullptr;
        const auto status = zeModuleCreate(ze.context.get(), ze.device, &desc, &handle, error ? &output : nullptr);
        ZeModule module(handle);
        ZeOwner<ze_module_build_log_handle_t, zeModuleBuildLogDestroy> log(output);
        if (status == ZE_RESULT_SUCCESS) {
            return module;
        }
        if (error) {
            *error = "zeModuleCreate returned " + std::to_string(static_cast<std::uint32_t>(status));
            std::size_t size = 0;
            if (log && zeModuleBuildLogGetString(log.get(), &size, nullptr) == ZE_RESULT_SUCCESS && size > 1) {
                std::string message(size, '\0');
                if (zeModuleBuildLogGetString(log.get(), &size, message.data()) == ZE_RESULT_SUCCESS) {
                    message.pop_back();
                    *error += "\n" + message;
                }
            }
        }
        return ZeModule{};
    };

    std::filesystem::path binary_path;
    if (!cache.empty() && !ocloc.cache_identity.empty()) {
        binary_path = cache / (sha256_hex(ocloc.cache_identity + '\0' + std::to_string(ze.driver_version) + '\0' +
            std::to_string(ze.stepping) + '\0' + target + '\0' + options + '\0' + source) + ".zebin");
        std::ifstream cached(binary_path, std::ios::binary);
        if (cached) {
            const std::vector<std::uint8_t> binary{std::istreambuf_iterator<char>(cached), {}};
            if (!binary.empty()) {
                if (auto module = create(binary, nullptr)) {
                    return module;
                }
            }
        }
    }

    const auto binary = ocloc.compile(source_path, source, options, target, exclude_ir);
    std::string error;
    auto module = create(binary, &error);
    if (!module) {
        throw std::runtime_error(source_path.string() + ": " + error);
    }
    if (!binary_path.empty()) {
        cache_binary(binary, binary_path);
    }
    return module;
}

bool optional_w4a8_kernel(std::string_view name) noexcept {
    return name.starts_with("w4a8_") || name.starts_with("w2a8_") || name == "quantize_rows_i8" || name == "quantize_dual_rows_i8" ||
           name == "rms_norm_quantize_i8_batched";
}

}

struct Event::State {
    const void* owner = nullptr;
    ClOwner<cl_event, clReleaseEvent> cl;
    std::shared_ptr<ZeEventPool> pool;
    ze_event_handle_t ze = nullptr;
    std::uint64_t timestamp_hz = 0;
    std::uint32_t timestamp_bits = 0;

    ~State() {
        if (ze) {
            pool->release(ze);
        }
    }

    bool complete() const {
        if (ze) {
            const auto status = zeEventQueryStatus(ze);
            if (status == ZE_RESULT_NOT_READY) {
                return false;
            }
            check(status, "zeEventQueryStatus");
            return true;
        }
        cl_int status;
        check(clGetEventInfo(cl.get(), CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr),
              "clGetEventInfo");
        if (status > CL_COMPLETE) {
            return false;
        }
        check(status, "profiled kernel execution");
        return true;
    }
};

void Event::wait() const {
    if (!state_) {
        return;
    }
    if (state_->ze) {
        check(zeEventHostSynchronize(state_->ze, kWaitForever), "zeEventHostSynchronize");
    } else {
        const auto event = state_->cl.get();
        check(clWaitForEvents(1, &event), "clWaitForEvents");
    }
}

std::uint64_t Event::completed_elapsed_ns() const {
    if (!state_) {
        return 0;
    }
    if (state_->ze) {
        if (!state_->timestamp_hz) {
            return 0;
        }
        ze_kernel_timestamp_result_t timestamp{};
        check(zeEventQueryKernelTimestamp(state_->ze, &timestamp), "zeEventQueryKernelTimestamp");
        auto cycles = timestamp.context.kernelEnd - timestamp.context.kernelStart;
        if (state_->timestamp_bits < 64) {
            cycles &= (std::uint64_t{1} << state_->timestamp_bits) - 1;
        }
        return static_cast<std::uint64_t>(static_cast<unsigned __int128>(cycles) * 1'000'000'000 /
                                          state_->timestamp_hz);
    }
    cl_ulong start, end;
    check(clGetEventProfilingInfo(state_->cl.get(), CL_PROFILING_COMMAND_START, sizeof(start), &start, nullptr),
          "clGetEventProfilingInfo(start)");
    check(clGetEventProfilingInfo(state_->cl.get(), CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr),
          "clGetEventProfilingInfo(end)");
    return end - start;
}

struct Runtime::Impl {
    struct Kernel {
        struct Arg {
            std::array<std::byte, sizeof(std::uint64_t)> bytes;
            std::size_t size = 0;
        };
        ClOwner<cl_kernel, clReleaseKernel> cl;
        ZeOwner<ze_kernel_handle_t, zeKernelDestroy> ze;
        std::vector<Arg> args;
        std::uint32_t required_group = 0;

        template<class T>
        void set_arg(std::uint32_t index, const T& value) {
            static_assert(sizeof(T) <= sizeof(std::uint64_t) && std::is_trivially_copyable_v<T>);
            auto& cached = args.at(index);
            if (cached.size == sizeof(value) && std::memcmp(cached.bytes.data(), &value, sizeof(value)) == 0) {
                return;
            }
            cached.size = 0;
            if (ze) {
                check(zeKernelSetArgumentValue(ze.get(), index, sizeof(value), &value), "zeKernelSetArgumentValue");
            } else {
                check(clSetKernelArg(cl.get(), index, sizeof(value), &value), "clSetKernelArg");
            }
            std::memcpy(cached.bytes.data(), &value, sizeof(value));
            cached.size = sizeof(value);
        }
    };

    struct Staging {
        std::unique_ptr<std::byte[]> bytes;
        ZeMemory host;
        Event pending;

        void wait_for_reuse() {
            if (pending.state_ && pending.state_->cl) {
                const auto event = pending.state_->cl.get();
                const auto status = clWaitForEvents(1, &event);
                if (status != CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST) {
                    check(status, "clWaitForEvents(staging)");
                }
            } else {
                pending.wait();
            }
            pending = {};
        }

        std::byte* data() {
            if (host) {
                return static_cast<std::byte*>(host.get());
            }
            if (!bytes) {
                bytes = std::make_unique_for_overwrite<std::byte[]>(kStageBytes);
            }
            return bytes.get();
        }
    };

    struct PinnedStaging {
        std::size_t bytes = 0;
        Buffer buffer;
        Buffer device_shadow;
        ZeMemory host;
    };

    struct StagingTransfer {
        void* host;
        std::size_t offset;
        std::size_t bytes;
        bool readback;
    };

    struct Graph {
        CommandBuffer cl{nullptr, {}};
        ZeList ze;
        std::vector<StagingTransfer> transfers;
        std::uint64_t last_used = 0;

        explicit operator bool() const noexcept { return cl || ze; }

        bool uses(void* host) const {
            return std::ranges::find(transfers, host, &StagingTransfer::host) != transfers.end();
        }
    };

    struct Recording {
        CommandBufferKey key;
        Graph graph;
        std::optional<cl_sync_point_khr> last;
    };

    struct InFlight {
        std::shared_ptr<Event::State> signal;
        std::vector<std::shared_ptr<Event::State>> waits;
        bool appended = false;
    };

    ~Impl() {
        if (ze) {
            ze->immediate.reset();
        }
        if (queue) {
            clFinish(queue.get());
            for (const auto& [host, stage] : pinned) {
                clEnqueueUnmapMemObject(queue.get(), stage.buffer.get(), host, 0, nullptr, nullptr);
            }
            if (!pinned.empty()) {
                clFinish(queue.get());
            }
        }
    }

    void validate_transfer(DeviceSpan span, std::size_t bytes, bool exact = false) {
        if (span.pool >= pools.size()) {
            discard_recording();
            throw std::out_of_range("Device pool index out of range");
        }
        const auto size = pools[span.pool].byte_size;
        if (!size || (exact ? bytes != span.byte_size : bytes > span.byte_size) ||
            span.byte_offset > size || span.byte_size > size - span.byte_offset) {
            discard_recording();
            throw std::invalid_argument("Invalid device transfer span");
        }
    }

    std::byte* device_ptr(DeviceSpan span) const {
        return static_cast<std::byte*>(ze_buffers[span.pool].get()) + span.byte_offset;
    }

    PinnedStaging& pinned_transfer(const StagingBuffer& buffer, std::size_t offset, std::size_t bytes) {
        const auto stage = pinned.find(buffer.host_ptr);
        if (stage == pinned.end() || buffer.bytes != stage->second.bytes ||
            offset > buffer.bytes || bytes > buffer.bytes - offset) {
            discard_recording();
            throw std::out_of_range("Invalid pinned staging transfer span");
        }
        return stage->second;
    }

    bool discard_recording() noexcept {
        if (!recording) {
            return false;
        }
        recording->graph = {};
        return true;
    }

    void clear_graphs() noexcept {
        discard_recording();
        graphs.clear();
        graphs_invalid = false;
    }

    cl_mem record_staging(PinnedStaging& staging) {
        if (!staging.device_shadow) {
            cl_int status;
            staging.device_shadow.reset(clCreateBuffer(context.get(), CL_MEM_READ_WRITE, staging.bytes,
                                                        nullptr, &status));
            if (status != CL_SUCCESS || !staging.device_shadow) {
                discard_recording();
                return nullptr;
            }
        }
        return staging.device_shadow.get();
    }

    template<class Command, class... Args>
    void record_command(Command command, Args... args) {
        if (!recording->graph) {
            return;
        }
        auto& last = recording->last;
        cl_sync_point_khr next = 0;
        if (command(recording->graph.cl.get(), nullptr, nullptr, args..., last ? 1 : 0,
                    last ? &*last : nullptr, &next, nullptr) == CL_SUCCESS) {
            last = next;
        } else {
            discard_recording();
        }
    }

    bool owns_event(const Event& event) const noexcept {
        const void* owner = ze ? static_cast<const void*>(ze->context.get()) : static_cast<const void*>(context.get());
        return event.state_->owner == owner && static_cast<bool>(event.state_->ze) == static_cast<bool>(ze);
    }

    void validate_wait(std::span<const Event> wait) {
        if (wait.size() > std::numeric_limits<std::uint32_t>::max()) {
            discard_recording();
            throw std::invalid_argument("Event wait list is too long");
        }
        for (const auto& event : wait) {
            if (!event || !owns_event(event)) {
                discard_recording();
                throw std::invalid_argument("Wait list contains an invalid Event or one from a different Runtime");
            }
        }
    }

    Event make_ze_event(bool timestamp) {
        auto& pages = event_pools[timestamp];
        Event event;
        event.state_ = std::make_shared<Event::State>();
        for (const auto& pool : pages) {
            if (auto handle = pool->acquire()) {
                event.state_->pool = pool;
                event.state_->ze = handle;
                break;
            }
        }
        if (!event.state_->ze) {
            pages.push_back(std::make_shared<ZeEventPool>(ze->context, ze->device, timestamp));
            event.state_->pool = pages.back();
            event.state_->ze = pages.back()->acquire();
        }
        event.state_->owner = ze->context.get();
        if (timestamp) {
            event.state_->timestamp_hz = ze->properties.timerResolution;
            event.state_->timestamp_bits = ze->properties.kernelTimestampValidBits;
        }
        return event;
    }

    template<class Command, class... Args>
    Event submit_ze(const char* operation, Command command, std::span<const Event> wait,
                    bool need_event, bool timestamp, Args... args) {
        if (recording) {
            if (!wait.empty() || (recording->graph &&
                command(recording->graph.ze.get(), args..., nullptr, 0, nullptr) != ZE_RESULT_SUCCESS)) {
                discard_recording();
            }
            return {};
        }

        ze->wait_regular();
        Event event;
        std::vector<ze_event_handle_t> handles;
        if (need_event || !wait.empty()) {
            if (!in_flight.empty() && !in_flight.back().appended) {
                sync_immediate();
            }
            while (!in_flight.empty() && in_flight.front().signal->complete()) {
                in_flight.pop_front();
            }
            event = make_ze_event(timestamp);
            InFlight pending{event.state_, {}};
            pending.waits.reserve(wait.size());
            handles.reserve(wait.size());
            for (const auto& dependency : wait) {
                pending.waits.push_back(dependency.state_);
                handles.push_back(dependency.state_->ze);
            }
            in_flight.push_back(std::move(pending));
        }
        ze->imm_dirty = true;
        const auto status = command(ze->immediate.get(), args..., event ? event.state_->ze : nullptr,
                                    static_cast<std::uint32_t>(handles.size()),
                                    handles.empty() ? nullptr : handles.data());
        check(status, operation);
        if (event) {
            in_flight.back().appended = true;
        }
        return need_event ? std::move(event) : Event{};
    }

    template<class Command, class... Args>
    Event submit_cl(const char* operation, Command command, std::span<const Event> wait,
                    bool need_event, Args... args) const {
        std::vector<cl_event> handles;
        handles.reserve(wait.size());
        for (const auto& event : wait) {
            handles.push_back(event.state_->cl.get());
        }
        Event event;
        if (need_event) {
            event.state_ = std::make_shared<Event::State>();
            event.state_->owner = context.get();
        }
        cl_event raw = nullptr;
        const auto status = command(queue.get(), args..., static_cast<cl_uint>(handles.size()),
                                    handles.empty() ? nullptr : handles.data(), need_event ? &raw : nullptr);
        if (need_event) {
            event.state_->cl.reset(raw);
        }
        check(status, operation);
        return event;
    }

    Event marker(std::span<const Event> wait) {
        if (ze) {
            return submit_ze("zeCommandListAppendBarrier", zeCommandListAppendBarrier, wait, true, false);
        }
        return submit_cl("clEnqueueMarkerWithWaitList", clEnqueueMarkerWithWaitList, wait, true);
    }

    Event transfer_host(DeviceSpan span, void* host, std::size_t bytes, bool readback, bool blocking,
                        std::span<const Event> wait, bool need_event) {
        if (ze) {
            auto* device = device_ptr(span);
            auto event = submit_ze("zeCommandListAppendMemoryCopy", zeCommandListAppendMemoryCopy, wait,
                                   need_event, false, readback ? host : device, readback ? device : host, bytes);
            if (blocking && !recording) {
                sync_immediate();
            }
            return event;
        }
        const cl_bool block = blocking ? CL_TRUE : CL_FALSE;
        if (readback) {
            return submit_cl("clEnqueueReadBuffer", clEnqueueReadBuffer, wait, need_event,
                             buffers[span.pool].get(), block, span.byte_offset, bytes, host);
        }
        return submit_cl("clEnqueueWriteBuffer", clEnqueueWriteBuffer, wait, need_event,
                         buffers[span.pool].get(), block, span.byte_offset, bytes, host);
    }

    void transfer_pinned(DeviceSpan span, const StagingBuffer& buffer, std::size_t offset,
                         std::size_t bytes, bool readback, bool blocking) {
        validate_transfer(span, bytes);
        auto& stage = pinned_transfer(buffer, offset, bytes);
        if (!bytes) {
            return;
        }
        if (recording) {
            if (!recording->graph) {
                return;
            }
            try {
                recording->graph.transfers.push_back({buffer.host_ptr, offset, bytes, readback});
            } catch (const std::bad_alloc&) {
                discard_recording();
                return;
            }
            if (!ze) {
                const auto shadow = record_staging(stage);
                const auto device = buffers[span.pool].get();
                record_command(command_buffer.copy, readback ? device : shadow, readback ? shadow : device,
                               readback ? span.byte_offset : offset, readback ? offset : span.byte_offset, bytes);
                return;
            }
        }
        transfer_host(span, static_cast<std::byte*>(buffer.host_ptr) + offset, bytes, readback, blocking, {}, false);
    }

    void sync_immediate() {
        if (!ze) {
            check(clFinish(queue.get()), "clFinish");
        } else if (ze->imm_dirty) {
            check(zeCommandListHostSynchronize(ze->immediate.get(), kWaitForever), "zeCommandListHostSynchronize");
            ze->imm_dirty = false;
            in_flight.clear();
        }
    }

    void finish() {
        sync_immediate();
        if (ze) {
            check(zeCommandQueueSynchronize(ze->regular.get(), kWaitForever), "zeCommandQueueSynchronize");
            ze->wait_regular();
        }
    }

    void collect_kernel_profile() {
        while (!profile_events.empty()) {
            const auto& [timing, event] = profile_events.front();
            if (!event.state_->complete()) {
                break;
            }
            timing->nanoseconds += event.completed_elapsed_ns();
            ++timing->calls;
            profile_events.pop_front();
        }
    }

    std::unique_ptr<ZeBackend> ze;
    cl_device_id device = nullptr;
    ClOwner<cl_context, clReleaseContext> context;
    ClOwner<cl_command_queue, clReleaseCommandQueue> queue;
    std::array<Buffer, kDevicePoolCount> buffers;
    std::array<ZeMemory, kDevicePoolCount> ze_buffers;
    std::array<PoolBuffer, kDevicePoolCount> pools{};
    std::array<Staging, 2> staging;
    std::size_t next_slot = 0;
    std::mutex mutex;
    std::vector<ZeModule> modules;
    std::unordered_map<std::string, Kernel, StringHash, std::equal_to<>> kernels;
    std::array<Kernel*, kKernelNames.size()> kernels_by_id{};
    BackendKind requested = BackendKind::Auto;
    std::string device_name;
    std::string fallback_reason;
    std::string w4a8_build_error = "Kernels have not been compiled";
    std::unordered_map<std::string, KernelTiming, StringHash, std::equal_to<>> profile_totals;
    std::deque<std::pair<KernelTiming*, Event>> profile_events;
    std::array<std::vector<std::shared_ptr<ZeEventPool>>, 2> event_pools;
    std::deque<InFlight> in_flight;
    bool profiling_enabled = false;
    bool profiling = false;
    CommandBufferApi command_buffer;
    std::unordered_map<void*, PinnedStaging> pinned;
    std::unordered_map<CommandBufferKey, Graph, CommandBufferKeyHash> graphs;
    std::optional<Recording> recording;
    GraphStats stats;
    bool graphs_invalid = false;
    std::uint64_t graph_clock = 0;
};

void Runtime::DeleteImpl::operator()(Impl* impl) const noexcept {
    if (impl->ze) {
        const auto& ze = *impl->ze;
        const auto immediate = ze.imm_dirty ? zeCommandListHostSynchronize(ze.immediate.get(), kWaitForever) :
                                              ZE_RESULT_SUCCESS;
        const auto regular = zeCommandQueueSynchronize(ze.regular.get(), kWaitForever);
        if (immediate != ZE_RESULT_SUCCESS || regular != ZE_RESULT_SUCCESS) {
            return;
        }
    }
    delete impl;
}

Runtime::Runtime() : impl_(new Impl) {}
Runtime::~Runtime() = default;
Runtime::Runtime(Runtime&& other) noexcept = default;
Runtime& Runtime::operator=(Runtime&& other) noexcept = default;

Runtime Runtime::open_a380(bool enable_profiling, BackendKind requested) {
    return open_backend(enable_profiling, requested, nullptr, false, {});
}

Runtime Runtime::open_and_compile(const std::filesystem::path& kernel_dir, bool enable_profiling,
                                  BackendKind requested, bool require_w4a8, std::string_view options) {
    return open_backend(enable_profiling, requested, &kernel_dir, require_w4a8, options);
}

Runtime Runtime::open_backend(bool enable_profiling, BackendKind requested,
                              const std::filesystem::path* kernel_dir, bool require_w4a8,
                              std::string_view options) {
    const auto open = [&](BackendKind backend) {
        Runtime runtime;
        runtime.impl_->requested = requested;
        runtime.impl_->profiling_enabled = enable_profiling;
        if (backend == BackendKind::LevelZero) {
            runtime.impl_->ze = std::make_unique<ZeBackend>();
            const auto& properties = runtime.impl_->ze->properties;
            if (enable_profiling && (!properties.timerResolution || !properties.kernelTimestampValidBits ||
                                     properties.kernelTimestampValidBits > 64)) {
                throw std::runtime_error("Arc A380 has no usable Level Zero kernel timestamps");
            }
            runtime.impl_->device_name = properties.name;
        } else {
            runtime.init_opencl(enable_profiling);
        }
        if (kernel_dir) {
            runtime.compile_kernel_dir(*kernel_dir, options);
            if (require_w4a8) {
                runtime.require_w4a8();
            }
        }
        return runtime;
    };

    switch (requested) {
    case BackendKind::LevelZero:
    case BackendKind::OpenCL:
        return open(requested);
    case BackendKind::Auto:
        try {
            return open(BackendKind::LevelZero);
        } catch (const std::runtime_error& ze_error) {
            try {
                auto runtime = open(BackendKind::OpenCL);
                runtime.impl_->fallback_reason = ze_error.what();
                return runtime;
            } catch (const std::runtime_error& cl_error) {
                throw std::runtime_error(std::string("Level Zero: ") + ze_error.what() + "\nOpenCL: " +
                                         cl_error.what());
            }
        }
    }
    throw std::invalid_argument("Invalid requested backend");
}

BackendKind Runtime::requested_backend() const noexcept { return impl_->requested; }
BackendKind Runtime::actual_backend() const noexcept { return impl_->ze ? BackendKind::LevelZero : BackendKind::OpenCL; }
std::string_view Runtime::backend_name() const noexcept { return impl_->ze ? "l0" : "ocl"; }
const std::string& Runtime::device_name() const noexcept { return impl_->device_name; }
const std::string& Runtime::fallback_reason() const noexcept { return impl_->fallback_reason; }
bool Runtime::supports_w4a8() const noexcept { return impl_->w4a8_build_error.empty(); }
std::string_view Runtime::w4a8_error() const noexcept { return impl_->w4a8_build_error; }

GraphStats Runtime::graph_stats() const noexcept {
    const std::lock_guard lock(impl_->mutex);
    return impl_->stats;
}

void Runtime::reset_graph_stats() noexcept {
    const std::lock_guard lock(impl_->mutex);
    impl_->stats = {};
}

void Runtime::init_opencl(bool enable_profiling) {
    cl_uint count = 0;
    const auto platform_status = clGetPlatformIDs(0, nullptr, &count);
    if (platform_status == CL_PLATFORM_NOT_FOUND_KHR || (platform_status == CL_SUCCESS && !count)) {
        throw std::runtime_error("No OpenCL platform found for Intel Arc A380");
    }
    check(platform_status, "clGetPlatformIDs");
    std::vector<cl_platform_id> platforms(count);
    check(clGetPlatformIDs(count, platforms.data(), nullptr), "clGetPlatformIDs");

    cl_platform_id selected_platform = nullptr;
    int selected_score = 0;
    for (const auto platform : platforms) {
        const auto status = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &count);
        if (status == CL_DEVICE_NOT_FOUND) {
            continue;
        }
        check(status, "clGetDeviceIDs");
        std::vector<cl_device_id> devices(count);
        check(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, count, devices.data(), nullptr), "clGetDeviceIDs");
        for (const auto device : devices) {
            if (device_info<cl_uint>(device, CL_DEVICE_VENDOR_ID) != 0x8086 ||
                !device_info<cl_bool>(device, CL_DEVICE_AVAILABLE)) {
                continue;
            }
            cl_version version{};
            if (clGetDeviceInfo(device, CL_DEVICE_NUMERIC_VERSION, sizeof(version), &version, nullptr) != CL_SUCCESS ||
                CL_VERSION_MAJOR(version) < 3) {
                continue;
            }
            cl_uint id{};
            const bool has_id = clGetDeviceInfo(device, CL_DEVICE_ID_INTEL, sizeof(id), &id, nullptr) == CL_SUCCESS;
            if (has_id && id != 0x56a5) {
                continue;
            }
            cl_device_pci_bus_info_khr pci{};
            const bool preferred_pci =
                clGetDeviceInfo(device, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(pci), &pci, nullptr) == CL_SUCCESS &&
                pci.pci_domain == 0 && pci.pci_bus == 4 && pci.pci_device == 0 && pci.pci_function == 0;
            if (!has_id) {
                const auto name = device_string(device, CL_DEVICE_NAME);
                if (name.find("Arc(TM) A380") == std::string::npos && name.find("Arc A380") == std::string::npos) {
                    continue;
                }
            }
            const int score = (has_id ? 2 : 1) + (preferred_pci ? 2 : 0);
            if (score > selected_score) {
                impl_->device = device;
                selected_platform = platform;
                selected_score = score;
            }
        }
    }
    const auto device = impl_->device;
    if (!device) {
        throw std::runtime_error("No Intel Arc A380 with OpenCL 3.0 found (vendor 0x8086, device 0x56a5)");
    }

    const cl_context_properties context_properties[] = {
        CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(selected_platform), 0
    };
    cl_int status;
    impl_->context.reset(clCreateContext(context_properties, 1, &device, nullptr, nullptr, &status));
    check(status, "clCreateContext");
    const cl_queue_properties queue_properties[] = {
        CL_QUEUE_PROPERTIES, enable_profiling ? cl_queue_properties{CL_QUEUE_PROFILING_ENABLE} : 0, 0
    };
    impl_->queue.reset(clCreateCommandQueueWithProperties(impl_->context.get(), device,
                                                                 queue_properties, &status));
    check(status, "clCreateCommandQueueWithProperties");
    impl_->command_buffer = command_buffer_api(selected_platform, device, queue_properties[1]);
    impl_->device_name = device_string(device, CL_DEVICE_NAME);
}

void Runtime::allocate_static_pools() {
    ensure_pools(kPoolCapacities);
}

void Runtime::ensure_pools(const std::array<std::uint64_t, kDevicePoolCount>& capacities) {
    const std::lock_guard lock(impl_->mutex);
    if (impl_->pools.front().byte_size &&
        std::ranges::equal(impl_->pools, capacities, {}, &PoolBuffer::byte_size)) {
        return;
    }
    const auto max_allocation = impl_->ze ? impl_->ze->properties.maxMemAllocSize :
        device_info<cl_ulong>(impl_->device, CL_DEVICE_MAX_MEM_ALLOC_SIZE);
    if (capacities == kV3W4PoolCapacities || capacities == kV3W2PoolCapacities) {
        constexpr auto reserve = 16ULL << 20;
        if (max_allocation < *std::ranges::max_element(capacities) + reserve) {
            throw std::runtime_error("Arc A380 does not fit the largest v3 pool with 16 MiB of headroom");
        }
    }
    auto remaining = impl_->ze ? impl_->ze->device_memory :
        device_info<cl_ulong>(impl_->device, CL_DEVICE_GLOBAL_MEM_SIZE);
    for (const auto capacity : capacities) {
        if (capacity == 0 || capacity > max_allocation || capacity > remaining ||
            capacity > std::numeric_limits<std::size_t>::max()) {
            throw std::runtime_error("Arc A380 memory limits do not permit the requested device pools");
        }
        remaining -= capacity;
    }

    impl_->finish();
    impl_->clear_graphs();
    for (auto& [name, kernel] : impl_->kernels) {
        for (auto& arg : kernel.args) {
            arg.size = 0;
        }
    }
    impl_->pools = {};
    if (impl_->ze) {
        impl_->ze_buffers = {};
        decltype(impl_->ze_buffers) buffers;
        for (std::size_t i = 0; i < buffers.size(); ++i) {
            buffers[i] = impl_->ze->allocate(capacities[i], false);
        }
        for (auto& slot : impl_->staging) {
            if (!slot.host) {
                slot.host = impl_->ze->allocate(kStageBytes, true);
            }
        }
        impl_->ze_buffers = std::move(buffers);
    } else {
        impl_->buffers = {};
        decltype(impl_->buffers) buffers;
        for (std::size_t i = 0; i < buffers.size(); ++i) {
            cl_int status;
            buffers[i].reset(clCreateBuffer(impl_->context.get(), CL_MEM_READ_WRITE, capacities[i], nullptr, &status));
            check(status, "clCreateBuffer(device pool)");
        }
        impl_->buffers = std::move(buffers);
    }
    for (std::size_t i = 0; i < capacities.size(); ++i) {
        impl_->pools[i].byte_size = capacities[i];
    }
}

const PoolBuffer& Runtime::pool(std::uint32_t index) const {
    return impl_->pools.at(index);
}

StagingBuffer Runtime::allocate_pinned_staging(std::size_t bytes) {
    if (!bytes) {
        throw std::invalid_argument("Pinned staging size must be nonzero");
    }
    const std::lock_guard lock(impl_->mutex);
    if (impl_->ze) {
        auto allocation = impl_->ze->allocate(bytes, true);
        auto* host = allocation.get();
        impl_->pinned.emplace(host, Impl::PinnedStaging{bytes, {}, {}, std::move(allocation)});
        return {host, bytes};
    }
    cl_int status;
    Buffer buffer(clCreateBuffer(impl_->context.get(), CL_MEM_ALLOC_HOST_PTR | CL_MEM_READ_WRITE,
                                 bytes, nullptr, &status));
    check(status, "clCreateBuffer(pinned staging)");
    const auto queue = impl_->queue.get();
    auto* host = clEnqueueMapBuffer(queue, buffer.get(), CL_TRUE, CL_MAP_READ | CL_MAP_WRITE,
                                    0, bytes, 0, nullptr, nullptr, &status);
    check(status, "clEnqueueMapBuffer(pinned staging)");
    try {
        auto& stage = impl_->pinned.try_emplace(host).first->second;
        stage.bytes = bytes;
        stage.buffer = std::move(buffer);
    } catch (...) {
        clEnqueueUnmapMemObject(queue, buffer.get(), host, 0, nullptr, nullptr);
        clFinish(queue);
        throw;
    }
    return {host, bytes};
}

void Runtime::release_pinned_staging(StagingBuffer& buffer) noexcept {
    const std::lock_guard lock(impl_->mutex);
    const auto stage = impl_->pinned.find(buffer.host_ptr);
    if (stage == impl_->pinned.end() || buffer.bytes != stage->second.bytes) {
        return;
    }
    try {
        impl_->finish();
    } catch (const std::runtime_error&) {
        return;
    }
    if ((impl_->recording && impl_->recording->graph.uses(buffer.host_ptr)) ||
        std::ranges::any_of(impl_->graphs, [&](const auto& entry) { return entry.second.uses(buffer.host_ptr); })) {
        impl_->clear_graphs();
    }
    if (!impl_->ze) {
        const auto queue = impl_->queue.get();
        if (clEnqueueUnmapMemObject(queue, stage->second.buffer.get(), buffer.host_ptr, 0, nullptr, nullptr) !=
            CL_SUCCESS) {
            return;
        }
        clFinish(queue);
    }
    impl_->pinned.erase(stage);
    buffer = {};
}

void Runtime::copy_staging_to_pool(const StagingBuffer& src, std::size_t src_off,
                                  DeviceSpan dst, std::size_t bytes, bool blocking) {
    const std::lock_guard lock(impl_->mutex);
    impl_->transfer_pinned(dst, src, src_off, bytes, false, blocking);
}

void Runtime::copy_pool_to_staging(DeviceSpan src, StagingBuffer& dst, std::size_t dst_off,
                                  std::size_t bytes, bool blocking) {
    const std::lock_guard lock(impl_->mutex);
    impl_->transfer_pinned(src, dst, dst_off, bytes, true, blocking);
}

void Runtime::enqueue_copy_buffer(DeviceSpan src, DeviceSpan dst, std::size_t bytes,
                                  std::span<const Event> wait) {
    const std::lock_guard lock(impl_->mutex);
    impl_->validate_wait(wait);
    if (!wait.empty() && impl_->discard_recording()) {
        return;
    }
    impl_->validate_transfer(src, bytes);
    impl_->validate_transfer(dst, bytes);
    if (!bytes) {
        return;
    }
    if (impl_->ze) {
        impl_->submit_ze("zeCommandListAppendMemoryCopy", zeCommandListAppendMemoryCopy, wait, false, false,
                         impl_->device_ptr(dst), impl_->device_ptr(src), bytes);
    } else {
        const auto source = impl_->buffers[src.pool].get();
        const auto destination = impl_->buffers[dst.pool].get();
        if (impl_->recording) {
            impl_->record_command(impl_->command_buffer.copy, source, destination, src.byte_offset, dst.byte_offset,
                                  bytes);
        } else {
            impl_->submit_cl("clEnqueueCopyBuffer", clEnqueueCopyBuffer, wait, false, source, destination,
                             src.byte_offset, dst.byte_offset, bytes);
        }
    }
}

void Runtime::enqueue_fill_zero(DeviceSpan dst, std::span<const Event> wait) {
    const std::lock_guard lock(impl_->mutex);
    impl_->validate_wait(wait);
    if (!wait.empty() && impl_->discard_recording()) {
        return;
    }
    impl_->validate_transfer(dst, dst.byte_size);
    if (!dst.byte_size) {
        return;
    }
    const std::uint8_t zero = 0;
    if (impl_->ze) {
        impl_->submit_ze("zeCommandListAppendMemoryFill", zeCommandListAppendMemoryFill, wait, false, false,
                         impl_->device_ptr(dst), &zero, sizeof(zero), dst.byte_size);
    } else {
        const auto buffer = impl_->buffers[dst.pool].get();
        if (impl_->recording) {
            impl_->record_command(impl_->command_buffer.fill, buffer, &zero, sizeof(zero), dst.byte_offset,
                                  dst.byte_size);
        } else {
            impl_->submit_cl("clEnqueueFillBuffer", clEnqueueFillBuffer, wait, false, buffer, &zero, sizeof(zero),
                             dst.byte_offset, dst.byte_size);
        }
    }
}

Event Runtime::upload_staged(DeviceSpan dst, std::span<const std::byte> src, std::span<const Event> wait) {
    const std::lock_guard lock(impl_->mutex);
    impl_->validate_wait(wait);
    if (impl_->discard_recording()) {
        return {};
    }
    impl_->validate_transfer(dst, src.size(), true);
    if (src.empty()) {
        return impl_->marker(wait);
    }
    for (std::size_t offset = 0; offset < src.size();) {
        auto& slot = impl_->staging[impl_->next_slot++ % impl_->staging.size()];
        if (offset < kStageBytes * impl_->staging.size()) {
            slot.wait_for_reuse();
        } else {
            slot.pending.wait();
        }
        const auto size = std::min(kStageBytes, src.size() - offset);
        auto* stage = slot.data();
        std::memcpy(stage, src.data() + offset, size);
        slot.pending = impl_->transfer_host({dst.pool, dst.byte_offset + offset, size}, stage, size, false, false,
                                            offset == 0 ? wait : std::span<const Event>{}, true);
        offset += size;
    }
    Event event;
    event.state_ = impl_->staging[(impl_->next_slot - 1) % impl_->staging.size()].pending.state_;
    return event;
}

Event Runtime::download_staged(DeviceSpan src, std::span<std::byte> dst, std::span<const Event> wait) {
    const std::lock_guard lock(impl_->mutex);
    impl_->validate_wait(wait);
    if (impl_->discard_recording()) {
        return {};
    }
    impl_->validate_transfer(src, dst.size(), true);
    if (dst.empty()) {
        return impl_->marker(wait);
    }
    std::array<std::size_t, 2> sizes{}, offsets{};
    const auto collect = [&](std::size_t i) {
        auto& slot = impl_->staging[i];
        if (sizes[i]) {
            slot.pending.wait();
            std::memcpy(dst.data() + offsets[i], slot.data(), sizes[i]);
        } else {
            slot.wait_for_reuse();
        }
    };
    std::size_t next = 0;
    for (std::size_t offset = 0; offset < dst.size();) {
        const auto i = next++ % impl_->staging.size();
        collect(i);
        auto& slot = impl_->staging[i];
        const auto size = std::min(kStageBytes, dst.size() - offset);
        slot.pending = impl_->transfer_host({src.pool, src.byte_offset + offset, size}, slot.data(), size, true,
                                            false, offset == 0 ? wait : std::span<const Event>{}, true);
        sizes[i] = size;
        offsets[i] = offset;
        offset += size;
    }
    for (std::size_t i = next > 1 ? next - 2 : 0; i < next; ++i) {
        collect(i % impl_->staging.size());
    }
    return std::move(impl_->staging[(next - 1) % impl_->staging.size()].pending);
}

void Runtime::wait_event(const Event& ev) const {
    if (ev && !impl_->owns_event(ev)) {
        throw std::invalid_argument("Event belongs to a different Runtime");
    }
    ev.wait();
}

void Runtime::download(DeviceSpan src, std::span<std::byte> dst, std::span<const Event> wait) {
    if (impl_->ze) {
        download_staged(src, dst, wait).wait();
        return;
    }
    const std::lock_guard lock(impl_->mutex);
    impl_->validate_wait(wait);
    if (impl_->discard_recording()) {
        return;
    }
    impl_->validate_transfer(src, dst.size(), true);
    if (dst.empty()) {
        impl_->marker(wait).wait();
    } else {
        impl_->transfer_host(src, dst.data(), dst.size(), true, true, wait, false);
    }
    for (auto& slot : impl_->staging) {
        slot.pending = {};
    }
}

void Runtime::compile_kernel_dir(const std::filesystem::path& dir, std::string_view options) {
    std::vector<std::filesystem::path> sources;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".cl") {
            sources.push_back(entry.path());
        }
    }
    if (sources.empty()) {
        throw std::runtime_error("No OpenCL sources in " + dir.string());
    }
    std::sort(sources.begin(), sources.end());
    auto cache = cache_dir();
    if (!cache.empty()) {
        if (impl_->ze) {
            cache /= "l0";
        }
        std::error_code error;
        std::filesystem::create_directories(cache, error);
        if (error) {
            cache.clear();
        }
    }
    const auto device = impl_->device;
    std::string driver;
    std::optional<Ocloc> ocloc;
    if (impl_->ze) {
        ocloc.emplace();
    } else {
        driver = device_string(device, CL_DRIVER_VERSION) + '\0' + device_string(device, CL_DEVICE_NAME) +
                 '\0' + device_string(device, CL_DEVICE_VERSION);
    }
    auto build_options = std::string("-cl-std=CL3.0 -cl-mad-enable");
    if (!options.empty()) {
        build_options += ' ';
        build_options += options;
    }

    std::vector<ZeModule> modules;
    decltype(impl_->kernels) kernels;
    decltype(impl_->kernels_by_id) kernels_by_id{};
    const auto add_kernel = [&](std::string name, Impl::Kernel kernel) {
        const auto id = std::ranges::find(kKernelNames, name);
        if (impl_->ze && id == kKernelNames.end()) {
            throw std::runtime_error("Unrecognized Level Zero kernel: " + name);
        }
        const auto [entry, inserted] = kernels.try_emplace(std::move(name), std::move(kernel));
        if (!inserted) {
            throw std::runtime_error("Duplicate kernel: " + name);
        }
        if (id != kKernelNames.end()) {
            kernels_by_id[id - kKernelNames.begin()] = &entry->second;
        }
    };
    std::string w4a8_build_error;
    for (const auto& path : sources) {
        const auto file = path.filename();
        const auto module_options = file == "xmx_gemm_f16.cl" || file == "sam_global_flash_attn.cl" ||
                                    file == "clip_flash_attn.cl" ?
            build_options + " -cl-intel-256-GRF-per-thread" : build_options;

        Program program;
        try {
            if (impl_->ze) {
                modules.push_back(load_ze_module(*impl_->ze, *ocloc, path, module_options, cache));
            } else {
                program = load_program(impl_->context.get(), device, path, module_options, cache, driver);
            }
        } catch (const std::runtime_error& error) {
            if (file != "w4a8_batched_xmx.cl") {
                throw;
            }
            w4a8_build_error = error.what();
            continue;
        }

        if (impl_->ze) {
            const auto module = modules.back().get();
            std::uint32_t count = 0;
            check(zeModuleGetKernelNames(module, &count, nullptr), "zeModuleGetKernelNames(count)");
            std::vector<const char*> names(count);
            if (count) {
                check(zeModuleGetKernelNames(module, &count, names.data()), "zeModuleGetKernelNames");
            }
            for (const auto* name : names) {
                if (std::string_view(name) == "Intel_Symbol_Table_Void_Program") {
                    continue;
                }
                ze_kernel_desc_t desc{};
                desc.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
                desc.pKernelName = name;
                ze_kernel_handle_t handle = nullptr;
                check(zeKernelCreate(module, &desc, &handle), "zeKernelCreate");
                Impl::Kernel kernel;
                kernel.ze.reset(handle);

                ze_kernel_properties_t properties{};
                properties.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
                check(zeKernelGetProperties(handle, &properties), "zeKernelGetProperties");
                const auto& compute = impl_->ze->compute;
                if (properties.localMemSize > std::min(48U << 10, compute.maxSharedLocalMemory) ||
                    properties.maxSubgroupSize < 8 ||
                    (properties.requiredSubgroupSize && properties.requiredSubgroupSize != 8) ||
                    (properties.requiredGroupSizeX &&
                     (properties.requiredGroupSizeX > std::min(compute.maxGroupSizeX, compute.maxTotalGroupSize) ||
                      properties.requiredGroupSizeX % 8 ||
                      properties.requiredGroupSizeY != 1 || properties.requiredGroupSizeZ != 1))) {
                    throw std::runtime_error(std::string("Kernel exceeds Arc A380 work-group limits: ") + name);
                }
                kernel.args.resize(properties.numKernelArgs);
                kernel.required_group = properties.requiredGroupSizeX;
                add_kernel(name, std::move(kernel));
            }
            continue;
        }

        cl_uint count = 0;
        check(clCreateKernelsInProgram(program.get(), 0, nullptr, &count), "clCreateKernelsInProgram(count)");
        if (!count) {
            continue;
        }
        std::vector<Impl::Kernel> owned;
        owned.reserve(count);
        std::vector<cl_kernel> handles(count);
        check(clCreateKernelsInProgram(program.get(), count, handles.data(), nullptr), "clCreateKernelsInProgram");
        for (const auto handle : handles) {
            owned.emplace_back().cl.reset(handle);
        }
        for (auto& kernel : owned) {
            std::size_t size = 0;
            check(clGetKernelInfo(kernel.cl.get(), CL_KERNEL_FUNCTION_NAME, 0, nullptr, &size), "clGetKernelInfo");
            std::string name(size, '\0');
            check(clGetKernelInfo(kernel.cl.get(), CL_KERNEL_FUNCTION_NAME, size, name.data(), nullptr), "clGetKernelInfo");
            name.pop_back();

            cl_uint args = 0;
            check(clGetKernelInfo(kernel.cl.get(), CL_KERNEL_NUM_ARGS, sizeof(args), &args, nullptr),
                  "CL_KERNEL_NUM_ARGS");
            kernel.args.resize(args);
            cl_ulong local_mem = 0;
            std::array<std::size_t, 3> required{};
            std::size_t max_group = 0;
            check(clGetKernelWorkGroupInfo(kernel.cl.get(), device, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(local_mem),
                                           &local_mem, nullptr), "CL_KERNEL_LOCAL_MEM_SIZE");
            check(clGetKernelWorkGroupInfo(kernel.cl.get(), device, CL_KERNEL_COMPILE_WORK_GROUP_SIZE, sizeof(required),
                                           required.data(), nullptr), "CL_KERNEL_COMPILE_WORK_GROUP_SIZE");
            check(clGetKernelWorkGroupInfo(kernel.cl.get(), device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_group),
                                           &max_group, nullptr), "CL_KERNEL_WORK_GROUP_SIZE");
            if (local_mem > (48U << 10) || (required[0] && (required[0] > max_group || required[1] != 1 ||
                                                           required[2] != 1))) {
                throw std::runtime_error("Kernel exceeds Arc A380 work-group limits: " + name);
            }
            if (required[0]) {
                std::size_t subgroup_count = 0;
                check(clGetKernelSubGroupInfo(kernel.cl.get(), device, CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE,
                                              sizeof(required[0]), required.data(), sizeof(subgroup_count),
                                              &subgroup_count, nullptr), "CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE");
                if (required[0] % 8 || subgroup_count != required[0] / 8) {
                    throw std::runtime_error("Kernel does not use SIMD8: " + name);
                }
            }
            add_kernel(std::move(name), std::move(kernel));
        }
    }
    for (std::size_t i = 0; i < kKernelNames.size(); ++i) {
        if (kernels_by_id[i]) {
            continue;
        }
        if (optional_w4a8_kernel(kKernelNames[i])) {
            if (w4a8_build_error.empty()) {
                w4a8_build_error = "Missing kernel " + std::string(kKernelNames[i]);
            }
        } else {
            throw std::runtime_error("Missing kernel " + std::string(kKernelNames[i]));
        }
    }

    const std::lock_guard lock(impl_->mutex);
    impl_->finish();
    impl_->clear_graphs();
    impl_->modules.swap(modules);
    impl_->kernels.swap(kernels);
    impl_->kernels_by_id = kernels_by_id;
    impl_->w4a8_build_error = std::move(w4a8_build_error);
}

void Runtime::require_w4a8() const {
    const std::lock_guard lock(impl_->mutex);
    if (!supports_w4a8()) {
        throw std::runtime_error("W4A8 backend unavailable: " + impl_->w4a8_build_error);
    }
}

Event Runtime::launch_kernel(std::string_view name, std::size_t local_size, std::size_t groups,
                             std::span<const Event> wait, std::span<const KernelArg> args) {
    return launch_kernel(name, KernelId::count, local_size, groups, wait, args, true);
}

Event Runtime::launch_kernel(KernelId id, std::size_t local_size, std::size_t groups,
                             std::span<const Event> wait, std::span<const KernelArg> args, bool need_event) {
    return launch_kernel(kKernelNames.at(static_cast<std::size_t>(id)), id, local_size, groups, wait, args, need_event);
}

Event Runtime::launch_kernel(std::string_view name, KernelId id, std::size_t local_size, std::size_t groups,
                             std::span<const Event> wait, std::span<const KernelArg> args, bool need_event) {
    const std::lock_guard lock(impl_->mutex);
    impl_->validate_wait(wait);
    if (impl_->recording && (!impl_->recording->graph || !wait.empty())) {
        impl_->discard_recording();
        return {};
    }
    try {
        if (!local_size || !groups || groups > std::numeric_limits<std::size_t>::max() / local_size) {
            throw std::invalid_argument(std::string(name) + ": invalid work-group dimensions");
        }
        Impl::Kernel* selected = nullptr;
        if (id == KernelId::count) {
            const auto found = impl_->kernels.find(name);
            if (found != impl_->kernels.end()) {
                selected = &found->second;
            }
        } else {
            selected = impl_->kernels_by_id[static_cast<std::size_t>(id)];
        }
        if (!selected) {
            throw std::out_of_range("Unknown kernel: " + std::string(name));
        }
        auto& kernel = *selected;
        if (impl_->ze &&
            ((kernel.required_group && local_size != kernel.required_group) ||
             local_size > std::min(impl_->ze->compute.maxGroupSizeX, impl_->ze->compute.maxTotalGroupSize) ||
             groups > impl_->ze->compute.maxGroupCountX)) {
            throw std::invalid_argument(std::string(name) + ": invalid Level Zero work-group dimensions");
        }

        std::uint32_t index = 0;
        for (const auto& arg : args) {
            std::visit([&](const auto& value) {
                if constexpr (std::is_same_v<std::decay_t<decltype(value)>, DeviceSpan>) {
                    impl_->validate_transfer(value, value.byte_size);
                    if (impl_->ze) {
                        kernel.set_arg(index++, impl_->ze_buffers[value.pool].get());
                    } else {
                        kernel.set_arg(index++, impl_->buffers[value.pool].get());
                    }
                    kernel.set_arg(index++, value.byte_offset);
                } else {
                    kernel.set_arg(index++, value);
                }
            }, arg);
        }
        if (index != kernel.args.size()) {
            throw std::invalid_argument(std::string(name) + ": wrong kernel argument count");
        }

        const auto global = local_size * groups;
        if (impl_->recording && !impl_->ze) {
            impl_->record_command(impl_->command_buffer.kernel, kernel.cl.get(), 1, nullptr, &global, &local_size);
            return {};
        }
        if (impl_->profile_events.size() == kProfileEventLimit) {
            impl_->collect_kernel_profile();
            if (impl_->profile_events.size() == kProfileEventLimit) {
                impl_->profile_events.front().second.wait();
                impl_->collect_kernel_profile();
            }
        }

        Event event;
        if (impl_->ze) {
            check(zeKernelSetGroupSize(kernel.ze.get(), static_cast<std::uint32_t>(local_size), 1, 1),
                  "zeKernelSetGroupSize");
            const ze_group_count_t group_count{static_cast<std::uint32_t>(groups), 1, 1};
            event = impl_->submit_ze("zeCommandListAppendLaunchKernel", zeCommandListAppendLaunchKernel, wait,
                                     need_event || impl_->profiling, impl_->profiling_enabled || impl_->profiling,
                                     kernel.ze.get(), &group_count);
        } else {
            event = impl_->submit_cl("clEnqueueNDRangeKernel", clEnqueueNDRangeKernel, wait,
                                     need_event || impl_->profiling, kernel.cl.get(), 1, nullptr, &global, &local_size);
        }
        if (impl_->profiling) {
            auto timing = impl_->profile_totals.find(name);
            if (timing == impl_->profile_totals.end()) {
                timing = impl_->profile_totals.try_emplace(std::string(name)).first;
            }
            Event sampled;
            sampled.state_ = event.state_;
            impl_->profile_events.emplace_back(&timing->second, std::move(sampled));
        }
        return need_event ? std::move(event) : Event{};
    } catch (const std::runtime_error& error) {
        if (impl_->discard_recording()) {
            return {};
        }
        throw std::runtime_error(std::string(name) + ": " + error.what());
    } catch (...) {
        impl_->discard_recording();
        throw;
    }
}

Event Runtime::marker(std::span<const Event> wait) {
    const std::lock_guard lock(impl_->mutex);
    impl_->validate_wait(wait);
    return impl_->marker(wait);
}

bool Runtime::supports_command_buffer() const noexcept {
    return impl_ && (impl_->ze ? !impl_->profiling_enabled && !impl_->profiling :
                     static_cast<bool>(impl_->command_buffer));
}

bool Runtime::has_recorded_graph(const CommandBufferKey& key) const noexcept {
    const std::lock_guard lock(impl_->mutex);
    return !impl_->graphs_invalid && impl_->graphs.contains(key);
}

bool Runtime::begin_record(const CommandBufferKey& key) {
    const std::lock_guard lock(impl_->mutex);
    if (!supports_command_buffer() || impl_->recording || impl_->profiling) {
        ++impl_->stats.fallbacks;
        return false;
    }
    if (impl_->graphs_invalid) {
        impl_->finish();
        impl_->clear_graphs();
    }
    Impl::Graph graph;
    if (impl_->ze) {
        impl_->ze->wait_regular();
        ze_result_t status;
        graph.ze = impl_->ze->create_list(status);
        if (status != ZE_RESULT_SUCCESS || !graph.ze) {
            ++impl_->stats.fallbacks;
            return false;
        }
    } else {
        const auto queue = impl_->queue.get();
        const auto& api = impl_->command_buffer;
        cl_int status;
        graph.cl = CommandBuffer(api.create(1, &queue, nullptr, &status), {api.release});
        if (status != CL_SUCCESS || !graph.cl) {
            ++impl_->stats.fallbacks;
            return false;
        }
    }
    constexpr std::size_t max_llm_graphs = 10;
    constexpr std::size_t max_vision_graphs = 10;
    const bool llm = key.graph_kind < 10;
    std::size_t count = 0;
    auto oldest = impl_->graphs.end();
    for (auto it = impl_->graphs.begin(); it != impl_->graphs.end(); ++it) {
        if (it->first.model_tag == key.model_tag && (it->first.graph_kind < 10) == llm) {
            ++count;
            if (oldest == impl_->graphs.end() || it->second.last_used < oldest->second.last_used) {
                oldest = it;
            }
        }
    }
    if (const auto existing = impl_->graphs.find(key); existing != impl_->graphs.end()) {
        impl_->finish();
        impl_->graphs.erase(existing);
    } else if (count >= (llm ? max_llm_graphs : max_vision_graphs)) {
        impl_->finish();
        impl_->graphs.erase(oldest);
    }
    impl_->recording.emplace(Impl::Recording{key, std::move(graph), {}});
    return true;
}

bool Runtime::end_record() {
    const std::lock_guard lock(impl_->mutex);
    auto recording = std::exchange(impl_->recording, std::nullopt);
    if (!recording) {
        return false;
    }
    if (recording->graph &&
        (impl_->ze ? zeCommandListClose(recording->graph.ze.get()) == ZE_RESULT_SUCCESS
                   : impl_->command_buffer.finalize(recording->graph.cl.get()) == CL_SUCCESS)) {
        try {
            recording->graph.last_used = ++impl_->graph_clock;
            impl_->graphs.emplace(recording->key, std::move(recording->graph));
            ++impl_->stats.records;
            return true;
        } catch (const std::bad_alloc&) {
        }
    }
    ++impl_->stats.fallbacks;
    return false;
}

void Runtime::execute_graph(const CommandBufferKey& key) {
    const std::lock_guard lock(impl_->mutex);
    if (impl_->recording || impl_->profiling) {
        throw std::logic_error("Cannot execute a graph while recording or profiling");
    }
    if (impl_->graphs_invalid) {
        throw std::out_of_range("Recorded graph was invalidated");
    }
    auto& graph = impl_->graphs.at(key);
    if (impl_->ze) {
        auto& ze = *impl_->ze;
        impl_->sync_immediate();
        ze.wait_regular();
        auto list = graph.ze.get();
        check(zeCommandQueueExecuteCommandLists(ze.regular.get(), 1, &list, ze.fence.get()),
              "zeCommandQueueExecuteCommandLists");
        ze.regular_pending = true;
        ze.wait_regular();
    } else {
        const auto queue = impl_->queue.get();
        for (const auto& [host, offset, bytes, readback] : graph.transfers) {
            if (!readback) {
                const auto shadow = impl_->pinned.at(host).device_shadow.get();
                check(clEnqueueWriteBuffer(queue, shadow, CL_TRUE, offset, bytes,
                                           static_cast<const std::byte*>(host) + offset, 0, nullptr, nullptr),
                      "clEnqueueWriteBuffer(command buffer staging)");
            }
        }
        const auto& api = impl_->command_buffer;
        cl_event completion = nullptr;
        auto status = api.enqueue(0, nullptr, graph.cl.get(), 0, nullptr, &completion);
        if (api.has_pending_state && status == CL_INVALID_OPERATION && clFinish(queue) == CL_SUCCESS) {
            status = api.enqueue(0, nullptr, graph.cl.get(), 0, nullptr, &completion);
        }
        const ClOwner<cl_event, clReleaseEvent> event(completion);
        check(status, "clEnqueueCommandBufferKHR");
        check(clWaitForEvents(1, &completion), "clWaitForEvents(command buffer)");
        check(clGetEventInfo(event.get(), CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr),
              "clGetEventInfo(command buffer)");
        check(status, "command buffer execution");
        for (const auto& [host, offset, bytes, readback] : graph.transfers) {
            if (readback) {
                const auto shadow = impl_->pinned.at(host).device_shadow.get();
                check(clEnqueueReadBuffer(queue, shadow, CL_TRUE, offset, bytes,
                                          static_cast<std::byte*>(host) + offset, 0, nullptr, nullptr),
                      "clEnqueueReadBuffer(command buffer staging)");
            }
        }
    }
    graph.last_used = ++impl_->graph_clock;
    ++impl_->stats.replays;
}

bool Runtime::replay_graph(const CommandBufferKey& key) {
    if (!has_recorded_graph(key)) {
        return false;
    }
    execute_graph(key);
    return true;
}

void Runtime::invalidate_recorded_graphs() noexcept {
    const std::lock_guard lock(impl_->mutex);
    try {
        impl_->finish();
        impl_->clear_graphs();
    } catch (const std::runtime_error&) {
        impl_->discard_recording();
        impl_->graphs_invalid = true;
    }
}

void Runtime::begin_kernel_profile() {
    const std::lock_guard lock(impl_->mutex);
    impl_->discard_recording();
    impl_->profiling = true;
}

std::vector<KernelTiming> Runtime::take_kernel_profile() {
    const std::lock_guard lock(impl_->mutex);
    impl_->profiling = false;
    try {
        if (!impl_->profile_events.empty()) {
            impl_->profile_events.back().second.wait();
            impl_->collect_kernel_profile();
        }
    } catch (...) {
        impl_->profile_events.clear();
        impl_->profile_totals.clear();
        throw;
    }
    auto totals = std::exchange(impl_->profile_totals, {});
    std::vector<KernelTiming> timings;
    timings.reserve(totals.size());
    for (auto& [name, timing] : totals) {
        if (timing.calls) {
            timing.name = name;
            timings.push_back(std::move(timing));
        }
    }
    std::ranges::sort(timings, [](const KernelTiming& a, const KernelTiming& b) {
        return a.nanoseconds != b.nanoseconds ? a.nanoseconds > b.nanoseconds : a.name < b.name;
    });
    return timings;
}

void Runtime::sync_immediate() {
    const std::lock_guard lock(impl_->mutex);
    impl_->sync_immediate();
}

void Runtime::finish() {
    const std::lock_guard lock(impl_->mutex);
    impl_->finish();
}

}
