#include "ucor/kernels.hpp"
#include "ucor/llm_engine.hpp"
#include "ucor/mineru_server.hpp"
#include "ucor/ocl_runtime.hpp"
#include "ucor/tokenizer.hpp"
#include "ucor/uocr_loader.hpp"
#include "ucor/vision_encoder.hpp"
#include "ucor/window_manager.hpp"

#include "result_writer.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <pthread.h>
#include <stdexcept>
#include <thread>

namespace ucor {

void parse_local_document(WindowManager& windows, const std::filesystem::path& input,
                          const std::filesystem::path& output, const std::filesystem::path& golden,
                          std::stop_token stop, const std::function<void()>& finish_golden);

namespace engine {
void enable_parse_stage_stats();
std::shared_ptr<const GoldenSink> vision_golden(Runtime&, std::shared_ptr<const GoldenSink>*);
void prefill_independent_page(const Runtime& runtime, LlmEngine& llm, BatchSlotState& slot, const VisionOutput& features,
                              std::span<const std::int32_t> instruction, std::stop_token stop);
}
}

namespace {

using namespace ucor;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;

enum class Command { parse, serve, bench };

struct Arguments {
    Command command;
    fs::path model;
    fs::path kernels;
    fs::path input;
    fs::path output;
    fs::path golden;
    ServerConfig server;
    WindowConfig window;
    BackendKind backend = BackendKind::Auto;
    std::uint32_t decode_tokens = 16;
    bool profile = false;
    bool ignore_eos = false;
};

constexpr std::string_view usage =
    "ucor-xe parse INPUT --model FILE [-o OUTPUT.md|OUTPUT.zip] [--dump-golden DIR] [--profile]\n"
    "ucor-xe serve --model FILE [--host ::] [--port 8000] [--token TOKEN]\n"
    "              [--public-base-url URL] [--data-dir DIR] [--web-dir DIR] [--webhook-uid UID]\n"
    "              [--max-file-bytes BYTES (default 209715200)]\n"
    "              [--retention-seconds 86400] [--allow-insecure-no-auth] [--allow-private-urls]\n"
    "ucor-xe bench --model FILE [IMAGE_OR_PDF] [--decode-tokens N] [--profile] [--ignore-eos]\n"
    "v2/v3 options: [--batch-pages N | --strict-serial] [--w4a8] [--no-cmd-buf]\n"
    "  --batch-pages: v2: 1..16 default 15, v3: 1..64 default 64\n"
    "parse and serve reserve one draft row unless --no-speculative is set.\n"
    "All commands accept --kernels DIR and --backend auto|l0|ocl (default auto).\n"
    "UCOR_XE_MODEL can supply --model. UCOR_XE_WEB_DIR can supply --web-dir.\n";

template<class Number>
Number bounded_number(std::string_view value, Number maximum, std::string_view flag) {
    Number number = 0;
    const auto [end, status] = std::from_chars(value.data(), value.data() + value.size(), number);
    if (status != std::errc{} || end != value.data() + value.size() || !number || number > maximum) {
        throw std::invalid_argument("invalid value for " + std::string(flag));
    }
    return number;
}

Arguments arguments(int argc, char** argv) {
    const std::string_view command = argv[1];
    Arguments options{};
    if (command == "parse") options.command = Command::parse;
    else if (command == "serve") options.command = Command::serve;
    else if (command == "bench") options.command = Command::bench;
    else throw std::invalid_argument("unknown command: " + std::string(command));

    if (const auto* model = std::getenv("UCOR_XE_MODEL")) options.model = model;
    if (const auto* uid = std::getenv("UCOR_XE_WEBHOOK_UID")) options.server.webhook_uid = uid;
    if (const auto* token = std::getenv("UCOR_XE_TOKEN")) options.server.bearer_token = token;
    bool explicit_web_dir = false;
    for (int index = 2; index < argc; ++index) {
        const std::string_view flag = argv[index];
        const auto value = [&]() -> std::string_view {
            if (++index == argc) throw std::invalid_argument("missing value for " + std::string(flag));
            return argv[index];
        };
        if (flag == "--model") options.model = value();
        else if (flag == "--kernels") options.kernels = value();
        else if (flag == "--backend") {
            const auto backend = value();
            if (backend == "auto") options.backend = BackendKind::Auto;
            else if (backend == "l0") options.backend = BackendKind::LevelZero;
            else if (backend == "ocl") options.backend = BackendKind::OpenCL;
            else throw std::invalid_argument("--backend expects auto, l0, or ocl");
        } else if (flag == "--batch-pages") {
            options.window.batch_pages = bounded_number(value(), kV3BatchSlots, flag);
        } else if (flag == "--strict-serial") options.window.strict_serial = true;
        else if (flag == "--no-speculative") options.window.enable_speculative = false;
        else if (flag == "--w4a8") options.window.numeric_backend = NumericBackend::W4A8;
        else if (flag == "--no-cmd-buf") options.window.enable_command_buffer = false;
        else if (options.command == Command::parse && (flag == "-o" || flag == "--output")) options.output = value();
        else if (options.command == Command::parse && flag == "--dump-golden") options.golden = value();
        else if (options.command == Command::serve && flag == "--host") options.server.host = value();
        else if (options.command == Command::serve && flag == "--port") {
            options.server.port = static_cast<std::uint16_t>(bounded_number(value(), 65535U, flag));
        } else if (options.command == Command::serve && flag == "--token") options.server.bearer_token = value();
        else if (options.command == Command::serve && flag == "--public-base-url") options.server.public_base_url = value();
        else if (options.command == Command::serve && flag == "--data-dir") options.server.work_dir = value();
        else if (options.command == Command::serve && flag == "--max-file-bytes") {
            options.server.max_file_bytes = bounded_number(value(), std::numeric_limits<std::uint64_t>::max(), flag);
        }
        else if (options.command == Command::serve && flag == "--web-dir") {
            options.server.web_dir = value();
            explicit_web_dir = true;
        } else if (options.command == Command::serve && flag == "--webhook-uid") options.server.webhook_uid = value();
        else if (options.command == Command::serve && flag == "--allow-insecure-no-auth") options.server.allow_insecure_no_auth = true;
        else if (options.command == Command::serve && flag == "--allow-private-urls") options.server.allow_private_urls = true;
        else if (options.command == Command::serve && flag == "--retention-seconds") {
            options.server.retention_seconds = bounded_number(value(), std::numeric_limits<std::uint32_t>::max(), flag);
        } else if (options.command == Command::bench && flag == "--decode-tokens") {
            options.decode_tokens = bounded_number(value(), 4096U, flag);
        } else if (options.command != Command::serve && flag == "--profile") {
            options.profile = true;
        } else if (options.command == Command::bench && flag == "--ignore-eos") {
            options.ignore_eos = true;
        } else if (!flag.starts_with('-') && options.command != Command::serve && options.input.empty()) {
            options.input = flag;
        } else {
            throw std::invalid_argument("unexpected argument: " + std::string(flag));
        }
    }
    if (options.window.batch_pages && options.window.strict_serial) {
        throw std::invalid_argument("--batch-pages and --strict-serial are mutually exclusive");
    }
    if (options.command == Command::parse && options.input.empty()) {
        throw std::invalid_argument("parse requires a PDF or image");
    }
    if (options.command == Command::serve) {
        options.server.validate();
        if (!explicit_web_dir) {
            std::error_code error;
            const auto use_web_build = [&](const fs::path& dir) {
                if (options.server.web_dir.empty() && fs::is_regular_file(dir / "index.html", error)) {
                    options.server.web_dir = dir;
                }
            };
            if (const auto* dir = std::getenv("UCOR_XE_WEB_DIR"); dir && fs::is_directory(dir, error)) {
                options.server.web_dir = dir;
            }
#ifdef UCOR_XE_WEB_DIR
            use_web_build(UCOR_XE_WEB_DIR);
#endif
            if (options.server.web_dir.empty()) {
                const auto exe = fs::read_symlink("/proc/self/exe", error);
                if (!error) use_web_build(exe.parent_path() / "../share/ucor-xe/web");
            }
        }
    }
    if (options.model.empty()) {
        throw std::invalid_argument("--model FILE is required");
    }
    if (!fs::is_regular_file(options.model)) {
        throw std::invalid_argument("--model is not a regular file");
    }
    if (options.kernels.empty()) {
#ifdef UCOR_XE_KERNEL_DIR
        if (fs::is_directory(UCOR_XE_KERNEL_DIR)) options.kernels = UCOR_XE_KERNEL_DIR;
#endif
        if (options.kernels.empty()) options.kernels = "kernels";
    }
    if (options.command == Command::parse) {
        if (options.output.empty()) {
            options.output = options.input;
            options.output.replace_extension(".md");
        }
        const auto extension = options.output.extension();
        if (extension != ".md" && extension != ".zip") {
            throw std::invalid_argument("output must end in .md or .zip");
        }
        if (fs::exists(options.output) && fs::equivalent(options.input, options.output)) {
            throw std::invalid_argument("input and output must differ");
        }
    }
    return options;
}

class SignalStop {
public:
    SignalStop() {
        sigemptyset(&signals_);
        sigaddset(&signals_, SIGINT);
        sigaddset(&signals_, SIGTERM);
        if (pthread_sigmask(SIG_BLOCK, &signals_, &original_) != 0) {
            throw std::runtime_error("could not block termination signals");
        }
        try {
            thread_ = std::jthread([this](std::stop_token stop) {
                constexpr timespec interval{0, 100'000'000};
                while (!stop.stop_requested()) {
                    if (sigtimedwait(&signals_, nullptr, &interval) < 0) {
                        if (errno == EAGAIN || errno == EINTR) continue;
                        return;
                    }
                    struct sigaction action{};
                    action.sa_handler = SIG_DFL;
                    sigemptyset(&action.sa_mask);
                    sigaction(SIGINT, &action, nullptr);
                    sigaction(SIGTERM, &action, nullptr);
                    pthread_sigmask(SIG_UNBLOCK, &signals_, nullptr);
                    stop_.request_stop();
                    std::mutex mutex;
                    std::condition_variable_any changed;
                    std::unique_lock lock(mutex);
                    changed.wait(lock, stop, [] { return false; });
                    return;
                }
            });
        } catch (...) {
            pthread_sigmask(SIG_SETMASK, &original_, nullptr);
            throw;
        }
    }

    ~SignalStop() {
        thread_.request_stop();
        thread_.join();
        pthread_sigmask(SIG_SETMASK, &original_, nullptr);
    }

    std::stop_token token() const noexcept { return stop_.get_token(); }

private:
    sigset_t signals_{};
    sigset_t original_{};
    std::stop_source stop_;
    std::jthread thread_;
};

void parse(const Arguments& options, Runtime& runtime, const Model& model, const Tokenizer& tokenizer,
           std::stop_token stop) {
    if (options.profile) engine::enable_parse_stage_stats();
    std::optional<engine::TemporaryDirectory> golden;
    std::optional<engine::JsonArrayFile> tensors;
    const auto prefix = "{\"model_revision\":" + engine::dump(model.metadata().model_revision) + ",\"tensors\":[";
    std::uint64_t sequence = 0;
    std::shared_ptr<const GoldenSink> capture;
    if (!options.golden.empty()) {
        fs::create_directories(options.golden);
        golden.emplace(options.golden);
        tensors.emplace(golden->path() / "tensors.json", prefix, "]}");
        capture = std::make_shared<const GoldenSink>(
            [&](std::string_view name, std::string_view dtype, std::span<const std::uint32_t> shape,
                std::span<const std::byte> bytes) {
                const auto file = std::to_string(sequence++) + "_" + std::string(name) + ".bin";
                engine::OutputFile output(golden->path() / file);
                output.append({reinterpret_cast<const char*>(bytes.data()), bytes.size()});
                output.close();
                tensors->append({{"name", name}, {"dtype", dtype}, {"shape", shape}, {"file", file}});
            });
        engine::vision_golden(runtime, &capture);
    }
    const auto clear_capture = [&] {
        capture.reset();
        engine::vision_golden(runtime, &capture);
    };
    try {
        WindowManager windows(runtime, model, tokenizer, options.window);
        parse_local_document(windows, options.input, options.output, golden ? golden->path() : fs::path{}, stop,
                             [&] {
            if (!golden) return;
            clear_capture();
            tensors->close();
        });
    } catch (...) {
        if (capture) clear_capture();
        throw;
    }
    if (golden) {
        for (const auto& entry : fs::directory_iterator(golden->path()))
            fs::rename(entry.path(), options.golden / entry.path().filename());
    }
}

void bench_gemm(Runtime& runtime, const Model& model, bool profile, std::stop_token stop) {
    struct Shape {
        const char* name;
        std::uint32_t m, n, k;
    };
    constexpr std::array shapes{Shape{"sam_qkv", 4096, 2304, 768}, Shape{"clip_fc1", 257, 4096, 1024},
                                Shape{"llm_q_proj", 64, 1280, 1280}};
    constexpr auto pool = static_cast<std::uint32_t>(PoolId::P3);
    const auto base = model.is_v3() ? kV3P3WorkspaceOff : model.is_v2() ? kV2P3WorkspaceOff :
        *align_up(model.pool_weight_bytes(PoolId::P3), kTensorAlignment);
    for (const auto& [name, m, n, k] : shapes) {
        if (stop.stop_requested()) return;
        const auto a_elements = std::size_t{m} * k;
        const auto w_elements = std::size_t{n} * k;
        const auto a_bytes = a_elements * sizeof(_Float16);
        const auto w_bytes = w_elements * sizeof(_Float16);
        const auto y_bytes = std::size_t{m} * n * sizeof(_Float16);
        const DeviceSpan a{pool, base, a_bytes};
        const DeviceSpan w{pool, *align_up(a.byte_offset + a.byte_size, kTensorAlignment), w_bytes};
        const DeviceSpan y{pool, *align_up(w.byte_offset + w.byte_size, kTensorAlignment), y_bytes};
        if (y.byte_offset + y.byte_size > runtime.pool(pool).byte_size) {
            throw std::runtime_error("XMX benchmark does not fit the GPU pool");
        }
        const std::vector<_Float16> values(std::max(a_elements, w_elements), static_cast<_Float16>(1.0f / 64));
        runtime.upload_staged(a, std::as_bytes(std::span(values).first(a_elements))).wait();
        runtime.upload_staged(w, std::as_bytes(std::span(values).first(w_elements))).wait();
        kernels::xmx_gemm_f16(runtime, a, w, y, m, n, k).wait();
        std::array<Event, 5> events;
        const auto start = Clock::now();
        for (auto& event : events) {
            event = kernels::xmx_gemm_f16(runtime, a, w, y, m, n, k);
        }
        events.back().wait();
        double nanoseconds = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
        if (profile) {
            nanoseconds = 0;
            for (const auto& event : events) {
                nanoseconds += static_cast<double>(event.completed_elapsed_ns());
            }
        }
        _Float16 sample = 0;
        runtime.download({y.pool, y.byte_offset, sizeof(sample)}, std::as_writable_bytes(std::span(&sample, 1)));
        if (sample != static_cast<_Float16>(k / 4096.0f) || nanoseconds <= 0) {
            throw std::runtime_error("XMX benchmark produced an invalid result");
        }
        std::cout << name << " XMX F16 GEMM " << m << 'x' << n << 'x' << k << ": "
                  << 2.0 * m * n * k * events.size() / (nanoseconds * 1000)
                  << (profile ? " TFLOP/s (GPU)\n" : " TFLOP/s (wall)\n");
    }
}

void bench(const Arguments& options, Runtime& runtime, const Model& model, const Tokenizer& tokenizer,
           std::stop_token stop) {
    std::cout << std::fixed << std::setprecision(3);
    const auto begin_phase = [&] {
        if (options.profile) runtime.begin_kernel_profile();
        return Clock::now();
    };
    const auto end_phase = [&](std::string_view name, Clock::time_point start) {
        if (options.profile) runtime.finish();
        const auto wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (options.profile) {
            const auto timings = runtime.take_kernel_profile();
            std::uint64_t gpu_ns = 0;
            std::size_t calls = 0;
            for (const auto& timing : timings) {
                gpu_ns += timing.nanoseconds;
                calls += timing.calls;
            }
            std::cout << name << " profile: " << calls << " launches, wall " << wall_ms
                      << " ms, GPU kernel busy " << gpu_ns / 1e6
                      << " ms, wall - GPU kernels " << wall_ms - gpu_ns / 1e6 << " ms\n"
                      << "Kernel  Calls  GPU ms  Avg us  GPU %\n";
            for (const auto& [kernel, count, ns] : timings) {
                std::cout << kernel << "  " << count << "  " << ns / 1e6 << "  "
                          << ns / (1000.0 * count) << "  " << (gpu_ns ? 100.0 * ns / gpu_ns : 0.0) << '\n';
            }
        }
        return wall_ms;
    };
    const auto print_graph_stats = [&] {
        const auto graph = runtime.graph_stats();
        std::cout << "Decode graph_records=" << graph.records << " graph_replays=" << graph.replays
                  << " graph_fallbacks=" << graph.fallbacks << '\n';
    };
    const auto gemm_start = begin_phase();
    bench_gemm(runtime, model, options.profile, stop);
    if (options.profile) end_phase("XMX GEMM", gemm_start);
    if (stop.stop_requested()) return;
    const auto document = options.input.empty()
        ? DocumentPages{1, [](std::uint32_t index) {
              return PageRgb8{index, 1024, 1024, 3072, std::vector<std::uint8_t>(1024 * 3072, 255)};
          }}
        : WindowManager::open_document(options.input, stop);
    VisionEncoder vision(runtime, model);
    vision.set_command_buffer_enabled(options.window.enable_command_buffer && !options.profile);
    LlmEngine llm(runtime, model);
    if (model.has_batched_kv()) llm.set_numeric_backend(options.window.numeric_backend);
    llm.set_command_buffer_enabled(model.has_batched_kv() && options.window.enable_command_buffer && !options.profile);
    const auto requested = runtime.requested_backend();
    std::cout << "Backend: requested="
              << (requested == BackendKind::Auto ? "auto" : requested == BackendKind::LevelZero ? "l0" : "ocl")
              << " actual=" << runtime.backend_name()
              << " numeric=" << (llm.numeric_backend() == NumericBackend::W4A8 ? "W4A8" : "W4A16")
              << " cmd_buf=" << (llm.command_buffer_enabled() && runtime.supports_command_buffer() ? "on" : "off");
    if (!runtime.fallback_reason().empty()) std::cout << " fallback=" << runtime.fallback_reason();
    std::cout << '\n';
    if (model.has_batched_kv() && !options.window.strict_serial) {
        const auto requested_batch = options.window.batch_pages;
        const auto images = std::min(requested_batch, document.page_count);
        const auto document_pages = options.input.empty() ? 2U : document.page_count;
        std::vector<VisionOutput> features;
        features.reserve(images);
        const auto encode_start = begin_phase();
        for (std::uint32_t first = 0; first < images;) {
            if (stop.stop_requested()) return;
            const auto count = std::min(VisionEncoder::kMaxBatchViews, images - first);
            std::vector<PageRgb8> pages;
            pages.reserve(count);
            std::array<DeviceSpan, VisionEncoder::kMaxBatchViews> outputs;
            for (std::uint32_t i = 0; i < count; ++i) {
                const auto& page = pages.emplace_back(document.source(first + i));
                const auto bytes = std::size_t{vision.token_count(page, document_pages)} * LlmEngine::kMainKvRowBytes;
                outputs[i] = llm.vision_batch_slot_span(first + i, bytes);
            }
            for (auto& feature : vision.encode_batch(pages, document_pages, std::span{outputs}.first(count))) {
                features.push_back(std::move(feature));
            }
            first += count;
        }
        features.back().ready.wait();
        const auto vision_time = end_phase("Vision", encode_start);
        std::cout << "Vision: " << vision_time / images << " ms/page, "
                  << features.front().token_count << " tokens/page\n";

        const auto instruction = tokenizer.encode("Multi page parsing.");
        const auto prompt_tokens = std::ranges::max_element(features, {}, &VisionOutput::token_count)->token_count +
                                   instruction.size() + 2;
        const auto blocks_per_slot = (prompt_tokens + options.decode_tokens + LlmEngine::kBlockSize - 1) /
                                     LlmEngine::kBlockSize;
        const auto fit_slots = std::max<std::uint32_t>(1, llm.total_kv_blocks() / blocks_per_slot);
        const auto batch = std::min(requested_batch, fit_slots);
        std::cout << "Bench batch_pages=" << batch;
        if (batch < requested_batch) std::cout << " (reduced from " << requested_batch << " to fit KV cache)";
        std::cout << '\n';
        std::vector<BatchSlotState> slots;
        slots.reserve(batch);
        const auto release = [&] {
            for (auto& slot : slots) llm.release_batch_slot(slot);
        };
        try {
            const auto prefill_start = begin_phase();
            for (std::uint32_t i = 0; i < batch && !stop.stop_requested(); ++i) {
                auto& slot = slots.emplace_back(llm.allocate_batch_slot(1, i, options.decode_tokens));
                slot.ignore_eos = options.ignore_eos;
                engine::prefill_independent_page(runtime, llm, slot, features[i % images], instruction, stop);
            }
            const auto prefill_time = end_phase("Prefill", prefill_start);
            std::cout << "Prefill: " << prefill_time << " ms, " << slots.size() << " slots\n";

            runtime.reset_graph_stats();
            const auto decode_start = begin_phase();
            std::array<BatchSlotState*, kV3BatchSlots> storage;
            const auto active = std::span{storage}.first(llm.max_batch_slots());
            for (std::uint32_t step = 0; step < options.decode_tokens && !stop.stop_requested(); ++step) {
                std::size_t count = 0;
                for (auto& slot : slots) {
                    if (slot.finished) continue;
                    active[count++] = &slot;
                }
                if (!count) break;
                llm.decode_batch(active.first(count), stop);
            }
            const auto seconds = end_phase("Decode", decode_start) / 1000;
            std::size_t decoded = 0;
            for (const auto& slot : slots) decoded += slot.generated_tokens.size();
            release();
            const auto total_rate = seconds > 0 ? decoded / seconds : 0;
            std::cout << "Decode B=" << batch << ": " << total_rate / batch << " tok/s per stream, "
                      << total_rate << " total tok/s (" << decoded << " tokens)\n";
            print_graph_stats();
        } catch (...) {
            runtime.finish();
            release();
            if (!stop.stop_requested()) throw;
        }
        return;
    }
    const auto page = document.source(0);
    const auto token_count = vision.token_count(page, 1);
    constexpr auto pool = static_cast<std::uint32_t>(PoolId::P0);
    const auto bytes = std::uint64_t{token_count} * LlmEngine::kMainKvRowBytes;
    constexpr auto vision_bytes = std::uint64_t{LlmEngine::kPhysicalSlots} * LlmEngine::kMainKvRowBytes;
    if (bytes > vision_bytes) {
        throw std::runtime_error("vision benchmark does not fit the GPU pool");
    }
    const auto output = model.has_batched_kv() ? llm.vision_batch_slot_span(0, bytes)
        : DeviceSpan{pool, runtime.pool(pool).byte_size - vision_bytes, bytes};
    const auto encode_start = begin_phase();
    auto features = vision.encode(page, 1, output);
    features.ready.wait();
    const auto vision_time = end_phase("Vision", encode_start);
    std::cout << "Vision: " << vision_time << " ms/page, " << features.token_count << " tokens\n";
    if (stop.stop_requested()) return;

    std::vector<std::int32_t> prompt{Tokenizer::kBosId, Tokenizer::kPageId};
    prompt.insert(prompt.end(), features.token_count, Tokenizer::kImageId);
    const auto instruction = tokenizer.encode("Multi page parsing.");
    prompt.insert(prompt.end(), instruction.begin(), instruction.end());
    WindowState window;
    const auto prefill_start = begin_phase();
    auto token = llm.prefill(window, prompt, std::span(&features, 1), options.decode_tokens + 1, stop);
    const auto prefill_time = end_phase("Prefill", prefill_start);
    std::uint32_t decoded = 0;
    runtime.reset_graph_stats();
    const auto decode_start = begin_phase();
    while (decoded < options.decode_tokens && !stop.stop_requested() &&
           (options.ignore_eos || token != Tokenizer::kEosId)) {
        token = llm.decode(window, token, stop);
        ++decoded;
    }
    const auto duration = end_phase("Decode", decode_start) / 1000;
    llm.release(window);
    std::cout << "Prefill: " << prefill_time << " ms, " << prompt.size() << " tokens\n";
    if (model.has_batched_kv()) {
        const auto rate = duration > 0 ? decoded / duration : 0;
        std::cout << "Decode strict serial: " << rate << " tok/s per stream, "
                  << rate << " total tok/s (" << decoded << " tokens)\n";
    } else if (decoded > 0 && duration > 0) {
        std::cout << "Decode: " << decoded / duration << " tokens/s (" << decoded << " steps)\n";
    } else {
        std::cout << "Decode: no steps (" << (stop.stop_requested() ? "interrupted" : "model emitted EOS") << ")\n";
    }
    print_graph_stats();
}

}

int main(int argc, char** argv) {
    if (argc == 1 || std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h" ||
        (argc == 3 && (std::string_view(argv[2]) == "--help" || std::string_view(argv[2]) == "-h"))) {
        std::cout << usage;
        return argc == 1 ? 2 : 0;
    }
    try {
        auto options = arguments(argc, argv);
        const SignalStop signals;
        const bool require_w4a8 = options.window.numeric_backend == NumericBackend::W4A8;
        auto runtime = Runtime::open_and_compile(options.kernels, options.command == Command::bench && options.profile,
                                                 options.backend, require_w4a8);
        const auto model = Model::load(runtime, options.model);
        if (require_w4a8 && !model.has_batched_kv()) {
            throw std::invalid_argument("--w4a8 requires a v2 or v3 model");
        }
        options.window.batch_pages = options.window.batch_pages_for(model);
        const auto tokenizer = Tokenizer::from_json(model.tokenizer_json());
        if (options.command == Command::bench) {
            bench(options, runtime, model, tokenizer, signals.token());
        } else if (options.command == Command::parse) {
            parse(options, runtime, model, tokenizer, signals.token());
        } else {
            WindowManager windows(runtime, model, tokenizer, options.window);
            MinerUServer server(windows, options.server);
            server.serve(signals.token());
        }
        runtime.finish();
        return signals.token().stop_requested() && options.command != Command::serve ? 130 : 0;
    } catch (const std::exception& error) {
        std::cerr << "ucor-xe: " << error.what() << '\n';
        return 1;
    }
}
