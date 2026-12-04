#pragma once

#include "ucor/format.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace ucor {

enum class BackendKind : std::uint8_t { Auto = 0, LevelZero = 1, OpenCL = 2 };

struct GraphStats {
    std::uint64_t records = 0;
    std::uint64_t replays = 0;
    std::uint64_t fallbacks = 0;
};

struct DeviceSpan {
    std::uint32_t pool;
    std::uint64_t byte_offset, byte_size;
};

class Event {
public:
    Event() noexcept = default;
    Event(Event&&) noexcept = default;
    Event& operator=(Event&&) noexcept = default;
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    explicit operator bool() const noexcept { return is_valid(); }
    void wait() const;
    std::uint64_t completed_elapsed_ns() const;
    bool is_valid() const noexcept { return static_cast<bool>(state_); }

private:
    friend class Runtime;

    struct State;
    std::shared_ptr<State> state_;
};

struct PoolBuffer {
    std::uint64_t byte_size = 0;
};

struct StagingBuffer {
    void* host_ptr = nullptr;
    std::size_t bytes = 0;

    explicit operator bool() const noexcept { return host_ptr != nullptr && bytes != 0; }
};

struct CommandBufferKey {
    std::uint64_t model_tag;
    std::uint32_t backend_tag;
    std::uint32_t rows;
    std::uint32_t workspace_gen;
    std::uint32_t graph_kind;

    bool operator==(const CommandBufferKey&) const noexcept = default;
};

struct KernelTiming {
    std::string name;
    std::size_t calls = 0;
    std::uint64_t nanoseconds = 0;
};

#define UCOR_KERNEL_IDS(X) \
    X(argmax_pairs) \
    X(ccs_copy_splice_kv) \
    X(clip_embed_tokens) \
    X(clip_flash_attn) \
    X(dash_index_to_float) \
    X(dash_kbar_update) \
    X(dash_route_decode) \
    X(dash_route_top12) \
    X(dash_sanitize_f16) \
    X(decode_embedding) \
    X(decode_qkv_index) \
    X(embedding_lookup_f16) \
    X(fp16_gateup_swiglu) \
    X(fp16_gemv) \
    X(fp16_head_partial_max) \
    X(fp16_lm_head_gemv) \
    X(fp16_shared_down_route) \
    X(gelu_f16) \
    X(im2col_f16) \
    X(logits_argmax_f16) \
    X(moe_bucket_top6) \
    X(moe_gate_logits) \
    X(moe_merge_f16) \
    X(moe_route_top6) \
    X(norm_rows) \
    X(page2d_rope) \
    X(quickgelu_f16) \
    X(residual_add_f16) \
    X(sam_global_flash_attn) \
    X(sam_pack_windows) \
    X(sam_unpad_windows) \
    X(sr_swa_decode_reduce) \
    X(sr_swa_decode_splitk) \
    X(sr_swa_sparse_attn) \
    X(swiglu_f16) \
    X(vision_assemble_features) \
    X(vision_concat_clip_sam) \
    X(vision_pack_qkv) \
    X(vision_merge_heads) \
    X(w4_decode_down) \
    X(w4_gateup_swiglu) \
    X(w4_head_partial_max) \
    X(w4_moe_decode_gemv) \
    X(w4_moe_prefill_xmx) \
    X(xmx_gemm_bias_f16) \
    X(xmx_gemm_f16) \
    X(xmx_gemm_small_bias_f16) \
    X(xmx_gemm_small_f16) \
    X(clip_flash_attn_q8) \
    X(sam_global_flash_attn_q8) \
    X(vision_resize_x_rgb8) \
    X(vision_resize_y_letterbox_norm) \
    X(w4_soa_gemm_bias_f16) \
    X(w4_soa_gemm_f16)

#define UCOR_BATCH_KERNEL_IDS(X) \
    X(W4BatchedXmx, w4_batched_xmx) \
    X(W4BatchedLmHeadArgmax, w4_batched_lm_head_argmax) \
    X(ArgmaxSplitPairs, argmax_split_pairs) \
    X(W4MoeBatchedXmx, w4_moe_batched_xmx) \
    X(MoeBucketTop6Batched, moe_bucket_top6_batched) \
    X(MoeSwigluBatched, moe_swiglu_batched) \
    X(MoeMergeAddResidualBatched, moe_merge_add_residual_batched) \
    X(RmsNormBatched, rms_norm_batched) \
    X(AddResidualBatched, add_residual_batched) \
    X(SharedSwigluBatched, shared_swiglu_batched) \
    X(Page2dRopeWriteKvInt8, page2d_rope_write_kv_int8) \
    X(KBarUpdateBlocksInt8, kbar_update_blocks_int8) \
    X(DashRouteBatched, dash_route_batched) \
    X(SrSwaInt8BatchedDecode, sr_swa_int8_batched_decode) \
    X(CopySpliceInt8Kv, copy_splice_int8_kv) \
    X(QuantizeRowsI8, quantize_rows_i8) \
    X(W4A8BatchedXmx, w4a8_batched_xmx) \
    X(W4A8BatchedLmHeadArgmax, w4a8_batched_lm_head_argmax) \
    X(W4A8MoeBatchedXmx, w4a8_moe_batched_xmx) \
    X(W4BatchedXmxAdd, w4_batched_xmx_add) \
    X(W4FusedQkvDashBatched, w4_fused_qkv_dash_batched) \
    X(W4FusedGateupSwigluBatched, w4_fused_gateup_swiglu_batched) \
    X(W4MoeFusedGateupSwiglu, w4_moe_fused_gateup_swiglu) \
    X(W4A8BatchedXmxAdd, w4a8_batched_xmx_add) \
    X(W4A8FusedQkvDashBatched, w4a8_fused_qkv_dash_batched) \
    X(W4A8FusedGateupSwigluBatched, w4a8_fused_gateup_swiglu_batched) \
    X(W4A8MoeFusedGateupSwiglu, w4a8_moe_fused_gateup_swiglu) \
    X(RmsNormQuantizeI8Batched, rms_norm_quantize_i8_batched) \
    X(SrSwaInt8SplitK, sr_swa_int8_splitk) \
    X(SrSwaInt8Reduce, sr_swa_int8_reduce) \
    X(DashKvFusedInt8, dash_kv_fused_int8) \
    X(QuantizeDualRowsI8, quantize_dual_rows_i8) \
    X(MoeBucketCompactBatched, moe_bucket_compact_batched) \
    X(W4MoeCompactGateupSwiglu, w4_moe_compact_gateup_swiglu) \
    X(W4MoeCompactBatchedXmx, w4_moe_compact_batched_xmx) \
    X(W4A8MoeCompactGateupSwiglu, w4a8_moe_compact_gateup_swiglu) \
    X(W4A8MoeCompactBatchedXmx, w4a8_moe_compact_batched_xmx) \
    X(CopySpliceInt4Kv, copy_splice_int4_kv) \
    X(DashKvFusedInt4, dash_kv_fused_int4) \
    X(DashRouteBatchedV3, dash_route_batched_v3) \
    X(KBarUpdateBlocksV3, kbar_update_blocks_v3) \
    X(Page2dRopeWriteKvInt4, page2d_rope_write_kv_int4) \
    X(SrSwaInt4BatchedDecode, sr_swa_int4_batched_decode) \
    X(SrSwaInt4SplitK, sr_swa_int4_splitk) \
    X(W2SoaMoeCompactBatchedXmx, w2_soa_moe_compact_batched_xmx) \
    X(W2SoaMoeCompactGateupSwiglu, w2_soa_moe_compact_gateup_swiglu) \
    X(W2A8SoaMoeCompactBatchedXmx, w2a8_soa_moe_compact_batched_xmx) \
    X(W2A8SoaMoeCompactGateupSwiglu, w2a8_soa_moe_compact_gateup_swiglu) \
    X(W4SoaBatchedLmHeadArgmax, w4_soa_batched_lm_head_argmax) \
    X(W4SoaBatchedXmx, w4_soa_batched_xmx) \
    X(W4SoaBatchedXmxAdd, w4_soa_batched_xmx_add) \
    X(W4SoaFusedGateupSwigluBatched, w4_soa_fused_gateup_swiglu_batched) \
    X(W4SoaFusedQkvDashBatched, w4_soa_fused_qkv_dash_batched) \
    X(W4SoaMoeCompactBatchedXmx, w4_soa_moe_compact_batched_xmx) \
    X(W4SoaMoeCompactGateupSwiglu, w4_soa_moe_compact_gateup_swiglu) \
    X(W4A8BatchedXmxAddWide, w4a8_batched_xmx_add_wide) \
    X(W4A8BatchedXmxWide, w4a8_batched_xmx_wide) \
    X(W4A8FusedGateupSwigluWide, w4a8_fused_gateup_swiglu_wide) \
    X(W4A8SoaBatchedLmHeadArgmax, w4a8_soa_batched_lm_head_argmax) \
    X(W4A8SoaBatchedXmx, w4a8_soa_batched_xmx) \
    X(W4A8SoaBatchedXmxAdd, w4a8_soa_batched_xmx_add) \
    X(W4A8SoaBatchedXmxAddWide, w4a8_soa_batched_xmx_add_wide) \
    X(W4A8SoaBatchedXmxWide, w4a8_soa_batched_xmx_wide) \
    X(W4A8SoaFusedGateupSwigluBatched, w4a8_soa_fused_gateup_swiglu_batched) \
    X(W4A8SoaFusedGateupSwigluWide, w4a8_soa_fused_gateup_swiglu_wide) \
    X(W4A8SoaFusedQkvDashBatched, w4a8_soa_fused_qkv_dash_batched) \
    X(W4A8SoaMoeCompactBatchedXmx, w4a8_soa_moe_compact_batched_xmx) \
    X(W4A8SoaMoeCompactGateupSwiglu, w4a8_soa_moe_compact_gateup_swiglu)

enum class KernelId {
#define UCOR_KERNEL_ID(name) name,
    UCOR_KERNEL_IDS(UCOR_KERNEL_ID)
#undef UCOR_KERNEL_ID
#define UCOR_BATCH_KERNEL_ID(id, name) id,
    UCOR_BATCH_KERNEL_IDS(UCOR_BATCH_KERNEL_ID)
#undef UCOR_BATCH_KERNEL_ID
    count
};

inline constexpr std::array<std::string_view, static_cast<std::size_t>(KernelId::count)> kKernelNames{
#define UCOR_KERNEL_NAME(name) #name,
    UCOR_KERNEL_IDS(UCOR_KERNEL_NAME)
#undef UCOR_KERNEL_NAME
#define UCOR_BATCH_KERNEL_NAME(id, name) #name,
    UCOR_BATCH_KERNEL_IDS(UCOR_BATCH_KERNEL_NAME)
#undef UCOR_BATCH_KERNEL_NAME
};

#undef UCOR_KERNEL_IDS
#undef UCOR_BATCH_KERNEL_IDS

class Runtime {
public:
    using KernelArg = std::variant<DeviceSpan, std::uint32_t, float>;

    static Runtime open_a380(bool enable_profiling = false, BackendKind requested = BackendKind::Auto);
    static Runtime open_and_compile(const std::filesystem::path& kernel_dir, bool enable_profiling = false,
                                    BackendKind requested = BackendKind::Auto, bool require_w4a8 = false,
                                    std::string_view options = {});

    ~Runtime();
    Runtime(Runtime&& other) noexcept;
    Runtime& operator=(Runtime&& other) noexcept;
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    BackendKind requested_backend() const noexcept;
    BackendKind actual_backend() const noexcept;
    std::string_view backend_name() const noexcept;
    const std::string& device_name() const noexcept;
    const std::string& fallback_reason() const noexcept;
    bool supports_w4a8() const noexcept;
    std::string_view w4a8_error() const noexcept;
    GraphStats graph_stats() const noexcept;
    void reset_graph_stats() noexcept;

    void allocate_static_pools();
    void ensure_pools(const std::array<std::uint64_t, kDevicePoolCount>& capacities);
    const PoolBuffer& pool(std::uint32_t index) const;
    std::uint64_t pool_size(PoolId id) const {
        return pool(static_cast<std::uint32_t>(id)).byte_size;
    }

    StagingBuffer allocate_pinned_staging(std::size_t bytes);
    void release_pinned_staging(StagingBuffer& buf) noexcept;
    void copy_staging_to_pool(const StagingBuffer& src, std::size_t src_off,
                              DeviceSpan dst, std::size_t bytes, bool blocking = true);
    void copy_pool_to_staging(DeviceSpan src, StagingBuffer& dst, std::size_t dst_off,
                              std::size_t bytes, bool blocking = true);
    void enqueue_copy_buffer(DeviceSpan src, DeviceSpan dst, std::size_t bytes,
                             std::span<const Event> wait = {});
    void enqueue_fill_zero(DeviceSpan dst, std::span<const Event> wait = {});

    Event upload_staged(DeviceSpan dst, std::span<const std::byte> src,
                        std::span<const Event> wait = {});
    Event download_staged(DeviceSpan src, std::span<std::byte> dst,
                          std::span<const Event> wait = {});

    void wait_event(const Event& ev) const;
    void download(DeviceSpan src, std::span<std::byte> dst, std::span<const Event> wait = {});

    void compile_kernel_dir(const std::filesystem::path& dir, std::string_view options = {});
    void require_w4a8() const;
    Event launch_kernel(std::string_view name, std::size_t local_size, std::size_t groups,
                        std::span<const Event> wait, std::span<const KernelArg> args);
    Event launch_kernel(KernelId id, std::size_t local_size, std::size_t groups,
                        std::span<const Event> wait, std::span<const KernelArg> args, bool need_event = true);
    Event marker(std::span<const Event> wait = {});
    bool supports_command_buffer() const noexcept;
    bool has_recorded_graph(const CommandBufferKey& key) const noexcept;
    bool begin_record(const CommandBufferKey& key);
    bool end_record();
    void execute_graph(const CommandBufferKey& key);
    bool replay_graph(const CommandBufferKey& key);
    void invalidate_recorded_graphs() noexcept;
    void begin_kernel_profile();
    std::vector<KernelTiming> take_kernel_profile();
    void sync_immediate();
    void finish();

private:
    Runtime();
    static Runtime open_backend(bool enable_profiling, BackendKind requested,
                                const std::filesystem::path* kernel_dir, bool require_w4a8, std::string_view options);
    void init_opencl(bool enable_profiling);
    Event launch_kernel(std::string_view name, KernelId id, std::size_t local_size, std::size_t groups,
                        std::span<const Event> wait, std::span<const KernelArg> args, bool need_event);

    struct Impl;
    struct DeleteImpl {
        void operator()(Impl* impl) const noexcept;
    };
    std::unique_ptr<Impl, DeleteImpl> impl_;
};

}
