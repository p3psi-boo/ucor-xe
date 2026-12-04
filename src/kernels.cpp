#include "ucor/kernels.hpp"

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>

namespace ucor::kernels {
namespace {

constexpr std::uint64_t ceil_div(std::uint64_t value, std::uint64_t divisor) noexcept {
    return value / divisor + (value % divisor != 0);
}

std::uint64_t product(std::string_view name, std::initializer_list<std::uint64_t> factors) {
    std::uint64_t result = 1;
    for (const auto factor : factors) {
        const auto next = checked_mul(result, factor);
        if (!next) {
            throw std::overflow_error(std::string{name} + ": work size overflow");
        }
        result = *next;
    }
    return result;
}

template<std::size_t LocalSize, typename... Args>
Event launch(Runtime& runtime, KernelId id, std::uint64_t groups,
             std::span<const Event> wait, bool need_event, Args... args) {
    static_assert(LocalSize > 0 && LocalSize % 8 == 0);
    return runtime.launch_kernel(id, LocalSize, groups, wait,
                                 std::array<Runtime::KernelArg, sizeof...(Args)>{args...}, need_event);
}

}

Event xmx_gemm_f16(Runtime& runtime, DeviceSpan a, DeviceSpan w, DeviceSpan y,
                   std::uint32_t m, std::uint32_t n, std::uint32_t k,
                   std::span<const Event> wait, bool need_event) {
    if (m <= 64) {
        return launch<128>(runtime, KernelId::xmx_gemm_small_f16, ceil_div(m, 32) * ceil_div(n, 64),
                           wait, need_event, a, w, y, m, n, k);
    }
    return launch<256>(runtime, KernelId::xmx_gemm_f16, ceil_div(m, 128) * ceil_div(n, 128),
                       wait, need_event, a, w, y, m, n, k);
}

Event xmx_gemm_bias_f16(Runtime& runtime, DeviceSpan a, DeviceSpan w, DeviceSpan bias, DeviceSpan y,
                        std::uint32_t m, std::uint32_t n, std::uint32_t k,
                        std::span<const Event> wait, bool need_event) {
    if (m <= 64) {
        return launch<128>(runtime, KernelId::xmx_gemm_small_bias_f16, ceil_div(m, 32) * ceil_div(n, 64),
                           wait, need_event, a, w, bias, y, m, n, k);
    }
    return launch<256>(runtime, KernelId::xmx_gemm_bias_f16, ceil_div(m, 128) * ceil_div(n, 128),
                       wait, need_event, a, w, bias, y, m, n, k);
}

Event w4_moe_decode_gemv(Runtime& runtime, DeviceSpan a, DeviceSpan pool, DeviceSpan weight_off,
                        DeviceSpan expert, DeviceSpan input_row, DeviceSpan y,
                        std::uint32_t jobs, std::uint32_t n, std::uint32_t k,
                        std::span<const Event> wait, bool need_event) {
    return launch<64>(runtime, KernelId::w4_moe_decode_gemv, jobs * ceil_div(n, 64),
                      wait, need_event, a, pool, weight_off, expert, input_row, y, jobs, n, k);
}

Event sam_global_flash_attn(Runtime& runtime, DeviceSpan q, DeviceSpan k, DeviceSpan v,
                            DeviceSpan rh, DeviceSpan rw, DeviceSpan o,
                            std::uint32_t b, std::uint32_t h, std::uint32_t wd,
                            std::span<const Event> wait, bool need_event) {
    constexpr auto id = KernelId::sam_global_flash_attn;
    constexpr auto name = kKernelNames[static_cast<std::size_t>(id)];
    const auto cells = std::uint64_t{h} * wd;
    if (cells > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(std::string{name} + ": H * Wd exceeds uint");
    }
    return launch<128>(runtime, id, product(name, {b, 12, ceil_div(cells, 32)}),
                      wait, need_event, q, k, v, rh, rw, o, b, h, wd);
}

Event clip_flash_attn(Runtime& runtime, DeviceSpan q, DeviceSpan k, DeviceSpan v, DeviceSpan o,
                      std::uint32_t b, std::uint32_t s, std::span<const Event> wait, bool need_event) {
    constexpr auto id = KernelId::clip_flash_attn;
    constexpr auto name = kKernelNames[static_cast<std::size_t>(id)];
    return launch<64>(runtime, id, product(name, {b, 16, ceil_div(s, 8)}),
                      wait, need_event, q, k, v, o, b, s);
}

Event norm_rows(Runtime& runtime, DeviceSpan x, DeviceSpan w, DeviceSpan b, DeviceSpan y,
                std::uint32_t rows, std::uint32_t d, std::uint32_t mode, float eps,
                std::span<const Event> wait, bool need_event) {
    return launch<128>(runtime, KernelId::norm_rows, rows, wait, need_event, x, w, b, y, rows, d, mode, eps);
}

Event page2d_rope(Runtime& runtime, DeviceSpan x, DeviceSpan tok, DeviceSpan page, DeviceSpan y,
                  std::uint32_t t, std::uint32_t heads, std::span<const Event> wait, bool need_event) {
    return launch<64>(runtime, KernelId::page2d_rope, std::uint64_t{t} * heads,
                      wait, need_event, x, tok, page, y, t, heads);
}

Event dash_kbar_update(Runtime& runtime, DeviceSpan index_k, DeviceSpan head_cls,
                       DeviceSpan physical_block, DeviceSpan valid_len, DeviceSpan kbar,
                       std::uint32_t count, std::span<const Event> wait, bool need_event) {
    return launch<32>(runtime, KernelId::dash_kbar_update, count,
                      wait, need_event, index_k, head_cls, physical_block, valid_len, kbar, count);
}

Event dash_route_top12(Runtime& runtime, DeviceSpan index_q, DeviceSpan kbar, DeviceSpan block_map,
                       DeviceSpan allow_bits, DeviceSpan qpos, DeviceSpan ids, DeviceSpan bias,
                       std::uint32_t t, std::uint32_t blocks, std::span<const Event> wait, bool need_event) {
    if (blocks > 512) {
        throw std::invalid_argument("dash_route_top12 supports at most 512 blocks");
    }
    return launch<128>(runtime, KernelId::dash_route_top12, t,
                       wait, need_event, index_q, kbar, block_map, allow_bits, qpos, ids, bias, t, blocks);
}

Event sr_swa_sparse_attn(Runtime& runtime, DeviceSpan q, DeviceSpan k, DeviceSpan v,
                         DeviceSpan block_map, DeviceSpan ids, DeviceSpan bias, DeviceSpan qpos,
                         DeviceSpan o, std::uint32_t t, std::uint32_t seq_len,
                         std::span<const Event> wait, bool need_event) {
    return launch<64>(runtime, KernelId::sr_swa_sparse_attn, std::uint64_t{t} * 10,
                      wait, need_event, q, k, v, block_map, ids, bias, qpos, o, t, seq_len);
}

Event sr_swa_decode(Runtime& runtime, DeviceSpan q, DeviceSpan k, DeviceSpan v, DeviceSpan block_map,
                    DeviceSpan ids, DeviceSpan bias, DeviceSpan qpos, DeviceSpan scratch, DeviceSpan o,
                    std::uint32_t seq_len, std::span<const Event> wait, bool need_event) {
    if (scratch.byte_size < kSrSwaDecodeScratchBytes || scratch.byte_offset % alignof(float) != 0 ||
        scratch.pool >= kPoolCapacities.size() || scratch.byte_offset > runtime.pool(scratch.pool).byte_size ||
        scratch.byte_size > runtime.pool(scratch.pool).byte_size - scratch.byte_offset) {
        throw std::invalid_argument("sr_swa_decode scratch must be float-aligned and fit in its pool");
    }
    const auto split = launch<64>(runtime, KernelId::sr_swa_decode_splitk, 10 * kSrSwaDecodeSplits,
                                  wait, need_event || !wait.empty(), q, k, v, block_map, ids, bias, qpos, scratch, seq_len);
    return launch<64>(runtime, KernelId::sr_swa_decode_reduce, 10,
                      std::span<const Event>{&split, split ? 1U : 0U}, need_event, scratch, o);
}

Event ccs_copy_splice_kv(Runtime& runtime, DeviceSpan src, DeviceSpan dst, DeviceSpan src_slot,
                         DeviceSpan dst_slot, std::uint32_t count, std::uint32_t row_bytes,
                         std::span<const Event> wait, bool need_event) {
    return launch<64>(runtime, KernelId::ccs_copy_splice_kv, count,
                      wait, need_event, src, dst, src_slot, dst_slot, count, row_bytes);
}

namespace {

void reduce_lm_head_pairs(Runtime& runtime, DeviceSpan scores, DeviceSpan ids, DeviceSpan out,
                          std::uint32_t rows, std::uint32_t groups_n) {
    launch<128>(runtime, KernelId::ArgmaxSplitPairs, rows, {}, false, scores, ids, out, groups_n);
}

}

void w4_batched_xmx(Runtime& runtime, DeviceSpan x, DeviceSpan w, DeviceSpan y,
                    std::uint32_t rows, std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4BatchedXmx, ceil_div(rows, 16) * ceil_div(n, 8),
               {}, false, x, w, y, rows, n, k);
}

void w4_batched_lm_head_argmax(Runtime& runtime, DeviceSpan x, DeviceSpan w, DeviceSpan out_ids,
                               std::uint32_t rows, std::uint32_t vocab, std::uint32_t k,
                               DeviceSpan scratch_scores, DeviceSpan scratch_ids) {
    const auto groups_n = static_cast<std::uint32_t>(ceil_div(vocab, 64));
    launch<64>(runtime, KernelId::W4BatchedLmHeadArgmax, ceil_div(rows, 16) * groups_n,
               {}, false, x, w, scratch_scores, scratch_ids, rows, vocab, k);
    reduce_lm_head_pairs(runtime, scratch_scores, scratch_ids, out_ids, rows, groups_n);
}

void w4_moe_batched_xmx(Runtime& runtime, DeviceSpan x, DeviceSpan pool_base,
                        DeviceSpan weight_offsets, DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                        DeviceSpan y, std::uint32_t rows, std::uint32_t n, std::uint32_t k,
                        std::uint32_t gathered) {
    launch<32>(runtime, KernelId::W4MoeBatchedXmx, 64 * ceil_div(n, 8),
               {}, false, x, pool_base, weight_offsets, bucket_offsets, bucket_src, y, rows, n, k, gathered);
}

void moe_router_topk_batched(Runtime& runtime, DeviceSpan gate_logits, DeviceSpan topk_ids,
                             DeviceSpan topk_weights, std::uint32_t rows) {
    launch<64>(runtime, KernelId::moe_route_top6, rows, {}, false, gate_logits, topk_ids, topk_weights, rows);
}

void moe_bucket_top6_batched(Runtime& runtime, DeviceSpan topk_ids, DeviceSpan bucket_offsets,
                              DeviceSpan bucket_src, DeviceSpan slot_remap, std::uint32_t rows) {
    launch<64>(runtime, KernelId::MoeBucketTop6Batched, 1,
               {}, false, topk_ids, bucket_offsets, bucket_src, slot_remap, rows);
}

void moe_swiglu_batched(Runtime& runtime, DeviceSpan gate, DeviceSpan up, DeviceSpan out,
                        std::uint32_t gathered, std::uint32_t dim) {
    launch<64>(runtime, KernelId::MoeSwigluBatched, ceil_div(std::uint64_t{gathered} * dim, 64),
               {}, false, gate, up, out, gathered, dim);
}

void moe_merge_add_residual_batched(Runtime& runtime, DeviceSpan routed, DeviceSpan shared,
                                    DeviceSpan slot_remap, DeviceSpan topk_weights,
                                    DeviceSpan residual_in_out, std::uint32_t rows, std::uint32_t dim) {
    launch<64>(runtime, KernelId::MoeMergeAddResidualBatched, ceil_div(std::uint64_t{rows} * dim, 64),
               {}, false, routed, shared, slot_remap, topk_weights, residual_in_out, rows, dim);
}

void rms_norm_batched(Runtime& runtime, DeviceSpan x, DeviceSpan weight, DeviceSpan y,
                      std::uint32_t rows, std::uint32_t dim, float eps) {
    launch<128>(runtime, KernelId::RmsNormBatched, rows, {}, false, x, weight, y, rows, dim, eps);
}

void add_residual_batched(Runtime& runtime, DeviceSpan dst, DeviceSpan src,
                          std::uint32_t rows, std::uint32_t dim) {
    launch<64>(runtime, KernelId::AddResidualBatched, ceil_div(std::uint64_t{rows} * dim, 64),
               {}, false, dst, src, rows, dim);
}

void shared_swiglu_batched(Runtime& runtime, DeviceSpan gate, DeviceSpan up, DeviceSpan out,
                           std::uint32_t rows, std::uint32_t dim) {
    launch<64>(runtime, KernelId::SharedSwigluBatched, ceil_div(std::uint64_t{rows} * dim, 64),
               {}, false, gate, up, out, rows, dim);
}

void page2d_rope_write_kv_int8(Runtime& runtime, DeviceSpan q_in, DeviceSpan k_in, DeviceSpan v_in,
                               DeviceSpan index_k_in, DeviceSpan q_out, DeviceSpan k8_layer,
                               DeviceSpan v8_layer, DeviceSpan kscale_layer, DeviceSpan vscale_layer,
                               DeviceSpan index_k_layer, DeviceSpan block_table, DeviceSpan rows_meta,
                               std::uint32_t rows) {
    launch<64>(runtime, KernelId::Page2dRopeWriteKvInt8, std::uint64_t{rows} * 11,
               {}, false, q_in, k_in, v_in, index_k_in, q_out, k8_layer, v8_layer, kscale_layer,
               vscale_layer, index_k_layer, block_table, rows_meta, rows);
}

Event kbar_update_blocks_int8(Runtime& runtime, DeviceSpan index_k_layer, DeviceSpan kbar_layer,
                             DeviceSpan head_cls_layer, DeviceSpan block_ids,
                             DeviceSpan block_valid_lens, std::uint32_t block_count,
                              std::span<const Event> wait, bool need_event) {
    if (!block_count) return {};
    return launch<32>(runtime, KernelId::KBarUpdateBlocksInt8, block_count, wait, need_event,
                      index_k_layer, kbar_layer, head_cls_layer, block_ids, block_valid_lens, block_count);
}

void dash_route_batched(Runtime& runtime, DeviceSpan index_q, DeviceSpan kbar_layer,
                        DeviceSpan block_table, DeviceSpan allow_mask, DeviceSpan rows_meta,
                        DeviceSpan routed_ids, DeviceSpan routed_bias, std::uint32_t rows) {
    launch<128>(runtime, KernelId::DashRouteBatched, rows,
                {}, false, index_q, kbar_layer, block_table, allow_mask, rows_meta, routed_ids, routed_bias, rows);
}

void sr_swa_int8_batched_decode(Runtime& runtime, DeviceSpan q, DeviceSpan k8_layer,
                                DeviceSpan v8_layer, DeviceSpan kscale_layer, DeviceSpan vscale_layer,
                                DeviceSpan block_table, DeviceSpan routed_ids, DeviceSpan routed_bias,
                                DeviceSpan rows_meta, DeviceSpan out, std::uint32_t rows) {
    launch<64>(runtime, KernelId::SrSwaInt8BatchedDecode, std::uint64_t{rows} * 10,
               {}, false, q, k8_layer, v8_layer, kscale_layer, vscale_layer,
               block_table, routed_ids, routed_bias, rows_meta, out, rows);
}

void copy_splice_int8_kv(Runtime& runtime, DeviceSpan k8_layer, DeviceSpan v8_layer,
                         DeviceSpan kscale_layer, DeviceSpan vscale_layer, DeviceSpan index_k_layer,
                         DeviceSpan src_table, DeviceSpan dst_table, std::uint32_t src_slot,
                         std::uint32_t dst_slot, std::uint32_t src_start, std::uint32_t dst_start,
                         std::uint32_t count) {
    if (count != 0) {
        launch<64>(runtime, KernelId::CopySpliceInt8Kv, count,
                   {}, false, k8_layer, v8_layer, kscale_layer, vscale_layer, index_k_layer,
                   src_table, dst_table, src_slot, dst_slot, src_start, dst_start, count);
    }
}

void quantize_rows_i8(Runtime& runtime, DeviceSpan x, DeviceSpan a8, DeviceSpan a_scale,
                      std::uint32_t rows, std::uint32_t k) {
    launch<64>(runtime, KernelId::QuantizeRowsI8, rows, {}, false, x, a8, a_scale, rows, k);
}

void w4a8_batched_xmx(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w, DeviceSpan y,
                      std::uint32_t rows, std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8BatchedXmx, ceil_div(rows, 16) * ceil_div(n, 8),
               {}, false, a8, a_scale, w, y, rows, n, k);
}

void w4a8_batched_lm_head_argmax(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w,
                                 DeviceSpan out_ids, std::uint32_t rows, std::uint32_t vocab,
                                 std::uint32_t k, DeviceSpan scratch_scores, DeviceSpan scratch_ids) {
    const auto groups_n = static_cast<std::uint32_t>(ceil_div(vocab, 64));
    launch<64>(runtime, KernelId::W4A8BatchedLmHeadArgmax, ceil_div(rows, 16) * groups_n,
               {}, false, a8, a_scale, w, scratch_scores, scratch_ids, rows, vocab, k);
    reduce_lm_head_pairs(runtime, scratch_scores, scratch_ids, out_ids, rows, groups_n);
}

void w4a8_moe_batched_xmx(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan pool_base,
                          DeviceSpan weight_offsets, DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                          DeviceSpan y, std::uint32_t rows, std::uint32_t n, std::uint32_t k,
                          std::uint32_t gathered) {
    launch<32>(runtime, KernelId::W4A8MoeBatchedXmx, 64 * ceil_div(n, 8),
               {}, false, a8, a_scale, pool_base, weight_offsets, bucket_offsets, bucket_src, y, rows, n, k, gathered);
}

void w4_batched_xmx_add(Runtime& runtime, DeviceSpan x, DeviceSpan w, DeviceSpan y_inout, std::uint32_t rows,
                        std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4BatchedXmxAdd, ceil_div(rows, 16) * ceil_div(n, 8),
               {}, false, x, w, y_inout, rows, n, k);
}

void w4_fused_qkv_dash_batched(Runtime& runtime, DeviceSpan x, DeviceSpan wq, DeviceSpan wk, DeviceSpan wv,
                               DeviceSpan wdq, DeviceSpan wdk, DeviceSpan q,
                               DeviceSpan k_out, DeviceSpan v, DeviceSpan index_q_f32,
                               DeviceSpan index_k_f16, std::uint32_t rows, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4FusedQkvDashBatched, ceil_div(rows, 16) * 512,
               {}, false, x, wq, wk, wv, wdq, wdk, q, k_out, v, index_q_f32, index_k_f16, rows, k);
}

void w4_fused_gateup_swiglu_batched(Runtime& runtime, DeviceSpan x, DeviceSpan wg, DeviceSpan wu, DeviceSpan y,
                                    std::uint32_t rows, std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4FusedGateupSwigluBatched, ceil_div(rows, 16) * ceil_div(n, 8),
               {}, false, x, wg, wu, y, rows, n, k);
}

void w4_moe_fused_gateup_swiglu(Runtime& runtime, DeviceSpan x, DeviceSpan pool_base, DeviceSpan gate_offsets,
                                DeviceSpan up_offsets, DeviceSpan bucket_offsets,
                                DeviceSpan bucket_src, DeviceSpan y, std::uint32_t rows,
                                std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4MoeFusedGateupSwiglu, 64 * ceil_div(n, 8),
               {}, false, x, pool_base, gate_offsets, up_offsets, bucket_offsets, bucket_src, y, rows, n, k);
}

void w4a8_batched_xmx_add(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w,
                          DeviceSpan y_inout, std::uint32_t rows, std::uint32_t n,
                          std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8BatchedXmxAdd, ceil_div(rows, 16) * ceil_div(n, 8),
               {}, false, a8, a_scale, w, y_inout, rows, n, k);
}

void w4a8_fused_qkv_dash_batched(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan x_f16,
                                 DeviceSpan wq, DeviceSpan wk, DeviceSpan wv, DeviceSpan wdq,
                                 DeviceSpan wdk, DeviceSpan q, DeviceSpan k_out,
                                 DeviceSpan v, DeviceSpan index_q_f32,
                                 DeviceSpan index_k_f16, std::uint32_t rows, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8FusedQkvDashBatched, ceil_div(rows, 16) * 512,
               {}, false, a8, a_scale, x_f16, wq, wk, wv, wdq, wdk, q, k_out, v, index_q_f32, index_k_f16,
               rows, k);
}

void w4a8_fused_gateup_swiglu_batched(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan wg,
                                      DeviceSpan wu, DeviceSpan y, std::uint32_t rows,
                                      std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8FusedGateupSwigluBatched, ceil_div(rows, 16) * ceil_div(n, 8),
               {}, false, a8, a_scale, wg, wu, y, rows, n, k);
}

void w4a8_moe_fused_gateup_swiglu(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan pool_base,
                                  DeviceSpan gate_offsets, DeviceSpan up_offsets,
                                  DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                                  DeviceSpan y, std::uint32_t rows, std::uint32_t n,
                                  std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8MoeFusedGateupSwiglu, 64 * ceil_div(n, 8),
               {}, false, a8, a_scale, pool_base, gate_offsets, up_offsets, bucket_offsets, bucket_src, y,
               rows, n, k);
}

void rms_norm_quantize_i8_batched(Runtime& runtime, DeviceSpan x, DeviceSpan weight, DeviceSpan y_f16,
                                  DeviceSpan y_i8, DeviceSpan y_scale, std::uint32_t rows,
                                  std::uint32_t dim, float eps) {
    launch<64>(runtime, KernelId::RmsNormQuantizeI8Batched, rows,
               {}, false, x, weight, y_f16, y_i8, y_scale, rows, dim, eps);
}

void sr_swa_int8_splitk(Runtime& runtime, DeviceSpan q, DeviceSpan k8_layer, DeviceSpan v8_layer,
                        DeviceSpan kscale_layer, DeviceSpan vscale_layer,
                        DeviceSpan block_table, DeviceSpan routed_ids,
                        DeviceSpan routed_bias, DeviceSpan rows_meta, DeviceSpan scratch,
                        std::uint32_t rows, std::uint32_t splits) {
    if ((splits != 4 && splits != 8) || scratch.byte_offset % alignof(float) != 0 ||
        scratch.byte_size < sr_swa_int8_splitk_scratch_bytes(rows, splits)) {
        throw std::invalid_argument("INT8 attention split-K requires 4 or 8 splits and enough float-aligned scratch");
    }
    launch<64>(runtime, KernelId::SrSwaInt8SplitK, std::uint64_t{rows} * 10 * splits,
               {}, false, q, k8_layer, v8_layer, kscale_layer, vscale_layer, block_table, routed_ids,
               routed_bias, rows_meta, scratch, rows, splits);
}

void sr_swa_int8_reduce(Runtime& runtime, DeviceSpan scratch, DeviceSpan out, std::uint32_t rows,
                        std::uint32_t splits) {
    if ((splits != 4 && splits != 8) || scratch.byte_offset % alignof(float) != 0 ||
        scratch.byte_size < sr_swa_int8_splitk_scratch_bytes(rows, splits)) {
        throw std::invalid_argument("INT8 attention split-K requires 4 or 8 splits and enough float-aligned scratch");
    }
    launch<64>(runtime, KernelId::SrSwaInt8Reduce, std::uint64_t{rows} * 10,
               {}, false, scratch, out, rows, splits);
}

void dash_kv_fused_int8(Runtime& runtime, DeviceSpan q_in, DeviceSpan k_in, DeviceSpan v_in,
                        DeviceSpan index_q_in, DeviceSpan index_k_in, DeviceSpan dash_q_norm_w,
                        DeviceSpan dash_k_norm_w, DeviceSpan q_out, DeviceSpan index_q_f32_out,
                        DeviceSpan k8_layer, DeviceSpan v8_layer, DeviceSpan kscale_layer,
                        DeviceSpan vscale_layer, DeviceSpan index_k_layer, DeviceSpan block_table,
                        DeviceSpan rows_meta, std::uint32_t rows, float rms_eps) {
    launch<64>(runtime, KernelId::DashKvFusedInt8, std::uint64_t{rows} * 12, {}, false,
               q_in, k_in, v_in, index_q_in, index_k_in, dash_q_norm_w, dash_k_norm_w, q_out,
               index_q_f32_out, k8_layer, v8_layer, kscale_layer, vscale_layer, index_k_layer,
               block_table, rows_meta, rows, rms_eps);
}

void moe_bucket_compact_batched(Runtime& runtime, DeviceSpan topk_ids, DeviceSpan bucket_offsets,
                                DeviceSpan bucket_src, DeviceSpan slot_remap, DeviceSpan active_experts,
                                DeviceSpan active_count, std::uint32_t rows) {
    launch<64>(runtime, KernelId::MoeBucketCompactBatched, 1, {}, false,
               topk_ids, bucket_offsets, bucket_src, slot_remap, active_experts, active_count, rows);
}

void w4_moe_compact_gateup_swiglu(Runtime& runtime, DeviceSpan x, DeviceSpan pool_base,
                                 DeviceSpan gate_offsets, DeviceSpan up_offsets, DeviceSpan bucket_offsets,
                                 DeviceSpan bucket_src, DeviceSpan active_experts, DeviceSpan active_count,
                                 DeviceSpan y, std::uint32_t rows, std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4MoeCompactGateupSwiglu,
               std::min<std::uint32_t>(64u, 6u * rows) * ceil_div(n, 8), {}, false,
               x, pool_base, gate_offsets, up_offsets, bucket_offsets, bucket_src, active_experts,
               active_count, y, rows, n, k);
}

void w4_moe_compact_batched_xmx(Runtime& runtime, DeviceSpan x, DeviceSpan pool_base,
                                DeviceSpan weight_offsets, DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                                DeviceSpan active_experts, DeviceSpan active_count, DeviceSpan y,
                                std::uint32_t rows, std::uint32_t n, std::uint32_t k, std::uint32_t gathered) {
    launch<32>(runtime, KernelId::W4MoeCompactBatchedXmx,
               std::min<std::uint32_t>(64u, 6u * rows) * ceil_div(n, 8), {}, false,
               x, pool_base, weight_offsets, bucket_offsets, bucket_src, active_experts,
               active_count, y, rows, n, k, gathered);
}

void w4a8_moe_compact_gateup_swiglu(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale,
                                   DeviceSpan pool_base, DeviceSpan gate_offsets, DeviceSpan up_offsets,
                                   DeviceSpan bucket_offsets, DeviceSpan bucket_src, DeviceSpan active_experts,
                                   DeviceSpan active_count, DeviceSpan y, std::uint32_t rows,
                                   std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8MoeCompactGateupSwiglu,
               std::min<std::uint32_t>(64u, 6u * rows) * ceil_div(n, 8), {}, false,
               a8, a_scale, pool_base, gate_offsets, up_offsets, bucket_offsets, bucket_src,
               active_experts, active_count, y, rows, n, k);
}

void w4a8_moe_compact_batched_xmx(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan pool_base,
                                  DeviceSpan weight_offsets, DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                                  DeviceSpan active_experts, DeviceSpan active_count, DeviceSpan y,
                                  std::uint32_t rows, std::uint32_t n, std::uint32_t k, std::uint32_t gathered) {
    launch<32>(runtime, KernelId::W4A8MoeCompactBatchedXmx,
               std::min<std::uint32_t>(64u, 6u * rows) * ceil_div(n, 8), {}, false,
               a8, a_scale, pool_base, weight_offsets, bucket_offsets, bucket_src,
               active_experts, active_count, y, rows, n, k, gathered);
}

void quantize_dual_rows_i8(Runtime& runtime, DeviceSpan x_a, DeviceSpan a8_a, DeviceSpan scale_a,
                          std::uint32_t rows_a, std::uint32_t k_a, DeviceSpan x_b, DeviceSpan a8_b,
                          DeviceSpan scale_b, std::uint32_t rows_b, std::uint32_t k_b) {
    launch<64>(runtime, KernelId::QuantizeDualRowsI8, std::uint64_t{rows_a} + rows_b, {}, false,
               x_a, a8_a, scale_a, rows_a, k_a, x_b, a8_b, scale_b, rows_b, k_b);
}


Event clip_flash_attn_q8(Runtime& runtime, DeviceSpan q, DeviceSpan k, DeviceSpan v, DeviceSpan o,
                      std::uint32_t b, std::uint32_t s, std::span<const Event> wait, bool need_event) {
    constexpr auto id = KernelId::clip_flash_attn_q8;
    constexpr auto name = kKernelNames[static_cast<std::size_t>(id)];
    return launch<32>(runtime, id, product(name, {b, 16, ceil_div(s, 32)}),
                      wait, need_event, q, k, v, o, b, s);
}

void copy_splice_int4_kv(Runtime& runtime, DeviceSpan k4_layer, DeviceSpan v4_layer,
                         DeviceSpan kscale_layer, DeviceSpan vscale_layer, DeviceSpan index_k_layer,
                         DeviceSpan src_table, DeviceSpan dst_table, std::uint32_t src_slot,
                         std::uint32_t dst_slot, std::uint32_t src_start, std::uint32_t dst_start,
                         std::uint32_t count) {
    if (count != 0) {
        launch<64>(runtime, KernelId::CopySpliceInt4Kv, count,
                   {}, false, k4_layer, v4_layer, kscale_layer, vscale_layer, index_k_layer,
                   src_table, dst_table, src_slot, dst_slot, src_start, dst_start, count);
    }
}

void dash_kv_fused_int4(Runtime& runtime, DeviceSpan q_in, DeviceSpan k_in, DeviceSpan v_in,
                        DeviceSpan index_q_in, DeviceSpan index_k_in, DeviceSpan dash_q_norm_w,
                        DeviceSpan dash_k_norm_w, DeviceSpan q_out, DeviceSpan index_q_f32_out,
                        DeviceSpan k4_layer, DeviceSpan v4_layer, DeviceSpan kscale_layer,
                        DeviceSpan vscale_layer, DeviceSpan index_k_layer, DeviceSpan block_table,
                        DeviceSpan rows_meta, std::uint32_t rows, float rms_eps) {
    launch<64>(runtime, KernelId::DashKvFusedInt4, std::uint64_t{rows} * 12, {}, false,
               q_in, k_in, v_in, index_q_in, index_k_in, dash_q_norm_w, dash_k_norm_w, q_out,
               index_q_f32_out, k4_layer, v4_layer, kscale_layer, vscale_layer, index_k_layer,
               block_table, rows_meta, rows, rms_eps);
}

void dash_route_batched_v3(Runtime& runtime, DeviceSpan index_q, DeviceSpan kbar_layer,
                        DeviceSpan block_table, DeviceSpan allow_mask, DeviceSpan rows_meta,
                        DeviceSpan routed_ids, DeviceSpan routed_bias, std::uint32_t rows) {
    launch<128>(runtime, KernelId::DashRouteBatchedV3, rows,
                {}, false, index_q, kbar_layer, block_table, allow_mask, rows_meta, routed_ids, routed_bias, rows);
}

Event kbar_update_blocks_v3(Runtime& runtime, DeviceSpan index_k_layer, DeviceSpan kbar_layer,
                             DeviceSpan head_cls_layer, DeviceSpan block_ids,
                             DeviceSpan block_valid_lens, std::uint32_t block_count,
                              std::span<const Event> wait, bool need_event) {
    if (!block_count) return {};
    return launch<32>(runtime, KernelId::KBarUpdateBlocksV3, block_count, wait, need_event,
                      index_k_layer, kbar_layer, head_cls_layer, block_ids, block_valid_lens, block_count);
}

void page2d_rope_write_kv_int4(Runtime& runtime, DeviceSpan q_in, DeviceSpan k_in, DeviceSpan v_in,
                               DeviceSpan index_k_in, DeviceSpan q_out, DeviceSpan k4_layer,
                               DeviceSpan v4_layer, DeviceSpan kscale_layer, DeviceSpan vscale_layer,
                               DeviceSpan index_k_layer, DeviceSpan block_table, DeviceSpan rows_meta,
                               std::uint32_t rows) {
    launch<64>(runtime, KernelId::Page2dRopeWriteKvInt4, std::uint64_t{rows} * 11,
               {}, false, q_in, k_in, v_in, index_k_in, q_out, k4_layer, v4_layer, kscale_layer,
               vscale_layer, index_k_layer, block_table, rows_meta, rows);
}

Event sam_global_flash_attn_q8(Runtime& runtime, DeviceSpan q, DeviceSpan k, DeviceSpan v,
                            DeviceSpan rh, DeviceSpan rw, DeviceSpan o,
                            std::uint32_t b, std::uint32_t h, std::uint32_t wd,
                            std::span<const Event> wait, bool need_event) {
    constexpr auto id = KernelId::sam_global_flash_attn_q8;
    constexpr auto name = kKernelNames[static_cast<std::size_t>(id)];
    const auto cells = std::uint64_t{h} * wd;
    if (cells > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(std::string{name} + ": H * Wd exceeds uint");
    }
    return launch<32>(runtime, id, product(name, {b, 12, ceil_div(cells, 32)}),
                      wait, need_event, q, k, v, rh, rw, o, b, h, wd);
}

void sr_swa_int4_batched_decode(Runtime& runtime, DeviceSpan q, DeviceSpan k4_layer,
                                DeviceSpan v4_layer, DeviceSpan kscale_layer, DeviceSpan vscale_layer,
                                DeviceSpan block_table, DeviceSpan routed_ids, DeviceSpan routed_bias,
                                DeviceSpan rows_meta, DeviceSpan out, std::uint32_t rows) {
    launch<64>(runtime, KernelId::SrSwaInt4BatchedDecode, std::uint64_t{rows} * 10,
               {}, false, q, k4_layer, v4_layer, kscale_layer, vscale_layer,
               block_table, routed_ids, routed_bias, rows_meta, out, rows);
}

void sr_swa_int4_splitk(Runtime& runtime, DeviceSpan q, DeviceSpan k4_layer, DeviceSpan v4_layer,
                        DeviceSpan kscale_layer, DeviceSpan vscale_layer,
                        DeviceSpan block_table, DeviceSpan routed_ids,
                        DeviceSpan routed_bias, DeviceSpan rows_meta, DeviceSpan scratch,
                        std::uint32_t rows, std::uint32_t splits) {
    if ((splits != 4 && splits != 8) || scratch.byte_offset % alignof(float) != 0 ||
        scratch.byte_size < sr_swa_int8_splitk_scratch_bytes(rows, splits)) {
        throw std::invalid_argument("INT4 attention split-K requires 4 or 8 splits and enough float-aligned scratch");
    }
    launch<64>(runtime, KernelId::SrSwaInt4SplitK, std::uint64_t{rows} * 10 * splits,
               {}, false, q, k4_layer, v4_layer, kscale_layer, vscale_layer, block_table, routed_ids,
               routed_bias, rows_meta, scratch, rows, splits);
}

void vision_resize_x_rgb8(Runtime& runtime, DeviceSpan src, DeviceSpan tap_first, DeviceSpan tap_offsets,
                          DeviceSpan tap_weights, DeviceSpan dst, std::uint32_t src_stride,
                          std::uint32_t height, std::uint32_t dst_width) {
    launch<64>(runtime, KernelId::vision_resize_x_rgb8, ceil_div(std::uint64_t{height} * dst_width, 64),
               {}, false, src, tap_first, tap_offsets, tap_weights, dst, src_stride, height, dst_width);
}

void vision_resize_y_letterbox_norm(Runtime& runtime, DeviceSpan src, DeviceSpan tap_first,
                                    DeviceSpan tap_offsets, DeviceSpan tap_weights, DeviceSpan lut,
                                    DeviceSpan rgb8_out, DeviceSpan fp16_out, std::uint32_t src_width,
                                    std::uint32_t dst_height, std::uint32_t canvas_size,
                                    std::uint32_t left, std::uint32_t top, bool write_rgb8) {
    launch<64>(runtime, KernelId::vision_resize_y_letterbox_norm, ceil_div(std::uint64_t{canvas_size} * canvas_size, 64),
               {}, false, src, tap_first, tap_offsets, tap_weights, lut, rgb8_out, fp16_out, src_width,
               dst_height, canvas_size, left, top, static_cast<std::uint32_t>(write_rgb8));
}

void w2_soa_moe_compact_batched_xmx(Runtime& runtime, DeviceSpan x, DeviceSpan pool_base,
                                DeviceSpan weight_offsets, DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                                DeviceSpan active_experts, DeviceSpan active_count, DeviceSpan y,
                                std::uint32_t rows, std::uint32_t n, std::uint32_t k, std::uint32_t gathered) {
    launch<32>(runtime, KernelId::W2SoaMoeCompactBatchedXmx,
               std::min<std::uint32_t>(64u, 6u * rows) * ceil_div(n, 8), {}, false,
               x, pool_base, weight_offsets, bucket_offsets, bucket_src, active_experts,
               active_count, y, rows, n, k, gathered);
}

void w2_soa_moe_compact_gateup_swiglu(Runtime& runtime, DeviceSpan x, DeviceSpan pool_base,
                                 DeviceSpan gate_offsets, DeviceSpan up_offsets, DeviceSpan bucket_offsets,
                                 DeviceSpan bucket_src, DeviceSpan active_experts, DeviceSpan active_count,
                                 DeviceSpan y, std::uint32_t rows, std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W2SoaMoeCompactGateupSwiglu,
               std::min<std::uint32_t>(64u, 6u * rows) * ceil_div(n, 8), {}, false,
               x, pool_base, gate_offsets, up_offsets, bucket_offsets, bucket_src, active_experts,
               active_count, y, rows, n, k);
}

void w2a8_soa_moe_compact_batched_xmx(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan pool_base,
                                  DeviceSpan weight_offsets, DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                                  DeviceSpan active_experts, DeviceSpan active_count, DeviceSpan y,
                                  std::uint32_t rows, std::uint32_t n, std::uint32_t k, std::uint32_t gathered) {
    launch<32>(runtime, KernelId::W2A8SoaMoeCompactBatchedXmx,
               std::min<std::uint32_t>(64u, 6u * rows) * ceil_div(n, 8), {}, false,
               a8, a_scale, pool_base, weight_offsets, bucket_offsets, bucket_src,
               active_experts, active_count, y, rows, n, k, gathered);
}

void w2a8_soa_moe_compact_gateup_swiglu(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale,
                                   DeviceSpan pool_base, DeviceSpan gate_offsets, DeviceSpan up_offsets,
                                   DeviceSpan bucket_offsets, DeviceSpan bucket_src, DeviceSpan active_experts,
                                   DeviceSpan active_count, DeviceSpan y, std::uint32_t rows,
                                   std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W2A8SoaMoeCompactGateupSwiglu,
               std::min<std::uint32_t>(64u, 6u * rows) * ceil_div(n, 8), {}, false,
               a8, a_scale, pool_base, gate_offsets, up_offsets, bucket_offsets, bucket_src,
               active_experts, active_count, y, rows, n, k);
}

void w4_soa_batched_lm_head_argmax(Runtime& runtime, DeviceSpan x, DeviceSpan w, DeviceSpan out_ids,
                               std::uint32_t rows, std::uint32_t vocab, std::uint32_t k,
                               DeviceSpan scratch_scores, DeviceSpan scratch_ids) {
    const auto groups_n = static_cast<std::uint32_t>(ceil_div(vocab, 64));
    launch<64>(runtime, KernelId::W4SoaBatchedLmHeadArgmax, ceil_div(rows, 16) * groups_n,
               {}, false, x, w, scratch_scores, scratch_ids, rows, vocab, k);
    reduce_lm_head_pairs(runtime, scratch_scores, scratch_ids, out_ids, rows, groups_n);
}

void w4_soa_batched_xmx(Runtime& runtime, DeviceSpan x, DeviceSpan w, DeviceSpan y,
                    std::uint32_t rows, std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4SoaBatchedXmx, ceil_div(rows, 16) * ceil_div(n, 8),
               {}, false, x, w, y, rows, n, k);
}

void w4_soa_batched_xmx_add(Runtime& runtime, DeviceSpan x, DeviceSpan w, DeviceSpan y_inout, std::uint32_t rows,
                        std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4SoaBatchedXmxAdd, ceil_div(rows, 16) * ceil_div(n, 8),
               {}, false, x, w, y_inout, rows, n, k);
}

void w4_soa_fused_gateup_swiglu_batched(Runtime& runtime, DeviceSpan x, DeviceSpan wg, DeviceSpan wu, DeviceSpan y,
                                    std::uint32_t rows, std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4SoaFusedGateupSwigluBatched, ceil_div(rows, 16) * ceil_div(n, 8),
               {}, false, x, wg, wu, y, rows, n, k);
}

void w4_soa_fused_qkv_dash_batched(Runtime& runtime, DeviceSpan x, DeviceSpan wq, DeviceSpan wk, DeviceSpan wv,
                               DeviceSpan wdq, DeviceSpan wdk, DeviceSpan q,
                               DeviceSpan k_out, DeviceSpan v, DeviceSpan index_q_f32,
                               DeviceSpan index_k_f16, std::uint32_t rows, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4SoaFusedQkvDashBatched, ceil_div(rows, 16) * 512,
               {}, false, x, wq, wk, wv, wdq, wdk, q, k_out, v, index_q_f32, index_k_f16, rows, k);
}

Event w4_soa_gemm_bias_f16(Runtime& runtime, DeviceSpan a, DeviceSpan w, DeviceSpan bias, DeviceSpan y,
                        std::uint32_t m, std::uint32_t n, std::uint32_t k,
                        std::span<const Event> wait, bool need_event) {
    return launch<64>(runtime, KernelId::w4_soa_gemm_bias_f16, ceil_div(m, 16) * ceil_div(n, 32),
                      wait, need_event, a, w, bias, y, m, n, k);
}

Event w4_soa_gemm_f16(Runtime& runtime, DeviceSpan a, DeviceSpan w, DeviceSpan y,
                        std::uint32_t m, std::uint32_t n, std::uint32_t k,
                        std::span<const Event> wait, bool need_event) {
    return launch<64>(runtime, KernelId::w4_soa_gemm_f16, ceil_div(m, 16) * ceil_div(n, 32),
                      wait, need_event, a, w, y, m, n, k);
}

void w4_soa_moe_compact_batched_xmx(Runtime& runtime, DeviceSpan x, DeviceSpan pool_base,
                                DeviceSpan weight_offsets, DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                                DeviceSpan active_experts, DeviceSpan active_count, DeviceSpan y,
                                std::uint32_t rows, std::uint32_t n, std::uint32_t k, std::uint32_t gathered) {
    launch<32>(runtime, KernelId::W4SoaMoeCompactBatchedXmx,
               std::min<std::uint32_t>(64u, 6u * rows) * ceil_div(n, 8), {}, false,
               x, pool_base, weight_offsets, bucket_offsets, bucket_src, active_experts,
               active_count, y, rows, n, k, gathered);
}

void w4_soa_moe_compact_gateup_swiglu(Runtime& runtime, DeviceSpan x, DeviceSpan pool_base,
                                 DeviceSpan gate_offsets, DeviceSpan up_offsets, DeviceSpan bucket_offsets,
                                 DeviceSpan bucket_src, DeviceSpan active_experts, DeviceSpan active_count,
                                 DeviceSpan y, std::uint32_t rows, std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4SoaMoeCompactGateupSwiglu,
               std::min<std::uint32_t>(64u, 6u * rows) * ceil_div(n, 8), {}, false,
               x, pool_base, gate_offsets, up_offsets, bucket_offsets, bucket_src, active_experts,
               active_count, y, rows, n, k);
}

void w4a8_batched_xmx_add_wide(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w,
                          DeviceSpan y_inout, std::uint32_t rows, std::uint32_t n,
                          std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8BatchedXmxAddWide, ceil_div(rows, 8) * ceil_div(n, 32),
               {}, false, a8, a_scale, w, y_inout, rows, n, k);
}

void w4a8_batched_xmx_wide(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w, DeviceSpan y,
                      std::uint32_t rows, std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8BatchedXmxWide, ceil_div(rows, 8) * ceil_div(n, 32),
               {}, false, a8, a_scale, w, y, rows, n, k);
}

void w4a8_fused_gateup_swiglu_wide(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan wg,
                                      DeviceSpan wu, DeviceSpan y, std::uint32_t rows,
                                      std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8FusedGateupSwigluWide, ceil_div(rows, 8) * ceil_div(n, 32),
               {}, false, a8, a_scale, wg, wu, y, rows, n, k);
}

void w4a8_soa_batched_lm_head_argmax(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w,
                                 DeviceSpan out_ids, std::uint32_t rows, std::uint32_t vocab,
                                 std::uint32_t k, DeviceSpan scratch_scores, DeviceSpan scratch_ids) {
    const auto groups_n = static_cast<std::uint32_t>(ceil_div(vocab, 64));
    launch<64>(runtime, KernelId::W4A8SoaBatchedLmHeadArgmax, ceil_div(rows, 16) * groups_n,
               {}, false, a8, a_scale, w, scratch_scores, scratch_ids, rows, vocab, k);
    reduce_lm_head_pairs(runtime, scratch_scores, scratch_ids, out_ids, rows, groups_n);
}

void w4a8_soa_batched_xmx(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w, DeviceSpan y,
                      std::uint32_t rows, std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8SoaBatchedXmx, ceil_div(rows, 16) * ceil_div(n, 8),
               {}, false, a8, a_scale, w, y, rows, n, k);
}

void w4a8_soa_batched_xmx_add(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w,
                          DeviceSpan y_inout, std::uint32_t rows, std::uint32_t n,
                          std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8SoaBatchedXmxAdd, ceil_div(rows, 16) * ceil_div(n, 8),
               {}, false, a8, a_scale, w, y_inout, rows, n, k);
}

void w4a8_soa_batched_xmx_add_wide(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w,
                          DeviceSpan y_inout, std::uint32_t rows, std::uint32_t n,
                          std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8SoaBatchedXmxAddWide, ceil_div(rows, 8) * ceil_div(n, 32),
               {}, false, a8, a_scale, w, y_inout, rows, n, k);
}

void w4a8_soa_batched_xmx_wide(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w, DeviceSpan y,
                      std::uint32_t rows, std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8SoaBatchedXmxWide, ceil_div(rows, 8) * ceil_div(n, 32),
               {}, false, a8, a_scale, w, y, rows, n, k);
}

void w4a8_soa_fused_gateup_swiglu_batched(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan wg,
                                      DeviceSpan wu, DeviceSpan y, std::uint32_t rows,
                                      std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8SoaFusedGateupSwigluBatched, ceil_div(rows, 16) * ceil_div(n, 8),
               {}, false, a8, a_scale, wg, wu, y, rows, n, k);
}

void w4a8_soa_fused_gateup_swiglu_wide(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan wg,
                                      DeviceSpan wu, DeviceSpan y, std::uint32_t rows,
                                      std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8SoaFusedGateupSwigluWide, ceil_div(rows, 8) * ceil_div(n, 32),
               {}, false, a8, a_scale, wg, wu, y, rows, n, k);
}

void w4a8_soa_fused_qkv_dash_batched(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan x_f16,
                                 DeviceSpan wq, DeviceSpan wk, DeviceSpan wv, DeviceSpan wdq,
                                 DeviceSpan wdk, DeviceSpan q, DeviceSpan k_out,
                                 DeviceSpan v, DeviceSpan index_q_f32,
                                 DeviceSpan index_k_f16, std::uint32_t rows, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8SoaFusedQkvDashBatched, ceil_div(rows, 16) * 512,
               {}, false, a8, a_scale, x_f16, wq, wk, wv, wdq, wdk, q, k_out, v, index_q_f32, index_k_f16,
               rows, k);
}

void w4a8_soa_moe_compact_batched_xmx(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan pool_base,
                                  DeviceSpan weight_offsets, DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                                  DeviceSpan active_experts, DeviceSpan active_count, DeviceSpan y,
                                  std::uint32_t rows, std::uint32_t n, std::uint32_t k, std::uint32_t gathered) {
    launch<32>(runtime, KernelId::W4A8SoaMoeCompactBatchedXmx,
               std::min<std::uint32_t>(64u, 6u * rows) * ceil_div(n, 8), {}, false,
               a8, a_scale, pool_base, weight_offsets, bucket_offsets, bucket_src,
               active_experts, active_count, y, rows, n, k, gathered);
}

void w4a8_soa_moe_compact_gateup_swiglu(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale,
                                   DeviceSpan pool_base, DeviceSpan gate_offsets, DeviceSpan up_offsets,
                                   DeviceSpan bucket_offsets, DeviceSpan bucket_src, DeviceSpan active_experts,
                                   DeviceSpan active_count, DeviceSpan y, std::uint32_t rows,
                                   std::uint32_t n, std::uint32_t k) {
    launch<32>(runtime, KernelId::W4A8SoaMoeCompactGateupSwiglu,
               std::min<std::uint32_t>(64u, 6u * rows) * ceil_div(n, 8), {}, false,
               a8, a_scale, pool_base, gate_offsets, up_offsets, bucket_offsets, bucket_src,
               active_experts, active_count, y, rows, n, k);
}

}
