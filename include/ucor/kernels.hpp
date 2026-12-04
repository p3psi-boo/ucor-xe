#pragma once

#include "ucor/ocl_runtime.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ucor {

struct alignas(16) BatchRowMeta {
    std::uint32_t slot;
    std::uint32_t qpos;
    std::uint32_t rope_tok;
    std::uint32_t rope_page;
};

static_assert(sizeof(BatchRowMeta) == 16 && alignof(BatchRowMeta) == 16 &&
              offsetof(BatchRowMeta, slot) == 0 && offsetof(BatchRowMeta, qpos) == 4 &&
              offsetof(BatchRowMeta, rope_tok) == 8 && offsetof(BatchRowMeta, rope_page) == 12);

namespace kernels {

Event xmx_gemm_f16(Runtime& runtime, DeviceSpan a, DeviceSpan w, DeviceSpan y,
                   std::uint32_t m, std::uint32_t n, std::uint32_t k,
                   std::span<const Event> wait = {}, bool need_event = true);

Event xmx_gemm_bias_f16(Runtime& runtime, DeviceSpan a, DeviceSpan w, DeviceSpan bias, DeviceSpan y,
                        std::uint32_t m, std::uint32_t n, std::uint32_t k,
                        std::span<const Event> wait = {}, bool need_event = true);

Event w4_moe_decode_gemv(Runtime& runtime, DeviceSpan a, DeviceSpan pool, DeviceSpan weight_off,
                        DeviceSpan expert, DeviceSpan input_row, DeviceSpan y,
                        std::uint32_t jobs, std::uint32_t n, std::uint32_t k,
                        std::span<const Event> wait = {}, bool need_event = true);

Event sam_global_flash_attn(Runtime& runtime, DeviceSpan q, DeviceSpan k, DeviceSpan v,
                            DeviceSpan rh, DeviceSpan rw, DeviceSpan o,
                            std::uint32_t b, std::uint32_t h, std::uint32_t wd,
                            std::span<const Event> wait = {}, bool need_event = true);

Event clip_flash_attn(Runtime& runtime, DeviceSpan q, DeviceSpan k, DeviceSpan v, DeviceSpan o,
                      std::uint32_t b, std::uint32_t s, std::span<const Event> wait = {}, bool need_event = true);

Event norm_rows(Runtime& runtime, DeviceSpan x, DeviceSpan w, DeviceSpan b, DeviceSpan y,
                std::uint32_t rows, std::uint32_t d, std::uint32_t mode, float eps,
                std::span<const Event> wait = {}, bool need_event = true);

Event page2d_rope(Runtime& runtime, DeviceSpan x, DeviceSpan tok, DeviceSpan page, DeviceSpan y,
                  std::uint32_t t, std::uint32_t heads, std::span<const Event> wait = {}, bool need_event = true);

Event dash_kbar_update(Runtime& runtime, DeviceSpan index_k, DeviceSpan head_cls,
                       DeviceSpan physical_block, DeviceSpan valid_len, DeviceSpan kbar,
                       std::uint32_t count, std::span<const Event> wait = {}, bool need_event = true);

Event dash_route_top12(Runtime& runtime, DeviceSpan index_q, DeviceSpan kbar, DeviceSpan block_map,
                       DeviceSpan allow_bits, DeviceSpan qpos, DeviceSpan ids, DeviceSpan bias,
                       std::uint32_t t, std::uint32_t blocks, std::span<const Event> wait = {}, bool need_event = true);

Event sr_swa_sparse_attn(Runtime& runtime, DeviceSpan q, DeviceSpan k, DeviceSpan v,
                         DeviceSpan block_map, DeviceSpan ids, DeviceSpan bias, DeviceSpan qpos,
                         DeviceSpan o, std::uint32_t t, std::uint32_t seq_len,
                         std::span<const Event> wait = {}, bool need_event = true);

inline constexpr std::uint32_t kSrSwaDecodeSplits = 16;
inline constexpr std::uint64_t kSrSwaDecodeScratchBytes = 10 * kSrSwaDecodeSplits * (128 + 2) * sizeof(float);

Event sr_swa_decode(Runtime& runtime, DeviceSpan q, DeviceSpan k, DeviceSpan v, DeviceSpan block_map,
                    DeviceSpan ids, DeviceSpan bias, DeviceSpan qpos, DeviceSpan scratch, DeviceSpan o,
                    std::uint32_t seq_len, std::span<const Event> wait = {}, bool need_event = true);

Event ccs_copy_splice_kv(Runtime& runtime, DeviceSpan src, DeviceSpan dst, DeviceSpan src_slot,
                         DeviceSpan dst_slot, std::uint32_t count, std::uint32_t row_bytes,
                         std::span<const Event> wait = {}, bool need_event = true);

void w4_batched_xmx(Runtime& runtime, DeviceSpan x, DeviceSpan w, DeviceSpan y,
                    std::uint32_t rows, std::uint32_t n, std::uint32_t k);

void w4_batched_lm_head_argmax(Runtime& runtime, DeviceSpan x, DeviceSpan w, DeviceSpan out_ids,
                               std::uint32_t rows, std::uint32_t vocab, std::uint32_t k,
                               DeviceSpan scratch_scores, DeviceSpan scratch_ids);

void w4_moe_batched_xmx(Runtime& runtime, DeviceSpan x, DeviceSpan pool_base,
                        DeviceSpan weight_offsets, DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                        DeviceSpan y, std::uint32_t rows, std::uint32_t n, std::uint32_t k,
                        std::uint32_t gathered);

void moe_router_topk_batched(Runtime& runtime, DeviceSpan gate_logits, DeviceSpan topk_ids,
                             DeviceSpan topk_weights, std::uint32_t rows);

void moe_bucket_top6_batched(Runtime& runtime, DeviceSpan topk_ids, DeviceSpan bucket_offsets,
                              DeviceSpan bucket_src, DeviceSpan slot_remap, std::uint32_t rows);

void moe_swiglu_batched(Runtime& runtime, DeviceSpan gate, DeviceSpan up, DeviceSpan out,
                        std::uint32_t gathered, std::uint32_t dim);

void moe_merge_add_residual_batched(Runtime& runtime, DeviceSpan routed, DeviceSpan shared,
                                    DeviceSpan slot_remap, DeviceSpan topk_weights,
                                    DeviceSpan residual_in_out, std::uint32_t rows, std::uint32_t dim);

void rms_norm_batched(Runtime& runtime, DeviceSpan x, DeviceSpan weight, DeviceSpan y,
                      std::uint32_t rows, std::uint32_t dim, float eps);

void add_residual_batched(Runtime& runtime, DeviceSpan dst, DeviceSpan src,
                          std::uint32_t rows, std::uint32_t dim);

void shared_swiglu_batched(Runtime& runtime, DeviceSpan gate, DeviceSpan up, DeviceSpan out,
                           std::uint32_t rows, std::uint32_t dim);

void page2d_rope_write_kv_int8(Runtime& runtime, DeviceSpan q_in, DeviceSpan k_in, DeviceSpan v_in,
                               DeviceSpan index_k_in, DeviceSpan q_out, DeviceSpan k8_layer,
                               DeviceSpan v8_layer, DeviceSpan kscale_layer, DeviceSpan vscale_layer,
                               DeviceSpan index_k_layer, DeviceSpan block_table, DeviceSpan rows_meta,
                               std::uint32_t rows);

Event kbar_update_blocks_int8(Runtime& runtime, DeviceSpan index_k_layer, DeviceSpan kbar_layer,
                             DeviceSpan head_cls_layer, DeviceSpan block_ids,
                             DeviceSpan block_valid_lens, std::uint32_t block_count,
                              std::span<const Event> wait = {}, bool need_event = false);

void dash_route_batched(Runtime& runtime, DeviceSpan index_q, DeviceSpan kbar_layer,
                        DeviceSpan block_table, DeviceSpan allow_mask, DeviceSpan rows_meta,
                        DeviceSpan routed_ids, DeviceSpan routed_bias, std::uint32_t rows);

void sr_swa_int8_batched_decode(Runtime& runtime, DeviceSpan q, DeviceSpan k8_layer,
                                DeviceSpan v8_layer, DeviceSpan kscale_layer, DeviceSpan vscale_layer,
                                DeviceSpan block_table, DeviceSpan routed_ids, DeviceSpan routed_bias,
                                DeviceSpan rows_meta, DeviceSpan out, std::uint32_t rows);

void copy_splice_int8_kv(Runtime& runtime, DeviceSpan k8_layer, DeviceSpan v8_layer,
                         DeviceSpan kscale_layer, DeviceSpan vscale_layer, DeviceSpan index_k_layer,
                         DeviceSpan src_table, DeviceSpan dst_table, std::uint32_t src_slot,
                         std::uint32_t dst_slot, std::uint32_t src_start, std::uint32_t dst_start,
                         std::uint32_t count);

void quantize_rows_i8(Runtime& runtime, DeviceSpan x, DeviceSpan a8, DeviceSpan a_scale,
                      std::uint32_t rows, std::uint32_t k);

void w4a8_batched_xmx(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w, DeviceSpan y,
                      std::uint32_t rows, std::uint32_t n, std::uint32_t k);

void w4a8_batched_lm_head_argmax(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w,
                                 DeviceSpan out_ids, std::uint32_t rows, std::uint32_t vocab,
                                 std::uint32_t k, DeviceSpan scratch_scores, DeviceSpan scratch_ids);

void w4a8_moe_batched_xmx(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan pool_base,
                          DeviceSpan weight_offsets, DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                          DeviceSpan y, std::uint32_t rows, std::uint32_t n, std::uint32_t k,
                          std::uint32_t gathered);

inline constexpr std::uint64_t sr_swa_int8_splitk_scratch_bytes(std::uint32_t rows,
                                                             std::uint32_t splits) noexcept {
    return std::uint64_t{rows} * 10 * splits * (128 + 2) * sizeof(float);
}

void w4_batched_xmx_add(Runtime& runtime, DeviceSpan x, DeviceSpan w, DeviceSpan y_inout, std::uint32_t rows,
                        std::uint32_t n, std::uint32_t k);

void w4_fused_qkv_dash_batched(Runtime& runtime, DeviceSpan x, DeviceSpan wq, DeviceSpan wk, DeviceSpan wv,
                               DeviceSpan wdq, DeviceSpan wdk, DeviceSpan q,
                               DeviceSpan k_out, DeviceSpan v, DeviceSpan index_q_f32,
                               DeviceSpan index_k_f16, std::uint32_t rows, std::uint32_t k);

void w4_fused_gateup_swiglu_batched(Runtime& runtime, DeviceSpan x, DeviceSpan wg, DeviceSpan wu, DeviceSpan y,
                                    std::uint32_t rows, std::uint32_t n, std::uint32_t k);

void w4_moe_fused_gateup_swiglu(Runtime& runtime, DeviceSpan x, DeviceSpan pool_base, DeviceSpan gate_offsets,
                                DeviceSpan up_offsets, DeviceSpan bucket_offsets,
                                DeviceSpan bucket_src, DeviceSpan y, std::uint32_t rows,
                                std::uint32_t n, std::uint32_t k);

void w4a8_batched_xmx_add(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w,
                          DeviceSpan y_inout, std::uint32_t rows, std::uint32_t n,
                          std::uint32_t k);

void w4a8_fused_qkv_dash_batched(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan x_f16,
                                 DeviceSpan wq, DeviceSpan wk, DeviceSpan wv, DeviceSpan wdq,
                                 DeviceSpan wdk, DeviceSpan q, DeviceSpan k_out,
                                 DeviceSpan v, DeviceSpan index_q_f32,
                                 DeviceSpan index_k_f16, std::uint32_t rows, std::uint32_t k);

void w4a8_fused_gateup_swiglu_batched(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan wg,
                                      DeviceSpan wu, DeviceSpan y, std::uint32_t rows,
                                      std::uint32_t n, std::uint32_t k);

void w4a8_moe_fused_gateup_swiglu(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan pool_base,
                                  DeviceSpan gate_offsets, DeviceSpan up_offsets,
                                  DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                                  DeviceSpan y, std::uint32_t rows, std::uint32_t n,
                                  std::uint32_t k);

void rms_norm_quantize_i8_batched(Runtime& runtime, DeviceSpan x, DeviceSpan weight, DeviceSpan y_f16,
                                  DeviceSpan y_i8, DeviceSpan y_scale, std::uint32_t rows,
                                  std::uint32_t dim, float eps);

void sr_swa_int8_splitk(Runtime& runtime, DeviceSpan q, DeviceSpan k8_layer, DeviceSpan v8_layer,
                        DeviceSpan kscale_layer, DeviceSpan vscale_layer,
                        DeviceSpan block_table, DeviceSpan routed_ids,
                        DeviceSpan routed_bias, DeviceSpan rows_meta, DeviceSpan scratch,
                        std::uint32_t rows, std::uint32_t splits);

void sr_swa_int8_reduce(Runtime& runtime, DeviceSpan scratch, DeviceSpan out, std::uint32_t rows,
                        std::uint32_t splits);

void dash_kv_fused_int8(Runtime& runtime, DeviceSpan q_in, DeviceSpan k_in, DeviceSpan v_in,
                        DeviceSpan index_q_in, DeviceSpan index_k_in, DeviceSpan dash_q_norm_w,
                        DeviceSpan dash_k_norm_w, DeviceSpan q_out, DeviceSpan index_q_f32_out,
                        DeviceSpan k8_layer, DeviceSpan v8_layer, DeviceSpan kscale_layer,
                        DeviceSpan vscale_layer, DeviceSpan index_k_layer, DeviceSpan block_table,
                        DeviceSpan rows_meta, std::uint32_t rows, float rms_eps);

void moe_bucket_compact_batched(Runtime& runtime, DeviceSpan topk_ids, DeviceSpan bucket_offsets,
                                DeviceSpan bucket_src, DeviceSpan slot_remap, DeviceSpan active_experts,
                                DeviceSpan active_count, std::uint32_t rows);

void w4_moe_compact_gateup_swiglu(Runtime& runtime, DeviceSpan x, DeviceSpan pool_base,
                                 DeviceSpan gate_offsets, DeviceSpan up_offsets, DeviceSpan bucket_offsets,
                                 DeviceSpan bucket_src, DeviceSpan active_experts, DeviceSpan active_count,
                                 DeviceSpan y, std::uint32_t rows, std::uint32_t n, std::uint32_t k);

void w4_moe_compact_batched_xmx(Runtime& runtime, DeviceSpan x, DeviceSpan pool_base,
                                DeviceSpan weight_offsets, DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                                DeviceSpan active_experts, DeviceSpan active_count, DeviceSpan y,
                                std::uint32_t rows, std::uint32_t n, std::uint32_t k, std::uint32_t gathered);

void w4a8_moe_compact_gateup_swiglu(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale,
                                   DeviceSpan pool_base, DeviceSpan gate_offsets, DeviceSpan up_offsets,
                                   DeviceSpan bucket_offsets, DeviceSpan bucket_src, DeviceSpan active_experts,
                                   DeviceSpan active_count, DeviceSpan y, std::uint32_t rows,
                                   std::uint32_t n, std::uint32_t k);

void w4a8_moe_compact_batched_xmx(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan pool_base,
                                  DeviceSpan weight_offsets, DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                                  DeviceSpan active_experts, DeviceSpan active_count, DeviceSpan y,
                                  std::uint32_t rows, std::uint32_t n, std::uint32_t k, std::uint32_t gathered);

void quantize_dual_rows_i8(Runtime& runtime, DeviceSpan x_a, DeviceSpan a8_a, DeviceSpan scale_a,
                          std::uint32_t rows_a, std::uint32_t k_a, DeviceSpan x_b, DeviceSpan a8_b,
                          DeviceSpan scale_b, std::uint32_t rows_b, std::uint32_t k_b);

Event clip_flash_attn_q8(Runtime& runtime, DeviceSpan q, DeviceSpan k, DeviceSpan v, DeviceSpan o,
                      std::uint32_t b, std::uint32_t s, std::span<const Event> wait = {}, bool need_event = true);

void copy_splice_int4_kv(Runtime& runtime, DeviceSpan k4_layer, DeviceSpan v4_layer,
                         DeviceSpan kscale_layer, DeviceSpan vscale_layer, DeviceSpan index_k_layer,
                         DeviceSpan src_table, DeviceSpan dst_table, std::uint32_t src_slot,
                         std::uint32_t dst_slot, std::uint32_t src_start, std::uint32_t dst_start,
                         std::uint32_t count);

void dash_kv_fused_int4(Runtime& runtime, DeviceSpan q_in, DeviceSpan k_in, DeviceSpan v_in,
                        DeviceSpan index_q_in, DeviceSpan index_k_in, DeviceSpan dash_q_norm_w,
                        DeviceSpan dash_k_norm_w, DeviceSpan q_out, DeviceSpan index_q_f32_out,
                        DeviceSpan k4_layer, DeviceSpan v4_layer, DeviceSpan kscale_layer,
                        DeviceSpan vscale_layer, DeviceSpan index_k_layer, DeviceSpan block_table,
                        DeviceSpan rows_meta, std::uint32_t rows, float rms_eps);

void dash_route_batched_v3(Runtime& runtime, DeviceSpan index_q, DeviceSpan kbar_layer,
                        DeviceSpan block_table, DeviceSpan allow_mask, DeviceSpan rows_meta,
                        DeviceSpan routed_ids, DeviceSpan routed_bias, std::uint32_t rows);

Event kbar_update_blocks_v3(Runtime& runtime, DeviceSpan index_k_layer, DeviceSpan kbar_layer,
                             DeviceSpan head_cls_layer, DeviceSpan block_ids,
                             DeviceSpan block_valid_lens, std::uint32_t block_count,
                              std::span<const Event> wait = {}, bool need_event = false);

void page2d_rope_write_kv_int4(Runtime& runtime, DeviceSpan q_in, DeviceSpan k_in, DeviceSpan v_in,
                               DeviceSpan index_k_in, DeviceSpan q_out, DeviceSpan k4_layer,
                               DeviceSpan v4_layer, DeviceSpan kscale_layer, DeviceSpan vscale_layer,
                               DeviceSpan index_k_layer, DeviceSpan block_table, DeviceSpan rows_meta,
                               std::uint32_t rows);

Event sam_global_flash_attn_q8(Runtime& runtime, DeviceSpan q, DeviceSpan k, DeviceSpan v,
                            DeviceSpan rh, DeviceSpan rw, DeviceSpan o,
                            std::uint32_t b, std::uint32_t h, std::uint32_t wd,
                            std::span<const Event> wait = {}, bool need_event = true);

void sr_swa_int4_batched_decode(Runtime& runtime, DeviceSpan q, DeviceSpan k4_layer,
                                DeviceSpan v4_layer, DeviceSpan kscale_layer, DeviceSpan vscale_layer,
                                DeviceSpan block_table, DeviceSpan routed_ids, DeviceSpan routed_bias,
                                DeviceSpan rows_meta, DeviceSpan out, std::uint32_t rows);

void sr_swa_int4_splitk(Runtime& runtime, DeviceSpan q, DeviceSpan k4_layer, DeviceSpan v4_layer,
                        DeviceSpan kscale_layer, DeviceSpan vscale_layer,
                        DeviceSpan block_table, DeviceSpan routed_ids,
                        DeviceSpan routed_bias, DeviceSpan rows_meta, DeviceSpan scratch,
                        std::uint32_t rows, std::uint32_t splits);

void vision_resize_x_rgb8(Runtime& runtime, DeviceSpan src, DeviceSpan tap_first, DeviceSpan tap_offsets,
                          DeviceSpan tap_weights, DeviceSpan dst, std::uint32_t src_stride,
                          std::uint32_t height, std::uint32_t dst_width);

void vision_resize_y_letterbox_norm(Runtime& runtime, DeviceSpan src, DeviceSpan tap_first,
                                    DeviceSpan tap_offsets, DeviceSpan tap_weights, DeviceSpan lut,
                                    DeviceSpan rgb8_out, DeviceSpan fp16_out, std::uint32_t src_width,
                                    std::uint32_t dst_height, std::uint32_t canvas_size,
                                    std::uint32_t left, std::uint32_t top, bool write_rgb8);

void w2_soa_moe_compact_batched_xmx(Runtime& runtime, DeviceSpan x, DeviceSpan pool_base,
                                DeviceSpan weight_offsets, DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                                DeviceSpan active_experts, DeviceSpan active_count, DeviceSpan y,
                                std::uint32_t rows, std::uint32_t n, std::uint32_t k, std::uint32_t gathered);

void w2_soa_moe_compact_gateup_swiglu(Runtime& runtime, DeviceSpan x, DeviceSpan pool_base,
                                 DeviceSpan gate_offsets, DeviceSpan up_offsets, DeviceSpan bucket_offsets,
                                 DeviceSpan bucket_src, DeviceSpan active_experts, DeviceSpan active_count,
                                 DeviceSpan y, std::uint32_t rows, std::uint32_t n, std::uint32_t k);

void w2a8_soa_moe_compact_batched_xmx(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan pool_base,
                                  DeviceSpan weight_offsets, DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                                  DeviceSpan active_experts, DeviceSpan active_count, DeviceSpan y,
                                  std::uint32_t rows, std::uint32_t n, std::uint32_t k, std::uint32_t gathered);

void w2a8_soa_moe_compact_gateup_swiglu(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale,
                                   DeviceSpan pool_base, DeviceSpan gate_offsets, DeviceSpan up_offsets,
                                   DeviceSpan bucket_offsets, DeviceSpan bucket_src, DeviceSpan active_experts,
                                   DeviceSpan active_count, DeviceSpan y, std::uint32_t rows,
                                   std::uint32_t n, std::uint32_t k);

void w4_soa_batched_lm_head_argmax(Runtime& runtime, DeviceSpan x, DeviceSpan w, DeviceSpan out_ids,
                               std::uint32_t rows, std::uint32_t vocab, std::uint32_t k,
                               DeviceSpan scratch_scores, DeviceSpan scratch_ids);

void w4_soa_batched_xmx(Runtime& runtime, DeviceSpan x, DeviceSpan w, DeviceSpan y,
                    std::uint32_t rows, std::uint32_t n, std::uint32_t k);

void w4_soa_batched_xmx_add(Runtime& runtime, DeviceSpan x, DeviceSpan w, DeviceSpan y_inout, std::uint32_t rows,
                        std::uint32_t n, std::uint32_t k);

void w4_soa_fused_gateup_swiglu_batched(Runtime& runtime, DeviceSpan x, DeviceSpan wg, DeviceSpan wu, DeviceSpan y,
                                    std::uint32_t rows, std::uint32_t n, std::uint32_t k);

void w4_soa_fused_qkv_dash_batched(Runtime& runtime, DeviceSpan x, DeviceSpan wq, DeviceSpan wk, DeviceSpan wv,
                               DeviceSpan wdq, DeviceSpan wdk, DeviceSpan q,
                               DeviceSpan k_out, DeviceSpan v, DeviceSpan index_q_f32,
                               DeviceSpan index_k_f16, std::uint32_t rows, std::uint32_t k);

Event w4_soa_gemm_bias_f16(Runtime& runtime, DeviceSpan a, DeviceSpan w, DeviceSpan bias, DeviceSpan y,
                        std::uint32_t m, std::uint32_t n, std::uint32_t k,
                        std::span<const Event> wait = {}, bool need_event = true);

Event w4_soa_gemm_f16(Runtime& runtime, DeviceSpan a, DeviceSpan w, DeviceSpan y,
                        std::uint32_t m, std::uint32_t n, std::uint32_t k,
                        std::span<const Event> wait = {}, bool need_event = true);

void w4_soa_moe_compact_batched_xmx(Runtime& runtime, DeviceSpan x, DeviceSpan pool_base,
                                DeviceSpan weight_offsets, DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                                DeviceSpan active_experts, DeviceSpan active_count, DeviceSpan y,
                                std::uint32_t rows, std::uint32_t n, std::uint32_t k, std::uint32_t gathered);

void w4_soa_moe_compact_gateup_swiglu(Runtime& runtime, DeviceSpan x, DeviceSpan pool_base,
                                 DeviceSpan gate_offsets, DeviceSpan up_offsets, DeviceSpan bucket_offsets,
                                 DeviceSpan bucket_src, DeviceSpan active_experts, DeviceSpan active_count,
                                 DeviceSpan y, std::uint32_t rows, std::uint32_t n, std::uint32_t k);

void w4a8_batched_xmx_add_wide(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w,
                          DeviceSpan y_inout, std::uint32_t rows, std::uint32_t n,
                          std::uint32_t k);

void w4a8_batched_xmx_wide(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w, DeviceSpan y,
                      std::uint32_t rows, std::uint32_t n, std::uint32_t k);

void w4a8_fused_gateup_swiglu_wide(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan wg,
                                      DeviceSpan wu, DeviceSpan y, std::uint32_t rows,
                                      std::uint32_t n, std::uint32_t k);

void w4a8_soa_batched_lm_head_argmax(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w,
                                 DeviceSpan out_ids, std::uint32_t rows, std::uint32_t vocab,
                                 std::uint32_t k, DeviceSpan scratch_scores, DeviceSpan scratch_ids);

void w4a8_soa_batched_xmx(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w, DeviceSpan y,
                      std::uint32_t rows, std::uint32_t n, std::uint32_t k);

void w4a8_soa_batched_xmx_add(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w,
                          DeviceSpan y_inout, std::uint32_t rows, std::uint32_t n,
                          std::uint32_t k);

void w4a8_soa_batched_xmx_add_wide(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w,
                          DeviceSpan y_inout, std::uint32_t rows, std::uint32_t n,
                          std::uint32_t k);

void w4a8_soa_batched_xmx_wide(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan w, DeviceSpan y,
                      std::uint32_t rows, std::uint32_t n, std::uint32_t k);

void w4a8_soa_fused_gateup_swiglu_batched(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan wg,
                                      DeviceSpan wu, DeviceSpan y, std::uint32_t rows,
                                      std::uint32_t n, std::uint32_t k);

void w4a8_soa_fused_gateup_swiglu_wide(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan wg,
                                      DeviceSpan wu, DeviceSpan y, std::uint32_t rows,
                                      std::uint32_t n, std::uint32_t k);

void w4a8_soa_fused_qkv_dash_batched(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan x_f16,
                                 DeviceSpan wq, DeviceSpan wk, DeviceSpan wv, DeviceSpan wdq,
                                 DeviceSpan wdk, DeviceSpan q, DeviceSpan k_out,
                                 DeviceSpan v, DeviceSpan index_q_f32,
                                 DeviceSpan index_k_f16, std::uint32_t rows, std::uint32_t k);

void w4a8_soa_moe_compact_batched_xmx(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale, DeviceSpan pool_base,
                                  DeviceSpan weight_offsets, DeviceSpan bucket_offsets, DeviceSpan bucket_src,
                                  DeviceSpan active_experts, DeviceSpan active_count, DeviceSpan y,
                                  std::uint32_t rows, std::uint32_t n, std::uint32_t k, std::uint32_t gathered);

void w4a8_soa_moe_compact_gateup_swiglu(Runtime& runtime, DeviceSpan a8, DeviceSpan a_scale,
                                   DeviceSpan pool_base, DeviceSpan gate_offsets, DeviceSpan up_offsets,
                                   DeviceSpan bucket_offsets, DeviceSpan bucket_src, DeviceSpan active_experts,
                                   DeviceSpan active_count, DeviceSpan y, std::uint32_t rows,
                                   std::uint32_t n, std::uint32_t k);

}

}
