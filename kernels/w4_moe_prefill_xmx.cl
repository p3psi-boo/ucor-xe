#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

static inline uint4 w4_load_a(__global const half *a, __global const uint *src, uint row,
                             uint end, uint k, uint K, bool gather)
{
    if (row >= end)
        return (uint4)(0);
    return as_uint4(vload8(0, a + (size_t)(gather ? src[row] : row) * K + k));
}

static inline int8 w4_dpas_fragment(__global const uchar *payload, float scale)
{
    uchar8 bytes = intel_sub_group_block_read_uc8(payload);
    int8 packed;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        uint byte = bytes[i];
        int2 q = (int2)((byte & 15) ^ 8, (byte >> 4) ^ 8) - 8;
        packed[i] = as_int(convert_half2_rte(scale * convert_float2(q)));
    }
    return packed;
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void w4_moe_prefill_xmx(__global const uchar *A_base, ulong A_off,
                                __global const uchar *W_base, ulong W_off,
                                __global const uchar *weight_base, ulong weight_off,
                                __global const uchar *up_weight_base, ulong up_weight_off,
                                __global const uchar *offset_base, ulong offset_off,
                                __global const uchar *tiles_base, ulong tiles_off,
                                __global const uchar *src_base, ulong src_off,
                                __global uchar *Y_base, ulong Y_off,
                                __global uchar *U_base, ulong U_off,
                                uint N, uint K, uint jobs, uint tile_count, uint gate_up)
{
    uint group = get_group_id(0), col_tiles = N / 64, tile_id = group / col_tiles;
    __global const uint *offsets = (__global const uint *)(offset_base + offset_off);
    __global const uint2 *tiles = (__global const uint2 *)(tiles_base + tiles_off);
    if (tile_id >= tile_count || tile_id >= tiles[0].x)
        return;

    uint2 tile = tiles[tile_id + 1];
    if (tile.x >= 64 || tile.y >= jobs)
        return;
    uint first = tile.y, end = min(first + 16, min(jobs, offsets[tile.x + 1]));
    if (first >= end)
        return;
    bool second = end - first > 8;
    __global const half *a = (__global const half *)(A_base + A_off);
    __global const uint *src = (__global const uint *)(src_base + src_off);
    __global const uchar *pool = W_base + W_off;
    __global const uchar *w = pool + ((__global const ulong *)(weight_base + weight_off))[tile.x];
    __global const uchar *up = gate_up
        ? pool + ((__global const ulong *)(up_weight_base + up_weight_off))[tile.x] : w;
    __global half *y = (__global half *)(Y_base + Y_off);
    __global half *u = (__global half *)(U_base + U_off);
    __local uint a_slm[2 * 16 * 20];

    uint lid = get_local_id(0), stage_row = lid / 4, stage_k = (lid % 4) * 8;
    uint lane = get_sub_group_local_id(), sg = get_sub_group_id();
    uint col = (group % col_tiles) * 64 + sg * 8 + lane;
    w += 272 * ((size_t)(col / 8) * (K / 64));
    up += 272 * ((size_t)(col / 8) * (K / 64));
    float8 sums0 = 0.0f, sums1 = 0.0f, ups0 = 0.0f, ups1 = 0.0f;

    uint stage = stage_row * 20 + stage_k / 2;
    vstore4(w4_load_a(a, src, first + stage_row, end, stage_k, K, gate_up), 0, a_slm + stage);
    barrier(CLK_LOCAL_MEM_FENCE);

    uint bank = 0;
    for (uint k0 = 0; k0 < K; k0 += 32) {
        bool more = k0 + 32 < K;
        uint4 next_a;
        if (more)
            next_a = w4_load_a(a, src, first + stage_row, end, k0 + 32 + stage_k, K, gate_up);

        uint bytes = 272 * (k0 / 64);
        float scale = vload_half(lane, (__global const half *)(w + bytes));
        float up_scale = gate_up ? vload_half(lane, (__global const half *)(up + bytes)) : 0.0f;
        uint payload = bytes + 16 + 4 * (k0 % 64);
        __local const uint *ak = a_slm + bank;
        #pragma unroll
        for (uint step = 0; step < 16; step += 8) {
            int8 a0, a1;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                a0[i] = as_int(ak[i * 20 + step + lane]);
                if (second)
                    a1[i] = as_int(ak[(8 + i) * 20 + step + lane]);
            }
            int8 b = w4_dpas_fragment(w + payload + 8 * step, scale);
            sums0 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b, sums0);
            if (second)
                sums1 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b, sums1);
            if (gate_up) {
                int8 bu = w4_dpas_fragment(up + payload + 8 * step, up_scale);
                ups0 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bu, ups0);
                if (second)
                    ups1 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bu, ups1);
            }
        }

        if (more) {
            bank ^= 16 * 20;
            vstore4(next_a, 0, a_slm + bank + stage);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        if (first + i < end) {
            size_t at = (size_t)(first + i) * N + col;
            y[at] = convert_half_rte(sums0[i]);
            if (gate_up)
                u[at] = convert_half_rte(ups0[i]);
        }
        if (first + 8 + i < end) {
            size_t at = (size_t)(first + 8 + i) * N + col;
            y[at] = convert_half_rte(sums1[i]);
            if (gate_up)
                u[at] = convert_half_rte(ups1[i]);
        }
    }
}
