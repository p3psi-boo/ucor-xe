#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define SAM_Q_TILE 32
#define SAM_K_TILE 64
#define SAM_D 64
#define SAM_VALUE_BLOCK 68
#define SAM_P_SCALE 256.0f

static inline __attribute__((always_inline))
float2 sam_axis_bias(__private const int2 *query, uint2 qc, uint extent, uint kc,
                     __global const half *relative)
{
    if (qc.x == qc.y) {
        __global const half *r = relative + ((size_t)qc.x + extent - 1 - kc) * SAM_D;
        float2 out = 0;
        #pragma unroll
        for (uint d = 0; d < 4; ++d)
            out = intel_sub_group_f16_f16_matrix_mad_k16(query[d], as_int8(vload16(d, r)), out);
        return out;
    }
    float2 out = 0;
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        __global const half *r = relative + ((size_t)qc[i] + extent - 1 - kc) * SAM_D;
        float sum = 0;
        #pragma unroll
        for (uint d = 0; d < 4; ++d)
            sum = intel_sub_group_f16_f16_matrix_mad_k16(query[d][i], as_int8(vload16(d, r)), sum);
        out[i] = sum;
    }
    return out;
}

static inline float2 sam_broadcast(float2 values, uint lane)
{
    return (float2)(sub_group_broadcast(values.x, lane), sub_group_broadcast(values.y, lane));
}

static inline float2 sam_reduce_max(float2 v)
{
    return (float2)(sub_group_reduce_max(v.x), sub_group_reduce_max(v.y));
}

static inline float2 sam_reduce_add(float2 v)
{
    return (float2)(sub_group_reduce_add(v.x), sub_group_reduce_add(v.y));
}

static inline int2 sam_pack_weights(float2 p0, float2 p1, uint lane)
{
    uint source = (lane * 2) & 7;
    uint2 paired = convert_uint2(as_ushort2(convert_half2_rte(p0 * SAM_P_SCALE))) |
                  (convert_uint2(as_ushort2(convert_half2_rte(p1 * SAM_P_SCALE))) << 16);
    uint2 packed;
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        uint lo = intel_sub_group_shuffle(paired[i], source);
        uint hi = intel_sub_group_shuffle(paired[i], source + 1);
        packed[i] = lane < 4 ? (lo & 0xFFFF) | (hi << 16) : (lo >> 16) | (hi & 0xFFFF0000);
    }
    return as_int2(packed);
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void sam_global_flash_attn(__global const uchar *Q_base, ulong Q_off,
                                    __global const uchar *K_base, ulong K_off,
                                    __global const uchar *V_base, ulong V_off,
                                    __global const uchar *Rh_base, ulong Rh_off,
                                    __global const uchar *Rw_base, ulong Rw_off,
                                    __global uchar *O_base, ulong O_off,
                                    uint B, uint H, uint Wd)
{
    if (!H || !Wd)
        return;
    uint S = H * Wd, tiles = (S - 1) / SAM_Q_TILE + 1;
    size_t group = get_group_id(0), bh = group / tiles;
    if (bh >= (size_t)B * 12)
        return;
    uint lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    uint q0 = (group % tiles) * SAM_Q_TILE, row = sg * 2;
    uint2 qi = q0 + min(row + (uint2)(0, 1), (uint2)(S - 1 - q0));
    uint2 qy = Wd == 64 ? qi >> 6 : qi / Wd;
    uint2 qx = Wd == 64 ? qi & 63 : qi - qy * Wd;
    size_t base = bh * S * SAM_D;
    __global const half *q = (__global const half *)(Q_base + Q_off) + base;
    __global const half *k = (__global const half *)(K_base + K_off) + base;
    __global const half *v = (__global const half *)(V_base + V_off) + base;
    __global const half *rh = (__global const half *)(Rh_base + Rh_off);
    __global const half *rw = (__global const half *)(Rw_base + Rw_off);
    __global half *o = (__global half *)(O_base + O_off) + base;
    __local uint keys[SAM_K_TILE * SAM_D / 2] __attribute__((aligned(16)));
    __local uint values[SAM_K_TILE / 16 * (SAM_D / 8) * SAM_VALUE_BLOCK] __attribute__((aligned(16)));

    int2 query[4];
    #pragma unroll
    for (uint d = 0; d < 4; ++d) {
        #pragma unroll
        for (uint i = 0; i < 2; ++i)
            query[d][i] = as_int(vload2(d * 8 + lane, q + (size_t)qi[i] * SAM_D));
    }

    float2 weighted[8] = {0};
    float2 maximum = -INFINITY, denominator = 0;
    uint pitch_shift = Wd <= 16 ? 4 : Wd <= 32 ? 5 : 6;
    uint pitch = 1U << pitch_shift, rows_per_tile = SAM_K_TILE >> pitch_shift;
    for (uint x0 = 0;; x0 += SAM_K_TILE) {
        uint columns = min((uint)SAM_K_TILE, Wd - x0);
        float2 width_bias[8];
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            uint x = (j * 8 + lane) & (pitch - 1);
            width_bias[j] = sam_axis_bias(query, qx, Wd, x0 + min(x, columns - 1), rw);
        }

        for (uint y0 = 0;; y0 += 8) {
            uint rows = min(8U, H - y0);
            float2 height_bias = sam_axis_bias(query, qy, H, y0 + min(lane, rows - 1), rh);
            for (uint y = 0; y < rows; y += rows_per_tile) {
                uint tile_rows = min(rows_per_tile, rows - y);
                #pragma unroll
                for (uint c = 0; c < SAM_K_TILE * SAM_D / 128; c += 16) {
                    uint block = c + sg;
                    uint token = (block / 4) * 8 + lane;
                    uint ky = token >> pitch_shift, kx = token & (pitch - 1);
                    uint8 key = 0;
                    if (ky < tile_rows && kx < columns) {
                        size_t offset = ((size_t)(y0 + y + ky) * Wd + x0 + kx) * SAM_D;
                        key = as_uint8(vload16(block % 4, k + offset));
                    }
                    intel_sub_group_block_write_ui8(keys + block * 64, key);
                }
                #pragma unroll
                for (uint c = 0; c < SAM_K_TILE * SAM_D / 16; c += 128) {
                    uint chunk = lid + c, token = (chunk >> 3) * 2, d = chunk & 7;
                    uint ky = token >> pitch_shift, kx = token & (pitch - 1);
                    half8 v0 = 0, v1 = 0;
                    if (ky < tile_rows && kx < columns) {
                        size_t offset = ((size_t)(y0 + y + ky) * Wd + x0 + kx) * SAM_D;
                        v0 = vload8(d, v + offset);
                        if (kx + 1 < columns)
                            v1 = vload8(d, v + offset + SAM_D);
                    }
                    uint8 pair = convert_uint8(as_ushort8(v0)) | (convert_uint8(as_ushort8(v1)) << 16);
                    __local uint *value = values + ((token / 16) * (SAM_D / 8) + d) * SAM_VALUE_BLOCK;
                    vstore8(pair, (token / 2) % 8, value);
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                float2 logits[8], block_max = -INFINITY;
                #pragma unroll
                for (uint j = 0; j < 8; ++j) {
                    uint ky = (j * 8) >> pitch_shift, kx = (j * 8) & (pitch - 1);
                    float2 score = -INFINITY;
                    if (ky < tile_rows && kx < columns) {
                        score = 0;
                        #pragma unroll
                        for (uint d = 0; d < 4; ++d) {
                            int8 key = as_int8(intel_sub_group_block_read_ui8(keys + (j * 4 + d) * 64));
                            score = intel_sub_group_f16_f16_matrix_mad_k16(query[d], key, score);
                        }
                        score = score * 0.125f + sam_broadcast(height_bias, y + ky) + width_bias[j];
                        if (kx + lane >= columns)
                            score = -INFINITY;
                    }
                    logits[j] = score;
                    block_max = fmax(block_max, score);
                }

                float2 next_max = fmax(maximum, sam_reduce_max(block_max));
                float2 decay = exp(maximum - next_max);
                float2 sum = 0;
                #pragma unroll
                for (uint j = 0; j < 8; ++j) {
                    logits[j] = exp(logits[j] - next_max);
                    sum += logits[j];
                    weighted[j] *= decay;
                }
                denominator = denominator * decay + sam_reduce_add(sum);
                maximum = next_max;

                #pragma unroll
                for (uint p = 0; p < SAM_K_TILE / 16; ++p) {
                    uint ky = (p * 16) >> pitch_shift, kx = (p * 16) & (pitch - 1);
                    if (ky < tile_rows && kx < columns) {
                        int2 prob = sam_pack_weights(logits[p * 2], logits[p * 2 + 1], lane);
                        #pragma unroll
                        for (uint j = 0; j < 8; ++j) {
                            int8 value = as_int8(intel_sub_group_block_read_ui8(
                                values + (p * (SAM_D / 8) + j) * SAM_VALUE_BLOCK));
                            weighted[j] = intel_sub_group_f16_f16_matrix_mad_k16(prob, value, weighted[j]);
                        }
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (H - y0 <= 8)
                break;
        }
        if (Wd - x0 <= SAM_K_TILE)
            break;
    }

    float2 inv = 1.0f / (denominator * SAM_P_SCALE);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        if (row + i < S - q0) {
            #pragma unroll
            for (uint j = 0; j < 8; ++j)
                o[(size_t)qi[i] * SAM_D + j * 8 + lane] = convert_half_rte(weighted[j][i] * inv[i]);
        }
    }
}

static inline __attribute__((always_inline))
float8 sam_axis_bias_q8(__private const int8 *query, uint8 qc, uint extent, uint kc,
                        __global const half *relative)
{
    float8 out = 0;
    if (all(qc == qc.s0)) {
        __global const half *r = relative + ((size_t)qc.s0 + extent - 1 - kc) * SAM_D;
        #pragma unroll
        for (uint d = 0; d < 4; ++d)
            out = intel_sub_group_f16_f16_matrix_mad_k16(query[d], as_int8(vload16(d, r)), out);
    } else {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            __global const half *r = relative + ((size_t)qc[i] + extent - 1 - kc) * SAM_D;
            float sum = 0;
            #pragma unroll
            for (uint d = 0; d < 4; ++d)
                sum = intel_sub_group_f16_f16_matrix_mad_k16(query[d][i], as_int8(vload16(d, r)), sum);
            out[i] = sum;
        }
    }
    return out;
}

static inline float8 sam_broadcast_q8(float8 v, uint lane)
{
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        v[i] = sub_group_broadcast(v[i], lane);
    return v;
}

static inline float8 sam_reduce_max_q8(float8 v)
{
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        v[i] = sub_group_reduce_max(v[i]);
    return v;
}

static inline float8 sam_reduce_add_q8(float8 v)
{
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        v[i] = sub_group_reduce_add(v[i]);
    return v;
}

static inline int8 sam_pack_weights_q8(float8 p0, float8 p1, uint lane)
{
    return (int8)(sam_pack_weights(p0.s01, p1.s01, lane),
                  sam_pack_weights(p0.s23, p1.s23, lane),
                  sam_pack_weights(p0.s45, p1.s45, lane),
                  sam_pack_weights(p0.s67, p1.s67, lane));
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void sam_global_flash_attn_q8(__global const uchar *Q_base, ulong Q_off,
                                    __global const uchar *K_base, ulong K_off,
                                    __global const uchar *V_base, ulong V_off,
                                    __global const uchar *Rh_base, ulong Rh_off,
                                    __global const uchar *Rw_base, ulong Rw_off,
                                    __global uchar *O_base, ulong O_off,
                                    uint B, uint H, uint Wd)
{
    if (!H || !Wd)
        return;
    uint S = H * Wd, tiles = (S - 1) / SAM_Q_TILE + 1;
    size_t group = get_group_id(0), bh = group / tiles;
    if (bh >= (size_t)B * 12)
        return;
    uint lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    uint q0 = (group % tiles) * SAM_Q_TILE, row = sg * 8;
    uint8 qi = q0 + min(row + (uint8)(0, 1, 2, 3, 4, 5, 6, 7), (uint8)(S - 1 - q0));
    uint8 qy = Wd == 64 ? qi >> 6 : qi / Wd;
    uint8 qx = Wd == 64 ? qi & 63 : qi - qy * Wd;
    size_t base = bh * S * SAM_D;
    __global const half *q = (__global const half *)(Q_base + Q_off) + base;
    __global const half *k = (__global const half *)(K_base + K_off) + base;
    __global const half *v = (__global const half *)(V_base + V_off) + base;
    __global const half *rh = (__global const half *)(Rh_base + Rh_off);
    __global const half *rw = (__global const half *)(Rw_base + Rw_off);
    __global half *o = (__global half *)(O_base + O_off) + base;
    __local uint keys[SAM_K_TILE * SAM_D / 2] __attribute__((aligned(16)));
    __local uint values[SAM_K_TILE / 16 * (SAM_D / 8) * SAM_VALUE_BLOCK] __attribute__((aligned(16)));

    int8 query[4];
    #pragma unroll
    for (uint d = 0; d < 4; ++d) {
        #pragma unroll
        for (uint i = 0; i < 8; ++i)
            query[d][i] = as_int(vload2(d * 8 + lane, q + (size_t)qi[i] * SAM_D));
    }

    float8 weighted[8] = {0};
    float8 maximum = -INFINITY, denominator = 0;
    uint pitch_shift = Wd <= 16 ? 4 : Wd <= 32 ? 5 : 6;
    uint pitch = 1U << pitch_shift, rows_per_tile = SAM_K_TILE >> pitch_shift;
    for (uint x0 = 0;; x0 += SAM_K_TILE) {
        uint columns = min((uint)SAM_K_TILE, Wd - x0);
        float8 width_bias[8];
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            uint x = (j * 8 + lane) & (pitch - 1);
            width_bias[j] = sam_axis_bias_q8(query, qx, Wd, x0 + min(x, columns - 1), rw);
        }

        for (uint y0 = 0;; y0 += 8) {
            uint rows = min(8U, H - y0);
            float8 height_bias = sam_axis_bias_q8(query, qy, H, y0 + min(lane, rows - 1), rh);
            for (uint y = 0; y < rows; y += rows_per_tile) {
                uint tile_rows = min(rows_per_tile, rows - y);
                #pragma nounroll
                for (uint c = 0; c < SAM_K_TILE * SAM_D / 128; c += 4) {
                    uint block = c + sg;
                    uint token = (block / 4) * 8 + lane;
                    uint ky = token >> pitch_shift, kx = token & (pitch - 1);
                    uint8 key = 0;
                    if (ky < tile_rows && kx < columns) {
                        size_t offset = ((size_t)(y0 + y + ky) * Wd + x0 + kx) * SAM_D;
                        key = as_uint8(vload16(block % 4, k + offset));
                    }
                    intel_sub_group_block_write_ui8(keys + block * 64, key);
                }
                #pragma nounroll
                for (uint c = 0; c < SAM_K_TILE * SAM_D / 16; c += 32) {
                    uint chunk = lid + c, token = (chunk >> 3) * 2, d = chunk & 7;
                    uint ky = token >> pitch_shift, kx = token & (pitch - 1);
                    half8 v0 = 0, v1 = 0;
                    if (ky < tile_rows && kx < columns) {
                        size_t offset = ((size_t)(y0 + y + ky) * Wd + x0 + kx) * SAM_D;
                        v0 = vload8(d, v + offset);
                        if (kx + 1 < columns)
                            v1 = vload8(d, v + offset + SAM_D);
                    }
                    uint8 pair = convert_uint8(as_ushort8(v0)) | (convert_uint8(as_ushort8(v1)) << 16);
                    __local uint *value = values + ((token / 16) * (SAM_D / 8) + d) * SAM_VALUE_BLOCK;
                    vstore8(pair, (token / 2) % 8, value);
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                #pragma unroll
                for (uint p = 0; p < SAM_K_TILE / 16; ++p) {
                    uint ky = (p * 16) >> pitch_shift, kx = (p * 16) & (pitch - 1);
                    if (ky < tile_rows && kx < columns) {
                        float8 logits[2];
                        float8 height = sam_broadcast_q8(height_bias, y + ky);
                        #pragma unroll
                        for (uint l = 0; l < 2; ++l) {
                            uint j = p * 2 + l;
                            float8 score = 0;
                            #pragma unroll
                            for (uint d = 0; d < 4; ++d) {
                                int8 key = as_int8(intel_sub_group_block_read_ui8(keys + (j * 4 + d) * 64));
                                score = intel_sub_group_f16_f16_matrix_mad_k16(query[d], key, score);
                            }
                            score = score * 0.125f + height + width_bias[j];
                            logits[l] = kx + l * 8 + lane < columns ? score : (float8)(-INFINITY);
                        }

                        float8 next_max = fmax(maximum, sam_reduce_max_q8(fmax(logits[0], logits[1])));
                        float8 decay = exp(maximum - next_max);
                        float8 p0 = exp(logits[0] - next_max), p1 = exp(logits[1] - next_max);
                        denominator = denominator * decay + sam_reduce_add_q8(p0 + p1);
                        maximum = next_max;

                        int8 prob = sam_pack_weights_q8(p0, p1, lane);
                        #pragma unroll
                        for (uint j = 0; j < 8; ++j) {
                            int8 value = as_int8(intel_sub_group_block_read_ui8(
                                values + (p * (SAM_D / 8) + j) * SAM_VALUE_BLOCK));
                            weighted[j] = intel_sub_group_f16_f16_matrix_mad_k16(prob, value, weighted[j] * decay);
                        }
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (H - y0 <= 8)
                break;
        }
        if (Wd - x0 <= SAM_K_TILE)
            break;
    }

    float8 inv = 1.0f / (denominator * SAM_P_SCALE);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        if (row + i < S - q0) {
            #pragma unroll
            for (uint j = 0; j < 8; ++j)
                o[(size_t)qi[i] * SAM_D + j * 8 + lane] = convert_half_rte(weighted[j][i] * inv[i]);
        }
    }
}
