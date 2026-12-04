#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void clip_flash_attn(__global const uchar *Q_base, ulong Q_off,
                              __global const uchar *K_base, ulong K_off,
                              __global const uchar *V_base, ulong V_off,
                              __global uchar *O_base, ulong O_off,
                              uint B, uint S)
{
    uint tiles = (S - 1) / 8 + 1;
    uint group = get_group_id(0), bh = group / tiles;
    if (bh >= (size_t)B * 16)
        return;
    uint lid = get_local_id(0), lane = get_sub_group_local_id();
    uint qi = 8 * (group % tiles) + get_sub_group_id();
    size_t base = (size_t)bh * S * 64;
    __global const half *q = (__global const half *)(Q_base + Q_off) + base;
    __global const half *k = (__global const half *)(K_base + K_off) + base;
    __global const half *v = (__global const half *)(V_base + V_off) + base;
    __global half *o = (__global half *)(O_base + O_off) + base;
    __local half keys[32 * 64], values[32 * 64];
    float8 query = qi < S ? vload_half8(lane, q + (size_t)qi * 64) : (float8)(0);
    float8 weighted = 0.0f;
    float running_max = -INFINITY, denominator = 0.0f;

    for (uint k0 = 0; k0 < S; k0 += 32) {
        uint length = min(S - k0, 32u);
        for (uint i = lid; i < length * 8; i += 64) {
            vstore8(vload8(i, k + (size_t)k0 * 64), i, keys);
            vstore8(vload8(i, v + (size_t)k0 * 64), i, values);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float4 logits = -INFINITY;
        for (uint j = 0; j < length; ++j) {
            float8 key = vload_half8(lane, keys + j * 64);
            float partial = dot(query.lo, key.lo) + dot(query.hi, key.hi);
            float logit = sub_group_reduce_add(partial) * 0.125f;
            if (lane == j % 8)
                logits[j / 8] = logit;
        }

        float block_max = sub_group_reduce_max(fmax(fmax(logits.x, logits.y), fmax(logits.z, logits.w)));
        float next_max = fmax(running_max, block_max);
        float decay = exp(running_max - next_max);
        float4 weights = exp(logits - next_max);
        denominator = denominator * decay + sub_group_reduce_add(weights.x + weights.y + weights.z + weights.w);
        weighted *= decay;
        for (uint j = 0; j < length; ++j) {
            float weight = sub_group_broadcast(weights[j / 8], j % 8);
            weighted = fma(weight, vload_half8(lane, values + j * 64), weighted);
        }
        running_max = next_max;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (qi < S)
        vstore_half8_rte(weighted / denominator, lane, o + (size_t)qi * 64);
}

#define CLIP_Q_TILE 32
#define CLIP_K_TILE 64
#define CLIP_D 64
#define CLIP_VALUE_BLOCK 68
#define CLIP_P_SCALE 256.0f

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void clip_flash_attn_q8(__global const uchar *Q_base, ulong Q_off,
                                 __global const uchar *K_base, ulong K_off,
                                 __global const uchar *V_base, ulong V_off,
                                 __global uchar *O_base, ulong O_off,
                                 uint B, uint S)
{
    if (!S)
        return;
    uint tiles = (S - 1) / CLIP_Q_TILE + 1;
    size_t group = get_group_id(0), bh = group / tiles;
    if (bh >= (size_t)B * 16)
        return;
    uint lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    uint q0 = (group % tiles) * CLIP_Q_TILE + sg * 8;
    size_t base = bh * S * CLIP_D;
    __global const half *q = (__global const half *)(Q_base + Q_off) + base;
    __global const half *k = (__global const half *)(K_base + K_off) + base;
    __global const half *v = (__global const half *)(V_base + V_off) + base;
    __global half *o = (__global half *)(O_base + O_off) + base;
    __local uint keys[CLIP_K_TILE * CLIP_D / 2] __attribute__((aligned(16)));
    __local uint values[CLIP_K_TILE / 16 * (CLIP_D / 8) * CLIP_VALUE_BLOCK] __attribute__((aligned(16)));

    int8 query[4];
    #pragma unroll
    for (uint d = 0; d < 4; ++d) {
        #pragma unroll
        for (uint i = 0; i < 8; ++i)
            query[d][i] = as_int(vload2(d * 8 + lane, q + (size_t)min(q0 + i, S - 1) * CLIP_D));
    }

    float8 weighted[8] = {0};
    float8 maximum = -INFINITY, denominator = 0;
    for (uint k0 = 0; k0 < S; k0 += CLIP_K_TILE) {
        uint length = min(S - k0, (uint)CLIP_K_TILE);
        #pragma nounroll
        for (uint c = 0; c < CLIP_K_TILE * CLIP_D / 128; c += 4) {
            uint block = c + sg, token = (block / 4) * 8 + lane;
            uint8 key = 0;
            if (token < length)
                key = as_uint8(vload16(block % 4, k + (size_t)(k0 + token) * CLIP_D));
            intel_sub_group_block_write_ui8(keys + block * 64, key);
        }
        #pragma nounroll
        for (uint c = 0; c < CLIP_K_TILE * CLIP_D / 16; c += 32) {
            uint chunk = lid + c, token = (chunk >> 3) * 2, d = chunk & 7;
            half8 v0 = 0, v1 = 0;
            if (token < length) {
                size_t offset = (size_t)(k0 + token) * CLIP_D;
                v0 = vload8(d, v + offset);
                if (token + 1 < length)
                    v1 = vload8(d, v + offset + CLIP_D);
            }
            uint8 pair = convert_uint8(as_ushort8(v0)) | (convert_uint8(as_ushort8(v1)) << 16);
            vstore8(pair, (token / 2) % 8, values + (token / 16 * (CLIP_D / 8) + d) * CLIP_VALUE_BLOCK);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma nounroll
        for (uint p = 0; p * 16 < length; ++p) {
            float8 logits[2];
            #pragma unroll
            for (uint l = 0; l < 2; ++l) {
                uint j = p * 2 + l;
                float8 score = 0;
                #pragma unroll
                for (uint d = 0; d < 4; ++d) {
                    int8 key = as_int8(intel_sub_group_block_read_ui8(keys + (j * 4 + d) * 64));
                    score = intel_sub_group_f16_f16_matrix_mad_k16(query[d], key, score);
                }
                logits[l] = j * 8 + lane < length ? score * 0.125f : (float8)(-INFINITY);
            }

            float8 next_max, block_max = fmax(logits[0], logits[1]);
            #pragma unroll
            for (uint i = 0; i < 8; ++i)
                next_max[i] = fmax(maximum[i], sub_group_reduce_max(block_max[i]));
            float8 decay = exp(maximum - next_max);
            float8 p0 = exp(logits[0] - next_max), p1 = exp(logits[1] - next_max);
            float8 sum = p0 + p1;
            #pragma unroll
            for (uint i = 0; i < 8; ++i)
                denominator[i] = denominator[i] * decay[i] + sub_group_reduce_add(sum[i]);
            maximum = next_max;

            uint source = (lane * 2) & 7;
            uint8 paired = convert_uint8(as_ushort8(convert_half8_rte(p0 * CLIP_P_SCALE))) |
                          (convert_uint8(as_ushort8(convert_half8_rte(p1 * CLIP_P_SCALE))) << 16);
            int8 prob;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                uint lo = intel_sub_group_shuffle(paired[i], source);
                uint hi = intel_sub_group_shuffle(paired[i], source + 1);
                prob[i] = as_int(lane < 4 ? (lo & 0xFFFF) | (hi << 16) : (lo >> 16) | (hi & 0xFFFF0000));
            }
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                int8 value = as_int8(intel_sub_group_block_read_ui8(
                    values + (p * (CLIP_D / 8) + j) * CLIP_VALUE_BLOCK));
                weighted[j] = intel_sub_group_f16_f16_matrix_mad_k16(prob, value, weighted[j] * decay);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float8 inv = 1.0f / (denominator * CLIP_P_SCALE);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        if (q0 + i < S) {
            #pragma unroll
            for (uint j = 0; j < 8; ++j)
                o[(size_t)(q0 + i) * CLIP_D + j * 8 + lane] = convert_half_rte(weighted[j][i] * inv[i]);
        }
    }
}
