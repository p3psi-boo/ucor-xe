#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void w4_moe_decode_gemv(__global const uchar *A_base, ulong A_off,
                                 __global const uchar *pool_base, ulong pool_off,
                                 __global const uchar *weight_off_base, ulong weight_off_off,
                                 __global const uchar *expert_base, ulong expert_off,
                                 __global const uchar *input_row_base, ulong input_row_off,
                                 __global uchar *Y_base, ulong Y_off,
                                 uint jobs, uint N, uint K)
{
    uint tile_cols = (N - 1) / 64 + 1;
    uint job = get_group_id(0) / tile_cols;
    if (job >= jobs)
        return;
    uint col = (get_group_id(0) % tile_cols) * 64 + get_sub_group_id() * 8;
    uint lane = get_sub_group_local_id();
    uint groups_k = (K / 64) + (K % 64 != 0);

    __global const ulong *weight_off = (__global const ulong *)(weight_off_base + weight_off_off);
    __global const uint *expert = (__global const uint *)(expert_base + expert_off);
    __global const uint *input_row = (__global const uint *)(input_row_base + input_row_off);
    __global const half *a = (__global const half *)(A_base + A_off) + (size_t)input_row[job] * K;
    __global const uchar *w = pool_base + pool_off + weight_off[expert[job]];
    __global half *y = (__global half *)(Y_base + Y_off) + (size_t)job * N;
    float8 sum = 0.0f;

    if (col < N) {
        __global const uchar *tile = w + 272 * (size_t)(col / 8) * groups_k;
        for (uint g = 0; g < groups_k; ++g, tile += 272) {
            float8 scales = vload_half8(0, (__global const half *)tile);
            uint remaining = K - 64 * g;
            #pragma unroll
            for (uint i = 0; i < 32; i += 8) {
                uint j = i + lane;
                uchar8 bytes = vload8(j, tile + 16);
                float8 lo = convert_float8(convert_int8((bytes & (uchar8)(15)) ^ (uchar8)(8)) - 8);
                float8 hi = convert_float8(convert_int8((bytes >> 4) ^ (uchar8)(8)) - 8);
                uint k = 2 * j;
                float2 x = 0.0f;
                if (k + 1 < remaining)
                    x = vload_half2(j, a + 64 * g);
                else if (k < remaining)
                    x.x = vload_half(k, a + 64 * g);
                sum = fma(convert_float8(convert_half8_rte(scales * lo)), x.x, sum);
                sum = fma(convert_float8(convert_half8_rte(scales * hi)), x.y, sum);
            }
        }
    }

    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        float cell = sub_group_reduce_add(sum[i]);
        if (lane == i && col + i < N)
            y[col + i] = convert_half_rte(cell);
    }
}

#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#define W4_SIMD8 __attribute__((intel_reqd_sub_group_size(8)))
#define W4_WG32 W4_SIMD8 __attribute__((reqd_work_group_size(32, 1, 1)))
#define W4_IN(name) __global const uchar *name##_base, ulong name##_off
#define W4_OUT(name) __global uchar *name##_base, ulong name##_off
#define W4_AT(type, name) ((__global type *)(name##_base + name##_off))

static inline float8 w4_accumulate(float8 sum, __global const uchar *tile, half8 input)
{
    float8 scales = vload_half8(0, (__global const half *)tile);
    uint lane = get_sub_group_local_id();
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uchar8 nibbles = vload8(i * 8 + lane, tile + 16);
        char8 lo = as_char8(nibbles << 4) >> 4;
        char8 hi = as_char8(nibbles) >> 4;
        sum = fma(convert_float8(convert_half8_rte(scales * convert_float8(lo))), (float)input[2 * i], sum);
        sum = fma(convert_float8(convert_half8_rte(scales * convert_float8(hi))), (float)input[2 * i + 1], sum);
    }
    return sum;
}

static inline half w4_output(float8 sum)
{
    half value = (half)0.0f;
    uint lane = get_sub_group_local_id();
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        float score = sub_group_reduce_add(sum[i]);
        if (lane == i)
            value = convert_half_rte(score);
    }
    return value;
}

static inline float8 w4_dot(__global const half *x, __global const uchar *w, uint K)
{
    float8 sum = 0.0f;
    for (uint g = 0; g < K / 64; ++g)
        sum = w4_accumulate(sum, w + 272 * g, as_half8(intel_sub_group_block_read4(
                            (__global const uint *)(x + 64 * g))));
    return sum;
}

W4_SIMD8 __attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void w4_gateup_swiglu(W4_IN(x), W4_IN(rms), W4_IN(pool), W4_IN(gate), W4_IN(up),
                               W4_IN(ids), W4_OUT(y), uint N, uint K)
{
    uint tiles = N / 128;
    uint job = get_group_id(0) / tiles;
    uint col = get_group_id(0) % tiles * 128 + get_sub_group_id() * 8;
    uint expert = W4_AT(const uint, ids)[job];
    size_t offset = (size_t)(col / 8) * 272 * (K / 64);
    __global const uchar *g = W4_AT(const uchar, pool) + W4_AT(const ulong, gate)[expert] + offset;
    __global const uchar *u = W4_AT(const uchar, pool) + W4_AT(const ulong, up)[expert] + offset;
    __global const half *input = W4_AT(const half, x), *norm = W4_AT(const half, rms);
    __local half8 normalized[1280 / 8];
    __local float squares[16];
    uint lid = get_local_id(0), lane = get_sub_group_local_id();
    float partial = 0.0f;
    for (uint i = lid; i < K; i += 128) {
        float value = (float)input[i];
        partial = fma(value, value, partial);
    }
    float square = sub_group_reduce_add(partial);
    if (!lane)
        squares[get_sub_group_id()] = square;
    barrier(CLK_LOCAL_MEM_FENCE);
    float scale = rsqrt(sub_group_reduce_add(squares[lane] + squares[lane + 8]) / (float)K + 1e-6f);
    for (uint i = lid; i < K / 8; i += 128) {
        uint start = 64 * (i / 8);
        half8 v = as_half8(intel_sub_group_block_read4((__global const uint *)(input + start)));
        half8 w = as_half8(intel_sub_group_block_read4((__global const uint *)(norm + start)));
        half8 scaled = convert_half8_rte(convert_float8(v) * scale);
        normalized[i] = convert_half8_rte(convert_float8(scaled) * convert_float8(w));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float8 left = 0.0f, right = 0.0f;
    for (uint k = 0; k < K / 64; ++k) {
        half8 a = normalized[8 * k + lane];
        left = w4_accumulate(left, g + 272 * k, a);
        right = w4_accumulate(right, u + 272 * k, a);
    }
    float gate_value = (float)w4_output(left);
    float up_value = (float)w4_output(right);
    half silu = convert_half_rte(gate_value / (1.0f + exp(-gate_value)));
    W4_AT(half, y)[job * N + col + lane] = convert_half_rte((float)silu * up_value);
}

W4_SIMD8 __attribute__((reqd_work_group_size(192, 1, 1)))
__kernel void w4_decode_down(W4_IN(x), W4_IN(pool), W4_IN(down), W4_IN(ids),
                             W4_IN(shared), W4_IN(prob), W4_OUT(y), uint K)
{
    uint lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    uint job = sg / 4, cell = sg % 4 * 8;
    uint col = get_group_id(0) * 32 + cell;
    uint expert = W4_AT(const uint, ids)[job];
    __global const uchar *w = W4_AT(const uchar, pool) + W4_AT(const ulong, down)[expert]
                             + (size_t)(col / 8) * 272 * (K / 64);
    __local half partials[6 * 32];
    partials[job * 32 + cell + lane] =
        w4_output(w4_dot(W4_AT(const half, x) + (size_t)job * K, w, K));
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < 32) {
        uint out = get_group_id(0) * 32 + lid;
        float sum = 0.0f;
        #pragma unroll
        for (uint slot = 0; slot < 6; ++slot)
            sum = fma(W4_AT(const float, prob)[slot], (float)partials[slot * 32 + lid], sum);
        half merged = convert_half_rte(sum + (float)W4_AT(const half, shared)[out]);
        W4_AT(half, y)[out] = convert_half_rte((float)W4_AT(half, y)[out] + (float)merged);
    }
}

W4_WG32 __kernel void w4_head_partial_max(W4_IN(x), W4_IN(head), W4_OUT(pairs), uint K)
{
    uint group = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    uint col = group * 32 + sg * 8;
    __global const uchar *w = W4_AT(const uchar, head) + (size_t)(col / 8) * 272 * (K / 64);
    float score = (float)w4_output(w4_dot(W4_AT(const half, x), w, K));
    uint id = isnan(score) ? UINT_MAX : col + lane;
    score = isnan(score) ? -INFINITY : score;
    float top = sub_group_reduce_max(score);
    id = sub_group_reduce_min(score == top ? id : UINT_MAX);

    __local float scores[4];
    __local uint ids[4];
    if (!lane) {
        scores[sg] = top;
        ids[sg] = id;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        score = lane < 4 ? scores[lane] : -INFINITY;
        id = lane < 4 ? ids[lane] : UINT_MAX;
        top = sub_group_reduce_max(score);
        id = sub_group_reduce_min(score == top ? id : UINT_MAX);
        if (!lane)
            W4_AT(uint2, pairs)[group] = (uint2)(as_uint(top), id);
    }
}
