#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL FP_CONTRACT OFF

#define WG(size) __attribute__((intel_reqd_sub_group_size(8))) __attribute__((reqd_work_group_size(size, 1, 1)))
#define IN(name) __global const uchar *name##_base, ulong name##_off
#define OUT(name) __global uchar *name##_base, ulong name##_off
#define AT(type, name) ((__global type *)(name##_base + name##_off))

typedef struct {
    float8 lo, hi;
} Tile;

static inline int f16_pair(__global const half *x, uint k, uint K, bool sanitize)
{
    ushort2 bits = 0;
    if (k + 1 < K)
        bits = as_ushort2(vload2(0, x + k));
    else if (k < K)
        bits.x = as_ushort(x[k]);
    if (sanitize)
        bits = select(bits, (ushort2)(0), (bits & (ushort2)(0x7c00)) == (ushort2)(0x7c00));
    return as_int(bits);
}

static inline uint8 row_offsets(__global const uint *src, uint first, uint length, uint K)
{
    uint8 rows = 0;
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        if (i < length)
            rows[i] = (src ? src[first + i] : first + i) * K;
    return rows;
}

static inline int8 f16_fragment(__global const half *x, uint8 rows, uint length,
                               uint k, uint K, bool sanitize)
{
    int8 a = 0;
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        if (i < length)
            a[i] = f16_pair(x + rows[i], k, K, sanitize);
    return a;
}

static inline float8 load_scales(__global const float *scales, __global const uint *src,
                                 uint first, uint length)
{
    float8 values = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        if (i < length)
            values[i] = scales[src ? src[first + i] : first + i];
    return values;
}

static inline int8 i8_fragment(__global const char *x, uint8 rows, uint length, uint k, uint K)
{
    int8 a = 0;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        if (i < length) {
            __global const char *row = x + rows[i];
            if (k + 3 < K)
                a[i] = as_int(vload4(0, row + k));
            else {
                char4 tail = 0;
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    if (k + j < K)
                        tail[j] = row[k + j];
                a[i] = as_int(tail);
            }
        }
    }
    return a;
}

static inline int8 unpack_weight(uchar16 bytes)
{
    int8 fragment;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        uint b0 = bytes[2 * i], b1 = bytes[2 * i + 1];
        int4 q = (int4)((b0 & 15) ^ 8, (b0 >> 4) ^ 8, (b1 & 15) ^ 8, (b1 >> 4) ^ 8) - 8;
        fragment[i] = as_int(convert_char4(q));
    }
    return fragment;
}

static inline int8 weight_fragment(__global const uchar *payload)
{
    return unpack_weight(intel_sub_group_block_read_uc16(payload));
}

static inline void activation_pair(__global const char *x, uint8 rows, uint length,
                                   uint base, int8 *first, int8 *second)
{
    int8 a = 0, b = 0;
    if (length == 1) {
        int2 v = as_int2(intel_sub_group_block_read2((__global const uint *)(x + rows.s0 + base)));
        a.s0 = v.x;
        b.s0 = v.y;
    } else {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            int2 v = as_int2(intel_sub_group_block_read2((__global const uint *)(x + rows[i] + base)));
            a[i] = v.x;
            b[i] = v.y;
        }
    }
    *first = a;
    *second = b;
}

static inline Tile project(__global const char *x, __global const float *scales, __global const uchar *w,
                           __global const uchar *up, __global const uint *src,
                           uint first, uint length, uint block, uint K, uint splits, Tile *second)
{
    uint lane = get_sub_group_local_id(), sg = get_sub_group_id();
    uint length0 = min(length, 8u), length1 = length - length0;
    uint8 rows0 = row_offsets(src, first, length0, K);
    uint8 rows1 = row_offsets(src, first + 8, length1, K);
    float8 scales0 = load_scales(scales, src, first, length0);
    float8 scales1 = load_scales(scales, src, first + 8, length1);
    bool packed = !second && (K & 63) == 0 && ((ulong)x & 3) == 0;
    uint groups = (K + 63) / 64, split = sg % splits;
    size_t offset = (size_t)block * groups * 272;
    Tile acc = {0}, other = {0};
    for (uint g = groups * split / splits, end = groups * (split + 1) / splits; g < end; ++g) {
        __global const uchar *tile = w + offset + g * 272;
        __global const uchar *tile_up = up ? up + offset + g * 272 : 0;
        float scale = vload_half(lane, (__global const half *)tile);
        float scale_up = up ? vload_half(lane, (__global const half *)tile_up) : 0.0f;
        int8 dot0 = 0, dot1 = 0, dot_up0 = 0, dot_up1 = 0;
        int8 a00 = 0, a01 = 0, a10 = 0, a11 = 0;
        if (packed) {
            activation_pair(x, rows0, length0, g * 64, &a00, &a01);
            if (length1)
                activation_pair(x, rows1, length1, g * 64, &a10, &a11);
        }
        #pragma unroll
        for (uint step = 0; step < 2; ++step) {
            uint k = g * 64 + step * 32 + 4 * lane;
            int8 a0 = packed ? (step ? a01 : a00) : i8_fragment(x, rows0, length0, k, K);
            int8 b = weight_fragment(tile + 16 + step * 128);
            dot0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b, dot0);
            int8 b_up;
            if (up) {
                b_up = weight_fragment(tile_up + 16 + step * 128);
                dot_up0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b_up, dot_up0);
            }
            if (length1) {
                int8 a1 = packed ? (step ? a11 : a10) : i8_fragment(x, rows1, length1, k, K);
                dot1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b, dot1);
                if (up)
                    dot_up1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b_up, dot_up1);
            }
        }
        acc.lo += convert_float8(dot0) * (scales0 * scale);
        if (length1)
            acc.hi += convert_float8(dot1) * (scales1 * scale);
        if (up) {
            other.lo += convert_float8(dot_up0) * (scales0 * scale_up);
            if (length1)
                other.hi += convert_float8(dot_up1) * (scales1 * scale_up);
        }
    }
    if (second)
        *second = other;
    return acc;
}

static inline Tile project_dash(__global const half *x, __global const half *w,
                                uint first, uint length, uint col, uint K)
{
    uint lane = get_sub_group_local_id(), sg = get_sub_group_id();
    uint length0 = min(length, 8u), length1 = length - length0;
    uint8 rows0 = row_offsets(0, first, length0, K);
    uint8 rows1 = row_offsets(0, first + 8, length1, K);
    w += (size_t)col * K;
    Tile acc = {0};
    uint groups = (K + 63) / 64;
    for (uint k = groups * sg / 4 * 64, end = min(K, groups * (sg + 1) / 4 * 64); k < end; k += 16) {
        int8 b;
        if (k + 16 <= K)
            b = as_int8(vload16(0, w + k));
        else {
            #pragma unroll
            for (uint i = 0; i < 8; ++i)
                b[i] = f16_pair(w, k + 2 * i, K, false);
        }
        acc.lo = intel_sub_group_f16_f16_matrix_mad_k16(
            f16_fragment(x, rows0, length0, k + 2 * lane, K, true), b, acc.lo);
        if (length1)
            acc.hi = intel_sub_group_f16_f16_matrix_mad_k16(
                f16_fragment(x, rows1, length1, k + 2 * lane, K, true), b, acc.hi);
    }
    return acc;
}

static inline void save_partial(__local float *partials, Tile sums)
{
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        partials[(sg * 16 + i) * 8 + lane] = sums.lo[i];
        partials[(sg * 16 + i + 8) * 8 + lane] = sums.hi[i];
    }
}

static inline float sum_partials(__local const float *partials, uint row, uint lane)
{
    uint at = row * 8 + lane;
    return ((partials[at] + partials[at + 128]) + partials[at + 256]) + partials[at + 384];
}

static inline void store_split(__global half *y, __global float *y_f32, uint first, uint length,
                               uint col, uint N, __local float *partials, Tile sums,
                               __local float *up_partials, Tile up, bool add)
{
    save_partial(partials, sums);
    if (up_partials)
        save_partial(up_partials, up);
    barrier(CLK_LOCAL_MEM_FENCE);

    uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
    if (col < N) {
        for (uint i = sg; i < length; i += 4) {
            size_t at = (size_t)(first + i) * N + col;
            half result = convert_half_rte(sum_partials(partials, i, lane));
            if (up_partials) {
                float g = (float)result;
                half silu = convert_half_rte(g / (1.0f + exp(-g)));
                half u = convert_half_rte(sum_partials(up_partials, i, lane));
                result = convert_half_rte((float)silu * (float)u);
            }
            if (y_f32)
                y_f32[at] = (float)result;
            else
                y[at] = add ? convert_half_rte((float)y[at] + (float)result) : result;
        }
    }
}

static inline void head_scores(float8 sums, uint col, uint vocab, uint row,
                               __local float *scores, __local uint *ids)
{
    uint sg = get_sub_group_id();
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        bool valid = col < vocab && !isnan(sums[i]);
        float score = valid ? sums[i] : -INFINITY;
        float high = sub_group_reduce_max(score);
        uint id = sub_group_reduce_min(valid && score == high ? col : UINT_MAX);
        if (!get_sub_group_local_id()) {
            scores[(row + i) * 8 + sg] = high;
            ids[(row + i) * 8 + sg] = id;
        }
    }
}

WG(32) __kernel void w4a8_batched_xmx(IN(a8), IN(a_scale), IN(w), OUT(y), uint R, uint N, uint K)
{
    uint blocks = (N + 7) / 8, group = get_group_id(0);
    uint first = group / blocks * 16, block = group % blocks, length = min(16u, R - first);
    __local float partials[4 * 16 * 8];
    Tile sums = project(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), 0, 0, first, length, block, K, 4, 0);
    store_split(AT(half, y), 0, first, length, block * 8 + get_sub_group_local_id(), N,
                partials, sums, 0, (Tile){0}, false);
}

WG(32) __kernel void w4a8_batched_xmx_add(IN(a8), IN(a_scale), IN(w), OUT(y), uint R, uint N, uint K)
{
    uint blocks = (N + 7) / 8, group = get_group_id(0);
    uint first = group / blocks * 16, block = group % blocks, length = min(16u, R - first);
    __local float partials[4 * 16 * 8];
    Tile sums = project(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), 0, 0, first, length, block, K, 4, 0);
    store_split(AT(half, y), 0, first, length, block * 8 + get_sub_group_local_id(), N,
                partials, sums, 0, (Tile){0}, true);
}

WG(64) __kernel void w4a8_batched_lm_head_argmax(IN(a8), IN(a_scale), IN(w), OUT(scratch_scores),
                                               OUT(scratch_ids), uint R, uint vocab, uint K)
{
    uint groups_n = (vocab + 63) / 64, group = get_group_id(0);
    uint first = group / groups_n * 16, block = group % groups_n, length = min(16u, R - first);
    uint n = block * 8 + get_sub_group_id(), lane = get_sub_group_local_id(), col = n * 8 + lane;
    __local uint ids[16 * 8];
    __local float scores[16 * 8];
    Tile sums = {0};
    if (n < (vocab + 7) / 8)
        sums = project(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), 0, 0, first, length, n, K, 1, 0);
    head_scores(sums.lo, col, vocab, 0, scores, ids);
    if (length > 8)
        head_scores(sums.hi, col, vocab, 8, scores, ids);
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint i = get_sub_group_id(); i < length; i += 8) {
        float score = scores[i * 8 + lane];
        float high = sub_group_reduce_max(score);
        uint winner = sub_group_reduce_min(score == high ? ids[i * 8 + lane] : UINT_MAX);
        if (!lane) {
            size_t at = (size_t)(first + i) * groups_n + block;
            AT(float, scratch_scores)[at] = high;
            AT(uint, scratch_ids)[at] = winner;
        }
    }
}

WG(32) __kernel void w4a8_fused_qkv_dash_batched(IN(a8), IN(a_scale), IN(x_f16), IN(wq), IN(wk), IN(wv),
                                                IN(wdq), IN(wdk), OUT(q), OUT(k), OUT(v),
                                                OUT(index_q), OUT(index_k), uint R, uint K)
{
    uint group = get_group_id(0), first = group / 512 * 16, block = group % 512;
    uint length = min(16u, R - first), lane = get_sub_group_local_id();
    __local float partials[4 * 16 * 8];
    if (block < 480) {
        __global const uchar *w = block < 160 ? AT(const uchar, wq)
                                 : block < 320 ? AT(const uchar, wk) : AT(const uchar, wv);
        __global half *y = block < 160 ? AT(half, q) : block < 320 ? AT(half, k) : AT(half, v);
        block %= 160;
        Tile sums = project(AT(const char, a8), AT(const float, a_scale), w, 0, 0, first, length, block, K, 4, 0);
        store_split(y, 0, first, length, block * 8 + lane, 1280, partials, sums, 0, (Tile){0}, false);
    } else {
        bool query = block < 496;
        uint col = (block % 16) * 8 + lane;
        __global const half *w = query ? AT(const half, wdq) : AT(const half, wdk);
        Tile sums = project_dash(AT(const half, x_f16), w, first, length, col, K);
        store_split(query ? 0 : AT(half, index_k), query ? AT(float, index_q) : 0,
                    first, length, col, 128, partials, sums, 0, (Tile){0}, false);
    }
}

static inline void gateup_activation_pair(__global const char *x, uint8 rows, uint length,
                                   uint base, int8 *first, int8 *second)
{
    int8 a = 0, b = 0;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        if (i < length) {
            int2 v = as_int2(intel_sub_group_block_read2((__global const uint *)(x + rows[i] + base)));
            a[i] = v.x;
            b[i] = v.y;
        }
    }
    *first = a;
    *second = b;
}

static inline float8 project_pair(int8 a, int8 b, uchar16 w0, uchar16 w1, float8 scales, float scale)
{
    int8 dot = intel_sub_group_i8_i8_matrix_mad_k32(a, unpack_weight(w0), (int8)(0));
    dot = intel_sub_group_i8_i8_matrix_mad_k32(b, unpack_weight(w1), dot);
    return convert_float8(dot) * (scales * scale);
}

static inline void project_gateup(__global const char *x, __global const float *scales,
                                  __global const uchar *w, __global const uchar *up,
                                  __global const uint *src, uint first, uint length,
                                  uint block, uint K, uint N, __global half *y,
                                  __local float *gate_parts, __local float *up_parts,
                                  __local uint *rows, __local float *row_scales)
{
    uint lane = get_sub_group_local_id(), split = get_sub_group_id(), lid = get_local_id(0);
    uint groups = (K + 63) / 64, slices = (length + 7) / 8;
    if (lid < slices * 8) {
        uint source = src && lid < length ? src[first + lid] : first + lid;
        rows[lid] = lid < length ? source * K : 0;
        row_scales[lid] = lid < length ? scales[source] : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    bool packed = (K & 63) == 0 && ((ulong)x & 3) == 0;
    size_t offset = (size_t)block * groups * 272;
    for (uint i = 0; i < slices; ++i) {
        uint at = i * 32 + lid;
        vstore8((float8)(0.0f), at, gate_parts);
        vstore8((float8)(0.0f), at, up_parts);
    }
    for (uint g = groups * split / 4, end = groups * (split + 1) / 4; g < end; ++g) {
        size_t at = offset + g * 272;
        float scale = vload_half(lane, (__global const half *)(w + at));
        float up_scale = vload_half(lane, (__global const half *)(up + at));
        uchar16 w0 = intel_sub_group_block_read_uc16(w + at + 16);
        uchar16 w1 = intel_sub_group_block_read_uc16(w + at + 144);
        uchar16 u0 = intel_sub_group_block_read_uc16(up + at + 16);
        uchar16 u1 = intel_sub_group_block_read_uc16(up + at + 144);
        #pragma unroll 1
        for (uint i = 0; i < slices; ++i) {
            uint count = min(length - i * 8, 8u), base = g * 64;
            uint8 offsets = vload8(i, rows);
            float8 values = vload8(i, row_scales);
            int8 a, b;
            if (packed)
                gateup_activation_pair(x, offsets, count, base, &a, &b);
            else {
                a = i8_fragment(x, offsets, count, base + 4 * lane, K);
                b = i8_fragment(x, offsets, count, base + 32 + 4 * lane, K);
            }
            float8 gate = project_pair(a, b, w0, w1, values, scale);
            float8 up_delta = project_pair(a, b, u0, u1, values, up_scale);
            uint index = i * 32 + lid;
            vstore8(vload8(index, gate_parts) + gate, index, gate_parts);
            vstore8(vload8(index, up_parts) + up_delta, index, up_parts);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint col = block * 8 + lane;
    if (col < N) {
        for (uint i = split; i < length; i += 4) {
            uint at = ((i / 8) * 32 + lane) * 8 + i % 8;
            half gate = convert_half_rte(((gate_parts[at] + gate_parts[at + 64]) + gate_parts[at + 128]) + gate_parts[at + 192]);
            half up = convert_half_rte(((up_parts[at] + up_parts[at + 64]) + up_parts[at + 128]) + up_parts[at + 192]);
            float g = (float)gate;
            half silu = convert_half_rte(g / (1.0f + exp(-g)));
            y[(size_t)(first + i) * N + col] = convert_half_rte((float)silu * (float)up);
        }
    }
}

WG(32) __kernel void w4a8_fused_gateup_swiglu_batched(IN(a8), IN(a_scale), IN(wg), IN(wu), OUT(y), uint R, uint N, uint K)
{
    uint blocks = (N + 7) / 8, group = get_group_id(0);
    uint first = group / blocks * 16, block = group % blocks, length = min(16u, R - first);
    __local float gate_parts[4 * 16 * 8], up_parts[4 * 16 * 8], row_scales[16];
    __local uint rows[16];
    project_gateup(AT(const char, a8), AT(const float, a_scale), AT(const uchar, wg), AT(const uchar, wu),
                   0, first, length, block, K, N, AT(half, y), gate_parts, up_parts, rows, row_scales);
}

WG(32) __kernel void w4a8_moe_batched_xmx(IN(a8), IN(a_scale), IN(pool), IN(weight_offsets),
                                              IN(bucket_offsets), IN(bucket_src), OUT(y),
                                              uint R, uint N, uint K, uint gathered)
{
    uint blocks = (N + 7) / 8, group = get_group_id(0), expert = group / blocks, block = group % blocks;
    __global const uint *offsets = AT(const uint, bucket_offsets);
    uint start = offsets[expert], end = min(offsets[expert + 1], R * 6);
    if (start >= end)
        return;
    __global const uchar *w = AT(const uchar, pool) + AT(const ulong, weight_offsets)[expert];
    __global const uint *src = gathered ? 0 : AT(const uint, bucket_src);
    uint col = block * 8 + get_sub_group_local_id();
    __local float partials[2][4 * 16 * 8];
    for (uint first = start, bank = 0; first < end; first += 16, bank ^= 1) {
        uint length = min(16u, end - first);
        Tile sums = project(AT(const char, a8), AT(const float, a_scale), w, 0, src, first, length, block, K, 4, 0);
        store_split(AT(half, y), 0, first, length, col, N, partials[bank],
                    sums, 0, (Tile){0}, false);
    }
}

WG(32) __kernel void w4a8_moe_compact_batched_xmx(IN(a8), IN(a_scale), IN(pool), IN(weight_offsets),
                                              IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                              uint R, uint N, uint K, uint gathered)
{
    uint blocks = (N + 7) / 8, group = get_group_id(0), block = group % blocks;
    uint active = group / blocks;
    if (active >= AT(const uint, active_count)[0])
        return;
    uint expert = AT(const uint, active_experts)[active];
    __global const uint *offsets = AT(const uint, bucket_offsets);
    uint start = offsets[expert], end = min(offsets[expert + 1], R * 6);
    if (start >= end)
        return;
    __global const uchar *w = AT(const uchar, pool) + AT(const ulong, weight_offsets)[expert];
    __global const uint *src = gathered ? 0 : AT(const uint, bucket_src);
    uint col = block * 8 + get_sub_group_local_id();
    __local float partials[2][4 * 16 * 8];
    for (uint first = start, bank = 0; first < end; first += 16, bank ^= 1) {
        uint length = min(16u, end - first);
        Tile sums = project(AT(const char, a8), AT(const float, a_scale), w, 0, src, first, length, block, K, 4, 0);
        store_split(AT(half, y), 0, first, length, col, N, partials[bank],
                    sums, 0, (Tile){0}, false);
    }
}

static inline void moe_project_gateup(__global const char *x, __global const float *scales,
                                      __global const uchar *w, __global const uchar *up,
                                      __global const uint *offsets, __global const uint *src,
                                      __global half *y, uint expert, uint block, uint R, uint N, uint K,
                                      __local float *gate_parts, __local float *up_parts,
                                      __local uint *rows, __local float *row_scales)
{
    uint start = offsets[expert], end = min(offsets[expert + 1], R * 6);
    for (uint first = start; first < end; first += 32) {
        project_gateup(x, scales, w, up, src, first, min(32u, end - first),
                       block, K, N, y, gate_parts, up_parts, rows, row_scales);
        if (end - first > 32)
            barrier(CLK_LOCAL_MEM_FENCE);
    }
}

WG(32) __kernel void w4a8_moe_fused_gateup_swiglu(IN(a8), IN(a_scale), IN(pool), IN(gate_offsets), IN(up_offsets),
                                          IN(bucket_offsets), IN(bucket_src), OUT(y),
                                          uint R, uint N, uint K)
{
    uint blocks = (N + 7) / 8, group = get_group_id(0);
    uint expert = group / blocks;
    __local float gate_parts[4 * 32 * 8], up_parts[4 * 32 * 8], row_scales[32];
    __local uint rows[32];
    __global const uchar *weights = AT(const uchar, pool);
    moe_project_gateup(AT(const char, a8), AT(const float, a_scale),
                       weights + AT(const ulong, gate_offsets)[expert],
                       weights + AT(const ulong, up_offsets)[expert], AT(const uint, bucket_offsets),
                       AT(const uint, bucket_src), AT(half, y), expert, group % blocks, R, N, K,
                       gate_parts, up_parts, rows, row_scales);
}

WG(32) __kernel void w4a8_moe_compact_gateup_swiglu(IN(a8), IN(a_scale), IN(pool), IN(gate_offsets), IN(up_offsets),
                                          IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                          uint R, uint N, uint K)
{
    uint blocks = (N + 7) / 8, group = get_group_id(0);
    uint active = group / blocks;
    if (active >= AT(const uint, active_count)[0])
        return;
    uint expert = AT(const uint, active_experts)[active];
    __local float gate_parts[4 * 32 * 8], up_parts[4 * 32 * 8], row_scales[32];
    __local uint rows[32];
    __global const uchar *weights = AT(const uchar, pool);
    moe_project_gateup(AT(const char, a8), AT(const float, a_scale),
                       weights + AT(const ulong, gate_offsets)[expert],
                       weights + AT(const ulong, up_offsets)[expert], AT(const uint, bucket_offsets),
                       AT(const uint, bucket_src), AT(half, y), expert, group % blocks, R, N, K,
                       gate_parts, up_parts, rows, row_scales);
}

static inline float absmax8(float8 values)
{
    float4 high = fmax(fabs(values.lo), fabs(values.hi));
    return fmax(fmax(high.x, high.y), fmax(high.z, high.w));
}

static inline void quantize_row(__global const half *values, __global char *codes,
                                __global float *out_scale, uint K, __local float *maxima)
{
    uint lid = get_local_id(0), lane = get_sub_group_local_id();
    uint aligned = K & ~7u;
    float high = 0.0f;
    for (uint i = lid * 8; i < aligned; i += 512)
        high = fmax(high, absmax8(vload_half8(0, values + i)));
    if (aligned + lid < K)
        high = fmax(high, fabs((float)values[aligned + lid]));
    high = sub_group_reduce_max(high);
    if (!lane)
        maxima[get_sub_group_id()] = high;
    barrier(CLK_LOCAL_MEM_FENCE);
    float scale = sub_group_reduce_max(maxima[lane]) / 127.0f;
    if (!lid)
        *out_scale = scale;
    for (uint i = lid * 8; i < aligned; i += 512) {
        char8 quantized = scale == 0.0f ? (char8)(0) :
            convert_char8(clamp(rint(vload_half8(0, values + i) / scale), (float8)(-127.0f), (float8)(127.0f)));
        vstore8(quantized, 0, codes + i);
    }
    uint tail = aligned + lid;
    if (tail < K)
        codes[tail] = scale == 0.0f ? 0 : convert_char(clamp(rint((float)values[tail] / scale), -127.0f, 127.0f));
}

WG(64) __kernel void quantize_rows_i8(IN(x), OUT(a8), OUT(a_scale), uint R, uint K)
{
    uint row = get_group_id(0);
    if (row >= R)
        return;
    size_t at = (size_t)row * K;
    __local float maxima[8];
    quantize_row(AT(const half, x) + at, AT(char, a8) + at, AT(float, a_scale) + row, K, maxima);
}

WG(64) __kernel void quantize_dual_rows_i8(IN(x_a), OUT(a8_a), OUT(scale_a), uint rows_a, uint k_a,
                                          IN(x_b), OUT(a8_b), OUT(scale_b), uint rows_b, uint k_b)
{
    uint row = get_group_id(0);
    __local float maxima[8];
    if (row < rows_a) {
        size_t at = (size_t)row * k_a;
        quantize_row(AT(const half, x_a) + at, AT(char, a8_a) + at, AT(float, scale_a) + row, k_a, maxima);
    } else if (row - rows_a < rows_b) {
        row -= rows_a;
        size_t at = (size_t)row * k_b;
        quantize_row(AT(const half, x_b) + at, AT(char, a8_b) + at, AT(float, scale_b) + row, k_b, maxima);
    }
}
