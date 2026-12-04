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

static inline int8 weight_fragment(__global const uchar *payload, uint bits)
{
    uint8 q;
    if (bits == 2) {
        uint8 bytes = convert_uint8(intel_sub_group_block_read_uc8(payload));
        q = (bytes | (bytes << 6) | (bytes << 12) | (bytes << 18)) & 0x03030303u;
        q |= ((q & 0x02020202u) >> 1) * 0xfcu;
    } else {
        uint8 bytes = convert_uint8(as_ushort8(intel_sub_group_block_read_uc16(payload)));
        q = (bytes & 0x000fu) | ((bytes & 0x00f0u) << 4)
          | ((bytes & 0x0f00u) << 8) | ((bytes & 0xf000u) << 12);
        q |= ((q & 0x08080808u) >> 3) * 0xf0u;
    }
    return as_int8(q);
}

static inline void activation_pair(__global const char *x, uint8 rows, uint length,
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

static inline size_t weight_data(uint N, uint K, uint bits)
{
    return bits ? ((size_t)((N + 7) / 8) * ((K + 63) / 64) * 16 + 255) & ~(size_t)255 : 0;
}

static inline Tile project(__global const char *x, __global const float *scales, __global const uchar *w,
                           __global const uchar *up, __global const uint *src,
                           uint first, uint length, uint block, uint K, uint split, uint splits,
                           size_t data, uint bits, Tile *second)
{
    uint lane = get_sub_group_local_id();
    uint length0 = min(length, 8u), length1 = length - length0;
    uint8 rows0 = row_offsets(src, first, length0, K);
    uint8 rows1 = row_offsets(src, first + 8, length1, K);
    float8 scales0 = load_scales(scales, src, first, length0);
    float8 scales1 = load_scales(scales, src, first + 8, length1);
    bool packed = (K & 63) == 0 && ((ulong)x & 3) == 0;
    uint groups = (K + 63) / 64;
    size_t offset = (size_t)block * groups;
    Tile acc = {0}, other = {0};
    for (uint g = groups * split / splits, end = groups * (split + 1) / splits; g < end; ++g) {
        size_t t = offset + g;
        size_t scale_at = bits ? t * 16 : t * 272;
        size_t payload_at = bits ? data + t * (bits * 64) : scale_at + 16;
        float scale = ((__global const half *)(w + scale_at))[lane];
        float scale_up = up ? ((__global const half *)(up + scale_at))[lane] : 0.0f;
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
            int8 b = weight_fragment(w + payload_at + step * (bits == 2 ? 64 : 128), bits);
            dot0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b, dot0);
            int8 b_up;
            if (up) {
                b_up = weight_fragment(up + payload_at + step * (bits == 2 ? 64 : 128), bits);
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

static inline void save_rows(__local float *partials, float8 sums, uint row)
{
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        partials[(sg * 16 + row + i) * 8 + lane] = sums[i];
}

static inline float sum_partials(__local const float *partials, uint row, uint lane)
{
    uint at = row * 8 + lane;
    return ((partials[at] + partials[at + 128]) + partials[at + 256]) + partials[at + 384];
}

static inline half swiglu(half gate, half up)
{
    float g = (float)gate;
    half silu = convert_half_rte(g / (1.0f + exp(-g)));
    return convert_half_rte((float)silu * (float)up);
}

static inline void finish_split(__global half *y, __global float *y_f32, uint first, uint length,
                                uint col, uint N, __local const float *partials,
                                __local const float *up_partials, bool add)
{
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
    if (col < N) {
        for (uint i = sg; i < length; i += 4) {
            size_t at = (size_t)(first + i) * N + col;
            half result = convert_half_rte(sum_partials(partials, i, lane));
            if (up_partials)
                result = swiglu(result, convert_half_rte(sum_partials(up_partials, i, lane)));
            if (y_f32)
                y_f32[at] = (float)result;
            else
                y[at] = add ? convert_half_rte((float)y[at] + (float)result) : result;
        }
    }
}

static inline void store_split(__global half *y, __global float *y_f32, uint first, uint length,
                               uint col, uint N, __local float *partials, Tile sums, bool add)
{
    save_rows(partials, sums.lo, 0);
    save_rows(partials, sums.hi, 8);
    barrier(CLK_LOCAL_MEM_FENCE);
    finish_split(y, y_f32, first, length, col, N, partials, 0, add);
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

static inline void batched_xmx(__global const char *a8, __global const float *a_scale, __global const uchar *w, __global half *y, uint R,
                               uint N, uint K, uint bits, bool add, __local float *partials)
{
    uint blocks = (N + 7) / 8, group = get_group_id(0);
    uint first = group / blocks * 16, block = group % blocks, length = min(16u, R - first);
    Tile sums = project(a8, a_scale, w, 0, 0, first, length, block, K, get_sub_group_id(), 4,
                        weight_data(N, K, bits), bits, 0);
    store_split(y, 0, first, length, block * 8 + get_sub_group_local_id(), N,
                partials, sums, add);
}

WG(32) __kernel void w4a8_batched_xmx(IN(a8), IN(a_scale), IN(w), OUT(y), uint R, uint N, uint K)
{
    __local float partials[4 * 16 * 8];
    batched_xmx(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), AT(half, y), R, N, K, 0, false, partials);
}

WG(32) __kernel void w4a8_soa_batched_xmx(IN(a8), IN(a_scale), IN(w), OUT(y), uint R, uint N, uint K)
{
    __local float partials[4 * 16 * 8];
    batched_xmx(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), AT(half, y), R, N, K, 4, false, partials);
}

WG(32) __kernel void w4a8_batched_xmx_add(IN(a8), IN(a_scale), IN(w), OUT(y), uint R, uint N, uint K)
{
    __local float partials[4 * 16 * 8];
    batched_xmx(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), AT(half, y), R, N, K, 0, true, partials);
}

WG(32) __kernel void w4a8_soa_batched_xmx_add(IN(a8), IN(a_scale), IN(w), OUT(y), uint R, uint N, uint K)
{
    __local float partials[4 * 16 * 8];
    batched_xmx(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), AT(half, y), R, N, K, 4, true, partials);
}

static inline void batched_lm_head_argmax(__global const char *a8, __global const float *a_scale, __global const uchar *w,
                               __global float *scratch_scores, __global uint *scratch_ids, uint R,
                               uint vocab, uint K, uint bits, __local uint *ids, __local float *scores)
{
    uint groups_n = (vocab + 63) / 64, group = get_group_id(0);
    uint first = group / groups_n * 16, block = group % groups_n, length = min(16u, R - first);
    uint n = block * 8 + get_sub_group_id(), lane = get_sub_group_local_id(), col = n * 8 + lane;
    Tile sums = {0};
    if (n < (vocab + 7) / 8)
        sums = project(a8, a_scale, w, 0, 0, first, length, n, K, 0, 1, weight_data(vocab, K, bits), bits, 0);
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
            scratch_scores[at] = high;
            scratch_ids[at] = winner;
        }
    }
}

WG(64) __kernel void w4a8_batched_lm_head_argmax(IN(a8), IN(a_scale), IN(w), OUT(scratch_scores),
                                               OUT(scratch_ids), uint R, uint vocab, uint K)
{
    __local uint ids[16 * 8];
    __local float scores[16 * 8];
    batched_lm_head_argmax(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), AT(float, scratch_scores),
                 AT(uint, scratch_ids), R, vocab, K, 0, ids, scores);
}

WG(64) __kernel void w4a8_soa_batched_lm_head_argmax(IN(a8), IN(a_scale), IN(w), OUT(scratch_scores),
                                               OUT(scratch_ids), uint R, uint vocab, uint K)
{
    __local uint ids[16 * 8];
    __local float scores[16 * 8];
    batched_lm_head_argmax(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), AT(float, scratch_scores),
                 AT(uint, scratch_ids), R, vocab, K, 4, ids, scores);
}

static inline void fused_qkv_dash_batched(__global const char *a8, __global const float *a_scale, __global const half *x_f16,
                               __global const uchar *wq, __global const uchar *wk,
                               __global const uchar *wv, __global const half *wdq,
                               __global const half *wdk, __global half *q, __global half *k,
                               __global half *v, __global float *index_q, __global half *index_k, uint R,
                               uint K, uint bits, __local float *partials)
{
    uint group = get_group_id(0), first = group / 512 * 16, block = group % 512;
    uint length = min(16u, R - first), lane = get_sub_group_local_id();
    if (block < 480) {
        __global const uchar *w = block < 160 ? wq
                                 : block < 320 ? wk : wv;
        __global half *y = block < 160 ? q : block < 320 ? k : v;
        block %= 160;
        Tile sums = project(a8, a_scale, w, 0, 0, first, length, block, K, get_sub_group_id(), 4,
                            weight_data(1280, K, bits), bits, 0);
        store_split(y, 0, first, length, block * 8 + lane, 1280, partials, sums, false);
    } else {
        bool query = block < 496;
        uint col = (block % 16) * 8 + lane;
        __global const half *w = query ? wdq : wdk;
        Tile sums = project_dash(x_f16, w, first, length, col, K);
        store_split(query ? 0 : index_k, query ? index_q : 0,
                    first, length, col, 128, partials, sums, false);
    }
}

WG(32) __kernel void w4a8_fused_qkv_dash_batched(IN(a8), IN(a_scale), IN(x_f16), IN(wq), IN(wk), IN(wv),
                                                IN(wdq), IN(wdk), OUT(q), OUT(k), OUT(v),
                                                OUT(index_q), OUT(index_k), uint R, uint K)
{
    __local float partials[4 * 16 * 8];
    fused_qkv_dash_batched(AT(const char, a8), AT(const float, a_scale), AT(const half, x_f16), AT(const uchar, wq),
                 AT(const uchar, wk), AT(const uchar, wv), AT(const half, wdq), AT(const half, wdk),
                 AT(half, q), AT(half, k), AT(half, v), AT(float, index_q), AT(half, index_k), R, K,
                 0, partials);
}

WG(32) __kernel void w4a8_soa_fused_qkv_dash_batched(IN(a8), IN(a_scale), IN(x_f16), IN(wq), IN(wk), IN(wv),
                                                IN(wdq), IN(wdk), OUT(q), OUT(k), OUT(v),
                                                OUT(index_q), OUT(index_k), uint R, uint K)
{
    __local float partials[4 * 16 * 8];
    fused_qkv_dash_batched(AT(const char, a8), AT(const float, a_scale), AT(const half, x_f16), AT(const uchar, wq),
                 AT(const uchar, wk), AT(const uchar, wv), AT(const half, wdq), AT(const half, wdk),
                 AT(half, q), AT(half, k), AT(half, v), AT(float, index_q), AT(half, index_k), R, K,
                 4, partials);
}

static inline void project_gateup(__global const char *x, __global const float *scales,
                                  __global const uchar *w, __global const uchar *up,
                                  __global const uint *src, uint first, uint length,
                                  uint block, uint K, uint N, uint bits, __global half *y,
                                  __local float *gate_parts, __local float *up_parts)
{
    size_t data = weight_data(N, K, bits);
    uint col = block * 8 + get_sub_group_local_id();
    for (uint row = 0; row < length; row += 8) {
        uint count = min(8u, length - row);
        Tile up_acc;
        float8 gate_acc = project(x, scales, w, up, src, first + row, count, block, K, get_sub_group_id(), 4,
                                  data, bits, &up_acc).lo;
        save_rows(gate_parts, gate_acc, row);
        save_rows(up_parts, up_acc.lo, row);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    finish_split(y, 0, first, length, col, N, gate_parts, up_parts, false);
}

static inline void fused_gateup_swiglu_batched(__global const char *a8, __global const float *a_scale, __global const uchar *wg,
                               __global const uchar *wu, __global half *y, uint R, uint N, uint K,
                               uint bits, __local float *gate_parts, __local float *up_parts)
{
    uint blocks = (N + 7) / 8, group = get_group_id(0);
    uint first = group / blocks * 16, block = group % blocks, length = min(16u, R - first);
    project_gateup(a8, a_scale, wg, wu,
                   0, first, length, block, K, N, bits, y, gate_parts, up_parts);
}

WG(32) __kernel void w4a8_fused_gateup_swiglu_batched(IN(a8), IN(a_scale), IN(wg), IN(wu), OUT(y), uint R, uint N, uint K)
{
    __local float gate_parts[4 * 16 * 8], up_parts[4 * 16 * 8];
    fused_gateup_swiglu_batched(AT(const char, a8), AT(const float, a_scale), AT(const uchar, wg), AT(const uchar, wu), AT(half, y), R, N,
                 K, 0, gate_parts, up_parts);
}

WG(32) __kernel void w4a8_soa_fused_gateup_swiglu_batched(IN(a8), IN(a_scale), IN(wg), IN(wu), OUT(y), uint R, uint N, uint K)
{
    __local float gate_parts[4 * 16 * 8], up_parts[4 * 16 * 8];
    fused_gateup_swiglu_batched(AT(const char, a8), AT(const float, a_scale), AT(const uchar, wg), AT(const uchar, wu), AT(half, y), R, N,
                 K, 4, gate_parts, up_parts);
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
        Tile sums = project(AT(const char, a8), AT(const float, a_scale), w, 0, src, first, length, block, K,
                            get_sub_group_id(), 4, 0, 0, 0);
        store_split(AT(half, y), 0, first, length, col, N, partials[bank],
                    sums, false);
    }
}

static inline void moe_compact_batched_xmx(__global const char *a8, __global const float *a_scale, __global const uchar *pool,
                               __global const ulong *weight_offsets, __global const uint *bucket_offsets,
                               __global const uint *bucket_src, __global const uint *active_experts,
                               __global const uint *active_count, __global half *y, uint R, uint N,
                               uint K, uint gathered, uint bits, __local float (*partials)[4 * 16 * 8])
{
    uint blocks = (N + 7) / 8, group = get_group_id(0), block = group % blocks;
    uint active = group / blocks;
    if (active >= active_count[0])
        return;
    uint expert = active_experts[active];
    __global const uint *offsets = bucket_offsets;
    uint start = offsets[expert], end = min(offsets[expert + 1], R * 6);
    if (start >= end)
        return;
    __global const uchar *w = pool + weight_offsets[expert];
    __global const uint *src = gathered ? 0 : bucket_src;
    uint col = block * 8 + get_sub_group_local_id();
    for (uint first = start, bank = 0; first < end; first += 16, bank ^= 1) {
        uint length = min(16u, end - first);
        Tile sums = project(a8, a_scale, w, 0, src, first, length, block, K, get_sub_group_id(), 4,
                            weight_data(N, K, bits), bits, 0);
        store_split(y, 0, first, length, col, N, partials[bank],
                    sums, false);
    }
}

WG(32) __kernel void w4a8_moe_compact_batched_xmx(IN(a8), IN(a_scale), IN(pool), IN(weight_offsets),
                                              IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                              uint R, uint N, uint K, uint gathered)
{
    __local float partials[2][4 * 16 * 8];
    moe_compact_batched_xmx(AT(const char, a8), AT(const float, a_scale), AT(const uchar, pool), AT(const ulong, weight_offsets),
                 AT(const uint, bucket_offsets), AT(const uint, bucket_src),
                 AT(const uint, active_experts), AT(const uint, active_count), AT(half, y), R, N, K,
                 gathered, 0, partials);
}

WG(32) __kernel void w4a8_soa_moe_compact_batched_xmx(IN(a8), IN(a_scale), IN(pool), IN(weight_offsets),
                                              IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                              uint R, uint N, uint K, uint gathered)
{
    __local float partials[2][4 * 16 * 8];
    moe_compact_batched_xmx(AT(const char, a8), AT(const float, a_scale), AT(const uchar, pool), AT(const ulong, weight_offsets),
                 AT(const uint, bucket_offsets), AT(const uint, bucket_src),
                 AT(const uint, active_experts), AT(const uint, active_count), AT(half, y), R, N, K,
                 gathered, 4, partials);
}

WG(32) __kernel void w2a8_soa_moe_compact_batched_xmx(IN(a8), IN(a_scale), IN(pool), IN(weight_offsets),
                                              IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                              uint R, uint N, uint K, uint gathered)
{
    __local float partials[2][4 * 16 * 8];
    moe_compact_batched_xmx(AT(const char, a8), AT(const float, a_scale), AT(const uchar, pool), AT(const ulong, weight_offsets),
                 AT(const uint, bucket_offsets), AT(const uint, bucket_src),
                 AT(const uint, active_experts), AT(const uint, active_count), AT(half, y), R, N, K,
                 gathered, 2, partials);
}

static inline void moe_project_gateup(__global const char *x, __global const float *scales,
                                      __global const uchar *w, __global const uchar *up,
                                      __global const uint *offsets, __global const uint *src,
                                      __global half *y, uint expert, uint block, uint R, uint N, uint K, uint bits,
                                      __local float (*gate_parts)[4 * 16 * 8],
                                      __local float (*up_parts)[4 * 16 * 8])
{
    uint start = offsets[expert], end = min(offsets[expert + 1], R * 6);
    for (uint first = start, bank = 0; first < end; first += 16, bank ^= 1) {
        project_gateup(x, scales, w, up, src, first, min(16u, end - first),
                       block, K, N, bits, y, gate_parts[bank], up_parts[bank]);
    }
}

WG(32) __kernel void w4a8_moe_fused_gateup_swiglu(IN(a8), IN(a_scale), IN(pool), IN(gate_offsets), IN(up_offsets),
                                          IN(bucket_offsets), IN(bucket_src), OUT(y),
                                          uint R, uint N, uint K)
{
    uint blocks = (N + 7) / 8, group = get_group_id(0);
    uint expert = group / blocks;
    __local float gate_parts[2][4 * 16 * 8], up_parts[2][4 * 16 * 8];
    __global const uchar *weights = AT(const uchar, pool);
    moe_project_gateup(AT(const char, a8), AT(const float, a_scale),
                       weights + AT(const ulong, gate_offsets)[expert],
                       weights + AT(const ulong, up_offsets)[expert], AT(const uint, bucket_offsets),
                       AT(const uint, bucket_src), AT(half, y), expert, group % blocks, R, N, K, 0,
                       gate_parts, up_parts);
}

static inline void moe_compact_gateup_swiglu(__global const char *a8, __global const float *a_scale, __global const uchar *pool,
                               __global const ulong *gate_offsets, __global const ulong *up_offsets,
                               __global const uint *bucket_offsets, __global const uint *bucket_src,
                               __global const uint *active_experts, __global const uint *active_count,
                               __global half *y, uint R, uint N, uint K, uint bits,
                               __local float (*gate_parts)[4 * 16 * 8],
                               __local float (*up_parts)[4 * 16 * 8])
{
    uint blocks = (N + 7) / 8, group = get_group_id(0);
    uint active = group / blocks;
    if (active >= active_count[0])
        return;
    uint expert = active_experts[active];
    __global const uchar *weights = pool;
    moe_project_gateup(a8, a_scale,
                       weights + gate_offsets[expert],
                       weights + up_offsets[expert], bucket_offsets,
                       bucket_src, y, expert, group % blocks, R, N, K, bits,
                       gate_parts, up_parts);
}

WG(32) __kernel void w4a8_moe_compact_gateup_swiglu(IN(a8), IN(a_scale), IN(pool), IN(gate_offsets), IN(up_offsets),
                                          IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                          uint R, uint N, uint K)
{
    __local float gate_parts[2][4 * 16 * 8], up_parts[2][4 * 16 * 8];
    moe_compact_gateup_swiglu(AT(const char, a8), AT(const float, a_scale), AT(const uchar, pool), AT(const ulong, gate_offsets),
                 AT(const ulong, up_offsets), AT(const uint, bucket_offsets), AT(const uint, bucket_src),
                 AT(const uint, active_experts), AT(const uint, active_count), AT(half, y), R, N, K,
                 0, gate_parts, up_parts);
}

WG(32) __kernel void w4a8_soa_moe_compact_gateup_swiglu(IN(a8), IN(a_scale), IN(pool), IN(gate_offsets), IN(up_offsets),
                                          IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                          uint R, uint N, uint K)
{
    __local float gate_parts[2][4 * 16 * 8], up_parts[2][4 * 16 * 8];
    moe_compact_gateup_swiglu(AT(const char, a8), AT(const float, a_scale), AT(const uchar, pool), AT(const ulong, gate_offsets),
                 AT(const ulong, up_offsets), AT(const uint, bucket_offsets), AT(const uint, bucket_src),
                 AT(const uint, active_experts), AT(const uint, active_count), AT(half, y), R, N, K,
                 4, gate_parts, up_parts);
}

WG(32) __kernel void w2a8_soa_moe_compact_gateup_swiglu(IN(a8), IN(a_scale), IN(pool), IN(gate_offsets), IN(up_offsets),
                                          IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                          uint R, uint N, uint K)
{
    __local float gate_parts[2][4 * 16 * 8], up_parts[2][4 * 16 * 8];
    moe_compact_gateup_swiglu(AT(const char, a8), AT(const float, a_scale), AT(const uchar, pool), AT(const ulong, gate_offsets),
                 AT(const ulong, up_offsets), AT(const uint, bucket_offsets), AT(const uint, bucket_src),
                 AT(const uint, active_experts), AT(const uint, active_count), AT(half, y), R, N, K,
                 2, gate_parts, up_parts);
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

static inline float8 project_wide(__global const char *a8, __global const float *a_scale,
                                  __global const uchar *w, __global const uchar *up,
                                  uint first, uint length, uint block, uint K, uint N, uint bits, float8 *up_sum)
{
    size_t data = weight_data(N, K, bits);
    float8 sum = 0, other = 0;
    for (uint split = 0; split < 4; ++split) {
        Tile up_part;
        float8 part = project(a8, a_scale, w, up, 0, first, length, block, K, split, 4,
                              data, bits, &up_part).lo;
        sum = split == 0 ? part : sum + part;
        if (up_sum)
            other = split == 0 ? up_part.lo : other + up_part.lo;
    }
    if (up_sum)
        *up_sum = other;
    return sum;
}

static inline void batched_xmx_wide(__global const char *a8, __global const float *a_scale,
                                   __global const uchar *w, __global half *y,
                                   uint R, uint N, uint K, uint bits, bool add)
{
    uint blocks = (N + 31) / 32, group = get_group_id(0);
    uint first = group / blocks * 8, block = group % blocks * 4 + get_sub_group_id();
    if (first >= R || block >= (N + 7) / 8)
        return;
    uint length = min(8u, R - first), col = block * 8 + get_sub_group_local_id();
    float8 acc = project_wide(a8, a_scale, w, 0, first, length, block, K, N, bits, 0);
    if (col < N) {
        for (uint i = 0; i < length; ++i) {
            size_t at = (size_t)(first + i) * N + col;
            half result = convert_half_rte(acc[i]);
            y[at] = add ? convert_half_rte((float)y[at] + (float)result) : result;
        }
    }
}

static inline void fused_gateup_swiglu_wide(__global const char *a8, __global const float *a_scale,
                                          __global const uchar *wg, __global const uchar *wu, __global half *y,
                                          uint R, uint N, uint K, uint bits)
{
    uint blocks = (N + 31) / 32, group = get_group_id(0);
    uint first = group / blocks * 8, block = group % blocks * 4 + get_sub_group_id();
    if (first >= R || block >= (N + 7) / 8)
        return;
    uint length = min(8u, R - first), col = block * 8 + get_sub_group_local_id();
    float8 up;
    float8 gate = project_wide(a8, a_scale, wg, wu, first, length, block, K, N, bits, &up);
    if (col < N) {
        for (uint i = 0; i < length; ++i)
            y[(size_t)(first + i) * N + col] = swiglu(convert_half_rte(gate[i]), convert_half_rte(up[i]));
    }
}

WG(32) __kernel void w4a8_batched_xmx_wide(IN(a8), IN(a_scale), IN(w), OUT(y), uint R, uint N, uint K)
{
    batched_xmx_wide(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), AT(half, y), R, N, K, 0, false);
}

WG(32) __kernel void w4a8_batched_xmx_add_wide(IN(a8), IN(a_scale), IN(w), OUT(y), uint R, uint N, uint K)
{
    batched_xmx_wide(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), AT(half, y), R, N, K, 0, true);
}

WG(32) __kernel void w4a8_fused_gateup_swiglu_wide(IN(a8), IN(a_scale), IN(wg), IN(wu), OUT(y), uint R, uint N, uint K)
{
    fused_gateup_swiglu_wide(AT(const char, a8), AT(const float, a_scale), AT(const uchar, wg), AT(const uchar, wu),
                            AT(half, y), R, N, K, 0);
}

WG(32) __kernel void w4a8_soa_batched_xmx_wide(IN(a8), IN(a_scale), IN(w), OUT(y), uint R, uint N, uint K)
{
    batched_xmx_wide(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), AT(half, y), R, N, K, 4, false);
}

WG(32) __kernel void w4a8_soa_batched_xmx_add_wide(IN(a8), IN(a_scale), IN(w), OUT(y), uint R, uint N, uint K)
{
    batched_xmx_wide(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), AT(half, y), R, N, K, 4, true);
}

WG(32) __kernel void w4a8_soa_fused_gateup_swiglu_wide(IN(a8), IN(a_scale), IN(wg), IN(wu), OUT(y), uint R, uint N, uint K)
{
    fused_gateup_swiglu_wide(AT(const char, a8), AT(const float, a_scale), AT(const uchar, wg), AT(const uchar, wu),
                            AT(half, y), R, N, K, 4);
}
