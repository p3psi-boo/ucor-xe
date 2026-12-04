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

static inline int8 weight_fragment(uchar8 bytes, half scale)
{
    int8 fragment;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        uint byte = bytes[i];
        int2 q = (int2)((byte & 15) ^ 8, (byte >> 4) ^ 8) - 8;
        fragment[i] = as_int(scale * convert_half2(q));
    }
    return fragment;
}

static inline int8 weight_fragment_w2(uchar4 bytes, half scale)
{
    int8 fragment;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint byte = bytes[i];
        int4 q = convert_int4((((uint4)(byte) >> (uint4)(0, 2, 4, 6)) & 3) ^ 2) - 2;
        half4 w = scale * convert_half4(q);
        fragment[2 * i] = as_int(w.lo);
        fragment[2 * i + 1] = as_int(w.hi);
    }
    return fragment;
}

static inline void activation_pair(__global const half *x, uint8 rows, uint length,
                                   uint base, uint K, bool full, int8 *first, int8 *second)
{
    int8 a = 0, b = 0;
    if (full) {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            if (i < length) {
                int2 v = as_int2(intel_sub_group_block_read2((__global const uint *)(x + rows[i] + base)));
                a[i] = v.x;
                b[i] = v.y;
            }
        }
    } else {
        uint k = base + 2 * get_sub_group_local_id();
        a = f16_fragment(x, rows, length, k, K, false);
        b = f16_fragment(x, rows, length, k + 16, K, false);
    }
    *first = a;
    *second = b;
}

static inline size_t weight_data(uint N, uint K, uint bits)
{
    return bits ? ((size_t)((N + 7) / 8) * ((K + 63) / 64) * 16 + 255) & ~(size_t)255 : 0;
}

static inline Tile project(__global const half *x, __global const uchar *w,
                           __global const uchar *up, __global const uint *src,
                           uint first, uint length, uint block, uint K, uint splits, size_t data, uint bits, Tile *second)
{
    uint lane = get_sub_group_local_id(), sg = get_sub_group_id();
    uint length0 = min(length, 8u), length1 = length - length0;
    uint8 rows0 = row_offsets(src, first, length0, K);
    uint8 rows1 = row_offsets(src, first + 8, length1, K);
    bool aligned = (K & 63) == 0 && ((ulong)x & 3) == 0;
    uint groups = (K + 63) / 64, split = sg % splits;
    size_t offset = (size_t)block * groups;
    Tile acc = {0}, other = {0};
    for (uint g = groups * split / splits, end = groups * (split + 1) / splits; g < end; ++g) {
        size_t t = offset + g;
        size_t scale_at = bits ? t * 16 : t * 272;
        size_t payload_at = bits ? data + t * (bits * 64) : scale_at + 16;
        half scale = ((__global const half *)(w + scale_at))[lane];
        half scale_up = up ? ((__global const half *)(up + scale_at))[lane] : (half)0;
        #pragma unroll 1
        for (uint pair = 0; pair < 2; ++pair) {
            size_t at = payload_at + pair * (bits == 2 ? 64 : 128);
            uchar16 bytes = 0, bytes_up = 0;
            if (bits == 2) {
                bytes.lo = intel_sub_group_block_read_uc8(w + at);
                if (up)
                    bytes_up.lo = intel_sub_group_block_read_uc8(up + at);
            } else {
                bytes = intel_sub_group_block_read_uc16(w + at);
                if (up)
                    bytes_up = intel_sub_group_block_read_uc16(up + at);
            }
            int8 a00, a01, a10 = 0, a11 = 0;
            uint k = g * 64 + pair * 32;
            activation_pair(x, rows0, length0, k, K, aligned, &a00, &a01);
            if (length1)
                activation_pair(x, rows1, length1, k, K, aligned, &a10, &a11);
            #pragma unroll
            for (uint step = 0; step < 2; ++step) {
                int8 a0 = step ? a01 : a00;
                int8 b = bits == 2 ? weight_fragment_w2(step ? bytes.s4567 : bytes.s0123, scale)
                              : weight_fragment(step ? bytes.hi : bytes.lo, scale);
                acc.lo = intel_sub_group_f16_f16_matrix_mad_k16(a0, b, acc.lo);
                int8 b_up;
                if (up) {
                    b_up = bits == 2 ? weight_fragment_w2(step ? bytes_up.s4567 : bytes_up.s0123, scale_up)
                              : weight_fragment(step ? bytes_up.hi : bytes_up.lo, scale_up);
                    other.lo = intel_sub_group_f16_f16_matrix_mad_k16(a0, b_up, other.lo);
                }
                if (length1) {
                    int8 a1 = step ? a11 : a10;
                    acc.hi = intel_sub_group_f16_f16_matrix_mad_k16(a1, b, acc.hi);
                    if (up)
                        other.hi = intel_sub_group_f16_f16_matrix_mad_k16(a1, b_up, other.hi);
                }
            }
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

static inline void batched_xmx(__global const half *x, __global const uchar *w, __global half *y, uint R, uint N, uint K, uint bits, bool add,
                               __local float *partials)
{
    uint blocks = (N + 7) / 8, group = get_group_id(0);
    uint first = group / blocks * 16, block = group % blocks, length = min(16u, R - first);
    Tile sums = project(x, w, 0, 0, first, length, block, K, 4, weight_data(N, K, bits), bits, 0);
    store_split(y, 0, first, length, block * 8 + get_sub_group_local_id(), N,
                partials, sums, 0, (Tile){0}, add);
}

WG(32) __kernel void w4_batched_xmx(IN(x), IN(w), OUT(y), uint R, uint N, uint K)
{
    __local float partials[4 * 16 * 8];
    batched_xmx(AT(const half, x), AT(const uchar, w), AT(half, y), R, N, K, 0, false, partials);
}

WG(32) __kernel void w4_soa_batched_xmx(IN(x), IN(w), OUT(y), uint R, uint N, uint K)
{
    __local float partials[4 * 16 * 8];
    batched_xmx(AT(const half, x), AT(const uchar, w), AT(half, y), R, N, K, 4, false, partials);
}

WG(32) __kernel void w4_batched_xmx_add(IN(x), IN(w), OUT(y), uint R, uint N, uint K)
{
    __local float partials[4 * 16 * 8];
    batched_xmx(AT(const half, x), AT(const uchar, w), AT(half, y), R, N, K, 0, true, partials);
}

WG(32) __kernel void w4_soa_batched_xmx_add(IN(x), IN(w), OUT(y), uint R, uint N, uint K)
{
    __local float partials[4 * 16 * 8];
    batched_xmx(AT(const half, x), AT(const uchar, w), AT(half, y), R, N, K, 4, true, partials);
}

static inline void batched_lm_head_argmax(__global const half *x, __global const uchar *w, __global float *scratch_scores,
                               __global uint *scratch_ids, uint R, uint vocab, uint K, uint bits,
                               __local uint *ids, __local float *scores)
{
    uint groups_n = (vocab + 63) / 64, group = get_group_id(0);
    uint first = group / groups_n * 16, block = group % groups_n, length = min(16u, R - first);
    uint n = block * 8 + get_sub_group_id(), lane = get_sub_group_local_id(), col = n * 8 + lane;
    Tile sums = {0};
    if (n < (vocab + 7) / 8)
        sums = project(x, w, 0, 0, first, length, n, K, 1, weight_data(vocab, K, bits), bits, 0);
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

WG(64) __kernel void w4_batched_lm_head_argmax(IN(x), IN(w), OUT(scratch_scores),
                                               OUT(scratch_ids), uint R, uint vocab, uint K)
{
    __local uint ids[16 * 8];
    __local float scores[16 * 8];
    batched_lm_head_argmax(AT(const half, x), AT(const uchar, w), AT(float, scratch_scores), AT(uint, scratch_ids), R, vocab, K,
                 0, ids, scores);
}

WG(64) __kernel void w4_soa_batched_lm_head_argmax(IN(x), IN(w), OUT(scratch_scores),
                                               OUT(scratch_ids), uint R, uint vocab, uint K)
{
    __local uint ids[16 * 8];
    __local float scores[16 * 8];
    batched_lm_head_argmax(AT(const half, x), AT(const uchar, w), AT(float, scratch_scores), AT(uint, scratch_ids), R, vocab, K,
                 4, ids, scores);
}

static inline void fused_qkv_dash_batched(__global const half *x, __global const uchar *wq, __global const uchar *wk, __global const uchar *wv,
                               __global const half *wdq, __global const half *wdk, __global half *q,
                               __global half *k, __global half *v, __global float *index_q,
                               __global half *index_k, uint R, uint K, uint bits, __local float *partials)
{
    uint group = get_group_id(0), first = group / 512 * 16, block = group % 512;
    uint length = min(16u, R - first), lane = get_sub_group_local_id();
    if (block < 480) {
        __global const uchar *w = block < 160 ? wq
                                 : block < 320 ? wk : wv;
        __global half *y = block < 160 ? q : block < 320 ? k : v;
        block %= 160;
        Tile sums = project(x, w, 0, 0, first, length, block, K, 4, weight_data(1280, K, bits), bits, 0);
        store_split(y, 0, first, length, block * 8 + lane, 1280, partials, sums, 0, (Tile){0}, false);
    } else {
        bool query = block < 496;
        uint col = (block % 16) * 8 + lane;
        __global const half *w = query ? wdq : wdk;
        Tile sums = project_dash(x, w, first, length, col, K);
        store_split(query ? 0 : index_k, query ? index_q : 0,
                    first, length, col, 128, partials, sums, 0, (Tile){0}, false);
    }
}

WG(32) __kernel void w4_fused_qkv_dash_batched(IN(x), IN(wq), IN(wk), IN(wv),
                                                IN(wdq), IN(wdk), OUT(q), OUT(k), OUT(v),
                                                OUT(index_q), OUT(index_k), uint R, uint K)
{
    __local float partials[4 * 16 * 8];
    fused_qkv_dash_batched(AT(const half, x), AT(const uchar, wq), AT(const uchar, wk), AT(const uchar, wv), AT(const half, wdq),
                 AT(const half, wdk), AT(half, q), AT(half, k), AT(half, v), AT(float, index_q),
                 AT(half, index_k), R, K, 0, partials);
}

WG(32) __kernel void w4_soa_fused_qkv_dash_batched(IN(x), IN(wq), IN(wk), IN(wv),
                                                IN(wdq), IN(wdk), OUT(q), OUT(k), OUT(v),
                                                OUT(index_q), OUT(index_k), uint R, uint K)
{
    __local float partials[4 * 16 * 8];
    fused_qkv_dash_batched(AT(const half, x), AT(const uchar, wq), AT(const uchar, wk), AT(const uchar, wv), AT(const half, wdq),
                 AT(const half, wdk), AT(half, q), AT(half, k), AT(half, v), AT(float, index_q),
                 AT(half, index_k), R, K, 4, partials);
}

static inline void fused_gateup_swiglu_batched(__global const half *x, __global const uchar *wg, __global const uchar *wu, __global half *y, uint R,
                               uint N, uint K, uint bits, __local float *partials,
                               __local float *up_partials)
{
    uint blocks = (N + 7) / 8, group = get_group_id(0);
    uint first = group / blocks * 16, block = group % blocks, length = min(16u, R - first);
    Tile up;
    Tile sums = project(x, wg, wu, 0, first, length, block, K, 4, weight_data(N, K, bits), bits, &up);
    store_split(y, 0, first, length, block * 8 + get_sub_group_local_id(), N,
                partials, sums, up_partials, up, false);
}

WG(32) __kernel void w4_fused_gateup_swiglu_batched(IN(x), IN(wg), IN(wu), OUT(y), uint R, uint N, uint K)
{
    __local float partials[4 * 16 * 8], up_partials[4 * 16 * 8];
    fused_gateup_swiglu_batched(AT(const half, x), AT(const uchar, wg), AT(const uchar, wu), AT(half, y), R, N, K, 0, partials,
                 up_partials);
}

WG(32) __kernel void w4_soa_fused_gateup_swiglu_batched(IN(x), IN(wg), IN(wu), OUT(y), uint R, uint N, uint K)
{
    __local float partials[4 * 16 * 8], up_partials[4 * 16 * 8];
    fused_gateup_swiglu_batched(AT(const half, x), AT(const uchar, wg), AT(const uchar, wu), AT(half, y), R, N, K, 4, partials,
                 up_partials);
}

WG(32) __kernel void w4_moe_batched_xmx(IN(x), IN(pool), IN(weight_offsets),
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
        Tile sums = project(AT(const half, x), w, 0, src, first, length, block, K, 4, 0, 0, 0);
        store_split(AT(half, y), 0, first, length, col, N, partials[bank],
                    sums, 0, (Tile){0}, false);
    }
}

WG(32) __kernel void w4_moe_fused_gateup_swiglu(IN(x), IN(pool), IN(gate_offsets), IN(up_offsets),
                                              IN(bucket_offsets), IN(bucket_src), OUT(y),
                                              uint R, uint N, uint K)
{
    uint blocks = (N + 7) / 8, group = get_group_id(0), expert = group / blocks, block = group % blocks;
    __global const uint *offsets = AT(const uint, bucket_offsets);
    uint start = offsets[expert], end = min(offsets[expert + 1], R * 6);
    if (start >= end)
        return;
    __global const uchar *w = AT(const uchar, pool) + AT(const ulong, gate_offsets)[expert];
    __global const uchar *wu = AT(const uchar, pool) + AT(const ulong, up_offsets)[expert];
    __global const uint *src = AT(const uint, bucket_src);
    uint col = block * 8 + get_sub_group_local_id();
    __local float partials[2][4 * 16 * 8], up_banks[2][4 * 16 * 8];
    for (uint first = start, bank = 0; first < end; first += 16, bank ^= 1) {
        uint length = min(16u, end - first);
        Tile up;
        Tile sums = project(AT(const half, x), w, wu, src, first, length, block, K, 4, 0, 0, &up);
        store_split(AT(half, y), 0, first, length, col, N, partials[bank],
                    sums, up_banks[bank], up, false);
    }
}

static inline void moe_compact_gateup_swiglu(__global const half *x, __global const uchar *pool, __global const ulong *gate_offsets,
                               __global const ulong *up_offsets, __global const uint *bucket_offsets,
                               __global const uint *bucket_src, __global const uint *active_experts,
                               __global const uint *active_count, __global half *y, uint R, uint N,
                               uint K, uint bits, __local float (*partials)[4 * 16 * 8],
                               __local float (*up_banks)[4 * 16 * 8])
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
    __global const uchar *w = pool + gate_offsets[expert];
    __global const uchar *wu = pool + up_offsets[expert];
    __global const uint *src = bucket_src;
    uint col = block * 8 + get_sub_group_local_id();
    for (uint first = start, bank = 0; first < end; first += 16, bank ^= 1) {
        uint length = min(16u, end - first);
        Tile up;
        Tile sums = project(x, w, wu, src, first, length, block, K, 4, weight_data(N, K, bits), bits, &up);
        store_split(y, 0, first, length, col, N, partials[bank],
                    sums, up_banks[bank], up, false);
    }
}

WG(32) __kernel void w4_moe_compact_gateup_swiglu(IN(x), IN(pool), IN(gate_offsets), IN(up_offsets),
                                              IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                              uint R, uint N, uint K)
{
    __local float partials[2][4 * 16 * 8], up_banks[2][4 * 16 * 8];
    moe_compact_gateup_swiglu(AT(const half, x), AT(const uchar, pool), AT(const ulong, gate_offsets), AT(const ulong, up_offsets),
                 AT(const uint, bucket_offsets), AT(const uint, bucket_src),
                 AT(const uint, active_experts), AT(const uint, active_count), AT(half, y), R, N, K,
                 0, partials, up_banks);
}

WG(32) __kernel void w4_soa_moe_compact_gateup_swiglu(IN(x), IN(pool), IN(gate_offsets), IN(up_offsets),
                                              IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                              uint R, uint N, uint K)
{
    __local float partials[2][4 * 16 * 8], up_banks[2][4 * 16 * 8];
    moe_compact_gateup_swiglu(AT(const half, x), AT(const uchar, pool), AT(const ulong, gate_offsets), AT(const ulong, up_offsets),
                 AT(const uint, bucket_offsets), AT(const uint, bucket_src),
                 AT(const uint, active_experts), AT(const uint, active_count), AT(half, y), R, N, K,
                 4, partials, up_banks);
}

WG(32) __kernel void w2_soa_moe_compact_gateup_swiglu(IN(x), IN(pool), IN(gate_offsets), IN(up_offsets),
                                              IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                              uint R, uint N, uint K)
{
    __local float partials[2][4 * 16 * 8], up_banks[2][4 * 16 * 8];
    moe_compact_gateup_swiglu(AT(const half, x), AT(const uchar, pool), AT(const ulong, gate_offsets), AT(const ulong, up_offsets),
                 AT(const uint, bucket_offsets), AT(const uint, bucket_src),
                 AT(const uint, active_experts), AT(const uint, active_count), AT(half, y), R, N, K,
                 2, partials, up_banks);
}

static inline void moe_compact_batched_xmx(__global const half *x, __global const uchar *pool, __global const ulong *weight_offsets,
                               __global const uint *bucket_offsets, __global const uint *bucket_src,
                               __global const uint *active_experts, __global const uint *active_count,
                               __global half *y, uint R, uint N, uint K, uint gathered, uint bits,
                               __local float (*partials)[4 * 16 * 8])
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
        Tile sums = project(x, w, 0, src, first, length, block, K, 4, weight_data(N, K, bits), bits, 0);
        store_split(y, 0, first, length, col, N, partials[bank],
                    sums, 0, (Tile){0}, false);
    }
}

WG(32) __kernel void w4_moe_compact_batched_xmx(IN(x), IN(pool), IN(weight_offsets),
                                              IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                              uint R, uint N, uint K, uint gathered)
{
    __local float partials[2][4 * 16 * 8];
    moe_compact_batched_xmx(AT(const half, x), AT(const uchar, pool), AT(const ulong, weight_offsets), AT(const uint, bucket_offsets),
                 AT(const uint, bucket_src), AT(const uint, active_experts), AT(const uint, active_count),
                 AT(half, y), R, N, K, gathered, 0, partials);
}

WG(32) __kernel void w4_soa_moe_compact_batched_xmx(IN(x), IN(pool), IN(weight_offsets),
                                              IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                              uint R, uint N, uint K, uint gathered)
{
    __local float partials[2][4 * 16 * 8];
    moe_compact_batched_xmx(AT(const half, x), AT(const uchar, pool), AT(const ulong, weight_offsets), AT(const uint, bucket_offsets),
                 AT(const uint, bucket_src), AT(const uint, active_experts), AT(const uint, active_count),
                 AT(half, y), R, N, K, gathered, 4, partials);
}

WG(32) __kernel void w2_soa_moe_compact_batched_xmx(IN(x), IN(pool), IN(weight_offsets),
                                              IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                              uint R, uint N, uint K, uint gathered)
{
    __local float partials[2][4 * 16 * 8];
    moe_compact_batched_xmx(AT(const half, x), AT(const uchar, pool), AT(const ulong, weight_offsets), AT(const uint, bucket_offsets),
                 AT(const uint, bucket_src), AT(const uint, active_experts), AT(const uint, active_count),
                 AT(half, y), R, N, K, gathered, 2, partials);
}

static inline void gemm_f16(__global const half *x, __global const uchar *w,
                            __global const half *bias, __global half *y, uint M, uint N, uint K)
{
    uint group = get_group_id(0), sg = get_sub_group_id(), blocks = (N + 31) / 32;
    uint first = group / blocks * 16 + (sg / 4) * 8, block = group % blocks * 4 + sg % 4;
    if (first >= M || block >= (N + 7) / 8)
        return;
    uint length = min(8u, M - first), col = block * 8 + get_sub_group_local_id();
    Tile sums = project(x, w, 0, 0, first, length, block, K, 1, weight_data(N, K, 4), 4, 0);
    if (col < N) {
        float offset = bias ? (float)bias[col] : 0.0f;
        for (uint i = 0; i < length; ++i)
            y[(size_t)(first + i) * N + col] = convert_half_rte(sums.lo[i] + offset);
    }
}

WG(64) __kernel void w4_soa_gemm_bias_f16(IN(x), IN(w), IN(bias), OUT(y), uint M, uint N, uint K)
{
    gemm_f16(AT(const half, x), AT(const uchar, w), AT(const half, bias), AT(half, y), M, N, K);
}

WG(64) __kernel void w4_soa_gemm_f16(IN(x), IN(w), OUT(y), uint M, uint N, uint K)
{
    gemm_f16(AT(const half, x), AT(const uchar, w), 0, AT(half, y), M, N, K);
}
