#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL FP_CONTRACT OFF

#define WG(size) __attribute__((intel_reqd_sub_group_size(8))) __attribute__((reqd_work_group_size(size, 1, 1)))
#define IN(name) __global const uchar *name##_base, ulong name##_off
#define OUT(name) __global uchar *name##_base, ulong name##_off
#define AT(type, name) ((__global type *)(name##_base + name##_off))

#define XMX_ROWS 16
#define MOE_GATE_ROWS 32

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

static inline int8 unpack_weight_fast(uchar16 raw)
{
    uint8 n = convert_uint8(as_ushort8(raw));
    uint8 fields = (n & 0x000f) | ((n & 0x00f0) << 4) | ((n & 0x0f00) << 8) | ((n & 0xf000) << 12);
    return as_int8(((fields ^ 0x08080808u) + 0x78787878u) ^ 0x80808080u);
}

static inline int8 weight_fragment(__global const uchar *payload)
{
    return unpack_weight_fast(intel_sub_group_block_read_uc16(payload));
}

static inline void activation_pair(__global const char *x, uint8 rows, uint length,
                                   uint base, uint K, bool packed, bool bounded, int8 *first, int8 *second)
{
    if (!packed) {
        uint k = base + 4 * get_sub_group_local_id();
        *first = i8_fragment(x, rows, bounded ? length : 8, k, K);
        *second = i8_fragment(x, rows, bounded ? length : 8, k + 32, K);
        return;
    }
    int8 a = 0, b = 0;
    if (length == 1) {
        int2 v = as_int2(intel_sub_group_block_read2((__global const uint *)(x + rows.s0 + base)));
        a.s0 = v.x;
        b.s0 = v.y;
    } else {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            if (!bounded || i < length) {
                int2 v = as_int2(intel_sub_group_block_read2((__global const uint *)(x + rows[i] + base)));
                a[i] = v.x;
                b[i] = v.y;
            }
        }
    }
    *first = a;
    *second = b;
}

static inline size_t weight_data(uint N, uint K, bool soa)
{
    return soa ? ((size_t)((N + 7) / 8) * ((K + 63) / 64) * 16 + 255) & ~(size_t)255 : 0;
}

static inline __attribute__((always_inline)) void project(
    __global const char *x, __global const float *scales, __global const uchar *w, __global const uint *src,
    uint first, uint length, uint block, uint K, uint splits, bool soa, size_t data, float8 *acc)
{
    uint lane = get_sub_group_local_id(), split = get_sub_group_id() % splits;
    uint groups = (K + 63) / 64;
    size_t offset = (size_t)block * groups;
    bool packed = (K & 63) == 0 && ((ulong)x & 3) == 0;
    uint counts[2] = {min(length, 8u), length > 8 ? length - 8 : 0};
    uint8 rows[2] = {row_offsets(src, first, counts[0], K), row_offsets(src, first + 8, counts[1], K)};
    float8 row_scales[2] = {load_scales(scales, src, first, counts[0]), load_scales(scales, src, first + 8, counts[1])};
    acc[0] = 0.0f;
    acc[1] = 0.0f;
    for (uint g = groups * split / splits, end = groups * (split + 1) / splits; g < end; ++g) {
        size_t t = offset + g;
        size_t scale_at = soa ? t * 16 : t * 272;
        size_t payload_at = soa ? data + t * 256 : scale_at + 16;
        float scale = vload_half(lane, (__global const half *)(w + scale_at));
        int8 w0 = weight_fragment(w + payload_at);
        int8 w1 = weight_fragment(w + payload_at + 128);
        #pragma unroll
        for (uint i = 0; i < 2; ++i) {
            if (i * 8 < length) {
                int8 a, b;
                activation_pair(x, rows[i], counts[i], g * 64, K, packed, false, &a, &b);
                int8 dot = intel_sub_group_i8_i8_matrix_mad_k32(a, w0, (int8)(0));
                dot = intel_sub_group_i8_i8_matrix_mad_k32(b, w1, dot);
                acc[i] += convert_float8(dot) * (row_scales[i] * scale);
            }
        }
    }
}

static inline __attribute__((always_inline)) void project_dash(
    __global const half *x, __global const half *w, uint first, uint length, uint col, uint K,
    float8 *acc)
{
    uint lane = get_sub_group_local_id(), sg = get_sub_group_id();
    w += (size_t)col * K;
    uint groups = (K + 63) / 64;
    uint8 rows[XMX_ROWS / 8];
    #pragma unroll
    for (uint i = 0; i < XMX_ROWS / 8; ++i) {
        acc[i] = 0.0f;
        if (i * 8 < length)
            rows[i] = row_offsets(0, first + i * 8, min(length - i * 8, 8u), K);
    }
    for (uint k = groups * sg / 4 * 64, end = min(K, groups * (sg + 1) / 4 * 64); k < end; k += 16) {
        int8 b;
        if (k + 16 <= K)
            b = as_int8(vload16(0, w + k));
        else {
            #pragma unroll
            for (uint i = 0; i < 8; ++i)
                b[i] = f16_pair(w, k + 2 * i, K, false);
        }
        #pragma unroll
        for (uint i = 0; i < XMX_ROWS / 8; ++i) {
            if (i * 8 < length) {
                int8 a = f16_fragment(x, rows[i], min(length - i * 8, 8u), k + 2 * lane, K, true);
                acc[i] = intel_sub_group_f16_f16_matrix_mad_k16(a, b, acc[i]);
            }
        }
    }
}

static inline void save_partial(__local float *partials, float8 sums, uint slice)
{
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        partials[(sg * XMX_ROWS + slice * 8 + i) * 8 + lane] = sums[i];
}

static inline void store_split(__global half *y, __global float *y_f32, uint first, uint length,
                               uint col, uint N, __local const float *partials, bool add)
{
    barrier(CLK_LOCAL_MEM_FENCE);
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id(), stride = XMX_ROWS * 8;
    if (col < N) {
        for (uint i = sg; i < length; i += 4) {
            size_t at = (size_t)(first + i) * N + col;
            uint p = i * 8 + lane;
            half result = convert_half_rte(((partials[p] + partials[p + stride]) +
                                            partials[p + stride * 2]) + partials[p + stride * 3]);
            if (y_f32)
                y_f32[at] = (float)result;
            else
                y[at] = add ? convert_half_rte((float)y[at] + (float)result) : result;
        }
    }
}

static inline __attribute__((always_inline)) void project_split(
    __global const char *x, __global const float *scales, __global const uchar *w, __global const uint *src,
    uint first, uint length, uint block, uint K, uint N, bool soa, __local float *partials)
{
    size_t data = weight_data(N, K, soa);
    float8 acc[2];
    project(x, scales, w, src, first, length, block, K, 4, soa, data, acc);
    save_partial(partials, acc[0], 0);
    if (length > 8)
        save_partial(partials, acc[1], 1);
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

static inline __attribute__((always_inline)) void batched_xmx(__global const char *a8, __global const float *a_scale, __global const uchar *weights,
                               __global half *y, uint R, uint N, uint K, bool soa, bool add,
                               __local float *partials)
{
    uint blocks = (N + 7) / 8, group = get_group_id(0);
    uint first = group / blocks * XMX_ROWS, block = group % blocks, length = min((uint)XMX_ROWS, R - first);
    project_split(a8, a_scale, weights, 0, first, length, block, K, N, soa, partials);
    store_split(y, 0, first, length, block * 8 + get_sub_group_local_id(), N, partials, add);
}

WG(32) __kernel void w4a8_batched_xmx(IN(a8), IN(a_scale), IN(w), OUT(y), uint R, uint N, uint K)
{
    __local float partials[4 * XMX_ROWS * 8];
    batched_xmx(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), AT(half, y), R, N, K, false, false,
                partials);
}

WG(32) __kernel void w4a8_batched_xmx_add(IN(a8), IN(a_scale), IN(w), OUT(y), uint R, uint N, uint K)
{
    __local float partials[4 * XMX_ROWS * 8];
    batched_xmx(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), AT(half, y), R, N, K, false, true,
                partials);
}

WG(32) __kernel void w4a8_soa_batched_xmx(IN(a8), IN(a_scale), IN(w), OUT(y), uint R, uint N, uint K)
{
    __local float partials[4 * XMX_ROWS * 8];
    batched_xmx(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), AT(half, y), R, N, K, true, false,
                partials);
}

WG(32) __kernel void w4a8_soa_batched_xmx_add(IN(a8), IN(a_scale), IN(w), OUT(y), uint R, uint N, uint K)
{
    __local float partials[4 * XMX_ROWS * 8];
    batched_xmx(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w), AT(half, y), R, N, K, true, true,
                partials);
}

static inline __attribute__((always_inline)) void batched_lm_head_argmax(__global const char *a8, __global const float *a_scale,
                                          __global const uchar *weights, __global float *scratch_scores,
                                          __global uint *scratch_ids, uint R, uint vocab, uint K, bool soa,
                                          __local uint *ids, __local float *scores)
{
    uint groups_n = (vocab + 63) / 64, group = get_group_id(0);
    uint first = group / groups_n * XMX_ROWS, block = group % groups_n, length = min((uint)XMX_ROWS, R - first);
    uint n = block * 8 + get_sub_group_id(), lane = get_sub_group_local_id(), col = n * 8 + lane;
    size_t data = weight_data(vocab, K, soa);
    float8 acc[2] = {0};
    if (n < (vocab + 7) / 8)
        project(a8, a_scale, weights, 0, first, length, n, K, 1, soa, data, acc);
    head_scores(acc[0], col, vocab, 0, scores, ids);
    if (length > 8)
        head_scores(acc[1], col, vocab, 8, scores, ids);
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
    __local uint ids[XMX_ROWS * 8];
    __local float scores[XMX_ROWS * 8];
    batched_lm_head_argmax(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w),
                           AT(float, scratch_scores), AT(uint, scratch_ids), R, vocab, K, false, ids, scores);
}

WG(64) __kernel void w4a8_soa_batched_lm_head_argmax(IN(a8), IN(a_scale), IN(w), OUT(scratch_scores),
                                               OUT(scratch_ids), uint R, uint vocab, uint K)
{
    __local uint ids[XMX_ROWS * 8];
    __local float scores[XMX_ROWS * 8];
    batched_lm_head_argmax(AT(const char, a8), AT(const float, a_scale), AT(const uchar, w),
                           AT(float, scratch_scores), AT(uint, scratch_ids), R, vocab, K, true, ids, scores);
}

static inline __attribute__((always_inline)) void fused_qkv_dash_batched(__global const char *a8, __global const float *a_scale,
                                          __global const half *x_f16, __global const uchar *wq,
                                          __global const uchar *wk, __global const uchar *wv,
                                          __global const half *wdq, __global const half *wdk, __global half *q,
                                          __global half *k, __global half *v, __global float *index_q,
                                          __global half *index_k, uint R, uint K, bool soa, __local float *partials)
{
    uint group = get_group_id(0), first = group / 512 * XMX_ROWS, block = group % 512;
    uint length = min((uint)XMX_ROWS, R - first), lane = get_sub_group_local_id();
    if (block < 480) {
        __global const uchar *w = block < 160 ? wq
                                 : block < 320 ? wk : wv;
        __global half *y = block < 160 ? q : block < 320 ? k : v;
        block %= 160;
        project_split(a8, a_scale, w, 0, first, length, block, K, 1280, soa, partials);
        store_split(y, 0, first, length, block * 8 + lane, 1280, partials, false);
    } else {
        bool query = block < 496;
        uint col = (block % 16) * 8 + lane;
        __global const half *w = query ? wdq : wdk;
        float8 acc[2];
        project_dash(x_f16, w, first, length, col, K, acc);
        save_partial(partials, acc[0], 0);
        if (length > 8)
            save_partial(partials, acc[1], 1);
        store_split(query ? 0 : index_k, query ? index_q : 0, first, length, col, 128, partials, false);
    }
}

WG(32) __kernel void w4a8_fused_qkv_dash_batched(IN(a8), IN(a_scale), IN(x_f16), IN(wq), IN(wk), IN(wv),
                                                IN(wdq), IN(wdk), OUT(q), OUT(k), OUT(v),
                                                OUT(index_q), OUT(index_k), uint R, uint K)
{
    __local float partials[4 * XMX_ROWS * 8];
    fused_qkv_dash_batched(AT(const char, a8), AT(const float, a_scale), AT(const half, x_f16), AT(const uchar, wq),
                           AT(const uchar, wk), AT(const uchar, wv), AT(const half, wdq), AT(const half, wdk),
                           AT(half, q), AT(half, k), AT(half, v), AT(float, index_q), AT(half, index_k), R, K, false,
                           partials);
}

WG(32) __kernel void w4a8_soa_fused_qkv_dash_batched(IN(a8), IN(a_scale), IN(x_f16), IN(wq), IN(wk), IN(wv),
                                                IN(wdq), IN(wdk), OUT(q), OUT(k), OUT(v),
                                                OUT(index_q), OUT(index_k), uint R, uint K)
{
    __local float partials[4 * XMX_ROWS * 8];
    fused_qkv_dash_batched(AT(const char, a8), AT(const float, a_scale), AT(const half, x_f16), AT(const uchar, wq),
                           AT(const uchar, wk), AT(const uchar, wv), AT(const half, wdq), AT(const half, wdk),
                           AT(half, q), AT(half, k), AT(half, v), AT(float, index_q), AT(half, index_k), R, K, true,
                           partials);
}

static inline float8 gateup_dot(int8 a, int8 b, uchar16 w0, uchar16 w1)
{
    int8 dot = intel_sub_group_i8_i8_matrix_mad_k32(a, unpack_weight_fast(w0), (int8)(0));
    return convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(b, unpack_weight_fast(w1), dot));
}

static inline __attribute__((always_inline)) void accumulate_gateup(
    __global const char *x, __global const uchar *gate, __global const uchar *up, uint length, uint block, uint K,
    bool soa, size_t data, __local float *gate_parts, __local float *up_parts,
    __local const uint *rows, __local const float *row_scales)
{
    uint lane = get_sub_group_local_id(), split = get_sub_group_id(), lid = get_local_id(0);
    uint groups = (K + 63) / 64, slices = (length + 7) / 8;
    uint begin = groups * split / 4, end = groups * (split + 1) / 4;
    bool packed = (K & 63) == 0 && ((ulong)x & 3) == 0;
    size_t offset = (size_t)block * groups;
    if (slices == 1) {
        float8 acc_g = 0.0f, acc_u = 0.0f;
        uint8 offsets = vload8(0, rows);
        float8 scales = vload8(0, row_scales);
        for (uint g = begin; g < end; ++g) {
            size_t t = offset + g;
            size_t scale_at = soa ? t * 16 : t * 272;
            size_t payload_at = soa ? data + t * 256 : scale_at + 16;
            float scale_g = vload_half(lane, (__global const half *)(gate + scale_at));
            float scale_u = vload_half(lane, (__global const half *)(up + scale_at));
            uchar16 w0 = intel_sub_group_block_read_uc16(gate + payload_at);
            uchar16 w1 = intel_sub_group_block_read_uc16(gate + payload_at + 128);
            uchar16 u0 = intel_sub_group_block_read_uc16(up + payload_at);
            uchar16 u1 = intel_sub_group_block_read_uc16(up + payload_at + 128);
            int8 a, b;
            activation_pair(x, offsets, length, g * 64, K, packed, true, &a, &b);
            acc_g += gateup_dot(a, b, w0, w1) * (scales * scale_g);
            acc_u += gateup_dot(a, b, u0, u1) * (scales * scale_u);
        }
        vstore8(acc_g, lid, gate_parts);
        vstore8(acc_u, lid, up_parts);
        return;
    }

    for (uint i = 0; i < slices; ++i) {
        vstore8((float8)(0), i * 32 + lid, gate_parts);
        vstore8((float8)(0), i * 32 + lid, up_parts);
    }
    for (uint g = begin; g < end; ++g) {
        size_t t = offset + g;
        size_t scale_at = soa ? t * 16 : t * 272;
        size_t payload_at = soa ? data + t * 256 : scale_at + 16;
        float scale_g = vload_half(lane, (__global const half *)(gate + scale_at));
        float scale_u = vload_half(lane, (__global const half *)(up + scale_at));
        uchar16 w0 = intel_sub_group_block_read_uc16(gate + payload_at);
        uchar16 w1 = intel_sub_group_block_read_uc16(gate + payload_at + 128);
        uchar16 u0 = intel_sub_group_block_read_uc16(up + payload_at);
        uchar16 u1 = intel_sub_group_block_read_uc16(up + payload_at + 128);
        #pragma unroll 1
        for (uint i = 0; i < slices; ++i) {
            uint count = min(length - i * 8, 8u), index = i * 32 + lid;
            float8 scales = vload8(i, row_scales);
            int8 a, b;
            activation_pair(x, vload8(i, rows), count, g * 64, K, packed, true, &a, &b);
            vstore8(vload8(index, gate_parts) + gateup_dot(a, b, w0, w1) * (scales * scale_g), index, gate_parts);
            vstore8(vload8(index, up_parts) + gateup_dot(a, b, u0, u1) * (scales * scale_u), index, up_parts);
        }
    }
}

static inline __attribute__((always_inline)) void project_gateup(
    __global const char *x, __global const float *scales, __global const uchar *w, __global const uchar *up,
    __global const uint *src, uint first, uint length, uint block, uint K, uint N, bool soa, size_t data,
    __global half *y, __local float *gate_parts, __local float *up_parts,
    __local uint *rows, __local float *row_scales)
{
    uint lane = get_sub_group_local_id(), split = get_sub_group_id(), lid = get_local_id(0);
    if (lid < length) {
        uint row = first + lid, source = src ? src[row] : row;
        rows[lid] = source * K;
        row_scales[lid] = scales[source];
    } else if (lid < (length + 7) / 8 * 8) {
        rows[lid] = 0;
        row_scales[lid] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    accumulate_gateup(x, w, up, length, block, K, soa, data, gate_parts, up_parts, rows, row_scales);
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

static inline __attribute__((always_inline)) void fused_gateup_swiglu_batched(__global const char *a8, __global const float *a_scale,
                                               __global const uchar *wg, __global const uchar *wu,
                                               __global half *y, uint R, uint N, uint K, bool soa,
                                               __local float *gate_parts, __local float *up_parts,
                                               __local uint *rows, __local float *row_scales)
{
    uint blocks = (N + 7) / 8, group = get_group_id(0);
    uint first = group / blocks * XMX_ROWS, block = group % blocks, length = min((uint)XMX_ROWS, R - first);
    project_gateup(a8, a_scale, wg, wu,
                   0, first, length, block, K, N, soa, weight_data(N, K, soa), y, gate_parts, up_parts, rows, row_scales);
}

WG(32) __kernel void w4a8_fused_gateup_swiglu_batched(IN(a8), IN(a_scale), IN(wg), IN(wu), OUT(y), uint R, uint N, uint K)
{
    __local float gate_parts[4 * XMX_ROWS * 8], up_parts[4 * XMX_ROWS * 8], row_scales[XMX_ROWS];
    __local uint rows[XMX_ROWS];
    fused_gateup_swiglu_batched(AT(const char, a8), AT(const float, a_scale), AT(const uchar, wg),
                                AT(const uchar, wu), AT(half, y), R, N, K, false, gate_parts, up_parts, rows, row_scales);
}

WG(32) __kernel void w4a8_soa_fused_gateup_swiglu_batched(IN(a8), IN(a_scale), IN(wg), IN(wu), OUT(y), uint R, uint N, uint K)
{
    __local float gate_parts[4 * XMX_ROWS * 8], up_parts[4 * XMX_ROWS * 8], row_scales[XMX_ROWS];
    __local uint rows[XMX_ROWS];
    fused_gateup_swiglu_batched(AT(const char, a8), AT(const float, a_scale), AT(const uchar, wg),
                                AT(const uchar, wu), AT(half, y), R, N, K, true, gate_parts, up_parts, rows, row_scales);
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
    __local float partials[2][4 * XMX_ROWS * 8];
    for (uint first = start, bank = 0; first < end; first += XMX_ROWS, bank ^= 1) {
        uint length = min((uint)XMX_ROWS, end - first);
        project_split(AT(const char, a8), AT(const float, a_scale), w, src, first, length, block, K, N, false, partials[bank]);
        store_split(AT(half, y), 0, first, length, col, N, partials[bank], false);
    }
}

static inline __attribute__((always_inline)) void moe_compact_batched_xmx(__global const char *a8, __global const float *a_scale,
                                           __global const uchar *pool, __global const ulong *weight_offsets,
                                           __global const uint *bucket_offsets, __global const uint *bucket_src,
                                           __global const uint *active_experts, __global const uint *active_count,
                                           __global half *y, uint R, uint N, uint K, uint gathered, bool soa,
                                           __local float (*partials)[4 * XMX_ROWS * 8])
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
    for (uint first = start, bank = 0; first < end; first += XMX_ROWS, bank ^= 1) {
        uint length = min((uint)XMX_ROWS, end - first);
        project_split(a8, a_scale, w, src, first, length, block, K, N, soa, partials[bank]);
        store_split(y, 0, first, length, col, N, partials[bank], false);
    }
}

WG(32) __kernel void w4a8_moe_compact_batched_xmx(IN(a8), IN(a_scale), IN(pool), IN(weight_offsets),
                                              IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                              uint R, uint N, uint K, uint gathered)
{
    __local float partials[2][4 * XMX_ROWS * 8];
    moe_compact_batched_xmx(AT(const char, a8), AT(const float, a_scale), AT(const uchar, pool),
                            AT(const ulong, weight_offsets), AT(const uint, bucket_offsets),
                            AT(const uint, bucket_src), AT(const uint, active_experts), AT(const uint, active_count),
                            AT(half, y), R, N, K, gathered, false, partials);
}

WG(32) __kernel void w4a8_soa_moe_compact_batched_xmx(IN(a8), IN(a_scale), IN(pool), IN(weight_offsets),
                                              IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                              uint R, uint N, uint K, uint gathered)
{
    __local float partials[2][4 * XMX_ROWS * 8];
    moe_compact_batched_xmx(AT(const char, a8), AT(const float, a_scale), AT(const uchar, pool),
                            AT(const ulong, weight_offsets), AT(const uint, bucket_offsets),
                            AT(const uint, bucket_src), AT(const uint, active_experts), AT(const uint, active_count),
                            AT(half, y), R, N, K, gathered, true, partials);
}

static inline __attribute__((always_inline)) void moe_project_gateup(__global const char *x, __global const float *scales,
                                      __global const uchar *w, __global const uchar *up,
                                      __global const uint *offsets, __global const uint *src,
                                      __global half *y, uint expert, uint block, uint R, uint N, uint K, bool soa, size_t data,
                                      __local float *gate_parts, __local float *up_parts,
                                               __local uint *rows, __local float *row_scales)
{
    uint start = offsets[expert], end = min(offsets[expert + 1], R * 6);
    for (uint first = start; first < end; first += MOE_GATE_ROWS) {
        project_gateup(x, scales, w, up, src, first, min((uint)MOE_GATE_ROWS, end - first),
                       block, K, N, soa, data, y, gate_parts, up_parts, rows, row_scales);
        if (end - first > MOE_GATE_ROWS)
            barrier(CLK_LOCAL_MEM_FENCE);
    }
}

WG(32) __kernel void w4a8_moe_fused_gateup_swiglu(IN(a8), IN(a_scale), IN(pool), IN(gate_offsets), IN(up_offsets),
                                          IN(bucket_offsets), IN(bucket_src), OUT(y),
                                          uint R, uint N, uint K)
{
    uint blocks = (N + 7) / 8, group = get_group_id(0);
    uint expert = group / blocks;
    __local float gate_parts[4 * MOE_GATE_ROWS * 8], up_parts[4 * MOE_GATE_ROWS * 8], row_scales[MOE_GATE_ROWS];
    __local uint rows[MOE_GATE_ROWS];
    __global const uchar *weights = AT(const uchar, pool);
    moe_project_gateup(AT(const char, a8), AT(const float, a_scale),
                       weights + AT(const ulong, gate_offsets)[expert],
                       weights + AT(const ulong, up_offsets)[expert], AT(const uint, bucket_offsets),
                       AT(const uint, bucket_src), AT(half, y), expert, group % blocks, R, N, K, false, 0, gate_parts, up_parts, rows, row_scales);
}

static inline __attribute__((always_inline)) void moe_compact_gateup_swiglu(__global const char *a8, __global const float *a_scale,
                                             __global const uchar *pool, __global const ulong *gate_offsets,
                                             __global const ulong *up_offsets, __global const uint *bucket_offsets,
                                             __global const uint *bucket_src, __global const uint *active_experts,
                                             __global const uint *active_count, __global half *y, uint R, uint N,
                                             uint K, bool soa, __local float *gate_parts, __local float *up_parts,
                                               __local uint *rows, __local float *row_scales)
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
                       bucket_src, y, expert, group % blocks, R, N, K, soa, weight_data(N, K, soa), gate_parts, up_parts, rows, row_scales);
}

WG(32) __kernel void w4a8_moe_compact_gateup_swiglu(IN(a8), IN(a_scale), IN(pool), IN(gate_offsets), IN(up_offsets),
                                          IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                          uint R, uint N, uint K)
{
    __local float gate_parts[4 * MOE_GATE_ROWS * 8], up_parts[4 * MOE_GATE_ROWS * 8], row_scales[MOE_GATE_ROWS];
    __local uint rows[MOE_GATE_ROWS];
    moe_compact_gateup_swiglu(AT(const char, a8), AT(const float, a_scale), AT(const uchar, pool),
                              AT(const ulong, gate_offsets), AT(const ulong, up_offsets),
                              AT(const uint, bucket_offsets), AT(const uint, bucket_src),
                              AT(const uint, active_experts), AT(const uint, active_count), AT(half, y), R, N, K,
                              false, gate_parts, up_parts, rows, row_scales);
}

WG(32) __kernel void w4a8_soa_moe_compact_gateup_swiglu(IN(a8), IN(a_scale), IN(pool), IN(gate_offsets), IN(up_offsets),
                                          IN(bucket_offsets), IN(bucket_src), IN(active_experts), IN(active_count), OUT(y),
                                          uint R, uint N, uint K)
{
    __local float gate_parts[4 * MOE_GATE_ROWS * 8], up_parts[4 * MOE_GATE_ROWS * 8], row_scales[MOE_GATE_ROWS];
    __local uint rows[MOE_GATE_ROWS];
    moe_compact_gateup_swiglu(AT(const char, a8), AT(const float, a_scale), AT(const uchar, pool),
                              AT(const ulong, gate_offsets), AT(const ulong, up_offsets),
                              AT(const uint, bucket_offsets), AT(const uint, bucket_src),
                              AT(const uint, active_experts), AT(const uint, active_count), AT(half, y), R, N, K,
                              true, gate_parts, up_parts, rows, row_scales);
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
