#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define WG(size) __attribute__((intel_reqd_sub_group_size(8))) __attribute__((reqd_work_group_size(size, 1, 1)))
#define IN(name) __global const uchar *name##_base, ulong name##_off
#define OUT(name) __global uchar *name##_base, ulong name##_off
#define AT(type, name) ((__global type *)(name##_base + name##_off))

static inline size_t kv_slot(__global const uint *table, uint pos)
{
    return (size_t)table[pos >> 5] * 32 + (pos & 31);
}

#pragma OPENCL FP_CONTRACT OFF

static inline half2 rope_pair(__global const half *x, uint i, half cos, half sin)
{
    half2 pair = (half2)(x[i], x[i + 64]);
    return pair * cos + (half2)(-pair.y, pair.x) * sin;
}

static inline half kv_scale(float high, float max_code)
{
    half scale = convert_half_rte(high / max_code);
    return high > 0.0f && scale == (half)0 ? as_half((ushort)1) : scale;
}

static inline char2 kv_quantize(float2 values, half scale, float max_code)
{
    if (scale == (half)0)
        return (char2)(0);
    return convert_char2(clamp(rint(values / (float)scale), -max_code, max_code));
}

static inline uchar pack_kv4(float2 values, half scale)
{
    uchar2 q = as_uchar2(kv_quantize(values, scale, 7.0f));
    return (q.x & 15) | ((q.y & 15) << 4);
}

static inline void write_kv_head(__global const half *q_in, __global const half *k_in,
                                 __global const half *v_in, __global half *q_out,
                                 __global uchar *k_layer, __global uchar *v_layer,
                                 __global half *kscale_layer, __global half *vscale_layer,
                                 uint row, uint head, size_t slot, uint i, half cos_half, half sin_half,
                                 bool packed4, __local float2 *maxima, __local float *rotated_key)
{
    size_t at = ((size_t)row * 10 + head) * 128;
    half2 query = rope_pair(q_in + at, i, cos_half, sin_half);
    q_out[at + i] = query.x;
    q_out[at + i + 64] = query.y;
    float2 key = convert_float2(rope_pair(k_in + at, i, cos_half, sin_half));
    __global const half *v = v_in + at;
    uint lane = get_sub_group_local_id(), sg = get_sub_group_id();
    if (packed4) {
        float2 value = vload_half2(i, v);
        rotated_key[i] = key.x;
        rotated_key[i + 64] = key.y;
        float key_lo = sub_group_reduce_max(fabs(key.x));
        float key_hi = sub_group_reduce_max(fabs(key.y));
        float value_max = sub_group_reduce_max(fmax(fabs(value.x), fabs(value.y)));
        if (!lane) {
            maxima[sg] = (float2)(key_lo, key_hi);
            maxima[8 + sg] = (float2)(value_max, 0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint group = i >> 4, ksg = (group & 1) * 4, vsg = group * 2;
        float2 kmax = fmax(fmax(maxima[ksg], maxima[ksg + 1]), fmax(maxima[ksg + 2], maxima[ksg + 3]));
        half ks = kv_scale(group < 2 ? kmax.x : kmax.y, 7.0f);
        half vs = kv_scale(fmax(maxima[8 + vsg].x, maxima[9 + vsg].x), 7.0f);
        if (!(i & 15)) {
            size_t scale_at = (slot * 10 + head) * 4 + group;
            kscale_layer[scale_at] = ks;
            vscale_layer[scale_at] = vs;
        }
        size_t dst = (slot * 10 + head) * 64 + i;
        k_layer[dst] = pack_kv4(vload2(i, rotated_key), ks);
        v_layer[dst] = pack_kv4(value, vs);
    } else {
        float2 value = (float2)((float)v[i], (float)v[i + 64]);
        float kmax = sub_group_reduce_max(fmax(fabs(key.x), fabs(key.y)));
        float vmax = sub_group_reduce_max(fmax(fabs(value.x), fabs(value.y)));
        if (!lane)
            maxima[sg] = (float2)(kmax, vmax);
        barrier(CLK_LOCAL_MEM_FENCE);
        half ks = kv_scale(sub_group_reduce_max(maxima[lane].x), 127.0f);
        half vs = kv_scale(sub_group_reduce_max(maxima[lane].y), 127.0f);
        if (!i) {
            kscale_layer[slot * 16 + head] = ks;
            vscale_layer[slot * 16 + head] = vs;
        }
        uchar2 k8 = as_uchar2(kv_quantize(key, ks, 127.0f)), v8 = as_uchar2(kv_quantize(value, vs, 127.0f));
        size_t dst = (slot * 10 + head) * 128 + i;
        k_layer[dst] = k8.x;
        k_layer[dst + 64] = k8.y;
        v_layer[dst] = v8.x;
        v_layer[dst + 64] = v8.y;
    }
}

static inline void page2d_rope_write_kv(__global const half *q_in, __global const half *k_in,
                             __global const half *v_in, __global const half *index_k_in,
                             __global half *q_out, __global uchar *k_layer, __global uchar *v_layer,
                             __global half *kscale_layer, __global half *vscale_layer,
                             __global half *index_k_layer, __global const uint *block_table,
                             __global const uint4 *rows_meta, uint R, bool packed4, __local float2 *maxima,
                             __local float *rotated_key)
{
    uint row = get_group_id(0) / 11, head = get_group_id(0) % 11;
    uint i = get_local_id(0);
    if (row >= R)
        return;
    uint4 meta = rows_meta[row];
    uint blocks = packed4 ? 2048 : 1024;
    if (meta.s0 >= (packed4 ? 64u : 16u) || (meta.s1 >> 5) >= blocks)
        return;
    uint phys = block_table[meta.s0 * blocks + (meta.s1 >> 5)];
    if (phys >= blocks)
        return;
    size_t slot = phys * 32 + (meta.s1 & 31);
    float angle = i == 63 ? (float)(meta.s3 & 1)
                          : (float)meta.s2 * pow(10000.0f, -(float)i / 63.0f);
    float cosine;
    half sin_half = convert_half_rte(sincos(angle, &cosine)), cos_half = convert_half_rte(cosine);
    if (head == 10) {
        half2 key = rope_pair(index_k_in + (size_t)row * 128, i, cos_half, sin_half);
        __global half *out = index_k_layer + slot * 128;
        out[i] = key.x;
        out[i + 64] = key.y;
        if (!packed4 && i < 6) {
            kscale_layer[slot * 16 + 10 + i] = (half)0;
            vscale_layer[slot * 16 + 10 + i] = (half)0;
        }
        return;
    }

    write_kv_head(q_in, k_in, v_in, q_out,
                  k_layer, v_layer, kscale_layer, vscale_layer,
                  row, head, slot, i, cos_half, sin_half, packed4, maxima, rotated_key);
}

WG(64) __kernel void page2d_rope_write_kv_int8(IN(q_in), IN(k_in), IN(v_in), IN(index_k_in),
                                              OUT(q_out), OUT(k8_layer), OUT(v8_layer),
                                              OUT(kscale_layer), OUT(vscale_layer), OUT(index_k_layer),
                                              IN(block_table), IN(rows_meta), uint R)
{
    __local float2 maxima[8];
    page2d_rope_write_kv(AT(const half, q_in), AT(const half, k_in), AT(const half, v_in),
                    AT(const half, index_k_in), AT(half, q_out), AT(uchar, k8_layer), AT(uchar, v8_layer),
                    AT(half, kscale_layer), AT(half, vscale_layer), AT(half, index_k_layer),
                    AT(const uint, block_table), AT(const uint4, rows_meta), R, false, maxima, 0);
}

WG(64) __kernel void page2d_rope_write_kv_int4(IN(q_in), IN(k_in), IN(v_in), IN(index_k_in),
                                              OUT(q_out), OUT(k4_layer), OUT(v4_layer),
                                              OUT(kscale_layer), OUT(vscale_layer), OUT(index_k_layer),
                                              IN(block_table), IN(rows_meta), uint R)
{
    __local float2 maxima[16];
    __local float rotated_key[128];
    page2d_rope_write_kv(AT(const half, q_in), AT(const half, k_in), AT(const half, v_in),
                    AT(const half, index_k_in), AT(half, q_out), AT(uchar, k4_layer), AT(uchar, v4_layer),
                    AT(half, kscale_layer), AT(half, vscale_layer), AT(half, index_k_layer),
                    AT(const uint, block_table), AT(const uint4, rows_meta), R, true, maxima, rotated_key);
}


static inline void dash_kv_fused(__global const half *q_in, __global const half *k_in,
                             __global const half *v_in, __global const float *index_q_in,
                             __global const half *index_k_in, __global const half *dash_q_norm_w,
                             __global const half *dash_k_norm_w, __global half *q_out,
                             __global float *index_q_f32_out, __global uchar *k_layer,
                             __global uchar *v_layer, __global half *kscale_layer,
                             __global half *vscale_layer, __global half *index_k_layer,
                             __global const uint *block_table, __global const uint4 *rows_meta, uint R,
                             float rms_eps, bool packed4, __local float2 *partials,
                             __local float *rotated_key)
{
    uint row = get_group_id(0) / 12, head = get_group_id(0) % 12;
    uint i = get_local_id(0), lane = get_sub_group_local_id();
    if (row >= R)
        return;
    uint4 meta = rows_meta[row];
    uint blocks = packed4 ? 2048 : 1024;
    size_t slot = 0;
    if (head != 10) {
        if (meta.s0 >= (packed4 ? 64u : 16u) || (meta.s1 >> 5) >= blocks)
            return;
        uint phys = block_table[meta.s0 * blocks + (meta.s1 >> 5)];
        if (phys >= blocks)
            return;
        slot = phys * 32 + (meta.s1 & 31);
    }
    float tok = head == 10 ? (float)as_int(meta.s2) : (float)meta.s2;
    float angle = i == 63 ? (float)(meta.s3 & 1) : tok * pow(10000.0f, -(float)i / 63.0f);
    float cosine;
    half sin_half = convert_half_rte(sincos(angle, &cosine)), cos_half = convert_half_rte(cosine);
    if (head < 10) {
        write_kv_head(q_in, k_in, v_in, q_out,
                      k_layer, v_layer, kscale_layer, vscale_layer,
                      row, head, slot, i, cos_half, sin_half, packed4, partials, rotated_key);
        return;
    }

    size_t at = (size_t)row * 128 + i;
    float2 value;
    __global const half *weight;
    if (head == 10) {
        __global const float *input = index_q_in + at;
        value = (float2)(input[0], input[64]);
        weight = dash_q_norm_w;
    } else {
        __global const half *input = index_k_in + at;
        value = (float2)((float)input[0], (float)input[64]);
        weight = dash_k_norm_w;
    }
    value = select((float2)(0.0f), value, isfinite(value));
    float2 squares = fma(value, value, (float2)(0.0f));
    float2 sums = (float2)(sub_group_reduce_add(squares.x), sub_group_reduce_add(squares.y));
    if (!lane)
        partials[get_sub_group_id()] = sums;
    barrier(CLK_LOCAL_MEM_FENCE);
    float2 pair = partials[lane];
    float scale = rsqrt(sub_group_reduce_add(pair.x + pair.y) / 128.0f + rms_eps);
    value = clamp(value * scale, -1.0e4f, 1.0e4f);
    value = clamp(value * (1.0f + (float2)((float)weight[i], (float)weight[i + 64])), -1.0e4f, 1.0e4f);
    half2 norm = convert_half2_rte(value);
    half2 rotated = norm * cos_half + (half2)(-norm.y, norm.x) * sin_half;
    if (head == 10) {
        __global float *output = index_q_f32_out + at;
        output[0] = isfinite(rotated.x) ? (float)rotated.x : 0.0f;
        output[64] = isfinite(rotated.y) ? (float)rotated.y : 0.0f;
    } else {
        __global half *output = index_k_layer + slot * 128;
        output[i] = rotated.x;
        output[i + 64] = rotated.y;
        if (!packed4 && i < 6) {
            kscale_layer[slot * 16 + 10 + i] = (half)0;
            vscale_layer[slot * 16 + 10 + i] = (half)0;
        }
    }
}

WG(64) __kernel void dash_kv_fused_int8(IN(q_in), IN(k_in), IN(v_in), IN(index_q_in), IN(index_k_in),
                                        IN(dash_q_norm_w), IN(dash_k_norm_w), OUT(q_out), OUT(index_q_f32_out),
                                        OUT(k8_layer), OUT(v8_layer), OUT(kscale_layer), OUT(vscale_layer),
                                        OUT(index_k_layer), IN(block_table), IN(rows_meta), uint R, float rms_eps)
{
    __local float2 partials[8];
    dash_kv_fused(AT(const half, q_in), AT(const half, k_in), AT(const half, v_in),
                    AT(const float, index_q_in), AT(const half, index_k_in), AT(const half, dash_q_norm_w),
                    AT(const half, dash_k_norm_w), AT(half, q_out), AT(float, index_q_f32_out),
                    AT(uchar, k8_layer), AT(uchar, v8_layer), AT(half, kscale_layer), AT(half, vscale_layer),
                    AT(half, index_k_layer), AT(const uint, block_table), AT(const uint4, rows_meta), R,
                    rms_eps, false, partials, 0);
}

WG(64) __kernel void dash_kv_fused_int4(IN(q_in), IN(k_in), IN(v_in), IN(index_q_in), IN(index_k_in),
                                        IN(dash_q_norm_w), IN(dash_k_norm_w), OUT(q_out), OUT(index_q_f32_out),
                                        OUT(k4_layer), OUT(v4_layer), OUT(kscale_layer), OUT(vscale_layer),
                                        OUT(index_k_layer), IN(block_table), IN(rows_meta), uint R, float rms_eps)
{
    __local float2 partials[16];
    __local float rotated_key[128];
    dash_kv_fused(AT(const half, q_in), AT(const half, k_in), AT(const half, v_in),
                    AT(const float, index_q_in), AT(const half, index_k_in), AT(const half, dash_q_norm_w),
                    AT(const half, dash_k_norm_w), AT(half, q_out), AT(float, index_q_f32_out),
                    AT(uchar, k4_layer), AT(uchar, v4_layer), AT(half, kscale_layer), AT(half, vscale_layer),
                    AT(half, index_k_layer), AT(const uint, block_table), AT(const uint4, rows_meta), R,
                    rms_eps, true, partials, rotated_key);
}

#pragma OPENCL FP_CONTRACT ON

static inline void kbar_update_blocks(__global const half *index_k_layer, __global float *kbar_layer,
                             __global const half *head_cls_layer, __global const uint *block_ids,
                             __global const uint *block_valid_lens, uint block_count, bool packed4,
                             __local float *logits, __local float *weights)
{
    uint group = get_group_id(0);
    if (group >= block_count)
        return;

    uint block = block_ids[group];
    if (block >= (packed4 ? 2048u : 1024u))
        return;
    uint length = block_valid_lens[group];
    __global const half *k = index_k_layer + (size_t)block * 32 * 128;
    __global const half *head = head_cls_layer;
    __global float *bar = kbar_layer + (size_t)block * 128;
    uint lid = get_local_id(0), lane = get_sub_group_local_id(), sg = get_sub_group_id();

    if (!length) {
        vstore4((float4)(0.0f), lid, bar);
        return;
    }
    float16 cls = vload_half16(lane, head);

    for (uint i = sg; i < 32; i += 4) {
        float score = 0.0f;
        if (i < length) {
            float16 x = vload_half16(lane, k + i * 128);
            score = dot(x.s0123, cls.s0123) + dot(x.s4567, cls.s4567)
                  + dot(x.s89ab, cls.s89ab) + dot(x.scdef, cls.scdef);
        }
        float pooled = sub_group_reduce_add(score) * 0.08838834764831845f;
        if (!lane)
            logits[i] = i < length ? clamp(pooled, -1.0e4f, 1.0e4f) : -INFINITY;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float4 scores = (float4)(logits[lane], logits[lane + 8], logits[lane + 16], logits[lane + 24]);
    float top = sub_group_reduce_max(fmax(fmax(scores.x, scores.y), fmax(scores.z, scores.w)));
    float4 w = exp(scores - top);
    float den = fmax(sub_group_reduce_add(w.x + w.y + w.z + w.w), 1.0e-6f);
    weights[lid] = w[sg] / den;
    barrier(CLK_LOCAL_MEM_FENCE);

    float4 sum = 0.0f;
    for (uint i = 0; i < length; ++i)
        sum = fma(weights[i], vload_half4(lid, k + i * 128), sum);
    vstore4(sum, lid, bar);
}

WG(32) __kernel void kbar_update_blocks_int8(IN(index_k_layer), OUT(kbar_layer), IN(head_cls_layer),
                                            IN(block_ids), IN(block_valid_lens), uint block_count)
{
    __local float logits[32], weights[32];
    kbar_update_blocks(AT(const half, index_k_layer), AT(float, kbar_layer), AT(const half, head_cls_layer),
                    AT(const uint, block_ids), AT(const uint, block_valid_lens), block_count, false,
                    logits, weights);
}

WG(32) __kernel void kbar_update_blocks_v3(IN(index_k_layer), OUT(kbar_layer), IN(head_cls_layer),
                                            IN(block_ids), IN(block_valid_lens), uint block_count)
{
    __local float logits[32], weights[32];
    kbar_update_blocks(AT(const half, index_k_layer), AT(float, kbar_layer), AT(const half, head_cls_layer),
                    AT(const uint, block_ids), AT(const uint, block_valid_lens), block_count, true,
                    logits, weights);
}

#pragma OPENCL FP_CONTRACT OFF

static inline __attribute__((always_inline)) void dash_top(uint visible_blocks, uint columns,
                            __local const float *block_scores, __local float *top_scores, __local uint *top_ids)
{
    uint lane = get_sub_group_local_id(), sg = get_sub_group_id();
    uint active = (visible_blocks + 127) / 128;
    uint first = sg + 16 * lane;
    float16 values;
    #pragma unroll
    for (uint i = 0; i < columns; ++i) {
        uint lb = first + 128 * i;
        values[i] = lb < visible_blocks ? block_scores[lb] : -INFINITY;
    }
    for (uint rank = 0; rank < 16; ++rank) {
        float high = -INFINITY;
        uint best = UINT_MAX;
        #pragma unroll
        for (uint i = 0; i < columns; ++i) {
            if (i < active && values[i] > high) {
                high = values[i];
                best = first + 128 * i;
            }
        }
        float top = sub_group_reduce_max(high);
        uint id = sub_group_reduce_min(high == top ? best : UINT_MAX);
        if (!lane) {
            top_scores[rank * 16 + sg] = top;
            top_ids[rank * 16 + sg] = id;
        }
        if (id == UINT_MAX)
            break;
        #pragma unroll
        for (uint i = 0; i < columns; ++i)
            if (i < active && id == first + 128 * i)
                values[i] = -INFINITY;
    }
}

static inline __attribute__((always_inline)) void dash_route(__global const float *index_q, __global const float *kbar,
                              __global const uint *block_table, __global const uint *allow_mask,
                              __global const uint4 *rows_meta, __global int *routed_ids,
                              __global float *routed_bias, uint R, uint capacity, __local float *block_scores,
                              __local float *top_scores, __local uint *top_ids,
                              __local uint *order, __local float *shifted, __local float *taus, __local float *logs)
{
    uint row = get_group_id(0);
    if (row >= R)
        return;
    uint lane = get_sub_group_local_id(), sg = get_sub_group_id();
    uint4 meta = rows_meta[row];
    bool slot_valid = capacity == 1024 || meta.s0 < 64;
    uint visible_blocks = slot_valid ? min(meta.s1 >> 5, capacity) : 0;
    __global const uint *blocks = block_table + (slot_valid ? meta.s0 * capacity : 0);
    __global const uint *bits = allow_mask + row * (capacity / 32);
    __global int *ids = routed_ids + row * 12;
    __global float *bias = routed_bias + row * 12;
    float16 query = vload16(lane, index_q + row * 128);

    for (uint lb = sg; lb < visible_blocks; lb += 16) {
        uint phys = blocks[lb];
        bool valid = (capacity == 1024 ? phys != UINT_MAX : phys < capacity) && ((bits[lb >> 5] >> (lb & 31)) & 1);
        float partial = 0.0f;
        if (valid) {
            float16 bar = vload16(lane, kbar + (size_t)phys * 128);
            partial = dot(query.s0123, bar.s0123) + dot(query.s4567, bar.s4567)
                    + dot(query.s89ab, bar.s89ab) + dot(query.scdef, bar.scdef);
        }
        float score = sub_group_reduce_add(partial) * 0.08838834764831845f;
        if (!lane)
            block_scores[lb] = !valid ? -INFINITY
                : isfinite(score) ? clamp(score, -1.0e4f, 1.0e4f) * 11.313708498984761f : -1.0e4f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (visible_blocks <= 128)
        dash_top(visible_blocks, 1, block_scores, top_scores, top_ids);
    else
        dash_top(visible_blocks, capacity / 128, block_scores, top_scores, top_ids);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        uint a = lane, b = lane + 8, count = 0, support = 0;
        float best = 0.0f, sum = 0.0f, square_sum = 0.0f;
        for (; count < 16; ++count) {
            float sa = top_scores[a], sb = top_scores[b];
            uint ia = top_ids[a], ib = top_ids[b];
            float high = sub_group_reduce_max(fmax(sa, sb));
            uint winner = sub_group_reduce_min(min(sa == high ? ia : UINT_MAX, sb == high ? ib : UINT_MAX));
            if (winner == UINT_MAX)
                break;
            a += ia == winner ? 16 : 0;
            b += ib == winner ? 16 : 0;
            if (!lane) {
                order[count] = winner;
                if (!count)
                    best = high;
                float u = (high - best) * 0.5f;
                shifted[count] = u;
                sum += u;
                square_sum += u * u;
                float r = (float)(count + 1), mean = sum / r;
                float variance_sum = r * (square_sum / r - mean * mean);
                float tau = mean - sqrt(fmax((1.0f - variance_sum) / r, 0.0f));
                taus[count] = tau;
                support += tau <= u;
            }
        }
        if (!lane) {
            float tau = count ? taus[max(support, 1u) - 1] : 0.0f;
            uint kept = min(count, 12u);
            float log_sum = 0.0f;
            for (uint i = 0; i < kept; ++i) {
                float p = fmax(shifted[i] - tau, 0.0f);
                logs[i] = log(fmax(p * p, 1.0e-4f));
                log_sum += logs[i];
            }
            float center = log_sum / (float)max(kept, 1u);
            for (uint i = 0; i < 12; ++i) {
                ids[i] = i < kept ? (int)order[i] : -1;
                bias[i] = i < kept ? logs[i] - center : 0.0f;
            }
        }
    }
}

WG(128) __kernel void dash_route_batched(IN(index_q), IN(kbar_layer), IN(block_table), IN(allow_mask),
                                        IN(rows_meta), OUT(routed_ids), OUT(routed_bias), uint R)
{
    __local float block_scores[1024], top_scores[16 * 16];
    __local uint top_ids[16 * 16], order[16];
    __local float shifted[16], taus[16], logs[12];
    dash_route(AT(const float, index_q), AT(const float, kbar_layer), AT(const uint, block_table),
               AT(const uint, allow_mask), AT(const uint4, rows_meta), AT(int, routed_ids),
               AT(float, routed_bias), R, 1024, block_scores, top_scores, top_ids, order, shifted, taus, logs);
}

WG(128) __kernel void dash_route_batched_v3(IN(index_q), IN(kbar_layer), IN(block_table), IN(allow_mask),
                                        IN(rows_meta), OUT(routed_ids), OUT(routed_bias), uint R)
{
    __local float block_scores[2048], top_scores[16 * 16];
    __local uint top_ids[16 * 16], order[16];
    __local float shifted[16], taus[16], logs[12];
    dash_route(AT(const float, index_q), AT(const float, kbar_layer), AT(const uint, block_table),
               AT(const uint, allow_mask), AT(const uint4, rows_meta), AT(int, routed_ids),
               AT(float, routed_bias), R, 2048, block_scores, top_scores, top_ids, order, shifted, taus, logs);
}

#pragma OPENCL FP_CONTRACT ON

static inline float softmax_weight(float score, float top)
{
    if (score == -INFINITY)
        return 0.0f;
    return score == top ? 1.0f : exp(score - top);
}

static inline __attribute__((always_inline)) float16 sr_swa_load(__global const uchar *v, uint lane, bool packed4)
{
    if (!packed4)
        return convert_float16(vload16(lane, (__global const char *)v));
    uchar8 bytes = vload8(lane, v);
    uchar8 lo = as_uchar8(as_char8((uchar8)(bytes << 4)) >> 4);
    uchar8 hi = as_uchar8(as_char8(bytes) >> 4);
    ushort8 fields = convert_ushort8(lo) | (convert_ushort8(hi) << 8);
    return convert_float16(as_char16(fields));
}

static inline __attribute__((always_inline)) void sr_swa_block(__global const uchar *k, __global const uchar *v,
                                     __global const half *ks, __global const half *vs,
                                     size_t slot, uint head, uint length, float bias, bool packed4,
                                     float16 q, __local float *logits, float16 *weighted,
                                     float *running_max, float *mass)
{
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
    #pragma unroll 1
    for (uint t = sg; t < 32; t += 8) {
        float partial = 0.0f;
        if (t < length) {
            size_t at = ((slot + t) * 10 + head) * (packed4 ? 64 : 128);
            float scale = packed4 ? (float)ks[((slot + t) * 10 + head) * 4 + (lane >> 1)]
                                  : (float)ks[(slot + t) * 16 + head];
            float16 key = sr_swa_load(k + at, lane, packed4) * scale;
            partial = dot(q.s0123, key.s0123) + dot(q.s4567, key.s4567)
                    + dot(q.s89ab, key.s89ab) + dot(q.scdef, key.scdef);
        }
        float score = sub_group_reduce_add(partial) * 0.08838834764831845f + bias;
        if (!lane)
            logits[t] = t < length && !isnan(score) ? score : -INFINITY;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float4 scores = (float4)(logits[lane], logits[lane + 8], logits[lane + 16], logits[lane + 24]);
    float top = sub_group_reduce_max(fmax(fmax(scores.x, scores.y), fmax(scores.z, scores.w)));
    if (top == -INFINITY)
        return;
    float next = fmax(*running_max, top), decay = softmax_weight(*running_max, next);
    float4 weights = (float4)(softmax_weight(scores.x, next), softmax_weight(scores.y, next),
                              softmax_weight(scores.z, next), softmax_weight(scores.w, next));
    *mass = *mass * decay + sub_group_reduce_add(weights.x + weights.y + weights.z + weights.w);
    *running_max = next;

    float16 acc = *weighted * decay;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint t = i * 8 + sg;
        if (t >= length)
            continue;
        float weight = sub_group_broadcast(weights[i], sg);
        size_t at = ((slot + t) * 10 + head) * (packed4 ? 64 : 128);
        float scale;
        if (packed4) {
            scale = (float)vs[((slot + t) * 10 + head) * 4 + (lane >> 1)];
        } else {
            scale = sub_group_broadcast(lane ? 0.0f : (float)vs[(slot + t) * 16 + head], 0);
        }
        acc = fma(weight, sr_swa_load(v + at, lane, packed4) * scale, acc);
    }
    *weighted = acc;
}

static inline __attribute__((always_inline)) float2 sr_swa_partition(__global const half *q, __global const uchar *k,
                                           __global const uchar *v, __global const half *ks,
                                           __global const half *vs, __global const uint *blocks,
                                           __global const int *ids, __global const float *biases,
                                           uint qpos, uint head, uint split, uint splits, bool packed4,
                                           __local float *logits, __local float *partials,
                                           float *high, float *mass)
{
    uint first = qpos >= 127 ? qpos - 127 : 0;
    uint local_blocks = (qpos >> 5) - (first >> 5) + 1;
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
    float16 query = vload_half16(lane, q);
    float16 weighted = 0.0f;
    uint bank = 0;
    for (uint item = split; item < 12 + local_blocks; item += splits) {
        uint start, length;
        float bias;
        if (item < 12) {
            int lb = ids[item];
            if (lb < 0 || (uint)lb >= (first + 31) / 32)
                continue;
            start = (uint)lb * 32;
            length = min(32u, first - start);
            bias = biases[item];
        } else {
            uint lb = (first >> 5) + item - 12;
            start = max(first, lb * 32);
            length = min((lb + 1) * 32, qpos + 1) - start;
            bias = 0.0f;
        }
        if (blocks[start >> 5] >= (packed4 ? 2048u : UINT_MAX))
            continue;
        sr_swa_block(k, v, ks, vs, kv_slot(blocks, start), head, length, bias, packed4,
                          query, logits + bank, &weighted, high, mass);
        bank ^= 32;
    }
    vstore16(weighted, lane, partials + sg * 128);
    barrier(CLK_LOCAL_MEM_FENCE);
    float2 sum = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        sum += vload2(lid, partials + i * 128);
    return sum;
}

#define SR_SWA_ARGS(k, v) IN(q), IN(k), IN(v), IN(kscale), IN(vscale), IN(block_table), \
                    IN(routed_ids), IN(routed_bias), IN(rows_meta)
#define SR_SWA_PARTITION(k, v, split, splits, packed4) \
    uint4 meta = AT(const uint4, rows_meta)[row]; \
    __local float logits[2 * 32], partials[8 * 128]; \
    float high = -INFINITY, mass = 0.0f; \
    float2 weighted = (!packed4 || (meta.s0 < 64 && (meta.s1 >> 5) < 2048)) \
        ? sr_swa_partition(AT(const half, q) + q_at, AT(const uchar, k), \
        AT(const uchar, v), AT(const half, kscale), AT(const half, vscale), \
        AT(const uint, block_table) + meta.s0 * (packed4 ? 2048 : 1024), AT(const int, routed_ids) + row * 12, \
        AT(const float, routed_bias) + row * 12, meta.s1, head, split, splits, packed4, logits, partials, &high, &mass) \
        : (float2)(0.0f)

WG(64) __kernel void sr_swa_int8_batched_decode(SR_SWA_ARGS(k8, v8), OUT(out), uint R)
{
    uint group = get_group_id(0), row = group / 10, head = group % 10;
    if (row >= R)
        return;
    size_t q_at = (size_t)group * 128;
    SR_SWA_PARTITION(k8, v8, 0, 1, false);
    vstore_half2_rte(mass > 0.0f ? weighted / mass : (float2)(0), get_local_id(0), AT(half, out) + q_at);
}

WG(64) __kernel void sr_swa_int8_splitk(SR_SWA_ARGS(k8, v8), OUT(scratch), uint R, uint splits)
{
    uint group = get_group_id(0), row = group / splits / 10, head = group / splits % 10;
    if (row >= R)
        return;
    size_t q_at = (size_t)(group / splits) * 128;
    SR_SWA_PARTITION(k8, v8, group % splits, splits, false);
    uint lid = get_local_id(0);
    __global float *out = AT(float, scratch) + (size_t)group * 130;
    if (!lid) {
        out[0] = high;
        out[1] = mass;
    }
    vstore2(weighted, lid, out + 2);
}

WG(64) __kernel void sr_swa_int4_batched_decode(SR_SWA_ARGS(k4, v4), OUT(out), uint R)
{
    uint group = get_group_id(0), row = group / 10, head = group % 10;
    if (row >= R)
        return;
    size_t q_at = (size_t)group * 128;
    SR_SWA_PARTITION(k4, v4, 0, 1, true);
    vstore_half2_rte(mass > 0.0f ? weighted / mass : (float2)(0), get_local_id(0), AT(half, out) + q_at);
}

WG(64) __kernel void sr_swa_int4_splitk(SR_SWA_ARGS(k4, v4), OUT(scratch), uint R, uint splits)
{
    uint group = get_group_id(0), row = group / splits / 10, head = group / splits % 10;
    if (row >= R)
        return;
    size_t q_at = (size_t)(group / splits) * 128;
    SR_SWA_PARTITION(k4, v4, group % splits, splits, true);
    uint lid = get_local_id(0);
    __global float *out = AT(float, scratch) + (size_t)group * 130;
    if (!lid) {
        out[0] = high;
        out[1] = mass;
    }
    vstore2(weighted, lid, out + 2);
}

WG(64) __kernel void sr_swa_int8_reduce(IN(scratch), OUT(out), uint R, uint splits)
{
    uint group = get_group_id(0), lid = get_local_id(0), lane = get_sub_group_local_id();
    if (group / 10 >= R)
        return;
    __global const float *parts = AT(const float, scratch) + (size_t)group * splits * 130;
    float high = lane < splits ? parts[lane * 130] : -INFINITY;
    float top = sub_group_reduce_max(high);
    float2 weighted = 0.0f;
    float mass = 0.0f;
    if (top != -INFINITY) {
        for (uint i = 0; i < splits; ++i) {
            __global const float *part = parts + i * 130;
            float weight = softmax_weight(part[0], top);
            mass = fma(weight, part[1], mass);
            weighted = fma(weight, vload2(lid, part + 2), weighted);
        }
    }
    vstore_half2_rte(mass > 0.0f ? weighted / mass : (float2)(0),
                     lid, AT(half, out) + (size_t)group * 128);
}

static inline void copy_splice_kv(__global uint *k, __global uint *v, __global uint *kscale,
                             __global uint *vscale, __global uint *index_k, __global const uint *src_table,
                             __global const uint *dst_table, uint src_slot, uint dst_slot, uint src_start,
                             uint dst_start, uint count, bool packed4)
{
    uint row = get_group_id(0), lid = get_local_id(0);
    if (row >= count)
        return;
    uint blocks = packed4 ? 2048 : 1024, slots = packed4 ? 64 : 16;
    uint capacity = blocks * 32;
    if (src_slot >= slots || dst_slot >= slots || src_start >= capacity || dst_start >= capacity ||
        row >= capacity - src_start || row >= capacity - dst_start)
        return;
    uint src_pos = src_start + row, dst_pos = dst_start + row;
    uint src_blk = src_table[src_slot * blocks + (src_pos >> 5)];
    uint dst_blk = dst_table[dst_slot * blocks + (dst_pos >> 5)];
    if (src_blk >= blocks || dst_blk >= blocks)
        return;
    size_t src = src_blk * 32 + (src_pos & 31);
    size_t dst = dst_blk * 32 + (dst_pos & 31);
    if (src == dst)
        return;

    uint words = packed4 ? 160 : 320;
    for (uint i = lid; i < words; i += 64) {
        k[dst * words + i] = k[src * words + i];
        v[dst * words + i] = v[src * words + i];
    }
    __global uint *index = index_k;
    index[dst * 64 + lid] = index[src * 64 + lid];
    uint scales = packed4 ? 20 : 8;
    if (lid < scales) {
        __global uint *ks = kscale, *vs = vscale;
        ks[dst * scales + lid] = ks[src * scales + lid];
        vs[dst * scales + lid] = vs[src * scales + lid];
    }
}

WG(64) __kernel void copy_splice_int8_kv(OUT(k8), OUT(v8), OUT(kscale), OUT(vscale), OUT(index_k),
                                        IN(src_table), IN(dst_table), uint src_slot, uint dst_slot,
                                        uint src_start, uint dst_start, uint count)
{
    copy_splice_kv(AT(uint, k8), AT(uint, v8), AT(uint, kscale), AT(uint, vscale), AT(uint, index_k),
                    AT(const uint, src_table), AT(const uint, dst_table), src_slot, dst_slot, src_start,
                    dst_start, count, false);
}

WG(64) __kernel void copy_splice_int4_kv(OUT(k4), OUT(v4), OUT(kscale), OUT(vscale), OUT(index_k),
                                        IN(src_table), IN(dst_table), uint src_slot, uint dst_slot,
                                        uint src_start, uint dst_start, uint count)
{
    copy_splice_kv(AT(uint, k4), AT(uint, v4), AT(uint, kscale), AT(uint, vscale), AT(uint, index_k),
                    AT(const uint, src_table), AT(const uint, dst_table), src_slot, dst_slot, src_start,
                    dst_start, count, true);
}
