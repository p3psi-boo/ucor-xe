#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL FP_CONTRACT OFF

#define DASH_WG128 __attribute__((intel_reqd_sub_group_size(8))) \
                   __attribute__((reqd_work_group_size(128, 1, 1)))
#define DASH_IN(name) __global const uchar *name##_base, ulong name##_off
#define DASH_OUT(name) __global uchar *name##_base, ulong name##_off
#define DASH_AT(type, name) ((__global type *)(name##_base + name##_off))

typedef struct {
    uint page_found[16], top_ids[64];
    uchar valid[512];
    float scores[512], top_scores[64];
} DashScratch;

static inline bool dash_has_page(__global const uint *bits, uint block)
{
    return ((bits[block / 32] >> (block % 32)) & 1) != 0;
}

static inline void dash_route(float16 query, __global const float *k, __global const uint *map,
                              __global const uint *bits, uint qpos, __global int *ids,
                              __global float *bias, uint blocks, __local DashScratch *scratch)
{
    uint lid = get_local_id(0), lane = get_sub_group_local_id(), sg = get_sub_group_id();
    uint qblock = qpos / 32;
    uint visible = qblock >= 4 ? min(blocks, qblock - 3) : 0;
    if (!visible) {
        if (lid < 12) {
            ids[lid] = -1;
            bias[lid] = 0.0f;
        }
        return;
    }

    bool page = false;
    for (uint b = lid; b < visible; b += 128)
        page |= map[b] < 512 && dash_has_page(bits, b);
    bool subgroup_page = sub_group_any(page);
    if (!lane)
        scratch->page_found[sg] = subgroup_page;
    barrier(CLK_LOCAL_MEM_FENCE);
    bool prefer_page = sub_group_any(scratch->page_found[lane] | scratch->page_found[lane + 8]);

    for (uint b = sg; b < blocks; b += 16) {
        uint physical = b < visible ? map[b] : 512;
        bool candidate = physical < 512 && (!prefer_page || dash_has_page(bits, b));
        float partial = 0.0f;
        if (candidate) {
            float16 bar = vload16(lane, k + (size_t)physical * 128);
            partial = dot(query.s0123, bar.s0123) + dot(query.s4567, bar.s4567)
                    + dot(query.s89ab, bar.s89ab) + dot(query.scdef, bar.scdef);
        }
        float raw = sub_group_reduce_add(partial) * 0.08838834764831845f;
        if (!lane) {
            scratch->scores[b] = candidate && isfinite(raw)
                ? clamp(raw, -1.0e4f, 1.0e4f) * 11.313708498984761f : -1.0e4f;
            scratch->valid[b] = candidate;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint base = 128 * sg;
    if (base < blocks) {
        uint count = min(16u, blocks - base);
        float16 values;
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint b = base + 8 * i + lane;
            values[i] = b < blocks ? scratch->scores[b] : -INFINITY;
        }
        for (uint rank = 0; rank < count; ++rank) {
            float high = -INFINITY;
            uint best = UINT_MAX;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                float value = values[i];
                if (value > high) {
                    high = value;
                    best = base + 8 * i + lane;
                }
            }
            float top = sub_group_reduce_max(high);
            uint id = sub_group_reduce_min(high == top ? best : UINT_MAX);
            if (!lane) {
                scratch->top_scores[sg * 16 + rank] = scratch->scores[id];
                scratch->top_ids[sg * 16 + rank] = id;
            }
            #pragma unroll
            for (uint i = 0; i < 16; ++i)
                if (id == base + 8 * i + lane)
                    values[i] = -INFINITY;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (!lid) {
        uint M = min(16u, blocks), K = min(12u, M);
        uint buckets = (blocks + 127) / 128;
        uint4 cursors = 0;
        uint order[16];
        float u[16], sum = 0.0f, square_sum = 0.0f, taus[16];
        uint support = 0;
        float best = 0.0f;
        for (uint i = 0; i < M; ++i) {
            float score = -INFINITY;
            uint bucket = 0, id = UINT_MAX;
            for (uint b = 0; b < buckets; ++b) {
                if (cursors[b] < min(16u, blocks - 128 * b)) {
                    uint at = 16 * b + cursors[b];
                    float value = scratch->top_scores[at];
                    uint index = scratch->top_ids[at];
                    if (value > score || (value == score && index < id)) {
                        score = value;
                        id = index;
                        bucket = b;
                    }
                }
            }
            ++cursors[bucket];
            order[i] = id;
            if (!i)
                best = score;
            float r = (float)(i + 1);
            u[i] = (score - best) * 0.5f;
            sum += u[i];
            square_sum += u[i] * u[i];
            float mean = sum / r;
            float variance_sum = r * (square_sum / r - mean * mean);
            taus[i] = mean - sqrt(fmax((1.0f - variance_sum) / r, 0.0f));
            support += taus[i] <= u[i];
        }
        float tau = taus[max(support, 1u) - 1];
        float logs[12], log_sum = 0.0f;
        uint count = 0;
        for (uint i = 0; i < 12; ++i) {
            bool keep = i < K && scratch->valid[order[i]];
            ids[i] = keep ? (int)order[i] : -1;
            float p = keep ? fmax(u[i] - tau, 0.0f) : 0.0f;
            logs[i] = keep ? log(fmax(p * p, 1.0e-4f)) : 0.0f;
            log_sum += logs[i];
            count += keep;
        }
        float center = log_sum / (float)max(count, 1u);
        for (uint i = 0; i < 12; ++i)
            bias[i] = i < K && scratch->valid[order[i]] ? logs[i] - center : 0.0f;
    }
}

DASH_WG128 __kernel void dash_route_top12(DASH_IN(indexQ), DASH_IN(KBar), DASH_IN(block_map),
                                         DASH_IN(allow_bits), DASH_IN(qpos), DASH_OUT(ids), DASH_OUT(bias),
                                         uint T, uint blocks)
{
    uint row = get_group_id(0);
    if (row >= T)
        return;
    __local DashScratch scratch;
    float16 query = vload16(get_sub_group_local_id(), DASH_AT(const float, indexQ) + (size_t)row * 128);
    dash_route(query, DASH_AT(const float, KBar), DASH_AT(const uint, block_map),
               DASH_AT(const uint, allow_bits) + (size_t)row * ((blocks + 31) / 32),
               DASH_AT(const uint, qpos)[row], DASH_AT(int, ids) + (size_t)row * 12,
               DASH_AT(float, bias) + (size_t)row * 12, blocks, &scratch);
}

static inline half2 dash_rotate(half2 pair, half2 rope)
{
    return pair * rope.x + (half2)(-pair.y, pair.x) * rope.y;
}

#pragma OPENCL FP_CONTRACT ON

static inline void dash_decode_kbar(__global const float *k, __global const half *head,
                                   __global float *bar, uint length, __local float *logits,
                                   __local float *weights)
{
    uint lid = get_local_id(0), lane = get_sub_group_local_id(), sg = get_sub_group_id();
    if (sg < 4) {
        float16 cls = vload_half16(lane, head);
        for (uint i = sg; i < 32; i += 4) {
            float score = 0.0f;
            if (i < length) {
                float16 x = vload16(lane, k + i * 128);
                score = dot(x.s0123, cls.s0123) + dot(x.s4567, cls.s4567)
                      + dot(x.s89ab, cls.s89ab) + dot(x.scdef, cls.scdef);
            }
            float pooled = sub_group_reduce_add(score) * 0.08838834764831845f;
            if (!lane)
                logits[i] = i < length ? clamp(pooled, -1.0e4f, 1.0e4f) : -INFINITY;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg < 4) {
        float4 scores = (float4)(logits[lane], logits[8 + lane], logits[16 + lane], logits[24 + lane]);
        float top = sub_group_reduce_max(fmax(fmax(scores.x, scores.y), fmax(scores.z, scores.w)));
        float4 w = exp(scores - top);
        float den = fmax(sub_group_reduce_add(w.x + w.y + w.z + w.w), 1.0e-6f);
        weights[lid] = w[sg] / den;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < 32) {
        float4 result = 0.0f;
        for (uint i = 0; i < length; ++i)
            result = fma(weights[i], vload4(lid, k + i * 128), result);
        vstore4(result, lid, bar);
    }
}

DASH_WG128 __kernel void dash_route_decode(DASH_IN(x), DASH_IN(wq), DASH_IN(wk), DASH_IN(rope),
                                          DASH_IN(slot), DASH_OUT(key), DASH_IN(cls), DASH_OUT(KBar),
                                          DASH_IN(block_map), DASH_IN(allow_bits), DASH_IN(qpos),
                                          DASH_OUT(ids), DASH_OUT(bias), uint blocks)
{
    uint i = get_local_id(0), lane = get_sub_group_local_id();
    bool is_key = get_group_id(0) != 0;
    float value = (float)DASH_AT(const half, x)[(is_key ? 128 : 0) + i];
    value = isfinite(value) ? value : 0.0f;
    float square = sub_group_reduce_add(fma(value, value, 0.0f));
    __local float squares[16], query[128], logits[32], weights[32];
    __local half normalized[128];
    __local DashScratch scratch;
    if (!lane)
        squares[get_sub_group_id()] = square;
    barrier(CLK_LOCAL_MEM_FENCE);
    float scale = rsqrt(sub_group_reduce_add(squares[lane] + squares[lane + 8]) / 128.0f + 1e-6f);
    __global const half *w = is_key ? DASH_AT(const half, wk) : DASH_AT(const half, wq);
    value = clamp(value * scale, -1.0e4f, 1.0e4f);
    normalized[i] = convert_half_rte(clamp(value * (1.0f + (float)w[i]), -1.0e4f, 1.0e4f));
    barrier(CLK_LOCAL_MEM_FENCE);

    uint dst = *DASH_AT(const uint, slot);
    if (i < 64) {
        float2 v = convert_float2(dash_rotate((half2)(normalized[i], normalized[i + 64]),
                                              DASH_AT(const half2, rope)[i]));
        v = select((float2)(0.0f), v, isfinite(v));
        if (is_key) {
            __global float *out = DASH_AT(float, key) + (size_t)dst * 128;
            out[i] = v.x;
            out[i + 64] = v.y;
        } else {
            query[i] = v.x;
            query[i + 64] = v.y;
        }
    }
    if (is_key) {
        barrier(CLK_GLOBAL_MEM_FENCE);
        uint block = dst / 32;
        dash_decode_kbar(DASH_AT(const float, key) + (size_t)block * 32 * 128, DASH_AT(const half, cls),
                         DASH_AT(float, KBar) + (size_t)block * 128, dst % 32 + 1, logits, weights);
    } else {
        barrier(CLK_LOCAL_MEM_FENCE);
        dash_route(vload16(lane, query), DASH_AT(const float, KBar), DASH_AT(const uint, block_map),
                   DASH_AT(const uint, allow_bits), *DASH_AT(const uint, qpos), DASH_AT(int, ids),
                   DASH_AT(float, bias), blocks, &scratch);
    }
}
