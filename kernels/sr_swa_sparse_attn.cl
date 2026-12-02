#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline void sr_swa_block(__global const half *k, __global const half *v,
                                size_t physical_head, uint length, float bias,
                                float16 q, __local float *logits,
                                float2 *weighted, float *running_max, float *denominator)
{
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint t = i * 8 + sg;
        float partial = 0.0f;
        if (t < length) {
            float16 key = vload_half16(lane, k + physical_head + t * 1280);
            partial = dot(q.s0123, key.s0123) + dot(q.s4567, key.s4567)
                    + dot(q.s89ab, key.s89ab) + dot(q.scdef, key.scdef);
        }
        float score = sub_group_reduce_add(partial) * 0.08838834764831845f + bias;
        if (lane == 0)
            logits[t] = t < length ? score : -INFINITY;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float4 scores = (float4)(logits[lane], logits[8 + lane], logits[16 + lane], logits[24 + lane]);
    float block_max = sub_group_reduce_max(fmax(fmax(scores.x, scores.y), fmax(scores.z, scores.w)));
    float next_max = fmax(*running_max, block_max);
    float decay = exp(*running_max - next_max);
    float4 weights = exp(scores - next_max);
    *denominator = *denominator * decay + sub_group_reduce_add(weights.x + weights.y + weights.z + weights.w);
    float2 result = *weighted * decay;
    uint lid = get_local_id(0);
    for (uint t = 0; t < length; ++t) {
        float weight = sub_group_broadcast(weights[t / 8], t % 8);
        result = fma(weight, vload_half2(lid, v + physical_head + t * 1280), result);
    }
    *weighted = result;
    *running_max = next_max;
    barrier(CLK_LOCAL_MEM_FENCE);
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void sr_swa_sparse_attn(__global const uchar *Q_base, ulong Q_off,
                                 __global const uchar *K_base, ulong K_off,
                                 __global const uchar *V_base, ulong V_off,
                                 __global const uchar *block_map_base, ulong block_map_off,
                                 __global const uchar *ids_base, ulong ids_off,
                                 __global const uchar *bias_base, ulong bias_off,
                                 __global const uchar *qpos_base, ulong qpos_off,
                                 __global uchar *O_base, ulong O_off,
                                 uint T, uint seq_len)
{
    uint row = get_group_id(0) / 10, head = get_group_id(0) % 10;
    if (row >= T)
        return;
    __global const uint *block_map = (__global const uint *)(block_map_base + block_map_off);
    __global const int *ids = (__global const int *)(ids_base + ids_off) + (size_t)row * 12;
    __global const float *bias = (__global const float *)(bias_base + bias_off) + (size_t)row * 12;
    uint qpos = ((__global const uint *)(qpos_base + qpos_off))[row];
    __global const half *q = (__global const half *)(Q_base + Q_off) + (size_t)row * 1280 + head * 128;
    __global const half *k = (__global const half *)(K_base + K_off);
    __global const half *v = (__global const half *)(V_base + V_off);
    __global half *o = (__global half *)(O_base + O_off) + (size_t)row * 1280 + head * 128;
    __local float logits[32];
    float16 query = vload_half16(get_sub_group_local_id(), q);
    float2 weighted = 0.0f;
    float running_max = -INFINITY, denominator = 0.0f;
    uint end = min(qpos, seq_len) + (qpos < seq_len);
    uint split = min(end, qpos >= 128 ? qpos - 127 : 0u);

    for (uint s = 0; s < 12; ++s) {
        int b = ids[s];
        if (b >= 0 && (uint)b < (split + 31) / 32) {
            uint start = (uint)b * 32;
            size_t physical_head = (size_t)block_map[b] * 32 * 1280 + head * 128;
            sr_swa_block(k, v, physical_head, min(32u, split - start), bias[s],
                         query, logits, &weighted, &running_max, &denominator);
        }
    }

    for (uint start = split; start < end;) {
        uint in_block = start % 32;
        uint length = min(32 - in_block, end - start);
        size_t physical_head = ((size_t)block_map[start / 32] * 32 + in_block) * 1280 + head * 128;
        sr_swa_block(k, v, physical_head, length, 0.0f, query, logits,
                     &weighted, &running_max, &denominator);
        start += length;
    }
    vstore_half2_rte(denominator > 0.0f ? weighted / denominator : (float2)(0), get_local_id(0), o);
}

#define SR_DECODE_SPLITS 16
#define SR_DECODE_STRIDE 130

static inline void sr_decode_empty_partial(__global float *partial, uint lid)
{
    vstore2((float2)(0.0f), lid, partial);
    if (!lid)
        vstore2((float2)(-INFINITY, 0.0f), 64, partial);
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void sr_swa_decode_splitk(__global const uchar *Q_base, ulong Q_off,
                                   __global const uchar *K_base, ulong K_off,
                                   __global const uchar *V_base, ulong V_off,
                                   __global const uchar *block_map_base, ulong block_map_off,
                                   __global const uchar *ids_base, ulong ids_off,
                                   __global const uchar *bias_base, ulong bias_off,
                                   __global const uchar *qpos_base, ulong qpos_off,
                                   __global uchar *partial_base, ulong partial_off, uint seq_len)
{
    uint head = get_group_id(0) / SR_DECODE_SPLITS, split = get_group_id(0) % SR_DECODE_SPLITS;
    uint qpos = *(__global const uint *)(qpos_base + qpos_off);
    uint end = min(qpos, seq_len) + (qpos < seq_len);
    uint local_start = min(end, qpos >= 128 ? qpos - 127 : 0u);
    uint start, length;
    float bias = 0.0f;
    if (split < 12) {
        int block = ((__global const int *)(ids_base + ids_off))[split];
        start = (uint)block * 32;
        length = block >= 0 && (uint)block < (local_start + 31) / 32 ? min(32u, local_start - start) : 0;
        bias = ((__global const float *)(bias_base + bias_off))[split];
    } else {
        start = local_start + (split - 12) * 32;
        length = start < end ? min(32u, end - start) : 0;
    }

    uint lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    __global float *partial = (__global float *)(partial_base + partial_off) + get_group_id(0) * SR_DECODE_STRIDE;
    if (!length) {
        sr_decode_empty_partial(partial, lid);
        return;
    }

    __global const uint *block_map = (__global const uint *)(block_map_base + block_map_off);
    __global const half *q = (__global const half *)(Q_base + Q_off) + head * 128;
    __global const half *k = (__global const half *)(K_base + K_off);
    __global const half *v = (__global const half *)(V_base + V_off);
    uint first_length = min(32 - start % 32, length);
    size_t first = ((size_t)block_map[start / 32] * 32 + start % 32) * 1280 + head * 128;
    size_t second = first_length < length ? (size_t)block_map[start / 32 + 1] * 32 * 1280 + head * 128 : 0;
    float8 q0 = vload_half8(2 * lane, q), q1 = vload_half8(2 * lane + 1, q);
    __local float logits[32], accumulators[8 * 128];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint t = i * 8 + sg;
        float score = 0.0f;
        if (t < length) {
            size_t input = t < first_length ? first + t * 1280 : second + (t - first_length) * 1280;
            float8 k0 = vload_half8(2 * lane, k + input), k1 = vload_half8(2 * lane + 1, k + input);
            score = dot(q0.lo, k0.lo) + dot(q0.hi, k0.hi) + dot(q1.lo, k1.lo) + dot(q1.hi, k1.hi);
        }
        score = sub_group_reduce_add(score) * 0.08838834764831845f + bias;
        if (!lane)
            logits[t] = t < length ? score : -INFINITY;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float4 scores = (float4)(logits[lane], logits[8 + lane], logits[16 + lane], logits[24 + lane]);
    float max_score = sub_group_reduce_max(fmax(fmax(scores.x, scores.y), fmax(scores.z, scores.w)));
    if (max_score == -INFINITY) {
        sr_decode_empty_partial(partial, lid);
        return;
    }
    float4 weights = exp(scores - max_score);
    float mass = sub_group_reduce_add(weights.x + weights.y + weights.z + weights.w);
    float8 acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint t = i * 8 + sg;
        float weight = sub_group_broadcast(weights[i], sg);
        if (t < length) {
            size_t input = t < first_length ? first + t * 1280 : second + (t - first_length) * 1280;
            acc0 = fma(weight, vload_half8(2 * lane, v + input), acc0);
            acc1 = fma(weight, vload_half8(2 * lane + 1, v + input), acc1);
        }
    }
    vstore8(acc0, 16 * sg + 2 * lane, accumulators);
    vstore8(acc1, 16 * sg + 2 * lane + 1, accumulators);
    barrier(CLK_LOCAL_MEM_FENCE);

    float2 sum = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        sum += vload2(lid, accumulators + i * 128);
    vstore2(sum, lid, partial);
    if (!lid)
        vstore2((float2)(max_score, mass), 64, partial);
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void sr_swa_decode_reduce(__global const uchar *partial_base, ulong partial_off,
                                   __global uchar *O_base, ulong O_off)
{
    uint head = get_group_id(0), lane = get_sub_group_local_id(), lid = get_local_id(0);
    __global const float *partial = (__global const float *)(partial_base + partial_off)
                                   + head * SR_DECODE_SPLITS * SR_DECODE_STRIDE;
    __local float weights[SR_DECODE_SPLITS], denominator;
    if (!get_sub_group_id()) {
        float2 a = vload2(64, partial + lane * SR_DECODE_STRIDE);
        float2 b = vload2(64, partial + (lane + 8) * SR_DECODE_STRIDE);
        bool valid_a = a.y > 0.0f && a.x != -INFINITY;
        bool valid_b = b.y > 0.0f && b.x != -INFINITY;
        float max_score = sub_group_reduce_max(fmax(valid_a ? a.x : -INFINITY, valid_b ? b.x : -INFINITY));
        float wa = valid_a ? exp(a.x - max_score) : 0.0f;
        float wb = valid_b ? exp(b.x - max_score) : 0.0f;
        weights[lane] = wa;
        weights[lane + 8] = wb;
        float mass = sub_group_reduce_add((valid_a ? wa * a.y : 0.0f) + (valid_b ? wb * b.y : 0.0f));
        if (!lane)
            denominator = mass;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float2 sum = 0.0f;
    if (denominator > 0.0f) {
        for (uint s = 0; s < SR_DECODE_SPLITS; ++s) {
            float weight = weights[s];
            if (weight != 0.0f)
                sum = fma(weight, vload2(lid, partial + s * SR_DECODE_STRIDE), sum);
        }
        sum /= denominator;
    }
    vstore_half2_rte(sum, lid, (__global half *)(O_base + O_off) + head * 128);
}
