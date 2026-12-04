#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#define LLM_SIMD8 __attribute__((intel_reqd_sub_group_size(8)))
#define LLM_WG64 LLM_SIMD8 __attribute__((reqd_work_group_size(64, 1, 1)))

static inline half swiglu(half gate, half up)
{
    float g = (float)gate;
    half silu = convert_half_rte(g / (1.0f + exp(-g)));
    return convert_half_rte((float)silu * (float)up);
}

LLM_WG64 __kernel void swiglu_f16(__global const uchar *gate_base, ulong gate_off,
                                  __global const uchar *up_base, ulong up_off,
                                  __global uchar *Y_base, ulong Y_off, uint count)
{
    size_t i = get_global_id(0);
    if (i < count) {
        half gate = ((__global const half *)(gate_base + gate_off))[i];
        half up = ((__global const half *)(up_base + up_off))[i];
        ((__global half *)(Y_base + Y_off))[i] = swiglu(gate, up);
    }
}

LLM_WG64 __kernel void residual_add_f16(__global const uchar *X_base, ulong X_off,
                                        __global const uchar *R_base, ulong R_off,
                                        __global uchar *Y_base, ulong Y_off, uint count)
{
    size_t i = get_global_id(0);
    if (i < count) {
        float x = (float)((__global const half *)(X_base + X_off))[i];
        float r = (float)((__global const half *)(R_base + R_off))[i];
        ((__global half *)(Y_base + Y_off))[i] = convert_half_rte(x + r);
    }
}

LLM_WG64 __kernel void dash_sanitize_f16(__global const uchar *X_base, ulong X_off,
                                         __global uchar *Y_base, ulong Y_off, uint count)
{
    size_t i = get_global_id(0);
    if (i < count) {
        half x = ((__global const half *)(X_base + X_off))[i];
        ((__global half *)(Y_base + Y_off))[i] = isfinite(x) ? x : (half)0;
    }
}

LLM_WG64 __kernel void dash_index_to_float(__global const uchar *X_base, ulong X_off,
                                           __global uchar *Y_base, ulong Y_off, uint count)
{
    size_t i = get_global_id(0);
    if (i < count) {
        float x = (float)((__global const half *)(X_base + X_off))[i];
        ((__global float *)(Y_base + Y_off))[i] = isfinite(x) ? x : 0.0f;
    }
}

LLM_WG64 __kernel void embedding_lookup_f16(__global const uchar *W_base, ulong W_off,
                                            __global const uchar *ids_base, ulong ids_off,
                                            __global uchar *Y_base, ulong Y_off, uint T, uint D)
{
    size_t i = get_global_id(0);
    if (i < (size_t)T * D) {
        uint token = ((__global const uint *)(ids_base + ids_off))[i / D];
        ((__global half *)(Y_base + Y_off))[i] = ((__global const half *)(W_base + W_off))[(size_t)token * D + i % D];
    }
}

static inline float llm_dot_f16(__global const half *x, __global const half *w, uint D)
{
    uint lane = get_sub_group_local_id();
    float8 products = 0.0f;
    uint i = 8 * lane;
    for (; i + 8 <= D; i += 64)
        products = fma(vload_half8(0, x + i), vload_half8(0, w + i), products);
    float partial = dot(products.lo + products.hi, (float4)(1));
    for (; i < D; ++i)
        partial = fma((float)x[i], (float)w[i], partial);
    return sub_group_reduce_add(partial);
}

LLM_WG64 __kernel void moe_gate_logits(__global const uchar *X_base, ulong X_off,
                                       __global const uchar *W_base, ulong W_off,
                                       __global uchar *Y_base, ulong Y_off, uint T, uint D)
{
    size_t row = get_group_id(0) / 8;
    if (row >= T)
        return;
    uint expert = (get_group_id(0) % 8) * 8 + get_sub_group_id();
    __global const half *x = (__global const half *)(X_base + X_off) + row * D;
    __global const half *w = (__global const half *)(W_base + W_off) + (size_t)expert * D;
    float score = llm_dot_f16(x, w, D);
    if (!get_sub_group_local_id())
        ((__global float *)(Y_base + Y_off))[row * 64 + expert] = score;
}

static inline void route_top6(__global const float *logits, __global uint *ids, __global float *prob,
                              __local float *maxima, __local float *totals,
                              __local float *probabilities, __local uint *experts)
{
    uint lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    float logit = logits[lid];
    float top = sub_group_reduce_max(logit);
    if (!lane)
        maxima[sg] = top;
    barrier(CLK_LOCAL_MEM_FENCE);
    top = sub_group_reduce_max(maxima[lane]);
    float mass = exp(logit - top), subtotal = sub_group_reduce_add(mass);
    if (!lane)
        totals[sg] = subtotal;
    barrier(CLK_LOCAL_MEM_FENCE);
    float candidate = mass / sub_group_reduce_add(totals[lane]);

    for (uint rank = 0; rank < 6; ++rank) {
        float high = sub_group_reduce_max(isnan(candidate) ? -INFINITY : candidate);
        uint winner = sub_group_reduce_min(candidate == high ? lid : UINT_MAX);
        if (!lane) {
            probabilities[rank * 8 + sg] = high;
            experts[rank * 8 + sg] = winner;
        }
        if (lid == winner)
            candidate = -1.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        uint at = lane;
        for (uint rank = 0; rank < 6; ++rank) {
            float p = probabilities[at];
            uint expert = experts[at];
            float best = sub_group_reduce_max(p);
            uint winner = sub_group_reduce_min(p == best ? expert : UINT_MAX);
            if (!lane) {
                ids[rank] = winner == UINT_MAX ? 0 : winner;
                prob[rank] = winner == UINT_MAX ? (rank == 0 ? candidate : -1.0f) : best;
            }
            if (winner != UINT_MAX && winner == expert)
                at += 8;
        }
    }
}

LLM_WG64 __kernel void moe_route_top6(__global const uchar *logits_base, ulong logits_off,
                                      __global uchar *ids_base, ulong ids_off,
                                      __global uchar *prob_base, ulong prob_off, uint T)
{
    size_t row = get_group_id(0);
    if (row >= T)
        return;
    __local float maxima[8], totals[8], probabilities[6 * 8];
    __local uint experts[6 * 8];
    route_top6((__global const float *)(logits_base + logits_off) + row * 64,
               (__global uint *)(ids_base + ids_off) + row * 6,
               (__global float *)(prob_base + prob_off) + row * 6, maxima, totals, probabilities, experts);
}

LLM_WG64 __kernel void moe_bucket_top6(__global const uchar *ids_base, ulong ids_off,
                                       __global uchar *offset_base, ulong offset_off,
                                       __global uchar *src_base, ulong src_off,
                                       __global uchar *remap_base, ulong remap_off,
                                       __global uchar *tiles_base, ulong tiles_off, uint jobs, uint tile_capacity)
{
    uint expert = get_local_id(0);
    __global const uint *ids = (__global const uint *)(ids_base + ids_off);
    __global uint *offsets = (__global uint *)(offset_base + offset_off);
    __global uint *src = (__global uint *)(src_base + src_off);
    __global uint *remap = (__global uint *)(remap_base + remap_off);
    __global uint2 *tiles = (__global uint2 *)(tiles_base + tiles_off);
    __local uchar selected[768 * 6];
    __local uint counts[64];
    if (jobs > sizeof(selected)) {
        if (!expert)
            tiles[0] = (uint2)(0);
        return;
    }
    for (uint job = expert; job < jobs; job += 64)
        selected[job] = (uchar)ids[job];
    barrier(CLK_LOCAL_MEM_FENCE);

    uint count = 0;
    for (uint job = 0; job < jobs; ++job)
        count += selected[job] == expert;
    counts[expert] = count;
    barrier(CLK_LOCAL_MEM_FENCE);

    uint start = 0, tile_start = 0;
    for (uint e = 0; e < expert; ++e) {
        start += counts[e];
        tile_start += (counts[e] + 15) / 16;
    }
    offsets[expert] = start;
    uint tile_end = tile_start + (count + 15) / 16;
    if (expert == 63) {
        offsets[64] = start + count;
        tiles[0] = (uint2)(tile_end <= tile_capacity ? tile_end : 0, 0);
    }
    if (tile_end > tile_capacity)
        return;
    for (uint row = 0; row < count; row += 16)
        tiles[++tile_start] = (uint2)(expert, start + row);

    if (count != 0) {
        for (uint job = 0; job < jobs; ++job) {
            if (selected[job] == expert) {
                src[start] = job / 6;
                remap[job] = start++;
            }
        }
    }
}

LLM_WG64 __kernel void moe_merge_f16(__global const uchar *routed_base, ulong routed_off,
                                     __global const uchar *shared_base, ulong shared_off,
                                     __global const uchar *job_base, ulong job_off,
                                     __global const uchar *prob_base, ulong prob_off,
                                     __global uchar *Y_base, ulong Y_off, uint T, uint D)
{
    size_t i = get_global_id(0), row = i / D;
    if (row >= T)
        return;
    uint d = i % D;
    __global const uint *job = (__global const uint *)(job_base + job_off) + row * 6;
    __global const float *prob = (__global const float *)(prob_base + prob_off) + row * 6;
    __global const half *routed = (__global const half *)(routed_base + routed_off);
    __global const half *shared = (__global const half *)(shared_base + shared_off);
    float sum = 0.0f;
    #pragma unroll
    for (uint slot = 0; slot < 6; ++slot)
        sum = fma(prob[slot], (float)routed[(size_t)job[slot] * D + d], sum);
    ((__global half *)(Y_base + Y_off))[i] = convert_half_rte(sum + (float)shared[i]);
}

LLM_WG64 __kernel void fp16_lm_head_gemv(__global const uchar *X_base, ulong X_off,
                                        __global const uchar *W_base, ulong W_off,
                                        __global uchar *Y_base, ulong Y_off, uint N, uint K)
{
    size_t col = get_group_id(0) * 8 + get_sub_group_id();
    __global const half *x = (__global const half *)(X_base + X_off);
    __global const half *w = (__global const half *)(W_base + W_off);
    float score = col < N ? llm_dot_f16(x, w + col * K, K) : 0.0f;
    if (col < N && !get_sub_group_local_id())
        ((__global half *)(Y_base + Y_off))[col] = convert_half_rte(score);
}

static inline void argmax_update(float score, uint index, __private float *best, __private uint *id)
{
    if (score > *best || (score == *best && index < *id)) {
        *best = score;
        *id = index;
    }
}

static inline void argmax_finish(float best, uint id, __local float *scores, __local uint *ids,
                                 __global uint *result)
{
    uint lane = get_sub_group_local_id(), sg = get_sub_group_id();
    float top = sub_group_reduce_max(best);
    id = sub_group_reduce_min(best == top ? id : UINT_MAX);
    if (!lane) {
        scores[sg] = top;
        ids[sg] = id;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float a = scores[lane], b = scores[lane + 8];
        top = sub_group_reduce_max(fmax(a, b));
        id = sub_group_reduce_min(min(a == top ? ids[lane] : UINT_MAX,
                                     b == top ? ids[lane + 8] : UINT_MAX));
        if (!lane)
            *result = id;
    }
}

#define LLM_WG128 LLM_SIMD8 __attribute__((reqd_work_group_size(128, 1, 1)))
#define DECODE_WIDTH 1280
#define DECODE_HEAD 128
#define DECODE_DENSE_WIDTH 6848
#define HALF_IN(name) __global const uchar *name##_base, ulong name##_off
#define HALF_OUT(name) __global uchar *name##_base, ulong name##_off
#define AT(type, name) ((__global type *)(name##_base + name##_off))

LLM_WG128 __kernel void logits_argmax_f16(HALF_IN(logits), HALF_OUT(id), uint N)
{
    float best = -INFINITY;
    uint id = UINT_MAX;
    __local float scores[16];
    __local uint ids[16];
    for (uint i = get_local_id(0); i < N; i += 128)
        argmax_update((float)AT(const half, logits)[i], i, &best, &id);
    argmax_finish(best, id, scores, ids, AT(uint, id));
}

static inline half8 decode_block_load(__global const half *x)
{
    return as_half8(intel_sub_group_block_read4((__global const uint *)x));
}

static inline void decode_cache_input(__global const half *x, __local half8 *cache, uint K)
{
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
    for (uint i = 64 * sg; i < K; i += 8 * get_local_size(0))
        cache[i / 8 + lane] = decode_block_load(x + i);
    barrier(CLK_LOCAL_MEM_FENCE);
}

static inline void decode_rms_input(__global const half *x, __global const half *w, __local half8 *cache,
                                    __local float *squares)
{
    uint lid = get_local_id(0), lane = get_sub_group_local_id();
    float partial = 0.0f;
    for (uint i = lid; i < DECODE_WIDTH; i += 128) {
        float value = (float)x[i];
        partial = fma(value, value, partial);
    }
    float square = sub_group_reduce_add(partial);
    if (!lane)
        squares[get_sub_group_id()] = square;
    barrier(CLK_LOCAL_MEM_FENCE);
    float scale = rsqrt(sub_group_reduce_add(squares[lane] + squares[lane + 8]) / (float)DECODE_WIDTH + 1e-6f);
    for (uint i = lid; i < DECODE_WIDTH / 8; i += 128) {
        uint start = 64 * (i / 8);
        half8 scaled = convert_half8_rte(convert_float8(decode_block_load(x + start)) * scale);
        cache[i] = convert_half8_rte(convert_float8(scaled) * convert_float8(decode_block_load(w + start)));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

static inline float8 decode_accumulate_f16(__local const half8 *x, __global const half *w, uint K, bool sanitize)
{
    uint lane = get_sub_group_local_id();
    float8 sum = 0.0f;
    for (uint i = 0; i < K; i += 64) {
        float8 input = convert_float8(x[i / 8 + lane]);
        if (sanitize)
            input = select((float8)(0.0f), input, isfinite(input));
        sum = fma(input, convert_float8(decode_block_load(w + i)), sum);
    }
    return sum;
}

static inline float decode_finish_dot_f16(float8 sum)
{
    return sub_group_reduce_add(dot(sum.lo + sum.hi, (float4)(1)));
}

static inline float decode_dot_f16(__local const half8 *x, __global const half *w, uint K, bool sanitize)
{
    return decode_finish_dot_f16(decode_accumulate_f16(x, w, K, sanitize));
}

static inline float2 decode_dot2_f16(__local const half8 *x, __global const half *a,
                                    __global const half *b)
{
    uint lane = get_sub_group_local_id();
    float8 left = 0.0f, right = 0.0f;
    for (uint i = 0; i < DECODE_WIDTH; i += 64) {
        float8 input = convert_float8(x[i / 8 + lane]);
        left = fma(input, convert_float8(decode_block_load(a + i)), left);
        right = fma(input, convert_float8(decode_block_load(b + i)), right);
    }
    return (float2)(sub_group_reduce_add(dot(left.lo + left.hi, (float4)(1))),
                    sub_group_reduce_add(dot(right.lo + right.hi, (float4)(1))));
}

LLM_WG64 __kernel void fp16_gemv(HALF_IN(x), HALF_IN(w), HALF_OUT(y), uint N, uint K, uint add_residual)
{
    __local half8 input[DECODE_DENSE_WIDTH / 8];
    decode_cache_input(AT(const half, x), input, K);
    uint col = get_group_id(0) * 8 + get_sub_group_id();
    if (col < N) {
        float score = decode_dot_f16(input, AT(const half, w) + (size_t)col * K, K, false);
        if (!get_sub_group_local_id()) {
            half value = convert_half_rte(score);
            if (add_residual)
                value = convert_half_rte((float)value + (float)AT(half, y)[col]);
            AT(half, y)[col] = value;
        }
    }
}

LLM_WG128 __kernel void fp16_gateup_swiglu(HALF_IN(x), HALF_IN(rms), HALF_IN(g), HALF_IN(u), HALF_OUT(y), uint N,
                                         HALF_IN(router), HALF_OUT(logits))
{
    uint col = get_group_id(0) * 16 + get_sub_group_id();
    __local half8 input[DECODE_WIDTH / 8];
    __local float squares[16];
    decode_rms_input(AT(const half, x), AT(const half, rms), input, squares);
    if (col < N) {
        size_t offset = (size_t)col * DECODE_WIDTH;
        float2 gu = decode_dot2_f16(input, AT(const half, g) + offset, AT(const half, u) + offset);
        if (!get_sub_group_local_id())
            AT(half, y)[col] = swiglu(convert_half_rte(gu.x), convert_half_rte(gu.y));
    } else if (col - N < 64) {
        uint expert = col - N;
        float score = decode_dot_f16(input, AT(const half, router) + (size_t)expert * DECODE_WIDTH,
                                     DECODE_WIDTH, false);
        if (!get_sub_group_local_id())
            AT(float, logits)[expert] = score;
    }
}

LLM_WG64 __kernel void fp16_shared_down_route(HALF_IN(x), HALF_IN(w), HALF_OUT(shared), uint K,
                                              HALF_IN(logits), HALF_OUT(ids), HALF_OUT(prob))
{
    uint group = get_group_id(0);
    __local float maxima[8], totals[8], probabilities[6 * 8];
    __local uint experts[6 * 8];
    __local half8 input[2 * 896 / 8];
    __local float2 ordered[8 * 32];
    if (group == DECODE_WIDTH / 8) {
        route_top6(AT(const float, logits), AT(uint, ids), AT(float, prob), maxima, totals, probabilities, experts);
    } else {
        uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
        uint col = group * 8 + sg;
        decode_cache_input(AT(const half, x), input, K);
        float8 sum = decode_accumulate_f16(input, AT(const half, w) + (size_t)col * K, K, false);
        __local float2 *dst = ordered + 32 * sg;
        dst[lane] = sum.s01;
        dst[8 + lane] = sum.s23;
        dst[16 + lane] = sum.s45;
        dst[24 + lane] = sum.s67;
        barrier(CLK_LOCAL_MEM_FENCE);
        float score = decode_finish_dot_f16((float8)(dst[4 * lane], dst[4 * lane + 1],
                                                    dst[4 * lane + 2], dst[4 * lane + 3]));
        if (!lane)
            AT(half, shared)[col] = convert_half_rte(score);
    }
}

#pragma OPENCL FP_CONTRACT OFF
static inline half2 decode_rotate(half2 pair, half2 rope)
{
    return pair * rope.x + (half2)(-pair.y, pair.x) * rope.y;
}
#pragma OPENCL FP_CONTRACT ON

LLM_WG64 __kernel void decode_embedding(HALF_IN(w), HALF_IN(coords), HALF_OUT(x), HALF_OUT(rope))
{
    uint i = get_global_id(0);
    __global const uint *coord = AT(const uint, coords);
    AT(half, x)[i] = AT(const half, w)[(size_t)coord[0] * DECODE_WIDTH + i];
    if (i < 64) {
        float angle = i == 63 ? (float)(coord[2] & 1)
                              : (float)coord[1] * pow(10000.0f, -(float)i / 63.0f);
        float cosine;
        float sine = sincos(angle, &cosine);
        AT(half2, rope)[i] = (half2)(convert_half_rte(cosine), convert_half_rte(sine));
    }
}

LLM_WG128 __kernel void decode_qkv_index(HALF_IN(x), HALF_IN(rms), HALF_IN(wq), HALF_IN(wk), HALF_IN(wv),
                                        HALF_IN(wiq), HALF_IN(wik), HALF_IN(rope), HALF_IN(slot),
                                        HALF_OUT(q), HALF_OUT(key), HALF_OUT(value), HALF_OUT(index))
{
    uint col = get_group_id(0) * 16 + get_sub_group_id();
    uint lane = get_sub_group_local_id();
    uint dst = *AT(const uint, slot);
    __local half8 input[DECODE_WIDTH / 8];
    __local float squares[16];
    decode_rms_input(AT(const half, x), AT(const half, rms), input, squares);
    if (col < DECODE_WIDTH) {
        uint r = col % 64;
        uint j = (col / 64) * DECODE_HEAD + r;
        __global const half *w = col < DECODE_WIDTH / 2 ? AT(const half, wq) : AT(const half, wk);
        if (col >= DECODE_WIDTH / 2)
            j -= DECODE_WIDTH;
        float2 score = decode_dot2_f16(input, w + (size_t)j * DECODE_WIDTH, w + (size_t)(j + 64) * DECODE_WIDTH);
        if (!lane) {
            half2 output = decode_rotate(convert_half2_rte(score), AT(const half2, rope)[r]);
            __global half *y = col < DECODE_WIDTH / 2 ? AT(half, q)
                                                       : AT(half, key) + (size_t)dst * DECODE_WIDTH;
            y[j] = output.x;
            y[j + 64] = output.y;
        }
    } else if (col < 2 * DECODE_WIDTH) {
        uint j = col - DECODE_WIDTH;
        float score = decode_dot_f16(input, AT(const half, wv) + (size_t)j * DECODE_WIDTH, DECODE_WIDTH, false);
        if (!lane)
            AT(half, value)[(size_t)dst * DECODE_WIDTH + j] = convert_half_rte(score);
    } else {
        uint j = col - 2 * DECODE_WIDTH;
        __global const half *w = j < DECODE_HEAD ? AT(const half, wiq) : AT(const half, wik);
        w += (size_t)(j % DECODE_HEAD) * DECODE_WIDTH;
        float score = decode_dot_f16(input, w, DECODE_WIDTH, true);
        if (!lane)
            AT(half, index)[j] = convert_half_rte(score);
    }
}

LLM_WG64 __kernel void fp16_head_partial_max(HALF_IN(x), HALF_IN(w), HALF_OUT(pairs), uint N, uint K)
{
    uint group = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    float best = -INFINITY;
    uint id = UINT_MAX;
    __local float scores[8];
    __local uint ids[8];
    for (uint col = 32 * group + sg; col < min(32 * (group + 1), N); col += 8) {
        float score = llm_dot_f16(AT(const half, x), AT(const half, w) + (size_t)col * K, K);
        argmax_update((float)convert_half_rte(score), col, &best, &id);
    }
    if (!lane) {
        scores[sg] = best;
        ids[sg] = id;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float top = sub_group_reduce_max(scores[lane]);
        uint winner = sub_group_reduce_min(scores[lane] == top ? ids[lane] : UINT_MAX);
        if (!lane)
            AT(uint2, pairs)[group] = (uint2)(as_uint(top), winner);
    }
}

LLM_WG128 __kernel void argmax_pairs(HALF_IN(pairs), HALF_OUT(id), uint N)
{
    float best = -INFINITY;
    uint id = UINT_MAX;
    __local float scores[16];
    __local uint ids[16];
    for (uint i = get_local_id(0); i < N; i += 128) {
        uint2 pair = AT(const uint2, pairs)[i];
        argmax_update(as_float(pair.x), pair.y, &best, &id);
    }
    argmax_finish(best, id, scores, ids, AT(uint, id));
}

LLM_WG128 __kernel void argmax_split_pairs(HALF_IN(score), HALF_IN(index), HALF_OUT(id), uint N)
{
    size_t row = get_group_id(0), offset = row * N;
    float best = -INFINITY;
    uint id = UINT_MAX;
    __local float scores[16];
    __local uint ids[16];
    for (uint i = get_local_id(0); i < N; i += 128)
        argmax_update(AT(const float, score)[offset + i], AT(const uint, index)[offset + i], &best, &id);
    argmax_finish(best, id, scores, ids, AT(uint, id) + row);
}
