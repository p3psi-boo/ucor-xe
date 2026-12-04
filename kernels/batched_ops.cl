#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define WG(size) __attribute__((intel_reqd_sub_group_size(8))) __attribute__((reqd_work_group_size(size, 1, 1)))
#define IN(name) __global const uchar *name##_base, ulong name##_off
#define OUT(name) __global uchar *name##_base, ulong name##_off
#define AT(type, name) ((__global type *)(name##_base + name##_off))

WG(128) __kernel void rms_norm_batched(IN(x), IN(w), OUT(y), uint R, uint dim, float eps)
{
    uint row = get_group_id(0), lid = get_local_id(0), lane = get_sub_group_local_id();
    if (row >= R)
        return;
    __global const half *input = AT(const half, x) + (size_t)row * dim;
    __global const half *weight = AT(const half, w);
    __global half *output = AT(half, y) + (size_t)row * dim;
    __local float squares[16];

    float partial = 0.0f;
    for (uint i = lid; i < dim; i += 128) {
        float value = (float)input[i];
        partial = fma(value, value, partial);
    }
    partial = sub_group_reduce_add(partial);
    if (!lane)
        squares[get_sub_group_id()] = partial;
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = sub_group_reduce_add(squares[lane] + squares[lane + 8]);
    float scale = rsqrt(sum / (float)dim + eps);

    for (uint i = lid; i < dim; i += 128) {
        half normalized = convert_half_rte((float)input[i] * scale);
        output[i] = convert_half_rte((float)normalized * (float)weight[i]);
    }
}

WG(64) __kernel void rms_norm_quantize_i8_batched(IN(x), IN(w), OUT(y_f16), OUT(y_i8), OUT(y_scale),
                                                   uint R, uint dim, float eps)
{
    uint row = get_group_id(0), lid = get_local_id(0), lane = get_sub_group_local_id();
    uint sg = get_sub_group_id();
    if (row >= R)
        return;
    __global const half *input = AT(const half, x) + (size_t)row * dim;
    __global const half *weight = AT(const half, w);
    __global half *output = AT(half, y_f16) + (size_t)row * dim;
    __global char *codes = AT(char, y_i8) + (size_t)row * dim;
    __local float2 squares[8];
    __local float maxima[8];

    float2 partial = 0.0f;
    for (uint i = lid; i < dim; i += 128) {
        float x0 = (float)input[i];
        partial.x = fma(x0, x0, partial.x);
        if (i + 64 < dim) {
            float x1 = (float)input[i + 64];
            partial.y = fma(x1, x1, partial.y);
        }
    }
    partial = (float2)(sub_group_reduce_add(partial.x), sub_group_reduce_add(partial.y));
    if (!lane)
        squares[sg] = partial;
    barrier(CLK_LOCAL_MEM_FENCE);
    float2 pair = squares[lane];
    float sum = sub_group_reduce_add(pair.x + pair.y);
    float inv_rms = rsqrt(sum / (float)dim + eps);

    float high = 0.0f;
    for (uint i = lid; i < dim; i += 64) {
        half normalized = convert_half_rte((float)input[i] * inv_rms);
        half value = convert_half_rte((float)normalized * (float)weight[i]);
        output[i] = value;
        high = fmax(high, fabs((float)value));
    }
    high = sub_group_reduce_max(high);
    if (!lane)
        maxima[sg] = high;
    barrier(CLK_LOCAL_MEM_FENCE);
    float scale = sub_group_reduce_max(maxima[lane]) / 127.0f;
    if (!lid)
        AT(float, y_scale)[row] = scale;
    for (uint i = lid; i < dim; i += 64)
        codes[i] = scale == 0.0f ? 0 : convert_char(clamp(rint((float)output[i] / scale), -127.0f, 127.0f));
}

WG(64) __kernel void add_residual_batched(OUT(dst), IN(src), uint R, uint dim)
{
    size_t i = get_global_id(0);
    if (i < (size_t)R * dim)
        AT(half, dst)[i] = convert_half_rte((float)AT(half, dst)[i] + (float)AT(const half, src)[i]);
}

static inline void batched_swiglu(__global const half *gate, __global const half *up,
                                  __global half *out, size_t count)
{
    size_t i = get_global_id(0);
    if (i < count) {
        float g = (float)gate[i];
        half silu = convert_half_rte(g / (1.0f + exp(-g)));
        out[i] = convert_half_rte((float)silu * (float)up[i]);
    }
}

WG(64) __kernel void shared_swiglu_batched(IN(gate), IN(up), OUT(out), uint R, uint dim)
{
    batched_swiglu(AT(const half, gate), AT(const half, up), AT(half, out), (size_t)R * dim);
}

WG(64) __kernel void moe_swiglu_batched(IN(gate), IN(up), OUT(out), uint gathered, uint dim)
{
    batched_swiglu(AT(const half, gate), AT(const half, up), AT(half, out), (size_t)gathered * dim);
}

static inline void bucket_top6(__global const uint *topk_ids, __global uint *bucket_offsets,
                               __global uint *bucket_src, __global uint *slot_remap,
                               __global uint *active_experts, __global uint *active_count,
                               uint R, __local uchar *selected, __local uint *totals)
{
    if (R > 768)
        return;
    uint expert = get_local_id(0), lane = get_sub_group_local_id(), sg = get_sub_group_id();
    uint jobs = R * 6, padded = (jobs + 7) & ~7u;
    for (uint job = expert; job < padded; job += 64)
        selected[job] = job < jobs ? (uchar)topk_ids[job] : (uchar)255;
    barrier(CLK_LOCAL_MEM_FENCE);

    uchar8 needle = (uchar8)((uchar)expert);
    uint count = 0;
    for (uint job = 0; job < padded; job += 8)
        count += (uint)(popcount(as_ulong(vload8(0, selected + job) == needle)) >> 3);

    uint packed = count | ((uint)(count != 0) << 16);
    uint prefix = sub_group_scan_exclusive_add(packed);
    uint total = sub_group_reduce_add(packed);
    if (!lane)
        totals[sg] = total;
    barrier(CLK_LOCAL_MEM_FENCE);
    prefix += sub_group_reduce_add(lane < sg ? totals[lane] : 0u);

    uint start = prefix & 65535u, active = prefix >> 16;
    if (active_experts) {
        if (count)
            active_experts[active] = expert;
        if (expert == 63)
            active_count[0] = active + (count != 0);
    }
    bucket_offsets[expert] = start;
    if (expert == 63)
        bucket_offsets[64] = start + count;
    if (count != 0) {
        for (uint job = 0; job < padded; job += 8) {
            ulong matches = as_ulong(vload8(0, selected + job) == needle);
            while (matches) {
                uint shift = (uint)ctz(matches);
                uint item = job + (shift >> 3);
                bucket_src[start] = item / 6;
                slot_remap[item] = start++;
                matches &= ~(255ul << shift);
            }
        }
    }
}

WG(64) __kernel void moe_bucket_top6_batched(IN(topk_ids), OUT(bucket_offsets), OUT(bucket_src),
                                            OUT(slot_remap), uint R)
{
    __local uchar selected[768 * 6];
    __local uint totals[8];
    bucket_top6(AT(const uint, topk_ids), AT(uint, bucket_offsets), AT(uint, bucket_src),
                AT(uint, slot_remap), 0, 0, R, selected, totals);
}

WG(64) __kernel void moe_bucket_compact_batched(IN(topk_ids), OUT(bucket_offsets), OUT(bucket_src),
                                               OUT(slot_remap), OUT(active_experts), OUT(active_count), uint R)
{
    __local uchar selected[768 * 6];
    __local uint totals[8];
    bucket_top6(AT(const uint, topk_ids), AT(uint, bucket_offsets), AT(uint, bucket_src),
                AT(uint, slot_remap), AT(uint, active_experts), AT(uint, active_count), R, selected, totals);
}

WG(64) __kernel void moe_merge_add_residual_batched(IN(routed), IN(shared), IN(slot_remap),
                                                    IN(topk_weights), OUT(residual), uint R, uint dim)
{
    size_t i = get_global_id(0);
    if (i >= (size_t)R * dim)
        return;
    size_t job = (i / dim) * 6;
    uint d = i % dim;
    float sum = 0.0f;
    #pragma unroll
    for (uint rank = 0; rank < 6; ++rank) {
        uint slot = AT(const uint, slot_remap)[job + rank];
        sum = fma(AT(const float, topk_weights)[job + rank], (float)AT(const half, routed)[(size_t)slot * dim + d], sum);
    }
    AT(half, residual)[i] = convert_half_rte(sum + (float)AT(const half, shared)[i] + (float)AT(half, residual)[i]);
}
