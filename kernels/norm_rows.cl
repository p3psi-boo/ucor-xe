#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline float norm_row_sum(float partial, __local float *scratch)
{
    uint lane = get_sub_group_local_id();
    float sum = sub_group_reduce_add(partial);
    if (!lane)
        scratch[get_sub_group_id()] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    return sub_group_reduce_add(scratch[lane] + scratch[lane + 8]);
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void norm_rows(__global const uchar *X_base, ulong X_off,
                        __global const uchar *w_base, ulong w_off,
                        __global const uchar *b_base, ulong b_off,
                        __global uchar *Y_base, ulong Y_off,
                        uint rows, uint D, uint mode, float eps)
{
    uint row = get_group_id(0), lid = get_local_id(0);
    if (row >= rows)
        return;
    __global const half *x = (__global const half *)(X_base + X_off);
    __global const float *x_f32 = (__global const float *)(X_base + X_off);
    size_t start = (size_t)row * D;
    bool dash_f32 = mode == 3;
    __global const half *w = (__global const half *)(w_base + w_off);
    __global const half *b = (__global const half *)(b_base + b_off);
    __global half *y = (__global half *)(Y_base + Y_off) + (size_t)row * D;
    __local float means[16], squares[16];
    float mean = 0.0f, partial = 0.0f;

    if (mode == 0) {
        for (uint i = lid; i < D; i += 128)
            partial += (float)x[start + i];
        mean = norm_row_sum(partial, means) / (float)D;
    }
    partial = 0.0f;
    for (uint i = lid; i < D; i += 128) {
        float value = dash_f32 ? x_f32[start + i] : (float)x[start + i];
        if (mode >= 2 && !isfinite(value))
            value = 0.0f;
        value -= mean;
        partial = fma(value, value, partial);
    }
    float scale = rsqrt(norm_row_sum(partial, squares) / (float)D + eps);

    for (uint i = lid; i < D; i += 128) {
        float value = dash_f32 ? x_f32[start + i] : (float)x[start + i];
        float weight = (float)w[i];
        if (mode == 0)
            value = fma((value - mean) * scale, weight, (float)b[i]);
        else if (mode == 1)
            value = (float)convert_half_rte(value * scale) * weight;
        else {
            value = isfinite(value) ? value : 0.0f;
            value = clamp(value * scale, -1.0e4f, 1.0e4f);
            value = clamp(value * (1.0f + weight), -1.0e4f, 1.0e4f);
        }
        y[i] = convert_half_rte(value);
    }
}
