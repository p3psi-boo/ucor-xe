#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL FP_CONTRACT OFF

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void page2d_rope(__global const uchar *X_base, ulong X_off,
                          __global const uchar *tok_base, ulong tok_off,
                          __global const uchar *page_base, ulong page_off,
                          __global uchar *Y_base, ulong Y_off,
                          uint T, uint heads)
{
    size_t row = get_group_id(0);
    uint token = row / heads;
    if (token >= T)
        return;
    uint r = get_local_id(0);
    __global const int *tok = (__global const int *)(tok_base + tok_off);
    __global const int *page = (__global const int *)(page_base + page_off);
    __global const half *x = (__global const half *)(X_base + X_off) + row * 128;
    __global half *y = (__global half *)(Y_base + Y_off) + row * 128;

    float angle = r == 63 ? (float)(page[token] & 1)
                         : (float)tok[token] * pow(10000.0f, -(float)r / 63.0f);
    float cosine;
    float sine = sincos(angle, &cosine);
    half2 pair = (half2)(x[r], x[r + 64]);
    half2 rotated = (half2)(-pair.y, pair.x);
    half2 result = pair * convert_half_rte(cosine) + rotated * convert_half_rte(sine);
    y[r] = result.x;
    y[r + 64] = result.y;
}
