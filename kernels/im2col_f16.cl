#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void im2col_f16(__global const uchar *X_base, ulong X_off,
                        __global uchar *Y_base, ulong Y_off,
                        uint side, uint out_side, uint channels, uint size, uint stride, uint pad)
{
    __global const half *x = (__global const half *)(X_base + X_off);
    __global half *y = (__global half *)(Y_base + Y_off);
    uint i = get_global_id(0);
    if (size == 3) {
        uint row = i / channels, c = i % channels;
        if (row >= out_side * out_side)
            return;
        int y0 = (int)(row / out_side * stride) - (int)pad;
        int x0 = (int)(row % out_side * stride) - (int)pad;
        #pragma unroll
        for (int dy = 0; dy < 3; ++dy) {
            #pragma unroll
            for (int dx = 0; dx < 3; ++dx) {
                half sample = 0;
                if ((uint)(y0 + dy) < side && (uint)(x0 + dx) < side)
                    sample = x[((size_t)(y0 + dy) * side + x0 + dx) * channels + c];
                y[(size_t)i * 9 + dy * 3 + dx] = sample;
            }
        }
    } else {
        uint feature = i % 192, row = i / 192;
        if (row >= out_side * out_side)
            return;
        uint c = feature / 64, fy = (feature % 64) / 4, fx = (feature % 4) * 4;
        uint oy = row / out_side, ox = row % out_side;
        __global const half *patch = x + ((size_t)(oy * 16 + fy) * side + ox * 16 + fx) * 3 + c;
        vstore4((half4)(patch[0], patch[3], patch[6], patch[9]), i, y);
    }
}
