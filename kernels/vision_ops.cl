#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define VISION_SIMD8 __attribute__((intel_reqd_sub_group_size(8))) __attribute__((reqd_work_group_size(64, 1, 1)))

VISION_SIMD8 __kernel void gelu_f16(__global const uchar *X_base, ulong X_off,
                                   __global uchar *Y_base, ulong Y_off, uint count)
{
    size_t i = get_global_id(0);
    if (i < count) {
        float x = (float)((__global const half *)(X_base + X_off))[i];
        ((__global half *)(Y_base + Y_off))[i] =
            convert_half_rte(0.5f * x * (1.0f + erf(x * 0.7071067811865475f)));
    }
}

VISION_SIMD8 __kernel void quickgelu_f16(__global const uchar *X_base, ulong X_off,
                                        __global uchar *Y_base, ulong Y_off, uint count)
{
    size_t i = get_global_id(0);
    if (i < count) {
        float x = (float)((__global const half *)(X_base + X_off))[i];
        ((__global half *)(Y_base + Y_off))[i] = convert_half_rte(x / (1.0f + exp(-1.702f * x)));
    }
}

VISION_SIMD8 __kernel void vision_pack_qkv(__global const uchar *X_base, ulong X_off,
                                           __global uchar *Q_base, ulong Q_off,
                                           __global uchar *K_base, ulong K_off,
                                           __global uchar *V_base, ulong V_off,
                                           uint B, uint S, uint heads)
{
    size_t i = get_global_id(0), tokens = (size_t)B * S;
    uint D = heads * 64;
    if (i >= tokens * D)
        return;
    size_t row = i / D, bh = (row / S) * heads + (i % D) / 64;
    size_t o = (bh * S + row % S) * 64 + i % 64;
    __global const half *x = (__global const half *)(X_base + X_off) + row * (3 * D) + i % D;
    ((__global half *)(Q_base + Q_off))[o] = x[0];
    ((__global half *)(K_base + K_off))[o] = x[D];
    ((__global half *)(V_base + V_off))[o] = x[2 * D];
}

VISION_SIMD8 __kernel void vision_merge_heads(__global const uchar *X_base, ulong X_off,
                                              __global uchar *Y_base, ulong Y_off,
                                              uint B, uint S, uint heads)
{
    size_t i = get_global_id(0);
    uint D = heads * 64;
    if (i >= (size_t)B * S * D)
        return;
    size_t row = i / D, bh = (row / S) * heads + (i % D) / 64;
    size_t x = (bh * S + row % S) * 64 + i % 64;
    ((__global half *)(Y_base + Y_off))[i] = ((__global const half *)(X_base + X_off))[x];
}

VISION_SIMD8 __kernel void sam_pack_windows(__global const uchar *X_base, ulong X_off,
                                            __global uchar *Y_base, ulong Y_off,
                                            uint B, uint H, uint W, uint D)
{
    uint wy = (H + 13) / 14, wx = (W + 13) / 14;
    size_t i = get_global_id(0), token = i / D;
    if (token >= (size_t)B * wx * wy * 196)
        return;
    size_t window = token / 196, view = window / ((size_t)wx * wy);
    uint y = ((window / wx) % wy) * 14 + (token % 196) / 14;
    uint x = (window % wx) * 14 + token % 14;
    __global const half *src = (__global const half *)(X_base + X_off);
    ((__global half *)(Y_base + Y_off))[i] = y < H && x < W
        ? src[((view * H + y) * W + x) * D + i % D] : (half)0;
}

VISION_SIMD8 __kernel void sam_unpad_windows(__global const uchar *X_base, ulong X_off,
                                             __global uchar *Y_base, ulong Y_off,
                                             uint B, uint H, uint W, uint D)
{
    uint wy = (H + 13) / 14, wx = (W + 13) / 14;
    size_t i = get_global_id(0), token = i / D;
    if (token >= (size_t)B * H * W)
        return;
    uint y = (token / W) % H, x = token % W;
    size_t window = ((token / ((size_t)H * W)) * wy + y / 14) * wx + x / 14;
    size_t src = ((window * 196 + (y % 14) * 14 + x % 14) * D) + i % D;
    ((__global half *)(Y_base + Y_off))[i] = ((__global const half *)(X_base + X_off))[src];
}

VISION_SIMD8 __kernel void clip_embed_tokens(__global const uchar *sam_base, ulong sam_off,
                                             __global const uchar *cls_base, ulong cls_off,
                                             __global const uchar *pos_base, ulong pos_off,
                                             __global uchar *Y_base, ulong Y_off,
                                             uint B, uint S)
{
    size_t i = get_global_id(0), row = i / 1024;
    if (row >= (size_t)B * (S + 1))
        return;
    uint p = row % (S + 1), d = i % 1024;
    __global const half *sam = (__global const half *)(sam_base + sam_off);
    __global const half *cls = (__global const half *)(cls_base + cls_off);
    __global const half *pos = (__global const half *)(pos_base + pos_off);
    half x = p == 0 ? cls[d] : sam[(row - row / (S + 1) - 1) * 1024 + d];
    ((__global half *)(Y_base + Y_off))[i] = convert_half_rte((float)x + (float)pos[p * 1024 + d]);
}

VISION_SIMD8 __kernel void vision_concat_clip_sam(__global const uchar *clip_base, ulong clip_off,
                                                  __global const uchar *sam_base, ulong sam_off,
                                                  __global uchar *Y_base, ulong Y_off,
                                                  uint B, uint S)
{
    size_t i = get_global_id(0), row = i / 2048;
    if (row >= (size_t)B * S)
        return;
    uint d = i % 2048;
    __global const half *clip = (__global const half *)(clip_base + clip_off);
    __global const half *sam = (__global const half *)(sam_base + sam_off);
    ((__global half *)(Y_base + Y_off))[i] = d < 1024
        ? clip[(row + row / S + 1) * 1024 + d] : sam[row * 1024 + d - 1024];
}

VISION_SIMD8 __kernel void vision_assemble_features(__global const uchar *global_base, ulong global_off,
                                                    __global const uchar *local_base, ulong local_off,
                                                    __global const uchar *newline_base, ulong newline_off,
                                                    __global const uchar *separator_base, ulong separator_off,
                                                    __global uchar *Y_base, ulong Y_off,
                                                    uint tile_cols, uint tile_rows, uint D)
{
    size_t i = get_global_id(0), token = i / D;
    uint local_width = tile_cols * 10;
    uint local_count = tile_cols && tile_rows ? (local_width + 1) * tile_rows * 10 : 0;
    if (token >= local_count + 273)
        return;
    __global const half *views_global = (__global const half *)(global_base + global_off);
    __global const half *views_local = (__global const half *)(local_base + local_off);
    __global const half *newline = (__global const half *)(newline_base + newline_off);
    __global const half *separator = (__global const half *)(separator_base + separator_off);
    uint d = i % D;
    half value;
    if (token < local_count) {
        uint y = token / (local_width + 1), x = token % (local_width + 1);
        size_t tile = (size_t)(y / 10) * tile_cols + x / 10;
        value = x == local_width ? newline[d] : views_local[((tile * 10 + y % 10) * 10 + x % 10) * D + d];
    } else {
        uint g = token - local_count;
        value = g == 272 ? separator[d]
              : g % 17 == 16 ? newline[d] : views_global[(g / 17 * 16 + g % 17) * D + d];
    }
    ((__global half *)(Y_base + Y_off))[i] = value;
}
