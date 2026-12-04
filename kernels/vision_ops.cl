#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define VISION_SIMD8 __attribute__((intel_reqd_sub_group_size(8))) __attribute__((reqd_work_group_size(64, 1, 1)))

static inline uint vision_step(ulong offsets, uint width)
{
    return ((offsets & 7) || (width & 3)) ? 1 : 4;
}

static inline void vision_copy(__global half *dst, __global const half *src, uint step)
{
    if (step == 4)
        vstore4(vload4(0, src), 0, dst);
    else
        *dst = *src;
}

VISION_SIMD8 __kernel void gelu_f16(__global const uchar *X_base, ulong X_off,
                                   __global uchar *Y_base, ulong Y_off, uint count)
{
    uint step = vision_step(X_off | Y_off, 4);
    size_t i = get_global_id(0) * step;
    if (i >= count)
        return;
    __global const half *src = (__global const half *)(X_base + X_off) + i;
    __global half *dst = (__global half *)(Y_base + Y_off) + i;
    if (step == 4 && count - i >= 4) {
        float4 x = convert_float4(vload4(0, src));
        vstore4(convert_half4_rte(0.5f * x * (1.0f + erf(x * 0.7071067811865475f))), 0, dst);
    } else {
        for (uint j = 0; j < step && j < count - i; ++j) {
            float x = (float)src[j];
            dst[j] = convert_half_rte(0.5f * x * (1.0f + erf(x * 0.7071067811865475f)));
        }
    }
}

VISION_SIMD8 __kernel void quickgelu_f16(__global const uchar *X_base, ulong X_off,
                                        __global uchar *Y_base, ulong Y_off, uint count)
{
    uint step = vision_step(X_off | Y_off, 4);
    size_t i = get_global_id(0) * step;
    if (i >= count)
        return;
    __global const half *src = (__global const half *)(X_base + X_off) + i;
    __global half *dst = (__global half *)(Y_base + Y_off) + i;
    if (step == 4 && count - i >= 4) {
        float4 x = convert_float4(vload4(0, src));
        vstore4(convert_half4_rte(x / (1.0f + exp(-1.702f * x))), 0, dst);
    } else {
        for (uint j = 0; j < step && j < count - i; ++j) {
            float x = (float)src[j];
            dst[j] = convert_half_rte(x / (1.0f + exp(-1.702f * x)));
        }
    }
}

VISION_SIMD8 __kernel void vision_pack_qkv(__global const uchar *X_base, ulong X_off,
                                           __global uchar *Q_base, ulong Q_off,
                                           __global uchar *K_base, ulong K_off,
                                           __global uchar *V_base, ulong V_off,
                                           uint B, uint S, uint heads)
{
    uint step = vision_step(X_off | Q_off | K_off | V_off, 64);
    size_t i = get_global_id(0) * step, tokens = (size_t)B * S;
    uint D = heads * 64;
    if (i >= tokens * D)
        return;
    size_t row = i / D, bh = (row / S) * heads + (i % D) / 64;
    size_t o = (bh * S + row % S) * 64 + i % 64;
    __global const half *x = (__global const half *)(X_base + X_off) + row * (3 * D) + i % D;
    vision_copy((__global half *)(Q_base + Q_off) + o, x, step);
    vision_copy((__global half *)(K_base + K_off) + o, x + D, step);
    vision_copy((__global half *)(V_base + V_off) + o, x + 2 * D, step);
}

VISION_SIMD8 __kernel void vision_merge_heads(__global const uchar *X_base, ulong X_off,
                                              __global uchar *Y_base, ulong Y_off,
                                              uint B, uint S, uint heads)
{
    uint step = vision_step(X_off | Y_off, 64);
    size_t i = get_global_id(0) * step;
    uint D = heads * 64;
    if (i >= (size_t)B * S * D)
        return;
    size_t row = i / D, bh = (row / S) * heads + (i % D) / 64;
    size_t x = (bh * S + row % S) * 64 + i % 64;
    vision_copy((__global half *)(Y_base + Y_off) + i, (__global const half *)(X_base + X_off) + x, step);
}

VISION_SIMD8 __kernel void sam_pack_windows(__global const uchar *X_base, ulong X_off,
                                            __global uchar *Y_base, ulong Y_off,
                                            uint B, uint H, uint W, uint D)
{
    uint wy = (H + 13) / 14, wx = (W + 13) / 14;
    uint step = vision_step(X_off | Y_off, D);
    size_t i = get_global_id(0) * step, token = i / D;
    if (token >= (size_t)B * wx * wy * 196)
        return;
    size_t window = token / 196, view = window / ((size_t)wx * wy);
    uint y = ((window / wx) % wy) * 14 + (token % 196) / 14;
    uint x = (window % wx) * 14 + token % 14;
    __global const half *src = (__global const half *)(X_base + X_off);
    __global half *dst = (__global half *)(Y_base + Y_off) + i;
    if (y < H && x < W)
        vision_copy(dst, src + ((view * H + y) * W + x) * D + i % D, step);
    else if (step == 4)
        vstore4((half4)(0), 0, dst);
    else
        *dst = 0;
}

VISION_SIMD8 __kernel void sam_unpad_windows(__global const uchar *X_base, ulong X_off,
                                             __global uchar *Y_base, ulong Y_off,
                                             uint B, uint H, uint W, uint D)
{
    uint wy = (H + 13) / 14, wx = (W + 13) / 14;
    uint step = vision_step(X_off | Y_off, D);
    size_t i = get_global_id(0) * step, token = i / D;
    if (token >= (size_t)B * H * W)
        return;
    uint y = (token / W) % H, x = token % W;
    size_t window = ((token / ((size_t)H * W)) * wy + y / 14) * wx + x / 14;
    size_t src = ((window * 196 + (y % 14) * 14 + x % 14) * D) + i % D;
    vision_copy((__global half *)(Y_base + Y_off) + i, (__global const half *)(X_base + X_off) + src, step);
}

VISION_SIMD8 __kernel void clip_embed_tokens(__global const uchar *sam_base, ulong sam_off,
                                             __global const uchar *cls_base, ulong cls_off,
                                             __global const uchar *pos_base, ulong pos_off,
                                             __global uchar *Y_base, ulong Y_off,
                                             uint B, uint S)
{
    uint step = vision_step(sam_off | cls_off | pos_off | Y_off, 1024);
    size_t i = get_global_id(0) * step, row = i / 1024;
    if (row >= (size_t)B * (S + 1))
        return;
    uint p = row % (S + 1), d = i % 1024;
    __global const half *sam = (__global const half *)(sam_base + sam_off);
    __global const half *cls = (__global const half *)(cls_base + cls_off);
    __global const half *pos = (__global const half *)(pos_base + pos_off);
    __global const half *x = p == 0 ? cls + d : sam + (row - row / (S + 1) - 1) * 1024 + d;
    __global const half *position = pos + p * 1024 + d;
    __global half *dst = (__global half *)(Y_base + Y_off) + i;
    if (step == 4)
        vstore4(convert_half4_rte(convert_float4(vload4(0, x)) + convert_float4(vload4(0, position))), 0, dst);
    else
        *dst = convert_half_rte((float)*x + (float)*position);
}

VISION_SIMD8 __kernel void vision_concat_clip_sam(__global const uchar *clip_base, ulong clip_off,
                                                  __global const uchar *sam_base, ulong sam_off,
                                                  __global uchar *Y_base, ulong Y_off,
                                                  uint B, uint S)
{
    uint step = vision_step(clip_off | sam_off | Y_off, 1024);
    size_t i = get_global_id(0) * step, row = i / 2048;
    if (row >= (size_t)B * S)
        return;
    uint d = i % 2048;
    __global const half *clip = (__global const half *)(clip_base + clip_off);
    __global const half *sam = (__global const half *)(sam_base + sam_off);
    __global const half *src = d < 1024
        ? clip + (row + row / S + 1) * 1024 + d : sam + row * 1024 + d - 1024;
    vision_copy((__global half *)(Y_base + Y_off) + i, src, step);
}

VISION_SIMD8 __kernel void vision_assemble_features(__global const uchar *global_base, ulong global_off,
                                                    __global const uchar *local_base, ulong local_off,
                                                    __global const uchar *newline_base, ulong newline_off,
                                                    __global const uchar *separator_base, ulong separator_off,
                                                    __global uchar *Y_base, ulong Y_off,
                                                    uint tile_cols, uint tile_rows, uint D)
{
    uint step = vision_step(global_off | local_off | newline_off | separator_off | Y_off, D);
    size_t i = get_global_id(0) * step, token = i / D;
    uint local_width = tile_cols * 10;
    uint local_count = tile_cols && tile_rows ? (local_width + 1) * tile_rows * 10 : 0;
    if (token >= local_count + 273)
        return;
    __global const half *views_global = (__global const half *)(global_base + global_off);
    __global const half *views_local = (__global const half *)(local_base + local_off);
    __global const half *newline = (__global const half *)(newline_base + newline_off);
    __global const half *separator = (__global const half *)(separator_base + separator_off);
    uint d = i % D;
    __global const half *src;
    if (token < local_count) {
        uint y = token / (local_width + 1), x = token % (local_width + 1);
        size_t tile = (size_t)(y / 10) * tile_cols + x / 10;
        src = x == local_width ? newline : views_local + ((tile * 10 + y % 10) * 10 + x % 10) * D;
    } else {
        uint g = token - local_count;
        src = g == 272 ? separator
            : g % 17 == 16 ? newline : views_global + (g / 17 * 16 + g % 17) * D;
    }
    vision_copy((__global half *)(Y_base + Y_off) + i, src + d, step);
}

#define IN(name) __global const uchar *name##_base, ulong name##_off
#define OUT(name) __global uchar *name##_base, ulong name##_off

static inline uchar3 vision_resize_rgb8(__global const uchar *src, size_t stride,
                                        __global const int *weights, uint count)
{
    int3 sum = 1 << 21;
    for (uint j = 0; j < count; ++j)
        sum += convert_int3(vload3(0, src + j * stride)) * weights[j];
    return convert_uchar3_sat(sum >> 22);
}

VISION_SIMD8 __kernel void vision_resize_x_rgb8(IN(src), IN(tap_first), IN(tap_offsets),
                                                IN(tap_weights), OUT(dst),
                                                uint src_stride, uint height, uint dst_width)
{
    size_t idx = get_global_id(0);
    if (idx >= (size_t)height * dst_width)
        return;
    uint y = idx / dst_width, x = idx % dst_width;
    __global const uint *first = (__global const uint *)(tap_first_base + tap_first_off);
    __global const uint *offsets = (__global const uint *)(tap_offsets_base + tap_offsets_off);
    __global const int *weights = (__global const int *)(tap_weights_base + tap_weights_off);
    uint begin = offsets[x], end = offsets[x + 1];
    __global const uchar *pixel = src_base + src_off + (size_t)y * src_stride + (size_t)first[x] * 3;
    vstore3(vision_resize_rgb8(pixel, 3, weights + begin, end - begin), idx, dst_base + dst_off);
}

VISION_SIMD8 __kernel void vision_resize_y_letterbox_norm(IN(src), IN(tap_first), IN(tap_offsets),
                                                          IN(tap_weights), IN(lut), OUT(rgb8_out), OUT(fp16_out),
                                                          uint src_width, uint dst_height, uint canvas_size,
                                                          uint left, uint top, uint write_rgb8)
{
    size_t idx = get_global_id(0);
    if (idx >= (size_t)canvas_size * canvas_size)
        return;
    uint cy = idx / canvas_size, cx = idx % canvas_size;
    uchar3 rgb = 127;
    if (cx >= left && cx - left < src_width && cy >= top && cy - top < dst_height) {
        uint y = cy - top, x = cx - left;
        __global const uint *first = (__global const uint *)(tap_first_base + tap_first_off);
        __global const uint *offsets = (__global const uint *)(tap_offsets_base + tap_offsets_off);
        __global const int *weights = (__global const int *)(tap_weights_base + tap_weights_off);
        uint begin = offsets[y], end = offsets[y + 1];
        size_t stride = (size_t)src_width * 3;
        __global const uchar *pixel = src_base + src_off + first[y] * stride + (size_t)x * 3;
        rgb = vision_resize_rgb8(pixel, stride, weights + begin, end - begin);
    }
    __global const half *values = (__global const half *)(lut_base + lut_off);
    vstore3((half3)(values[rgb.x], values[rgb.y], values[rgb.z]), idx,
            (__global half *)(fp16_out_base + fp16_out_off));
    if (write_rgb8)
        vstore3(rgb, idx, rgb8_out_base + rgb8_out_off);
}
