#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void dash_kbar_update(__global const uchar *indexK_base, ulong indexK_off,
                               __global const uchar *head_cls_base, ulong head_cls_off,
                               __global const uchar *physical_block_base, ulong physical_block_off,
                               __global const uchar *valid_len_base, ulong valid_len_off,
                               __global uchar *KBar_base, ulong KBar_off,
                               uint count)
{
    uint job = get_group_id(0);
    if (job >= count)
        return;
    uint block = ((__global const uint *)(physical_block_base + physical_block_off))[job];
    uint length = ((__global const uint *)(valid_len_base + valid_len_off))[job];
    __global const float *k = (__global const float *)(indexK_base + indexK_off) + (size_t)block * 32 * 128;
    __global const half *head = (__global const half *)(head_cls_base + head_cls_off);
    __global float *bar = (__global float *)(KBar_base + KBar_off) + (size_t)block * 128;
    uint lid = get_local_id(0), lane = get_sub_group_local_id(), sg = get_sub_group_id();
    __local float logits[32], weights[32];
    float16 cls = vload_half16(lane, head);

    for (uint i = sg; i < 32; i += 4) {
        float score = 0.0f;
        if (i < length) {
            float16 x = vload16(lane, k + i * 128);
            score = dot(x.s0123, cls.s0123) + dot(x.s4567, cls.s4567)
                  + dot(x.s89ab, cls.s89ab) + dot(x.scdef, cls.scdef);
        }
        float pooled = sub_group_reduce_add(score) * 0.08838834764831845f;
        if (lane == 0)
            logits[i] = i < length ? clamp(pooled, -1.0e4f, 1.0e4f) : -INFINITY;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float4 scores = (float4)(logits[lane], logits[8 + lane], logits[16 + lane], logits[24 + lane]);
    float top = sub_group_reduce_max(fmax(fmax(scores.x, scores.y), fmax(scores.z, scores.w)));
    float4 w = exp(scores - (length ? top : 0.0f));
    float den = fmax(sub_group_reduce_add(w.x + w.y + w.z + w.w), 1.0e-6f);
    weights[sg * 8 + lane] = w[sg] / den;
    barrier(CLK_LOCAL_MEM_FENCE);

    float4 result = 0.0f;
    for (uint i = 0; i < length; ++i)
        result = fma(weights[i], vload4(lid, k + i * 128), result);
    vstore4(result, lid, bar);
}
