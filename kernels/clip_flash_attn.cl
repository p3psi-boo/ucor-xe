#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void clip_flash_attn(__global const uchar *Q_base, ulong Q_off,
                              __global const uchar *K_base, ulong K_off,
                              __global const uchar *V_base, ulong V_off,
                              __global uchar *O_base, ulong O_off,
                              uint B, uint S)
{
    uint tiles = (S - 1) / 8 + 1;
    uint group = get_group_id(0), bh = group / tiles;
    if (bh >= (size_t)B * 16)
        return;
    uint lid = get_local_id(0), lane = get_sub_group_local_id();
    uint qi = 8 * (group % tiles) + get_sub_group_id();
    size_t base = (size_t)bh * S * 64;
    __global const half *q = (__global const half *)(Q_base + Q_off) + base;
    __global const half *k = (__global const half *)(K_base + K_off) + base;
    __global const half *v = (__global const half *)(V_base + V_off) + base;
    __global half *o = (__global half *)(O_base + O_off) + base;
    __local half keys[32 * 64], values[32 * 64];
    float8 query = qi < S ? vload_half8(lane, q + (size_t)qi * 64) : (float8)(0);
    float8 weighted = 0.0f;
    float running_max = -INFINITY, denominator = 0.0f;

    for (uint k0 = 0; k0 < S; k0 += 32) {
        uint length = min(S - k0, 32u);
        for (uint i = lid; i < length * 8; i += 64) {
            vstore8(vload8(i, k + (size_t)k0 * 64), i, keys);
            vstore8(vload8(i, v + (size_t)k0 * 64), i, values);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float4 logits = -INFINITY;
        for (uint j = 0; j < length; ++j) {
            float8 key = vload_half8(lane, keys + j * 64);
            float partial = dot(query.lo, key.lo) + dot(query.hi, key.hi);
            float logit = sub_group_reduce_add(partial) * 0.125f;
            if (lane == j % 8)
                logits[j / 8] = logit;
        }

        float block_max = sub_group_reduce_max(fmax(fmax(logits.x, logits.y), fmax(logits.z, logits.w)));
        float next_max = fmax(running_max, block_max);
        float decay = exp(running_max - next_max);
        float4 weights = exp(logits - next_max);
        denominator = denominator * decay + sub_group_reduce_add(weights.x + weights.y + weights.z + weights.w);
        weighted *= decay;
        for (uint j = 0; j < length; ++j) {
            float weight = sub_group_broadcast(weights[j / 8], j % 8);
            weighted = fma(weight, vload_half8(lane, values + j * 64), weighted);
        }
        running_max = next_max;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (qi < S)
        vstore_half8_rte(weighted / denominator, lane, o + (size_t)qi * 64);
}
