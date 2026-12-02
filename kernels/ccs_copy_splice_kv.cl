__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void ccs_copy_splice_kv(__global const uchar *src_base, ulong src_off,
                                 __global uchar *dst_base, ulong dst_off,
                                 __global const uchar *src_slot_base, ulong src_slot_off,
                                 __global const uchar *dst_slot_base, ulong dst_slot_off,
                                 uint count, uint row_bytes)
{
    uint job = get_group_id(0), lid = get_local_id(0);
    if (job >= count)
        return;
    __global const uint *src_slot = (__global const uint *)(src_slot_base + src_slot_off);
    __global const uint *dst_slot = (__global const uint *)(dst_slot_base + dst_slot_off);
    __global const uchar *src = src_base + src_off + (size_t)src_slot[job] * row_bytes;
    __global uchar *dst = dst_base + dst_off + (size_t)dst_slot[job] * row_bytes;
    for (uint i = lid; i < row_bytes / 16; i += 64)
        vstore4(vload4(i, (__global const uint *)src), i, (__global uint *)dst);
    uint tail = (row_bytes / 16) * 16 + lid;
    if (tail < row_bytes)
        dst[tail] = src[tail];
}
