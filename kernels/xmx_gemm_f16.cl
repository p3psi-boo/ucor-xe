#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define GEMM_A_STRIDE 20
#define GEMM_W_STRIDE(N) ((N) + 4)
#define GEMM_LARGE_TILE 128
#define GEMM_LARGE_BLOCK 72
#define GEMM_LARGE_PANEL (GEMM_LARGE_TILE / 8 * GEMM_LARGE_BLOCK)
#define GEMM_WG(S) __attribute__((intel_reqd_sub_group_size(8))) \
                   __attribute__((reqd_work_group_size(S, 1, 1)))

static inline uint4 gemm_load8(__global const half *x, uint row, uint rows, uint k, uint K)
{
    if (row >= rows || k >= K)
        return (uint4)(0);
    x += (size_t)row * K + k;
    if (K - k >= 8)
        return as_uint4(vload8(0, x));
    half8 edge = (half8)(0);
    for (uint i = 0; i < K - k; ++i)
        edge[i] = x[i];
    return as_uint4(edge);
}

static inline void gemm_store_w(__local uint *w, uint row, uint word, uint stride, uint4 data)
{
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        w[(word + i) * stride + row] = data[i];
}

static inline __attribute__((always_inline))
void gemm_f16_tile(__global const half *a, __global const half *w, __global const half *bias,
                   __global half *y, uint M, uint N, uint K, uint TM, uint TN,
                   __local uint *a_slm, __local uint *w_slm)
{
    uint tile_cols = (N - 1) / TN + 1;
    uint m0 = (get_group_id(0) / tile_cols) * TM;
    uint n0 = (get_group_id(0) % tile_cols) * TN;
    uint lid = get_local_id(0), stage_row = lid / 4, stage_k = (lid % 4) * 8;
    uint stage_a = stage_row * GEMM_A_STRIDE + stage_k / 2;
    uint lane = get_sub_group_local_id(), sg = get_sub_group_id();
    uint row = (sg / 8) * 16, col = (sg % 8) * (TN / 8) + lane;
    uint ws = GEMM_W_STRIDE(TN);
    float8 sums00 = 0.0f, sums10 = 0.0f, sums01 = 0.0f, sums11 = 0.0f;

    if (K != 0) {
        vstore4(gemm_load8(a, m0 + stage_row, M, stage_k, K), 0, a_slm + stage_a);
        gemm_store_w(w_slm, stage_row, stage_k / 2, ws,
                     gemm_load8(w, n0 + stage_row, N, stage_k, K));
        gemm_store_w(w_slm, stage_row + TM, stage_k / 2, ws,
                     gemm_load8(w, n0 + stage_row + TM, N, stage_k, K));
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    uint bank = 0;
    for (uint k0 = 0; k0 < K; k0 += 32) {
        bool more = K - k0 > 32;
        uint4 next_a, next_w0, next_w1;
        if (more) {
            uint next_k = k0 + 32 + stage_k;
            next_a = gemm_load8(a, m0 + stage_row, M, next_k, K);
            next_w0 = gemm_load8(w, n0 + stage_row, N, next_k, K);
            next_w1 = gemm_load8(w, n0 + stage_row + TM, N, next_k, K);
        }

        __local const uint *ak = a_slm + bank * TM * GEMM_A_STRIDE;
        __local const uint *wk = w_slm + bank * 16 * ws;
        #pragma unroll
        for (uint step = 0; step < 16; step += 8) {
            int8 a0, a1, b0;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                a0[i] = as_int(ak[(row + i) * GEMM_A_STRIDE + step + lane]);
                a1[i] = as_int(ak[(row + 8 + i) * GEMM_A_STRIDE + step + lane]);
                b0[i] = as_int(wk[(step + i) * ws + col]);
            }
            sums00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, sums00);
            sums10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, sums10);
            if (TN == 128) {
                int8 b1;
                #pragma unroll
                for (uint i = 0; i < 8; ++i)
                    b1[i] = as_int(wk[(step + i) * ws + col + 8]);
                sums01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, sums01);
                sums11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, sums11);
            }
        }

        if (more) {
            bank ^= 1;
            vstore4(next_a, 0, a_slm + bank * TM * GEMM_A_STRIDE + stage_a);
            __local uint *next_w = w_slm + bank * 16 * ws;
            gemm_store_w(next_w, stage_row, stage_k / 2, ws, next_w0);
            gemm_store_w(next_w, stage_row + TM, stage_k / 2, ws, next_w1);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    #pragma unroll
    for (uint j = 0; j < TN / 64; ++j) {
        uint n = n0 + col + 8 * j;
        if (n >= N)
            continue;
        float shift = bias ? (float)bias[n] : 0.0f;
        float8 sums0 = j == 0 ? sums00 : sums01;
        float8 sums1 = j == 0 ? sums10 : sums11;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            if (m0 + row + i < M)
                y[(size_t)(m0 + row + i) * N + n] = convert_half_rte(sums0[i] + shift);
            if (m0 + row + 8 + i < M)
                y[(size_t)(m0 + row + 8 + i) * N + n] = convert_half_rte(sums1[i] + shift);
        }
    }
}

#define GEMM_A __global const uchar *A_base, ulong A_off
#define GEMM_W __global const uchar *W_base, ulong W_off
#define GEMM_Y __global uchar *Y_base, ulong Y_off
#define GEMM_B __global const uchar *bias_base, ulong bias_off
#define GEMM_DIMS uint M, uint N, uint K
#define GEMM_RUN(TM, TN, BIAS) \
    __local uint a_slm[2 * (TM) * GEMM_A_STRIDE], w_slm[2 * 16 * GEMM_W_STRIDE(TN)]; \
    gemm_f16_tile((__global const half *)(A_base + A_off), (__global const half *)(W_base + W_off), \
                  BIAS, (__global half *)(Y_base + Y_off), M, N, K, TM, TN, a_slm, w_slm)

static inline __attribute__((always_inline))
void gemm_f16_large(__global const half *a, __global const half *w, __global const half *bias,
                    __global half *y, uint M, uint N, uint K, __local uint *a_slm, __local uint *w_slm)
{
    uint tile_cols = (N - 1) / GEMM_LARGE_TILE + 1;
    uint m0 = (get_group_id(0) / tile_cols) * GEMM_LARGE_TILE;
    uint n0 = (get_group_id(0) % tile_cols) * GEMM_LARGE_TILE;
    uint lid = get_local_id(0), stage_row = lid / 2, stage_k = (lid & 1) * 8;
    uint stage_a = (stage_row / 8) * GEMM_LARGE_BLOCK + (stage_row % 8) * 8 + stage_k / 2;
    uint lane = get_sub_group_local_id(), sg = get_sub_group_id();
    uint stage_w = n0 + sg * 8 + lane;
    uint row = (sg / 4) * 16, col = (sg % 4) * 32;
    float8 sums[2][4] = {{0}};

    uint4 aa_next = gemm_load8(a, m0 + stage_row, M, stage_k, K);
    uint8 ww = (uint8)(0);
    if (sg < GEMM_LARGE_TILE / 8)
        ww = (uint8)(gemm_load8(w, stage_w, N, 0, K), gemm_load8(w, stage_w, N, 8, K));
    uint bank = 0;
    for (uint k0 = 0; k0 < K;) {
        __local uint *ak = a_slm + bank;
        __local uint *wk = w_slm + bank;
        vstore4(aa_next, 0, ak + stage_a);
        if (sg < GEMM_LARGE_TILE / 8)
            intel_sub_group_block_write_ui8(wk + sg * GEMM_LARGE_BLOCK, ww);
        barrier(CLK_LOCAL_MEM_FENCE);

        bool more = K - k0 > 16;
        if (more) {
            uint next_k = k0 + 16 + stage_k;
            aa_next = gemm_load8(a, m0 + stage_row, M, next_k, K);
            if (sg < GEMM_LARGE_TILE / 8)
                ww = (uint8)(gemm_load8(w, stage_w, N, k0 + 16, K),
                             gemm_load8(w, stage_w, N, k0 + 24, K));
        }

        int8 aa[2];
        #pragma unroll
        for (uint i = 0; i < 2; ++i)
            aa[i] = as_int8(intel_sub_group_block_read_ui8(ak + (row / 8 + i) * GEMM_LARGE_BLOCK));
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            int8 bb = as_int8(intel_sub_group_block_read_ui8(wk + (col / 8 + j) * GEMM_LARGE_BLOCK));
            #pragma unroll
            for (uint i = 0; i < 2; ++i)
                sums[i][j] = intel_sub_group_f16_f16_matrix_mad_k16(aa[i], bb, sums[i][j]);
        }

        if (!more)
            break;
        k0 += 16;
        bank ^= GEMM_LARGE_PANEL;
    }

    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        uint n = n0 + col + 8 * j + lane;
        if (n >= N)
            continue;
        float shift = bias ? (float)bias[n] : 0.0f;
        #pragma unroll
        for (uint i = 0; i < 2; ++i) {
            #pragma unroll
            for (uint r = 0; r < 8; ++r) {
                uint m = m0 + row + 8 * i + r;
                if (m < M)
                    y[(size_t)m * N + n] = convert_half_rte(sums[i][j][r] + shift);
            }
        }
    }
}

#define GEMM_RUN_LARGE(BIAS) \
    __local uint a_slm[2 * GEMM_LARGE_PANEL] __attribute__((aligned(16))); \
    __local uint w_slm[2 * GEMM_LARGE_PANEL] __attribute__((aligned(16))); \
    gemm_f16_large((__global const half *)(A_base + A_off), (__global const half *)(W_base + W_off), \
                   BIAS, (__global half *)(Y_base + Y_off), M, N, K, a_slm, w_slm)

GEMM_WG(256) __kernel void xmx_gemm_f16(GEMM_A, GEMM_W, GEMM_Y, GEMM_DIMS)
{
    GEMM_RUN_LARGE(0);
}

GEMM_WG(256) __kernel void xmx_gemm_bias_f16(GEMM_A, GEMM_W, GEMM_B, GEMM_Y, GEMM_DIMS)
{
    GEMM_RUN_LARGE((__global const half *)(bias_base + bias_off));
}

GEMM_WG(128) __kernel void xmx_gemm_small_f16(GEMM_A, GEMM_W, GEMM_Y, GEMM_DIMS)
{
    GEMM_RUN(32, 64, 0);
}

GEMM_WG(128) __kernel void xmx_gemm_small_bias_f16(GEMM_A, GEMM_W, GEMM_B, GEMM_Y, GEMM_DIMS)
{
    GEMM_RUN(32, 64, (__global const half *)(bias_base + bias_off));
}
