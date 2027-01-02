// ds4_q5k_volta_tc.cuh - Volta (sm_70) mma.m8n8k4 Tensor Core kernel for Q5_K dense GEMV/GEMM (step 2.2 of
// docs/PLAN-VOLTA.md).  Included by ds4_iq.cu inside its anonymous namespace, after q4k_scale(), Jobs, and MvJob.
// CUDA only; device code is Volta (sm_70), other architectures trap and host dispatch checks sm == 70.
//
// V3 architecture (selected from V1..V5 V100 @ 999 MHz sweep — REG:64/80 STACK:0 LOCAL:0, 32 warps/SM):
//   - BR = 32 output rows x MCAP columns (8 for T <= 8, 16 for T = 9..16), NT = 256 threads (8 warps: 4 row groups
//     of 8 rows x 2 sub-block halves of 4 sub-blocks), BK = 256 (1 Q5_K super-block = 176 B = 11 uint4/row).
//     Handles ANY K % 256 == 0 (incl. odd nblk = 5 for attn_q_b and 9 for shexp_dn) with zero tail code.
//   - 100% coalesced 128-bit weight loads (16 half-warps x 2 rows = 32 rows; lanes 0..10 read 11 contiguous uint4s)
//     and STS.128 into smem.w[STAGES][32][13] (stride 13 uint4 = 52 u32 = 20 mod 32 -> 0 bank conflicts).
//   - Zero-HSUB2 inner loop (+1024 bias via 2x __byte_perm, max biased sub-block sum 4,321,280 < 2^23 -> exact
//     -1024*xs removal in FP32 after the 8 MMAs).
//   - Double-buffered SMEM for T <= 8 (23,552 B -> 4 CTA/SM = 32 warps/SM in 96 KiB carveout, 1 __syncthreads()/256
//     elems); single-buffered for T = 9..16 (16,896 B -> 5 CTA/SM).
//   - Smart hybrid dispatch on sm_70 (STRATA_DS4_Q5K_V70=1 default):
//       * odd nblk (attn_q_b nblk=5, shexp_dn nblk=9): T >= 5 (+9-10% at T=6, +26-29% at T=8, +17-19% at T=16)
//       * nblk % 4 == 0 (wo_a, wo_b, shexp_gu, lm_head, engram_kv): T >= 7 (+1-19% at T=8, +28-55% at T=16;
//         mv_q5k_pair stays active at T <= 6 where dp4a is already HBM2 bandwidth-bound at 619-955 GB/s).
//     Kill-switch: STRATA_DS4_Q5K_V70=0 (off), 1 (smart hybrid default), 2 (force TC for all T=1..16).
#pragma once

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
#include <cuda_fp16.h>

namespace q5kv70 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#define DS4_Q5KV_SM70 1
#else
#define DS4_Q5KV_SM70 0
#endif

// Exact int8 x4 [-128..127] -> two half2 registers (1024 + (s + 128) - 1152 = s).
__device__ __forceinline__ uint2 i8x4_to_f16x4(uint32_t w) {
    const uint32_t c = w ^ 0x80808080u;
    const uint32_t lo = __byte_perm(c, 0x64646464u, 0x5140);
    const uint32_t hi = __byte_perm(c, 0x64646464u, 0x7362);
    const __half2 m = __floats2half2_rn(1152.0f, 1152.0f);
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&lo), m);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&hi), m);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&l), *reinterpret_cast<const uint32_t*>(&h));
}

// Unsigned 5-bit x4 [0..31] -> biased FP16 (1024 + q) in 2 __byte_perm ops (zero __hsub2!).
__device__ __forceinline__ uint2 u5x4_to_f16x4_biased(uint32_t q) {
    return make_uint2(__byte_perm(q, 0x64646464u, 0x5140), __byte_perm(q, 0x64646464u, 0x7362));
}

#if DS4_Q5KV_SM70
__device__ __forceinline__ void mma_m8n8k4(float (&d)[8], uint2 a, uint2 b) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}

// One 32-element Q5_K sub-block `ib` for 8 rows (one quad-pair's 8x8 tile) accumulated into `acc[8]`.
__device__ __forceinline__ void mma_subblock(const uint32_t* __restrict__ wr, int ib,
                                             const __half* __restrict__ xb,
                                             float xd0, float xd1, float xd2, float xd3,
                                             float xs0, float xs1, float xs2, float xs3,
                                             int lane, float (&acc)[8]) {
    const uint32_t d_dm = wr[0];
    const float d_blk = __half2float(__ushort_as_half((uint16_t) (d_dm & 0xFFFFu)));
    const float dmin_blk = __half2float(__ushort_as_half((uint16_t) (d_dm >> 16)));
    int sc, mn;
    q4k_scale(reinterpret_cast<const uint8_t*>(wr + 1), ib, sc, mn);
    const float d_sc = __fmul_rn(d_blk, (float) sc);
    const float dmin_m = __fmul_rn(dmin_blk, (float) mn);

    const float d_other = __shfl_xor_sync(0xffffffffu, d_sc, 2);
    const float da = (lane & 2) ? d_other : d_sc;
    const float db = (lane & 2) ? d_sc : d_other;

    const float m_other = __shfl_xor_sync(0xffffffffu, dmin_m, 2);
    const float ma = (lane & 2) ? m_other : dmin_m;
    const float mb = (lane & 2) ? dmin_m : m_other;

    const uint32_t* const qh_p = wr + 4;
    const uint32_t* const qs_p = wr + 12 + 8 * (ib >> 1);
    const uint32_t sh = 4u * (uint32_t) (ib & 1);
    const uint32_t ib_u = (uint32_t) ib;

    float d_sub[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t q4 = ((qs_p[t] >> sh) & 0x0f0f0f0fu) | (((qh_p[t] >> ib_u) & 0x01010101u) << 4);
        mma_m8n8k4(d_sub, u5x4_to_f16x4_biased(q4), *reinterpret_cast<const uint2*>(xb + 4 * t));
    }

    const float b0 = __fmul_rn(-1024.0f, xs0);
    const float b1 = __fmul_rn(-1024.0f, xs1);
    const float b2 = __fmul_rn(-1024.0f, xs2);
    const float b3 = __fmul_rn(-1024.0f, xs3);

    acc[0] = fmaf(xd0, __fsub_rn(__fmul_rn(da, d_sub[0] + b0), __fmul_rn(ma, xs0)), acc[0]);
    acc[1] = fmaf(xd1, __fsub_rn(__fmul_rn(da, d_sub[1] + b1), __fmul_rn(ma, xs1)), acc[1]);
    acc[2] = fmaf(xd0, __fsub_rn(__fmul_rn(db, d_sub[2] + b0), __fmul_rn(mb, xs0)), acc[2]);
    acc[3] = fmaf(xd1, __fsub_rn(__fmul_rn(db, d_sub[3] + b1), __fmul_rn(mb, xs1)), acc[3]);
    acc[4] = fmaf(xd2, __fsub_rn(__fmul_rn(da, d_sub[4] + b2), __fmul_rn(ma, xs2)), acc[4]);
    acc[5] = fmaf(xd3, __fsub_rn(__fmul_rn(da, d_sub[5] + b3), __fmul_rn(ma, xs3)), acc[5]);
    acc[6] = fmaf(xd2, __fsub_rn(__fmul_rn(db, d_sub[6] + b2), __fmul_rn(mb, xs2)), acc[6]);
    acc[7] = fmaf(xd3, __fsub_rn(__fmul_rn(db, d_sub[7] + b3), __fmul_rn(mb, xs3)), acc[7]);
}
#endif  // DS4_Q5KV_SM70

template <bool WIDE_M>
__global__ void __launch_bounds__(256, WIDE_M ? 3 : 4) q5k_v70_tc_kernel(const Jobs J) {
#if DS4_Q5KV_SM70
    constexpr int NT = 256;
    constexpr int BR = 32;
    constexpr int W_Q4 = 13;                // 11 uint4 (176 B) padded to 13 uint4 (52 u32 = 20 mod 32 -> 0 bank conflicts)
    constexpr int MCAP = WIDE_M ? 16 : 8;
    constexpr int STAGES = WIDE_M ? 1 : 2;

    __shared__ __align__(16) union {
        struct {
            uint4 w[STAGES][BR][W_Q4];      // 13,312 B (DB) or 6,656 B (SB)
            __half xh[STAGES][8][MCAP][36]; //  9,216 B (DB M<=8) or 9,216 B (SB M<=16)
            float xd[STAGES][MCAP][8];      //    512 B
            float xs[STAGES][MCAP][8];      //    512 B -> 23,552 B (DB) / 16,896 B (SB)
        } pipe;
        float out[2][BR][MCAP];
    } smem;

    const MvJob& b = J.j[blockIdx.y];
    const int row0 = (int) blockIdx.x * BR;
    if (b.n <= 0 || row0 >= b.n || b.ncol <= 0) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_grp = warp >> 1;          // 0..3 -> 4 groups of 8 rows
    const int sb_half = warp & 1;           // 0 (ib 0..3) or 1 (ib 4..7)
    const int qp = (lane & 15) >> 2;
    const int tl = (lane & 3) + 4 * (lane >> 4);
    const int gg = lane & 3;
    const int hh = lane >> 4;
    const int c0 = gg & 2;

    const int nblk = b.k >> 8;
    const int nsb = b.k >> 5;
    const int ncol = b.ncol;

    if (ncol < MCAP) {
        const int pad_c = MCAP - ncol;
        const int total_z = STAGES * pad_c * 8 * 8;
        for (int i = tid; i < total_z; i += NT) {
            const int k4 = i & 7;
            const int t0 = i >> 3;
            const int ib = t0 & 7;
            const int t1 = t0 >> 3;
            const int c = ncol + (t1 % pad_c);
            const int stg = t1 / pad_c;
            *reinterpret_cast<uint2*>(&smem.pipe.xh[stg][ib][c][k4 * 4]) = make_uint2(0u, 0u);
        }
        const int total_zs = STAGES * pad_c * 8;
        for (int i = tid; i < total_zs; i += NT) {
            const int ib = i & 7;
            const int t1 = i >> 3;
            const int c = ncol + (t1 % pad_c);
            const int stg = t1 / pad_c;
            smem.pipe.xd[stg][c][ib] = 0.0f;
            smem.pipe.xs[stg][c][ib] = 0.0f;
        }
    }

    // 100% coalesced 128-bit weight loader: 16 half-warps x 2 rows = 32 rows; lanes 0..10 read 11 contiguous uint4s.
    const int hw = tid >> 4;                // 0..15
    const int l16 = tid & 15;               // 0..15
    const int gr0 = min(row0 + hw, b.n - 1);
    const int gr1 = min(row0 + 16 + hw, b.n - 1);
    const uint4* const wptr0 = reinterpret_cast<const uint4*>(b.w + (size_t) gr0 * b.ld) + l16;
    const uint4* const wptr1 = reinterpret_cast<const uint4*>(b.w + (size_t) gr1 * b.ld) + l16;

    uint4 wreg0, wreg1;
    auto fetch_w = [&](int blk) {
        if (l16 < 11) {
            wreg0 = __ldg(wptr0 + (size_t) blk * 11u);
            wreg1 = __ldg(wptr1 + (size_t) blk * 11u);
        }
    };
    auto store_w = [&](int stg) {
        if (l16 < 11) {
            smem.pipe.w[stg][hw][l16] = wreg0;
            smem.pipe.w[stg][16 + hw][l16] = wreg1;
        }
    };

    const int total_sb = ncol * 8;
    auto load_x = [&](int stg, int blk) {
        if (tid < total_sb) {
            const int c = tid >> 3;
            const int ib = tid & 7;
            const int kb = blk * 8 + ib;
            const uint4* const xp = reinterpret_cast<const uint4*>(b.xq + (size_t) c * (size_t) b.k + (size_t) kb * 32u);
            const uint4 xa = __ldg(xp + 0);
            const uint4 xb = __ldg(xp + 1);
            int xs = __dp4a(0x01010101, (int) xa.x, 0);
            xs = __dp4a(0x01010101, (int) xa.y, xs);
            xs = __dp4a(0x01010101, (int) xa.z, xs);
            xs = __dp4a(0x01010101, (int) xa.w, xs);
            xs = __dp4a(0x01010101, (int) xb.x, xs);
            xs = __dp4a(0x01010101, (int) xb.y, xs);
            xs = __dp4a(0x01010101, (int) xb.z, xs);
            xs = __dp4a(0x01010101, (int) xb.w, xs);
            smem.pipe.xs[stg][c][ib] = (float) xs;
            smem.pipe.xd[stg][c][ib] = __ldg(&b.xd[(size_t) c * (size_t) nsb + (size_t) kb]);
            uint2* const dst = reinterpret_cast<uint2*>(&smem.pipe.xh[stg][ib][c][0]);
            dst[0] = i8x4_to_f16x4(xa.x);
            dst[1] = i8x4_to_f16x4(xa.y);
            dst[2] = i8x4_to_f16x4(xa.z);
            dst[3] = i8x4_to_f16x4(xa.w);
            dst[4] = i8x4_to_f16x4(xb.x);
            dst[5] = i8x4_to_f16x4(xb.y);
            dst[6] = i8x4_to_f16x4(xb.z);
            dst[7] = i8x4_to_f16x4(xb.w);
        }
    };

    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[WIDE_M ? 8 : 1] = {0.f};

    const int my_row = row_grp * 8 + tl;

    auto compute_stage = [&](int stg) {
        const uint32_t* const wr = reinterpret_cast<const uint32_t*>(&smem.pipe.w[stg][my_row][0]);
        if constexpr (!WIDE_M) {
            const int ib = sb_half * 4 + qp;
            mma_subblock(wr, ib, &smem.pipe.xh[stg][ib][tl][0],
                         smem.pipe.xd[stg][c0][ib], smem.pipe.xd[stg][c0 + 1][ib],
                         smem.pipe.xd[stg][c0 + 4][ib], smem.pipe.xd[stg][c0 + 5][ib],
                         smem.pipe.xs[stg][c0][ib], smem.pipe.xs[stg][c0 + 1][ib],
                         smem.pipe.xs[stg][c0 + 4][ib], smem.pipe.xs[stg][c0 + 5][ib],
                         lane, acc0);
        } else {
            const int q_pair = qp & 1;
            const int col_off = (qp >> 1) * 8;
            const int ib0 = sb_half * 4 + q_pair;
            const int ib1 = sb_half * 4 + q_pair + 2;
            mma_subblock(wr, ib0, &smem.pipe.xh[stg][ib0][col_off + tl][0],
                         smem.pipe.xd[stg][col_off + c0][ib0], smem.pipe.xd[stg][col_off + c0 + 1][ib0],
                         smem.pipe.xd[stg][col_off + c0 + 4][ib0], smem.pipe.xd[stg][col_off + c0 + 5][ib0],
                         smem.pipe.xs[stg][col_off + c0][ib0], smem.pipe.xs[stg][col_off + c0 + 1][ib0],
                         smem.pipe.xs[stg][col_off + c0 + 4][ib0], smem.pipe.xs[stg][col_off + c0 + 5][ib0],
                         lane, acc0);
            mma_subblock(wr, ib1, &smem.pipe.xh[stg][ib1][col_off + tl][0],
                         smem.pipe.xd[stg][col_off + c0][ib1], smem.pipe.xd[stg][col_off + c0 + 1][ib1],
                         smem.pipe.xd[stg][col_off + c0 + 4][ib1], smem.pipe.xd[stg][col_off + c0 + 5][ib1],
                         smem.pipe.xs[stg][col_off + c0][ib1], smem.pipe.xs[stg][col_off + c0 + 1][ib1],
                         smem.pipe.xs[stg][col_off + c0 + 4][ib1], smem.pipe.xs[stg][col_off + c0 + 5][ib1],
                         lane, acc1);
        }
    };

    fetch_w(0);
    store_w(0);
    load_x(0, 0);
    __syncthreads();

    if constexpr (STAGES == 2) {
        for (int blk = 0; blk < nblk; ++blk) {
            const int cur = blk & 1;
            const int nxt = cur ^ 1;
            if (blk + 1 < nblk) {
                fetch_w(blk + 1);
                load_x(nxt, blk + 1);
            }
            compute_stage(cur);
            if (blk + 1 < nblk) {
                store_w(nxt);
                __syncthreads();
            }
        }
        __syncthreads();
    } else {
        for (int blk = 0; blk < nblk; ++blk) {
            if (blk + 1 < nblk) fetch_w(blk + 1);
            compute_stage(0);
            __syncthreads();
            if (blk + 1 < nblk) {
                store_w(0);
                load_x(0, blk + 1);
                __syncthreads();
            }
        }
    }

    if constexpr (!WIDE_M) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
            acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 8);
        }
        if (qp == 0) {
            const int r0 = row_grp * 8 + (gg & 1) + 4 * hh;
            const int r1 = r0 + 2;
            smem.out[sb_half][r0][c0] = acc0[0];
            smem.out[sb_half][r0][c0 + 1] = acc0[1];
            smem.out[sb_half][r1][c0] = acc0[2];
            smem.out[sb_half][r1][c0 + 1] = acc0[3];
            smem.out[sb_half][r0][c0 + 4] = acc0[4];
            smem.out[sb_half][r0][c0 + 5] = acc0[5];
            smem.out[sb_half][r1][c0 + 4] = acc0[6];
            smem.out[sb_half][r1][c0 + 5] = acc0[7];
        }
    } else {
        const int q_pair = qp & 1;
        const int col_off = (qp >> 1) * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
            acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 4);
            acc0[i] += acc1[i];
        }
        if (q_pair == 0) {
            const int r0 = row_grp * 8 + (gg & 1) + 4 * hh;
            const int r1 = r0 + 2;
            smem.out[sb_half][r0][col_off + c0] = acc0[0];
            smem.out[sb_half][r0][col_off + c0 + 1] = acc0[1];
            smem.out[sb_half][r1][col_off + c0] = acc0[2];
            smem.out[sb_half][r1][col_off + c0 + 1] = acc0[3];
            smem.out[sb_half][r0][col_off + c0 + 4] = acc0[4];
            smem.out[sb_half][r0][col_off + c0 + 5] = acc0[5];
            smem.out[sb_half][r1][col_off + c0 + 4] = acc0[6];
            smem.out[sb_half][r1][col_off + c0 + 5] = acc0[7];
        }
    }
    __syncthreads();

    constexpr int total_out = BR * MCAP;
    for (int idx = tid; idx < total_out; idx += NT) {
        const int r = idx / MCAP;
        const int c = idx % MCAP;
        if (c < ncol && row0 + r < b.n) {
            const float v = smem.out[0][r][c] + smem.out[1][r][c];
            b.y[(size_t) c * b.ycs + (size_t) (row0 + r)] = b.alpha * v + (b.bias != nullptr ? b.bias[row0 + r] : 0.0f);
        }
    }
#else
    (void) J;
    __trap();
#endif
}

// Host dispatch: STRATA_DS4_Q5K_V70=0 (off), 1 (smart hybrid default on sm_70), 2 (force TC for all T=1..16).
static std::atomic<int> g_q5k_v70_forced{-1};

inline int mode() {
    const int f = g_q5k_v70_forced.load(std::memory_order_relaxed);
    if (f >= 0) return f;
    static const int env = [] {
        if (const char* e = std::getenv("STRATA_DS4_Q5K_V70")) return std::atoi(e);
        return -1;
    }();
    if (env == 0) return 0;
    if (iq_arch_tune().sm != 70) return 0;
    return env > 0 ? env : 1;
}

template <bool WIDE_M>
inline void maybe_set_carveout(cudaStream_t s) {
    static std::atomic<uint32_t> done{0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return;
    const uint32_t bit = 1u << dev;
    if ((done.load(std::memory_order_acquire) & bit) != 0u) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return;
    if (cudaFuncSetAttribute(q5k_v70_tc_kernel<WIDE_M>, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) != cudaSuccess)
        (void) cudaGetLastError();
    done.fetch_or(bit, std::memory_order_release);
}

inline bool dispatch(const Jobs& J, int nj, int max_n, int max_c, cudaStream_t s) {
    const int m = mode();
    if (m == 0) return false;
    if (max_c < 1 || max_c > 16 || max_n <= 0 || nj <= 0) return false;
    bool all_mul4 = true;
    for (int j = 0; j < nj; ++j) {
        if (((uintptr_t) J.j[j].w & 15u) != 0u || (J.j[j].ld & 15u) != 0u) return false;
        if (((uintptr_t) J.j[j].xq & 15u) != 0u) return false;
        if (J.j[j].k <= 0 || (J.j[j].k & 255) != 0) return false;
        if (((J.j[j].k >> 8) & 3) != 0) all_mul4 = false;
    }
    // In smart hybrid mode (m == 1): TC wins at T >= 5 on odd nblk (attn_q_b, shexp_dn) and T >= 7 on nblk % 4 == 0
    // (where mv_q5k_pair already runs at 619-955 GB/s HBM2 bandwidth for T <= 6).
    if (m == 1) {
        const int min_c = all_mul4 ? 7 : 5;
        if (max_c < min_c) return false;
    }
    const dim3 grid((unsigned) ((max_n + 31) / 32), (unsigned) nj);
    if (max_c <= 8) {
        maybe_set_carveout<false>(s);
        strata_ds4_launch(q5k_v70_tc_kernel<false>, grid, 256, 0, s, J);
    } else {
        maybe_set_carveout<true>(s);
        strata_ds4_launch(q5k_v70_tc_kernel<true>, grid, 256, 0, s, J);
    }
    return true;
}

}  // namespace q5kv70
#endif
