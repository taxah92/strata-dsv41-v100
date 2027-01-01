// ds4_attn_v70.cuh - Volta (sm_70) Tensor Core sparse attention for the chunked prompt: step 4.1 of docs/PLAN-VOLTA.md.
// (The surrounding types, AttnRows and the packed-row formats, are DeepSeek's / Project Maya's; see
// third_party/project-maya/NOTICE.md.)
//
// The same inputs and outputs as strata::ds4::sparse_attn for a chunk (AttnRows gen != 0, ckv kKvFp4, d 512): heads x 512,
// MQA (K = V), window rows (BF16) + selected compressed rows (E2M1 codes + E4M3 scales per 16) + a learned sink logit per
// head.  A CTA takes ONE query x 16 heads (the matrix's rows, as sparse_attn_wmma_cuda_kernel does on sm_80+) and walks the
// query's keys in tiles of 16:
//   stage    16 rows x 512 values as FP16 in shared memory (window rows BF16 -> FP16, packed rows decoded: both exact in
//            FP16), the next tile's packed bytes prefetched into registers under the math
//   Q.K^T    8 warps x 64 dims; a warp's 4 quad-pairs are (row block, dim half) of mma.m8n8k4 tiles, two key blocks; the
//            two dim halves are added with one shuffle, the 8 warps' partials in shared memory
//   softmax  online, 16 lanes a head (a thread a (head, key)); P as FP16 hi (+ lo) in shared memory
//   P.V      the warp's 64 dims, a quad-pair 4 tiles of 8 heads x 8 dims, k = the 16 keys in 2 steps of 4
// Volta's tensor cores truncate as they accumulate, so with SPLIT_HL the Q and P operands go in as hi + lo halves kept in
// separate mma chains and added in FP32 (the FP32 kernel's result to ~1e-6); without it they are single FP16 (relative
// error ~5e-4, the sm_80 kernel's level).  STRATA_DS4_FA_V70=0 keeps the scalar kernel, STRATA_DS4_FA_V70_SPLIT=0 picks
// the single halves.  The decode and the verify windows (gen 0) never come here.
#pragma once
#include "ds4_launch.h"
#include "ds4_kernels.cuh"
#include "ds4_numerics.cuh"
#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
#include <cuda_fp16.h>

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace strata::ds4 {
namespace attnv70 {

constexpr int kV70Threads = 256;
constexpr int kV70Heads = 16;   // heads a CTA (two 8-row blocks of mma.m8n8k4)
constexpr int kV70Keys = 16;    // keys a tile
constexpr int kV70D = 512;      // the head dim
constexpr int kV70Ld = 520;     // halves a K/V tile row (1040 B; the 8-byte units are XOR-swizzled by the row, koff)
constexpr int kV70QLd = 516;    // halves a Q_lo row (1032 B: 16 rows land on 16 different bank pairs)
constexpr int kV70PLd = 20;     // halves a P row (40 B: 16 rows on 16 different banks)

__device__ __forceinline__ uint32_t h2bits(__half2 h) {
    uint32_t r;
    std::memcpy(&r, &h, 4);
    return r;
}
__device__ __forceinline__ uint16_t hbits(__half h) {
    uint16_t r;
    std::memcpy(&r, &h, 2);
    return r;
}
__device__ __forceinline__ uint32_t f2h2(float a, float b) { return h2bits(__floats2half2_rn(a, b)); }
__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t w) {
    return f2h2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}

// 32 kKvFp4 values (two 16-value E4M3 scale groups) to FP16, 16 half2 as uint32_t: value = E2M1 nibble x E4M3 scale, exact
// (the nibble's FP16 bit pattern times 2^14, then the scale; 16 codes x 254 finite scales: max 6 x 448, min normal 2^-10)
__device__ __forceinline__ void unpack32_f16(const uint4& cw, uint32_t sc2, uint32_t* o) {
    const __half2 k0 = __half2half2(__float2half_rn(e4m3_value((uint8_t) (sc2 & 0xffu))));
    const __half2 k1 = __half2half2(__float2half_rn(e4m3_value((uint8_t) (sc2 >> 8))));
    const __half2 c14 = __half2half2(__ushort_as_half(0x7400u));   // 2^14
    const uint32_t wv[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t b = wv[i >> 2] >> (8 * (i & 3));
        const uint32_t pair_bits = (((b & 8u) << 12) | ((b & 7u) << 9)) | (((((b >> 4) & 8u) << 12) | (((b >> 4) & 7u) << 9)) << 16);
        __half2 h2;
        std::memcpy(&h2, &pair_bits, 4);
        h2 = __hmul2(__hmul2(h2, c14), i < 8 ? k0 : k1);
        std::memcpy(&o[i], &h2, 4);
    }
}

// Volta's only FP16 tensor core instruction: four independent 8x8x4 products, one per quad-pair (lanes 4q..4q+3 and
// 4q+16..4q+19; thread j = (lane & 3) + 4 * (lane >> 4) within it).  Thread j holds row j of A (k 0..3 as two registers)
// and column j of B; C register i is row (lane & 1) + 4 * (lane >> 4) + 2 * ((i >> 1) & 1), column (lane & 2) +
// 4 * (i >> 2) + (i & 1) of its quad-pair's 8x8 tile.
__device__ __forceinline__ void mma884(float* c, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void) c; (void) a0; (void) a1; (void) b0; (void) b1;
    __trap();   // m8n8k4 is a Volta instruction; the host only launches this kernel on sm_70
#endif
}

// The K/V tile's halves: row r's 8-byte units (4 halves) are XOR-swizzled by r & 15, so the 16 rows a 16-lane phase reads
// land on 16 different bank pairs (260 words a row, 2 * (unit ^ r) + 4r mod 32).
__device__ __forceinline__ int koff(int row, int col) { return row * kV70Ld + (((col >> 2) ^ (row & 15)) << 2) + (col & 3); }

template <bool SPLIT_HL>
__global__ void __launch_bounds__(kV70Threads, 2) sparse_attn_v70_mma_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ win, const uint8_t* __restrict__ ckv,
    const int* __restrict__ sel, int sel_stride, AttnRows ar, const float* __restrict__ sink, int heads, float scale,
    float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    __shared__ __align__(16) uint16_t ks[kV70Keys * kV70Ld];
    __shared__ __align__(8) float part[8][kV70Heads][kV70Keys];
    __shared__ __align__(8) uint16_t ps[SPLIT_HL ? 2 : 1][kV70Heads][kV70PLd];
    __shared__ __align__(8) uint16_t ql[SPLIT_HL ? kV70Heads * kV70QLd : 1];
    __shared__ float m_run[kV70Heads], den[kV70Heads], ts[kV70Heads], qdown[kV70Heads], qup[kV70Heads];

    const int tid = (int) threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;                 // quad-pair (lanes 4q..4q+3 and 4q+16..4q+19)
    const int jj = (lane & 3) + 4 * (lane >> 4);    // thread within it
    const int crow = (lane & 1) + 4 * (lane >> 4);  // C row of register 0
    const int ccol = lane & 2;                      // C column of register 0
    const int t = blockIdx.y, hb = blockIdx.x * kV70Heads;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * kV70D;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow_bytes = kv_row_bytes(kKvFp4, kV70D);

    // Q: a power-of-two scale a head (max |q| below 2^14: exact, and the lo halves stay normal FP16), the hi halves in
    // registers (this thread's 32 dims of its head), the lo halves in shared memory
    for (int h = wp; h < kV70Heads; h += 8) {
        const float* qr = q + ((size_t) t * heads + hb + h) * kV70D + lane * 16;
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = *(const float4*) (qr + 4 * i);
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) {
            int e = 0;
            if (m > 0.0f) frexpf(m, &e);
            qup[h] = m > 0.0f ? ldexpf(1.0f, 14 - e) : 0.0f;
            qdown[h] = m > 0.0f ? ldexpf(scale, e - 14) : 0.0f;
        }
    }
    if (tid < kV70Heads) {
        m_run[tid] = -1e30f;
        den[tid] = 0.0f;
    }
    __syncthreads();

    const int k0 = wp * 64;                         // the warp's 64 dims
    const int qk_rb = qp & 1, qk_dh = qp >> 1;      // the quad-pair's row block (8 heads) and half of the warp's dims
    const int qk_head = qk_rb * 8 + jj;
    uint32_t qh[8][2];
    {
        const float* qrow = q + ((size_t) t * heads + hb + qk_head) * kV70D + k0 + qk_dh * 32;
        const float u = qup[qk_head];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float4 v = *(const float4*) (qrow + 4 * s);
            const float x0 = v.x * u, x1 = v.y * u, x2 = v.z * u, x3 = v.w * u;
            const __half2 h01 = __floats2half2_rn(x0, x1), h23 = __floats2half2_rn(x2, x3);
            qh[s][0] = h2bits(h01);
            qh[s][1] = h2bits(h23);
            if constexpr (SPLIT_HL) {
                const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
                const __half2 l01 = __floats2half2_rn(x0 - f01.x, x1 - f01.y), l23 = __floats2half2_rn(x2 - f23.x, x3 - f23.y);
                *(uint2*) &ql[qk_head * kV70QLd + k0 + qk_dh * 32 + 4 * s] = make_uint2(h2bits(l01), h2bits(l23));
            }
        }
    }

    // P.V: the quad-pair's tiles are (row block q&1, dims 2j + (q>>1) of the warp's 64) for j = 0..3: 8 heads x 8 dims each,
    // k = the 16 keys.  o is the running sum (FP32): the hi and the lo halves of P go into the same mma chain - the lo
    // products are 2^-11 of the hi ones and the accumulator is FP32, so nothing is lost but FP32's own rounding.
    const int pv_head = (qp & 1) * 8 + jj;     // this thread's row of A (its head's P)
    const int pv_row = (qp & 1) * 8 + crow;    // its first row of C (the tile's rows are the block's 8 heads)
    float o[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[j][i] = 0.0f;

    const int srow = tid & 15, spart = tid >> 4;   // the staging: a thread's row and its 32 values
    const int total = n_win + n_sel;
    uint4 pf_cw = make_uint4(0u, 0u, 0u, 0u);
    uint32_t pf_sc = 0u;
    if (srow < total && srow >= n_win) {
        const uint8_t* rr = ckv + (size_t) sl[srow - n_win] * crow_bytes;
        pf_cw = *(const uint4*) (rr + spart * 16);
        pf_sc = *(const uint16_t*) (rr + 256 + spart * 2);
    }

    for (int t0 = 0; t0 < total; t0 += kV70Keys) {
        const int nt = min(kV70Keys, total - t0);
        {   // the tile's rows into ks as FP16 (zero rows past the end: a masked key must not read garbage)
            const int j = t0 + srow;
            uint16_t* dst = ks + srow * kV70Ld;
            if (srow < nt) {
                if (j < n_win) {
                    const uint4* src = (const uint4*) (wbase + (size_t) j * kV70D + spart * 32);   // 32 halves a thread
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const uint4 w = src[u];
                        const int un = spart * 8 + 2 * u;
                        *(uint2*) (dst + ((un ^ srow) << 2)) = make_uint2(bf16x2_to_f16x2(w.x), bf16x2_to_f16x2(w.y));
                        *(uint2*) (dst + (((un + 1) ^ srow) << 2)) = make_uint2(bf16x2_to_f16x2(w.z), bf16x2_to_f16x2(w.w));
                    }
                } else {
                    uint32_t o16[16];
                    unpack32_f16(pf_cw, pf_sc, o16);
#pragma unroll
                    for (int u = 0; u < 8; ++u) *(uint2*) (dst + (((spart * 8 + u) ^ srow) << 2)) = make_uint2(o16[2 * u], o16[2 * u + 1]);
                }
            } else {
#pragma unroll
                for (int u = 0; u < 8; ++u) *(uint2*) (dst + (((spart * 8 + u) ^ srow) << 2)) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // the next tile's packed bytes, under the math below
        const int jn = t0 + kV70Keys + srow;
        if (jn < total && jn >= n_win) {
            const uint8_t* rr = ckv + (size_t) sl[jn - n_win] * crow_bytes;
            pf_cw = *(const uint4*) (rr + spart * 16);
            pf_sc = *(const uint16_t*) (rr + 256 + spart * 2);
        }

        // Q.K^T: 8 warps x 64 dims; the warp's two key blocks, each 8 keys x 16 heads over its 64 dims
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            float acc[8], accl[SPLIT_HL ? 8 : 1];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = 0.0f;
                if constexpr (SPLIT_HL) accl[i] = 0.0f;
            }
            const int key = kb * 8 + jj;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int col = k0 + qk_dh * 32 + 4 * s;
                const uint2 b = *(const uint2*) &ks[koff(key, col)];
                mma884(acc, qh[s][0], qh[s][1], b.x, b.y);
                if constexpr (SPLIT_HL) {
                    const uint2 al = *(const uint2*) &ql[qk_head * kV70QLd + k0 + qk_dh * 32 + 4 * s];
                    mma884(accl, al.x, al.y, b.x, b.y);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = SPLIT_HL ? acc[i] + accl[i] : acc[i];
                v += __shfl_xor_sync(0xffffffffu, v, 8);   // the two dim halves of the warp
                if (qk_dh == 0) part[wp][qk_rb * 8 + crow + 2 * ((i >> 1) & 1)][kb * 8 + ccol + 4 * (i >> 2) + (i & 1)] = v;
            }
        }
        __syncthreads();

        {   // the 8 warps' partials, the online softmax (16 lanes a head, a lane a key), P as FP16 hi (+ lo)
            const int h = tid >> 4, k = tid & 15;
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) a += part[w][h][k];
            const float sc_val = (t0 + k < total) ? a * qdown[h] : -INFINITY;
            float m = sc_val;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float mo = m_run[h], mn = fmaxf(mo, m);
            const float p = expf(sc_val - mn);
            const __half ph = __float2half_rn(p);
            ps[0][h][k] = hbits(ph);
            if constexpr (SPLIT_HL) ps[1][h][k] = hbits(__float2half_rn(p - __half2float(ph)));
            float sum = p;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();   // the 16 lanes read m_run[h] / den[h] above, lane 0 writes them here
            if (k == 0) {
                const float rscale = expf(mo - mn);
                ts[h] = rscale;
                den[h] = den[h] * rscale + sum;
                m_run[h] = mn;
            }
        }
        __syncthreads();

        {   // P.V: A = this thread's head's P (4 keys a step, hi and lo in registers), B = 4 keys x its dim; the tile's
            // hi and lo products run in separate mma chains (th, tl) and are added to the rescaled running sum in FP32
            // (Volta's tensor cores truncate as they accumulate: in one chain behind the hi products the lo ones are lost)
            uint2 pa[4], pal[SPLIT_HL ? 4 : 1];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                pa[u] = *(const uint2*) &ps[0][pv_head][4 * u];
                if constexpr (SPLIT_HL) pal[u] = *(const uint2*) &ps[1][pv_head][4 * u];
            }
            const float ts0 = ts[pv_row], ts1 = ts[pv_row + 2];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float th[8], tl[SPLIT_HL ? 8 : 1];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    th[i] = 0.0f;
                    if constexpr (SPLIT_HL) tl[i] = 0.0f;
                }
                const int dim = k0 + (2 * j + (qp >> 1)) * 8 + jj;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int kc = 4 * u;
                    const uint32_t b0 = h2bits(__halves2half2(__ushort_as_half(ks[koff(kc, dim)]), __ushort_as_half(ks[koff(kc + 1, dim)])));
                    const uint32_t b1 = h2bits(__halves2half2(__ushort_as_half(ks[koff(kc + 2, dim)]), __ushort_as_half(ks[koff(kc + 3, dim)])));
                    mma884(th, pa[u].x, pa[u].y, b0, b1);
                    if constexpr (SPLIT_HL) mma884(tl, pal[u].x, pal[u].y, b0, b1);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    o[j][i] = o[j][i] * (((i >> 1) & 1) ? ts1 : ts0) + (SPLIT_HL ? th[i] + tl[i] : th[i]);
            }
        }
        if (t0 + kV70Keys < total) __syncthreads();
    }

    // out = o / (den + the sink)
    const float inv0 = 1.0f / (den[pv_row] + expf(sink[hb + pv_row] - m_run[pv_row]));
    const float inv1 = 1.0f / (den[pv_row + 2] + expf(sink[hb + pv_row + 2] - m_run[pv_row + 2]));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int db = 2 * j + (qp >> 1);
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const int head = pv_row + ((i >> 1) & 1) * 2;
            const int dim = k0 + db * 8 + ccol + 4 * (i >> 2);
            const float inv = ((i >> 1) & 1) ? inv1 : inv0;
            *(float2*) (out + ((size_t) t * heads + hb + head) * kV70D + dim) = make_float2(o[j][i] * inv, o[j][i + 1] * inv);
        }
    }
#else
    (void) q; (void) win; (void) ckv; (void) sel; (void) sel_stride;
    (void) ar; (void) sink; (void) heads; (void) scale; (void) out;
#endif
}

// ---- the dispatch (host) ----

// tests: -1 the environment / the device decides, 0 off, 1 on, 2 on with single halves, 3 on with hi + lo
inline int& mode_override() {
    static int m = -1;
    return m;
}

inline bool device_is_volta() {
    static std::atomic<int> cache[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int c = cache[dev].load(std::memory_order_relaxed);
    if (c == 0) {
        int maj = 0, min = 0, integrated = 1;
        const bool yes = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess &&
                         maj == 7 && min == 0 && integrated == 0;
        c = yes ? 2 : 1;
        cache[dev].store(c, std::memory_order_relaxed);
    }
    return c == 2;
}

// 0: the scalar kernel, 1: this kernel with single FP16 halves, 2: with hi + lo halves
inline int fa_v70_mode() {
    static const int env = [] {
        const char* e = std::getenv("STRATA_DS4_FA_V70");
        return e == nullptr ? -1 : (std::atoi(e) != 0 ? 1 : 0);
    }();
    static const int split = [] {
        const char* e = std::getenv("STRATA_DS4_FA_V70_SPLIT");
        return e == nullptr || std::atoi(e) != 0 ? 2 : 1;
    }();
    const int o = mode_override();
    if (o == 0) return 0;
    if (o == 2) return 1;
    if (o == 3) return 2;
    if (o == 1 || env == 1) return split;
    if (env == 0) return 0;
    return device_is_volta() ? split : 0;
}

template <bool SPLIT_HL>
inline void launch_inst(const float* q, const uint16_t* win, const uint8_t* ckv, const int* sel, int sel_stride,
                        const AttnRows& ar, const float* sink, int heads, int T, float scale, float* out, cudaStream_t s) {
    static std::atomic<int> ready[64];   // per device: the shared-memory carveout is asked for once
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    if (ready[dev].load(std::memory_order_acquire) == 0) {
        // 96 KB a multiprocessor: 2 blocks of the hi + lo kernel (43 KB each), 3 of the single-halves one (26 KB)
        if (cudaFuncSetAttribute(sparse_attn_v70_mma_kernel<SPLIT_HL>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared) != cudaSuccess)
            (void) cudaGetLastError();
        ready[dev].store(1, std::memory_order_release);
    }
    strata_ds4_launch(sparse_attn_v70_mma_kernel<SPLIT_HL>, dim3(heads / kV70Heads, T), kV70Threads, 0, s, q, win, ckv, sel,
                      sel_stride, ar, sink, heads, scale, out);
}

// true: launched (the caller returns); false: not this kernel's case (decode, a few queries, another architecture, off)
inline bool dispatch(const float* q, const uint16_t* win, const uint8_t* ckv, const int* sel, int sel_stride,
                     const AttnRows& ar, const float* sink, int heads, int T, float scale, float* out, cudaStream_t s) {
    if (ar.gen == 0 || T < kV70Keys || heads % kV70Heads != 0) return false;
    const int mode = fa_v70_mode();
    if (mode == 0) return false;
    if (mode == 2) launch_inst<true>(q, win, ckv, sel, sel_stride, ar, sink, heads, T, scale, out, s);
    else launch_inst<false>(q, win, ckv, sel, sel_stride, ar, sink, heads, T, scale, out, s);
    return true;
}

}  // namespace attnv70
}  // namespace strata::ds4
#endif
