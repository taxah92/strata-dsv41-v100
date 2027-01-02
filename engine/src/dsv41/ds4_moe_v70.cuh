// Volta (sm_70) optimized MoE decode kernels for IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S
// (Step 3.1 of docs/PLAN-VOLTA.md — V3).
//
// Key architectural optimizations for Tesla V100 (sm_70):
//   1. ZERO __shfl_sync in weight decode (no MIO-pipe contention with SMEM LDS table lookups).
//   2. IQ1_S: 16 KiB half-table (kIq1mCodes[0..2047], positive delta) + 96 KiB SMEM carveout
//      -> eliminates 64 ALU unpack ops per gate+up block while keeping 4 CTAs/SM;
//      negative sub-block delta (qh bit 15) handled exact-integer via (-2 * xsum), shared by gate+up.
//   3. IQ1_M: 8 KiB iq1s_grid_gpu + aligned u32/u16/uint2 loads (replaces 15 byte-loads in
//      decode_b<kIQ1_M> while keeping 4 CTAs/SM on down_v70_kernel).
//   4. Persistent warp-level scheduling for ALL 5 types (including IQ2_XXS, eliminating 11,520-CTA
//      non-persistent launch and 6,400x LUT reloads/layer) with ZERO __syncthreads() in work loop
//      (eliminates ~24,000 CTA barriers/layer) and tight `ng * ntile` bound (zero empty groups).
//   5. gate_up_v70_kernel: RW=1 (LPR=32, 1 contiguous row/warp), decodes gate+up TOGETHER for
//      full 2x global-load ILP and single activation load per token; STACK:0 LOCAL:0.
//   6. down_v70_kernel: RW=4 (LPR=8, kStep=1 -> 0 idle lanes on odd nblk=9 for n_ff=2304),
//      dedicated warp-uniform `ne==1` fast path (~60% of verify groups), REG<=64 (4 CTAs/SM), STACK:0.
//
// Kill-switch: STRATA_DS4_MOE_V70=0 disables these kernels (default 1 on sm_70).
// Included inside namespace strata::ds4::gguf::iq in ds4_iq.cu.

namespace moev70 {

static std::atomic<int> g_moe_v70_force{-1};

inline int moe_v70_mode() {
    const int f = g_moe_v70_force.load(std::memory_order_relaxed);
    if (f >= 0) return f;
    static const int env_mode = [] {
        if (const char* e = std::getenv("STRATA_DS4_MOE_V70")) return std::atoi(e) != 0 ? 1 : 0;
        return iq_arch_tune().sm == 70 ? 1 : 0;
    }();
    return env_mode;
}

template <int T>
constexpr bool kMoeV70Type = (T == kIQ1_S || T == kIQ1_M || T == kIQ2_XXS || T == kIQ2_XS || T == kIQ2_S);

// SMEM codebook word count (uint32_t words):
//   down_v70  IQ1_S : 4096 words (16 KiB = 2048 x uint2 positive kIq1mCodes -> REG:61, 4 CTAs/SM, 1.33x!)
//   gate_up   IQ1_S : 2048 words (8 KiB iq1s_grid_gpu -> avoids xsum32 reg bloat, keeps REG<=76 = 3 CTAs/SM!)
//   IQ1_M / IQ2_S   : 2048 words (8 KiB), IQ2_XS : 1024 words (4 KiB), IQ2_XXS : 512 words (2 KiB)
template <int T, bool USE_HALF_IQ1S>
constexpr int kV70TabWords = (USE_HALF_IQ1S && T == kIQ1_S) ? 4096 : Ty<T>::TAB;

template <int T, bool USE_HALF_IQ1S>
__device__ __forceinline__ void load_tab_v70(uint32_t* tab) {
    if constexpr (USE_HALF_IQ1S && T == kIQ1_S) {
        const uint4* src = (const uint4*) kIq1mCodes;
        uint4* dst = (uint4*) tab;
        for (int j = threadIdx.x; j < 1024; j += blockDim.x) dst[j] = src[j];
    } else {
        load_tab<T>(tab);
    }
}

// Fast direct decode with ZERO __shfl_sync (no MIO-pipe contention with SMEM LDS).
template <int T, bool USE_HALF_IQ1S>
__device__ __forceinline__ void decode_v70_direct(const uint8_t* __restrict__ b, int ib,
                                                  const uint32_t* __restrict__ tab, Sub& s, bool& out_neg) {
    out_neg = false;
    if constexpr (USE_HALF_IQ1S && T == kIQ1_S) {
        const uint32_t qsw = ld2(b + 2 + 4 * ib);
        const uint32_t qh = ((const uint16_t*) (b + 34))[ib];
        const uint2* t2 = (const uint2*) tab;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 c = t2[((qsw >> (8 * l)) & 255u) | (((qh >> (3 * l)) & 7u) << 8)];
            s.q[2 * l] = (int) c.x;
            s.q[2 * l + 1] = (int) c.y;
        }
        out_neg = (qh & 0x8000u) != 0u;
        s.s0 = s.s1 = 2 * (int) ((qh >> 12) & 7u) + 1;
        s.d = h2f(b) * 0.125f;
    } else if constexpr (T == kIQ1_M) {
        // 56 bytes (8-byte aligned): aligned u32/u16/uint2 loads (3 loads vs 15 byte-loads in decode_b<kIQ1_M>)
        const uint32_t qsw = *(const uint32_t*) (b + 4 * ib);
        const uint32_t qhw = *(const uint16_t*) (b + 32 + 2 * ib);
        const uint2 sw = *(const uint2*) (b + 48);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qh4 = (qhw >> (4 * l)) & 15u;
            const uint32_t g = tab[((qsw >> (8 * l)) & 255u) | ((qh4 & 7u) << 8)];
            const bool neg = (qh4 & 8u) != 0u;
            s.q[2 * l] = (int) iq1_codes(g & 0x0F0F0F0Fu, neg);
            s.q[2 * l + 1] = (int) iq1_codes((g >> 4) & 0x0F0F0F0Fu, neg);
        }
        const uint32_t word = ib < 4 ? sw.x : sw.y;
        const uint32_t sc16 = (ib & 2 ? word >> 16 : word) & 0xffffu;
        const int sh = 6 * (ib & 1);
        s.s0 = 2 * (int) ((sc16 >> sh) & 7u) + 1;
        s.s1 = 2 * (int) ((sc16 >> (sh + 3)) & 7u) + 1;
        const uint32_t d16 =
            (sw.x >> 12 & 0xfu) | ((sw.x >> 24) & 0xf0u) | ((sw.y >> 4) & 0xf00u) | ((sw.y >> 16) & 0xf000u);
        s.d = __half2float(__ushort_as_half((uint16_t) d16)) * 0.125f;
    } else {
        decode_b<T>(b, ib, tab, s);
    }
}

__device__ __forceinline__ int xsum32(int4 xa, int4 xb) {
    int xs = 0;
    xs = __dp4a(0x01010101, xa.x, xs);
    xs = __dp4a(0x01010101, xa.y, xs);
    xs = __dp4a(0x01010101, xa.z, xs);
    xs = __dp4a(0x01010101, xa.w, xs);
    xs = __dp4a(0x01010101, xb.x, xs);
    xs = __dp4a(0x01010101, xb.y, xs);
    xs = __dp4a(0x01010101, xb.z, xs);
    xs = __dp4a(0x01010101, xb.w, xs);
    return xs;
}

__device__ __forceinline__ float sub_dot_iq1s_xs(const Sub& s, int4 xa, int4 xb, bool neg, int xs) {
    int p = 0;
    p = __dp4a(s.q[0], xa.x, p);
    p = __dp4a(s.q[1], xa.y, p);
    p = __dp4a(s.q[2], xa.z, p);
    p = __dp4a(s.q[3], xa.w, p);
    p = __dp4a(s.q[4], xb.x, p);
    p = __dp4a(s.q[5], xb.y, p);
    p = __dp4a(s.q[6], xb.z, p);
    p = __dp4a(s.q[7], xb.w, p);
    if (neg) p -= 2 * xs;
    return s.d * (float) (s.s0 * p);
}

template <auto Kernel, int T, bool USE_HALF_IQ1S>
inline int resident_ctas_v70(cudaStream_t s) {
    static std::atomic<int> cache[16];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return 1 << 30;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (s != nullptr) cudaStreamIsCapturing(s, &cap);
        if constexpr (kV70TabWords<T, USE_HALF_IQ1S> * 4 >= 16384) {
            if (cap == cudaStreamCaptureStatusNone) {
                cudaFuncSetAttribute(Kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
        }
        int sms = 0, per = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, Kernel, kThreads, 0);
        if (const char* e = std::getenv("DS4_IQ_MAX_SMS")) sms = std::min(sms, std::max(1, std::atoi(e)));
        if (const char* e = std::getenv("DS4_IQ_CTA_PER_SM")) per = std::min(per, std::max(1, std::atoi(e)));
        v = std::max(1, sms * std::max(per, 1));
        if (cap == cudaStreamCaptureStatusNone) cache[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

// gate_up_v70_kernel: RW=1 (1 contiguous row/warp, full 2x ILP decoding sg+su together,
// single x load per token, 0 __syncthreads() in work loop, persistent for all 5 types).
// Caps REG<=80 (3 CTAs/SM) via __launch_bounds__(kThreads, 3) with 8 KiB LUT for IQ1_S/IQ1_M (STACK:0).
template <int T, int NE, int RW>
__global__ void __launch_bounds__(kThreads, (NE <= 6) ? 3 : 1)
gate_up_v70_kernel(const Args a, int groups) {
    constexpr int LPR = 32 / RW;
    constexpr int kBPS = kSB<T>, kStep = LPR / kBPS;
    static_assert(kBPS == 8 && LPR % kBPS == 0, "8 lanes per superblock");
    __shared__ __align__(16) uint32_t tab[kV70TabWords<T, false>];

    const int ng = a.grp_ptr != nullptr ? *a.n_groups : groups;
    if (ng <= 0) return;
    load_tab_v70<T, false>(tab);
    __syncthreads();

    const int wp = threadIdx.x >> 5;
    const int lane32 = threadIdx.x & 31;
    const int row_in_w = lane32 / LPR;
    const int lane = lane32 % LPR;
    const int ib0 = lane & 7;
    const int blk0 = lane >> 3;

    const size_t rb = row_bytes_t<T>(a.n_embd);
    const int nsb = a.n_embd / 32, nblk = nsb / kBPS;
    const int ntile = a.n_ff / RW;
    const int total_items = ng * ntile;

    for (int item = (int) blockIdx.x * kWarps + wp; item < total_items; item += (int) gridDim.x * kWarps) {
        const int grp = item / ntile;
        const int tile = item - grp * ntile;

        const uint8_t* blob;
        int m0, m1;
        if (a.grp_ptr == nullptr) {
            const unsigned long long p = a.plan_ptr[grp];
            if (p == 0ull) continue;
            blob = (const uint8_t*) p;
            m0 = grp;
            m1 = grp + 1;
        } else {
            blob = (const uint8_t*) a.grp_ptr[grp];
            m0 = a.grp_start[grp];
            m1 = a.grp_start[grp + 1];
        }

        const int row = tile * RW + row_in_w;
        const uint8_t* g = blob + a.tr[0] + (size_t) row * rb;
        const uint8_t* u = blob + a.tr[1] + (size_t) row * rb;

        if (m1 - m0 == 1) {
            const int e0 = a.grp_ptr != nullptr ? a.grp_ent[m0] : m0;
            const int xr0 = a.grp_ptr != nullptr ? (e0 >> 3) : 0;
            const int8_t* xq0 = a.xq + (size_t) xr0 * a.n_embd;
            const float* xd0 = a.xd + (size_t) xr0 * nsb;
            float ag0 = 0.0f, au0 = 0.0f;
            for (int blk = blk0; blk < nblk; blk += kStep) {
                const int kb = blk * kBPS + ib0;
                Sub sg, su;
                bool neg_g = false, neg_u = false;
                decode_v70_direct<T, false>(g + (size_t) blk * Ty<T>::B, ib0, tab, sg, neg_g);
                decode_v70_direct<T, false>(u + (size_t) blk * Ty<T>::B, ib0, tab, su, neg_u);
                const int4* xp = (const int4*) (xq0 + (size_t) kb * 32);
                const int4 xa = xp[0], xb = xp[1];
                const float dx = xd0[kb];
                ag0 = fmaf(dx, sub_dot<T>(sg, xa, xb), ag0);
                au0 = fmaf(dx, sub_dot<T>(su, xa, xb), au0);
            }
            const float gv = lanes_sum<RW>(ag0), uv = lanes_sum<RW>(au0);
            if (lane == 0) a.h[(size_t) e0 * a.n_ff + row] = swiglu(gv, uv, a.limit);
        } else {
            for (int mm = m0; mm < m1; mm += NE) {
                const int ne = min(NE, m1 - mm);
                int es[NE];
                float ag[NE], au[NE];
#pragma unroll
                for (int i = 0; i < NE; ++i) {
                    es[i] = i < ne ? (a.grp_ptr != nullptr ? a.grp_ent[mm + i] : mm + i) : 0;
                    ag[i] = 0.0f;
                    au[i] = 0.0f;
                }
                for (int blk = blk0; blk < nblk; blk += kStep) {
                    const int kb = blk * kBPS + ib0;
                    Sub sg, su;
                    bool neg_g = false, neg_u = false;
                    decode_v70_direct<T, false>(g + (size_t) blk * Ty<T>::B, ib0, tab, sg, neg_g);
                    decode_v70_direct<T, false>(u + (size_t) blk * Ty<T>::B, ib0, tab, su, neg_u);
#pragma unroll
                    for (int i = 0; i < NE; ++i) {
                        if (i < ne) {
                            const int xr = a.grp_ptr != nullptr ? (es[i] >> 3) : 0;
                            const int4* xp = (const int4*) (a.xq + (size_t) xr * a.n_embd + (size_t) kb * 32);
                            const int4 xa = xp[0], xb = xp[1];
                            const float dx = a.xd[(size_t) xr * nsb + kb];
                            ag[i] = fmaf(dx, sub_dot<T>(sg, xa, xb), ag[i]);
                            au[i] = fmaf(dx, sub_dot<T>(su, xa, xb), au[i]);
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < NE; ++i) {
                    if (i < ne) {
                        const float gv = lanes_sum<RW>(ag[i]), uv = lanes_sum<RW>(au[i]);
                        if (lane == 0) a.h[(size_t) es[i] * a.n_ff + row] = swiglu(gv, uv, a.limit);
                    }
                }
            }
        }
    }
}

// down_v70_kernel: RW=4 (LPR=8, kStep=1 -> 0 idle lanes on odd nblk=9),
// dedicated warp-uniform ne==1 fast path, 0 __syncthreads() in work loop, REG<=64 (4 CTAs/SM), STACK:0.
template <int T, int NE, int RW>
__global__ void __launch_bounds__(kThreads, (NE <= 6) ? 4 : ((NE <= 8) ? 3 : 2))
down_v70_kernel(const Args a, int groups) {
    constexpr int LPR = 32 / RW;
    constexpr int kBPS = kSB<T>, kStep = LPR / kBPS;
    static_assert(kBPS == 8 && LPR % kBPS == 0, "8 lanes per superblock");
    __shared__ __align__(16) uint32_t tab[kV70TabWords<T, true>];

    const int ng = a.grp_ptr != nullptr ? *a.n_groups : groups;
    if (ng <= 0) return;
    load_tab_v70<T, true>(tab);
    __syncthreads();

    const int wp = threadIdx.x >> 5;
    const int lane32 = threadIdx.x & 31;
    const int row_in_w = lane32 / LPR;
    const int lane = lane32 % LPR;
    const int ib0 = lane & 7;
    const int blk0 = lane >> 3;

    const size_t rb = row_bytes_t<T>(a.n_ff);
    const int nsb = a.n_ff / 32, nblk = nsb / kBPS;
    const int ntile = a.n_embd / RW;
    const int total_items = ng * ntile;

    for (int item = (int) blockIdx.x * kWarps + wp; item < total_items; item += (int) gridDim.x * kWarps) {
        const int grp = item / ntile;
        const int tile = item - grp * ntile;

        const uint8_t* blob;
        int m0, m1;
        if (a.grp_ptr == nullptr) {
            const unsigned long long p = a.plan_ptr[grp];
            if (p == 0ull) continue;
            blob = (const uint8_t*) p;
            m0 = grp;
            m1 = grp + 1;
        } else {
            blob = (const uint8_t*) a.grp_ptr[grp];
            m0 = a.grp_start[grp];
            m1 = a.grp_start[grp + 1];
        }

        const int row = tile * RW + row_in_w;
        const uint8_t* d = blob + a.tr[2] + (size_t) row * rb;

        if (m1 - m0 == 1) {
            const int e0 = a.grp_ptr != nullptr ? a.grp_ent[m0] : m0;
            const int8_t* hq0 = a.hq + (size_t) e0 * a.n_ff;
            const float* hd0 = a.hd + (size_t) e0 * nsb;
            float ad0 = 0.0f;
            for (int blk = blk0; blk < nblk; blk += kStep) {
                const int kb = blk * kBPS + ib0;
                Sub sd;
                bool neg_d = false;
                decode_v70_direct<T, true>(d + (size_t) blk * Ty<T>::B, ib0, tab, sd, neg_d);
                const int4* hp = (const int4*) (hq0 + (size_t) kb * 32);
                const int4 ha = hp[0], hb = hp[1];
                if constexpr (T == kIQ1_S) {
                    const int xs = neg_d ? xsum32(ha, hb) : 0;
                    ad0 = fmaf(hd0[kb], sub_dot_iq1s_xs(sd, ha, hb, neg_d, xs), ad0);
                } else {
                    ad0 = fmaf(hd0[kb], sub_dot<T>(sd, ha, hb), ad0);
                }
            }
            const float v = lanes_sum<RW>(ad0);
            if (lane == 0) a.part[(size_t) e0 * a.n_embd + row] = v;
        } else {
            for (int mm = m0; mm < m1; mm += NE) {
                const int ne = min(NE, m1 - mm);
                int es[NE];
                float ad[NE];
#pragma unroll
                for (int i = 0; i < NE; ++i) {
                    es[i] = i < ne ? (a.grp_ptr != nullptr ? a.grp_ent[mm + i] : mm + i) : 0;
                    ad[i] = 0.0f;
                }
                for (int blk = blk0; blk < nblk; blk += kStep) {
                    const int kb = blk * kBPS + ib0;
                    Sub sd;
                    bool neg_d = false;
                    decode_v70_direct<T, true>(d + (size_t) blk * Ty<T>::B, ib0, tab, sd, neg_d);
#pragma unroll
                    for (int i = 0; i < NE; ++i) {
                        if (i < ne) {
                            const int4* hp = (const int4*) (a.hq + (size_t) es[i] * a.n_ff + (size_t) kb * 32);
                            const int4 ha = hp[0], hb = hp[1];
                            if constexpr (T == kIQ1_S) {
                                const int xs = neg_d ? xsum32(ha, hb) : 0;
                                ad[i] = fmaf(a.hd[(size_t) es[i] * nsb + kb], sub_dot_iq1s_xs(sd, ha, hb, neg_d, xs), ad[i]);
                            } else {
                                ad[i] = fmaf(a.hd[(size_t) es[i] * nsb + kb], sub_dot<T>(sd, ha, hb), ad[i]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < NE; ++i) {
                    if (i < ne) {
                        const float v = lanes_sum<RW>(ad[i]);
                        if (lane == 0) a.part[(size_t) es[i] * a.n_embd + row] = v;
                    }
                }
            }
        }
    }
}

template <int T, int NE>
inline bool try_launch_gu_v70(const Args& a, int groups, cudaStream_t s) {
    if constexpr (!kMoeV70Type<T>) {
        return false;
    } else {
        if (moe_v70_mode() == 0) return false;
        constexpr int RW = 1;
        if ((a.n_ff % (kWarps * RW)) != 0) return false;
        const int ntile = a.n_ff / RW;
        const int blocks_needed = (groups * ntile + kWarps - 1) / kWarps;
        const int grid = items_grid<T>(blocks_needed, resident_ctas_v70<gate_up_v70_kernel<T, NE, RW>, T, false>(s));
        strata_ds4_launch((gate_up_v70_kernel<T, NE, RW>), grid, kThreads, 0, s, a, groups);
        return true;
    }
}

template <int T, int NE>
inline bool try_launch_dn_v70(const Args& a, int groups, cudaStream_t s) {
    if constexpr (!kMoeV70Type<T>) {
        return false;
    } else {
        if (moe_v70_mode() == 0) return false;
        constexpr int RW = 4;
        if ((a.n_embd % (kWarps * RW)) != 0) return false;
        const int ntile = a.n_embd / RW;
        const int blocks_needed = (groups * ntile + kWarps - 1) / kWarps;
        const int grid = items_grid<T>(blocks_needed, resident_ctas_v70<down_v70_kernel<T, NE, RW>, T, true>(s));
        strata_ds4_launch((down_v70_kernel<T, NE, RW>), grid, kThreads, 0, s, a, groups);
        return true;
    }
}

}  // namespace moev70
