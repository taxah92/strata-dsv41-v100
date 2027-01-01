// ds4_pf_v70.cuh - Volta (sm_70) mma.m8n8k4 expert prefill tiles for the trellis types Q1_0 and IQ1_S (step 3.2 of
// docs/PLAN-VOLTA.md).  Included by ds4_iq.cu inside its anonymous namespace, after the sm_80 helpers it shares
// (mma_iq1_palette_dl, mma_apply_sel2, g_mma_iq1_sel, ensure_mma_iq1_sel, configure_mma_smem).
// CUDA only; the device code is Volta's (__CUDA_ARCH__ 700), every other architecture compiles a trap.
//
// Why.  On a V100 the prompt path's experts of 17..63 rows go through set_tc_kernel (WMMA 16x16x16: ~30 TFLOPS on our
// shapes, 15 on 17..32 rows) and those of 64 rows or more through the caller's FP16 GEMMs (iq::f16_rows decodes the
// weights, cuBLAS multiplies them).  Volta's own m8n8k4 tensor core instruction takes 4 halves of A and 4 of B a
// thread: a warp's 32x32 tile costs 4 LDS.64 for 4 HMMA.884 (the donor i8h_volta.cuh's 16x32 tile: 3 for 2), half the
// shared-memory traffic per flop of the WMMA path, and the weights are decoded straight into FP16 - the values
// set_tc_kernel's deq8 + float2half gives (bit-identical results).
//
// Shape.  A CTA owns 64 weight rows x BMT entries of one expert, K in stages of 128 values (4 sub-blocks of 32):
//   - BMT = 128: 256 threads (8 warps), warps 2x4 of 32 rows x 32 entries, 50.7 KB SMEM, 1 CTA a 96 KB SM;
//   - BMT = 64:  128 threads (4 warps), warps 2x2 of 32 rows x 32 entries, 33.0 KB, 2 CTAs;
//   - BMT = 32:  128 threads (4 warps), warps 2x2 of 32 rows x 16 entries, 24.8 KB, 3 CTAs.
//   gate / up: the 64 rows are 32 gate features and the same 32 up features (a warp's 32 rows: one of the two);
//   down: 64 features.  The weights (A, [row][k]) and the activations (B, [entry][k]) sit in shared memory with a
//   132-half stride (264 B = 66 banks = 2 mod 32: 16 rows of a warp on LDS.64, no bank conflicts).  Every thread
//   decodes its sub-blocks of a weight row a stage and brings its slice of an entry's activations a stage ahead in
//   registers (no cp.async on Volta); the next stage's raw bytes are read while the current one multiplies.
// The m8n8k4 fragments (PTX ISA; checked on the V100 by i8h_volta.cuh's probe): quad pair q = (lane % 16) / 4 holds
// lanes 4q..4q+3 and 4q+16..4q+19, local index t = lane % 4 + 4 * (lane / 16); thread t supplies row t of A (k 0..3)
// and column t of B (k 0..3); accumulator element i of thread (g = lane % 4, h = lane / 16) is row (g & 1) + (i & 2)
// + 4 h, column (i & 4) + (g & 2) + (i & 1) of the quad pair's 8x8 tile.
// Rows of an expert (pf70_partition): 97 rows or more in BMT=128 tiles (a whole number of 128s, the last one with
// 97..127 rows), then whole 64s in BMT=64 tiles (a last one with 33..63 rows), then 1..32 rows in one BMT=32 tile
// (the light kernels keep the experts of 16 rows or fewer unless they are switched off).  The wider the tile, the
// more entries share one decode of the weights; what bound the narrow tiles was the number of independent
// accumulator chains (STRATA_DS4_PF_V70_TILE below).
//
// Arithmetic.  FP16 weights (Q1_0: +-d; IQ1_S: dl * code) times FP16 activations, FP32 accumulation: the operands are
// the ones set_tc_kernel multiplies, so the results agree with it bit for bit.  The epilogue does what the other tiles
// do: the clamped SwiGLU in FP32 stored as FP16 (gate / up), or the plain FP32 sums (down), through a conflict-free
// staging in the weights' shared memory (row * (BMT + 1) + entry).
// STRATA_DS4_PF_V70_Q10_SMEM=1: Q1_0's sign masks from a 4 KB shared-memory copy of g_pf70_q10_sel (one LDS.128 and 4
// XORs a byte of signs) instead of the mask arithmetic (21 operations a byte; a global copy of the table measured
// slower, its 1024 random LDG.128 a CTA a stage thrash the L1).  STRATA_DS4_PF_V70_IQ_SMEM=1: IQ1_S's selectors from a
// 16 KB shared-memory copy of g_mma_iq1_sel (the BMT=128 tile only: the narrower tiles would lose their second CTA).
// STRATA_DS4_PF_V70_TILE=0: the narrow tiles (set_v70_kernel) instead of the wide ones (set_v70_wide_kernel, the default).
// A wide warp's tile is 64 rows x 64 entries (16 independent accumulators a thread) instead of 32x32 (4): the m8n8k4
// accumulators of a thread form chains (one update a k step each) and a scheduler only fills its tensor pipe with
// enough chains in flight - the narrow tiles measure 27 % (BMT=32) and 36 % (BMT=64) of the FP16 peak, the two numbers
// fitting one latency (~180 cycles an mma) at 6 and 8 chains a scheduler.  The 1..32-row tail stays on the narrow
// BMT=32 tile (faster there).  Streaming loads (__ldcs) of the activations and the weights' raw bytes measured slower.
#pragma once

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)

constexpr int kPfLdH = 132;    // halves a shared row
constexpr int kPfStage = 128;  // k values a stage

template <int T>
__host__ __device__ constexpr bool pf70_type() {
    return T == kQ1_0 || T == kIQ1_S;
}

// The sm_80 tiles' FP16 decoders (ds4_iq.cu's mma_* helpers are compiled for __CUDA_ARCH__ >= 800 only): Q1_0's 8 sign
// bits -> the sign bits of 8 halves (XORed into half2(d, d)); IQ1_S's sub-block scale and delta sign -> the palette of
// the grid's codes, picked by g_mma_iq1_sel (ds4_iq.cu's table, filled by ensure_mma_iq1_sel).
__device__ __forceinline__ uint4 pf70_q10_masks(uint32_t bits8) {
    const uint32_t s = ~bits8;
    uint4 v;
    v.x = ((s & 3u) * 0x40008000u) & 0x80008000u;
    v.y = (((s >> 2) & 3u) * 0x40008000u) & 0x80008000u;
    v.z = (((s >> 4) & 3u) * 0x40008000u) & 0x80008000u;
    v.w = (((s >> 6) & 3u) * 0x40008000u) & 0x80008000u;
    return v;
}
__device__ __forceinline__ void pf70_iq1_palette_dl(float dl, bool neg, uint32_t& h01, uint32_t& h22) {
    const __half2 h01_ = __floats2half2_rn(dl * (neg ? -9.0f : -7.0f), neg ? -dl : dl);
    const __half2 h22_ = __floats2half2_rn(dl * (neg ? 7.0f : 9.0f), 0.0f);
    h01 = *reinterpret_cast<const uint32_t*>(&h01_);
    h22 = *reinterpret_cast<const uint32_t*>(&h22_);
}
__device__ __forceinline__ uint4 pf70_apply_sel2(uint32_t h01, uint32_t h22, uint2 sel) {
    uint4 v;
    v.x = __byte_perm(h01, h22, sel.x);
    v.y = __byte_perm(h01, h22, sel.x >> 16);
    v.z = __byte_perm(h01, h22, sel.y);
    v.w = __byte_perm(h01, h22, sel.y >> 16);
    return v;
}

// Q1_0's sign masks (256 x 16 bytes), filled once a device (the SMEM form copies them into the block)
__device__ uint4 g_pf70_q10_sel[256];
__global__ void init_pf70_q10_sel_kernel() {
    for (int i = (int) threadIdx.x; i < 256; i += (int) blockDim.x) g_pf70_q10_sel[i] = pf70_q10_masks((uint32_t) i);
}
void ensure_pf70_q10_sel(cudaStream_t s) {
    static std::atomic<int> ready[16];
    static std::mutex mu;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;
    if (ready[dev].load(std::memory_order_acquire) != 0) return;
    std::lock_guard<std::mutex> lk(mu);
    if (ready[dev].load(std::memory_order_relaxed) != 0) return;
    strata_ds4_launch(init_pf70_q10_sel_kernel, 1, 256, 0, s);
    cudaStreamSynchronize(s);
    ready[dev].store(1, std::memory_order_release);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
// four 8x8x4 products a warp (a 16x16x4 tile): A 2 registers, B 2 registers, D 8 registers a thread
__device__ __forceinline__ void pf70_mma(float (&d)[8], uint2 a, uint2 b) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}
#endif

// an expert's rows by tile width: [0, n128) -> BMT=128, [n128, n128 + n64) -> BMT=64, the last n32 (1..32) -> BMT=32
__device__ __forceinline__ void pf70_partition(int tot, int& n128, int& n64, int& n32) {
    int rem = tot;
    n128 = 0;
    n64 = 0;
    n32 = 0;
    if (rem >= 97) {
        n128 = rem >= 128 ? (rem & ~127) : rem;
        rem -= n128;
    }
    n64 = rem & ~63;
    int tail = rem - n64;
    if (tail > 32) {
        n64 += 64;
        tail = 0;
    }
    n32 = tail;
}

// the two decode forms (benchmark switches, see the header): 0 = as measured bit-for-bit against the WMMA tiles
bool pf70_q10_smem_mode() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DS4_PF_V70_Q10_SMEM");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}
bool pf70_iq_smem_mode() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DS4_PF_V70_IQ_SMEM");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

// Q10S: Q1_0's sign masks from the shared table; IQS: IQ1_S's selectors from the shared table (BMT = 128 only)
template <int T, bool GU, int BMT, bool Q10S, bool IQS>
constexpr size_t pf70_smem() {
    return (size_t) (64 + BMT) * kPfLdH * sizeof(__half) + (Q10S ? 4096u : 0u) + (IQS ? 16384u : 0u);
}

template <int T, bool GATE_UP, int BMT, bool Q10S, bool IQS>
__global__ void __launch_bounds__(BMT == 128 ? 256 : 128, BMT == 128 ? 1 : (BMT == 64 ? 2 : 3)) set_v70_kernel(const SetArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    static_assert(BMT == 32 || BMT == 64 || BMT == 128, "BMT");
    static_assert(!IQS || BMT == 128, "the IQ1_S table costs the narrower tiles their second CTA");
    constexpr int NT = BMT == 128 ? 256 : 128;   // threads
    constexpr int NW = NT / 32;                  // warps
    constexpr int kColGroups = NW / 2;           // the 64 weight rows: 2 groups of 32
    constexpr int WCOL = BMT / kColGroups;       // entries a warp (32, or 16)
    constexpr bool kWide = (WCOL == 32);
    constexpr int FS = BMT + 1;                  // the epilogue's staging: 64 rows x FS floats
    constexpr int kDt = NT / 64;                 // threads a weight row (2 or 4): its sub-blocks th, th + kDt, ...
    constexpr int kSub = 4 / kDt;                // sub-blocks a thread decodes a stage (2 or 1)
    constexpr int kAt = NT / BMT;                // threads an entry (2 or 4)
    constexpr int kAh = kPfStage / kAt;          // halves of an entry's stage a thread loads (64 or 32)
    constexpr int kEp = BMT / NW;                // entries a warp writes
    constexpr int LDH = kPfLdH;
    extern __shared__ __align__(128) unsigned char dsmem[];
    __half* const s_w = reinterpret_cast<__half*>(dsmem);   // [64][LDH]
    __half* const s_a = s_w + 64 * LDH;                     // [BMT][LDH]
    uint4* const s_q10 = reinterpret_cast<uint4*>(dsmem + (size_t) (64 + BMT) * LDH * sizeof(__half));   // [256] (Q10S)
    uint2* const s_iq = reinterpret_cast<uint2*>(s_q10 + (Q10S ? 256 : 0));                              // [2048] (IQS)

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int e = (int) blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int tot = hi - lo;
    if (tot <= a.skip_le || (a.skip_ge > 0 && tot >= a.skip_ge)) return;   // (uniform: the light kernels' / the caller's GEMMs' experts)
    int n128, n64, n32;
    pf70_partition(tot, n128, n64, n32);
    int r0, nr;
    if constexpr (BMT == 128) {
        if (n128 <= 0) return;
        r0 = lo + (int) blockIdx.x * 128;
        if (r0 >= lo + n128) return;
        nr = min(128, lo + n128 - r0);
    } else if constexpr (BMT == 64) {
        if (n64 <= 0) return;
        const int base = lo + n128;
        r0 = base + (int) blockIdx.x * 64;
        if (r0 >= base + n64) return;
        nr = min(64, hi - r0);   // (the last tile is partial, 33..63 rows: never past the expert's end - the buffers hold exactly its rows)
    } else {
        if (n32 <= 0) return;
        r0 = lo + n128 + n64;
        nr = n32;
    }

    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const int ns = K / kPfStage;
    const size_t rb = row_bytes_t<T>(K);
    const uint8_t* const blob = a.wbase + (size_t) e * a.stride;
    const int c0 = (int) blockIdx.y * (GATE_UP ? 32 : 64);

    // the weight row a thread decodes
    const int tr = tid / kDt, th = tid % kDt;
    const uint8_t* row_w;
    if constexpr (GATE_UP) row_w = blob + a.tr[tr >> 5] + (size_t) (c0 + (tr & 31)) * rb;
    else row_w = blob + a.tr[2] + (size_t) (c0 + tr) * rb;

    // the activations: an entry's 128 halves a stage, kAt threads an entry
    const int ea = tid / kAt, hf = tid % kAt;
    const int sr = ea < nr ? (GATE_UP ? a.idx[r0 + ea] : (r0 + ea)) : -1;
    const uint16_t* const x16 = GATE_UP ? a.xf16 : a.xh;

    // the raw bytes of the next stage, read while the current one multiplies
    uint32_t w_d = 0;
    uint32_t w_s[kSub], w_q[kSub];
    auto load_w = [&](int st) {
        if constexpr (T == kQ1_0) {   // a block of 128 values a stage: fp16 d, 16 bytes of signs (4 a sub-block)
            const uint8_t* b = row_w + (size_t) st * 18;
            w_d = *(const uint16_t*) b;
#pragma unroll
            for (int s = 0; s < kSub; ++s) w_s[s] = ld2(b + 2 + 4 * (th + kDt * s));
        } else {   // IQ1_S: 256 values a block, a stage is half of one: d, qs[32], qh[8] u16
            const uint8_t* b = row_w + (size_t) (st >> 1) * 50;
            w_d = *(const uint16_t*) b;
#pragma unroll
            for (int s = 0; s < kSub; ++s) {
                const int ib = 4 * (st & 1) + th + kDt * s;
                w_s[s] = ld2(b + 2 + 4 * ib);
                w_q[s] = *(const uint16_t*) (b + 34 + 2 * ib);
            }
        }
    };
    uint4 ax[kAh / 8];
    auto load_a = [&](int st) {
        if (sr < 0) return;
        const uint16_t* p = x16 + (size_t) sr * a.ldx + (size_t) st * kPfStage + hf * kAh;
#pragma unroll
        for (int j = 0; j < kAh / 8; ++j) ax[j] = *reinterpret_cast<const uint4*>(p + 8 * j);   // (8 halves a uint4)
    };
    // ... and what they decode to (FP16, 8 bytes a store: the 132-half rows are 8-byte, not 16-byte, aligned)
    auto store_w = [&]() {
        if constexpr (T == kQ1_0) {
            const uint32_t d2 = w_d | (w_d << 16);
#pragma unroll
            for (int s = 0; s < kSub; ++s) {
                const uint32_t bits = w_s[s];
                uint2* dst = reinterpret_cast<uint2*>(s_w + tr * LDH + 32 * (th + kDt * s));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint4 m;
                    if constexpr (Q10S) m = s_q10[(bits >> (8 * j)) & 0xffu];
                    else m = pf70_q10_masks((bits >> (8 * j)) & 0xffu);
                    uint4 v;
                    v.x = d2 ^ m.x;
                    v.y = d2 ^ m.y;
                    v.z = d2 ^ m.z;
                    v.w = d2 ^ m.w;
                    dst[2 * j] = make_uint2(v.x, v.y);
                    dst[2 * j + 1] = make_uint2(v.z, v.w);
                }
            }
        } else {
            const float df = __half2float(__ushort_as_half((uint16_t) w_d));
#pragma unroll
            for (int s = 0; s < kSub; ++s) {
                const uint32_t qs = w_s[s], qh = w_q[s];
                const float dl = df * (float) (2 * (int) ((qh >> 12) & 7u) + 1) * 0.125f;
                uint32_t h01, h22;
                pf70_iq1_palette_dl(dl, (qh & 0x8000u) != 0, h01, h22);
                uint2* dst = reinterpret_cast<uint2*>(s_w + tr * LDH + 32 * (th + kDt * s));
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = ((qs >> (8 * l)) & 0xffu) | (((qh >> (3 * l)) & 7u) << 8);
                    const uint2 sel = IQS ? s_iq[idx] : __ldg(&g_mma_iq1_sel[idx]);
                    const uint4 v = pf70_apply_sel2(h01, h22, sel);
                    dst[2 * l] = make_uint2(v.x, v.y);
                    dst[2 * l + 1] = make_uint2(v.z, v.w);
                }
            }
        }
    };
    auto store_a = [&]() {
        uint2* dst = reinterpret_cast<uint2*>(s_a + ea * LDH + hf * kAh);
#pragma unroll
        for (int j = 0; j < kAh / 8; ++j) {
            dst[2 * j] = sr >= 0 ? make_uint2(ax[j].x, ax[j].y) : make_uint2(0u, 0u);
            dst[2 * j + 1] = sr >= 0 ? make_uint2(ax[j].z, ax[j].w) : make_uint2(0u, 0u);
        }
    };

    // the warp's tile and its threads' places in the m8n8k4 fragments
    const int qp = (lane & 15) >> 2, tl = (lane & 3) + 4 * (lane >> 4), gg = lane & 3, hh = lane >> 4;
    const int wr0 = 32 * (warp / kColGroups), wc0 = WCOL * (warp % kColGroups);
    const __half* const a_row0 = s_w + (wr0 + 8 * (qp & 1) + tl) * LDH;
    const __half* const a_row1 = a_row0 + 16 * LDH;
    const __half* const b_col0 = s_a + (wc0 + 8 * (qp >> 1) + tl) * LDH;
    const __half* const b_col1 = b_col0 + 16 * LDH;
    float acc[2][2][8];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[i][j][k] = 0.0f;

    if constexpr (Q10S && T == kQ1_0) {
        for (int i = tid; i < 256; i += NT) s_q10[i] = g_pf70_q10_sel[i];
    }
    if constexpr (IQS && T == kIQ1_S) {
        for (int i = tid; i < 2048; i += NT) s_iq[i] = g_mma_iq1_sel[i];
    }
    load_w(0);
    load_a(0);
    if constexpr ((Q10S && T == kQ1_0) || (IQS && T == kIQ1_S)) __syncthreads();   // (the tables above, before the stores that read them)
    store_w();
    store_a();
    __syncthreads();
    for (int st = 0; st < ns; ++st) {
        if (st + 1 < ns) {
            load_w(st + 1);
        }
#pragma unroll 1
        for (int blk = 0; blk < 4; ++blk) {
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int k = 32 * blk + 4 * kk;
                const uint2 a0 = *reinterpret_cast<const uint2*>(a_row0 + k);
                const uint2 a1 = *reinterpret_cast<const uint2*>(a_row1 + k);
                const uint2 b0 = *reinterpret_cast<const uint2*>(b_col0 + k);
                pf70_mma(acc[0][0], a0, b0);
                pf70_mma(acc[1][0], a1, b0);
                if constexpr (kWide) {
                    const uint2 b1 = *reinterpret_cast<const uint2*>(b_col1 + k);
                    pf70_mma(acc[0][1], a0, b1);
                    pf70_mma(acc[1][1], a1, b1);
                }
            }
        }
        if (st + 1 < ns) {
            load_a(st + 1);   // (after the products: the registers of a 4x4 tile are 128 + the fragments; the decode covers the latency)
            __syncthreads();
            store_w();
            store_a();
        }
        __syncthreads();
    }

    // the sums through the weights' shared memory: F[row * FS + entry] (bank = row + entry mod 32: 32 threads, 32 banks)
    float* const F = reinterpret_cast<float*>(s_w);
#pragma unroll
    for (int ai = 0; ai < 2; ++ai)
#pragma unroll
        for (int bi = 0; bi < (kWide ? 2 : 1); ++bi)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = wr0 + 16 * ai + 8 * (qp & 1) + (gg & 1) + (i & 2) + 4 * hh;
                const int col = wc0 + 16 * bi + 8 * (qp >> 1) + (i & 4) + (gg & 2) + (i & 1);
                F[row * FS + col] = acc[ai][bi][i];
            }
    __syncthreads();
    if constexpr (GATE_UP) {   // h[entry][feature] = FP16 of the clamped SwiGLU of the gate (rows 0..31) and the up (32..63)
        for (int j = 0; j < kEp; ++j) {
            const int el = kEp * warp + j;
            if (el >= nr) break;   // (uniform)
            const float gv = F[lane * FS + el], uv = F[(32 + lane) * FS + el];
            a.h[(size_t) (r0 + el) * a.ldo + (size_t) c0 + lane] = __half_as_ushort(__float2half_rn(swiglu(gv, uv, a.limit)));
        }
    } else {   // y[entry][feature] = the sum (F32)
        for (int j = 0; j < kEp; ++j) {
            const int el = kEp * warp + j;
            if (el >= nr) break;   // (uniform)
            float* y = a.y + (size_t) (r0 + el) * a.ldo + (size_t) c0;
            y[lane] = F[lane * FS + el];
            y[32 + lane] = F[(32 + lane) * FS + el];
        }
    }
#else
    (void) a;
    __trap();
#endif
}

// -------------------------------------------------------------------------------------------------------------------
// The wide tiles.  128 threads a CTA, RW weight rows x BMT entries, K in stages of 64 values:
//   - 256 rows x 32 entries  (4 warps 4x1 of 64 rows x 32 entries, 4x2 fragments): the 1..32-row tail (not launched:
//     the narrow BMT=32 tile measures faster there);
//   - 256 rows x 64 entries  (4 warps 4x1 of 64 rows x 64 entries, 4x4 fragments): the whole 64s;
//   - 128 rows x 128 entries (4 warps 2x2 of 64 rows x 64 entries, 4x4 fragments): the experts of 97 rows or more.
// gate / up: the rows are RW/2 gate features and the same RW/2 up features; down: RW features.  Shared memory: the
// weights and the activations in 72-half rows (144 B, 16-byte aligned) in slot order (pf70_slot): a phase of a warp's
// LDS.128 reads 8 rows 144 B apart (9 chunks of 16 B: 0, 9, 18, 27, 4, 13, 22, 31 mod 32 - no bank conflict), where the
// plain order would put the rows 0..3 and 8..11 of a phase on the same banks.  41.5 / 46.1 / 36.9 KB: 2 CTAs an SM.
constexpr int kPfStage2 = 64;  // k values a stage of the wide tiles
constexpr int kPfLdH2 = 72;    // halves a shared row of the wide tiles

__host__ __device__ __forceinline__ int pf70_slot(int r) {
    return (r & 3) + 4 * ((r >> 3) & 1) + 8 * ((r >> 2) & 1) + 16 * (r >> 4);
}

template <int RW, int BMT, bool Q10S, bool IQS>
constexpr size_t pf70_smem2() {
    return (size_t) (RW + BMT) * kPfLdH2 * sizeof(__half) + (Q10S ? 4096u : 0u) + (IQS ? 16384u : 0u);
}

bool pf70_wide_mode() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DS4_PF_V70_TILE");
        return e == nullptr || std::atoi(e) != 0;   // (the wide tiles are the default: TILE=0 takes the narrow ones)
    }();
    return on;
}

// NT threads, RW weight rows x BMT entries; a warp's tile is 16 NA rows x 16 NB entries (NA x NB independent accumulators)
template <int T, bool GATE_UP, int NT, int RW, int BMT, int NA, int NB, int MINCTA, bool Q10S, bool IQS>
__global__ void __launch_bounds__(NT, MINCTA) set_v70_wide_kernel(const SetArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    static_assert(RW == 128 || RW == 256, "RW");
    static_assert(BMT == 32 || BMT == 64 || BMT == 128, "BMT");
    static_assert(!IQS || BMT == 128, "the IQ1_S table costs the narrower tiles their second CTA");
    constexpr int NW = NT / 32;
    constexpr int RG = RW / (16 * NA);   // warp row groups
    constexpr int CG = BMT / (16 * NB);  // warp column groups
    static_assert(RG * CG == NW, "NT");
    constexpr int WCOL = 16 * NB;        // entries a warp
    constexpr int kTt = NT >= RW ? NT / RW : 1;   // threads a weight row
    constexpr int kRt = RW >= NT ? RW / NT : 1;   // weight rows a thread
    constexpr int P = 2 / kTt;                     // sub-blocks of a row a thread decodes a stage
    static_assert(P == 1 || P == 2, "P");
    constexpr int kAt = NT / BMT;         // threads an entry
    constexpr int kAh = kPfStage2 / kAt;  // halves of an entry's stage a thread loads
    constexpr int kEp = BMT / NW;         // entries a warp writes
    constexpr int FS = BMT + 1;           // the epilogue's staging: RPP rows x FS floats a pass
    constexpr int PASSES = (RW * FS * (int) sizeof(float) <= (int) pf70_smem2<RW, BMT, false, false>()) ? 1 : 2;
    constexpr int RPP = RW / PASSES;      // rows a pass
    constexpr int RPPg = RPP / 2;         // (gate / up: the gate rows of a pass and the same up rows)
    constexpr int LDH = kPfLdH2;
    constexpr int kHalfRows = RW / 2;     // gate (or up) rows a CTA
    extern __shared__ __align__(128) unsigned char dsmem[];
    __half* const s_w = reinterpret_cast<__half*>(dsmem);   // [RW][LDH] in slot order
    __half* const s_a = s_w + RW * LDH;                     // [BMT][LDH] in slot order
    uint4* const s_q10 = reinterpret_cast<uint4*>(dsmem + (size_t) (RW + BMT) * LDH * sizeof(__half));   // [256] (Q10S)
    uint2* const s_iq = reinterpret_cast<uint2*>(s_q10 + (Q10S ? 256 : 0));                              // [2048] (IQS)

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int e = (int) blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int tot = hi - lo;
    if (tot <= a.skip_le || (a.skip_ge > 0 && tot >= a.skip_ge)) return;   // (uniform)
    int n128, n64, n32;
    pf70_partition(tot, n128, n64, n32);
    int r0, nr;
    if constexpr (BMT == 128) {
        if (n128 <= 0) return;
        r0 = lo + (int) blockIdx.x * 128;
        if (r0 >= lo + n128) return;
        nr = min(128, lo + n128 - r0);
    } else if constexpr (BMT == 64) {
        if (n64 <= 0) return;
        const int base = lo + n128;
        r0 = base + (int) blockIdx.x * 64;
        if (r0 >= base + n64) return;
        nr = min(64, hi - r0);   // (the last tile is partial, 33..63 rows: never past the expert's end - the buffers hold exactly its rows)
    } else {
        if (n32 <= 0) return;
        r0 = lo + n128 + n64;
        nr = n32;
    }

    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const int ns = K / kPfStage2;
    const size_t rb = row_bytes_t<T>(K);
    const uint8_t* const blob = a.wbase + (size_t) e * a.stride;
    const int c0 = (int) blockIdx.y * (GATE_UP ? kHalfRows : RW);

    // the weight rows a thread decodes (kTt threads a row when there are more threads than rows)
    const int tr0 = kTt == 1 ? kRt * tid : tid / kTt, s0 = kTt == 1 ? 0 : tid % kTt;
    const uint8_t* row_w[kRt];
#pragma unroll
    for (int j = 0; j < kRt; ++j) {
        const int r = tr0 + j;
        if constexpr (GATE_UP) row_w[j] = blob + a.tr[r >= kHalfRows ? 1 : 0] + (size_t) (c0 + (r & (kHalfRows - 1))) * rb;
        else row_w[j] = blob + a.tr[2] + (size_t) (c0 + r) * rb;
    }

    // the activations: an entry's 64 halves a stage, kAt threads an entry
    const int ea = tid / kAt, hf = tid % kAt;
    const int sr = ea < nr ? (GATE_UP ? a.idx[r0 + ea] : (r0 + ea)) : -1;
    const uint16_t* const x16 = GATE_UP ? a.xf16 : a.xh;

    // the raw bytes of the next stage, read while the current one multiplies
    uint32_t w_d[kRt], w_s[kRt][2], w_q[kRt][2];
    auto load_w = [&](int st) {
        if constexpr (T == kQ1_0) {   // a block of 128 values: fp16 d, 16 bytes of signs; a stage is 8 of them
#pragma unroll
            for (int j = 0; j < kRt; ++j) {
                const uint8_t* b = row_w[j] + (size_t) (st >> 1) * 18;
                w_d[j] = *(const uint16_t*) b;
#pragma unroll
                for (int s = 0; s < P; ++s) w_s[j][s] = ld2(b + 2 + 8 * (st & 1) + 4 * (s0 + s));
            }
        } else {   // IQ1_S: 256 values a block, a stage is a quarter of one: d, qs[32], qh[8] u16
#pragma unroll
            for (int j = 0; j < kRt; ++j) {
                const uint8_t* b = row_w[j] + (size_t) (st >> 2) * 50;
                w_d[j] = *(const uint16_t*) b;
#pragma unroll
                for (int s = 0; s < P; ++s) {
                    const int ib = 2 * (st & 3) + s0 + s;
                    w_s[j][s] = ld2(b + 2 + 4 * ib);
                    w_q[j][s] = *(const uint16_t*) (b + 34 + 2 * ib);
                }
            }
        }
    };
    uint4 ax[kAh / 8];
    auto load_a = [&](int st) {
        if (sr < 0) return;
        const uint16_t* p = x16 + (size_t) sr * a.ldx + (size_t) st * kPfStage2 + hf * kAh;
#pragma unroll
        for (int j = 0; j < kAh / 8; ++j) ax[j] = *reinterpret_cast<const uint4*>(p + 8 * j);   // (8 halves a uint4)
    };
    // ... and what they decode to (FP16, 8 halves a store: the 72-half rows are 16-byte aligned)
    auto store_w = [&]() {
#pragma unroll
        for (int j = 0; j < kRt; ++j) {
            uint4* dst = reinterpret_cast<uint4*>(s_w + pf70_slot(tr0 + j) * LDH);
            if constexpr (T == kQ1_0) {
                const uint32_t d2 = w_d[j] | (w_d[j] << 16);
#pragma unroll
                for (int s = 0; s < P; ++s) {
                    const uint32_t bits = w_s[j][s];
#pragma unroll
                    for (int jb = 0; jb < 4; ++jb) {
                        uint4 m;
                        if constexpr (Q10S) m = s_q10[(bits >> (8 * jb)) & 0xffu];
                        else m = pf70_q10_masks((bits >> (8 * jb)) & 0xffu);
                        uint4 v;
                        v.x = d2 ^ m.x;
                        v.y = d2 ^ m.y;
                        v.z = d2 ^ m.z;
                        v.w = d2 ^ m.w;
                        dst[4 * (s0 + s) + jb] = v;
                    }
                }
            } else {
                const float df = __half2float(__ushort_as_half((uint16_t) w_d[j]));
#pragma unroll
                for (int s = 0; s < P; ++s) {
                    const uint32_t qs = w_s[j][s], qh = w_q[j][s];
                    const float dl = df * (float) (2 * (int) ((qh >> 12) & 7u) + 1) * 0.125f;
                    uint32_t h01, h22;
                    pf70_iq1_palette_dl(dl, (qh & 0x8000u) != 0, h01, h22);
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx = ((qs >> (8 * l)) & 0xffu) | (((qh >> (3 * l)) & 7u) << 8);
                        const uint2 sel = IQS ? s_iq[idx] : __ldg(&g_mma_iq1_sel[idx]);
                        dst[4 * (s0 + s) + l] = pf70_apply_sel2(h01, h22, sel);
                    }
                }
            }
        }
    };
    auto store_a = [&]() {
        uint4* dst = reinterpret_cast<uint4*>(s_a + pf70_slot(ea) * LDH + hf * kAh);
#pragma unroll
        for (int j = 0; j < kAh / 8; ++j) dst[j] = sr >= 0 ? ax[j] : make_uint4(0u, 0u, 0u, 0u);
    };

    // the warp's tile and its threads' places in the m8n8k4 fragments
    const int qp = (lane & 15) >> 2, tl = (lane & 3) + 4 * (lane >> 4), gg = lane & 3, hh = lane >> 4;
    const int wr0 = 16 * NA * (warp / CG), wc0 = WCOL * (warp % CG);
    const __half* a_row[NA];
#pragma unroll
    for (int ai = 0; ai < NA; ++ai) a_row[ai] = s_w + pf70_slot(wr0 + 16 * ai + 8 * (qp & 1) + tl) * LDH;
    const __half* b_col[NB];
#pragma unroll
    for (int bi = 0; bi < NB; ++bi) b_col[bi] = s_a + pf70_slot(wc0 + 16 * bi + 8 * (qp >> 1) + tl) * LDH;
    float acc[NA][NB][8];
#pragma unroll
    for (int ai = 0; ai < NA; ++ai)
#pragma unroll
        for (int bi = 0; bi < NB; ++bi)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[ai][bi][k] = 0.0f;

    if constexpr (Q10S && T == kQ1_0) {
        for (int i = tid; i < 256; i += NT) s_q10[i] = g_pf70_q10_sel[i];
    }
    if constexpr (IQS && T == kIQ1_S) {
        for (int i = tid; i < 2048; i += NT) s_iq[i] = g_mma_iq1_sel[i];
    }
    load_w(0);
    load_a(0);
    __syncthreads();   // (the tables above, before the stores that read them)
    store_w();
    store_a();
    __syncthreads();
    for (int st = 0; st < ns; ++st) {
        if (st + 1 < ns) {
            load_w(st + 1);
            load_a(st + 1);
        }
#pragma unroll
        for (int k = 0; k < kPfStage2 / 4; ++k) {   // 4 halves a thread and a fragment (LDS.64: the registers of a 4x4 tile)
            uint2 af[NA], bf[NB];
#pragma unroll
            for (int ai = 0; ai < NA; ++ai) af[ai] = *reinterpret_cast<const uint2*>(a_row[ai] + 4 * k);
#pragma unroll
            for (int bi = 0; bi < NB; ++bi) bf[bi] = *reinterpret_cast<const uint2*>(b_col[bi] + 4 * k);
#pragma unroll
            for (int ai = 0; ai < NA; ++ai)
#pragma unroll
                for (int bi = 0; bi < NB; ++bi) pf70_mma(acc[ai][bi], af[ai], bf[bi]);
        }
        if (st + 1 < ns) {
            __syncthreads();
            store_w();
            store_a();
        }
        __syncthreads();
    }

    // the sums through the weights' shared memory: F[stage row * FS + entry] (bank = row + entry mod 32: 32 threads, 32 banks).
    // A pass stages RPP rows (gate / up: RPPg gate rows and the same RPPg up rows), a row's place being its place in the pass.
    float* const F = reinterpret_cast<float*>(s_w);
#pragma unroll
    for (int ps = 0; ps < PASSES; ++ps) {
#pragma unroll
        for (int ai = 0; ai < NA; ++ai) {   // (a fragment's 16 rows lie in one pass: uniform over the warp)
            const int r16 = wr0 + 16 * ai;
            if (PASSES == 1 || (GATE_UP ? (r16 % kHalfRows) / RPPg : r16 / RPP) == ps) {
#pragma unroll
                for (int bi = 0; bi < NB; ++bi)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = r16 + 8 * (qp & 1) + (gg & 1) + (i & 2) + 4 * hh;
                        const int col = wc0 + 16 * bi + 8 * (qp >> 1) + (i & 4) + (gg & 2) + (i & 1);
                        const int sr = GATE_UP ? (row < kHalfRows ? row % RPPg : RPPg + ((row - kHalfRows) % RPPg)) : row % RPP;
                        F[sr * FS + col] = acc[ai][bi][i];
                    }
            }
        }
        __syncthreads();
        if constexpr (GATE_UP) {   // h[entry][feature] = FP16 of the clamped SwiGLU of the gate and the up rows
            for (int j = 0; j < kEp; ++j) {
                const int el = kEp * warp + j;
                if (el >= nr) break;   // (uniform)
#pragma unroll
                for (int h = 0; h < RPPg / 32; ++h) {
                    const int f = 32 * h + lane, g = ps * RPPg + f;
                    const float gv = F[f * FS + el], uv = F[(RPPg + f) * FS + el];
                    a.h[(size_t) (r0 + el) * a.ldo + (size_t) c0 + g] = __half_as_ushort(__float2half_rn(swiglu(gv, uv, a.limit)));
                }
            }
        } else {   // y[entry][feature] = the sum (F32)
            for (int j = 0; j < kEp; ++j) {
                const int el = kEp * warp + j;
                if (el >= nr) break;   // (uniform)
                float* y = a.y + (size_t) (r0 + el) * a.ldo + (size_t) c0;
#pragma unroll
                for (int h = 0; h < RPP / 32; ++h) {
                    const int f = 32 * h + lane;
                    y[ps * RPP + f] = F[f * FS + el];
                }
            }
        }
        if (ps + 1 < PASSES) __syncthreads();   // (the next pass overwrites F)
    }
#else
    (void) a;
    __trap();
#endif
}

// The set's tiles: BMT=128 for the experts of 97 rows or more, BMT=64 for the whole 64s, BMT=32 for the 1..32-row tail.
// Every grid covers every expert; a block whose tile the partition left out returns at once.
template <int T, bool GU, bool Q10S, bool IQS>
void pf70_launch_tiles(const SetArgs& a, cudaStream_t s) {
    const unsigned ny = (unsigned) ((GU ? a.n_ff : a.n_embd) / (GU ? 32 : 64));
    const unsigned nz = (unsigned) a.n_exp;
    if (a.max_rows >= 97) {   // 50.7 KB (+4 KB Q1_0 table, +16 KB IQ1_S table): 1 block a 96 KB SM
        constexpr size_t sm = pf70_smem<T, GU, 128, Q10S, IQS>();
        configure_mma_smem<set_v70_kernel<T, GU, 128, Q10S, IQS>, true>(sm);
        strata_ds4_launch(set_v70_kernel<T, GU, 128, Q10S, IQS>, dim3((unsigned) ((a.max_rows + 127) / 128), ny, nz), 256, sm, s, a);
    }
    if (a.max_rows > 32) {   // 33.0 KB (+4 KB): 2 blocks
        constexpr size_t sm = pf70_smem<T, GU, 64, Q10S, false>();
        configure_mma_smem<set_v70_kernel<T, GU, 64, Q10S, false>, true>(sm);
        strata_ds4_launch(set_v70_kernel<T, GU, 64, Q10S, false>, dim3((unsigned) ((a.max_rows + 63) / 64), ny, nz), 128, sm, s, a);
    }
    if (a.max_rows > a.skip_le) {   // 24.8 KB (+4 KB): 3 blocks
        constexpr size_t sm = pf70_smem<T, GU, 32, Q10S, false>();
        configure_mma_smem<set_v70_kernel<T, GU, 32, Q10S, false>, true>(sm);
        strata_ds4_launch(set_v70_kernel<T, GU, 32, Q10S, false>, dim3(1u, ny, nz), 128, sm, s, a);
    }
}

// The set's tiles: 128 rows x 128 entries (4x4 fragments, 2 CTAs an SM) for the experts of 97 rows or more, 128 rows x
// 64 entries (2x4, 3 CTAs) for the whole 64s, and the narrow BMT=32 tile for the 1..32-row tail (the wide 4x2 one
// measured slower there: 26.0 / 15.8 TFLOPS against 27.7 / 20.3 on 17..32 rows).
template <int T, bool GU, bool Q10S, bool IQS>
void pf70_launch_wide(const SetArgs& a, cudaStream_t s) {
    const unsigned nz = (unsigned) a.n_exp;
    if (a.max_rows >= 97) {   // 36.9 KB (+4 KB, +16 KB)
        constexpr size_t sm = pf70_smem2<128, 128, Q10S, IQS>();
        configure_mma_smem<set_v70_wide_kernel<T, GU, 128, 128, 128, 4, 4, 2, Q10S, IQS>, true>(sm);
        strata_ds4_launch(set_v70_wide_kernel<T, GU, 128, 128, 128, 4, 4, 2, Q10S, IQS>,
                          dim3((unsigned) ((a.max_rows + 127) / 128), (unsigned) ((GU ? a.n_ff : a.n_embd) / (GU ? 64 : 128)), nz), 128,
                          sm, s, a);
    }
    if (a.max_rows > 32) {   // 27.6 KB (+4 KB)
        constexpr size_t sm = pf70_smem2<128, 64, Q10S, false>();
        configure_mma_smem<set_v70_wide_kernel<T, GU, 128, 128, 64, 2, 4, 3, Q10S, false>, true>(sm);
        strata_ds4_launch(set_v70_wide_kernel<T, GU, 128, 128, 64, 2, 4, 3, Q10S, false>,
                          dim3((unsigned) ((a.max_rows + 63) / 64), (unsigned) ((GU ? a.n_ff : a.n_embd) / (GU ? 64 : 128)), nz), 128, sm,
                          s, a);
    }
    if (a.max_rows > a.skip_le) {   // the narrow 64 rows x 32 entries tile: 24.8 KB (+4 KB): 3 CTAs
        constexpr size_t sm = pf70_smem<T, GU, 32, Q10S, false>();
        configure_mma_smem<set_v70_kernel<T, GU, 32, Q10S, false>, true>(sm);
        strata_ds4_launch(set_v70_kernel<T, GU, 32, Q10S, false>, dim3(1u, (unsigned) ((GU ? a.n_ff : a.n_embd) / (GU ? 32 : 64)), nz),
                          128, sm, s, a);
    }
}

template <int T, bool GU>
void pf70_launch(const SetArgs& a, cudaStream_t s) {
    if constexpr (pf70_type<T>()) {   // (launch_set is instantiated for every type)
        if constexpr (T == kIQ1_S) ensure_mma_iq1_sel(s);
        if constexpr (T == kQ1_0) ensure_pf70_q10_sel(s);
        const bool qs = T == kQ1_0 && pf70_q10_smem_mode();
        const bool is = T == kIQ1_S && pf70_iq_smem_mode();
        // the wide tiles take 128 (or 64) features a block: gate / up FF % 128, down D % 256
        if (pf70_wide_mode() && (GU ? (a.n_ff % 128 == 0 && a.n_embd % 64 == 0) : (a.n_embd % 256 == 0 && a.n_ff % 64 == 0))) {
            if (qs) {
                if (is) pf70_launch_wide<T, GU, true, true>(a, s);
                else pf70_launch_wide<T, GU, true, false>(a, s);
            } else {
                if (is) pf70_launch_wide<T, GU, false, true>(a, s);
                else pf70_launch_wide<T, GU, false, false>(a, s);
            }
            return;
        }
        if (qs) {
            if (is) pf70_launch_tiles<T, GU, true, true>(a, s);
            else pf70_launch_tiles<T, GU, true, false>(a, s);
        } else {
            if (is) pf70_launch_tiles<T, GU, false, true>(a, s);
            else pf70_launch_tiles<T, GU, false, false>(a, s);
        }
    }
}

#endif
