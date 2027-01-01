// ds4_pf_v70.cuh - Volta (sm_70) mma.m8n8k4 expert prefill tiles for the trellis types Q1_0 and IQ1_S (step 3.2 of
// docs/PLAN-VOLTA.md).  Included by ds4_iq.cu inside its anonymous namespace, after the sm_80 helpers it shares
// (mma_deq8_q10_h2, mma_iq1_palette_dl, mma_apply_sel2, g_mma_iq1_sel, ensure_mma_iq1_sel, configure_mma_smem).
// CUDA only; the device code is Volta's (__CUDA_ARCH__ 700), every other architecture compiles a trap.
//
// Why.  On a V100 the prompt path's experts of 17..63 rows go through set_tc_kernel (WMMA 16x16x16: ~30 TFLOPS on our
// shapes - the tail of its 64-row tiles, the issue rate of the 16x16x16 fragments, two barriers a 32 values of K) and
// those of 64 rows or more through the caller's FP16 GEMMs (iq::f16_rows decodes the weights, cuBLAS multiplies them).
// Volta's own m8n8k4 tensor core instruction takes 4 halves of A and 4 of B a thread: a warp's 32x32 tile costs
// 4 LDS.64 for 4 HMMA.884 (the donor i8h_volta.cuh's 16x32 tile: 3 for 2), half the shared-memory traffic per flop of
// the WMMA path, and the weights are decoded straight into FP16 - the values set_tc_kernel's deq8 + float2half gives.
//
// Shape.  A CTA of 128 threads (4 warps) owns 64 weight rows x BMT entries of one expert (BMT = 64: warps 2x2 of 32 rows
// x 32 entries; BMT = 32: warps 2x2 of 32 rows x 16 entries), K in stages of 128 values (4 sub-blocks of 32):
//   - gate / up: the 64 rows are 32 gate features and the same 32 up features (a warp's 32 rows: one of the two);
//   - down: 64 features.
// The weights (A, [row][k]) and the activations (B, [entry][k]) sit in shared memory with a 132-half stride
// (264 B = 66 banks = 2 mod 32: 16 rows of a warp on LDS.64, no bank conflicts).  Every thread decodes two sub-blocks of
// its weight row a stage and brings its slice of an entry's activations a stage ahead in registers (no cp.async on
// Volta); the next stage's raw bytes are read while the current one multiplies.
// The m8n8k4 fragments (PTX ISA; checked on the V100 by i8h_volta.cuh's probe): quad pair q = (lane % 16) / 4 holds
// lanes 4q..4q+3 and 4q+16..4q+19, local index t = lane % 4 + 4 * (lane / 16); thread t supplies row t of A (k 0..3)
// and column t of B (k 0..3); accumulator element i of thread (g = lane % 4, h = lane / 16) is row (g & 1) + (i & 2)
// + 4 h, column (i & 4) + (g & 2) + (i & 1) of the quad pair's 8x8 tile.
// Rows of an expert: n64 = tot & ~63 in BMT=64 tiles; the remainder 33..63 in one more BMT=64 tile, 1..32 in one
// BMT=32 tile (the light kernels keep the experts of 16 rows or fewer unless they are switched off).
//
// Arithmetic.  FP16 weights (Q1_0: +-d; IQ1_S: dl * code) times FP16 activations, FP32 accumulation: the operands are
// the ones set_tc_kernel multiplies, so the results agree with it to the rounding of another summation order (not bit
// for bit).  The epilogue does what the other tiles do: the clamped SwiGLU in FP32 stored as FP16 (gate / up), or the
// plain FP32 sums (down), through a conflict-free staging in the weights' shared memory (row * (BMT + 1) + entry).
#pragma once

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)

constexpr int kPfLdH = 132;      // halves a shared row
constexpr int kPfStage = 128;    // k values a stage
constexpr int kPfThreads = 128;  // a CTA

template <int T>
__host__ __device__ constexpr bool pf70_type() {
    return T == kQ1_0 || T == kIQ1_S;
}

// The sm_80 tiles' FP16 decoders (ds4_iq.cu's mma_deq8_q10_h2 / mma_iq1_palette_dl / mma_apply_sel2 are compiled for
// __CUDA_ARCH__ >= 800 only): Q1_0's 8 sign bits -> 8 halves of +-d; IQ1_S's sub-block scale and delta sign -> the
// palette of the grid's codes, picked by g_mma_iq1_sel (ds4_iq.cu's table, filled by ensure_mma_iq1_sel).
__device__ __forceinline__ uint4 pf70_deq8_q10_h2(uint32_t d2, uint32_t bits8) {
    const uint32_t s = ~bits8;
    uint4 v;
    v.x = d2 ^ (((s & 3u) * 0x40008000u) & 0x80008000u);
    v.y = d2 ^ ((((s >> 2) & 3u) * 0x40008000u) & 0x80008000u);
    v.z = d2 ^ ((((s >> 4) & 3u) * 0x40008000u) & 0x80008000u);
    v.w = d2 ^ ((((s >> 6) & 3u) * 0x40008000u) & 0x80008000u);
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

// Q1_0's 8 sign bits -> the sign bits of 8 halves (16 bytes an entry): the decode is a load and 4 XORs a byte of signs
// instead of the mask arithmetic (21 operations a byte).
__device__ uint4 g_pf70_q10_sel[256];
__global__ void init_pf70_q10_sel_kernel() {
    for (int i = (int) threadIdx.x; i < 256; i += (int) blockDim.x) {
        const uint32_t s = ~(uint32_t) i;
        uint4 v;
        v.x = ((s & 3u) * 0x40008000u) & 0x80008000u;
        v.y = (((s >> 2) & 3u) * 0x40008000u) & 0x80008000u;
        v.z = (((s >> 4) & 3u) * 0x40008000u) & 0x80008000u;
        v.w = (((s >> 6) & 3u) * 0x40008000u) & 0x80008000u;
        g_pf70_q10_sel[i] = v;
    }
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

template <int T, bool GATE_UP, int BMT>
__global__ void __launch_bounds__(kPfThreads, BMT == 64 ? 2 : 3) set_v70_kernel(const SetArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    static_assert(BMT == 64 || BMT == 32, "BMT");
    constexpr int LDH = kPfLdH;
    constexpr bool kWide = (BMT == 64);   // the warp's tile: 32 rows x 32 entries, or 32 rows x 16 entries
    constexpr int FS = BMT + 1;           // the epilogue's staging: 64 rows x FS floats (16.6 KB / 8.4 KB)
    constexpr int kAh = BMT;              // halves of an entry's stage a thread loads (64 / 32)
    constexpr int kAt = kPfThreads / BMT; // threads an entry (2 / 4)
    extern __shared__ __align__(128) unsigned char dsmem[];
    __half* const s_w = reinterpret_cast<__half*>(dsmem);   // [64][LDH]
    __half* const s_a = s_w + 64 * LDH;                     // [BMT][LDH]

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int e = (int) blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int tot = hi - lo;
    if (tot <= a.skip_le || (a.skip_ge > 0 && tot >= a.skip_ge)) return;   // (uniform: the light kernels' / the caller's GEMMs' experts)
    int n64 = tot & ~63, rem = tot - n64;
    if (rem > 32) {
        n64 += 64;
        rem = 0;
    }
    int r0, nr;
    if constexpr (BMT == 64) {
        if (n64 <= 0) return;
        r0 = lo + (int) blockIdx.x * 64;
        if (r0 >= lo + n64) return;
        nr = min(64, lo + n64 - r0);
    } else {
        if (rem <= 0) return;
        r0 = lo + n64;
        nr = rem;
    }

    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const int ns = K / kPfStage;
    const size_t rb = row_bytes_t<T>(K);
    const uint8_t* const blob = a.wbase + (size_t) e * a.stride;
    const int c0 = (int) blockIdx.y * (GATE_UP ? 32 : 64);

    // the weight row a thread decodes (2 threads a row: the sub-blocks th and th + 2 of the stage)
    const int tr = tid >> 1, th = tid & 1;
    const uint8_t* row_w;
    if constexpr (GATE_UP) row_w = blob + a.tr[tr >> 5] + (size_t) (c0 + (tr & 31)) * rb;
    else row_w = blob + a.tr[2] + (size_t) (c0 + tr) * rb;

    // the activations: an entry's 128 halves a stage, kAt threads an entry
    const int ea = tid / kAt, hf = tid % kAt;
    const int sr = ea < nr ? (GATE_UP ? a.idx[r0 + ea] : (r0 + ea)) : -1;
    const uint16_t* const x16 = GATE_UP ? a.xf16 : a.xh;

    // the raw bytes of the next stage, read while the current one multiplies
    uint32_t w_d = 0, w_a = 0, w_b = 0, w_c = 0, w_e = 0;
    auto load_w = [&](int st) {
        if constexpr (T == kQ1_0) {   // a block of 128 values a stage: fp16 d, 16 bytes of signs (4 a sub-block)
            const uint8_t* b = row_w + (size_t) st * 18;
            w_d = *(const uint16_t*) b;
            w_a = ld2(b + 2 + 4 * th);
            w_b = ld2(b + 2 + 4 * (th + 2));
        } else {   // IQ1_S: 256 values a block, a stage is half of one: d, qs[32], qh[8] u16
            const uint8_t* b = row_w + (size_t) (st >> 1) * 50;
            w_d = *(const uint16_t*) b;
            const int ib0 = 4 * (st & 1) + th, ib1 = ib0 + 2;
            w_a = ld2(b + 2 + 4 * ib0);
            w_b = ld2(b + 2 + 4 * ib1);
            w_c = *(const uint16_t*) (b + 34 + 2 * ib0);
            w_e = *(const uint16_t*) (b + 34 + 2 * ib1);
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
            for (int s = 0; s < 2; ++s) {
                const uint32_t bits = s == 0 ? w_a : w_b;
                uint2* dst = reinterpret_cast<uint2*>(s_w + tr * LDH + 32 * (th + 2 * s));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 m = __ldg(&g_pf70_q10_sel[(bits >> (8 * j)) & 0xffu]);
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
            for (int s = 0; s < 2; ++s) {
                const uint32_t qs = s == 0 ? w_a : w_b, qh = s == 0 ? w_c : w_e;
                const float dl = df * (float) (2 * (int) ((qh >> 12) & 7u) + 1) * 0.125f;
                uint32_t h01, h22;
                pf70_iq1_palette_dl(dl, (qh & 0x8000u) != 0, h01, h22);
                uint2* dst = reinterpret_cast<uint2*>(s_w + tr * LDH + 32 * (th + 2 * s));
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = ((qs >> (8 * l)) & 0xffu) | (((qh >> (3 * l)) & 7u) << 8);
                    const uint4 v = pf70_apply_sel2(h01, h22, __ldg(&g_mma_iq1_sel[idx]));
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
    const int wr0 = 32 * (warp >> 1), wc0 = (kWide ? 32 : 16) * (warp & 1);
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

    load_w(0);
    load_a(0);
    store_w();
    store_a();
    __syncthreads();
    for (int st = 0; st < ns; ++st) {
        if (st + 1 < ns) {
            load_w(st + 1);
            load_a(st + 1);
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
        for (int j = 0; j < 16; ++j) {
            const int el = 16 * warp + j;
            if (el >= nr) break;   // (uniform)
            const float gv = F[lane * FS + el], uv = F[(32 + lane) * FS + el];
            a.h[(size_t) (r0 + el) * a.ldo + (size_t) c0 + lane] = __half_as_ushort(__float2half_rn(swiglu(gv, uv, a.limit)));
        }
    } else {   // y[entry][feature] = the sum (F32)
        for (int j = 0; j < 16; ++j) {
            const int el = 16 * warp + j;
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

// The set's tiles: BMT=64 for the experts' rows in whole 64s, BMT=32 for the 1..32-row remainder (and the experts of 17..32
// rows).  Both grids cover every expert; a block whose tile the partition left out returns at once.
template <int T, bool GU>
void pf70_launch(const SetArgs& a, cudaStream_t s) {
    if constexpr (pf70_type<T>()) {   // (launch_set is instantiated for every type)
    if constexpr (T == kIQ1_S) ensure_mma_iq1_sel(s);
    if constexpr (T == kQ1_0) ensure_pf70_q10_sel(s);
    const unsigned ny = (unsigned) ((GU ? a.n_ff : a.n_embd) / (GU ? 32 : 64));
    const unsigned nz = (unsigned) a.n_exp;
    constexpr size_t sm64 = (size_t) (64 + 64) * kPfLdH * sizeof(__half);   // 33.0 KB: 2 blocks a 96 KB SM
    constexpr size_t sm32 = (size_t) (64 + 32) * kPfLdH * sizeof(__half);   // 24.8 KB: 3 blocks
    if (a.max_rows > 32) {
        configure_mma_smem<set_v70_kernel<T, GU, 64>, true>(sm64);
        strata_ds4_launch(set_v70_kernel<T, GU, 64>, dim3((unsigned) ((a.max_rows + 63) / 64), ny, nz), kPfThreads, sm64, s, a);
    }
    if (a.max_rows > a.skip_le) {
        configure_mma_smem<set_v70_kernel<T, GU, 32>, true>(sm32);
        strata_ds4_launch(set_v70_kernel<T, GU, 32>, dim3(1u, ny, nz), kPfThreads, sm32, s, a);
    }
    }
}

#endif
