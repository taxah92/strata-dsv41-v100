// engine/tests/dsv41/ds4_q10_cuda_test.cu
// Cleanroom CUDA GPU unit test for strata-dsv41:
//   1. Q1_0 (qt=41) CUDA dequant_rows (F16 + BF16), f16_rows, mv (dense GEMV), gate_up, down vs FP64 ref
//   2. CUDA engram_dequant & engram_dequant_tok for all 3 formats: BF16 (fmt=4), Q8_0 (fmt=5), IQ4_NL (fmt=2)

#include "ds4_gguf.cuh"
#include "ds4_iq.cuh"
#include "ds4_kernels.cuh"
#include "ds4_attn_v70.cuh"
#include "ds4_q10_cpu.hpp"
#include "strata/dsv41/moe_win.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg, ...)                                                                        \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__);      \
            ++g_failures;                                                                            \
        }                                                                                            \
    } while (0)

#define CK(call)                                                                                     \
    do {                                                                                             \
        cudaError_t _e = (call);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA ERROR [%s:%d]: %s\n", __FILE__, __LINE__,                     \
                         cudaGetErrorString(_e));                                                    \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

double ref_q10_elem(const uint8_t* blk, int j) {
    uint16_t dh;
    std::memcpy(&dh, blk, 2);
    const double d = (double) strata::kernels::f32_from_f16(dh);
    return ((blk[2 + (j >> 3)] >> (j & 7)) & 1) ? d : -d;
}

double ref_bf16_to_f64(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return (double) f;
}

void test_cuda_q10() {
    namespace iq = strata::ds4::gguf::iq;
    namespace gg = strata::ds4::gguf;

    CHECK(iq::supported(iq::kQ1_0), "iq::supported(Q1_0) must be true");
    CHECK(iq::f16_rows_ok(iq::kQ1_0), "iq::f16_rows_ok(Q1_0) must be true");
    CHECK(iq::block_values(iq::kQ1_0) == 128, "Q1_0 block_values must be 128");
    CHECK(iq::block_bytes(iq::kQ1_0) == 18, "Q1_0 block_bytes must be 18");
    CHECK(std::strcmp(iq::name(iq::kQ1_0), "Q1_0") == 0, "Q1_0 name mismatch");

    constexpr int D = 512;
    constexpr int FF = 256;
    constexpr int T = 4;
    const size_t gu_rb = (size_t) (D / 128) * 18;
    const size_t d_rb = (size_t) (FF / 128) * 18;

    std::mt19937 rng(777);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    auto make_q10 = [&](int rows, int cols) {
        std::vector<uint8_t> m((size_t) rows * (size_t) (cols / 128) * 18);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < cols / 128; ++b) {
                uint8_t* p = m.data() + ((size_t) r * (cols / 128) + b) * 18;
                const uint16_t dh = strata::kernels::f16_from_f32(fdist(rng) * 0.25f);
                std::memcpy(p, &dh, 2);
                for (int i = 0; i < 16; ++i) p[2 + i] = (uint8_t) bdist(rng);
            }
        return m;
    };

    const auto h_w1 = make_q10(FF, D);
    const auto h_w3 = make_q10(FF, D);
    const auto h_w2 = make_q10(D, FF);

    // Pack one expert blob: [w1 | w3 | w2] at 256-byte aligned offsets
    const size_t off_w1 = 0;
    const size_t off_w3 = (h_w1.size() + 255u) & ~255u;
    const size_t off_w2 = (off_w3 + h_w3.size() + 255u) & ~255u;
    const size_t blob_bytes = off_w2 + h_w2.size();
    std::vector<uint8_t> h_blob(blob_bytes, 0);
    std::memcpy(h_blob.data() + off_w1, h_w1.data(), h_w1.size());
    std::memcpy(h_blob.data() + off_w3, h_w3.data(), h_w3.size());
    std::memcpy(h_blob.data() + off_w2, h_w2.data(), h_w2.size());

    std::vector<float> h_x((size_t) T * D);
    for (float& v : h_x) v = fdist(rng);

    uint8_t* d_blob = nullptr;
    float *d_x = nullptr, *d_hid = nullptr, *d_y = nullptr, *d_mv = nullptr;
    uint16_t *d_deq16 = nullptr, *d_f16 = nullptr;
    int8_t *d_xq = nullptr, *d_hq = nullptr;
    float *d_xd = nullptr, *d_hd = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int *d_grp_start = nullptr, *d_grp_ent = nullptr, *d_n_groups = nullptr;

    CK(cudaMalloc(&d_blob, blob_bytes));
    CK(cudaMalloc(&d_x, h_x.size() * 4));
    CK(cudaMalloc(&d_deq16, (size_t) FF * D * 2));
    CK(cudaMalloc(&d_f16, (size_t) FF * D * 2));
    CK(cudaMalloc(&d_hid, (size_t) T * FF * 4));
    CK(cudaMalloc(&d_y, (size_t) T * D * 4));
    CK(cudaMalloc(&d_mv, (size_t) T * FF * 4));
    CK(cudaMalloc(&d_xq, (size_t) T * D));
    CK(cudaMalloc(&d_xd, (size_t) T * (D / 32) * 4));
    CK(cudaMalloc(&d_hq, (size_t) T * FF));
    CK(cudaMalloc(&d_hd, (size_t) T * (FF / 32) * 4));
    CK(cudaMalloc(&d_grp_ptr, sizeof(unsigned long long)));
    CK(cudaMalloc(&d_grp_start, 2 * sizeof(int)));
    CK(cudaMalloc(&d_grp_ent, T * sizeof(int)));
    CK(cudaMalloc(&d_n_groups, sizeof(int)));

    CK(cudaMemcpy(d_blob, h_blob.data(), blob_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    const uint8_t* d_w1 = d_blob + off_w1;

    // 1. dequant_rows (F16)
    CHECK(iq::dequant_rows(iq::kQ1_0, d_w1, gu_rb, D, FF, d_deq16, /*bf16=*/false, 0),
          "iq::dequant_rows(Q1_0, F16) returned false");
    std::vector<uint16_t> h_deq16((size_t) FF * D);
    CK(cudaMemcpy(h_deq16.data(), d_deq16, h_deq16.size() * 2, cudaMemcpyDeviceToHost));
    double deq_err = 0.0;
    for (int r = 0; r < FF; ++r)
        for (int c = 0; c < D; ++c) {
            const double ref = ref_q10_elem(h_w1.data() + (size_t) r * gu_rb + (size_t) (c / 128) * 18, c & 127);
            deq_err = std::max(deq_err, std::abs((double) strata::kernels::f32_from_f16(h_deq16[(size_t) r * D + c]) - ref));
        }
    CHECK(deq_err == 0.0, "CUDA Q1_0 dequant_rows(F16) max_err=%g", deq_err);

    // 2. f16_rows
    CHECK(iq::f16_rows(iq::kQ1_0, d_w1, D, FF, d_f16, D, 0), "iq::f16_rows(Q1_0) returned false");
    std::vector<uint16_t> h_f16((size_t) FF * D);
    CK(cudaMemcpy(h_f16.data(), d_f16, h_f16.size() * 2, cudaMemcpyDeviceToHost));
    double f16_err = 0.0;
    for (int r = 0; r < FF; ++r)
        for (int c = 0; c < D; ++c) {
            const double ref = ref_q10_elem(h_w1.data() + (size_t) r * gu_rb + (size_t) (c / 128) * 18, c & 127);
            f16_err = std::max(f16_err, std::abs((double) strata::kernels::f32_from_f16(h_f16[(size_t) r * D + c]) - ref));
        }
    CHECK(f16_err == 0.0, "CUDA Q1_0 f16_rows max_err=%g", f16_err);

    // 3. Quantize activations with act_q8k and verify mv + gate_up + down against FP64 ref
    gg::act_q8k(d_x, T, D, d_xq, d_xd, 0);

    // 3a. iq::mv
    iq::MvJob job;
    job.w = d_w1;
    job.ld = gu_rb;
    job.type = iq::kQ1_0;
    job.k = D;
    job.n = FF;
    job.ncol = T;
    job.xq = d_xq;
    job.xd = d_xd;
    job.y = d_mv;
    job.ycs = FF;
    CHECK(iq::mv(&job, 1, 0), "iq::mv(Q1_0) returned false");

    // 3b. iq::gate_up + iq::down (1 group with T entries: entry e = (t << 3) | 0)
    const unsigned long long h_gptr = reinterpret_cast<unsigned long long>(d_blob);
    const int h_gstart[2] = {0, T};
    int h_gent[T];
    for (int t = 0; t < T; ++t) h_gent[t] = t << 3;
    const int h_ngrp = 1;
    CK(cudaMemcpy(d_grp_ptr, &h_gptr, sizeof(h_gptr), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_grp_start, h_gstart, sizeof(h_gstart), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_grp_ent, h_gent, sizeof(h_gent), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_n_groups, &h_ngrp, sizeof(h_ngrp), cudaMemcpyHostToDevice));

    iq::Args a;
    a.grp_ptr = d_grp_ptr;
    a.grp_start = d_grp_start;
    a.grp_ent = d_grp_ent;
    a.n_groups = d_n_groups;
    a.tr[0] = off_w1;
    a.tr[1] = off_w3;
    a.tr[2] = off_w2;
    a.n_embd = D;
    a.n_ff = FF;
    a.limit = 10.0f;
    a.xq = d_xq;
    a.xd = d_xd;
    a.hq = d_hq;
    a.hd = d_hd;
    a.h = d_hid;
    a.part = d_y;
    a.tg = iq::kQ1_0;
    a.td = iq::kQ1_0;

    // Wait: gate_up writes h[e] indexed by entry e (where e = t << 3), so allocate T*8 slots!
    // Use compact entry ids: token t -> entry e = t << 3 means h/part/hq/hd must have T*8 entries.
    // Reallocate d_hid, d_y, d_hq, d_hd for T*8 entries so e = t << 3 is in-bounds!
    cudaFree(d_hid); cudaFree(d_y); cudaFree(d_hq); cudaFree(d_hd);
    const int E_SLOTS = T * 8;
    CK(cudaMalloc(&d_hid, (size_t) E_SLOTS * FF * 4));
    CK(cudaMalloc(&d_y, (size_t) E_SLOTS * D * 4));
    CK(cudaMalloc(&d_hq, (size_t) E_SLOTS * FF));
    CK(cudaMalloc(&d_hd, (size_t) E_SLOTS * (FF / 32) * 4));
    CK(cudaMemset(d_hid, 0, (size_t) E_SLOTS * FF * 4));
    CK(cudaMemset(d_y, 0, (size_t) E_SLOTS * D * 4));
    a.hq = d_hq;
    a.hd = d_hd;
    a.h = d_hid;
    a.part = d_y;

    CHECK(iq::gate_up(a, 1, T, 0), "iq::gate_up(Q1_0) returned false");
    gg::act_q8k(d_hid, E_SLOTS, FF, d_hq, d_hd, 0);
    CHECK(iq::down(a, 1, T, 0), "iq::down(Q1_0) returned false");

    std::vector<float> h_mv((size_t) T * FF);
    std::vector<float> h_hid((size_t) E_SLOTS * FF), h_y((size_t) E_SLOTS * D);
    std::vector<int8_t> h_xq((size_t) T * D), h_hq((size_t) E_SLOTS * FF);
    std::vector<float> h_xd((size_t) T * (D / 32)), h_hd((size_t) E_SLOTS * (FF / 32));
    CK(cudaMemcpy(h_mv.data(), d_mv, h_mv.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_hid.data(), d_hid, h_hid.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_xd.data(), d_xd, h_xd.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_hq.data(), d_hq, h_hq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_hd.data(), d_hd, h_hd.size() * 4, cudaMemcpyDeviceToHost));

    auto ref_dot_q8 = [](const uint8_t* w, const int8_t* q, const float* d, int K) {
        double acc = 0.0;
        for (int b = 0; b < K / 128; ++b) {
            const uint8_t* wb = w + (size_t) b * 18;
            uint16_t dh;
            std::memcpy(&dh, wb, 2);
            const double dw = (double) strata::kernels::f32_from_f16(dh);
            for (int sb = 0; sb < 4; ++sb) {
                int64_t isum = 0;
                for (int j = 0; j < 32; ++j) {
                    const int idx = sb * 32 + j;
                    const int bit = (wb[2 + (idx >> 3)] >> (idx & 7)) & 1;
                    isum += bit ? (int64_t) q[b * 128 + idx] : -(int64_t) q[b * 128 + idx];
                }
                acc += dw * (double) d[b * 4 + sb] * (double) isum;
            }
        }
        return acc;
    };

    double mv_err = 0.0, gu_err = 0.0, dn_err = 0.0;
    for (int t = 0; t < T; ++t) {
        const int e = t << 3;
        for (int r = 0; r < FF; ++r) {
            const double g = ref_dot_q8(h_w1.data() + (size_t) r * gu_rb, h_xq.data() + (size_t) t * D,
                                        h_xd.data() + (size_t) t * (D / 32), D);
            const double u = ref_dot_q8(h_w3.data() + (size_t) r * gu_rb, h_xq.data() + (size_t) t * D,
                                        h_xd.data() + (size_t) t * (D / 32), D);
            mv_err = std::max(mv_err, std::abs((double) h_mv[(size_t) t * FF + r] - g));
            const double ggv = std::min(g, (double) a.limit);
            const double uuv = std::max(-(double) a.limit, std::min((double) a.limit, u));
            const double ref = (ggv / (1.0 + std::exp(-ggv))) * uuv;
            gu_err = std::max(gu_err, std::abs((double) h_hid[(size_t) e * FF + r] - ref));
        }
        for (int r = 0; r < D; ++r) {
            const double ref = ref_dot_q8(h_w2.data() + (size_t) r * d_rb, h_hq.data() + (size_t) e * FF,
                                          h_hd.data() + (size_t) e * (FF / 32), FF);
            dn_err = std::max(dn_err, std::abs((double) h_y[(size_t) e * D + r] - ref));
        }
    }
    CHECK(mv_err < 1e-4, "CUDA Q1_0 mv max_err=%g", mv_err);
    CHECK(gu_err < 1e-4, "CUDA Q1_0 gate_up max_err=%g", gu_err);
    CHECK(dn_err < 1e-4, "CUDA Q1_0 down max_err=%g", dn_err);
    std::printf("  [GPU Q1_0] deq=%.1e f16=%.1e mv=%.3e gate_up=%.3e down=%.3e PASS\n",
                deq_err, f16_err, mv_err, gu_err, dn_err);

    // 5. Prompt-set Q1_0 (set_gate_up + set_down with 32 rows: exercises HIP WMMA hipk::set_kernel_r<kQ1_0> on gfx11/12 & CUDA TC/scalar)
    {
        constexpr int R = 32;
        std::vector<float> h_xf((size_t) R * D);
        std::vector<uint16_t> h_xf16((size_t) R * D);
        std::vector<int> h_idx(R);
        for (int r = 0; r < R; ++r) {
            h_idx[r] = r;
            for (int c = 0; c < D; ++c) {
                const float v = fdist(rng);
                h_xf[(size_t) r * D + c] = v;
                h_xf16[(size_t) r * D + c] = strata::kernels::f16_from_f32(v);
            }
        }
        const int h_bounds[2] = {0, R};
        int *d_b = nullptr, *d_ix = nullptr;
        float *d_xf = nullptr, *d_sy = nullptr;
        uint16_t *d_xf16 = nullptr, *d_h16 = nullptr;
        CK(cudaMalloc(&d_b, sizeof(h_bounds)));
        CK(cudaMalloc(&d_ix, (size_t) R * sizeof(int)));
        CK(cudaMalloc(&d_xf, (size_t) R * D * sizeof(float)));
        CK(cudaMalloc(&d_xf16, (size_t) R * D * sizeof(uint16_t)));
        CK(cudaMalloc(&d_h16, (size_t) R * FF * sizeof(uint16_t)));
        CK(cudaMalloc(&d_sy, (size_t) R * D * sizeof(float)));
        CK(cudaMemcpy(d_b, h_bounds, sizeof(h_bounds), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ix, h_idx.data(), (size_t) R * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xf, h_xf.data(), (size_t) R * D * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xf16, h_xf16.data(), (size_t) R * D * sizeof(uint16_t), cudaMemcpyHostToDevice));

        iq::SetArgs sa{};
        sa.wbase = d_blob;
        sa.stride = blob_bytes;
        sa.tr[0] = off_w1;
        sa.tr[1] = off_w3;
        sa.tr[2] = off_w2;
        sa.bounds = d_b;
        sa.row0 = 0;
        sa.max_rows = R;
        sa.n_exp = 1;
        sa.n_embd = D;
        sa.n_ff = FF;
        sa.limit = 0.0f;
        sa.xf = d_xf;
        sa.xf16 = d_xf16;
        sa.idx = d_ix;
        sa.ldx = D;
        sa.h = d_h16;
        sa.ldo = FF;
        sa.tg = iq::kQ1_0;
        sa.td = iq::kQ1_0;

        const long long launches_before = iq::hipk_launches();
        CHECK(iq::set_gate_up(sa, nullptr), "iq::set_gate_up(Q1_0, 32 rows) failed");
        sa.xh = d_h16;
        sa.ldx = FF;
        sa.y = d_sy;
        sa.ldo = D;
        CHECK(iq::set_down(sa, nullptr), "iq::set_down(Q1_0, 32 rows) failed");
        CK(cudaDeviceSynchronize());
        const long long launches_after = iq::hipk_launches();

        std::vector<uint16_t> h_h16((size_t) R * FF);
        std::vector<float> h_sy((size_t) R * D);
        CK(cudaMemcpy(h_h16.data(), d_h16, (size_t) R * FF * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_sy.data(), d_sy, (size_t) R * D * sizeof(float), cudaMemcpyDeviceToHost));

        double max_h_err = 0.0, max_y_err = 0.0;
        std::vector<double> ref_h((size_t) R * FF);
        for (int r = 0; r < R; ++r) {
            for (int o = 0; o < FF; ++o) {
                double gv = 0.0, uv = 0.0;
                const uint8_t* gr = h_w1.data() + (size_t) o * gu_rb;
                const uint8_t* ur = h_w3.data() + (size_t) o * gu_rb;
                for (int c = 0; c < D; ++c) {
                    const double xv = (double) strata::kernels::f32_from_f16(h_xf16[(size_t) r * D + c]);
                    gv += xv * ref_q10_elem(gr + (size_t) (c / 128) * 18, c & 127);
                    uv += xv * ref_q10_elem(ur + (size_t) (c / 128) * 18, c & 127);
                }
                const double hv = (gv / (1.0 + std::exp(-gv))) * uv;
                const float h_got = strata::kernels::f32_from_f16(h_h16[(size_t) r * FF + o]);
                ref_h[(size_t) r * FF + o] = (double) strata::kernels::f32_from_f16(strata::kernels::f16_from_f32((float) hv));
                max_h_err = std::max(max_h_err, std::abs((double) h_got - hv));
            }
            for (int o = 0; o < D; ++o) {
                double dv = 0.0;
                const uint8_t* dr = h_w2.data() + (size_t) o * d_rb;
                for (int c = 0; c < FF; ++c) {
                    dv += ref_h[(size_t) r * FF + c] * ref_q10_elem(dr + (size_t) (c / 128) * 18, c & 127);
                }
                max_y_err = std::max(max_y_err, std::abs((double) h_sy[(size_t) r * D + o] - dv));
            }
        }
        CHECK(max_h_err < 1.5e-2, "GPU Q1_0 set_gate_up max_err=%g", max_h_err);
        CHECK(max_y_err < 2.5e-2, "GPU Q1_0 set_down max_err=%g", max_y_err);
        std::printf("  [GPU Q1_0 set_gate_up+set_down (32 rows, hipk_delta=%lld)] h_err=%.3e y_err=%.3e PASS\n",
                    (long long) (launches_after - launches_before), max_h_err, max_y_err);
        cudaFree(d_b);
        cudaFree(d_ix);
        cudaFree(d_xf);
        cudaFree(d_xf16);
        cudaFree(d_h16);
        cudaFree(d_sy);
    }

    cudaFree(d_blob); cudaFree(d_x); cudaFree(d_deq16); cudaFree(d_f16);
    cudaFree(d_hid); cudaFree(d_y); cudaFree(d_mv);
    cudaFree(d_xq); cudaFree(d_xd); cudaFree(d_hq); cudaFree(d_hd);
    cudaFree(d_grp_ptr); cudaFree(d_grp_start); cudaFree(d_grp_ent); cudaFree(d_n_groups);
}

void test_cuda_engram_3formats() {
    using namespace strata::ds4;
    constexpr int T = 3;
    constexpr int cols = 4;
    constexpr int hd = 256;
    constexpr size_t row_stride = 512;  // max(256, BF16=512, Q8_0=272)
    constexpr size_t per_tok = (size_t) cols * (row_stride + hd / 32);

    std::mt19937 rng(999);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);

    uint8_t* d_rows = nullptr;
    float* d_out = nullptr;
    CK(cudaMalloc(&d_rows, (size_t) T * per_tok));
    CK(cudaMalloc(&d_out, (size_t) T * cols * hd * 4));

    // Format 4: BF16 (1214 safetensors)
    {
        std::vector<uint8_t> h_tok((size_t) T * per_tok, 0);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride);
                for (int e = 0; e < hd; ++e) {
                    const float f = fdist(rng);
                    uint32_t u;
                    std::memcpy(&u, &f, 4);
                    dst[e] = (uint16_t) (u >> 16);
                }
            }
        CK(cudaMemcpy(d_rows, h_tok.data(), h_tok.size(), cudaMemcpyHostToDevice));
        engram_dequant_tok(d_rows, per_tok, cols, T, hd, d_out, 0, 4, row_stride);
        std::vector<float> h_out((size_t) T * cols * hd);
        CK(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0.0;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride);
                for (int e = 0; e < hd; ++e)
                    err = std::max(err, std::abs((double) h_out[((size_t) t * cols + c) * hd + e] - ref_bf16_to_f64(src[e])));
            }
        CHECK(err == 0.0, "CUDA Engram BF16 (fmt=4) max_err=%g", err);
        std::printf("  [CUDA Engram fmt=4 BF16] max_err=%.1e PASS\n", err);
    }

    // Format 5: Q8_0 GGUF
    {
        std::vector<uint8_t> h_tok((size_t) T * per_tok, 0);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                uint8_t* dst = h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride;
                for (int b = 0; b < hd / 32; ++b) {
                    uint8_t* blk = dst + (size_t) b * 34;
                    const uint16_t dh = strata::kernels::f16_from_f32(fdist(rng) * 0.1f);
                    std::memcpy(blk, &dh, 2);
                    for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t) bdist(rng);
                }
            }
        CK(cudaMemcpy(d_rows, h_tok.data(), h_tok.size(), cudaMemcpyHostToDevice));
        engram_dequant_tok(d_rows, per_tok, cols, T, hd, d_out, 0, 5, row_stride);
        std::vector<float> h_out((size_t) T * cols * hd);
        CK(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0.0;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                const uint8_t* src = h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride;
                for (int e = 0; e < hd; ++e) {
                    const uint8_t* blk = src + (size_t) (e / 32) * 34;
                    uint16_t dh;
                    std::memcpy(&dh, blk, 2);
                    const double ref = (double) strata::kernels::f32_from_f16(dh) * (double) (int8_t) blk[2 + (e & 31)];
                    err = std::max(err, std::abs((double) h_out[((size_t) t * cols + c) * hd + e] - ref));
                }
            }
        CHECK(err < 1e-6, "CUDA Engram Q8_0 (fmt=5) max_err=%g", err);
        std::printf("  [CUDA Engram fmt=5 Q8_0] max_err=%.3e PASS\n", err);
    }

    // Format 2: IQ4_NL GGUF with padded row_stride=512
    {
        static constexpr int8_t kIq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        std::vector<uint8_t> h_tok((size_t) T * per_tok, 0);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                uint8_t* dst = h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride;
                for (int b = 0; b < hd / 32; ++b) {
                    uint8_t* blk = dst + (size_t) b * 18;
                    const uint16_t dh = strata::kernels::f16_from_f32(fdist(rng) * 0.1f);
                    std::memcpy(blk, &dh, 2);
                    for (int j = 0; j < 16; ++j) blk[2 + j] = (uint8_t) bdist(rng);
                }
            }
        CK(cudaMemcpy(d_rows, h_tok.data(), h_tok.size(), cudaMemcpyHostToDevice));
        engram_dequant_tok(d_rows, per_tok, cols, T, hd, d_out, 0, 2, row_stride);
        std::vector<float> h_out((size_t) T * cols * hd);
        CK(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0.0;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                const uint8_t* src = h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride;
                for (int e = 0; e < hd; ++e) {
                    const uint8_t* blk = src + (size_t) (e / 32) * 18;
                    uint16_t dh;
                    std::memcpy(&dh, blk, 2);
                    const int j = e & 31;
                    const uint8_t q = blk[2 + (j & 15)];
                    const int nib = (j < 16) ? (q & 0x0f) : (q >> 4);
                    const double ref = (double) strata::kernels::f32_from_f16(dh) * (double) kIq4[nib];
                    err = std::max(err, std::abs((double) h_out[((size_t) t * cols + c) * hd + e] - ref));
                }
            }
        CHECK(err < 1e-6, "CUDA Engram IQ4_NL (fmt=2) max_err=%g", err);
        std::printf("  [CUDA Engram fmt=2 IQ4_NL] max_err=%.3e PASS\n", err);
    }

    cudaFree(d_rows);
    cudaFree(d_out);
}

void test_cuda_q5k_and_wmma() {
    namespace iq = strata::ds4::gguf::iq;
    namespace gg = strata::ds4::gguf;

    std::mt19937 rng(4242);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    // 1. Q5_K dequant_rows (k=1280 like wq_b, non-multiple of 1024!) + mv (NC=1 vs NC=6 bit-exact!)
    constexpr int K = 1280;
    constexpr int N = 131;  // non-multiple of 32 to test edge warps
    constexpr int T = 6;
    const size_t rb = (size_t) (K / 256) * 176;
    const size_t ld = (rb + 15u) & ~15u;  // 16-byte aligned (880 is already 16-byte aligned!)

    std::vector<uint8_t> h_w((size_t) N * ld, 0);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < K / 256; ++b) {
            uint8_t* p = h_w.data() + (size_t) r * ld + (size_t) b * 176;
            const uint16_t d = strata::kernels::f16_from_f32(fdist(rng) * 0.05f);
            const uint16_t dm = strata::kernels::f16_from_f32(std::abs(fdist(rng)) * 0.02f);
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dm, 2);
            for (int i = 4; i < 176; ++i) p[i] = (uint8_t) bdist(rng);
        }
    }
    auto ref_q5k_val = [](const uint8_t* blk, int idx) -> float {
        const int ib = idx >> 5;
        const int j = idx & 31;
        uint16_t d16, dm16;
        std::memcpy(&d16, blk, 2);
        std::memcpy(&dm16, blk + 2, 2);
        const float d = strata::kernels::f32_from_f16(d16);
        const float dm = strata::kernels::f32_from_f16(dm16);
        const uint8_t* scb = blk + 4;
        int sc, m;
        if (ib < 4) {
            sc = scb[ib] & 63;
            m = scb[ib + 4] & 63;
        } else {
            sc = (scb[ib + 4] & 15) | ((scb[ib - 4] >> 6) << 4);
            m = (scb[ib + 4] >> 4) | ((scb[ib] >> 6) << 4);
        }
        const uint8_t* qs = blk + 48 + 32 * (ib >> 1);
        const uint8_t* qh = blk + 16;
        const int q = ((qs[j] >> (4 * (ib & 1))) & 15) | (((qh[j] >> ib) & 1) << 4);
        return (d * (float) sc) * (float) q - (dm * (float) m);
    };

    uint8_t* d_w = nullptr;
    uint16_t* d_dq = nullptr;
    float *d_x = nullptr, *d_y6 = nullptr, *d_y1 = nullptr;
    int8_t* d_xq = nullptr;
    float* d_xd = nullptr;
    CK(cudaMalloc(&d_w, h_w.size()));
    CK(cudaMalloc(&d_dq, (size_t) N * K * 2));
    CK(cudaMalloc(&d_x, (size_t) T * K * 4));
    CK(cudaMalloc(&d_xq, (size_t) T * K));
    CK(cudaMalloc(&d_xd, (size_t) T * (K / 32) * 4));
    CK(cudaMalloc(&d_y6, (size_t) T * N * 4));
    CK(cudaMalloc(&d_y1, (size_t) N * 4));

    CK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    std::vector<float> h_x((size_t) T * K);
    for (float& v : h_x) v = fdist(rng);
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    // Q5_K dequant_rows (F16)
    CHECK(iq::dequant_rows(iq::kQ5_K, d_w, ld, K, N, d_dq, false, 0), "iq::dequant_rows(Q5_K, F16) failed");
    std::vector<uint16_t> h_dq((size_t) N * K);
    CK(cudaMemcpy(h_dq.data(), d_dq, h_dq.size() * 2, cudaMemcpyDeviceToHost));
    double dq_err = 0.0;
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < K; ++c) {
            const float ref = ref_q5k_val(h_w.data() + (size_t) r * ld + (size_t) (c / 256) * 176, c & 255);
            const float ref16 = strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(ref));
            const float got = strata::kernels::f32_from_f16(h_dq[(size_t) r * K + c]);
            dq_err = std::max(dq_err, std::abs((double) got - (double) ref16));
        }
    CHECK(dq_err < 1e-4, "CUDA Q5_K dequant_rows(F16) max_err=%g", dq_err);

    // Q5_K mv: NC=6 vs FP64 ref AND NC=1 bit-exact match with col 0 of NC=6 (legacy dp4a path; TC path verified in test_q5k_v70_tc).
    iq::q5k_v70_force(0);
    gg::act_q8k(d_x, T, K, d_xq, d_xd, 0);
    iq::MvJob j6{};
    j6.w = d_w; j6.ld = ld; j6.type = iq::kQ5_K; j6.k = K; j6.n = N; j6.ncol = T;
    j6.xq = d_xq; j6.xd = d_xd; j6.y = d_y6; j6.ycs = N;
    CHECK(iq::mv(&j6, 1, 0), "iq::mv(Q5_K, NC=6) failed");
    iq::MvJob j1 = j6;
    j1.ncol = 1; j1.y = d_y1;
    CHECK(iq::mv(&j1, 1, 0), "iq::mv(Q5_K, NC=1) failed");

    std::vector<float> h_y6((size_t) T * N), h_y1(N);
    std::vector<int8_t> h_xq((size_t) T * K);
    std::vector<float> h_xd((size_t) T * (K / 32));
    CK(cudaMemcpy(h_y6.data(), d_y6, h_y6.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_y1.data(), d_y1, h_y1.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_xd.data(), d_xd, h_xd.size() * 4, cudaMemcpyDeviceToHost));

    double mv6_err = 0.0;
    int bit_diffs = 0;
    for (int r = 0; r < N; ++r) {
        if (std::memcmp(&h_y1[r], &h_y6[r], 4) != 0) ++bit_diffs;
        for (int t = 0; t < T; ++t) {
            double acc = 0.0;
            for (int c = 0; c < K; ++c) {
                const double wv = (double) ref_q5k_val(h_w.data() + (size_t) r * ld + (size_t) (c / 256) * 176, c & 255);
                const double xv = (double) h_xq[(size_t) t * K + c] * (double) h_xd[(size_t) t * (K / 32) + (c >> 5)];
                acc += wv * xv;
            }
            mv6_err = std::max(mv6_err, std::abs((double) h_y6[(size_t) t * N + r] - acc));
        }
    }
    CHECK(mv6_err < 1e-3, "CUDA Q5_K mv(NC=6) max_err=%g", mv6_err);
    CHECK(bit_diffs == 0, "CUDA Q5_K mv NC=1 vs NC=6 bit_diffs=%d", bit_diffs);
    iq::q5k_v70_force(-1);

    // 2. Cleanroom WMMA FP16->FP32 GEMM (sm_70+) or Pascal (sm_6x) safe rejection + f16_to_f32 check
#if !defined(STRATA_USE_HIP)
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    constexpr int GM = 100, GN = 192, GK = 256;
    std::vector<uint16_t> h_a((size_t) GM * GK), h_b((size_t) GN * GK);
    std::vector<float> h_c0((size_t) GM * GN), h_c((size_t) GM * GN);
    for (auto& v : h_a) v = strata::kernels::f16_from_f32(fdist(rng) * 0.5f);
    for (auto& v : h_b) v = strata::kernels::f16_from_f32(fdist(rng) * 0.5f);
    for (auto& v : h_c0) v = fdist(rng);

    uint16_t *d_a = nullptr, *d_b = nullptr;
    float* d_c = nullptr;
    CK(cudaMalloc(&d_a, h_a.size() * 2));
    CK(cudaMalloc(&d_b, h_b.size() * 2));
    CK(cudaMalloc(&d_c, h_c.size() * 4));
    CK(cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_b, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_c, h_c0.data(), h_c0.size() * 4, cudaMemcpyHostToDevice));

    if (cc_major >= 7) {
        CHECK(!iq::use_fp32_dense_gemm(), "sm_%d0+ should not default to Pascal FP32 dense GEMM", cc_major);
        CHECK(iq::gemm_f16_f32_wmma(d_b, GK, d_a, GK, d_c, GN, GM, GN, GK, 1.5f, 0), "gemm_f16_f32_wmma failed");
        CK(cudaMemcpy(h_c.data(), d_c, h_c.size() * 4, cudaMemcpyDeviceToHost));
        double gemm_err = 0.0;
        for (int r = 0; r < GM; ++r)
            for (int c = 0; c < GN; ++c) {
                double acc = 1.5 * (double) h_c0[(size_t) r * GN + c];
                for (int k = 0; k < GK; ++k)
                    acc += (double) strata::kernels::f32_from_f16(h_a[(size_t) r * GK + k]) *
                           (double) strata::kernels::f32_from_f16(h_b[(size_t) c * GK + k]);
                gemm_err = std::max(gemm_err, std::abs((double) h_c[(size_t) r * GN + c] - acc));
            }
        CHECK(gemm_err < 1e-3, "CUDA WMMA GEMM max_err=%g", gemm_err);
        std::printf("  [CUDA Q5_K + WMMA] dq=%.2e mv6=%.3e bit_diffs=%d wmma=%.3e PASS\n",
                    dq_err, mv6_err, bit_diffs, gemm_err);
    } else {
        CHECK(iq::use_fp32_dense_gemm(), "Pascal (sm_%dx) must default to FP32 dense GEMM", cc_major);
        CHECK(!iq::gemm_f16_f32_wmma(d_b, GK, d_a, GK, d_c, GN, GM, GN, GK, 1.5f, 0),
              "Pascal (sm_%dx) must reject WMMA GEMM cleanly", cc_major);
        float* d_af = nullptr;
        CK(cudaMalloc(&d_af, (size_t) GM * GK * sizeof(float)));
        iq::f16_to_f32(d_a, GK, d_af, GK, GM, GK, 0);
        std::vector<float> h_af((size_t) GM * GK);
        CK(cudaMemcpy(h_af.data(), d_af, h_af.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double f16_f32_err = 0.0;
        for (size_t i = 0; i < h_a.size(); ++i)
            f16_f32_err = std::max(f16_f32_err, std::abs((double) h_af[i] - (double) strata::kernels::f32_from_f16(h_a[i])));
        CHECK(f16_f32_err == 0.0, "Pascal f16_to_f32 max_err=%g", f16_f32_err);
        cudaFree(d_af);
        std::printf("  [CUDA Q5_K + Pascal FP32] dq=%.2e mv6=%.3e bit_diffs=%d f16_to_f32=%.1e wmma_rejected=ok PASS\n",
                    dq_err, mv6_err, bit_diffs, f16_f32_err);
    }
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
#else
    std::printf("  [HIP Q5_K] dq=%.2e mv6=%.3e bit_diffs=%d PASS\n", dq_err, mv6_err, bit_diffs);
#endif

    cudaFree(d_w); cudaFree(d_dq); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xd);
    cudaFree(d_y6); cudaFree(d_y1);
}

static const uint2 kHostIq1mCodes[4096] = {
#include "ds4_iq1m_codes.inc"
};

void test_cuda_iq1s_iq1m_q6k() {
    namespace iq = strata::ds4::gguf::iq;
    namespace gg = strata::ds4::gguf;

    std::mt19937 rng(20261231);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    // 1. IQ1_S: mv (mv_iq1s_sub8_kernel NC=1/4/6/8), gate_up, down, set_gate_up, set_down vs kHostIq1mCodes FP64 ref
    {
        constexpr int D = 512, FF = 256, T = 6;
        const size_t gu_rb = (size_t) (D / 256) * 50;
        const size_t dn_rb = (size_t) (FF / 256) * 50;
        auto make_iq1s = [&](int rows, int cols) {
            const size_t rb = (size_t) (cols / 256) * 50;
            std::vector<uint8_t> m((size_t) rows * rb);
            for (int r = 0; r < rows; ++r)
                for (int b = 0; b < cols / 256; ++b) {
                    uint8_t* p = m.data() + (size_t) r * rb + (size_t) b * 50;
                    const uint16_t dh = strata::kernels::f16_from_f32(fdist(rng) * 0.2f);
                    std::memcpy(p, &dh, 2);
                    for (int i = 2; i < 50; ++i) p[i] = (uint8_t) bdist(rng);
                }
            return m;
        };
        const auto h_w1 = make_iq1s(FF, D);
        const auto h_w3 = make_iq1s(FF, D);
        const auto h_w2 = make_iq1s(D, FF);

        const size_t off_w1 = 0;
        const size_t off_w3 = (h_w1.size() + 255u) & ~255u;
        const size_t off_w2 = (off_w3 + h_w3.size() + 255u) & ~255u;
        const size_t blob_bytes = (off_w2 + h_w2.size() + 255u) & ~255u;
        std::vector<uint8_t> h_blob(blob_bytes, 0);
        std::memcpy(h_blob.data() + off_w1, h_w1.data(), h_w1.size());
        std::memcpy(h_blob.data() + off_w3, h_w3.data(), h_w3.size());
        std::memcpy(h_blob.data() + off_w2, h_w2.data(), h_w2.size());

        std::vector<float> h_x((size_t) T * D);
        for (float& v : h_x) v = fdist(rng);

        const int E_SLOTS = T * 8;
        uint8_t* d_blob = nullptr;
        float *d_x = nullptr, *d_mv6 = nullptr, *d_mv1 = nullptr, *d_hid = nullptr, *d_y = nullptr;
        int8_t *d_xq = nullptr, *d_hq = nullptr;
        float *d_xd = nullptr, *d_hd = nullptr;
        unsigned long long* d_grp_ptr = nullptr;
        int *d_grp_start = nullptr, *d_grp_ent = nullptr, *d_n_groups = nullptr;

        CK(cudaMalloc(&d_blob, blob_bytes));
        CK(cudaMalloc(&d_x, h_x.size() * 4));
        CK(cudaMalloc(&d_xq, (size_t) T * D));
        CK(cudaMalloc(&d_xd, (size_t) T * (D / 32) * 4));
        CK(cudaMalloc(&d_mv6, (size_t) T * FF * 4));
        CK(cudaMalloc(&d_mv1, (size_t) FF * 4));
        CK(cudaMalloc(&d_hid, (size_t) E_SLOTS * FF * 4));
        CK(cudaMalloc(&d_y, (size_t) E_SLOTS * D * 4));
        CK(cudaMalloc(&d_hq, (size_t) E_SLOTS * FF));
        CK(cudaMalloc(&d_hd, (size_t) E_SLOTS * (FF / 32) * 4));
        CK(cudaMalloc(&d_grp_ptr, sizeof(unsigned long long)));
        CK(cudaMalloc(&d_grp_start, 2 * sizeof(int)));
        CK(cudaMalloc(&d_grp_ent, T * sizeof(int)));
        CK(cudaMalloc(&d_n_groups, sizeof(int)));

        CK(cudaMemcpy(d_blob, h_blob.data(), blob_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_hid, 0, (size_t) E_SLOTS * FF * 4));
        CK(cudaMemset(d_y, 0, (size_t) E_SLOTS * D * 4));
        gg::act_q8k(d_x, T, D, d_xq, d_xd, 0);

        iq::MvJob j6{};
        j6.w = d_blob + off_w1; j6.ld = gu_rb; j6.type = iq::kIQ1_S; j6.k = D; j6.n = FF; j6.ncol = T;
        j6.xq = d_xq; j6.xd = d_xd; j6.y = d_mv6; j6.ycs = FF;
        CHECK(iq::mv(&j6, 1, 0), "iq::mv(IQ1_S, NC=6) failed");
        iq::MvJob j1 = j6; j1.ncol = 1; j1.y = d_mv1;
        CHECK(iq::mv(&j1, 1, 0), "iq::mv(IQ1_S, NC=1) failed");

        const unsigned long long h_gptr = reinterpret_cast<unsigned long long>(d_blob);
        const int h_gstart[2] = {0, T};
        int h_gent[T];
        for (int t = 0; t < T; ++t) h_gent[t] = t << 3;
        const int h_ngrp = 1;
        CK(cudaMemcpy(d_grp_ptr, &h_gptr, sizeof(h_gptr), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_grp_start, h_gstart, sizeof(h_gstart), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_grp_ent, h_gent, sizeof(h_gent), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_n_groups, &h_ngrp, sizeof(h_ngrp), cudaMemcpyHostToDevice));

        iq::Args a{};
        a.grp_ptr = d_grp_ptr; a.grp_start = d_grp_start; a.grp_ent = d_grp_ent; a.n_groups = d_n_groups;
        a.tr[0] = off_w1; a.tr[1] = off_w3; a.tr[2] = off_w2;
        a.n_embd = D; a.n_ff = FF; a.limit = 7.0f;
        a.xq = d_xq; a.xd = d_xd; a.hq = d_hq; a.hd = d_hd;
        a.h = d_hid; a.part = d_y;
        a.tg = iq::kIQ1_S; a.td = iq::kIQ1_S;

        CHECK(iq::gate_up(a, 1, T, 0), "iq::gate_up(IQ1_S) failed");
        gg::act_q8k(d_hid, E_SLOTS, FF, d_hq, d_hd, 0);
        CHECK(iq::down(a, 1, T, 0), "iq::down(IQ1_S) failed");

        std::vector<float> h_mv6((size_t) T * FF), h_mv1(FF), h_hid((size_t) E_SLOTS * FF), h_y((size_t) E_SLOTS * D);
        std::vector<int8_t> h_xq((size_t) T * D), h_hq((size_t) E_SLOTS * FF);
        std::vector<float> h_xd((size_t) T * (D / 32)), h_hd((size_t) E_SLOTS * (FF / 32));
        CK(cudaMemcpy(h_mv6.data(), d_mv6, h_mv6.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_mv1.data(), d_mv1, h_mv1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_hid.data(), d_hid, h_hid.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_xd.data(), d_xd, h_xd.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_hq.data(), d_hq, h_hq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_hd.data(), d_hd, h_hd.size() * 4, cudaMemcpyDeviceToHost));

        auto ref_dot_iq1s = [](const uint8_t* w, const int8_t* q, const float* xd, int K) {
            double acc = 0.0;
            for (int b = 0; b < K / 256; ++b) {
                const uint8_t* wb = w + (size_t) b * 50;
                uint16_t dh;
                std::memcpy(&dh, wb, 2);
                const double d = (double) strata::kernels::f32_from_f16(dh) * 0.125;
                for (int ib = 0; ib < 8; ++ib) {
                    uint16_t qh;
                    std::memcpy(&qh, wb + 34 + 2 * ib, 2);
                    const uint32_t neg_bit = ((uint32_t) qh >> 4) & 0x800u;
                    const double ds = d * (double) (2 * ((qh >> 12) & 7) + 1);
                    int64_t isum = 0;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx = neg_bit | wb[2 + 4 * ib + l] | (((uint32_t) (qh >> (3 * l)) & 7u) << 8);
                        const uint2 c = kHostIq1mCodes[idx];
                        for (int j = 0; j < 4; ++j)
                            isum += (int64_t) (int8_t) ((c.x >> (8 * j)) & 0xffu) * (int64_t) q[b * 256 + ib * 32 + 8 * l + j];
                        for (int j = 0; j < 4; ++j)
                            isum += (int64_t) (int8_t) ((c.y >> (8 * j)) & 0xffu) * (int64_t) q[b * 256 + ib * 32 + 8 * l + 4 + j];
                    }
                    acc += ds * (double) xd[b * 8 + ib] * (double) isum;
                }
            }
            return acc;
        };

        double mv_err = 0.0, gu_err = 0.0, dn_err = 0.0;
        int bit_diffs = 0;
        for (int r = 0; r < FF; ++r)
            if (std::memcmp(&h_mv1[r], &h_mv6[r], 4) != 0) ++bit_diffs;
        for (int t = 0; t < T; ++t) {
            const int e = t << 3;
            for (int r = 0; r < FF; ++r) {
                const double g = ref_dot_iq1s(h_w1.data() + (size_t) r * gu_rb, h_xq.data() + (size_t) t * D,
                                              h_xd.data() + (size_t) t * (D / 32), D);
                const double u = ref_dot_iq1s(h_w3.data() + (size_t) r * gu_rb, h_xq.data() + (size_t) t * D,
                                              h_xd.data() + (size_t) t * (D / 32), D);
                mv_err = std::max(mv_err, std::abs((double) h_mv6[(size_t) t * FF + r] - g));
                const double ggv = std::min(g, (double) a.limit);
                const double uuv = std::max(-(double) a.limit, std::min((double) a.limit, u));
                const double ref = (ggv / (1.0 + std::exp(-ggv))) * uuv;
                gu_err = std::max(gu_err, std::abs((double) h_hid[(size_t) e * FF + r] - ref));
            }
            for (int r = 0; r < D; ++r) {
                const double ref = ref_dot_iq1s(h_w2.data() + (size_t) r * dn_rb, h_hq.data() + (size_t) e * FF,
                                                h_hd.data() + (size_t) e * (FF / 32), FF);
                dn_err = std::max(dn_err, std::abs((double) h_y[(size_t) e * D + r] - ref));
            }
        }
        CHECK(bit_diffs == 0, "CUDA IQ1_S mv NC=1 vs NC=6 bit_diffs=%d", bit_diffs);
        CHECK(mv_err < 1e-3, "CUDA IQ1_S mv max_err=%g", mv_err);
        CHECK(gu_err < 1e-3, "CUDA IQ1_S gate_up max_err=%g", gu_err);
        CHECK(dn_err < 1e-3, "CUDA IQ1_S down max_err=%g", dn_err);
        std::printf("  [GPU IQ1_S] mv=%.3e bit_diffs=%d gate_up=%.3e down=%.3e PASS\n",
                    mv_err, bit_diffs, gu_err, dn_err);

        cudaFree(d_blob); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xd);
        cudaFree(d_mv6); cudaFree(d_mv1); cudaFree(d_hid); cudaFree(d_y);
        cudaFree(d_hq); cudaFree(d_hd); cudaFree(d_grp_ptr); cudaFree(d_grp_start);
        cudaFree(d_grp_ent); cudaFree(d_n_groups);
    }

    // 2. Q6_K: mv NC=6 vs FP64 ref (verifies carry-free SWAR (x + 0x60606060u) ^ 0x80808080u)
    {
        constexpr int K = 512, N = 97, T = 6;
        const size_t rb = (size_t) (K / 256) * 210;
        const size_t ld = (rb + 15u) & ~15u;
        std::vector<uint8_t> h_w((size_t) N * ld, 0);
        for (int r = 0; r < N; ++r)
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* p = h_w.data() + (size_t) r * ld + (size_t) b * 210;
                for (int i = 0; i < 208; ++i) p[i] = (uint8_t) bdist(rng);
                const uint16_t d = strata::kernels::f16_from_f32(fdist(rng) * 0.05f);
                std::memcpy(p + 208, &d, 2);
            }
        std::vector<float> h_x((size_t) T * K);
        for (float& v : h_x) v = fdist(rng);
        uint8_t* d_w = nullptr;
        float *d_x = nullptr, *d_xd = nullptr, *d_y6 = nullptr;
        int8_t* d_xq = nullptr;
        CK(cudaMalloc(&d_w, h_w.size()));
        CK(cudaMalloc(&d_x, h_x.size() * 4));
        CK(cudaMalloc(&d_xq, (size_t) T * K));
        CK(cudaMalloc(&d_xd, (size_t) T * (K / 32) * 4));
        CK(cudaMalloc(&d_y6, (size_t) T * N * 4));
        CK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        gg::act_q8k(d_x, T, K, d_xq, d_xd, 0);

        iq::MvJob j6{};
        j6.w = d_w; j6.ld = ld; j6.type = iq::kQ6_K; j6.k = K; j6.n = N; j6.ncol = T;
        j6.xq = d_xq; j6.xd = d_xd; j6.y = d_y6; j6.ycs = N;
        CHECK(iq::mv(&j6, 1, 0), "iq::mv(Q6_K, NC=6) failed");

        std::vector<float> h_y6((size_t) T * N), h_xd((size_t) T * (K / 32));
        std::vector<int8_t> h_xq((size_t) T * K);
        CK(cudaMemcpy(h_y6.data(), d_y6, h_y6.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_xd.data(), d_xd, h_xd.size() * 4, cudaMemcpyDeviceToHost));

        double q6_err = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int b = 0; b < K / 256; ++b) {
                    const uint8_t* p = h_w.data() + (size_t) r * ld + (size_t) b * 210;
                    uint16_t d16;
                    std::memcpy(&d16, p + 208, 2);
                    const double d = (double) strata::kernels::f32_from_f16(d16);
                    for (int ib = 0; ib < 8; ++ib) {
                        const int h = ib >> 2, qtr = ib & 3;
                        const uint8_t* ql = p + 64 * h + (qtr & 1 ? 32 : 0);
                        const uint8_t* qh = p + 128 + 32 * h;
                        const int sh = 4 * (qtr >> 1);
                        const int8_t* scl = (const int8_t*) (p + 192) + 8 * h + 2 * qtr;
                        const double xd = (double) h_xd[(size_t) t * (K / 32) + b * 8 + ib];
                        for (int j = 0; j < 32; ++j) {
                            const int q = (((ql[j] >> sh) & 15) | (((qh[j] >> (2 * qtr)) & 3) << 4)) - 32;
                            const double sc = (double) (j < 16 ? scl[0] : scl[1]);
                            acc += d * sc * xd * (double) q * (double) h_xq[(size_t) t * K + b * 256 + ib * 32 + j];
                        }
                    }
                }
                q6_err = std::max(q6_err, std::abs((double) h_y6[(size_t) t * N + r] - acc));
            }
        }
        CHECK(q6_err < 1e-3, "CUDA Q6_K mv(NC=6) max_err=%g", q6_err);
        std::printf("  [GPU Q6_K] mv6=%.3e PASS\n", q6_err);
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xd); cudaFree(d_y6);
    }
}

// IQ1_S (256 values a block: fp16 d, qs[32], qh[8] u16) element j as FP64 - ggml's dequantize_row_iq1_s
double ref_iq1s_elem(const uint8_t* blk, int j) {
    uint16_t dh;
    std::memcpy(&dh, blk, 2);
    const double d = (double) strata::kernels::f32_from_f16(dh) * 0.125;
    const int ib = j >> 5, l = (j >> 3) & 3, pos = j & 7;
    uint16_t qh;
    std::memcpy(&qh, blk + 34 + 2 * ib, 2);
    const double ds = d * (double) (2 * ((qh >> 12) & 7) + 1);
    const uint32_t idx = (((uint32_t) qh >> 4) & 0x800u) | blk[2 + 4 * ib + l] | (((uint32_t) (qh >> (3 * l)) & 7u) << 8);
    const uint2 c = kHostIq1mCodes[idx];
    const int8_t code = (int8_t) (((pos < 4 ? c.x : c.y) >> (8 * (pos & 3))) & 0xffu);
    return ds * (double) code;
}

// Step 3.2 of docs/PLAN-VOLTA.md: the Volta mma.m8n8k4 expert prefill tiles (ds4_pf_v70.cuh) against the WMMA tiles
// (pf_v70_force(0)) and an FP64 reference.  One call of 513 experts (> kLightMaxExp: the light kernels stay out, the
// tiles take every row count) whose row counts are 1, 7, 17, 32, 33, 63, 64, 65, 97, 128, 129, 200, 512, then 1, and
// the last three experts 33, 47 and 63 (a partial 64-tile at the very end of the buffers: a tile that reads or writes
// past its expert's rows runs off them there - the engine's buffers hold exactly the set's rows).
void test_pf_v70_set() {
    namespace iq = strata::ds4::gguf::iq;
    std::mt19937 rng(20270101);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    constexpr int D = 512, FF = 256, NEXP = 513;
    constexpr float limit = 2.0f;
    const int pattern[] = {1, 7, 17, 32, 33, 63, 64, 65, 97, 128, 129, 200, 512};

    for (int type : {iq::kQ1_0, iq::kIQ1_S}) {
        const bool q10 = type == iq::kQ1_0;
        const int bv = q10 ? 128 : 256, bb = q10 ? 18 : 50;
        auto make_w = [&](int rows, int cols) {
            const size_t rb = (size_t) (cols / bv) * bb;
            std::vector<uint8_t> m((size_t) rows * rb);
            for (int r = 0; r < rows; ++r)
                for (int b = 0; b < cols / bv; ++b) {
                    uint8_t* p = m.data() + (size_t) r * rb + (size_t) b * bb;
                    const uint16_t dh = strata::kernels::f16_from_f32(fdist(rng) * (q10 ? 0.25f : 0.2f));
                    std::memcpy(p, &dh, 2);
                    for (int i = 2; i < bb; ++i) p[i] = (uint8_t) bdist(rng);
                }
            return m;
        };
        auto dense = [&](const std::vector<uint8_t>& m, int rows, int cols) {
            const size_t rb = (size_t) (cols / bv) * bb;
            std::vector<double> w((size_t) rows * cols);
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < cols; ++c) {
                    const uint8_t* b = m.data() + (size_t) r * rb + (size_t) (c / bv) * bb;
                    w[(size_t) r * cols + c] = q10 ? ref_q10_elem(b, c % bv) : ref_iq1s_elem(b, c % bv);
                }
            return w;
        };
        const auto h_w1 = make_w(FF, D), h_w3 = make_w(FF, D), h_w2 = make_w(D, FF);
        const auto d_w1 = dense(h_w1, FF, D), d_w3 = dense(h_w3, FF, D), d_w2 = dense(h_w2, D, FF);
        const size_t off_w1 = 0;
        const size_t off_w3 = (h_w1.size() + 255u) & ~255u;
        const size_t off_w2 = (off_w3 + h_w3.size() + 255u) & ~255u;
        const size_t blob_bytes = (off_w2 + h_w2.size() + 255u) & ~255u;
        std::vector<uint8_t> h_blob(blob_bytes, 0);
        std::memcpy(h_blob.data() + off_w1, h_w1.data(), h_w1.size());
        std::memcpy(h_blob.data() + off_w3, h_w3.data(), h_w3.size());
        std::memcpy(h_blob.data() + off_w2, h_w2.data(), h_w2.size());

        std::vector<int> h_bounds(NEXP + 1, 0);
        for (int e = 0; e < NEXP; ++e)
            h_bounds[e + 1] = h_bounds[e] + (e < 13 ? pattern[e] : e == NEXP - 3 ? 33 : e == NEXP - 2 ? 47 : e == NEXP - 1 ? 63 : 1);
        const int total = h_bounds[NEXP];
        const int max_rows = 512;
        std::vector<uint16_t> h_xf16((size_t) total * D);
        for (auto& v : h_xf16) v = strata::kernels::f16_from_f32(fdist(rng));
        std::vector<int> h_idx(total);
        std::iota(h_idx.begin(), h_idx.end(), 0);
        std::shuffle(h_idx.begin(), h_idx.end(), rng);   // (the gate / up gather)

        // the FP64 reference: h = clamped SwiGLU over the FP16 activations, y = down over h rounded to FP16 (as the tiles store it)
        std::vector<double> ref_h((size_t) total * FF);
        std::vector<float> ref_h16((size_t) total * FF);
        std::vector<double> xd(D);
        for (int r = 0; r < total; ++r) {
            const uint16_t* x = h_xf16.data() + (size_t) h_idx[r] * D;
            for (int c = 0; c < D; ++c) xd[c] = (double) strata::kernels::f32_from_f16(x[c]);
            for (int o = 0; o < FF; ++o) {
                const double* w1 = d_w1.data() + (size_t) o * D;
                const double* w3 = d_w3.data() + (size_t) o * D;
                double gv = 0.0, uv = 0.0;
                for (int c = 0; c < D; ++c) {
                    gv += xd[c] * w1[c];
                    uv += xd[c] * w3[c];
                }
                gv = std::min(gv, (double) limit);
                uv = std::max(-(double) limit, std::min((double) limit, uv));
                const double hv = (gv / (1.0 + std::exp(-gv))) * uv;
                ref_h[(size_t) r * FF + o] = hv;
                ref_h16[(size_t) r * FF + o] = strata::kernels::f32_from_f16(strata::kernels::f16_from_f32((float) hv));
            }
        }
        std::vector<double> ref_y((size_t) total * D);
        for (int r = 0; r < total; ++r)
            for (int o = 0; o < D; ++o) {
                const double* w2 = d_w2.data() + (size_t) o * FF;
                double dv = 0.0;
                for (int c = 0; c < FF; ++c) dv += (double) ref_h16[(size_t) r * FF + c] * w2[c];
                ref_y[(size_t) r * D + o] = dv;
            }

        uint8_t* d_blob = nullptr;
        int *d_b = nullptr, *d_ix = nullptr;
        uint16_t *d_xf16 = nullptr, *d_h16 = nullptr;
        float* d_sy = nullptr;
        CK(cudaMalloc(&d_blob, blob_bytes));
        CK(cudaMalloc(&d_b, (size_t) (NEXP + 1) * sizeof(int)));
        CK(cudaMalloc(&d_ix, (size_t) total * sizeof(int)));
        CK(cudaMalloc(&d_xf16, (size_t) total * D * sizeof(uint16_t)));
        CK(cudaMalloc(&d_h16, (size_t) total * FF * sizeof(uint16_t)));
        CK(cudaMalloc(&d_sy, (size_t) total * D * sizeof(float)));
        CK(cudaMemcpy(d_blob, h_blob.data(), blob_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_b, h_bounds.data(), (size_t) (NEXP + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ix, h_idx.data(), (size_t) total * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xf16, h_xf16.data(), (size_t) total * D * sizeof(uint16_t), cudaMemcpyHostToDevice));

        iq::SetArgs sa{};
        sa.wbase = d_blob;
        sa.stride = 0;   // (every expert the same weights)
        sa.tr[0] = off_w1;
        sa.tr[1] = off_w3;
        sa.tr[2] = off_w2;
        sa.bounds = d_b;
        sa.row0 = 0;
        sa.max_rows = max_rows;
        sa.n_exp = NEXP;
        sa.n_embd = D;
        sa.n_ff = FF;
        sa.limit = limit;
        sa.xf16 = d_xf16;
        sa.idx = d_ix;
        sa.ldx = D;
        sa.h = d_h16;
        sa.ldo = FF;
        sa.tg = type;
        sa.td = type;
        iq::SetArgs sd = sa;
        sd.xh = d_h16;
        sd.ldx = FF;
        sd.y = d_sy;
        sd.ldo = D;

        std::vector<uint16_t> h_got[2];
        std::vector<float> y_got[2];
        for (int mode : {0, 1}) {
            iq::pf_v70_force(mode);
            CK(cudaMemset(d_h16, 0xff, (size_t) total * FF * sizeof(uint16_t)));   // (poison: NaN)
            CK(cudaMemset(d_sy, 0xff, (size_t) total * D * sizeof(float)));
            CHECK(iq::set_gate_up(sa, nullptr), "iq::set_gate_up(%s, PF_EXP_V70=%d) failed", iq::name(type), mode);
            CHECK(iq::set_down(sd, nullptr), "iq::set_down(%s, PF_EXP_V70=%d) failed", iq::name(type), mode);
            CK(cudaDeviceSynchronize());
            h_got[mode].resize((size_t) total * FF);
            y_got[mode].resize((size_t) total * D);
            CK(cudaMemcpy(h_got[mode].data(), d_h16, (size_t) total * FF * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(y_got[mode].data(), d_sy, (size_t) total * D * sizeof(float), cudaMemcpyDeviceToHost));
        }
        iq::pf_v70_force(-1);

        double num[2][2] = {}, den[2] = {}, max_diff = 0.0;
        int nonfinite[2] = {0, 0};
        for (int mode : {0, 1}) {
            for (size_t i = 0; i < (size_t) total * FF; ++i) {
                const float g = strata::kernels::f32_from_f16(h_got[mode][i]);
                if (!std::isfinite(g)) ++nonfinite[mode];
                const double df = (double) g - ref_h[i];
                num[mode][0] += df * df;
                den[0] += ref_h[i] * ref_h[i];
                if (mode == 1) max_diff = std::max(max_diff, std::abs((double) g - (double) strata::kernels::f32_from_f16(h_got[0][i])));
            }
            for (size_t i = 0; i < (size_t) total * D; ++i) {
                const float y = y_got[mode][i];
                if (!std::isfinite(y)) ++nonfinite[mode];
                const double df = (double) y - ref_y[i];
                num[mode][1] += df * df;
                den[1] += ref_y[i] * ref_y[i];
                if (mode == 1) max_diff = std::max(max_diff, std::abs((double) y - (double) y_got[0][i]));
            }
        }
        const double rl_h[2] = {std::sqrt(num[0][0] / den[0]), std::sqrt(num[1][0] / den[0])};
        const double rl_y[2] = {std::sqrt(num[0][1] / den[1]), std::sqrt(num[1][1] / den[1])};
        {   // which tile is off: the largest |V70 - FP64| by the expert's row count (h / y)
            double worst_h[14] = {}, worst_y[14] = {};
            for (int e = 0; e < NEXP; ++e) {
                const int key = e < 13 ? e : 13;
                for (int r = h_bounds[e]; r < h_bounds[e + 1]; ++r) {
                    for (int o = 0; o < FF; ++o) {
                        const double g = (double) strata::kernels::f32_from_f16(h_got[1][(size_t) r * FF + o]);
                        worst_h[key] = std::max(worst_h[key], std::abs(g - ref_h[(size_t) r * FF + o]));
                        const double y = (double) y_got[1][(size_t) r * D + o];
                        worst_y[key] = std::max(worst_y[key], std::abs(y - ref_y[(size_t) r * D + o]));
                    }
                }
            }
            std::printf("    V70 vs FP64 max|d| by rows (h/y):");
            for (int k = 0; k < 14; ++k) std::printf(" %d:%.1e/%.1e", k < 13 ? pattern[k] : 1, worst_h[k], worst_y[k]);
            std::printf("\n");
            const int rs = h_bounds[6];   // (the 64-row expert: its first row, its first outputs)
            std::printf("    row %d of the 64-row expert, h[0..3]: V70 %.4f %.4f %.4f %.4f | ref %.4f %.4f %.4f %.4f\n", rs,
                        (double) strata::kernels::f32_from_f16(h_got[1][(size_t) rs * FF + 0]),
                        (double) strata::kernels::f32_from_f16(h_got[1][(size_t) rs * FF + 1]),
                        (double) strata::kernels::f32_from_f16(h_got[1][(size_t) rs * FF + 2]),
                        (double) strata::kernels::f32_from_f16(h_got[1][(size_t) rs * FF + 3]), ref_h[(size_t) rs * FF + 0],
                        ref_h[(size_t) rs * FF + 1], ref_h[(size_t) rs * FF + 2], ref_h[(size_t) rs * FF + 3]);
        }
        CHECK(nonfinite[0] == 0 && nonfinite[1] == 0, "set V70 %s: non-finite outputs (WMMA %d, V70 %d)", iq::name(type), nonfinite[0],
              nonfinite[1]);
        CHECK(rl_h[0] < 1e-3 && rl_h[1] < 1e-3, "set V70 %s: h rel_l2 WMMA=%.3e V70=%.3e", iq::name(type), rl_h[0], rl_h[1]);
        CHECK(rl_y[0] < 1e-3 && rl_y[1] < 1e-3, "set V70 %s: y rel_l2 WMMA=%.3e V70=%.3e", iq::name(type), rl_y[0], rl_y[1]);
        std::printf("  [GPU set V70 %s, %d rows in %d experts] h: WMMA rel_l2=%.2e V70 rel_l2=%.2e | y: WMMA rel_l2=%.2e V70 rel_l2=%.2e | "
                    "V70 vs WMMA max|d|=%.2e PASS\n",
                    iq::name(type), total, NEXP, rl_h[0], rl_h[1], rl_y[0], rl_y[1], max_diff);
        cudaFree(d_blob); cudaFree(d_b); cudaFree(d_ix); cudaFree(d_xf16); cudaFree(d_h16); cudaFree(d_sy);
    }
}

// The Volta tiles against the WMMA tiles on the model's shapes (D = 5120, FF = 2304, 27 experts a call of 80..120 rows each,
// as a prompt chunk's set): ms a call and TFLOPS, gate / up and down apart.
void bench_pf_v70() {
    namespace iq = strata::ds4::gguf::iq;
    constexpr int D = 5120, FF = 2304, NEXP = 27;
    std::mt19937 rng(2027);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    int rmin = 80, rmax = 120;   // DS4_PF_BENCH_ROWS=min,max: the experts' row counts (the model's sets average ~100)
    if (const char* e = std::getenv("DS4_PF_BENCH_ROWS")) std::sscanf(e, "%d,%d", &rmin, &rmax);
    rmax = std::max(rmax, rmin);
    std::vector<int> h_bounds(NEXP + 1, 0);
    for (int e = 0; e < NEXP; ++e) h_bounds[e + 1] = h_bounds[e] + rmin + (int) (rng() % (uint32_t) (rmax - rmin + 1));
    const int total = h_bounds[NEXP], max_rows = rmax;
    int* d_b = nullptr;
    int* d_ix = nullptr;
    uint16_t *d_xf16 = nullptr, *d_h16 = nullptr;
    float* d_sy = nullptr;
    CK(cudaMalloc(&d_b, (size_t) (NEXP + 1) * sizeof(int)));
    CK(cudaMalloc(&d_ix, (size_t) total * sizeof(int)));
    CK(cudaMalloc(&d_xf16, (size_t) total * D * sizeof(uint16_t)));
    CK(cudaMalloc(&d_h16, (size_t) total * FF * sizeof(uint16_t)));
    CK(cudaMalloc(&d_sy, (size_t) total * D * sizeof(float)));
    std::vector<int> h_ix(total);
    std::iota(h_ix.begin(), h_ix.end(), 0);
    CK(cudaMemcpy(d_b, h_bounds.data(), (size_t) (NEXP + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ix, h_ix.data(), (size_t) total * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_xf16, 0x3c, (size_t) total * D * sizeof(uint16_t)));   // (0x3c3c: FP16 ~1.06)
    CK(cudaMemset(d_h16, 0x3c, (size_t) total * FF * sizeof(uint16_t)));
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    for (int type : {iq::kQ1_0, iq::kIQ1_S}) {
        const bool q10 = type == iq::kQ1_0;
        const int bv = q10 ? 128 : 256, bb = q10 ? 18 : 50;
        const size_t gu_rb = (size_t) (D / bv) * bb, dn_rb = (size_t) (FF / bv) * bb;
        const size_t sz_w1 = (size_t) FF * gu_rb, sz_w3 = sz_w1, sz_w2 = (size_t) D * dn_rb;
        const size_t off_w1 = 0;
        const size_t off_w3 = (sz_w1 + 255u) & ~255u;
        const size_t off_w2 = (off_w3 + sz_w3 + 255u) & ~255u;
        const size_t stride = (off_w2 + sz_w2 + 255u) & ~255u;
        std::vector<uint8_t> h_w(stride, 0);
        auto fill = [&](size_t off, size_t bytes) {
            for (size_t p = 0; p < bytes; p += (size_t) bb) {
                const uint16_t dh = strata::kernels::f16_from_f32(fdist(rng) * (q10 ? 0.25f : 0.2f));
                std::memcpy(h_w.data() + off + p, &dh, 2);
                for (int i = 2; i < bb; ++i) h_w[off + p + (size_t) i] = (uint8_t) bdist(rng);
            }
        };
        fill(off_w1, sz_w1);
        fill(off_w3, sz_w3);
        fill(off_w2, sz_w2);
        uint8_t* d_wb = nullptr;
        CK(cudaMalloc(&d_wb, stride * NEXP));
        for (int e = 0; e < NEXP; ++e) CK(cudaMemcpy(d_wb + (size_t) e * stride, h_w.data(), stride, cudaMemcpyHostToDevice));

        iq::SetArgs sa{};
        sa.wbase = d_wb;
        sa.stride = stride;
        sa.tr[0] = off_w1;
        sa.tr[1] = off_w3;
        sa.tr[2] = off_w2;
        sa.bounds = d_b;
        sa.row0 = 0;
        sa.max_rows = max_rows;
        sa.n_exp = NEXP;
        sa.n_embd = D;
        sa.n_ff = FF;
        sa.limit = 7.0f;
        sa.xf16 = d_xf16;
        sa.idx = d_ix;
        sa.ldx = D;
        sa.h = d_h16;
        sa.ldo = FF;
        sa.tg = type;
        sa.td = type;
        iq::SetArgs sd = sa;
        sd.xh = d_h16;
        sd.ldx = FF;
        sd.y = d_sy;
        sd.ldo = D;

        for (int mode : {0, 1}) {
            iq::pf_v70_force(mode);
            for (int i = 0; i < 3; ++i) {
                iq::set_gate_up(sa, nullptr);
                iq::set_down(sd, nullptr);
            }
            CK(cudaDeviceSynchronize());
            constexpr int ITERS = 20;
            CK(cudaEventRecord(ev0));
            for (int i = 0; i < ITERS; ++i) iq::set_gate_up(sa, nullptr);
            CK(cudaEventRecord(ev1));
            CK(cudaEventSynchronize(ev1));
            float ms_gu = 0.0f;
            CK(cudaEventElapsedTime(&ms_gu, ev0, ev1));
            CK(cudaEventRecord(ev0));
            for (int i = 0; i < ITERS; ++i) iq::set_down(sd, nullptr);
            CK(cudaEventRecord(ev1));
            CK(cudaEventSynchronize(ev1));
            float ms_dn = 0.0f;
            CK(cudaEventElapsedTime(&ms_dn, ev0, ev1));
            const double gu_ms = ms_gu / ITERS, dn_ms = ms_dn / ITERS;
            const double gu_fl = (double) total * 2.0 * FF * D * 2.0, dn_fl = (double) total * D * FF * 2.0;
            std::printf("  [Prefill %s 27exp x %d..%d rows | PF_EXP_V70=%d] gu=%.3f ms (%.2f TFLOPS)  dn=%.3f ms (%.2f TFLOPS)  "
                        "tot=%.3f ms (%.2f TFLOPS)\n",
                        iq::name(type), rmin, rmax, mode, gu_ms, gu_fl / (gu_ms * 1e9), dn_ms, dn_fl / (dn_ms * 1e9), gu_ms + dn_ms,
                        (gu_fl + dn_fl) / ((gu_ms + dn_ms) * 1e9));
        }
        iq::pf_v70_force(-1);
        cudaFree(d_wb);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_b); cudaFree(d_ix); cudaFree(d_xf16); cudaFree(d_h16); cudaFree(d_sy);
}

// The router's weights in BF16 (the pack keeps ffn.gate_inp as BF16, 384 x 5120): gemv_bf16 on the BF16 bits must be
// gemv_f32 on the same weights widened to F32, bit for bit, at every T; and the chunk path's gate - cuBLAS on a scratch
// the BF16 weights were widened into - must be cuBLAS on the F32 weights themselves.
void test_router_bf16() {
    namespace ds4 = strata::ds4;
    std::mt19937 rng(20270101);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    constexpr int N = 384, K = 5120, LDY = 1024, TMAX = 64;   // the router's shape, glog's row stride
    const size_t n = (size_t) N * K;
    std::vector<uint16_t> h_wb(n);
    std::vector<float> h_w32(n);
    for (size_t i = 0; i < n; ++i) {
        // a random BF16 value (round to nearest even), and the F32 it stands for: the loader's bf16_to_f32
        uint32_t u;
        const float v = fdist(rng);
        std::memcpy(&u, &v, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        h_wb[i] = (uint16_t) (u >> 16);
        const uint32_t w = (uint32_t) h_wb[i] << 16;
        std::memcpy(&h_w32[i], &w, 4);
    }

    cudaStream_t s = nullptr;
    uint16_t* d_wb = nullptr;
    float *d_w32 = nullptr, *d_scratch = nullptr, *d_x = nullptr, *d_yb = nullptr, *d_yf = nullptr, *d_ys = nullptr;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CK(cudaMalloc(&d_wb, n * 2));
    CK(cudaMalloc(&d_w32, n * 4));
    CK(cudaMalloc(&d_scratch, n * 4));
    CK(cudaMalloc(&d_x, (size_t) TMAX * K * 4));
    CK(cudaMalloc(&d_yb, (size_t) TMAX * LDY * 4));
    CK(cudaMalloc(&d_yf, (size_t) TMAX * LDY * 4));
    CK(cudaMalloc(&d_ys, (size_t) TMAX * LDY * 4));
    CK(cudaMemcpy(d_wb, h_wb.data(), n * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w32, h_w32.data(), n * 4, cudaMemcpyHostToDevice));

    std::vector<float> h_x((size_t) TMAX * K), h_yb((size_t) TMAX * LDY), h_yf((size_t) TMAX * LDY), h_ys((size_t) TMAX * LDY);
    std::vector<float> h_scratch(n);
    auto fill_x = [&](int T) {
        for (int i = 0; i < T * K; ++i) h_x[(size_t) i] = fdist(rng);
        CK(cudaMemcpyAsync(d_x, h_x.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice, s));
    };
    auto bit_diffs = [&](const std::vector<float>& a, const std::vector<float>& b, int T) {
        int d = 0;
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < N; ++r)
                if (std::memcmp(&a[(size_t) t * LDY + r], &b[(size_t) t * LDY + r], 4) != 0) ++d;
        return d;
    };

    // 1. the decode / window / short chunk paths: gemv_bf16 vs gemv_f32, bit for bit
    for (int T : {1, 2, 8, 16}) {
        fill_x(T);
        CK(cudaMemsetAsync(d_yb, 0xff, (size_t) T * LDY * 4, s));
        CK(cudaMemsetAsync(d_yf, 0xff, (size_t) T * LDY * 4, s));
        ds4::gemv_bf16(d_wb, d_x, N, K, T, d_yb, LDY, s);
        ds4::gemv_f32(d_w32, d_x, N, K, T, d_yf, LDY, s);
        CK(cudaMemcpyAsync(h_yb.data(), d_yb, (size_t) T * LDY * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(h_yf.data(), d_yf, (size_t) T * LDY * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        const int bd = bit_diffs(h_yb, h_yf, T);
        CHECK(bd == 0, "router gemv_bf16 vs gemv_f32 T=%d bit_diffs=%d", T, bd);
        // the untouched tail of each row (the rows are 1024 apart, the router has N) must stay as it was
        int strays = 0;
        for (int t = 0; t < T; ++t)
            for (int r = N; r < LDY; ++r)
                if (std::memcmp(&h_yb[(size_t) t * LDY + r], &h_yf[(size_t) t * LDY + r], 4) != 0) ++strays;
        CHECK(strays == 0, "router gemv_bf16 T=%d wrote %d values past N", T, strays);
        double max_err = 0.0, sum_abs = 0.0;
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += (double) h_w32[(size_t) r * K + k] * (double) h_x[(size_t) t * K + k];
                max_err = std::max(max_err, std::abs((double) h_yb[(size_t) t * LDY + r] - acc));
                sum_abs += std::abs((double) h_yb[(size_t) t * LDY + r]);
            }
        CHECK(max_err < 1e-3, "router gemv_bf16 T=%d vs FP64 max_err=%g", T, max_err);
        CHECK(sum_abs > 0.0, "router gemv_bf16 T=%d wrote nothing", T);
        std::printf("  [GPU router BF16] T=%d gemv_bf16 vs gemv_f32 bit_diffs=%d fp64_err=%.3e PASS\n", T, bd, max_err);
    }

    // 2. the chunk path (T >= 32): cuBLAS on the widened scratch vs cuBLAS on the F32 weights
    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, s) != CUBLAS_STATUS_SUCCESS) {
        CHECK(false, "cublasCreate / cublasSetStream failed");
        cublasDestroy(blas);
        blas = nullptr;
    }
    if (blas != nullptr) {
        const float one = 1.0f, zero = 0.0f;
        for (int T : {32, 64}) {
            fill_x(T);
            CK(cudaMemsetAsync(d_ys, 0xff, (size_t) T * LDY * 4, s));
            CK(cudaMemsetAsync(d_yf, 0xff, (size_t) T * LDY * 4, s));
            ds4::bf16_widen(d_wb, d_scratch, n, s);
            const cublasStatus_t st1 = cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &one, d_scratch, K, d_x, K, &zero, d_ys, LDY);
            const cublasStatus_t st2 = cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &one, d_w32, K, d_x, K, &zero, d_yf, LDY);
            CHECK(st1 == CUBLAS_STATUS_SUCCESS && st2 == CUBLAS_STATUS_SUCCESS, "router cublasSgemm T=%d status %d / %d", T, (int) st1, (int) st2);
            CK(cudaMemcpyAsync(h_ys.data(), d_ys, (size_t) T * LDY * 4, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(h_yf.data(), d_yf, (size_t) T * LDY * 4, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(h_scratch.data(), d_scratch, n * 4, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            const bool widened = std::memcmp(h_scratch.data(), h_w32.data(), n * 4) == 0;
            CHECK(widened, "router bf16_widen T=%d: the scratch is not the F32 weights", T);
            const int bd = bit_diffs(h_ys, h_yf, T);
            CHECK(bd == 0, "router cuBLAS on the widened scratch vs on F32 weights T=%d bit_diffs=%d", T, bd);
            std::printf("  [GPU router BF16] T=%d cuBLAS(widened scratch) vs cuBLAS(F32) bit_diffs=%d widened=%d PASS\n",
                        T, bd, (int) widened);
        }
        cublasDestroy(blas);
    }

    cudaFree(d_wb); cudaFree(d_w32); cudaFree(d_scratch); cudaFree(d_x);
    cudaFree(d_yb); cudaFree(d_yf); cudaFree(d_ys);
    CK(cudaStreamDestroy(s));
}

void bench_q10_1214() {
    namespace iq = strata::ds4::gguf::iq;

    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
#if defined(STRATA_USE_HIP)
    const char* arch = prop.gcnArchName;
#else
    const char* arch = "cuda";
#endif
    std::printf("\n=== Q1_0 1214 MoE Benchmark (D=5120, FF=2304) on %s (%s) ===\n", prop.name, arch);

    constexpr int D = 5120, FF = 2304, NEXP = 8, GROUPS = 6;
    const size_t gu_rb = (size_t) (D / 128) * 18;
    const size_t dn_rb = (size_t) (FF / 128) * 18;
    const size_t gu_bytes = (size_t) FF * gu_rb;
    const size_t dn_bytes = (size_t) D * dn_rb;
    const size_t off_w1 = 0;
    const size_t off_w3 = (gu_bytes + 255) & ~(size_t) 255;
    const size_t off_w2 = (off_w3 + gu_bytes + 255) & ~(size_t) 255;
    const size_t stride = (off_w2 + dn_bytes + 255) & ~(size_t) 255;

    uint8_t* d_wb = nullptr;
    CK(cudaMalloc(&d_wb, stride * NEXP));
    CK(cudaMemset(d_wb, 0x3c, stride * NEXP));

    {
        constexpr int MAX_T = 8;
        int8_t *d_xq = nullptr, *d_hq = nullptr;
        float *d_xd = nullptr, *d_hd = nullptr, *d_hid = nullptr, *d_part = nullptr;
        unsigned long long* d_grp_ptr = nullptr;
        int *d_grp_start = nullptr, *d_grp_ent = nullptr, *d_n_groups = nullptr;
        CK(cudaMalloc(&d_xq, (size_t) MAX_T * D));
        CK(cudaMalloc(&d_xd, (size_t) MAX_T * (D / 32) * 4));
        CK(cudaMalloc(&d_hq, (size_t) MAX_T * 8 * FF));
        CK(cudaMalloc(&d_hd, (size_t) MAX_T * 8 * (FF / 32) * 4));
        CK(cudaMalloc(&d_hid, (size_t) MAX_T * 8 * FF * 4));
        CK(cudaMalloc(&d_part, (size_t) MAX_T * 8 * D * 4));
        CK(cudaMalloc(&d_grp_ptr, GROUPS * sizeof(unsigned long long)));
        CK(cudaMalloc(&d_grp_start, (GROUPS + 1) * sizeof(int)));
        CK(cudaMalloc(&d_grp_ent, MAX_T * GROUPS * sizeof(int)));
        CK(cudaMalloc(&d_n_groups, sizeof(int)));
        CK(cudaMemset(d_xq, 1, (size_t) MAX_T * D));
        CK(cudaMemset(d_xd, 0x3f, (size_t) MAX_T * (D / 32) * 4));
        CK(cudaMemset(d_hq, 1, (size_t) MAX_T * 8 * FF));
        CK(cudaMemset(d_hd, 0x3f, (size_t) MAX_T * 8 * (FF / 32) * 4));

        std::vector<unsigned long long> h_ptr(GROUPS);
        for (int g = 0; g < GROUPS; ++g) h_ptr[g] = (unsigned long long) (uintptr_t) (d_wb + (size_t) g * stride);
        CK(cudaMemcpy(d_grp_ptr, h_ptr.data(), GROUPS * sizeof(unsigned long long), cudaMemcpyHostToDevice));
        const int ng = GROUPS;
        CK(cudaMemcpy(d_n_groups, &ng, sizeof(int), cudaMemcpyHostToDevice));

        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0));
        CK(cudaEventCreate(&ev1));
        for (int ne : {1, 4, 8}) {
            std::vector<int> h_st(GROUPS + 1), h_ent(GROUPS * ne);
            for (int g = 0; g <= GROUPS; ++g) h_st[g] = g * ne;
            for (int g = 0; g < GROUPS; ++g)
                for (int t = 0; t < ne; ++t) h_ent[g * ne + t] = (t << 3) + g;
            CK(cudaMemcpy(d_grp_start, h_st.data(), (GROUPS + 1) * sizeof(int), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_grp_ent, h_ent.data(), GROUPS * ne * sizeof(int), cudaMemcpyHostToDevice));

            iq::Args a{};
            a.grp_ptr = d_grp_ptr; a.grp_start = d_grp_start; a.grp_ent = d_grp_ent; a.n_groups = d_n_groups;
            a.tr[0] = off_w1; a.tr[1] = off_w3; a.tr[2] = off_w2;
            a.n_embd = D; a.n_ff = FF; a.limit = 7.0f;
            a.xq = d_xq; a.xd = d_xd; a.hq = d_hq; a.hd = d_hd;
            a.h = d_hid; a.part = d_part;
            a.tg = iq::kQ1_0; a.td = iq::kQ1_0;

            for (int i = 0; i < 5; ++i) { iq::gate_up(a, GROUPS, ne, nullptr); iq::down(a, GROUPS, ne, nullptr); }
            CK(cudaDeviceSynchronize());
            constexpr int ITERS = 40;
            CK(cudaEventRecord(ev0));
            for (int i = 0; i < ITERS; ++i) { iq::gate_up(a, GROUPS, ne, nullptr); iq::down(a, GROUPS, ne, nullptr); }
            CK(cudaEventRecord(ev1));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double per_ms = ms / ITERS;
            const double bytes = (double) GROUPS * (2.0 * gu_bytes + dn_bytes);
            std::printf("  [Decode Q1_0 6-exp ne=%d] %.3f ms/layer (%.1f GB/s)\n", ne, per_ms, bytes / (per_ms * 1e6));
        }

        // Also benchmark IQ1_S 6-expert decode (26/40 down layers + 14/40 gate/up layers in 1214!)
        {
            const size_t iq_gu_rb = (size_t) (D / 256) * 50;
            const size_t iq_dn_rb = (size_t) (FF / 256) * 50;
            const size_t iq_gu_bytes = (size_t) FF * iq_gu_rb;
            const size_t iq_dn_bytes = (size_t) D * iq_dn_rb;
            const size_t iq_off1 = 0;
            const size_t iq_off3 = (iq_gu_bytes + 255) & ~(size_t) 255;
            const size_t iq_off2 = (iq_off3 + iq_gu_bytes + 255) & ~(size_t) 255;
            const size_t iq_stride = (iq_off2 + iq_dn_bytes + 255) & ~(size_t) 255;
            uint8_t* d_iqwb = nullptr;
            CK(cudaMalloc(&d_iqwb, iq_stride * NEXP));
            CK(cudaMemset(d_iqwb, 0x3c, iq_stride * NEXP));
            std::vector<unsigned long long> h_iqptr(GROUPS);
            for (int g = 0; g < GROUPS; ++g) h_iqptr[g] = (unsigned long long) (uintptr_t) (d_iqwb + (size_t) g * iq_stride);
            CK(cudaMemcpy(d_grp_ptr, h_iqptr.data(), GROUPS * sizeof(unsigned long long), cudaMemcpyHostToDevice));
            for (int ne : {1, 4, 6, 8}) {
                std::vector<int> h_st(GROUPS + 1), h_ent(GROUPS * ne);
                for (int g = 0; g <= GROUPS; ++g) h_st[g] = g * ne;
                for (int g = 0; g < GROUPS; ++g)
                    for (int t = 0; t < ne; ++t) h_ent[g * ne + t] = (t << 3) + g;
                CK(cudaMemcpy(d_grp_start, h_st.data(), (GROUPS + 1) * sizeof(int), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_grp_ent, h_ent.data(), GROUPS * ne * sizeof(int), cudaMemcpyHostToDevice));
                iq::Args a{};
                a.grp_ptr = d_grp_ptr; a.grp_start = d_grp_start; a.grp_ent = d_grp_ent; a.n_groups = d_n_groups;
                a.tr[0] = iq_off1; a.tr[1] = iq_off3; a.tr[2] = iq_off2;
                a.n_embd = D; a.n_ff = FF; a.limit = 7.0f;
                a.xq = d_xq; a.xd = d_xd; a.hq = d_hq; a.hd = d_hd;
                a.h = d_hid; a.part = d_part;
                a.tg = iq::kIQ1_S; a.td = iq::kIQ1_S;
                for (int i = 0; i < 5; ++i) { iq::gate_up(a, GROUPS, ne, nullptr); iq::down(a, GROUPS, ne, nullptr); }
                CK(cudaDeviceSynchronize());
                constexpr int ITERS = 40;
                CK(cudaEventRecord(ev0));
                for (int i = 0; i < ITERS; ++i) iq::gate_up(a, GROUPS, ne, nullptr);
                CK(cudaEventRecord(ev1));
                CK(cudaEventSynchronize(ev1));
                float ms_gu = 0.0f;
                CK(cudaEventElapsedTime(&ms_gu, ev0, ev1));
                CK(cudaEventRecord(ev0));
                for (int i = 0; i < ITERS; ++i) iq::down(a, GROUPS, ne, nullptr);
                CK(cudaEventRecord(ev1));
                CK(cudaEventSynchronize(ev1));
                float ms_dn = 0.0f;
                CK(cudaEventElapsedTime(&ms_dn, ev0, ev1));
                const double gu_ms = ms_gu / ITERS, dn_ms = ms_dn / ITERS;
                const double bytes = (double) GROUPS * (2.0 * iq_gu_bytes + iq_dn_bytes);
                std::printf("  [Decode IQ1_S 6-exp ne=%d] gu=%.3f dn=%.3f tot=%.3f ms/layer (%.1f GB/s)\n",
                            ne, gu_ms, dn_ms, gu_ms + dn_ms, bytes / ((gu_ms + dn_ms) * 1e6));
            }
            cudaFree(d_iqwb);
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(d_xq); cudaFree(d_xd); cudaFree(d_hq); cudaFree(d_hd);
        cudaFree(d_hid); cudaFree(d_part); cudaFree(d_grp_ptr);
        cudaFree(d_grp_start); cudaFree(d_grp_ent); cudaFree(d_n_groups);
    }

    {
        constexpr int MAX_R = 256;
        const int tot_r = NEXP * MAX_R;
        int *d_b = nullptr, *d_ix = nullptr;
        float *d_xf = nullptr, *d_sy = nullptr;
        uint16_t *d_xf16 = nullptr, *d_h16 = nullptr;
        CK(cudaMalloc(&d_b, (NEXP + 1) * sizeof(int)));
        CK(cudaMalloc(&d_ix, (size_t) tot_r * sizeof(int)));
        CK(cudaMalloc(&d_xf, (size_t) tot_r * D * sizeof(float)));
        CK(cudaMalloc(&d_xf16, (size_t) tot_r * D * sizeof(uint16_t)));
        CK(cudaMalloc(&d_h16, (size_t) tot_r * FF * sizeof(uint16_t)));
        CK(cudaMalloc(&d_sy, (size_t) tot_r * D * sizeof(float)));
        std::vector<int> h_ix(tot_r);
        for (int i = 0; i < tot_r; ++i) h_ix[i] = i;
        CK(cudaMemcpy(d_ix, h_ix.data(), (size_t) tot_r * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_xf, 0x3c, (size_t) tot_r * D * sizeof(float)));
        CK(cudaMemset(d_xf16, 0x3c, (size_t) tot_r * D * sizeof(uint16_t)));

        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0));
        CK(cudaEventCreate(&ev1));
        for (int R : {32, 64, 128, 256}) {
            std::vector<int> h_b(NEXP + 1);
            for (int e = 0; e <= NEXP; ++e) h_b[e] = e * R;
            CK(cudaMemcpy(d_b, h_b.data(), (NEXP + 1) * sizeof(int), cudaMemcpyHostToDevice));
            iq::SetArgs sa{};
            sa.wbase = d_wb; sa.stride = stride;
            sa.tr[0] = off_w1; sa.tr[1] = off_w3; sa.tr[2] = off_w2;
            sa.bounds = d_b; sa.row0 = 0; sa.max_rows = R; sa.n_exp = NEXP;
            sa.n_embd = D; sa.n_ff = FF; sa.limit = 7.0f;
            sa.xf = d_xf; sa.xf16 = d_xf16; sa.idx = d_ix;
            sa.tg = iq::kQ1_0; sa.td = iq::kQ1_0;
            iq::SetArgs sd = sa;
            sa.ldx = D; sa.h = d_h16; sa.ldo = FF;
            sd.xh = d_h16; sd.ldx = FF; sd.y = d_sy; sd.ldo = D;

            for (int mode : {0, 1}) {
                if (mode == 1 && !iq::hipk_force(1)) continue;
                iq::hipk_force(mode);
                const long long b0 = iq::hipk_launches();
                for (int i = 0; i < 3; ++i) { iq::set_gate_up(sa, nullptr); iq::set_down(sd, nullptr); }
                CK(cudaDeviceSynchronize());
                constexpr int ITERS = 15;
                CK(cudaEventRecord(ev0));
                for (int i = 0; i < ITERS; ++i) { iq::set_gate_up(sa, nullptr); iq::set_down(sd, nullptr); }
                CK(cudaEventRecord(ev1));
                CK(cudaEventSynchronize(ev1));
                const long long b1 = iq::hipk_launches();
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                const double per_ms = ms / ITERS;
                const double flops = (double) NEXP * R * (6.0 * D * FF);
                std::printf("  [Prefill Q1_0 8exp x %3d rows | hipk=%d (delta=%lld)] %.3f ms (%.2f TFLOPS)\n",
                            R, mode, (long long) (b1 - b0), per_ms, flops / (per_ms * 1e9));
            }
            iq::hipk_force(-1);
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(d_b); cudaFree(d_ix); cudaFree(d_xf); cudaFree(d_xf16); cudaFree(d_h16); cudaFree(d_sy);
    }
    cudaFree(d_wb);
}

// Regression test for #11671: partial WMMA/packed attention tiles (n_win = 1..15 at query positions 0..14)
// must stay strictly finite and match exact softmax reference n/(n+1) for zero Q/sinks and BF16 window=1.0.
void test_sparse_attn_partial_tile_finite() {
    constexpr int T = 32;
    constexpr int H = 16;
    constexpr int D = 512;
    constexpr int WIN = 64;
    const size_t q_elems = (size_t) T * H * D;
    const size_t win_rows = (size_t) (WIN + T);
    const size_t win_elems = win_rows * D;

    std::vector<uint16_t> h_win(win_elems, 0x3f80u);   // BF16 +1.0f
    float* d_q = nullptr;
    uint16_t* d_win = nullptr;
    uint8_t* d_ckv = nullptr;
    int* d_sel = nullptr;
    float* d_sink = nullptr;
    float* d_out = nullptr;

    CK(cudaMalloc(&d_q, q_elems * sizeof(float)));
    CK(cudaMalloc(&d_win, win_elems * sizeof(uint16_t)));
    CK(cudaMalloc(&d_ckv, 512));
    CK(cudaMalloc(&d_sel, (size_t) T * 16 * sizeof(int)));
    CK(cudaMalloc(&d_sink, (size_t) H * sizeof(float)));
    CK(cudaMalloc(&d_out, q_elems * sizeof(float)));

    CK(cudaMemset(d_q, 0, q_elems * sizeof(float)));
    CK(cudaMemcpy(d_win, h_win.data(), win_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_ckv, 0, 512));
    CK(cudaMemset(d_sel, 0, (size_t) T * 16 * sizeof(int)));
    CK(cudaMemset(d_sink, 0, (size_t) H * sizeof(float)));

    strata::ds4::AttnRows ar{};
    ar.gen = 1;
    ar.p0 = 0;
    ar.t0 = 0;
    ar.win = WIN;
    ar.R = 0;
    ar.kcap = 0;

    std::vector<float> h_out(q_elems, 0.0f);
    for (int iter = 0; iter < 5; ++iter) {
        CK(cudaMemset(d_out, 0x7f, q_elems * sizeof(float)));   // poison output with NaNs before launch
        strata::ds4::sparse_attn(d_q, d_win, d_ckv, d_sel, 16, ar, d_sink, H, D, T,
                                 1.0f / std::sqrt((float) D), d_out, 0, strata::ds4::kKvFp4, 0, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_out.data(), d_out, q_elems * sizeof(float), cudaMemcpyDeviceToHost));
        int nonfinite = 0;
        double max_err = 0.0;
        for (int t = 0; t < T; ++t) {
            const double n = (double) (t + 1);
            const double want = n / (n + 1.0);
            for (int h = 0; h < H; ++h) {
                for (int c = 0; c < D; ++c) {
                    const float v = h_out[((size_t) t * H + h) * D + c];
                    if (!std::isfinite(v)) {
                        ++nonfinite;
                    } else {
                        max_err = std::max(max_err, std::abs((double) v - want));
                    }
                }
            }
        }
        CHECK(nonfinite == 0, "sparse_attn partial-tile iter=%d had %d nonfinite outputs", iter, nonfinite);
        CHECK(max_err < 1e-3, "sparse_attn partial-tile iter=%d max_err=%g (expected < 1e-3)", iter, max_err);
    }

    cudaFree(d_q);
    cudaFree(d_win);
    cudaFree(d_ckv);
    cudaFree(d_sel);
    cudaFree(d_sink);
    cudaFree(d_out);
    std::printf("  [PASS] sparse_attn partial-tile finiteness & accuracy (#11671)\n");
}

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

// Step 4.1 (docs/PLAN-VOLTA.md): the Volta mma.m8n8k4 sparse attention against the scalar kernel it replaces on sm_70.
// The scalar kernel is the reference (F32); the same inputs go through sparse_attn with the new kernel forced on.
void test_sparse_attn_v70_parity(bool quick = false, bool rc = false) {   // rc: the new kernel only, no scalar reference (racecheck)
    namespace attnv70 = strata::ds4::attnv70;
    int dev = 0, maj = 0, min = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev));
    if (maj != 7 || min != 0) {
        std::printf("  [SKIP] sparse_attn v70 parity (sm_%d%d)\n", maj, min);
        return;
    }
    constexpr int D = 512, WIN = 128, R = 4, KCAP = 512, NROWS = 1024;
    const size_t row_bytes = strata::ds4::kv_row_bytes(strata::ds4::kKvFp4, D);
    std::mt19937 rng(20270101);
    std::uniform_real_distribution<float> uq(-2.0f, 2.0f), us(-5.0f, 5.0f), uw(-3.0f, 3.0f);
    std::uniform_int_distribution<int> ui(0, NROWS - 1);

    // random packed rows (finite E4M3 scales, 2^-5 .. 2^5) and BF16 window rows: every case reads the same
    std::vector<uint8_t> h_ckv((size_t) NROWS * row_bytes);
    for (int r = 0; r < NROWS; ++r) {
        uint8_t* row = h_ckv.data() + (size_t) r * row_bytes;
        for (int i = 0; i < 256; ++i) row[i] = (uint8_t) (rng() & 0xff);
        for (int i = 0; i < 32; ++i) row[256 + i] = (uint8_t) (((rng() & 1) << 7) | ((2 + (int) (rng() % 11)) << 3) | (rng() & 7));
    }
    std::vector<uint16_t> h_win((size_t) (WIN + 256) * D);
    for (auto& w : h_win) {
        const float f = uw(rng);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        w = (uint16_t) (u >> 16);
    }
    uint8_t* d_ckv = nullptr;
    uint16_t* d_win = nullptr;
    CK(cudaMalloc(&d_ckv, h_ckv.size()));
    CK(cudaMalloc(&d_win, h_win.size() * sizeof(uint16_t)));
    CK(cudaMemcpy(d_ckv, h_ckv.data(), h_ckv.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_win, h_win.data(), h_win.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    const int Ts[] = {16, 17, 31, 32, 64, 129};
    const int Hs[] = {16, 64};
    const long long P0[] = {0, 3, 127, 5000};   // n_sel 0..32 / 1..33 / 32..64 / 512 (kcap), n_win 1..T / 4..T+3 / 128 / 128
    const int nT = quick ? 1 : 6, nH = quick ? 1 : 2, nP = quick ? 1 : 4;   // --quick: T = 129, H = 64, p0 = 5000 (the widest case)
    const float scale = 1.0f / std::sqrt((float) D);
    int ncase = 0, bad = 0;
    double worst2 = 0.0, worst1 = 0.0;
    for (int iT = 0; iT < nT; ++iT)
        for (int iH = 0; iH < nH; ++iH)
            for (int iP = 0; iP < nP; ++iP) {
                const int T = Ts[quick ? 5 : iT], H = Hs[quick ? 1 : iH];
                const long long p0 = P0[quick ? 3 : iP];
                const size_t n = (size_t) T * H * D;
                std::vector<float> h_q(n), h_sink(H), ref(n), got(n);
                for (auto& x : h_q) x = uq(rng);
                for (auto& x : h_sink) x = us(rng);
                std::vector<int> h_sel((size_t) T * KCAP);
                for (auto& x : h_sel) x = ui(rng);   // duplicates included
                float *d_q = nullptr, *d_sink = nullptr, *d_ref = nullptr, *d_out = nullptr;
                int* d_sel = nullptr;
                CK(cudaMalloc(&d_q, n * sizeof(float)));
                CK(cudaMalloc(&d_sink, h_sink.size() * sizeof(float)));
                CK(cudaMalloc(&d_ref, n * sizeof(float)));
                CK(cudaMalloc(&d_out, n * sizeof(float)));
                CK(cudaMalloc(&d_sel, h_sel.size() * sizeof(int)));
                CK(cudaMemcpy(d_q, h_q.data(), n * sizeof(float), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * sizeof(float), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int), cudaMemcpyHostToDevice));
                strata::ds4::AttnRows ar{};
                ar.gen = 1;
                ar.p0 = p0;
                ar.t0 = 0;
                ar.win = WIN;
                ar.R = R;
                ar.kcap = KCAP;
                auto run = [&](int mode, float* dst) {
                    attnv70::mode_override() = mode;   // 0 scalar, 2 single halves, 3 hi + lo
                    CK(cudaMemset(dst, 0x7f, n * sizeof(float)));
                    strata::ds4::sparse_attn(d_q, d_win, d_ckv, d_sel, KCAP, ar, d_sink, H, D, T, scale, dst, 0,
                                             strata::ds4::kKvFp4, 0, nullptr);
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(got.data(), dst, n * sizeof(float), cudaMemcpyDeviceToHost));
                };
                if (rc) {   // (racecheck: exercise both modes of the new kernel, skip the slow scalar reference and the checks)
                    run(3, d_out);
                    run(2, d_out);
                    ++ncase;
                    cudaFree(d_q);
                    cudaFree(d_sink);
                    cudaFree(d_ref);
                    cudaFree(d_out);
                    cudaFree(d_sel);
                    continue;
                }
                run(0, d_ref);
                ref = got;
                run(3, d_out);
                const double e2 = rel_l2(got, ref);
                int nonfinite = 0;
                for (float v : got) nonfinite += !std::isfinite(v);
                CHECK(nonfinite == 0, "sparse_attn v70 hi+lo T=%d H=%d p0=%lld: %d nonfinite", T, H, p0, nonfinite);
                CHECK(e2 < 5e-6, "sparse_attn v70 hi+lo T=%d H=%d p0=%lld: rel_l2 %.3e (want < 5e-6)", T, H, p0, e2);
                run(2, d_out);
                const double e1 = rel_l2(got, ref);
                nonfinite = 0;
                for (float v : got) nonfinite += !std::isfinite(v);
                CHECK(nonfinite == 0, "sparse_attn v70 single T=%d H=%d p0=%lld: %d nonfinite", T, H, p0, nonfinite);
                CHECK(e1 < 5e-3, "sparse_attn v70 single T=%d H=%d p0=%lld: rel_l2 %.3e (want < 5e-3)", T, H, p0, e1);
                bad += nonfinite;
                worst2 = std::max(worst2, e2);
                worst1 = std::max(worst1, e1);
                ++ncase;
                cudaFree(d_q);
                cudaFree(d_sink);
                cudaFree(d_ref);
                cudaFree(d_out);
                cudaFree(d_sel);
            }
    attnv70::mode_override() = -1;
    cudaFree(d_ckv);
    cudaFree(d_win);
    std::printf("  [GPU sparse_attn v70] %d cases vs the scalar kernel, worst rel_l2: hi+lo %.3e (< 5e-6), single %.3e (< 5e-3)%s\n",
                ncase, worst2, worst1, bad == 0 ? " PASS" : " FAIL");
}

// The same kernel on a prompt-sized shape (--bench): T queries of a chunk at p0, 64 heads, 128 window rows + 512 selected.
void bench_sparse_attn_v70() {
    namespace attnv70 = strata::ds4::attnv70;
    int dev = 0, maj = 0, min = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev));
    if (maj != 7 || min != 0) return;
    constexpr int D = 512, H = 64, WIN = 128, KCAP = 512, NROWS = 2048;
    const size_t row_bytes = strata::ds4::kv_row_bytes(strata::ds4::kKvFp4, D);
    int T = 8192;
    float *d_q = nullptr, *d_out = nullptr;
    while (T > 1024 && (cudaMalloc(&d_q, (size_t) T * H * D * sizeof(float)) != cudaSuccess ||
                        cudaMalloc(&d_out, (size_t) T * H * D * sizeof(float)) != cudaSuccess)) {
        (void) cudaGetLastError();
        if (d_q) cudaFree(d_q);
        if (d_out) cudaFree(d_out);
        d_q = d_out = nullptr;
        T /= 2;
    }
    std::vector<float> h_q((size_t) T * H * D);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = (float) ((i * 2654435761u) & 0xffffu) / 32768.0f - 1.0f;
    CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<uint8_t> h_ckv((size_t) NROWS * row_bytes);
    std::mt19937 rng(41);
    for (int r = 0; r < NROWS; ++r) {
        uint8_t* row = h_ckv.data() + (size_t) r * row_bytes;
        for (int i = 0; i < 256; ++i) row[i] = (uint8_t) (rng() & 0xff);
        for (int i = 0; i < 32; ++i) row[256 + i] = (uint8_t) (((rng() & 1) << 7) | ((2 + (int) (rng() % 11)) << 3) | (rng() & 7));
    }
    std::vector<uint16_t> h_win((size_t) (WIN + T) * D, 0x3c00u);   // at p0 >= win query ta reads the rows ta + 1 .. ta + WIN
    std::vector<int> h_sel((size_t) T * KCAP);
    for (auto& x : h_sel) x = (int) (rng() % NROWS);
    std::vector<float> h_sink(H, 0.0f);
    uint8_t* d_ckv = nullptr;
    uint16_t* d_win = nullptr;
    int* d_sel = nullptr;
    float* d_sink = nullptr;
    CK(cudaMalloc(&d_ckv, h_ckv.size()));
    CK(cudaMalloc(&d_win, h_win.size() * sizeof(uint16_t)));
    CK(cudaMalloc(&d_sel, h_sel.size() * sizeof(int)));
    CK(cudaMalloc(&d_sink, h_sink.size() * sizeof(float)));
    CK(cudaMemcpy(d_ckv, h_ckv.data(), h_ckv.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_win, h_win.data(), h_win.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * sizeof(float), cudaMemcpyHostToDevice));
    strata::ds4::AttnRows ar{};
    ar.gen = 1;
    ar.p0 = 8192;
    ar.t0 = 0;
    ar.win = WIN;
    ar.R = 4;
    ar.kcap = KCAP;
    const float scale = 1.0f / std::sqrt((float) D);
    const double keys = WIN + KCAP;
    std::printf("\n=== sparse_attn (step 4.1): %d queries, %d heads, %.0f keys a query, on device %d ===\n", T, H, keys, dev);
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    const struct { int mode; const char* name; int iters; } runs[] = {
        {-1, "default (env / device)", 20}, {0, "scalar F32 (the old path)", 3}, {2, "mma.m8n8k4 single", 20}, {3, "mma.m8n8k4 hi+lo", 20}};
    for (const auto& r : runs) {
        attnv70::mode_override() = r.mode;
        strata::ds4::sparse_attn(d_q, d_win, d_ckv, d_sel, KCAP, ar, d_sink, H, D, T, scale, d_out, 0, strata::ds4::kKvFp4, 0, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(ev0));
        for (int i = 0; i < r.iters; ++i)
            strata::ds4::sparse_attn(d_q, d_win, d_ckv, d_sel, KCAP, ar, d_sink, H, D, T, scale, d_out, 0, strata::ds4::kKvFp4, 0, nullptr);
        CK(cudaEventRecord(ev1));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        ms /= r.iters;
        const double tflops = (double) T * H * keys * D * 4.0 / (ms * 1e-3) / 1e12;
        std::printf("  %-28s %9.3f ms/call  %7.2f TFLOPS (the 2 x 2 x keys x 512 x T x heads count)\n", r.name, ms, tflops);
    }
    attnv70::mode_override() = -1;
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_q);
    cudaFree(d_out);
    cudaFree(d_ckv);
    cudaFree(d_win);
    cudaFree(d_sel);
    cudaFree(d_sink);
}

// Step 2.2: Volta (sm_70) mma.m8n8k4 Q5_K dense kernel parity (single + grouped wo_a[0..7] + segmented shexp +
// odd nblk = 5/9 + bias/alpha + bit-exact across T=1..16) and 7-shape 1214 microbenchmark.
void test_q5k_v70_tc() {
    namespace iq = strata::ds4::gguf::iq;
    namespace gg = strata::ds4::gguf;

    struct Case {
        const char* name;
        int k, n, nj;
        bool use_bias;
        float alpha;
    };
    const Case cases[] = {
        {"odd_edge", 1280, 131, 1, true, 0.75f},          // nblk=5 (odd), non-mul-16 N, bias+alpha
        {"shexp_dn_small", 2304, 145, 1, false, 1.0f},    // nblk=9 (odd), non-mul-16 N
        {"wo_a_8grp", 4096, 64, 8, false, 1.0f},          // 8 grouped jobs (like wo_a[0..7])
        {"shexp_gu_2seg", 5120, 96, 2, true, 1.25f},      // 2 segmented jobs sharing x (like s1+s3)
        {"wo_b_small", 8192, 80, 1, false, 1.0f},         // nblk=32
    };
    const int ts[] = {1, 2, 4, 6, 8, 9, 12, 16};

    std::mt19937 rng(20270102);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    double worst_rel = 0.0;
    int total_bit_diffs_t = 0;

    for (const Case& cs : cases) {
        const size_t rb = (size_t) (cs.k / 256) * 176u;
        const size_t ld = (rb + 15u) & ~15u;
        const int max_t = 16;

        std::vector<uint8_t> h_w((size_t) cs.nj * (size_t) cs.n * ld, 0);
        for (int j = 0; j < cs.nj; ++j)
            for (int r = 0; r < cs.n; ++r)
                for (int b = 0; b < cs.k / 256; ++b) {
                    uint8_t* p = h_w.data() + ((size_t) j * cs.n + r) * ld + (size_t) b * 176u;
                    const uint16_t d = strata::kernels::f16_from_f32(fdist(rng) * 0.05f);
                    const uint16_t dm = strata::kernels::f16_from_f32(std::abs(fdist(rng)) * 0.02f);
                    std::memcpy(p, &d, 2);
                    std::memcpy(p + 2, &dm, 2);
                    for (int i = 4; i < 176; ++i) p[i] = (uint8_t) bdist(rng);
                }
        std::vector<float> h_x((size_t) cs.nj * (size_t) max_t * (size_t) cs.k);
        for (float& v : h_x) v = fdist(rng);
        std::vector<float> h_bias((size_t) cs.nj * (size_t) cs.n);
        for (float& v : h_bias) v = fdist(rng) * 0.1f;

        uint8_t* d_w = nullptr;
        float *d_x = nullptr, *d_bias = nullptr, *d_y_ref = nullptr, *d_y_v70 = nullptr, *d_y_t1 = nullptr;
        int8_t* d_xq = nullptr;
        float* d_xd = nullptr;
        const size_t y_stride = (size_t) cs.nj * (size_t) cs.n;
        CK(cudaMalloc(&d_w, h_w.size()));
        CK(cudaMalloc(&d_x, h_x.size() * 4));
        CK(cudaMalloc(&d_xq, (size_t) cs.nj * (size_t) max_t * (size_t) cs.k));
        CK(cudaMalloc(&d_xd, (size_t) cs.nj * (size_t) max_t * (size_t) (cs.k / 32) * 4));
        CK(cudaMalloc(&d_bias, h_bias.size() * 4));
        CK(cudaMalloc(&d_y_ref, (size_t) max_t * y_stride * 4));
        CK(cudaMalloc(&d_y_v70, (size_t) max_t * y_stride * 4));
        CK(cudaMalloc(&d_y_t1, y_stride * 4));

        CK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice));
        for (int j = 0; j < cs.nj; ++j) {
            const size_t x_off = (size_t) j * (size_t) max_t * (size_t) cs.k;
            gg::act_q8k(d_x + x_off, max_t, cs.k, d_xq + x_off, d_xd + x_off / 32, 0);
        }

        auto make_jobs = [&](int T, float* yptr) {
            std::vector<iq::MvJob> jobs((size_t) cs.nj);
            for (int j = 0; j < cs.nj; ++j) {
                iq::MvJob jb{};
                jb.w = d_w + (size_t) j * (size_t) cs.n * ld;
                jb.ld = ld;
                jb.type = iq::kQ5_K;
                jb.k = cs.k;
                jb.n = cs.n;
                jb.ncol = T;
                const size_t x_off = (size_t) j * (size_t) max_t * (size_t) cs.k;
                jb.xq = d_xq + x_off;
                jb.xd = d_xd + x_off / 32;
                jb.y = yptr + (size_t) j * (size_t) cs.n;
                jb.ycs = y_stride;
                jb.bias = cs.use_bias ? (d_bias + (size_t) j * (size_t) cs.n) : nullptr;
                jb.alpha = cs.alpha;
                jobs[(size_t) j] = jb;
            }
            return jobs;
        };

        // Capture T=1 v70 output for cross-T bitwise invariance check (col 0 of every T must match T=1 bit-for-bit!).
        iq::q5k_v70_force(2);
        auto j1 = make_jobs(1, d_y_t1);
        CHECK(iq::mv(j1.data(), cs.nj, 0), "q5k_v70 T=1 %s failed", cs.name);
        std::vector<float> h_t1(y_stride);
        CK(cudaMemcpy(h_t1.data(), d_y_t1, y_stride * 4, cudaMemcpyDeviceToHost));

        for (int T : ts) {
            auto jr = make_jobs(T, d_y_ref);
            auto jv = make_jobs(T, d_y_v70);
            iq::q5k_v70_force(0);
            CHECK(iq::mv(jr.data(), cs.nj, 0), "q5k_ref T=%d %s failed", T, cs.name);
            iq::q5k_v70_force(2);
            CHECK(iq::mv(jv.data(), cs.nj, 0), "q5k_v70 T=%d %s failed", T, cs.name);

            std::vector<float> h_ref((size_t) T * y_stride), h_v70((size_t) T * y_stride);
            CK(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_v70.data(), d_y_v70, h_v70.size() * 4, cudaMemcpyDeviceToHost));

            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < h_ref.size(); ++i) {
                const double d = (double) h_v70[i] - (double) h_ref[i];
                num += d * d;
                den += (double) h_ref[i] * (double) h_ref[i];
            }
            const double rel = std::sqrt(num / std::max(den, 1e-30));
            worst_rel = std::max(worst_rel, rel);
            CHECK(rel < 1e-6, "q5k_v70 %s T=%d rel_l2=%.3e (>= 1e-6)", cs.name, T, rel);

            int bdiffs = 0;
            for (size_t i = 0; i < y_stride; ++i)
                if (std::memcmp(&h_v70[i], &h_t1[i], 4) != 0) ++bdiffs;
            total_bit_diffs_t += bdiffs;
            CHECK(bdiffs == 0, "q5k_v70 %s T=%d vs T=1 col0 bit_diffs=%d", cs.name, T, bdiffs);
        }

        cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xd);
        cudaFree(d_bias); cudaFree(d_y_ref); cudaFree(d_y_v70); cudaFree(d_y_t1);
    }
    iq::q5k_v70_force(-1);
    std::printf("  [PASS] Q5_K Volta mma.m8n8k4 TC: 5 shapes x 8 T (1..16) worst rel_l2=%.3e, cross-T bit_diffs=%d\n",
                worst_rel, total_bit_diffs_t);
}

void bench_q5k_v70_1214() {
    namespace iq = strata::ds4::gguf::iq;
    namespace gg = strata::ds4::gguf;

    struct Shape {
        const char* name;
        int k, n, nj;
    };
    const Shape shapes[] = {
        {"attn_q_b  1280x32768", 1280, 32768, 1},
        {"wo_a    8x4096x1024 ", 4096, 1024, 8},
        {"wo_b      8192x5120 ", 8192, 5120, 1},
        {"shexp_gu 2x5120x2304", 5120, 2304, 2},
        {"shexp_dn  2304x5120 ", 2304, 5120, 1},
        {"lm_head  5120x129280", 5120, 129280, 1},
        {"engram_kv 6144x25600", 6144, 25600, 1},
    };
    const int ts[] = {1, 2, 4, 6, 8, 16};
    std::printf("\n=== Q5_K Volta TC vs legacy dp4a microbenchmark (DeepSeek-1214 shapes) ===\n");
    std::printf("%-21s | %2s | %9s | %9s | %7s | %7s\n", "shape", "T", "dp4a ms", "v70TC ms", "speedup", "v70 GB/s");
    std::printf("------------------------------------------------------------------------\n");

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    for (const Shape& sh : shapes) {
        const size_t rb = (size_t) (sh.k / 256) * 176u;
        const size_t ld = (rb + 15u) & ~15u;
        const size_t wbytes = (size_t) sh.nj * (size_t) sh.n * ld;
        const size_t y_stride = (size_t) sh.nj * (size_t) sh.n;
        const int max_t = 16;

        uint8_t* d_w = nullptr;
        float *d_x = nullptr, *d_y = nullptr, *d_xd = nullptr;
        int8_t* d_xq = nullptr;
        CK(cudaMalloc(&d_w, wbytes));
        CK(cudaMemset(d_w, 0x35, wbytes));
        CK(cudaMalloc(&d_x, (size_t) sh.nj * (size_t) max_t * (size_t) sh.k * 4));
        CK(cudaMemset(d_x, 0, (size_t) sh.nj * (size_t) max_t * (size_t) sh.k * 4));
        CK(cudaMalloc(&d_xq, (size_t) sh.nj * (size_t) max_t * (size_t) sh.k));
        CK(cudaMalloc(&d_xd, (size_t) sh.nj * (size_t) max_t * (size_t) (sh.k / 32) * 4));
        CK(cudaMalloc(&d_y, (size_t) max_t * y_stride * 4));
        for (int j = 0; j < sh.nj; ++j) {
            const size_t x_off = (size_t) j * (size_t) max_t * (size_t) sh.k;
            gg::act_q8k(d_x + x_off, max_t, sh.k, d_xq + x_off, d_xd + x_off / 32, 0);
        }

        for (int T : ts) {
            std::vector<iq::MvJob> jobs((size_t) sh.nj);
            for (int j = 0; j < sh.nj; ++j) {
                iq::MvJob jb{};
                jb.w = d_w + (size_t) j * (size_t) sh.n * ld;
                jb.ld = ld;
                jb.type = iq::kQ5_K;
                jb.k = sh.k;
                jb.n = sh.n;
                jb.ncol = T;
                const size_t x_off = (size_t) j * (size_t) max_t * (size_t) sh.k;
                jb.xq = d_xq + x_off;
                jb.xd = d_xd + x_off / 32;
                jb.y = d_y + (size_t) j * (size_t) sh.n;
                jb.ycs = y_stride;
                jobs[(size_t) j] = jb;
            }
            const int iters = (sh.n >= 100000) ? 30 : 120;
            auto measure = [&](int mode) {
                iq::q5k_v70_force(mode);
                for (int i = 0; i < 10; ++i) iq::mv(jobs.data(), sh.nj, 0);
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(e0, 0));
                for (int i = 0; i < iters; ++i) iq::mv(jobs.data(), sh.nj, 0);
                CK(cudaEventRecord(e1, 0));
                CK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                return ms / (float) iters;
            };
            const float ms_old = measure(0);
            const float ms_new = measure(2);
            const double gbps = ((double) wbytes / 1e9) / (ms_new / 1e3);
            std::printf("%-21s | %2d | %9.4f | %9.4f | %6.2fx | %7.1f\n",
                        sh.name, T, ms_old, ms_new, ms_old / ms_new, gbps);
        }
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xd); cudaFree(d_y);
    }
    iq::q5k_v70_force(-1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

// ============================================================================
// Step 3.1: Volta sm_70 MoE decode (IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S)
//           + mx_combine_v70 + mx_wait_flag + moe_win_group_v70 + route_publish
// ============================================================================
void test_moe_v70() {
    namespace iq = strata::ds4::gguf::iq;
    namespace gg = strata::ds4::gguf;
    namespace ds4 = strata::ds4;
    namespace glmf = strata::dsv41k::glmf;
    namespace x3 = strata::dsv41k::exl3;

    // 1. Parity for all 5 IQ1_M routed expert types: gate_up + down (legacy mode=0 vs v70 mode=1)
    //    Includes odd nblk=3 (n_ff=768 -> odd rows have off=2, even rows off=0!) and even nblk=4 (n_embd=1024),
    //    mixed group sizes ne in {1, 2, 3, 6}, 0-group edge case, and single-token grp_ptr==nullptr path.
    const int types[5] = {iq::kIQ1_S, iq::kIQ1_M, iq::kIQ2_XXS, iq::kIQ2_XS, iq::kIQ2_S};
    std::mt19937 rng(314159);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    double worst_gu_l2 = 0.0, worst_dn_l2 = 0.0;
    for (int ti = 0; ti < 5; ++ti) {
        const int type = types[ti];
        const int D = 1024, FF = 768;  // D/256=4 (even), FF/256=3 (odd -> tests both off==0 and off==2!)
        const int NEXP = 6, T = 6;
        const size_t gu_rb = iq::row_bytes(type, D);
        const size_t dn_rb = iq::row_bytes(type, FF);
        const size_t gu_bytes = (size_t) FF * gu_rb;
        const size_t dn_bytes = (size_t) D * dn_rb;
        const size_t off_w1 = 0;
        const size_t off_w3 = (gu_bytes + 255) & ~(size_t) 255;
        const size_t off_w2 = (off_w3 + gu_bytes + 255) & ~(size_t) 255;
        const size_t stride = (off_w2 + dn_bytes + 255) & ~(size_t) 255;

        std::vector<uint8_t> h_wb(stride * NEXP);
        for (auto& b : h_wb) b = (uint8_t) byte_dist(rng);
        // Sanitize fp16 d fields (avoid NaN/Inf exponents 0x7c00..0x7fff / 0xfc00..0xffff)
        const int bsz = iq::block_bytes(type);
        if (type != iq::kIQ1_M) {
            for (int e = 0; e < NEXP; ++e) {
                for (size_t off : {off_w1, off_w3}) {
                    for (int r = 0; r < FF; ++r) {
                        for (int b = 0; b < D / 256; ++b) {
                            uint8_t* p = h_wb.data() + (size_t) e * stride + off + (size_t) r * gu_rb + (size_t) b * bsz;
                            uint16_t d16 = (uint16_t) ((p[0] | (p[1] << 8)) & 0x3bffu);
                            p[0] = (uint8_t) (d16 & 0xffu);
                            p[1] = (uint8_t) (d16 >> 8);
                        }
                    }
                }
                for (int r = 0; r < D; ++r) {
                    for (int b = 0; b < FF / 256; ++b) {
                        uint8_t* p = h_wb.data() + (size_t) e * stride + off_w2 + (size_t) r * dn_rb + (size_t) b * bsz;
                        uint16_t d16 = (uint16_t) ((p[0] | (p[1] << 8)) & 0x3bffu);
                        p[0] = (uint8_t) (d16 & 0xffu);
                        p[1] = (uint8_t) (d16 >> 8);
                    }
                }
            }
        } else {
            // IQ1_M: top nibbles of scales[0..3] encode fp16 d; mask bit 14 of d (bit 14 in scales[3] = b[55] bit 6)
            for (int e = 0; e < NEXP; ++e) {
                for (size_t off : {off_w1, off_w3})
                    for (int r = 0; r < FF; ++r)
                        for (int b = 0; b < D / 256; ++b)
                            h_wb[(size_t) e * stride + off + (size_t) r * gu_rb + (size_t) b * bsz + 55] &= 0x3fu;
                for (int r = 0; r < D; ++r)
                    for (int b = 0; b < FF / 256; ++b)
                        h_wb[(size_t) e * stride + off_w2 + (size_t) r * dn_rb + (size_t) b * bsz + 55] &= 0x3fu;
            }
        }

        std::vector<float> h_x((size_t) T * D);
        for (auto& v : h_x) v = fdist(rng);

        uint8_t* d_wb = nullptr;
        float *d_x = nullptr, *d_xd = nullptr, *d_hd = nullptr, *d_h0 = nullptr, *d_h1 = nullptr, *d_p0 = nullptr, *d_p1 = nullptr;
        int8_t *d_xq = nullptr, *d_hq = nullptr;
        unsigned long long* d_grp_ptr = nullptr;
        int *d_grp_start = nullptr, *d_grp_ent = nullptr, *d_n_groups = nullptr;
        CK(cudaMalloc(&d_wb, h_wb.size()));
        CK(cudaMemcpy(d_wb, h_wb.data(), h_wb.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_x, (size_t) T * D * 4));
        CK(cudaMemcpy(d_x, h_x.data(), (size_t) T * D * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_xq, (size_t) T * D));
        CK(cudaMalloc(&d_xd, (size_t) T * (D / 32) * 4));
        CK(cudaMalloc(&d_hq, (size_t) T * 8 * FF));
        CK(cudaMalloc(&d_hd, (size_t) T * 8 * (FF / 32) * 4));
        CK(cudaMalloc(&d_h0, (size_t) T * 8 * FF * 4));
        CK(cudaMalloc(&d_h1, (size_t) T * 8 * FF * 4));
        CK(cudaMalloc(&d_p0, (size_t) T * 8 * D * 4));
        CK(cudaMalloc(&d_p1, (size_t) T * 8 * D * 4));
        CK(cudaMalloc(&d_grp_ptr, NEXP * sizeof(unsigned long long)));
        CK(cudaMalloc(&d_grp_start, (NEXP + 1) * sizeof(int)));
        CK(cudaMalloc(&d_grp_ent, T * 8 * sizeof(int)));
        CK(cudaMalloc(&d_n_groups, sizeof(int)));

        gg::act_q8k(d_x, T, D, d_xq, d_xd, 0);

        // Mixed group sizes: grp0=1, grp1=2, grp2=3, grp3=6, grp4=1 (total 13 entries across 5 active groups, 1 unused)
        const int ng = 5;
        std::vector<unsigned long long> gp(ng);
        for (int g = 0; g < ng; ++g) gp[g] = (unsigned long long) (uintptr_t) (d_wb + (size_t) g * stride);
        const std::vector<int> gst = {0, 1, 3, 6, 12, 13};
        const std::vector<int> gent = {
            (0 << 3) | 0,
            (0 << 3) | 1, (2 << 3) | 1,
            (1 << 3) | 2, (3 << 3) | 2, (5 << 3) | 2,
            (0 << 3) | 3, (1 << 3) | 3, (2 << 3) | 3, (3 << 3) | 3, (4 << 3) | 3, (5 << 3) | 3,
            (4 << 3) | 4
        };
        CK(cudaMemcpy(d_grp_ptr, gp.data(), (size_t) ng * sizeof(unsigned long long), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_grp_start, gst.data(), (size_t) (ng + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_grp_ent, gent.data(), gent.size() * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_n_groups, &ng, sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_h0, 0, (size_t) T * 8 * FF * 4));
        CK(cudaMemset(d_h1, 0, (size_t) T * 8 * FF * 4));
        CK(cudaMemset(d_p0, 0, (size_t) T * 8 * D * 4));
        CK(cudaMemset(d_p1, 0, (size_t) T * 8 * D * 4));

        iq::Args a{};
        a.grp_ptr = d_grp_ptr; a.grp_start = d_grp_start; a.grp_ent = d_grp_ent; a.n_groups = d_n_groups;
        a.tr[0] = off_w1; a.tr[1] = off_w3; a.tr[2] = off_w2;
        a.n_embd = D; a.n_ff = FF; a.limit = 7.0f;
        a.xq = d_xq; a.xd = d_xd; a.hq = d_hq; a.hd = d_hd;
        a.tg = type; a.td = type;

        // Legacy mode=0
        iq::moe_v70_force(0);
        a.h = d_h0; a.part = d_p0;
        CHECK(iq::gate_up(a, T * 6, T, 0), "legacy gate_up %s", iq::name(type));
        gg::act_q8k(d_h0, T * 8, FF, d_hq, d_hd, 0);
        CHECK(iq::down(a, T * 6, T, 0), "legacy down %s", iq::name(type));

        // Volta v70 mode=1 (uses exact same quantized hq/hd for clean down isolation)
        iq::moe_v70_force(1);
        a.h = d_h1; a.part = d_p1;
        CHECK(iq::gate_up(a, T * 6, T, 0), "v70 gate_up %s", iq::name(type));
        CHECK(iq::down(a, T * 6, T, 0), "v70 down %s", iq::name(type));
        CK(cudaDeviceSynchronize());

        std::vector<float> h0((size_t) T * 8 * FF), h1((size_t) T * 8 * FF);
        std::vector<float> p0((size_t) T * 8 * D), p1((size_t) T * 8 * D);
        CK(cudaMemcpy(h0.data(), d_h0, h0.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h1.data(), d_h1, h1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(p0.data(), d_p0, p0.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(p1.data(), d_p1, p1.size() * 4, cudaMemcpyDeviceToHost));

        auto rel_l2 = [](const std::vector<float>& ref, const std::vector<float>& got) {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                double d = (double) got[i] - (double) ref[i];
                num += d * d;
                den += (double) ref[i] * (double) ref[i];
            }
            return std::sqrt(num / std::max(den, 1e-30));
        };
        const double gu_l2 = rel_l2(h0, h1);
        const double dn_l2 = rel_l2(p0, p1);
        worst_gu_l2 = std::max(worst_gu_l2, gu_l2);
        worst_dn_l2 = std::max(worst_dn_l2, dn_l2);
        CHECK(gu_l2 < 1e-6, "MoE v70 gate_up %s rel_l2=%.3e >= 1e-6", iq::name(type), gu_l2);
        CHECK(dn_l2 < 1e-6, "MoE v70 down %s rel_l2=%.3e >= 1e-6", iq::name(type), dn_l2);

        // Edge case: ng == 0 (all CPU-lane picks)
        const int ng0 = 0;
        CK(cudaMemcpy(d_n_groups, &ng0, sizeof(int), cudaMemcpyHostToDevice));
        CHECK(iq::gate_up(a, T * 6, T, 0), "v70 gate_up ng=0 %s", iq::name(type));
        CHECK(iq::down(a, T * 6, T, 0), "v70 down ng=0 %s", iq::name(type));
        CK(cudaDeviceSynchronize());

        // Single-token grp_ptr==nullptr path (with mixed 0ull CPU-lane and VRAM pointers)
        unsigned long long* d_plan = nullptr;
        CK(cudaMalloc(&d_plan, 6 * sizeof(unsigned long long)));
        std::vector<unsigned long long> h_plan = {
            gp[0], 0ull, gp[1], 0ull, gp[2], gp[3]
        };
        CK(cudaMemcpy(d_plan, h_plan.data(), 6 * sizeof(unsigned long long), cudaMemcpyHostToDevice));
        a.grp_ptr = nullptr; a.plan_ptr = d_plan;
        CK(cudaMemset(d_h0, 0, (size_t) 6 * FF * 4));
        CK(cudaMemset(d_h1, 0, (size_t) 6 * FF * 4));
        CK(cudaMemset(d_p0, 0, (size_t) 6 * D * 4));
        CK(cudaMemset(d_p1, 0, (size_t) 6 * D * 4));
        iq::moe_v70_force(0); a.h = d_h0; a.part = d_p0;
        CHECK(iq::gate_up(a, 6, 1, 0), "legacy tok gate_up %s", iq::name(type));
        CHECK(iq::down(a, 6, 1, 0), "legacy tok down %s", iq::name(type));
        iq::moe_v70_force(1); a.h = d_h1; a.part = d_p1;
        CHECK(iq::gate_up(a, 6, 1, 0), "v70 tok gate_up %s", iq::name(type));
        CHECK(iq::down(a, 6, 1, 0), "v70 tok down %s", iq::name(type));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h0.data(), d_h0, (size_t) 6 * FF * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h1.data(), d_h1, (size_t) 6 * FF * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(p0.data(), d_p0, (size_t) 6 * D * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(p1.data(), d_p1, (size_t) 6 * D * 4, cudaMemcpyDeviceToHost));
        h0.resize((size_t) 6 * FF); h1.resize((size_t) 6 * FF);
        p0.resize((size_t) 6 * D);  p1.resize((size_t) 6 * D);
        CHECK(rel_l2(h0, h1) < 1e-6, "MoE v70 tok gate_up %s rel_l2=%.3e", iq::name(type), rel_l2(h0, h1));
        CHECK(rel_l2(p0, p1) < 1e-6, "MoE v70 tok down %s rel_l2=%.3e", iq::name(type), rel_l2(p0, p1));

        cudaFree(d_plan);
        cudaFree(d_wb); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xd);
        cudaFree(d_hq); cudaFree(d_hd); cudaFree(d_h0); cudaFree(d_h1);
        cudaFree(d_p0); cudaFree(d_p1); cudaFree(d_grp_ptr);
        cudaFree(d_grp_start); cudaFree(d_grp_ent); cudaFree(d_n_groups);
    }
    std::printf("  [PASS] MoE v70 decode (5 types: IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S, mixed ne + off=0/2 + T=1 + ng=0): worst gu=%.3e dn=%.3e\n",
                worst_gu_l2, worst_dn_l2);

    // 2. Bit-exactness of win_experts_finish (mx_wait_flag_kernel + mx_combine_v70_kernel) with pinned host Resp
    {
        const int T = 6, K = 6, D = 5120;
        ds4::Resp* h_resp = nullptr;
        CK(cudaHostAlloc((void**) &h_resp, sizeof(ds4::Resp), cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(h_resp, 0, sizeof(ds4::Resp));
        h_resp->seq = 42u;
        for (int t = 0; t < T; ++t) {
            h_resp->cpu[t] = (t == 1 || t == 4) ? 1 : 0;
            for (int r = 0; r < D; ++r) h_resp->part[t][r] = fdist(rng);
        }
        std::vector<unsigned long long> h_plan((size_t) T * 8, 0ull);
        std::vector<float> h_w((size_t) T * 8, 0.0f);
        std::vector<float> h_part((size_t) T * 8 * D), h_sh((size_t) T * D);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < K; ++i) {
                h_plan[(size_t) t * 8 + i] = ((t + i) % 5 == 0) ? 0ull : (unsigned long long) (0x1000 + i * 256);
                h_w[(size_t) t * 8 + i] = 0.1f * (float) (i + 1);
            }
        for (auto& v : h_part) v = fdist(rng);
        for (auto& v : h_sh) v = fdist(rng);

        unsigned long long* d_plan = nullptr;
        float *d_w = nullptr, *d_part = nullptr, *d_sh = nullptr, *d_out0 = nullptr, *d_out1 = nullptr;
        CK(cudaMalloc(&d_plan, h_plan.size() * sizeof(unsigned long long)));
        CK(cudaMalloc(&d_w, h_w.size() * 4));
        CK(cudaMalloc(&d_part, h_part.size() * 4));
        CK(cudaMalloc(&d_sh, h_sh.size() * 4));
        CK(cudaMalloc(&d_out0, (size_t) T * D * 4));
        CK(cudaMalloc(&d_out1, (size_t) T * D * 4));
        CK(cudaMemcpy(d_plan, h_plan.data(), h_plan.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_part, h_part.data(), h_part.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sh, h_sh.data(), h_sh.size() * 4, cudaMemcpyHostToDevice));

        x3::WinArgs wa{};
        wa.plan_ptr = d_plan; wa.plan_w = d_w;
        wa.part = d_part;
        wa.cpu_part = &h_resp->part[0][0];
        wa.cpu_stride = ds4::kMaxDim;
        wa.cpu_flag = h_resp->cpu;
        wa.wait_ptr = &h_resp->seq;
        wa.wait_val = 42u;
        wa.sh_out = d_sh;
        wa.out_stride = (size_t) D;
        wa.T = T; wa.k = K; wa.n_embd = D;

        iq::moe_v70_force(0); wa.out = d_out0;
        gg::win_experts_finish(wa, 0);
        iq::moe_v70_force(1); wa.out = d_out1;
        gg::win_experts_finish(wa, 0);
        CK(cudaDeviceSynchronize());

        std::vector<uint32_t> b0((size_t) T * D), b1((size_t) T * D);
        CK(cudaMemcpy(b0.data(), d_out0, b0.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b1.data(), d_out1, b1.size() * 4, cudaMemcpyDeviceToHost));
        int diffs = 0;
        for (size_t i = 0; i < b0.size(); ++i) if (b0[i] != b1[i]) ++diffs;
        CHECK(diffs == 0, "mx_combine_v70 bit_diffs=%d (expected 0)", diffs);
        std::printf("  [PASS] win_experts_finish (mx_wait_flag + mx_combine_v70, T=%d, D=%d, pinned Resp): bit_diffs=%d\n",
                    T, D, diffs);

        cudaFree(d_plan); cudaFree(d_w); cudaFree(d_part); cudaFree(d_sh); cudaFree(d_out0); cudaFree(d_out1);
        cudaFreeHost(h_resp);
    }

    // 3. Exactness of moe_win_group (parallel 128-thread v70 vs CPU reference)
    {
        unsigned long long *d_plan = nullptr, *d_gptr = nullptr;
        int *d_gst = nullptr, *d_gent = nullptr, *d_ng = nullptr;
        CK(cudaMalloc(&d_plan, 128 * sizeof(unsigned long long)));
        CK(cudaMalloc(&d_gptr, 128 * sizeof(unsigned long long)));
        CK(cudaMalloc(&d_gst, 129 * sizeof(int)));
        CK(cudaMalloc(&d_gent, 128 * sizeof(int)));
        CK(cudaMalloc(&d_ng, sizeof(int)));

        for (int T : {1, 4, 6, 16}) {
            const int K = 6;
            std::vector<unsigned long long> hp((size_t) T * 8, 0ull);
            std::uniform_int_distribution<int> edist(0, 14);
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < K; ++i) {
                    int id = edist(rng);
                    hp[(size_t) t * 8 + i] = (id == 0) ? 0ull : (unsigned long long) (0x10000 + id * 4096);
                }
            // CPU oracle
            std::vector<unsigned long long> r_gp;
            std::vector<int> r_cnt, r_gof((size_t) T * 8, -1);
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < 8; ++i) {
                    const int e = t * 8 + i;
                    const unsigned long long p = i < K ? hp[e] : 0ull;
                    if (p == 0ull) continue;
                    int g = 0;
                    while (g < (int) r_gp.size() && r_gp[g] != p) ++g;
                    if (g == (int) r_gp.size()) { r_gp.push_back(p); r_cnt.push_back(0); }
                    ++r_cnt[g];
                    r_gof[e] = g;
                }
            const int r_ng = (int) r_gp.size();
            std::vector<int> r_gst(r_ng + 1, 0), fill(r_ng + 1, 0);
            for (int g = 0; g < r_ng; ++g) { r_gst[g + 1] = r_gst[g] + r_cnt[g]; fill[g] = r_gst[g]; }
            std::vector<int> r_gent(r_gst[r_ng]);
            for (int e = 0; e < T * 8; ++e) if (r_gof[e] >= 0) r_gent[fill[r_gof[e]]++] = e;

            CK(cudaMemcpy(d_plan, hp.data(), (size_t) T * 8 * sizeof(unsigned long long), cudaMemcpyHostToDevice));
            glmf::MoeWin mw{};
            mw.plan_ptr = d_plan; mw.grp_ptr = d_gptr; mw.grp_start = d_gst; mw.grp_ent = d_gent; mw.n_groups = d_ng;
            mw.T = T; mw.k = K;
            glmf::moe_win_group(mw, 0);
            CK(cudaDeviceSynchronize());

            int g_ng = -1;
            CK(cudaMemcpy(&g_ng, d_ng, sizeof(int), cudaMemcpyDeviceToHost));
            CHECK(g_ng == r_ng, "moe_win_group T=%d ng=%d expected %d", T, g_ng, r_ng);
            if (g_ng == r_ng && r_ng > 0) {
                std::vector<unsigned long long> g_gp(r_ng);
                std::vector<int> g_gst(r_ng + 1), g_gent(r_gst[r_ng]);
                CK(cudaMemcpy(g_gp.data(), d_gptr, (size_t) r_ng * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(g_gst.data(), d_gst, (size_t) (r_ng + 1) * sizeof(int), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(g_gent.data(), d_gent, (size_t) r_gst[r_ng] * sizeof(int), cudaMemcpyDeviceToHost));
                CHECK(g_gp == r_gp, "moe_win_group T=%d grp_ptr mismatch", T);
                CHECK(g_gst == r_gst, "moe_win_group T=%d grp_start mismatch", T);
                CHECK(g_gent == r_gent, "moe_win_group T=%d grp_ent mismatch", T);
            }
        }
        std::printf("  [PASS] moe_win_group_v70 (T=1,4,6,16, duplicates + CPU misses): exact match\n");
        cudaFree(d_plan); cudaFree(d_gptr); cudaFree(d_gst); cudaFree(d_gent); cudaFree(d_ng);
    }

    // 4. Exactness of route_publish (float4 PCIe x copy + single-fence publish_v70_kernel)
    {
        const int T = 6, N = 384, K = 6, D = 5120;
        ds4::Req* h_req = nullptr;
        CK(cudaHostAlloc((void**) &h_req, sizeof(ds4::Req), cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(h_req, 0, sizeof(ds4::Req));

        std::vector<float> h_log((size_t) T * 1024, -10.0f), h_bias(N), h_x((size_t) T * D);
        std::vector<unsigned long long> h_vram(N, 0ull);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < N; ++i) h_log[(size_t) t * 1024 + i] = fdist(rng) * 3.0f;
        for (int i = 0; i < N; ++i) {
            h_bias[i] = fdist(rng) * 0.1f;
            h_vram[i] = (i % 7 == 0) ? 0ull : (unsigned long long) (0x20000 + i * 4096);
        }
        for (auto& v : h_x) v = fdist(rng);

        float *d_log = nullptr, *d_bias = nullptr, *d_x = nullptr, *d_w = nullptr;
        unsigned long long *d_vram = nullptr, *d_plan = nullptr;
        int* d_idx = nullptr;
        CK(cudaMalloc(&d_log, h_log.size() * 4));
        CK(cudaMalloc(&d_bias, h_bias.size() * 4));
        CK(cudaMalloc(&d_x, h_x.size() * 4));
        CK(cudaMalloc(&d_vram, h_vram.size() * sizeof(unsigned long long)));
        CK(cudaMalloc(&d_idx, (size_t) T * ds4::kPicks * sizeof(int)));
        CK(cudaMalloc(&d_w, (size_t) T * ds4::kPicks * 4));
        CK(cudaMalloc(&d_plan, (size_t) T * ds4::kPicks * sizeof(unsigned long long)));
        CK(cudaMemcpy(d_log, h_log.data(), h_log.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vram, h_vram.data(), h_vram.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));

        ds4::route_publish(d_log, d_bias, N, K, T, 2.5f, d_vram, d_x, D, d_idx, d_w, d_plan, h_req, 777u, 0, nullptr, 0u, 8, 6);
        CK(cudaDeviceSynchronize());

        CHECK(h_req->seq == 777u && h_req->T == T && h_req->na[0] == 8 && h_req->na[1] == 6,
              "route_publish header mismatch seq=%u T=%d na=%d,%d", h_req->seq, h_req->T, h_req->na[0], h_req->na[1]);
        int x_diffs = 0;
        for (int t = 0; t < T; ++t) {
            bool on_cpu = false;
            for (int r = 0; r < K; ++r)
                if (h_vram[h_req->ids[t][r]] == 0ull) on_cpu = true;
            if (on_cpu) {
                for (int i = 0; i < D; ++i)
                    if (h_req->x[t][i] != h_x[(size_t) t * D + i]) ++x_diffs;
            }
        }
        CHECK(x_diffs == 0, "route_publish float4 req->x diffs=%d", x_diffs);
        std::printf("  [PASS] route_publish + publish_v70 (T=%d, N=%d, D=%d, pinned Req): x_diffs=%d\n", T, N, D, x_diffs);

        cudaFree(d_log); cudaFree(d_bias); cudaFree(d_x); cudaFree(d_vram);
        cudaFree(d_idx); cudaFree(d_w); cudaFree(d_plan);
        cudaFreeHost(h_req);
    }

    iq::moe_v70_force(-1);
}

void bench_moe_v70_1214() {
    namespace iq = strata::ds4::gguf::iq;
    namespace gg = strata::ds4::gguf;
    namespace ds4 = strata::ds4;
    namespace glmf = strata::dsv41k::glmf;
    namespace x3 = strata::dsv41k::exl3;

    constexpr int D = 5120, FF = 2304, T = 6, K = 6, NG = 20;
    // Realistic IQ1_M T=6 verify window: 20 distinct VRAM experts, 36 total picks:
    // 12x ne=1, 4x ne=2, 2x ne=3, 2x ne=5 -> sum = 12 + 8 + 6 + 10 = 36 picks!
    const int counts[NG] = {5, 5, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    std::vector<int> h_gst(NG + 1, 0), h_gent;
    int tok_slot[T] = {0, 0, 0, 0, 0, 0};
    for (int g = 0; g < NG; ++g) {
        h_gst[g] = (int) h_gent.size();
        for (int j = 0; j < counts[g]; ++j) {
            int t = (g + j) % T;
            while (tok_slot[t] >= K) t = (t + 1) % T;
            h_gent.push_back((t << 3) | tok_slot[t]++);
        }
    }
    h_gst[NG] = (int) h_gent.size();

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    int8_t *d_xq = nullptr, *d_hq = nullptr;
    float *d_xd = nullptr, *d_hd = nullptr, *d_hid = nullptr, *d_part = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int *d_grp_start = nullptr, *d_grp_ent = nullptr, *d_n_groups = nullptr;
    CK(cudaMalloc(&d_xq, (size_t) T * D));
    CK(cudaMalloc(&d_xd, (size_t) T * (D / 32) * 4));
    CK(cudaMalloc(&d_hq, (size_t) T * 8 * FF));
    CK(cudaMalloc(&d_hd, (size_t) T * 8 * (FF / 32) * 4));
    CK(cudaMalloc(&d_hid, (size_t) T * 8 * FF * 4));
    CK(cudaMalloc(&d_part, (size_t) T * 8 * D * 4));
    CK(cudaMalloc(&d_grp_ptr, NG * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_grp_start, (NG + 1) * sizeof(int)));
    CK(cudaMalloc(&d_grp_ent, h_gent.size() * sizeof(int)));
    CK(cudaMalloc(&d_n_groups, sizeof(int)));
    CK(cudaMemset(d_xq, 1, (size_t) T * D));
    CK(cudaMemset(d_xd, 0x3f, (size_t) T * (D / 32) * 4));
    CK(cudaMemset(d_hq, 1, (size_t) T * 8 * FF));
    CK(cudaMemset(d_hd, 0x3f, (size_t) T * 8 * (FF / 32) * 4));
    CK(cudaMemcpy(d_grp_start, h_gst.data(), (NG + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_grp_ent, h_gent.data(), h_gent.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_n_groups, &NG, sizeof(int), cudaMemcpyHostToDevice));

    std::printf("\n=== Step 3.1 MoE Decode Microbenchmark (DeepSeek-1214 IQ1_M: T=6, 20 experts, mixed ne=1..5) ===\n");
    std::printf("%-14s | %9s | %9s | %7s | %8s | %9s | %9s | %7s | %8s\n",
                "Type", "GU_old us", "GU_v70 us", "Speedup", "GB/s", "DN_old us", "DN_v70 us", "Speedup", "GB/s");
    std::printf("---------------+-----------+-----------+---------+----------+-----------+-----------+---------+---------\n");

    for (int type : {iq::kIQ1_S, iq::kIQ2_XXS, iq::kIQ2_S, iq::kIQ1_M, iq::kIQ2_XS}) {
        const size_t gu_rb = iq::row_bytes(type, D);
        const size_t dn_rb = iq::row_bytes(type, FF);
        const size_t gu_bytes = (size_t) FF * gu_rb;
        const size_t dn_bytes = (size_t) D * dn_rb;
        const size_t off1 = 0;
        const size_t off3 = (gu_bytes + 255) & ~(size_t) 255;
        const size_t off2 = (off3 + gu_bytes + 255) & ~(size_t) 255;
        const size_t stride = (off2 + dn_bytes + 255) & ~(size_t) 255;

        uint8_t* d_wb = nullptr;
        CK(cudaMalloc(&d_wb, stride * NG));
        CK(cudaMemset(d_wb, 0x3c, stride * NG));
        std::vector<unsigned long long> gp(NG);
        for (int g = 0; g < NG; ++g) gp[g] = (unsigned long long) (uintptr_t) (d_wb + (size_t) g * stride);
        CK(cudaMemcpy(d_grp_ptr, gp.data(), NG * sizeof(unsigned long long), cudaMemcpyHostToDevice));

        iq::Args a{};
        a.grp_ptr = d_grp_ptr; a.grp_start = d_grp_start; a.grp_ent = d_grp_ent; a.n_groups = d_n_groups;
        a.tr[0] = off1; a.tr[1] = off3; a.tr[2] = off2;
        a.n_embd = D; a.n_ff = FF; a.limit = 7.0f;
        a.xq = d_xq; a.xd = d_xd; a.hq = d_hq; a.hd = d_hd;
        a.h = d_hid; a.part = d_part;
        a.tg = type; a.td = type;

        auto meas = [&](int mode, bool is_gu) {
            iq::moe_v70_force(mode);
            for (int i = 0; i < 8; ++i) {
                if (is_gu) iq::gate_up(a, T * K, T, 0);
                else iq::down(a, T * K, T, 0);
            }
            CK(cudaDeviceSynchronize());
            constexpr int IT = 80;
            CK(cudaEventRecord(e0, 0));
            for (int i = 0; i < IT; ++i) {
                if (is_gu) iq::gate_up(a, T * K, T, 0);
                else iq::down(a, T * K, T, 0);
            }
            CK(cudaEventRecord(e1, 0));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            return (ms * 1000.0f) / (float) IT;
        };
        const float gu0 = meas(0, true), gu1 = meas(1, true);
        const float dn0 = meas(0, false), dn1 = meas(1, false);
        const double gu_gbps = ((double) NG * 2.0 * (double) gu_bytes / 1e9) / (gu1 / 1e6);
        const double dn_gbps = ((double) NG * (double) dn_bytes / 1e9) / (dn1 / 1e6);
        std::printf("%-14s | %9.1f | %9.1f | %6.2fx | %8.1f | %9.1f | %9.1f | %6.2fx | %8.1f\n",
                    iq::name(type), gu0, gu1, gu0 / gu1, gu_gbps, dn0, dn1, dn0 / dn1, dn_gbps);
        cudaFree(d_wb);
    }

    // Benchmark win_experts_finish (mx_wait + mx_combine with pinned host Resp: 0 CPU hits and 1 CPU hit)
    {
        ds4::Resp* h_resp = nullptr;
        CK(cudaHostAlloc((void**) &h_resp, sizeof(ds4::Resp), cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(h_resp, 0, sizeof(ds4::Resp));
        h_resp->seq = 1u;
        unsigned long long* d_plan = nullptr;
        float *d_w = nullptr, *d_sh = nullptr, *d_out = nullptr;
        CK(cudaMalloc(&d_plan, T * 8 * sizeof(unsigned long long)));
        CK(cudaMalloc(&d_w, T * 8 * 4));
        CK(cudaMalloc(&d_sh, (size_t) T * D * 4));
        CK(cudaMalloc(&d_out, (size_t) T * D * 4));
        CK(cudaMemset(d_plan, 1, T * 8 * sizeof(unsigned long long)));
        CK(cudaMemset(d_w, 0x3e, T * 8 * 4));
        CK(cudaMemset(d_sh, 0, (size_t) T * D * 4));

        x3::WinArgs wa{};
        wa.plan_ptr = d_plan; wa.plan_w = d_w; wa.part = d_part;
        wa.cpu_part = &h_resp->part[0][0]; wa.cpu_stride = ds4::kMaxDim; wa.cpu_flag = h_resp->cpu;
        wa.wait_ptr = &h_resp->seq; wa.wait_val = 1u;
        wa.sh_out = d_sh; wa.out = d_out; wa.out_stride = (size_t) D;
        wa.T = T; wa.k = K; wa.n_embd = D;

        for (int n_cpu : {0, 1}) {
            for (int t = 0; t < T; ++t) h_resp->cpu[t] = (t < n_cpu) ? 1 : 0;
            auto mc = [&](int mode) {
                iq::moe_v70_force(mode);
                for (int i = 0; i < 20; ++i) gg::win_experts_finish(wa, 0);
                CK(cudaDeviceSynchronize());
                constexpr int IT = 400;
                CK(cudaEventRecord(e0, 0));
                for (int i = 0; i < IT; ++i) gg::win_experts_finish(wa, 0);
                CK(cudaEventRecord(e1, 0));
                CK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                return (ms * 1000.0f) / (float) IT;
            };
            const float c0 = mc(0), c1 = mc(1);
            std::printf("win_experts_finish (T=6, cpu_tok=%d): legacy=%.1f us -> v70=%.1f us (%.2fx)\n",
                        n_cpu, c0, c1, c0 / c1);
        }
        cudaFree(d_plan); cudaFree(d_w); cudaFree(d_sh); cudaFree(d_out);
        cudaFreeHost(h_resp);
    }

    // Benchmark moe_win_group & route_publish (current env STRATA_DS4_MOE_V70)
    {
        unsigned long long* d_plan = nullptr;
        CK(cudaMalloc(&d_plan, T * 8 * sizeof(unsigned long long)));
        std::vector<unsigned long long> hp(T * 8, 0ull);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < K; ++i) hp[t * 8 + i] = (unsigned long long) (0x10000 + ((t * 3 + i) % 20) * 4096);
        CK(cudaMemcpy(d_plan, hp.data(), hp.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
        glmf::MoeWin mw{};
        mw.plan_ptr = d_plan; mw.grp_ptr = d_grp_ptr; mw.grp_start = d_grp_start; mw.grp_ent = d_grp_ent; mw.n_groups = d_n_groups;
        mw.T = T; mw.k = K;
        for (int i = 0; i < 20; ++i) glmf::moe_win_group(mw, 0);
        CK(cudaDeviceSynchronize());
        constexpr int IT = 400;
        CK(cudaEventRecord(e0, 0));
        for (int i = 0; i < IT; ++i) glmf::moe_win_group(mw, 0);
        CK(cudaEventRecord(e1, 0));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("moe_win_group (T=6, k=6, current STRATA_DS4_MOE_V70): %.1f us\n", (ms * 1000.0f) / (float) IT);
        cudaFree(d_plan);
    }

    iq::moe_v70_force(-1);
    cudaFree(d_xq); cudaFree(d_xd); cudaFree(d_hq); cudaFree(d_hd);
    cudaFree(d_hid); cudaFree(d_part); cudaFree(d_grp_ptr);
    cudaFree(d_grp_start); cudaFree(d_grp_ent); cudaFree(d_n_groups);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false, only_attn = false, only_q5k = false, only_moe = false, quick = false, rc = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) {
            if (std::strcmp(argv[i + 1], "attn") == 0) only_attn = true;
            else if (std::strcmp(argv[i + 1], "q5k") == 0) only_q5k = true;
            else if (std::strcmp(argv[i + 1], "moe") == 0) only_moe = true;
        }
        else if (std::strcmp(argv[i], "--quick") == 0) quick = true;
        else if (std::strcmp(argv[i], "--rc") == 0) rc = true;
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIPPED: no CUDA device found\n");
        return 77;
    }
    if (only_q5k) {
        std::printf("Running Q5_K Volta TC tests...\n");
        test_q5k_v70_tc();
        if (g_failures > 0) {
            std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
            return 1;
        }
        std::printf("ALL Q5_K Volta TC CHECKS PASSED!\n");
        if (do_bench) bench_q5k_v70_1214();
        return 0;
    }
    if (only_moe) {
        std::printf("Running Step 3.1 MoE v70 tests...\n");
        test_moe_v70();
        if (g_failures > 0) {
            std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
            return 1;
        }
        std::printf("ALL Step 3.1 MoE v70 CHECKS PASSED!\n");
        if (do_bench) bench_moe_v70_1214();
        return 0;
    }
    std::printf("Running strata-dsv41 GPU Q1_0 + Q5_K + WMMA + 3-format Engram tests...\n");
    if (!only_attn) {
        // (the set tests drive the GEMM tiles at every row count: without this the light kernels take the experts of 16 rows or fewer)
        setenv("STRATA_DS4_NO_LIGHT", "1", 1);
        test_cuda_q10();
        test_cuda_engram_3formats();
        test_cuda_q5k_and_wmma();
        test_q5k_v70_tc();
        test_moe_v70();
        test_cuda_iq1s_iq1m_q6k();
        test_pf_v70_set();
        test_router_bf16();
    }
    test_sparse_attn_partial_tile_finite();
    test_sparse_attn_v70_parity(quick, rc);
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL ds4_q10_cuda_test CHECKS PASSED!\n");
    if (do_bench) {
        if (!only_attn) {
            bench_q10_1214();
            bench_q5k_v70_1214();
            bench_moe_v70_1214();
            bench_pf_v70();
        }
        bench_sparse_attn_v70();
    }
    return 0;
}
