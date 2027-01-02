// Strata cleanroom CPU expert lane for strata-dsv41 (ZERO ggml-cpu dependency).
// Uses Strata's own cleanroom quant layer (engine/src/quant: strata::quant) for all IQ/K-quant/Q8_0/MXFP4
// block types and ds4_q10_cpu (Scalar/AVX2/AVX-512) for Q1_0 (GGUF type 41).
#include "ds4_gguf_cpu.hpp"
#include "ds4_q10_cpu.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/selfcheck.hpp"
#include "strata/quant/types.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace strata::ds4::gguf {
namespace {

namespace sq = strata::quant;

struct CachedType {
    const sq::DotKernel* dot = nullptr;
    const sq::DotX4Kernel* dot_x4 = nullptr;
    const sq::DotMtKernel* dot_mt = nullptr;
    const sq::ActKernel* act = nullptr;
    int vec_dot_type = -1;
};

CachedType cached_type(int type) {
    constexpr int kMaxType = 64;
    static CachedType cache[kMaxType];
    static std::once_flag once[kMaxType];
    if (type < 0 || type >= kMaxType) return CachedType{};
    std::call_once(once[type], [type] {
        const sq::TypeInfo* ti = sq::type_info(type);
        if (!ti) return;
        CachedType c;
        const sq::Arith arith = sq::default_arith();
        if (ti->has_dot) {
            c.dot = sq::checked_dot_kernel(ti->type, arith);
            c.dot_x4 = sq::dot_x4_kernel(ti->type, arith);
            c.dot_mt = sq::dot_mt_kernel(ti->type, arith);
            c.vec_dot_type = static_cast<int>(ti->act);
        }
        if (ti->is_act) {
            c.act = sq::checked_act_kernel(ti->type, arith);
        }
        cache[type] = c;
    });
    return cache[type];
}

bool dbg() {
    static const bool on = std::getenv("DS4_DBG_GG") != nullptr;
    return on;
}

void dots(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt,
          float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    if (type == kTypeQ1_0) {
        q10_rows(w, rb, n, act, nt, out, r0, r1);
        return;
    }
    const CachedType c = cached_type(type);
    if (dbg()) std::fprintf(stderr, "ds4 cpu dots type %d n %d rows %d..%d nt %d\n", type, n, r0, r1, nt);
    // Use multi-row dot_mt for nt >= 2 AND for nt == 1 when computing >= 8 rows:
    // avoids per-4-row prep overhead on IQ1_S and unlocks IQ1_M's +1.43x multi-row kernel at nt == 1.
    if (c.dot_mt && c.dot_mt->fn && (nt >= 2 || (r1 - r0) >= 8)) {
        c.dot_mt->fn(n, w, rb, act, nt, out, r0, r1, 1.0f);
        return;
    }
    if (nt == 1 && c.dot_x4 && c.dot_x4->fn) {
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            float tmp[4];
            c.dot_x4->fn(n, tmp, w + static_cast<size_t>(r) * rb, rb, act[0]);
            out[0][r + 0] = tmp[0];
            out[0][r + 1] = tmp[1];
            out[0][r + 2] = tmp[2];
            out[0][r + 3] = tmp[3];
        }
        for (; r < r1; ++r) {
            c.dot->fn(n, &out[0][r], w + static_cast<size_t>(r) * rb, act[0]);
        }
        return;
    }
    if (!c.dot || !c.dot->fn) {
        std::fprintf(stderr, "ds4: no cleanroom CPU dot kernel for type %d\n", type);
        std::abort();
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * rb;
        for (int t = 0; t < nt; ++t) {
            c.dot->fn(n, &out[t][r], row, act[t]);
        }
    }
}

}  // namespace

bool gg_cpu_type(int type) {
    switch (type) {
        case 8:   // Q8_0
        case 10: case 11: case 12: case 13: case 14:   // Q2_K .. Q6_K
        case 16: case 17: case 18: case 19: case 20: case 21: case 22: case 23: case 29:   // IQ*
        case 39:  // MXFP4
        case 41:  // Q1_0
            return true;
        default:
            return false;
    }
}

bool gg_cpu_fmt(int tg, int td, int n_embd, int n_ff, IqCpu& f, std::string& err) {
    if (dbg()) std::fprintf(stderr, "gg_cpu_fmt %d %d\n", tg, td);
    if (!gg_cpu_type(tg) || !gg_cpu_type(td)) {
        err = "unsupported block quant types for CPU lane";
        return false;
    }
    auto resolve = [&](int type, int& act_out, size_t& row_out, int dim) -> bool {
        if (type == kTypeQ1_0) {
            act_out = static_cast<int>(sq::Type::Q8_0);
            row_out = q10_row_bytes(dim);
            return row_out > 0;
        }
        const CachedType c = cached_type(type);
        if (!c.dot || !c.dot->fn) return false;
        act_out = c.vec_dot_type;
        row_out = sq::row_bytes(type, dim);
        return row_out > 0;
    };
    f.tg = tg;
    f.td = td;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    if (!resolve(tg, f.gu_act, f.gu_row, n_embd) || !resolve(td, f.d_act, f.d_row, n_ff)) {
        err = "strata_quant has no CPU row dot for these types";
        return false;
    }
    f.act_bytes = sq::row_bytes(f.gu_act, n_embd);
    f.h_bytes = sq::row_bytes(f.d_act, n_ff);
    if (f.act_bytes == 0 || f.h_bytes == 0) {
        err = "invalid CPU activation row size";
        return false;
    }
    return true;
}

void gg_cpu_quant(int act, const float* x, int k, void* dst) {
    if (dbg()) std::fprintf(stderr, "gg_cpu_quant act %d k %d\n", act, k);
    const CachedType c = cached_type(act);
    if (c.act && c.act->fn) {
        c.act->fn(x, dst, k);
        return;
    }
    if (act == static_cast<int>(sq::Type::Q8_0)) {
        q10_quant_act_q8_0(x, k, dst);
        return;
    }
    std::fprintf(stderr, "ds4: no cleanroom CPU activation quantizer for type %d\n", act);
    std::abort();
}

void gg_cpu_set_iq256(int) {}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static inline __m256 fast_exp_avx2(__m256 x) {
    // Cody-Waite range reduction + degree-6 polynomial on [-ln(2)/2, ln(2)/2] (< 2 ULP rel error).
    const __m256 vmin = _mm256_set1_ps(-87.33654475f);
    const __m256 vmax = _mm256_set1_ps(87.33654475f);
    x = _mm256_min_ps(_mm256_max_ps(x, vmin), vmax);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, x));
    __m256 p = _mm256_set1_ps(1.38888889e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.33333377e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.16666679e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.66666672e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.00000000e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i exp_i = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(exp_i));
}

__attribute__((target("avx2,fma")))
static void swiglu_avx2(float* __restrict__ dst, const float* __restrict__ up, int nr, float limit) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 vlim = _mm256_set1_ps(limit);
    const __m256 vnlim = _mm256_set1_ps(-limit);
    int i = 0;
    if (limit > 0.0f) {
        for (; i + 8 <= nr; i += 8) {
            __m256 g = _mm256_min_ps(_mm256_loadu_ps(dst + i), vlim);
            __m256 u = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(up + i), vnlim), vlim);
            __m256 e = fast_exp_avx2(_mm256_sub_ps(zero, g));
            __m256 res = _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(one, e)), u);
            _mm256_storeu_ps(dst + i, res);
        }
    } else {
        for (; i + 8 <= nr; i += 8) {
            __m256 g = _mm256_loadu_ps(dst + i);
            __m256 u = _mm256_loadu_ps(up + i);
            __m256 e = fast_exp_avx2(_mm256_sub_ps(zero, g));
            __m256 res = _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(one, e)), u);
            _mm256_storeu_ps(dst + i, res);
        }
    }
    for (; i < nr; ++i) {
        float g = dst[i];
        float u = up[i];
        if (limit > 0.0f) {
            g = g < limit ? g : limit;
            u = u < -limit ? -limit : (u > limit ? limit : u);
        }
        dst[i] = g / (1.0f + std::exp(-g)) * u;
    }
}

__attribute__((target("avx2,fma")))
static void weighted_sum_avx2(float* __restrict__ out, int n, const float* const* ys, const float* ws, int k) {
    int e = 0;
    for (; e + 32 <= n; e += 32) {
        const float* y0 = ys[0] + e;
        const __m256 w0 = _mm256_set1_ps(ws[0]);
        __m256 a0 = _mm256_mul_ps(w0, _mm256_loadu_ps(y0 +  0));
        __m256 a1 = _mm256_mul_ps(w0, _mm256_loadu_ps(y0 +  8));
        __m256 a2 = _mm256_mul_ps(w0, _mm256_loadu_ps(y0 + 16));
        __m256 a3 = _mm256_mul_ps(w0, _mm256_loadu_ps(y0 + 24));
        for (int s = 1; s < k; ++s) {
            const float* ys_e = ys[s] + e;
            const __m256 w = _mm256_set1_ps(ws[s]);
            a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(ys_e +  0), a0);
            a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(ys_e +  8), a1);
            a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(ys_e + 16), a2);
            a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(ys_e + 24), a3);
        }
        _mm256_storeu_ps(out + e +  0, a0);
        _mm256_storeu_ps(out + e +  8, a1);
        _mm256_storeu_ps(out + e + 16, a2);
        _mm256_storeu_ps(out + e + 24, a3);
    }
    for (; e + 8 <= n; e += 8) {
        __m256 a = _mm256_mul_ps(_mm256_set1_ps(ws[0]), _mm256_loadu_ps(ys[0] + e));
        for (int s = 1; s < k; ++s) {
            a = _mm256_fmadd_ps(_mm256_set1_ps(ws[s]), _mm256_loadu_ps(ys[s] + e), a);
        }
        _mm256_storeu_ps(out + e, a);
    }
    for (; e < n; ++e) {
        float a = ws[0] * ys[0][e];
        for (int s = 1; s < k; ++s) a += ws[s] * ys[s][e];
        out[e] = a;
    }
}
#endif

void gg_cpu_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float limit) {
    constexpr int kMaxTok = 64;
    constexpr int kStackRows = 64;
    constexpr int kStackToks = 16;
    if (nt <= 0 || r0 >= r1) return;
    if (nt > kMaxTok) {
        for (int t0 = 0; t0 < nt; t0 += kMaxTok) {
            gg_cpu_gate_up(f, gate, up, act + t0, (nt - t0 < kMaxTok) ? (nt - t0) : kMaxTok,
                           ff + t0, r0, r1, limit);
        }
        return;
    }
    const int nr = r1 - r0;
    alignas(32) float ustack[kStackToks][kStackRows];
    static thread_local std::vector<float> tmp[kMaxTok];
    float* go[kMaxTok];
    float* uo[kMaxTok];
    const bool use_stack = (nt <= kStackToks && nr <= kStackRows);
    for (int t = 0; t < nt; ++t) {
        go[t] = ff[t] + r0;
        if (use_stack) {
            uo[t] = ustack[t];
        } else {
            if (tmp[t].size() < static_cast<size_t>(nr)) tmp[t].resize(static_cast<size_t>(nr));
            uo[t] = tmp[t].data();
        }
    }
    const uint8_t* gate_off = gate + static_cast<size_t>(r0) * f.gu_row;
    const uint8_t* up_off = up + static_cast<size_t>(r0) * f.gu_row;
    dots(f.tg, gate_off, f.gu_row, f.n_embd, act, nt, go, 0, nr);
    dots(f.tg, up_off, f.gu_row, f.n_embd, act, nt, uo, 0, nr);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool use_avx2 = sq::caps().avx2;
    if (use_avx2) {
        for (int t = 0; t < nt; ++t) swiglu_avx2(go[t], uo[t], nr, limit);
        return;
    }
#endif
    for (int t = 0; t < nt; ++t) {
        float* dst = go[t];
        const float* up_row = uo[t];
        for (int i = 0; i < nr; ++i) {
            float g = dst[i];
            float u = up_row[i];
            if (limit > 0.0f) {
                g = g < limit ? g : limit;
                u = u < -limit ? -limit : (u > limit ? limit : u);
            }
            dst[i] = g / (1.0f + std::exp(-g)) * u;
        }
    }
}

void gg_cpu_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    dots(f.td, down, f.d_row, f.n_ff, hq, nt, out, r0, r1);
}

void gg_cpu_weighted_sum(float* out, int n, const float* const* ys, const float* ws, int k) {
    if (n <= 0) return;
    if (k <= 0) {
        std::memset(out, 0, static_cast<size_t>(n) * sizeof(float));
        return;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool use_avx2 = sq::caps().avx2;
    if (use_avx2) {
        weighted_sum_avx2(out, n, ys, ws, k);
        return;
    }
#endif
    for (int e = 0; e < n; ++e) {
        float a = ws[0] * ys[0][e];
        for (int s = 1; s < k; ++s) a += ws[s] * ys[s][e];
        out[e] = a;
    }
}

bool gg_row_to_bf16(int type, const uint8_t* row, int k, uint16_t* out) {
    if (type == kTypeQ1_0) return q10_row_to_bf16(row, k, out);
    static thread_local std::vector<float> f;
    f.resize(static_cast<size_t>(k));
    if (!sq::dequant_row(static_cast<sq::Type>(type), row, f.data(), k)) return false;
    for (int i = 0; i < k; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &f[static_cast<size_t>(i)], 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        out[i] = static_cast<uint16_t>(u >> 16);
    }
    return true;
}

}  // namespace strata::ds4::gguf
