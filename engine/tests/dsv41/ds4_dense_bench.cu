// engine/tests/dsv41/ds4_dense_bench.cu
//
// Micro-benchmark of strata-dsv41's dense matvec kernels on the real DeepSeek-V4.1-Flash shapes (k = inputs,
// n = outputs), for the go / no-go of the Volta Tensor Core step (docs/PLAN-VOLTA.md, step 2.2).  It measures,
// per shape and per T (ncol) in {1, 2, 4, 8, 16}:
//   full   - the public entry point the model calls: gg::mv (Q5_K through x3::Mat::fmt kFmtGG -> iq::mv; Q8_0
//            through kFmtQ8_0), so the dispatch and the activations' int8 rounding are inside the timing;
//   kernel - (Q5_K) iq::mv alone on activations rounded once outside the timing: where the time goes;
//   quant  - the activations' rounding alone (gg::act_q8k on the same rows) as a proxy of the dispatch's part,
// and the share of a measured HBM2 roofline (a plain 16-byte read kernel over a buffer far larger than the L2).
// The measured roofline, not the CUDA API's memoryClockRate x bus width, is the reference: a V100 reads faster
// than that figure says (the API reports the nominal clock; nvidia-smi shows the running one above it).
//
// The shapes and their job batching are the model's (ds4_model.cu's decode / verify path): wo_a's eight groups
// in one call with eight different x, the shared expert's gate and up in one call with one x, q_a and kv in one
// call with one x; xf_cs / y_cs are the model's strides.
//
// Not a ctest test: it creates a CUDA context and holds up to ~0.5 GB of VRAM, so it is built and run by hand:
//   cmake --build build-engine --target ds4_dense_bench -j 6
//   ./build-engine/ds4_dense_bench --device 0 --json dense_bench.json        (when nothing else holds the GPU)
//   ./build-engine/ds4_dense_bench --list                                    (the shapes, the VRAM estimate; no CUDA call)
//
// Rule of thumb it feeds (T >= 4, full path, Q5_K): < 70 % of the measured roofline -> GO (a Tensor Core kernel
// has room); >= 85 % -> NO-GO (the kernels already read the weights at the speed of HBM2); in between: look at
// the kernel-only column and at ms(T) / ms(T = 1).

#include "ds4_gguf.cuh"
#include "ds4_iq.cuh"
#include "ds4_launch.h"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace x3 = strata::dsv41k::exl3;
namespace gg = strata::ds4::gguf;
namespace iq = strata::ds4::gguf::iq;

#define CK(call)                                                                                       \
    do {                                                                                                \
        const cudaError_t e_ = (call);                                                                  \
        if (e_ != cudaSuccess) {                                                                        \
            std::fprintf(stderr, "CUDA ERROR [%s:%d]: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(1);                                                                               \
        }                                                                                               \
    } while (0)

namespace {

// ------------------------------------------------------------------------------------------------ options
struct Opts {
    int device = 0;
    int iters = 200;            // at most this many timed iterations a measurement
    double target_ms = 200.0;   // ... and at least this long (fewer iterations of a long kernel)
    double warm_ms = 20.0;      // warm-up of a measurement
    size_t roofline_mb = 256;   // the roofline's buffer
    int roof_iters = 50;
    double roof_ramp_ms = 500.0;   // the GPU is kept busy this long before the roofline is read
    std::vector<int> ts{1, 2, 4, 8, 16};
    std::vector<std::string> filters;   // a shape runs when its name holds one of these (none: all)
    std::string json;
    bool kernel = true;   // the kernel-only mode (Q5_K)
    bool quant = true;    // the quantizer proxy
    bool list = false;
    bool help = false;
    unsigned long long seed = 20260101ULL;
    double go_below = 70.0, nogo_above = 85.0;
};

void usage(const char* argv0) {
    std::printf(
        "Usage: %s [options]\n"
        "  --device N          CUDA device (default 0)\n"
        "  --ts LIST           token counts T = ncol, 1..16 (default 1,2,4,8,16)\n"
        "  --filter SUBSTR     only the shapes whose name holds SUBSTR (may be given several times)\n"
        "  --iters N           at most N timed iterations a measurement, 10..2000 (default 200)\n"
        "  --target-ms X       a measurement lasts at least X ms when iters allow (default 200)\n"
        "  --warm-ms X         warm-up of a measurement (default 20)\n"
        "  --roofline-mb N     the roofline buffer, MiB, 16..8192 (default 256)\n"
        "  --roof-iters N      timed iterations of one roofline configuration (default 50)\n"
        "  --ramp-ms X         the GPU is kept busy X ms before the roofline is read (default 500)\n"
        "  --no-kernel         skip the kernel-only mode (iq::mv)\n"
        "  --no-quant          skip the quantizer proxy\n"
        "  --json FILE         also write the measurements as JSON\n"
        "  --go-below P        GO below this %% of the roofline at T >= 4 (default 70)\n"
        "  --nogo-above P      NO-GO from this %% up (default 85)\n"
        "  --seed N            seed of the random weights and activations\n"
        "  --list              print the shapes and the VRAM estimate; calls no CUDA function\n"
        "  -h, --help          this text\n",
        argv0);
}

bool to_ll(const char* s, long long& v) {
    if (s == nullptr || *s == '\0') return false;
    char* end = nullptr;
    errno = 0;
    v = std::strtoll(s, &end, 10);
    return errno == 0 && *end == '\0';
}

bool to_d(const char* s, double& v) {
    if (s == nullptr || *s == '\0') return false;
    char* end = nullptr;
    errno = 0;
    v = std::strtod(s, &end);
    return errno == 0 && *end == '\0' && std::isfinite(v);
}

bool to_ts(const char* s, std::vector<int>& out) {
    out.clear();
    std::string cur;
    for (const char* p = s;; ++p) {
        if (*p == ',' || *p == '\0') {
            long long v = 0;
            if (!to_ll(cur.c_str(), v) || v < 1 || v > x3::kMaxMvCols) return false;
            out.push_back((int) v);
            cur.clear();
            if (*p == '\0') break;
        } else {
            cur.push_back(*p);
        }
    }
    return !out.empty();
}

[[noreturn]] void bad_arg(const char* what, const char* value) {
    std::fprintf(stderr, "ds4_dense_bench: bad %s '%s' (see --help)\n", what, value);
    std::exit(2);
}

bool parse_args(int argc, char** argv, Opts& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const char* v = nullptr;
        auto need = [&]() {
            if (i + 1 >= argc) bad_arg("option (no value)", a.c_str());
            v = argv[++i];
        };
        long long n = 0;
        double d = 0.0;
        if (a == "-h" || a == "--help") {
            o.help = true;
        } else if (a == "--list") {
            o.list = true;
        } else if (a == "--no-kernel") {
            o.kernel = false;
        } else if (a == "--no-quant") {
            o.quant = false;
        } else if (a == "--device") {
            need();
            if (!to_ll(v, n) || n < 0 || n > 63) bad_arg("--device", v);
            o.device = (int) n;
        } else if (a == "--iters") {
            need();
            if (!to_ll(v, n) || n < 10 || n > 2000) bad_arg("--iters", v);
            o.iters = (int) n;
        } else if (a == "--target-ms") {
            need();
            if (!to_d(v, d) || d <= 0.0) bad_arg("--target-ms", v);
            o.target_ms = d;
        } else if (a == "--warm-ms") {
            need();
            if (!to_d(v, d) || d < 0.0) bad_arg("--warm-ms", v);
            o.warm_ms = d;
        } else if (a == "--roofline-mb") {
            need();
            if (!to_ll(v, n) || n < 16 || n > 8192) bad_arg("--roofline-mb", v);
            o.roofline_mb = (size_t) n;
        } else if (a == "--roof-iters") {
            need();
            if (!to_ll(v, n) || n < 5 || n > 2000) bad_arg("--roof-iters", v);
            o.roof_iters = (int) n;
        } else if (a == "--ramp-ms") {
            need();
            if (!to_d(v, d) || d < 0.0) bad_arg("--ramp-ms", v);
            o.roof_ramp_ms = d;
        } else if (a == "--ts") {
            need();
            if (!to_ts(v, o.ts))
                bad_arg("--ts (T = 1..16: gg::mv and iq::mv take at most x3::kMaxMvCols = 16 activations)", v);
        } else if (a == "--filter") {
            need();
            o.filters.emplace_back(v);
        } else if (a == "--json") {
            need();
            o.json = v;
        } else if (a == "--go-below") {
            need();
            if (!to_d(v, d) || d < 0.0 || d > 100.0) bad_arg("--go-below", v);
            o.go_below = d;
        } else if (a == "--nogo-above") {
            need();
            if (!to_d(v, d) || d < 0.0 || d > 100.0) bad_arg("--nogo-above", v);
            o.nogo_above = d;
        } else if (a == "--seed") {
            need();
            if (!to_ll(v, n) || n < 0) bad_arg("--seed", v);
            o.seed = (unsigned long long) n;
        } else {
            std::fprintf(stderr, "ds4_dense_bench: unknown option '%s'\n", a.c_str());
            return false;
        }
    }
    if (o.go_below > o.nogo_above) {
        std::fprintf(stderr, "ds4_dense_bench: --go-below is above --nogo-above\n");
        return false;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ shapes
struct JobSpec {
    int fmt;         // gg::kFmtGG (Q5_K) or gg::kFmtQ8_0
    int k, n;        // inputs, outputs
    int x_off;       // floats: the job's activations inside the shape's x row
    size_t xf_cs;    // floats between two activations of the job (the model's stride)
    size_t y_base;   // floats: where the job's first outputs are in the shape's y buffer
    size_t y_cs;     // floats between two output rows of the job (the model's stride)
};
struct Shape {
    const char* name;
    std::vector<JobSpec> jobs;
    bool extra = false;   // for reference only: left out of the verdict and of the Q5_K aggregates
};

// The model's shapes (ds4_model.cu's decode / verify path, one gg::mv call each).
std::vector<Shape> make_shapes(int Tmax) {
    const size_t t = (size_t) Tmax;
    std::vector<Shape> v;
    v.push_back(Shape{"attn_q_b", {{gg::kFmtGG, 1280, 32768, 0, 1280, 0, 32768}}});
    {
        // wo_a's eight groups as the model sends them (ds4_model.cu: per = HQ / OG, g.o_lora): k = per, n = o_lora;
        // a group's x is its slice of the attention output (d.o + gi * per, stride HQ), its y the slice
        // d.oa + gi * o_lora (stride OG * o_lora)
        Shape s{"wo_a", {}};
        for (int g = 0; g < 8; ++g) s.jobs.push_back({gg::kFmtGG, 4096, 1024, g * 4096, 32768, (size_t) g * 1024, 8192});
        v.push_back(s);
    }
    {
        // the same weights as the task sheet spells them (k = 1024, n = 4096): the transposed reading, for reference
        Shape s{"wo_a_spec", {}};
        for (int g = 0; g < 8; ++g) s.jobs.push_back({gg::kFmtGG, 1024, 4096, g * 1024, 8192, (size_t) g * 4096, 32768});
        s.extra = true;
        v.push_back(s);
    }
    v.push_back(Shape{"attn_output_b", {{gg::kFmtGG, 8192, 5120, 0, 8192, 0, 5120}}});
    // the shared expert's gate and up: one call, one x (rounded once); the model keeps their outputs in two
    // buffers (d.sg, d.su), here two regions of one
    v.push_back(Shape{"ffn_gate_shexp+ffn_up_shexp",
                      {{gg::kFmtGG, 5120, 2304, 0, 5120, 0, 2304}, {gg::kFmtGG, 5120, 2304, 0, 5120, t * 2304, 2304}}});
    v.push_back(Shape{"ffn_down_shexp", {{gg::kFmtGG, 2304, 5120, 0, 2304, 0, 5120}}});
    v.push_back(Shape{"lm_head", {{gg::kFmtGG, 5120, 129280, 0, 5120, 0, 129280}}});
    v.push_back(Shape{"engram_kv", {{gg::kFmtGG, 6144, 25600, 0, 6144, 0, 25600}}});
    v.push_back(Shape{"attn_q_a", {{gg::kFmtQ8_0, 5120, 1280, 0, 5120, 0, 1280}}});
    v.push_back(Shape{"attn_kv", {{gg::kFmtQ8_0, 5120, 512, 0, 5120, 0, 512}}});
    // q_a and kv as the model sends them: one call, one x (rounded once); two output buffers there (d.qr, d.kvr)
    v.push_back(Shape{"attn_q_a+attn_kv",
                      {{gg::kFmtQ8_0, 5120, 1280, 0, 5120, 0, 1280}, {gg::kFmtQ8_0, 5120, 512, 0, 5120, t * 1280, 512}}});
    return v;
}

size_t row_bytes(int fmt, int k) { return fmt == gg::kFmtGG ? iq::row_bytes(iq::kQ5_K, k) : gg::q8_row_bytes(k); }
const char* fmt_name(int fmt) { return fmt == gg::kFmtGG ? iq::name(iq::kQ5_K) : "Q8_0"; }
// the kernel iq::mv's dispatcher takes for a Q5_K matrix of this k (ds4_iq.cu's mv_nc<kQ5_K>; every row here is
// 16-byte aligned): the 2-row/warp pair kernel when k holds whole groups of 4 blocks, the 8-lane/row one otherwise
const char* q5k_path(int k) { return ((k / 256) % 4) == 0 ? "pair" : "sub8"; }

// the jobs' inputs are one x (gg::mv rounds identical items once)
bool same_x(const JobSpec& a, const JobSpec& b) { return a.x_off == b.x_off && a.k == b.k && a.xf_cs == b.xf_cs; }

bool selected(const Shape& sh, const Opts& o) {
    if (o.filters.empty()) return true;
    for (const std::string& f : o.filters)
        if (std::strstr(sh.name, f.c_str()) != nullptr) return true;
    return false;
}

// every job's rows must lie inside the shape's x and y, no two jobs may write the same outputs and no two
// different inputs may overlap (a mistake here would read or write past a buffer, not just skew a number)
bool shapes_ok(const std::vector<Shape>& shapes, int Tmax) {
    bool ok = true;
    for (const Shape& sh : shapes) {
        auto bad = [&](const char* why) {
            std::fprintf(stderr, "ds4_dense_bench: shape %s: %s\n", sh.name, why);
            ok = false;
        };
        if (sh.jobs.empty() || sh.jobs.size() > (size_t) x3::kMaxMvJobs) bad("a call takes 1..8 jobs");
        for (size_t j = 0; j < sh.jobs.size(); ++j) {
            const JobSpec& js = sh.jobs[j];
            if (js.fmt != gg::kFmtGG && js.fmt != gg::kFmtQ8_0) bad("a job is neither Q5_K nor Q8_0");
            if (js.fmt != sh.jobs[0].fmt) bad("the jobs of a shape differ in type");
            if (js.k <= 0 || js.n <= 0 || js.k % (js.fmt == gg::kFmtGG ? 256 : 32) != 0) bad("a job's k or n is bad");
            if (js.x_off < 0) bad("a job's offsets are negative");
            if ((size_t) js.x_off + (size_t) js.k > js.xf_cs) bad("a job's x runs past the activation stride");
            if (js.y_cs < (size_t) js.n) bad("a job's outputs run past the output stride");
            for (size_t i = 0; i < j; ++i) {
                const JobSpec& o = sh.jobs[i];
                for (int c1 = 0; c1 < Tmax; ++c1)
                    for (int c2 = 0; c2 < Tmax; ++c2) {
                        const size_t xa = (size_t) o.x_off + (size_t) c1 * o.xf_cs;
                        const size_t xb = (size_t) js.x_off + (size_t) c2 * js.xf_cs;
                        const size_t ya = o.y_base + (size_t) c1 * o.y_cs;
                        const size_t yb = js.y_base + (size_t) c2 * js.y_cs;
                        if (xa < xb + (size_t) js.k && xb < xa + (size_t) o.k && !(same_x(o, js) && c1 == c2))
                            bad("two jobs' x overlap in part");
                        if (ya < yb + (size_t) js.n && yb < ya + (size_t) o.n) bad("two jobs' outputs overlap");
                    }
            }
        }
    }
    return ok;
}

// what one shape needs on the device (the same accounting --list prints)
struct Geom {
    int nj = 0, Tmax = 0, kmax = 0, ndistinct = 0;
    bool q5k = false;
    size_t wbytes = 0;   // all the jobs' weights
    size_t xf_cs = 0;    // floats between two activations of the shape
    size_t ysize = 0;    // floats of the shape's whole y buffer
    std::vector<size_t> ld, woff;   // a job's row bytes; where its weights start
    size_t x() const { return (size_t) Tmax * xf_cs * sizeof(float); }                                        // activations
    size_t y() const { return ysize * sizeof(float); }                                                        // outputs (full)
    size_t xc() const { return (size_t) ndistinct * (size_t) Tmax * (size_t) kmax * sizeof(float); }          // the distinct x's, rows k apart
    size_t xq() const { return (size_t) ndistinct * (size_t) Tmax * (size_t) kmax; }                          // their int8 form
    size_t xd() const { return (size_t) ndistinct * (size_t) Tmax * ((size_t) kmax / 32) * sizeof(float); }   // its scales
    size_t y2() const { return q5k ? y() : 0; }                                                               // outputs (kernel)
    size_t total() const { return wbytes + x() + y() + xc() + xq() + xd() + y2(); }
};

Geom geometry(const Shape& sh, int Tmax) {
    Geom g;
    g.nj = (int) sh.jobs.size();
    g.Tmax = Tmax;
    g.q5k = sh.jobs[0].fmt == gg::kFmtGG;
    g.ld.resize((size_t) g.nj);
    g.woff.resize((size_t) g.nj);
    for (int j = 0; j < g.nj; ++j) {
        const JobSpec& js = sh.jobs[j];
        g.ld[j] = row_bytes(js.fmt, js.k);
        g.woff[j] = g.wbytes;
        g.wbytes += (size_t) js.n * g.ld[j];
        g.xf_cs = std::max(g.xf_cs, js.xf_cs);
        g.ysize = std::max(g.ysize, js.y_base + (size_t) (Tmax - 1) * js.y_cs + (size_t) js.n);
        g.kmax = std::max(g.kmax, js.k);
        if (j == 0 || !same_x(sh.jobs[j - 1], js)) ++g.ndistinct;
    }
    return g;
}

// ------------------------------------------------------------------------------------------------ random data
struct Rng {   // xorshift64*: enough for random bytes and activations
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 2685821657736338717ULL;
    }
    float uni() { return (float) ((next() >> 40) * (1.0 / 16777216.0)) * 2.0f - 1.0f; }   // [-1, 1)
};

void fill_bytes(uint8_t* p, size_t n, Rng& r) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint64_t v = r.next();
        std::memcpy(p + i, &v, 8);
    }
    for (; i < n; ++i) p[i] = (uint8_t) (r.next() >> 24);
}

// rows of ld bytes (ld / 176 Q5_K blocks, or ld / 34 Q8_0 blocks): random bytes with sane FP16 block scales
void upload_weights(uint8_t* d_w, size_t rows, size_t ld, int fmt, Rng& r) {
    const size_t bb = (size_t) (fmt == gg::kFmtGG ? iq::block_bytes(iq::kQ5_K) : gg::kQ8Bytes);
    const size_t nblk = ld / bb;
    const size_t chunk = std::max<size_t>(1, ((size_t) 32 << 20) / ld);
    std::vector<uint8_t> buf(chunk * ld);
    for (size_t r0 = 0; r0 < rows; r0 += chunk) {
        const size_t nr = std::min(chunk, rows - r0);
        fill_bytes(buf.data(), nr * ld, r);
        for (size_t b = 0; b < nr * nblk; ++b) {
            uint8_t* p = buf.data() + b * bb;
            if (fmt == gg::kFmtGG) {   // Q5_K: d, dmin, 12 scale bytes, 32 high bits, 128 low nibbles
                const uint16_t d = strata::kernels::f16_from_f32(0.05f * r.uni());
                const uint16_t dm = strata::kernels::f16_from_f32(0.02f * std::fabs(r.uni()));
                std::memcpy(p, &d, 2);
                std::memcpy(p + 2, &dm, 2);
            } else {   // Q8_0: the scale, 32 int8
                const uint16_t d = strata::kernels::f16_from_f32(0.02f * r.uni());
                std::memcpy(p, &d, 2);
            }
        }
        CK(cudaMemcpy(d_w + r0 * ld, buf.data(), nr * ld, cudaMemcpyHostToDevice));
    }
}

// ------------------------------------------------------------------------------------------------ timing
struct Events {
    std::vector<cudaEvent_t> e;   // a start and a stop an iteration
    explicit Events(int iters) : e((size_t) 2 * (size_t) iters) {
        for (cudaEvent_t& x : e) CK(cudaEventCreate(&x));
    }
    ~Events() {
        for (cudaEvent_t x : e) cudaEventDestroy(x);
    }
    Events(const Events&) = delete;
    Events& operator=(const Events&) = delete;
};

struct Timing {
    double med = 0.0, min = 0.0;
    int n = 0;
};

// launch() enqueues one call on s.  The first call (module load, the engine's scratch) and the warm-up are not
// timed; then n iterations are timed each by its own pair of events (queued ahead in batches, so a short kernel
// never waits for the host), and the median is taken.
template <class L>
Timing measure(L&& launch, cudaStream_t s, Events& ev, int iters, double target_ms, double warm_ms) {
    const cudaEvent_t a = ev.e[0], b = ev.e[1];
    CK(cudaEventRecord(a, s));
    launch();
    CK(cudaEventRecord(b, s));
    CK(cudaEventSynchronize(b));
    float t_first = 0.0f;
    CK(cudaEventElapsedTime(&t_first, a, b));
    const int cal = 5;
    CK(cudaEventRecord(a, s));
    for (int i = 0; i < cal; ++i) launch();
    CK(cudaEventRecord(b, s));
    CK(cudaEventSynchronize(b));
    float t_cal = 0.0f;
    CK(cudaEventElapsedTime(&t_cal, a, b));
    double t = t_cal > 0.0f ? (double) t_cal / cal : (double) t_first;
    if (!(t > 0.0) || !std::isfinite(t)) t = 1e-3;
    const int warm = std::min(200, std::max(3, (int) std::ceil(warm_ms / t)));
    for (int i = 0; i < warm; ++i) launch();
    CK(cudaStreamSynchronize(s));
    const int n = std::min(iters, std::max(10, (int) std::ceil(target_ms / t)));
    std::vector<float> ms;
    ms.reserve((size_t) n);
    const int batch = 64;
    for (int done = 0; done < n;) {
        const int m = std::min(batch, n - done);
        for (int i = 0; i < m; ++i) {
            CK(cudaEventRecord(ev.e[2 * (done + i)], s));
            launch();
            CK(cudaEventRecord(ev.e[2 * (done + i) + 1], s));
        }
        CK(cudaStreamSynchronize(s));
        for (int i = 0; i < m; ++i) {
            float v = 0.0f;
            CK(cudaEventElapsedTime(&v, ev.e[2 * (done + i)], ev.e[2 * (done + i) + 1]));
            ms.push_back(v);
        }
        done += m;
    }
    std::sort(ms.begin(), ms.end());
    Timing r;
    r.n = n;
    r.min = (double) ms.front();
    r.med = (n & 1) ? (double) ms[n / 2] : 0.5 * ((double) ms[n / 2 - 1] + (double) ms[n / 2]);
    return r;
}

// what a pair of events with nothing between them measures (the floor of a timed iteration; not subtracted)
double event_overhead_us(cudaStream_t s, Events& ev, int n) {
    n = std::min(n, (int) ev.e.size() / 2);
    for (int i = 0; i < n; ++i) {
        CK(cudaEventRecord(ev.e[2 * i], s));
        CK(cudaEventRecord(ev.e[2 * i + 1], s));
    }
    CK(cudaStreamSynchronize(s));
    std::vector<float> ms;
    ms.reserve((size_t) n);
    for (int i = 0; i < n; ++i) {
        float v = 0.0f;
        CK(cudaEventElapsedTime(&v, ev.e[2 * i], ev.e[2 * i + 1]));
        ms.push_back(v);
    }
    std::sort(ms.begin(), ms.end());
    return 1000.0 * (double) ms[ms.size() / 2];
}

// ------------------------------------------------------------------------------------------------ roofline
// One 16-byte load after another out of a buffer far larger than the L2; a per-warp XOR into one word, so
// nothing is optimized away and next to nothing is written.
__global__ void __launch_bounds__(256) roof_read_kernel(const uint4* __restrict__ p, size_t nvec,
                                                        unsigned* __restrict__ sink) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    unsigned acc = 0;
    for (; i + 3 * stride < nvec; i += 4 * stride) {
        const uint4 a = p[i], b = p[i + stride], c = p[i + 2 * stride], d = p[i + 3 * stride];
        acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
    }
    for (; i < nvec; i += stride) {
        const uint4 a = p[i];
        acc ^= a.x ^ a.y ^ a.z ^ a.w;
    }
    for (int o = 16; o > 0; o >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) atomicXor(sink, acc);
}

struct Roof {
    double gbps = 0.0;
    int blocks = 0;
    size_t bytes = 0;
    double cfg[4] = {0.0, 0.0, 0.0, 0.0};   // GB/s of 2, 4, 8 and 16 blocks per SM
};

// the buffer is freed before the shapes run: the peak of the bench is the largest shape, not the roofline
Roof measure_roofline(const Opts& o, cudaStream_t s, Events& ev, int sms, const char* what) {
    Roof r;
    r.bytes = o.roofline_mb * ((size_t) 1 << 20);
    const size_t nvec = r.bytes / 16;
    uint4* d_buf = nullptr;
    unsigned* d_sink = nullptr;
    CK(cudaMalloc(&d_buf, nvec * 16));
    CK(cudaMalloc(&d_sink, sizeof(unsigned)));
    CK(cudaMemset(d_buf, 0x5a, nvec * 16));
    CK(cudaMemset(d_sink, 0, sizeof(unsigned)));
    auto run = [&](unsigned blocks) {
        strata_ds4_launch(roof_read_kernel, dim3(blocks), dim3(256), 0, s, d_buf, nvec, d_sink);
    };
    static const int kMul[4] = {2, 4, 8, 16};
    const unsigned bmax = (unsigned) std::max<size_t>(1, std::min<size_t>((size_t) kMul[3] * (size_t) sms, nvec / 256));
    {   // clocks up: the read kernel back to back for ramp_ms
        const cudaEvent_t a = ev.e[0], b = ev.e[1];
        CK(cudaEventRecord(a, s));
        for (double spent = 0.0, chunks = 0.0; spent < o.roof_ramp_ms && chunks < 100000.0; ++chunks) {
            for (int i = 0; i < 16; ++i) run(bmax);
            CK(cudaEventRecord(b, s));
            CK(cudaEventSynchronize(b));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, a, b));
            spent += (double) ms;
            CK(cudaEventRecord(a, s));
        }
    }
    for (int c = 0; c < 4; ++c) {
        const unsigned blocks = (unsigned) std::max<size_t>(1, std::min<size_t>((size_t) kMul[c] * (size_t) sms, nvec / 256));
        const Timing t = measure([&] { run(blocks); }, s, ev, o.roof_iters, 1e9, 5.0);
        r.cfg[c] = (double) r.bytes / t.med / 1e6;
        if (r.cfg[c] > r.gbps) {
            r.gbps = r.cfg[c];
            r.blocks = (int) blocks;
        }
    }
    CK(cudaStreamSynchronize(s));
    CK(cudaFree(d_buf));
    CK(cudaFree(d_sink));
    std::printf("roofline %s: %zu МБ, 16-байтные загрузки, блоков по 256 нитей 2/4/8/16 на SM: %.1f / %.1f / %.1f / %.1f ГБ/с"
                " -> %.1f ГБ/с (%d блоков)\n",
                what, o.roofline_mb, r.cfg[0], r.cfg[1], r.cfg[2], r.cfg[3], r.gbps, r.blocks);
    std::fflush(stdout);
    return r;
}

// ------------------------------------------------------------------------------------------------ shapes
struct Row {
    std::string shape, fmt, mode;
    bool extra = false;
    int jobs = 0, k = 0, n = 0, T = 0, iters = 0;
    size_t wbytes = 0;
    double ms = 0.0, ms_min = 0.0, gbps = 0.0, pct = 0.0;
    double quant_ms = -1.0;   // the activations' rounding alone at this T (-1: not measured)
    double dy = -1.0;         // full against kernel outputs, largest relative difference (-1: n/a)
    int nonfinite = 0;
};

struct DevInfo {
    int id = 0;
    std::string name;
    int cc_major = 0, cc_minor = 0, sms = 0;
    size_t mem_total_mb = 0;
    int mem_clock_khz = 0, bus_bits = 0;
    double peak_gbps = 0.0;   // 2 * clock * bus / 8
};

struct State {
    const Opts* o = nullptr;
    cudaStream_t s = nullptr;
    Events* ev = nullptr;
    double roof_gbps = 0.0;
    std::vector<Row> rows;
    size_t min_free = (size_t) -1, mem_total = 0;
};

void note_free(State& st) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        st.min_free = std::min(st.min_free, free_b);
        st.mem_total = total_b;
    }
}

Row make_row(const Shape& sh, const Geom& g, int T, const char* mode, const Timing& t, double roof_gbps) {
    Row r;
    r.shape = sh.name;
    r.fmt = fmt_name(sh.jobs[0].fmt);
    r.mode = mode;
    r.extra = sh.extra;
    r.jobs = g.nj;
    r.k = sh.jobs[0].k;
    r.n = sh.jobs[0].n;
    r.T = T;
    r.iters = t.n;
    r.wbytes = g.wbytes;
    r.ms = t.med;
    r.ms_min = t.min;
    r.gbps = (double) g.wbytes / t.med / 1e6;
    r.pct = roof_gbps > 0.0 ? 100.0 * r.gbps / roof_gbps : 0.0;
    return r;
}

void print_row(const Row& r) {
    std::printf("  %3d  %-6s  %12.6f  %12.6f  %8.1f  %8.2f  ", r.T, r.mode.c_str(), r.ms, r.ms_min, r.gbps, r.pct);
    if (r.quant_ms >= 0.0) std::printf("%10.6f  ", r.quant_ms);
    else std::printf("%10s  ", "-");
    if (r.dy >= 0.0) std::printf("%9.2e", r.dy);
    else std::printf("%9s", "-");
    if (r.nonfinite > 0) std::printf("  ВНИМАНИЕ: %d нечисловых выходов", r.nonfinite);
    std::printf("\n");
    std::fflush(stdout);
}

void run_shape(const Shape& sh, State& st) {
    const Opts& o = *st.o;
    const int nj = (int) sh.jobs.size();
    const int Tmax = *std::max_element(o.ts.begin(), o.ts.end());
    const Geom g = geometry(sh, Tmax);
    const size_t tmax = (size_t) Tmax, kmax = (size_t) g.kmax;

    // device buffers
    uint8_t* d_w = nullptr;
    float *d_x = nullptr, *d_y = nullptr, *d_y2 = nullptr, *d_xc = nullptr, *d_xd = nullptr;
    int8_t* d_xq = nullptr;
    CK(cudaMalloc(&d_w, g.wbytes));
    CK(cudaMalloc(&d_x, g.x()));
    CK(cudaMalloc(&d_y, g.y()));
    CK(cudaMalloc(&d_xc, g.xc()));
    CK(cudaMalloc(&d_xq, g.xq()));
    CK(cudaMalloc(&d_xd, g.xd()));
    if (g.q5k) CK(cudaMalloc(&d_y2, g.y2()));
    note_free(st);

    // random weights and activations
    Rng rng(o.seed ^ (std::hash<std::string>()(sh.name) * 0x9E3779B97F4A7C15ULL));
    for (int j = 0; j < nj; ++j) upload_weights(d_w + g.woff[j], (size_t) sh.jobs[j].n, g.ld[j], sh.jobs[j].fmt, rng);
    {
        std::vector<float> hx(g.x() / sizeof(float));
        for (float& v : hx) v = rng.uni();
        CK(cudaMemcpy(d_x, hx.data(), g.x(), cudaMemcpyHostToDevice));
    }

    // the distinct x's of the shape, rows k apart (what act_q8k rounds), and their int8 form for the kernel-only mode
    std::vector<int> xslot((size_t) nj, 0);
    std::vector<const float*> xsrc;
    std::vector<int> xk;
    for (int j = 0; j < nj; ++j) {
        const JobSpec& js = sh.jobs[j];
        if (j > 0 && same_x(sh.jobs[j - 1], js)) {
            xslot[j] = xslot[j - 1];
            continue;
        }
        const int slot = (int) xsrc.size();
        xslot[j] = slot;
        float* dst = d_xc + (size_t) slot * tmax * kmax;
        for (int c = 0; c < Tmax; ++c)
            CK(cudaMemcpy(dst + (size_t) c * (size_t) js.k, d_x + (size_t) js.x_off + (size_t) c * js.xf_cs,
                          (size_t) js.k * sizeof(float), cudaMemcpyDeviceToDevice));
        xsrc.push_back(dst);
        xk.push_back(js.k);
    }
    const int ndistinct = (int) xsrc.size();
    bool same_k = true;
    for (int i = 1; i < ndistinct; ++i) same_k = same_k && xk[i] == xk[0];
    // the int8 form of every distinct x, all Tmax rows: what the kernel-only mode reads (one launch rounds every
    // distinct x when they share k, as the engine's one multi-item launch does)
    auto round_all = [&] {
        if (same_k) {
            gg::act_q8k(d_xc, ndistinct * Tmax, xk[0], d_xq, d_xd, st.s);
        } else {
            for (int i = 0; i < ndistinct; ++i)
                gg::act_q8k(xsrc[i], Tmax, xk[i], d_xq + (size_t) i * tmax * kmax,
                            d_xd + (size_t) i * tmax * (kmax / 32), st.s);
        }
    };
    round_all();
    CK(cudaStreamSynchronize(st.s));

    // header
    char geo[160];
    if (nj == 1) std::snprintf(geo, sizeof geo, "k=%d n=%d", sh.jobs[0].k, sh.jobs[0].n);
    else std::snprintf(geo, sizeof geo, "k=%d n=%d x%d", sh.jobs[0].k, sh.jobs[0].n, nj);
    std::printf("\n[%s]%s  %s  %s  вес %.2f МБ  (разных x: %d; путь: %s)\n", sh.name, sh.extra ? "  (справочно)" : "",
                fmt_name(sh.jobs[0].fmt), geo, (double) g.wbytes / 1048576.0, ndistinct,
                g.q5k ? q5k_path(sh.jobs[0].k) : "q8");
    std::printf("    T  режим    мс (медиана)    мс (min)      ГБ/с   %%roofline  квант, мс         dy\n");
    std::fflush(stdout);

    std::vector<float> hy(g.ysize), hk(g.ysize);
    for (int T : o.ts) {
        x3::Mat m[x3::kMaxMvJobs];
        x3::MvJob j[x3::kMaxMvJobs];
        iq::MvJob b[x3::kMaxMvJobs];
        for (int i = 0; i < nj; ++i) {
            const JobSpec& js = sh.jobs[i];
            m[i] = x3::Mat{};
            m[i].fmt = js.fmt;
            m[i].K = js.fmt == gg::kFmtGG ? iq::kQ5_K : 0;
            m[i].k = js.k;
            m[i].n = js.n;
            m[i].ld = 0;   // the natural row
            m[i].raw = d_w + g.woff[i];
            j[i] = x3::MvJob{};
            j[i].m = &m[i];
            j[i].xf = d_x + js.x_off;
            j[i].y = d_y + js.y_base;
            j[i].alpha = 1.0f;
            j[i].ncol = T;
            j[i].xf_cs = js.xf_cs;
            j[i].y_cs = js.y_cs;
            if (g.q5k) {
                b[i] = iq::MvJob{};
                b[i].w = (const uint8_t*) m[i].raw;
                b[i].ld = g.ld[i];
                b[i].type = iq::kQ5_K;
                b[i].k = js.k;
                b[i].n = js.n;
                b[i].ncol = T;
                b[i].xq = d_xq + (size_t) xslot[i] * tmax * kmax;
                b[i].xd = d_xd + (size_t) xslot[i] * tmax * (kmax / 32);
                b[i].y = d_y2 + js.y_base;
                b[i].ycs = js.y_cs;
                b[i].alpha = 1.0f;
            }
        }

        // full: what the model calls (the outputs are cleared first, so the readback below holds no stale rows)
        CK(cudaMemsetAsync(d_y, 0, g.y(), st.s));
        const int errs = gg::launch_errors();
        const Timing tf = measure(
            [&] {
                if (!gg::mv(j, nj, st.s)) {
                    std::fprintf(stderr, "ds4_dense_bench: gg::mv(%s, T=%d) failed\n", sh.name, T);
                    std::exit(1);
                }
            },
            st.s, *st.ev, o.iters, o.target_ms, o.warm_ms);
        CK(cudaStreamSynchronize(st.s));
        if (gg::launch_errors() != errs) {
            std::fprintf(stderr, "ds4_dense_bench: %s T=%d: launch errors in gg::mv\n", sh.name, T);
            std::exit(1);
        }
        CK(cudaMemcpy(hy.data(), d_y, g.y(), cudaMemcpyDeviceToHost));
        double ymax = 0.0;
        int nonfinite = 0;
        for (float v : hy) {
            if (!std::isfinite(v)) ++nonfinite;
            else ymax = std::max(ymax, (double) std::fabs(v));
        }
        if (nonfinite > 0) std::fprintf(stderr, "ds4_dense_bench: %s T=%d: %d non-finite outputs\n", sh.name, T, nonfinite);

        // kernel: iq::mv alone on the activations rounded above
        Timing tk;
        double dy = -1.0;
        if (g.q5k && o.kernel) {
            CK(cudaMemsetAsync(d_y2, 0, g.y2(), st.s));
            tk = measure(
                [&] {
                    if (!iq::mv(b, nj, st.s)) {
                        std::fprintf(stderr, "ds4_dense_bench: iq::mv(%s, T=%d) failed\n", sh.name, T);
                        std::exit(1);
                    }
                },
                st.s, *st.ev, o.iters, o.target_ms, o.warm_ms);
            CK(cudaStreamSynchronize(st.s));
            CK(cudaMemcpy(hk.data(), d_y2, g.y2(), cudaMemcpyDeviceToHost));
            double d = 0.0;
            for (size_t i = 0; i < hy.size(); ++i) d = std::max(d, std::fabs((double) hy[i] - (double) hk[i]));
            dy = ymax > 0.0 ? d / ymax : d;
        }

        // quant: the rounding of the distinct x's alone (gg::act_q8k, the engine's q8_quant_multi's stand-in)
        double tq = -1.0;
        if (o.quant) {
            if (same_k) {
                const Timing t = measure([&] { gg::act_q8k(d_xc, ndistinct * T, xk[0], d_xq, d_xd, st.s); }, st.s, *st.ev,
                                         o.iters, o.target_ms, o.warm_ms);
                tq = t.med;
            } else {
                tq = 0.0;
                for (int i = 0; i < ndistinct; ++i) {
                    const float* xs = xsrc[i];
                    const int kk = xk[i];
                    int8_t* q = d_xq + (size_t) i * tmax * kmax;
                    float* d = d_xd + (size_t) i * tmax * (kmax / 32);
                    const Timing t = measure([&] { gg::act_q8k(xs, T, kk, q, d, st.s); }, st.s, *st.ev, o.iters,
                                             o.target_ms, o.warm_ms);
                    tq += t.med;
                }
            }
            CK(cudaStreamSynchronize(st.s));
            round_all();   // (the proxy wrote the first ndistinct * T rows of d_xq)
            CK(cudaStreamSynchronize(st.s));
        }

        Row rf = make_row(sh, g, T, "full", tf, st.roof_gbps);
        rf.quant_ms = tq;
        rf.nonfinite = nonfinite;
        print_row(rf);
        st.rows.push_back(rf);
        if (g.q5k && o.kernel) {
            Row rk = make_row(sh, g, T, "kernel", tk, st.roof_gbps);
            rk.quant_ms = tq;
            rk.dy = dy;
            rk.nonfinite = nonfinite;
            print_row(rk);
            st.rows.push_back(rk);
        }
    }

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_xc);
    cudaFree(d_xq);
    cudaFree(d_xd);
    if (d_y2 != nullptr) cudaFree(d_y2);
}

// ------------------------------------------------------------------------------------------------ summary
struct Summary {
    std::string shape, fmt;
    bool extra = false;
    size_t wbytes = 0;
    double ms_t1 = -1.0, ms_tmax = -1.0;
    double pct_t1 = -1.0;          // full, T = 1
    double pct_ge4 = -1.0;         // full, mean over T >= 4
    double pct_ge4_kernel = -1.0;  // kernel-only, mean over T >= 4
    int tmax = 0;
    int verdict = -1;   // 0 GO, 1 NO-GO, 2 unclear, -1 n/a
};

const char* verdict_text(int v) {
    return v == 0 ? "GO" : v == 1 ? "NO-GO" : v == 2 ? "спорно" : "-";
}

std::vector<Summary> summarize(const std::vector<Row>& rows, const Opts& o) {
    std::vector<Summary> out;
    for (const Row& r : rows) {
        Summary* s = nullptr;
        for (Summary& e : out)
            if (e.shape == r.shape) s = &e;
        if (s == nullptr) {
            out.push_back(Summary{r.shape, r.fmt, r.extra, r.wbytes});
            s = &out.back();
        }
        if (r.T == 1 && r.mode == "full") {
            s->ms_t1 = r.ms;
            s->pct_t1 = r.pct;
        }
        if (r.mode == "full" && r.T > s->tmax) {
            s->tmax = r.T;
            s->ms_tmax = r.ms;
        }
    }
    for (Summary& s : out) {
        double sf = 0.0, sk = 0.0;
        int nf = 0, nk = 0;
        for (const Row& r : rows) {
            if (r.shape != s.shape || r.T < 4) continue;
            if (r.mode == "full") {
                sf += r.pct;
                ++nf;
            } else if (r.mode == "kernel") {
                sk += r.pct;
                ++nk;
            }
        }
        if (nf > 0) s.pct_ge4 = sf / nf;
        if (nk > 0) s.pct_ge4_kernel = sk / nk;
        if (s.fmt == "Q5_K" && !s.extra && s.pct_ge4 >= 0.0)
            s.verdict = s.pct_ge4 < o.go_below ? 0 : s.pct_ge4 >= o.nogo_above ? 1 : 2;
    }
    return out;
}

void print_summary(const std::vector<Summary>& sum, const std::vector<Row>& rows, const Opts& o, double roof_gbps) {
    std::printf("\nСводка: %% от измеренного roofline %.1f ГБ/с (ГБ/с весов / ГБ/с roofline); T>=4 - среднее по T =",
                roof_gbps);
    int nge4 = 0;
    for (int T : o.ts)
        if (T >= 4) {
            std::printf(" %d", T);
            ++nge4;
        }
    if (nge4 == 0) std::printf(" (нет T >= 4: вердикта не будет)");
    std::printf("\n%-28s %-6s %8s %10s %12s %16s   %s\n", "форма", "тип", "T=1", "T>=4 full", "T>=4 kernel",
                "мс(Tmax)/мс(T=1)", "вердикт");
    for (const Summary& s : sum) {
        char ratio[32] = "-";
        if (s.ms_t1 > 0.0 && s.ms_tmax > 0.0) std::snprintf(ratio, sizeof ratio, "%.2f (T=%d)", s.ms_tmax / s.ms_t1, s.tmax);
        char t1[32] = "-", f4[32] = "-", k4[32] = "-";
        if (s.pct_t1 >= 0.0) std::snprintf(t1, sizeof t1, "%.1f", s.pct_t1);
        if (s.pct_ge4 >= 0.0) std::snprintf(f4, sizeof f4, "%.1f", s.pct_ge4);
        if (s.pct_ge4_kernel >= 0.0) std::snprintf(k4, sizeof k4, "%.1f", s.pct_ge4_kernel);
        std::printf("%-28s %-6s %8s %10s %12s %16s   %s\n", s.shape.c_str(), s.fmt.c_str(), t1, f4, k4, ratio,
                    s.extra ? "справочно" : verdict_text(s.verdict));
    }
    // the model's Q5_K shapes together: the mean over the shapes, and their bytes over their time
    double m1 = 0.0, m4 = 0.0, mk = 0.0, b1 = 0.0, t1 = 0.0, b4 = 0.0, t4 = 0.0, bk = 0.0, tk = 0.0;
    int n1 = 0, n4 = 0, nk = 0;
    for (const Summary& s : sum) {
        if (s.fmt != "Q5_K" || s.extra) continue;
        if (s.pct_t1 >= 0.0) {
            m1 += s.pct_t1;
            ++n1;
        }
        if (s.pct_ge4 >= 0.0) {
            m4 += s.pct_ge4;
            ++n4;
        }
        if (s.pct_ge4_kernel >= 0.0) {
            mk += s.pct_ge4_kernel;
            ++nk;
        }
    }
    for (const Row& r : rows) {
        if (r.fmt != "Q5_K" || r.extra) continue;
        if (r.mode == "full" && r.T == 1) {
            b1 += (double) r.wbytes;
            t1 += r.ms;
        }
        if (r.mode == "full" && r.T >= 4) {
            b4 += (double) r.wbytes;
            t4 += r.ms;
        }
        if (r.mode == "kernel" && r.T >= 4) {
            bk += (double) r.wbytes;
            tk += r.ms;
        }
    }
    auto pct = [&](double bytes, double ms) {
        return ms > 0.0 && roof_gbps > 0.0 ? 100.0 * (bytes / ms / 1e6) / roof_gbps : -1.0;
    };
    char a1[32] = "-", a4[32] = "-", ak[32] = "-", c1[32] = "-", c4[32] = "-", ck[32] = "-";
    if (n1 > 0) std::snprintf(a1, sizeof a1, "%.1f", m1 / n1);
    if (n4 > 0) std::snprintf(a4, sizeof a4, "%.1f", m4 / n4);
    if (nk > 0) std::snprintf(ak, sizeof ak, "%.1f", mk / nk);
    if (pct(b1, t1) >= 0.0) std::snprintf(c1, sizeof c1, "%.1f", pct(b1, t1));
    if (pct(b4, t4) >= 0.0) std::snprintf(c4, sizeof c4, "%.1f", pct(b4, t4));
    if (pct(bk, tk) >= 0.0) std::snprintf(ck, sizeof ck, "%.1f", pct(bk, tk));
    std::printf("%-28s %-6s %8s %10s %12s\n", "Q5_K, среднее по формам", "", a1, a4, ak);
    std::printf("%-28s %-6s %8s %10s %12s\n", "Q5_K, сумма байт / сумма мс", "", c1, c4, ck);
    std::printf("Правило (Q5_K, T>=4, full): < %.0f %% -> GO (TC-ядро имеет смысл); >= %.0f %% -> NO-GO; иначе «спорно».\n",
                o.go_below, o.nogo_above);
    std::printf("  Q8_0 и справочные формы в вердикте не участвуют; «квант, мс» - время активационного квантователя\n"
                "  отдельно (прокси act_q8k).\n");
}

// ------------------------------------------------------------------------------------------------ JSON
void json_num(FILE* f, double v) {   // -1: not measured
    if (v < 0.0 || !std::isfinite(v)) std::fprintf(f, "null");
    else std::fprintf(f, "%.9g", v);
}

bool write_json(const std::string& path, const Opts& o, const DevInfo& dev, const Roof& roof, const Roof& roof_end,
                const std::vector<Row>& rows, const std::vector<Summary>& sum, double ev_us) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (f == nullptr) {
        std::fprintf(stderr, "ds4_dense_bench: cannot write %s\n", path.c_str());
        return false;
    }
    std::fprintf(f, "{\n");
    std::fprintf(f,
                 "  \"device\": {\"id\": %d, \"name\": \"%s\", \"cc\": \"%d.%d\", \"sms\": %d, \"mem_total_mb\": %zu, "
                 "\"mem_clock_khz\": %d, \"bus_bits\": %d, \"peak_gbps\": %.1f},\n",
                 dev.id, dev.name.c_str(), dev.cc_major, dev.cc_minor, dev.sms, dev.mem_total_mb, dev.mem_clock_khz,
                 dev.bus_bits, dev.peak_gbps);
    std::fprintf(f,
                 "  \"roofline\": {\"bytes\": %zu, \"gbps\": %.3f, \"gbps_end\": %.3f, \"blocks\": %d, \"iters\": %d, "
                 "\"cfg_gbps\": [%.3f, %.3f, %.3f, %.3f]},\n",
                 roof.bytes, roof.gbps, roof_end.gbps, roof.blocks, o.roof_iters, roof.cfg[0], roof.cfg[1], roof.cfg[2],
                 roof.cfg[3]);
    std::fprintf(f,
                 "  \"opts\": {\"iters\": %d, \"target_ms\": %.3f, \"warm_ms\": %.3f, \"seed\": %llu, \"go_below\": %.1f, "
                 "\"nogo_above\": %.1f, \"event_overhead_us\": %.3f},\n",
                 o.iters, o.target_ms, o.warm_ms, o.seed, o.go_below, o.nogo_above, ev_us);
    std::fprintf(f, "  \"ts\": [");
    for (size_t i = 0; i < o.ts.size(); ++i) std::fprintf(f, "%s%d", i ? ", " : "", o.ts[i]);
    std::fprintf(f, "],\n");
    std::fprintf(f, "  \"rows\": [\n");
    for (size_t i = 0; i < rows.size(); ++i) {
        const Row& r = rows[i];
        std::fprintf(f,
                     "    {\"shape\": \"%s\", \"fmt\": \"%s\", \"mode\": \"%s\", \"extra\": %s, \"jobs\": %d, \"k\": %d, "
                     "\"n\": %d, \"T\": %d, \"iters\": %d, \"wbytes\": %zu, \"ms\": ",
                     r.shape.c_str(), r.fmt.c_str(), r.mode.c_str(), r.extra ? "true" : "false", r.jobs, r.k, r.n, r.T,
                     r.iters, r.wbytes);
        json_num(f, r.ms);
        std::fprintf(f, ", \"ms_min\": ");
        json_num(f, r.ms_min);
        std::fprintf(f, ", \"gbps\": ");
        json_num(f, r.gbps);
        std::fprintf(f, ", \"pct_roofline\": ");
        json_num(f, r.pct);
        std::fprintf(f, ", \"quant_ms\": ");
        json_num(f, r.quant_ms);
        std::fprintf(f, ", \"dy\": ");
        json_num(f, r.dy);
        std::fprintf(f, ", \"nonfinite\": %d}%s\n", r.nonfinite, i + 1 < rows.size() ? "," : "");
    }
    std::fprintf(f, "  ],\n");
    std::fprintf(f, "  \"summary\": [\n");
    for (size_t i = 0; i < sum.size(); ++i) {
        const Summary& s = sum[i];
        std::fprintf(f,
                     "    {\"shape\": \"%s\", \"fmt\": \"%s\", \"extra\": %s, \"wbytes\": %zu, \"tmax\": %d, \"pct_t1\": ",
                     s.shape.c_str(), s.fmt.c_str(), s.extra ? "true" : "false", s.wbytes, s.tmax);
        json_num(f, s.pct_t1);
        std::fprintf(f, ", \"pct_tge4_full\": ");
        json_num(f, s.pct_ge4);
        std::fprintf(f, ", \"pct_tge4_kernel\": ");
        json_num(f, s.pct_ge4_kernel);
        std::fprintf(f, ", \"ms_t1\": ");
        json_num(f, s.ms_t1);
        std::fprintf(f, ", \"ms_tmax\": ");
        json_num(f, s.ms_tmax);
        std::fprintf(f, ", \"verdict\": \"%s\"}%s\n", verdict_text(s.verdict), i + 1 < sum.size() ? "," : "");
    }
    std::fprintf(f, "  ]\n}\n");
    const bool ok = std::ferror(f) == 0;
    return std::fclose(f) == 0 && ok;
}

// ------------------------------------------------------------------------------------------------ --list
void print_list(const std::vector<Shape>& shapes, const Opts& o) {
    const int Tmax = *std::max_element(o.ts.begin(), o.ts.end());
    const size_t roof_bytes = o.roofline_mb * ((size_t) 1 << 20);
    std::printf("Формы (k = вход, n = выход; T = ncol; вес = байты весов, читаемые за вызов):\n");
    std::printf("  %-28s %-6s %7s %7s %9s %9s  %s\n", "форма", "тип", "заданий", "k", "n", "МБ", "путь");
    size_t all = 0, peak = 0;
    for (const Shape& sh : shapes) {
        const Geom g = geometry(sh, Tmax);
        all += g.wbytes;
        if (!sh.extra) peak = std::max(peak, g.total());
        char t[64];
        if (sh.jobs.size() == 1) std::snprintf(t, sizeof t, "%d", sh.jobs[0].n);
        else std::snprintf(t, sizeof t, "%d x%zu", sh.jobs[0].n, sh.jobs.size());
        std::printf("  %-28s %-6s %7zu %7d %9s %9.2f  %s%s%s\n", sh.name, fmt_name(sh.jobs[0].fmt), sh.jobs.size(),
                    sh.jobs[0].k, t, (double) g.wbytes / 1048576.0, g.q5k ? q5k_path(sh.jobs[0].k) : "q8",
                    sh.extra ? "  (справочно)" : "", selected(sh, o) ? "" : "  (пропущена фильтром)");
    }
    // gg::mv's per-stream scratch: 8 * 16 * 32768 int8 + scales, 8 * 8192 floats, 16 * 8192 + 16 * 8 * 8192 int8 + scales
    const size_t scratch = 6u * 1024u * 1024u;
    std::printf("Всего весов: %.1f МБ; формы идут по одной, веса каждой освобождаются после замера.\n", (double) all / 1048576.0);
    std::printf("Буфер roofline: %zu МБ (освобождается до форм).\n", o.roofline_mb);
    std::printf("Пик VRAM стенда: max(буфер roofline, самая большая форма) + scratch gg::mv ~ %.0f МБ + контекст CUDA.\n",
                (double) (std::max(roof_bytes, peak) + scratch) / 1048576.0);
    std::printf("T: ");
    for (int T : o.ts) std::printf("%d ", T);
    std::printf("(наибольшее T = %d)\n", Tmax);
}

}  // namespace

int main(int argc, char** argv) {
    Opts o;
    if (!parse_args(argc, argv, o)) {
        usage(argv[0]);
        return 2;
    }
    if (o.help) {
        usage(argv[0]);
        return 0;
    }
    const int Tmax = *std::max_element(o.ts.begin(), o.ts.end());
    const std::vector<Shape> shapes = make_shapes(Tmax);
    if (!shapes_ok(shapes, Tmax)) return 2;
    if (o.list) {
        print_list(shapes, o);
        return 0;
    }
    int nsel = 0;
    for (const Shape& sh : shapes) nsel += selected(sh, o) ? 1 : 0;
    if (nsel == 0) {
        std::fprintf(stderr, "ds4_dense_bench: no shape matches --filter\n");
        return 2;
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIPPED: no CUDA device found\n");
        return 77;
    }
    if (o.device >= ndev) {
        std::fprintf(stderr, "ds4_dense_bench: --device %d: only %d device(s)\n", o.device, ndev);
        return 2;
    }
    CK(cudaSetDevice(o.device));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, o.device));
    DevInfo dev;
    dev.id = o.device;
    dev.name = prop.name;
    dev.cc_major = prop.major;
    dev.cc_minor = prop.minor;
    dev.sms = prop.multiProcessorCount;
    dev.mem_total_mb = (size_t) (prop.totalGlobalMem >> 20);
    dev.mem_clock_khz = prop.memoryClockRate;
    dev.bus_bits = prop.memoryBusWidth;
    dev.peak_gbps = 2.0 * (double) prop.memoryClockRate * 1e3 * (double) prop.memoryBusWidth / 8.0 / 1e9;
    std::printf("ds4_dense_bench: устройство %d: %s (sm_%d%d, %d SM, %zu МБ VRAM, память %d МГц x %d бит -> %.1f ГБ/с по паспорту)\n",
                dev.id, dev.name.c_str(), dev.cc_major, dev.cc_minor, dev.sms, dev.mem_total_mb, dev.mem_clock_khz / 1000,
                dev.bus_bits, dev.peak_gbps);

    cudaStream_t s = nullptr;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    if (!gg::prepare(s)) {
        std::fprintf(stderr, "ds4_dense_bench: gg::prepare failed (no VRAM for the engine's scratch?)\n");
        return 1;
    }
    Events ev(o.iters);
    State st;
    st.o = &o;
    st.s = s;
    st.ev = &ev;
    note_free(st);
    const size_t free_start = st.min_free;
    std::printf("режимы: full = gg::mv (диспетчеризация + квантование активаций)%s%s; до %d итераций, цель %.0f мс, прогрев %.0f мс\n",
                o.kernel ? "; kernel = iq::mv (только ядро, Q5_K)" : "; kernel выключен",
                o.quant ? "; квант = act_q8k отдельно" : "", o.iters, o.target_ms, o.warm_ms);
    std::fflush(stdout);

    const double ev_us = event_overhead_us(s, ev, std::min(o.iters, 200));
    std::printf("накладные расходы пары событий CUDA: %.2f мкс (не вычитаются)\n", ev_us);

    const Roof roof = measure_roofline(o, s, ev, dev.sms, "до форм");
    st.roof_gbps = roof.gbps;
    if (roof.gbps > 1.005 * dev.peak_gbps)
        std::printf("ВНИМАНИЕ: измеренный roofline выше паспортных %.1f ГБ/с (memoryClockRate из CUDA API): на этой карте\n"
                    "  паспортная цифра не предел, ориентир - измеренный roofline\n",
                    dev.peak_gbps);

    for (const Shape& sh : shapes) {
        if (!selected(sh, o)) continue;
        run_shape(sh, st);
    }

    const Roof roof_end = measure_roofline(o, s, ev, dev.sms, "после форм");
    if (roof.gbps > 0.0 && std::fabs(roof_end.gbps - roof.gbps) > 0.05 * roof.gbps)
        std::printf("ВНИМАНИЕ: roofline до и после форм разошлись больше чем на 5 %% (%.1f против %.1f ГБ/с): "
                    "частоты карты менялись во время прогона\n",
                    roof.gbps, roof_end.gbps);

    const std::vector<Summary> sum = summarize(st.rows, o);
    print_summary(sum, st.rows, o, roof.gbps);
    note_free(st);
    std::printf("\nVRAM: свободно в начале %zu МБ, минимум за прогон %zu МБ из %zu МБ.\n", free_start >> 20, st.min_free >> 20,
                st.mem_total >> 20);

    bool ok = true;
    if (!o.json.empty()) {
        ok = write_json(o.json, o, dev, roof, roof_end, st.rows, sum, ev_us);
        if (ok) std::printf("JSON: %s\n", o.json.c_str());
    }
    cudaStreamDestroy(s);
    return ok ? 0 : 1;
}
