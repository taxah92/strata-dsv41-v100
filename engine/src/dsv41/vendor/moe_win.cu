// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/dsv41/vendor/moe_win.cu - the window's expert grouping kernel.
// Extracted from Project Maya's src/kernels/cuda/glm_fast.cu (MIT, see third_party/project-maya/NOTICE.md).
#include "../ds4_launch.h"   // strata_ds4_launch: <<<>>> on CUDA and HIP, a dispatch on Metal
#include "strata/dsv41/moe_win.hpp"
#include <cstdio>
#include <cstdlib>

namespace strata::dsv41k::glmf {
namespace {
constexpr int kWinEnt = kMaxWinTokens * 8;

// the entries grouped by expert slot (in order of first appearance), each group's members in entry order (t * 8 + i)
// (the tables in shared memory: as locals they were a 2.6 KB stack a thread, which the driver reserves for every thread
// the device can hold - ~420 MB on a V100 - and a launch failed "out of memory" once the expert pool had the rest)
__global__ void moe_win_group_kernel(const MoeWin w) {
    __shared__ unsigned long long gp[kWinEnt];
    __shared__ int cnt[kWinEnt], gof[kWinEnt], fill[kWinEnt + 1];
    if (threadIdx.x != 0) return;
    int ng = 0;
    for (int t = 0; t < w.T; ++t)
        for (int i = 0; i < 8; ++i) {
            const int e = t * 8 + i;
            gof[e] = -1;
            const unsigned long long p = i < w.k ? w.plan_ptr[e] : 0ull;
            if (p == 0ull) continue;
            int g = 0;
            while (g < ng && gp[g] != p) ++g;
            if (g == ng) {
                gp[ng] = p;
                cnt[ng++] = 0;
            }
            ++cnt[g];
            gof[e] = g;
        }
    fill[0] = 0;
    for (int g = 0; g < ng; ++g) {
        w.grp_ptr[g] = gp[g];
        w.grp_start[g] = fill[g];
        fill[g + 1] = fill[g] + cnt[g];
    }
    w.grp_start[ng] = fill[ng];
    for (int e = 0; e < w.T * 8; ++e)
        if (gof[e] >= 0) w.grp_ent[fill[gof[e]]++] = e;
    *w.n_groups = ng;
}
// Parallel 128-thread grouping kernel (Step 3.1): bit-identical group & member order to moe_win_group_kernel.
__global__ void __launch_bounds__(128) moe_win_group_v70_kernel(const MoeWin w) {
    static_assert(kWinEnt <= 128, "kWinEnt fits in 128 threads");
    __shared__ unsigned long long s_p[128];
    __shared__ int s_gid[128], s_gcnt[128], s_start[129];
    __shared__ int s_wcnt[4], s_woff[4];

    const int tid = (int) threadIdx.x;
    const int n_ent = w.T * 8;
    const unsigned long long my_p = (tid < n_ent && (tid & 7) < w.k) ? w.plan_ptr[tid] : 0ull;
    s_p[tid] = my_p;
    __syncthreads();

    int first = -1, rank = 0, cnt = 0;
    if (my_p != 0ull) {
        first = tid;
        for (int j = 0; j < tid; ++j) {
            if (s_p[j] == my_p) {
                if (first == tid) first = j;
                ++rank;
            }
        }
        if (first == tid) {
            for (int j = tid; j < n_ent; ++j)
                if (s_p[j] == my_p) ++cnt;
        }
    }

    const int wp = tid >> 5, lane = tid & 31;
    const unsigned lmask = __ballot_sync(0xffffffffu, first == tid);
    if (lane == 0) s_wcnt[wp] = __popc(lmask);
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < 4; ++i) {
            s_woff[i] = acc;
            acc += s_wcnt[i];
        }
        *w.n_groups = acc;
    }
    __syncthreads();

    if (first == tid) {
        const unsigned pre = lane == 0 ? 0u : ((1u << lane) - 1u);
        const int g = s_woff[wp] + __popc(lmask & pre);
        s_gid[tid] = g;
        s_gcnt[g] = cnt;
        w.grp_ptr[g] = my_p;
    }
    __syncthreads();

    if (tid == 0) {
        const int ng = s_woff[3] + s_wcnt[3];
        int acc = 0;
        for (int g = 0; g < ng; ++g) {
            s_start[g] = acc;
            w.grp_start[g] = acc;
            acc += s_gcnt[g];
        }
        s_start[ng] = acc;
        w.grp_start[ng] = acc;
    }
    __syncthreads();

    if (my_p != 0ull) {
        const int g = s_gid[first];
        w.grp_ent[s_start[g] + rank] = tid;
    }
}

bool moe_win_v70_enabled() {
    static const bool on = [] {
        if (const char* e = std::getenv("STRATA_DS4_MOE_V70")) return std::atoi(e) != 0;
        int dev = 0, maj = 0, min = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            return maj == 7 && min == 0;
        }
        return false;
    }();
    return on;
}
}  // namespace

void moe_win_group(const MoeWin& w, cudaStream_t s) {
    if (moe_win_v70_enabled() && w.T * 8 <= 128)
        strata_ds4_launch(moe_win_group_v70_kernel, 1, 128, 0, s, w);
    else
        strata_ds4_launch(moe_win_group_kernel, 1, 32, 0, s, w);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dsv41: moe_win_group: %s\n", cudaGetErrorString(e));
        std::abort();
    }
}
}  // namespace strata::dsv41k::glmf
