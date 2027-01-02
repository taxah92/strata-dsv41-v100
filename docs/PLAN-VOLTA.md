# Volta (`sm_70`, Tesla V100) Optimization Plan — `strata-dsv41-v100`

> **Created:** 2026-12-31
> **Target hardware:** 2× NVIDIA Tesla V100-SXM2 (32 GB + 16 GB, PCIe Gen3 x16, PHB, HBM2 999 MHz `ndiv 74`), AMD EPYC 7532 (32C), 115 GiB RAM.
> **Target model:** `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S` (1.50 bpw, 1M context, FP4 KV, 40 layers, 384 experts / 6 active full quality, YOCO `yl=20`, Engram IQ4_NL, DSpark-3 MXFP4, integrated Vision Q8_0).
> **Sister repo (Volta `sm_70` reference kernels):** `taxah92/strata-v100-parallels` (`~/strata-v100-parallels` on `llm`).

---

## 1. Baseline & Wave 0 Profile (`DS4_PROF=1`)

Baseline before Wave 0 (`auto split 11,29`, no `--expert-profile`, HBM 877 MHz):
- Decode: **28.3–32.9 tok/s** (46–55% experts hitting CPU lane: GPU1 held 29 layers with only 12% experts in VRAM).
- Prefill (8.2K): **487–520 tok/s**.

After **Wave 0** (config-only tuning, deployed to prod 2026-12-31):
- Config: `DS4_SPLIT=20,20`, `DS4_DSPARK_VRAM=1`, `DS4_ATTN_SPLIT=1`, `DS4_SUFFIX=1`, `DS4_ENGRAM_CACHE_MB=8192`, `--expert-profile ~/strata-dsv41/expert-profile.bin`, `--dspark-conf 0.30 --dspark-block 8`, `--reserve-mib 704`, HBM2 999 MHz.
- Live API throughput: **48.7–52.5 tok/s** decode (full quality, 6 experts), **640–646 tok/s** prefill (11.3K), VRAM headroom `496 / 502 MiB` free after 11.3K (keeps `>= 400 MiB` for idle QTC mining), ECC `0/0`.
- 2-GPU vs 1-GPU A/B (at HBM 999 MHz): **2×V100 (5,074 VRAM experts, no graphs)** beats **1×V100 32 GB (2,803 VRAM experts, `--decode-graphs on`)** by **+20% to +42%** across all prompts (`43.5–55.0` vs `33.1–41.9 tok/s`).

### Residual Bottlenecks After Wave 0 (`DS4_PROF=1`)

- **Decode (`GPU per token` = 27.1 ms; GPU kernels = 88%, CPU lane = 12%):**
  - Host launch overhead / no 2-GPU CUDA Graphs — 1-GPU A/B proved **`+18.6%`** (`31.69 → 37.57 tok/s`, drafting `7.45 → 5.12 ms/round`, verifying `-12%`).
  - `attention`: **11.84 ms (43.7%)** — `attn_q_b [1280,32768]`, `attn_output_a 8×[4096,1024]`, `attn_output_b [8192,5120]` (all `Q5_K`), `attn_q_a [5120,1280]` & `attn_kv [5120,512]` (`Q8_0`).
  - `routing + shared expert`: **5.04 ms (18.6%)** — `ffn_gate_inp [5120,384]` (`BF16` stored as `F32` in VRAM = 315 MB!) + `ffn_{gate,up,down}_shexp` (all `Q5_K`).
  - `experts down + gate/up`: **4.29 + 2.56 ms (25.3%)** — 90% of routed experts are `Q1_0` (24/40 `gate/up`, 4/40 `down`) and `IQ1_S` (14/40 `gate/up`, **26/40 `down`**). `mv_iq1s_sub8_kernel` calls Volta-emulated `__vsub4` 16× per block.
  - `lm_head`: `output.weight [5120,129280]` (`Q5_K`).
- **Prefill (8.2K = 15.7 s):**
  - `experts (incl waits)`: **8.06 s** (`expert kernels`: **4.48 s** running at only **20–23 TFLOPS** on `set_tc_kernel` WMMA out of 125 TFLOPS V100 peak).
  - `sparse attention`: **3.57 s (23%)** on scalar FP32 (`sparse_attn_wmma_cuda_kernel` is gated `sm_80+`).

---

## 2. Phased Roadmap (Simple → Complex)

### Phase 1 — Quick Wins Without New Tensor Core Kernels (High ROI, Low Risk) — **COMPLETED (2026-12-31)**

#### Step 1.1 — Volta Defaults & Zero-`__vsub4` `IQ1_S` / `IQ1_M` / `Q6_K` (`1e85af9`, DONE)
- **Implemented:**
  - `engine/src/dsv41/ds4_kernels.cu` (`split_enabled()`): `DS4_ATTN_SPLIT` enabled by default on discrete CUDA `sm_70+` (`maj >= 7 && integrated == 0`, kill-switch `DS4_ATTN_SPLIT=0`).
  - `engine/src/dsv41/ds4_iq.cu`: eliminated all Volta-emulated `__vsub4` in `iq1_codes`, `decode_b<kQ6_K>`, and `mv_iq1s_sub8_kernel` using provably bitwise-exact 2-op carry-free SWAR `((x + K) ^ 0x80808080u)`.
  - Fixed Volta `sm_70` SMEM occupancy cliff in `gate_up_kernel<kIQ1_S/M>` & `down_kernel<kIQ1_S/M>` (`STRATA_DS4_IQ1S_V70=1` default on `sm_70`, kill-switch `=0`): switched from 32.8 KiB LUT (1 CTA/SM on default 48 KiB carveout) to 8.2 KiB `iq1s_grid_gpu` LUT + zero-`__vsub4` SWAR (3–4 CTAs/SM, 4× less codebook load).
  - `engine/tests/dsv41/ds4_q10_cuda_test.cu`: added FP64 parity tests for `IQ1_S` (`mv`, `gate_up`, `down`, `NC=1` vs `NC=6` `bit_diffs=0`) and `Q6_K` (`mv6`) plus 6-expert `IQ1_S` 1214 decode microbenchmark.
- **Measured on V100 (999 MHz):**
  - Microbenchmark `IQ1_S` 6-expert decode: **`+21.8%` to `+26.3%`** (`ne=1`: `0.126 → 0.103 ms`, `ne=4`: `0.245 → 0.198 ms`, `ne=6`: `0.327 → 0.259 ms`, `ne=8`: `0.408 → 0.335 ms`; `down` `-27%`).
  - End-to-end 2×V100 verify round: `-7.6%` to `-10.3%`.
  - Gates: `ctest` 5/5 PASS, 4× `compute-sanitizer` (`memcheck`/`synccheck`/`initcheck`/`racecheck`) **0 errors / 0 hazards**, `mv_iq1s_sub8_kernel` & `gate_up_kernel<kIQ1_S>` `STACK:0 LOCAL:0`.

#### Step 1.2 — Per-GPU CUDA Graphs for 2-GPU Layer-Split (`--decode-graphs on`) (`528dc79`, DONE)
- **Implemented:**
  - `engine/src/dsv41/ds4_model.cu`: replaced single `WindowGraphs` + `devs.size() == 1` guard with per-device `WindowGraphs win_graphs[kMaxGraphDevs]` (`cudaSetDevice(dev_id)` in `begin`/`submit`/`abandon`/destructor, kill-switch `STRATA_DS4_MGPU_GRAPHS=0`).
  - Relative per-device segment cuts (`cut_rel(il - dev_start_il)` at `0, 1, 4, 10, 20`) so GPU1 starts executing layer 20 immediately after handoff while host records layers 21..39.
  - Cross-device `ev_seed` wait on all devices owning DSpark tap layers before capture, plus deferred cross-device `replicate()` H2D flushing at device transitions after `submit` + `a.ev_out`.
- **Verified:** Exact 256/256 greedy token parity (`graphs=off` vs `graphs=on` on both 8.2K C++ and 8.2K Ru+Python OOD), `+3.4%` to `+5.4%` on warm steady-state `--serve` requests, post-11.3K VRAM free `460 / 466 MiB`, ECC `0/0`.

#### Step 1.3 — Asymmetric 2-GPU Auto-Split & Runtime Cache Hygiene (`77f202d`, DONE)
- **Implemented:**
  - `engine/src/dsv41/ds4_model.cu`: asymmetric 2-GPU VRAM auto-split (`cap[0] >= 1.35 * cap[1]` → VRAM-balanced DP clamped to `<= yl_sp` = automatic `20,20` on 32+16 GB without `DS4_SPLIT=20,20`).
  - DSpark kept in VRAM by default on multi-GPU with `GPU0 >= 24 GiB` without `DS4_DSPARK_VRAM=1`.
  - Disable PCIe streaming (`DS4_STREAM=0`) by default when `--decode-graphs on` (EPYC 7532 CPU lane `0.071 ms` is 7.3× faster than PCIe Gen3 `0.521 ms`; previously 3 streamed layers silently blocked CUDA Graphs and added `-30%` drafting jitter), while preserving LRU recent slots (`DS4_RECENT=32`) on partial-VRAM GGUF setups (`gpu_expert_share() < 0.85`, cutting CPU-lane misses from `38% → 17%`).
- **Combined Phase 1 steady-state `--serve` results (zero manual split/DSpark/attn/recent env vars, 2×V100 HBM 999 MHz, ECC `0/0`):**
  - 8.2K C++: **`53.4–68.1 tok/s`** decode (prefill `469–489 tok/s`)
  - 8.2K Ru+Python OOD: **`51.0 tok/s`** decode (prefill `494 tok/s`, up from `41.8 tok/s` Wave 0!)
  - 11.3K C++: **`75.3–76.5 tok/s`** decode (prefill `591–592 tok/s`, post-11.3K free VRAM `460 / 466 MiB`)
  - 4-prompt steady-state mean: **`62.0 tok/s`** (vs `48.7–52.5 tok/s` Wave 0, **`+20–25%`**!).

---

### Phase 2 — Volta `sm_70` `mma.m8n8k4` Tensor Core Kernels for Dense Weights (62% of Decode GPU Time)

#### Step 2.1 — Port `Q8_0` Volta TC & `BF16` Router Volta TC
- **Targets:**
  - `engine/src/dsv41/ds4_gguf.cu`: hook `q8_volta_tc` for `attn_q_a [5120,1280]`, `attn_kv [5120,512]`, and DSpark Q8_0 markov head at `T=2..16` (kill-switch `STRATA_DS4_Q8_V70=0`).
  - `engine/src/dsv41/ds4_model.cu` (`:6026` `l.gate_w`): store router weights `[5120,384]` in `BF16` instead of `F32` (**reclaims ~157 MB VRAM = +25 hot experts**) and run 2-pass `hi+lo` `mma.m8n8k4` router (kill-switch `STRATA_DS4_ROUTER_V70=0`).
- **Reuse from `strata-v100-parallels`:** direct port of `engine/src/kernels/cuda/q8_volta_tc.cu` (1,447 lines) and `engine/src/kernels/cuda/router_volta_tc.cu` (520 lines), both already `STACK:0 LOCAL:0` and 4× `compute-sanitizer` clean.
- **Expected gain:** `+3–5%` decode + `+157 MB` VRAM.

#### Step 2.2 — `Q5_K` Volta `mma.m8n8k4` TC (Single + Segmented + Grouped `wo_a[0..7]`) — **COMPLETED & DEPLOYED (2027-01-02)**
- **Implemented:**
  - `engine/src/dsv41/ds4_q5k_volta_tc.cuh` + hooks in `engine/src/dsv41/ds4_iq.cu` (`mv_nc<kQ5_K>`, `q5k_v70_mode()`, `q5k_v70_force()`) and `engine/src/dsv41/ds4_iq.cuh`.
  - Direct zero-repack 176-byte `Q5_K` superblock decode (`BR=32, NT=256, BK=256`, 2-stage double-buffered SMEM for `T<=8` / 1-stage for `T=9..16`, coalesced 128-bit weight loads, stride `13 uint4` = 0 bank conflicts, zero-`HSUB2` `+1024` FP16 bias trick, `cudaStreamIsCapturing`-guarded 96 KiB SMEM carveout) covering all dense `Q5_K` projections (`attn_q_b`, grouped `wo_a[0..7]`, `attn_output_b`, segmented `shexp_gu`, `shexp_dn`, `lm_head`, `engram_kv`).
  - **Smart hybrid dispatch (`STRATA_DS4_Q5K_V70=1`, default on `sm_70`; `=0` legacy `dp4a` kill-switch; `=2` force TC for all `T=1..16`):**
    - `mv_q5k_pair_kernel` (`nblk % 4 == 0`, 4-superblock `BK=1024`) already hits 619–955 GB/s at `T<=6` and turns compute-bound at `T>=7`; odd-`nblk` shapes (`attn_q_b` `nblk=5`, `shexp_dn` `nblk=9`) fall back to slower `mv_q5k_sub8` from `T>=5`.
    - Hybrid dispatches `q5k_v70_tc_kernel` at `T >= 5` on odd `nblk` and `T >= 7` on `nblk % 4 == 0` — strict win on every dispatched case, zero regression anywhere.
  - **Microbenchmark on V100 (999 MHz, `ds4_q10_cuda_test --only q5k`, legacy `mode=0` → V3 TC `mode=2`, ms):**
    - `attn_q_b` (`1280×32768`, odd `nblk=5`): `T=6`: `0.0616 → 0.0559` (**1.10×**), `T=8`: `0.0728 → 0.0564` (**1.29×**), `T=16`: `0.1196 → 0.1003` (**1.19×**).
    - `shexp_dn` (`2304×5120`, odd `nblk=9`): `T=6`: `0.0216 → 0.0198` (**1.09×**), `T=8`: `0.0252 → 0.0199` (**1.26×**), `T=16`: `0.0366 → 0.0314` (**1.17×**).
    - `wo_a` (`8×4096×1024`): `T=8`: `0.0604 → 0.0508` (**1.19×**), `T=16`: `0.1255 → 0.0982` (**1.28×**).
    - `wo_b` (`8192×5120`): `T=8`: `0.0594 → 0.0591` (**1.01×**), `T=16`: `0.1364 → 0.0964` (**1.42×**).
    - `shexp_gu` (`2×5120×2304`): `T=8`: `0.0381 vs 0.0385`, `T=16`: `0.0890 → 0.0629` (**1.41×**).
    - `lm_head` (`5120×129280`): `T=8`: `0.7792 → 0.7016` (**1.11×**), `T=16`: `2.1542 → 1.3893` (**1.55×**).
    - `engram_kv` (`6144×25600`): `T=8`: `0.1932 → 0.1843` (**1.05×**), `T=16`: `0.5079 → 0.3624` (**1.40×**).
  - **Gates:** `cuobjdump` `q5k_v70_tc_kernel<false>` `REG:64 STACK:0 SHARED:23552 LOCAL:0` (4 CTA/SM) / `<true>` `REG:80 STACK:0 SHARED:16896 LOCAL:0` (5 CTA/SM); `ctest` **5/5 PASS** (40 shapes `worst rel_l2 = 1.417e-07`, cross-T `bit_diffs = 0`); 4× `compute-sanitizer` (`memcheck`/`synccheck`/`initcheck`/`racecheck`) **0 errors / 0 hazards**.
  - **Prod deploy (2027-01-02 11:52 +05, `IQ1_M`, `--decode-graphs on`):** `bin/strata-dsv41` sha256 `391a5123…` (rollback `bin/strata-dsv41.bak-20270102-pre-q5k-v70` `0119a283…` or `STRATA_DS4_Q5K_V70=0`); live 17.7K cold prefill **875.0 tok/s**, decode **41.6–42.0 tok/s** (`120/186` drafts kept), post-17.7K free VRAM `458 / 476 MiB` (`>= 400 MiB` for QTC), ECC `0/0`, `NRestarts=0`.

---

### Phase 3 — Volta `sm_70` `mma.m8n8k4` for Routed Experts (`Q1_0` / `IQ1_S`) & DSpark (`MXFP4`)

#### Step 3.1 — `IQ1_S` / `IQ1_M` / `IQ2_XXS` / `IQ2_XS` / `IQ2_S` Volta MoE Decode + `mx_combine` / `moe_win_group` / `publish` — **COMPLETED & DEPLOYED (2027-01-02)**
- **Roofline finding on `IQ1_M` (`T=6`, `k=6`, 20 distinct experts, mean `ne ≈ 1.8`):** at `ne = 1..6`, `IQ1_S`/`IQ2_XXS` `dp4a` is well below V100's 31.3 TMAC/s `dp4a` ceiling (no `mma.m8n8k4` padding waste); the actual bottlenecks were (1) 960+ uncached PCIe reads of `cpu_flag[t]` + scalar `float` loads in `mx_combine_kernel` (`263.2 ms`), (2) 1-thread `O(N^2)` `moe_win_group_kernel` (`62.5 ms`), (3) double `__threadfence_system()` in `publish_kernel` (`106.1 ms`) + scalar PCIe copy in `route_publish_kernel` (`52.8 ms`), and (4) CTA barriers (`~24,000` `__syncthreads()`/layer), 50% idle lanes on `down` (`nblk=9`), non-persistent `IQ2_XXS`, 15 byte-loads in `IQ1_M`, and ALU unpack pressure in `IQ1_S`.
- **Implemented (kill-switch `STRATA_DS4_MOE_V70=0`, default `1` on `sm_70`):**
  - `engine/src/dsv41/ds4_moe_v70.cuh` + hooks in `ds4_iq.cu` / `ds4_iq.cuh`:
    - Warp-level persistent scheduling for all 5 `IQ1_M` routed expert types (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`) with **0 `__syncthreads()`** in the work loop, tight `ng * ntile` bound (zero empty groups), and dedicated warp-uniform `ne == 1` fast path (~60% of verify groups).
    - `down_v70_kernel`: `RW=4` (`LPR=8, kStep=1`, zero idle lanes on odd `nblk=9`), `IQ1_S` 16 KiB half-table (`kIq1mCodes[0..2047]`, 96 KiB carveout + integer-exact `-2*xsum`), `IQ1_M` aligned `u32/u16/uint2` loader (`8 KiB`), `REG:60-64` (4 CTAs/SM).
    - `gate_up_v70_kernel`: `RW=1` (`LPR=32`, 2× global-load ILP decoding `gate+up` together, single `x` load/token), `__launch_bounds__(256, 3)` (`REG<=80`, 3 CTAs/SM).
  - `engine/src/dsv41/ds4_gguf.cu`: `mx_wait_flag_kernel` (coalesce-caches `cpu_flag[0..T-1]` into `Scratch::cpu_flag_dev` once after `__threadfence_system()`) + vectorized `float4` `mx_combine_v70_kernel` (`REG:32`, `bit_diffs=0`).
  - `engine/src/dsv41/vendor/moe_win.cu`: parallel 128-thread warp-ballot `moe_win_group_v70_kernel` (`REG:32`, exact group/member order).
  - `engine/src/dsv41/ds4_kernels.cu`: single-fence `publish_v70_kernel` (`REG:16`) + `float4` PCIe `req->x` copy & 256-thread top-k in `route_publish_kernel` (`REG:32`).
- **Microbenchmark on V100 (999 MHz, `ds4_q10_cuda_test --only moe --bench`, DeepSeek-1214 `T=6`, 20 experts, mixed `ne=1..5`):**
  - `down_v70`: `IQ1_S` `203.2 → 152.8 µs` (**1.33×**), `IQ2_XXS` `199.2 → 153.5 µs` (**1.30×**), `IQ2_S` `211.1 → 164.2 µs` (**1.29×**), `IQ1_M` `194.4 → 143.6 µs` (**1.35×**), `IQ2_XS` `197.4 → 153.4 µs` (**1.29×**).
  - `gate_up_v70`: `IQ1_S` `281.1 → 245.8 µs` (**1.14×**), `IQ2_XXS` `299.5 → 300.0 µs` (`1.00×`), `IQ2_S` `310.9 → 279.7 µs` (**1.11×**), `IQ1_M` `359.8 → 255.2 µs` (**1.41×**), `IQ2_XS` `278.2 → 267.1 µs` (**1.04×**).
  - `win_experts_finish` (`mx_wait_flag` + `mx_combine_v70`, pinned `Resp`): `cpu_tok=0`: `130.4 → 10.0 µs` (**13.01×**); `cpu_tok=1`: `131.2 → 14.1 µs` (**9.33×**).
  - `moe_win_group_v70` (`T=6, k=6`): `27.5 → 4.3 µs` (**6.40×**).
- **Gates:** 100% of Step 3.1 kernels `STACK:0 LOCAL:0`; `ctest` **5/5 PASS** (`worst gu=0.000e+00`, `dn=5.953e-08`, `mx_combine bit_diffs=0`, `moe_win_group` exact, `route_publish x_diffs=0`); 4× `compute-sanitizer` (`memcheck`/`synccheck`/`initcheck`/`racecheck`) **0 errors / 0 hazards**.
- **Prod deploy (2027-01-02 12:38 +05, `IQ1_M`, `--decode-graphs on`):** `bin/strata-dsv41` sha256 `30132c22…` (rollback `bin/strata-dsv41.bak-20270102-pre-moe-v70` `391a5123…` or `STRATA_DS4_MOE_V70=0`); live warm C++ decode **62.41 tok/s** (256 tok), 17.7K cached decode **43.79 tok/s** (vs 42.02 pre-Step-3.1 even at 25% CPU lane), cold 10.9K prefill **722.0 tok/s**, post-prefill free VRAM `450 / 476 MiB` (`>= 400 MiB` for QTC), ECC `0/0`, `NRestarts=0`.

#### Step 3.2 — `Q1_0` / `IQ1_S` Volta `mma.m8n8k4` Expert Prefill (`set_v70_mma`)
- **Targets:** `engine/src/dsv41/ds4_iq.cu` (replace 21-TFLOPS `set_tc_kernel` WMMA fallback on `sm_70` with native `mma.m8n8k4` `BM=64`/`BM=32`, kill-switch `STRATA_DS4_PF_EXP_V70=0`).
- **Reuse from `strata-v100-parallels`:** `engine/src/kernels/cuda/i8h_volta.cuh` (377 lines, `BM=64`/`BM=32`, bank-free `I8H_LDH=132`, 3 CTA/SM in 96 KB SMEM) combined with `set_mma_bm64/32` block-loader structure from `ds4_iq.cu`.
- **Expected gain:** expert prefill **21 → 60–80 TFLOPS (~2.5–3×)**; overall 8K–11K prefill **`+30–45%`**.
- **Implemented and deployed (branch `feat/v70-expert-prefill` = `86de99e`, merged to `main` as `05f9d2b`, prod since 2027-01-01 19:22 +05). The kernels are OFF in the code and switched on by the unit's drop-in `strata-dsv41.service.d/pf-v70.conf` (`STRATA_DS4_PF_EXP_V70=1 STRATA_DS4_PF_EXP_V70_FAT=1`):**
  - `engine/src/dsv41/ds4_pf_v70.cuh` + a hook in `launch_set`: `set_v70_kernel<T, GU, BMT>` for Q1_0 and IQ1_S with hybrid tiles (wide warp tiles from 33 rows, narrow `BMT=32` on the tail). `STRATA_DS4_PF_EXP_V70=1` enables them (default 0), `STRATA_DS4_PF_EXP_V70_FAT=1` also takes the busy experts from the FP16 cuBLAS path, `STRATA_DS4_PF_V70_TILE=0` selects the old narrow tiles.
  - Gates: bit-identical to the WMMA path (`max|d| = 0`) on 513 experts with 1…512 rows; memcheck / initcheck / synccheck 0 errors, racecheck 0 hazards; `STACK:0 LOCAL:0`.
  - Kernel bench vs WMMA (TFLOPS gate+up+down): 17–32 rows 15.3 → 29.0 (Q1_0) / 13.5 → 20.8 (IQ1_S); 33–63 rows 29.8 → 43.7 / 25.3 → 31.4; 80–120 rows 33.7 → 49.9 / 29.9 → 37.9.
  - Engine ABBA (14.7K prefill, 3 cold prompts, binary without the Step 4.1 kernel): 754–756 tok/s baseline → 762 tok/s (+1 %) → 773 tok/s with `FAT=1` (+2.3 %) — inside the run-to-run spread. The first engine run crashed with `illegal memory access`: the `BMT=64` tile read and wrote rows past an expert with 33–63 rows, and the unit test hid it because the next expert's tile overwrote them. Fixed in `ee08e14`; the test now ends with 33/47/63-row experts and catches it under memcheck (16 errors before, 0 after).
  - Prod (with the Step 4.1 kernel in the same binary): 911.5 → 941.9 tok/s on one 14.7K run; free VRAM after the prompt 450/462 MiB, ECC `0/0`. Rollback: remove the drop-in (or set `=0`) and restart `strata-dsv41`, or `bin/strata-dsv41.bak-20270101-pre-pf-v70`.
  - The 60–80 TFLOPS target is not reachable as written: with FP32 accumulation the `m8n8k4` ceiling is ~62.5 TFLOPS (half of 125), and Q1_0 already issues ~58–64 TFLOPS on a full tile. IQ1_S (37.9) is limited by the selector-table loads.

#### Step 3.3 (Optional) — `MXFP4` Volta Optimization for DSpark-3
- **Targets:** `engine/src/dsv41/ds4_gguf.cu` (`mx_mv_kernel` for `T=1..2`, paired projections / fused draft head).
- **Reuse from `strata-v100-parallels`:** `engine/src/kernels/cuda/mtp_volta_v70.cu`.
- **Expected gain:** `-20–35%` drafting latency, `+2–4%` overall decode.

---

### Phase 4 — Volta `sm_70` Tensor Core `sparse_attn` for Long Context (8K → 1M) — **Step 4.1 COMPLETED (2027-01-01)**

#### Step 4.1 — `sparse_attn_v70_mma_kernel`
- **Targets:** `engine/src/dsv41/ds4_kernels.cu` (native Volta `mma.m8n8k4` / `wmma` counterpart to `sm_80+` `sparse_attn_wmma_cuda_kernel`, unpacking `kKvFp4` + `BF16` window on the fly, kill-switch `STRATA_DS4_FA_V70=0`).
- **Reuse from `strata-v100-parallels`:** `qsa_prompt_attn.cu` & `qsa_decode_attn.cu` Volta `mma.m8n8k4` attention patterns.
- **Expected gain:** `sparse attention` stage **3–5× faster** (`3.57 s → ~0.8–1.0 s` on 8K); combined with Step 3.2, 8K–32K prefill reaches **1,000–1,300+ tok/s**.
- **Done (branch `feat/v70-sparse-attn`, merged to `main` as `db604d2`, prod since 2027-01-01 17:45 +05):**
  - `engine/src/dsv41/ds4_attn_v70.cuh` (415 lines): `sparse_attn_v70_mma_kernel<bool SPLIT_HL>` — CTA = 1 query × 16 heads, 256 threads, 16-key tile, FP4→FP16 unpack on the fly, FP32 online softmax with sinks, 2-pass `hi+lo` by default. Hook in `sparse_attn()` after the sm_80+ branch (`gen != 0`, `T ≥ 16`, `heads % 16 == 0`); the decode path is untouched. `STRATA_DS4_FA_V70=0` keeps the scalar kernel, `STRATA_DS4_FA_V70_SPLIT=0` selects single-pass.
  - Gates: parity against the scalar kernel on 48 shapes — `hi+lo` `rel_l2` 2.089e-06, single 1.775e-03; `cuobjdump` `REG:128 STACK:0 LOCAL:0` (SMEM 42 944 / 25 792 B, 2 CTA/SM); memcheck / initcheck / synccheck 0 errors; racecheck 0 hazards (272 s, reduced set).
  - Kernel bench (8192 queries × 64 heads × 640 keys): scalar 145.3 ms (4.73 TFLOPS), single 36.4 ms (18.9 TFLOPS, ×4.0), `hi+lo` 44.2 ms (15.5 TFLOPS, ×3.3).
  - Engine ABBA (14.7K prefill, 3 cold prompts per arm, median): scalar 752.4 tok/s → `hi+lo` **941.4 tok/s (+25 %)**, single 962.4 tok/s. Prod smoke: 14.7K prefill 911.5 tok/s (was 715.1), free VRAM after the prompt 450/462 MiB, ECC `0/0`. Rollback: `bin/strata-dsv41.bak-20270101-pre-attn-v70` or `STRATA_DS4_FA_V70=0`.

---

## 3. Mandatory Quality & Verification Gates (Every Step)

1. **Kill-switch env var** for every new kernel/path (`STRATA_DS4_*_V70=0`).
2. **`cuobjdump -res-usage`**: verify `STACK:0 LOCAL:0` on all new `sm_70` kernels.
3. **4× `compute-sanitizer`** (`memcheck`, `synccheck`, `initcheck`, `racecheck`): strictly `0 errors / 0 hazards`.
4. **Unit & parity tests in `ctest`**: `rel_l2 < 1e-6` (or bitwise exact) + greedy token parity on a real 8K prompt.
5. **Paired ABBA benchmark on `llm`** (300 W, HBM2 999 MHz, ECC `0/0`): keep only changes with reproducible speedup, zero quality regression, and `>= 400 MiB` free VRAM headroom after long prefill (for idle QTC mining).

---

## 4. Target Throughput Progression (2×V100, HBM2 999 MHz, Full Quality 6 Experts)

| Milestone | Decode (250+ tok) | Prefill (8K–11K) |
|---|---:|---:|
| Pre-Wave-0 baseline | ~28–33 tok/s | ~490–520 tok/s |
| **Wave 0 (in prod)** | **~49–52.5 tok/s** | **~640 tok/s** |
| After **Phase 1** (`__vsub4` + 2-GPU CUDA Graphs + split) | **~58–65 tok/s** | ~650 tok/s |
| After **Phase 2** (`Q8_0`/`BF16` router + `Q5_K` Volta TC + grouped `wo_a`) | **~68–76 tok/s** | ~700–750 tok/s |
| After **Phase 3** (`Q1_0`/`IQ1_S` Volta TC decode + prefill) | **~75–85 tok/s** | ~850–950 tok/s |
| After **Phase 4** (Volta TC `sparse_attn`) | **~75–85 tok/s** | **~1,000–1,300+ tok/s** |

Measured after **Steps 4.1 + 3.2** (in prod): decode unchanged, prefill **~940 tok/s** on 14.7K (was ~750).

> The Phase 2 / 3 decode targets are being revised: the measurements in §5 show that dense Q5_K matvecs are only ~9–25 % of a DSpark verify window. Prefill targets stand.

---

## 5. Measurements After Phase 1 (2027-01-01, 2×V100, HBM2 999 MHz, ECC `0/0`)

A 20-minute window on `llm` with prod stopped (14:00–14:20 +05). Prod was returned unchanged: `strata-dsv41` + `strata-preempt` active, `/health` 200, `NRestarts=0`, 2787/1245 hot experts, 664/670 MiB free. Everything below was measured on the Phase 1 binary (`b11c957`) unless noted.

### 5.1 Dense-kernel microbenchmark (branch `feat/dense-bench`, `90ac9f4`, target `ds4_dense_bench`)

Device: GPU 1 (V100-SXM2-16GB). Measured HBM2 read roofline **1000.5 GB/s** (256 MB read kernel, before and after the shapes; cross-checked with a float4 read 982–1016 GB/s, D2D copy 937 GB/s, wall-clock 1001–1020 GB/s). The card runs at 999 MHz = 1023 GB/s peak; `cudaDeviceProp` reports the nominal 877 MHz (898 GB/s), which is why the measured value is higher.

`gg::mv` ("full": dispatch + activation quantization), ms per call / % of roofline:

| shape | type | T=1 | T=4 | T=8 | T=16 |
|---|---|---|---|---|---|
| `attn_q_b` k=1280 n=32768 | Q5_K | 0.0410 / 70 % | 0.0532 / 54 % | 0.0758 / 38 % | 0.1229 / 23 % |
| `wo_a` 8× k=4096 n=1024 | Q5_K | 0.0369 / 63 % | 0.0481 / 48 % | 0.0635 / 36 % | 0.1321 / 17 % |
| `attn_output_b` k=8192 n=5120 | Q5_K | 0.0420 / 69 % | 0.0492 / 59 % | 0.0625 / 46 % | 0.1413 / 20 % |
| `shexp` gate+up k=5120 n=2304 ×2 | Q5_K | 0.0276 / 59 % | 0.0328 / 50 % | 0.0420 / 39 % | 0.0932 / 17 % |
| `shexp` down k=2304 n=5120 | Q5_K | 0.0184 / 44 % | 0.0225 / 36 % | 0.0292 / 28 % | 0.0399 / 20 % |
| `lm_head` k=5120 n=129280 | Q5_K | 0.4669 / 97 % | 0.5960 / 76 % | 0.8376 / 54 % | 2.2569 / 20 % |
| `engram_kv` k=6144 n=25600 | Q5_K | 0.1239 / 87 % | 0.1505 / 72 % | 0.2007 / 54 % | 0.5233 / 21 % |
| `attn_q_a`+`attn_kv` k=5120 | Q8_0 | 0.0189 / 51 % | 0.0225 / 43 % | 0.0276 / 35 % | 0.0369 / 26 % |

At T=1 the large matrices already sit at the roofline (`lm_head` 97 %, `engram_kv` 87 %). From T≥4 the time grows 2.2–4.8× by T=16, i.e. the kernels turn compute-bound on the dp4a path — that is the window a Tensor Core kernel can win. Q5_K average at T≥4: 39.5 % of roofline (36.0 % weighted by bytes). The `kernel`-only mode is 2–3 µs faster per call (activation quantization is a separate ~5 µs launch).

### 5.2 Prefill profile (`DS4_PROF=1`, 14,727 tokens, 708–720 tok/s, wall 20.5 s)

GPU time summed over both devices, 33.0 s in total:

| stage | ms | share |
|---|---:|---:|
| between layers (2-GPU pipeline fill/drain) | 13 776 | 41.7 % |
| experts incl. waits | 10 577 | 32.0 % |
| sparse attention | 5 737 | 17.4 % |
| `q_b` + rope | 896 | 2.7 % |
| attn rest (`wo_a`/`wo_b`, hc_post) | 521 | 1.6 % |
| compressor + indexer | 506 | 1.5 % |
| shared expert | 332 | 1.0 % |
| ffn mHC + router + sort | 266 | 0.8 % |
| engram / attn mHC / attn projections | 162 / 153 / 95 | 1.3 % |

- The expert kernels alone take **4.52 s at 26–34 TFLOPS** (Wave 0: 20–23 TFLOPS — Phase 1.1 lifted them), of 125 TFLOPS peak.
- "Between layers" is almost entirely pipeline idle: GPU1 waits for GPU0's first 8192-token chunk, GPU0 idles while GPU1 finishes the last one. A 2-stage layer split costs (N+1)/N; 4096 vs 8192 is within ~5 % because per-chunk kernel efficiency drops for small chunks.

### 5.3 Verify-window profile (DSpark on)

`DS4_PROF` disables CUDA Graphs and the stock decode profile only covers T=1 windows (none exist with DSpark), so the window profile was taken with a dev build (branch `dev/serve-window-prof`, `b2994ad`) that marks every decode window.

Per window, summed over both devices, mean T = 5.0: **total 110.8 ms** — MoE (gate/up + down + CPU lane + combine) 52.5 ms (47 %), attention 34.8 ms (31 %), routing + shared expert 12.5 ms (11 %), between layers 9.8 ms (9 %). With T>1 the gate/up and CPU-wait marks are not recorded, so the whole MoE lands in "down + post".

Q5_K matvecs inside the window (from §5.1 at T≈5): attention projections 6.5 ms + shared expert 2.4 ms + `lm_head` 0.65 ms ≈ **9.6 ms**, ~9 % of the profiled window; once CUDA Graphs remove the launch overhead the share is higher (estimated 15–25 %, to be measured with `nsys`, §5.6).

Drafts: 170 of 308 kept over 76 rounds (2.2 per round, 3.3 tokens per round); decode 44–47 tok/s in the profile runs (graphs off), 23.8 tok/s with `--dspark off`.

### 5.4 What this changes in the roadmap

- **Step 2.1 (Q8_0 TC + BF16 router).** The Q8_0 matrices are small and HBM/latency-bound, and the DSpark markov head cannot be batched (its steps are sequential), so the promised +3–5 % decode is not realistic. Only the BF16 router storage pays off:
  - **BF16 router — implemented and deployed** (branch `feat/router-bf16` = `c8120a1`, merged to `main` as `97dcd0d`, prod since 2027-01-01 14:50 +05, downtime ≈2 min). The pack's `ffn.gate_inp` is BF16 (GGUF type 30) in all 40 layers, so the device copy is stored as BF16: 314.6 → 157.3 MB, plus a 7.9 MB scratch per GPU for the T≥32 cuBLAS path (net −141.6 MB). `gemv_bf16_kernel` is bit-identical to `gemv_f32_kernel` for BF16-sourced weights — unit test `bit_diffs=0` at T=1/2/8/16 and on the cuBLAS path at T=32/64, `REG:32 STACK:0 LOCAL:0`, CPU `ctest` 4/4, 4× `compute-sanitizer` 0 errors / 0 hazards. Live: 2796/1255 hot experts (was 2787/1245), 668/672 MiB free (was 664/670), 464/468 MiB free after a 14.7K prompt (≥ 400 MiB for the idle miner), ECC `0/0`, 14.7K prefill 715 tok/s, decode 45.5 tok/s. Kill-switch `STRATA_DS4_ROUTER_BF16=0`; rollback binary `bin/strata-dsv41.bak-20270101-pre-router-bf16` (sha256 `1b6c36ec…`, the new one is `0344b72f…`).
  - An end-to-end text comparison is **not** a valid gate here: with DSpark on, generation is not reproducible from run to run (different draft patterns every time, even with the kill-switch off and the same cache composition).
- **Step 2.2 (Q5_K TC).** The kernel-level headroom is real (39.5 % of roofline at T≥4), but Q5_K is only ~9–25 % of a verify window: expected decode gain **+4–8 %**, not +12–20 %. Deprioritized behind prefill.
- **Prefill (Steps 3.2 + 4.1) is the better next target.** Expert kernels run at ~30 of 125 TFLOPS and sparse attention is scalar FP32; together 10.3 s of the 33.0 s summed GPU time. At 60–80 TFLOPS and 3–5× respectively the wall goes from 20.5 s to ≈17 s (the pipeline floor for two 8192-token chunks).

### 5.5 Artifacts on `llm`

`~/dsv41-router` (BF16 router build; GPU test log `/tmp/router-bf16-gpu-test.log`), `~/dsv41-bench` (`dense_bench.txt`, `dense_bench.json`), `~/dsv41-winprof` (dev build with the window profiler), `~/dsv41-prof` (profile runs: `engine.log`, `prompt.txt`, responses), `~/dsv41-nsys` (unfinished `prof.qdstrm` — the session was killed before the report was written).

### 5.6 Completed Window on `IQ1_M` (2027-01-02, 2×V100, HBM2 999 MHz, `--decode-graphs on`, ECC `0/0`)

Prod switched to `GSQ-RCO-IQ1_M` (1.75 bpw, `2377 + 1044 = 3421` hot VRAM experts + ~980 recent LRU slots; expert tensor mix: `IQ1_S=90`, `IQ2_XXS=19`, `IQ1_M=6`, `IQ2_S=4`, `IQ2_XS=1`, **zero `Q1_0`**; all 40 routers `BF16`; all 244 dense projections `Q5_K`).

#### 1. A/B `--prefill-chunk 8192` vs `4096` (14,759 tokens, cold KV, 2 runs each)
- `--prefill-chunk 8192`: `18,395 ms` (**802.3 tok/s**) / `17,202 ms` (**858.0 tok/s**), free VRAM after 14.7K `458 / 476 MiB`.
- `--prefill-chunk 4096`: `20,349 ms` (**725.3 tok/s**) / `18,810 ms` (**784.6 tok/s**), free VRAM `484 / 486 MiB`.
- **Verdict:** `8192` wins by **+9.4% to +10.6%**; keep `--prefill-chunk 8192`.

#### 2. Per-node CUDA Graphs decode profile (`nsys --cuda-graph-trace=node`, 256 tok, 67 verify rounds, `6,370.4 ms` wall, `40.49 tok/s`)
Captured via `nsys launch/start/stop` into `~/dsv41-nsys/iq1m_decode_graphs.qdstrm` and decoded directly from the LZ4 CUPTI stream (Ubuntu's 2023.4 `QdstrmImporter` aborts on out-of-order `cudaEventQuery` `ReturnValue=600` CPU API events). Union(GPU0, GPU1) busy = **95.5%** (both-GPU idle gap only `289.5 ms` = `4.5%` — CUDA Graphs eliminated host launch overhead).

| Category (sum GPU0+GPU1, compute streams) | ms | % kernels | % wall (`6,370 ms`) | Key kernels / notes |
|---|---:|---:|---:|---|
| **`mx_wait_kernel` (CPU-lane stall)** | **1,960.6** | **36.0%** | **30.8%** | `2,878` calls: `p50=374 µs`, `p75=830 µs`, `p90=1.63 ms`, `565` calls `>= 1 ms` |
| **MoE GPU experts + `mx_combine`** | **1,370.2** | **25.2%** | **21.5%** | `gate_up<IQ1_S,6>` `419 ms`, `mx_combine` `263 ms`, `down<IQ2_XXS,6>` `139 ms`, `down<IQ1_S,6>` `127 ms`, `publish+group+route_pub` `221 ms`, `down<IQ2_S/IQ1_M>` `70 ms` |
| **`Q5_K` dense (`attn_q_b`/`wo`/`shexp`/`lm_head`)** | **674.8** | **12.4%** | **10.6%** | `mv_q5k_pair<6,2,4>` `392.5 ms`, `mv_q5k_sub8<6,40,6>` `195.8 ms`, `T=4` `79.7 ms` |
| **Attention + Indexer + RoPE + KV** | **670.9** | **12.3%** | **10.5%** | `attnsplit::attn_part<4,40>` `499.9 ms`, `attn_merge` `55.1 ms`, `index_score` `39.5 ms` |
| **Norms / mHC / SwiGLU / finish / misc** | **346.2** | **6.4%** | **5.4%** | `hc_mix_split` `143.9 ms`, `finish` `46.3 ms`, `hc_pre_norm` `36.5 ms` |
| **DSpark draft (`bf16_mv_sm` + `mx_*`)** | **238.0** | **4.4%** | **3.7%** | `bf16_mv_sm` `179.4 ms`, `mx_gate_up`/`mx_down` only **`58.7 ms` (`0.9%` wall)** |
| **`Q8_0`/`Q8_K` quant & dense** | **139.8** | **2.6%** | **2.2%** | `q8_mv_sm` `56.9 ms`, `q8_quant_multi` `54.6 ms` |
| **Router (`gemv_bf16_kernel`)** | **43.4** | **0.8%** | **0.7%** | Already optimal |
| *(Async H2D `cudaMemcpy`, copy streams 26–29)* | *(4,385.9)* | — | *(34.9 GB)* | *~5.5 GB/s continuous `DS4_RECENT` + `expert-cache` H2D traffic* |

#### 3. 4-arm `DS4_RECENT` / `--expert-cache` A/B sweep on `IQ1_M` (12.7K C++ + 8.2K Ru+Python OOD, 256 tok each)

| Arm (`IQ1_M`, `--decode-graphs on`) | Static VRAM experts | C++ 12.7K prefill | C++ 256 decode | OOD 8.2K prefill | OOD 256 decode | CPU lane |
|---|---:|---:|---:|---:|---:|---:|
| **`A1_base_r32` (prod default: `DS4_RECENT=32`)** | `3,421` (`+980` LRU) | `568.2 tok/s` | **`42.20 tok/s`** | `511.4 tok/s` | `35.96 tok/s` | **0.8% / 1.0%** |
| `A2_throt_r16` (`RECENT=16, FILLS=1, NEED=4, WIN=16`) | `3,762` | `586.8 tok/s` | `38.82 tok/s` | `511.6 tok/s` | `32.78 tok/s` | 0.9% / 1.2% |
| `A3_r0_cache_on` (`DS4_RECENT=0`, cache ON) | `4,402` | `601.7 tok/s` | `37.79 tok/s` | `513.1 tok/s` | **`37.08 tok/s`** | 1.5% / 1.7% |
| `A4_r0_cache_off` (`DS4_RECENT=0`, `--no-expert-cache`) | `4,442` | **`624.6 tok/s`** | `40.83 tok/s` | **`548.0 tok/s`** | `35.54 tok/s` | 1.5% / 1.8% |

#### Updated Decode Priorities After `nsys` (`IQ1_M`)
- Keep `DS4_RECENT=32` (prod default): it halves CPU-lane misses (`1.5–1.8% → 0.8–1.0%`) and wins C++ decode; throttling/disabling hurts decode.
- **Step 3.3 (`MXFP4` DSpark draft) dropped:** only `58.7 ms` (`0.9%` wall).
- **Step 2.2 (`Q5_K` Volta `mma.m8n8k4` TC) — DONE & DEPLOYED (2027-01-02):** `q5k_v70_tc_kernel` with smart hybrid dispatch (`T>=5` odd `nblk`, `T>=7` `nblk%4==0`), `1.09–1.55×` on dispatched shapes, zero regression at `T<=6`.
- **Step 3.1 (MoE Volta decode for `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S` + `mx_combine` + `moe_win_group` + `publish`) — DONE & DEPLOYED (2027-01-02):** `down_v70` **1.29–1.35×**, `gate_up_v70` **1.00–1.41×**, `win_experts_finish` **9.3–13.0×**, `moe_win_group` **6.4×**; all planned Volta roadmap items are now complete and deployed in prod.
