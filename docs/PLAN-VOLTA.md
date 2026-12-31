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

#### Step 2.2 — `Q5_K` Volta `mma.m8n8k4` TC (Single + Segmented + Grouped `wo_a[0..7]`)
- **Targets:**
  - New `engine/src/dsv41/ds4_q5k_volta_tc.{cuh,cu}` + hooks in `ds4_iq.cu` and `ds4_model.cu` (kill-switch `STRATA_DS4_Q5K_V70=0`).
  - Direct zero-repack 176-byte `Q5_K` superblock decode (`T=2..16`, `br8`/`br16`, 96 KB smem carveout) covering **~95% of all dense weights**:
    - `attn_q_b [1280,32768]`
    - **grouped `wo_a[0..7]`** (1 launch for all 8 slices `[4096,1024]`, matching `sm_120` design)
    - `attn_output_b [8192,5120]`
    - segmented `ffn_gate_shexp + ffn_up_shexp` and `ffn_down_shexp`
    - `output.weight` (`lm_head` `[5120,129280]`) and `engram_kv`.
- **Reuse from `strata-v100-parallels`:** architectural template from `engine/src/kernels/cuda/q6k_volta_tc.cu` (1,440 lines) — identical 256-element K-superblock tiling, `mma.m8n8k4` pipeline, segmented dispatch; only the 5-bit + `min` unpack changes.
- **Expected gain:** **`+12–20%` decode** (target **~68–76 tok/s**).

---

### Phase 3 — Volta `sm_70` `mma.m8n8k4` for Routed Experts (`Q1_0` / `IQ1_S`) & DSpark (`MXFP4`)

#### Step 3.1 — `Q1_0` / `IQ1_S` Volta TC Multi-Token Decode (`T=2..8`) + Fused `gate+up+SwiGLU`
- **Targets:** `engine/src/dsv41/ds4_iq.cu` + new `ds4_moe_volta_v70.cu` (kill-switch `STRATA_DS4_MOE_V70=0`).
- Hybrid `dp4a` (`T <= 2`) / `mma.m8n8k4` (`T >= 3`) for resident `Q1_0` and `IQ1_S` experts, plus fused `gate+up+SwiGLU` to eliminate intermediate HBM writes.
- **Reuse from `strata-v100-parallels`:** `iq4nl_volta_tc.cu` (hybrid `dp4a`/`mma.m8n8k4` crossover) and `moe_volta_v70.cu` (unioned SMEM / fused SwiGLU).
- **Expected gain:** `+6–10%` decode (target **~75–85 tok/s**).

#### Step 3.2 — `Q1_0` / `IQ1_S` Volta `mma.m8n8k4` Expert Prefill (`set_v70_mma`)
- **Targets:** `engine/src/dsv41/ds4_iq.cu` (replace 21-TFLOPS `set_tc_kernel` WMMA fallback on `sm_70` with native `mma.m8n8k4` `BM=64`/`BM=32`, kill-switch `STRATA_DS4_PF_EXP_V70=0`).
- **Reuse from `strata-v100-parallels`:** `engine/src/kernels/cuda/i8h_volta.cuh` (377 lines, `BM=64`/`BM=32`, bank-free `I8H_LDH=132`, 3 CTA/SM in 96 KB SMEM) combined with `set_mma_bm64/32` block-loader structure from `ds4_iq.cu`.
- **Expected gain:** expert prefill **21 → 60–80 TFLOPS (~2.5–3×)**; overall 8K–11K prefill **`+30–45%`**.

#### Step 3.3 (Optional) — `MXFP4` Volta Optimization for DSpark-3
- **Targets:** `engine/src/dsv41/ds4_gguf.cu` (`mx_mv_kernel` for `T=1..2`, paired projections / fused draft head).
- **Reuse from `strata-v100-parallels`:** `engine/src/kernels/cuda/mtp_volta_v70.cu`.
- **Expected gain:** `-20–35%` drafting latency, `+2–4%` overall decode.

---

### Phase 4 — Volta `sm_70` Tensor Core `sparse_attn` for Long Context (8K → 1M)

#### Step 4.1 — `sparse_attn_v70_mma_kernel`
- **Targets:** `engine/src/dsv41/ds4_kernels.cu` (native Volta `mma.m8n8k4` / `wmma` counterpart to `sm_80+` `sparse_attn_wmma_cuda_kernel`, unpacking `kKvFp4` + `BF16` window on the fly, kill-switch `STRATA_DS4_FA_V70=0`).
- **Reuse from `strata-v100-parallels`:** `qsa_prompt_attn.cu` & `qsa_decode_attn.cu` Volta `mma.m8n8k4` attention patterns.
- **Expected gain:** `sparse attention` stage **3–5× faster** (`3.57 s → ~0.8–1.0 s` on 8K); combined with Step 3.2, 8K–32K prefill reaches **1,000–1,300+ tok/s**.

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
