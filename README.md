# strata-dsv41-v100

A lean, headless **Linux + NVIDIA CUDA** fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (upstream `v0.2.48` / commit `0ad1f3d`, `strata-dsv41` engine `0.1.99`), dedicated exclusively to running and optimizing **DeepSeek-V4.1-Flash-1214** (1M context, MoE 384 experts / 6 active, FP4 KV, Engram, DSpark-3 speculative decoding, integrated GPU Vision) on **NVIDIA Volta (`sm_70`, Tesla V100)** GPUs.

Everything not required for a Linux/CUDA DeepSeek-V4.1-Flash server deployment — Desktop GUI (`app/`), Qwen / Inkling / NemoChonk / Hy4 / Ling32 / Muse / Glimmer engines, AMD HIP/ROCm, Apple Metal, Intel SYCL, Windows packaging, ARM NEON, Blackwell `sm_120a` kernels, and standalone `strata-vision` — has been stripped out so the tree stays tiny (~18 MB total, ~3.7 MB `engine/`), compiles cleanly in under a minute, and is easy to hack on.

Sister project to [taxah92/strata-v100-parallels](https://github.com/taxah92/strata-v100-parallels) (Volta `sm_70` fork for Qwen3.8-Flash-Next).

---

## Target Hardware & Baseline Tuning (Wave 0)

Tested on **2× NVIDIA Tesla V100-SXM2 (32 GB + 16 GB, PCIe Gen3 x16, PHB)** + AMD EPYC 7532 (32C) + 115 GiB RAM running `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S` (1.50 bpw, 1M context, FP4 KV, full quality 6 experts):

- **YOCO-boundary split (`DS4_SPLIT=20,20`) + `DS4_DSPARK_VRAM=1`**: balances hot VRAM experts across heterogeneous 32 GB + 16 GB V100s (3,427/8,064 + 1,647/7,680 = 5,074 experts in VRAM) while keeping DSpark-3 experts resident on GPU0.
- **Split-KV FlashDecoding on Volta (`DS4_ATTN_SPLIT=1`)**: unlocks split-KV decode attention gated to `sm_80+` upstream.
- **Calibrated `--expert-profile` + DSpark-3 tuning (`--dspark-conf 0.30 --dspark-block 8`, `DS4_SUFFIX=1`) + `DS4_ENGRAM_CACHE_MB=8192`**: raises live decode throughput from ~29–38 tok/s to **48.7–52.5 tok/s** (full quality, 6 experts) and 11.3K prefill to **640–646 tok/s**.

### Planned Volta `sm_70` Kernel Roadmap
Full phased plan, `DS4_PROF` bottleneck breakdown, reuse map from `strata-v100-parallels`, and verification gates: [docs/PLAN-VOLTA.md](docs/PLAN-VOLTA.md).

- **Phase 1**: Volta defaults (`DS4_ATTN_SPLIT`), zero-emulation `IQ1_S`/`IQ1_M` SMEM LUT replacing Volta-emulated `__vsub4`, and per-GPU CUDA Graphs (`WindowGraphs`) for 2-GPU layer-split (+15–18% measured on 1-GPU A/B).
- **Phase 2**: Native Volta `mma.m8n8k4` Tensor Core kernels for `Q8_0`, `BF16` router, `Q5_K` (~95% of dense weights), and grouped `wo_a[0..7]`.
- **Phase 3**: Volta `mma.m8n8k4` `Q1_0`/`IQ1_S` multi-token decode + expert prefill (replacing ~21 TFLOPS WMMA fallback).
- **Phase 4**: Volta Tensor Core `sparse_attn` for long context (8K–1M).

---

## Repository Layout

```text
engine/                 Lean Linux/CUDA C++ engine (`strata-dsv41`) + CPU/CUDA unit tests
  src/dsv41/            DeepSeek-V4.1-Flash engine, kernels, GGUF/IQ/Engram/DSpark/Vision
  src/quant/            Cleanroom x86_64 quantization library (`strata_quant`, zero ggml)
  src/platform/         Linux I/O priority helper
  include/strata/       Minimal public headers (`dsv41/`, `quant/`, `platform/`, `kernels/`)
  tests/dsv41/          CPU + CUDA unit and parity tests (`ctest`)
terminal/
  serve/                OpenAI/Anthropic HTTP API server & web Monitor UI
  strata_control/       Runtime & launch helpers
  strata_cli/           CLI helpers imported by the server
  tools/                Tokenizer (`strata_tokenizer.py`) & GGUF/benchmark helpers
  data/                 DeepSeek-V4.1-Flash sources, fingerprints, settings register
deploy/                 Sanitized 2×V100 config template, systemd unit, THP config
scripts/build.sh        One-command Release build for `strata-dsv41` and tests
notices/                Third-party notices (Project Maya MIT)
LICENSE                 MIT License
```

---

## Requirements

- **OS**: Linux x86_64
- **GPU**: NVIDIA CUDA GPU (default target: Volta `sm_70` / Tesla V100; override with `--arch`)
- **Build toolchain**: CUDA Toolkit 12+, CMake >= 3.24, GCC/G++ (on Ubuntu 26.04 with GCC 15 + CUDA 12, install `g++-13` — `scripts/build.sh` auto-detects it)
- **Runtime**: Python 3.10+ (`pip install -r terminal/requirements.txt`)

---

## Quick Start

### 1. Build `strata-dsv41` and Tests

```bash
# Default: NVIDIA Volta sm_70 (Tesla V100)
./scripts/build.sh

# Or target another CUDA architecture (e.g. Ampere sm_80 / Ada sm_89 / native):
./scripts/build.sh --arch native
```

The built binary is placed in `./bin/strata-dsv41`.

### 2. Run Unit & CUDA Parity Tests

```bash
ctest --test-dir build-engine --output-on-failure
```

### 3. Configure & Run

Copy `deploy/run.example.json` and `deploy/strata-dsv41.service.example`, update model/Engram/DSpark/mmproj/tokenizer paths and `api_key`, then launch:

```bash
PYTHONPATH=terminal python3 -m serve.server \
  --engine strata \
  --config /path/to/run.json \
  --host 127.0.0.1 --port 8079 --parallel 1
```

---

## License

MIT License (see [LICENSE](LICENSE) and [notices/PROJECT-MAYA-MIT.txt](notices/PROJECT-MAYA-MIT.txt)).
