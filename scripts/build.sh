#!/usr/bin/env bash
# Build strata-dsv41 (Linux + NVIDIA CUDA) into ./bin/strata-dsv41
# Defaults target NVIDIA Volta (sm_70, Tesla V100).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_ARCH="${CUDA_ARCH:-70-real;70-virtual}"
JOBS="${JOBS:-$(nproc)}"
BUILD_TESTS="${BUILD_TESTS:-ON}"
HOST_COMPILER="${CUDA_HOST_COMPILER:-}"

usage() {
  cat <<USAGE
Usage: $(basename "$0") [options]
  -a, --arch <list>          CMAKE_CUDA_ARCHITECTURES (default: "${CUDA_ARCH}")
  -j, --jobs <N>             Parallel build jobs (default: ${JOBS})
  --host-compiler <path>     C++/CUDA host compiler (e.g. /usr/bin/g++-13)
  --no-tests                 Configure engine with -DSTRATA_BUILD_TESTS=OFF
  -h, --help                 Show this help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -a|--arch) CUDA_ARCH="$2"; shift 2 ;;
    -j|--jobs) JOBS="$2"; shift 2 ;;
    --host-compiler) HOST_COMPILER="$2"; shift 2 ;;
    --no-tests) BUILD_TESTS="OFF"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# Auto-detect g++-13 when default g++ is too new for CUDA 12 (e.g. Ubuntu 26.04 GCC 15)
if [[ -z "$HOST_COMPILER" ]] && command -v g++-13 >/dev/null 2>&1; then
  HOST_COMPILER="$(command -v g++-13)"
fi

EXTRA_CMAKE=()
if [[ -n "$HOST_COMPILER" ]]; then
  EXTRA_CMAKE+=(
    "-DCMAKE_CXX_COMPILER=${HOST_COMPILER}"
    "-DCMAKE_CUDA_HOST_COMPILER=${HOST_COMPILER}"
  )
fi

echo "==> Configuring strata-dsv41 (arch=${CUDA_ARCH}, tests=${BUILD_TESTS}, jobs=${JOBS})"
cmake -S "$ROOT/engine" -B "$ROOT/build-engine" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_BUILD_TESTS="${BUILD_TESTS}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  "${EXTRA_CMAKE[@]}"

echo "==> Building target: strata-dsv41"
cmake --build "$ROOT/build-engine" --target strata-dsv41 -j "$JOBS"

if [[ "$BUILD_TESTS" == "ON" ]]; then
  echo "==> Building unit & CUDA parity tests"
  cmake --build "$ROOT/build-engine" --target ds4_q10_test ds4_q10_cuda_test ds4_chunk_unwind_test ds4_sched_test ds4_rules_test -j "$JOBS"
fi

mkdir -p "$ROOT/bin"
cp -f "$ROOT/build-engine/strata-dsv41" "$ROOT/bin/strata-dsv41"

echo "==> Done:"
ls -lh "$ROOT/bin/strata-dsv41"
