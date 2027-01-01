# engine/CMakeLists.txt — Lean Linux + NVIDIA CUDA build for DeepSeek-V4.1-Flash-1214 (strata-dsv41)
# Tuned for NVIDIA Volta (sm_70, Tesla V100). Zero ggml, zero llama.cpp, zero HIP/Metal/SYCL/Windows.

cmake_minimum_required(VERSION 3.24)

project(strata-dsv41 VERSION 0.1.99 LANGUAGES CXX)
add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(STRATA_BUILD_TESTS "Build strata-dsv41 CPU and CUDA unit tests" ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES "70-real;70-virtual" CACHE STRING "CUDA architectures (default: Volta sm_70)" FORCE)
endif()

enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

set(_dsv41_dir "${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41")
set(_quant_dir "${CMAKE_CURRENT_SOURCE_DIR}/src/quant")
set(_tests_dir "${CMAKE_CURRENT_SOURCE_DIR}/tests/dsv41")

# Cleanroom strata_quant library (x86_64 AVX/AVX2/AVX-512 runtime dispatch, zero ggml)
add_library(strata_quant STATIC
  "${_quant_dir}/types.cpp"
  "${_quant_dir}/isa.cpp"
  "${_quant_dir}/dispatch.cpp"
  "${_quant_dir}/selfcheck.cpp"
  "${_quant_dir}/act_ref.cpp"
  "${_quant_dir}/dot_generic.cpp"
  "${_quant_dir}/dequant.cpp"
  "${_quant_dir}/sk_dispatch.cpp"
  "${_quant_dir}/sk_codecs_base.cpp"
  "${_quant_dir}/x86/dot_avx.cpp"
  "${_quant_dir}/x86/act_avx.cpp"
  "${_quant_dir}/x86/dot_avx2.cpp"
  "${_quant_dir}/x86/act_avx2.cpp"
  "${_quant_dir}/x86/dot_avx512.cpp"
  "${_quant_dir}/x86/act_avx512.cpp"
  "${_quant_dir}/x86/sk_codecs_avx2.cpp"
  "${_quant_dir}/x86/sk_codecs_avx512.cpp"
)
target_include_directories(strata_quant PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${_quant_dir}"
)
target_compile_definitions(strata_quant PRIVATE STRATA_QUANT_X86_TIERS=1 STRATA_SK_X86_TIERS=1)

set_source_files_properties("${_quant_dir}/dot_generic.cpp" "${_quant_dir}/act_ref.cpp"
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_source_files_properties("${_quant_dir}/sk_codecs_base.cpp"
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
set_source_files_properties("${_quant_dir}/x86/sk_codecs_avx2.cpp"
  PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
set_source_files_properties("${_quant_dir}/x86/sk_codecs_avx512.cpp"
  PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
set_source_files_properties("${_quant_dir}/x86/dot_avx.cpp" "${_quant_dir}/x86/act_avx.cpp"
  PROPERTIES COMPILE_OPTIONS "-mavx;-mno-avx2;-mno-fma;-mno-f16c;-ffp-contract=fast")
set_source_files_properties("${_quant_dir}/x86/dot_avx2.cpp" "${_quant_dir}/x86/act_avx2.cpp"
  PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=fast")
set_source_files_properties("${_quant_dir}/x86/dot_avx512.cpp" "${_quant_dir}/x86/act_avx512.cpp"
  PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=fast")

# Host-only dsv41 core (Q1_0 CPU kernels, IQ CPU lane, Direct-GGUF / Engram loader)
set_source_files_properties("${_dsv41_dir}/ds4_q10_cpu.cpp"
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_source_files_properties("${_dsv41_dir}/ds4_q10_cpu_avx2.cpp"
  PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
set_source_files_properties("${_dsv41_dir}/ds4_q10_cpu_avx512.cpp"
  PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c;-ffp-contract=off")

add_library(strata_dsv41_host STATIC
  "${_dsv41_dir}/ds4_q10_cpu.cpp"
  "${_dsv41_dir}/ds4_q10_cpu_avx2.cpp"
  "${_dsv41_dir}/ds4_q10_cpu_avx512.cpp"
  "${_dsv41_dir}/ds4_gg_cpu.cpp"
  "${_dsv41_dir}/ds4_iq_cpu.cpp"
  "${_dsv41_dir}/ds4_direct_gguf.cpp"
)
target_include_directories(strata_dsv41_host PUBLIC
  "${_dsv41_dir}"
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(strata_dsv41_host PUBLIC strata_quant Threads::Threads)

# Vendor CUDA kernels (exl3, sampler, moe_win)
add_library(strata_dsv41_kernels STATIC
  "${_dsv41_dir}/vendor/exl3.cu"
  "${_dsv41_dir}/vendor/exl3_legacy.cu"
  "${_dsv41_dir}/vendor/sampler.cu"
  "${_dsv41_dir}/vendor/moe_win.cu"
  "${_dsv41_dir}/vendor/exl3_cpu.cpp"
)
target_include_directories(strata_dsv41_kernels PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${_dsv41_dir}"
)
target_link_libraries(strata_dsv41_kernels PUBLIC CUDA::cudart)
target_compile_options(strata_dsv41_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Build ID for --version
if(NOT STRATA_BUILD_ID)
  execute_process(COMMAND git -C "${CMAKE_CURRENT_SOURCE_DIR}/.." rev-parse --short=9 HEAD
    OUTPUT_VARIABLE STRATA_BUILD_ID OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(NOT STRATA_BUILD_ID)
  set(STRATA_BUILD_ID "v100")
endif()

# Main executable: strata-dsv41
add_executable(strata-dsv41
  "${_dsv41_dir}/ds4_main.cpp"
  "${_dsv41_dir}/ds4_model.cu"
  "${_dsv41_dir}/ds4_kernels.cu"
  "${_dsv41_dir}/ds4_vision.cu"
  "${_dsv41_dir}/ds4_gguf.cu"
  "${_dsv41_dir}/ds4_gguf_cpu.cpp"
  "${_dsv41_dir}/ds4_iq.cu"
  "${_dsv41_dir}/ds4_packinfo.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/platform/io_priority.cpp"
)
set_source_files_properties("${_dsv41_dir}/ds4_main.cpp"
  PROPERTIES COMPILE_DEFINITIONS "DS4_BUILD_ID=\"${STRATA_BUILD_ID}\"")
target_include_directories(strata-dsv41 PRIVATE
  "${_dsv41_dir}"
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_compile_options(strata-dsv41 PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
target_link_libraries(strata-dsv41 PRIVATE
  strata_dsv41_host
  strata_dsv41_kernels
  CUDA::cudart
  CUDA::cublas
  Threads::Threads
  ${CMAKE_DL_LIBS}
)
set_target_properties(strata-dsv41 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# Unit & CUDA parity tests
if(STRATA_BUILD_TESTS)
  enable_testing()

  add_executable(ds4_q10_test "${_tests_dir}/ds4_q10_test.cpp")
  target_link_libraries(ds4_q10_test PRIVATE strata_dsv41_host)
  set_target_properties(ds4_q10_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_q10_test COMMAND ds4_q10_test)

  add_executable(ds4_q10_cuda_test
    "${_tests_dir}/ds4_q10_cuda_test.cu"
    "${_dsv41_dir}/ds4_iq.cu"
    "${_dsv41_dir}/ds4_gguf.cu"
    "${_dsv41_dir}/ds4_kernels.cu"
  )
  target_include_directories(ds4_q10_cuda_test PRIVATE
    "${_dsv41_dir}"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  )
  target_compile_options(ds4_q10_cuda_test PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )
  target_link_libraries(ds4_q10_cuda_test PRIVATE
    strata_dsv41_host
    strata_dsv41_kernels
    CUDA::cudart
    Threads::Threads
  )
  set_target_properties(ds4_q10_cuda_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_q10_cuda_test COMMAND ds4_q10_cuda_test)
  set_tests_properties(ds4_q10_cuda_test PROPERTIES SKIP_RETURN_CODE 77)

  # Dense matvec micro-benchmark on the model's shapes (the same sources and libraries as ds4_q10_cuda_test).
  # Not a ctest test: it creates a CUDA context and holds up to ~0.5 GB of VRAM, so it is run by hand
  # (engine/tests/dsv41/ds4_dense_bench.cu's header):
  #   cmake --build build-engine --target ds4_dense_bench -j 6
  #   ./build-engine/ds4_dense_bench --device 0 --json dense_bench.json
  add_executable(ds4_dense_bench
    "${_tests_dir}/ds4_dense_bench.cu"
    "${_dsv41_dir}/ds4_iq.cu"
    "${_dsv41_dir}/ds4_gguf.cu"
    "${_dsv41_dir}/ds4_kernels.cu"
  )
  target_include_directories(ds4_dense_bench PRIVATE
    "${_dsv41_dir}"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  )
  target_compile_options(ds4_dense_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )
  target_link_libraries(ds4_dense_bench PRIVATE
    strata_dsv41_host
    strata_dsv41_kernels
    CUDA::cudart
    Threads::Threads
  )
  set_target_properties(ds4_dense_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  foreach(_t ds4_chunk_unwind_test ds4_sched_test ds4_rules_test)
    add_executable(${_t} "${_tests_dir}/${_t}.cpp")
    target_include_directories(${_t} PRIVATE
      "${_dsv41_dir}"
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
    )
    target_link_libraries(${_t} PRIVATE Threads::Threads)
    set_target_properties(${_t} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_test(NAME ${_t} COMMAND ${_t})
  endforeach()
endif()
