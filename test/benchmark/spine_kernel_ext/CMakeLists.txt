# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

set(SPINE_KERNEL_EXT_PERF_TEST spacemit_spekernel_ext_perf_test)

add_executable(${SPINE_KERNEL_EXT_PERF_TEST} spe_kernel_ext_rvv_benchmark.cc)
target_include_directories(
  ${SPINE_KERNEL_EXT_PERF_TEST}
  PRIVATE ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/inc
          ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src
          ${SPINE_KERNEL_SRC_DIR}/inc
          ${SPINE_KERNEL_SRC_DIR}/src
          ${SPINE_KERNEL_SRC_DIR}/utils
          ${SPERT_INCLUDE_DIR})
target_compile_features(${SPINE_KERNEL_EXT_PERF_TEST} PRIVATE cxx_std_17)
if(SPINE_KERNEL_ENABLE_IME2
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S8
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S4)
  target_compile_definitions(${SPINE_KERNEL_EXT_PERF_TEST}
                             PRIVATE SPACEMIT_SPEKERNEL_BENCH_IME2=1)
endif()
target_link_libraries(${SPINE_KERNEL_EXT_PERF_TEST} PRIVATE spacemit_core
                                                            benchmark)

# Actual shipped exports; includes both scalar and dynamic-VL RVV baselines.
add_executable(spacemit_spekernel_ext_convtranspose_perf_test
               spe_convtranspose_benchmark.cc)
target_compile_features(spacemit_spekernel_ext_convtranspose_perf_test
                        PRIVATE cxx_std_17)
target_link_libraries(spacemit_spekernel_ext_convtranspose_perf_test
                      PRIVATE spacemit_core benchmark)
