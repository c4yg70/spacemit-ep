# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

set(SPINE_KERNEL_EXT_PERF_TEST spacemit_spekernel_ext_perf_test)

add_executable(
  ${SPINE_KERNEL_EXT_PERF_TEST}
  spe_kernel_ext_rvv_benchmark.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/rvv/spe_kernel_ext_mv.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/ime2/spe_kernel_ext_mv.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/rvv/spe_tile_cpy_nc.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/rvv/spe_kernel_ext_im2col_2d_nc.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/rvv/spe_kernel_ext_conv2d_dw_nc.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/rvv/spe_pool2d_avg_nc.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/rvv/spe_pool2d_max_nc.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/rvv/spe_resize2d_linear_nc.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/rvv/spe_resize2d_nearest_nc.cc)
target_include_directories(
  ${SPINE_KERNEL_EXT_PERF_TEST}
  PRIVATE ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/inc
          ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src
          ${SPINE_KERNEL_SRC_DIR}/inc
          ${SPINE_KERNEL_SRC_DIR}/src
          ${SPINE_KERNEL_SRC_DIR}/utils
          ${SPINE_ARCH_INCLUDE_DIR}
          ${SPERT_INCLUDE_DIR})
target_compile_features(${SPINE_KERNEL_EXT_PERF_TEST} PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_PERF_TEST}
                      PRIVATE ${SPINE_RUNTIME_TARGET} benchmark)

# Actual shipped exports; includes both scalar and dynamic-VL RVV baselines.
add_executable(spacemit_spekernel_ext_convtranspose_perf_test
               spe_convtranspose_benchmark.cc)
target_compile_features(spacemit_spekernel_ext_convtranspose_perf_test
                        PRIVATE cxx_std_17)
target_link_libraries(spacemit_spekernel_ext_convtranspose_perf_test
                      PRIVATE spacemit_core benchmark)
