# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

set(SPINE_KERNEL_EXT_TEST_INCLUDES
    ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/inc
    ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src
    ${SPINE_KERNEL_SRC_DIR}/inc
    ${SPINE_KERNEL_SRC_DIR}/src
    ${SPINE_KERNEL_SRC_DIR}/utils
    ${SPERT_INCLUDE_DIR})

set(DEFORM_PACK_TEST spacemit_spekernel_ext_deform_pack_unit_test)
add_executable(${DEFORM_PACK_TEST} spe_deform_im2col_pack_2d_test.cc)
target_include_directories(${DEFORM_PACK_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${DEFORM_PACK_TEST} PRIVATE cxx_std_17)
target_link_libraries(${DEFORM_PACK_TEST} PRIVATE spacemit_core
                                                  GTest::gtest_main)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(${DEFORM_PACK_TEST} PRIVATE DEFORM_PACK_RVV=1)
endif()
add_test(NAME ${DEFORM_PACK_TEST} COMMAND ${DEFORM_PACK_TEST})

set(SPINE_KERNEL_EXT_NORMALIZATION_TEST
    spacemit_spekernel_ext_normalization_unit_test)
add_executable(${SPINE_KERNEL_EXT_NORMALIZATION_TEST} spe_norm_nc_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_NORMALIZATION_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_NORMALIZATION_TEST}
                        PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_NORMALIZATION_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(${SPINE_KERNEL_EXT_NORMALIZATION_TEST}
                             PRIVATE NORMALIZATION_TEST_RVV=1)
endif()
add_test(NAME ${SPINE_KERNEL_EXT_NORMALIZATION_TEST}
         COMMAND ${SPINE_KERNEL_EXT_NORMALIZATION_TEST})

set(SPINE_KERNEL_EXT_RESIZEND_TEST spacemit_spekernel_ext_resizend_unit_test)
add_executable(${SPINE_KERNEL_EXT_RESIZEND_TEST} spe_resize_nd_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_RESIZEND_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_RESIZEND_TEST} PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_RESIZEND_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(${SPINE_KERNEL_EXT_RESIZEND_TEST}
                             PRIVATE RESIZEND_TEST_RVV=1)
endif()
add_test(NAME ${SPINE_KERNEL_EXT_RESIZEND_TEST}
         COMMAND ${SPINE_KERNEL_EXT_RESIZEND_TEST})

# Scalar-only row-table v2 kernel tests: they cross-check the semantic reference
# against an independent naive implementation and run on every platform (x86
# host included). The RVV cross-check joins in the RVV migration phase on riscv
# builds.
set(SPINE_KERNEL_EXT_ROW_TABLE_TEST spacemit_spekernel_ext_row_table_unit_test)
add_executable(
  ${SPINE_KERNEL_EXT_ROW_TABLE_TEST}
  spe_kernel_ext_row_table_test.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/scalar/spe_conv2d_dw_nc.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/scalar/spe_pool2d_avg_nc.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/scalar/spe_pool2d_max_nc.cc)
target_include_directories(${SPINE_KERNEL_EXT_ROW_TABLE_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_ROW_TABLE_TEST} PRIVATE cxx_std_17)
target_link_libraries(
  ${SPINE_KERNEL_EXT_ROW_TABLE_TEST}
  PRIVATE ${SPINE_KERNEL_TARGET} ${SPINE_RUNTIME_TARGET} GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_EXT_ROW_TABLE_TEST}
         COMMAND ${SPINE_KERNEL_EXT_ROW_TABLE_TEST})

# NHWC global-average reduction: this scalar contract test runs on x86 and fixes
# the NC ABI mapping (`n` is the reduction-window element count, `c` is the
# channel count) before the RVV specialization is selected.
set(SPINE_KERNEL_EXT_REDUCE_AVG_NC_TEST
    spacemit_spekernel_ext_reduce_avg_nc_unit_test)
add_executable(${SPINE_KERNEL_EXT_REDUCE_AVG_NC_TEST}
               spe_kernel_ext_reduce_avg_nc_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_REDUCE_AVG_NC_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_REDUCE_AVG_NC_TEST}
                        PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_REDUCE_AVG_NC_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_EXT_REDUCE_AVG_NC_TEST}
         COMMAND ${SPINE_KERNEL_EXT_REDUCE_AVG_NC_TEST})

set(SPINE_KERNEL_EXT_REDUCE_MAX_NC_TEST
    spacemit_spekernel_ext_reduce_max_nc_unit_test)
add_executable(${SPINE_KERNEL_EXT_REDUCE_MAX_NC_TEST}
               spe_kernel_ext_reduce_max_nc_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_REDUCE_MAX_NC_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_REDUCE_MAX_NC_TEST}
                        PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_REDUCE_MAX_NC_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_EXT_REDUCE_MAX_NC_TEST}
         COMMAND ${SPINE_KERNEL_EXT_REDUCE_MAX_NC_TEST})

set(SPINE_KERNEL_EXT_REDUCE_TEST spacemit_spekernel_ext_reduce_unit_test)
add_executable(${SPINE_KERNEL_EXT_REDUCE_TEST} spe_kernel_ext_reduce_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_REDUCE_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_REDUCE_TEST} PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_REDUCE_TEST} PRIVATE spacemit_core
                                                              GTest::gtest_main)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(${SPINE_KERNEL_EXT_REDUCE_TEST}
                             PRIVATE SPINE_KERNEL_EXT_REDUCE_TEST_RVV=1)
endif()
add_test(NAME ${SPINE_KERNEL_EXT_REDUCE_TEST}
         COMMAND ${SPINE_KERNEL_EXT_REDUCE_TEST})

set(SPINE_KERNEL_EXT_LOG_SOFTMAX_TEST
    spacemit_spekernel_ext_log_softmax_unit_test)
add_executable(${SPINE_KERNEL_EXT_LOG_SOFTMAX_TEST} spe_log_softmax_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_LOG_SOFTMAX_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_LOG_SOFTMAX_TEST} PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_LOG_SOFTMAX_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(${SPINE_KERNEL_EXT_LOG_SOFTMAX_TEST}
                             PRIVATE LOG_SOFTMAX_TEST_RVV=1)
endif()
add_test(NAME ${SPINE_KERNEL_EXT_LOG_SOFTMAX_TEST}
         COMMAND ${SPINE_KERNEL_EXT_LOG_SOFTMAX_TEST})

# Packed MV has an independent scalar contract on host and RVV cross-checks.
set(SPINE_KERNEL_EXT_PACKED_MV_TEST spacemit_spekernel_ext_packed_mv_unit_test)
add_executable(${SPINE_KERNEL_EXT_PACKED_MV_TEST}
               spe_kernel_ext_packed_mv_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_PACKED_MV_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_PACKED_MV_TEST} PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_PACKED_MV_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(${SPINE_KERNEL_EXT_PACKED_MV_TEST}
                             PRIVATE PACKED_MV_TEST_RVV=1)
endif()
add_test(NAME ${SPINE_KERNEL_EXT_PACKED_MV_TEST}
         COMMAND ${SPINE_KERNEL_EXT_PACKED_MV_TEST})

# Signed QDQ contracts, including odd output zero points, padding and packed
# tails.
set(SPINE_KERNEL_EXT_QUANTIZATION_TEST
    spacemit_spekernel_ext_quantization_unit_test)
add_executable(
  ${SPINE_KERNEL_EXT_QUANTIZATION_TEST} spe_kernel_ext_quantization_test.cc
                                        spe_colsum_colscale_hp_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_QUANTIZATION_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_QUANTIZATION_TEST}
                        PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_QUANTIZATION_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_EXT_QUANTIZATION_TEST}
         COMMAND ${SPINE_KERNEL_EXT_QUANTIZATION_TEST})

set(SPINE_KERNEL_EXT_AVERAGE_TEST
    spacemit_spekernel_ext_quantized_average_unit_test)
add_executable(${SPINE_KERNEL_EXT_AVERAGE_TEST}
               spe_kernel_ext_quantized_average_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_AVERAGE_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_AVERAGE_TEST} PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_AVERAGE_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_EXT_AVERAGE_TEST}
         COMMAND ${SPINE_KERNEL_EXT_AVERAGE_TEST})

set(SPINE_KERNEL_EXT_QUANTIZED_DW_TEST
    spacemit_spekernel_ext_quantized_dw_unit_test)
add_executable(${SPINE_KERNEL_EXT_QUANTIZED_DW_TEST}
               spe_kernel_ext_quantized_dw_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_QUANTIZED_DW_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_QUANTIZED_DW_TEST}
                        PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_QUANTIZED_DW_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_EXT_QUANTIZED_DW_TEST}
         COMMAND ${SPINE_KERNEL_EXT_QUANTIZED_DW_TEST})

set(SPINE_KERNEL_EXT_GDW_TEST spacemit_spekernel_ext_gdw_unit_test)
add_executable(${SPINE_KERNEL_EXT_GDW_TEST} spe_kernel_ext_gdw_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_GDW_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_GDW_TEST} PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_GDW_TEST} PRIVATE spacemit_core
                                                           GTest::gtest_main)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(${SPINE_KERNEL_EXT_GDW_TEST}
                             PRIVATE SPINE_KERNEL_EXT_GDW_TEST_RVV=1)
endif()
add_test(NAME ${SPINE_KERNEL_EXT_GDW_TEST} COMMAND ${SPINE_KERNEL_EXT_GDW_TEST})

# Link the actual core exports, including every retained 2D template instance.
set(SPINE_KERNEL_EXT_POINTWISE_TEST
    spacemit_spekernel_ext_pointwise_2d_unit_test)
add_executable(
  ${SPINE_KERNEL_EXT_POINTWISE_TEST} spe_kernel_ext_pointwise_2d_test.cc
                                     spe_kernel_ext_pointwise_new_ops_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_POINTWISE_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_POINTWISE_TEST} PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_POINTWISE_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_EXT_POINTWISE_TEST}
         COMMAND ${SPINE_KERNEL_EXT_POINTWISE_TEST})
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(${SPINE_KERNEL_EXT_POINTWISE_TEST}
                             PRIVATE SPINE_KERNEL_EXT_POINTWISE_TEST_RVV=1)
endif()

# Direct strided LayerNorm ABI and upstream moment arithmetic contract.
set(SPINE_KERNEL_EXT_LAYERNORM_TEST
    spacemit_spekernel_ext_layernorm_nc_unit_test)
add_executable(${SPINE_KERNEL_EXT_LAYERNORM_TEST}
               spe_kernel_ext_layernorm_nc_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_LAYERNORM_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_LAYERNORM_TEST} PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_LAYERNORM_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_EXT_LAYERNORM_TEST}
         COMMAND ${SPINE_KERNEL_EXT_LAYERNORM_TEST})
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(${SPINE_KERNEL_EXT_LAYERNORM_TEST}
                             PRIVATE SPINE_KERNEL_EXT_LAYERNORM_TEST_RVV=1)
endif()

# Grouped-conv weight packing: a scalar contract test that runs on x86. It fixes
# the per-group blocked rhs layout and the group-local block index a consumer
# must use, before any target specialization of these kernels exists.
set(SPINE_KERNEL_EXT_CONV2D_PACK_WEIGHT_TEST
    spacemit_spekernel_ext_conv2d_pack_weight_unit_test)
add_executable(
  ${SPINE_KERNEL_EXT_CONV2D_PACK_WEIGHT_TEST}
  spe_kernel_ext_conv2d_pack_weight_test.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/scalar/spe_conv2d_mmt4d_pack_weight.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/scalar/spe_conv2d_direct_pack_weight.cc
)
target_include_directories(${SPINE_KERNEL_EXT_CONV2D_PACK_WEIGHT_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_CONV2D_PACK_WEIGHT_TEST}
                        PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_CONV2D_PACK_WEIGHT_TEST}
                      PRIVATE ${SPINE_KERNEL_TARGET} GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_EXT_CONV2D_PACK_WEIGHT_TEST}
         COMMAND ${SPINE_KERNEL_EXT_CONV2D_PACK_WEIGHT_TEST})

# Public fused im2col packing: scalar byte-layout contract on every platform,
# plus the actual RVV getter and implementation where the library includes it.
set(SPINE_KERNEL_EXT_IM2COL_PACK_TEST
    spacemit_spekernel_ext_im2col_pack_unit_test)
add_executable(${SPINE_KERNEL_EXT_IM2COL_PACK_TEST} spe_im2col_pack_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_IM2COL_PACK_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_IM2COL_PACK_TEST} PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_IM2COL_PACK_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(${SPINE_KERNEL_EXT_IM2COL_PACK_TEST}
                             PRIVATE SPINE_KERNEL_PUBLIC_IM2COL_PACK_TEST_RVV=1)
endif()
add_test(NAME ${SPINE_KERNEL_EXT_IM2COL_PACK_TEST}
         COMMAND ${SPINE_KERNEL_EXT_IM2COL_PACK_TEST})

set(SPINE_KERNEL_MMT4D_PACK_V2_TEST
    spacemit_spekernel_ext_mmt4d_pack_v2_unit_test)
add_executable(${SPINE_KERNEL_MMT4D_PACK_V2_TEST} spe_mmt4d_pack_v2_test.cc)
target_include_directories(${SPINE_KERNEL_MMT4D_PACK_V2_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_MMT4D_PACK_V2_TEST} PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_MMT4D_PACK_V2_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_MMT4D_PACK_V2_TEST}
         COMMAND ${SPINE_KERNEL_MMT4D_PACK_V2_TEST})

# ConvTranspose partial-column accumulation, grouped IOHW packing and
# finalization.
set(SPINE_KERNEL_EXT_COL2IM_TEST spacemit_spekernel_ext_col2im_unit_test)
add_executable(
  ${SPINE_KERNEL_EXT_COL2IM_TEST}
  spe_kernel_ext_col2im_test.cc spe_kernel_ext_convtranspose_quantize_test.cc
  ${SPINE_KERNEL_SRC_DIR}/tests/unit-tests/rvv/test_pack_contract.cc
  spe_convtranspose_artifacts_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_COL2IM_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_COL2IM_TEST} PRIVATE cxx_std_17)
target_compile_definitions(${SPINE_KERNEL_EXT_COL2IM_TEST}
                           PRIVATE SPINE_KERNEL_PACK_TEST_SCALAR=1)
target_link_libraries(${SPINE_KERNEL_EXT_COL2IM_TEST} PRIVATE spacemit_core
                                                              GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_EXT_COL2IM_TEST}
         COMMAND ${SPINE_KERNEL_EXT_COL2IM_TEST})
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  set(SPINE_KERNEL_EXT_COL2IM_RVV_TEST
      spacemit_spekernel_ext_col2im_rvv_unit_test)
  add_executable(
    ${SPINE_KERNEL_EXT_COL2IM_RVV_TEST}
    spe_kernel_ext_col2im_test.cc spe_kernel_ext_convtranspose_quantize_test.cc
    ${SPINE_KERNEL_SRC_DIR}/tests/unit-tests/rvv/test_pack_contract.cc
    spe_convtranspose_artifacts_test.cc)
  target_include_directories(${SPINE_KERNEL_EXT_COL2IM_RVV_TEST}
                             PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
  target_compile_features(${SPINE_KERNEL_EXT_COL2IM_RVV_TEST}
                          PRIVATE cxx_std_17)
  target_compile_definitions(${SPINE_KERNEL_EXT_COL2IM_RVV_TEST}
                             PRIVATE SPINE_KERNEL_EXT_COL2IM_TEST_RVV=1)
  target_link_libraries(${SPINE_KERNEL_EXT_COL2IM_RVV_TEST}
                        PRIVATE spacemit_core GTest::gtest_main)
  add_test(NAME ${SPINE_KERNEL_EXT_COL2IM_RVV_TEST}
           COMMAND ${SPINE_KERNEL_EXT_COL2IM_RVV_TEST})
endif()

# Gather's scalar ABI is portable; RVV tests join only when its sources build.
set(SPINE_KERNEL_EXT_GATHER_TEST spacemit_spekernel_ext_gather_unit_test)
add_executable(${SPINE_KERNEL_EXT_GATHER_TEST} spe_gather_test.cc
                                               spe_gather_artifacts_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_GATHER_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_GATHER_TEST} PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_GATHER_TEST} PRIVATE spacemit_core
                                                              GTest::gtest_main)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_sources(${SPINE_KERNEL_EXT_GATHER_TEST} PRIVATE spe_gather_rvv_test.cc)
endif()
add_test(NAME ${SPINE_KERNEL_EXT_GATHER_TEST}
         COMMAND ${SPINE_KERNEL_EXT_GATHER_TEST})

set(SPINE_KERNEL_EXT_WHERE_TEST spacemit_spekernel_ext_where_unit_test)
add_executable(${SPINE_KERNEL_EXT_WHERE_TEST} spe_where_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_WHERE_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_WHERE_TEST} PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_WHERE_TEST} PRIVATE spacemit_core
                                                             GTest::gtest_main)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(${SPINE_KERNEL_EXT_WHERE_TEST}
                             PRIVATE SPINE_WHERE_TEST_HAS_RVV=1)
endif()
add_test(NAME ${SPINE_KERNEL_EXT_WHERE_TEST}
         COMMAND ${SPINE_KERNEL_EXT_WHERE_TEST})

set(SPINE_KERNEL_EXT_PERMUTE_TEST spacemit_spekernel_ext_permute_unit_test)
add_executable(${SPINE_KERNEL_EXT_PERMUTE_TEST} spe_permute_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_PERMUTE_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_PERMUTE_TEST} PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_PERMUTE_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(${SPINE_KERNEL_EXT_PERMUTE_TEST}
                             PRIVATE SPINE_PERMUTE_TEST_HAS_RVV=1)
endif()
add_test(NAME ${SPINE_KERNEL_EXT_PERMUTE_TEST}
         COMMAND ${SPINE_KERNEL_EXT_PERMUTE_TEST})

# Link the shipped core, not private implementation objects.
set(SPINE_KERNEL_EXT_POOLND_TEST spacemit_spekernel_ext_poolnd_unit_test)
add_executable(${SPINE_KERNEL_EXT_POOLND_TEST} spe_kernel_ext_poolnd_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_POOLND_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_POOLND_TEST} PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_POOLND_TEST} PRIVATE spacemit_core
                                                              GTest::gtest_main)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(${SPINE_KERNEL_EXT_POOLND_TEST}
                             PRIVATE POOLND_TEST_RVV=1)
endif()
add_test(NAME ${SPINE_KERNEL_EXT_POOLND_TEST}
         COMMAND ${SPINE_KERNEL_EXT_POOLND_TEST})

set(SPINE_KERNEL_EXT_REDUCE_QUANT_TEST
    spacemit_spekernel_ext_reduce_quantize_unit_test)
add_executable(${SPINE_KERNEL_EXT_REDUCE_QUANT_TEST}
               spe_reduce_quantize_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_REDUCE_QUANT_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_REDUCE_QUANT_TEST}
                        PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_REDUCE_QUANT_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(${SPINE_KERNEL_EXT_REDUCE_QUANT_TEST}
                             PRIVATE REDUCE_QUANT_TEST_RVV=1)
endif()
add_test(NAME ${SPINE_KERNEL_EXT_REDUCE_QUANT_TEST}
         COMMAND ${SPINE_KERNEL_EXT_REDUCE_QUANT_TEST})

# The targets below exercise RVV (or IME2) artifacts and only build when the
# corresponding sources are compiled in.
if(NOT SPINE_KERNEL_ENABLE_RVV OR NOT SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  return()
endif()

target_compile_definitions(${SPINE_KERNEL_EXT_QUANTIZATION_TEST}
                           PRIVATE SPINE_KERNEL_PUBLIC_UNARY_TEST_RVV=1)
target_link_libraries(${SPINE_KERNEL_EXT_QUANTIZATION_TEST}
                      PRIVATE ${SPINE_RUNTIME_TARGET})

set(SPINE_KERNEL_EXT_COLUMN_PREPARATION_RVV_TEST
    spacemit_spekernel_ext_column_preparation_rvv_unit_test)
add_executable(${SPINE_KERNEL_EXT_COLUMN_PREPARATION_RVV_TEST}
               spe_column_preparation_rvv_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_COLUMN_PREPARATION_RVV_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_COLUMN_PREPARATION_RVV_TEST}
                        PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_COLUMN_PREPARATION_RVV_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_EXT_COLUMN_PREPARATION_RVV_TEST}
         COMMAND ${SPINE_KERNEL_EXT_COLUMN_PREPARATION_RVV_TEST})

set(SPINE_KERNEL_EXT_QUANTIZED_DW_RVV_TEST
    spacemit_spekernel_ext_quantized_dw_rvv_unit_test)
add_executable(${SPINE_KERNEL_EXT_QUANTIZED_DW_RVV_TEST}
               spe_kernel_ext_quantized_dw_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_QUANTIZED_DW_RVV_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_QUANTIZED_DW_RVV_TEST}
                        PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_QUANTIZED_DW_RVV_TEST}
                      PRIVATE ${SPINE_RUNTIME_TARGET} GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_EXT_QUANTIZED_DW_RVV_TEST}
         COMMAND ${SPINE_KERNEL_EXT_QUANTIZED_DW_RVV_TEST})
target_compile_definitions(${SPINE_KERNEL_EXT_QUANTIZED_DW_RVV_TEST}
                           PRIVATE SPINE_KERNEL_EXT_QUANTIZED_DW_TEST_RVV=1)

set(SPINE_KERNEL_EXT_AVERAGE_RVV_TEST
    spacemit_spekernel_ext_quantized_average_rvv_unit_test)
add_executable(${SPINE_KERNEL_EXT_AVERAGE_RVV_TEST}
               spe_kernel_ext_quantized_average_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_AVERAGE_RVV_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_AVERAGE_RVV_TEST} PRIVATE cxx_std_17)
target_compile_definitions(${SPINE_KERNEL_EXT_AVERAGE_RVV_TEST}
                           PRIVATE SPINE_KERNEL_EXT_AVERAGE_TEST_RVV=1)
target_link_libraries(${SPINE_KERNEL_EXT_AVERAGE_RVV_TEST}
                      PRIVATE ${SPINE_RUNTIME_TARGET} GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_EXT_AVERAGE_RVV_TEST}
         COMMAND ${SPINE_KERNEL_EXT_AVERAGE_RVV_TEST})

set(SPINE_KERNEL_EXT_MAX_RVV_TEST
    spacemit_spekernel_ext_reduce_max_nc_rvv_unit_test)
add_executable(${SPINE_KERNEL_EXT_MAX_RVV_TEST}
               spe_kernel_ext_reduce_max_nc_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_MAX_RVV_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_MAX_RVV_TEST} PRIVATE cxx_std_17)
target_compile_definitions(${SPINE_KERNEL_EXT_MAX_RVV_TEST}
                           PRIVATE SPINE_KERNEL_EXT_REDUCE_MAX_TEST_RVV=1)
target_link_libraries(${SPINE_KERNEL_EXT_MAX_RVV_TEST}
                      PRIVATE ${SPINE_RUNTIME_TARGET} GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_EXT_MAX_RVV_TEST}
         COMMAND ${SPINE_KERNEL_EXT_MAX_RVV_TEST})

set(SPINE_KERNEL_EXT_REDUCE_AVG_NC_RVV_TEST
    spacemit_spekernel_ext_reduce_avg_nc_rvv_unit_test)
add_executable(${SPINE_KERNEL_EXT_REDUCE_AVG_NC_RVV_TEST}
               spe_kernel_ext_reduce_avg_nc_test.cc)
target_compile_definitions(${SPINE_KERNEL_EXT_REDUCE_AVG_NC_RVV_TEST}
                           PRIVATE SPINE_KERNEL_EXT_REDUCE_AVG_NC_TEST_RVV=1)
target_include_directories(${SPINE_KERNEL_EXT_REDUCE_AVG_NC_RVV_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_REDUCE_AVG_NC_RVV_TEST}
                        PRIVATE cxx_std_17)
target_link_libraries(${SPINE_KERNEL_EXT_REDUCE_AVG_NC_RVV_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_EXT_REDUCE_AVG_NC_RVV_TEST}
         COMMAND ${SPINE_KERNEL_EXT_REDUCE_AVG_NC_RVV_TEST})

set(SPINE_KERNEL_EXT_RVV_COPY_TEST spacemit_spekernel_ext_rvv_copy_unit_test)
set(SPINE_KERNEL_EXT_IME2_TEST_SRCS)
if(SPINE_KERNEL_ENABLE_IME2
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S8
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S4)
  list(
    APPEND
    SPINE_KERNEL_EXT_IME2_TEST_SRCS
    ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/ime2/spe_conv2d_direct_pack.cc
    ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/ime2/spe_mv.cc)
endif()
add_executable(
  ${SPINE_KERNEL_EXT_RVV_COPY_TEST}
  spe_kernel_ext_rvv_copy_test.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/scalar/spe_conv2d_mmt4d_pack_weight.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/scalar/spe_conv2d_direct_pack_weight.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/scalar/spe_conv2d_direct_pack.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/scalar/spe_im2col_2d_nc.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/scalar/spe_tile_cpy_nc.cc
  ${SPINE_KERNEL_EXT_IME2_TEST_SRCS}
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/rvv/spe_im2col_2d_nc.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/rvv/spe_tile_cpy_nc.cc)
target_include_directories(${SPINE_KERNEL_EXT_RVV_COPY_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_RVV_COPY_TEST} PRIVATE cxx_std_17)
if(SPINE_KERNEL_EXT_IME2_TEST_SRCS)
  target_compile_definitions(${SPINE_KERNEL_EXT_RVV_COPY_TEST}
                             PRIVATE SPINE_KERNEL_ARTIFACTS_HAS_IME2=1)
endif()
target_link_libraries(
  ${SPINE_KERNEL_EXT_RVV_COPY_TEST}
  PRIVATE ${SPINE_KERNEL_TARGET} ${SPINE_RUNTIME_TARGET} GTest::gtest_main)

set(SPINE_KERNEL_EXT_RVV_MV_TEST spacemit_spekernel_ext_rvv_mv_unit_test)
set(SPINE_KERNEL_EXT_MV_TEST_SRCS
    ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/rvv/spe_mv.cc)
if(SPINE_KERNEL_ENABLE_IME2
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S8
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S4)
  list(APPEND SPINE_KERNEL_EXT_MV_TEST_SRCS
       ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/ime2/spe_mv.cc)
endif()
add_executable(
  ${SPINE_KERNEL_EXT_RVV_MV_TEST}
  spe_kernel_ext_rvv_mv_test.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/scalar/spe_mv.cc
  ${SPINE_KERNEL_EXT_MV_TEST_SRCS})
target_include_directories(${SPINE_KERNEL_EXT_RVV_MV_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_RVV_MV_TEST} PRIVATE cxx_std_17)
if(SPINE_KERNEL_ENABLE_IME2
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S8
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S4)
  target_compile_definitions(${SPINE_KERNEL_EXT_RVV_MV_TEST}
                             PRIVATE SPINE_KERNEL_ARTIFACTS_HAS_IME2=1)
endif()
target_link_libraries(
  ${SPINE_KERNEL_EXT_RVV_MV_TEST}
  PRIVATE ${SPINE_KERNEL_TARGET} ${SPINE_RUNTIME_TARGET} GTest::gtest_main)

# The same row-table contract cross-checked against the RVV specializations
# (design §10): interior/edge dispatch, the vector lanes, and the f16 widening
# paths must reproduce the naive reference through the same cases as the scalar
# body above.
set(SPINE_KERNEL_EXT_ROW_TABLE_RVV_TEST
    spacemit_spekernel_ext_row_table_rvv_unit_test)
add_executable(
  ${SPINE_KERNEL_EXT_ROW_TABLE_RVV_TEST}
  spe_kernel_ext_row_table_test.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/rvv/spe_conv2d_dw_nc.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/rvv/spe_pool2d_avg_nc.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/rvv/spe_pool2d_max_nc.cc)
target_compile_definitions(${SPINE_KERNEL_EXT_ROW_TABLE_RVV_TEST}
                           PRIVATE SPINE_KERNEL_EXT_ROW_TABLE_TEST_RVV=1)
target_include_directories(${SPINE_KERNEL_EXT_ROW_TABLE_RVV_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_ROW_TABLE_RVV_TEST}
                        PRIVATE cxx_std_17)
target_link_libraries(
  ${SPINE_KERNEL_EXT_ROW_TABLE_RVV_TEST}
  PRIVATE ${SPINE_KERNEL_TARGET} ${SPINE_RUNTIME_TARGET} GTest::gtest_main)
add_test(NAME ${SPINE_KERNEL_EXT_ROW_TABLE_RVV_TEST}
         COMMAND ${SPINE_KERNEL_EXT_ROW_TABLE_RVV_TEST})

set(SPINE_KERNEL_EXT_ARTIFACTS_TEST spacemit_spekernel_ext_artifacts_unit_test)
add_executable(${SPINE_KERNEL_EXT_ARTIFACTS_TEST}
               spine_kernel_artifacts_test.cc)
target_include_directories(${SPINE_KERNEL_EXT_ARTIFACTS_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_ARTIFACTS_TEST} PRIVATE cxx_std_17)
target_compile_definitions(${SPINE_KERNEL_EXT_ARTIFACTS_TEST}
                           PRIVATE SPINE_KERNEL_ARTIFACTS_HAS_RVV=1)
if(SPINE_KERNEL_ENABLE_IME2
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S8
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S4)
  target_compile_definitions(${SPINE_KERNEL_EXT_ARTIFACTS_TEST}
                             PRIVATE SPINE_KERNEL_ARTIFACTS_HAS_IME2=1)
endif()
target_link_libraries(${SPINE_KERNEL_EXT_ARTIFACTS_TEST}
                      PRIVATE spacemit_core GTest::gtest_main)

set(SPINE_KERNEL_EXT_RVV_RESIZE2D_TEST
    spacemit_spekernel_ext_rvv_resize2d_unit_test)
add_executable(
  ${SPINE_KERNEL_EXT_RVV_RESIZE2D_TEST}
  spe_kernel_ext_rvv_resize2d_test.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/scalar/spe_resize2d_linear_nc.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/scalar/spe_resize2d_nearest_nc.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/rvv/spe_resize2d_linear_nc.cc
  ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src/rvv/spe_resize2d_nearest_nc.cc)
target_include_directories(${SPINE_KERNEL_EXT_RVV_RESIZE2D_TEST}
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(${SPINE_KERNEL_EXT_RVV_RESIZE2D_TEST}
                        PRIVATE cxx_std_17)
target_link_libraries(
  ${SPINE_KERNEL_EXT_RVV_RESIZE2D_TEST}
  PRIVATE ${SPINE_KERNEL_TARGET} ${SPINE_RUNTIME_TARGET} GTest::gtest_main)

add_custom_target(
  spacemit_spekernel_ext_unit_test
  DEPENDS ${SPINE_KERNEL_EXT_QUANTIZED_DW_RVV_TEST}
          ${SPINE_KERNEL_EXT_COLUMN_PREPARATION_RVV_TEST}
          ${SPINE_KERNEL_EXT_RVV_COPY_TEST}
          ${SPINE_KERNEL_EXT_RVV_MV_TEST}
          ${SPINE_KERNEL_EXT_REDUCE_AVG_NC_RVV_TEST}
          ${SPINE_KERNEL_EXT_ARTIFACTS_TEST}
          ${SPINE_KERNEL_EXT_RVV_RESIZE2D_TEST})

add_test(NAME ${SPINE_KERNEL_EXT_RVV_COPY_TEST}
         COMMAND ${SPINE_KERNEL_EXT_RVV_COPY_TEST})
add_test(NAME ${SPINE_KERNEL_EXT_RVV_MV_TEST}
         COMMAND ${SPINE_KERNEL_EXT_RVV_MV_TEST})
add_test(NAME ${SPINE_KERNEL_EXT_ARTIFACTS_TEST}
         COMMAND ${SPINE_KERNEL_EXT_ARTIFACTS_TEST})
add_test(NAME ${SPINE_KERNEL_EXT_RVV_RESIZE2D_TEST}
         COMMAND ${SPINE_KERNEL_EXT_RVV_RESIZE2D_TEST})
