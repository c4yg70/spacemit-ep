# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

target_sources(
  ${TARGET_TILE_COMPILER_TEST_NAME}
  PRIVATE ${CMAKE_CURRENT_LIST_DIR}/conv_specialization_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/pass_options_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/common_subexpression_elimination_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/matmul_specialization_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/conv_add_fusion_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/direct_conv_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/activation_fusion_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/pointwise_fusion_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/yolo_decode_fusion_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/transpose_canonicalization_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/qdq_fusion_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/qdq_propagate_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/resize_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/pool_canonicalization_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/reduction_import_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/log_softmax_import_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/reduction_quantization_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/adjacent_reduction_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/se_module_fusion_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/layernorm_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/normalization_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/constant_preparation_test.cc
          ${CMAKE_CURRENT_LIST_DIR}/shared_weight_batch_merge_test.cc)
