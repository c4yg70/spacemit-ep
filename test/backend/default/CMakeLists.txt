# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

set(TARGET_DEFAULT_TEST_NAME spacemit_ep_test_backend_default)
spine_add_executable(
  ${TARGET_DEFAULT_TEST_NAME}
  operator/attention/attention_test.cc
  operator/attention/rotary_embedding_test.cc
  operator/attention/se_module_test.cc
  operator/attention/yolo_decode_test.cc
  operator/convolution/conv_add_test.cc
  operator/convolution/conv_expand_test.cc
  operator/convolution/conv_test.cc
  operator/convolution/conv_transpose_test.cc
  operator/convolution/deform_conv_test.cc
  operator/matmul/einsum_test.cc
  operator/matmul/matmul_test.cc
  operator/normalization/layernorm_test.cc
  operator/normalization/log_softmax_test.cc
  operator/normalization/normalization_test.cc
  operator/normalization/softmax_test.cc
  operator/operator_test_utils.cc
  operator/pointwise/binary_test.cc
  operator/pointwise/compare_test.cc
  operator/pointwise/logical_bitwise_test.cc
  operator/pointwise/nary_test.cc
  operator/pointwise/unary_test.cc
  operator/pointwise/where_test.cc
  operator/pooling/pool_test.cc
  operator/quantization/dequantize_linear_test.cc
  operator/quantization/dynamic_quantize_linear_test.cc
  operator/quantization/quantize_linear_test.cc
  operator/recurrent/lstm_test.cc
  operator/reduction/arg_reduce_test.cc
  operator/reduction/reduce_test.cc
  operator/tensor/cast_test.cc
  operator/tensor/concat_test.cc
  operator/tensor/constant_of_shape_test.cc
  operator/tensor/depth_to_space_test.cc
  operator/tensor/gather_elements_test.cc
  operator/tensor/gather_test.cc
  operator/tensor/grid_sample_test.cc
  operator/tensor/pad_test.cc
  operator/tensor/resize_test.cc
  operator/tensor/slice_test.cc
  operator/tensor/split_test.cc
  runtime/binary_broadcast_schedule_test.cc
  runtime/default_conv_reduction_test.cc
  runtime/default_tensor_layout_test.cc
  runtime/operator_manager_test.cc
  runtime/runtime_memory_plan_test.cc
  runtime/shared_workspace_test.cc
  runtime/softmax_workspace_test.cc
  capability/default_model_support_test.cc
  capability/flatten_capability_test.cc)

target_include_directories(
  ${TARGET_DEFAULT_TEST_NAME}
  PRIVATE ${CMAKE_CURRENT_LIST_DIR}/operator ${CMAKE_SOURCE_DIR}/include
          ${SPINE_KERNEL_SRC_DIR}/inc)
target_link_libraries(
  ${TARGET_DEFAULT_TEST_NAME}
  PRIVATE spacemit_ep_test_common
          -Wl,--start-group
          spine_optimizer
          -Wl,--whole-archive
          spine_operator_impl
          -Wl,--no-whole-archive
          spine_framework
          spine_frontend_onnxruntime
          spine_backend
          ${SPINE_RUNTIME_TARGET}
          spine_utils
          -Wl,--end-group
          ${SPINE_KERNEL_TARGET}
          GTest::gtest_main
          ${ONNX_LIB}
          ${ONNXRUNTIME_LIB}
          ${PROTOBUF_LIB}
          ${ABSEIL_LIBS})
add_test(NAME backend.default.spacemit_ep COMMAND ${TARGET_DEFAULT_TEST_NAME})

# With the MLIR backend enabled, spine_backend's executor factory references
# spine_mlir_impl symbols; the test executable needs the same MLIR/LLVM closure
# the EP DSO links (spine_link_mlir in src/backend/mlir).
if(SPACEMIT_EP_BUILD_WITH_SPINE_MLIR)
  target_link_libraries(
    ${TARGET_DEFAULT_TEST_NAME} PRIVATE -Wl,--whole-archive spine_mlir_impl
                                        -Wl,--no-whole-archive)
  spine_link_mlir(${TARGET_DEFAULT_TEST_NAME})
endif()
