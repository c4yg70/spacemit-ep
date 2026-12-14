# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

set(TARGET_TILE_COMPILER_TEST_NAME spacemit_ep_test_backend_tile_compiler)
spine_add_executable(
  ${TARGET_TILE_COMPILER_TEST_NAME}
  compiler/tile_compiler_ir_test.cc
  compiler/tile_compiler_target_test.cc
  compiler/tile_compiler_symbolic_shape_test.cc
  compiler/tile_compiler_zero_copy_test.cc
  operator/tile_compiler_extended_ops_test.cc
  operator/tile_compiler_op_test.cc)
add_subdirectory(optimizer)

target_include_directories(
  ${TARGET_TILE_COMPILER_TEST_NAME}
  PRIVATE ${CMAKE_CURRENT_LIST_DIR} ${CMAKE_SOURCE_DIR}/include
          ${CMAKE_SOURCE_DIR}/src/paddle/compiler_compat
          ${SPINE_KERNEL_SRC_DIR}/inc)

target_link_libraries(
  ${TARGET_TILE_COMPILER_TEST_NAME}
  PRIVATE spacemit_ep_test_common
          -Wl,--start-group
          spine_optimizer
          spine_operator
          -Wl,--whole-archive
          spine_tile_compiler_impl
          -Wl,--no-whole-archive
          paddle_cinn
          paddle_frontend
          spine_framework
          ${SPINE_RUNTIME_TARGET}
          spine_utils
          spine_backend
          -Wl,--end-group
          ${SPINE_KERNEL_TARGET}
          ${SPINE_RUNTIME_TARGET}
          GTest::gtest_main
          GTest::gmock
          ${ONNX_LIB}
          ${ONNXRUNTIME_LIB}
          ${PROTOBUF_LIB}
          ${MIMALLOC_LIB}
          ${ABSEIL_LIBS}
          ${CMAKE_DL_LIBS})

if(TARGET cinn_protobuf_runtime)
  add_dependencies(${TARGET_TILE_COMPILER_TEST_NAME} cinn_protobuf_runtime)
endif()
target_link_options(${TARGET_TILE_COMPILER_TEST_NAME} PRIVATE
                    -Wl,--allow-multiple-definition)

add_test(
  NAME backend.tile_compiler.spacemit_ep
  COMMAND
    ${TARGET_TILE_COMPILER_TEST_NAME}
    "--gtest_filter=*TileCompilerNamedTarget*:*TileCompilerTarget.*:*TileCompilerSymbolicShapeTest.*:*TileCompilerZeroCopyTest.*:*TileCompilerExtendedOps*:*Optimizer*:*FrontendLayerNorm*"
)
# e2e/ and the legacy ConvTranspose/dynamic-conv harnesses still target the
# removed mixed-backend executor; retain their sources without compiling them.

# With the MLIR backend enabled, spine_backend's executor factory references
# spine_mlir_impl symbols; the test executable needs the same MLIR/LLVM closure
# the EP DSO links (spine_link_mlir in src/backend/mlir).
if(SPACEMIT_EP_BUILD_WITH_SPINE_MLIR)
  target_link_libraries(
    ${TARGET_TILE_COMPILER_TEST_NAME}
    PRIVATE -Wl,--whole-archive spine_mlir_impl -Wl,--no-whole-archive)
  spine_link_mlir(${TARGET_TILE_COMPILER_TEST_NAME})
endif()
