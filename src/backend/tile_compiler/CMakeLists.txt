# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

set(TARGET_NAME spine_tile_compiler_impl)

file(GLOB __SPINE_TILE_COMPILER_IMPL_SRCS__ CONFIGURE_DEPENDS "spine_*.cc")

list(REMOVE_ITEM __SPINE_TILE_COMPILER_IMPL_SRCS__
     "${CMAKE_CURRENT_SOURCE_DIR}/spine_tile_compiler_capability.cc")
spine_add_static_library(${TARGET_NAME} ${__SPINE_TILE_COMPILER_IMPL_SRCS__})

target_include_directories(
  ${TARGET_NAME}
  PRIVATE ${SPINE_KERNEL_SRC_DIR}/inc ${SPINE_KERNEL_SRC_DIR}/src ${PADDLE_INC}
          ${PADDLE_SRC_INC} ${CMAKE_SOURCE_DIR}/src/paddle/compiler_compat
          ${CMAKE_SOURCE_DIR}/include)

# The EPC export seam: the dispatch hands its artifacts to the sink declared
# there. The export half needs no onnxruntime and no CINN, so this adds nothing
# to the region path's dependency set.
target_link_libraries(${TARGET_NAME} PRIVATE spine_epc_export)
target_link_libraries(${TARGET_NAME} PRIVATE paddle_frontend paddle_cinn)

target_link_libraries(
  ${TARGET_NAME} PRIVATE spine_framework spine_compiled_runtime spine_optimizer)
