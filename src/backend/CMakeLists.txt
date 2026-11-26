# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

# Capability lookup must not initialize or link a concrete execution engine.
spine_add_static_library(
  spine_backend_capability default_legacy/spine_default_legacy_capability.cc
  default/spine_default_capability.cc
  tile_compiler/spine_tile_compiler_capability.cc mlir/spine_mlir_capability.cc)
target_link_libraries(spine_backend_capability
                      PRIVATE spine_framework spine_utils spine_optimizer)

spine_add_static_library(spine_compiled_runtime spine_compiled_memory.cc)
target_link_libraries(spine_compiled_runtime PRIVATE spine_framework
                                                     spine_utils)

add_subdirectory(default_legacy)
add_subdirectory(default)
add_subdirectory(tile_compiler)
if(SPACEMIT_EP_BUILD_WITH_SPINE_MLIR)
  add_subdirectory(mlir)
endif()
spine_add_static_library(spine_backend spine_executor_factory.cc)
target_link_libraries(
  spine_backend PRIVATE spine_backend_capability spine_operator
                        spine_operator_impl spine_tile_compiler_impl)
if(SPACEMIT_EP_BUILD_WITH_SPINE_MLIR)
  target_link_libraries(spine_backend PRIVATE spine_mlir_impl)
endif()
