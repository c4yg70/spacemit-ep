# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
#
# The standalone model runtime. Its entire non-libc dependency set is
# libspacemit_core.so plus libdl -- no onnxruntime, no EP. That is a build-level
# contract, not a preference: a target that quietly gained either would make the
# "runs without ORT" claim untestable.
set(TARGET_NAME spine_epc_runtime)

add_library(
  ${TARGET_NAME} SHARED
  spine_epc_manifest.cc spine_model.cc spine_model_state.cc
  spine_run_allocator.cc spine_run_context.cc spine_epc.cc)
spine_configure_target(${TARGET_NAME})
target_link_libraries(${TARGET_NAME} PRIVATE nlohmann_json::nlohmann_json)

target_include_directories(
  ${TARGET_NAME}
  PUBLIC ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src
         ${SPINE_KERNEL_SRC_DIR}/inc ${SPERT_INCLUDE_DIR}
         $<BUILD_INTERFACE:${DLPACK_INCLUDE_DIR}>)

target_compile_features(${TARGET_NAME} PRIVATE cxx_std_17)
target_link_libraries(
  ${TARGET_NAME}
  PUBLIC spine::tensor_types
  PRIVATE ${SPINE_RUNTIME_TARGET} ${CMAKE_DL_LIBS})
spine_apply_ohos_shared_link_options(${TARGET_NAME})

set_target_properties(
  ${TARGET_NAME}
  PROPERTIES OUTPUT_NAME spacemit_epc_runtime
             VERSION ${SPACEMIT_EP_VERSION}
             SOVERSION ${SPACEMIT_EP_SOVERSION}
             INSTALL_RPATH "$ORIGIN"
             BUILD_WITH_INSTALL_RPATH ON)

install(
  TARGETS ${TARGET_NAME}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
