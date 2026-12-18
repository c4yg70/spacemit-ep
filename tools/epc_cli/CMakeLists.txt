# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

# The EP owns the process-global export sink even when tools are disabled. It
# has no JSON, ORT or CINN dependency. The compiler uses the EP's instance.
add_library(spine_epc_export STATIC spine_epc_sink.cc)
spine_configure_target(spine_epc_export)
target_include_directories(
  spine_epc_export PUBLIC ${CMAKE_SOURCE_DIR}/tools ${CMAKE_SOURCE_DIR}/src
                          ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(spine_epc_export PUBLIC ${SPINE_RUNTIME_TARGET})
target_link_libraries(onnxruntime_ep_spacemit PRIVATE spine_epc_export)

if(NOT SPACEMIT_EP_BUILD_TOOLS)
  return()
endif()

# Compilation is a private CLI implementation, not an installed library API.
# Only the sink lives in the EP; the driver and bundle writer live here.
add_executable(
  epc_cli spine_epc_cli.cc spine_epc_compile.cc spine_epc_writer.cc
          ${CMAKE_SOURCE_DIR}/src/epc_runtime/spine_epc_manifest.cc)
spine_configure_target(epc_cli)
target_include_directories(epc_cli PRIVATE ${CMAKE_SOURCE_DIR}/tools)
target_compile_definitions(epc_cli
                           PRIVATE SPACEMIT_EP_VERSION="${SPACEMIT_EP_VERSION}")
target_link_libraries(
  epc_cli PRIVATE onnxruntime_ep_spacemit ${ONNXRUNTIME_LIB}
                  ${SPINE_RUNTIME_TARGET} nlohmann_json::nlohmann_json)
set_property(TARGET epc_cli PROPERTY INSTALL_RPATH "$ORIGIN/../../lib")
install(TARGETS epc_cli RUNTIME DESTINATION tools/epc_aot)
