# SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
#
# ============================================================================
# Standalone plugin build template — requires only an installed SpacemiT-EP.
# ============================================================================
#
# Usage: cmake -DSPACEMIT_EP_INSTALL_DIR=<prefix> -B build && cmake --build
# build
#
# <prefix>/include/spacemit_ep/spacemit_ep_plugin.h  plugin API (includes
# spacemit_ep_core.h) <prefix>/lib/libonnxruntime_ep_spacemit.so         linked
# so plugin symbols resolve
#
# Product: libcustom_plugin.so Load via provider option
# SPACEMIT_EP_PLUGIN_LIB=<path>/libcustom_plugin.so, and pass the same path to
# onnxruntime_perf_test --R so ORT registers the custom-domain op schemas
# (RegisterCustomOps).

cmake_minimum_required(VERSION 3.14)
project(custom_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ── Required: the SpacemiT-EP install directory ──
if(NOT DEFINED SPACEMIT_EP_INSTALL_DIR)
  message(
    FATAL_ERROR
      "SPACEMIT_EP_INSTALL_DIR must be set (path to the spacemit-ep install root)"
  )
endif()

# Public plugin headers + bundled ORT session headers.
set(PLUGIN_INCLUDE_DIRS
    ${SPACEMIT_EP_INSTALL_DIR}/include/spacemit_ep
    ${SPACEMIT_EP_INSTALL_DIR}/include/onnxruntime
    ${SPACEMIT_EP_INSTALL_DIR}/include/onnxruntime/core/session
    ${SPACEMIT_EP_INSTALL_DIR}/include)

# Fallback: ORT headers when the EP install does not bundle them
# (onnxruntime_c_api.h is needed for RegisterCustomOps). The path can be
# overridden with -DORT_FALLBACK_INCLUDE=<dir>; it MUST match the ORT runtime
# the plugin links against so ORT_API_VERSION stays in sync (a mismatch makes
# GetApi() fail at load time and segfault).
if(NOT DEFINED ORT_FALLBACK_INCLUDE)
  set(ORT_FALLBACK_INCLUDE
      "${SPACEMIT_EP_INSTALL_DIR}/../_deps/onnxruntime_sdk-src/include/onnxruntime"
  )
endif()
if(EXISTS "${ORT_FALLBACK_INCLUDE}/onnxruntime_c_api.h")
  list(APPEND PLUGIN_INCLUDE_DIRS "${ORT_FALLBACK_INCLUDE}")
endif()
message(STATUS "Plugin include dirs: ${PLUGIN_INCLUDE_DIRS}")

# ── Optional: OpenMP ──
find_package(OpenMP QUIET)

# ── Plugin sources ──
add_library(custom_plugin SHARED gelu_op.cc layernorm_op.cc qgelu_op.cc
                                 plugin_main.cc)

target_include_directories(custom_plugin PRIVATE ${PLUGIN_INCLUDE_DIRS})

if(OpenMP_CXX_FOUND)
  target_link_libraries(custom_plugin PRIVATE OpenMP::OpenMP_CXX)
endif()

# Link against the EP shared library so plugin symbols resolve at dlopen time.
find_library(
  SPACEMIT_EP_LIB
  NAMES onnxruntime_ep_spacemit libonnxruntime_ep_spacemit.so
  PATHS ${SPACEMIT_EP_INSTALL_DIR}/lib
  NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
if(SPACEMIT_EP_LIB)
  target_link_libraries(custom_plugin PRIVATE ${SPACEMIT_EP_LIB})
else()
  # Direct fallback for cross-compilation.
  set(_ep_so "${SPACEMIT_EP_INSTALL_DIR}/lib/libonnxruntime_ep_spacemit.so")
  if(EXISTS "${_ep_so}")
    target_link_libraries(custom_plugin PRIVATE ${_ep_so})
  else()
    message(
      WARNING
        "libonnxruntime_ep_spacemit.so not found — plugin may fail to dlopen")
  endif()
endif()

# ── Hide internal symbols; export only the plugin entry points. ── OUTPUT_NAME
# + the default "lib" prefix produce libcustom_plugin.so.
set_target_properties(
  custom_plugin
  PROPERTIES C_VISIBILITY_PRESET hidden
             CXX_VISIBILITY_PRESET hidden
             VISIBILITY_INLINES_HIDDEN ON
             OUTPUT_NAME custom_plugin)

message(STATUS "Plugin target: custom_plugin -> libcustom_plugin.so")
