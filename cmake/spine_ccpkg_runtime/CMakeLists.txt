# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

# Private device-runtime project for the compiler kit. The main project always
# builds CINN, the EP and EPC; this cross-build must not look up target ORT/ONNX
# or recursively build a compiler just to produce its runtime library.
cmake_minimum_required(VERSION 3.30)
project(spine_ccpkg_runtime LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_TLS_VERIFY OFF)
set(FETCHCONTENT_QUIET ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE
      Release
      CACHE STRING "Build type" FORCE)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_COMPILER_IS_GNUCXX)
  add_compile_options(-Wno-unused-function -Wno-unused-parameter
                      -Wno-pointer-arith -Wno-narrowing -fomit-frame-pointer)
elseif(MSVC)
  add_compile_options(/wd4100 /wd4505)
endif()

option(SPACEMIT_EP_KERNEL_DEBUG_PROFILE "build kernel debug profile" ON)
option(SPACEMIT_EP_KERNEL_DEBUG_PROFILE_DETAIL
       "build kernel debug profile with more details" OFF)
option(SPACEMIT_EP_BUILD_WITH_MEMORY_OPT "build with memory optimization" ON)
option(SPACEMIT_BUILD_OHOS
       "OpenHarmony (musl) build: enable OHOS link flags and riscv64_ohos kit"
       OFF)

get_filename_component(SPACEMIT_EP_ROOT_DIR "${CMAKE_CURRENT_LIST_DIR}/../.."
                       ABSOLUTE)
include(GNUInstallDirs)
file(READ "${SPACEMIT_EP_ROOT_DIR}/VERSION_NUMBER" SPACEMIT_EP_VERSION)
string(STRIP "${SPACEMIT_EP_VERSION}" SPACEMIT_EP_VERSION)
string(REGEX MATCH "^[0-9]+" SPACEMIT_EP_SOVERSION "${SPACEMIT_EP_VERSION}")
set(SPACEMIT_PUBLIC_INCLUDE_DIRS
    ${CMAKE_CURRENT_BINARY_DIR}/include ${SPACEMIT_EP_ROOT_DIR}/include
    ${SPACEMIT_EP_ROOT_DIR}/src)
set(SPINE_CCPKG_BUILD_DIR "${CMAKE_BINARY_DIR}/ccpkg")
include(${SPACEMIT_EP_ROOT_DIR}/cmake/spacemit_targets.cmake)
include(${SPACEMIT_EP_ROOT_DIR}/cmake/spacemit_core_extern.cmake)
list(APPEND SPACEMIT_PUBLIC_INCLUDE_DIRS ${SPINE_KERNEL_SRC_DIR}/inc)
add_subdirectory(${SPACEMIT_EP_ROOT_DIR}/src/core core)
add_subdirectory(${SPACEMIT_EP_ROOT_DIR}/src/spine_kernel_ext spine_kernel_ext)
include(${SPACEMIT_EP_ROOT_DIR}/cmake/spine_ccpkg.cmake)
spine_install_core_headers()
