# SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
# Licensed under the MIT License.

# Independent graph executor, in-process module builder and per-op lowerings.
# The optional target exports the reverse allocation ABI used by JIT modules.
# Its parent adds this directory only when SPACEMIT_EP_BUILD_WITH_SPINE_MLIR is
# ON.

# --------------------------------------------------------------------------- #
# In-process MLIR: spine-mlir submodule + prebuilt LLVM/MLIR toolchain. All
# MLIR-specific setup (submodule, find_package, include dirs, link helper) is
# kept local to this directory so the top-level CMakeLists stays backend-
# agnostic.
if(SPACEMIT_EP_BUILD_WITH_SPINE_MLIR)
  if(NOT DEFINED SPINE_MLIR_ROOT)
    set(SPINE_MLIR_ROOT "${CMAKE_SOURCE_DIR}/thirdparty/spine-mlir")
  endif()
  if(NOT DEFINED SPINE_MLIR_EXTERNAL_BUILD
     AND NOT EXISTS "${SPINE_MLIR_ROOT}/CMakeLists.txt")
    message(
      FATAL_ERROR
        "MLIR support requires the spine-mlir submodule at SPINE_MLIR_ROOT")
  endif()
  if(NOT DEFINED SPINE_MLIR_LLVM_DIR)
    message(
      FATAL_ERROR
        "SPINE_MLIR_LLVM_DIR is required when SPACEMIT_EP_BUILD_WITH_SPINE_MLIR=ON. "
        "Point it at the prebuilt LLVM/MLIR toolchain directory, e.g.:\n"
        "  cmake -DSPACEMIT_EP_BUILD_WITH_SPINE_MLIR=ON "
        "-DSPINE_MLIR_LLVM_DIR=/path/to/llvm-pre-build/...-release-cross ..")
  endif()
  if(NOT DEFINED SPINE_MLIR_BUILD)
    set(SPINE_MLIR_BUILD "${CMAKE_BINARY_DIR}/thirdparty/spine-mlir")
  endif()
  if(NOT DEFINED SPINE_MLIR_EXTERNAL_BUILD)
    set(LLVM_INSTALL_PATH
        "${SPINE_MLIR_LLVM_DIR}"
        CACHE PATH "" FORCE)
    # The SpeIR static archives are linked into libonnxruntime_ep_spacemit.so at
    # build time and have no post-install consumer, so skip installing them. The
    # spine-mlir text tools still install into the top-level bin (their rules
    # live in the submodule); scripts/build.sh moves them to
    # tools/spine_mlir/bin after the install step.
    set(LLVM_INSTALL_TOOLCHAIN_ONLY
        ON
        CACHE BOOL "" FORCE)
    set(SPEIR_BUILD_TOOLS
        ON
        CACHE BOOL "" FORCE)
    set(SPEIR_BUILD_TOOL_GRAPH_OPT
        ON
        CACHE BOOL "" FORCE)
    set(SPEIR_BUILD_TOOL_OPT
        OFF
        CACHE BOOL "" FORCE)
    set(SPEIR_BUILD_RUNTIME
        OFF
        CACHE BOOL "" FORCE)
    set(SPEIR_BUILD_TESTING
        ON
        CACHE BOOL "" FORCE)
    set(SPEIR_BUILD_LIT_TESTS
        OFF
        CACHE BOOL "" FORCE)
    set(SPEIR_BUILD_UNITTESTS
        OFF
        CACHE BOOL "" FORCE)
    set(SPEIR_BUILD_NATIVE_ONLY_TESTS
        OFF
        CACHE BOOL "" FORCE)
    set(SPEIR_BUILD_EXPERIMENTAL
        OFF
        CACHE BOOL "" FORCE)
    add_subdirectory(${SPINE_MLIR_ROOT} ${SPINE_MLIR_BUILD})
  endif()
  set(LLVM_DIR
      "${SPINE_MLIR_LLVM_DIR}/lib/cmake/llvm"
      CACHE PATH "" FORCE)
  set(MLIR_DIR
      "${SPINE_MLIR_LLVM_DIR}/lib/cmake/mlir"
      CACHE PATH "" FORCE)
  find_package(MLIR REQUIRED CONFIG PATHS
               "${SPINE_MLIR_LLVM_DIR}/lib/cmake/mlir" NO_DEFAULT_PATH)
  message(
    STATUS "SpacemiT MLIR: found MLIR ${MLIR_PACKAGE_VERSION} at ${MLIR_DIR}")

  set(SPINE_MLIR_INCLUDE_DIRS
      ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS} ${SPINE_MLIR_ROOT}/include
      ${SPINE_MLIR_BUILD}/include)

  # find_package(MLIR) creates IMPORTED targets scoped to this directory.
  # Promote them to global so spine_link_mlir (called from src/CMakeLists.txt)
  # can resolve them at link time.
  foreach(
    _t
    MLIRFuncDialect
    MLIRLinalgDialect
    MLIRLinalgTransforms
    MLIRLinalgUtils
    MLIRTensorDialect
    MLIRArithDialect
    MLIRMathDialect
    MLIRDLTIDialect
    MLIRTilingInterface
    MLIRTensorTilingInterfaceImpl
    MLIRIR
    MLIRParser
    MLIRSupport)
    if(TARGET ${_t})
      set_target_properties(${_t} PROPERTIES IMPORTED_GLOBAL TRUE)
    endif()
  endforeach()
endif()

set(TARGET_NAME spine_mlir_impl)

file(GLOB __SPINE_MLIR_IMPL_SRCS__ CONFIGURE_DEPENDS "spine_*.cc")

list(REMOVE_ITEM __SPINE_MLIR_IMPL_SRCS__
     "${CMAKE_CURRENT_SOURCE_DIR}/spine_mlir_capability.cc")
spine_add_static_library(${TARGET_NAME} ${__SPINE_MLIR_IMPL_SRCS__})

target_include_directories(${TARGET_NAME} PRIVATE ${SPINE_KERNEL_SRC_DIR}/inc
                                                  ${SPINE_KERNEL_SRC_DIR}/src)

if(SPACEMIT_EP_BUILD_WITH_SPINE_MLIR)
  target_include_directories(${TARGET_NAME} PRIVATE ${SPINE_MLIR_INCLUDE_DIRS})
  target_include_directories(${TARGET_NAME} PUBLIC ${SPINE_MLIR_ROOT}/include
                                                   ${SPINE_MLIR_BUILD}/include)
  add_dependencies(${TARGET_NAME} mlir-headers)
  # Ship the matching MLIR entry ABI with the target headers used by the bundle
  # linker.
  set(_mlir_abi_dir "speir/Runtime/ABI")
  configure_file(
    "${SPINE_MLIR_ROOT}/include/${_mlir_abi_dir}/SpineMlir.h"
    "${SPINE_CCPKG_BUILD_DIR}/include/${_mlir_abi_dir}/SpineMlir.h" COPYONLY)
  install(
    FILES "${SPINE_MLIR_ROOT}/include/${_mlir_abi_dir}/SpineMlir.h"
    DESTINATION "ccpkg/include/${_mlir_abi_dir}"
    COMPONENT SpineCcpkg)
  target_link_libraries(${TARGET_NAME} PRIVATE spine_epc_export)
endif()
target_link_libraries(${TARGET_NAME} PRIVATE spine_framework
                                             spine_compiled_runtime spine_utils)

# Link MLIR static libs ONLY into the shared library that actually contains the
# MLIR backend (libonnxruntime_ep_spacemit.so). Samples/tests call only the EP's
# public C API and must NOT link MLIR directly — otherwise the executable and
# the SO each carry their own copy of MLIR's static registries. When the SO is
# dlopen'd, ELF symbol interposition dispatches the SO's MLIRContext calls to
# the executable's text segment, but the two registries are out of sync, causing
# qsort_r to crash on mixed dialect pointers inside
# MLIRContext::getLoadedDialects -> AsmState -> Operation::print.
#
# Defined here (next to the submodule setup) but called from src/CMakeLists.txt
# AFTER the spine_backend/spine_framework link group, so references to
# LinalgExtDialect (etc.) from spine_mlir_* are already in the undefined-symbol
# table when SpeIRMidend.a is scanned.
function(spine_link_mlir target_name)
  if(NOT SPACEMIT_EP_BUILD_WITH_SPINE_MLIR)
    return()
  endif()
  target_link_libraries(
    ${target_name}
    PRIVATE -Wl,--start-group
            SpeIRFrontend
            SpeIRMidend
            SpeIRCommon
            -Wl,--end-group
            MLIRFuncDialect
            MLIRLinalgDialect
            MLIRLinalgTransforms
            MLIRLinalgUtils
            MLIRTensorDialect
            MLIRArithDialect
            MLIRMathDialect
            MLIRDLTIDialect
            MLIRTilingInterface
            MLIRTensorTilingInterfaceImpl
            MLIRIR
            MLIRParser
            MLIRSupport)
endfunction()
