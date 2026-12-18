# Dependencies shared by the full EP and the standalone core build.
include(${CMAKE_CURRENT_LIST_DIR}/spacemit_dependencies.cmake)

# DLPack is a public header dependency in both the SDK and the compiler kit.
FetchContent_Declare(
  dlpack
  URL ${DEP_URL_dlpack}
  URL_HASH SHA1=${DEP_SHA1_dlpack})
onnxruntime_fetchcontent_makeavailable(dlpack)
set(DLPACK_INCLUDE_DIR ${dlpack_SOURCE_DIR}/include)
set(SPINE_DLPACK_FILES ${DLPACK_INCLUDE_DIR}/dlpack/dlpack.h
                       ${dlpack_SOURCE_DIR}/LICENSE)

# Use the same FetchContent name as standalone spine-kernel so both builds share
# one definition of the public scalar and packed tensor types.
FetchContent_Declare(
  spine-tensor-types
  URL ${DEP_URL_spine_tensor_types}
  URL_HASH SHA1=${DEP_SHA1_spine_tensor_types}
  EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(spine-tensor-types)
set(SPINE_TENSOR_TYPES_INCLUDE_DIR "${spine-tensor-types_SOURCE_DIR}/include")
list(APPEND SPACEMIT_PUBLIC_INCLUDE_DIRS "${SPINE_TENSOR_TYPES_INCLUDE_DIR}")
file(GLOB SPINE_TENSOR_TYPES_HEADERS CONFIGURE_DEPENDS
     "${SPINE_TENSOR_TYPES_INCLUDE_DIR}/*.hpp")

# --------------------------------------------------------------------------- #
FetchContent_Declare(
  fmt
  URL ${DEP_URL_fmt}
  URL_HASH SHA1=${DEP_SHA1_fmt})
onnxruntime_fetchcontent_makeavailable(fmt)
set(FMT_INCLUDE_DIR ${fmt_SOURCE_DIR}/include)

# --------------------------------------------------------------------------- #
# Third-party sources are vendored as git submodules under thirdparty/.
set(SPACEMIT_THIRDPARTY_DIR ${SPACEMIT_EP_ROOT_DIR}/thirdparty)

if(NOT SPINE_RUNTIME_SOURCE_DIR)
  set(SPINE_RUNTIME_SOURCE_DIR "${SPACEMIT_THIRDPARTY_DIR}/spine-runtime")
endif()
cmake_path(ABSOLUTE_PATH SPINE_RUNTIME_SOURCE_DIR BASE_DIRECTORY
           "${SPACEMIT_EP_ROOT_DIR}" NORMALIZE)

# --------------------------------------------------------------------------- #
set(SPERT_BUILD_SAMPLES
    OFF
    CACHE BOOL "" FORCE)
set(SPERT_BUILD_TESTS
    OFF
    CACHE BOOL "" FORCE)
set(SPERT_ENABLE_TRACE
    ON
    CACHE BOOL "" FORCE)
find_package(Threads REQUIRED)
FetchContent_Declare(spine-runtime SOURCE_DIR "${SPINE_RUNTIME_SOURCE_DIR}"
                                   EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(spine-runtime)
FetchContent_GetProperties(spine-runtime SOURCE_DIR SPINE_RUNTIME_SOURCE_DIR)
FetchContent_GetProperties(mimalloc SOURCE_DIR SPERT_MIMALLOC_SOURCE_DIR)

# Make sure submodules have been checked out before configuring.
set(_required_spine_sources
    "${SPACEMIT_THIRDPARTY_DIR}/spine-kernel" "${SPINE_RUNTIME_SOURCE_DIR}"
    "${SPINE_RUNTIME_SOURCE_DIR}/thirdparty/spine-tcm")
foreach(_source IN LISTS _required_spine_sources)
  if(NOT _source OR NOT EXISTS "${_source}/CMakeLists.txt")
    message(
      FATAL_ERROR
        "${_source} is empty. "
        "Initialize submodules first: git submodule update --init --recursive")
  endif()
endforeach()
unset(_source)
unset(_required_spine_sources)

set(SPINE_RUNTIME_TARGET spacemit_core)
set(SPERT_INCLUDE_DIR "${SPINE_RUNTIME_SOURCE_DIR}/include")

# --------------------------------------------------------------------------- #
set(SPINE_KERNEL_BUILD_BENCHMARKS
    OFF
    CACHE BOOL "" FORCE)
set(SPINE_KERNEL_BUILD_UTEST
    OFF
    CACHE BOOL "" FORCE)
set(SPINE_KERNEL_BUILD_SHARED_LIB
    OFF
    CACHE BOOL "" FORCE)
if(NOT DEFINED SPINE_KERNEL_SRC_DIR)
  FetchContent_Declare(spine-kernel SOURCE_DIR
                                    ${SPACEMIT_THIRDPARTY_DIR}/spine-kernel)
  onnxruntime_fetchcontent_makeavailable(spine-kernel)
  set(SPINE_KERNEL_TARGET spekernel)
  set(SPINE_KERNEL_SRC_DIR ${spine-kernel_SOURCE_DIR})
else()
  message(STATUS "use existed spine kernel ${SPINE_KERNEL_SRC_DIR}.")
  add_subdirectory(${SPINE_KERNEL_SRC_DIR}
                   ${CMAKE_CURRENT_BINARY_DIR}/spine_kernel)
  set(SPINE_KERNEL_TARGET spekernel)
endif()
