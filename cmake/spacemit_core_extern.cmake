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
set(MI_OVERRIDE
    OFF
    CACHE BOOL "" FORCE)
set(MI_BUILD_TESTS
    OFF
    CACHE BOOL "" FORCE)
set(MI_DEBUG_FULL
    OFF
    CACHE BOOL "" FORCE)
set(MI_BUILD_SHARED
    OFF
    CACHE BOOL "" FORCE)
# libonnxruntime_ep_spacemit.so is loaded as an onnxruntime shared provider via
# dlopen (RTLD_NOW). mimalloc's default static build uses
# -ftls-model=initial-exec, which sets DF_STATIC_TLS and forces the loader to
# reserve the whole TLS block (dominated by glog's 30KB thread_msg_data) in the
# static TLS area at dlopen time, failing with "cannot allocate memory in static
# TLS block". Use local-dynamic TLS so the EP can be dlopen'd like any other
# shared provider.
set(MI_LOCAL_DYNAMIC_TLS
    ON
    CACHE BOOL "" FORCE)

FetchContent_Declare(
  mimalloc
  URL ${DEP_URL_mimalloc}
  URL_HASH SHA1=${DEP_SHA1_mimalloc}
  FIND_PACKAGE_ARGS NAMES mimalloc)
onnxruntime_fetchcontent_makeavailable(mimalloc)
set(MIMALLOC_INCLUDE_DIR ${mimalloc_SOURCE_DIR}/include)
set(MIMALLOC_LIB mimalloc-static)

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
FetchContent_GetProperties(spine-arch-info
                           SOURCE_DIR SPINE_ARCH_INFO_SOURCE_DIR)

# Make sure submodules have been checked out before configuring.
set(_required_spine_sources
    "${SPACEMIT_THIRDPARTY_DIR}/spine-kernel" "${SPINE_RUNTIME_SOURCE_DIR}"
    "${SPINE_ARCH_INFO_SOURCE_DIR}"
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

set(SPINE_ARCH_INCLUDE_DIR "${SPINE_ARCH_INFO_SOURCE_DIR}/inc")
set(SPINE_ARCH_LIB spine_arch_info)
# Spert currently exposes a shared target only. Reuse its configured sources and
# build properties as PIC objects in our single runtime/kernel/operator DSO. No
# EP or JIT target links the upstream shared target, avoiding two runtimes.
add_library(spacemit_spert_objects OBJECT $<TARGET_PROPERTY:spert,SOURCES>)
foreach(_property INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS)
  set_property(TARGET spacemit_spert_objects
               PROPERTY ${_property} "$<TARGET_PROPERTY:spert,${_property}>")
endforeach()
target_compile_features(spacemit_spert_objects PRIVATE cxx_std_17)
set_target_properties(spacemit_spert_objects
                      PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(spacemit_spert_objects
                      PRIVATE $<TARGET_PROPERTY:spert,LINK_LIBRARIES>)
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
