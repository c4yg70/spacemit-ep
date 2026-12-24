include(${CMAKE_CURRENT_LIST_DIR}/spacemit_core_extern.cmake)

# JSON is private to the EPC format implementation, never a core dependency.
set(JSON_BuildTests
    OFF
    CACHE BOOL "" FORCE)
set(JSON_Install
    OFF
    CACHE BOOL "" FORCE)
FetchContent_Declare(
  nlohmann_json
  URL ${DEP_URL_json}
  URL_HASH SHA1=${DEP_SHA1_json}
  INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT})
onnxruntime_fetchcontent_makeavailable(nlohmann_json)

# --------------------------------------------------------------------------- #
FetchContent_Declare(
  date
  URL ${DEP_URL_date}
  URL_HASH SHA1=${DEP_SHA1_date}
  INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT} FIND_PACKAGE_ARGS
  3...<4 NAMES date)
onnxruntime_fetchcontent_makeavailable(date)
set(DATE_SOURCE_DIR ${date_SOURCE_DIR})

# --------------------------------------------------------------------------- #
set(BUILD_TESTING
    OFF
    CACHE BOOL "" FORCE)
set(ABSL_PROPAGATE_CXX_STD ON)
# SafeInt is header-only here; its upstream CMakeLists.txt unconditionally
# enables CTest and registers unbuilt SafeIntTest_* targets.
FetchContent_Declare(
  safeint
  URL ${DEP_URL_safeint}
  URL_HASH SHA1=${DEP_SHA1_safeint}
  SOURCE_SUBDIR _spacemit_header_only INACTIVITY_TIMEOUT
  ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT})
onnxruntime_fetchcontent_makeavailable(safeint)
FetchContent_GetProperties(safeint)
add_library(safeint_interface INTERFACE)
target_include_directories(safeint_interface INTERFACE ${safeint_SOURCE_DIR})
set(SAFEINT_SOURCE_DIR ${safeint_SOURCE_DIR})

# --------------------------------------------------------------------------- #
FetchContent_Declare(
  abseil_cpp
  URL ${DEP_URL_abseil_cpp}
  URL_HASH SHA1=${DEP_SHA1_abseil_cpp}
  INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT})
onnxruntime_fetchcontent_makeavailable(abseil_cpp)
FetchContent_GetProperties(abseil_cpp)
set(ABSEIL_SOURCE_DIR ${abseil_cpp_SOURCE_DIR})
set(ABSEIL_LIBS absl::inlined_vector absl::flat_hash_set absl::flags_parse
                absl::statusor)

# --------------------------------------------------------------------------- #
FetchContent_Declare(
  mp11
  URL ${DEP_URL_mp11}
  URL_HASH SHA1=${DEP_SHA1_mp11}
  INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT})
onnxruntime_fetchcontent_makeavailable(mp11)
set(MP11_SOURCE_DIR ${mp11_SOURCE_DIR})

# --------------------------------------------------------------------------- #
FetchContent_Declare(
  GSL
  URL ${DEP_URL_microsoft_gsl}
  URL_HASH SHA1=${DEP_SHA1_microsoft_gsl}
  INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT} FIND_PACKAGE_ARGS 4.0
  NAMES Microsoft.GSL)
onnxruntime_fetchcontent_makeavailable(GSL)
set(GSL_TARGET "Microsoft.GSL::GSL")
set(GSL_INCLUDE_DIR
    "$<TARGET_PROPERTY:${GSL_TARGET},INTERFACE_INCLUDE_DIRECTORIES>")

# --------------------------------------------------------------------------- #
if(SPACEMIT_EP_BUILD_TESTS)
  set(INSTALL_GTEST
      OFF
      CACHE BOOL "" FORCE)
  FetchContent_Declare(
    googletest
    URL ${DEP_URL_googletest}
    URL_HASH SHA1=${DEP_SHA1_googletest}
    INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT} FIND_PACKAGE_ARGS
    NAMES GTest)
  onnxruntime_fetchcontent_makeavailable(googletest)
  set(GTest_INCLUDE_DIR ${googletest_SOURCE_DIR}/googletest/include)
  set(GTest_SOURCE_DIR ${googletest_SOURCE_DIR})
endif()

# --------------------------------------------------------------------------- #
if(SPACEMIT_EP_BUILD_BENCHMARKS)
  set(BENCHMARK_ENABLE_TESTING
      OFF
      CACHE BOOL "Disable benchmark testing as we don't need it.")

  # We will not need to install benchmark since we link it statically.
  set(BENCHMARK_ENABLE_INSTALL
      OFF
      CACHE BOOL
            "Disable benchmark install to avoid overwriting vendor install.")

  FetchContent_Declare(
    google_benchmark
    URL ${DEP_URL_google_benchmark}
    URL_HASH SHA1=${DEP_SHA1_google_benchmark}
    INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT} FIND_PACKAGE_ARGS
    NAMES benchmark)
  onnxruntime_fetchcontent_makeavailable(google_benchmark)
  set(GBench_INCLUDE_DIR ${google_benchmark_SOURCE_DIR}/include)
  set(GBench_SOURCE_DIR ${google_benchmark_SOURCE_DIR})
endif()

# --------------------------------------------------------------------------- #
# CINN compiler dependencies: real glog + isl (glog is CMake-based; isl ships an
# autotools build and keeps the deprecated C++ bindings at isl/cpp.h, which is
# why the 0.25 release is pinned rather than a newer one). glog 0.6.0 declares
# cmake_minimum_required(VERSION 3.5); allow that floor under the newer CMake
# this project requires.
set(CMAKE_POLICY_VERSION_MINIMUM
    3.5
    CACHE STRING "" FORCE)
set(BUILD_TESTING
    OFF
    CACHE BOOL "" FORCE)
set(WITH_GFLAGS
    OFF
    CACHE BOOL "" FORCE)
FetchContent_Declare(
  glog
  URL ${DEP_URL_glog}
  URL_HASH SHA1=${DEP_SHA1_glog}
  INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT})
onnxruntime_fetchcontent_makeavailable(glog)
set(GLOG_LIB glog::glog)

include(ExternalProject)
# ISL uses Autotools even when the parent project uses Ninja.
find_program(ISL_MAKE_EXECUTABLE NAMES gmake make REQUIRED)
set(ISL_INSTALL_DIR ${CMAKE_BINARY_DIR}/thirdparty/isl)
# Autotools does not consume CMake's compiler launchers. Only prepend the
# optional executable for ISL, keeping toolchain discovery on the real CC.
set(_isl_launcher "")
if(ISL_COMPILER_LAUNCHER)
  set(_isl_launcher "${ISL_COMPILER_LAUNCHER} ")
endif()
set(ISL_CONFIGURE_ENV
    "CC=${_isl_launcher}${CMAKE_C_COMPILER}"
    "CXX=${_isl_launcher}${CMAKE_CXX_COMPILER}" AR=${CMAKE_AR}
    RANLIB=${CMAKE_RANLIB} CFLAGS=-fPIC CXXFLAGS=-fPIC)
unset(_isl_launcher)
set(ISL_CONFIGURE_HOST_ARGS)
if(CMAKE_CROSSCOMPILING)
  execute_process(
    COMMAND "${CMAKE_C_COMPILER}" -dumpmachine
    OUTPUT_VARIABLE ISL_HOST_TRIPLET
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE ISL_HOST_TRIPLET_RESULT)
  if(NOT ISL_HOST_TRIPLET_RESULT EQUAL 0 OR NOT ISL_HOST_TRIPLET)
    message(
      FATAL_ERROR
        "Unable to determine the ISL host triplet from ${CMAKE_C_COMPILER}")
  endif()
  list(APPEND ISL_CONFIGURE_HOST_ARGS --host=${ISL_HOST_TRIPLET})
endif()
ExternalProject_Add(
  isl
  URL ${DEP_URL_isl}
  URL_HASH SHA1=${DEP_SHA1_isl}
  INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT}
  CONFIGURE_COMMAND
    ${CMAKE_COMMAND} -E env ${ISL_CONFIGURE_ENV} <SOURCE_DIR>/configure
    ${ISL_CONFIGURE_HOST_ARGS} --prefix=${ISL_INSTALL_DIR} --enable-shared=no
    --enable-static=yes --with-pic --with-int=imath
    --disable-dependency-tracking
  BUILD_COMMAND ${ISL_MAKE_EXECUTABLE} BUILD_JOB_SERVER_AWARE TRUE
  INSTALL_COMMAND ${ISL_MAKE_EXECUTABLE} install INSTALL_BYPRODUCTS
                  ${ISL_INSTALL_DIR}/lib/libisl.a)
set(ISL_INCLUDE_DIR ${ISL_INSTALL_DIR}/include)
set(ISL_LIB ${ISL_INSTALL_DIR}/lib/libisl.a)

# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# ONNX + protobuf.
#
# These used to come from ONNX Runtime's build tree
# (ONNXRUNTIME_INSTALL_DIR/third_party/...). That directory only exists in an
# ORT source build, so a plugin EP installed against a packaged ORT could not
# resolve them, and it made the EP depend on how ORT chooses to build its own
# dependencies. The EP now fetches and builds both itself, pinned to the
# versions ORT 1.31.1 uses so the protobuf schemas agree.
set(ONNX_BUILD_TESTS
    OFF
    CACHE BOOL "" FORCE)
set(ONNX_BUILD_PYTHON
    OFF
    CACHE BOOL "" FORCE)
set(ONNX_ML
    ON
    CACHE BOOL "" FORCE)
set(ONNX_USE_PROTOBUF_SHARED_LIBS
    OFF
    CACHE BOOL "" FORCE)
set(protobuf_BUILD_TESTS
    OFF
    CACHE BOOL "" FORCE)
if(CMAKE_CROSSCOMPILING)
  set(protobuf_BUILD_PROTOC_BINARIES
      OFF
      CACHE BOOL "" FORCE)
else()
  set(protobuf_BUILD_PROTOC_BINARIES
      ON
      CACHE BOOL "" FORCE)
endif()

FetchContent_Declare(
  protobuf
  URL ${DEP_URL_protobuf}
  URL_HASH SHA1=${DEP_SHA1_protobuf}
  INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT})
onnxruntime_fetchcontent_makeavailable(protobuf)

set(PROTOBUF_INCLUDE_DIR ${protobuf_SOURCE_DIR}/src)
set(PROTOBUF_LIB protobuf::libprotobuf-lite)

# When cross-compiling, protoc must be a host binary: the target arch cannot
# execute during the build. Use the official linux-x64 release pinned to the
# same protobuf version so the generated C++ matches the protobuf runtime the EP
# links against.
if(CMAKE_CROSSCOMPILING)
  FetchContent_Declare(
    protoc_binary
    URL ${DEP_URL_protoc_linux_x64}
    URL_HASH SHA1=${DEP_SHA1_protoc_linux_x64}
    INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT})
  onnxruntime_fetchcontent_makeavailable(protoc_binary)
  if(protoc_binary_SOURCE_DIR)
    set(ONNX_CUSTOM_PROTOC_EXECUTABLE
        ${protoc_binary_SOURCE_DIR}/bin/protoc
        CACHE FILEPATH "" FORCE)
  endif()
endif()

FetchContent_Declare(
  onnx
  URL ${DEP_URL_onnx}
  URL_HASH SHA1=${DEP_SHA1_onnx}
  INACTIVITY_TIMEOUT ${DEP_DOWNLOAD_INACTIVITY_TIMEOUT})
onnxruntime_fetchcontent_makeavailable(onnx)

set(ONNX_SOURCE_INCLUDE_DIRS ${onnx_SOURCE_DIR} ${onnx_BINARY_DIR})
