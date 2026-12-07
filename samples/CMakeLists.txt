cmake_minimum_required(VERSION 3.13)

include(CheckCXXCompilerFlag)

project(spacemit_ort_samples)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_BUILD_TYPE STREQUAL "Release" AND CMAKE_CXX_COMPILER_ID MATCHES
                                           "GNU|Clang")
  add_compile_options("-ffile-prefix-map=${CMAKE_SOURCE_DIR}/=")
endif()

if(DEFINED ONNXRUNTIME_PUBLIC_INCLUDE_DIRS)
  # The EPC bundle runner is the one sample that links NO onnxruntime: it needs
  # the runtime library and the core library and nothing else, which is the
  # property the sample exists to demonstrate.
  add_executable(epc_model_runner epc_model_runner.cc)
  spine_configure_target(epc_model_runner)
  target_include_directories(epc_model_runner
                             PRIVATE ${CMAKE_SOURCE_DIR}/include)
  target_compile_features(epc_model_runner PRIVATE cxx_std_17)
  # The core library is linked explicitly because the sample allocates its
  # buffers through ::spacemit::core::Alloc -- the same entry point the runtime
  # uses -- rather than passing std::vector storage, which the descriptor's
  # alignment requirement would (correctly) reject. The runtime DSO's own
  # dependency on it is not enough for a direct reference.
  target_link_libraries(
    epc_model_runner PRIVATE spine_epc_runtime ${SPINE_RUNTIME_TARGET}
                             ${CMAKE_DL_LIBS})
  install(
    TARGETS epc_model_runner
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    FRAMEWORK DESTINATION ${CMAKE_INSTALL_BINDIR})
  add_executable(onnxruntime_ep_demo onnxruntime_ep_demo.cc)
  spine_configure_target(onnxruntime_ep_demo)
  target_include_directories(onnxruntime_ep_demo
                             PRIVATE ${CMAKE_SOURCE_DIR}/include)
  add_library(onnxruntime_custom_op_demo SHARED onnxruntime_custom_op_demo.cc)
  target_include_directories(onnxruntime_custom_op_demo
                             PRIVATE ${ONNXRUNTIME_PUBLIC_INCLUDE_DIRS})
else()
  # Standalone build from an installed SDK or release package: cmake -S
  # <sdk_root>/samples -B build
  get_filename_component(SPACEMIT_SDK_ROOT "${CMAKE_CURRENT_LIST_DIR}/.."
                         ABSOLUTE)
  set(_sdk_include_dirs
      "${SPACEMIT_SDK_ROOT}/include/spacemit_ep"
      "${SPACEMIT_SDK_ROOT}/include/onnxruntime" "${SPACEMIT_SDK_ROOT}/include")
  find_package(Threads REQUIRED)
  if(EXISTS "${SPACEMIT_SDK_ROOT}/include/spacemit_ep/spacemit_epc.h"
     AND EXISTS "${SPACEMIT_SDK_ROOT}/lib/libspacemit_epc_runtime.so")
    add_executable(epc_model_runner epc_model_runner.cc)
    target_include_directories(epc_model_runner PRIVATE ${_sdk_include_dirs})
    target_link_directories(epc_model_runner PRIVATE "${SPACEMIT_SDK_ROOT}/lib")
    target_link_libraries(
      epc_model_runner PRIVATE spacemit_epc_runtime spacemit_core
                               Threads::Threads ${CMAKE_DL_LIBS})
  endif()
  if(EXISTS "${SPACEMIT_SDK_ROOT}/include/onnxruntime/onnxruntime_c_api.h"
     OR EXISTS "${SPACEMIT_SDK_ROOT}/include/onnxruntime_c_api.h")
    add_executable(onnxruntime_ep_demo onnxruntime_ep_demo.cc)
    add_library(onnxruntime_custom_op_demo SHARED onnxruntime_custom_op_demo.cc)
    target_include_directories(onnxruntime_ep_demo PRIVATE ${_sdk_include_dirs})
    target_link_directories(onnxruntime_ep_demo PRIVATE
                            "${SPACEMIT_SDK_ROOT}/lib")
    target_include_directories(onnxruntime_custom_op_demo
                               PRIVATE ${_sdk_include_dirs})
    target_link_libraries(onnxruntime_ep_demo PRIVATE onnxruntime
                                                      Threads::Threads)
    target_link_libraries(onnxruntime_custom_op_demo PRIVATE Threads::Threads)
    set_target_properties(
      onnxruntime_custom_op_demo PROPERTIES CXX_VISIBILITY_PRESET hidden
                                            VISIBILITY_INLINES_HIDDEN ON)
  endif()
endif()

if(DEFINED ONNXRUNTIME_PUBLIC_INCLUDE_DIRS)
  find_package(Threads REQUIRED)
  target_link_libraries(onnxruntime_ep_demo PRIVATE onnxruntime
                                                    Threads::Threads)
  target_link_libraries(onnxruntime_custom_op_demo PRIVATE Threads::Threads)
  set_target_properties(
    onnxruntime_custom_op_demo PROPERTIES CXX_VISIBILITY_PRESET hidden
                                          VISIBILITY_INLINES_HIDDEN ON)
  # Install only the runnable demo binary; keep the sample custom-op DSO out of
  # production lib/.
  install(
    TARGETS onnxruntime_ep_demo
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    FRAMEWORK DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
