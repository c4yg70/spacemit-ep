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
  add_library(onnxruntime_custom_op_demo SHARED onnxruntime_custom_op_demo.cc)
  target_include_directories(onnxruntime_custom_op_demo
                             PRIVATE ${ONNXRUNTIME_PUBLIC_INCLUDE_DIRS})
else()
  add_executable(onnxruntime_ep_demo samples/onnxruntime_ep_demo.cc)
  add_library(onnxruntime_custom_op_demo SHARED
              samples/onnxruntime_custom_op_demo.cc)
  target_link_directories(onnxruntime_ep_demo PRIVATE
                          ${CMAKE_CURRENT_LIST_DIR}/lib)
  target_include_directories(onnxruntime_custom_op_demo
                             PRIVATE ${CMAKE_CURRENT_LIST_DIR}/include)
endif()

find_package(Threads REQUIRED)
target_include_directories(onnxruntime_ep_demo
                           PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(onnxruntime_ep_demo PRIVATE onnxruntime Threads::Threads)
target_link_libraries(onnxruntime_custom_op_demo PRIVATE Threads::Threads)
set_target_properties(
  onnxruntime_custom_op_demo PROPERTIES CXX_VISIBILITY_PRESET hidden
                                        VISIBILITY_INLINES_HIDDEN ON)

install(
  TARGETS onnxruntime_ep_demo onnxruntime_custom_op_demo
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  FRAMEWORK DESTINATION ${CMAKE_INSTALL_BINDIR})
