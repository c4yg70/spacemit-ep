cmake_minimum_required(VERSION 3.20)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(spacemit_onnx_test_runner LANGUAGES CXX)
  include(GNUInstallDirs)
  find_package(ONNX REQUIRED CONFIG)
  add_library(onnx_proto ALIAS ONNX::onnx_proto)
  find_path(
    ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
    PATHS "${ONNXRUNTIME_INSTALL_DIR}/include"
          "${ONNXRUNTIME_INSTALL_DIR}/include/onnxruntime"
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
  find_library(
    ONNXRUNTIME_LIBRARY onnxruntime
    PATHS "${ONNXRUNTIME_INSTALL_DIR}/lib" "${ONNXRUNTIME_INSTALL_DIR}/lib64"
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
  add_library(onnxruntime UNKNOWN IMPORTED)
  set_target_properties(
    onnxruntime
    PROPERTIES IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}"
               INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}")
endif()

add_library(model_test_tensors STATIC ../utils/tensor.cc
                                      ../utils/onnx_tensor.cc)
target_compile_features(model_test_tensors PUBLIC cxx_std_17)
target_include_directories(model_test_tensors PUBLIC ../utils)
target_link_libraries(model_test_tensors PUBLIC onnxruntime)

find_package(Threads REQUIRED)
add_executable(onnx_test_runner runner.cc tensor_io.cc)
target_compile_features(onnx_test_runner PRIVATE cxx_std_17)
target_link_libraries(onnx_test_runner PRIVATE model_test_tensors onnx_proto
                                               Threads::Threads)
set_property(TARGET onnx_test_runner PROPERTY INSTALL_RPATH "$ORIGIN/../lib")
install(TARGETS onnx_test_runner RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES ../../doc/tools/onnx_test_runner/README.md
              create_onnx_test_runner_cases.py
        DESTINATION tools/onnx_test_runner)
