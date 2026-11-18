# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

add_subdirectory(contrib_ops)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  add_subdirectory(spine_kernel_ext)
else()
  message(STATUS "Skipping spine_kernel_ext RVV benchmarks: RVV is unavailable")
endif()
# default_legacy/ and tile_compiler/ retain old executor latency sources only.

set(TARGET_MICRO_BENCH_NAME spacemit_ep_micro_bench_test)

file(GLOB __SPACEMIT_EP_MICRO_BENCH_SRCS__ CONFIGURE_DEPENDS "micro_bench*.cc"
     "bench_main.cc")

spine_add_executable(${TARGET_MICRO_BENCH_NAME}
                     ${__SPACEMIT_EP_MICRO_BENCH_SRCS__})

target_compile_definitions(${TARGET_MICRO_BENCH_NAME}
                           PRIVATE SPINE_BENCHMARK_TEST)

target_include_directories(${TARGET_MICRO_BENCH_NAME}
                           PRIVATE ${CMAKE_CURRENT_LIST_DIR})

target_link_libraries(
  ${TARGET_MICRO_BENCH_NAME}
  PRIVATE -Wl,--start-group
          spine_framework
          ${SPINE_RUNTIME_TARGET}
          spine_utils
          -Wl,--end-group
          ${SPINE_KERNEL_TARGET}
          benchmark
          ${ONNX_LIB}
          ${ONNXRUNTIME_LIB}
          ${MIMALLOC_LIB}
          ${ABSEIL_LIBS})

install(
  TARGETS ${TARGET_MICRO_BENCH_NAME}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  FRAMEWORK DESTINATION ${CMAKE_INSTALL_BINDIR})
