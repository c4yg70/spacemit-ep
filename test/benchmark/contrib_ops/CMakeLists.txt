# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

# Whole-operator contrib benchmarks. They link the shipped spacemit_core (which
# carries the operators and the Spert runtime objects) so the measurement covers
# the same artifact the JIT'd region calls, and they use the runtime's own
# Stream/Context rather than a private copy of it.
set(CONTRIB_PERF_TEST spacemit_contrib_perf_test)

add_executable(${CONTRIB_PERF_TEST} yolo_decode_benchmark.cc)
spine_configure_target(${CONTRIB_PERF_TEST})
target_include_directories(
  ${CONTRIB_PERF_TEST} PRIVATE ${PROJECT_SOURCE_DIR}/src/contrib_ops
                               ${PROJECT_SOURCE_DIR}/src ${SPERT_INCLUDE_DIR})
target_compile_features(${CONTRIB_PERF_TEST} PRIVATE cxx_std_17)
target_link_libraries(${CONTRIB_PERF_TEST} PRIVATE ${SPINE_RUNTIME_TARGET}
                                                   benchmark)

set(ATTENTION_PERF_TEST spacemit_contrib_attention_perf_test)
add_executable(${ATTENTION_PERF_TEST} attention_benchmark.cc)
spine_configure_target(${ATTENTION_PERF_TEST})
target_include_directories(
  ${ATTENTION_PERF_TEST} PRIVATE ${PROJECT_SOURCE_DIR}/src ${SPERT_INCLUDE_DIR})
target_compile_features(${ATTENTION_PERF_TEST} PRIVATE cxx_std_17)
target_link_libraries(${ATTENTION_PERF_TEST} PRIVATE ${SPINE_RUNTIME_TARGET}
                                                     benchmark)

set(ROTARY_EMBEDDING_PERF_TEST spacemit_contrib_rotary_embedding_perf_test)
add_executable(${ROTARY_EMBEDDING_PERF_TEST} rotary_embedding_benchmark.cc)
spine_configure_target(${ROTARY_EMBEDDING_PERF_TEST})
target_include_directories(
  ${ROTARY_EMBEDDING_PERF_TEST} PRIVATE ${PROJECT_SOURCE_DIR}/src
                                        ${SPERT_INCLUDE_DIR})
target_compile_features(${ROTARY_EMBEDDING_PERF_TEST} PRIVATE cxx_std_17)
target_link_libraries(${ROTARY_EMBEDDING_PERF_TEST}
                      PRIVATE ${SPINE_RUNTIME_TARGET} benchmark)
