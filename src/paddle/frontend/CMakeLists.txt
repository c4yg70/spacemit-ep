# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Keep ONNX admission independent of PIR lowering and the execution engines.
spine_add_static_library(paddle_op_utils op_utils.cc)
target_link_libraries(paddle_op_utils PUBLIC spine_framework)

set(PADDLE_FRONTEND_TARGET paddle_frontend)

spine_add_static_library(${PADDLE_FRONTEND_TARGET} spine_graph_importer.cc
                         frontend_optimize.cc
                         passes_frontend_common.cc
                         passes_infer_shape.cc)

target_include_directories(${PADDLE_FRONTEND_TARGET} PUBLIC ${PADDLE_INC}
                                                            ${PADDLE_SRC_INC})
target_compile_definitions(${PADDLE_FRONTEND_TARGET} PUBLIC PADDLE_WITH_GLOG
                                                            IR_LIBRARY)
target_compile_features(${PADDLE_FRONTEND_TARGET} PRIVATE cxx_std_17)
target_compile_options(${PADDLE_FRONTEND_TARGET} PRIVATE -fpermissive)

target_link_libraries(
  ${PADDLE_FRONTEND_TARGET} PUBLIC paddle_cinn paddle_operator_dialect paddle_pir_core
                                   phi_meta ${GLOG_LIB} spine_framework
                            PRIVATE paddle_op_utils)
