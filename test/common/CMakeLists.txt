# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

spine_add_static_library(spacemit_ep_test_common spine_graph_test_builder.cc
                         spine_model_test_builder.cc)
target_include_directories(
  spacemit_ep_test_common PUBLIC ${CMAKE_CURRENT_LIST_DIR}
                                 ${CMAKE_CURRENT_LIST_DIR}/..)
target_link_libraries(spacemit_ep_test_common PRIVATE spine_framework
                                                      onnxruntime)
