# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

add_executable(spacemit_ep_test_contrib_ops shared_workspace_test.cc)
target_include_directories(
  spacemit_ep_test_contrib_ops PRIVATE ${PROJECT_SOURCE_DIR}/include
                                       ${PROJECT_SOURCE_DIR}/src)
target_compile_features(spacemit_ep_test_contrib_ops PRIVATE cxx_std_17)
target_link_libraries(spacemit_ep_test_contrib_ops PRIVATE spacemit_core
                                                           GTest::gtest_main)
add_test(NAME contrib_ops.fast COMMAND spacemit_ep_test_contrib_ops
                                       "--gtest_filter=-Full/*:*_Full")
set_tests_properties(contrib_ops.fast PROPERTIES LABELS "fast;full")

add_test(NAME contrib_ops.extended COMMAND spacemit_ep_test_contrib_ops
                                           "--gtest_filter=Full/*:*_Full")
set_tests_properties(contrib_ops.extended PROPERTIES LABELS "full")
