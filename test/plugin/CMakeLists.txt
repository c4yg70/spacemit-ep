# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

# Compile the standalone registration interface without engine or ORT include
# paths.
add_library(spacemit_plugin_header_check OBJECT public_header_namespace_test.cc)
target_include_directories(
  spacemit_plugin_header_check PRIVATE ${CMAKE_SOURCE_DIR}/include
                                       ${DLPACK_INCLUDE_DIR})
