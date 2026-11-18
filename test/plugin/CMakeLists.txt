# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

# Compile the installed plugin interface without engine or ORT include paths.
add_library(spacemit_plugin_sdk_header_check OBJECT
            public_header_namespace_test.cc)
target_include_directories(
  spacemit_plugin_sdk_header_check PRIVATE ${CMAKE_SOURCE_DIR}/include
                                           ${SPINE_KERNEL_SRC_DIR}/inc)

add_library(spacemit_legacy_plugin SHARED legacy_plugin.cc)
add_library(spacemit_legacy_dtype_plugin SHARED legacy_plugin.cc)
target_compile_definitions(spacemit_legacy_dtype_plugin
                           PRIVATE LEGACY_PLUGIN_REFERENCES_DTYPE)
if(TARGET spacemit_ep_test)
  target_compile_definitions(
    spacemit_ep_test
    PRIVATE
      SPACEMIT_EP_VERSION="${SPACEMIT_EP_VERSION}"
      LEGACY_PLUGIN_PATH="$<TARGET_FILE:spacemit_legacy_plugin>"
      LEGACY_DTYPE_PLUGIN_PATH="$<TARGET_FILE:spacemit_legacy_dtype_plugin>")
  add_dependencies(
    spacemit_ep_test spacemit_legacy_plugin spacemit_legacy_dtype_plugin
    spacemit_plugin_sdk_header_check)
endif()
