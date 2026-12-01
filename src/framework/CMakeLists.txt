# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

set(TARGET_NAME spine_framework)

file(GLOB FRAMEWORK_SRCS CONFIGURE_DEPENDS "*.cc")
spine_add_static_library(${TARGET_NAME} ${FRAMEWORK_SRCS})

target_compile_definitions(${TARGET_NAME}
                           PRIVATE SPACEMIT_EP_VERSION="${SPACEMIT_EP_VERSION}")
target_include_directories(${TARGET_NAME} PUBLIC ${SPINE_KERNEL_SRC_DIR}/inc)
target_include_directories(${TARGET_NAME} PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(
  ${TARGET_NAME}
  PUBLIC absl::status spine::tensor_types
  PRIVATE spine_utils ${SPINE_RUNTIME_TARGET} ${CMAKE_DL_LIBS})
