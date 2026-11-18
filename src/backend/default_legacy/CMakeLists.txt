# Copyright (c) 2023 SpacemiT. All rights reserved. Licensed under the MIT
# License.

set(TARGET_NAME spine_operator)

file(GLOB __SPINE_OPERATOR_SRCS__ CONFIGURE_DEPENDS "spine_*.cc"
     "impl/spine_*.cc" "plugin/*.cc")
list(REMOVE_ITEM __SPINE_OPERATOR_SRCS__
     "${CMAKE_CURRENT_SOURCE_DIR}/spine_default_legacy_capability.cc")

spine_add_static_library(${TARGET_NAME} ${__SPINE_OPERATOR_SRCS__})

target_include_directories(
  ${TARGET_NAME}
  PRIVATE ${SPINE_KERNEL_SRC_DIR}/inc ${SPINE_KERNEL_SRC_DIR}/src ${PADDLE_INC}
          ${PADDLE_SRC_INC})

target_link_libraries(${TARGET_NAME} PRIVATE spine_framework spine_optimizer)
