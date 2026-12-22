# Copyright (c) 2023 SpacemiT. All rights reserved. Licensed under the MIT
# License.
set(TARGET_NAME spine_utils)

file(GLOB __SPINE_UTILS_SRCS__ CONFIGURE_DEPENDS "*.cc")

# cnpy provides graph tensor NPY dumps; its optional zlib support stays
# disabled.
spine_add_static_library(${TARGET_NAME} ${__SPINE_UTILS_SRCS__})

target_link_libraries(${TARGET_NAME} PRIVATE Threads::Threads)
