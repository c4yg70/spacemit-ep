# Copyright (c) 2023 SpacemiT. All rights reserved. Licensed under the MIT
# License.
set(TARGET_NAME spine_utils)

file(GLOB __SPINE_UTILS_SRCS__ CONFIGURE_DEPENDS "*.cc")

# cnpy provides graph tensor NPY dumps; its optional zlib support stays
# disabled. The Abseil-based planner is engine-only even though its sources live
# in core.
spine_add_static_library(${TARGET_NAME} ${__SPINE_UTILS_SRCS__}
                         ${CMAKE_SOURCE_DIR}/src/core/spine_memory_planner.cc)

target_link_libraries(${TARGET_NAME} PRIVATE ${SPINE_ARCH_LIB} Threads::Threads)
