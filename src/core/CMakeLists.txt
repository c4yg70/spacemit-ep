# Shared runtime utilities linked into libspacemit_core.so.
set(TARGET_NAME spacemit_core_common)

# Keep runtime sources explicit so only core-safe files enter
# libspacemit_core.so.
add_library(${TARGET_NAME} STATIC profiling.cc core.cc ohos_float16_rtti.cc
                                  sha256.cc)
spine_configure_core_target(${TARGET_NAME})
set_target_properties(${TARGET_NAME} PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(
  ${TARGET_NAME} PUBLIC ${SPACEMIT_EP_ROOT_DIR}/src
                        $<BUILD_INTERFACE:${SPERT_INCLUDE_DIR}>)
target_include_directories(${TARGET_NAME} PRIVATE ${SPINE_KERNEL_SRC_DIR}/inc)

target_link_libraries(${TARGET_NAME} PRIVATE Threads::Threads)
