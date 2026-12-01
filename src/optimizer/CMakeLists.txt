set(TARGET_NAME spine_optimizer)

file(GLOB __SPINE_OPTIMIZER_SRCS__ CONFIGURE_DEPENDS "spine*.cc")

spine_add_static_library(${TARGET_NAME} ${__SPINE_OPTIMIZER_SRCS__})

target_include_directories(${TARGET_NAME} PUBLIC ${SPINE_KERNEL_SRC_DIR}/inc)
target_link_libraries(${TARGET_NAME} PUBLIC spine::tensor_types)
