set(TARGET_NAME spine_frontend)

spine_add_static_library(${TARGET_NAME} spacemit_node_capability.cc
                         spacemit_op_manager.cc spacemit_plugin_capability.cc)
target_link_libraries(
  ${TARGET_NAME}
  PUBLIC spine_framework
  PRIVATE spine_backend_capability spine_utils)

add_subdirectory(onnxruntime)
