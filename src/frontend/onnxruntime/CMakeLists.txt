set(TARGET_NAME spine_frontend_onnxruntime)

spine_add_static_library(
  ${TARGET_NAME} ort_graph_importer.cc ort_executor_pool.cc spacemit_ep.cc
  spacemit_provider_factory_creator.cc)
target_compile_definitions(${TARGET_NAME}
                           PRIVATE SPACEMIT_EP_VERSION="${SPACEMIT_EP_VERSION}")
target_link_libraries(${TARGET_NAME} PUBLIC spine_framework)
target_include_directories(${TARGET_NAME} PUBLIC ${ONNXRUNTIME_INCLUDE_DIR})
target_include_directories(${TARGET_NAME} PRIVATE ${CMAKE_SOURCE_DIR}/tools)
