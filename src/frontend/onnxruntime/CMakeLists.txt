set(TARGET_NAME spine_frontend_onnxruntime)

spine_add_static_library(${TARGET_NAME} ort_graph_importer.cc)
target_link_libraries(${TARGET_NAME} PUBLIC spine_framework)
target_include_directories(${TARGET_NAME} PUBLIC ${ONNXRUNTIME_INCLUDE_DIR})
