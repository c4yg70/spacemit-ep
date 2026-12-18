if(NOT DEFINED LLAMACPP_INSTALL_DIR)
  message(
    FATAL_ERROR
      "LLAMACPP_INSTALL_DIR must be defined when using pre-built llama.cpp")
endif()
set(LLAMACPP_LIB_DIR "${LLAMACPP_INSTALL_DIR}/lib")
set(LLAMACPP_INC_DIR "${LLAMACPP_INSTALL_DIR}/include")

set(TARGET_NAME spine_llm)

file(GLOB __SPINE_LLM_SRCS__ CONFIGURE_DEPENDS "spine_*.cc")

spine_add_shared_library(${TARGET_NAME} ${__SPINE_LLM_SRCS__})

target_include_directories(${TARGET_NAME} PRIVATE ${LLAMACPP_INC_DIR})

target_link_directories(${TARGET_NAME} PRIVATE ${LLAMACPP_LIB_DIR})

# Vision sessions are ORT clients and declare their SDK dependency explicitly.
target_link_libraries(${TARGET_NAME} PRIVATE llama ggml ggml-cpu ggml-base
                                             ${ONNXRUNTIME_LIB})
spine_apply_ohos_shared_link_options(${TARGET_NAME})

install(
  TARGETS ${TARGET_NAME}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  FRAMEWORK DESTINATION ${CMAKE_INSTALL_BINDIR})
