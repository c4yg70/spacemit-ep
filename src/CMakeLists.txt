add_subdirectory(utils)
add_subdirectory(core)
add_subdirectory(framework)
add_subdirectory(optimizer)
add_subdirectory(spine_kernel_ext)

set(PADDLE_INC ${CMAKE_SOURCE_DIR}/src)
set(PADDLE_SRC_INC ${CMAKE_SOURCE_DIR}/src)
add_subdirectory(paddle)
add_subdirectory(backend)
add_subdirectory(frontend)

# The standalone runtime is independent of CINN and of the EP: it consumes a
# bundle and libspacemit_core.so and nothing else.
add_subdirectory(epc_runtime)

if(SPACEMIT_EP_BUILD_WITH_LLAMACPP)
  add_subdirectory(llm)
endif()

# The ORT adapter is built alongside the engine and standalone runtime.

set(TARGET_NAME onnxruntime_ep_spacemit)
spine_add_shared_library(
  ${TARGET_NAME}
  frontend/onnxruntime/spacemit_ep.cc
  frontend/onnxruntime/spacemit_ep_lib_entry.cc
  frontend/onnxruntime/spacemit_provider_factory_creator.cc
  frontend/onnxruntime/ort_executor_pool.cc)

target_compile_definitions(${TARGET_NAME}
                           PRIVATE SPACEMIT_EP_VERSION="${SPACEMIT_EP_VERSION}")
target_include_directories(${TARGET_NAME} PRIVATE ${CMAKE_SOURCE_DIR}/include)

target_link_libraries(
  ${TARGET_NAME}
  PRIVATE -Wl,--start-group
          spine_optimizer
          -Wl,--whole-archive
          spine_framework
          spine_operator
          spine_operator_impl
          -Wl,--no-whole-archive
          spine_frontend
          spine_frontend_onnxruntime
          spine_backend
          spine_utils
          -Wl,--end-group
          ${ONNX_LIB}
          ${PROTOBUF_LIB}
          ${ABSEIL_LIBS}
          ${SPINE_RUNTIME_TARGET}
          ${CMAKE_DL_LIBS}
          ${MIMALLOC_LIB})
if(SPACEMIT_BUILD_OHOS)
  # Bind the EP's own references to its own definitions.
  #
  # libc++ is linked statically into the EP, so the EP carries its own copy of
  # std::locale::use_facet, std::ios_base::Init, __stdinbuf::imbue and friends.
  # libspert carries another copy of the same symbols. When a host dlopen()s
  # libspert first (llama.cpp 0.1.9 links libspert from libggml-cpu.so) that
  # copy lands earlier in the global lookup scope, so the EP's *internal*
  # references are interposed by libspert's libc++: the EP's static
  # ios_base::Init hands its own std::locale to libspert's use_facet, whose
  # facet ids belong to a different libc++ instance -> __throw_bad_cast -> abort
  # while loading the model. Without libspert in the process (e.g. the ROM
  # llama-server) the references resolve to the EP's own copy and nothing goes
  # wrong, which is why this only shows up with the newer llama.cpp.
  # -Bsymbolic-functions keeps function references bound to the definitions
  # inside the EP, so its libc++ stays self-consistent no matter what is already
  # loaded.
  target_link_options(${TARGET_NAME} PRIVATE "LINKER:-Bsymbolic-functions")
endif()

# MLIR registries live in the final EP DSO only. Concrete executors are
# referenced by the factory; no composite-operator registration is needed.
if(SPACEMIT_EP_BUILD_WITH_SPINE_MLIR)
  target_link_libraries(
    ${TARGET_NAME} PRIVATE -Wl,--whole-archive spine_mlir_impl
                           -Wl,--no-whole-archive)
endif()
if(SPACEMIT_EP_BUILD_WITH_SPINE_MLIR)
  spine_link_mlir(${TARGET_NAME})
endif()

install(
  TARGETS ${TARGET_NAME}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  FRAMEWORK DESTINATION ${CMAKE_INSTALL_BINDIR})
