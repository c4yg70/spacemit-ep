include_guard(GLOBAL)
cmake_minimum_required(VERSION 3.13)
set(DOWNLOAD_EXTRACT_TIMESTAMP ON)

if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

if(POLICY CMP0148)
  cmake_policy(SET CMP0148 NEW)
endif()

# if (POLICY CMP0146) cmake_policy(SET CMP0169 OLD) endif()

include(FetchContent)
include(${CMAKE_CURRENT_LIST_DIR}/helper_functions.cmake)

message("Loading Dependencies URLs ...")

file(STRINGS "${SPACEMIT_EP_ROOT_DIR}/cmake/deps.txt" ONNXRUNTIME_DEPS_LIST)

foreach(ONNXRUNTIME_DEP IN LISTS ONNXRUNTIME_DEPS_LIST)
  # Lines start with "#" are comments
  if(NOT ONNXRUNTIME_DEP MATCHES "^#")
    # The first column is name
    list(POP_FRONT ONNXRUNTIME_DEP ONNXRUNTIME_DEP_NAME)

    # The second column is URL The URL below may be a local file path or an
    # HTTPS URL
    list(POP_FRONT ONNXRUNTIME_DEP ONNXRUNTIME_DEP_URL)
    set(DEP_URL_${ONNXRUNTIME_DEP_NAME} ${ONNXRUNTIME_DEP_URL})

    # The third column is SHA1 hash value
    set(DEP_SHA1_${ONNXRUNTIME_DEP_NAME} ${ONNXRUNTIME_DEP})
  endif()
endforeach()
