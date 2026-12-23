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

set(SPACEMIT_EP_DEPS_SOURCE
    "AUTO"
    CACHE STRING
          "Dependency download source preference: AUTO, NEXUS, or UPSTREAM")
set_property(CACHE SPACEMIT_EP_DEPS_SOURCE PROPERTY STRINGS AUTO NEXUS UPSTREAM)
string(TOUPPER "${SPACEMIT_EP_DEPS_SOURCE}" _spacemit_deps_source)
if(NOT _spacemit_deps_source MATCHES "^(AUTO|NEXUS|UPSTREAM)$")
  message(
    FATAL_ERROR "Invalid SPACEMIT_EP_DEPS_SOURCE='${SPACEMIT_EP_DEPS_SOURCE}'. "
                "Expected one of: AUTO, NEXUS, UPSTREAM.")
endif()

set(DEP_DOWNLOAD_INACTIVITY_TIMEOUT 20)

message(
  STATUS
    "Loading Dependencies URLs (SPACEMIT_EP_DEPS_SOURCE=${_spacemit_deps_source}) ..."
)

file(STRINGS "${SPACEMIT_EP_ROOT_DIR}/cmake/deps.txt" ONNXRUNTIME_DEPS_LIST)

foreach(ONNXRUNTIME_DEP IN LISTS ONNXRUNTIME_DEPS_LIST)
  # Lines starting with "#" or empty lines are ignored
  if(ONNXRUNTIME_DEP STREQUAL "" OR ONNXRUNTIME_DEP MATCHES "^#")
    continue()
  endif()

  list(LENGTH ONNXRUNTIME_DEP _dep_cols)
  if(NOT _dep_cols EQUAL 3)
    message(
      FATAL_ERROR
        "Malformed cmake/deps.txt entry (expected 3 ';'-separated columns): ${ONNXRUNTIME_DEP}"
    )
  endif()

  # Columns: name;url1|url2|...;sha1
  list(GET ONNXRUNTIME_DEP 0 ONNXRUNTIME_DEP_NAME)
  list(GET ONNXRUNTIME_DEP 1 ONNXRUNTIME_DEP_RAW_URLS)
  list(GET ONNXRUNTIME_DEP 2 ONNXRUNTIME_DEP_SHA1)

  string(REPLACE "|" ";" _dep_urls "${ONNXRUNTIME_DEP_RAW_URLS}")
  list(FILTER _dep_urls EXCLUDE REGEX "^$")
  if(NOT _dep_urls)
    message(
      FATAL_ERROR
        "Dependency '${ONNXRUNTIME_DEP_NAME}' has no URL in cmake/deps.txt")
  endif()

  set(_local_urls)
  set(_nexus_urls)
  set(_upstream_urls)
  foreach(_url IN LISTS _dep_urls)
    if(_url MATCHES "^https?://nexus\\.bianbu\\.xyz(/|$)")
      list(APPEND _nexus_urls "${_url}")
    elseif(_url MATCHES "^https?://")
      list(APPEND _upstream_urls "${_url}")
    else()
      list(APPEND _local_urls "${_url}")
    endif()
  endforeach()

  if(_local_urls)
    set(_selected_urls ${_dep_urls})
  elseif(_spacemit_deps_source STREQUAL "AUTO")
    set(_selected_urls ${_dep_urls})
  elseif(_spacemit_deps_source STREQUAL "NEXUS")
    if(NOT _nexus_urls)
      message(
        FATAL_ERROR
          "Dependency '${ONNXRUNTIME_DEP_NAME}' has no Nexus URL in cmake/deps.txt "
          "(SPACEMIT_EP_DEPS_SOURCE=NEXUS)")
    endif()
    set(_selected_urls ${_nexus_urls})
  elseif(_spacemit_deps_source STREQUAL "UPSTREAM")
    if(NOT _upstream_urls)
      message(
        FATAL_ERROR
          "Dependency '${ONNXRUNTIME_DEP_NAME}' has no upstream URL in cmake/deps.txt "
          "(SPACEMIT_EP_DEPS_SOURCE=UPSTREAM)")
    endif()
    set(_selected_urls ${_upstream_urls})
  endif()

  set(DEP_URL_${ONNXRUNTIME_DEP_NAME} ${_selected_urls})
  set(DEP_SHA1_${ONNXRUNTIME_DEP_NAME} "${ONNXRUNTIME_DEP_SHA1}")
endforeach()

unset(_spacemit_deps_source)
unset(_dep_cols)
unset(_dep_urls)
unset(_local_urls)
unset(_nexus_urls)
unset(_upstream_urls)
unset(_selected_urls)
unset(_url)
