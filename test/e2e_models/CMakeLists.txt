# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

option(SPACEMIT_EP_ENABLE_E2E_TESTS
       "register external ONNX E2E model tests in CTest" OFF)

if(NOT CMAKE_CROSSCOMPILING)
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_FOUND)
    add_test(NAME e2e_models.unit_tests
             COMMAND ${Python3_EXECUTABLE} -m unittest discover -s
                     ${CMAKE_CURRENT_LIST_DIR}/tests -v)
    set_tests_properties(e2e_models.unit_tests PROPERTIES LABELS "fast;full")

    if(SPACEMIT_EP_ENABLE_E2E_TESTS)
      if(NOT SPACEMIT_EP_BUILD_TOOLS)
        message(
          WARNING
            "SPACEMIT_EP_ENABLE_E2E_TESTS=ON requires SPACEMIT_EP_BUILD_TOOLS=ON; "
            "skipping e2e_models.{fast,full} CTest registration.")
      else()
        if(NOT SPACEMIT_EP_BUILD_SAMPLES)
          message(
            WARNING
              "SPACEMIT_EP_ENABLE_E2E_TESTS=ON expects SPACEMIT_EP_BUILD_SAMPLES=ON "
              "for standalone epc_model_runner verification.")
        endif()

        add_test(
          NAME e2e_models.fast
          COMMAND
            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_LIST_DIR}/run_e2e_tests.py
            --tier fast --build-dir ${CMAKE_BINARY_DIR})
        set_tests_properties(e2e_models.fast PROPERTIES LABELS "e2e")

        add_test(
          NAME e2e_models.full
          COMMAND
            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_LIST_DIR}/run_e2e_tests.py
            --tier full --build-dir ${CMAKE_BINARY_DIR})
        set_tests_properties(e2e_models.full PROPERTIES LABELS "e2e")
      endif()
    endif()
  endif()
endif()
