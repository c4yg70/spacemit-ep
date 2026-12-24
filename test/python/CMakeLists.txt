# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

if(NOT CMAKE_CROSSCOMPILING)
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_FOUND)
    add_test(NAME python.onnxruntime_ep_spacemit
             COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s
                     ${CMAKE_CURRENT_LIST_DIR} -v)
    set_tests_properties(python.onnxruntime_ep_spacemit PROPERTIES LABELS
                                                                   "fast;full")
  endif()
endif()
