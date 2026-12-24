# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

if(SPACEMIT_EP_BUILD_TESTS)
  add_subdirectory(common)
  add_subdirectory(plugin)
  add_subdirectory(python)
  add_subdirectory(framework)
  add_subdirectory(optimizer)
  add_subdirectory(backend)
  add_subdirectory(contrib_ops)
  add_subdirectory(spine_kernel_ext)
  add_subdirectory(e2e_models)
endif()

if(SPACEMIT_EP_BUILD_BENCHMARKS)
  add_subdirectory(benchmark)
endif()
