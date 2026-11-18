# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

if(SPACEMIT_EP_BUILD_TESTS)
  add_subdirectory(common)
  add_subdirectory(framework)
  add_subdirectory(backend)
  add_subdirectory(contrib_ops)
  add_subdirectory(spine_kernel_ext)
  # unit_test/ and plugin/ retain obsolete plugin/DefaultLegacy harnesses as
  # source-only references. Never add them to the active build graph.
endif()

if(SPACEMIT_EP_BUILD_BENCHMARKS)
  add_subdirectory(benchmark)
endif()
