# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

# mlir_e2e_test.cc requires the removed mixed-executor region APIs. Keep the
# source available for migration without exposing a broken build target.
if(SPACEMIT_EP_BUILD_WITH_MLIR)
  message(
    STATUS "Excluded spine_mlir e2e tests: executor API migration pending")
endif()
