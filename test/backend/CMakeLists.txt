# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

add_subdirectory(default)
add_subdirectory(tile_compiler)
# default_legacy/ contains source-only tests for deleted executor interfaces.
# spine_mlir e2e tests were removed with the mixed-executor region APIs; whole
# models on that backend are validated through the AOT EPC bundle path (see the
# build-verify skill).
