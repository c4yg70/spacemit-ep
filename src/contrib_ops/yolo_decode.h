// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "spine_compiler_runtime_context.h"

namespace spert {
class Context;
}

namespace mlir::speir::speoperator {
// Prepare consumes metadata only (null bases); Forward borrows live storage
// and each worker's Spert shared buffer. The caller owns the prepared site.
int32_t YoloDecodePrepare(SpineCompilerRuntimeContext *,
                          int64_t,
                          const spacemit::core::SpineMemref *,
                          int64_t,
                          const spacemit::core::SpineMemref *,
                          int64_t,
                          const char *);
void    YoloDecodeForward(spert::Context *,
                          void *,
                          spacemit::core::SpineMemref *,
                          int64_t,
                          spacemit::core::SpineMemref *,
                          int64_t);
}  // namespace mlir::speir::speoperator
