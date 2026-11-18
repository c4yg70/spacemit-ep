// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "spine_compiler_runtime_context.h"

namespace spert {
class Context;
}

namespace mlir::speir::speoperator {
int32_t PermuteExpandSingleAxisPrepare(SpineCompilerRuntimeContext *,
                                       int64_t,
                                       const spacemit::core::SpineMemref *,
                                       int64_t,
                                       const spacemit::core::SpineMemref *,
                                       int64_t,
                                       const char *);
void    PermuteExpandSingleAxisForward(spert::Context *,
                                       void *,
                                       spacemit::core::SpineMemref *,
                                       int64_t,
                                       spacemit::core::SpineMemref *,
                                       int64_t);
}  // namespace mlir::speir::speoperator
