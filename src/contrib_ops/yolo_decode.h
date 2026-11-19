// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "spacemit_epc_core.h"

namespace spert {
class Context;
}

namespace mlir::speir::speoperator {
// Prepare consumes metadata only (null bases); Forward borrows live storage
// and each worker's Spert shared buffer. The caller owns the prepared site.
int32_t YoloDecodePrepare(SpineCompilerRuntimeContext *,
                          int64_t,
                          const DLTensor *,
                          int64_t,
                          const DLTensor *,
                          int64_t,
                          const char *);
void    YoloDecodeForward(spert::Context *, void *, const DLTensor *, int64_t, const DLTensor *, int64_t);
}  // namespace mlir::speir::speoperator
