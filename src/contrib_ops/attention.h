// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "spacemit_epc_core.h"

namespace spert {
class Context;
}

namespace mlir::speir::speoperator {
int32_t AttentionPrepare(SpineCompilerRuntimeContext *,
                         int64_t,
                         const DLTensor *,
                         int64_t,
                         const DLTensor *,
                         int64_t,
                         const char *);
void    AttentionForward(spert::Context *, void *, const DLTensor *, int64_t, const DLTensor *, int64_t);

}  // namespace mlir::speir::speoperator
