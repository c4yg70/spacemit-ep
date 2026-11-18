// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_batch_gemm_lowering.h"

#include "backend/mlir/spine_mlir_lowering_context.h"
#include "backend/mlir/spine_mlir_matmul_lowering.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

bool SpineMlirBatchGemmLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    return SpineMlirMatMulLowering::ApplyWithBias(context, node);
}

}  // namespace spacemit::backend
