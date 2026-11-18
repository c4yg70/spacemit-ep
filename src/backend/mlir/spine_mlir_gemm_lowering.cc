// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/mlir/spine_mlir_gemm_lowering.h"

#include "backend/mlir/spine_mlir_attributes.h"
#include "backend/mlir/spine_mlir_lowering_context.h"
#include "backend/mlir/spine_mlir_matmul_lowering.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

bool SpineMlirGemmLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr || (node->InputCount() != 2 && node->InputCount() != 3) || node->OutputCount() != 1) {
        context.SetError("Gemm '" + std::string(node ? node->Name() : "") +
                         "': expects A, B, optional C, and one output");
        return false;
    }
    // Match the Gemm subset accepted by SpineGemmNodeCapability. The ResNet50
    // classifier uses alpha=beta=1, transA=0, transB=1 and a rank-1 bias.
    const float   alpha   = MlirNodeAttributes::GetAttributes(node, "alpha", std::optional<float>{ 1.0f });
    const float   beta    = MlirNodeAttributes::GetAttributes(node, "beta", std::optional<float>{ 1.0f });
    const int64_t trans_a = MlirNodeAttributes::GetAttributes(node, "transA", std::optional<int64_t>{ 0 });
    const int64_t trans_b = MlirNodeAttributes::GetAttributes(node, "transB", std::optional<int64_t>{ 0 });
    if (alpha != 1.0f || beta != 1.0f || trans_a != 0 || (trans_b != 0 && trans_b != 1)) {
        context.SetError("Gemm '" + node->Name() +
                         "': this lowering supports alpha=1, beta=1, transA=0, and transB=0/1");
        return false;
    }
    auto & a_desc = node->Input(0);
    auto & b_desc = node->Input(1);
    auto & y_desc = node->Output(0);
    if (a_desc.Dim().size() != 2 || b_desc.Dim().size() != 2 || y_desc.Dim().size() != 2) {
        context.SetError("Gemm '" + node->Name() + "': only rank-2 tensors are supported");
        return false;
    }
    const auto & a_shape = a_desc.Dim();
    const auto & b_shape = b_desc.Dim();
    const auto & y_shape = y_desc.Dim();
    const auto   b_k     = b_shape[trans_b != 0 ? 1 : 0];
    const auto   b_n     = b_shape[trans_b != 0 ? 0 : 1];
    if (a_shape[0] != y_shape[0] || b_n != y_shape[1] || a_shape[1] != b_k) {
        context.SetError("Gemm '" + node->Name() + "': incompatible matrix shapes or element types");
        return false;
    }
    return SpineMlirMatMulLowering::ApplyWithBias(context, node);
}

}  // namespace spacemit::backend
