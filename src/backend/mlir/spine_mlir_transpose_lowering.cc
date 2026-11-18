// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/mlir/spine_mlir_transpose_lowering.h"

#include "backend/mlir/spine_mlir_attributes.h"
#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/IR/BuiltinTypes.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

bool SpineMlirTransposeLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr || node->InputCount() != 1 || node->OutputCount() != 1) {
        context.SetError("Transpose '" + node->Name() + "': expects one input and one output");
        return false;
    }
    auto & x    = node->Input(0);
    auto & y    = node->Output(0);
    auto   perm = MlirNodeAttributes::GetAttributes(node, "perm", std::optional<SpineDims>(SpineDims{}));
    if (perm.empty()) {
        perm.reserve(x.Dim().size());
        for (int64_t axis = static_cast<int64_t>(x.Dim().size()) - 1; axis >= 0; --axis) {
            perm.push_back(axis);
        }
    }
    if (perm.size() != x.Dim().size() || perm.size() != y.Dim().size()) {
        context.SetError("Transpose '" + node->Name() + "': perm rank does not match tensor rank");
        return false;
    }
    std::vector<bool> seen(perm.size(), false);
    for (int64_t axis : perm) {
        if (axis < 0 || axis >= static_cast<int64_t>(perm.size()) || seen[axis]) {
            context.SetError("Transpose '" + node->Name() + "': perm contains an invalid axis");
            return false;
        }
        seen[axis] = true;
    }
    mlir::Value input       = context.ValueOf(x.Name());
    auto        output_type = context.TensorType(y.Dim(), y.Type());
    if (!input || !output_type) {
        context.SetError("Transpose '" + node->Name() + "': unresolved input or unsupported output type");
        return false;
    }
    auto result = context.Transpose(input, perm);
    if (result.getType() != output_type) {
        context.SetError("Transpose '" + node->Name() + "': inferred output type does not match graph output");
        return false;
    }
    context.BindValue(y.Name(), result);
    return true;
}

}  // namespace spacemit::backend
