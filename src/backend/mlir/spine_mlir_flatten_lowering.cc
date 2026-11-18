// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_flatten_lowering.h"

#include "backend/mlir/spine_mlir_attributes.h"
#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

bool SpineMlirFlattenLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr || node->InputCount() != 1 || node->OutputCount() != 1) {
        context.SetError("Flatten '" + node->Name() + "': expects one input and one output");
        return false;
    }
    auto &  x    = node->Input(0);
    auto &  y    = node->Output(0);
    int64_t axis = MlirNodeAttributes::GetAttributes(node, "axis", std::optional<int64_t>{ 1 });
    if (axis < 0) {
        axis += static_cast<int64_t>(x.Dim().size());
    }
    if (x.Dim().size() != 4 || y.Dim().size() != 2 || axis != 1) {
        context.SetError("Flatten '" + node->Name() + "': only rank-4 axis=1 flattening is supported");
        return false;
    }
    auto input       = context.ValueOf(x.Name());
    auto output_type = context.TensorType(y.Dim(), y.Type());
    if (!input || !output_type) {
        context.SetError("Flatten '" + node->Name() + "': unresolved input or unsupported output type");
        return false;
    }
    llvm::SmallVector<mlir::ReassociationIndices> reassociation = {
        { 0 },
        { 1, 2, 3 }
    };
    auto result = context.builder().create<mlir::tensor::CollapseShapeOp>(context.LocForOutputs(node), output_type,
                                                                          input, reassociation);
    context.BindValue(y.Name(), result.getResult());
    return true;
}

}  // namespace spacemit::backend
