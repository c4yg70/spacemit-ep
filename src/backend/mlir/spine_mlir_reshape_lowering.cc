// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_reshape_lowering.h"

#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

// Build the reassociation that groups all dims of `rank` into a single output
// dim, i.e. { {0, 1, ..., rank-1} }. Used to collapse an N-D tensor to 1-D.
static llvm::SmallVector<mlir::ReassociationIndices> CollapseAllToOne(int64_t rank) {
    mlir::ReassociationIndices group;
    for (int64_t i = 0; i < rank; ++i) {
        group.push_back(i);
    }
    return { group };
}

// ONNX Reshape preserves the row-major element order. With statically known
// input and output shapes (this model constant-folds the shape input), the
// transform is a pure metadata change: collapse the input to a 1-D tensor and
// expand it into the target shape. The shape input operand is a constant and
// is not consumed here; the output type carries the resolved shape.
bool SpineMlirReshapeLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr || node->InputCount() < 1 || node->OutputCount() != 1) {
        context.SetError("Reshape '" + (node ? node->Name() : "") + "': expects data, shape, and one output");
        return false;
    }
    auto &      x     = node->Input(0);
    auto &      y     = node->Output(0);
    mlir::Value input = context.ValueOf(x.Name());
    if (!input) {
        context.SetError("Reshape '" + node->Name() + "': unresolved input SSA value");
        return false;
    }
    auto input_type  = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
    auto output_type = context.TensorType(y.Dim(), y.Type());
    if (!input_type || !output_type || !input_type.hasStaticShape() || !output_type.hasStaticShape() ||
        input_type.getElementType() != output_type.getElementType()) {
        context.SetError("Reshape '" + node->Name() + "': requires static ranked tensors with matching element type");
        return false;
    }
    if (input_type.getNumElements() != output_type.getNumElements()) {
        context.SetError("Reshape '" + node->Name() + "': element count mismatch");
        return false;
    }
    if (input_type == output_type) {
        context.BindValue(y.Name(), input);
        return true;
    }

    auto & builder = context.builder();
    auto   loc     = context.LocForOutputs(node);
    auto   elem_ty = input_type.getElementType();

    // Collapse the input to 1-D, then expand into the target shape. Handle the
    // degenerate rank-1 cases directly to avoid single-group reassociations of
    // rank 1 (which are identity but rejected by the verifier when src==dst).
    mlir::Value flat = input;
    if (input_type.getRank() != 1) {
        auto flat_type = mlir::RankedTensorType::get({ input_type.getNumElements() }, elem_ty);
        flat =
            builder.create<mlir::tensor::CollapseShapeOp>(loc, flat_type, input, CollapseAllToOne(input_type.getRank()))
                .getResult();
    }
    mlir::Value result = flat;
    if (output_type.getRank() != 1) {
        result =
            builder.create<mlir::tensor::ExpandShapeOp>(loc, output_type, flat, CollapseAllToOne(output_type.getRank()))
                .getResult();
    } else if (flat.getType() != output_type) {
        // Both 1-D but not identical (should not happen once element counts match).
        context.SetError("Reshape '" + node->Name() + "': incompatible 1-D reshape");
        return false;
    }
    context.BindValue(y.Name(), result);
    return true;
}

}  // namespace spacemit::backend
