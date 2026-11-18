// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_concat_lowering.h"

#include "backend/mlir/spine_mlir_attributes.h"
#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

// ONNX Concat joins N same-rank tensors along one axis. tensor.concat models
// this directly and infers the joined result type from the operands, so the
// lowering only resolves the (possibly negative) axis and gathers the inputs.
bool SpineMlirConcatLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr || node->InputCount() < 1 || node->OutputCount() != 1) {
        context.SetError("Concat '" + (node ? node->Name() : "") + "': expects at least one input and one output");
        return false;
    }
    auto output_type = context.TensorType(node->Output(0).Dim(), node->Output(0).Type());
    if (!output_type || !output_type.hasStaticShape()) {
        context.SetError("Concat '" + node->Name() + "': requires a static ranked output");
        return false;
    }
    const int64_t rank = output_type.getRank();
    int64_t       axis = MlirNodeAttributes::GetAxis(node, 0);
    if (axis < -rank || axis >= rank) {
        context.SetError("Concat '" + node->Name() + "': axis is out of range");
        return false;
    }
    if (axis < 0) {
        axis += rank;
    }

    llvm::SmallVector<mlir::Value> inputs;
    inputs.reserve(node->InputCount());
    for (size_t i = 0; i < node->InputCount(); ++i) {
        mlir::Value value = context.ValueOf(node->Input(i).Name());
        if (!value) {
            context.SetError("Concat '" + node->Name() + "': unresolved input SSA value");
            return false;
        }
        auto value_type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
        if (!value_type || value_type.getRank() != rank ||
            value_type.getElementType() != output_type.getElementType()) {
            context.SetError("Concat '" + node->Name() + "': inputs must share the output rank and element type");
            return false;
        }
        inputs.push_back(value);
    }

    auto concat = context.builder().create<mlir::tensor::ConcatOp>(context.LocForOutputs(node), output_type,
                                                                   static_cast<uint64_t>(axis), inputs);
    context.BindValue(node->Output(0).Name(), concat.getResult());
    return true;
}

}  // namespace spacemit::backend
