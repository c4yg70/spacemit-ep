// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_split_lowering.h"

#include "backend/mlir/spine_mlir_attributes.h"
#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"

#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

// ONNX Split partitions the input along `axis` into contiguous chunks. Each
// output's shape is already resolved by shape inference, so the split sizes and
// offsets are taken from the output types and materialized as static
// tensor.extract_slice ops. The optional `split` operand is a constant that is
// not consumed here; the per-output sizes come from the output shapes.
bool SpineMlirSplitLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr || node->InputCount() < 1 || node->OutputCount() < 1) {
        context.SetError("Split '" + (node ? node->Name() : "") + "': expects one input and at least one output");
        return false;
    }
    mlir::Value input = context.ValueOf(node->Input(0).Name());
    if (!input) {
        context.SetError("Split '" + node->Name() + "': unresolved input SSA value");
        return false;
    }
    auto input_type = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
    if (!input_type || !input_type.hasStaticShape()) {
        context.SetError("Split '" + node->Name() + "': requires a static ranked input");
        return false;
    }
    const int64_t rank = input_type.getRank();
    int64_t       axis = MlirNodeAttributes::GetAxis(node, 0);
    if (axis < -rank || axis >= rank) {
        context.SetError("Split '" + node->Name() + "': axis is out of range");
        return false;
    }
    if (axis < 0) {
        axis += rank;
    }

    auto & builder = context.builder();
    auto   loc     = context.LocForOutputs(node);

    llvm::SmallVector<mlir::OpFoldResult> strides(rank, builder.getIndexAttr(1));
    int64_t                               offset_along_axis = 0;
    for (size_t o = 0; o < node->OutputCount(); ++o) {
        auto & out      = node->Output(o);
        auto   out_type = context.TensorType(out.Dim(), out.Type());
        if (!out_type || !out_type.hasStaticShape() || out_type.getRank() != rank ||
            out_type.getElementType() != input_type.getElementType()) {
            context.SetError("Split '" + node->Name() + "': outputs must match input rank and element type");
            return false;
        }
        llvm::SmallVector<mlir::OpFoldResult> offsets(rank, builder.getIndexAttr(0));
        llvm::SmallVector<mlir::OpFoldResult> sizes;
        sizes.reserve(rank);
        for (int64_t d = 0; d < rank; ++d) {
            sizes.push_back(builder.getIndexAttr(out_type.getDimSize(d)));
        }
        offsets[axis] = builder.getIndexAttr(offset_along_axis);
        auto slice    = builder.create<mlir::tensor::ExtractSliceOp>(loc, out_type, input, offsets, sizes, strides);
        context.BindValue(out.Name(), slice.getResult());
        offset_along_axis += out_type.getDimSize(axis);
    }
    if (offset_along_axis != input_type.getDimSize(axis)) {
        context.SetError("Split '" + node->Name() + "': output sizes do not sum to the input axis length");
        return false;
    }
    return true;
}

}  // namespace spacemit::backend
