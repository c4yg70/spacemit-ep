// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_relu_lowering.h"

#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

bool SpineMlirReluLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr || node->InputCount() < 1 || node->OutputCount() != 1) {
        context.SetError("Relu '" + node->Name() + "': expects one input and one output");
        return false;
    }

    auto &      x     = node->Input(0);
    auto &      y     = node->Output(0);
    mlir::Value x_val = context.ValueOf(x.Name());
    if (!x_val) {
        context.SetError("Relu '" + node->Name() + "': unresolved input SSA value");
        return false;
    }

    auto y_type = context.TensorType(y.Dim(), y.Type());
    if (!y_type || !mlir::isa<mlir::FloatType>(y_type.getElementType())) {
        context.SetError("Relu '" + node->Name() + "': only floating-point ranked tensors are supported");
        return false;
    }

    mlir::TypedAttr zero_attr        = context.builder().getFloatAttr(y_type.getElementType(), 0.0);
    // Zero as a 0-D tensor<f32> operand. A scalar arith.constant referenced
    // from the linalg.generic body gets hoisted by the canonicalizer after
    // FoldAssumeConstSubgraphsPass wraps the op in tensor_ext.assume_const_scope
    // (IsolatedFromAbove), leaving the body reference dangling across the
    // scope boundary — same root cause as the GAP/MaxPool pad bugs. Passing
    // zero as an operand with a 0-D affine map keeps the constant in the
    // parent block as a tensor that the fold pass collects correctly.
    auto            scalar_type      = mlir::RankedTensorType::get({}, y_type.getElementType());
    auto            zero_tensor_attr = mlir::DenseElementsAttr::get(scalar_type, zero_attr);
    mlir::Value zero = context.builder().create<mlir::arith::ConstantOp>(context.loc(), scalar_type, zero_tensor_attr);
    mlir::Value init = context.MakeEmpty(y_type);

    auto input_map = mlir::AffineMap::getMultiDimIdentityMap(y_type.getRank(), &context.mlir_context());
    auto zero_map  = mlir::AffineMap::get(y_type.getRank(), 0, {}, &context.mlir_context());
    auto out_map   = mlir::AffineMap::getMultiDimIdentityMap(y_type.getRank(), &context.mlir_context());
    llvm::SmallVector<mlir::AffineMap, 3>        maps{ input_map, zero_map, out_map };
    llvm::SmallVector<mlir::utils::IteratorType> iterators(y_type.getRank(), mlir::utils::IteratorType::parallel);
    auto                                         relu = context.builder().create<mlir::linalg::GenericOp>(
        context.loc(node->Name()), mlir::TypeRange{ y_type }, mlir::ValueRange{ x_val, zero }, mlir::ValueRange{ init },
        llvm::ArrayRef<mlir::AffineMap>{ maps }, iterators);
    {
        mlir::OpBuilder::InsertionGuard guard(context.builder());
        // 3 block args: in_elem, zero_elem, out_elem.
        mlir::Block *                   body = context.builder().createBlock(
            &relu.getRegion(), {}, { y_type.getElementType(), y_type.getElementType(), y_type.getElementType() },
            { context.loc(), context.loc(), context.loc() });
        context.builder().setInsertionPointToStart(body);
        mlir::Value cmp = context.builder().create<mlir::arith::MaximumFOp>(context.loc(), body->getArgument(0),
                                                                            body->getArgument(1));
        context.builder().create<mlir::linalg::YieldOp>(context.loc(), cmp);
    }

    context.BindValue(y.Name(), relu.getResult(0));
    return true;
}

}  // namespace spacemit::backend
