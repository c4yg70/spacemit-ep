// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_div_lowering.h"

#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

namespace {

mlir::AffineMap BroadcastMap(mlir::OpBuilder &       builder,
                             mlir::MLIRContext &     context,
                             llvm::ArrayRef<int64_t> input_shape,
                             unsigned                result_rank) {
    if (input_shape.size() > result_rank) {
        return {};
    }

    llvm::SmallVector<mlir::AffineExpr, 4> expressions;
    expressions.reserve(input_shape.size());
    for (unsigned i = 0; i < input_shape.size(); ++i) {
        const unsigned result_dim = result_rank - input_shape.size() + i;
        expressions.push_back(input_shape[i] == 1 ? builder.getAffineConstantExpr(0) :
                                                    builder.getAffineDimExpr(result_dim));
    }
    return mlir::AffineMap::get(result_rank, 0, expressions, &context);
}

bool CanBroadcast(llvm::ArrayRef<int64_t> input_shape, llvm::ArrayRef<int64_t> result_shape) {
    if (input_shape.size() > result_shape.size()) {
        return false;
    }
    for (unsigned i = 0; i < input_shape.size(); ++i) {
        const int64_t input_dim  = input_shape[i];
        const int64_t result_dim = result_shape[result_shape.size() - input_shape.size() + i];
        if (input_dim != 1 && input_dim != result_dim) {
            return false;
        }
    }
    return true;
}

}  // namespace

bool SpineMlirDivLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr) {
        context.SetError("Div: null node");
        return false;
    }
    if (node->InputCount() != 2 || node->OutputCount() != 1) {
        context.SetError("Div '" + node->Name() + "': expects two inputs and one output");
        return false;
    }

    mlir::Value lhs = context.ValueOf(node->Input(0).Name());
    mlir::Value rhs = context.ValueOf(node->Input(1).Name());
    if (!lhs || !rhs) {
        context.SetError("Div '" + node->Name() + "': unresolved input SSA value");
        return false;
    }
    auto lhs_type    = lhs ? mlir::dyn_cast<mlir::RankedTensorType>(lhs.getType()) : nullptr;
    auto rhs_type    = rhs ? mlir::dyn_cast<mlir::RankedTensorType>(rhs.getType()) : nullptr;
    auto output_type = context.TensorType(node->Output(0).Dim(), node->Output(0).Type());
    if (!lhs_type || !rhs_type || !output_type || !lhs_type.hasStaticShape() || !rhs_type.hasStaticShape() ||
        !output_type.hasStaticShape() || output_type.getRank() == 0 ||
        !mlir::isa<mlir::FloatType>(output_type.getElementType())) {
        context.SetError("Div '" + node->Name() + "': requires static, non-scalar floating-point ranked tensors");
        return false;
    }
    if (lhs_type.getElementType() != output_type.getElementType() ||
        rhs_type.getElementType() != output_type.getElementType() ||
        !CanBroadcast(lhs_type.getShape(), output_type.getShape()) ||
        !CanBroadcast(rhs_type.getShape(), output_type.getShape())) {
        context.SetError("Div '" + node->Name() + "': requires matching element types and broadcast-compatible shapes");
        return false;
    }

    auto &         builder      = context.builder();
    auto &         mlir_context = context.mlir_context();
    const unsigned result_rank  = output_type.getRank();
    auto           lhs_map      = BroadcastMap(builder, mlir_context, lhs_type.getShape(), result_rank);
    auto           rhs_map      = BroadcastMap(builder, mlir_context, rhs_type.getShape(), result_rank);
    auto           out_map      = mlir::AffineMap::getMultiDimIdentityMap(result_rank, &mlir_context);
    llvm::SmallVector<mlir::utils::IteratorType, 4> iterators(result_rank, mlir::utils::IteratorType::parallel);
    auto                                            div = builder.create<mlir::linalg::GenericOp>(
        context.loc(node->Name()), mlir::TypeRange{ output_type }, mlir::ValueRange{ lhs, rhs },
        mlir::ValueRange{ context.MakeEmpty(output_type) },
        llvm::ArrayRef<mlir::AffineMap>{ lhs_map, rhs_map, out_map }, iterators);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        auto *                          body = builder.createBlock(
            &div.getRegion(), {},
            { output_type.getElementType(), output_type.getElementType(), output_type.getElementType() },
            { context.loc(), context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        auto value =
            builder.create<mlir::arith::DivFOp>(context.loc(), body->getArgument(0), body->getArgument(1)).getResult();
        builder.create<mlir::linalg::YieldOp>(context.loc(), value);
    }
    context.BindValue(node->Output(0).Name(), div.getResult(0));
    return true;
}

}  // namespace spacemit::backend
