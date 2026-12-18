// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_sigmoid_lowering.h"

#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

bool SpineMlirSigmoidLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr) {
        context.SetError("Sigmoid: null node");
        return false;
    }
    if (node->InputCount() < 1 || node->OutputCount() != 1) {
        context.SetError("Sigmoid '" + node->Name() + "': expects one input and one output");
        return false;
    }

    auto &      x     = node->Input(0);
    auto &      y     = node->Output(0);
    mlir::Value x_val = context.ValueOf(x.Name());
    if (!x_val) {
        context.SetError("Sigmoid '" + node->Name() + "': unresolved input SSA value");
        return false;
    }

    auto x_type = mlir::dyn_cast<mlir::RankedTensorType>(x_val.getType());
    auto y_type = context.TensorType(y.Dim(), y.Type());
    if (!x_type || !y_type || x_type.getRank() != y_type.getRank() ||
        x_type.getElementType() != y_type.getElementType() || !mlir::isa<mlir::FloatType>(y_type.getElementType())) {
        context.SetError("Sigmoid '" + node->Name() + "': only floating-point ranked tensors are supported");
        return false;
    }

    auto &      builder = context.builder();
    auto        elem_ty = y_type.getElementType();
    mlir::Value init    = context.MakeEmpty(y_type);

    const unsigned result_rank = y_type.getRank();
    auto           identity    = mlir::AffineMap::getMultiDimIdentityMap(result_rank, &context.mlir_context());
    llvm::SmallVector<mlir::AffineMap, 2>        maps{ identity, identity };
    llvm::SmallVector<mlir::utils::IteratorType> iterators(result_rank, mlir::utils::IteratorType::parallel);

    auto sigmoid = builder.create<mlir::linalg::GenericOp>(context.loc(node->Name()), mlir::TypeRange{ y_type },
                                                           mlir::ValueRange{ x_val }, mlir::ValueRange{ init },
                                                           llvm::ArrayRef<mlir::AffineMap>{ maps }, iterators);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        mlir::Block *                   body =
            builder.createBlock(&sigmoid.getRegion(), {}, { elem_ty, elem_ty }, { context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);

        // Keep Sigmoid separate from a caller's multiplication (Swish).
        // Widen low-precision inputs for exp and round only the final result.
        auto        loc          = context.loc();
        auto        compute_type = (elem_ty.isF16() || elem_ty.isBF16()) ? builder.getF32Type() : elem_ty;
        mlir::Value value        = body->getArgument(0);
        if (compute_type != elem_ty) {
            value = builder.create<mlir::arith::ExtFOp>(loc, compute_type, value);
        }
        auto one_value =
            builder.create<mlir::arith::ConstantOp>(loc, compute_type, builder.getFloatAttr(compute_type, 1.0));
        auto        neg         = builder.create<mlir::arith::NegFOp>(loc, value);
        auto        exp         = builder.create<mlir::math::ExpOp>(loc, neg);
        auto        denominator = builder.create<mlir::arith::AddFOp>(loc, one_value, exp);
        mlir::Value result      = builder.create<mlir::arith::DivFOp>(loc, one_value, denominator);
        if (compute_type != elem_ty) {
            result = builder.create<mlir::arith::TruncFOp>(loc, elem_ty, result);
        }
        builder.create<mlir::linalg::YieldOp>(loc, result);
    }

    context.BindValue(y.Name(), sigmoid.getResult(0));
    return true;
}

}  // namespace spacemit::backend
