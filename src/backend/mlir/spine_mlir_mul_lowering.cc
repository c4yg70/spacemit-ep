// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_mul_lowering.h"

#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

// Build the AffineMap that broadcasts `input_shape` (right-aligned) into the
// `result_rank`-dimensional result shape, following NumPy semantics: a
// size-1 dimension is broadcast (collapsed to constant 0).
static mlir::AffineMap BroadcastMap(mlir::OpBuilder &       builder,
                                    mlir::MLIRContext &     ctx,
                                    llvm::ArrayRef<int64_t> input_shape,
                                    unsigned                result_rank) {
    const unsigned input_rank = input_shape.size();
    assert(input_rank <= result_rank && "input rank must not exceed result rank");

    llvm::SmallVector<mlir::AffineExpr, 4> exprs;
    exprs.reserve(input_rank);
    for (unsigned i = 0; i < input_rank; ++i) {
        const unsigned result_dim = result_rank - input_rank + i;
        if (input_shape[i] == 1) {
            exprs.push_back(builder.getAffineConstantExpr(0));
        } else {
            exprs.push_back(builder.getAffineDimExpr(result_dim));
        }
    }
    return mlir::AffineMap::get(result_rank, /*symbolCount=*/0, exprs, &ctx);
}

// Verify that `input_shape` can broadcast into `result_shape` (NumPy rule):
// right-aligned, each dim must be 1 or equal to the result dim.
static bool CanBroadcast(llvm::ArrayRef<int64_t> input_shape, llvm::ArrayRef<int64_t> result_shape) {
    const unsigned input_rank  = input_shape.size();
    const unsigned result_rank = result_shape.size();
    if (input_rank > result_rank) {
        return false;
    }
    for (unsigned i = 0; i < input_rank; ++i) {
        const unsigned result_dim = result_rank - input_rank + i;
        const int64_t  in_dim     = input_shape[i];
        const int64_t  out_dim    = result_shape[result_dim];
        if (in_dim != 1 && in_dim != out_dim) {
            return false;
        }
    }
    return true;
}

bool SpineMlirMulLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr || node->InputCount() != 2 || node->OutputCount() != 1) {
        context.SetError("Mul '" + node->Name() + "': expects two inputs and one output");
        return false;
    }

    auto &      lhs     = node->Input(0);
    auto &      rhs     = node->Input(1);
    auto &      y       = node->Output(0);
    mlir::Value lhs_val = context.ValueOf(lhs.Name());
    mlir::Value rhs_val = context.ValueOf(rhs.Name());
    if (!lhs_val || !rhs_val) {
        context.SetError("Mul '" + node->Name() + "': unresolved input SSA value");
        return false;
    }

    auto lhs_type = mlir::dyn_cast<mlir::RankedTensorType>(lhs_val.getType());
    auto rhs_type = mlir::dyn_cast<mlir::RankedTensorType>(rhs_val.getType());
    auto y_type   = context.TensorType(y.Dim(), y.Type());
    if (!lhs_type || !rhs_type || !y_type) {
        context.SetError("Mul '" + node->Name() + "': only ranked tensors are supported");
        return false;
    }
    if (!CanBroadcast(lhs_type.getShape(), y_type.getShape()) ||
        !CanBroadcast(rhs_type.getShape(), y_type.getShape())) {
        context.SetError("Mul '" + node->Name() + "': incompatible broadcast shapes");
        return false;
    }
    if (lhs_type.getElementType() != y_type.getElementType() || rhs_type.getElementType() != y_type.getElementType()) {
        context.SetError("Mul '" + node->Name() + "': input and output element types must match");
        return false;
    }
    if (!mlir::isa<mlir::FloatType, mlir::IntegerType>(y_type.getElementType())) {
        context.SetError("Mul '" + node->Name() + "': unsupported element type");
        return false;
    }

    const unsigned result_rank = y_type.getRank();
    auto &         builder     = context.builder();
    auto &         ctx         = context.mlir_context();

    auto lhs_map = BroadcastMap(builder, ctx, lhs_type.getShape(), result_rank);
    auto rhs_map = BroadcastMap(builder, ctx, rhs_type.getShape(), result_rank);
    auto out_map = mlir::AffineMap::getMultiDimIdentityMap(result_rank, &ctx);

    mlir::Value                                     init = context.MakeEmpty(y_type);
    llvm::SmallVector<mlir::utils::IteratorType, 4> iterators(result_rank, mlir::utils::IteratorType::parallel);
    auto                                            mul = builder.create<mlir::linalg::GenericOp>(
        context.loc(node->Name()), mlir::TypeRange{ y_type }, mlir::ValueRange{ lhs_val, rhs_val },
        mlir::ValueRange{ init }, llvm::ArrayRef<mlir::AffineMap>{ lhs_map, rhs_map, out_map }, iterators);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        mlir::Block *                   body = builder.createBlock(
            &mul.getRegion(), {}, { y_type.getElementType(), y_type.getElementType(), y_type.getElementType() },
            { context.loc(), context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        mlir::Value prod;
        if (mlir::isa<mlir::FloatType>(y_type.getElementType())) {
            prod = builder.create<mlir::arith::MulFOp>(context.loc(), body->getArgument(0), body->getArgument(1));
        } else {
            prod = builder.create<mlir::arith::MulIOp>(context.loc(), body->getArgument(0), body->getArgument(1));
        }
        builder.create<mlir::linalg::YieldOp>(context.loc(), prod);
    }

    context.BindValue(y.Name(), mul.getResult(0));
    return true;
}

}  // namespace spacemit::backend
