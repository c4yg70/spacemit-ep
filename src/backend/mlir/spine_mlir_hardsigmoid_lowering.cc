// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_hardsigmoid_lowering.h"

#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

bool SpineMlirHardSigmoidLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr || node->InputCount() < 1 || node->OutputCount() != 1) {
        context.SetError("HardSigmoid '" + node->Name() + "': expects one input and one output");
        return false;
    }

    auto &      x     = node->Input(0);
    auto &      y     = node->Output(0);
    mlir::Value x_val = context.ValueOf(x.Name());
    if (!x_val) {
        context.SetError("HardSigmoid '" + node->Name() + "': unresolved input SSA value");
        return false;
    }

    auto x_type = mlir::dyn_cast<mlir::RankedTensorType>(x_val.getType());
    auto y_type = context.TensorType(y.Dim(), y.Type());
    if (!x_type || !y_type || x_type.getElementType() != y_type.getElementType() ||
        (!x_type.getElementType().isF16() && !x_type.getElementType().isF32())) {
        context.SetError("HardSigmoid '" + node->Name() + "': requires matching float16 or float32 tensors");
        return false;
    }

    float alpha = 0.2f;
    float beta  = 0.5f;
    for (const auto & [key, attr] : node->Attributes()) {
        if (key == "alpha") {
            alpha = attr.f();
        } else if (key == "beta") {
            beta = attr.f();
        }
    }

    auto & builder          = context.builder();
    auto & ctx              = context.mlir_context();
    auto   elem_ty          = y_type.getElementType();
    auto   compute_ty       = elem_ty.isF16() ? builder.getF32Type() : elem_ty;
    auto   coefficient_type = mlir::RankedTensorType::get({}, elem_ty);
    auto   bound_type       = mlir::RankedTensorType::get({}, compute_ty);
    auto   constant         = [&](mlir::RankedTensorType type, float value) {
        auto attr = mlir::DenseElementsAttr::get(type, builder.getFloatAttr(type.getElementType(), value));
        return builder.create<mlir::arith::ConstantOp>(context.loc(), type, attr).getResult();
    };
    // The native FP16 kernel rounds alpha/beta to FP16, widens both and x to
    // FP32, then multiplies, adds, clamps, and rounds only the final result.
    mlir::Value alpha_val = constant(coefficient_type, alpha);
    mlir::Value beta_val  = constant(coefficient_type, beta);
    mlir::Value zero      = constant(bound_type, 0.0f);
    mlir::Value one       = constant(bound_type, 1.0f);

    const unsigned                     rank       = y_type.getRank();
    auto                               input_map  = mlir::AffineMap::getMultiDimIdentityMap(rank, &ctx);
    auto                               scalar_map = mlir::AffineMap::get(rank, 0, {}, &ctx);
    llvm::SmallVector<mlir::AffineMap> maps{ input_map, scalar_map, scalar_map, scalar_map, scalar_map, input_map };
    llvm::SmallVector<mlir::utils::IteratorType> iterators(rank, mlir::utils::IteratorType::parallel);
    auto                                         generic = builder.create<mlir::linalg::GenericOp>(
        context.loc(node->Name()), mlir::TypeRange{ y_type }, mlir::ValueRange{ x_val, alpha_val, beta_val, zero, one },
        mlir::ValueRange{ context.MakeEmpty(y_type) }, maps, iterators);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        auto *                          body = builder.createBlock(
            &generic.getRegion(), {}, { elem_ty, elem_ty, elem_ty, compute_ty, compute_ty, elem_ty },
            { context.loc(), context.loc(), context.loc(), context.loc(), context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        auto widen = [&](mlir::Value value) -> mlir::Value {
            if (elem_ty.isF16()) {
                return builder.create<mlir::arith::ExtFOp>(context.loc(), compute_ty, value);
            }
            return value;
        };
        auto scaled = builder.create<mlir::arith::MulFOp>(context.loc(), widen(body->getArgument(0)),
                                                          widen(body->getArgument(1)));
        auto shifted =
            builder.create<mlir::arith::AddFOp>(context.loc(), scaled.getResult(), widen(body->getArgument(2)));
        auto lower = builder.create<mlir::arith::MaximumFOp>(context.loc(), shifted.getResult(), body->getArgument(3));
        // The ref pipeline drops arith.minimumf; use select for the upper bound.
        auto above_one = builder.create<mlir::arith::CmpFOp>(context.loc(), mlir::arith::CmpFPredicate::OGT,
                                                             lower.getResult(), body->getArgument(4));
        mlir::Value clipped =
            builder.create<mlir::arith::SelectOp>(context.loc(), above_one, body->getArgument(4), lower.getResult());
        if (elem_ty.isF16()) {
            clipped = builder.create<mlir::arith::TruncFOp>(context.loc(), elem_ty, clipped);
        }
        builder.create<mlir::linalg::YieldOp>(context.loc(), clipped);
    }

    context.BindValue(y.Name(), generic.getResult(0));
    return true;
}

}  // namespace spacemit::backend
