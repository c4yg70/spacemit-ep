// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/mlir/spine_mlir_gelu_lowering.h"

#include "backend/mlir/spine_mlir_attributes.h"
#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

// Match DefaultLegacy: approximate="none" uses QuickGELU (x * sigmoid(1.702*x))
// in the native kernel's default precision mode; approximate="tanh" retains
// its separate formula. FP16 computation is widened to FP32 and rounded once.
bool SpineMlirGeluLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr) {
        context.SetError("Gelu: null node");
        return false;
    }
    if (node->InputCount() != 1 || node->OutputCount() != 1) {
        context.SetError("Gelu '" + node->Name() + "': expects one input and one output");
        return false;
    }

    const std::string approximate =
        MlirNodeAttributes::GetAttributes(node, "approximate", std::optional<std::string>("none"));
    if (approximate != "none" && approximate != "tanh") {
        context.SetError("Gelu '" + node->Name() + "': unsupported approximate value '" + approximate + "'");
        return false;
    }

    auto &      x     = node->Input(0);
    auto &      y     = node->Output(0);
    mlir::Value x_val = context.ValueOf(x.Name());
    if (!x_val) {
        context.SetError("Gelu '" + node->Name() + "': unresolved input SSA value");
        return false;
    }

    auto x_type = mlir::dyn_cast<mlir::RankedTensorType>(x_val.getType());
    auto y_type = context.TensorType(y.Dim(), y.Type());
    if (!x_type || !y_type || x_type != y_type || !x_type.hasStaticShape() ||
        !mlir::isa<mlir::FloatType>(y_type.getElementType())) {
        context.SetError("Gelu '" + node->Name() + "': requires matching static floating-point ranked tensors");
        return false;
    }

    auto &         builder     = context.builder();
    mlir::Type     elem_ty     = y_type.getElementType();
    const bool     is_f16      = elem_ty.isF16();
    mlir::Type     compute_ty  = is_f16 ? mlir::Type(builder.getF32Type()) : elem_ty;
    mlir::Value    init        = context.MakeEmpty(y_type);
    const unsigned result_rank = y_type.getRank();

    auto identity = mlir::AffineMap::getMultiDimIdentityMap(result_rank, &context.mlir_context());
    llvm::SmallVector<mlir::AffineMap, 2>        maps{ identity, identity };
    llvm::SmallVector<mlir::utils::IteratorType> iterators(result_rank, mlir::utils::IteratorType::parallel);

    auto gelu = builder.create<mlir::linalg::GenericOp>(context.loc(node->Name()), mlir::TypeRange{ y_type },
                                                        mlir::ValueRange{ x_val }, mlir::ValueRange{ init },
                                                        llvm::ArrayRef<mlir::AffineMap>{ maps }, iterators);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        mlir::Block *                   body =
            builder.createBlock(&gelu.getRegion(), {}, { elem_ty, elem_ty }, { context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        auto constant = [&](double v) -> mlir::Value {
            return builder.create<mlir::arith::ConstantOp>(context.loc(), compute_ty,
                                                           builder.getFloatAttr(compute_ty, v));
        };
        mlir::Value value = body->getArgument(0);
        if (is_f16) {
            value = builder.create<mlir::arith::ExtFOp>(context.loc(), compute_ty, value);
        }

        mlir::Value result;
        if (approximate == "none") {
            auto scaled      = builder.create<mlir::arith::MulFOp>(context.loc(), value, constant(-1.702));
            auto exponent    = builder.create<mlir::math::ExpOp>(context.loc(), scaled);
            auto denominator = builder.create<mlir::arith::AddFOp>(context.loc(), constant(1.0), exponent);
            auto sigmoid     = builder.create<mlir::arith::DivFOp>(context.loc(), constant(1.0), denominator);
            result           = builder.create<mlir::arith::MulFOp>(context.loc(), value, sigmoid);
        } else {
            auto x2       = builder.create<mlir::arith::MulFOp>(context.loc(), value, value);
            auto x3       = builder.create<mlir::arith::MulFOp>(context.loc(), x2, value);
            auto cubic    = builder.create<mlir::arith::MulFOp>(context.loc(), constant(0.044715), x3);
            auto inner    = builder.create<mlir::arith::AddFOp>(context.loc(), value, cubic);
            auto scaled   = builder.create<mlir::arith::MulFOp>(context.loc(), constant(0.7978845608028654), inner);
            auto tanh     = builder.create<mlir::math::TanhOp>(context.loc(), scaled);
            auto one_plus = builder.create<mlir::arith::AddFOp>(context.loc(), constant(1.0), tanh);
            auto half_x   = builder.create<mlir::arith::MulFOp>(context.loc(), constant(0.5), value);
            result        = builder.create<mlir::arith::MulFOp>(context.loc(), half_x, one_plus);
        }
        if (is_f16) {
            result = builder.create<mlir::arith::TruncFOp>(context.loc(), elem_ty, result);
        }
        builder.create<mlir::linalg::YieldOp>(context.loc(), result);
    }

    context.BindValue(y.Name(), gelu.getResult(0));
    return true;
}

}  // namespace spacemit::backend
