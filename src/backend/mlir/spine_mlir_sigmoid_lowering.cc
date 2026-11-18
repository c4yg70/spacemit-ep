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

    auto &      builder     = context.builder();
    auto        elem_ty     = y_type.getElementType();
    auto        scalar_type = mlir::RankedTensorType::get({}, elem_ty);
    auto        one_attr    = mlir::DenseElementsAttr::get(scalar_type, builder.getFloatAttr(elem_ty, 1.0));
    mlir::Value one         = builder.create<mlir::arith::ConstantOp>(context.loc(), scalar_type, one_attr);
    mlir::Value init        = context.MakeEmpty(y_type);

    const unsigned result_rank = y_type.getRank();
    auto           input_map   = mlir::AffineMap::getMultiDimIdentityMap(result_rank, &context.mlir_context());
    auto           scalar_map  = mlir::AffineMap::get(result_rank, 0, {}, &context.mlir_context());
    auto           output_map  = mlir::AffineMap::getMultiDimIdentityMap(result_rank, &context.mlir_context());
    llvm::SmallVector<mlir::AffineMap, 3>        maps{ input_map, scalar_map, output_map };
    llvm::SmallVector<mlir::utils::IteratorType> iterators(result_rank, mlir::utils::IteratorType::parallel);

    auto sigmoid = builder.create<mlir::linalg::GenericOp>(context.loc(node->Name()), mlir::TypeRange{ y_type },
                                                           mlir::ValueRange{ x_val, one }, mlir::ValueRange{ init },
                                                           llvm::ArrayRef<mlir::AffineMap>{ maps }, iterators);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        mlir::Block * body = builder.createBlock(&sigmoid.getRegion(), {}, { elem_ty, elem_ty, elem_ty },
                                                 { context.loc(), context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);

        // Match the native RVV FP16 kernel: range-reduced exp polynomial,
        // refined vfrec7 reciprocal estimate, and one final FP16 rounding.
        if (elem_ty.isF16()) {
            auto loc = context.loc();
            auto f32 = builder.getF32Type();
            auto i32 = builder.getI32Type();
            auto fc  = [&](float value) -> mlir::Value {
                return builder.create<mlir::arith::ConstantOp>(loc, f32, builder.getF32FloatAttr(value));
            };
            auto ic = [&](int32_t value) -> mlir::Value {
                return builder.create<mlir::arith::ConstantOp>(loc, i32, builder.getI32IntegerAttr(value));
            };
            mlir::Value x_f32       = builder.create<mlir::arith::ExtFOp>(loc, f32, body->getArgument(0));
            mlir::Value abs_x       = builder.create<mlir::math::AbsFOp>(loc, x_f32);
            mlir::Value scaled      = builder.create<mlir::arith::MulFOp>(loc, abs_x, fc(-0x1.715476p0f));
            mlir::Value biased      = builder.create<mlir::arith::AddFOp>(loc, scaled, fc(0x1.8000FEp23f));
            mlir::Value biased_bits = builder.create<mlir::arith::BitcastOp>(loc, i32, biased);
            mlir::Value power_bits  = builder.create<mlir::arith::ShLIOp>(loc, biased_bits, ic(23));
            mlir::Value power       = builder.create<mlir::arith::BitcastOp>(loc, f32, power_bits);
            mlir::Value exponent    = builder.create<mlir::arith::SubFOp>(loc, biased, fc(0x1.8000FEp23f));
            mlir::Value reduced     = builder.create<mlir::math::FmaOp>(loc, exponent, fc(0x1.62E400p-1f), abs_x);
            reduced                 = builder.create<mlir::math::FmaOp>(loc, exponent, fc(0x1.7F7D1Cp-20f), reduced);
            mlir::Value poly        = builder.create<mlir::arith::MulFOp>(loc, reduced, fc(-0x1.0F9F9Cp-7f));
            poly                    = builder.create<mlir::arith::AddFOp>(loc, poly, fc(0x1.573A1Ap-5f));
            poly                    = builder.create<mlir::arith::MulFOp>(loc, reduced, poly);
            poly                    = builder.create<mlir::arith::AddFOp>(loc, poly, fc(-0x1.555A80p-3f));
            poly                    = builder.create<mlir::arith::MulFOp>(loc, reduced, poly);
            poly                    = builder.create<mlir::arith::AddFOp>(loc, poly, fc(0x1.FFFDC6p-2f));
            poly                    = builder.create<mlir::arith::MulFOp>(loc, reduced, poly);
            poly                    = builder.create<mlir::arith::AddFOp>(loc, poly, fc(-0x1.FFFFF6p-1f));
            mlir::Value term        = builder.create<mlir::arith::MulFOp>(loc, power, reduced);
            mlir::Value exp_neg_abs = builder.create<mlir::math::FmaOp>(loc, term, poly, power);
            mlir::Value denominator = builder.create<mlir::arith::AddFOp>(loc, exp_neg_abs, fc(1.0f));

            // vfrec7's 128 table entries equal the rounded reciprocal at
            // each mantissa-bin midpoint. The denominator is in [1, 2].
            mlir::Value bits            = builder.create<mlir::arith::BitcastOp>(loc, i32, denominator);
            mlir::Value index           = builder.create<mlir::arith::ShRUIOp>(loc, bits, ic(16));
            index                       = builder.create<mlir::arith::AndIOp>(loc, index, ic(127));
            mlir::Value twice_index     = builder.create<mlir::arith::ShLIOp>(loc, index, ic(1));
            mlir::Value divisor         = builder.create<mlir::arith::AddIOp>(loc, twice_index, ic(257));
            mlir::Value half_divisor    = builder.create<mlir::arith::ShRUIOp>(loc, divisor, ic(1));
            mlir::Value numerator       = builder.create<mlir::arith::AddIOp>(loc, half_divisor, ic(65536));
            mlir::Value quotient        = builder.create<mlir::arith::DivUIOp>(loc, numerator, divisor);
            mlir::Value reciprocal_frac = builder.create<mlir::arith::SubIOp>(loc, quotient, ic(128));
            reciprocal_frac             = builder.create<mlir::arith::ShLIOp>(loc, reciprocal_frac, ic(16));
            mlir::Value input_exp       = builder.create<mlir::arith::ShRUIOp>(loc, bits, ic(23));
            input_exp                   = builder.create<mlir::arith::AndIOp>(loc, input_exp, ic(255));
            mlir::Value reciprocal_exp  = builder.create<mlir::arith::SubIOp>(loc, ic(253), input_exp);
            reciprocal_exp              = builder.create<mlir::arith::ShLIOp>(loc, reciprocal_exp, ic(23));
            mlir::Value reciprocal_bits = builder.create<mlir::arith::OrIOp>(loc, reciprocal_exp, reciprocal_frac);
            mlir::Value reciprocal      = builder.create<mlir::arith::BitcastOp>(loc, f32, reciprocal_bits);

            // Match the two Newton refinements after vfrec7 in the RVV
            // kernel. Keep the operations split as 1 - r - E*r so their
            // rounding points are the same as vfrsub + vfnmsac.
            for (int iteration = 0; iteration < 2; ++iteration) {
                mlir::Value error   = builder.create<mlir::arith::SubFOp>(loc, fc(1.0f), reciprocal);
                mlir::Value neg_exp = builder.create<mlir::arith::NegFOp>(loc, exp_neg_abs);
                error               = builder.create<mlir::math::FmaOp>(loc, neg_exp, reciprocal, error);
                reciprocal          = builder.create<mlir::math::FmaOp>(loc, error, reciprocal, reciprocal);
            }

            mlir::Value negative_result = builder.create<mlir::arith::MulFOp>(loc, exp_neg_abs, reciprocal);
            mlir::Value positive_result = builder.create<mlir::arith::SubFOp>(loc, fc(1.0f), negative_result);
            mlir::Value nonnegative =
                builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGE, x_f32, fc(0.0f));
            mlir::Value result =
                builder.create<mlir::arith::SelectOp>(loc, nonnegative, positive_result, negative_result);
            mlir::Value within_range =
                builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, abs_x, fc(0x1.5D589Ep+6f));
            mlir::Value saturated = builder.create<mlir::arith::SelectOp>(loc, nonnegative, fc(1.0f), fc(0.0f));
            result                = builder.create<mlir::arith::SelectOp>(loc, within_range, result, saturated);
            mlir::Value rounded   = builder.create<mlir::arith::TruncFOp>(loc, elem_ty, result);
            builder.create<mlir::linalg::YieldOp>(loc, rounded);
        } else {
            mlir::Value neg         = builder.create<mlir::arith::NegFOp>(context.loc(), body->getArgument(0));
            mlir::Value exp         = builder.create<mlir::math::ExpOp>(context.loc(), neg);
            mlir::Value denominator = builder.create<mlir::arith::AddFOp>(context.loc(), body->getArgument(1), exp);
            mlir::Value result = builder.create<mlir::arith::DivFOp>(context.loc(), body->getArgument(1), denominator);
            builder.create<mlir::linalg::YieldOp>(context.loc(), result);
        }
    }

    context.BindValue(y.Name(), sigmoid.getResult(0));
    return true;
}

}  // namespace spacemit::backend
