// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/mlir/spine_mlir_attributes.h"
#include "backend/mlir/spine_mlir_lowering_context.h"
#include "backend/mlir/spine_mlir_softmax_lowering.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/AffineMap.h"
#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

static mlir::Value EmitNativeF16SoftmaxExp(mlir::OpBuilder & builder, mlir::Location loc, mlir::Value input) {
    auto f32 = builder.getF32Type();
    auto i32 = builder.getI32Type();
    auto fc  = [&](float value) -> mlir::Value {
        return builder.create<mlir::arith::ConstantOp>(loc, f32, builder.getF32FloatAttr(value));
    };
    auto ic = [&](int32_t value) -> mlir::Value {
        return builder.create<mlir::arith::ConstantOp>(loc, i32, builder.getI32IntegerAttr(value));
    };

    mlir::Value reduced  = builder.create<mlir::arith::MaximumFOp>(loc, input, fc(-103.9720840454f));
    reduced              = builder.create<mlir::arith::MinimumFOp>(loc, reduced, fc(88.7762626647950f));
    mlir::Value biased   = builder.create<mlir::math::FmaOp>(loc, fc(1.44269504088896341f), reduced, fc(12582912.0f));
    mlir::Value exponent = builder.create<mlir::arith::SubFOp>(loc, biased, fc(12582912.0f));
    reduced              = builder.create<mlir::math::FmaOp>(loc, fc(-6.93145752e-1f), exponent, reduced);
    reduced              = builder.create<mlir::math::FmaOp>(loc, fc(-1.42860677e-6f), exponent, reduced);
    mlir::Value poly     = builder.create<mlir::math::FmaOp>(loc, fc(0x1.555450p-3f), reduced, fc(0x1.fffff6p-2f));
    poly                 = builder.create<mlir::math::FmaOp>(loc, poly, reduced, fc(1.0f));

    mlir::Value biased_bits = builder.create<mlir::arith::BitcastOp>(loc, i32, biased);
    mlir::Value power_bits  = builder.create<mlir::arith::ShLIOp>(loc, biased_bits, ic(23));
    mlir::Value clamped_bits =
        builder.create<mlir::arith::MinSIOp>(loc, power_bits, ic(static_cast<int32_t>(0x3F800000u)));
    clamped_bits = builder.create<mlir::arith::MaxSIOp>(loc, clamped_bits, ic(static_cast<int32_t>(0xC1000000u)));
    mlir::Value scale1_bits = builder.create<mlir::arith::SubIOp>(loc, power_bits, clamped_bits);
    scale1_bits = builder.create<mlir::arith::AddIOp>(loc, scale1_bits, ic(static_cast<int32_t>(0x3F800000u)));
    mlir::Value scale2_bits =
        builder.create<mlir::arith::AddIOp>(loc, clamped_bits, ic(static_cast<int32_t>(0x3F800000u)));
    mlir::Value scale1 = builder.create<mlir::arith::BitcastOp>(loc, f32, scale1_bits);
    mlir::Value scale2 = builder.create<mlir::arith::BitcastOp>(loc, f32, scale2_bits);

    reduced         = builder.create<mlir::arith::MulFOp>(loc, reduced, scale1);
    mlir::Value exp = builder.create<mlir::math::FmaOp>(loc, poly, reduced, scale1);
    return builder.create<mlir::arith::MulFOp>(loc, exp, scale2);
}

bool SpineMlirSoftmaxLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (!node) {
        context.SetError("Softmax: null node");
        return false;
    }
    if (node->InputCount() != 1 || node->OutputCount() != 1) {
        context.SetError("Softmax '" + node->Name() + "': expects one input and one output");
        return false;
    }
    auto input       = context.ValueOf(node->Input(0).Name());
    auto input_type  = input ? mlir::dyn_cast<mlir::RankedTensorType>(input.getType()) : nullptr;
    auto output_type = context.TensorType(node->Output(0).Dim(), node->Output(0).Type());
    if (!input_type || !output_type || input_type != output_type || !input_type.hasStaticShape() ||
        input_type.getRank() == 0 || !(input_type.getElementType().isF16() || input_type.getElementType().isF32())) {
        context.SetError("Softmax '" + node->Name() + "': requires matching static f16/f32 ranked tensors");
        return false;
    }
    const int64_t rank   = input_type.getRank();
    // Synthetic internal nodes have no ONNX version and use modern axis semantics.
    const bool    legacy = node->SinceVersion() > 0 && node->SinceVersion() < 13;
    int64_t       axis   = MlirNodeAttributes::GetAxis(node, legacy ? 1 : -1);
    if (axis < -rank || axis >= rank) {
        context.SetError("Softmax '" + node->Name() + "': axis is out of range");
        return false;
    }
    if (axis < 0) {
        axis += rank;
    }
    for (int64_t size : input_type.getShape()) {
        if (size <= 0) {
            context.SetError("Softmax '" + node->Name() + "': requires nonempty dimensions");
            return false;
        }
    }

    auto &                              builder   = context.builder();
    auto                                loc       = context.loc(node->Name());
    auto                                acc_type  = builder.getF32Type();
    auto                                work_type = mlir::RankedTensorType::get(input_type.getShape(), acc_type);
    auto                                identity  = builder.getMultiDimIdentityMap(rank);
    llvm::SmallVector<mlir::AffineExpr> retained;
    llvm::SmallVector<int64_t>          reduced_shape;
    llvm::SmallVector<mlir::utils::IteratorType> parallel(rank, mlir::utils::IteratorType::parallel);
    auto                                         reduction = parallel;
    for (int64_t dim = 0; dim < rank; ++dim) {
        if (dim == axis || (legacy && dim > axis)) {
            reduction[dim] = mlir::utils::IteratorType::reduction;
        } else {
            retained.push_back(builder.getAffineDimExpr(dim));
            reduced_shape.push_back(input_type.getDimSize(dim));
        }
    }
    auto projected    = mlir::AffineMap::get(rank, 0, retained, &context.mlir_context());
    auto reduced_type = mlir::RankedTensorType::get(reduced_shape, acc_type);
    auto constant     = [&](double value) -> mlir::Value {
        auto attr = mlir::DenseElementsAttr::get(reduced_type, builder.getFloatAttr(acc_type, value));
        return builder.create<mlir::arith::ConstantOp>(loc, reduced_type, attr);
    };
    // Keep each region self-contained: all values come from its block arguments.
    auto generic = [&](mlir::ValueRange inputs, mlir::Value init, mlir::RankedTensorType type,
                       llvm::ArrayRef<mlir::AffineMap> maps, llvm::ArrayRef<mlir::utils::IteratorType> iterators,
                       auto emit) -> mlir::Value {
        auto op = builder.create<mlir::linalg::GenericOp>(loc, mlir::TypeRange{ type }, inputs,
                                                          mlir::ValueRange{ init }, maps, iterators);
        mlir::OpBuilder::InsertionGuard guard(builder);
        llvm::SmallVector<mlir::Type>   types;
        for (auto value : inputs) {
            types.push_back(mlir::cast<mlir::RankedTensorType>(value.getType()).getElementType());
        }
        types.push_back(type.getElementType());
        llvm::SmallVector<mlir::Location> locations(types.size(), loc);
        auto *                            body = builder.createBlock(&op.getRegion(), {}, types, locations);
        builder.setInsertionPointToStart(body);
        builder.create<mlir::linalg::YieldOp>(loc, emit(body));
        return op.getResult(0);
    };
    mlir::Value work = input;
    mlir::Value maximum;
    mlir::Value exponentials;
    if (input_type.getElementType().isF16()) {
        auto f16              = builder.getF16Type();
        auto f16_reduced_type = mlir::RankedTensorType::get(reduced_shape, f16);
        auto lowest_attr      = mlir::DenseElementsAttr::get(f16_reduced_type, builder.getFloatAttr(f16, -65504.0));
        auto lowest           = builder.create<mlir::arith::ConstantOp>(loc, f16_reduced_type, lowest_attr);
        maximum =
            generic({ input }, lowest, f16_reduced_type, { identity, projected }, reduction,
                    [&](mlir::Block * body) -> mlir::Value {
                        return builder.create<mlir::arith::MaximumFOp>(loc, body->getArgument(0), body->getArgument(1));
                    });
        exponentials = generic({ input, maximum }, context.MakeEmpty(work_type), work_type,
                               { identity, projected, identity }, parallel, [&](mlir::Block * body) -> mlir::Value {
                                   mlir::Value shifted = builder.create<mlir::arith::SubFOp>(loc, body->getArgument(0),
                                                                                             body->getArgument(1));
                                   shifted             = builder.create<mlir::arith::ExtFOp>(loc, acc_type, shifted);
                                   return EmitNativeF16SoftmaxExp(builder, loc, shifted);
                               });
    } else {
        maximum =
            generic({ work }, constant(-std::numeric_limits<float>::infinity()), reduced_type, { identity, projected },
                    reduction, [&](mlir::Block * body) -> mlir::Value {
                        return builder.create<mlir::arith::MaximumFOp>(loc, body->getArgument(0), body->getArgument(1));
                    });
        exponentials = generic({ work, maximum }, context.MakeEmpty(work_type), work_type,
                               { identity, projected, identity }, parallel, [&](mlir::Block * body) -> mlir::Value {
                                   auto shifted = builder.create<mlir::arith::SubFOp>(loc, body->getArgument(0),
                                                                                      body->getArgument(1));
                                   return builder.create<mlir::math::ExpOp>(loc, shifted);
                               });
    }
    auto sum    = generic({ exponentials }, constant(0.0), reduced_type, { identity, projected }, reduction,
                          [&](mlir::Block * body) -> mlir::Value {
                           return builder.create<mlir::arith::AddFOp>(loc, body->getArgument(0), body->getArgument(1));
                       });
    auto result = generic(
        { exponentials, sum }, context.MakeEmpty(output_type), output_type, { identity, projected, identity }, parallel,
        [&](mlir::Block * body) -> mlir::Value {
            if (output_type.getElementType().isF16()) {
                auto one        = builder.create<mlir::arith::ConstantOp>(loc, acc_type, builder.getF32FloatAttr(1.0f));
                auto reciprocal = builder.create<mlir::arith::DivFOp>(loc, one, body->getArgument(1));
                auto value      = builder.create<mlir::arith::MulFOp>(loc, body->getArgument(0), reciprocal);
                return builder.create<mlir::arith::TruncFOp>(loc, output_type.getElementType(), value);
            }
            return builder.create<mlir::arith::DivFOp>(loc, body->getArgument(0), body->getArgument(1));
        });
    context.BindValue(node->Output(0).Name(), result);
    return true;
}

}  // namespace spacemit::backend
