// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_global_average_pool_lowering.h"

#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDType;

// Lowers GlobalAveragePool (NHWC) by summing H,W in FP32, scaling the
// completed sum by 1/(H*W), and expanding [N,C] back to [N,1,1,C].
//
// The scale factor must be passed as a *operand* (0-D tensor<f32>) to
// linalg.generic, not as an arith.constant referenced from the body. Constants
// referenced from linalg.generic bodies trip the FoldAssumeConstSubgraphsPass:
// the pass wraps linalg.generic in tensor_ext.assume_const_scope
// (IsolatedFromAbove) but the canonicalizer hoists arith.constant out of the
// linalg region to function scope, leaving the body reference dangling across
// the assume_const_scope boundary. Same root cause as the tensor.pad bug
// fixed in SpineMlirMaxPoolLowering. Passing scale as an operand with a
// 0-D affine map keeps the constant in the parent block as a tensor<f32>,
// which the fold pass correctly collects into the assume_const_scope region.
bool SpineMlirGlobalAveragePoolLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr || node->InputCount() != 1 || node->OutputCount() != 1) {
        context.SetError("GlobalAveragePool '" + node->Name() + "': expects one input and one output");
        return false;
    }
    auto & x = node->Input(0);
    auto & y = node->Output(0);
    if (x.Dim().size() != 4 || y.Dim().size() != 4 || x.Dim()[1] <= 0 || x.Dim()[2] <= 0 || y.Dim()[1] != 1 ||
        y.Dim()[2] != 1) {
        context.SetError("GlobalAveragePool '" + node->Name() + "': only static rank-4 NHWC tensors are supported");
        return false;
    }
    if (x.Type() != SpineDType::kFloat16 && x.Type() != SpineDType::kFloat32) {
        context.SetError("GlobalAveragePool '" + node->Name() + "': only float16 and float32 are supported");
        return false;
    }
    mlir::Value input       = context.ValueOf(x.Name());
    auto        output_type = context.TensorType(y.Dim(), y.Type());
    if (!input || !output_type) {
        context.SetError("GlobalAveragePool '" + node->Name() + "': unresolved input or unsupported output type");
        return false;
    }

    auto & builder       = context.builder();
    auto & ctx           = context.mlir_context();
    auto   input_et      = mlir::cast<mlir::RankedTensorType>(input.getType()).getElementType();
    auto   output_et     = output_type.getElementType();
    auto   compute_et    = builder.getF32Type();
    bool   demote_output = output_et.isF16();

    // FP16 accumulation stalls on large spatial dimensions. Accumulate the
    // unscaled values in FP32, apply the scale once, and demote only at output.
    llvm::SmallVector<int64_t> reduced_shape = { x.Dim()[0], x.Dim()[3] };
    auto                       reduced_type  = mlir::RankedTensorType::get(reduced_shape, compute_et);
    mlir::Value                reduced_init  = context.MakeEmpty(reduced_type);
    auto                       zero_attr     = builder.getFloatAttr(compute_et, 0.0);
    auto                       zero = builder.create<mlir::arith::ConstantOp>(context.loc(), compute_et, zero_attr);
    reduced_init                    = builder
                       .create<mlir::linalg::FillOp>(context.loc(), mlir::TypeRange{ reduced_type },
                                                     mlir::ValueRange{ zero }, mlir::ValueRange{ reduced_init })
                       .getResult(0);

    // Scale as a 0-D tensor<f32> so it can be passed as a linalg.generic
    // operand. A scalar arith.constant referenced from the body would be
    // hoisted by the canonicalizer and break assume_const_scope isolation.
    auto scale       = 1.0 / static_cast<double>(x.Dim()[1] * x.Dim()[2]);
    auto scalar_type = mlir::RankedTensorType::get({}, compute_et);
    auto scale_attr  = mlir::DenseElementsAttr::get(scalar_type, builder.getFloatAttr(compute_et, scale));
    auto scale_value = builder.create<mlir::arith::ConstantOp>(context.loc(), scalar_type, scale_attr);

    // Affine maps (4 dims: N, H, W, C):
    //   input  (d0, d1, d2, d3) -> (d0, d1, d2, d3)
    //   output (d0, d1, d2, d3) -> (d0, d3)
    // Iterators: parallel, reduction, reduction, parallel.
    auto input_map  = mlir::AffineMap::getMultiDimIdentityMap(4, &ctx);
    auto output_map = mlir::AffineMap::get(
        /*dimCount=*/4, /*symbolCount=*/0, { mlir::getAffineDimExpr(0, &ctx), mlir::getAffineDimExpr(3, &ctx) }, &ctx);
    llvm::SmallVector<mlir::AffineMap, 2>           maps{ input_map, output_map };
    llvm::SmallVector<mlir::utils::IteratorType, 4> iterators{
        mlir::utils::IteratorType::parallel,   // N
        mlir::utils::IteratorType::reduction,  // H
        mlir::utils::IteratorType::reduction,  // W
        mlir::utils::IteratorType::parallel,   // C
    };

    auto reduce = builder.create<mlir::linalg::GenericOp>(context.loc(node->Name()), mlir::TypeRange{ reduced_type },
                                                          mlir::ValueRange{ input }, mlir::ValueRange{ reduced_init },
                                                          llvm::ArrayRef<mlir::AffineMap>{ maps }, iterators);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        mlir::Block *                   body =
            builder.createBlock(&reduce.getRegion(), {}, { input_et, compute_et }, { context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        mlir::Value input_value = body->getArgument(0);
        if (input_et.isF16()) {
            input_value = builder.create<mlir::arith::ExtFOp>(context.loc(), compute_et, input_value);
        }
        auto sum = builder.create<mlir::arith::AddFOp>(context.loc(), input_value, body->getArgument(1));
        builder.create<mlir::linalg::YieldOp>(context.loc(), sum.getResult());
    }

    auto                                            reduced_identity = mlir::AffineMap::getMultiDimIdentityMap(2, &ctx);
    auto                                            reduced_scalar   = mlir::AffineMap::get(2, 0, {}, &ctx);
    llvm::SmallVector<mlir::utils::IteratorType, 2> reduced_parallel{
        mlir::utils::IteratorType::parallel,
        mlir::utils::IteratorType::parallel,
    };
    auto scaled = builder.create<mlir::linalg::GenericOp>(
        context.loc(node->Name()), mlir::TypeRange{ reduced_type },
        mlir::ValueRange{ reduce.getResult(0), scale_value }, mlir::ValueRange{ context.MakeEmpty(reduced_type) },
        llvm::ArrayRef<mlir::AffineMap>{ reduced_identity, reduced_scalar, reduced_identity }, reduced_parallel);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        mlir::Block * body = builder.createBlock(&scaled.getRegion(), {}, { compute_et, compute_et, compute_et },
                                                 { context.loc(), context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        auto value = builder.create<mlir::arith::MulFOp>(context.loc(), body->getArgument(0), body->getArgument(1));
        builder.create<mlir::linalg::YieldOp>(context.loc(), value.getResult());
    }

    mlir::Value reduced_result = scaled.getResult(0);
    if (demote_output) {
        auto output_reduced_type = mlir::RankedTensorType::get(reduced_shape, output_et);
        auto identity            = mlir::AffineMap::getMultiDimIdentityMap(2, &ctx);
        llvm::SmallVector<mlir::utils::IteratorType, 2> parallel_iters{
            mlir::utils::IteratorType::parallel,
            mlir::utils::IteratorType::parallel,
        };
        auto demote = builder.create<mlir::linalg::GenericOp>(
            context.LocForOutputs(node), mlir::TypeRange{ output_reduced_type }, mlir::ValueRange{ reduced_result },
            mlir::ValueRange{ context.MakeEmpty(output_reduced_type) },
            llvm::ArrayRef<mlir::AffineMap>{ identity, identity }, parallel_iters);
        mlir::OpBuilder::InsertionGuard guard(builder);
        mlir::Block *                   body =
            builder.createBlock(&demote.getRegion(), {}, { compute_et, output_et }, { context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        auto value = builder.create<mlir::arith::TruncFOp>(context.loc(), output_et, body->getArgument(0));
        builder.create<mlir::linalg::YieldOp>(context.loc(), value.getResult());
        reduced_result = demote.getResult(0);
    }

    llvm::SmallVector<mlir::ReassociationIndices> reassociation = {
        { 0 },
        { 1, 2, 3 }
    };
    auto expanded = builder.create<mlir::tensor::ExpandShapeOp>(context.LocForOutputs(node), output_type,
                                                                reduced_result, reassociation);
    context.BindValue(y.Name(), expanded.getResult());
    return true;
}

}  // namespace spacemit::backend
