// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_layer_normalization_lowering.h"

#include "backend/mlir/spine_mlir_attributes.h"
#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

// ONNX LayerNormalization: y = (x - mean) / sqrt(var + eps) * scale + bias
// Normalises along [axis, last_dim]. This model always uses axis=-1 (last dim
// only). f16 inputs are promoted to f32 for all reductions and arithmetic for
// accuracy, then demoted back to f16 in the output.
bool SpineMlirLayerNormalizationLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr || node->InputCount() < 2 || node->OutputCount() < 1) {
        context.SetError("LayerNormalization '" + (node ? node->Name() : "") +
                         "': expects input, scale (and optional bias), and at least one output");
        return false;
    }

    mlir::Value input = context.ValueOf(node->Input(0).Name());
    mlir::Value scale = context.ValueOf(node->Input(1).Name());
    if (!input || !scale) {
        context.SetError("LayerNormalization '" + node->Name() + "': unresolved input or scale SSA value");
        return false;
    }
    mlir::Value bias;
    if (node->InputCount() >= 3 && node->Input(2).Exists()) {
        bias = context.ValueOf(node->Input(2).Name());
        if (!bias) {
            context.SetError("LayerNormalization '" + node->Name() + "': unresolved bias SSA value");
            return false;
        }
    }

    auto input_type = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
    auto y_type     = context.TensorType(node->Output(0).Dim(), node->Output(0).Type());
    if (!input_type || !y_type || !input_type.hasStaticShape() || !y_type.hasStaticShape() || input_type != y_type) {
        context.SetError("LayerNormalization '" + node->Name() +
                         "': requires matching static floating-point input and output");
        return false;
    }
    if (!mlir::isa<mlir::FloatType>(input_type.getElementType())) {
        context.SetError("LayerNormalization '" + node->Name() + "': only floating-point inputs are supported");
        return false;
    }

    const int64_t rank = input_type.getRank();
    int64_t       axis = MlirNodeAttributes::GetAxis(node, -1);
    if (axis < -rank || axis >= rank) {
        context.SetError("LayerNormalization '" + node->Name() + "': axis is out of range");
        return false;
    }
    if (axis < 0) {
        axis += rank;
    }
    // Normalisation dimensions are [axis, ..., rank-1].
    const float epsilon = MlirNodeAttributes::GetAttributes(node, "epsilon", std::optional<float>{ 1e-5f });

    auto &     builder = context.builder();
    auto       loc     = context.loc(node->Name());
    mlir::Type elem_ty = input_type.getElementType();
    const bool is_f16  = elem_ty.isF16();
    mlir::Type f32_ty  = builder.getF32Type();
    mlir::Type comp_ty = is_f16 ? f32_ty : elem_ty;

    // Build the "outer" shape (dims 0..axis-1) and the "inner" size (product of dims axis..rank-1).
    llvm::SmallVector<int64_t> outer_shape;
    int64_t                    inner_size = 1;
    for (int64_t d = 0; d < rank; ++d) {
        if (d < axis) {
            outer_shape.push_back(input_type.getDimSize(d));
        } else {
            inner_size *= input_type.getDimSize(d);
        }
    }

    // Maps used in linalg.generic ops.
    auto identity = mlir::AffineMap::getMultiDimIdentityMap(rank, &context.mlir_context());
    // Projected map: keep only outer dims (reduces the normalisation dims).
    llvm::SmallVector<mlir::AffineExpr> outer_exprs;
    for (int64_t d = 0; d < axis; ++d) {
        outer_exprs.push_back(builder.getAffineDimExpr(d));
    }
    auto projected = mlir::AffineMap::get(rank, 0, outer_exprs, &context.mlir_context());

    // Iterator types: parallel for outer dims, reduction for inner dims.
    llvm::SmallVector<mlir::utils::IteratorType> reduce_iters(rank, mlir::utils::IteratorType::parallel);
    for (int64_t d = axis; d < rank; ++d) {
        reduce_iters[d] = mlir::utils::IteratorType::reduction;
    }
    llvm::SmallVector<mlir::utils::IteratorType> parallel_iters(rank, mlir::utils::IteratorType::parallel);

    // Compute types.
    auto comp_type  = mlir::RankedTensorType::get(input_type.getShape(), comp_ty);
    auto outer_type = mlir::RankedTensorType::get(outer_shape, comp_ty);

    // Promote input to f32 if needed.
    mlir::Value x = input;
    if (is_f16) {
        auto upcast = builder.create<mlir::linalg::GenericOp>(
            loc, mlir::TypeRange{ comp_type }, mlir::ValueRange{ input },
            mlir::ValueRange{ context.MakeEmpty(comp_type) }, llvm::ArrayRef<mlir::AffineMap>{ identity, identity },
            llvm::SmallVector<mlir::utils::IteratorType>(rank, mlir::utils::IteratorType::parallel));
        mlir::OpBuilder::InsertionGuard g(builder);
        auto * body = builder.createBlock(&upcast.getRegion(), {}, { elem_ty, comp_ty }, { loc, loc });
        builder.setInsertionPointToStart(body);
        builder.create<mlir::linalg::YieldOp>(
            loc, mlir::ValueRange{ builder.create<mlir::arith::ExtFOp>(loc, comp_ty, body->getArgument(0)) });
        x = upcast.getResult(0);
    }

    auto constant_scalar = [&](double v) -> mlir::Value {
        return builder.create<mlir::arith::ConstantOp>(loc, comp_ty, builder.getFloatAttr(comp_ty, v));
    };
    auto fill_outer = [&](double v) -> mlir::Value {
        auto attr = mlir::DenseElementsAttr::get(outer_type, builder.getFloatAttr(comp_ty, v));
        return builder.create<mlir::arith::ConstantOp>(loc, outer_type, attr);
    };

    // ── Step 1: mean = sum(x) / N ──────────────────────────────────────────
    auto sum_result = [&]() -> mlir::Value {
        auto op = builder.create<mlir::linalg::GenericOp>(
            loc, mlir::TypeRange{ outer_type }, mlir::ValueRange{ x }, mlir::ValueRange{ fill_outer(0.0) },
            llvm::ArrayRef<mlir::AffineMap>{ identity, projected }, reduce_iters);
        mlir::OpBuilder::InsertionGuard g(builder);
        auto * body = builder.createBlock(&op.getRegion(), {}, { comp_ty, comp_ty }, { loc, loc });
        builder.setInsertionPointToStart(body);
        builder.create<mlir::linalg::YieldOp>(loc, mlir::ValueRange{ builder.create<mlir::arith::AddFOp>(
                                                       loc, body->getArgument(0), body->getArgument(1)) });
        return op.getResult(0);
    }();
    mlir::Value inv_n = constant_scalar(1.0 / static_cast<double>(inner_size));
    // mean[outer] = sum[outer] * inv_n
    auto        mean  = [&]() -> mlir::Value {
        auto op = builder.create<mlir::linalg::GenericOp>(
            loc, mlir::TypeRange{ outer_type }, mlir::ValueRange{ sum_result },
            mlir::ValueRange{ context.MakeEmpty(outer_type) },
            llvm::ArrayRef<mlir::AffineMap>{
                mlir::AffineMap::getMultiDimIdentityMap(static_cast<unsigned>(axis), &context.mlir_context()),
                mlir::AffineMap::getMultiDimIdentityMap(static_cast<unsigned>(axis), &context.mlir_context()) },
            llvm::SmallVector<mlir::utils::IteratorType>(axis, mlir::utils::IteratorType::parallel));
        mlir::OpBuilder::InsertionGuard g(builder);
        auto * body = builder.createBlock(&op.getRegion(), {}, { comp_ty, comp_ty }, { loc, loc });
        builder.setInsertionPointToStart(body);
        builder.create<mlir::linalg::YieldOp>(
            loc, mlir::ValueRange{ builder.create<mlir::arith::MulFOp>(loc, body->getArgument(0), inv_n) });
        return op.getResult(0);
    }();

    // ── Step 2: var = sum((x - mean)^2) / N ───────────────────────────────
    auto var_sum = [&]() -> mlir::Value {
        auto op = builder.create<mlir::linalg::GenericOp>(
            loc, mlir::TypeRange{ outer_type }, mlir::ValueRange{ x, mean }, mlir::ValueRange{ fill_outer(0.0) },
            llvm::ArrayRef<mlir::AffineMap>{ identity, projected, projected }, reduce_iters);
        mlir::OpBuilder::InsertionGuard g(builder);
        auto * body = builder.createBlock(&op.getRegion(), {}, { comp_ty, comp_ty, comp_ty }, { loc, loc, loc });
        builder.setInsertionPointToStart(body);
        mlir::Value diff = builder.create<mlir::arith::SubFOp>(loc, body->getArgument(0), body->getArgument(1));
        mlir::Value sq   = builder.create<mlir::arith::MulFOp>(loc, diff, diff);
        builder.create<mlir::linalg::YieldOp>(
            loc, mlir::ValueRange{ builder.create<mlir::arith::AddFOp>(loc, sq, body->getArgument(2)) });
        return op.getResult(0);
    }();

    // inv_std = 1 / sqrt(var/N + eps)
    auto inv_std = [&]() -> mlir::Value {
        mlir::Value eps_val = constant_scalar(static_cast<double>(epsilon));
        auto        op      = builder.create<mlir::linalg::GenericOp>(
            loc, mlir::TypeRange{ outer_type }, mlir::ValueRange{ var_sum },
            mlir::ValueRange{ context.MakeEmpty(outer_type) },
            llvm::ArrayRef<mlir::AffineMap>{
                mlir::AffineMap::getMultiDimIdentityMap(static_cast<unsigned>(axis), &context.mlir_context()),
                mlir::AffineMap::getMultiDimIdentityMap(static_cast<unsigned>(axis), &context.mlir_context()) },
            llvm::SmallVector<mlir::utils::IteratorType>(axis, mlir::utils::IteratorType::parallel));
        mlir::OpBuilder::InsertionGuard g(builder);
        auto * body = builder.createBlock(&op.getRegion(), {}, { comp_ty, comp_ty }, { loc, loc });
        builder.setInsertionPointToStart(body);
        mlir::Value var_n = builder.create<mlir::arith::MulFOp>(loc, body->getArgument(0), inv_n);
        mlir::Value var_e = builder.create<mlir::arith::AddFOp>(loc, var_n, eps_val);
        mlir::Value rsqrt = builder.create<mlir::math::RsqrtOp>(loc, var_e);
        builder.create<mlir::linalg::YieldOp>(loc, mlir::ValueRange{ rsqrt });
        return op.getResult(0);
    }();

    // ── Step 3: y = (x - mean) * inv_std * scale + bias ───────────────────
    // scale and bias are f16 (same as input); promote them to comp_ty.
    auto promote = [&](mlir::Value v) -> mlir::Value {
        if (!is_f16) {
            return v;
        }
        auto vt    = mlir::cast<mlir::RankedTensorType>(v.getType());
        auto cvt   = mlir::RankedTensorType::get(vt.getShape(), comp_ty);
        auto rank_ = static_cast<unsigned>(vt.getRank());
        auto id_   = mlir::AffineMap::getMultiDimIdentityMap(rank_, &context.mlir_context());
        llvm::SmallVector<mlir::utils::IteratorType> iters_(rank_, mlir::utils::IteratorType::parallel);
        auto op = builder.create<mlir::linalg::GenericOp>(loc, mlir::TypeRange{ cvt }, mlir::ValueRange{ v },
                                                          mlir::ValueRange{ context.MakeEmpty(cvt) },
                                                          llvm::ArrayRef<mlir::AffineMap>{ id_, id_ }, iters_);
        mlir::OpBuilder::InsertionGuard g(builder);
        auto                            et   = mlir::cast<mlir::RankedTensorType>(v.getType()).getElementType();
        auto *                          body = builder.createBlock(&op.getRegion(), {}, { et, comp_ty }, { loc, loc });
        builder.setInsertionPointToStart(body);
        builder.create<mlir::linalg::YieldOp>(
            loc, mlir::ValueRange{ builder.create<mlir::arith::ExtFOp>(loc, comp_ty, body->getArgument(0)) });
        return op.getResult(0);
    };
    mlir::Value scale_f32 = promote(scale);
    mlir::Value bias_f32  = bias ? promote(bias) : mlir::Value{};

    // scale and bias have rank 1 along the normalised dims. Build their maps.
    // For axis=rank-1, scale has shape [input_type.getDimSize(rank-1)] and maps to the last dim.
    auto                                scale_type = mlir::cast<mlir::RankedTensorType>(scale_f32.getType());
    unsigned                            scale_rank = scale_type.getRank();
    // Map scale_rank dims onto the last scale_rank dims of the input.
    llvm::SmallVector<mlir::AffineExpr> scale_exprs;
    for (unsigned i = 0; i < scale_rank; ++i) {
        scale_exprs.push_back(builder.getAffineDimExpr(axis + static_cast<int64_t>(i)));
    }
    auto scale_map = mlir::AffineMap::get(rank, 0, scale_exprs, &context.mlir_context());

    // Build the normalisation body inputs.
    llvm::SmallVector<mlir::Value>     norm_inputs = { x, mean, inv_std, scale_f32 };
    llvm::SmallVector<mlir::AffineMap> norm_maps   = { identity, projected, projected, scale_map };
    if (bias_f32) {
        auto                                bias_type = mlir::cast<mlir::RankedTensorType>(bias_f32.getType());
        unsigned                            bias_rank = bias_type.getRank();
        llvm::SmallVector<mlir::AffineExpr> bias_exprs;
        for (unsigned i = 0; i < bias_rank; ++i) {
            bias_exprs.push_back(builder.getAffineDimExpr(axis + static_cast<int64_t>(i)));
        }
        norm_maps.push_back(mlir::AffineMap::get(rank, 0, bias_exprs, &context.mlir_context()));
        norm_inputs.push_back(bias_f32);
    }
    norm_maps.push_back(identity);

    auto norm = builder.create<mlir::linalg::GenericOp>(loc, mlir::TypeRange{ comp_type }, norm_inputs,
                                                        mlir::ValueRange{ context.MakeEmpty(comp_type) },
                                                        llvm::ArrayRef<mlir::AffineMap>{ norm_maps }, parallel_iters);
    {
        mlir::OpBuilder::InsertionGuard   g(builder);
        size_t                            n_args = norm_inputs.size() + 1;  // +1 for init
        llvm::SmallVector<mlir::Type>     arg_tys(n_args, comp_ty);
        llvm::SmallVector<mlir::Location> arg_locs(n_args, loc);
        auto *                            body = builder.createBlock(&norm.getRegion(), {}, arg_tys, arg_locs);
        builder.setInsertionPointToStart(body);
        mlir::Value xi    = body->getArgument(0);
        mlir::Value mi    = body->getArgument(1);
        mlir::Value inv_s = body->getArgument(2);
        mlir::Value sc    = body->getArgument(3);
        mlir::Value normalized =
            builder.create<mlir::arith::MulFOp>(loc, builder.create<mlir::arith::SubFOp>(loc, xi, mi), inv_s);
        mlir::Value scaled_ = builder.create<mlir::arith::MulFOp>(loc, normalized, sc);
        mlir::Value out;
        if (bias_f32) {
            out = builder.create<mlir::arith::AddFOp>(loc, scaled_, body->getArgument(4));
        } else {
            out = scaled_;
        }
        builder.create<mlir::linalg::YieldOp>(loc, out);
    }
    mlir::Value result = norm.getResult(0);

    // Demote back to f16 if needed.
    if (is_f16) {
        auto out_op = builder.create<mlir::linalg::GenericOp>(
            loc, mlir::TypeRange{ y_type }, mlir::ValueRange{ result }, mlir::ValueRange{ context.MakeEmpty(y_type) },
            llvm::ArrayRef<mlir::AffineMap>{ identity, identity }, parallel_iters);
        mlir::OpBuilder::InsertionGuard g(builder);
        auto * body = builder.createBlock(&out_op.getRegion(), {}, { comp_ty, elem_ty }, { loc, loc });
        builder.setInsertionPointToStart(body);
        builder.create<mlir::linalg::YieldOp>(
            loc, mlir::ValueRange{ builder.create<mlir::arith::TruncFOp>(loc, elem_ty, body->getArgument(0)) });
        result = out_op.getResult(0);
    }

    context.BindValue(node->Output(0).Name(), result);
    return true;
}

}  // namespace spacemit::backend
