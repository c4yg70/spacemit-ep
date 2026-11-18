// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/mlir/spine_mlir_matmul_lowering.h"

#include "backend/mlir/spine_mlir_attributes.h"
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

// ONNX MatMul follows NumPy matmul semantics:
//   - rank 2 x rank 2  -> linalg.matmul
//   - rank 3 x rank 3  -> linalg.batch_matmul  (batch dim must match)
//   - rank N x rank 2 (N>2, batch>1) -> linalg.generic with a shared
//     rank-2 weight and a direct rank-N output
// Only floating-point element types are supported.
namespace {

bool ApplyImpl(SpineMlirLoweringContext & context, SpineNode * node, bool allow_bias) {
    const std::string op_name = node ? node->OpType() : (allow_bias ? "BatchGemm" : "MatMul");
    const bool        valid_input_count =
        node != nullptr && ((allow_bias && (node->InputCount() == 2 || node->InputCount() == 3)) ||
                            (!allow_bias && node->InputCount() == 2));
    if (!valid_input_count || node->OutputCount() != 1) {
        context.SetError(op_name + " '" + (node ? node->Name() : "") +
                         (allow_bias ? "': expects two inputs, optional bias, and one output" :
                                       "': expects two inputs and one output"));
        return false;
    }

    mlir::Value a = context.ValueOf(node->Input(0).Name());
    mlir::Value b = context.ValueOf(node->Input(1).Name());
    mlir::Value bias;
    if (allow_bias && node->InputCount() == 3) {
        bias = context.ValueOf(node->Input(2).Name());
        if (!bias) {
            context.SetError(op_name + " '" + node->Name() + "': unresolved bias SSA value");
            return false;
        }
    }
    if (!a || !b) {
        context.SetError(op_name + " '" + node->Name() + "': unresolved input SSA value");
        return false;
    }

    auto a_type = mlir::dyn_cast<mlir::RankedTensorType>(a.getType());
    auto b_type = mlir::dyn_cast<mlir::RankedTensorType>(b.getType());
    auto y_type = context.TensorType(node->Output(0).Dim(), node->Output(0).Type());
    if (!a_type || !b_type || !y_type) {
        context.SetError(op_name + " '" + node->Name() + "': requires ranked tensors");
        return false;
    }
    if (!a_type.hasStaticShape() || !b_type.hasStaticShape() || !y_type.hasStaticShape()) {
        context.SetError(op_name + " '" + node->Name() + "': requires static shapes");
        return false;
    }
    if (!mlir::isa<mlir::FloatType>(y_type.getElementType())) {
        context.SetError(op_name + " '" + node->Name() + "': only floating-point element types are supported");
        return false;
    }
    if (a_type.getElementType() != y_type.getElementType() || b_type.getElementType() != y_type.getElementType()) {
        context.SetError(op_name + " '" + node->Name() + "': all tensors must share the same element type");
        return false;
    }

    if (allow_bias && bias) {
        auto bias_type = mlir::dyn_cast<mlir::RankedTensorType>(bias.getType());
        if (!bias_type || !bias_type.hasStaticShape() || bias_type.getRank() != 1 ||
            bias_type.getDimSize(0) != y_type.getDimSize(y_type.getRank() - 1) ||
            bias_type.getElementType() != y_type.getElementType()) {
            context.SetError(op_name + " '" + node->Name() +
                             "': bias must be rank-1, match the output last dimension, "
                             "and use the output element type");
            return false;
        }
    }

    const int64_t a_rank = a_type.getRank();
    const int64_t b_rank = b_type.getRank();
    if (a_rank < 2 || b_rank < 2) {
        context.SetError(op_name + " '" + node->Name() + "': inputs must have rank >= 2");
        return false;
    }

    auto &      builder = context.builder();
    auto        loc     = context.LocForOutputs(node);
    mlir::Value result;

    // The TransposeMatMulOptimization graph pass folds a Transpose feeding a
    // MatMul input into a boolean transA/transB attribute on the MatMul, having
    // swapped the last two axes of that Transpose's perm. Undo that here by
    // transposing the affected operand's trailing two axes back to the plain
    // row-major layout expected by linalg.matmul / linalg.batch_matmul.
    const bool trans_a = MlirNodeAttributes::GetAttributes(node, "transA", std::optional<int64_t>(0)) != 0;
    const bool trans_b = MlirNodeAttributes::GetAttributes(node, "transB", std::optional<int64_t>(0)) != 0;
    if (trans_a) {
        std::vector<int64_t> perm(a_rank);
        for (int64_t d = 0; d < a_rank; ++d) {
            perm[d] = d;
        }
        std::swap(perm[a_rank - 2], perm[a_rank - 1]);
        a      = context.Transpose(a, perm);
        a_type = mlir::cast<mlir::RankedTensorType>(a.getType());
    }
    if (trans_b) {
        std::vector<int64_t> perm(b_rank);
        for (int64_t d = 0; d < b_rank; ++d) {
            perm[d] = d;
        }
        std::swap(perm[b_rank - 2], perm[b_rank - 1]);
        b      = context.Transpose(b, perm);
        b_type = mlir::cast<mlir::RankedTensorType>(b.getType());
    }

    // A shared rank-2 weight is indexed by K,N for every batch of A. Emit
    // the full-rank result directly: a materialized weight broadcast grows as
    // batch*K*N, while folding A to 2-D leaves an intermediate allocation
    // that the ref pipeline cannot prove escapes through expand_shape.
    int64_t batch_count = 1;
    for (int64_t d = 0; d < a_rank - 2; ++d) {
        batch_count *= a_type.getDimSize(d);
    }
    if (a_rank > 2 && b_rank == 2 && batch_count > 1) {
        if (b_type.getDimSize(0) != a_type.getDimSize(a_rank - 1) || y_type.getRank() != a_rank ||
            y_type.getDimSize(a_rank - 1) != b_type.getDimSize(1)) {
            context.SetError(op_name + " '" + node->Name() + "': incompatible shared weight or output shape");
            return false;
        }
        auto &                              ctx = context.mlir_context();
        llvm::SmallVector<mlir::AffineExpr> loop_dims;
        for (int64_t d = 0; d <= a_rank; ++d) {
            loop_dims.push_back(mlir::getAffineDimExpr(d, &ctx));
        }
        llvm::SmallVector<mlir::AffineExpr> a_indices(loop_dims.begin(), loop_dims.begin() + a_rank);
        llvm::SmallVector<mlir::AffineExpr> b_indices{ loop_dims[a_rank - 1], loop_dims[a_rank] };
        llvm::SmallVector<mlir::AffineExpr> y_indices(loop_dims.begin(), loop_dims.begin() + a_rank - 1);
        y_indices.push_back(loop_dims[a_rank]);
        llvm::SmallVector<mlir::AffineMap> maps{
            mlir::AffineMap::get(a_rank + 1, 0, a_indices, &ctx),
            mlir::AffineMap::get(a_rank + 1, 0, b_indices, &ctx),
            mlir::AffineMap::get(a_rank + 1, 0, y_indices, &ctx),
        };
        llvm::SmallVector<mlir::utils::IteratorType> iterators(a_rank + 1, mlir::utils::IteratorType::parallel);
        iterators[a_rank - 1] = mlir::utils::IteratorType::reduction;
        auto generic = builder.create<mlir::linalg::GenericOp>(loc, mlir::TypeRange{ y_type }, mlir::ValueRange{ a, b },
                                                               mlir::ValueRange{ context.MakeAccInit(y_type, bias) },
                                                               maps, iterators);
        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            auto *                          body = builder.createBlock(
                &generic.getRegion(), {}, { y_type.getElementType(), y_type.getElementType(), y_type.getElementType() },
                { loc, loc, loc });
            builder.setInsertionPointToStart(body);
            auto product = builder.create<mlir::arith::MulFOp>(loc, body->getArgument(0), body->getArgument(1));
            auto sum     = builder.create<mlir::arith::AddFOp>(loc, product.getResult(), body->getArgument(2));
            builder.create<mlir::linalg::YieldOp>(loc, sum.getResult());
        }
        context.BindValue(node->Output(0).Name(), generic.getResult(0));
        return true;
    }

    if (a_rank == 2 && b_rank == 2) {
        // Simple rank-2 matmul.
        auto init = context.MakeAccInit(y_type, bias);
        auto mm   = builder.create<mlir::linalg::MatmulOp>(loc, mlir::TypeRange{ y_type }, mlir::ValueRange{ a, b },
                                                           mlir::ValueRange{ init });
        result    = mm.getResult(0);
    } else {
        // Batch matmul: normalise A to [batch, M, K] and B to [batch, K, N].
        // For A rank > 3, merge all leading dims into one batch dim.
        auto elem_ty = y_type.getElementType();

        // Flatten A leading dims to [batch, M, K].
        mlir::Value            a3      = a;
        mlir::RankedTensorType a3_type = a_type;
        if (a_rank > 3) {
            // batch = product of all dims except last two
            int64_t batch = 1;
            for (int64_t d = 0; d < a_rank - 2; ++d) {
                batch *= a_type.getDimSize(d);
            }
            int64_t M = a_type.getDimSize(a_rank - 2);
            int64_t K = a_type.getDimSize(a_rank - 1);
            a3_type   = mlir::RankedTensorType::get({ batch, M, K }, elem_ty);
            // Collapse all leading dims into one.
            mlir::ReassociationIndices leading;
            for (int64_t d = 0; d < a_rank - 2; ++d) {
                leading.push_back(d);
            }
            llvm::SmallVector<mlir::ReassociationIndices> reassoc = { leading, { a_rank - 2 }, { a_rank - 1 } };
            a3 = builder.create<mlir::tensor::CollapseShapeOp>(loc, a3_type, a, reassoc).getResult();
        }

        // Flatten B if needed (normally rank 2 or 3).
        mlir::Value            b3      = b;
        mlir::RankedTensorType b3_type = b_type;
        if (b_rank == 2) {
            int64_t batch = a3_type.getDimSize(0);
            // Batch of one: the broadcast buffer is only K * N.
            int64_t K     = b_type.getDimSize(0);
            int64_t N     = b_type.getDimSize(1);
            b3_type       = mlir::RankedTensorType::get({ batch, K, N }, elem_ty);
            auto empty    = builder.create<mlir::tensor::EmptyOp>(loc, llvm::ArrayRef<int64_t>{ batch, K, N }, elem_ty);
            b3            = builder.create<mlir::linalg::BroadcastOp>(loc, b, empty, llvm::ArrayRef<int64_t>{ 0 })
                     .getResults()
                     .front();
        } else if (b_rank > 3) {
            int64_t batch = 1;
            for (int64_t d = 0; d < b_rank - 2; ++d) {
                batch *= b_type.getDimSize(d);
            }
            int64_t K = b_type.getDimSize(b_rank - 2);
            int64_t N = b_type.getDimSize(b_rank - 1);
            b3_type   = mlir::RankedTensorType::get({ batch, K, N }, elem_ty);
            mlir::ReassociationIndices leading;
            for (int64_t d = 0; d < b_rank - 2; ++d) {
                leading.push_back(d);
            }
            llvm::SmallVector<mlir::ReassociationIndices> reassoc = { leading, { b_rank - 2 }, { b_rank - 1 } };
            b3 = builder.create<mlir::tensor::CollapseShapeOp>(loc, b3_type, b, reassoc).getResult();
        }

        // Build the [batch, M, N] output type for batch_matmul.
        int64_t     batch        = a3_type.getDimSize(0);
        int64_t     M            = a3_type.getDimSize(1);
        int64_t     N            = b3_type.getDimSize(2);
        auto        bmm_out_type = mlir::RankedTensorType::get({ batch, M, N }, elem_ty);
        auto        init         = context.MakeAccInit(bmm_out_type, bias);
        auto        bmm          = builder.create<mlir::linalg::BatchMatmulOp>(loc, mlir::TypeRange{ bmm_out_type },
                                                                               mlir::ValueRange{ a3, b3 }, mlir::ValueRange{ init });
        mlir::Value bmm_result   = bmm.getResult(0);

        // Reshape [batch, M, N] back to the original output shape if necessary.
        if (bmm_out_type == y_type) {
            result = bmm_result;
        } else {
            // Expand batch dim back to the leading dims of y_type.
            int64_t                    y_rank = y_type.getRank();
            mlir::ReassociationIndices leading;
            for (int64_t d = 0; d < y_rank - 2; ++d) {
                leading.push_back(d);
            }
            llvm::SmallVector<mlir::ReassociationIndices> reassoc = { leading, { y_rank - 2 }, { y_rank - 1 } };
            result = builder.create<mlir::tensor::ExpandShapeOp>(loc, y_type, bmm_result, reassoc).getResult();
        }
    }

    context.BindValue(node->Output(0).Name(), result);
    return true;
}

}  // namespace

bool SpineMlirMatMulLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    return ApplyImpl(context, node, false);
}

bool SpineMlirMatMulLowering::ApplyWithBias(SpineMlirLoweringContext & context, SpineNode * node) {
    return ApplyImpl(context, node, true);
}

}  // namespace spacemit::backend
