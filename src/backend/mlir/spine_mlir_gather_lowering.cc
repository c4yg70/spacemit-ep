// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_gather_lowering.h"

#include "backend/mlir/spine_mlir_attributes.h"
#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"

#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

// Initializer-backed scalar Gather becomes a static slice and an identity copy.
// The generic fallback keeps data-dependent addressing inside its body.
bool SpineMlirGatherLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr || node->InputCount() < 2 || node->OutputCount() != 1) {
        context.SetError("Gather '" + (node ? node->Name() : "") + "': expects data, indices, and one output");
        return false;
    }

    mlir::Value data    = context.ValueOf(node->Input(0).Name());
    mlir::Value indices = context.ValueOf(node->Input(1).Name());
    if (!data || !indices) {
        context.SetError("Gather '" + node->Name() + "': unresolved input SSA value");
        return false;
    }

    auto data_type    = mlir::dyn_cast<mlir::RankedTensorType>(data.getType());
    auto indices_type = mlir::dyn_cast<mlir::RankedTensorType>(indices.getType());
    auto output_type  = context.TensorType(node->Output(0).Dim(), node->Output(0).Type());
    if (!data_type || !indices_type || !output_type) {
        context.SetError("Gather '" + node->Name() + "': requires ranked tensors");
        return false;
    }
    if (!data_type.hasStaticShape() || !output_type.hasStaticShape()) {
        context.SetError("Gather '" + node->Name() + "': requires static shapes");
        return false;
    }
    // The ViT model extracts the CLS token with a Gather whose index is a
    // single scalar constant. ONNX stores that index as a rank-0 tensor, but
    // the EP may materialise it as a rank-1 tensor with a single element.
    // Accept both: the "scalar" contract is that the index selects exactly one
    // position and the output rank equals data_rank - 1.
    int64_t indices_elems = 1;
    for (int64_t d = 0; d < indices_type.getRank(); ++d) {
        indices_elems *= indices_type.getDimSize(d);
    }
    if (indices_type.getRank() > 1 || indices_elems != 1) {
        context.SetError("Gather '" + node->Name() + "': only single-element (scalar) indices are supported, got " +
                         std::to_string(indices_type.getRank()) + "-D indices with " + std::to_string(indices_elems) +
                         " elements");
        return false;
    }

    const int64_t data_rank = data_type.getRank();
    int64_t       axis      = MlirNodeAttributes::GetAxis(node, 0);
    if (axis < -data_rank || axis >= data_rank) {
        context.SetError("Gather '" + node->Name() + "': axis is out of range");
        return false;
    }
    if (axis < 0) {
        axis += data_rank;
    }
    if (output_type.getRank() != data_rank - 1) {
        context.SetError("Gather '" + node->Name() + "': output rank must equal data_rank - 1 for scalar indices");
        return false;
    }

    auto &        builder     = context.builder();
    auto          loc         = context.LocForOutputs(node);
    auto &        ctx         = context.mlir_context();
    mlir::Type    idx_ty      = builder.getIndexType();
    const int64_t output_rank = output_type.getRank();

    int64_t constant_index;
    if (context.ReadScalarInitializer(*node, 1, constant_index)) {
        const int64_t axis_size = data_type.getDimSize(axis);
        if (constant_index < 0) {
            constant_index += axis_size;
        }
        if (constant_index < 0 || constant_index >= axis_size) {
            context.SetError("Gather '" + node->Name() + "': initializer index is out of range");
            return false;
        }

        llvm::SmallVector<mlir::OpFoldResult> offsets;
        llvm::SmallVector<mlir::OpFoldResult> sizes;
        llvm::SmallVector<mlir::OpFoldResult> strides;
        for (int64_t dim = 0; dim < data_rank; ++dim) {
            offsets.push_back(builder.getIndexAttr(dim == axis ? constant_index : 0));
            sizes.push_back(builder.getIndexAttr(dim == axis ? 1 : data_type.getDimSize(dim)));
            strides.push_back(builder.getIndexAttr(1));
        }
        auto slice = builder.create<mlir::tensor::ExtractSliceOp>(loc, output_type, data, offsets, sizes, strides);

        // Materialize an output buffer using identity indexing so the copy can fuse.
        auto identity = mlir::AffineMap::getMultiDimIdentityMap(output_rank, &ctx);
        llvm::SmallVector<mlir::utils::IteratorType> iterators(output_rank, mlir::utils::IteratorType::parallel);
        auto                                         copy = builder.create<mlir::linalg::GenericOp>(
            loc, mlir::TypeRange{ output_type }, mlir::ValueRange{ slice.getResult() },
            mlir::ValueRange{ context.MakeEmpty(output_type) }, llvm::ArrayRef<mlir::AffineMap>{ identity, identity },
            iterators, [](mlir::OpBuilder & b, mlir::Location l, mlir::ValueRange args) {
                b.create<mlir::linalg::YieldOp>(l, args.front());
            });
        context.BindValue(node->Output(0).Name(), copy.getResult(0));
        return true;
    }

    // The scalar index comes from a tensor_ext.assume_const value. Extracting
    // it to a bare `index` in the parent block would let FoldAssumeConstSubgraphs
    // pull that scalar across an assume_const_scope boundary, which requires the
    // yielded value to be a ranked tensor. Instead, drive a linalg.generic whose
    // ins operand is the (constant) indices tensor: the constant stays in tensor
    // form (a legal scope result) and all scalar index arithmetic happens inside
    // the generic body, which is not IsolatedFromAbove and may reference `data`.
    llvm::SmallVector<mlir::AffineExpr> indices_result_exprs;
    if (indices_type.getRank() == 1) {
        // Single-element rank-1 indices: always read element 0.
        indices_result_exprs.push_back(mlir::getAffineConstantExpr(0, &ctx));
    }
    auto indices_map = mlir::AffineMap::get(output_rank, 0, indices_result_exprs, &ctx);

    // Keep the dynamic data tensor as an explicit generic input. Otherwise the
    // constant-derived analysis sees only `indices` and the empty output init,
    // incorrectly outlines this whole generic into assume_const_scope. The
    // all-zero map is only a dependency marker; the body accesses `data` with
    // the gathered coordinates below.
    llvm::SmallVector<mlir::AffineExpr>   data_exprs(data_rank, mlir::getAffineConstantExpr(0, &ctx));
    auto                                  data_map   = mlir::AffineMap::get(output_rank, 0, data_exprs, &ctx);
    auto                                  output_map = mlir::AffineMap::getMultiDimIdentityMap(output_rank, &ctx);
    llvm::SmallVector<mlir::AffineMap, 3> maps{ indices_map, data_map, output_map };
    llvm::SmallVector<mlir::utils::IteratorType> iterators(output_rank, mlir::utils::IteratorType::parallel);

    mlir::Value out_init = context.MakeEmpty(output_type);

    auto generic = builder.create<mlir::linalg::GenericOp>(
        loc, mlir::TypeRange{ output_type }, mlir::ValueRange{ indices, data }, mlir::ValueRange{ out_init }, maps,
        iterators, [&](mlir::OpBuilder & b, mlir::Location l, mlir::ValueRange args) {
            mlir::Value idx_elem = args[0];
            mlir::Value idx      = idx_elem.getType().isIndex() ?
                                       idx_elem :
                                       b.create<mlir::arith::IndexCastOp>(l, idx_ty, idx_elem).getResult();

            // Normalise negative index: if idx < 0, add axis_size.
            mlir::Value axis_size = b.create<mlir::arith::ConstantIndexOp>(l, data_type.getDimSize(axis));
            mlir::Value zero_idx  = b.create<mlir::arith::ConstantIndexOp>(l, 0);
            mlir::Value is_neg    = b.create<mlir::arith::CmpIOp>(l, mlir::arith::CmpIPredicate::slt, idx, zero_idx);
            mlir::Value pos_idx   = b.create<mlir::arith::AddIOp>(l, idx, axis_size);
            idx                   = b.create<mlir::arith::SelectOp>(l, is_neg, pos_idx, idx);

            // Build the data coordinates: output dim k maps to data dim k (k < axis)
            // or k+1 (k >= axis); the `axis` data dim uses the gathered index.
            llvm::SmallVector<mlir::Value> coords(data_rank);
            for (int64_t k = 0; k < output_rank; ++k) {
                mlir::Value oi = b.create<mlir::linalg::IndexOp>(l, k);
                int64_t     dd = (k < axis) ? k : k + 1;
                coords[dd]     = oi;
            }
            coords[axis] = idx;

            mlir::Value v = b.create<mlir::tensor::ExtractOp>(l, data, coords);
            b.create<mlir::linalg::YieldOp>(l, v);
        });

    mlir::Value result = generic.getResult(0);

    context.BindValue(node->Output(0).Name(), result);
    return true;
}

}  // namespace spacemit::backend
