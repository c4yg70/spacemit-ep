// SPDX-License-Identifier: MIT
#include "backend/mlir/spine_mlir_slice_lowering.h"
#include "backend/mlir/spine_mlir_lowering_context.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

bool SpineMlirSliceLowering::Apply(SpineMlirLoweringContext & c, SpineNode * n) {
    if (!n || n->InputCount() < 3 || n->InputCount() > 4 || n->OutputCount() != 1) {
        c.SetError("Slice: invalid inputs/outputs");
        return false;
    }
    auto x  = c.ValueOf(n->Input(0).Name());
    auto xt = x ? mlir::dyn_cast<mlir::RankedTensorType>(x.getType()) : nullptr;
    auto y  = c.TensorType(n->Output(0).Dim(), n->Output(0).Type());
    if (!x || !xt || !y || !xt.hasStaticShape() || !y.hasStaticShape() || xt.getRank() != y.getRank() ||
        xt.getElementType() != y.getElementType()) {
        c.SetError("Slice '" + n->Name() + "': requires matching static tensors");
        return false;
    }
    const int64_t r    = xt.getRank();
    int64_t       axis = -1;
    for (int64_t i = 0; i < r; ++i) {
        if (xt.getDimSize(i) != y.getDimSize(i)) {
            if (axis != -1) {
                c.SetError("Slice '" + n->Name() + "': only one sliced axis is supported");
                return false;
            }
            axis = i;
        }
    }
    if (axis < 0) {
        c.BindValue(n->Output(0).Name(), x);
        return true;
    }
    if (axis != 1 || y.getDimSize(axis) != 2 || xt.getDimSize(axis) != 4) {
        c.SetError("Slice '" + n->Name() + "': only channel [4] to [2] slice is supported");
        return false;
    }
    // Both YOLO slices have shape [4] -> [2], but their starts are 0 and 2.
    // Keep starts as a tensor input to the generic so assume_const folding
    // does not pull a bare index across the constant-scope boundary.
    mlir::Value starts      = c.ValueOf(n->Input(1).Name());
    auto        starts_type = starts ? mlir::dyn_cast<mlir::RankedTensorType>(starts.getType()) : nullptr;
    auto        starts_elem = starts_type ? mlir::dyn_cast<mlir::IntegerType>(starts_type.getElementType()) : nullptr;
    if (!starts_type || !starts_type.hasStaticShape() || starts_type.getRank() > 1 ||
        starts_type.getNumElements() != 1 || !starts_elem ||
        (starts_elem.getWidth() != 32 && starts_elem.getWidth() != 64)) {
        c.SetError("Slice '" + n->Name() + "': requires one int32/int64 start");
        return false;
    }

    auto &                                       b    = c.builder();
    auto &                                       ctx  = c.mlir_context();
    auto                                         loc  = c.loc(n->Name());
    auto                                         zero = mlir::getAffineConstantExpr(0, &ctx);
    llvm::SmallVector<mlir::AffineExpr>          starts_exprs(starts_type.getRank(), zero);
    llvm::SmallVector<mlir::AffineExpr>          data_exprs(r, zero);
    auto                                         starts_map = mlir::AffineMap::get(r, 0, starts_exprs, &ctx);
    auto                                         data_map   = mlir::AffineMap::get(r, 0, data_exprs, &ctx);
    auto                                         output_map = b.getMultiDimIdentityMap(r);
    llvm::SmallVector<mlir::utils::IteratorType> iterators(r, mlir::utils::IteratorType::parallel);

    auto op = b.create<mlir::linalg::GenericOp>(
        loc, mlir::TypeRange{ y }, mlir::ValueRange{ starts, x }, mlir::ValueRange{ c.MakeEmpty(y) },
        llvm::ArrayRef<mlir::AffineMap>{ starts_map, data_map, output_map }, iterators,
        [&](mlir::OpBuilder & body_builder, mlir::Location body_loc, mlir::ValueRange args) {
            mlir::Value start =
                body_builder.create<mlir::arith::IndexCastOp>(body_loc, body_builder.getIndexType(), args[0]);
            mlir::Value                    channel = body_builder.create<mlir::linalg::IndexOp>(body_loc, axis);
            llvm::SmallVector<mlir::Value> coords;
            for (int64_t dim = 0; dim < r; ++dim) {
                coords.push_back(body_builder.create<mlir::linalg::IndexOp>(body_loc, dim));
            }
            coords[axis]      = body_builder.create<mlir::arith::AddIOp>(body_loc, channel, start);
            mlir::Value value = body_builder.create<mlir::tensor::ExtractOp>(body_loc, x, coords);
            body_builder.create<mlir::linalg::YieldOp>(body_loc, value);
        });
    c.BindValue(n->Output(0).Name(), op.getResult(0));
    return true;
}
}  // namespace spacemit::backend
