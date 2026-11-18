// SPDX-License-Identifier: MIT
#include "backend/mlir/spine_mlir_sub_lowering.h"
#include "backend/mlir/spine_mlir_lowering_context.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

namespace {
mlir::AffineMap BroadcastMap(mlir::OpBuilder & b, mlir::MLIRContext & c, llvm::ArrayRef<int64_t> shape, unsigned rank) {
    llvm::SmallVector<mlir::AffineExpr> e;
    for (unsigned i = 0; i < shape.size(); ++i) {
        unsigned d = rank - shape.size() + i;
        e.push_back(shape[i] == 1 ? b.getAffineConstantExpr(0) : b.getAffineDimExpr(d));
    }
    return mlir::AffineMap::get(rank, 0, e, &c);
}

bool Broadcastable(llvm::ArrayRef<int64_t> a, llvm::ArrayRef<int64_t> y) {
    if (a.size() > y.size()) {
        return false;
    }
    for (unsigned i = 0; i < a.size(); ++i) {
        auto yd = y[y.size() - a.size() + i];
        if (a[i] != 1 && a[i] != yd) {
            return false;
        }
    }
    return true;
}
}  // namespace

bool SpineMlirSubLowering::Apply(SpineMlirLoweringContext & c, SpineNode * n) {
    if (!n || n->InputCount() != 2 || n->OutputCount() != 1) {
        c.SetError("Sub: expects two inputs and one output");
        return false;
    }
    auto a = c.ValueOf(n->Input(0).Name()), b = c.ValueOf(n->Input(1).Name());
    auto y  = c.TensorType(n->Output(0).Dim(), n->Output(0).Type());
    auto at = a ? mlir::dyn_cast<mlir::RankedTensorType>(a.getType()) : nullptr;
    auto bt = b ? mlir::dyn_cast<mlir::RankedTensorType>(b.getType()) : nullptr;
    if (!a || !b || !at || !bt || !y || !at.hasStaticShape() || !bt.hasStaticShape() || !y.hasStaticShape() ||
        at.getElementType() != y.getElementType() || bt.getElementType() != y.getElementType() ||
        !Broadcastable(at.getShape(), y.getShape()) || !Broadcastable(bt.getShape(), y.getShape()) ||
        !mlir::isa<mlir::FloatType, mlir::IntegerType>(y.getElementType())) {
        c.SetError("Sub '" + n->Name() + "': unsupported types or broadcast shapes");
        return false;
    }
    auto &   bld = c.builder();
    auto &   ctx = c.mlir_context();
    unsigned r   = y.getRank();
    auto     op  = bld.create<mlir::linalg::GenericOp>(
        c.loc(n->Name()), mlir::TypeRange{ y }, mlir::ValueRange{ a, b }, mlir::ValueRange{ c.MakeEmpty(y) },
        llvm::ArrayRef<mlir::AffineMap>{ BroadcastMap(bld, ctx, at.getShape(), r),
                                              BroadcastMap(bld, ctx, bt.getShape(), r),
                                              mlir::AffineMap::getMultiDimIdentityMap(r, &ctx) },
        llvm::SmallVector<mlir::utils::IteratorType>(r, mlir::utils::IteratorType::parallel));
    {
        mlir::OpBuilder::InsertionGuard g(bld);
        auto *                          body =
            bld.createBlock(&op.getRegion(), {}, { y.getElementType(), y.getElementType(), y.getElementType() },
                            { c.loc(), c.loc(), c.loc() });
        bld.setInsertionPointToStart(body);
        mlir::Value v;
        if (mlir::isa<mlir::FloatType>(y.getElementType())) {
            v = bld.create<mlir::arith::SubFOp>(c.loc(), body->getArgument(0), body->getArgument(1)).getResult();
        } else {
            v = bld.create<mlir::arith::SubIOp>(c.loc(), body->getArgument(0), body->getArgument(1)).getResult();
        }
        bld.create<mlir::linalg::YieldOp>(c.loc(), v);
    }
    c.BindValue(n->Output(0).Name(), op.getResult(0));
    return true;
}
}  // namespace spacemit::backend
