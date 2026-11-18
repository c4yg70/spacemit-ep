// SPDX-License-Identifier: MIT
#include "utils/utils.h"

#include "backend/mlir/spine_mlir_attributes.h"
#include "backend/mlir/spine_mlir_lowering_context.h"
#include "backend/mlir/spine_mlir_resize_lowering.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

bool SpineMlirResizeLowering::Apply(SpineMlirLoweringContext & c, SpineNode * n) {
    if (!n || n->InputCount() < 1 || n->OutputCount() != 1) {
        c.SetError("Resize: invalid inputs/outputs");
        return false;
    }
    auto x  = c.ValueOf(n->Input(0).Name());
    auto y  = c.TensorType(n->Output(0).Dim(), n->Output(0).Type());
    auto xt = x ? mlir::dyn_cast<mlir::RankedTensorType>(x.getType()) : nullptr;
    if (!x || !xt || !y || !xt.hasStaticShape() || !y.hasStaticShape() || xt.getRank() != 4 || y.getRank() != 4 ||
        xt.getElementType() != y.getElementType()) {
        c.SetError("Resize '" + n->Name() + "': requires matching static rank-4 tensors");
        return false;
    }
    std::string mode  = MlirNodeAttributes::GetAttributes(n, "mode", std::optional<std::string>("nearest"));
    std::string coord = MlirNodeAttributes::GetAttributes(n, "coordinate_transformation_mode",
                                                          std::optional<std::string>("half_pixel"));
    if (mode != "nearest" || (coord != "nearest" && coord != "asymmetric" && coord != "half_pixel")) {
        c.SetError("Resize '" + n->Name() + "': only nearest mode is supported");
        return false;
    }
    auto in = xt.getShape(), out = y.getShape();
    // Spine's convolution layout is NHWC. Keep NCHW support for standalone
    // graphs, but select the layout from the shape: in YOLOv8 the channel
    // dimension is the last one and the two spatial dimensions are doubled.
    bool nhwc = out[0] == in[0] && out[3] == in[3] && out[1] == in[1] * 2 && out[2] == in[2] * 2;
    bool nchw = out[0] == in[0] && out[1] == in[1] && out[2] == in[2] * 2 && out[3] == in[3] * 2;
    if (!nhwc && !nchw) {
        c.SetError("Resize '" + n->Name() + "': only 2x spatial upsampling is supported");
        return false;
    }
    auto &                              b  = c.builder();
    auto                                et = y.getElementType();
    llvm::SmallVector<mlir::AffineExpr> exprs;
    if (nhwc) {
        exprs = { b.getAffineDimExpr(0), b.getAffineDimExpr(1).floorDiv(2), b.getAffineDimExpr(2).floorDiv(2),
                  b.getAffineDimExpr(3) };
    } else {
        exprs = { b.getAffineDimExpr(0), b.getAffineDimExpr(1), b.getAffineDimExpr(2).floorDiv(2),
                  b.getAffineDimExpr(3).floorDiv(2) };
    }
    auto im = mlir::AffineMap::get(4, 0, exprs, &c.mlir_context());
    auto om = mlir::AffineMap::getMultiDimIdentityMap(4, &c.mlir_context());
    auto op = b.create<mlir::linalg::GenericOp>(
        c.loc(n->Name()), mlir::TypeRange{ y }, mlir::ValueRange{ x }, mlir::ValueRange{ c.MakeEmpty(y) },
        llvm::ArrayRef<mlir::AffineMap>{ im, om },
        llvm::SmallVector<mlir::utils::IteratorType>(4, mlir::utils::IteratorType::parallel));
    {
        mlir::OpBuilder::InsertionGuard g(b);
        auto *                          body = b.createBlock(&op.getRegion(), {}, { et, et }, { c.loc(), c.loc() });
        b.setInsertionPointToStart(body);
        b.create<mlir::linalg::YieldOp>(c.loc(), body->getArgument(0));
    }
    c.BindValue(n->Output(0).Name(), op.getResult(0));
    return true;
}
}  // namespace spacemit::backend
