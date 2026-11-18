// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/mlir/spine_mlir_max_pool_lowering.h"

#include "backend/mlir/spine_mlir_attributes.h"
#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace {

mlir::Value PadSpatialNhwcWithLowest(SpineMlirLoweringContext & context,
                                     mlir::Value                src,
                                     llvm::ArrayRef<int64_t>    pad_begin,
                                     llvm::ArrayRef<int64_t>    pad_end) {
    bool needs_padding = false;
    for (size_t i = 0; i < pad_begin.size(); ++i) {
        needs_padding |= pad_begin[i] != 0 || pad_end[i] != 0;
    }
    if (!needs_padding) {
        return src;
    }

    auto    src_type = mlir::cast<mlir::RankedTensorType>(src.getType());
    auto    et       = mlir::cast<mlir::FloatType>(src_type.getElementType());
    int64_t rank     = src_type.getRank();

    llvm::SmallVector<int64_t> low(rank, 0);
    llvm::SmallVector<int64_t> high(rank, 0);
    llvm::ArrayRef<int64_t>    in_shape = src_type.getShape();
    llvm::SmallVector<int64_t> out_shape(in_shape.begin(), in_shape.end());
    for (size_t i = 0; i < pad_begin.size(); ++i) {
        low[i + 1]  = pad_begin[i];
        high[i + 1] = pad_end[i];
        if (out_shape[i + 1] != mlir::ShapedType::kDynamic) {
            out_shape[i + 1] += pad_begin[i] + pad_end[i];
        }
    }

    auto result_type = mlir::RankedTensorType::get(out_shape, et);

    // Avoid tensor.pad with a region body that yields arith.constant — the
    // FoldAssumeConstSubgraphsPass in spine-mlir clones the pad op into an
    // assume_const_scope region (IsolatedFromAbove) but the canonicalizer
    // hoists arith.constant out of the pad region to function scope, breaking
    // region isolation. Build the padded tensor via linalg.fill (with -inf
    // for max-pool identity) + tensor.insert_slice: all operands live in the
    // parent block and are collected into the constant subgraph by the fold
    // pass. Same pattern as SpineMlirBuilder::PadSpatialNhwc.
    auto        lowest_attr = context.builder().getFloatAttr(et, -std::numeric_limits<double>::infinity());
    mlir::Value lowest      = context.builder().create<mlir::arith::ConstantOp>(context.loc(), et, lowest_attr);
    mlir::Value empty_padded =
        context.builder().create<mlir::tensor::EmptyOp>(context.loc(), result_type.getShape(), et);
    mlir::Value filled = context.builder()
                             .create<mlir::linalg::FillOp>(context.loc(), mlir::TypeRange{ result_type },
                                                           mlir::ValueRange{ lowest }, mlir::ValueRange{ empty_padded })
                             .getResult(0);

    llvm::SmallVector<mlir::OpFoldResult> offsets(rank, context.builder().getIndexAttr(0));
    llvm::SmallVector<mlir::OpFoldResult> sizes;
    llvm::SmallVector<mlir::OpFoldResult> strides(rank, context.builder().getIndexAttr(1));
    for (int64_t i = 0; i < rank; ++i) {
        if (low[i] != 0) {
            offsets[i] = context.builder().getIndexAttr(low[i]);
        }
        sizes.push_back(context.builder().getIndexAttr(in_shape[i]));
    }

    auto insert =
        context.builder().create<mlir::tensor::InsertSliceOp>(context.loc(), src, filled, offsets, sizes, strides);
    return insert.getResult();
}

}  // namespace

bool SpineMlirMaxPoolLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr || node->InputCount() != 1 || node->OutputCount() != 1) {
        context.SetError("MaxPool '" + node->Name() + "': only one data input and one value output are supported");
        return false;
    }

    auto & x = node->Input(0);
    auto & y = node->Output(0);
    if (x.Dim().size() != 4 || y.Dim().size() != 4) {
        context.SetError("MaxPool '" + node->Name() + "': only rank-4 NHWC tensors are supported");
        return false;
    }
    if (x.Type() != SpineDType::kFloat16 && x.Type() != SpineDType::kFloat32) {
        context.SetError("MaxPool '" + node->Name() + "': only float16 and float32 are supported");
        return false;
    }
    if (x.Type() != y.Type()) {
        context.SetError("MaxPool '" + node->Name() + "': input and output element types must match");
        return false;
    }
    if (MlirNodeAttributes::GetAutoPad(node) != ::spacemit::utils::AutoPadType::NOTSET &&
        MlirNodeAttributes::GetAutoPad(node) != ::spacemit::utils::AutoPadType::VALID) {
        context.SetError("MaxPool '" + node->Name() + "': only explicit pads (auto_pad NOTSET/VALID) are supported");
        return false;
    }
    if (MlirNodeAttributes::GetAttributes(node, "ceil_mode", std::optional<int64_t>{ 0 }) != 0 ||
        MlirNodeAttributes::GetAttributes(node, "storage_order", std::optional<int64_t>{ 0 }) != 0) {
        context.SetError("MaxPool '" + node->Name() + "': ceil_mode and non-default storage_order are not supported");
        return false;
    }

    SpineDims kernel = MlirNodeAttributes::GetKernelShape(node);
    if (kernel.size() != 2 || kernel[0] <= 0 || kernel[1] <= 0) {
        context.SetError("MaxPool '" + node->Name() + "': kernel_shape must contain two positive dimensions");
        return false;
    }
    size_t    spatial_rank = static_cast<size_t>(2);
    SpineDims strides      = MlirNodeAttributes::GetStrides(node, spatial_rank);
    SpineDims dilations    = MlirNodeAttributes::GetDilations(node, spatial_rank);
    SpineDims pads         = MlirNodeAttributes::GetPads(node, spatial_rank);
    if (strides.size() != 2 || dilations.size() != 2 || pads.size() != 4 || strides[0] <= 0 || strides[1] <= 0 ||
        dilations[0] <= 0 || dilations[1] <= 0 ||
        std::any_of(pads.begin(), pads.end(), [](int64_t pad) { return pad < 0; })) {
        context.SetError("MaxPool '" + node->Name() + "': invalid strides, dilations, or pads");
        return false;
    }

    mlir::Value input       = context.ValueOf(x.Name());
    auto        output_type = context.TensorType(y.Dim(), y.Type());
    if (!input || !output_type) {
        context.SetError("MaxPool '" + node->Name() + "': unresolved input or unsupported output type");
        return false;
    }

    input                   = PadSpatialNhwcWithLowest(context, input, { pads[0], pads[1] }, { pads[2], pads[3] });
    mlir::Type  et          = output_type.getElementType();
    mlir::Value window      = context.builder().create<mlir::tensor::EmptyOp>(context.loc(), kernel, et);
    mlir::Value empty       = context.MakeEmpty(output_type);
    auto        lowest_attr = context.builder().getFloatAttr(et, -std::numeric_limits<double>::infinity());
    mlir::Value lowest      = context.builder().create<mlir::arith::ConstantOp>(context.loc(), et, lowest_attr);
    mlir::Value init        = context.builder()
                           .create<mlir::linalg::FillOp>(context.loc(), mlir::TypeRange{ output_type },
                                                         mlir::ValueRange{ lowest }, mlir::ValueRange{ empty })
                           .getResult(0);

    auto strides_attr   = context.builder().getI64TensorAttr(strides);
    auto dilations_attr = context.builder().getI64TensorAttr(dilations);
    auto pool           = context.builder().create<mlir::linalg::PoolingNhwcMaxOp>(
        context.LocForOutputs(node), mlir::TypeRange{ output_type }, mlir::ValueRange{ input, window },
        mlir::ValueRange{ init }, strides_attr, dilations_attr);
    context.BindValue(y.Name(), pool.getResult(0));
    return true;
}

}  // namespace spacemit::backend
