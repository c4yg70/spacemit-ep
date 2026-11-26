// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_conv_implementation.h"

#include "backend/mlir/spine_mlir_attributes.h"
#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

mlir::Value CastFloatTensor(SpineMlirLoweringContext & context, mlir::Value input, mlir::Type output_elem_type) {
    auto & builder    = context.builder();
    auto   input_type = mlir::cast<mlir::RankedTensorType>(input.getType());
    if (input_type.getElementType() == output_elem_type) {
        return input;
    }
    auto output_type = mlir::RankedTensorType::get(input_type.getShape(), output_elem_type);
    auto identity    = mlir::AffineMap::getMultiDimIdentityMap(input_type.getRank(), &context.mlir_context());
    llvm::SmallVector<mlir::utils::IteratorType> iterators(input_type.getRank(), mlir::utils::IteratorType::parallel);
    auto                                         cast = builder.create<mlir::linalg::GenericOp>(
        context.loc(), mlir::TypeRange{ output_type }, mlir::ValueRange{ input },
        mlir::ValueRange{ context.MakeEmpty(output_type) }, llvm::ArrayRef<mlir::AffineMap>{ identity, identity },
        iterators);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        auto * body = builder.createBlock(&cast.getRegion(), {}, { input_type.getElementType(), output_elem_type },
                                          { context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        mlir::Value value =
            input_type.getElementType().getIntOrFloatBitWidth() < output_elem_type.getIntOrFloatBitWidth() ?
                builder.create<mlir::arith::ExtFOp>(context.loc(), output_elem_type, body->getArgument(0)).getResult() :
                builder.create<mlir::arith::TruncFOp>(context.loc(), output_elem_type, body->getArgument(0))
                    .getResult();
        builder.create<mlir::linalg::YieldOp>(context.loc(), value);
    }
    return cast.getResult(0);
}

mlir::Value AddChannelBias(SpineMlirLoweringContext & context,
                           mlir::RankedTensorType     output_type,
                           mlir::Value                input,
                           mlir::Value                bias,
                           const SpineNode &          node) {
    auto & builder  = context.builder();
    auto   rank     = output_type.getRank();
    auto   identity = builder.getMultiDimIdentityMap(rank);
    auto   bias_map = mlir::AffineMap::get(rank, 0, { builder.getAffineDimExpr(rank - 1) }, &context.mlir_context());
    llvm::SmallVector<mlir::utils::IteratorType> iterators(rank, mlir::utils::IteratorType::parallel);
    auto                                         biased = builder.create<mlir::linalg::GenericOp>(
        context.loc(node.Name()), mlir::TypeRange{ output_type }, mlir::ValueRange{ input, bias },
        mlir::ValueRange{ context.MakeEmpty(output_type) },
        llvm::ArrayRef<mlir::AffineMap>{ identity, bias_map, identity }, iterators);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        auto                            elem_type = output_type.getElementType();
        auto * body = builder.createBlock(&biased.getRegion(), {}, { elem_type, elem_type, elem_type },
                                          { context.loc(), context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        auto sum = builder.create<mlir::arith::AddFOp>(context.loc(), body->getArgument(0), body->getArgument(1));
        builder.create<mlir::linalg::YieldOp>(context.loc(), sum.getResult());
    }
    return biased.getResult(0);
}

mlir::Value SamplePointwiseInput(SpineMlirLoweringContext & context,
                                 mlir::Value                input,
                                 mlir::RankedTensorType     output_type,
                                 int64_t                    stride_h,
                                 int64_t                    stride_w) {
    if (stride_h == 1 && stride_w == 1) {
        return input;
    }
    auto & ctx          = context.mlir_context();
    auto   input_type   = mlir::cast<mlir::RankedTensorType>(input.getType());
    auto   sampled_type = mlir::RankedTensorType::get(
        { output_type.getDimSize(0), output_type.getDimSize(1), output_type.getDimSize(2), input_type.getDimSize(3) },
        input_type.getElementType());
    auto offsets = mlir::getAsIndexOpFoldResult(&ctx, { 0, 0, 0, 0 });
    auto sizes   = mlir::getAsIndexOpFoldResult(&ctx, sampled_type.getShape());
    auto steps   = mlir::getAsIndexOpFoldResult(&ctx, { 1, stride_h, stride_w, 1 });
    return context.builder().create<mlir::tensor::ExtractSliceOp>(context.loc(), sampled_type, input, offsets, sizes,
                                                                  steps);
}

// Materialize the NHWC convolution windows as [N*OH*OW, KH*KW*IC] with a
// generic op, then multiply the matrix by a transposed filter with a named
// linalg.matmul so the base pipeline can select its packed MMT4D lowering.
mlir::Value EmitIm2ColMatmul(SpineMlirLoweringContext & context,
                             mlir::RankedTensorType     output_type,
                             mlir::Value                input,
                             mlir::Value                filter,
                             int64_t                    stride_h,
                             int64_t                    stride_w,
                             int64_t                    dil_h,
                             int64_t                    dil_w,
                             const SpineNode &          node) {
    auto &  builder     = context.builder();
    auto &  ctx         = context.mlir_context();
    auto    input_type  = mlir::cast<mlir::RankedTensorType>(input.getType());
    auto    filter_type = mlir::cast<mlir::RankedTensorType>(filter.getType());
    auto    elem_type   = input_type.getElementType();
    int64_t n           = output_type.getDimSize(0);
    int64_t oh          = output_type.getDimSize(1);
    int64_t ow          = output_type.getDimSize(2);
    int64_t oc          = output_type.getDimSize(3);
    int64_t kh          = filter_type.getDimSize(1);
    int64_t kw          = filter_type.getDimSize(2);
    int64_t ic          = filter_type.getDimSize(3);
    int64_t m           = n * oh * ow;
    int64_t k           = kh * kw * ic;

    auto        matrix_type = mlir::RankedTensorType::get({ m, k }, elem_type);
    mlir::Value matrix;
    if (kh == 1 && kw == 1) {
        input = SamplePointwiseInput(context, input, output_type, stride_h, stride_w);
        llvm::SmallVector<mlir::ReassociationIndices> dimensions{
            { 0, 1, 2 },
            { 3 }
        };
        matrix = builder.create<mlir::tensor::CollapseShapeOp>(context.loc(), matrix_type, input, dimensions);
    } else {
        auto        d0          = builder.getAffineDimExpr(0);
        auto        d1          = builder.getAffineDimExpr(1);
        auto        batch       = d0.floorDiv(oh * ow);
        auto        spatial     = d0 - batch * (oh * ow);
        auto        out_h       = spatial.floorDiv(ow);
        auto        out_w       = spatial - out_h * ow;
        auto        kernel_h    = d1.floorDiv(kw * ic);
        auto        kernel_tail = d1 - kernel_h * (kw * ic);
        auto        kernel_w    = kernel_tail.floorDiv(ic);
        auto        channel     = kernel_tail - kernel_w * ic;
        // Keep the materialization as a reduction with a single iteration. The
        // base scheduler currently dispatches contractions but does not fuse an
        // all-parallel im2col producer into the following matmul; leaving such a
        // producer at function scope is rejected because it would require an AI
        // core vector context. A unit reduction preserves the exact copy while
        // making this preparation independently dispatchable before the matmul.
        auto        unit_type   = mlir::RankedTensorType::get({ 1 }, elem_type);
        auto        unit_attr   = mlir::DenseElementsAttr::get(unit_type, builder.getFloatAttr(elem_type, 0.0));
        mlir::Value unit        = builder.create<mlir::arith::ConstantOp>(context.loc(), unit_type, unit_attr);
        auto        d2          = builder.getAffineDimExpr(2);
        llvm::SmallVector<mlir::AffineMap, 3> maps{
            mlir::AffineMap::get(
                3, 0, { batch, out_h * stride_h + kernel_h * dil_h, out_w * stride_w + kernel_w * dil_w, channel },
                &ctx),
            mlir::AffineMap::get(3, 0, { d2 }, &ctx),
            mlir::AffineMap::get(3, 0, { d0, d1 }, &ctx),
        };
        llvm::SmallVector<mlir::utils::IteratorType> iterators{
            mlir::utils::IteratorType::parallel,
            mlir::utils::IteratorType::parallel,
            mlir::utils::IteratorType::reduction,
        };
        auto im2col = builder.create<mlir::linalg::GenericOp>(
            context.loc(node.Name()), mlir::TypeRange{ matrix_type }, mlir::ValueRange{ input, unit },
            mlir::ValueRange{ context.MakeEmpty(matrix_type) }, maps, iterators);
        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            auto * body = builder.createBlock(&im2col.getRegion(), {}, { elem_type, elem_type, elem_type },
                                              { context.loc(), context.loc(), context.loc() });
            builder.setInsertionPointToStart(body);
            builder.create<mlir::linalg::YieldOp>(context.loc(), body->getArgument(0));
        }

        matrix = im2col.getResult(0);
    }
    auto filter_matrix_type = mlir::RankedTensorType::get({ oc, k }, elem_type);
    llvm::SmallVector<mlir::ReassociationIndices> filter_reassociation{
        { 0 },
        { 1, 2, 3 }
    };
    mlir::Value filter_matrix =
        builder.create<mlir::tensor::CollapseShapeOp>(context.loc(), filter_matrix_type, filter, filter_reassociation)
            .getResult();
    filter_matrix                  = context.Transpose(filter_matrix, { 1, 0 });
    auto        result_matrix_type = mlir::RankedTensorType::get({ m, oc }, output_type.getElementType());
    mlir::Value result_matrix =
        builder
            .create<mlir::linalg::MatmulOp>(context.loc(node.Name()), mlir::TypeRange{ result_matrix_type },
                                            mlir::ValueRange{ matrix, filter_matrix },
                                            mlir::ValueRange{ context.MakeAccInit(result_matrix_type) })
            .getResult(0);
    return result_matrix;
}

// True depthwise convolution keeps the input and output in NHWC and uses the
// dedicated 2-D named op. ONNX stores its filter as [OC, 1, KH, KW], while
// linalg.depthwise_conv_2d_nhwc_hwc expects [KH, KW, OC].
mlir::Value EmitDepthwiseConv2D(SpineMlirLoweringContext & context,
                                mlir::RankedTensorType     output_type,
                                mlir::Value                input,
                                mlir::Value                filter,
                                int64_t                    stride_h,
                                int64_t                    stride_w,
                                int64_t                    dil_h,
                                int64_t                    dil_w,
                                const SpineNode &          node) {
    auto & builder     = context.builder();
    auto   filter_type = mlir::cast<mlir::RankedTensorType>(filter.getType());
    auto   chw_type =
        mlir::RankedTensorType::get({ filter_type.getDimSize(0), filter_type.getDimSize(2), filter_type.getDimSize(3) },
                                    filter_type.getElementType());
    llvm::SmallVector<mlir::ReassociationIndices> filter_reassociation{
        { 0, 1 },
        { 2 },
        { 3 },
    };
    auto chw = builder.create<mlir::tensor::CollapseShapeOp>(context.loc(), chw_type, filter, filter_reassociation)
                   .getResult();
    auto hwc            = context.Transpose(chw, { 1, 2, 0 });
    auto strides_attr   = builder.getI64TensorAttr({ stride_h, stride_w });
    auto dilations_attr = builder.getI64TensorAttr({ dil_h, dil_w });
    auto conv           = builder.create<mlir::linalg::DepthwiseConv2DNhwcHwcOp>(
        context.loc(node.Name()), mlir::TypeRange{ output_type }, mlir::ValueRange{ input, hwc },
        mlir::ValueRange{ context.MakeAccInit(output_type) }, strides_attr, dilations_attr);
    // The midend uses this tag to select the dedicated depthwise lowering.
    conv->setAttr("spine_implementation", builder.getStringAttr("depthwise"));
    return conv.getResult(0);
}

// Express group convolution as depthwise 3-D convolution by making every
// output channel a depthwise channel. The extra spatial dimension contains
// the input channels belonging to that output channel's original group.
mlir::Value EmitGroupConv2D(SpineMlirLoweringContext & context,
                            mlir::RankedTensorType     output_type,
                            mlir::Value                input,
                            mlir::Value                filter,
                            int64_t                    groups,
                            int64_t                    stride_h,
                            int64_t                    stride_w,
                            int64_t                    dil_h,
                            int64_t                    dil_w,
                            const SpineNode &          node) {
    auto &  builder     = context.builder();
    auto &  ctx         = context.mlir_context();
    auto    input_type  = mlir::cast<mlir::RankedTensorType>(input.getType());
    auto    input_elem  = input_type.getElementType();
    auto    output_elem = output_type.getElementType();
    int64_t n           = input_type.getDimSize(0);
    int64_t h           = input_type.getDimSize(1);
    int64_t w           = input_type.getDimSize(2);
    int64_t oc          = output_type.getDimSize(3);
    int64_t oh          = output_type.getDimSize(1);
    int64_t ow          = output_type.getDimSize(2);
    int64_t d           = input_type.getDimSize(3) / groups;
    int64_t m           = oc / groups;

    auto                                  feature_type = mlir::RankedTensorType::get({ n, oc, d, h, w }, input_elem);
    auto                                  d0           = builder.getAffineDimExpr(0);
    auto                                  d1           = builder.getAffineDimExpr(1);
    auto                                  d2           = builder.getAffineDimExpr(2);
    auto                                  d3           = builder.getAffineDimExpr(3);
    auto                                  d4           = builder.getAffineDimExpr(4);
    llvm::SmallVector<mlir::AffineMap, 2> feature_maps{
        mlir::AffineMap::get(5, 0, { d0, d3, d4, d1.floorDiv(m) * d + d2 }, &ctx),
        mlir::AffineMap::getMultiDimIdentityMap(5, &ctx),
    };
    llvm::SmallVector<mlir::utils::IteratorType> feature_iterators(5, mlir::utils::IteratorType::parallel);
    auto                                         feature = builder.create<mlir::linalg::GenericOp>(
        context.loc(node.Name()), mlir::TypeRange{ feature_type }, mlir::ValueRange{ input },
        mlir::ValueRange{ context.MakeEmpty(feature_type) }, feature_maps, feature_iterators);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        auto *                          body =
            builder.createBlock(&feature.getRegion(), {}, { input_elem, input_elem }, { context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        builder.create<mlir::linalg::YieldOp>(context.loc(), body->getArgument(0));
    }

    auto output3d_type  = mlir::RankedTensorType::get({ n, oc, 1, oh, ow }, output_elem);
    auto strides_attr   = builder.getI64TensorAttr({ 1, stride_h, stride_w });
    auto dilations_attr = builder.getI64TensorAttr({ 1, dil_h, dil_w });
    auto conv           = builder.create<mlir::linalg::DepthwiseConv3DNcdhwCdhwOp>(
        context.loc(node.Name()), mlir::TypeRange{ output3d_type }, mlir::ValueRange{ feature.getResult(0), filter },
        mlir::ValueRange{ context.MakeAccInit(output3d_type) }, strides_attr, dilations_attr);

    auto nchw_type = mlir::RankedTensorType::get({ n, oc, oh, ow }, output_elem);
    llvm::SmallVector<mlir::ReassociationIndices> output_reassociation{
        { 0 },
        { 1, 2 },
        { 3 },
        { 4 },
    };
    auto nchw =
        builder.create<mlir::tensor::CollapseShapeOp>(context.loc(), nchw_type, conv.getResult(0), output_reassociation)
            .getResult();
    return context.Transpose(nchw, { 0, 2, 3, 1 });
}

}  // namespace spacemit::backend
