// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/mlir/spine_mlir_conv_lowering.h"

#include "backend/mlir/spine_mlir_conv_implementation.h"

#include "backend/mlir/spine_mlir_attributes.h"
#include "backend/mlir/spine_mlir_implementation_selection.h"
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

using ::spacemit::core::SpineDims;

// K3's native fp16 1x1 contraction consumes subnormal filter values as zero.
// Normalize constant filters before the named convolution without modifying
// the source ONNX initializer.
static mlir::Value FlushF16SubnormalFilter(SpineMlirLoweringContext & context, mlir::Value filter) {
    constexpr double kF16MinNormal = 0x1.0p-14;
    auto &           builder       = context.builder();
    auto             type          = mlir::cast<mlir::RankedTensorType>(filter.getType());
    auto             elem_ty       = type.getElementType();
    auto             map           = mlir::AffineMap::getMultiDimIdentityMap(type.getRank(), &context.mlir_context());
    llvm::SmallVector<mlir::AffineMap, 2>        maps{ map, map };
    llvm::SmallVector<mlir::utils::IteratorType> iterators(type.getRank(), mlir::utils::IteratorType::parallel);
    auto                                         normalized = builder.create<mlir::linalg::GenericOp>(
        context.loc(), mlir::TypeRange{ type }, mlir::ValueRange{ filter }, mlir::ValueRange{ context.MakeEmpty(type) },
        llvm::ArrayRef<mlir::AffineMap>{ maps }, iterators);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        auto *                          body =
            builder.createBlock(&normalized.getRegion(), {}, { elem_ty, elem_ty }, { context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        auto zero = builder.create<mlir::arith::ConstantOp>(context.loc(), elem_ty, builder.getFloatAttr(elem_ty, 0.0));
        auto min_normal = builder.create<mlir::arith::ConstantOp>(context.loc(), elem_ty,
                                                                  builder.getFloatAttr(elem_ty, kF16MinNormal));
        auto magnitude  = builder.create<mlir::math::AbsFOp>(context.loc(), body->getArgument(0));
        auto is_subnormal =
            builder.create<mlir::arith::CmpFOp>(context.loc(), mlir::arith::CmpFPredicate::OLT, magnitude, min_normal);
        auto value = builder.create<mlir::arith::SelectOp>(context.loc(), is_subnormal, zero, body->getArgument(0));
        builder.create<mlir::linalg::YieldOp>(context.loc(), value.getResult());
    }
    return normalized.getResult(0);
}

// Emits a linalg.generic that computes maximumf(input, 0) — the ReLU pattern
// reused from spine_mlir_relu_lowering.cc. ORT's ConvActivationFusion folds a
// standalone Relu into the preceding Conv as an "activation" attribute (the
// fusion keeps op_type "Conv" under kMSInternalNHWCDomain, which the EP still
// recognizes as Conv). Without this helper the fused ReLU would be silently
// dropped, leaving the conv chain linear and driving fp16 values to overflow.
static mlir::Value EmitFusedRelu(SpineMlirLoweringContext & context,
                                 mlir::RankedTensorType     y_type,
                                 mlir::Value                input,
                                 const SpineNode &          node) {
    auto & builder = context.builder();

    mlir::TypedAttr zero_attr        = builder.getFloatAttr(y_type.getElementType(), 0.0);
    auto            scalar_type      = mlir::RankedTensorType::get({}, y_type.getElementType());
    auto            zero_tensor_attr = mlir::DenseElementsAttr::get(scalar_type, zero_attr);
    mlir::Value     zero = builder.create<mlir::arith::ConstantOp>(context.loc(), scalar_type, zero_tensor_attr);
    mlir::Value     init = context.MakeEmpty(y_type);

    auto input_map = mlir::AffineMap::getMultiDimIdentityMap(y_type.getRank(), &context.mlir_context());
    auto zero_map  = mlir::AffineMap::get(y_type.getRank(), 0, {}, &context.mlir_context());
    auto out_map   = mlir::AffineMap::getMultiDimIdentityMap(y_type.getRank(), &context.mlir_context());
    llvm::SmallVector<mlir::AffineMap, 3>        maps{ input_map, zero_map, out_map };
    llvm::SmallVector<mlir::utils::IteratorType> iterators(y_type.getRank(), mlir::utils::IteratorType::parallel);
    auto relu = builder.create<mlir::linalg::GenericOp>(context.loc(node.Name()), mlir::TypeRange{ y_type },
                                                        mlir::ValueRange{ input, zero }, mlir::ValueRange{ init },
                                                        llvm::ArrayRef<mlir::AffineMap>{ maps }, iterators);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        mlir::Block *                   body = builder.createBlock(
            &relu.getRegion(), {}, { y_type.getElementType(), y_type.getElementType(), y_type.getElementType() },
            { context.loc(), context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        mlir::Value cmp =
            builder.create<mlir::arith::MaximumFOp>(context.loc(), body->getArgument(0), body->getArgument(1));
        builder.create<mlir::linalg::YieldOp>(context.loc(), cmp);
    }
    return relu.getResult(0);
}

// Emits a linalg.generic computing minimum(maximum(input, min), max) — the
// Clip pattern. ORT stores [min, max] in the "activation_params" float list.
// On fp16 resnet50, ORT inserts Clip(0, 65504) on conv1 to clamp to fp16 max,
// so dropping it lets the stem output overflow immediately.
//
// The upper bound uses arith.cmpf + arith.select instead of arith.minimumf:
// spine-graph-opt's ref-pipeline drops arith.minimumf entirely (33 → 0 in
// _llvm_dialect.mlir), while select survives. The lower bound keeps
// maximumf because that op is not dropped.
static mlir::Value EmitFusedClip(SpineMlirLoweringContext & context,
                                 mlir::RankedTensorType     y_type,
                                 mlir::Value                input,
                                 float                      clip_min,
                                 float                      clip_max,
                                 const SpineNode &          node) {
    auto & builder = context.builder();
    auto   elem_ty = y_type.getElementType();

    auto        scalar_type = mlir::RankedTensorType::get({}, elem_ty);
    auto        min_attr    = mlir::DenseElementsAttr::get(scalar_type, builder.getFloatAttr(elem_ty, clip_min));
    auto        max_attr    = mlir::DenseElementsAttr::get(scalar_type, builder.getFloatAttr(elem_ty, clip_max));
    mlir::Value min_val     = builder.create<mlir::arith::ConstantOp>(context.loc(), scalar_type, min_attr);
    mlir::Value max_val     = builder.create<mlir::arith::ConstantOp>(context.loc(), scalar_type, max_attr);

    auto id_map  = mlir::AffineMap::getMultiDimIdentityMap(y_type.getRank(), &context.mlir_context());
    auto scl_map = mlir::AffineMap::get(y_type.getRank(), 0, {}, &context.mlir_context());
    llvm::SmallVector<mlir::AffineMap, 3>        lower_maps{ id_map, scl_map, id_map };
    llvm::SmallVector<mlir::utils::IteratorType> iters(y_type.getRank(), mlir::utils::IteratorType::parallel);

    mlir::Value lower_init = context.MakeEmpty(y_type);
    auto        lower      = builder.create<mlir::linalg::GenericOp>(
        context.loc(node.Name()), mlir::TypeRange{ y_type }, mlir::ValueRange{ input, min_val },
        mlir::ValueRange{ lower_init }, llvm::ArrayRef<mlir::AffineMap>{ lower_maps }, iters);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        mlir::Block * body = builder.createBlock(&lower.getRegion(), {}, { elem_ty, elem_ty, elem_ty },
                                                 { context.loc(), context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        mlir::Value v =
            builder.create<mlir::arith::MaximumFOp>(context.loc(), body->getArgument(0), body->getArgument(1));
        builder.create<mlir::linalg::YieldOp>(context.loc(), v);
    }

    // Upper bound: select(x > max ? max : x). Avoids arith.minimumf which
    // spine-graph-opt's ref-pipeline strips, dropping the Clip upper bound
    // and letting fp16 values overflow to NaN.
    llvm::SmallVector<mlir::AffineMap, 3> upper_maps{ id_map, scl_map, id_map };
    mlir::Value                           upper_init = context.MakeEmpty(y_type);
    auto                                  upper      = builder.create<mlir::linalg::GenericOp>(
        context.loc(node.Name()), mlir::TypeRange{ y_type }, mlir::ValueRange{ lower.getResult(0), max_val },
        mlir::ValueRange{ upper_init }, llvm::ArrayRef<mlir::AffineMap>{ upper_maps }, iters);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        mlir::Block * body = builder.createBlock(&upper.getRegion(), {}, { elem_ty, elem_ty, elem_ty },
                                                 { context.loc(), context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        mlir::Value cmp = builder.create<mlir::arith::CmpFOp>(context.loc(), mlir::arith::CmpFPredicate::OGT,
                                                              body->getArgument(0), body->getArgument(1));
        mlir::Value v =
            builder.create<mlir::arith::SelectOp>(context.loc(), cmp, body->getArgument(1), body->getArgument(0));
        builder.create<mlir::linalg::YieldOp>(context.loc(), v);
    }
    return upper.getResult(0);
}

// Emits x * sigmoid(x) for a Conv node whose Sigmoid/Mul pattern was fused
// into the "Swish" activation attribute.
static mlir::Value EmitFusedSwish(SpineMlirLoweringContext & context,
                                  mlir::RankedTensorType     y_type,
                                  mlir::Value                input,
                                  const SpineNode &          node) {
    auto &      builder     = context.builder();
    auto        elem_ty     = y_type.getElementType();
    auto        scalar_type = mlir::RankedTensorType::get({}, elem_ty);
    auto        one_attr    = mlir::DenseElementsAttr::get(scalar_type, builder.getFloatAttr(elem_ty, 1.0));
    mlir::Value one         = builder.create<mlir::arith::ConstantOp>(context.loc(), scalar_type, one_attr);
    mlir::Value init        = context.MakeEmpty(y_type);
    auto        id_map      = mlir::AffineMap::getMultiDimIdentityMap(y_type.getRank(), &context.mlir_context());
    auto        scalar_map  = mlir::AffineMap::get(y_type.getRank(), 0, {}, &context.mlir_context());
    llvm::SmallVector<mlir::AffineMap, 3>        maps{ id_map, scalar_map, id_map };
    llvm::SmallVector<mlir::utils::IteratorType> iterators(y_type.getRank(), mlir::utils::IteratorType::parallel);
    auto swish = builder.create<mlir::linalg::GenericOp>(context.loc(node.Name()), mlir::TypeRange{ y_type },
                                                         mlir::ValueRange{ input, one }, mlir::ValueRange{ init },
                                                         llvm::ArrayRef<mlir::AffineMap>{ maps }, iterators);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        auto * body = builder.createBlock(&swish.getRegion(), {}, { elem_ty, elem_ty, elem_ty },
                                          { context.loc(), context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        mlir::Value neg         = builder.create<mlir::arith::NegFOp>(context.loc(), body->getArgument(0));
        mlir::Value exp         = builder.create<mlir::math::ExpOp>(context.loc(), neg);
        mlir::Value denominator = builder.create<mlir::arith::AddFOp>(context.loc(), body->getArgument(1), exp);
        mlir::Value sigmoid     = builder.create<mlir::arith::DivFOp>(context.loc(), body->getArgument(1), denominator);
        mlir::Value result      = builder.create<mlir::arith::MulFOp>(context.loc(), body->getArgument(0), sigmoid);
        builder.create<mlir::linalg::YieldOp>(context.loc(), result);
    }
    return swish.getResult(0);
}

// Emits x * clip(0.2 * x + 0.5, 0, 1), the default ONNX HardSigmoid form
// used by the SwishFusion pass when it creates a fused HardSwish activation.
static mlir::Value EmitFusedHardSwish(SpineMlirLoweringContext & context,
                                      mlir::RankedTensorType     y_type,
                                      mlir::Value                input,
                                      const SpineNode &          node) {
    auto & builder     = context.builder();
    auto   elem_ty     = y_type.getElementType();
    auto   scalar_type = mlir::RankedTensorType::get({}, elem_ty);
    auto   scalar      = [&](double value) {
        auto attr = mlir::DenseElementsAttr::get(scalar_type, builder.getFloatAttr(elem_ty, value));
        return builder.create<mlir::arith::ConstantOp>(context.loc(), scalar_type, attr).getResult();
    };
    mlir::Value alpha      = scalar(0.2);
    mlir::Value beta       = scalar(0.5);
    mlir::Value zero       = scalar(0.0);
    mlir::Value one        = scalar(1.0);
    auto        id_map     = mlir::AffineMap::getMultiDimIdentityMap(y_type.getRank(), &context.mlir_context());
    auto        scalar_map = mlir::AffineMap::get(y_type.getRank(), 0, {}, &context.mlir_context());
    llvm::SmallVector<mlir::AffineMap, 6>        maps{ id_map, scalar_map, scalar_map, scalar_map, scalar_map, id_map };
    llvm::SmallVector<mlir::utils::IteratorType> iterators(y_type.getRank(), mlir::utils::IteratorType::parallel);
    auto                                         init      = context.MakeEmpty(y_type);
    auto                                         hardswish = builder.create<mlir::linalg::GenericOp>(
        context.loc(node.Name()), mlir::TypeRange{ y_type }, mlir::ValueRange{ input, alpha, beta, one, zero },
        mlir::ValueRange{ init }, llvm::ArrayRef<mlir::AffineMap>{ maps }, iterators);
    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        auto *                          body = builder.createBlock(
            &hardswish.getRegion(), {}, { elem_ty, elem_ty, elem_ty, elem_ty, elem_ty, elem_ty },
            { context.loc(), context.loc(), context.loc(), context.loc(), context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        mlir::Value scaled =
            builder.create<mlir::arith::MulFOp>(context.loc(), body->getArgument(0), body->getArgument(1));
        mlir::Value shifted   = builder.create<mlir::arith::AddFOp>(context.loc(), scaled, body->getArgument(2));
        mlir::Value lower     = builder.create<mlir::arith::MaximumFOp>(context.loc(), shifted, body->getArgument(4));
        mlir::Value above_one = builder.create<mlir::arith::CmpFOp>(context.loc(), mlir::arith::CmpFPredicate::OGT,
                                                                    lower, body->getArgument(3));
        mlir::Value clipped =
            builder.create<mlir::arith::SelectOp>(context.loc(), above_one, body->getArgument(3), lower);
        mlir::Value result = builder.create<mlir::arith::MulFOp>(context.loc(), body->getArgument(0), clipped);
        builder.create<mlir::linalg::YieldOp>(context.loc(), result);
    }
    return hardswish.getResult(0);
}

bool SpineMlirConvLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr || node->InputCount() < 2 || node->OutputCount() != 1) {
        context.SetError("Conv '" + node->Name() + "': expects at least input and weight and one output");
        return false;
    }

    auto & x = node->Input(0);   // NHWC
    auto & w = node->Input(1);   // OIHW
    auto & y = node->Output(0);  // NHWC

    if (x.Dim().size() != 4 || w.Dim().size() != 4 || y.Dim().size() != 4) {
        context.SetError("Conv '" + node->Name() + "': only 2-D spatial convolution (rank-4 tensors) supported");
        return false;
    }

    const int64_t group = MlirNodeAttributes::GetGroup(node);
    const auto &  x_dim = x.Dim();
    const auto &  w_dim = w.Dim();

    if (group <= 0 || x_dim[3] % group != 0 || w_dim[0] % group != 0 || w_dim[1] != x_dim[3] / group) {
        context.SetError("Conv '" + node->Name() + "': invalid group/channel dimensions");
        return false;
    }

    ::spacemit::utils::AutoPadType pad_type = MlirNodeAttributes::GetAutoPad(node);
    if (pad_type != ::spacemit::utils::AutoPadType::NOTSET && pad_type != ::spacemit::utils::AutoPadType::VALID) {
        context.SetError("Conv '" + node->Name() + "': only explicit pads (auto_pad NOTSET/VALID) supported");
        return false;
    }

    size_t    conv_shape = static_cast<size_t>(2);
    SpineDims strides    = MlirNodeAttributes::GetStrides(node, conv_shape);
    SpineDims dilations  = MlirNodeAttributes::GetDilations(node, conv_shape);
    SpineDims pads       = MlirNodeAttributes::GetPads(node, conv_shape);

    mlir::Value x_val = context.ValueOf(x.Name());
    mlir::Value w_val = context.ValueOf(w.Name());
    if (!x_val || !w_val) {
        context.SetError("Conv '" + node->Name() + "': unresolved input/weight SSA value");
        return false;
    }

    const int64_t stride_h = strides.size() > 0 ? strides[0] : 1;
    const int64_t stride_w = strides.size() > 1 ? strides[1] : 1;
    const int64_t dil_h    = dilations.size() > 0 ? dilations[0] : 1;
    const int64_t dil_w    = dilations.size() > 1 ? dilations[1] : 1;
    auto          y_type   = context.TensorType(y.Dim(), y.Type());
    if (!y_type) {
        context.SetError("Conv '" + node->Name() + "': unsupported output element type");
        return false;
    }
    const bool is_f16 = mlir::isa<mlir::Float16Type>(y_type.getElementType());
    const auto implementation =
        SelectSpineMlirConvImplementation({ group, x_dim[3], w_dim[0], w_dim[2], w_dim[3], stride_h, stride_w, dil_h,
                                            dil_w, context.IsConstant(w.Name()), is_f16 });

    if (is_f16 && implementation == SpineMlirConvImplementation::Direct && context.IsConstant(w.Name()) &&
        w_dim[2] == 1 && w_dim[3] == 1) {
        w_val = FlushF16SubnormalFilter(context, w_val);
    }

    // ONNX OIHW -> FHWC for the group=1 direct/im2col implementations. Group
    // and depthwise keep OIHW for their implementation-specific transforms.
    if (implementation == SpineMlirConvImplementation::Direct ||
        implementation == SpineMlirConvImplementation::Im2Col) {
        w_val = context.Transpose(w_val, { 0, 2, 3, 1 });
    }

    llvm::SmallVector<int64_t> pad_begin = { pads.size() > 0 ? pads[0] : 0, pads.size() > 1 ? pads[1] : 0 };
    llvm::SmallVector<int64_t> pad_end   = { pads.size() > 2 ? pads[2] : 0, pads.size() > 3 ? pads[3] : 0 };
    x_val                                = context.PadSpatialNhwc(x_val, pad_begin, pad_end);

    const bool wide_reduction = is_f16 && implementation != SpineMlirConvImplementation::Direct;
    auto       compute_type =
        wide_reduction ? mlir::RankedTensorType::get(y_type.getShape(), context.builder().getF32Type()) : y_type;
    mlir::Value bias_val;
    if (node->InputCount() >= 3 && node->Input(2).Exists()) {
        bias_val = context.ValueOf(node->Input(2).Name());
        if (!bias_val) {
            context.SetError("Conv '" + node->Name() + "': unresolved bias SSA value");
            return false;
        }
        if (wide_reduction) {
            bias_val = CastFloatTensor(context, bias_val, context.builder().getF32Type());
        }
    }
    mlir::Value conv_result;
    switch (implementation) {
        case SpineMlirConvImplementation::Group:
            conv_result =
                EmitGroupConv2D(context, compute_type, x_val, w_val, group, stride_h, stride_w, dil_h, dil_w, *node);
            break;
        case SpineMlirConvImplementation::Direct:
            {
                auto strides_attr   = context.builder().getI64TensorAttr({ stride_h, stride_w });
                auto dilations_attr = context.builder().getI64TensorAttr({ dil_h, dil_w });
                conv_result         = context.builder()
                                  .create<mlir::linalg::Conv2DNhwcFhwcOp>(
                                      context.LocForOutputs(node), mlir::TypeRange{ compute_type },
                                      mlir::ValueRange{ x_val, w_val },
                                      mlir::ValueRange{ context.MakeAccInit(compute_type, bias_val) }, strides_attr,
                                      dilations_attr)
                                  .getResult(0);
                bias_val = {};
                break;
            }
        case SpineMlirConvImplementation::Im2Col:
            conv_result =
                EmitIm2ColConv2D(context, compute_type, x_val, w_val, stride_h, stride_w, dil_h, dil_w, *node);
            break;
        case SpineMlirConvImplementation::Depthwise:
            conv_result =
                EmitDepthwiseConv2D(context, compute_type, x_val, w_val, stride_h, stride_w, dil_h, dil_w, *node);
            break;
    }
    if (bias_val) {
        conv_result = AddChannelBias(context, compute_type, conv_result, bias_val, *node);
    }

    // ORT's ConvActivationFusion folds Conv+Relu/Clip into a single Conv node
    // with an "activation" attribute (under kMSInternalNHWCDomain the op_type
    // stays "Conv", so the EP still recognizes it). The MLIR lowering must
    // honor the attribute, otherwise the activation is silently dropped and
    // the conv chain runs linear, driving fp16 values past 65504 to NaN. For
    // resnet50.fp16.onnx, conv1 carries Clip(0, 65504) (fp16 clamp) and the
    // intermediate block convs carry Relu; both must be emitted here.
    mlir::Value result          = conv_result;
    auto        activation_attr = node->Attributes().find("activation");
    if (activation_attr != node->Attributes().end()) {
        const auto & activation = activation_attr->second.s();
        if (activation == "Relu") {
            result = EmitFusedRelu(context, compute_type, result, *node);
        } else if (activation == "Clip") {
            float clip_min    = 0.0f;
            float clip_max    = std::numeric_limits<float>::max();
            auto  params_attr = node->Attributes().find("activation_params");
            if (params_attr != node->Attributes().end() && params_attr->second.floats_size() >= 2) {
                clip_min = params_attr->second.floats(0);
                clip_max = params_attr->second.floats(1);
            }
            result = EmitFusedClip(context, compute_type, result, clip_min, clip_max, *node);
        } else if (activation == "Swish") {
            result = EmitFusedSwish(context, compute_type, result, *node);
        } else if (activation == "HardSwish") {
            result = EmitFusedHardSwish(context, compute_type, result, *node);
        } else {
            context.SetError("Conv '" + node->Name() + "': unsupported fused activation '" + activation + "'");
            return false;
        }
    }
    if (wide_reduction) {
        result = CastFloatTensor(context, result, y_type.getElementType());
    }
    context.BindValue(y.Name(), result);
    return true;
}

}  // namespace spacemit::backend
