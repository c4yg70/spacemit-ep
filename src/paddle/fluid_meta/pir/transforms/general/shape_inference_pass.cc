// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Shape inference pass: recomputes the static output shape of each op by
// dispatching through InferMetaInterface -> InferMetaForOp (phi_meta/infermeta).
// Dynamic dimensions (negative) are propagated; results are written back via
// Value::set_type.

#include "paddle/fluid_meta/pir/transforms/general/shape_inference_pass.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/quantization_utils.h"

#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "core/spine_exception.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/phi_meta/infermeta/infermeta.h"

namespace pir {

namespace {

phi::MetaTensor ShapeMeta(const std::vector<int64_t> & shape) {
    return phi::MetaTensor(phi::TensorMeta(::common::make_ddim(shape), phi::DataType::FLOAT32));
}

void SetResultShape(Operation & op, const std::vector<int64_t> & shape) {
    const auto type = op.result(0).type().dyn_cast<DenseTensorType>();
    op.result(0).set_type(DenseTensorType::get(op.ir_context(), type.dtype(), ::common::make_ddim(shape),
                                              type.data_layout(), type.lod(), type.offset()));
}

bool InferAlgorithmShape(Operation & op) {
    const auto & name = op.name();
    if (op.num_results() != 1 || op.num_operands() == 0 || !op.operand_source(0)) return false;
    if (name == "pd_op.copy" || name == "pd_op.se_module") {
        SetResultShape(op, ValueDims(op.operand_source(0)));
        return true;
    }
    const bool conv = name == "pd_op.conv1d_im2col_mmt4d" || name == "pd_op.conv2d_im2col_mmt4d" ||
                      name == "pd_op.conv3d_im2col_mmt4d" || name == "pd_op.conv2d_im2col_mmt4d_with_binary" || name == "pd_op.conv1d_direct" || name == "pd_op.conv2d_direct" ||
                      name == "pd_op.conv2d_dw" || name == "pd_op.conv2d_expand_im2col_mmt4d";
    const bool pool = paddle::dialect::IsLocalAveragePool(name) || paddle::dialect::IsLocalMaxPool(name) ||
                      name == "pd_op.poolnd_global_avg" || name == "pd_op.poolnd_global_max";
    const bool global_pool = name == "pd_op.poolnd_global_avg" || name == "pd_op.poolnd_global_max";
    if (conv || pool) {
        const auto input_shape = ValueDims(op.operand_source(0));
        SPINE_EXPECT(input_shape.size() >= 3 && input_shape.size() <= 5,
                     "Algorithm Conv/Pool activation rank is invalid");
        const size_t spatial = input_shape.size() - 2;
        const auto format_attr = op.attribute<StrAttribute>("data_format");
        const std::string format = format_attr ? format_attr.AsString() : "NHWC";
        const bool last = format == "NWC" || format == "NHWC" || format == "NDHWC";
        const size_t channel_axis = last ? input_shape.size() - 1 : 1;
        auto input = ShapeMeta(input_shape);
        phi::MetaTensor output;
        auto kernels = IntArrayAttr(&op, "kernel_size");
        auto strides = IntArrayAttr(&op, "strides");
        auto pads = IntArrayAttr(&op, "paddings");
        auto dilations = IntArrayAttr(&op, "dilations");
        if (conv) {
            auto weight_shape = IntArrayAttr(&op, "logical_weight_shape");
            if (weight_shape.empty() || name == "pd_op.conv2d_expand_im2col_mmt4d") {
                SPINE_EXPECT(kernels.size() == spatial, "Algorithm Conv kernel rank is invalid");
                const int64_t groups = IntAttr(&op, "group", name == "pd_op.conv2d_dw" ? input_shape[channel_axis] : 1);
                SPINE_EXPECT(groups > 0, "Algorithm Conv requires positive groups");
                weight_shape = { IntAttr(&op, "output_channels"), input_shape[channel_axis] < 0 ? -1 : input_shape[channel_axis] / groups };
                weight_shape.insert(weight_shape.end(), kernels.begin(), kernels.end());
            }
            const int64_t groups = IntAttr(&op, "group", name == "pd_op.conv2d_dw" ? weight_shape[0] : 1);
            SPINE_EXPECT(weight_shape.size() == input_shape.size() && groups > 0,
                         "Algorithm Conv logical weight/group contract is invalid");
            SPINE_EXPECT(input_shape[channel_axis] < 0 || weight_shape[1] < 0 ||
                         input_shape[channel_axis] == weight_shape[1] * groups,
                         "Algorithm Conv current channels differ from immutable weight");
            const auto padding_attr = op.attribute<StrAttribute>("padding_algorithm");
            const std::string padding = padding_attr ? padding_attr.AsString() : "NOTSET";
            phi::ConvInferMeta(input, ShapeMeta(weight_shape), strides, pads, dilations, groups, format, &output, padding);
            // Preserve the SAME policy and refresh its concrete pad operands for
            // native dispatch. The policy remains available for the next shape.
            if (padding == "VALID" || padding == "SAME" || padding == "SAME_UPPER" || padding == "SAME_LOWER") {
                std::vector<int64_t> resolved(2 * spatial, 0);
                bool concrete = true;
                for (size_t i = 0; i < spatial && padding != "VALID"; ++i) {
                    const auto extent = input_shape[last ? i + 1 : i + 2];
                    if (extent < 0) { concrete = false; break; }
                    const auto stride = strides.empty() ? 1 : strides[i];
                    const auto dilation = dilations.empty() ? 1 : dilations[i];
                    const auto size = output.dims()[last ? i + 1 : i + 2];
                    const auto total = std::max<int64_t>(0, (size - 1) * stride + (weight_shape[i + 2] - 1) * dilation + 1 - extent);
                    resolved[i] = (total + (padding == "SAME_LOWER" ? 1 : 0)) / 2;
                    resolved[i + spatial] = total - resolved[i];
                }
                if (concrete) {
                    std::vector<Attribute> values;
                    for (auto pad : resolved) values.push_back(Int64Attribute::get(op.ir_context(), pad));
                    op.set_attribute("paddings", ArrayAttribute::get(op.ir_context(), values));
                }
            }
        } else {
            const auto padding_attr = op.attribute<StrAttribute>("padding_algorithm");
            const std::string padding = padding_attr ? padding_attr.AsString() : "EXPLICIT";
            phi::PoolNdInferMeta(input, kernels, strides, pads, global_pool, format, &output,
                                 dilations, IntAttr(&op, "ceil_mode", 0) != 0, padding);
        }
        SetResultShape(op, ::common::vectorize(output.dims()));
        if (name == "pd_op.conv2d_im2col_mmt4d_with_binary") {
            SPINE_EXPECT(op.num_operands() == 14 && ValueDims(op.operand_source(9)) == ValueDims(op.result(0)),
                         "inplace Conv Add redispatch requires equal residual/output shapes; recompile a broadcasting graph");
        }
        return true;
    }
    if (name == "pd_op.conv1d_transpose_mmt4d" || name == "pd_op.conv2d_transpose_mmt4d" ||
        name == "pd_op.conv3d_transpose_mmt4d") {
        const auto input_shape = ValueDims(op.operand_source(0));
        SPINE_EXPECT(input_shape.size() >= 3 && input_shape.size() <= 5,
                     "Algorithm ConvTranspose activation rank is invalid");
        const auto weight_shape = IntArrayAttr(&op, "logical_weight_shape");
        SPINE_EXPECT(weight_shape.size() == input_shape.size(),
                     "Algorithm ConvTranspose logical_weight_shape rank mismatch");
        const auto format_attr = op.attribute<StrAttribute>("data_format");
        const std::string format = format_attr ? format_attr.AsString() : "NHWC";
        const auto padding_attr = op.attribute<StrAttribute>("padding_algorithm");
        const std::string padding = padding_attr ? padding_attr.AsString() : "NOTSET";
        phi::MetaTensor output;
        phi::ConvTransposeInferMeta(ShapeMeta(input_shape), ShapeMeta(weight_shape), IntArrayAttr(&op, "strides"),
                                    IntArrayAttr(&op, "paddings"), IntArrayAttr(&op, "output_padding"),
                                    IntAttr(&op, "group", 1), IntArrayAttr(&op, "dilations"),
                                    IntArrayAttr(&op, "output_size"), format, padding, &output);
        SetResultShape(op, ::common::vectorize(output.dims()));
        return true;
    }
    if (name == "pd_op.matmul_mmt4d_constant" || name == "pd_op.matmul_mmt4d") {
        const auto lhs = ValueDims(op.operand_source(0));
        auto rhs = name == "pd_op.matmul_mmt4d" ? ValueDims(op.operand_source(1)) : IntArrayAttr(&op, "logical_weight_shape");
        const auto trans_a = op.attribute<BoolAttribute>("transA");
        const auto trans_b = op.attribute<BoolAttribute>("transB");
        if (rhs.empty()) {
            // Hand-built packed IR predating explicit logical metadata retains
            // its fixed N; input rows remain live. Shared specialization always
            // emits logical_weight_shape, which additionally validates K.
            SPINE_EXPECT(lhs.size() >= 2, "Algorithm MatMul requires rank at least two");
            auto shape = lhs;
            shape.back() = ValueDims(op.result(0)).back();
            SetResultShape(op, shape);
        } else {
            SPINE_EXPECT(lhs.size() >= 2 && rhs.size() >= 2, "Algorithm MatMul requires matrix operands");
            const auto kx = lhs[lhs.size() - (trans_a && trans_a.data() ? 2 : 1)];
            const auto ky = rhs[rhs.size() - (trans_b && trans_b.data() ? 1 : 2)];
            SPINE_EXPECT(kx < 0 || ky < 0 || kx == ky, "Algorithm MatMul has inconsistent known contraction extents");
            phi::MetaTensor output;
            phi::MatMulInferMeta(ShapeMeta(lhs), ShapeMeta(rhs), trans_a && trans_a.data(), trans_b && trans_b.data(), &output);
            SetResultShape(op, ::common::vectorize(output.dims()));
        }
        return true;
    }
    if (name == "pd_op.permute_expand_single_axis") {
        auto shape = ValueDims(op.operand_source(0));
        const auto from = IntAttr(&op, "from"), to = IntAttr(&op, "to");
        SPINE_EXPECT(shape.size() == 4 && from >= 0 && from < 4 && to >= 0 && to < 4,
                     "Expanded permutation requires valid rank-four axes");
        const auto moved = shape[from];
        shape.erase(shape.begin() + from);
        shape.insert(shape.begin() + to, moved);
        auto pads = IntArrayAttr(&op, "paddings");
        const auto logical_pads = IntArrayAttr(&op, "logical_paddings");
        if (!logical_pads.empty() && shape[1] >= 0 && shape[2] >= 0) {
            const auto kernels = IntArrayAttr(&op, "logical_kernel_size");
            const auto strides = IntArrayAttr(&op, "strides");
            const auto expanded = IntAttr(&op, "expanded_kernel_width");
            SPINE_EXPECT(logical_pads.size() == 4 && kernels.size() == 2 && strides.size() == 2 &&
                         strides[0] > 0 && strides[1] > 0 && expanded >= kernels[1],
                         "Expanded permutation logical window contract is invalid");
            pads = logical_pads;
            const auto algorithm_attr = op.attribute<StrAttribute>("padding_algorithm");
            const std::string algorithm = algorithm_attr ? algorithm_attr.AsString() : "NOTSET";
            for (size_t i = 0; i < 2; ++i) {
                if (algorithm == "VALID") { pads[i] = pads[i + 2] = 0; }
                if (algorithm == "SAME" || algorithm == "SAME_UPPER" || algorithm == "SAME_LOWER") {
                    const auto size = (shape[i + 1] + strides[i] - 1) / strides[i];
                    const auto total = std::max<int64_t>(0, (size - 1) * strides[i] + kernels[i] - shape[i + 1]);
                    pads[i] = (total + (algorithm == "SAME_LOWER" ? 1 : 0)) / 2;
                    pads[i + 2] = total - pads[i];
                }
            }
            const auto width = (shape[2] + pads[1] + pads[3] - kernels[1]) / strides[1] + 1;
            SPINE_EXPECT(width > 0, "Expanded permutation has an empty convolution window");
            // Preserve unused stride-tail columns instead of cropping the
            // original input when the expanded width equals the logical one.
            pads[3] = std::max(pads[3], (width - 1) * strides[1] + expanded - shape[2] - pads[1]);
            std::vector<Attribute> values;
            for (auto pad : pads) values.push_back(Int64Attribute::get(op.ir_context(), pad));
            op.set_attribute("paddings", ArrayAttribute::get(op.ir_context(), values));
        }
        const auto align = IntAttr(&op, "channel_align");
        SPINE_EXPECT(pads.size() == 4 && align > 0, "Expanded permutation requires padding and positive alignment");
        if (shape[1] >= 0) shape[1] += pads[0] + pads[2];
        if (shape[2] >= 0) shape[2] += pads[1] + pads[3];
        if (shape[3] >= 0) shape[3] = (shape[3] + align - 1) / align * align;
        SetResultShape(op, shape);
        return true;
    }
    return false;
}

void InferBlock(Block & block) {
    for (auto & op : block) {
        for (uint32_t r = 0; r < op.num_regions(); ++r)
            for (auto & nested : op.region(r)) InferBlock(nested);
        if (auto init = op.dyn_cast<paddle::dialect::ModuleInitOp>()) {
            auto & yield = init.body()->back();
            SPINE_EXPECT(yield.num_operands() == op.num_results(), "module_init yield/result count mismatch");
            for (uint32_t i = 0; i < op.num_results(); ++i) op.result(i).set_type(yield.operand_source(i).type());
            continue;
        }
        if (InferAlgorithmShape(op)) continue;
        auto interface = op.dyn_cast<paddle::dialect::InferMetaInterface>();
        if (!interface) continue;
        AttributeMap attrs = op.attributes();
        const auto types = interface.InferMeta(op.operands_source(), &attrs);
        for (uint32_t i = 0; i < op.num_results() && i < types.size(); ++i)
            if (types[i]) op.result(i).set_type(types[i]);
    }
}

}  // namespace

ShapeInferencePass::ShapeInferencePass() : ::pir::Pass("shape_inference_pass", 1) {}

bool ShapeInferencePass::CanApplyOn(::pir::Operation * op) const { return op->isa<ModuleOp>(); }

void ShapeInferencePass::Run(::pir::Operation * op) {
    InferBlock(op->dyn_cast<ModuleOp>().block());
}

std::unique_ptr<::pir::Pass> CreateShapeInferencePass() {
    return std::make_unique<ShapeInferencePass>();
}

}  // namespace pir

REGISTER_IR_PASS(shape_inference_pass, pir::ShapeInferencePass);
