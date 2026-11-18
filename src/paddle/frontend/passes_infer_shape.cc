// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/frontend/passes_infer_shape.h"
#include "core/spine_exception.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/shape_inference_pass.h"
#include "paddle/pir/include/core/program.h"
#include "paddle/pir/include/dialect/shape/transforms/shape_optimization_pass.h"
#include "paddle/pir/include/pass/pass_manager.h"
#include <algorithm>
#include <vector>

namespace cinn::tile_compiler {

namespace {

// Resolve concrete Conv geometry from the current semantic SSA types, after
// shape propagation. Both native and TileCompiler consume these same aliases.
void MaterializeConvAutoPadding(::pir::Program * program) {
    for (auto & op : *program->block()) {
        const auto & name = op.name();
        if (name != "pd_op.conv1d" && name != "pd_op.conv2d" && name != "pd_op.conv2d_expand" && name != "pd_op.conv3d") continue;
        const auto algorithm_attr = op.attribute<::pir::StrAttribute>("padding_algorithm");
        if (!algorithm_attr) continue;
        const auto algorithm = algorithm_attr.AsString();
        if (algorithm != "VALID" && algorithm != "SAME_UPPER" && algorithm != "SAME_LOWER" && algorithm != "SAME") continue;
        const size_t spatial = name == "pd_op.conv1d" ? 1 : name == "pd_op.conv3d" ? 3 : 2;
        const auto input = ::pir::ValueDims(op.operand_source(0));
        const auto weight = ::pir::ValueDims(op.operand_source(1));
        if (input.size() != spatial + 2 || weight.size() != input.size())
            SPINE_THROW_INVALID_ARGUMENT("Conv auto padding requires operand ranks matching its semantic op");
        auto strides = ::pir::IntArrayAttr(&op, "strides");
        auto dilations = ::pir::IntArrayAttr(&op, "dilations");
        if (strides.empty()) strides.assign(spatial, 1);
        if (dilations.empty()) dilations.assign(spatial, 1);
        if (strides.size() != spatial || dilations.size() != spatial)
            SPINE_THROW_INVALID_ARGUMENT("Conv auto padding geometry rank mismatch");
        const auto format_attr = op.attribute<::pir::StrAttribute>("data_format");
        const auto format = format_attr ? format_attr.AsString() : std::string{};
        const bool last = format == "NWC" || format == "NHWC" || format == "NDHWC";
        std::vector<int64_t> pads(spatial * 2, 0);
        bool concrete = true;
        if (algorithm != "VALID") {
            for (size_t axis = 0; axis < spatial; ++axis) {
                const auto extent = input[last ? axis + 1 : axis + 2];
                const auto kernel = weight[axis + 2];
                if (strides[axis] <= 0 || dilations[axis] <= 0 || kernel == 0)
                    SPINE_THROW_INVALID_ARGUMENT("Conv auto padding requires positive geometry");
                if (extent < 0 || kernel < 0) {
                    concrete = false;
                    break;
                }
                const auto output = (extent + strides[axis] - 1) / strides[axis];
                const auto total = std::max<int64_t>(0, (output - 1) * strides[axis] +
                                                        (kernel - 1) * dilations[axis] + 1 - extent);
                pads[axis] = (total + (algorithm == "SAME_LOWER" ? 1 : 0)) / 2;
                pads[axis + spatial] = total - pads[axis];
            }
        }
        // Retain the algorithm while runtime dimensions are unresolved.
        // RunPassesInferShape will derive both output types and pads after binding them.
        if (!concrete) continue;
        std::vector<::pir::Attribute> values;
        for (auto pad : pads) values.push_back(::pir::Int64Attribute::get(op.ir_context(), pad));
        const auto padding = ::pir::ArrayAttribute::get(op.ir_context(), values);
        op.set_attribute("paddings", padding);
        op.set_attribute("pads", padding);
    }
}


}  // namespace

void RunPassesInferShape(::pir::Program * program) {
    ::paddle::dialect::VerifyShapeDeclarations(program->module_op().operation());
    ::pir::PassManager pm(program->module_op().ir_context());
    pm.AddPass(pir::CreateShapeInferencePass());
    pm.AddPass(pir::CreateShapeOptimizationPass());
    pm.Run(program);
    MaterializeConvAutoPadding(program);
}

}  // namespace cinn::tile_compiler
