// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/conv_expand_fusion_pass.h"

#include <algorithm>

#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {

bool IsPrivate(Value value, const std::vector<Value> * outputs) {
    return value && value.use_count() == 1 &&
           (!outputs || std::find(outputs->begin(), outputs->end(), value) == outputs->end());
}

bool IsQdq(Operation * op) {
    return (IsNamed(op, "pd_op.quantize_linear") || IsNamed(op, "pd_op.dequantize_linear")) &&
           op->num_operands() == 3 && op->num_results() == 1;
}

bool IsInputPath(Value value, const std::vector<Value> & inputs, const std::vector<Value> * outputs) {
    while (value) {
        if (std::find(inputs.begin(), inputs.end(), value) != inputs.end()) {
            return true;
        }
        auto * producer = value.defining_op();
        if (!IsQdq(producer) || !IsPrivate(value, outputs)) {
            return false;
        }
        value = producer->operand_source(0);
    }
    return false;
}

bool IsExpandCandidate(Operation * conv, const std::vector<Value> & inputs, const std::vector<Value> * outputs) {
    if (!IsNamed(conv, "pd_op.conv2d") || conv->num_operands() != 9 || conv->num_results() != 1 ||
        !conv->operand_source(0) || !conv->operand_source(1) || IntAttr(conv, "groups", 1) != 1) {
        return false;
    }
    const auto layout = conv->attribute<StrAttribute>("data_format");
    if (!layout || layout.AsString() != "NHWC") {
        return false;
    }
    if (IntArrayAttr(conv, "strides") != std::vector<int64_t>{ 2, 2 } ||
        IntArrayAttr(conv, "dilations") != std::vector<int64_t>{ 1, 1 }) {
        return false;
    }
    const auto pads = IntArrayAttr(conv, "paddings");
    if ((pads.size() != 2 && pads.size() != 4) || pads.front() < 0 ||
        !std::all_of(pads.begin(), pads.end(), [&](int64_t pad) { return pad == pads.front(); })) {
        return false;
    }
    // Only fixed padding is marked; SAME may change symmetry after shape binding.
    const auto algorithm = conv->attribute<StrAttribute>("padding_algorithm");
    if (algorithm && algorithm.AsString() != "EXPLICIT" && algorithm.AsString() != "NOTSET" &&
        algorithm.AsString() != "VALID") {
        return false;
    }
    const auto weight  = ValueDims(conv->operand_source(1));
    const auto feature = ValueDims(conv->operand_source(0));
    if (weight.size() != 4 || feature.size() != 4 || weight[0] <= 0 || feature[3] < 1 || feature[3] > 4 ||
        weight[1] != feature[3] || weight[2] != weight[3] || (weight[2] != 3 && weight[2] != 6 && weight[2] != 7)) {
        return false;
    }

    // Preserve the legacy input -> Transpose -> Quantize -> Dequantize -> Conv
    // admission. The QDQ conversions themselves remain explicit and unchanged.
    auto * dq = conv->operand_source(0).defining_op();
    if (!IsNamed(dq, "pd_op.dequantize_linear") || !IsQdq(dq) || !IsPrivate(dq->result(0), outputs)) {
        return false;
    }
    auto * q = dq->operand_source(0).defining_op();
    if (!IsNamed(q, "pd_op.quantize_linear") || !IsQdq(q) || !IsPrivate(q->result(0), outputs) ||
        !ValueDtype(q->result(0)).isa<Int8Type>()) {
        return false;
    }
    auto * transpose = q->operand_source(0).defining_op();
    if (!IsNamed(transpose, "pd_op.transpose") || transpose->num_operands() != 1 || transpose->num_results() != 1 ||
        !IsPrivate(transpose->result(0), outputs) ||
        IntArrayAttr(transpose, "perm") != std::vector<int64_t>{ 0, 2, 3, 1 }) {
        return false;
    }
    return IsInputPath(transpose->operand_source(0), inputs, outputs);
}

}  // namespace

ConvExpandFusionPass::ConvExpandFusionPass() : Pass("conv_expand_fusion_pass", 1) {}

void ConvExpandFusionPass::Run(Operation * op) {
    if (!::pir::GraphInputs(*this)) {
        return;
    }
    auto & inputs  = *::pir::GraphInputs(*this);
    auto * outputs = ::pir::GraphOutputs(*this);
    auto & block   = op->dyn_cast<ModuleOp>().block();
    for (auto it = block.begin(); it != block.end();) {
        auto * conv = &*it++;
        if (!IsExpandCandidate(conv, inputs, outputs)) {
            continue;
        }
        std::vector<Value> operands;
        for (uint32_t i = 0; i < conv->num_operands(); ++i) {
            operands.push_back(conv->operand_source(i));
        }
        auto * replacement =
            CreateOpBefore(conv, block, "pd_op.conv2d_expand", operands, conv->attributes(), conv->result(0).type());
        if (!replacement) {
            continue;
        }
        ReplaceValueAndOutputs(conv->result(0), replacement->result(0), outputs);
        conv->Erase();
    }
}

std::unique_ptr<Pass> CreateConvExpandFusionPass() {
    return std::make_unique<ConvExpandFusionPass>();
}

}  // namespace pir

REGISTER_IR_PASS(conv_expand_fusion_pass, pir::ConvExpandFusionPass);
