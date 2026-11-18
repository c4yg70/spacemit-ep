// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/activation_fusion_pass.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/quantization_context.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {
bool IsDense(Operation * op) {
    if (!op || op->num_results() != 1) {
        return false;
    }
    const auto & name = op->name();
    return name == "pd_op.conv1d" || name == "pd_op.conv2d" || name == "pd_op.conv3d" ||
           name == "pd_op.conv2d_expand" || (name == "pd_op.conv1d_transpose" || name == "pd_op.conv2d_transpose" || name == "pd_op.conv3d_transpose") || name == "pd_op.matmul";
}

bool ReadBound(Operation *                 op,
               size_t                      input,
               const char *                attribute,
               Type                        dtype,
               const QuantizationContext * constants,
               float *                     value) {
    if (op->num_operands() > input && op->operand_source(input)) {
        const auto bound = op->operand_source(input);
        if (!constants || ValueDtype(bound) != dtype) {
            return false;
        }
        const auto values = constants->Read(bound);
        if (values.size() != 1) {
            return false;
        }
        *value = static_cast<float>(values[0]);
    } else if (auto attr = op->attribute(attribute)) {
        if (auto real = attr.dyn_cast<FloatAttribute>()) {
            *value = real.data();
        } else if (auto integer = attr.dyn_cast<Int64Attribute>()) {
            *value = static_cast<float>(integer.data());
        } else {
            return false;
        }
        // A separate FP16 Clip sees an already-rounded Conv result. Its bound
        // must also be FP16 so moving the clamp inside the epilogue commutes.
        if (dtype.isa<Float16Type>()) {
            *value = static_cast<float>(phi::dtype::float16(*value));
        }
    }
    return !std::isnan(*value);
}

bool TryFuse(Operation * activation, std::vector<Value> * outputs, const QuantizationContext * constants) {
    const bool relu = activation->name() == "pd_op.relu";
    if ((!relu && activation->name() != "pd_op.clip") || activation->num_results() != 1 ||
        !activation->num_operands() || !activation->operand_source(0)) {
        return false;
    }
    auto   input    = activation->operand_source(0);
    auto * producer = input.defining_op();
    if (!IsDense(producer) || !input.HasOneUse() || input.type() != activation->result(0).type()) {
        return false;
    }
    if (outputs && std::find(outputs->begin(), outputs->end(), input) != outputs->end()) {
        return false;
    }
    const auto dtype = ValueDtype(input);
    // Integer clipping belongs to the encoded output domain. Do not move it
    // into the real-valued epilogue or cross an explicit Q/DQ rounding boundary.
    if (!dtype.isa<Float32Type>() && !dtype.isa<Float16Type>()) {
        return false;
    }
    if (auto attr = producer->attribute("activation")) {
        auto name = attr.dyn_cast<StrAttribute>();
        if (!name || (!name.AsString().empty() && name.AsString() != "None")) {
            return false;
        }
    }
    if (auto attr = producer->attribute("activation_params")) {
        auto params = attr.dyn_cast<ArrayAttribute>();
        if (!params || params.size()) {
            return false;
        }
    }
    if (auto attr = activation->attribute("precision")) {
        auto precision = attr.dyn_cast<StrAttribute>();
        if (!precision || precision.AsString() != "float") {
            return false;
        }
    }
    const size_t semantic_inputs = relu ? 1 : 3;
    for (size_t i = semantic_inputs; i < activation->num_operands(); ++i) {
        if (activation->operand_source(i)) {
            return false;
        }
    }
    float lo = relu ? 0.0f : -std::numeric_limits<float>::infinity();
    float hi = std::numeric_limits<float>::infinity();
    if (!relu && (!ReadBound(activation, 1, "min", dtype, constants, &lo) ||
                  !ReadBound(activation, 2, "max", dtype, constants, &hi))) {
        return false;
    }
    // ONNX Clip is min(max(x, min), max), including reversed bounds.
    lo         = std::min(lo, hi);
    auto * ctx = producer->ir_context();
    producer->set_attribute("activation", StrAttribute::get(ctx, "Clip"));
    producer->set_attribute("activation_params",
                            ArrayAttribute::get(ctx, { FloatAttribute::get(ctx, lo), FloatAttribute::get(ctx, hi) }));
    // Retaining the producer preserves its source-node identity and metadata.
    ReplaceValueAndOutputs(activation->result(0), input, outputs);
    activation->Erase();
    return true;
}
}  // namespace

ActivationFusionPass::ActivationFusionPass() : Pass("activation_fusion_pass", 1) {}

void ActivationFusionPass::Run(Operation * op) {
    auto   module    = op->dyn_cast<ModuleOp>();
    auto * outputs   = Has(kGraphOutputsAttr) ? &Get<std::vector<Value>>(kGraphOutputsAttr) : nullptr;
    auto * constants = Has(kQuantizationContextAttr) ? &Get<QuantizationContext>(kQuantizationContextAttr) : nullptr;
    for (auto it = module.block().begin(); it != module.block().end();) {
        auto * candidate = &*it++;
        TryFuse(candidate, outputs, constants);
    }
}

std::unique_ptr<Pass> CreateActivationFusionPass() {
    return std::make_unique<ActivationFusionPass>();
}
}  // namespace pir

REGISTER_IR_PASS(activation_fusion_pass, pir::ActivationFusionPass);
