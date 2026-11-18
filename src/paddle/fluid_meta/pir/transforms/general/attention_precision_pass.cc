// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/attention_precision_pass.h"

#include <algorithm>
#include <cmath>

#include "paddle/fluid_meta/pir/dialect/operator/ir/attention_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
namespace {

bool Boundary(Operation * op, bool quantize, const QuantizationContext & constants) {
    if (!IsNamed(op, quantize ? "pd_op.quantize_linear" : "pd_op.dequantize_linear") ||
        op->num_operands() != 3 || op->num_results() != 1 || !op->operand_source(0)) return false;
    const auto real = quantize ? op->operand_source(0) : op->result(0);
    const auto integer = quantize ? op->result(0) : op->operand_source(0);
    if (!ValueDtype(real).isa<Float32Type>() || !ValueDtype(integer).isa<Int8Type>() ||
        ValueDims(real) != ValueDims(integer)) return false;
    for (const auto & item : op->attributes()) {
        const auto & key = item.first;
        if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0) continue;
        if (key == "dtype" && !quantize) {
            if (paddle::dialect::DequantizeResultDtype(op->attributes(), Float32Type::get(op->ir_context())) !=
                ValueDtype(real)) return false;
        } else if (key == "quantize_type") {
            const auto type = item.second.dyn_cast<StrAttribute>();
            if (!type || type.AsString() != "pertensor") return false;
        } else if (key == "axis" || key == "quant_axis" || key == "block_size") {
            const auto i64 = item.second.dyn_cast<Int64Attribute>();
            const auto i32 = item.second.dyn_cast<Int32Attribute>();
            if (!i64 && !i32) return false;
            const auto value = i64 ? i64.data() : i32.data();
            const int64_t rank = ValueDims(real).size();
            if (key == "block_size" ? value != 0 : (value < -rank || value >= rank)) return false;
        } else return false;
    }
    const auto scale = op->operand_source(1), zp = op->operand_source(2);
    if (!scale || !zp || !ValueDtype(scale).isa<Float32Type>() || !ValueDtype(zp).isa<Int8Type>() ||
        ValueDims(scale) != ValueDims(zp) || (!ValueDims(scale).empty() && ValueDims(scale) != std::vector<int64_t>{1}) ||
        !constants.IsInitializer(scale) || !constants.IsInitializer(zp) ||
        paddle::dialect::QuantizationType(op) != "pertensor") return false;
    const auto scales = constants.Read(scale), zps = constants.Read(zp);
    return scales.size() == 1 && zps.size() == 1 && std::isfinite(scales[0]) && scales[0] > 0;
}

DenseTensorType HalfType(Value value) {
    const auto type = AsTensorType(value);
    return DenseTensorType::get(type.ir_context(), Float16Type::get(type.ir_context()), type.dims(),
                                type.data_layout(), type.lod(), type.offset());
}

bool Convert(Operation * attention, const QuantizationContext & constants, const std::vector<Value> & outputs) {
    if (!IsNamed(attention, "pd_op.attention") || attention->num_operands() != 3 || attention->num_results() != 1 ||
        !ValueDtype(attention->result(0)).isa<Float32Type>() ||
        !static_tensor::Private(attention->result(0), &outputs)) return false;
    auto use = attention->result(0).use_begin();
    if (use->index() != 0 || !Boundary(use->owner(), true, constants)) return false;
    std::vector<Operation *> dqs;
    std::vector<Type> half_types;
    for (uint32_t i = 0; i < 3; ++i) {
        const auto input = attention->operand_source(i);
        if (!input) return false;
        auto * dq = input.defining_op();
        if (!Boundary(dq, false, constants) || static_tensor::Exported(input, &outputs)) return false;
        // Repeated Q/K/V edges may share a DQ, but no outside real observer may.
        for (auto edge = input.use_begin(); edge != input.use_end(); ++edge)
            if (edge->owner() != attention) return false;
        if (std::find(dqs.begin(), dqs.end(), dq) == dqs.end()) dqs.push_back(dq);
        half_types.push_back(HalfType(input));
    }
    const auto shape = paddle::dialect::ValidateAttention(half_types, attention->attributes(), false);
    if (shape != ValueDims(attention->result(0))) return false;
    // All boundaries and observers are checked before changing any SSA type.
    const auto dtype = paddle::dialect::DataTypeAttribute::get(attention->ir_context(), phi::DataType::FLOAT16);
    for (auto * dq : dqs) {
        dq->set_attribute("dtype", dtype);
        dq->result(0).set_type(HalfType(dq->result(0)));
    }
    attention->result(0).set_type(HalfType(attention->result(0)));
    return true;
}

}  // namespace

AttentionPrecisionPass::AttentionPrecisionPass() : Pass("attention_precision_pass", 1) {}

void AttentionPrecisionPass::Run(Operation * op) {
    if (!Has(kQuantizationContextAttr) || !Has(kGraphOutputsAttr)) return;
    const auto & constants = Get<QuantizationContext>(kQuantizationContextAttr);
    const auto & outputs = Get<std::vector<Value>>(kGraphOutputsAttr);
    for (auto & candidate : op->dyn_cast<ModuleOp>().block()) Convert(&candidate, constants, outputs);
}

std::unique_ptr<Pass> CreateAttentionPrecisionPass() { return std::make_unique<AttentionPrecisionPass>(); }

}  // namespace pir

REGISTER_IR_PASS(attention_precision_pass, pir::AttentionPrecisionPass);
