// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/attention_precision_pass.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <unordered_map>
#include <vector>

#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/attention_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/transpose_rewrite_pass.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
namespace {

bool Boundary(Operation * op, bool quantize, const TensorDataContext & constants) {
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

bool ConvertClosedQuantized(Operation * attention, const TensorDataContext & constants,
                            const std::vector<Value> & outputs) {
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

Operation * CreateCastBefore(Operation * anchor, Block & block, Value src, phi::DataType target_dtype, Type out_type) {
    auto * ctx = anchor->ir_context();
    auto * cast = Operation::Create(
        {src}, {{"dtype", paddle::dialect::DataTypeAttribute::get(ctx, target_dtype)}}, {out_type},
        ctx->GetRegisteredOpInfo("pd_op.cast"));
    block.insert(Block::Iterator(*anchor), cast);
    return cast;
}

bool StaticSingletonView(Operation * op, const TensorDataContext * constants) {
    if (IsNamed(op, "pd_op.reshape")) {
        if (!static_tensor::Reshape(op, constants)) return false;
        const auto non_unit = [](Value value) {
            auto dims = ValueDims(value);
            dims.erase(std::remove(dims.begin(), dims.end(), 1), dims.end());
            return dims;
        };
        return non_unit(op->operand_source(0)) == non_unit(op->result(0));
    }
    if (!IsNamed(op, "pd_op.squeeze") && !IsNamed(op, "pd_op.unsqueeze")) return false;
    // Imported constant axes are canonical attributes. Never rely on a declared
    // result shape to prove a runtime axis or an unresolved singleton.
    int64_t count;
    if (op->num_operands() != 1 || !static_tensor::Product(ValueDims(op->operand_source(0)), &count)) return false;
    try {
        const auto types = paddle::dialect::InferMetaForOp(op->name(), op->operands_source(), op->attributes());
        return types.size() == 1 && types.front() == op->result(0).type();
    } catch (const std::invalid_argument &) {
        return false;
    }
}

// Walk outwards from Attention. Only move as far as the last permutation:
// views by themselves save no traffic and may belong to the packed path.
std::vector<Operation *> PrivateLayout(Value edge, bool input, Block & block,
                                      const std::vector<Value> & outputs, const TensorDataContext * constants) {
    std::vector<Operation *> path;
    size_t end = 0;
    while (static_tensor::Private(edge, &outputs)) {
        if (!input && edge.use_begin()->index() != 0) break;
        auto * op = input ? edge.defining_op() : edge.use_begin()->owner();
        if (!op || op->GetParent() != &block || op->num_operands() == 0 || !op->operand_source(0) ||
            op->num_results() != 1 || !ValueDtype(op->operand_source(0)).isa<Float32Type>() ||
            !ValueDtype(op->result(0)).isa<Float32Type>()) break;
        static_tensor::Dims perm;
        if (static_tensor::Permutation(op, &perm)) {
            // Keep matrix transposes in their original dtype. A multi-step
            // decomposition can move the last axis even when the final perm does not.
            if (!IsSingleOuterAxisMove(perm) || ValueDims(op->result(0)).back() <= 1) break;
            end = path.size() + 1;
        } else if (!StaticSingletonView(op, constants)) {
            break;
        }
        path.push_back(op);
        edge = input ? op->operand_source(0) : op->result(0);
    }
    path.resize(end);
    return path;
}

bool ConvertFloatingToHalf(Operation * attention, Block & block, std::vector<Value> * outputs,
                           bool move_casts, const TensorDataContext * constants,
                           std::unordered_map<Value, Value> * f32_to_f16_cache,
                           ShapeConstraintIRAnalysis * shape_analysis) {
    const bool swin = IsNamed(attention, "pd_op.swin_attention");
    if (!swin && !IsNamed(attention, "pd_op.attention")) return false;
    const uint32_t n_in = attention->num_operands();
    if ((swin ? n_in != 5 : (n_in != 3 && n_in != 4)) || attention->num_results() != 1) return false;
    Value result = attention->result(0);
    if (!ValueDtype(result).isa<Float32Type>()) return false;

    std::vector<Type> half_types;
    half_types.reserve(n_in);
    for (uint32_t i = 0; i < n_in; ++i) {
        const Value input = attention->operand_source(i);
        if (!input || !ValueDtype(input).isa<Float32Type>()) return false;
        half_types.push_back(HalfType(input));
    }
    try {
        const auto shape = swin ? paddle::dialect::ValidateSwinAttention(half_types, attention->attributes(), false)
                                : paddle::dialect::ValidateAttention(half_types, attention->attributes(), false);
        if (shape != ValueDims(result)) return false;
    } catch (const std::invalid_argument &) {
        return false;
    }

    // All operands and the FP16 contract are validated before mutating IR.
    // Reuse casts per source value across topologically ordered attention ops
    // so shared masks (e.g. a graph-level attention_mask) are cast once.
    for (uint32_t i = 0; i < n_in; ++i) {
        const Value src = attention->operand_source(i);
        if (move_casts && i < 3) {
            const auto path = PrivateLayout(src, true, block, *outputs, constants);
            if (!path.empty()) {
                // Insert before the first layout op. A cached cast of its source
                // may have been inserted later and need not dominate this use.
                auto * first = path.back();
                const auto raw = first->operand_source(0);
                const auto half = CreateCastBefore(first, block, raw, phi::DataType::FLOAT16, HalfType(raw))->result(0);
                if (shape_analysis) shape_analysis->ShareShapeOrData(raw, half);
                first->operand(0).set_source(half);
                for (auto * op : path) op->result(0).set_type(HalfType(op->result(0)));
                continue;
            }
        }
        Value half_val;
        if (auto it = f32_to_f16_cache->find(src); it != f32_to_f16_cache->end()) {
            half_val = it->second;
        } else {
            auto * in_cast = CreateCastBefore(attention, block, src, phi::DataType::FLOAT16, half_types[i]);
            half_val = in_cast->result(0);
            if (shape_analysis) shape_analysis->ShareShapeOrData(src, half_val);
            f32_to_f16_cache->emplace(src, half_val);
        }
        attention->operand(i).set_source(half_val);
    }

    auto * anchor = attention;
    if (move_casts) {
        for (auto * op : PrivateLayout(result, false, block, *outputs, constants)) {
            result.set_type(HalfType(result));
            anchor = op;
            result = op->result(0);
        }
    }
    std::vector<OpOperand> old_uses;
    for (auto it = result.use_begin(); it != result.use_end(); ++it) old_uses.push_back(*it);
    const Type original_type = result.type();
    result.set_type(HalfType(result));

    auto * ctx = attention->ir_context();
    auto * out_cast = Operation::Create(
        {result}, {{"dtype", paddle::dialect::DataTypeAttribute::get(ctx, phi::DataType::FLOAT32)}}, {original_type},
        ctx->GetRegisteredOpInfo("pd_op.cast"));
    block.insert(std::next(Block::Iterator(*anchor)), out_cast);
    const Value restored = out_cast->result(0);
    if (shape_analysis) shape_analysis->ShareShapeOrData(result, restored);
    for (auto & use : old_uses) use.set_source(restored);
    if (outputs != nullptr) {
        for (auto & out : *outputs) {
            if (out == result) out = restored;
        }
    }
    return true;
}

}  // namespace

AttentionPrecisionPass::AttentionPrecisionPass(bool cast_fp32_to_fp16, bool move_casts)
    : Pass("attention_precision_pass", 1), cast_fp32_to_fp16_(cast_fp32_to_fp16), move_casts_(move_casts) {}

void AttentionPrecisionPass::Run(Operation * op) {
    const auto * constants = ::pir::GraphTensors(*this);
    auto * outputs = ::pir::GraphOutputs(*this);
    if (!cast_fp32_to_fp16_ && (!constants || !outputs)) return;

    Block & block = op->dyn_cast<ModuleOp>().block();
    std::vector<Operation *> candidates;
    for (auto & candidate : block) {
        if (IsNamed(&candidate, "pd_op.attention") || IsNamed(&candidate, "pd_op.swin_attention")) {
            candidates.push_back(&candidate);
        }
    }
    if (candidates.empty()) return;

    ShapeConstraintIRAnalysis * shape_analysis = nullptr;
    if (auto * program = op->GetParentProgram()) {
        shape_analysis = &ShapeAnalysisManager::Instance().Get(program);
    }
    std::unordered_map<Value, Value> f32_to_f16_cache;
    for (auto * candidate : candidates) {
        if (constants && outputs && ConvertClosedQuantized(candidate, *constants, *outputs)) continue;
        if (cast_fp32_to_fp16_) {
            ConvertFloatingToHalf(candidate, block, outputs, move_casts_ && outputs, constants,
                                  &f32_to_f16_cache, shape_analysis);
        }
    }
}

std::unique_ptr<Pass> CreateAttentionPrecisionPass(bool cast_fp32_to_fp16, bool move_casts) {
    return std::make_unique<AttentionPrecisionPass>(cast_fp32_to_fp16, move_casts);
}

}  // namespace pir

REGISTER_IR_PASS(attention_precision_pass, pir::AttentionPrecisionPass);
