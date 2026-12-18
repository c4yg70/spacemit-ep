// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/matmul_dequant_fusion_pass.h"

#include <cmath>

#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {
using namespace static_tensor;

bool Attributes(Operation * op, const std::vector<std::string> & accepted) {
    for (const auto & item : op->attributes()) {
        if (item.first == "sym_shape_str" || item.first.rfind("spine.", 0) == 0) continue;
        if (std::find(accepted.begin(), accepted.end(), item.first) == accepted.end()) return false;
    }
    return true;
}

bool Axis(Operation * op, const std::string & key, int64_t rank, int64_t * value) {
    const auto attr = op->attribute(key);
    if (!attr) return true;
    const auto i64 = attr.dyn_cast<Int64Attribute>();
    const auto i32 = attr.dyn_cast<Int32Attribute>();
    if (!i64 && !i32) return false;
    *value = i64 ? i64.data() : i32.data();
    if (*value < -rank || *value >= rank) return false;
    if (*value < 0) *value += rank;
    return true;
}

bool ScalarMap(Value scale, Value zp, const TensorDataContext & constants) {
    if (!scale || !zp || !ValueDtype(scale).isa<Float32Type>() || !ValueDtype(zp).isa<Int8Type>() ||
        ValueDims(scale) != ValueDims(zp) || (!ValueDims(scale).empty() && ValueDims(scale) != Dims{1}) ||
        !constants.IsInitializer(scale) || !constants.IsInitializer(zp)) return false;
    const auto scales = constants.Read(scale), zps = constants.Read(zp);
    return scales.size() == 1 && zps.size() == 1 && std::isfinite(scales[0]) && scales[0] > 0;
}

bool ScalarEncoding(Operation * op, const std::string & suffix, uint32_t slot, Value data,
                    const TensorDataContext & constants) {
    const auto type = op->attribute("quantize_type_" + suffix).dyn_cast<StrAttribute>();
    int64_t axis = 0;
    return type && type.AsString() == "pertensor" &&
           Axis(op, "quant_axis_" + suffix, ValueDims(data).size(), &axis) &&
           ScalarMap(op->operand_source(slot), op->operand_source(slot + 1), constants);
}

bool IntegerMatrix(Operation * mm, const TensorDataContext & constants, const std::vector<Value> & outputs) {
    if (!IsNamed(mm, "pd_op.matmul") || mm->num_operands() != 9 || mm->num_results() != 1 ||
        !Private(mm->result(0), &outputs) ||
        !Attributes(mm, {"precision", "transA", "transB", "alpha", "beta", "quantize_type_0",
                         "quantize_type_1", "quantize_type_out", "quant_axis_0", "quant_axis_1", "quant_axis_out"})) return false;
    const auto precision = mm->attribute("precision").dyn_cast<StrAttribute>();
    if (!precision || precision.AsString() != "int8") return false;
    const auto x = mm->operand_source(0), w = mm->operand_source(1), y = mm->result(0);
    if (!x || !w || !ValueDtype(x).isa<Int8Type>() || !ValueDtype(w).isa<Int8Type>() ||
        !ValueDtype(y).isa<Int8Type>() || !constants.IsInitializer(w)) return false;
    bool trans_b = false;
    for (const char * key : {"transA", "transB"}) {
        const auto flag = mm->attribute(key);
        if (flag && !flag.isa<BoolAttribute>()) return false;
        const bool transposed = flag && flag.dyn_cast<BoolAttribute>().data();
        if (std::string(key) == "transA" && transposed) return false;
        if (std::string(key) == "transB") trans_b = transposed;
    }
    for (const char * key : {"alpha", "beta"}) {
        const auto attr = mm->attribute(key);
        if (attr && (!attr.isa<FloatAttribute>() || attr.dyn_cast<FloatAttribute>().data() != 1.0f)) return false;
    }
    const auto xd = ValueDims(x), wd = ValueDims(w), yd = ValueDims(y);
    int64_t count;
    if (xd.size() < 2 || wd.size() != 2 || yd.size() != xd.size() || !Product(xd, &count) ||
        !Product(wd, &count) || !Product(yd, &count) || xd.back() != wd[trans_b ? 1 : 0] ||
        yd.back() != wd[trans_b ? 0 : 1] || !std::equal(xd.begin(), xd.end()-1, yd.begin())) return false;
    const auto bias = mm->operand_source(2);
    if (bias && (!ValueDtype(bias).isa<Float32Type>() || ValueDims(bias) != Dims{yd.back()})) return false;
    if (!ScalarEncoding(mm, "0", 3, x, constants) || !ScalarEncoding(mm, "out", 7, y, constants)) return false;
    const auto ws = mm->operand_source(5), wz = mm->operand_source(6);
    if (!ws || !wz || !ValueDtype(ws).isa<Float32Type>() || !ValueDtype(wz).isa<Int8Type>() ||
        !constants.IsInitializer(ws) || !constants.IsInitializer(wz)) return false;
    const auto scales = constants.Read(ws), zps = constants.Read(wz);
    const auto encoding = mm->attribute("quantize_type_1").dyn_cast<StrAttribute>();
    if (!encoding) return false;
    int64_t axis = -1;
    if (!Axis(mm, "quant_axis_1", 2, &axis)) return false;
    if (encoding.AsString() == "pertensor") {
        if (!ScalarMap(ws, wz, constants)) return false;
    } else if (encoding.AsString() == "perchannel") {
        if (axis != (trans_b ? 0 : 1) || ValueDims(ws) != Dims{yd.back()} ||
            (ValueDims(wz) != ValueDims(ws) && ValueDims(wz) != Dims{1} && !ValueDims(wz).empty())) return false;
    } else return false;
    return !scales.empty() && !zps.empty() &&
           std::all_of(scales.begin(), scales.end(), [](double v) { return std::isfinite(v) && v > 0; }) &&
           std::all_of(zps.begin(), zps.end(), [](double v) { return v == 0; });
}

bool Dequant(Operation * dq, Value input, Value scale, Value zp, const TensorDataContext & constants) {
    if (!IsNamed(dq, "pd_op.dequantize_linear") || dq->num_operands() != 3 || dq->num_results() != 1 ||
        dq->operand_source(0) != input || ValueDims(dq->result(0)) != ValueDims(input) ||
        !Attributes(dq, {"dtype", "quantize_type", "axis", "quant_axis", "block_size"})) return false;
    const auto dtype = ValueDtype(dq->result(0));
    if ((!dtype.isa<Float16Type>() && !dtype.isa<Float32Type>()) ||
        !ScalarMap(dq->operand_source(1), dq->operand_source(2), constants)) return false;
    int64_t axis = 0;
    if (!Axis(dq, "axis", ValueDims(input).size(), &axis) ||
        !Axis(dq, "quant_axis", ValueDims(input).size(), &axis)) return false;
    return paddle::dialect::QuantizationType(dq) == "pertensor" &&
           paddle::dialect::DequantizeResultDtype(dq->attributes(), Float32Type::get(dq->ir_context())) == dtype &&
           SameParameter(scale, dq->operand_source(1), &constants) &&
           SameParameter(zp, dq->operand_source(2), &constants);
}

Operation * RealMatrix(Operation * mm, Value bias, Type dtype) {
    auto operands = mm->operands_source();
    operands[2] = bias;
    operands[7] = operands[8] = Value();
    auto attrs = mm->attributes();
    for (const char * key : {"quantize_type_out", "quant_axis_out", "sym_shape_str"})
        attrs.erase(key);
    attrs["out_dtype"] = paddle::dialect::DataTypeAttribute::get(mm->ir_context(),
        dtype.isa<Float16Type>() ? phi::DataType::FLOAT16 : phi::DataType::FLOAT32);
    auto * fused = CreateOpBefore(mm, *mm->GetParent(), mm->name(), operands, attrs,
                                  MakeTensorType(mm->ir_context(), dtype, ValueDims(mm->result(0))));
    CopySourceProvenance(mm->result(0), fused->result(0));
    return fused;
}

bool FuseSplit(Operation * mm, const TensorDataContext & constants, std::vector<Value> & outputs) {
    auto * split = mm->result(0).use_begin()->owner();
    Dims sections;
    if (!ColumnSections(split, &constants, &sections) || split->operand_source(0) != mm->result(0) ||
        !Attributes(split, {"axis", "split", "num_outputs"})) return false;
    std::vector<Operation *> adds, dqs;
    std::vector<Type> result_types;
    std::vector<std::vector<Value>> bias_dq_operands;
    const auto existing_bias = mm->operand_source(2);
    if (existing_bias && !constants.IsInitializer(existing_bias)) return false;
    for (uint32_t i = 0; i < split->num_results(); ++i) {
        const auto part = split->result(i);
        if (!Private(part, &outputs)) return false;
        auto * add = part.use_begin()->owner();
        if (!IsNamed(add, "pd_op.add") || add->num_operands() != 8 || add->num_results() != 1 ||
            !Private(add->result(0), &outputs) || add->result(0).type() != part.type() ||
            !Attributes(add, {"precision", "quantize_type_0", "quantize_type_1", "quantize_type_out",
                             "quant_axis_0", "quant_axis_1", "quant_axis_out"})) return false;
        const auto precision = add->attribute("precision").dyn_cast<StrAttribute>();
        if (!precision || precision.AsString() != "int8") return false;
        const bool lhs = add->operand_source(0) == part, rhs = add->operand_source(1) == part;
        if (lhs == rhs) return false;
        const uint32_t slot = lhs ? 0 : 1;
        const auto column = add->operand_source(1-slot);
        if (!column || !ValueDtype(column).isa<Int8Type>() || ValueDims(column) != Dims{sections[i]} ||
            !constants.IsInitializer(column)) return false;
        for (uint32_t j = 0; j < 3; ++j)
            if (!ScalarEncoding(add, j == 2 ? "out" : std::to_string(j), 2+2*j,
                                j == 2 ? add->result(0) : add->operand_source(j), constants)) return false;
        if (!SameParameter(mm->operand_source(7), add->operand_source(2+2*slot), &constants) ||
            !SameParameter(mm->operand_source(8), add->operand_source(3+2*slot), &constants)) return false;
        auto * dq = add->result(0).use_begin()->owner();
        if (!Dequant(dq, add->result(0), add->operand_source(6), add->operand_source(7), constants)) return false;
        if (!dqs.empty() && ValueDtype(dq->result(0)) != ValueDtype(dqs.front()->result(0))) return false;
        bias_dq_operands.push_back({column, add->operand_source(2+2*(1-slot)), add->operand_source(3+2*(1-slot))});
        adds.push_back(add);
        dqs.push_back(dq);
        result_types.push_back(dq->result(0).type());
    }
    // Commit only after every branch, map and constant has been validated.
    // Keep constant evaluation in the existing prepack DAG. The frontend only
    // states each bias's encoding and its position along the matrix N axis.
    std::vector<Value> columns_bias;
    const auto f32 = Float32Type::get(mm->ir_context());
    for (size_t i = 0; i < bias_dq_operands.size(); ++i) {
        columns_bias.push_back(CreateOpBefore(mm, *mm->GetParent(), "pd_op.dequantize_linear", bias_dq_operands[i],
            {{"dtype", paddle::dialect::DataTypeAttribute::get(mm->ir_context(), phi::DataType::FLOAT32)},
             {"quantize_type", StrAttribute::get(mm->ir_context(), "pertensor")}},
            MakeTensorType(mm->ir_context(), f32, {sections[i]}))->result(0));
    }
    const auto bias_type = MakeTensorType(mm->ir_context(), f32, {ValueDims(mm->result(0)).back()});
    auto real_bias = CreateOpBefore(mm, *mm->GetParent(), "pd_op.concat", columns_bias,
        {{"axis", Int64Attribute::get(mm->ir_context(), 0)}}, bias_type)->result(0);
    if (existing_bias) {
        real_bias = CreateOpBefore(mm, *mm->GetParent(), "pd_op.add", {existing_bias, real_bias}, {}, bias_type)->result(0);
    }
    auto * fused = RealMatrix(mm, real_bias, ValueDtype(dqs.front()->result(0)));
    auto operands = split->operands_source();
    operands[0] = fused->result(0);
    auto attrs = split->attributes();
    attrs.erase("sym_shape_str");
    auto * columns = Operation::Create(operands, attrs, result_types, split->info());
    split->GetParent()->insert(Block::Iterator(*split), columns);
    for (size_t i = 0; i < dqs.size(); ++i) {
        Value result = columns->result(i);
        // Standalone pass users also retain an ordinary operation at the port.
        if (Exported(dqs[i]->result(0), &outputs))
            result = CreateOpBefore(dqs[i], *mm->GetParent(), "pd_op.copy", {result}, {}, result.type())->result(0);
        ReplaceValueAndOutputs(dqs[i]->result(0), result, &outputs);
        dqs[i]->Erase();
        adds[i]->Erase();
    }
    split->Erase();
    mm->Erase();
    return true;
}

class MatmulDequantFusionPass : public Pass {
 public:
    MatmulDequantFusionPass() : Pass("matmul_dequant_fusion_pass", 1) {}
    void Run(Operation * module) override {
        if (!::pir::GraphTensors(*this) || !::pir::GraphOutputs(*this)) return;
        auto & constants = *::pir::GraphTensors(*this);
        auto & outputs = *::pir::GraphOutputs(*this);
        std::vector<Operation *> matrices;
        for (auto & op : module->dyn_cast<ModuleOp>().block()) if (IsNamed(&op, "pd_op.matmul")) matrices.push_back(&op);
        for (auto * mm : matrices) {
            if (!IntegerMatrix(mm, constants, outputs)) continue;
            auto * dq = mm->result(0).use_begin()->owner();
            if (Dequant(dq, mm->result(0), mm->operand_source(7), mm->operand_source(8), constants)) {
                auto * fused = RealMatrix(mm, mm->operand_source(2), ValueDtype(dq->result(0)));
                ReplaceValueAndOutputs(dq->result(0), fused->result(0), &outputs);
                dq->Erase();
                mm->Erase();
            } else {
                FuseSplit(mm, constants, outputs);
            }
        }
    }
};
}  // namespace

std::unique_ptr<Pass> CreateMatmulDequantFusionPass() { return std::make_unique<MatmulDequantFusionPass>(); }
}  // namespace pir
