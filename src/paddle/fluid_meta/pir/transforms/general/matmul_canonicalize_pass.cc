// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/matmul_canonicalize_pass.h"

#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {
using namespace static_tensor;

bool FloatOp(Operation * op, uint32_t data_operands) {
    const auto precision = op->attribute("precision");
    if (precision && (!precision.isa<StrAttribute>() || precision.dyn_cast<StrAttribute>().AsString() != "float")) return false;
    for (uint32_t i = data_operands; i < op->num_operands(); ++i) if (op->operand_source(i)) return false;
    return true;
}

// A last-two-axis permutation is exactly the RHS transpose flag. Keep this
// operand-local: other observers of the transposed value retain their view.
bool FoldRhsTranspose(Operation * mm, std::vector<Value> * outputs) {
    if (!IsNamed(mm, "pd_op.matmul") || mm->num_operands() < 2 || mm->num_results() != 1 || !FloatOp(mm, 3)) return false;
    const auto dtype = ValueDtype(mm->result(0));
    if ((!dtype.isa<Float16Type>() && !dtype.isa<Float32Type>()) ||
        ValueDtype(mm->operand_source(1)) != dtype) return false;
    auto * transpose = mm->operand_source(1).defining_op();
    Dims perm;
    if (!Permutation(transpose, &perm) || perm.size() < 2) return false;
    const auto rank = static_cast<int64_t>(perm.size());
    for (int64_t axis = 0; axis < rank - 2; ++axis) if (perm[axis] != axis) return false;
    if (perm[rank - 2] != rank - 1 || perm[rank - 1] != rank - 2) return false;
    const auto flag = mm->attribute("transB");
    if (flag && !flag.isa<BoolAttribute>()) return false;
    const bool transposed = flag && flag.dyn_cast<BoolAttribute>().data();
    mm->operand(1).set_source(transpose->operand_source(0));
    mm->set_attribute("transB", BoolAttribute::get(mm->ir_context(), !transposed));
    if (transpose->use_empty() && !Exported(transpose->result(0), outputs)) transpose->Erase();
    return true;
}

bool Matrix(Operation * op) {
    if (!IsNamed(op, "pd_op.matmul") || op->num_operands() < 2 || op->num_results() != 1 || !FloatOp(op, 3)) return false;
    const auto a = ValueDims(op->operand_source(0)), b = ValueDims(op->operand_source(1)), y = ValueDims(op->result(0));
    const auto dtype = ValueDtype(op->result(0));
    if ((!dtype.isa<Float16Type>() && !dtype.isa<Float32Type>()) || ValueDtype(op->operand_source(0)) != dtype ||
        ValueDtype(op->operand_source(1)) != dtype || a.size() < 2 || b.size() != 2 || y.size() != a.size()) return false;
    bool transposed = false;
    for (const char * key : {"transA", "transB"}) {
        const auto attr = op->attribute(key);
        if (attr && !attr.isa<BoolAttribute>()) return false;
        const bool flag = attr && attr.dyn_cast<BoolAttribute>().data();
        if (std::string(key) == "transA" && flag) return false;
        if (std::string(key) == "transB") transposed = flag;
    }
    int64_t count;
    if (!Product(a, &count) || !Product(b, &count) || !Product(y, &count) ||
        a.back() != b[transposed ? 1 : 0] || y.back() != b[transposed ? 0 : 1] ||
        !std::equal(a.begin(), a.end()-1, y.begin())) return false;
    if (op->num_operands() > 2 && op->operand_source(2) &&
        (ValueDims(op->operand_source(2)) != Dims{y.back()} || ValueDtype(op->operand_source(2)) != dtype)) return false;
    return true;
}

// Row reframing also applies to the existing constant INT8 matrix ABI. Keep
// this admission separate from floating transpose and Split-bias rewrites.
bool IntegerMatrixRows(Operation * op) {
    if (!IsNamed(op, "pd_op.matmul") || op->num_operands() != 9 || op->num_results() != 1) return false;
    const auto precision = op->attribute("precision").dyn_cast<StrAttribute>();
    if (!precision || precision.AsString() != "int8") return false;
    // Reframing changes prefix axes; only per-tensor feature/output maps are
    // independent of that frame. Weight axes remain untouched.
    for (const char * key : {"quantize_type_0", "quantize_type_out"}) {
        const auto encoding = op->attribute(key).dyn_cast<StrAttribute>();
        if (!encoding || encoding.AsString() != "pertensor") return false;
    }
    if (op->attribute("quant_axis_0") || op->attribute("quant_axis_out")) return false;
    for (uint32_t i = 3; i < 9; ++i) if (!op->operand_source(i)) return false;
    const auto a = ValueDims(op->operand_source(0)), b = ValueDims(op->operand_source(1));
    const auto y = ValueDims(op->result(0));
    if (!ValueDtype(op->result(0)).isa<Int8Type>() || !ValueDtype(op->operand_source(0)).isa<Int8Type>() ||
        !ValueDtype(op->operand_source(1)).isa<Int8Type>() || a.size() < 2 || b.size() != 2 || y.size() != a.size()) return false;
    bool trans_b = false;
    for (const char * key : {"transA", "transB"}) {
        const auto attr = op->attribute(key);
        if (attr && !attr.isa<BoolAttribute>()) return false;
        const bool flag = attr && attr.dyn_cast<BoolAttribute>().data();
        if (std::string(key) == "transA" && flag) return false;
        if (std::string(key) == "transB") trans_b = flag;
    }
    int64_t count;
    if (!Product(a, &count) || !Product(b, &count) || !Product(y, &count) ||
        a.back() != b[trans_b ? 1 : 0] || y.back() != b[trans_b ? 0 : 1] ||
        !std::equal(a.begin(), a.end()-1, y.begin())) return false;
    const auto bias = op->operand_source(2);
    return !bias || (ValueDims(bias) == Dims{y.back()} && ValueDtype(bias).isa<Float32Type>());
}

bool NaturalRoles(Operation * reshape) {
    const auto roles = paddle::dialect::GetReshapeResultRoles(reshape);
    if (!roles) return true;
    using Role = paddle::dialect::AxisRole;
    std::vector<Role> expected(ValueDims(reshape->result(0)).size(), Role::kBatch);
    if (expected.size() < 2) return false;
    expected[expected.size()-2] = Role::kSpatial;
    expected.back() = Role::kChannel;
    return *roles == expected;
}

bool FoldViews(Operation * mm, Block & block, const TensorDataContext * constants, std::vector<Value> * outputs) {
    if ((!Matrix(mm) && !IntegerMatrixRows(mm)) || !constants || !constants->IsInitializer(mm->operand_source(1)) ||
        Exported(mm->result(0), outputs)) return false;
    auto * inner = mm->operand_source(0).defining_op();
    if (!Reshape(inner, constants) || !NaturalRoles(inner)) return false;
    const auto x = inner->operand_source(0);
    auto expected = ValueDims(x);
    if (expected.size() < 2 || expected.back() != ValueDims(mm->operand_source(0)).back()) return false;
    expected.back() = ValueDims(mm->result(0)).back();
    // Every observer of the flat matrix must restore exactly the same natural
    // row frame. Restored values may themselves be shared or caller outputs.
    // Validate the complete use set before modifying any SSA edge.
    std::vector<Operation *> restores;
    for (auto it = mm->result(0).use_begin(); it != mm->result(0).use_end(); ++it) {
        auto * outer = it->owner();
        if (it->index() != 0 || !Reshape(outer, constants) || !NaturalRoles(outer) ||
            ValueDims(outer->result(0)) != expected) return false;
        restores.push_back(outer);
    }
    if (restores.empty()) return false;
    std::vector<Value> operands = mm->operands_source();
    operands[0] = x;
    auto attrs = mm->attributes();
    attrs.erase("sym_shape_str");
    // The original matrix precedes every restoring branch; anchoring there
    // preserves dominance regardless of the restores' relative block order.
    auto * fused = CreateOpBefore(mm, block, mm->name(), operands, attrs, restores.front()->result(0).type());
    for (auto * outer : restores) {
        ReplaceValueAndOutputs(outer->result(0), fused->result(0), outputs);
        outer->Erase();
    }
    mm->Erase();
    return true;
}

bool UnitScales(Operation * op) {
    for (const char * key : {"alpha", "beta"}) {
        const auto attr = op->attribute(key);
        if (attr && (!attr.isa<FloatAttribute>() || attr.dyn_cast<FloatAttribute>().data() != 1.0f)) return false;
    }
    return true;
}

bool HasNoActivation(Operation * op) {
    const auto attr = op->attribute("activation");
    if (!attr) return true;
    const auto str = attr.dyn_cast<StrAttribute>();
    return str && (str.AsString().empty() || str.AsString() == "None");
}

bool IsMetadataAttr(const std::string & key) {
    return key == "sym_shape_str" || key == "source_name" || key == "source_domain" ||
           key == "source_opset" || key.rfind("spine.", 0) == 0;
}

bool PlainAdd(Operation * add) {
    if (!IsNamed(add, "pd_op.add") || add->num_operands() < 2 || add->num_results() != 1 || !FloatOp(add, 2)) {
        return false;
    }
    for (const auto & item : add->attributes()) {
        const auto & key = item.first;
        if (IsMetadataAttr(key)) continue;
        if (key == "precision") {
            const auto str = item.second.dyn_cast<StrAttribute>();
            if (str && str.AsString() == "float") continue;
            return false;
        }
        if (key == "activation") {
            const auto str = item.second.dyn_cast<StrAttribute>();
            if (str && (str.AsString().empty() || str.AsString() == "None")) continue;
            return false;
        }
        return false;
    }
    return true;
}

bool MatchesPhiDataType(Type type, phi::DataType dtype) {
    return (type.isa<Float32Type>() && dtype == phi::DataType::FLOAT32) ||
           (type.isa<Float16Type>() && dtype == phi::DataType::FLOAT16);
}

bool IsConstantDerivable(Value v, const TensorDataContext * constants, std::unordered_map<Value, bool> * memo);

bool ConstantDequantLinear(Operation * dq,
                           const TensorDataContext * constants,
                           std::unordered_map<Value, bool> * memo) {
    if (!IsNamed(dq, "pd_op.dequantize_linear") || dq->num_regions() != 0 || dq->num_operands() != 3 ||
        dq->num_results() != 1) {
        return false;
    }
    const auto out_dtype = ValueDtype(dq->result(0));
    if (!out_dtype.isa<Float32Type>() && !out_dtype.isa<Float16Type>()) {
        return false;
    }
    const auto data = dq->operand_source(0);
    const auto scale = dq->operand_source(1);
    const auto zp = dq->operand_source(2);
    if (!data || !scale || !zp) return false;
    for (Value operand : {data, scale, zp}) {
        if (!IsConstantDerivable(operand, constants, memo)) return false;
    }
    const auto int_dtype = ValueDtype(data);
    const auto scale_dtype = ValueDtype(scale);
    if (ValueDtype(zp) != int_dtype) return false;
    if (!int_dtype.isa<Int8Type>() && !int_dtype.isa<UInt8Type>() && !int_dtype.isa<Int16Type>() &&
        !int_dtype.isa<Int32Type>()) {
        return false;
    }
    if (!scale_dtype.isa<Float32Type>() &&
        !((int_dtype.isa<Int8Type>() || int_dtype.isa<UInt8Type>() || int_dtype.isa<Int16Type>()) &&
          scale_dtype.isa<Float16Type>())) {
        return false;
    }
    const auto dims = ValueDims(dq->result(0));
    int64_t count = 0;
    if (dims.empty() || ValueDims(data) != dims || !Product(dims, &count)) return false;
    const auto rank = static_cast<int64_t>(dims.size());

    std::string explicit_quantize_type;
    bool has_axis = false;
    int64_t axis_value = 0;
    for (const auto & item : dq->attributes()) {
        const auto & key = item.first;
        if (IsMetadataAttr(key)) continue;
        if (key == "dtype") {
            const auto attr = item.second.dyn_cast<paddle::dialect::DataTypeAttribute>();
            if (!attr || !MatchesPhiDataType(out_dtype, attr.data())) return false;
            continue;
        }
        if (key == "quantize_type") {
            const auto str = item.second.dyn_cast<StrAttribute>();
            if (!str || (str.AsString() != "pertensor" && str.AsString() != "perchannel")) return false;
            explicit_quantize_type = str.AsString();
            continue;
        }
        if (key == "block_size") {
            const auto value = ReadIntegerAttr(item.second);
            if (!value || *value != 0) return false;
            continue;
        }
        if (key == "axis" || key == "quant_axis") {
            const auto value = ReadIntegerAttr(item.second);
            if (!value || *value < -rank || *value >= rank) return false;
            has_axis = true;
            axis_value = *value;
            continue;
        }
        return false;
    }
    const auto scale_dims = ValueDims(scale);
    int64_t scale_count = 0;
    if (scale_dims != ValueDims(zp) || !Product(scale_dims, &scale_count) || scale_count <= 0) return false;
    if (constants->IsInitializer(scale)) {
        const auto scales = constants->Read(scale);
        if (scales.size() != static_cast<size_t>(scale_count)) return false;
        for (double s : scales) {
            if (!std::isfinite(s) || s <= 0.0) return false;
        }
    }
    const bool scalar_params = scale_dims.empty() || scale_dims == Dims{1};
    const std::string quantize_type =
        !explicit_quantize_type.empty() ? explicit_quantize_type : (!has_axis || scalar_params ? "pertensor" : "perchannel");
    if (quantize_type == "pertensor") {
        return scale_count == 1 && scalar_params;
    }
    if (quantize_type == "perchannel") {
        if (!has_axis || scale_dims.size() != 1) return false;
        int64_t axis = axis_value < 0 ? axis_value + rank : axis_value;
        if (axis < 0 || axis >= rank) return false;
        return dims[axis] == scale_count;
    }
    return false;
}

bool IsConstantDerivable(Value v, const TensorDataContext * constants, std::unordered_map<Value, bool> * memo) {
    if (!v || !constants) return false;
    if (const auto it = memo->find(v); it != memo->end()) return it->second;
    if (constants->IsInitializer(v)) {
        (*memo)[v] = true;
        return true;
    }
    // Insert false defensively to guard against malformed cyclic IR.
    (*memo)[v] = false;
    auto * op = v.defining_op();
    if (!op || op->num_regions() != 0 || op->num_results() != 1) return false;
    const auto dims = ValueDims(v);
    int64_t count = 0;
    if (!Product(dims, &count)) return false;
    if (op->name() == "pd_op.dequantize_linear") {
        const bool ok = ConstantDequantLinear(op, constants, memo);
        (*memo)[v] = ok;
        return ok;
    }
    static const std::unordered_set<std::string> kPurePrepOps{
        "pd_op.cast",
        "pd_op.copy",
        "pd_op.assign",
        "pd_op.assign_value",
        "pd_op.reshape",
        "pd_op.flatten",
        "pd_op.permute_single_axis",
        "pd_op.squeeze",
        "pd_op.unsqueeze",
        "pd_op.concat",
        "pd_op.multiply",
        "pd_op.divide",
        "pd_op.subtract",
        "pd_op.add",
    };
    if (kPurePrepOps.count(op->name()) == 0) return false;
    if (const auto precision = op->attribute("precision")) {
        const auto str = precision.dyn_cast<StrAttribute>();
        if (!str || str.AsString() != "float") return false;
    }
    bool has_operand = false;
    for (uint32_t i = 0; i < op->num_operands(); ++i) {
        const auto operand = op->operand_source(i);
        if (!operand) continue;
        has_operand = true;
        if (!IsConstantDerivable(operand, constants, memo)) return false;
    }
    const bool ok = has_operand || op->name() == "pd_op.assign_value";
    (*memo)[v] = ok;
    return ok;
}

bool ValidMatmulAttrsForBiasFusion(Operation * mm, bool is_int8, Type y_dtype) {
    for (const auto & item : mm->attributes()) {
        const auto & key = item.first;
        if (IsMetadataAttr(key)) continue;
        if (key == "precision" || key == "transA" || key == "transB" || key == "alpha" || key == "beta" ||
            key == "activation") {
            continue;
        }
        if (is_int8) {
            if (key == "out_dtype") {
                const auto attr = item.second.dyn_cast<paddle::dialect::DataTypeAttribute>();
                if (!attr || !MatchesPhiDataType(y_dtype, attr.data())) return false;
                continue;
            }
            if (key == "quantize_type_0" || key == "quantize_type_1" || key == "quant_axis_0" ||
                key == "quant_axis_1") {
                continue;
            }
        }
        return false;
    }
    return true;
}

bool FuseMatmulBias(Operation * mm, Block & block, const TensorDataContext * constants, std::vector<Value> * outputs) {
    if (!constants || !IsNamed(mm, "pd_op.matmul") || mm->num_operands() < 2 || mm->num_results() != 1) return false;
    if (mm->num_operands() > 2 && mm->operand_source(2)) return false;
    if (!Private(mm->result(0), outputs) || !UnitScales(mm) || !HasNoActivation(mm)) return false;

    const auto y = mm->result(0);
    const auto y_dtype = ValueDtype(y);
    if (!y_dtype.isa<Float32Type>() && !y_dtype.isa<Float16Type>()) return false;

    const auto precision_attr = mm->attribute("precision");
    std::string precision = "float";
    if (precision_attr) {
        const auto str = precision_attr.dyn_cast<StrAttribute>();
        if (!str) return false;
        precision = str.AsString();
    }
    const bool is_int8 = precision == "int8";
    if (precision != "float" && !is_int8) return false;
    if (!ValidMatmulAttrsForBiasFusion(mm, is_int8, y_dtype)) return false;

    std::unordered_map<Value, bool> const_memo;
    const auto a = mm->operand_source(0);
    const auto b = mm->operand_source(1);
    if (!a || !b) return false;
    if (is_int8) {
        if (mm->num_operands() != 9 || !ValueDtype(a).isa<Int8Type>() || !ValueDtype(b).isa<Int8Type>()) return false;
        for (uint32_t i = 3; i < 7; ++i) {
            if (!mm->operand_source(i)) return false;
        }
        for (uint32_t i = 7; i < 9; ++i) {
            if (mm->operand_source(i)) return false;
        }
        if (!HasPackedMatmulWeight(b, mm->operand_source(6), *constants)) return false;
    } else {
        if (!FloatOp(mm, 3) || ValueDtype(a) != y_dtype || ValueDtype(b) != y_dtype) return false;
        if (!IsConstantDerivable(b, constants, &const_memo)) {
            return false;
        }
    }

    bool trans_b = false;
    for (const char * key : {"transA", "transB"}) {
        const auto attr = mm->attribute(key);
        if (attr && !attr.isa<BoolAttribute>()) return false;
        const bool flag = attr && attr.dyn_cast<BoolAttribute>().data();
        if (std::string(key) == "transA" && flag) return false;
        if (std::string(key) == "transB") trans_b = flag;
    }

    const auto a_dims = ValueDims(a);
    const auto b_dims = ValueDims(b);
    const auto y_dims = ValueDims(y);
    if (a_dims.size() < 2 || b_dims.size() != 2 || y_dims.size() != a_dims.size()) return false;
    if (b_dims[0] <= 0 || b_dims[1] <= 0) return false;
    const int64_t rhs_k = b_dims[trans_b ? 1 : 0];
    const int64_t rhs_n = b_dims[trans_b ? 0 : 1];
    if ((a_dims.back() >= 0 && a_dims.back() != rhs_k) || y_dims.back() != rhs_n) return false;
    if (!std::equal(a_dims.begin(), a_dims.end() - 1, y_dims.begin())) return false;

    auto * add = y.use_begin()->owner();
    if (!PlainAdd(add) || ValueDtype(add->result(0)) != y_dtype || ValueDims(add->result(0)) != y_dims) return false;
    const bool lhs = add->operand_source(0) == y;
    const bool rhs = add->operand_source(1) == y;
    if (lhs == rhs) return false;
    const auto raw_bias = add->operand_source(lhs ? 1 : 0);
    if (!raw_bias || ValueDtype(raw_bias) != y_dtype) return false;

    const auto bias_dims = ValueDims(raw_bias);
    if (bias_dims.empty() || bias_dims.size() > y_dims.size() || bias_dims.back() != rhs_n) return false;
    for (size_t i = 0; i + 1 < bias_dims.size(); ++i) {
        if (bias_dims[i] != 1) return false;
    }

    // Any constant-derivable bias (FP32/FP16 initializer, DQ(bias), Cast, Reshape,
    // etc.) can be fused into both requant and dequant/real-output MatMul paths and
    // evaluated in QDQ folding or hoisted to module_init.
    if (!IsConstantDerivable(raw_bias, constants, &const_memo)) {
        return false;
    }

    auto * ctx = mm->ir_context();
    Value bias = raw_bias;
    Operation * squeeze = nullptr;
    if (bias_dims.size() > 1) {
        std::vector<Attribute> axes;
        axes.reserve(bias_dims.size() - 1);
        for (size_t i = 0; i + 1 < bias_dims.size(); ++i) {
            axes.push_back(Int64Attribute::get(ctx, static_cast<int64_t>(i)));
        }
        squeeze = CreateOpBefore(add, block, "pd_op.squeeze", {raw_bias},
                                 {{"axis", ArrayAttribute::get(ctx, axes)}},
                                 MakeTensorType(ctx, y_dtype, {rhs_n}));
        if (!squeeze) return false;
        bias = squeeze->result(0);
    }

    Operation * cast = nullptr;
    if (is_int8 && ValueDtype(bias).isa<Float16Type>()) {
        // Real-output INT8 dense epilogues require an FP32 bias operand.
        cast = CreateOpBefore(
            add, block, "pd_op.cast", {bias},
            {{"dtype", paddle::dialect::DataTypeAttribute::get(ctx, phi::DataType::FLOAT32)}},
            MakeTensorType(ctx, Float32Type::get(ctx), {rhs_n}));
        if (!cast) {
            if (squeeze) squeeze->Erase();
            return false;
        }
        bias = cast->result(0);
    }

    auto operands = mm->operands_source();
    if (operands.size() < 3) operands.resize(3);
    operands[2] = bias;
    auto attrs = mm->attributes();
    attrs.erase("sym_shape_str");
    // Recreate before `add` so any bias preparation op (such as DQ) placed
    // between `mm` and `add` dominates the fused matmul.
    auto * fused = CreateOpBefore(add, block, mm->name(), operands, attrs, add->result(0).type());
    if (!fused) {
        if (cast) cast->Erase();
        if (squeeze) squeeze->Erase();
        return false;
    }
    CopySourceProvenance(mm->result(0), fused->result(0));
    ReplaceValueAndOutputs(add->result(0), fused->result(0), outputs);
    add->Erase();
    mm->Erase();
    return true;
}

// Reframe a column bias Add without changing its integer arithmetic or maps.
bool IntegerColumnAdd(Operation * add, Value part, int64_t width, size_t restored_rank,
                      const TensorDataContext * constants, uint32_t * data_slot) {
    if (!IsNamed(add, "pd_op.add") || add->num_operands() != 8 || add->num_results() != 1 ||
        !ValueDtype(part).isa<Int8Type>() || add->result(0).type() != part.type()) return false;
    const bool lhs = add->operand_source(0) == part, rhs = add->operand_source(1) == part;
    if (lhs == rhs) return false;
    *data_slot = lhs ? 0 : 1;
    const auto bias = add->operand_source(1-*data_slot);
    if (!bias || ValueDims(bias) != Dims{width} || !ValueDtype(bias).isa<Int8Type>() ||
        !constants->IsInitializer(bias)) return false;
    const auto precision = add->attribute("precision").dyn_cast<StrAttribute>();
    if (!precision || precision.AsString() != "int8") return false;
    for (const auto & item : add->attributes()) {
        const auto & key = item.first;
        if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0 || key == "precision") continue;
        if (key == "compute_dtype") {
            // Shared QDQ binding records the existing, row-invariant F32
            // arithmetic explicitly. Keep the validated attribute on the clone.
            const auto dtype = item.second.dyn_cast<StrAttribute>();
            if (!dtype || dtype.AsString() != "float32") return false;
            continue;
        }
        if (key != "quantize_type_0" && key != "quantize_type_1" && key != "quantize_type_out" &&
            key != "quant_axis_0" && key != "quant_axis_1" && key != "quant_axis_out") return false;
    }
    for (uint32_t i = 0; i < 3; ++i) {
        const auto suffix = i == 2 ? std::string("out") : std::to_string(i);
        const auto encoding = add->attribute("quantize_type_"+suffix).dyn_cast<StrAttribute>();
        if (!encoding || encoding.AsString() != "pertensor") return false;
        const auto axis_attr = add->attribute("quant_axis_"+suffix);
        if (axis_attr) {
            const auto i64 = axis_attr.dyn_cast<Int64Attribute>();
            const auto i32 = axis_attr.dyn_cast<Int32Attribute>();
            if (!i64 && !i32) return false;
            const auto axis = i64 ? i64.data() : i32.data();
            const int64_t old_rank = i == 2 ? ValueDims(part).size() : ValueDims(add->operand_source(i)).size();
            const int64_t new_rank = i == 2 || i == *data_slot ? restored_rank : old_rank;
            if (axis < -old_rank || axis >= old_rank || axis < -new_rank || axis >= new_rank) return false;
        }
        const auto scale = add->operand_source(2+2*i), zp = add->operand_source(3+2*i);
        if (!scale || !zp || !ValueDtype(scale).isa<Float32Type>() || !ValueDtype(zp).isa<Int8Type>() ||
            ValueDims(scale) != ValueDims(zp) || (!ValueDims(scale).empty() && ValueDims(scale) != Dims{1}) ||
            !constants->IsInitializer(scale) || !constants->IsInitializer(zp)) return false;
        const auto scales = constants->Read(scale), zps = constants->Read(zp);
        if (scales.size() != 1 || zps.size() != 1 || !std::isfinite(scales[0]) || scales[0] <= 0) return false;
    }
    return true;
}

bool FoldSplitViews(Operation * split, Block & block, const TensorDataContext * constants,
                    std::vector<Value> * outputs) {
    Dims sections;
    if (!constants || !ColumnSections(split, constants, &sections)) return false;
    auto * mm = split->operand_source(0).defining_op();
    Operation * middle = nullptr;
    if (IsNamed(mm, "pd_op.reshape")) {
        middle = mm;
        if (!Reshape(middle, constants) || !NaturalRoles(middle) || !Private(middle->result(0), outputs)) return false;
        mm = middle->operand_source(0).defining_op();
    }
    if ((!Matrix(mm) && !IntegerMatrixRows(mm)) || !constants->IsInitializer(mm->operand_source(1)) || !Private(mm->result(0), outputs) ||
        ValueDims(mm->result(0)).back() != ValueDims(split->operand_source(0)).back()) return false;
    auto * inner = mm->operand_source(0).defining_op();
    if (!Reshape(inner, constants) || paddle::dialect::GetReshapeResultRoles(inner)) return false;
    const auto x = inner->operand_source(0);
    auto shape = ValueDims(x);
    if (!SingletonBatches(shape) || shape.back() != ValueDims(mm->operand_source(0)).back()) return false;
    std::vector<Operation *> terminals;
    std::vector<Operation *> adds;
    std::vector<uint32_t> data_slots;
    std::vector<Type> types;
    for (uint32_t i = 0; i < split->num_results(); ++i) {
        const auto part = split->result(i);
        if (!Private(part, outputs)) return false;
        auto * terminal = part.use_begin()->owner();
        Operation * add = nullptr;
        uint32_t data_slot = 0;
        Value restored = part;
        if (IsNamed(terminal, "pd_op.add")) {
            if (!IntegerMatrixRows(mm) || !IntegerColumnAdd(terminal, part, sections[i], shape.size(), constants, &data_slot) ||
                !Private(terminal->result(0), outputs)) return false;
            add = terminal;
            restored = add->result(0);
            terminal = restored.use_begin()->owner();
        }
        auto expected = shape;
        expected.back() = sections[i];
        if (!Reshape(terminal, constants) || !NaturalRoles(terminal) ||
            terminal->operand_source(0) != restored || ValueDims(terminal->result(0)) != expected) return false;
        terminals.push_back(terminal);
        adds.push_back(add);
        data_slots.push_back(data_slot);
        types.push_back(terminal->result(0).type());
    }
    // The complete private column-preserving chain proves that the natural
    // internal row frame can be replaced by the observable terminal frame.
    shape.back() = ValueDims(mm->result(0)).back();
    auto operands = mm->operands_source();
    operands[0] = x;
    auto attrs = mm->attributes();
    attrs.erase("sym_shape_str");
    auto * fused = CreateOpBefore(split, block, mm->name(), operands, attrs,
                                  MakeTensorType(mm->ir_context(), ValueDtype(x), shape));
    operands = split->operands_source();
    operands[0] = fused->result(0);
    attrs = split->attributes();
    attrs.erase("sym_shape_str");
    attrs["axis"] = Int64Attribute::get(split->ir_context(), shape.size()-1);
    auto * columns = Operation::Create(operands, attrs, types, split->info());
    block.insert(Block::Iterator(*split), columns);
    for (size_t i = 0; i < terminals.size(); ++i) {
        Value result = columns->result(i);
        if (auto * add = adds[i]) {
            auto add_operands = add->operands_source();
            add_operands[data_slots[i]] = result;
            auto add_attrs = add->attributes();
            add_attrs.erase("sym_shape_str");
            // Keep late bias/encoding definitions before their existing use.
            result = CreateOpBefore(add, block, add->name(), add_operands, add_attrs, types[i])->result(0);
        }
        ReplaceValueAndOutputs(terminals[i]->result(0), result, outputs);
        terminals[i]->Erase();
        if (adds[i]) adds[i]->Erase();
    }
    split->Erase();
    if (middle) middle->Erase();
    mm->Erase();
    return true;
}

bool FuseBias(Operation * split, const TensorDataContext * constants, std::vector<Value> * outputs) {
    Dims sections;
    if (!constants || !ColumnSections(split, constants, &sections)) return false;
    const auto input = split->operand_source(0);
    const auto shape = ValueDims(input);
    if (!Private(input, outputs)) return false;
    auto * mm = input.defining_op();
    if (Reshape(mm, constants)) {
        const auto before = ValueDims(mm->operand_source(0));
        if (before.empty() || before.back() != shape.back() || !Private(mm->operand_source(0), outputs)) return false;
        mm = mm->operand_source(0).defining_op();
    }
    if (!Matrix(mm) || !constants->IsInitializer(mm->operand_source(1)) || !UnitScales(mm) ||
        mm->num_operands() < 3 || mm->operand_source(2)) return false;
    const auto dtype = ValueDtype(input);
    if (dtype != ValueDtype(mm->result(0))) return false;
    std::vector<Operation *> adds;
    std::vector<Value> biases;
    int64_t offset = 0;
    for (uint32_t i = 0; i < split->num_results(); ++i) {
        const auto part = split->result(i);
        auto expected = shape;
        expected.back() = sections[i];
        if (sections[i] <= 0 || sections[i] > shape.back()-offset || ValueDims(part) != expected ||
            ValueDtype(part) != dtype || !Private(part, outputs)) return false;
        offset += sections[i];
        auto * add = part.use_begin()->owner();
        if (!IsNamed(add, "pd_op.add") || add->num_operands() < 2 || add->num_results() != 1 || !FloatOp(add, 2) ||
            ValueDims(add->result(0)) != expected || ValueDtype(add->result(0)) != dtype) return false;
        const auto column = add->operand_source(add->operand_source(0) == part ? 1 : 0);
        if (ValueDims(column) != Dims{sections[i]} || ValueDtype(column) != dtype || !constants->IsInitializer(column)) return false;
        biases.push_back(column);
        adds.push_back(add);
    }
    if (offset != shape.back()) return false;
    // Keep the preparation DAG explicit. All bias initializers dominate the
    // matrix; prepack owns materialization and the subsequent f32 bias cast.
    auto * concat = CreateOpBefore(mm, *split->GetParent(), "pd_op.concat", biases,
                                    {{"axis", Int64Attribute::get(mm->ir_context(), 0)}},
                                    MakeTensorType(mm->ir_context(), dtype, {offset}));
    mm->operand(2).set_source(concat->result(0));
    for (size_t i = 0; i < adds.size(); ++i) {
        ReplaceValueAndOutputs(adds[i]->result(0), split->result(i), outputs);
        adds[i]->Erase();
    }
    return true;
}

class MatmulTransposeFoldPass : public Pass {
  public:
    MatmulTransposeFoldPass() : Pass("matmul_transpose_fold_pass", 2) {}
    void Run(Operation * module) override {
        auto & block = module->dyn_cast<ModuleOp>().block();
        auto * outputs = ::pir::GraphOutputs(*this);
        std::vector<Operation *> matrices;
        for (auto & op : block) if (IsNamed(&op, "pd_op.matmul")) matrices.push_back(&op);
        for (auto * mm : matrices) while (FoldRhsTranspose(mm, outputs)) {}
    }
};
class MatmulViewFoldPass : public Pass {
  public:
    MatmulViewFoldPass() : Pass("matmul_view_fold_pass", 2) {}
    void Run(Operation * module) override {
        auto & block = module->dyn_cast<ModuleOp>().block();
        auto * outputs = ::pir::GraphOutputs(*this);
        auto * constants = ::pir::GraphTensors(*this);
        std::vector<Operation *> splits;
        for (auto & op : block) if (IsNamed(&op, "pd_op.split")) splits.push_back(&op);
        for (auto * split : splits) FoldSplitViews(split, block, constants, outputs);
        // One rewrite can erase several later restoring views. Snapshot only
        // matrices, which other candidates never erase, rather than iterators
        // into the mutable block.
        std::vector<Operation *> matrices;
        for (auto & op : block) if (IsNamed(&op, "pd_op.matmul")) matrices.push_back(&op);
        for (auto * mm : matrices) FoldViews(mm, block, constants, outputs);
    }
};
class MatmulSplitBiasPass : public Pass {
  public:
    MatmulSplitBiasPass() : Pass("matmul_split_bias_pass", 2) {}
    void Run(Operation * module) override {
        auto & block = module->dyn_cast<ModuleOp>().block();
        auto * outputs = ::pir::GraphOutputs(*this);
        auto * constants = ::pir::GraphTensors(*this);
        std::vector<Operation *> splits;
        for (auto & op : block) if (IsNamed(&op, "pd_op.split")) splits.push_back(&op);
        for (auto * split : splits) FuseBias(split, constants, outputs);
    }
};
class MatmulBiasFusionPass : public Pass {
  public:
    MatmulBiasFusionPass() : Pass("matmul_bias_fusion_pass", 2) {}
    void Run(Operation * module) override {
        auto & block = module->dyn_cast<ModuleOp>().block();
        auto * outputs = ::pir::GraphOutputs(*this);
        auto * constants = ::pir::GraphTensors(*this);
        std::vector<Operation *> matrices;
        for (auto & op : block) if (IsNamed(&op, "pd_op.matmul")) matrices.push_back(&op);
        for (auto * mm : matrices) FuseMatmulBias(mm, block, constants, outputs);
    }
};
}  // namespace
std::unique_ptr<Pass> CreateMatmulTransposeFoldPass() { return std::make_unique<MatmulTransposeFoldPass>(); }
std::unique_ptr<Pass> CreateMatmulViewFoldPass() { return std::make_unique<MatmulViewFoldPass>(); }
std::unique_ptr<Pass> CreateMatmulSplitBiasPass() { return std::make_unique<MatmulSplitBiasPass>(); }
std::unique_ptr<Pass> CreateMatmulBiasFusionPass() { return std::make_unique<MatmulBiasFusionPass>(); }
}  // namespace pir
