// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/yolo_decode_fusion_pass.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <optional>
#include <unordered_set>

#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/yolo_decode_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {
using Dims = std::vector<int64_t>;

std::optional<Dims> Integers(::pir::Attribute attr) {
    if (!attr) return std::nullopt;
    if (auto array = attr.dyn_cast<paddle::dialect::IntArrayAttribute>()) return array.data().GetData();
    auto array = attr.dyn_cast<::pir::ArrayAttribute>();
    if (!array) return std::nullopt;
    Dims values;
    for (size_t i = 0; i < array.size(); ++i) {
        auto v = array.at(i).dyn_cast<::pir::Int64Attribute>();
        if (!v) return std::nullopt;
        values.push_back(v.data());
    }
    return values;
}

std::optional<Dims> ConstantIntegers(::pir::Value value, const QuantizationContext * constants) {
    if (!value) return std::nullopt;
    auto type = value.type().dyn_cast<::pir::DenseTensorType>();
    if (!type || type.dims().size() != 1 || type.dims()[0] <= 0) return std::nullopt;
    if (auto literal = ::paddle::dialect::ReadAssignValueIntegers(value)) return literal;
    const auto * bytes = constants ? constants->Find(value) : nullptr;
    const size_t width = type.dtype().isa<::pir::Int64Type>() ? 8 : type.dtype().isa<::pir::Int32Type>() ? 4 : 0;
    if (!bytes || !width || static_cast<uint64_t>(type.dims()[0]) > std::numeric_limits<size_t>::max() / width ||
        bytes->size() != static_cast<size_t>(type.dims()[0]) * width) return std::nullopt;
    Dims values(type.dims()[0]);
    for (size_t i = 0; i < values.size(); ++i) {
        if (width == 8) std::memcpy(&values[i], bytes->data() + i * width, width);
        else {
            int32_t v;
            std::memcpy(&v, bytes->data() + i * width, width);
            values[i] = v;
        }
    }
    return values;
}

bool Attributes(::pir::Operation * op, std::initializer_list<const char *> allowed) {
    for (const auto & item : op->attributes()) {
        if (item.first == "sym_shape_str") continue;  // Shape-analysis metadata is not an operator attribute.
        if (std::none_of(allowed.begin(), allowed.end(), [&](const char * key) { return item.first == key; })) return false;
    }
    return true;
}

bool Integer(::pir::Operation * op, const char * key, int64_t expected, int64_t fallback) {
    auto attr = op->attribute(key);
    if (!attr) return expected == fallback;
    auto value = attr.dyn_cast<::pir::Int64Attribute>();
    return value && value.data() == expected;
}

bool Axis(::pir::Operation * op, int64_t axis, int64_t rank) {
    auto attr = op->attribute("axis").dyn_cast<::pir::Int64Attribute>();
    return attr && (attr.data() == axis || attr.data() == axis - rank);
}

bool String(::pir::Operation * op, const char * key, const char * expected, const char * fallback) {
    auto attr = op->attribute(key);
    if (!attr) return std::string(expected) == fallback;
    auto value = attr.dyn_cast<::pir::StrAttribute>();
    return value && value.AsString() == expected;
}

bool Array(::pir::Operation * op, const char * key, const Dims & expected) {
    auto actual = Integers(op->attribute(key));
    return actual && *actual == expected;
}

bool PlainInputs(::pir::Operation * op, size_t count) {
    if (op->num_operands() < count) return false;
    for (size_t i = 0; i < op->num_operands(); ++i) {
        if (static_cast<bool>(op->operand_source(i)) != (i < count)) return false;
    }
    return true;
}

::pir::Operation * Producer(::pir::Value value, const char * name, size_t inputs) {
    if (!value) return nullptr;
    auto * op = value.defining_op();
    return IsNamed(op, name) && op->num_results() == 1 && op->result(0) == value && PlainInputs(op, inputs) ? op : nullptr;
}

bool Arithmetic(::pir::Operation * op) {
    return Attributes(op, {"precision"}) && String(op, "precision", "float", "float");
}

bool SamePair(::pir::Operation * op, ::pir::Value a, ::pir::Value b) {
    return (op->operand_source(0) == a && op->operand_source(1) == b) ||
           (op->operand_source(0) == b && op->operand_source(1) == a);
}

bool Reshape(::pir::Operation * op, const Dims & expected, const QuantizationContext * constants) {
    if (!Attributes(op, {"shape", "allowzero"}) ||
        (!Integer(op, "allowzero", 0, 0) && !Integer(op, "allowzero", 1, 0))) return false;
    auto target = Integers(op->attribute("shape"));
    if (op->num_operands() > 1 && op->operand_source(1)) {
        auto operand = ConstantIntegers(op->operand_source(1), constants);
        if (!operand || (target && *target != *operand)) return false;
        target = operand;
    }
    if (!target || target->size() != expected.size()) return false;
    const auto input = ValueDims(op->operand_source(0));
    int inferred = -1;
    int64_t count = 1, specified = 1;
    for (auto d : input) {
        if (d <= 0 || count > std::numeric_limits<int64_t>::max() / d) return false;
        count *= d;
    }
    for (size_t i = 0; i < target->size(); ++i) {
        auto & d = (*target)[i];
        if (d == 0 && Integer(op, "allowzero", 0, 0)) {
            if (i >= input.size()) return false;
            d = input[i];
        }
        if (d == -1) {
            if (inferred >= 0) return false;
            inferred = static_cast<int>(i);
        } else {
            if (d <= 0 || specified > std::numeric_limits<int64_t>::max() / d) return false;
            specified *= d;
        }
    }
    if (inferred >= 0) {
        if (count % specified) return false;
        (*target)[inferred] = count / specified;
    } else if (count != specified) return false;
    return *target == expected;
}

bool Slice(::pir::Operation * op, int64_t start, int64_t end) {
    return Attributes(op, {"axes", "starts", "ends", "strides"}) &&
           (Array(op, "axes", {1}) || Array(op, "axes", {-2})) && Array(op, "starts", {start}) &&
           Array(op, "ends", {end}) && (!op->attribute("strides") || Array(op, "strides", {1}));
}

bool TryFuse(::pir::Operation * root, ::pir::Block & block, std::vector<::pir::Value> * outputs,
             const QuantizationContext * constants) {
    if (!IsNamed(root, "pd_op.concat") || root->num_results() != 1 || !PlainInputs(root, 2) ||
        !Attributes(root, {"axis"}) || !Axis(root, 1, 3)) return false;
    auto * multiply = Producer(root->operand_source(0), "pd_op.multiply", 2);
    auto * sigmoid = Producer(root->operand_source(1), "pd_op.sigmoid", 1);
    if (!multiply || !sigmoid || !Arithmetic(multiply) || !Attributes(sigmoid, {})) return false;
    for (size_t side = 0; side < 2; ++side) {
        auto * concat = Producer(multiply->operand_source(side), "pd_op.concat", 2);
        if (!concat || !Attributes(concat, {"axis"}) || !Axis(concat, 1, 3)) continue;
        auto * divide = Producer(concat->operand_source(0), "pd_op.divide", 2);
        auto * size = Producer(concat->operand_source(1), "pd_op.subtract", 2);
        if (!divide || !size) continue;
        auto * sum = Producer(divide->operand_source(0), "pd_op.add", 2);
        auto * right = Producer(size->operand_source(0), "pd_op.add", 2);
        auto * left = Producer(size->operand_source(1), "pd_op.subtract", 2);
        if (!sum || !right || !left || !SamePair(sum, left->result(0), right->result(0))) continue;
        if (!Arithmetic(divide) || !Arithmetic(size) || !Arithmetic(sum) || !Arithmetic(left) || !Arithmetic(right)) continue;
        auto * first = Producer(left->operand_source(1), "pd_op.slice", 1);
        if (!first) continue;
        auto * reshape2 = first->operand_source(0).defining_op();
        if (!IsNamed(reshape2, "pd_op.reshape") || reshape2->num_results() != 1 || reshape2->num_operands() < 1 ||
            reshape2->num_operands() > 2 || !reshape2->operand_source(0)) continue;
        ::pir::Operation * second = nullptr;
        ::pir::Value right_offset;
        for (size_t j = 0; j < 2; ++j) {
            auto * candidate = Producer(right->operand_source(j), "pd_op.slice", 1);
            if (candidate && candidate->operand_source(0) == first->operand_source(0)) {
                second = candidate;
                right_offset = right->operand_source(1-j);
            }
        }
        if (!second) continue;
        auto * transpose2 = Producer(reshape2->operand_source(0), "pd_op.transpose", 1);
        if (!transpose2 || !Attributes(transpose2, {"perm"}) || !Array(transpose2, "perm", {0,3,1,2})) continue;
        auto * conv = Producer(transpose2->operand_source(0), "pd_op.conv2d", 2);
        if (!conv || !Attributes(conv, {"data_format", "weight_format", "kernel_shape", "strides", "dilations",
                                       "pads", "auto_pad", "group", "precision", "paddings", "groups", "padding_algorithm"}) ||
            !String(conv, "data_format", "NHWC", "NCHW") || !String(conv, "weight_format", "OIHW", "OIHW") ||
            !String(conv, "precision", "float", "float") || !Integer(conv, "group", 1, 1) || !Integer(conv, "groups", 1, 1) ||
            (!String(conv, "auto_pad", "NOTSET", "NOTSET") && !String(conv, "auto_pad", "VALID", "NOTSET")) ||
            (!String(conv, "padding_algorithm", "NOTSET", "NOTSET") && !String(conv, "padding_algorithm", "VALID", "NOTSET"))) continue;
        bool geometry = true;
        for (const char * key : {"kernel_shape", "strides", "dilations"}) {
            geometry &= !conv->attribute(key) || Array(conv, key, {1,1});
        }
        geometry &= !conv->attribute("pads") || Array(conv, "pads", {0,0}) || Array(conv, "pads", {0,0,0,0});
        geometry &= !conv->attribute("paddings") || Array(conv, "paddings", {0,0}) || Array(conv, "paddings", {0,0,0,0});
        if (!geometry) continue;
        auto * transpose1 = Producer(conv->operand_source(0), "pd_op.transpose", 1);
        if (!transpose1 || !Attributes(transpose1, {"perm"}) || !Array(transpose1, "perm", {0,1,3,2})) continue;
        auto * softmax = Producer(transpose1->operand_source(0), "pd_op.softmax", 1);
        if (!softmax || !Attributes(softmax, {"axis"}) || !Axis(softmax, 2, 4)) continue;
        auto * reshape1 = softmax->operand_source(0).defining_op();
        if (!IsNamed(reshape1, "pd_op.reshape") || reshape1->num_results() != 1 || reshape1->num_operands() < 1 ||
            reshape1->num_operands() > 2 || !reshape1->operand_source(0)) continue;
        auto * split = reshape1->operand_source(0).defining_op();
        if (!IsNamed(split, "pd_op.split") || split->num_results() != 2 || split->num_operands() < 1 ||
            split->num_operands() > 2 || !split->operand_source(0) || split->result(0) != reshape1->operand_source(0) ||
            split->result(1) != sigmoid->operand_source(0) || !Attributes(split, {"axis", "sections", "split"}) ||
            !Axis(split, 1, 3)) continue;
        const auto raw = split->operand_source(0);
        const auto raw_dims = ValueDims(raw), reshaped = ValueDims(reshape1->result(0)), classes = ValueDims(split->result(1));
        if (raw_dims.size() != 3 || reshaped.size() != 4 || classes.size() != 3) continue;
        const int64_t n = raw_dims[0], g = reshaped[1], x = reshaped[2], f = raw_dims[2], c = classes[1];
        auto * ctx = root->ir_context();
        ::pir::AttributeMap attrs{{"classnum", ::pir::Int64Attribute::get(ctx, c)},
                                 {"gridnum", ::pir::Int64Attribute::get(ctx, g)},
                                 {"data_format", ::pir::StrAttribute::get(ctx, "NCW")}};
        std::vector<::pir::Value> operands{raw, conv->operand_source(1), left->operand_source(0), right_offset,
                                           divide->operand_source(1), multiply->operand_source(1-side)};
        std::vector<::pir::Type> types;
        for (auto v : operands) types.push_back(v.type());
        const auto divisor_type = types[4].dyn_cast<::pir::DenseTensorType>();
        const bool scalar_divisor = divisor_type && divisor_type.dims().size() == 0;
        if (scalar_divisor) {
            // Validate the canonical view without changing the source scalar or its observers.
            types[4] = ::pir::DenseTensorType::get(ctx, divisor_type.dtype(), common::make_ddim(Dims{1}),
                                                  divisor_type.data_layout(), divisor_type.lod(), divisor_type.offset());
        }
        Dims result;
        try { result = paddle::dialect::ValidateYoloDecode(types, attrs); }
        catch (const std::invalid_argument &) { continue; }
        if (!Reshape(reshape1, {n,g,x,f}, constants) || !Reshape(reshape2, {n,g,f}, constants) ||
            !Slice(first, 0, g/2) || !Slice(second, g/2, g)) continue;
        auto sections = Integers(split->attribute("sections"));
        auto legacy_sections = Integers(split->attribute("split"));
        if (legacy_sections) {
            if (sections && *sections != *legacy_sections) continue;
            sections = legacy_sections;
        }
        if (split->num_operands() == 2 && split->operand_source(1)) {
            auto data = ConstantIntegers(split->operand_source(1), constants);
            if (!data || (sections && *sections != *data)) continue;
            sections = data;
        }
        if (!sections || *sections != Dims{g*x,c}) continue;
        const std::vector<std::pair<::pir::Value, Dims>> shapes = {
            {split->result(0), {n,g*x,f}}, {split->result(1), {n,c,f}}, {sigmoid->result(0), {n,c,f}},
            {reshape1->result(0), {n,g,x,f}}, {softmax->result(0), {n,g,x,f}},
            {transpose1->result(0), {n,g,f,x}}, {conv->result(0), {n,g,f,1}},
            {transpose2->result(0), {n,1,g,f}}, {reshape2->result(0), {n,g,f}},
            {first->result(0), {n,g/2,f}}, {second->result(0), {n,g/2,f}},
            {left->result(0), {n,g/2,f}}, {right->result(0), {n,g/2,f}},
            {size->result(0), {n,g/2,f}}, {sum->result(0), {n,g/2,f}}, {divide->result(0), {n,g/2,f}},
            {concat->result(0), {n,g,f}}, {multiply->result(0), {n,g,f}}, {root->result(0), result}};
        if (std::any_of(shapes.begin(), shapes.end(), [&](const auto & entry) {
                return ValueDims(entry.first) != entry.second || ValueDtype(entry.first) != ValueDtype(raw);
            })) continue;
        std::unordered_set<::pir::Operation *> nodes{split, sigmoid, reshape1, softmax, transpose1, conv, transpose2,
                                                   reshape2, first, second, left, right, size, sum, divide, concat, multiply, root};
        bool escapes = std::any_of(operands.begin(), operands.end(),
                                   [&](::pir::Value v) { return nodes.count(v.defining_op()) != 0; });
        for (auto * node : nodes) {
            if (node == root) continue;
            for (auto value : node->results()) {
                if (outputs && std::find(outputs->begin(), outputs->end(), value) != outputs->end()) escapes = true;
                for (auto use = value.use_begin(); use != value.use_end(); ++use) {
                    if (!nodes.count(use->owner())) escapes = true;
                }
            }
        }
        if (escapes) continue;
        if (!ctx->GetRegisteredOpInfo("pd_op.yolo_decode") ||
            (scalar_divisor && !ctx->GetRegisteredOpInfo("pd_op.reshape"))) continue;
        std::vector<::pir::Operation *> ordered;
        for (auto & node : block) if (nodes.count(&node)) ordered.push_back(&node);
        if (scalar_divisor) {
            // All proof is complete. Existing view and constant preparation paths handle the divisor.
            operands[4] = CreateOpBefore(root, block, "pd_op.reshape", {operands[4]},
                {{"shape", ::pir::ArrayAttribute::get(ctx, {::pir::Int64Attribute::get(ctx, 1)})}}, types[4])->result(0);
        }
        auto * fused = CreateOpBefore(root, block, "pd_op.yolo_decode", operands, attrs, root->result(0).type());
        ReplaceValueAndOutputs(root->result(0), fused->result(0), outputs);
        for (auto it = ordered.rbegin(); it != ordered.rend(); ++it) (*it)->Erase();
        return true;
    }
    return false;
}
}  // namespace

YoloDecodeFusionPass::YoloDecodeFusionPass() : ::pir::Pass("yolo_decode_fusion_pass", 2) {}

void YoloDecodeFusionPass::Run(::pir::Operation * op) {
    auto & block = op->dyn_cast<::pir::ModuleOp>().block();
    auto * outputs = Has(kGraphOutputsAttr) ? &Get<std::vector<::pir::Value>>(kGraphOutputsAttr) : nullptr;
    auto * constants = Has(kQuantizationContextAttr) ? &Get<QuantizationContext>(kQuantizationContextAttr) : nullptr;
    bool changed;
    do {
        changed = false;
        for (auto & candidate : block) {
            if (TryFuse(&candidate, block, outputs, constants)) {
                changed = true;
                break;
            }
        }
    } while (changed);
}

std::unique_ptr<::pir::Pass> CreateYoloDecodeFusionPass() { return std::make_unique<YoloDecodeFusionPass>(); }
}  // namespace pir
REGISTER_IR_PASS(yolo_decode_fusion_pass, pir::YoloDecodeFusionPass);
