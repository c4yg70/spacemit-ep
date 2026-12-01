// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/ir_adapter.h"
#include "framework/spine_graph.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/dialect/operator/utils/utils.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"
#include <climits>

namespace spacemit::operator_impl {
namespace {
using framework::SpineNode;

const SpineNode & Node(void * h) {
    return *static_cast<SpineNode *>(h);
}

const pir::Operation & Op(void * h) {
    return *static_cast<pir::Operation *>(h);
}

[[noreturn]] void WrongType(const std::string & name) {
    SPINE_THROW_INVALID_ARGUMENT("Default attribute type mismatch: {}", name);
}
}  // namespace

IRAdapter::IRAdapter(void * h, IRHandleType t) : handle_(h), type_(t) {
    if (!h || (t != IRHandleType::kSpineNode && t != IRHandleType::kPirOperation)) {
        SPINE_THROW_INVALID_ARGUMENT("invalid Default IR handle");
    }
}

std::optional<core::SpineDims> IRAdapter::ShapeDerivedInput(size_t index) const {
    if (type_ != IRHandleType::kPirOperation || index >= Op(handle_).num_operands()) {
        return std::nullopt;
    }
    const auto value    = Op(handle_).operand_source(index);
    auto *     producer = value ? value.defining_op() : nullptr;
    if (!producer || producer->name() != "pd_op.shape64" || producer->num_operands() != 1) {
        return std::nullopt;
    }
    const auto type = producer->operand_source(0).type().dyn_cast<pir::DenseTensorType>();
    SPINE_EXPECT(type, "Default Shape64 requires a tensor source");
    return ::common::vectorize(type.dims());
}

bool IRAdapter::HasExact(const std::string & k) const {
    return type_ == IRHandleType::kSpineNode ? Node(handle_).Attributes().count(k) != 0 :
                                               Op(handle_).attributes().count(k) != 0;
}

bool IRAdapter::Has(const std::string & k) const {
    return HasExact(k);
}

DLDataType IRAdapter::DataType(const std::string & name, DLDataType fallback) const {
    if (!HasExact(name)) {
        return fallback;
    }
    if (type_ == IRHandleType::kSpineNode) {
        const auto value = Int(name, 0);
        SPINE_EXPECT(value >= 0 && value <= INT_MAX, "Invalid ONNX dtype attribute {}", name);
        // Preserve logical BOOL; SpineTensor represents its storage as bytes.
        return value == ONNX_NAMESPACE::TensorProto_DataType_BOOL ?
                   core::dtype::kBool :
                   framework::SpineTensor::ConvertToDType(static_cast<int>(value));
    }
    const auto attr = Op(handle_).attribute(name).dyn_cast<paddle::dialect::DataTypeAttribute>();
    if (!attr) {
        WrongType(name);
    }
    return attr.data() == phi::DataType::UNDEFINED ?
               core::dtype::kUndefined :
               cinn::tile_compiler::PirTypeToDType(paddle::dialect::TransToIrDataType(attr.data()));
}

int64_t IRAdapter::Int(const std::string & name, int64_t fallback) const {
    const auto k = name;
    if (!HasExact(k)) {
        return fallback;
    }
    if (type_ == IRHandleType::kSpineNode) {
        const auto & a = Node(handle_).Attributes().at(k);
        if (!a.has_i()) {
            WrongType(name);
        }
        return a.i();
    }
    auto a = Op(handle_).attributes().at(k);
    if (auto v = a.dyn_cast<pir::Int64Attribute>()) {
        return v.data();
    }
    if (auto v = a.dyn_cast<pir::Int32Attribute>()) {
        return v.data();
    }
    WrongType(name);
}

float IRAdapter::Float(const std::string & name, float fallback) const {
    const auto k = name;
    if (!HasExact(k)) {
        return fallback;
    }
    if (type_ == IRHandleType::kSpineNode) {
        const auto & a = Node(handle_).Attributes().at(k);
        if (!a.has_f()) {
            WrongType(name);
        }
        return a.f();
    }
    if (auto a = Op(handle_).attributes().at(k).dyn_cast<pir::FloatAttribute>()) {
        return a.data();
    }
    if (auto a = Op(handle_).attributes().at(k).dyn_cast<pir::DoubleAttribute>()) {
        return static_cast<float>(a.data());
    }
    WrongType(name);
}

double IRAdapter::Double(const std::string & name, double fallback) const {
    const auto key = name;
    if (!HasExact(key)) {
        return fallback;
    }
    if (type_ == IRHandleType::kSpineNode) {
        const auto & attribute = Node(handle_).Attributes().at(key);
        if (!attribute.has_f()) {
            WrongType(name);
        }
        return attribute.f();
    }
    if (auto attribute = Op(handle_).attributes().at(key).dyn_cast<pir::DoubleAttribute>()) {
        return attribute.data();
    }
    if (auto attribute = Op(handle_).attributes().at(key).dyn_cast<pir::FloatAttribute>()) {
        return attribute.data();
    }
    WrongType(name);
}

bool IRAdapter::Bool(const std::string & name, bool fallback) const {
    const auto k = name;
    if (!HasExact(k)) {
        return fallback;
    }
    if (type_ == IRHandleType::kPirOperation) {
        if (auto a = Op(handle_).attributes().at(k).dyn_cast<pir::BoolAttribute>()) {
            return a.data();
        }
    }
    auto v = Int(name, fallback);
    if (v != 0 && v != 1) {
        WrongType(name);
    }
    return v != 0;
}

std::string IRAdapter::String(const std::string & name, const std::string & fallback) const {
    const auto k = name;
    if (!HasExact(k)) {
        return fallback;
    }
    if (type_ == IRHandleType::kSpineNode) {
        const auto & a = Node(handle_).Attributes().at(k);
        if (!a.has_s()) {
            WrongType(name);
        }
        return a.s();
    }
    if (auto a = Op(handle_).attributes().at(k).dyn_cast<pir::StrAttribute>()) {
        return a.AsString();
    }
    if (name == "approximate") {
        if (auto a = Op(handle_).attributes().at(k).dyn_cast<pir::BoolAttribute>()) {
            return a.data() ? "tanh" : "none";
        }
    }
    WrongType(name);
}

std::vector<int64_t> IRAdapter::Ints(const std::string & name, const std::vector<int64_t> & fallback) const {
    const auto k = name;
    if (!HasExact(k)) {
        return fallback;
    }
    if (type_ == IRHandleType::kSpineNode) {
        const auto & a = Node(handle_).Attributes().at(k);
        if (a.type() != ONNX_NAMESPACE::AttributeProto_AttributeType_INTS) {
            WrongType(name);
        }
        return { a.ints().begin(), a.ints().end() };
    }
    auto a = Op(handle_).attributes().at(k);
    if (auto ints = a.dyn_cast<paddle::dialect::IntArrayAttribute>()) {
        return ints.data().GetData();
    }
    auto array = a.dyn_cast<pir::ArrayAttribute>();
    if (!array) {
        WrongType(name);
    }
    std::vector<int64_t> result;
    for (auto e : array.AsVector()) {
        if (auto v = e.dyn_cast<pir::Int64Attribute>()) {
            result.push_back(v.data());
        } else if (auto v = e.dyn_cast<pir::Int32Attribute>()) {
            result.push_back(v.data());
        } else {
            WrongType(name);
        }
    }
    return result;
}

std::vector<float> IRAdapter::Floats(const std::string & name, const std::vector<float> & fallback) const {
    const auto k = name;
    if (!HasExact(k)) {
        return fallback;
    }
    if (type_ == IRHandleType::kSpineNode) {
        const auto & a = Node(handle_).Attributes().at(k);
        if (a.type() != ONNX_NAMESPACE::AttributeProto_AttributeType_FLOATS) {
            WrongType(name);
        }
        return { a.floats().begin(), a.floats().end() };
    }
    auto array = Op(handle_).attributes().at(k).dyn_cast<pir::ArrayAttribute>();
    if (!array) {
        WrongType(name);
    }
    std::vector<float> result;
    for (auto e : array.AsVector()) {
        if (auto v = e.dyn_cast<pir::FloatAttribute>()) {
            result.push_back(v.data());
        } else {
            WrongType(name);
        }
    }
    return result;
}

std::string IRAdapter::Name() const {
    return type_ == IRHandleType::kSpineNode ? Node(handle_).Name() : String("source_name", Op(handle_).name());
}

std::string IRAdapter::Domain() const {
    return type_ == IRHandleType::kSpineNode ? Node(handle_).OpDomain() : String("source_domain", "");
}

int64_t IRAdapter::Version() const {
    return type_ == IRHandleType::kSpineNode ? Node(handle_).SinceVersion() : Int("source_opset", 0);
}

std::string IRAdapter::OpType() const {
    return type_ == IRHandleType::kSpineNode ? Node(handle_).OpType() : Op(handle_).name();
}
}  // namespace spacemit::operator_impl
