// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/ir_adapter.h"
#include "framework/spine_graph.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"

namespace spacemit::operator_impl {
namespace {
[[noreturn]] void WrongType(const std::string & name) {
    SPINE_THROW_INVALID_ARGUMENT("Default attribute type mismatch: {}", name);
}
}  // namespace

bool IRAdapter::Has(const std::string & name) const {
    return op_.HasAttribute(name);
}

int64_t IRAdapter::Int(const std::string & name, int64_t fallback) const {
    if (!Has(name)) {
        return fallback;
    }
    if (const auto value = pir::ReadIntegerAttr(op_.attribute(name))) {
        return *value;
    }
    WrongType(name);
}

float IRAdapter::Float(const std::string & name, float fallback) const {
    if (!Has(name)) {
        return fallback;
    }
    const auto attr = op_.attribute(name);
    if (auto value = attr.dyn_cast<pir::FloatAttribute>()) {
        return value.data();
    }
    if (auto value = attr.dyn_cast<pir::DoubleAttribute>()) {
        return static_cast<float>(value.data());
    }
    WrongType(name);
}

double IRAdapter::Double(const std::string & name, double fallback) const {
    if (!Has(name)) {
        return fallback;
    }
    const auto attr = op_.attribute(name);
    if (auto value = attr.dyn_cast<pir::DoubleAttribute>()) {
        return value.data();
    }
    if (auto value = attr.dyn_cast<pir::FloatAttribute>()) {
        return value.data();
    }
    WrongType(name);
}

bool IRAdapter::Bool(const std::string & name, bool fallback) const {
    if (!Has(name)) {
        return fallback;
    }
    if (auto value = op_.attribute<pir::BoolAttribute>(name)) {
        return value.data();
    }
    const auto v = Int(name, fallback);
    if (v != 0 && v != 1) {
        WrongType(name);
    }
    return v != 0;
}

std::string IRAdapter::String(const std::string & name, const std::string & fallback) const {
    if (!Has(name)) {
        return fallback;
    }
    const auto attr = op_.attribute(name);
    if (auto value = attr.dyn_cast<pir::StrAttribute>()) {
        return value.AsString();
    }
    if (name == "approximate") {
        if (auto value = attr.dyn_cast<pir::BoolAttribute>()) {
            return value.data() ? "tanh" : "none";
        }
    }
    WrongType(name);
}

std::vector<int64_t> IRAdapter::Ints(const std::string & name, const std::vector<int64_t> & fallback) const {
    if (!Has(name)) {
        return fallback;
    }
    if (auto values = pir::ReadIntegerArrayAttr(op_.attribute(name))) {
        return std::move(*values);
    }
    WrongType(name);
}

std::vector<float> IRAdapter::Floats(const std::string & name, const std::vector<float> & fallback) const {
    if (!Has(name)) {
        return fallback;
    }
    auto array = op_.attribute<pir::ArrayAttribute>(name);
    if (!array) {
        WrongType(name);
    }
    std::vector<float> result;
    result.reserve(array.size());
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
    const auto * source = pir::SourceOf(op_);
    return source ? source->Name() : op_.name();
}

std::string IRAdapter::Domain() const {
    const auto * source = pir::SourceOf(op_);
    return source ? source->OpDomain() : "";
}

int64_t IRAdapter::Version() const {
    const auto * source = pir::SourceOf(op_);
    return source ? source->SinceVersion() : 0;
}

std::string IRAdapter::OpType() const {
    return op_.name();
}
}  // namespace spacemit::operator_impl
