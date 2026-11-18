//
// Created by daquexian on 8/3/18.
//
//
// Copyright (c) 2023 SpacemiT. All rights reserved.
//
#include "utils/utils.h"

#include "node_helper.h"

namespace spacemit::utils {

NodeAttrHelper::NodeAttrHelper(ONNX_NAMESPACE::NodeProto proto) : node_(proto) {}

float NodeAttrHelper::get(const std::string & key, const float def_val) const {
    for (const auto & attr : node_.attribute()) {
        if (attr.name() == key) {
            return attr.f();
        }
    }

    return def_val;
}

int NodeAttrHelper::get(const std::string & key, const int def_val) const {
    for (const auto & attr : node_.attribute()) {
        if (attr.name() == key) {
            return static_cast<int>(attr.i());
        }
    }

    return def_val;
}

std::string NodeAttrHelper::get(const std::string & key, const std::string & def_val) const {
    for (const auto & attr : node_.attribute()) {
        if (attr.name() == key) {
            return attr.s();
        }
    }

    return def_val;
}

std::vector<int> NodeAttrHelper::get(const std::string & key, const std::vector<int> & def_val) const {
    if (!has_attr(key)) {
        return def_val;
    }
    std::vector<int> v;

    for (const auto & attr : node_.attribute()) {
        if (attr.name() == key) {
            v.reserve(static_cast<size_t>(attr.ints_size()));
            for (int j = 0; j < attr.ints_size(); j++) {
                v.push_back(static_cast<int>(attr.ints(j)));
            }

            break;
        }
    }

    if (v.empty()) {
        return def_val;
    }

    return v;
}

std::vector<float> NodeAttrHelper::get(const std::string & key, const std::vector<float> & def_val) const {
    if (!has_attr(key)) {
        return def_val;
    }
    std::vector<float> v;

    for (const auto & attr : node_.attribute()) {
        if (attr.name() == key) {
            v.reserve(static_cast<size_t>(attr.floats_size()));
            for (int j = 0; j < attr.floats_size(); j++) {
                v.push_back(attr.floats(j));
            }

            break;
        }
    }

    if (v.empty()) {
        return def_val;
    }

    return v;
}

bool NodeAttrHelper::has_attr(const std::string & key) const {
    for (const auto & attr : node_.attribute()) {
        if (attr.name() == key) {
            return true;
        }
    }

    return false;
}

static void SetNameAndType(std::string                                  attr_name,
                           ONNX_NAMESPACE::AttributeProto_AttributeType attr_type,
                           ONNX_NAMESPACE::AttributeProto &             a) {
    a.set_name(std::move(attr_name));
    a.set_type(attr_type);
}

ONNX_NAMESPACE::AttributeProto NodeAttrHelper::make_attribute(const std::string & key, const std::string & def_val) {
    ONNX_NAMESPACE::AttributeProto a;
    *(a.mutable_s()) = std::move(def_val);
    SetNameAndType(std::move(key), ONNX_NAMESPACE::AttributeProto_AttributeType::AttributeProto_AttributeType_STRING,
                   a);
    return a;
}

ONNX_NAMESPACE::AttributeProto NodeAttrHelper::make_attribute(const std::string &        key,
                                                              const std::vector<float> & def_val) {
    ONNX_NAMESPACE::AttributeProto a;
    auto *                         mutable_field = a.mutable_floats();
    for (const auto & val : def_val) {
        *(mutable_field->Add()) = val;
    }
    SetNameAndType(std::move(key), ONNX_NAMESPACE::AttributeProto_AttributeType::AttributeProto_AttributeType_FLOATS,
                   a);
    return a;
}

ONNX_NAMESPACE::AttributeProto NodeAttrHelper::make_attribute(const std::string &      key,
                                                              const std::vector<int> & def_val) {
    ONNX_NAMESPACE::AttributeProto a;
    auto *                         mutable_field = a.mutable_ints();
    for (const auto & val : def_val) {
        *(mutable_field->Add()) = val;
    }
    SetNameAndType(std::move(key), ONNX_NAMESPACE::AttributeProto_AttributeType::AttributeProto_AttributeType_INTS, a);
    return a;
}

ONNX_NAMESPACE::AttributeProto NodeAttrHelper::make_attribute(const std::string & key, const int def_val) {
    ONNX_NAMESPACE::AttributeProto a;
    a.set_i(def_val);
    SetNameAndType(std::move(key), ONNX_NAMESPACE::AttributeProto_AttributeType::AttributeProto_AttributeType_INT, a);
    return a;
}

ONNX_NAMESPACE::AttributeProto NodeAttrHelper::make_attribute(const std::string & key, const float def_val) {
    ONNX_NAMESPACE::AttributeProto a;
    a.set_f(def_val);
    SetNameAndType(std::move(key), ONNX_NAMESPACE::AttributeProto_AttributeType::AttributeProto_AttributeType_FLOAT, a);
    return a;
}

}  // namespace spacemit::utils
