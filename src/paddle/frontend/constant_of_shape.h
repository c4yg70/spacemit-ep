// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "paddle/common/ddim.h"
#include "paddle/frontend/utils.h"
#include "paddle/phi_meta/common/scalar.h"

namespace onnxruntime::spacemit {

struct ConstantOfShapeConfig {
    std::vector<int64_t> shape;
    DLDataType           dtype{ ::spacemit::core::dtype::kFloat32 };
    ::phi::Scalar        value{ 0.0f };
};

inline bool DecodeConstantOfShapeValue(const ONNX_NAMESPACE::TensorProto & tensor,
                                       DLDataType *                        out_dtype,
                                       ::phi::Scalar *                     out_value) {
    namespace dtype = ::spacemit::core::dtype;
    if (tensor.has_data_location() && tensor.data_location() == ONNX_NAMESPACE::TensorProto::EXTERNAL) {
        return false;
    }
    for (int i = 0; i < tensor.dims_size(); ++i) {
        if (tensor.dims(i) != 1) {
            return false;
        }
    }
    const auto dt = tensor.data_type();
    const auto read_raw = [&](auto * dst) -> bool {
        if (tensor.raw_data().size() != sizeof(*dst)) {
            return false;
        }
        std::memcpy(dst, tensor.raw_data().data(), sizeof(*dst));
        return true;
    };

    switch (dt) {
        case ONNX_NAMESPACE::TensorProto_DataType_FLOAT: {
            float v = 0.0f;
            if (tensor.has_raw_data()) {
                if (!read_raw(&v)) return false;
            } else if (tensor.float_data_size() == 1) {
                v = tensor.float_data(0);
            } else {
                return false;
            }
            if (out_dtype) *out_dtype = dtype::kFloat32;
            if (out_value) *out_value = ::phi::Scalar(v);
            return true;
        }
        case ONNX_NAMESPACE::TensorProto_DataType_DOUBLE: {
            double v = 0.0;
            if (tensor.has_raw_data()) {
                if (!read_raw(&v)) return false;
            } else if (tensor.double_data_size() == 1) {
                v = tensor.double_data(0);
            } else {
                return false;
            }
            if (out_dtype) *out_dtype = dtype::kFloat64;
            if (out_value) *out_value = ::phi::Scalar(v);
            return true;
        }
        case ONNX_NAMESPACE::TensorProto_DataType_FLOAT16: {
            uint16_t bits = 0;
            if (tensor.has_raw_data()) {
                if (!read_raw(&bits)) return false;
            } else if (tensor.int32_data_size() == 1) {
                const int32_t raw = tensor.int32_data(0);
                if (raw < 0 || raw > 0xFFFF) return false;
                bits = static_cast<uint16_t>(raw);
            } else {
                return false;
            }
            if (out_dtype) *out_dtype = dtype::kFloat16;
            if (out_value) *out_value = ::phi::Scalar(::phi::dtype::raw_uint16_to_float16(bits));
            return true;
        }
        case ONNX_NAMESPACE::TensorProto_DataType_BOOL: {
            bool v = false;
            if (tensor.has_raw_data()) {
                uint8_t b = 0;
                if (!read_raw(&b)) return false;
                v = b != 0;
            } else if (tensor.int32_data_size() == 1) {
                v = tensor.int32_data(0) != 0;
            } else {
                return false;
            }
            if (out_dtype) *out_dtype = dtype::kBool;
            if (out_value) *out_value = ::phi::Scalar(v);
            return true;
        }
        case ONNX_NAMESPACE::TensorProto_DataType_INT8: {
            int8_t v = 0;
            if (tensor.has_raw_data()) {
                if (!read_raw(&v)) return false;
            } else if (tensor.int32_data_size() == 1) {
                const int32_t raw = tensor.int32_data(0);
                if (raw < std::numeric_limits<int8_t>::min() || raw > std::numeric_limits<int8_t>::max()) return false;
                v = static_cast<int8_t>(raw);
            } else {
                return false;
            }
            if (out_dtype) *out_dtype = dtype::kInt8;
            if (out_value) *out_value = ::phi::Scalar(v);
            return true;
        }
        case ONNX_NAMESPACE::TensorProto_DataType_UINT8: {
            uint8_t v = 0;
            if (tensor.has_raw_data()) {
                if (!read_raw(&v)) return false;
            } else if (tensor.int32_data_size() == 1) {
                const int32_t raw = tensor.int32_data(0);
                if (raw < 0 || raw > std::numeric_limits<uint8_t>::max()) return false;
                v = static_cast<uint8_t>(raw);
            } else {
                return false;
            }
            if (out_dtype) *out_dtype = dtype::kUInt8;
            if (out_value) *out_value = ::phi::Scalar(v);
            return true;
        }
        case ONNX_NAMESPACE::TensorProto_DataType_INT16: {
            int16_t v = 0;
            if (tensor.has_raw_data()) {
                if (!read_raw(&v)) return false;
            } else if (tensor.int32_data_size() == 1) {
                const int32_t raw = tensor.int32_data(0);
                if (raw < std::numeric_limits<int16_t>::min() || raw > std::numeric_limits<int16_t>::max())
                    return false;
                v = static_cast<int16_t>(raw);
            } else {
                return false;
            }
            if (out_dtype) *out_dtype = dtype::kInt16;
            if (out_value) *out_value = ::phi::Scalar(v);
            return true;
        }
        case ONNX_NAMESPACE::TensorProto_DataType_UINT16: {
            uint16_t v = 0;
            if (tensor.has_raw_data()) {
                if (!read_raw(&v)) return false;
            } else if (tensor.int32_data_size() == 1) {
                const int32_t raw = tensor.int32_data(0);
                if (raw < 0 || raw > std::numeric_limits<uint16_t>::max()) return false;
                v = static_cast<uint16_t>(raw);
            } else {
                return false;
            }
            if (out_dtype) *out_dtype = dtype::kUInt16;
            if (out_value) *out_value = ::phi::Scalar(v);
            return true;
        }
        case ONNX_NAMESPACE::TensorProto_DataType_INT32: {
            int32_t v = 0;
            if (tensor.has_raw_data()) {
                if (!read_raw(&v)) return false;
            } else if (tensor.int32_data_size() == 1) {
                v = tensor.int32_data(0);
            } else {
                return false;
            }
            if (out_dtype) *out_dtype = dtype::kInt32;
            if (out_value) *out_value = ::phi::Scalar(v);
            return true;
        }
        case ONNX_NAMESPACE::TensorProto_DataType_UINT32: {
            uint32_t v = 0;
            if (tensor.has_raw_data()) {
                if (!read_raw(&v)) return false;
            } else if (tensor.uint64_data_size() == 1) {
                const uint64_t raw = tensor.uint64_data(0);
                if (raw > std::numeric_limits<uint32_t>::max()) return false;
                v = static_cast<uint32_t>(raw);
            } else {
                return false;
            }
            if (out_dtype) *out_dtype = dtype::kUInt32;
            if (out_value) *out_value = ::phi::Scalar(v);
            return true;
        }
        case ONNX_NAMESPACE::TensorProto_DataType_INT64: {
            int64_t v = 0;
            if (tensor.has_raw_data()) {
                if (!read_raw(&v)) return false;
            } else if (tensor.int64_data_size() == 1) {
                v = tensor.int64_data(0);
            } else {
                return false;
            }
            if (out_dtype) *out_dtype = dtype::kInt64;
            if (out_value) *out_value = ::phi::Scalar(v);
            return true;
        }
        case ONNX_NAMESPACE::TensorProto_DataType_UINT64: {
            uint64_t v = 0;
            if (tensor.has_raw_data()) {
                if (!read_raw(&v)) return false;
            } else if (tensor.uint64_data_size() == 1) {
                v = tensor.uint64_data(0);
            } else {
                return false;
            }
            if (out_dtype) *out_dtype = dtype::kUInt64;
            if (out_value) *out_value = ::phi::Scalar(v);
            return true;
        }
        default:
            return false;
    }
}

inline bool ResolveConstantOfShape(const ::spacemit::framework::SpineNode &  node,
                                   const ::spacemit::framework::SpineGraph & graph,
                                   ConstantOfShapeConfig *                   config                  = nullptr,
                                   bool                                      require_static_positive = false) {
    using namespace ::spacemit::framework;
    const auto & domain = node.OpDomain();
    if (node.OpType() != "ConstantOfShape" || (domain != kOnnxDomain && domain != kOnnxDomainAlias) ||
        (node.SinceVersion() != 0 && node.SinceVersion() < 9) || node.InputCount() != 1 || node.OutputCount() != 1 ||
        !node.InputPtr(0) || !node.Input(0).Exists() || !node.OutputPtr(0) || !node.Output(0).Exists()) {
        return false;
    }

    ConstantOfShapeConfig resolved;
    for (const auto & [name, attr] : node.Attributes()) {
        if (name != "value" || attr.type() != ONNX_NAMESPACE::AttributeProto::TENSOR) {
            return false;
        }
        if (!DecodeConstantOfShapeValue(attr.t(), &resolved.dtype, &resolved.value)) {
            return false;
        }
    }

    if (!ReadInt64VectorInitializer(node.Input(0), graph, &resolved.shape)) {
        return false;
    }
    if (resolved.shape.size() > ::common::DDim::kMaxRank) {
        return false;
    }
    const int64_t elem_bytes = ::spacemit::core::DTypeBytes(resolved.dtype);
    if (elem_bytes <= 0) {
        return false;
    }
    int64_t count = 1;
    for (const int64_t dim : resolved.shape) {
        if (dim < 0 || (require_static_positive && dim == 0)) {
            return false;
        }
        if (dim == 0) {
            count = 0;
        } else if (count > 0) {
            if (dim > std::numeric_limits<int64_t>::max() / count) {
                return false;
            }
            count *= dim;
        }
    }
    if (count > std::numeric_limits<int64_t>::max() / elem_bytes ||
        static_cast<uint64_t>(count) > std::numeric_limits<size_t>::max() / static_cast<size_t>(elem_bytes)) {
        return false;
    }

    const auto & out = node.Output(0);
    if (DTypeForCapability(out) != resolved.dtype || !MatchesLogicalShape(out, resolved.shape)) {
        return false;
    }
    if (config) {
        *config = std::move(resolved);
    }
    return true;
}

}  // namespace onnxruntime::spacemit
