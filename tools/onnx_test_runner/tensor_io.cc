// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "tensor_io.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <vector>

#include <onnx/onnx_pb.h>

namespace spacemit::test_runner {
namespace {

size_t ElementSize(ONNXTensorElementDataType type) {
    switch (type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
            return 1;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
            return 2;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
            return 4;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
            return 8;
        default:
            throw Unsupported("Unsupported tensor element type " + std::to_string(type));
    }
}

size_t ElementCount(const std::vector<int64_t> & shape) {
    bool empty = false;
    for (int64_t dim : shape) {
        if (dim < 0) {
            throw std::runtime_error("TensorProto dimensions must be nonnegative");
        }
        empty = empty || dim == 0;
    }
    size_t count = empty ? 0 : 1;
    for (int64_t dim : shape) {
        if (count != 0 && static_cast<uint64_t>(dim) > std::numeric_limits<size_t>::max() / count) {
            throw std::runtime_error("TensorProto shape overflows the element count");
        }
        count *= static_cast<size_t>(dim);
    }
    return count;
}

void SwapIfBigEndian(void * data, size_t count, size_t width) {
    const uint16_t endian = 1;
    if (*reinterpret_cast<const uint8_t *>(&endian) == 1) {
        return;
    }
    auto * bytes = static_cast<char *>(data);
    for (size_t i = 0; i < count; ++i) {
        std::reverse(bytes + i * width, bytes + (i + 1) * width);
    }
}

template <typename T, typename Field> void CopyField(T * destination, const Field & field) {
    std::copy(field.begin(), field.end(), destination);
}

template <typename T> void CopySmallIntegers(void * destination, const ONNX_NAMESPACE::TensorProto & proto) {
    auto * out = static_cast<T *>(destination);
    for (int i = 0; i < proto.int32_data_size(); ++i) {
        int64_t value = proto.int32_data(i);
        if (value < static_cast<int64_t>(std::numeric_limits<T>::lowest()) ||
            value > static_cast<int64_t>(std::numeric_limits<T>::max())) {
            throw std::runtime_error("TensorProto integer value is outside its element type's range");
        }
        out[i] = static_cast<T>(value);
    }
}

size_t PayloadCount(const ONNX_NAMESPACE::TensorProto & proto, ONNXTensorElementDataType type) {
    switch (type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
            return proto.float_data_size();
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
            return proto.double_data_size();
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
            return proto.int64_data_size();
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
            return proto.uint64_data_size();
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING:
            return proto.string_data_size();
        default:
            return proto.int32_data_size();
    }
}

template <typename T> std::string CompareExact(const Ort::Value & actual, const Ort::Value & expected, size_t count) {
    const auto * a = actual.GetTensorData<T>();
    const auto * e = expected.GetTensorData<T>();
    for (size_t i = 0; i < count; ++i) {
        if (a[i] != e[i]) {
            std::ostringstream message;
            message << "element " << i << ": expected " << +e[i] << ", got " << +a[i];
            return message.str();
        }
    }
    return {};
}

template <typename T> long double AsFloat(T value) {
    return static_cast<long double>(value);
}

template <> long double AsFloat(Ort::Float16_t value) {
    return value.ToFloat();
}

template <> long double AsFloat(Ort::BFloat16_t value) {
    return value.ToFloat();
}

template <typename T>
std::string CompareCosine(const Ort::Value & actual, const Ort::Value & expected, size_t count, double threshold) {
    const auto * a       = actual.GetTensorData<T>();
    const auto * e       = expected.GetTensorData<T>();
    long double  a_scale = 0, e_scale = 0;
    for (size_t i = 0; i < count; ++i) {
        long double got = AsFloat(a[i]), wanted = AsFloat(e[i]);
        if (!std::isfinite(got) || !std::isfinite(wanted)) {
            return "cosine unavailable for non-finite values";
        }
        a_scale = std::max(a_scale, std::abs(got));
        e_scale = std::max(e_scale, std::abs(wanted));
    }
    if (a_scale == 0 || e_scale == 0) {
        return "cosine unavailable for a zero-norm tensor";
    }
    // Independent scaling preserves the angle and avoids squared-norm overflow/underflow.
    long double dot = 0, a_norm = 0, e_norm = 0;
    for (size_t i = 0; i < count; ++i) {
        long double got = AsFloat(a[i]) / a_scale, wanted = AsFloat(e[i]) / e_scale;
        dot += got * wanted;
        a_norm += got * got;
        e_norm += wanted * wanted;
    }
    // Scaled squared norms are bounded by count, so their product is safe too.
    long double score = std::clamp(dot / std::sqrt(a_norm * e_norm), -1.0L, 1.0L);
    if (score >= threshold) {
        return {};
    }
    std::ostringstream message;
    message << std::setprecision(std::numeric_limits<long double>::max_digits10) << "cosine=" << score
            << " < threshold=" << threshold;
    return message.str();
}

template <typename T>
std::string CompareFloat(const Ort::Value &    actual,
                         const Ort::Value &    expected,
                         size_t                count,
                         double                atol,
                         double                rtol,
                         std::optional<double> cosine) {
    const auto * a = actual.GetTensorData<T>();
    const auto * e = expected.GetTensorData<T>();
    for (size_t i = 0; i < count; ++i) {
        long double got    = AsFloat(a[i]);
        long double wanted = AsFloat(e[i]);
        // Match ORT's comparison of NaNs and signed infinities without accepting NaN tolerances.
        if (got == wanted || (std::isnan(got) && std::isnan(wanted))) {
            continue;
        }
        long double tolerance = atol + rtol * std::abs(wanted);
        if (!std::isfinite(got) || !std::isfinite(wanted) || std::abs(got - wanted) > tolerance) {
            std::ostringstream message;
            message << std::setprecision(17) << "element " << i << ": expected " << wanted << ", got " << got
                    << " (atol=" << atol << ", rtol=" << rtol << ")";
            if (cosine) {
                auto mismatch = CompareCosine<T>(actual, expected, count, *cosine);
                return mismatch.empty() ? std::string{} : message.str() + "; " + mismatch;
            }
            return message.str();
        }
    }
    return {};
}

}  // namespace

NamedTensor LoadTensor(const std::filesystem::path & path) {
    std::ifstream               stream(path, std::ios::binary);
    ONNX_NAMESPACE::TensorProto proto;
    if (!stream || !proto.ParseFromIstream(&stream)) {
        throw std::runtime_error("Cannot read TensorProto: " + path.string());
    }
    if (proto.data_location() == ONNX_NAMESPACE::TensorProto::EXTERNAL || proto.external_data_size() != 0 ||
        proto.has_segment()) {
        throw Unsupported("External and segmented TensorProto payloads are not supported: " + path.string());
    }
    auto                 type = static_cast<ONNXTensorElementDataType>(proto.data_type());
    std::vector<int64_t> shape(proto.dims().begin(), proto.dims().end());
    size_t               count = ElementCount(shape);
    size_t               width = type == ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING ? 0 : ElementSize(type);
    if (width && count > std::numeric_limits<size_t>::max() / width) {
        throw std::runtime_error("TensorProto byte count overflow: " + path.string());
    }
    size_t bytes  = count * width;
    // Check the payload before allocation, so corrupt shapes cannot cause unbounded allocations.
    size_t fields = proto.float_data_size() + static_cast<size_t>(proto.double_data_size()) + proto.int32_data_size() +
                    proto.int64_data_size() + proto.uint64_data_size() + proto.string_data_size();
    if (proto.has_raw_data()) {
        if (!width || proto.raw_data().size() != bytes || fields != 0) {
            throw std::runtime_error("Invalid raw TensorProto payload size/type: " + path.string());
        }
    } else if (PayloadCount(proto, type) != count || fields != count) {
        throw std::runtime_error("TensorProto data count does not match shape/type: " + path.string());
    }

    Ort::AllocatorWithDefaultOptions allocator;
    auto                             value = Ort::Value::CreateTensor(allocator, shape.data(), shape.size(), type);
    if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING) {
        for (size_t i = 0; i < count; ++i) {
            const auto & text   = proto.string_data(static_cast<int>(i));
            auto *       buffer = value.GetResizedStringTensorElementBuffer(i, text.size());
            if (!text.empty()) {
                std::memcpy(buffer, text.data(), text.size());
            }
        }
    } else if (count != 0) {
        void * out = value.GetTensorMutableRawData();
        if (proto.has_raw_data()) {
            std::memcpy(out, proto.raw_data().data(), bytes);
            SwapIfBigEndian(out, count, width);
            if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL) {
                const auto * bool_bytes = static_cast<const uint8_t *>(out);
                if (std::any_of(bool_bytes, bool_bytes + count, [](uint8_t b) { return b > 1; })) {
                    throw std::runtime_error("Boolean TensorProto contains a value other than 0 or 1");
                }
            }
        } else {
            switch (type) {
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
                    CopyField(static_cast<float *>(out), proto.float_data());
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
                    CopyField(static_cast<double *>(out), proto.double_data());
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
                    CopyField(static_cast<int64_t *>(out), proto.int64_data());
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
                    CopyField(static_cast<uint64_t *>(out), proto.uint64_data());
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
                    for (size_t i = 0; i < count; ++i) {
                        auto v = proto.uint64_data(static_cast<int>(i));
                        if (v > std::numeric_limits<uint32_t>::max()) {
                            throw std::runtime_error("TensorProto uint32 value is out of range");
                        }
                        static_cast<uint32_t *>(out)[i] = static_cast<uint32_t>(v);
                    }
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
                    CopySmallIntegers<bool>(out, proto);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
                    CopySmallIntegers<int8_t>(out, proto);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
                    CopySmallIntegers<uint8_t>(out, proto);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
                    CopySmallIntegers<int16_t>(out, proto);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
                    CopySmallIntegers<uint16_t>(out, proto);
                    break;
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
                    CopyField(static_cast<int32_t *>(out), proto.int32_data());
                    break;
                default:
                    throw Unsupported("Unsupported TensorProto storage type");
            }
        }
    }
    return { proto.name(), std::move(value) };
}

std::string CompareTensors(const Ort::Value &    actual,
                           const Ort::Value &    expected,
                           double                atol,
                           double                rtol,
                           std::optional<double> cosine) {
    if (!actual.IsTensor() || !expected.IsTensor()) {
        throw Unsupported("Only dense tensor outputs can be compared");
    }
    auto a = actual.GetTensorTypeAndShapeInfo();
    auto e = expected.GetTensorTypeAndShapeInfo();
    if (a.GetElementType() != e.GetElementType()) {
        return "element type mismatch: expected " + std::to_string(e.GetElementType()) + ", got " +
               std::to_string(a.GetElementType());
    }
    if (a.GetShape() != e.GetShape()) {
        return "tensor shape mismatch";
    }
    size_t count = e.GetElementCount();
    switch (e.GetElementType()) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
            return CompareFloat<float>(actual, expected, count, atol, rtol, cosine);
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
            return CompareFloat<double>(actual, expected, count, atol, rtol, cosine);
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
            return CompareFloat<Ort::Float16_t>(actual, expected, count, atol, rtol, cosine);
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
            return CompareFloat<Ort::BFloat16_t>(actual, expected, count, atol, rtol, cosine);
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
            return CompareExact<bool>(actual, expected, count);
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
            return CompareExact<int8_t>(actual, expected, count);
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
            return CompareExact<uint8_t>(actual, expected, count);
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
            return CompareExact<int16_t>(actual, expected, count);
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
            return CompareExact<uint16_t>(actual, expected, count);
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
            return CompareExact<int32_t>(actual, expected, count);
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
            return CompareExact<uint32_t>(actual, expected, count);
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
            return CompareExact<int64_t>(actual, expected, count);
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
            return CompareExact<uint64_t>(actual, expected, count);
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING:
            for (size_t i = 0; i < count; ++i) {
                if (actual.GetStringTensorElement(i) != expected.GetStringTensorElement(i)) {
                    return "string mismatch at element " + std::to_string(i);
                }
            }
            return {};
        default:
            throw Unsupported("Unsupported comparison element type " + std::to_string(e.GetElementType()));
    }
}

}  // namespace spacemit::test_runner
