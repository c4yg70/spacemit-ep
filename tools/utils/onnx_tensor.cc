// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "onnx_tensor.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace spacemit::testing {
namespace {
constexpr std::pair<ONNXTensorElementDataType, const char *> kOnnxTypes[] = {
    { ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,   "f32"  },
    { ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, "f16"  },
    { ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE,  "f64"  },
    { ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,    "bool" },
    { ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8,    "i8"   },
    { ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,   "u8"   },
    { ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16,   "i16"  },
    { ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16,  "u16"  },
    { ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,   "i32"  },
    { ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32,  "u32"  },
    { ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,   "i64"  },
    { ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64,  "u64"  },
};

void ConvertByteOrder(void * data, size_t bytes, size_t width) {
    const uint16_t endian = 1;
    if (*reinterpret_cast<const uint8_t *>(&endian) == 1 || width == 1) {
        return;
    }
    auto * raw = static_cast<uint8_t *>(data);
    for (size_t i = 0; i < bytes; i += width) {
        std::reverse(raw + i, raw + i + width);
    }
}
}  // namespace

std::string OnnxDtype(ONNXTensorElementDataType type) {
    for (const auto & entry : kOnnxTypes) {
        if (entry.first == type) {
            return entry.second;
        }
    }
    throw std::runtime_error("Unsupported ONNX tensor dtype for NPY: " + std::to_string(type));
}

Ort::Value MakeOnnxTensor(const Tensor & tensor) {
    for (const auto & entry : kOnnxTypes) {
        if (tensor.dtype == entry.second) {
            Ort::AllocatorWithDefaultOptions allocator;
            auto value = Ort::Value::CreateTensor(allocator, tensor.shape.data(), tensor.shape.size(), entry.first);
            if (!tensor.data.empty()) {
                auto * raw = value.GetTensorMutableRawData();
                std::memcpy(raw, tensor.data.data(), tensor.data.size());
                ConvertByteOrder(raw, tensor.data.size(), ElementSize(tensor.dtype));
            }
            return value;
        }
    }
    throw std::runtime_error("Unsupported NPY tensor dtype for ONNX: " + tensor.dtype);
}

Tensor CopyOnnxTensor(const Ort::Value & value) {
    if (!value.IsTensor()) {
        throw std::runtime_error("Only dense tensor outputs can be saved as NPY");
    }
    auto         info = value.GetTensorTypeAndShapeInfo();
    Tensor       tensor{ OnnxDtype(info.GetElementType()), info.GetShape(), {} };
    const size_t width = ElementSize(tensor.dtype);
    const size_t count = ElementCount(tensor.shape);
    if (count > SIZE_MAX / width) {
        throw std::runtime_error("ONNX output size overflow");
    }
    if (count != 0) {
        const auto * raw = static_cast<const uint8_t *>(value.GetTensorRawData());
        tensor.data.assign(raw, raw + count * width);
        ConvertByteOrder(tensor.data.data(), tensor.data.size(), width);
    }
    return tensor;
}
}  // namespace spacemit::testing
