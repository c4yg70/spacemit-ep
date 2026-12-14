// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// The bundle's on-disk vocabulary, shared by the producer (tools/epc_cli, links
// onnxruntime) and the consumer (src/epc_runtime, links nothing but
// libspacemit_core.so). Header-only and free of any onnxruntime, absl or Paddle
// include, so the runtime including it is not a reverse dependency -- it is the
// one definition of the format both ends agree on.

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>

#include "spacemit_epc_core.h"

namespace spacemit::epc {

inline constexpr int32_t  kManifestFormatVersion = 1;
inline constexpr uint64_t kMaxTensorBytes        = std::min<uint64_t>(SIZE_MAX, INT64_MAX);

inline constexpr std::string_view kManifestMagic              = "spacemit-aot-bundle";
inline constexpr std::string_view kManifestFileName           = "model.json";
inline constexpr std::string_view kWeightsFileName            = "weights.safetensors";
inline constexpr std::string_view kWeightsTensorName          = "spine.constant_arena";
inline constexpr size_t           kSafetensorsHeaderAlignment = 4096;
inline constexpr size_t           kSafetensorsMaxHeaderBytes  = 1u << 20;

inline constexpr std::string_view kDsoFileName                 = "model.so";
inline constexpr std::string_view kGeneratedSourceFileName     = "model.so.cc";
inline constexpr std::string_view kGeneratedInitSourceFileName = "model.init.cc";

// One view inside the prepacked constant arena. index is the slot in the
// generated constant pointer table, so the manifest's list is exactly the
// serialized form of that table.
struct SpineEpcConstantView {
    int64_t     index{ 0 };
    int64_t     offset{ 0 };  // relative to the arena base
    int64_t     bytes{ 0 };
    std::string name;
};

// The element type vocabulary of the manifest and of the graph-boundary
// descriptors. This is deliberately wider than what any kernel executes: it is
// the set of dtypes a static ONNX model may present at its boundary. The
// producer and consumer share DLDataType but admit only this manifest vocabulary;
// values outside it fail rather than defaulting to f32.
struct EpcDTypeEntry {
    DLDataType   dtype;
    const char * name;
};

inline constexpr EpcDTypeEntry kEpcDTypes[] = {
    { core::dtype::kFloat16, "float16" },
    { core::dtype::kFloat32, "float32" },
    { core::dtype::kFloat64, "float64" },
    { core::dtype::kInt8,    "int8"    },
    { core::dtype::kUInt8,   "uint8"   },
    { core::dtype::kInt16,   "int16"   },
    { core::dtype::kUInt16,  "uint16"  },
    { core::dtype::kInt32,   "int32"   },
    { core::dtype::kUInt32,  "uint32"  },
    { core::dtype::kInt64,   "int64"   },
    { core::dtype::kUInt64,  "uint64"  },
    { core::dtype::kBool,    "bool"    },
};

inline const char * EpcDTypeName(DLDataType dtype) {
    for (const auto & entry : kEpcDTypes) {
        if (entry.dtype == dtype) {
            return entry.name;
        }
    }
    return nullptr;
}

inline bool ParseEpcDType(std::string_view name, DLDataType * out) {
    for (const auto & entry : kEpcDTypes) {
        if (name == entry.name) {
            *out = entry.dtype;
            return true;
        }
    }
    return false;
}

// Bytes per element, or -1 when the dtype is outside the vocabulary. Callers
// must treat -1 as an error: a size computed from an unknown width would be a
// silently wrong bound check.
inline int64_t EpcDTypeBytes(DLDataType dtype) {
    for (const auto & entry : kEpcDTypes) {
        if (entry.dtype == dtype) {
            return static_cast<int64_t>(spacemit::core::DTypeByteSize(dtype));
        }
    }
    return -1;
}

// Returns logical bytes for positive, canonical row-major geometry or zero
// when the geometry or dtype is outside the format. A null stride pointer
// denotes implicit compact layout for a tensor supplied by the producer.
inline size_t EpcCompactTensorBytes(const DLTensor & tensor) {
    const auto width = EpcDTypeBytes(tensor.dtype);
    if (width <= 0 || tensor.ndim <= 0 || !tensor.shape) {
        return 0;
    }
    uint64_t elements = 1;
    for (int32_t axis = tensor.ndim; axis-- > 0;) {
        const auto extent = tensor.shape[axis];
        if (extent <= 0 || (tensor.strides && tensor.strides[axis] != static_cast<int64_t>(elements)) ||
            uint64_t(extent) > kMaxTensorBytes / uint64_t(width) / elements) {
            return 0;
        }
        elements *= uint64_t(extent);
    }
    return static_cast<size_t>(elements * uint64_t(width));
}

}  // namespace spacemit::epc
