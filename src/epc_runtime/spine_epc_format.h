// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// The bundle's on-disk vocabulary, shared by the producer (tools/epc_cli, links
// onnxruntime) and the consumer (src/epc_runtime, links nothing but
// libspacemit_core.so). Header-only and free of any onnxruntime, absl or Paddle
// include, so the runtime including it is not a reverse dependency -- it is the
// one definition of the format both ends agree on.

#include <cstdint>
#include <string>
#include <string_view>

#include "spine_compiler_runtime_context.h"

namespace spacemit::epc {

// Bump when a field's meaning changes or a required record is added. The parser
// rejects any version it does not know rather than guessing, and rejects unknown
// keys outright, so an old reader can never silently mis-read a new bundle.
inline constexpr int32_t kManifestFormatVersion = 2;

// Preserve the wire identifier so existing published bundles remain readable.
inline constexpr std::string_view kManifestMagic              = "spacemit-aot-bundle";
inline constexpr std::string_view kManifestFileName           = "model.json";
inline constexpr std::string_view kWeightsFileName            = "weights.safetensors";
inline constexpr std::string_view kWeightsTensorName          = "spine.constant_arena";
inline constexpr size_t           kSafetensorsHeaderAlignment = 4096;
inline constexpr size_t           kSafetensorsMaxHeaderBytes  = 1u << 20;

inline constexpr std::string_view kDsoFileName                 = "model.so";
inline constexpr std::string_view kGeneratedSourceFileName     = "model.so.cc";
inline constexpr std::string_view kGeneratedInitSourceFileName = "model.init.cc";

// The element type vocabulary of the manifest and of the graph-boundary
// descriptors. This is deliberately wider than what any kernel executes: it is
// the set of dtypes a static ONNX model may present at its boundary. The
// producer and consumer share SpineDType but admit only this manifest vocabulary;
// values outside it fail rather than defaulting to f32.
struct SpineDTypeLexicon {
    spacemit::core::SpineDType dtype;
    const char *               name;
};

inline constexpr SpineDTypeLexicon kSpineDTypeLexicon[] = {
    { spacemit::core::SpineDType::kFloat16, "f16" },
    { spacemit::core::SpineDType::kFloat32, "f32" },
    { spacemit::core::SpineDType::kFloat64, "f64" },
    { spacemit::core::SpineDType::kInt8,    "i8"  },
    { spacemit::core::SpineDType::kUInt8,   "u8"  },
    { spacemit::core::SpineDType::kInt16,   "i16" },
    { spacemit::core::SpineDType::kInt32,   "i32" },
    { spacemit::core::SpineDType::kInt64,   "i64" },
};

inline const char * SpineDTypeName(spacemit::core::SpineDType dtype) {
    for (const auto & entry : kSpineDTypeLexicon) {
        if (entry.dtype == dtype) {
            return entry.name;
        }
    }
    return nullptr;
}

inline bool ParseSpineDType(std::string_view name, spacemit::core::SpineDType * out) {
    for (const auto & entry : kSpineDTypeLexicon) {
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
inline int64_t SpineDTypeWidthBytes(spacemit::core::SpineDType dtype) {
    for (const auto & entry : kSpineDTypeLexicon) {
        if (entry.dtype == dtype) {
            return static_cast<int64_t>(spacemit::core::SpineDTypeByteSize(dtype));
        }
    }
    return -1;
}

}  // namespace spacemit::epc
