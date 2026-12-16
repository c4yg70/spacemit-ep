// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/core.h"
#include "core/sha256.h"
#include "epc_runtime/spine_epc_format.h"
#include "epc_runtime/spine_epc_json.h"
#include "spacemit_ep_core.h"

namespace spacemit::epc {

// The arena is one opaque byte tensor. Its internal holes and aliases are not
// safetensors tensor boundaries, so bufferization remains the sole layout owner.
inline std::string BuildSpineSafetensorsPrefix(uint64_t arena_bytes) {
    using json_detail::Json;
    Json header = {
        { std::string(kWeightsTensorName),
         { { "dtype", "U8" }, { "shape", { arena_bytes } }, { "data_offsets", { uint64_t{ 0 }, arena_bytes } } } },
        { "__metadata__",
         { { "spine.bundle.format", "spacemit-aot" },
            { "spine.bundle.schema_version", std::to_string(kManifestFormatVersion) },
            { "spine.weights.role", "prepacked-constant-arena" } }                                               }
    };
    auto         text = header.dump();
    const size_t start =
        (8 + text.size() + kSafetensorsHeaderAlignment - 1) / kSafetensorsHeaderAlignment * kSafetensorsHeaderAlignment;
    const uint64_t n = start - 8;
    std::string    prefix(8, '\0');
    for (size_t i = 0; i < 8; ++i) {
        prefix[i] = static_cast<char>((n >> (8 * i)) & 0xff);
    }
    text.resize(static_cast<size_t>(n), ' ');
    return prefix + text;
}

// N is bounded BEFORE allocating this header by the caller. File geometry is
// validated before mmap, including when weight digest verification is disabled.
inline void ValidateSpineSafetensorsHeader(const std::string & text, uint64_t file_bytes, uint64_t arena_bytes) {
    using namespace json_detail;
    Require(!text.empty() && text.front() == '{' && text.size() <= kSafetensorsMaxHeaderBytes, "weights.safetensors",
            "invalid header length or start");
    const uint64_t start = 8 + text.size();
    Require(start % SPINE_CACHE_LINE == 0, "weights.safetensors", "data start must be 64-byte aligned");
    Require(start <= file_bytes && file_bytes - start == arena_bytes, "weights.safetensors",
            "file length does not match arena bytes");
    const auto root = Parse(text, "weights.safetensors header");
    Keys(root, "weights.safetensors", { kWeightsTensorName }, { "__metadata__" });
    if (root.contains("__metadata__")) {
        const auto & metadata = root.at("__metadata__");
        Require(metadata.is_object(), "__metadata__", "expected object");
        for (const auto & value : metadata) {
            String(value, "__metadata__");
        }
    }
    const auto & tensor = root.at(std::string(kWeightsTensorName));
    Keys(tensor, "arena tensor", { "dtype", "shape", "data_offsets" });
    Require(String(tensor.at("dtype"), "arena dtype") == "U8", "arena dtype", "expected U8");
    const auto & shape   = tensor.at("shape");
    const auto & offsets = tensor.at("data_offsets");
    Require(shape.is_array() && shape.size() == 1, "arena shape", "expected one dimension");
    Require(UIntNumber(shape[0], "arena shape", UINT64_MAX) == arena_bytes, "arena shape", "size mismatch");
    Require(offsets.is_array() && offsets.size() == 2, "arena offsets", "expected two offsets");
    Require(UIntNumber(offsets[0], "arena offsets", UINT64_MAX) == 0 &&
                UIntNumber(offsets[1], "arena offsets", UINT64_MAX) == arena_bytes,
            "arena offsets", "tensor must cover the complete byte buffer");
}

inline std::string SpineWeightsDigest(const std::string & prefix, const void * arena, size_t bytes) {
    core::Sha256 hash;
    hash.Update(prefix.data(), prefix.size());
    hash.Update(arena, bytes);
    uint8_t digest[32];
    hash.Final(digest);
    constexpr char kHex[] = "0123456789abcdef";
    std::string    result;
    result.reserve(64);
    for (const auto byte : digest) {
        result.push_back(kHex[byte >> 4]);
        result.push_back(kHex[byte & 15]);
    }
    return result;
}
}  // namespace spacemit::epc
