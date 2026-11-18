// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "epc_runtime/spine_epc_manifest.h"

#include <algorithm>
#include <limits>

#include "epc_runtime/spine_epc_format.h"
#include "epc_runtime/spine_epc_json.h"

namespace spacemit::epc {
namespace {
using namespace json_detail;
constexpr uint64_t kMaxSize =
    std::min<uint64_t>(std::numeric_limits<int64_t>::max(), std::numeric_limits<size_t>::max());

uint64_t Size(const Json & value, const std::string & path) {
    return UIntString(value, path, kMaxSize);
}

SpineTensorDesc Tensor(const Json & value, const std::string & path) {
    Keys(value, path, { "name", "dtype", "shape", "strides_bytes", "bytes" });
    SpineTensorDesc desc;
    desc.name = String(value.at("name"), path + ".name");
    Require(ParseSpineDType(String(value.at("dtype"), path + ".dtype"), &desc.dtype), path, "unknown dtype");
    const auto & shape   = value.at("shape");
    const auto & strides = value.at("strides_bytes");
    Require(shape.is_array() && !shape.empty(), path, "shape must have rank >= 1");
    Require(strides.is_array() && strides.size() == shape.size(), path, "shape/stride rank mismatch");
    for (const auto & dim : shape) {
        const auto n = Size(dim, path + ".shape");
        Require(n > 0, path, "dimensions must be positive");
        desc.shape.push_back(static_cast<int64_t>(n));
    }
    for (const auto & stride : strides) {
        desc.strides_bytes.push_back(static_cast<int64_t>(Size(stride, path + ".strides_bytes")));
    }
    desc.rank         = static_cast<int64_t>(desc.shape.size());
    uint64_t expected = static_cast<uint64_t>(SpineDTypeWidthBytes(desc.dtype));
    for (size_t i = desc.shape.size(); i-- > 0;) {
        Require(static_cast<uint64_t>(desc.strides_bytes[i]) == expected, path,
                "strides must be compact row-major bytes");
        Require(static_cast<uint64_t>(desc.shape[i]) <= kMaxSize / expected, path, "tensor byte size overflows");
        expected *= static_cast<uint64_t>(desc.shape[i]);
    }
    desc.bytes = static_cast<size_t>(Size(value.at("bytes"), path + ".bytes"));
    Require(desc.bytes == expected, path, "bytes does not match shape/dtype");
    return desc;
}
}  // namespace

std::string SpineEpcManifest::AbiVersionSymbol() const {
    return "SpineTileCompilerABIVersion_" + symbol_hex;
}

std::string SpineEpcManifest::ForwardPrepareSymbol() const {
    return "SpineTileCompilerForwardPrepare_" + symbol_hex;
}

std::string SpineEpcManifest::ForwardSymbol() const {
    return "SpineTileCompilerForward_" + symbol_hex;
}

SpineEpcManifest ParseSpineEpcManifest(const std::string & text) {
    const auto root = Parse(text, "model.json");
    Keys(root, "model.json",
         { "schema", "schema_version", "runtime_abi", "producer", "region", "target", "instrumentation", "io",
           "constants", "code", "arenas" },
         { "weights", "extensions" });
    Require(String(root.at("schema"), "schema") == kManifestMagic, "schema", "unsupported schema");
    Require(UIntNumber(root.at("schema_version"), "schema_version", UINT32_MAX) == kManifestFormatVersion,
            "schema_version", "unsupported schema version; regenerate the bundle");
    SpineEpcManifest m;
    m.format_version = kManifestFormatVersion;
    m.runtime_abi    = static_cast<uint32_t>(UIntNumber(root.at("runtime_abi"), "runtime_abi", UINT32_MAX));
    Require(m.runtime_abi == mlir::speir::kSpineCompilerRuntimeABIVersion, "runtime_abi",
            "unsupported generated runtime ABI");
    if (root.contains("extensions")) {
        Require(root.at("extensions").is_object(), "extensions", "expected object");
    }
    const auto & producer = root.at("producer");
    Keys(producer, "producer", { "ep_version" });
    m.ep_version        = String(producer.at("ep_version"), "producer.ep_version");
    const auto & region = root.at("region");
    Keys(region, "region", { "id", "symbol_hex" });
    m.region_id  = UIntString(region.at("id"), "region.id");
    m.symbol_hex = String(region.at("symbol_hex"), "region.symbol_hex");
    Require(LowerHex(m.symbol_hex), "region.symbol_hex", "expected lowercase hexadecimal");
    const auto & target = root.at("target");
    Keys(target, "target", { "core_arch", "arch_info", "grid_size", "scratch_bytes", "kernel_caps", "march" });
    m.target_core_arch = String(target.at("core_arch"), "target.core_arch");
    Require(!m.target_core_arch.empty(), "target.core_arch", "must not be empty");
    m.target_arch_info = UIntString(target.at("arch_info"), "target.arch_info", UINT64_MAX, 16);
    m.grid_size        = static_cast<uint32_t>(UIntNumber(target.at("grid_size"), "target.grid_size", UINT32_MAX));
    Require(m.grid_size > 0, "target.grid_size", "must be positive");
    m.scratch_bytes   = Size(target.at("scratch_bytes"), "target.scratch_bytes");
    const auto & caps = target.at("kernel_caps");
    Require(caps.is_array(), "target.kernel_caps", "expected array");
    for (const auto & cap : caps) {
        const auto name = String(cap, "target.kernel_caps");
        Require(!name.empty() && name.find(',') == std::string::npos, "target.kernel_caps", "invalid capability name");
        if (!m.kernel_caps.empty()) {
            m.kernel_caps += ',';
        }
        m.kernel_caps += name;
    }
    m.march                      = String(target.at("march"), "target.march");
    const auto & instrumentation = root.at("instrumentation");
    Keys(instrumentation, "instrumentation", { "profiling", "dump" });
    m.instrumentation_profiling = Flag(instrumentation.at("profiling"), "instrumentation.profiling");
    m.instrumentation_dump      = Flag(instrumentation.at("dump"), "instrumentation.dump");
    const auto & io             = root.at("io");
    Keys(io, "io", { "inputs", "outputs" });
    for (const auto * kind : { "inputs", "outputs" }) {
        const auto & array = io.at(kind);
        Require(array.is_array(), std::string("io.") + kind, "expected array");
        auto & out = std::string_view(kind) == "inputs" ? m.inputs : m.outputs;
        for (size_t i = 0; i < array.size(); ++i) {
            out.push_back(Tensor(array[i], std::string("io.") + kind + "[" + std::to_string(i) + "]"));
        }
    }
    const auto & code = root.at("code");
    Keys(code, "code", { "file", "sha256" });
    m.dso_file = String(code.at("file"), "code.file");
    Require(m.dso_file == kDsoFileName, "code.file", "expected model.so");
    m.dso_sha256        = Digest(code.at("sha256"), "code.sha256");
    const auto & arenas = root.at("arenas");
    Keys(arenas, "arenas", { "forward_bytes", "site_count" });
    m.forward_arena_bytes = Size(arenas.at("forward_bytes"), "arenas.forward_bytes");
    m.site_count =
        static_cast<int64_t>(UIntString(arenas.at("site_count"), "arenas.site_count", kMaxSize / sizeof(void *)));
    const auto & constants = root.at("constants");
    Require(constants.is_array() && constants.size() <= kMaxSize / sizeof(void *), "constants",
            "invalid pointer table size");
    Require(root.contains("weights") == !constants.empty(), "weights",
            "must exist exactly when constants are non-empty");
    if (root.contains("weights")) {
        const auto & weights = root.at("weights");
        Keys(weights, "weights", { "file", "tensor", "bytes", "sha256" });
        m.weights_file = String(weights.at("file"), "weights.file");
        Require(m.weights_file == kWeightsFileName, "weights.file", "expected weights.safetensors");
        Require(String(weights.at("tensor"), "weights.tensor") == kWeightsTensorName, "weights.tensor",
                "unknown arena tensor");
        m.weights_bytes = Size(weights.at("bytes"), "weights.bytes");
        Require(m.weights_bytes > 0, "weights.bytes", "arena must not be empty");
        m.constant_arena_bytes = m.weights_bytes;
        m.weights_sha256       = Digest(weights.at("sha256"), "weights.sha256");
    }
    std::vector<bool> seen(constants.size(), false);
    for (const auto & constant : constants) {
        Keys(constant, "constant", { "index", "offset", "bytes" });
        SpineEpcConstantView view;
        view.index = static_cast<int64_t>(Size(constant.at("index"), "constant.index"));
        Require(static_cast<uint64_t>(view.index) < constants.size() && !seen[view.index], "constant.index",
                "indices must cover [0, count) exactly");
        seen[view.index] = true;
        view.offset      = static_cast<int64_t>(Size(constant.at("offset"), "constant.offset"));
        view.bytes       = static_cast<int64_t>(Size(constant.at("bytes"), "constant.bytes"));
        view.name        = "constant_" + std::to_string(view.index);
        Require(static_cast<uint64_t>(view.bytes) <= m.constant_arena_bytes &&
                    static_cast<uint64_t>(view.offset) <= m.constant_arena_bytes - static_cast<uint64_t>(view.bytes),
                "constant", "view leaves arena");
        Require(view.offset % core::kSpineMemoryAlignment == 0, "constant.offset", "must be 64-byte aligned");
        m.constants.push_back(std::move(view));
    }
    return m;
}
}  // namespace spacemit::epc
