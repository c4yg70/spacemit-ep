// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "epc_cli/spine_epc_writer.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

#include "core/sha256.h"
#include "core/spine_exception.h"
#include "epc_runtime/spine_epc_format.h"
#include "epc_runtime/spine_epc_json.h"
#include "epc_runtime/spine_epc_manifest.h"
#include "epc_runtime/spine_epc_safetensors.h"

#ifndef SPACEMIT_EP_VERSION
#define SPACEMIT_EP_VERSION "unknown"
#endif

namespace spacemit::epc {
namespace {

std::string Hex16(uint64_t value) {
    char buffer[19];
    std::snprintf(buffer, sizeof(buffer), "0x%016llx", static_cast<unsigned long long>(value));
    return buffer;
}

void WriteWholeFile(const std::string & path, const void * data, size_t size) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        SPINE_THROW_EX("cannot create {}", path);
    }
    out.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
    out.flush();
    if (!out) {
        SPINE_THROW_EX("cannot write {}", path);
    }
}

std::string CopyFileTo(const std::string & source, const std::string & destination) {
    std::ifstream in(source, std::ios::binary);
    if (!in) {
        SPINE_THROW_EX("cannot open the compiled region DSO {}", source);
    }
    std::ofstream out(destination, std::ios::binary | std::ios::trunc);
    if (!out) {
        SPINE_THROW_EX("cannot create {}", destination);
    }
    out << in.rdbuf();
    out.flush();
    if (!out || in.bad()) {
        SPINE_THROW_EX("cannot copy {} to {}", source, destination);
    }

    in.clear();
    in.seekg(0, std::ios::end);
    const auto size = static_cast<uint64_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    ::spacemit::core::Sha256 hasher;
    std::vector<char>        chunk(1u << 20);
    while (in) {
        in.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        const auto got = static_cast<size_t>(in.gcount());
        if (got == 0) {
            break;
        }
        hasher.Update(chunk.data(), got);
    }
    (void) size;
    uint8_t digest[32];
    hasher.Final(digest);
    static const char kHexDigits[] = "0123456789abcdef";
    std::string       hex;
    hex.reserve(64);
    for (const uint8_t byte : digest) {
        hex.push_back(kHexDigits[byte >> 4]);
        hex.push_back(kHexDigits[byte & 0x0F]);
    }
    return hex;
}

}  // namespace

std::string BuildSpineEpcManifestText(const SpineEpcArtifacts & artifacts,
                                      const std::string &       target_core_arch,
                                      const std::string &       dso_sha256,
                                      const std::string &       weights_sha256) {
    using json_detail::Json;
    const auto tensors = [](const std::vector<SpineTensorDesc> & descriptors) {
        auto result = Json::array();
        for (const auto & desc : descriptors) {
            const auto * dtype = EpcDTypeName(desc.DataType());
            if (dtype == nullptr) {
                SPINE_THROW_EX("tensor '{}' has a dtype outside the manifest vocabulary", desc.name);
            }
            if (!desc.name || !desc.bytes || EpcCompactTensorBytes(desc.mem) != desc.bytes) {
                SPINE_THROW_EX("invalid EPC tensor descriptor");
            }
            auto shape   = Json::array();
            auto strides = Json::array();
            auto stride  = desc.ElementCount();
            for (int32_t axis = 0; axis < desc.Rank(); ++axis) {
                shape.push_back(std::to_string(desc.Shape()[axis]));
                stride /= static_cast<size_t>(desc.Shape()[axis]);
                strides.push_back(std::to_string(stride));
            }
            result.push_back({
                { "name",    desc.name                  },
                { "dtype",   dtype                      },
                { "shape",   shape                      },
                { "strides", strides                    },
                { "bytes",   std::to_string(desc.bytes) }
            });
        }
        return result;
    };
    auto               caps = Json::array();
    std::istringstream cap_stream(artifacts.kernel_caps);
    for (std::string cap; std::getline(cap_stream, cap, ',');) {
        caps.push_back(cap);
    }
    auto constants = Json::array();
    for (const auto & view : artifacts.constants) {
        constants.push_back({
            { "index",  std::to_string(view.index)  },
            { "offset", std::to_string(view.offset) },
            { "bytes",  std::to_string(view.bytes)  }
        });
    }
    Json root = {
        { "schema",          kManifestMagic                                                                            },
        { "schema_version",  kManifestFormatVersion                                                                    },
        { "runtime_abi",     mlir::speir::kSpineCompilerRuntimeABIVersion                                              },
        { "producer",        { { "ep_version", SPACEMIT_EP_VERSION } }                                                 },
        { "region",          { { "id", std::to_string(artifacts.region_id) }, { "symbol_hex", artifacts.symbol_hex } } },
        { "target",
         { { "core_arch", target_core_arch },
            { "arch_info", Hex16(artifacts.arch) },
            { "grid_size", artifacts.grid_size },
            { "scratch_bytes", std::to_string(artifacts.scratch_bytes) },
            { "kernel_caps", caps },
            { "march", artifacts.march } }                                                                             },
        { "instrumentation",
         { { "profiling", artifacts.instrumentation_profiling }, { "dump", artifacts.instrumentation_dump } }          },
        { "io",              { { "inputs", tensors(artifacts.inputs) }, { "outputs", tensors(artifacts.outputs) } }    },
        { "constants",       constants                                                                                 },
        { "code",            { { "file", kDsoFileName }, { "sha256", dso_sha256 } }                                    },
        { "arenas",
         { { "forward_bytes", std::to_string(artifacts.forward_arena_bytes) },
            { "site_count", std::to_string(artifacts.site_count) } }                                                   }
    };
    if (!artifacts.constants.empty()) {
        root["weights"] = {
            { "file",   kWeightsFileName                               },
            { "tensor", kWeightsTensorName                             },
            { "bytes",  std::to_string(artifacts.constant_arena_bytes) },
            { "sha256", weights_sha256                                 }
        };
    }
    return root.dump(2) + "\n";
}

SpineEpcWriter::SpineEpcWriter(std::string staging_dir, bool keep_generated_source, bool bundle_core_lib) :
    staging_dir_(std::move(staging_dir)),
    keep_generated_source_(keep_generated_source),
    bundle_core_lib_(bundle_core_lib) {}

void SpineEpcWriter::Export(const SpineEpcArtifacts & artifacts) {
    if (exported_) {
        SPINE_THROW_EX(
            "a second region was exported into the same bundle; the EPC format describes exactly one region, so the "
            "model did not partition into a single region");
    }

    shared_object_path_          = staging_dir_ + "/" + std::string(kDsoFileName);
    const std::string dso_sha256 = CopyFileTo(artifacts.shared_object, shared_object_path_);

    std::string weights_sha256;
    if (!artifacts.constants.empty()) {
        if (artifacts.constant_arena == nullptr || artifacts.constant_arena_bytes == 0) {
            SPINE_THROW_EX("the region has {} constants but no constant arena was exported",
                           artifacts.constants.size());
        }
        weights_path_        = staging_dir_ + "/" + std::string(kWeightsFileName);
        const auto    prefix = BuildSpineSafetensorsPrefix(artifacts.constant_arena_bytes);
        std::ofstream out(weights_path_, std::ios::binary | std::ios::trunc);
        out.write(prefix.data(), static_cast<std::streamsize>(prefix.size()));
        out.write(static_cast<const char *>(artifacts.constant_arena),
                  static_cast<std::streamsize>(artifacts.constant_arena_bytes));
        out.flush();
        if (!out) {
            SPINE_THROW_EX("cannot write {}", weights_path_);
        }
        weights_sha256 =
            SpineWeightsDigest(prefix, artifacts.constant_arena, static_cast<size_t>(artifacts.constant_arena_bytes));
    } else {
        weights_path_.clear();
    }

    if (keep_generated_source_) {
        if (artifacts.generated_source_text.empty() || artifacts.generated_init_source_text.empty() ||
            artifacts.generated_header_name.empty() || artifacts.generated_header_text.empty()) {
            SPINE_THROW_EX(
                "keep_generated_source requested but the generated Forward, Init or shared header is missing");
        }
        // Debug-only: the generated source is not part of the format, it is a
        // convenience for reading what was compiled.
        WriteWholeFile(staging_dir_ + "/" + std::string(kGeneratedSourceFileName),
                       artifacts.generated_source_text.data(), artifacts.generated_source_text.size());
        WriteWholeFile(staging_dir_ + "/" + std::string(kGeneratedInitSourceFileName),
                       artifacts.generated_init_source_text.data(), artifacts.generated_init_source_text.size());
        WriteWholeFile(staging_dir_ + "/" + artifacts.generated_header_name, artifacts.generated_header_text.data(),
                       artifacts.generated_header_text.size());
    }

    manifest_path_ = staging_dir_ + "/" + std::string(kManifestFileName);
    const std::string manifest =
        BuildSpineEpcManifestText(artifacts, artifacts.target_core_arch, dso_sha256, weights_sha256);
    // Validate the same slot, alignment and I/O contracts as the device loader
    // while export can still fail without replacing the previous bundle.
    ParseSpineEpcManifest(manifest);
    WriteWholeFile(manifest_path_, manifest.data(), manifest.size());

    if (bundle_core_lib_) {
        warnings_.push_back(
            "bundle_core_lib was requested; the core library is not copied because the runtime resolves it by SONAME "
            "and a second copy in the bundle would not be the one loaded");
    }
    exported_ = true;
}

}  // namespace spacemit::epc
