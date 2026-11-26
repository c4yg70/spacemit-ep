// SPDX-FileCopyrightText: Copyright (c) 2026 SpaceMiT. All rights reserved.
// SPDX-License-Identifier: MIT

// epc_cli: compile a static ONNX model into a bundle.
//
// This is a thin shell over CompileSpineModel(). Everything it can be asked to
// do is a field of SpineEpcCompileRequest, and every failure it reports is the
// private driver's own message. x86 uses the native Init toolchain and emits
// device Forward code;
// a native riscv64 compilation also executes a warm-up before publication.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "epc_cli/spine_epc_compile.h"
#include "onnxruntime_c_api.h"
#include "utils/provider_options.h"

namespace {

void PrintUsage(const char * program) {
    std::printf(
        "Usage: %s --model <model.onnx> --output <bundle-dir> [options]\n"
        "\n"
        "  --model PATH          a fully static ONNX model\n"
        "  --output DIR          the bundle directory; created if absent\n"
        "  --options PAIRS|FILE  EP options as 'KEY|VALUE KEY|VALUE' or a file with one KEY|VALUE per line\n"
        "  --threads N           SPMD grid burned into the model (default 1)\n"
        "  --target NAME         spacemit-k1, spacemit-k3 or spacemit-k3-x100 (default: process default)\n"
        "  --backend NAME        compile with tile_compiler (default) or spine_mlir\n"
        "  --bundle-core-lib     accepted, but the runtime resolves core by SONAME\n"
        "  -h, --help            this message\n"
        "\n"
        "Exits 0 only after a complete bundle has been published; a failure leaves\n"
        "any previous bundle exactly as it was. Toolchain overrides, the\n"
        "generated-source retention and dump/profile hooks are provider options passed\n"
        "with --options (SPACEMIT_EPC_DEVICE_CXX / _MARCH / _CCPKG_DIR shared\n"
        "by both backends, SPACEMIT_EP_EPC_KEEP_SOURCE, SPACEMIT_EP_DUMP_TENSORS,\n"
        "SPACEMIT_EP_DEBUG_PROFILE).\n",
        program);
}

// Returns false when the flag has no value after it.
bool TakeValue(int argc, char ** argv, int * index, const char * flag, std::string * out) {
    if (*index + 1 >= argc) {
        std::fprintf(stderr, "error: %s needs a value\n", flag);
        return false;
    }
    *out = argv[++(*index)];
    return true;
}

}  // namespace

int main(int argc, char ** argv) {
    spacemit::epc::SpineEpcCompileRequest request;
    bool                                  bundle_core = false;

    for (int i = 1; i < argc; ++i) {
        const char * flag = argv[i];
        std::string  value;
        if (std::strcmp(flag, "-h") == 0 || std::strcmp(flag, "--help") == 0) {
            PrintUsage(argv[0]);
            return 0;
        } else if (std::strcmp(flag, "--model") == 0) {
            if (!TakeValue(argc, argv, &i, flag, &request.model_path)) {
                return 2;
            }
        } else if (std::strcmp(flag, "--output") == 0) {
            if (!TakeValue(argc, argv, &i, flag, &request.output_dir)) {
                return 2;
            }
        } else if (std::strcmp(flag, "--options") == 0) {
            if (!TakeValue(argc, argv, &i, flag, &value)) {
                return 2;
            }
            try {
                if (value.find('|') == std::string::npos) {
                    std::ifstream file(value);
                    if (!file) {
                        std::fprintf(stderr, "error: cannot open --options file '%s'\n", value.c_str());
                        return 2;
                    }
                    spacemit::tools::ReadProviderOptions(file, request.provider_options);
                } else {
                    std::istringstream pairs(value);
                    spacemit::tools::ReadProviderOptions(pairs, request.provider_options);
                }
            } catch (const std::exception & error) {
                std::fprintf(stderr, "error: --options: %s\n", error.what());
                return 2;
            }
        } else if (std::strcmp(flag, "--threads") == 0) {
            if (!TakeValue(argc, argv, &i, flag, &value)) {
                return 2;
            }
            request.num_threads = std::atoi(value.c_str());
            if (request.num_threads < 1) {
                std::fprintf(stderr, "error: --threads must be at least 1\n");
                return 2;
            }
        } else if (std::strcmp(flag, "--target") == 0) {
            if (!TakeValue(argc, argv, &i, flag, &request.target)) {
                return 2;
            }
            if (request.target != "spacemit-k1" && request.target != "spacemit-k3" &&
                request.target != "spacemit-k3-x100") {
                std::fprintf(stderr, "error: --target must be spacemit-k1, spacemit-k3 or spacemit-k3-x100\n");
                return 2;
            }
        } else if (std::strcmp(flag, "--backend") == 0) {
            if (!TakeValue(argc, argv, &i, flag, &request.backend)) {
                return 2;
            }
            if (request.backend != "tile_compiler" && request.backend != "spine_mlir") {
                std::fprintf(stderr, "error: --backend must be 'tile_compiler' or 'spine_mlir'\n");
                return 2;
            }
#ifndef SPACEMIT_EP_BUILD_WITH_SPINE_MLIR
            if (request.backend == "spine_mlir") {
                std::fprintf(
                    stderr, "error: --backend spine_mlir requires a build with SPACEMIT_EP_BUILD_WITH_SPINE_MLIR=ON\n");
                return 2;
            }
#endif
        } else if (std::strcmp(flag, "--bundle-core-lib") == 0) {
            bundle_core = true;
        } else {
            std::fprintf(stderr, "error: unknown option '%s'\n", flag);
            PrintUsage(argv[0]);
            return 2;
        }
    }

    if (request.model_path.empty() || request.output_dir.empty()) {
        std::fprintf(stderr, "error: --model and --output are both required\n");
        PrintUsage(argv[0]);
        return 2;
    }
    request.bundle_core_lib = bundle_core;

    const OrtApi * ort_api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (ort_api == nullptr) {
        std::fprintf(stderr, "error: this process has no libonnxruntime\n");
        return 1;
    }

    try {
        const spacemit::epc::SpineEpcCompileResult result = spacemit::epc::CompileSpineModel(request, ort_api);
        std::printf("bundle     %s\n", result.bundle_dir.c_str());
        std::printf("model.so   %s\n", result.shared_object.c_str());
        std::printf("model.json  %s\n", result.manifest_file.c_str());
        if (!result.weights_file.empty()) {
            std::printf("weights    %s\n", result.weights_file.c_str());
        }
        for (const auto & warning : result.warnings) {
            std::printf("warning: %s\n", warning.c_str());
        }
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
