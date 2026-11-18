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
#include <string>
#include <vector>

#include "epc_cli/spine_epc_compile.h"
#include "onnxruntime_c_api.h"

namespace {

void PrintUsage(const char * program) {
    std::printf(
        "Usage: %s --model <model.onnx> --output <bundle-dir> [options]\n"
        "\n"
        "  --model PATH          a fully static ONNX model\n"
        "  --output DIR          the bundle directory; created if absent\n"
        "  --threads N           SPMD grid burned into the model (default 1)\n"
        "  --core-arch NAME      spert backend name, e.g. spacemit-k3 (default: process default)\n"
        "  --device-cxx PATH     device Forward C++ compiler override\n"
        "  --device-march FLAGS  device Forward ISA flags override\n"
        "  --cxx / --march       compatibility aliases; conflicting values are errors\n"
        "  --ccpkg-dir DIR       kit root containing host and device architecture directories\n"
        "  --keep-source         keep Forward, Init and shared header sources in the bundle\n"
        "  --dump                compile group dump hooks (independent of --profile)\n"
        "  --profile             compile group profile hooks (independent of --dump)\n"
        "  --bundle-core-lib     accepted, but the runtime resolves core by SONAME\n"
        "  -h, --help            this message\n"
        "\n"
        "Exits 0 only after a complete bundle has been published; a failure leaves\n"
        "any previous bundle exactly as it was. Omitted dump/profile flags inherit\n"
        "the corresponding EP environment settings. Enable deployment recording\n"
        "separately with the model runner --dump-dir and --profile-prefix options.\n",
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
    bool                                  keep_source = false;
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
        } else if (std::strcmp(flag, "--threads") == 0) {
            if (!TakeValue(argc, argv, &i, flag, &value)) {
                return 2;
            }
            request.num_threads = std::atoi(value.c_str());
            if (request.num_threads < 1) {
                std::fprintf(stderr, "error: --threads must be at least 1\n");
                return 2;
            }
        } else if (std::strcmp(flag, "--core-arch") == 0) {
            if (!TakeValue(argc, argv, &i, flag, &request.prefer_core_arch)) {
                return 2;
            }
        } else if (std::strcmp(flag, "--device-cxx") == 0) {
            if (!TakeValue(argc, argv, &i, flag, &request.device_cxx)) {
                return 2;
            }
        } else if (std::strcmp(flag, "--device-march") == 0) {
            if (!TakeValue(argc, argv, &i, flag, &request.device_march)) {
                return 2;
            }
        } else if (std::strcmp(flag, "--cxx") == 0) {
            if (!TakeValue(argc, argv, &i, flag, &request.cxx)) {
                return 2;
            }
        } else if (std::strcmp(flag, "--march") == 0) {
            if (!TakeValue(argc, argv, &i, flag, &request.march)) {
                return 2;
            }
        } else if (std::strcmp(flag, "--ccpkg-dir") == 0) {
            if (!TakeValue(argc, argv, &i, flag, &request.ccpkg_dir)) {
                return 2;
            }
        } else if (std::strcmp(flag, "--keep-source") == 0) {
            keep_source = true;
        } else if (std::strcmp(flag, "--dump") == 0) {
            request.enable_dump = true;
        } else if (std::strcmp(flag, "--profile") == 0) {
            request.enable_profiling = true;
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
    request.keep_generated_source = keep_source;
    request.bundle_core_lib       = bundle_core;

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
