// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <benchmark/benchmark.h>

#include <cstring>
#include <iostream>

#include "core/env.h"
#include "onnxruntime_cxx_api.h"

namespace onnxruntime {}  // namespace onnxruntime

int main(int argc, char ** argv) {
    int status = 0;

    try {
        bool verbose     = false;
        int  write_index = 1;
        for (int read_index = 1; read_index < argc; ++read_index) {
            if (std::strcmp(argv[read_index], "-v") == 0 || std::strcmp(argv[read_index], "--verbose") == 0) {
                verbose = true;
                continue;
            }
            argv[write_index++] = argv[read_index];
        }
        argc = write_index;

        const auto logging_level = verbose ? ORT_LOGGING_LEVEL_VERBOSE : ORT_LOGGING_LEVEL_WARNING;
        Ort::Env   env(logging_level, "bench_test");

        ::benchmark::Initialize(&argc, argv);
        ::benchmark::RunSpecifiedBenchmarks();
    } catch (const std::exception & ex) {
        std::cerr << ex.what();
        status = -1;
    }

    return status;
}
