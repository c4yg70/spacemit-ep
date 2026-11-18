// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace spacemit::testing {
struct Options {
    std::filesystem::path                        epc_model, onnx_model, dataset, output_dir;
    size_t                                       contexts = 1, num = 0;
    int                                          intra_threads = 1;
    bool                                         spacemit = false, help = false, inference_only = false;
    double                                       atol = 1e-5, rtol = 1e-5;
    std::vector<double>                          mean{ 0 }, scale{ 1 };
    std::unordered_map<std::string, std::string> attrs;
};

void    Require(bool condition, const std::string & message);
Options ParseOptions(int argc, char ** argv, bool imagenet);
void    PrintUsage(bool imagenet);
size_t  ParseIndex(const std::string & text);
}  // namespace spacemit::testing
