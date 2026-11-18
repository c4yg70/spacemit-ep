// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "options.h"
#include <charconv>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace spacemit::testing {
void Require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

size_t ParseIndex(const std::string & text) {
    size_t value  = 0;
    auto   result = std::from_chars(text.data(), text.data() + text.size(), value);
    Require(!text.empty() && result.ec == std::errc{} && result.ptr == text.data() + text.size(),
            "Invalid nonnegative integer: " + text);
    return value;
}

namespace {
double Number(const std::string & text, bool allow_nan = false) {
    size_t end   = 0;
    double value = std::stod(text, &end);
    Require(end == text.size() && (std::isfinite(value) || (allow_nan && std::isnan(value))),
            "Expected a finite number" + std::string(allow_nan ? " or nan: " : ": ") + text);
    return value;
}

std::vector<double> Numbers(const std::string & text) {
    Require(!text.empty() && text.back() != ',', "Empty mean/scale value");
    std::vector<double> result;
    std::istringstream  stream(text);
    std::string         part;
    while (std::getline(stream, part, ',')) {
        result.push_back(Number(part));
    }
    return result;
}
}  // namespace

Options ParseOptions(int argc, char ** argv, bool imagenet) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help" || key == "-h") {
            o.help = true;
            return o;
        }
        if (key == "--spacemit") {
            o.spacemit = true;
            continue;
        }
        if (!imagenet && key == "-I") {
            o.inference_only = true;
            continue;
        }
        Require(i + 1 < argc, "Missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--epc_model") {
            o.epc_model = value;
        } else if (key == "--onnx_model") {
            o.onnx_model = value;
        } else if (key == "--dataset") {
            o.dataset = value;
        } else if (key == "--context") {
            o.contexts = ParseIndex(value);
            Require(o.contexts > 0, "context must be positive");
        } else if (key == "-x") {
            auto n = ParseIndex(value);
            Require(n > 0 && n <= std::numeric_limits<int>::max(), "intra threads must be positive and fit int");
            o.intra_threads = static_cast<int>(n);
        } else if (key == "--attr") {
            std::istringstream stream(value);
            std::string        pair;
            while (stream >> pair) {
                auto pos = pair.find('|');
                Require(pos != std::string::npos && pos > 0 && pos + 1 < pair.size() &&
                            pair.find('|', pos + 1) == std::string::npos,
                        "Invalid provider option: " + pair);
                Require(o.attrs.emplace(pair.substr(0, pos), pair.substr(pos + 1)).second,
                        "Duplicate provider option: " + pair.substr(0, pos));
            }
        } else if (!imagenet && key == "--output_dir") {
            o.output_dir = value;
        } else if (!imagenet && key == "--atol") {
            o.atol = Number(value, true);
        } else if (!imagenet && key == "--rtol") {
            o.rtol = Number(value, true);
        } else if (imagenet && key == "--mean") {
            o.mean = Numbers(value);
        } else if (imagenet && key == "--scale") {
            o.scale = Numbers(value);
        } else if (imagenet && key == "--num") {
            o.num = ParseIndex(value);
            Require(o.num > 0, "num must be positive");
        } else {
            throw std::runtime_error("Unknown option: " + key);
        }
    }
    Require(!o.inference_only || !o.output_dir.empty(), "-I requires --output_dir");
    Require(!o.dataset.empty(), "--dataset is required and must be nonempty");
    Require(!o.epc_model.empty() || !o.onnx_model.empty(), "At least one model is required");
    Require(!imagenet || o.epc_model.empty() || o.onnx_model.empty(), "ImageNet requires exactly one model");
    Require((o.atol >= 0 && o.rtol >= 0) || (std::isnan(o.atol) && std::isnan(o.rtol)),
            "atol and rtol must both be nonnegative finite numbers or both nan");
    Require(!o.spacemit || !o.onnx_model.empty(), "--spacemit requires --onnx_model");
    Require(o.attrs.empty() || o.spacemit, "--attr requires --spacemit (provider options apply only to ONNX)");
    return o;
}

void PrintUsage(bool imagenet) {
    std::cout << (imagenet ? "epc_imagenet_test" : "epc_test_runner")
              << " --epc_model BUNDLE --onnx_model MODEL --dataset DIR --context N\n"
              << "  Supply one model" << (imagenet ? ".\n" : " or both (ONNX is reference).\n")
              << "  --spacemit       Enable SpaceMIT EP for ONNX (default: CPU)\n"
              << "  --attr 'KEY|VALUE KEY|VALUE'  EP provider options\n"
              << "  -x N             ORT intra-op threads (default: 1)\n"
              << "  --context N      Independent sessions (default: 1)\n";
    if (imagenet) {
        std::cout << "  --mean '0,0,0' --scale '1'  Apply (input-mean)*scale\n"
                  << "  --num N          First N images (default: all)\n";
    } else {
        std::cout << "  --atol F --rtol F  Elementwise tolerances (defaults: 1e-5)\n"
                  << "  --atol nan --rtol nan  Pass when cosine >= 0.999\n"
                  << "  -I               Write outputs without comparing references\n"
                  << "  --output_dir DIR  Save outputs in epc_model/ and onnx_model/\n";
    }
}
}  // namespace spacemit::testing
