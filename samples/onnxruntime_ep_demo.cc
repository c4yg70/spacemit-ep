// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "imagenet_labels.h"
#include "onnxruntime_ep_spacemit_env.h"
#include "utils.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

struct Options {
    std::filesystem::path                        model;
    std::string                                  name;
    std::string                                  profile_prefix;
    std::string                                  image;
    std::unordered_map<std::string, std::string> attrs;
    std::vector<std::vector<int64_t>>            input_shapes;
    std::vector<float>                           mean{ 123.675f, 116.28f, 103.53f };
    std::vector<float>                           stddev{ 58.395f, 57.12f, 57.375f };
    int                                          intra_threads = 1;
    int                                          runs          = 1;
    int                                          concurrency   = 1;
    bool                                         help          = false;
};

void PrintUsage() {
    std::cout << R"(Usage: onnxruntime_ep_demo --model FILE [options]

  --model FILE               ONNX model
  --options 'KEY|VALUE ...'  SpacemiT EP options (repeatable)
  -x N                       ORT intra-op threads (default 1)
  --runs N                   Timed runs per request (default 1)
  -c, --concurrency N        Concurrent requests in one session (default 1)
  --name NAME                Model name for logging and profiling (default model stem)
  --profile_prefix PATH      Prefix for the ORT profile and optimized model
  --image FILE               Raw image for a single float32 NCHW input
  --mean VALUES              Comma-separated image channel means
  --std VALUES               Comma-separated positive image standard deviations
  --input_shapes SHAPES      Comma-separated dimensions, semicolon-separated inputs
  -h, --help                 Show this help
)";
}

template <typename T> T PositiveInteger(const std::string & text, const std::string & option) {
    T          value  = 0;
    const auto end    = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value <= 0) {
        throw std::runtime_error(option + " requires a positive integer: " + text);
    }
    return value;
}

std::vector<float> ParseChannels(const std::string & text, const std::string & option) {
    std::vector<float> values;
    for (const auto & part : StringSplit(text, ',')) {
        char *      end   = nullptr;
        const float value = std::strtof(part.c_str(), &end);
        if (end == part.c_str() || end != part.c_str() + part.size() || !std::isfinite(value) ||
            (option == "--std" && value <= 0)) {
            throw std::runtime_error(option + " contains an invalid channel value: " + part);
        }
        values.push_back(value);
    }
    return values;
}

Options ParseOptions(int argc, char ** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "-h" || key == "--help") {
            options.help = true;
            return options;
        }
        if (i + 1 == argc || std::string_view(argv[i + 1]).rfind("--", 0) == 0) {
            throw std::runtime_error("Missing value for " + key);
        }
        const std::string value = argv[++i];
        if (key == "--model") {
            options.model = value;
        } else if (key == "--name") {
            options.name = value;
        } else if (key == "--profile_prefix") {
            options.profile_prefix = value;
        } else if (key == "--image") {
            options.image = value;
        } else if (key == "-x") {
            options.intra_threads = PositiveInteger<int>(value, key);
        } else if (key == "--runs") {
            options.runs = PositiveInteger<int>(value, key);
        } else if (key == "-c" || key == "--concurrency") {
            options.concurrency = PositiveInteger<int>(value, key);
        } else if (key == "--mean") {
            options.mean = ParseChannels(value, key);
        } else if (key == "--std") {
            options.stddev = ParseChannels(value, key);
        } else if (key == "--input_shapes") {
            for (const auto & shape : StringSplit(value, ';')) {
                std::vector<int64_t> dims;
                for (const auto & dim : StringSplit(shape, ',')) {
                    dims.push_back(PositiveInteger<int64_t>(dim, key));
                }
                options.input_shapes.push_back(std::move(dims));
            }
        } else if (key == "--options") {
            std::istringstream stream(value);
            std::string        pair;
            while (stream >> pair) {
                const auto sep = pair.find('|');
                if (sep == std::string::npos || sep == 0 || sep + 1 == pair.size() ||
                    pair.find('|', sep + 1) != std::string::npos) {
                    throw std::runtime_error("Invalid provider option: " + pair);
                }
                if (!options.attrs.emplace(pair.substr(0, sep), pair.substr(sep + 1)).second) {
                    throw std::runtime_error("Duplicate provider option: " + pair.substr(0, sep));
                }
            }
        } else {
            throw std::runtime_error("Unknown option: " + key);
        }
    }
    if (options.model.empty()) {
        throw std::runtime_error("--model is required");
    }
    if (options.name.empty()) {
        options.name = options.model.stem().string();
    }
    return options;
}

double ElapsedMs(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::vector<double> RunRequests(NetSession & session, std::vector<std::vector<Ort::Value>> & inputs) {
    auto run = [&](size_t index) {
        auto start   = Clock::now();
        auto outputs = session.Run(inputs[index].data());
        return ElapsedMs(start);
    };
    if (inputs.size() == 1) {
        return { run(0) };
    }
    std::vector<std::future<double>> requests;
    for (size_t i = 0; i < inputs.size(); ++i) {
        requests.push_back(std::async(std::launch::async, run, i));
    }
    std::vector<double> times;
    for (auto & request : requests) {
        times.push_back(request.get());
    }
    return times;
}

void RunDemo(Options options) {
    Ort::Env            env(ORT_LOGGING_LEVEL_WARNING, "onnxruntime_ep_demo");
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(options.intra_threads).SetInterOpNumThreads(1);
    options.attrs.try_emplace("SPACEMIT_EP_INTRA_THREAD_NUM", "1");
    if (options.concurrency > 1) {
        options.attrs.try_emplace("SPACEMIT_EP_INTER_THREAD_NUM", std::to_string(options.concurrency));
    }
    spacemit::RegisterSpacemiTEpLibrary(env);
    spacemit::AppendSpacemiTEpToSessionOptions(env, session_options, options.attrs);
    if (!options.profile_prefix.empty()) {
        const auto prefix = options.profile_prefix + options.name;
        session_options.EnableProfiling(prefix.c_str());
        session_options.SetOptimizedModelFilePath((prefix + "_opt.onnx").c_str());
    }

    std::cout << "run demo [" << options.name << "], concurrency=" << options.concurrency << '\n';
    auto       start = Clock::now();
    NetSession session(env, options.model.c_str(), session_options);
    std::cout << "init time cost: " << ElapsedMs(start) << " ms.\n";
    const auto input_count = session.GetInputCount();
    if (options.input_shapes.size() > input_count) {
        throw std::runtime_error("--input_shapes specifies more shapes than the model has inputs");
    }
    for (size_t i = 0; i < input_count; ++i) {
        auto shape = session.GetInputShape(i);
        if (i < options.input_shapes.size()) {
            auto & given = options.input_shapes[i];
            if (given.size() != shape.size()) {
                throw std::runtime_error("--input_shapes rank mismatch at input " + std::to_string(i));
            }
            for (size_t d = 0; d < shape.size(); ++d) {
                if (shape[d] >= 0 && shape[d] != given[d]) {
                    throw std::runtime_error("--input_shapes cannot override a fixed dimension at input " +
                                             std::to_string(i));
                }
            }
            shape = given;
        } else {
            for (auto & dim : shape) {
                dim = std::max<int64_t>(dim, 1);
            }
        }
        session.SetInputShape(i, shape);
    }

    std::vector<std::vector<Ort::Value>> inputs(options.concurrency);
    for (auto & values : inputs) {
        for (size_t i = 0; i < input_count; ++i) {
            auto       value = session.CreatorInputValue(i);
            const auto bytes = value.GetTensorSizeInBytes();
            if (bytes != 0) {
                std::memset(value.GetTensorMutableRawData(), 0, bytes);
            }
            values.push_back(std::move(value));
        }
        if (!options.image.empty()) {
            if (input_count != 1 ||
                values.front().GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                throw std::runtime_error("--image requires a single float32 NCHW input");
            }
            const auto shape = session.GetInputShape(0);
            if (shape.size() != 4 || static_cast<size_t>(shape[1]) != options.mean.size() ||
                static_cast<size_t>(shape[1]) != options.stddev.size()) {
                throw std::runtime_error("--image requires NCHW input with one --mean and --std value per channel");
            }
            ReadImageRawFile(options.image, values.front().GetTensorMutableData<float>(), shape[0], shape[1],
                             shape[2] * shape[3], options.mean, options.stddev);
        }
    }

    start        = Clock::now();
    auto outputs = session.Run(inputs.front().data());
    std::cout << "warmup time cost: " << ElapsedMs(start) << " ms.\n";
    if (outputs.size() == 1 && outputs[0].IsTensor()) {
        const auto prediction = session.ImageNetPostProcess(outputs[0]);
        if (prediction.size() == 1000) {
            std::cout << "predict object is " << IMAGENET_LABEL_LIST[prediction[0]] << ".\n";
        } else if (prediction.size() == 1001) {
            const auto index = prediction[0];
            std::cout << "predict object is " << (index > 0 ? IMAGENET_LABEL_LIST[index - 1] : "background") << ".\n";
        }
    }
    if (options.concurrency > 1) {
        RunRequests(session, inputs);
    }
    std::vector<double> durations;
    for (int i = 0; i < options.runs; ++i) {
        const auto times = RunRequests(session, inputs);
        durations.push_back(*std::max_element(times.begin(), times.end()));
        if (i % 10 == 0) {
            std::cout << "inference time cost:";
            for (auto time : times) {
                std::cout << ' ' << time << " ms";
            }
            std::cout << ".\n";
        }
    }
    if (durations.size() >= 5) {
        std::sort(durations.begin(), durations.end());
        const auto average = std::accumulate(durations.begin() + 1, durations.end() - 1, 0.0) / (durations.size() - 2);
        std::cout << "inference time cost avg: " << average << " ms. min: " << durations.front()
                  << " ms. max: " << durations.back() << " ms.\n";
    }
}
}  // namespace

int main(int argc, char ** argv) {
    try {
        auto options = ParseOptions(argc, argv);
        if (options.help) {
            PrintUsage();
        } else {
            RunDemo(std::move(options));
        }
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "onnxruntime_ep_demo: " << error.what() << '\n';
        return 2;
    }
}
