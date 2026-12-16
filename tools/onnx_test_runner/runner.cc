// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "onnx_tensor.h"
#include "tensor_io.h"

#include <onnxruntime_session_options_config_keys.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace spacemit::test_runner {
namespace fs = std::filesystem;

namespace {

using OptionsMap = std::unordered_map<std::string, std::string>;

struct Options {
    std::vector<fs::path>  roots;
    fs::path               ep_library, output_dir;
    std::string            provider = "cpu";
    OptionsMap             provider_options;
    OptionsMap             session_configs;
    std::vector<fs::path>  custom_op_libraries;
    std::set<std::string>  names;
    size_t                 concurrency = 1;
    size_t                 repeats     = 1;
    size_t                 minimum     = 1;
    double                 atol        = 1e-3;
    double                 rtol        = 1e-3;
    std::optional<double>  cosine;
    GraphOptimizationLevel optimization      = ORT_ENABLE_ALL;
    bool                   verbose           = false;
    bool                   inference_only    = false;
    bool                   arena             = true;
    bool                   memory_pattern    = true;
    bool                   parallel_executor = false;
};

void Usage() {
    std::cout << R"(onnx_test_runner [options] <model-or-data-root> [...]
CPU and standard plugin EP accuracy tests using the public ONNX Runtime SDK.

  -e NAME    cpu (default), or a registered plugin provider name
  -l PATH    Plugin EP shared library; requires -e NAME
  -i OPTIONS Provider options: "key|value key|value"
  -C CONFIG  ORT session configs: "key|value key|value"
  -R PATH    Custom-op schema library (repeatable)
  -c N       Concurrent datasets in one Session (default 1)
  -r N       Repetitions per dataset, including concurrent mode (default 1)
  -j 1       Models execute serially; retained for command compatibility
  -n NAME    Select a model directory name (repeatable; test_ prefix optional)
  -m N       Minimum dataset count (default 1; empty trees always fail)
  -t RTOL    Relative tolerance (default 0.001, finite and nonnegative)
  -a ATOL    Absolute tolerance (default 0.001, finite and nonnegative)
  --cosine [THRESHOLD]  Also pass floats if cosine >= threshold (default 0.999)
                       Optional; also accepts --cosine=THRESHOLD, range [-1,1]
  -o LEVEL   Graph optimization: 0, 1, 2, 3 or 99 (default 99)
  -A         Disable CPU memory arena
  -M         Disable memory patterns
  -x         Enable ORT parallel graph execution
  -I         Skip reference comparison; save actual_output_N.npy in each case
  --output_dir DIR  Write output_N.npy under DIR (implies -I)
  -v         Verbose logging
  -h         Help

Each model directory contains one .onnx/.ort file and test_case_* directories
with input_N.npy and optional output_N.npy in model I/O order. Legacy PB-only
datasets continue to use TensorProto.
Summary counts datasets, not repeated runs. Any failure or empty selection
returns nonzero. Unsupported providers/options and non-tensor data are errors.
)";
}

size_t Count(const std::string & text, bool allow_zero = false) {
    size_t value  = 0;
    auto   parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc() || parsed.ptr != text.data() + text.size() || (!allow_zero && value == 0) ||
        value > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("Invalid count: " + text);
    }
    return value;
}

double Tolerance(const std::string & text) {
    size_t end   = 0;
    double value = std::stod(text, &end);
    if (end != text.size() || !std::isfinite(value) || value < 0) {
        throw std::runtime_error("Tolerance must be finite and nonnegative: " + text);
    }
    return value;
}

double CosineThreshold(const std::string & text) {
    size_t end   = 0;
    double value = std::stod(text, &end);
    if (end != text.size() || !std::isfinite(value) || value < -1 || value > 1) {
        throw std::runtime_error("Cosine threshold must be finite and in [-1, 1]: " + text);
    }
    return value;
}

void KeyValues(const std::string & text, OptionsMap & result) {
    std::istringstream stream(text);
    std::string        item;
    while (stream >> item) {
        auto separator = item.find('|');
        if (separator == std::string::npos || separator == 0 || separator + 1 == item.size()) {
            throw std::runtime_error("Expected key|value, got: " + item);
        }
        if (!result.emplace(item.substr(0, separator), item.substr(separator + 1)).second) {
            throw std::runtime_error("Duplicate option key: " + item.substr(0, separator));
        }
    }
}

Options Parse(int argc, char ** argv) {
    Options options;
    bool    positional = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg  = argv[i];
        auto        next = [&]() -> std::string {
            if (++i == argc) {
                throw std::runtime_error("Missing value for " + arg);
            }
            return argv[i];
        };
        if (arg == "--") {
            positional = true;
        } else if (positional || arg.empty() || arg[0] != '-') {
            options.roots.emplace_back(arg);
        } else if (arg == "-e") {
            options.provider = next();
        } else if (arg == "-l") {
            if (!options.ep_library.empty()) {
                throw std::runtime_error("Only one plugin EP library can be selected");
            }
            options.ep_library = next();
        } else if (arg == "-i") {
            KeyValues(next(), options.provider_options);
        } else if (arg == "-C") {
            KeyValues(next(), options.session_configs);
        } else if (arg == "-R") {
            options.custom_op_libraries.emplace_back(next());
        } else if (arg == "-c") {
            options.concurrency = Count(next());
        } else if (arg == "-r") {
            options.repeats = Count(next());
        } else if (arg == "-m") {
            options.minimum = Count(next(), true);
        } else if (arg == "-j") {
            if (Count(next()) != 1) {
                throw std::runtime_error(
                    "This runner executes models serially; use -j 1 and -c for dataset concurrency");
            }
        } else if (arg == "-n") {
            options.names.insert(next());
        } else if (arg == "-t") {
            options.rtol = Tolerance(next());
        } else if (arg == "-a") {
            options.atol = Tolerance(next());
        } else if (arg == "--cosine") {
            options.cosine = 0.999;
            if (i + 1 < argc) {
                char * end = nullptr;
                std::strtod(argv[i + 1], &end);
                if (end != argv[i + 1]) {
                    options.cosine = CosineThreshold(next());
                }
            }
        } else if (arg.rfind("--cosine=", 0) == 0) {
            options.cosine = CosineThreshold(arg.substr(9));
        } else if (arg == "-o") {
            size_t level = Count(next(), true);
            if (level != 0 && level != 1 && level != 2 && level != 3 && level != 99) {
                throw std::runtime_error("Optimization level must be 0, 1, 2, 3 or 99");
            }
            options.optimization = static_cast<GraphOptimizationLevel>(level);
        } else if (arg == "-v") {
            options.verbose = true;
        } else if (arg == "--output_dir") {
            options.output_dir = next();
            if (options.output_dir.empty()) {
                throw std::runtime_error("--output_dir must be nonempty");
            }
            options.inference_only = true;
        } else if (arg == "-I") {
            options.inference_only = true;
        } else if (arg == "-A") {
            options.arena = false;
        } else if (arg == "-M") {
            options.memory_pattern = false;
        } else if (arg == "-x") {
            options.parallel_executor = true;
        } else {
            throw std::runtime_error("Unsupported option: " + arg);
        }
    }
    if (options.roots.empty()) {
        throw std::runtime_error("Specify a model file or test-data root");
    }
    if (options.provider == "cpu") {
        if (!options.ep_library.empty() || !options.provider_options.empty()) {
            throw std::runtime_error("CPU mode does not accept -l or -i; select the plugin's name with -e");
        }
    } else if (options.provider.empty() || options.ep_library.empty()) {
        throw std::runtime_error("Plugin EP mode requires both -e <provider name> and -l <shared library>");
    } else if (options.provider == "SpacemiTExecutionProvider") {
        options.session_configs.try_emplace(kOrtSessionOptionsDisableSpecifiedOptimizers, "WeightBiasQuantization");
    }
    return options;
}

bool StartsWith(const std::string & value, const std::string & prefix) {
    return value.compare(0, prefix.size(), prefix) == 0;
}

struct Model {
    fs::path              path;
    std::string           name;
    std::vector<fs::path> datasets;
    fs::path              output_dir;
};

bool ModelFile(const fs::path & path) {
    return path.extension() == ".onnx" || path.extension() == ".ort";
}

void FindModels(const fs::path & input, std::set<fs::path> & directories, std::set<fs::path> & files) {
    fs::path path = fs::canonical(input);
    if (fs::is_regular_file(path)) {
        if (!ModelFile(path)) {
            throw std::runtime_error("Not an ONNX/ORT model: " + path.string());
        }
        files.insert(path);
        return;
    }
    if (!fs::is_directory(path)) {
        throw std::runtime_error("Not a model directory: " + path.string());
    }
    if (!directories.insert(path).second) {
        return;
    }
    std::vector<fs::path> models, children;
    bool                  has_datasets = false;
    for (const auto & entry : fs::directory_iterator(path)) {
        const auto name = entry.path().filename().string();
        if (StartsWith(name, ".") || StartsWith(name, "epc_model_")) {
            continue;
        }
        if (entry.is_regular_file() && ModelFile(entry.path())) {
            models.push_back(entry.path());
        } else if (entry.is_directory()) {
            if (StartsWith(name, "test_case_") || StartsWith(name, "test_data_set_")) {
                has_datasets = true;
            } else {
                children.push_back(entry.path());
            }
        }
    }
    if (!models.empty() && !has_datasets) {
        std::vector<fs::path> variants;
        for (const auto & child : children) {
            for (const auto & entry : fs::directory_iterator(child)) {
                if (entry.is_regular_file() && ModelFile(entry.path())) {
                    variants.push_back(child);
                    break;
                }
            }
        }
        if (!variants.empty()) {
            for (const auto & variant : variants) {
                FindModels(variant, directories, files);
            }
            return;
        }
    }
    if (models.size() > 1) {
        throw std::runtime_error("Multiple models in " + path.string() + "; select a model file explicitly");
    }
    if (!models.empty()) {
        files.insert(fs::canonical(models.front()));
        return;
    }
    for (const auto & child : children) {
        FindModels(child, directories, files);
    }
}

std::vector<Model> Discover(const Options & options) {
    std::set<fs::path> directories, files;
    for (const auto & root : options.roots) {
        FindModels(root, directories, files);
    }
    std::vector<Model> models;
    for (const auto & path : files) {
        std::string name       = path.parent_path().filename().string();
        std::string short_name = StartsWith(name, "test_") ? name.substr(5) : name;
        if (!options.names.empty() && !options.names.count(name) && !options.names.count(short_name)) {
            continue;
        }
        Model model{ path, short_name, {}, {} };
        for (const auto & entry : fs::directory_iterator(path.parent_path())) {
            std::string filename = entry.path().filename().string();
            if (entry.is_directory() &&
                (StartsWith(filename, "test_data_set_") || StartsWith(filename, "test_case_"))) {
                model.datasets.push_back(entry.path());
            }
        }
        std::sort(model.datasets.begin(), model.datasets.end());
        models.push_back(std::move(model));
    }
    if (!options.output_dir.empty() && !models.empty()) {
        auto common = models.front().path.parent_path();
        for (const auto & model : models) {
            while (StartsWith(model.path.lexically_relative(common).generic_string(), "../")) {
                common = common.parent_path();
            }
        }
        std::set<fs::path> destinations;
        std::set<fs::path> sources;
        for (const auto & model : models) {
            for (const auto & dataset : model.datasets) {
                sources.insert(fs::canonical(dataset));
            }
        }
        for (auto & model : models) {
            model.output_dir = options.output_dir;
            if (models.size() > 1) {
                model.output_dir /= model.path.lexically_relative(common).parent_path() / model.path.filename();
            }
            for (const auto & dataset : model.datasets) {
                const auto dest = fs::weakly_canonical(model.output_dir / dataset.filename());
                if (sources.count(dest) || !destinations.insert(dest).second) {
                    throw std::runtime_error("Output directory overlaps a case: " + dest.string());
                }
            }
        }
    }
    return models;
}

std::vector<std::string> TensorNames(const Ort::Session & session, bool input) {
    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<std::string>         names;
    size_t                           count = input ? session.GetInputCount() : session.GetOutputCount();
    for (size_t i = 0; i < count; ++i) {
        auto info = input ? session.GetInputTypeInfo(i) : session.GetOutputTypeInfo(i);
        if (info.GetONNXType() != ONNX_TYPE_TENSOR) {
            throw Unsupported("Only dense tensor model inputs and outputs are supported");
        }
        auto name = input ? session.GetInputNameAllocated(i, allocator) : session.GetOutputNameAllocated(i, allocator);
        names.emplace_back(name.get());
    }
    return names;
}

std::vector<const char *> NamePointers(const std::vector<std::string> & names) {
    std::vector<const char *> pointers;
    for (const auto & name : names) {
        pointers.push_back(name.c_str());
    }
    return pointers;
}

std::vector<Ort::Value> LoadProtoValues(const fs::path &                 directory,
                                        const std::string &              prefix,
                                        const std::vector<std::string> & names) {
    std::map<size_t, fs::path> files;
    for (const auto & entry : fs::directory_iterator(directory)) {
        std::string filename = entry.path().filename().string();
        if (entry.is_regular_file() && StartsWith(filename, prefix + "_") && entry.path().extension() == ".pb") {
            std::string number = filename.substr(prefix.size() + 1, filename.size() - prefix.size() - 4);
            if (!files.emplace(Count(number, true), entry.path()).second) {
                throw std::runtime_error("Duplicate tensor file index in " + directory.string());
            }
        }
    }
    if (files.size() != names.size()) {
        throw std::runtime_error(prefix + " tensor file count: expected " + std::to_string(names.size()) + ", got " +
                                 std::to_string(files.size()));
    }
    std::vector<Ort::Value> values;
    for (size_t i = 0; i < names.size(); ++i) {
        values.emplace_back(nullptr);
    }
    size_t sequence = 0;
    for (const auto & file : files) {
        if (file.first != sequence) {
            throw std::runtime_error(prefix + "_N.pb indices must be contiguous starting at 0");
        }
        auto   tensor = LoadTensor(file.second);
        size_t index  = sequence++;
        if (!tensor.name.empty()) {
            auto found = std::find(names.begin(), names.end(), tensor.name);
            if (found == names.end()) {
                throw std::runtime_error("Unknown " + prefix + " tensor name: " + tensor.name);
            }
            index = static_cast<size_t>(found - names.begin());
        }
        if (values[index]) {
            throw std::runtime_error("Duplicate " + prefix + " tensor name: " + names[index]);
        }
        values[index] = std::move(tensor.value);
    }
    return values;
}

enum class Status { Passed, Failed, NotImplemented };

struct Result {
    Status      status    = Status::Failed;
    size_t      runs      = 0;
    size_t      unchecked = 0;
    std::string message   = "Dataset was not executed";
};

Result RunDataset(Ort::Session &                   session,
                  const fs::path &                 dataset,
                  const std::vector<std::string> & input_names,
                  const std::vector<std::string> & output_names,
                  const Options &                  options,
                  const fs::path &                 output_dir) {
    Result result;
    try {
        auto                         files = testing::IndexedNpyFiles(dataset, "input_");
        const bool                   npy   = !files.empty();
        std::vector<Ort::Value>      inputs;
        std::map<size_t, Ort::Value> expected;
        if (npy) {
            if (files.size() != input_names.size()) {
                throw std::runtime_error("NPY input count does not match model inputs: " + dataset.string());
            }
            for (const auto & [index, file] : files) {
                if (index != inputs.size()) {
                    throw std::runtime_error("Input NPY indices must be contiguous from zero: " + dataset.string());
                }
                inputs.push_back(testing::MakeOnnxTensor(testing::ReadNpy(file)));
            }
            if (!options.inference_only) {
                for (const auto & [index, file] : testing::IndexedNpyFiles(dataset, "output_")) {
                    if (index >= output_names.size()) {
                        throw std::runtime_error("Reference output index exceeds model outputs: " + file.string());
                    }
                    expected.emplace(index, testing::MakeOnnxTensor(testing::ReadNpy(file)));
                }
            }
        } else {
            inputs = LoadProtoValues(dataset, "input", input_names);
            if (!options.inference_only) {
                auto references = LoadProtoValues(dataset, "output", output_names);
                for (size_t i = 0; i < references.size(); ++i) {
                    expected.emplace(i, std::move(references[i]));
                }
            }
        }
        result.unchecked = output_names.size() - expected.size();
        auto in          = NamePointers(input_names);
        auto out         = NamePointers(output_names);
        for (size_t repeat = 0; repeat < options.repeats; ++repeat) {
            auto actual = session.Run(Ort::RunOptions{ nullptr }, in.data(), inputs.data(), inputs.size(), out.data(),
                                      out.size());
            ++result.runs;
            if (options.inference_only && repeat + 1 == options.repeats) {
                const auto dir    = output_dir.empty() ? dataset : output_dir / dataset.filename();
                const auto prefix = output_dir.empty() ? "actual_output_" : "output_";
                fs::create_directories(dir);
                for (size_t i = 0; i < actual.size(); ++i) {
                    testing::WriteNpy(dir / (prefix + std::to_string(i) + ".npy"), testing::CopyOnnxTensor(actual[i]));
                }
            }
            for (const auto & [index, reference] : expected) {
                auto mismatch = CompareTensors(actual[index], reference, options.atol, options.rtol, options.cosine);
                if (!mismatch.empty()) {
                    throw std::runtime_error("output " + output_names[index] + ": " + mismatch);
                }
            }
        }
        result.status = Status::Passed;
        result.message.clear();
    } catch (const Unsupported & error) {
        result.status  = Status::NotImplemented;
        result.message = error.what();
    } catch (const Ort::Exception & error) {
        result.status  = error.GetOrtErrorCode() == ORT_NOT_IMPLEMENTED ? Status::NotImplemented : Status::Failed;
        result.message = error.what();
    } catch (const std::exception & error) {
        result.message = error.what();
    }
    return result;
}

std::vector<Result> RunModel(Ort::Env &                              env,
                             const std::vector<Ort::ConstEpDevice> & devices,
                             const Model &                           model,
                             const Options &                         options) {
    std::vector<Result> results(model.datasets.size());
    try {
        if (fs::exists(model.path.parent_path() / "config.txt")) {
            throw std::runtime_error("config.txt overrides are not supported; specify -t/-a/-C explicitly");
        }
        Ort::SessionOptions session_options;
        session_options.SetGraphOptimizationLevel(options.optimization);
        session_options.SetIntraOpNumThreads(1);
        if (options.parallel_executor) {
            session_options.SetExecutionMode(ORT_PARALLEL);
        } else {
            session_options.SetInterOpNumThreads(1);
        }
        if (!options.arena) {
            session_options.DisableCpuMemArena();
        }
        if (!options.memory_pattern) {
            session_options.DisableMemPattern();
        }
        for (const auto & config : options.session_configs) {
            session_options.AddConfigEntry(config.first.c_str(), config.second.c_str());
        }
        for (const auto & library : options.custom_op_libraries) {
            session_options.RegisterCustomOpsLibrary(library.c_str());
        }
        if (!devices.empty()) {
            session_options.AppendExecutionProvider_V2(env, devices, options.provider_options);
        }
        Ort::Session        session(env, model.path.c_str(), session_options);
        auto                input_names  = TensorNames(session, true);
        auto                output_names = TensorNames(session, false);
        std::atomic<size_t> next{ 0 };
        auto                worker = [&]() {
            for (;;) {
                size_t index = next.fetch_add(1);
                if (index >= model.datasets.size()) {
                    return;
                }
                results[index] =
                    RunDataset(session, model.datasets[index], input_names, output_names, options, model.output_dir);
            }
        };
        if (options.concurrency == 1) {
            worker();
        } else {
            // Futures join on destruction too, including a failure to create a later worker.
            std::vector<std::future<void>> workers;
            for (size_t i = 0; i < std::min(options.concurrency, model.datasets.size()); ++i) {
                workers.push_back(std::async(std::launch::async, worker));
            }
            for (auto & task : workers) {
                task.get();
            }
        }
    } catch (const std::exception & error) {
        auto * ort_error = dynamic_cast<const Ort::Exception *>(&error);
        Status status    = dynamic_cast<const Unsupported *>(&error) ||
                                (ort_error && ort_error->GetOrtErrorCode() == ORT_NOT_IMPLEMENTED) ?
                               Status::NotImplemented :
                               Status::Failed;
        for (auto & result : results) {
            result.status  = status;
            result.message = error.what();
        }
    }
    return results;
}

int Run(const Options & options) {
    auto   models = Discover(options);
    size_t total  = 0;
    for (const auto & model : models) {
        total += model.datasets.size();
    }
    if (models.empty() || total == 0 || total < options.minimum) {
        throw std::runtime_error("Collected " + std::to_string(models.size()) + " models and " + std::to_string(total) +
                                 " datasets; require at least " + std::to_string(std::max<size_t>(1, options.minimum)));
    }
    Ort::Env env(options.verbose ? ORT_LOGGING_LEVEL_VERBOSE : ORT_LOGGING_LEVEL_WARNING, "onnx_test_runner");
    std::vector<Ort::ConstEpDevice> devices;
    if (options.provider != "cpu") {
        env.RegisterExecutionProviderLibrary("test_runner_plugin", fs::absolute(options.ep_library).native());
        for (auto device : env.GetEpDevices()) {
            if (options.provider == device.EpName()) {
                devices.push_back(device);
                break;
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("No plugin device matches provider " + options.provider);
        }
    }
    std::cout << "Execution provider: " << options.provider << '\n';
    if (options.cosine) {
        std::cout << "Floating-point comparison: rtol/atol OR cosine >= " << *options.cosine << '\n';
    }
    if (options.inference_only) {
        std::cout << "Inference-only mode: golden outputs are NOT compared\n";
    }
    size_t succeeded = 0, failed = 0, not_implemented = 0, runs = 0, model_errors = 0, unchecked = 0;
    for (const auto & model : models) {
        std::cout << "Load Test Case: " << model.name << " in " << model.path.parent_path().string() << '\n';
        if (model.datasets.empty()) {
            ++model_errors;
            std::cerr << "FAIL " << model.name << ": no test datasets\n";
            continue;
        }
        auto results = RunModel(env, devices, model, options);
        for (size_t i = 0; i < results.size(); ++i) {
            const auto & result = results[i];
            runs += result.runs;
            if (result.status == Status::Passed) {
                unchecked += result.unchecked;
            }
            if (result.status == Status::Passed) {
                ++succeeded;
                if (options.verbose) {
                    std::cout << "PASS " << model.datasets[i].string() << '\n';
                }
            } else {
                if (result.status == Status::NotImplemented) {
                    ++not_implemented;
                } else {
                    ++failed;
                }
                std::cerr << (result.status == Status::NotImplemented ? "NOT IMPLEMENTED " : "FAIL ")
                          << model.datasets[i].string() << ": " << result.message << '\n';
            }
        }
    }
    devices.clear();
    if (options.provider != "cpu") {
        env.UnregisterExecutionProviderLibrary("test_runner_plugin");
    }
    std::cout << "result:\n\tModels: " << models.size() << "\n\tTotal test cases: " << total
              << "\n\t\tSucceeded: " << succeeded << "\n\t\tNot implemented: " << not_implemented
              << "\n\t\tFailed: " << failed << "\n\tModel errors: " << model_errors << "\n\tCompleted runs: " << runs
              << "\n\tUnchecked outputs: " << unchecked << '\n';
    return failed || not_implemented || model_errors ? 1 : 0;
}

}  // namespace
}  // namespace spacemit::test_runner

int main(int argc, char ** argv) {
    using namespace spacemit::test_runner;
    try {
        if (argc == 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
            Usage();
            return 0;
        }
        auto options = Parse(argc, argv);
        if (OrtGetApiBase()->GetApi(ORT_API_VERSION) == nullptr) {
            throw std::runtime_error("The loaded ONNX Runtime does not support this SDK's API version");
        }
        return Run(options);
    } catch (const std::exception & error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 2;
    }
}
