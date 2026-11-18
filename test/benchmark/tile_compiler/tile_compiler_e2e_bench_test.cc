// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Predict-only benchmark over representative models from spine_model_test_builder.
// Compilation, output allocation and correctness checks are outside timing.
// Default and Tile use the shared E2E runner and identical deterministic data.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "spine_model_test_builder.h"
#include "tile_compiler_e2e_test_utils.h"
#include "tile_compiler_qdq_reference.h"
#include "tile_compiler_test_utils.h"

namespace onnxruntime::spacemit {
namespace {

using test_helpers::E2EModelRunner;
using test_helpers::ModelBuilder;

// Only this verified input adapter may be omitted from a precision comparison.
// An interior Cast, or one with a different source/shape, changes the workload.
::spacemit::framework::SpineNode * CheckStemInputAdapter(::spacemit::framework::SpineGraph & graph,
                                                         ModelPrecision                      precision) {
    const auto inputs  = graph.GetGraphInputs();
    const auto outputs = graph.GetGraphOutputs();
    if (inputs.size() != 1 || outputs.size() != 1 || inputs[0]->Type() != ::spacemit::core::SpineDType::kFloat32 ||
        outputs[0]->Type() != (precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                                   ::spacemit::core::SpineDType::kInt8)) {
        throw std::logic_error("stem requires an f32 input and its native precision output");
    }
    auto *     value = inputs[0];
    const auto next  = [&](const char * type) {
        if (value->GetConsumers().size() != 1) {
            throw std::logic_error("stem input adapter must have one consumer");
        }
        auto * node = value->GetConsumers()[0].GetNode();
        if (node->OpType() != type || node->InputPtr(0) != value || node->OutputCount() != 1) {
            throw std::logic_error(std::string("stem input adapter expected ") + type);
        }
        value = node->OutputPtr(0);
        return node;
    };
    ::spacemit::framework::SpineNode * cast = nullptr;
    if (precision == ModelPrecision::kF16) {
        cast = next("Cast");
        if (cast->Attributes().at("to").i() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 ||
            value->Type() != ::spacemit::core::SpineDType::kFloat16 || value->Dim() != inputs[0]->Dim()) {
            throw std::logic_error("stem input Cast must only convert f32 to f16");
        }
    } else {
        next("QuantizeLinear");
        next("DequantizeLinear");
    }
    next("Transpose");
    if (precision == ModelPrecision::kQdqInt8) {
        next("QuantizeLinear");
        next("DequantizeLinear");
    }
    next("Conv");
    return cast;
}

// Compare the work represented by a precision pair, independently of its
// storage type and QDQ boundaries. Float Relu/Clip are encoded by quantization
// ranges in deployed models; synthetic fixtures are not calibrated float oracles.
std::vector<std::string> BenchmarkStructure(::spacemit::framework::SpineGraph &      graph,
                                            const ::spacemit::framework::SpineNode * input_cast = nullptr) {
    const auto boundary = [input_cast](const ::spacemit::framework::SpineNode * node) {
        const auto & type = node->OpType();
        return node == input_cast || type == "QuantizeLinear" || type == "DequantizeLinear" || type == "Relu" ||
               type == "Clip";
    };
    std::vector<::spacemit::framework::SpineNode *>                nodes;
    std::unordered_map<::spacemit::framework::SpineNode *, size_t> indices;
    for (auto * node : graph.GetSpineNodes()) {
        if (!boundary(node)) {
            indices.emplace(node, nodes.size());
            nodes.push_back(node);
        }
    }
    const auto inputs   = graph.GetGraphInputs();
    const auto endpoint = [&](std::ostream & record, ::spacemit::framework::SpineTensor * tensor) {
        for (auto dim : tensor->Dim()) {
            record << ':' << dim;
        }
        while (tensor->GetProducer().Exists() && boundary(tensor->GetProducer().GetNode())) {
            tensor = &tensor->GetProducer().GetNode()->Input(0);
        }
        auto producer = tensor->GetProducer();
        if (tensor->IsConstant()) {
            record << " constant";
        } else if (producer.Exists()) {
            record << " node:" << indices.at(producer.GetNode()) << ':' << producer.GetIndex();
        } else {
            const auto found = std::find(inputs.begin(), inputs.end(), tensor);
            if (found == inputs.end()) {
                throw std::logic_error("benchmark endpoint has no producer or graph input");
            }
            record << " graph_input:" << std::distance(inputs.begin(), found);
        }
    };
    std::vector<std::string> result;
    for (auto * tensor : inputs) {
        std::ostringstream record;
        record << "graph_input";
        endpoint(record, tensor);
        result.push_back(record.str());
    }
    for (auto * tensor : graph.GetGraphOutputs()) {
        std::ostringstream record;
        record << "graph_output";
        endpoint(record, tensor);
        result.push_back(record.str());
    }
    for (auto * node : nodes) {
        std::ostringstream record;
        record << node->OpType();
        for (auto * tensor : node->Inputs()) {
            record << " input";
            endpoint(record, tensor);
        }
        for (const auto * tensor : node->Outputs()) {
            record << " output";
            for (auto dim : tensor->Dim()) {
                record << ':' << dim;
            }
        }
        std::map<std::string, std::string> attributes;
        for (const auto & [name, value] : node->Attributes()) {
            attributes.emplace(name, value.SerializeAsString());
        }
        for (const auto & [name, value] : attributes) {
            record << ' ' << name << ':' << value.size() << ':' << value;
        }
        result.push_back(record.str());
    }
    return result;
}

std::vector<uint8_t> ReadBenchmarkBuffer(const std::filesystem::path & path, size_t bytes) {
    if (std::filesystem::file_size(path) != bytes) {
        throw std::invalid_argument("benchmark payload byte count mismatch: " + path.string());
    }
    std::vector<uint8_t> result(bytes);
    std::ifstream        stream(path, std::ios::binary);
    stream.read(reinterpret_cast<char *>(result.data()), static_cast<std::streamsize>(bytes));
    if (!stream) {
        throw std::runtime_error("cannot read benchmark payload: " + path.string());
    }
    return result;
}

void CheckStemEncodings(const test_helpers::InitializerData & data) {
    for (const auto * name : { "x_scale", "transposed_scale", "conv_scale", "pool_scale", "w_scale" }) {
        for (const auto scale : test_helpers::BufferToFloat(data.at(name), ::spacemit::core::SpineDType::kFloat32)) {
            if (!std::isfinite(scale) || scale <= 0.f) {
                throw std::invalid_argument("stem quantization scales must be finite and positive");
            }
        }
    }
    if (data.at("x_scale") != data.at("transposed_scale") || data.at("x_zp") != data.at("transposed_zp") ||
        data.at("conv_scale") != data.at("pool_scale") || data.at("conv_zp") != data.at("pool_zp") ||
        data.at("conv_zp") != std::vector<uint8_t>{ 128 } ||
        !std::all_of(data.at("w_zp").begin(), data.at("w_zp").end(), [](uint8_t value) { return value == 0; })) {
        throw std::invalid_argument(
            "stem requires matching layout/pool encodings, nonnegative output and symmetric weights");
    }
}

// Defaults preserve the established benchmark protocol. Environment overrides
// allow a short smoke run without changing which graph or backend is measured.
int PositiveInteger(const std::string & value, const char * name) {
    size_t    end    = 0;
    const int result = std::stoi(value, &end);
    if (end != value.size() || result <= 0) {
        throw std::invalid_argument(std::string(name) + " must contain positive integers");
    }
    return result;
}

int RunCount(const char * name, int fallback) {
    const char * value = std::getenv(name);
    return value == nullptr ? fallback : PositiveInteger(value, name);
}

std::vector<int> ThreadCounts() {
    const char * value = std::getenv("SPACEMIT_EP_BENCH_THREADS");
    if (value == nullptr) {
        return { 1, 2, 4, 8 };
    }
    const std::string setting(value);
    if (setting.empty() || setting.back() == ',') {
        throw std::invalid_argument("SPACEMIT_EP_BENCH_THREADS requires a comma-separated list of positive integers");
    }
    std::vector<int>  result;
    std::stringstream input(setting);
    std::string       item;
    while (std::getline(input, item, ',')) {
        result.push_back(PositiveInteger(item, "SPACEMIT_EP_BENCH_THREADS"));
    }
    return result;
}

struct LatencyStats {
    double min_us;
    double median_us;
    double mean_us;
};

LatencyStats ComputeStats(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    const size_t size   = samples.size();
    const double median = size % 2 == 0 ? (samples[size / 2 - 1] + samples[size / 2]) / 2.0 : samples[size / 2];
    return { samples.front(), median, std::accumulate(samples.begin(), samples.end(), 0.0) / size };
}

// Predict propagates failed execution as an exception; failed calls therefore
// cannot contribute a latency sample or a misleading RESULT line.
double MeasurePredictUs(E2EModelRunner & runner) {
    const auto start = std::chrono::steady_clock::now();
    runner.Predict();
    const auto stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(stop - start).count();
}

void DumpWarmOutput(const E2EModelRunner &              runner,
                    const char *                        model,
                    int                                 threads,
                    const char *                        backend,
                    const ::spacemit::core::SpineDims & shape) {
    const char * prefix = std::getenv("SPACEMIT_EP_BENCH_DUMP_PREFIX");
    if (prefix == nullptr || *prefix == '\0') {
        return;
    }
    const auto        extension = runner.OutputDtype() == ::spacemit::core::SpineDType::kInt8    ? ".i8" :
                                  runner.OutputDtype() == ::spacemit::core::SpineDType::kFloat16 ? ".f16" :
                                                                                                   ".f32";
    const std::string path =
        std::string(prefix) + "_" + model + "_" + std::to_string(threads) + "_" + backend + extension;
    std::ofstream output(path, std::ios::binary);
    const auto &  bytes = runner.OutputBytes();
    output.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    output.close();
    if (!output) {
        throw std::runtime_error("Cannot write benchmark output: " + path);
    }
    std::ofstream metadata(path + ".json");
    metadata << "{\"dtype\":\"" << (extension + 1) << "\",\"shape\":[";
    for (size_t i = 0; i < shape.size(); ++i) {
        metadata << (i ? "," : "") << shape[i];
    }
    metadata << "],\"bytes\":" << bytes.size() << "}\n";
    metadata.close();
    if (!metadata) {
        throw std::runtime_error("Cannot write benchmark output metadata: " + path);
    }
}

void DumpSamples(const char *                model,
                 int                         threads,
                 const std::vector<double> & reference,
                 const std::vector<double> & tile,
                 int                         round = 0) {
    const char * prefix = std::getenv("SPACEMIT_EP_BENCH_SAMPLES_PREFIX");
    if (prefix == nullptr || *prefix == '\0') {
        return;
    }
    const std::string path = std::string(prefix) + "_" + model + "_" + std::to_string(threads) + ".csv";
    std::ofstream     output(path);
    output << "sample,first_backend,default_us,tile_us\n" << std::setprecision(17);
    for (size_t i = 0; i < reference.size(); ++i) {
        output << i << ',' << ((i + round) % 2 == 0 ? "default" : "tile") << ',' << reference[i] << ',' << tile[i]
               << '\n';
    }
    output.close();
    if (!output) {
        throw std::runtime_error("Cannot write benchmark samples: " + path);
    }
}

struct BenchCase {
    const char *                                                                      name;
    std::function<std::unique_ptr<::spacemit::framework::SpineGraph>(ModelPrecision)> build;
    std::vector<ModelPrecision>                                                       precisions;
    // A QDQ export that keeps an explicit real Clip between Conv and Q; the
    // structure check must then allow it.
    bool                                                                              explicit_clip    = false;
    // The stem's input adapter differs per precision, so it is validated
    // instead of paired against a float graph.
    bool                                                                              stem             = false;
    // Legacy unfused integer-chain oracle. This benchmark target is excluded
    // from CMake; migrate its numeric gate for promoted SE before reenabling.
    bool                                                                              composite_oracle = false;
    test_helpers::InitializerData                                                     initializers;
    test_helpers::InitializerData                                                     inputs;
    test_helpers::InitializerData                                                     replacement_inputs;
    std::function<std::vector<float>(const test_helpers::InitializerData &)>          oracle;
    // Some diagnostic regressions have a known-invalid Default path. They
    // require an independent oracle and report Tile timing, never speedup.
    bool                                                                              reference_oracle_required = true;
};

const std::vector<ModelPrecision> kAllPrecisions{ ModelPrecision::kF32, ModelPrecision::kF16,
                                                  ModelPrecision::kQdqInt8 };
const std::vector<ModelPrecision> kFloatPrecisions{ ModelPrecision::kF32, ModelPrecision::kF16 };

/// Time one precision at every configured thread count.
void RunBenchmarkPrecision(const BenchCase & bench, ModelPrecision precision) {
    const char *                  skip_validation = std::getenv("SPACEMIT_EP_BENCH_SKIP_VALIDATION");
    const bool                    validate        = skip_validation == nullptr || std::string(skip_validation) != "1";
    const bool                    stem            = bench.stem;
    const int                     warmup_runs     = RunCount("SPACEMIT_EP_BENCH_WARMUP", 3);
    const int                     timed_runs      = RunCount("SPACEMIT_EP_BENCH_RUNS", 100);
    const int                     rounds          = RunCount("SPACEMIT_EP_BENCH_REPEATS", 1);
    auto                          graph           = bench.build(precision);
    const auto                    expected_dtype  = graph->GetGraphOutputs().front()->Type();
    const auto                    output_shape    = graph->GetGraphOutputs().front()->Dim();
    const double                  tolerance       = expected_dtype == ::spacemit::core::SpineDType::kInt8 ? 0.0 :
                                                    precision == ModelPrecision::kF16                     ? 5e-2 :
                                                                                                            1e-3;
    test_helpers::InitializerData initializers    = bench.initializers;
    std::vector<uint8_t>          input;
    if (stem) {
        if (precision == ModelPrecision::kQdqInt8) {
            initializers = BuildConvPoolStemInitializerData(*graph);
        }
        const char * directory = std::getenv("SPACEMIT_EP_BENCH_STEM_DATA_DIR");
        if (directory != nullptr) {
            if (*directory == '\0') {
                throw std::invalid_argument("SPACEMIT_EP_BENCH_STEM_DATA_DIR cannot be empty");
            }
            const auto root       = std::filesystem::path(directory);
            const auto parameters = root / (precision == ModelPrecision::kF16 ? "f16" : "qdq_int8");
            for (const auto * tensor : graph->GetGraphInitializers()) {
                const size_t size =
                    ::spacemit::core::ShapeSize(tensor->Dim()) * ::spacemit::core::SpineDTypeToBytes(tensor->Type());
                auto bytes = ReadBenchmarkBuffer(parameters / (tensor->Name() + ".bin"), size);
                if (tensor->Type() == ::spacemit::core::SpineDType::kFloat32 ||
                    tensor->Type() == ::spacemit::core::SpineDType::kFloat16) {
                    const auto values = test_helpers::BufferToFloat(bytes, tensor->Type());
                    if (!std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); })) {
                        throw std::invalid_argument("stem payload must contain finite values: " + tensor->Name());
                    }
                }
                initializers[tensor->Name()] = std::move(bytes);
            }
            const auto * tensor = graph->GetGraphInputs().front();
            input =
                ReadBenchmarkBuffer(root / "input.f32.bin", ::spacemit::core::ShapeSize(tensor->Dim()) * sizeof(float));
            const auto values = test_helpers::BufferToFloat(input, ::spacemit::core::SpineDType::kFloat32);
            if (!std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); })) {
                throw std::invalid_argument("stem input must contain finite values");
            }
        }
        if (precision == ModelPrecision::kQdqInt8) {
            CheckStemEncodings(initializers);
        }
        std::cout << "DATA model=" << bench.name << " source=" << (directory ? directory : "synthetic") << std::endl;
    }
    std::vector<float> composite_reference;
    if (validate && bench.composite_oracle && precision == ModelPrecision::kQdqInt8) {
        // This is the unfused integer baseline, not a promoted-SE correctness
        // gate. See the target's migration note above and test/README.md.
        auto         graph  = bench.build(precision);
        const auto * input  = graph->GetGraphInputs().front();
        composite_reference = test_helpers::ReferenceEfficientNetQdq(
            test_helpers::BufferToFloat(
                test_helpers::PatternBuffer(::spacemit::core::ShapeSize(input->Dim()), input->Type()), input->Type()),
            BuildQdqModelInitializerData(*graph), test_helpers::SelectedPublicMulRounding(),
            test_helpers::SelectedDenseHpArithmetic());
    }
    for (const int threads : ThreadCounts()) {
        SCOPED_TRACE("threads=" + std::to_string(threads));

        // Each thread count needs its own compilation: thread count is an
        // input to TileCompiler's SPMD partition and memory plan.
        E2EModelRunner reference(bench.build(precision), precision, false, threads, "", initializers, bench.inputs);
        E2EModelRunner tile(bench.build(precision), precision, true, threads, "", initializers, bench.inputs);
        if (!input.empty()) {
            reference.RebindInputBuffer("x", input);
            tile.RebindInputBuffer("x", input);
        }
        ASSERT_TRUE(tile.IsSingleCinnRegion()) << "benchmark requires the complete graph to use TileCompiler";
        ASSERT_EQ(tile.OutputDtype(), expected_dtype);
        ASSERT_EQ(reference.OutputDtype(), expected_dtype);

        for (int i = 0; i < warmup_runs; ++i) {
            reference.Predict();
            tile.Predict();
        }
        DumpWarmOutput(reference, bench.name, threads, "default", output_shape);
        DumpWarmOutput(tile, bench.name, threads, "tile", output_shape);
        const auto   reference_output   = reference.OutputFloats();
        const auto   independent_output = bench.oracle ? bench.oracle(bench.inputs) : composite_reference;
        const auto & expected           = independent_output.empty() ? reference_output : independent_output;
        if (!bench.reference_oracle_required) {
            ASSERT_TRUE(bool(bench.oracle));
            const auto comparison = test_helpers::CompareOutputs(reference_output, expected, tolerance, tolerance);
            std::cout << "REFERENCE_DIAGNOSTIC model=" << bench.name << " threads=" << threads
                      << " matches_oracle=" << bool(comparison) << " detail=" << comparison.message() << std::endl;
        }
        if (validate) {
            ASSERT_TRUE(test_helpers::CompareOutputs(tile.OutputFloats(), expected, tolerance, tolerance));
            if (bench.oracle && bench.reference_oracle_required) {
                ASSERT_TRUE(test_helpers::CompareOutputs(reference_output, expected, tolerance, tolerance));
            }
        }

        for (int round = 0; round < rounds; ++round) {
            // Compilation and input binding are shared, but every round warms up
            // independently. The first round was warmed for validation above.
            if (round > 0) {
                for (int i = 0; i < warmup_runs; ++i) {
                    reference.Predict();
                    tile.Predict();
                }
            }
            std::vector<double> reference_samples;
            std::vector<double> tile_samples;
            reference_samples.reserve(timed_runs);
            tile_samples.reserve(timed_runs);
            // Alternate the first backend so neither consistently benefits from
            // running before the other. Output storage is reused by both runners.
            for (int i = 0; i < timed_runs; ++i) {
                if ((i + round) % 2 == 0) {
                    reference_samples.push_back(MeasurePredictUs(reference));
                    tile_samples.push_back(MeasurePredictUs(tile));
                } else {
                    tile_samples.push_back(MeasurePredictUs(tile));
                    reference_samples.push_back(MeasurePredictUs(reference));
                }
            }
            // Repeated Predict must preserve the output, independently of latency.
            if (validate) {
                if (bench.reference_oracle_required) {
                    ASSERT_TRUE(
                        test_helpers::CompareOutputs(reference.OutputFloats(), reference_output, tolerance, tolerance));
                }
                ASSERT_TRUE(test_helpers::CompareOutputs(tile.OutputFloats(), expected, tolerance, tolerance));
            }
            const std::string sample_name =
                std::string(bench.name) + (rounds > 1 ? "_round" + std::to_string(round) : "");
            DumpSamples(sample_name.c_str(), threads, reference_samples, tile_samples, round);
            const auto   reference_stats = ComputeStats(std::move(reference_samples));
            const auto   tile_stats      = ComputeStats(std::move(tile_samples));
            const double speedup = tile_stats.median_us > 0 ? reference_stats.median_us / tile_stats.median_us : 0;
            std::cout << "RESULT model=" << sample_name << " threads=" << threads << " samples=" << timed_runs
                      << std::fixed << std::setprecision(2) << " default_min_us=" << reference_stats.min_us
                      << " default_median_us=" << reference_stats.median_us
                      << " default_mean_us=" << reference_stats.mean_us << " tile_min_us=" << tile_stats.min_us
                      << " tile_median_us=" << tile_stats.median_us << " tile_mean_us=" << tile_stats.mean_us
                      << " default_reference_valid=" << bench.reference_oracle_required;
            if (bench.reference_oracle_required) {
                std::cout << " speedup=" << speedup << "x";
            }
            std::cout << std::endl;
        }
        // Rebinding is outside timing and changes both allocation and payload.
        // Fixed-data repetition alone cannot expose a stale prepared input.
        if (!bench.replacement_inputs.empty()) {
            auto replacement_inputs = bench.replacement_inputs;
            for (auto & [name, bytes] : replacement_inputs) {
                reference.RebindInputBuffer(name, bytes);
                tile.RebindInputBuffer(name, bytes);
            }
            reference.Predict();
            tile.Predict();
            if (validate) {
                const auto rebound_reference = reference.OutputFloats();
                ASSERT_NE(rebound_reference, reference_output) << "replacement data must exercise different output";
                const auto rebound_expected = bench.oracle ? bench.oracle(bench.replacement_inputs) : rebound_reference;
                ASSERT_TRUE(test_helpers::CompareOutputs(tile.OutputFloats(), rebound_expected, tolerance, tolerance));
                if (bench.oracle && bench.reference_oracle_required) {
                    ASSERT_TRUE(
                        test_helpers::CompareOutputs(rebound_reference, rebound_expected, tolerance, tolerance));
                }
            }
        }
    }
}

/// Benchmark one model block in every precision it supports. When the list has
/// both float and QDQ entries the QDQ export is checked against the float graph
/// first, so a regression is attributed to the workload and not to the
/// quantization rewrite.
void RunBenchmarkCase(const BenchCase & bench) {
    const char * skip_validation = std::getenv("SPACEMIT_EP_BENCH_SKIP_VALIDATION");
    const bool   validate        = skip_validation == nullptr || std::string(skip_validation) != "1";
    std::cout << "VALIDATION model=" << bench.name << " numerical=" << (validate ? "enabled" : "disabled") << std::endl;
    const auto qdq = std::find(bench.precisions.begin(), bench.precisions.end(), ModelPrecision::kQdqInt8);
    const auto flo = std::find_if(bench.precisions.begin(), bench.precisions.end(),
                                  [](ModelPrecision p) { return p != ModelPrecision::kQdqInt8; });
    if (qdq != bench.precisions.end() && flo != bench.precisions.end()) {
        auto         float_graph     = bench.build(*flo);
        auto         quantized_graph = bench.build(ModelPrecision::kQdqInt8);
        const auto * input_cast      = bench.stem ? CheckStemInputAdapter(*float_graph, *flo) : nullptr;
        if (bench.stem) {
            CheckStemInputAdapter(*quantized_graph, ModelPrecision::kQdqInt8);
        }
        ASSERT_EQ(BenchmarkStructure(*float_graph, input_cast), BenchmarkStructure(*quantized_graph))
            << "paired benchmarks must preserve geometry, operator attributes and branch ownership";
        for (const auto * node : quantized_graph->GetSpineNodes()) {
            ASSERT_NE(node->OpType(), "Relu") << "QDQ fixtures represent activation ranges through their encodings";
            if (!bench.explicit_clip) {
                ASSERT_NE(node->OpType(), "Clip") << "QDQ fixtures represent activation ranges through their encodings";
            }
        }
    }
    for (const auto precision : bench.precisions) {
        SCOPED_TRACE(precision == ModelPrecision::kF32 ? "F32" : precision == ModelPrecision::kF16 ? "F16" : "QdqInt8");
        RunBenchmarkPrecision(bench, precision);
    }
}

// One TEST per model block, each timed in every precision the block supports.
// Stage-by-stage shape sweeps belong in performance investigations, not in a
// duplicate catalog here.
TEST(TileCompilerE2EBenchTest, SeSpatialMean) {
    RunBenchmarkCase({ "SeSpatialMean",
                       [](ModelPrecision precision) { return BuildMeanBlock(precision, { 1, 56, 56, 256 }, { 1, 2 }); },
                       { ModelPrecision::kQdqInt8 } });
}

TEST(TileCompilerE2EBenchTest, ResNetStem) {
    // The stem is the one block whose input adapter differs per precision
    // (F16 adds an input Cast, QDQ adds an input Q/DQ), so it is checked
    // instead of paired against a float graph.
    const std::vector<ModelPrecision> kStemPrecisions{ ModelPrecision::kF16, ModelPrecision::kQdqInt8 };
    RunBenchmarkCase({ "ResNetStem", BuildResNetStem, kStemPrecisions, false, true });
}

TEST(TileCompilerE2EBenchTest, ResNetHead) {
    RunBenchmarkCase({ "ResNetHead", BuildResNetHead, kAllPrecisions });
}

TEST(TileCompilerE2EBenchTest, ResNetMidS2) {
    RunBenchmarkCase({ "ResNetMidS2", BuildResNetMidS2, kAllPrecisions });
}

TEST(TileCompilerE2EBenchTest, MobileNetBlock) {
    // 14x14 is the historical synthetic plane; 56x56 forces a multi-tile
    // schedule on the same topology.
    for (const int64_t spatial : { 14, 56 }) {
        SCOPED_TRACE(spatial);
        RunBenchmarkCase({ spatial == 14 ? "MobileNetBlock" : "MobileNetBlock56",
                           [spatial](ModelPrecision precision) { return BuildMobileNetBlockSized(precision, spatial); },
                           kAllPrecisions });
    }
}

TEST(TileCompilerE2EBenchTest, EfficientNetBlock) {
    RunBenchmarkCase({ "EfficientNetBlock", BuildEfficientNetBlock, kAllPrecisions, false, false, true });
}

TEST(TileCompilerE2EBenchTest, YoloV8Block) {
    RunBenchmarkCase({ "YoloV8Block", BuildYoloV8Block, kAllPrecisions });
}

// Native integer inputs use typed payloads, never the float pattern generator.
test_helpers::InitializerData NativeInt8Inputs(const ::spacemit::framework::SpineGraph & graph, int phase) {
    test_helpers::InitializerData inputs;
    for (const auto * tensor : graph.GetGraphInputs()) {
        auto & bytes = inputs[tensor->Name()];
        bytes.resize(::spacemit::core::ShapeSize(tensor->Dim()));
        for (size_t i = 0; i < bytes.size(); ++i) {
            const int8_t value = static_cast<int8_t>(static_cast<int>((i * 7 + phase * 19) % 127) - 63);
            std::memcpy(bytes.data() + i, &value, sizeof(value));
        }
    }
    return inputs;
}

TEST(TileCompilerE2EBenchTest, NativeDequantizeConcat) {
    for (const bool tail : { false, true }) {
        const int64_t              n = tail ? 2 : 1, c = tail ? 7 : 144;
        const std::vector<int64_t> widths =
            tail ? std::vector<int64_t>{ 17, 9, 3 } : std::vector<int64_t>{ 6400, 1600, 400 };
        const auto build = [=](ModelPrecision) {
            return BuildNativeDequantizeConcat(n, c, widths);
        };
        auto graph = build(ModelPrecision::kQdqInt8);
        ASSERT_EQ(graph->GetGraphInputs().size(), 3U);
        ASSERT_EQ(graph->GetSpineNodes().size(), 4U) << "boundary begins after reshape: only three DQ and concat";
        BenchCase bench{ tail ? "NativeDequantizeConcatTails" : "NativeDequantizeConcat",
                         build,
                         { ModelPrecision::kQdqInt8 } };
        const std::vector<float>  scales{ 0.25f, 0.125f, 0.0625f };
        const std::vector<int8_t> zero_points{ -7, 3, 11 };
        for (size_t i = 0; i < widths.size(); ++i) {
            auto & scale = bench.initializers["scale" + std::to_string(i)];
            scale.resize(sizeof(float));
            std::memcpy(scale.data(), &scales[i], sizeof(float));
            auto & zp = bench.initializers["zp" + std::to_string(i)];
            zp.resize(1);
            std::memcpy(zp.data(), &zero_points[i], 1);
        }
        bench.inputs             = NativeInt8Inputs(*graph, 0);
        bench.replacement_inputs = NativeInt8Inputs(*graph, 1);
        bench.oracle             = [=](const test_helpers::InitializerData & inputs) {
            const int64_t      total = std::accumulate(widths.begin(), widths.end(), int64_t{ 0 });
            std::vector<float> expected(n * c * total);
            for (int64_t row = 0; row < n * c; ++row) {
                int64_t offset = 0;
                for (size_t section = 0; section < widths.size(); ++section) {
                    const auto & bytes = inputs.at("x" + std::to_string(section));
                    for (int64_t column = 0; column < widths[section]; ++column) {
                        int8_t value;
                        std::memcpy(&value, bytes.data() + row * widths[section] + column, 1);
                        expected[row * total + offset + column] =
                            (static_cast<int>(value) - zero_points[section]) * scales[section];
                    }
                    offset += widths[section];
                }
            }
            return expected;
        };
        RunBenchmarkCase(bench);
    }
}

TEST(TileCompilerE2EBenchTest, BatchSwapGather) {
    for (const auto & shape : {
             ::spacemit::core::SpineDims{ 2, 512, 256   },
             ::spacemit::core::SpineDims{ 2, 1,   65536 }
    }) {
        const auto build = [=](ModelPrecision) {
            return BuildBatchSwapGather(shape);
        };
        const std::string name = "BatchSwapGather_" + std::to_string(shape[1]) + "x" + std::to_string(shape[2]);
        BenchCase         bench{ name.c_str(), build, { ModelPrecision::kF16 } };
        const int64_t     indices[]{ 1, 0 };
        auto &            encoded = bench.initializers["indices"];
        encoded.resize(sizeof(indices));
        std::memcpy(encoded.data(), indices, sizeof(indices));
        const auto elements = ::spacemit::core::ShapeSize(shape);
        bench.inputs["x"]   = test_helpers::PatternBuffer(elements, ::spacemit::core::SpineDType::kFloat16, -1.f, 2.f);
        bench.replacement_inputs["x"] =
            test_helpers::PatternBuffer(elements, ::spacemit::core::SpineDType::kFloat16, 2.f, 5.f);
        bench.oracle = [](const test_helpers::InitializerData & inputs) {
            auto values = test_helpers::BufferToFloat(inputs.at("x"), ::spacemit::core::SpineDType::kFloat16);
            std::rotate(values.begin(), values.begin() + values.size() / 2, values.end());
            return values;
        };
        RunBenchmarkCase(bench);
    }
}

TEST(TileCompilerE2EBenchTest, NativeSingleAxisTranspose) {
    // The three detector branches share the same channel geometry; the last
    // cases change batch and spatial/channel tails: C193 admits the blocked
    // pitch boundary, while C37 must retain the direct fallback.
    for (const auto & shape : {
             ::spacemit::core::SpineDims{ 1, 80, 80, 144 },
             ::spacemit::core::SpineDims{ 1, 40, 40, 144 },
             ::spacemit::core::SpineDims{ 1, 20, 20, 144 },
             ::spacemit::core::SpineDims{ 2, 17, 19, 193 },
             ::spacemit::core::SpineDims{ 2, 17, 19, 37  }
    }) {
        const std::vector<int64_t> perm{ 0, 3, 1, 2 };
        const auto                 build = [=](ModelPrecision) {
            return BuildNativeSingleAxisTranspose(shape, perm);
        };
        auto graph = build(ModelPrecision::kQdqInt8);
        ASSERT_EQ(graph->GetSpineNodes().size(), 1U) << "the boundary is a physical transpose, without adapters";
        ASSERT_EQ(graph->GetSpineNodes().front()->OpType(), "Transpose");
        ASSERT_EQ(graph->GetGraphInputs().size(), 1U);
        ASSERT_EQ(graph->GetGraphOutputs().size(), 1U);
        ASSERT_EQ(graph->GetGraphInputs().front()->Type(), ::spacemit::core::SpineDType::kInt8);
        ASSERT_EQ(graph->GetGraphOutputs().front()->Type(), ::spacemit::core::SpineDType::kInt8);
        ASSERT_EQ(graph->GetGraphOutputs().front()->Dim(),
                  (::spacemit::core::SpineDims{ shape[0], shape[3], shape[1], shape[2] }));
        const std::string name = "NativeSingleAxisTranspose_" + std::to_string(shape[0]) + "x" +
                                 std::to_string(shape[1]) + "x" + std::to_string(shape[2]) + "x" +
                                 std::to_string(shape[3]);
        BenchCase bench{ name.c_str(), build, { ModelPrecision::kQdqInt8 } };
        bench.inputs             = NativeInt8Inputs(*graph, 0);
        bench.replacement_inputs = NativeInt8Inputs(*graph, 1);
        // An independent index oracle checks every byte for both backends.
        // Rebinding repeats this check with a distinct allocation and payload.
        bench.oracle             = [=](const test_helpers::InitializerData & inputs) {
            const auto &       bytes = inputs.at("x");
            std::vector<float> expected(bytes.size());
            for (int64_t n = 0; n < shape[0]; ++n) {
                for (int64_t c = 0; c < shape[3]; ++c) {
                    for (int64_t h = 0; h < shape[1]; ++h) {
                        for (int64_t w = 0; w < shape[2]; ++w) {
                            const auto source      = ((n * shape[1] + h) * shape[2] + w) * shape[3] + c;
                            const auto destination = ((n * shape[3] + c) * shape[1] + h) * shape[2] + w;
                            int8_t     value;
                            std::memcpy(&value, bytes.data() + source, sizeof(value));
                            expected[destination] = value;
                        }
                    }
                }
            }
            return expected;
        };
        RunBenchmarkCase(bench);
    }
}

TEST(TileCompilerE2EBenchTest, QuantizedSpatialPointwiseChain) {
    for (const bool alternate : { false, true }) {
        const ::spacemit::core::SpineDims shape =
            alternate ? ::spacemit::core::SpineDims{ 1, 128, 96, 32 } : ::spacemit::core::SpineDims{ 1, 320, 320, 16 };
        const int64_t channels = alternate ? 64 : 32;
        const auto    build    = [=](ModelPrecision) {
            return BuildQuantizedSpatialPointwiseChain(shape, channels);
        };
        auto                       graph = build(ModelPrecision::kQdqInt8);
        std::map<std::string, int> operations;
        for (const auto * node : graph->GetSpineNodes()) {
            ++operations[node->OpType()];
        }
        ASSERT_EQ(operations["Conv"], 2);
        ASSERT_EQ(operations["Sigmoid"], 3);
        ASSERT_EQ(operations["Mul"], 3);
        ASSERT_EQ(graph->GetGraphOutputs().size(), 1U) << "internal conv/activation values must not escape";
        BenchCase bench{ alternate ? "QuantizedSpatialPointwiseChainAlternate" : "QuantizedSpatialPointwiseChain",
                         build,
                         { ModelPrecision::kQdqInt8 } };
        bench.initializers       = BuildQdqModelInitializerData(*graph);
        bench.inputs             = NativeInt8Inputs(*graph, 0);
        bench.replacement_inputs = NativeInt8Inputs(*graph, 1);
        RunBenchmarkCase(bench);
    }
}

TEST(TileCompilerE2EBenchTest, QuantizedSpatialConvChain) {
    const auto build = [](ModelPrecision) {
        return BuildQuantizedSpatialConvChain({ 1, 512, 640, 16 });
    };
    auto      graph = build(ModelPrecision::kQdqInt8);
    BenchCase bench{ "QuantizedSpatialConvChain", build, { ModelPrecision::kQdqInt8 } };
    bench.initializers       = BuildQdqModelInitializerData(*graph);
    bench.inputs             = NativeInt8Inputs(*graph, 0);
    bench.replacement_inputs = NativeInt8Inputs(*graph, 1);
    RunBenchmarkCase(bench);
}

TEST(TileCompilerE2EBenchTest, QuantizedResidualSectionStaging) {
    for (const auto geometry : {
             std::pair<int64_t, int64_t>{ 3200, 16  },
              { 257,  24  },
              { 512,  256 }
    }) {
        const std::string name =
            "QuantizedResidualSectionStaging_" + std::to_string(geometry.first) + "x" + std::to_string(geometry.second);
        BenchCase bench{ name.c_str(),
                         [=](ModelPrecision) { return BuildQdqResidualSections(geometry.first, geometry.second); },
                         { ModelPrecision::kQdqInt8 } };
        for (const std::string name : { "x", "rhs", "left", "right", "result", "joined" }) {
            bench.initializers[name + "_scale"] =
                test_helpers::PatternBuffer(1, ::spacemit::core::SpineDType::kFloat32, .125f, .125f);
            bench.initializers[name + "_zp"] = { 0 };
        }
        bench.inputs = NativeInt8Inputs(*bench.build(ModelPrecision::kQdqInt8), 0);
        RunBenchmarkCase(bench);
    }
}

TEST(TileCompilerE2EBenchTest, FireConcatConsumer) {
    RunBenchmarkCase({ "FireConcatConsumer",
                       [](ModelPrecision precision) { return BuildFireConcatConsumer(precision); },
                       { ModelPrecision::kF16 } });
    RunBenchmarkCase({ "FireConcatConsumerUnequal",
                       [](ModelPrecision precision) { return BuildFireConcatConsumer(precision, 27, 48, 80); },
                       { ModelPrecision::kF16 } });
}

TEST(TileCompilerE2EBenchTest, ConcatSplitBlock) {
    RunBenchmarkCase({ "ConcatSplitBlock", BuildConcatSplitBlock, kAllPrecisions });
}

TEST(TileCompilerE2EBenchTest, ConvTranspose) {
    for (const auto & geometry : {
             ::spacemit::core::SpineDims{ 2, 2, 2, 2 },
             { 3, 3, 3, 3 },
             { 4, 4, 4, 4 },
             { 8, 8, 8, 8 },
             { 1, 4, 1, 1 },
             { 1, 8, 1, 8 }
    }) {
        ConvTransposeSpec spec;
        spec.batch                     = 1;
        spec.height                    = 16;
        spec.width                     = 24;
        spec.groups                    = 1;
        spec.input_channels_per_group  = 64;
        spec.output_channels_per_group = 64;
        spec.kernel                    = { geometry[0], geometry[1] };
        spec.strides                   = { geometry[2], geometry[3] };
        const auto name = "ConvTranspose_K" + std::to_string(geometry[0]) + "x" + std::to_string(geometry[1]) + "_S" +
                          std::to_string(geometry[2]) + "x" + std::to_string(geometry[3]);
        for (auto precision : kFloatPrecisions) {
            const auto typed_name = name + (precision == ModelPrecision::kF16 ? "_F16" : "_F32");
            RunBenchmarkCase({ typed_name.c_str(),
                               [spec](ModelPrecision p) { return BuildConvTranspose(p, spec); },
                               { precision } });
        }
    }
}

void RunConvTransposeDiagnostic(const std::string & name, const ConvTransposeSpec & spec, ModelPrecision precision) {
    BenchCase  bench{ name.c_str(), [spec](ModelPrecision p) { return BuildConvTranspose(p, spec); }, { precision } };
    const auto dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                           ::spacemit::core::SpineDType::kFloat32;
    auto       graph = BuildConvTranspose(precision, spec);
    for (auto * tensor : graph->GetGraphInitializers()) {
        bench.initializers[tensor->Name()] =
            test_helpers::PatternBuffer(::spacemit::core::ShapeSize(tensor->Dim()), tensor->Type(), -0.125f, 0.125f, 7);
    }
    bench.inputs["x"] =
        test_helpers::PatternBuffer(::spacemit::core::ShapeSize(graph->GetGraphInputs()[0]->Dim()), dtype);
    const auto input  = test_helpers::BufferToFloat(bench.inputs.at("x"), dtype);
    const auto weight = test_helpers::BufferToFloat(bench.initializers.at("w"), dtype);
    const auto bias   = test_helpers::BufferToFloat(bench.initializers.at("bias"), dtype);
    const auto expected =
        ConvTransposeScatterReference(spec, graph->GetGraphOutputs()[0]->Dim(), precision, input, weight, bias);
    bench.oracle = [expected](const test_helpers::InitializerData &) {
        return expected;
    };
    bench.reference_oracle_required = false;
    RunBenchmarkCase(bench);
}

TEST(TileCompilerE2EBenchTest, ConvTransposeGroupedTails) {
    ConvTransposeSpec spec;
    spec.batch                     = 2;
    spec.height                    = 7;
    spec.width                     = 19;
    spec.groups                    = 2;
    spec.input_channels_per_group  = 17;
    spec.output_channels_per_group = 35;
    spec.kernel                    = { 1, 4 };
    spec.strides                   = { 1, 1 };
    for (auto precision : kFloatPrecisions) {
        const std::string name =
            std::string("ConvTransposeGroupedTails_") + (precision == ModelPrecision::kF16 ? "F16" : "F32");
        RunConvTransposeDiagnostic(name, spec, precision);
    }
}

TEST(TileCompilerE2EBenchTest, ConvTransposeDilatedBoundary) {
    ConvTransposeSpec spec;
    spec.batch                     = 1;
    spec.height                    = 7;
    spec.width                     = 11;
    spec.groups                    = 2;
    spec.input_channels_per_group  = 9;
    spec.output_channels_per_group = 13;
    spec.kernel                    = { 2, 3 };
    spec.strides                   = { 2, 2 };
    spec.dilations                 = { 2, 3 };
    for (auto precision : kFloatPrecisions) {
        const std::string name =
            std::string("ConvTransposeDilatedBoundary_") + (precision == ModelPrecision::kF16 ? "F16" : "F32");
        RunConvTransposeDiagnostic(name, spec, precision);
    }
}

TEST(TileCompilerE2EBenchTest, ConstantMatmulRows) {
    for (const auto & shape : {
             ::spacemit::core::SpineDims{ 197, 1, 768 },
             ::spacemit::core::SpineDims{ 2, 19, 13 },
             ::spacemit::core::SpineDims{ 197, 768 },
             ::spacemit::core::SpineDims{ 2, 16, 13 }
    }) {
        const int64_t columns = shape.back() == 768 ? 2304 : 35;
        std::string   name    = "ConstantMatmulRows";
        for (auto d : shape) {
            name += "_" + std::to_string(d);
        }
        RunBenchmarkCase({ name.c_str(),
                           [shape, columns](ModelPrecision p) { return BuildConstantMatmulRows(p, shape, columns); },
                           { ModelPrecision::kF16 } });
    }
}

TEST(TileCompilerE2EBenchTest, NormalizedGeluProjection) {
    // The large-K case constrains simultaneous activation and matrix-pack
    // residency; independent extents expose geometry-dependent lifetime
    // decisions. Complete worker rows isolate this benchmark from LayerNorm
    // partial-row coverage. All cases preserve the same residual topology.
    for (const auto & geometry : {
             ::spacemit::core::SpineDims{ 2, 512, 512,  256 },
             ::spacemit::core::SpineDims{ 4, 128, 384,  192 },
             ::spacemit::core::SpineDims{ 2, 256, 1024, 512 }
    }) {
        const ::spacemit::core::SpineDims input_shape{ geometry[0], geometry[1], geometry[2] };
        const int64_t                     columns = geometry[3];
        const std::string                 name    = "NormalizedGeluProjection_" + std::to_string(geometry[0]) + "_" +
                                 std::to_string(geometry[1]) + "_" + std::to_string(geometry[2]) + "_" +
                                 std::to_string(columns);
        BenchCase bench{ name.c_str(),
                         [input_shape, columns](ModelPrecision precision) {
                             return BuildNormalizedGeluProjection(precision, input_shape, columns);
                         },
                         { ModelPrecision::kF16 } };
        bench.initializers =
            BuildNormalizedGeluProjectionInitializerData(ModelPrecision::kF16, input_shape.back(), columns);
        const auto rows = input_shape[0] * input_shape[1];
        bench.inputs    = {
            { "x", test_helpers::PatternBuffer(rows * input_shape.back(), ::spacemit::core::SpineDType::kFloat16,
             -1.25f, 1.5f) },
            { "residual",
             test_helpers::PatternBuffer(rows * columns, ::spacemit::core::SpineDType::kFloat16, -.375f, .625f, 6) }
        };
        bench.replacement_inputs = {
            { "x",        test_helpers::PatternBuffer(rows * input_shape.back(), ::spacemit::core::SpineDType::kFloat16,
             -.875f,                                                                                                             1.25f, 4)  },
            { "residual",
             test_helpers::PatternBuffer(rows * columns,                         ::spacemit::core::SpineDType::kFloat16, -.625f, .5f,   11) }
        };
        RunBenchmarkCase(bench);
    }
}

TEST(TileCompilerE2EBenchTest, ConstantMatmulTcm) {
    // Full-row residency, independent geometry, and a K extent that forces
    // partial rows exercise the same rule; one-row work retains direct reads.
    for (const auto & geometry : {
             ::spacemit::core::SpineDims{ 197, 768,  2304 },
             { 129, 512,  1024 },
             { 197, 3072, 768  },
             { 1,   768,  1000 }
    }) {
        const ::spacemit::core::SpineDims shape{ 1, geometry[0], geometry[1] };
        const auto                        columns = geometry[2];
        const std::string                 name    = "ConstantMatmulTcm_" + std::to_string(geometry[0]) + "_" +
                                 std::to_string(geometry[1]) + "_" + std::to_string(columns);
        RunBenchmarkCase(
            { name.c_str(),
              [shape, columns](ModelPrecision p) { return BuildConstantMatmulRows(p, shape, columns, false, true); },
              { ModelPrecision::kF16 } });
    }
}

TEST(TileCompilerE2EBenchTest, ResNetTail) {
    RunBenchmarkCase({ "ResNetTail", BuildResNetTail, kAllPrecisions });
}

TEST(TileCompilerE2EBenchTest, PoolBlock) {
    // The pooled-window and DDR-input geometries select different staging
    // (feature frame vs circular row buffer), so both are timed.
    for (const auto scenario : { PoolCase::kMaxWindow, PoolCase::kDdrMax }) {
        SCOPED_TRACE(static_cast<int>(scenario));
        RunBenchmarkCase({ scenario == PoolCase::kMaxWindow ? "PoolWindow" : "PoolDdr",
                           [scenario](ModelPrecision precision) { return BuildPoolBlock(precision, scenario); },
                           kAllPrecisions });
    }
}

}  // namespace
}  // namespace onnxruntime::spacemit
