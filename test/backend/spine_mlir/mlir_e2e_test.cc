// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// End-to-end correctness tests for the spine-mlir backend path. Tests execute
// both SpineMlir and DefaultImpl and use independent references where matching
// implementations could otherwise share the same semantic error. Focused IR
// checks cover the EP front-end Conv and MatMul/Gemm implementation choice;
// they do not claim which downstream spine-mlir kernel is finally dispatched.
//
// An explicit finite-output check (ASSERT_NO_NAN_OR_INF) catches the
// fp16-specific NaN propagation bug seen on K3 (ResNet50 fp16 produces
// 0x7E00 across all output channels): even if the default reference
// agreed on NaN, an explicit finiteness assertion makes the failure mode
// loud in the gtest output.
//
// Every E2E graph must collapse into one SpineMlir region. This prevents a
// capability regression from silently comparing DefaultImpl with itself.
//
// The MLIR backend (SpineMlirBackend) JIT-compiles a .so via
// spine-graph-opt + mlir-translate + llc + g++ at Compile() time, so this
// binary must run on a host with those tools on PATH (K3 with the
// spine-mlir deploy layout). On hosts without the JIT toolchain the
// SpineMlir partition's Compile() step will fail and the test will
// surface that failure rather than silently pass.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "backend/default_legacy_backend.h"
#include "backend/spine_graph_backend_partitioner.h"
#include "backend/spine_mlir_backend.h"
#include "executor/spine_onnx_graph_executor.h"
#include "framework/spine_graph.h"
#include "graph/spine_tensor.h"
#include "operator_dispatch/impl_mlir/spine_mlir_builder.h"
#include "operator_dispatch/impl_mlir/spine_mlir_env.h"
#include "operator_dispatch/impl_mlir/spine_mlir_implementation_selection.h"
#include "spe_kernel_data_types.h"
#include "spert.hpp"
#include "spine_graph_test_builder.h"
#include "utils/utils.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace {

TEST(MlirImplementationSelectionTest, SelectsDirectConvUntilIm2ColIsEnabled) {
    ::spacemit::operators::SpineMlirConvSelection selection{ 1, 16, 32, 3, 3, 1, 1, 1, 1, true, true };
    EXPECT_EQ(::spacemit::operators::SelectSpineMlirConvImplementation(selection),
              ::spacemit::operators::SpineMlirConvImplementation::Direct);

    selection.stride_h = selection.stride_w = 2;
    EXPECT_EQ(::spacemit::operators::SelectSpineMlirConvImplementation(selection),
              ::spacemit::operators::SpineMlirConvImplementation::Direct);

    selection.is_f16 = false;
    EXPECT_EQ(::spacemit::operators::SelectSpineMlirConvImplementation(selection),
              ::spacemit::operators::SpineMlirConvImplementation::Direct);
    selection.is_f16 = true;

    selection.kernel_h = selection.kernel_w = 1;
    EXPECT_EQ(::spacemit::operators::SelectSpineMlirConvImplementation(selection),
              ::spacemit::operators::SpineMlirConvImplementation::Direct);

    selection.stride_h = selection.stride_w = 1;
    EXPECT_EQ(::spacemit::operators::SelectSpineMlirConvImplementation(selection),
              ::spacemit::operators::SpineMlirConvImplementation::Direct);

    selection.kernel_h = selection.kernel_w = 3;
    selection.weight_is_constant            = false;
    EXPECT_EQ(::spacemit::operators::SelectSpineMlirConvImplementation(selection),
              ::spacemit::operators::SpineMlirConvImplementation::Direct);

    selection.group           = 32;
    selection.input_channels  = 64;
    selection.output_channels = 64;
    EXPECT_EQ(::spacemit::operators::SelectSpineMlirConvImplementation(selection),
              ::spacemit::operators::SpineMlirConvImplementation::Group);

    selection.input_channels = selection.output_channels = 32;
    EXPECT_EQ(::spacemit::operators::SelectSpineMlirConvImplementation(selection),
              ::spacemit::operators::SpineMlirConvImplementation::Depthwise);
}

TEST(MlirImplementationSelectionTest, SelectsMatMulImplementationsByMAndWeightLifetime) {
    EXPECT_EQ(::spacemit::operators::SelectSpineMlirMatMulImplementation({ 1, true }),
              ::spacemit::operators::SpineMlirMatMulImplementation::Mv);
    EXPECT_EQ(::spacemit::operators::SelectSpineMlirMatMulImplementation({ 1, false }),
              ::spacemit::operators::SpineMlirMatMulImplementation::Mv);
    EXPECT_EQ(::spacemit::operators::SelectSpineMlirMatMulImplementation({ 8, true }),
              ::spacemit::operators::SpineMlirMatMulImplementation::Constant);
    EXPECT_EQ(::spacemit::operators::SelectSpineMlirMatMulImplementation({ 8, false }),
              ::spacemit::operators::SpineMlirMatMulImplementation::Online);
}

// 1x3x16x16 input, 4 filters of 3x3, stride 1, pad 1, ReLU -> 1x4x16x16.
// EP convention is DataLayout::NHWC: in production ORT transposes ONNX inputs
// before they reach the EP, so here we declare NHWC shapes directly to match
// what SpineMlirConvLowering and SpineConvOperator expect.
constexpr int64_t kN    = 1;
constexpr int64_t kH    = 16;
constexpr int64_t kW    = 16;
constexpr int64_t kCIn  = 3;
constexpr int64_t kCOut = 4;
constexpr int64_t kK    = 3;
const SpineDims   kInputShape{ kN, kH, kW, kCIn };      // NHWC
const SpineDims   kWeightShape{ kCOut, kCIn, kK, kK };  // OIHW
const SpineDims   kBiasShape{ kCOut };
const SpineDims   kOutputShape{ kN, kH, kW, kCOut };    // NHWC
const int64_t     kInputNumel  = kN * kCIn * kH * kW;
const int64_t     kOutputNumel = kN * kCOut * kH * kW;

void * E2EAlloc(void *, size_t size) {
    constexpr size_t alignment = 64;
    void *           p         = nullptr;
    if (::posix_memalign(&p, alignment, size) != 0) {
        return nullptr;
    }
    return p;
}

void E2EFree(void *, void * p) {
    std::free(p);
}

std::vector<std::string> GraphInputNames(::spacemit::framework::SpineGraph & graph) {
    std::vector<std::string> names;
    for (auto * tensor : graph.GetGraphInputs()) {
        names.push_back(tensor->Name());
    }
    return names;
}

void AddInitializer(::spacemit::framework::SpineGraphExecutor::InitializerStorage & storage,
                    const std::string &                                             name,
                    DLDataType                                                      dtype,
                    const SpineDims &                                               shape,
                    const void *                                                    data) {
    auto tensor_data = std::make_shared<::spacemit::framework::OnnxTensorData>(
        ::spacemit::framework::OnnxTensorInfo(dtype, shape), const_cast<void *>(data));
    tensor_data->SetConstant();
    storage.tensors[name] = std::move(tensor_data);
}

// Partition with MLIR backend claiming every supported node (one Mlir region),
// or leave everything on the default backend.
void PartitionMlir(::spacemit::framework::SpineGraph & graph) {
    ::spacemit::backend::SpineMlirBackend mlir_backend;
    mlir_backend.SetEnabled(true);
    ::spacemit::backend::DefaultImplBackend           default_backend;
    ::spacemit::backend::SpineGraphBackendPartitioner partitioner({ &mlir_backend, &default_backend });
    partitioner.Apply(graph);
}

void PartitionDefault(::spacemit::framework::SpineGraph & graph) {
    ::spacemit::backend::DefaultImplBackend           default_backend;
    ::spacemit::backend::SpineGraphBackendPartitioner partitioner({ &default_backend });
    partitioner.Apply(graph);
}

// Every fused test graph uses names such as SpineMlir_1. Give each MLIR
// executor a private cache directory so dlopen cannot reuse a DSO compiled for
// an earlier test case, then remove the generated files after executor exit.
class ScopedMlirTestCache {
  public:
    explicit ScopedMlirTestCache(const std::string & graph_name) {
        if (const char * current = std::getenv(::spacemit::operators::SPACEMIT_EP_MLIR_CACHE_DIR)) {
            had_previous_ = true;
            previous_     = current;
        }
        const std::filesystem::path  base = had_previous_ ?
                                                std::filesystem::path(previous_) :
                                                std::filesystem::temp_directory_path() / "spacemit_ep_mlir_modules";
        static std::atomic<uint64_t> sequence{ 0 };
        path_ = base / ("gtest_" + ::spacemit::utils::SanitizeFileName(graph_name) + "_" +
                        std::to_string(sequence.fetch_add(1, std::memory_order_relaxed)));
        std::filesystem::create_directories(path_);
        if (::setenv(::spacemit::operators::SPACEMIT_EP_MLIR_CACHE_DIR, path_.c_str(), 1) != 0) {
            std::error_code ec;
            std::filesystem::remove_all(path_, ec);
            throw std::runtime_error("failed to set MLIR test cache directory");
        }
    }

    ~ScopedMlirTestCache() {
        int restore_rc;
        if (had_previous_) {
            restore_rc = ::setenv(::spacemit::operators::SPACEMIT_EP_MLIR_CACHE_DIR, previous_.c_str(), 1);
        } else {
            restore_rc = ::unsetenv(::spacemit::operators::SPACEMIT_EP_MLIR_CACHE_DIR);
        }
        if (restore_rc != 0) {
            ADD_FAILURE() << "failed to restore " << ::spacemit::operators::SPACEMIT_EP_MLIR_CACHE_DIR;
        }
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
        if (ec) {
            ADD_FAILURE() << "failed to remove MLIR test cache " << path_ << ": " << ec.message();
        }
    }

  private:
    bool                  had_previous_{ false };
    std::string           previous_;
    std::filesystem::path path_;
};

// Compile + Predict on an already-partitioned graph, reading the "out"
// tensor as float (converting f16 on the way). `storage` supplies
// initializer data and must outlive this call.
std::vector<float> RunExecutor(
    ::spacemit::framework::SpineGraph &                                                           graph,
    const ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & inputs,
    ::spacemit::framework::SpineGraphExecutor::InitializerStorageHandle                           storage,
    DLDataType                                                                                    out_dtype) {
    std::unique_ptr<ScopedMlirTestCache> cache;
    for (auto * node : graph.GetSpineNodes()) {
        if (node != nullptr && node->OpType() == "SpineMlir") {
            cache = std::make_unique<ScopedMlirTestCache>(graph.Name());
            break;
        }
    }

    ::spacemit::framework::SpineONNXGraphExecutor executor(graph, storage);
    executor.SetAllocator(E2EAlloc, E2EFree, nullptr);
    // Thread count overridable for debugging concurrency issues (default 4).
    static const int kThreads = [] {
        const char * e = getenv("SPINE_E2E_THREADS");
        return (e && *e) ? std::max(1, atoi(e)) : 4;
    }();
    executor.SetThreadNum(kThreads);
    executor.SetOrderedInputs(GraphInputNames(graph));
    executor.SetOrderedOutputs({ "out" });

    ::spacemit::framework::SpineGraphExecutor::CompileOptions compile_options;
    compile_options.backend_handle = spert::default_backend();
    const auto core_arch_id        = SpineCoreArchID(spert::backend_info(compile_options.backend_handle).core_arch_id);
    SpineCoreInfo::GetSpineCoreArchInfo(compile_options.core_arch_info, core_arch_id);
    executor.SetCompileOptions(compile_options);

    executor.Compile(inputs);

    const auto    out_info = executor.GetOutputInfo("out");
    const int64_t numel    = out_info.ElementCount();
    auto *        output   = executor.GetOutput("out");
    EXPECT_NE(output, nullptr);

    std::vector<float> result(numel);
    if (out_dtype == ::spacemit::core::dtype::kFloat16) {
        std::vector<_spe_fp16_> buffer(numel);
        output->SetBufferRaw(buffer.data(), numel * sizeof(_spe_fp16_));
        auto status = executor.Predict();
        EXPECT_TRUE(status.ok());
        for (int64_t i = 0; i < numel; ++i) {
            result[i] = static_cast<float>(buffer[i]);
        }
    } else {
        output->SetBufferRaw(result.data(), numel * sizeof(float));
        auto status = executor.Predict();
        EXPECT_TRUE(status.ok());
    }
    // Debug dump of the executor output (SPINE_E2E_DUMP=<prefix>): one text
    // line per element, so a full output snapshot can be diffed offline.
    if (const char * dump_prefix = getenv("SPINE_E2E_DUMP")) {
        static int  dump_seq = 0;
        std::string path     = std::string(dump_prefix) + "_" + std::to_string(dump_seq++) + ".txt";
        if (FILE * f = fopen(path.c_str(), "w")) {
            for (float v : result) {
                fprintf(f, "%g\n", v);
            }
            fclose(f);
        }
    }
    return result;
}

// Fail loud if any element is NaN or Inf. The fp16 K3 bug produces 0x7E00
// (canonical NaN) across the entire output buffer; a pure EXPECT_NEAR
// against the default reference would also fail (NaN-vs-finite), but an
// explicit finiteness assertion makes the failure mode unmistakable in
// the gtest output.
::testing::AssertionResult IsFiniteBuffer(const std::vector<float> & v, const std::string & label) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (std::isnan(v[i]) || std::isinf(v[i])) {
            return ::testing::AssertionFailure() << label << " has NaN/Inf at index " << i << ": " << v[i];
        }
    }
    return ::testing::AssertionSuccess();
}

struct DifferentialOutputs {
    std::vector<float> mlir;
    std::vector<float> native;
};

void RunMlir(::spacemit::framework::SpineGraph &                                                           graph,
             const ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & inputs,
             ::spacemit::framework::SpineGraphExecutor::InitializerStorageHandle                           storage,
             DLDataType                                                                                    dtype,
             std::vector<float> &                                                                          output) {
    auto mlir_graph = std::make_unique<::spacemit::framework::SpineGraph>(graph);
    PartitionMlir(*mlir_graph);
    auto nodes = mlir_graph->GetSpineNodes();
    ASSERT_EQ(nodes.size(), 1u);
    ASSERT_EQ(nodes[0]->OpType(), "SpineMlir");
    output = RunExecutor(*mlir_graph, inputs, storage, dtype);
    EXPECT_TRUE(IsFiniteBuffer(output, "mlir_out"));
}

void RunBoth(::spacemit::framework::SpineGraph &                                                           graph,
             const ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & inputs,
             ::spacemit::framework::SpineGraphExecutor::InitializerStorageHandle                           storage,
             DLDataType                                                                                    dtype,
             DifferentialOutputs &                                                                         outputs) {
    RunMlir(graph, inputs, storage, dtype, outputs.mlir);

    auto native_graph = std::make_unique<::spacemit::framework::SpineGraph>(graph);
    PartitionDefault(*native_graph);
    outputs.native = RunExecutor(*native_graph, inputs, storage, dtype);

    ASSERT_EQ(outputs.mlir.size(), outputs.native.size());
    EXPECT_TRUE(IsFiniteBuffer(outputs.native, "native_out"));
}

// Check the generated compute op directly; implementation labels are not part of the IR contract.
void AssertFrontendComputeOp(::spacemit::framework::SpineGraph & graph, const std::string & compute_op_name) {
    ::spacemit::operators::SpineMlirBuilder builder({ "0xA064", 1 });
    auto                                    module = builder.BuildModule(graph, nullptr, "main");
    ASSERT_TRUE(builder.ok()) << builder.error();
    ASSERT_TRUE(module);

    size_t compute_op_count = 0;
    module.walk([&](mlir::Operation * op) {
        const auto op_name = op->getName().getStringRef();
        if (op_name == compute_op_name) {
            ++compute_op_count;
        }
        EXPECT_FALSE(op->hasAttr("spine_implementation")) << op_name.str();
    });
    EXPECT_EQ(compute_op_count, 1u);
}

// Run `graph` through the MLIR path and the default path and assert:
//   (1) the MLIR partition collapses the graph into one SpineMlir region,
//   (2) both outputs are finite (NaN/Inf means the fp16 bug is present),
//   (3) the two outputs agree element-wise within `tolerance`.
void RunDifferential(
    ::spacemit::framework::SpineGraph &                                                           graph,
    const ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & inputs,
    ::spacemit::framework::SpineGraphExecutor::InitializerStorageHandle                           storage,
    DLDataType                                                                                    dtype,
    double                                                                                        tolerance) {
    DifferentialOutputs outputs;
    RunBoth(graph, inputs, storage, dtype, outputs);
    for (size_t i = 0; i < outputs.mlir.size(); ++i) {
        EXPECT_NEAR(outputs.mlir[i], outputs.native[i], tolerance) << "index " << i;
    }
}

// Build a Conv + ReLU graph: input (NCHW f32) -> Conv (OIHW + bias, pad=1,
// stride=1) -> ReLU -> output (NCHW f32).
std::unique_ptr<::spacemit::framework::SpineGraph> BuildConvReluGraph(const std::string & name) {
    SpineGraphTestBuilder builder(name);
    builder.AddInput("x", kInputShape, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("w", kWeightShape, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("b", kBiasShape, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c", kOutputShape, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("out", kOutputShape, ::spacemit::core::dtype::kFloat32);

    auto & conv = builder.AddNode("N0", "Conv", { "x", "w", "b" }, { "c" });
    conv.AddAttribute("strides", std::vector<int>{ 1, 1 });
    conv.AddAttribute("pads", std::vector<int>{ 1, 1, 1, 1 });
    conv.AddAttribute("dilations", std::vector<int>{ 1, 1 });

    builder.AddNode("N1", "Relu", { "c" }, { "out" });
    return builder.Build();
}

struct ConvReluFixture {
    ConvReluFixture() {
        storage = std::make_shared<::spacemit::framework::SpineGraphExecutor::InitializerStorage>();

        x.resize(kInputNumel);
        for (int64_t i = 0; i < kInputNumel; ++i) {
            x[i] = static_cast<float>(i % 7) - 3.0f;  // small values, easy to debug
        }

        // Weights: small integers, distinct per filter so we can spot which
        // filter went wrong if the diff fails.
        std::vector<float> weights(kCOut * kCIn * kK * kK);
        for (int64_t i = 0; i < static_cast<int64_t>(weights.size()); ++i) {
            weights[i] = static_cast<float>(i % 5) - 2.0f;
        }
        std::vector<float> bias(kCOut, 0.5f);

        Add("w", kWeightShape, ::spacemit::core::dtype::kFloat32, weights);
        Add("b", kBiasShape, ::spacemit::core::dtype::kFloat32, bias);
    }

    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> Inputs() {
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
        inputs.emplace("x", ::spacemit::framework::OnnxTensorData(
                                ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, kInputShape),
                                const_cast<float *>(x.data())));
        return inputs;
    }

    void Add(const std::string & name, const SpineDims & shape, DLDataType dtype, const std::vector<float> & values) {
        buffers_.emplace_back();
        auto & bytes = buffers_.back();
        for (float v : values) {
            const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
            bytes.insert(bytes.end(), p, p + sizeof(v));
        }
        AddInitializer(*storage, name, dtype, shape, bytes.data());
    }

    std::shared_ptr<::spacemit::framework::SpineGraphExecutor::InitializerStorage> storage;
    std::vector<float>                                                             x;

  private:
    std::vector<std::vector<uint8_t>> buffers_;
};

TEST(MlirE2ETest, ConvReluMatchesDefault) {
    auto graph = BuildConvReluGraph("mlir_e2e_conv_relu");
    ASSERT_NE(graph, nullptr);
    AssertFrontendComputeOp(*graph, "linalg.conv_2d_nhwc_fhwc");

    ConvReluFixture fixture;

    auto mlir_graph = std::make_unique<::spacemit::framework::SpineGraph>(*graph);
    PartitionMlir(*mlir_graph);
    auto mlir_nodes = mlir_graph->GetSpineNodes();
    ASSERT_EQ(mlir_nodes.size(), 1u);
    ASSERT_EQ(mlir_nodes[0]->OpType(), "SpineMlir");
    const auto mlir_out =
        RunExecutor(*mlir_graph, fixture.Inputs(), fixture.storage, ::spacemit::core::dtype::kFloat32);

    auto def_graph = std::make_unique<::spacemit::framework::SpineGraph>(*graph);
    PartitionDefault(*def_graph);
    const auto def_out = RunExecutor(*def_graph, fixture.Inputs(), fixture.storage, ::spacemit::core::dtype::kFloat32);

    ASSERT_EQ(mlir_out.size(), def_out.size());
    ASSERT_EQ(mlir_out.size(), static_cast<size_t>(kOutputNumel));
    EXPECT_TRUE(IsFiniteBuffer(mlir_out, "mlir_out"));
    EXPECT_TRUE(IsFiniteBuffer(def_out, "def_out"));
    for (size_t i = 0; i < mlir_out.size(); ++i) {
        EXPECT_NEAR(mlir_out[i], def_out[i], 1e-4f) << "index " << i;
    }
}

TEST(MlirE2ETest, F16DepthwiseConvMatchesDefault) {
    const SpineDims       input_shape{ 1, 5, 5, 8 };
    const SpineDims       weight_shape{ 8, 1, 3, 3 };
    const SpineDims       bias_shape{ 8 };
    const SpineDims       output_shape{ 1, 5, 5, 8 };
    SpineGraphTestBuilder builder("mlir_e2e_depthwise_conv_f16");
    builder.AddInput("x", input_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddInitializer("w", weight_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddInitializer("b", bias_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddOutput("out", output_shape, ::spacemit::core::dtype::kFloat16);
    auto & conv = builder.AddNode("N0", "Conv", { "x", "w", "b" }, { "out" });
    conv.AddAttribute("group", 8);
    conv.AddAttribute("strides", std::vector<int>{ 1, 1 });
    conv.AddAttribute("pads", std::vector<int>{ 1, 1, 1, 1 });
    conv.AddAttribute("dilations", std::vector<int>{ 1, 1 });
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    AssertFrontendComputeOp(*graph, "linalg.depthwise_conv_2d_nhwc_hwc");

    std::vector<_spe_fp16_> x(1 * 5 * 5 * 8);
    std::vector<_spe_fp16_> weights(8 * 3 * 3);
    std::vector<_spe_fp16_> bias(8);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 11) - 5) / 16.0f);
    }
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 7) - 3) / 32.0f);
    }
    for (size_t i = 0; i < bias.size(); ++i) {
        bias[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 5) - 2) / 64.0f);
    }
    auto storage = std::make_shared<::spacemit::framework::SpineGraphExecutor::InitializerStorage>();
    AddInitializer(*storage, "w", ::spacemit::core::dtype::kFloat16, weight_shape, weights.data());
    AddInitializer(*storage, "b", ::spacemit::core::dtype::kFloat16, bias_shape, bias.data());
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
    inputs.emplace(
        "x", ::spacemit::framework::OnnxTensorData(
                 ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, input_shape), x.data()));
    RunDifferential(*graph, inputs, storage, ::spacemit::core::dtype::kFloat16, 0.01);
}

TEST(MlirE2ETest, F16ResNeXtGroup32ConvMatchesDefault) {
    const SpineDims       input_shape{ 1, 5, 5, 64 };
    const SpineDims       weight_shape{ 64, 2, 3, 3 };
    const SpineDims       bias_shape{ 64 };
    const SpineDims       output_shape{ 1, 5, 5, 64 };
    SpineGraphTestBuilder builder("mlir_e2e_resnext_group32_conv_f16");
    builder.AddInput("x", input_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddInitializer("w", weight_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddInitializer("b", bias_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddOutput("out", output_shape, ::spacemit::core::dtype::kFloat16);
    auto & conv = builder.AddNode("N0", "Conv", { "x", "w", "b" }, { "out" });
    conv.AddAttribute("group", 32);
    conv.AddAttribute("strides", std::vector<int>{ 1, 1 });
    conv.AddAttribute("pads", std::vector<int>{ 1, 1, 1, 1 });
    conv.AddAttribute("dilations", std::vector<int>{ 1, 1 });
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    AssertFrontendComputeOp(*graph, "linalg.depthwise_conv_3d_ncdhw_cdhw");

    std::vector<_spe_fp16_> x(1 * 5 * 5 * 64);
    std::vector<_spe_fp16_> weights(64 * 2 * 3 * 3);
    std::vector<_spe_fp16_> bias(64);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 11) - 5) / 16.0f);
    }
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 7) - 3) / 32.0f);
    }
    for (size_t i = 0; i < bias.size(); ++i) {
        bias[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 5) - 2) / 64.0f);
    }
    auto storage = std::make_shared<::spacemit::framework::SpineGraphExecutor::InitializerStorage>();
    AddInitializer(*storage, "w", ::spacemit::core::dtype::kFloat16, weight_shape, weights.data());
    AddInitializer(*storage, "b", ::spacemit::core::dtype::kFloat16, bias_shape, bias.data());
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
    inputs.emplace(
        "x", ::spacemit::framework::OnnxTensorData(
                 ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, input_shape), x.data()));
    RunDifferential(*graph, inputs, storage, ::spacemit::core::dtype::kFloat16, 0.01);
}

// The depthwise-3D group-conv representation uses OC, rather than the ONNX
// group count or IC, as its depthwise channel dimension. Keep OC != IC here
// so that collapsing those three quantities cannot accidentally pass.
TEST(MlirE2ETest, F16GroupConvOutputChannelsDifferFromInputMatchesDefault) {
    const SpineDims       input_shape{ 1, 4, 4, 4 };
    const SpineDims       weight_shape{ 6, 2, 3, 3 };
    const SpineDims       bias_shape{ 6 };
    const SpineDims       output_shape{ 1, 4, 4, 6 };
    SpineGraphTestBuilder builder("mlir_e2e_group_conv_distinct_oc_f16");
    builder.AddInput("x", input_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddInitializer("w", weight_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddInitializer("b", bias_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddOutput("out", output_shape, ::spacemit::core::dtype::kFloat16);
    auto & conv = builder.AddNode("N0", "Conv", { "x", "w", "b" }, { "out" });
    conv.AddAttribute("group", 2);
    conv.AddAttribute("strides", std::vector<int>{ 1, 1 });
    conv.AddAttribute("pads", std::vector<int>{ 1, 1, 1, 1 });
    conv.AddAttribute("dilations", std::vector<int>{ 1, 1 });
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    AssertFrontendComputeOp(*graph, "linalg.depthwise_conv_3d_ncdhw_cdhw");

    std::vector<_spe_fp16_> x(1 * 4 * 4 * 4);
    std::vector<_spe_fp16_> weights(6 * 2 * 3 * 3);
    std::vector<_spe_fp16_> bias(6);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 13) - 6) / 16.0f);
    }
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 9) - 4) / 32.0f);
    }
    for (size_t i = 0; i < bias.size(); ++i) {
        bias[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i) - 3) / 64.0f);
    }
    auto storage = std::make_shared<::spacemit::framework::SpineGraphExecutor::InitializerStorage>();
    AddInitializer(*storage, "w", ::spacemit::core::dtype::kFloat16, weight_shape, weights.data());
    AddInitializer(*storage, "b", ::spacemit::core::dtype::kFloat16, bias_shape, bias.data());
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
    inputs.emplace(
        "x", ::spacemit::framework::OnnxTensorData(
                 ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, input_shape), x.data()));
    RunDifferential(*graph, inputs, storage, ::spacemit::core::dtype::kFloat16, 0.01);
}

TEST(MlirE2ETest, F16PointwiseDirectConvMatchesDefault) {
    const SpineDims       input_shape{ 1, 4, 4, 16 };
    const SpineDims       weight_shape{ 16, 16, 1, 1 };
    const SpineDims       bias_shape{ 16 };
    const SpineDims       output_shape{ 1, 4, 4, 16 };
    SpineGraphTestBuilder builder("mlir_e2e_pointwise_direct_f16");
    builder.AddInput("x", input_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddInitializer("w", weight_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddInitializer("b", bias_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddOutput("out", output_shape, ::spacemit::core::dtype::kFloat16);
    auto & conv = builder.AddNode("N0", "Conv", { "x", "w", "b" }, { "out" });
    conv.AddAttribute("strides", std::vector<int>{ 1, 1 });
    conv.AddAttribute("pads", std::vector<int>{ 0, 0, 0, 0 });
    conv.AddAttribute("dilations", std::vector<int>{ 1, 1 });
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    AssertFrontendComputeOp(*graph, "linalg.conv_2d_nhwc_fhwc");

    std::vector<_spe_fp16_> x(1 * 4 * 4 * 16);
    std::vector<_spe_fp16_> weights(16 * 16);
    std::vector<_spe_fp16_> bias(16);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 9) - 4) / 16.0f);
    }
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 7) - 3) / 32.0f);
    }
    for (size_t i = 0; i < bias.size(); ++i) {
        bias[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 5) - 2) / 64.0f);
    }
    auto storage = std::make_shared<::spacemit::framework::SpineGraphExecutor::InitializerStorage>();
    AddInitializer(*storage, "w", ::spacemit::core::dtype::kFloat16, weight_shape, weights.data());
    AddInitializer(*storage, "b", ::spacemit::core::dtype::kFloat16, bias_shape, bias.data());
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
    inputs.emplace(
        "x", ::spacemit::framework::OnnxTensorData(
                 ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, input_shape), x.data()));
    RunDifferential(*graph, inputs, storage, ::spacemit::core::dtype::kFloat16, 0.01);
}

// Conv with the ReLU fused onto the Conv node itself (no standalone Relu op).
// This mirrors ORT's Conv+Relu fusion shape: after fusion, the standalone
// Relu disappears and the Conv node carries `activation = "Relu"`. The MLIR
// lowering must read that attribute and emit the fused activation in MLIR;
// silently dropping it is the exact root cause of the ResNet50 fp16 NaN bug
// (Conv+Clip in the stem, no activation emitted, fp16 accumulator overflows
// to Inf, NaN propagates through 17 layers).
//
// Negative-biased input is deliberate: without ReLU, the Conv output has
// negative values at some indices; with ReLU, it's clamped to >= 0. A
// missing activation shows up as a clear element-wise diff vs DefaultImpl
// (MLIR negative vs DefaultImpl zero), so the test fails loudly without
// needing to trigger fp16 overflow.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildConvFusedReluGraph(const std::string & name, DLDataType dtype) {
    SpineGraphTestBuilder builder(name);
    builder.AddInput("x", kInputShape, dtype);
    builder.AddInitializer("w", kWeightShape, dtype);
    builder.AddInitializer("b", kBiasShape, dtype);
    builder.AddOutput("out", kOutputShape, dtype);

    auto & conv = builder.AddNode("N0", "Conv", { "x", "w", "b" }, { "out" });
    conv.AddAttribute("strides", std::vector<int>{ 1, 1 });
    conv.AddAttribute("pads", std::vector<int>{ 1, 1, 1, 1 });
    conv.AddAttribute("dilations", std::vector<int>{ 1, 1 });
    conv.AddAttribute("activation", std::string{ "Relu" });
    return builder.Build();
}

// Build inputs + initializers for the fused-Conv test. Negative-biased
// input + negative-biased weights so the raw conv output has both signs,
// making a missing ReLU visible element-wise. Small integer magnitudes
// keep the fp16 accumulator well below overflow (the test catches missing
// activation via sign diff, not via overflow).
struct ConvFusedReluFixture {
    explicit ConvFusedReluFixture(DLDataType dtype) : dtype_(dtype) {
        storage = std::make_shared<::spacemit::framework::SpineGraphExecutor::InitializerStorage>();

        x.resize(kInputNumel);
        for (int64_t i = 0; i < kInputNumel; ++i) {
            x[i] = static_cast<float>(i % 7) - 3.0f;
        }
        if (dtype_ == ::spacemit::core::dtype::kFloat16) {
            f16_x.reserve(x.size());
            for (float v : x) {
                f16_x.push_back(_spe_fp16_(v));
            }
        }

        std::vector<float> weights(kCOut * kCIn * kK * kK);
        for (int64_t i = 0; i < static_cast<int64_t>(weights.size()); ++i) {
            weights[i] = static_cast<float>(i % 5) - 2.0f;
        }
        std::vector<float> bias(kCOut, 0.5f);

        Add("w", kWeightShape, dtype_, weights);
        Add("b", kBiasShape, dtype_, bias);
    }

    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> Inputs() {
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
        if (dtype_ == ::spacemit::core::dtype::kFloat16) {
            inputs.emplace("x", ::spacemit::framework::OnnxTensorData(
                                    ::spacemit::framework::OnnxTensorInfo(dtype_, kInputShape), f16_x.data()));
        } else {
            inputs.emplace(
                "x", ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype_, kInputShape),
                                                           const_cast<float *>(x.data())));
        }
        return inputs;
    }

  private:
    void Add(const std::string & name, const SpineDims & shape, DLDataType dtype, const std::vector<float> & values) {
        buffers_.emplace_back();
        auto & bytes = buffers_.back();
        for (float v : values) {
            if (dtype == ::spacemit::core::dtype::kFloat16) {
                const _spe_fp16_ h(v);
                const uint8_t *  p = reinterpret_cast<const uint8_t *>(&h);
                bytes.insert(bytes.end(), p, p + sizeof(h));
            } else {
                const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
                bytes.insert(bytes.end(), p, p + sizeof(v));
            }
        }
        AddInitializer(*storage, name, dtype, shape, bytes.data());
    }

  public:
    DLDataType                                                                     dtype_;
    std::shared_ptr<::spacemit::framework::SpineGraphExecutor::InitializerStorage> storage;
    std::vector<float>                                                             x;
    std::vector<_spe_fp16_>                                                        f16_x;

  private:
    std::vector<std::vector<uint8_t>> buffers_;
};

// Fused Conv+Relu (Conv with `activation` attr, no standalone Relu) through
// the MLIR backend, compared against DefaultImpl running the semantically
// equivalent unfused graph (Conv -> Relu). DefaultImpl's Conv operator
// doesn't read the `activation` attribute (it's an EP-level concern handled
// by MLIR lowering), so the reference graph must carry a standalone Relu
// node — comparing MLIR-fused against DefaultImpl-on-the-fused-graph would
// mismatch negatives-vs-zero everywhere. Comparing against DefaultImpl
// (instead of MLIR-unfused) makes this a real correctness test: both sides
// must agree with the mathematical Conv+ReLU, not merely be self-consistent
// under the same (possibly buggy) backend.
void RunConvFusedVsDefault(DLDataType dtype, double tolerance) {
    // DefaultImpl reference: unfused Conv -> 'c' -> Relu -> 'out'
    SpineGraphTestBuilder ref_builder("mlir_e2e_conv_relu_unfused");
    ref_builder.AddInput("x", kInputShape, dtype);
    ref_builder.AddInitializer("w", kWeightShape, dtype);
    ref_builder.AddInitializer("b", kBiasShape, dtype);
    ref_builder.AddTensor("c", kOutputShape, dtype);
    ref_builder.AddOutput("out", kOutputShape, dtype);
    auto & ref_conv = ref_builder.AddNode("N0", "Conv", { "x", "w", "b" }, { "c" });
    ref_conv.AddAttribute("strides", std::vector<int>{ 1, 1 });
    ref_conv.AddAttribute("pads", std::vector<int>{ 1, 1, 1, 1 });
    ref_conv.AddAttribute("dilations", std::vector<int>{ 1, 1 });
    ref_builder.AddNode("N1", "Relu", { "c" }, { "out" });
    auto ref_graph = ref_builder.Build();
    ASSERT_NE(ref_graph, nullptr);

    // Fused test: Conv with activation=Relu, output directly to 'out'
    auto fused_graph = BuildConvFusedReluGraph("mlir_e2e_conv_fused_relu", dtype);
    ASSERT_NE(fused_graph, nullptr);

    ConvFusedReluFixture fixture(dtype);

    auto def_graph = std::make_unique<::spacemit::framework::SpineGraph>(*ref_graph);
    PartitionDefault(*def_graph);
    const auto ref_out = RunExecutor(*def_graph, fixture.Inputs(), fixture.storage, dtype);

    auto fused_mlir_graph = std::make_unique<::spacemit::framework::SpineGraph>(*fused_graph);
    PartitionMlir(*fused_mlir_graph);
    auto fused_nodes = fused_mlir_graph->GetSpineNodes();
    ASSERT_EQ(fused_nodes.size(), 1u);
    ASSERT_EQ(fused_nodes[0]->OpType(), "SpineMlir");
    const auto fused_out = RunExecutor(*fused_mlir_graph, fixture.Inputs(), fixture.storage, dtype);

    ASSERT_EQ(ref_out.size(), fused_out.size());
    EXPECT_TRUE(IsFiniteBuffer(ref_out, "ref_out"));
    EXPECT_TRUE(IsFiniteBuffer(fused_out, "fused_out"));
    for (size_t i = 0; i < ref_out.size(); ++i) {
        EXPECT_NEAR(fused_out[i], ref_out[i], tolerance) << "index " << i;
    }
}

TEST(MlirE2ETest, ConvFusedReluFp32MatchesDefault) {
    RunConvFusedVsDefault(::spacemit::core::dtype::kFloat32, 1e-4);
}

// fp16 version of the fused Conv+Relu vs DefaultImpl test. Same unfused
// Conv+Relu DefaultImpl reference as fp32. The `ref` pipeline
// (SPACEMIT_EP_MLIR_PIPELINE=ref) is required — the `base` pipeline's
// `spine_parallel_dispatch_1d` path is broken on the current spine-mlir
// submodule pin (memory: spine-mlir-root-cause-d-scfforall) and crashes
// mlir-translate on fp16 fused activation.
TEST(MlirE2ETest, ConvFusedReluFp16MatchesDefault) {
    RunConvFusedVsDefault(::spacemit::core::dtype::kFloat16, 5e-2);
}

// ---------------------------------------------------------------------------
// ResNet basic-block stack tests (fp32 + fp16), modeled after
// tile_compiler_e2e_test.cc's F32ResNetBlock / F16ResNetBlock. SpMlirBackend
// supports every op used here (Conv, Relu, Add), so the MLIR partition
// collapses the whole graph into one SpineMlir region. Channel == height ==
// width keeps the runtime NHWC layout and the importer's NCHW
// interpretation of the same shape consistent.
// ---------------------------------------------------------------------------

constexpr int64_t kRnC = 8;
const SpineDims   kRnSpatial{ 1, kRnC, kRnC, kRnC };   // [N, H, W, C]
const SpineDims   kRnWeightShape{ kRnC, kRnC, 1, 1 };  // [OC, IC, kH, kW] (1x1 conv)
const SpineDims   kRnChannelShape{ kRnC };             // conv bias
const int64_t     kRnInputNumel = kRnC * kRnC * kRnC;

// Three stacked ResNet basic blocks (Conv -> ReLU -> Conv -> Add(skip) ->
// ReLU). No Sigmoid/Tanh tail: SpineMlirBackend does not list those in its
// supported ops, and including them would split the MLIR region.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetGraph(const std::string & name, DLDataType dtype) {
    SpineGraphTestBuilder builder(name);
    builder.AddInput("x", kRnSpatial, dtype);

    for (const char * w : { "w1a", "w1b", "w2a", "w2b", "w3a", "w3b" }) {
        builder.AddInitializer(w, kRnWeightShape, dtype);
    }
    for (const char * b : { "b1a", "b1b", "b2a", "b2b", "b3a", "b3b" }) {
        builder.AddInitializer(b, kRnChannelShape, dtype);
    }

    auto add_conv = [&](const std::string & node, const std::string & input, const std::string & wname,
                        const std::string & out) {
        builder.AddTensor(out, kRnSpatial, dtype);
        auto & n = builder.AddNode(node, "Conv", { input, wname, "b" + wname.substr(1) }, { out });
        n.AddAttribute("strides", std::vector<int>{ 1, 1 });
        n.AddAttribute("pads", std::vector<int>{ 0, 0, 0, 0 });
        return out;
    };

    auto add_unary = [&](const std::string & node, const std::string & op, const std::string & input,
                         const std::string & out) {
        builder.AddTensor(out, kRnSpatial, dtype);
        builder.AddNode(node, op, { input }, { out });
        return out;
    };

    // Block 1.
    const std::string c1a = add_conv("N0", "x", "w1a", "c1a");
    const std::string r1a = add_unary("N1", "Relu", c1a, "r1a");
    const std::string c1b = add_conv("N2", r1a, "w1b", "c1b");
    builder.AddTensor("s1", kRnSpatial, dtype);
    builder.AddNode("N3", "Add", { c1b, "x" }, { "s1" });
    const std::string o1 = add_unary("N4", "Relu", "s1", "o1");

    // Block 2.
    const std::string c2a = add_conv("N5", o1, "w2a", "c2a");
    const std::string r2a = add_unary("N6", "Relu", c2a, "r2a");
    const std::string c2b = add_conv("N7", r2a, "w2b", "c2b");
    builder.AddTensor("s2", kRnSpatial, dtype);
    builder.AddNode("N8", "Add", { c2b, o1 }, { "s2" });
    const std::string o2 = add_unary("N9", "Relu", "s2", "o2");

    // Block 3.
    const std::string c3a = add_conv("N10", o2, "w3a", "c3a");
    const std::string r3a = add_unary("N11", "Relu", c3a, "r3a");
    const std::string c3b = add_conv("N12", r3a, "w3b", "c3b");
    builder.AddTensor("s3", kRnSpatial, dtype);
    builder.AddNode("N13", "Add", { c3b, o2 }, { "s3" });
    add_unary("N14", "Relu", "s3", "out");
    builder.AddOutput("out", kRnSpatial, dtype);
    return builder.Build();
}

// Holds the graph input and all initializer data for one ResNet run. The
// storage points into the member buffers, so the fixture must outlive
// every executor.
struct ResNetFixture {
    explicit ResNetFixture(DLDataType dtype) : dtype_(dtype) {
        storage = std::make_shared<::spacemit::framework::SpineGraphExecutor::InitializerStorage>();

        x.resize(kRnInputNumel);
        for (int64_t i = 0; i < kRnInputNumel; ++i) {
            x[i] = static_cast<float>(i % 5);  // small integers, finite under any dtype
        }
        if (dtype_ == ::spacemit::core::dtype::kFloat16) {
            f16_x.reserve(x.size());
            for (float v : x) {
                f16_x.push_back(_spe_fp16_(v));
            }
        }

        // Weights: small integers in {-2..2} so the f16 accumulator stays
        // well within range (no overflow-driven NaN).
        std::vector<float> weights(kRnC * kRnC);
        for (int64_t i = 0; i < kRnC * kRnC; ++i) {
            weights[i] = static_cast<float>(i % 5) - 2.0f;
        }
        std::vector<float> bias(kRnC, 0.0f);

        for (const char * w : { "w1a", "w1b", "w2a", "w2b", "w3a", "w3b" }) {
            Add(w, kRnWeightShape, dtype_, weights);
        }
        for (const char * b : { "b1a", "b1b", "b2a", "b2b", "b3a", "b3b" }) {
            Add(b, kRnChannelShape, dtype_, bias);
        }
    }

    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> Inputs() {
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
        if (dtype_ == ::spacemit::core::dtype::kFloat16) {
            inputs.emplace("x", ::spacemit::framework::OnnxTensorData(
                                    ::spacemit::framework::OnnxTensorInfo(dtype_, kRnSpatial), f16_x.data()));
        } else {
            inputs.emplace(
                "x", ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype_, kRnSpatial),
                                                           const_cast<float *>(x.data())));
        }
        return inputs;
    }

  private:
    // Serialize `values` (float) into the target dtype and register it as
    // an initializer, keeping the bytes alive in `buffers_`.
    void Add(const std::string & name, const SpineDims & shape, DLDataType dtype, const std::vector<float> & values) {
        buffers_.emplace_back();
        auto & bytes = buffers_.back();
        for (float v : values) {
            if (dtype == ::spacemit::core::dtype::kFloat16) {
                const _spe_fp16_ h(v);
                const uint8_t *  p = reinterpret_cast<const uint8_t *>(&h);
                bytes.insert(bytes.end(), p, p + sizeof(h));
            } else {  // f32
                const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
                bytes.insert(bytes.end(), p, p + sizeof(v));
            }
        }
        AddInitializer(*storage, name, dtype, shape, bytes.data());
    }

  public:
    DLDataType                                                                     dtype_;
    std::shared_ptr<::spacemit::framework::SpineGraphExecutor::InitializerStorage> storage;
    std::vector<float>                                                             x;
    std::vector<_spe_fp16_>                                                        f16_x;

  private:
    std::vector<std::vector<uint8_t>> buffers_;
};

// A tiny two-op smoke test: out = Relu(Add(x, y)). Same shape as the
// AddReluFusion smoke test in tile_compiler_e2e_test.cc, but partitioned
// through SpineMlirBackend instead of TileCompilerBackend.
TEST(MlirE2ETest, AddReluFusion) {
    const SpineDims shape{ 2, 32 };

    SpineGraphTestBuilder builder("mlir_e2e_add_relu");
    builder.AddInput("x", shape, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("y", shape, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("t0", shape, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("out", shape, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("N0", "Add", { "x", "y" }, { "t0" });
    builder.AddNode("N1", "Relu", { "t0" }, { "out" });

    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    PartitionMlir(*graph);
    auto nodes = graph->GetSpineNodes();
    ASSERT_EQ(nodes.size(), 1u);
    ASSERT_EQ(nodes[0]->OpType(), "SpineMlir");

    const int64_t      numel = 2 * 32;
    std::vector<float> x(numel), y(numel), reference(numel);
    for (int64_t i = 0; i < numel; ++i) {
        x[i]         = static_cast<float>(i % 7) - 3.0f;
        y[i]         = static_cast<float>(i % 5) + 1.0f;
        reference[i] = std::max(0.0f, x[i] + y[i]);
    }

    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
    inputs.emplace("x", ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, shape), x.data()));
    inputs.emplace("y", ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, shape), y.data()));

    const auto out = RunExecutor(*graph, inputs, nullptr, ::spacemit::core::dtype::kFloat32);
    EXPECT_TRUE(IsFiniteBuffer(out, "out"));
    for (int64_t i = 0; i < numel; ++i) {
        EXPECT_NEAR(out[i], reference[i], 1e-5f) << "index " << i;
    }
}

TEST(MlirE2ETest, F32ResNetBlock) {
    auto          graph = BuildResNetGraph("mlir_e2e_resnet_f32", ::spacemit::core::dtype::kFloat32);
    ResNetFixture fixture(::spacemit::core::dtype::kFloat32);
    RunDifferential(*graph, fixture.Inputs(), fixture.storage, ::spacemit::core::dtype::kFloat32, 1e-4);
}

TEST(MlirE2ETest, F16ResNetBlock) {
    auto          graph = BuildResNetGraph("mlir_e2e_resnet_f16", ::spacemit::core::dtype::kFloat16);
    ResNetFixture fixture(::spacemit::core::dtype::kFloat16);
    RunDifferential(*graph, fixture.Inputs(), fixture.storage, ::spacemit::core::dtype::kFloat16, 5e-2);
}

// Scaling each value before a 56x56 FP32 reduction accumulates rounding error.
// Native GlobalAveragePool sums first and applies the reciprocal once.
TEST(MlirE2ETest, F16GlobalAveragePoolScalesAfterReduction) {
    const SpineDims       input_shape{ 1, 56, 56, 1 };
    const SpineDims       output_shape{ 1, 1, 1, 1 };
    SpineGraphTestBuilder builder("mlir_e2e_global_average_pool_f16");
    builder.AddInput("x", input_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddOutput("out", output_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddNode("N0", "GlobalAveragePool", { "x" }, { "out" });
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    const std::vector<float> pattern{ 0.001f, 1.0f, 4.0f };
    std::vector<_spe_fp16_>  x(56 * 56);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = _spe_fp16_(pattern[i % pattern.size()]);
    }
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
    inputs.emplace(
        "x", ::spacemit::framework::OnnxTensorData(
                 ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, input_shape), x.data()));

    DifferentialOutputs outputs;
    RunBoth(*graph, inputs, nullptr, ::spacemit::core::dtype::kFloat16, outputs);
    ASSERT_EQ(outputs.native.size(), 1u);
    EXPECT_EQ(outputs.native[0], 1.666015625f);
    EXPECT_EQ(outputs.mlir[0], outputs.native[0]);
}

// ViT uses a rank-3 activation with a shared rank-2 weight. The same weight
// must apply to every batch without changing output shape or numeric values.
TEST(MlirE2ETest, F16MatMulRank3ByRank2) {
    const SpineDims       a_shape{ 8, 2, 16 };
    const SpineDims       b_shape{ 16, 32 };
    const SpineDims       output_shape{ 8, 2, 32 };
    SpineGraphTestBuilder builder("mlir_e2e_matmul_rank3_rank2_f16");
    builder.AddInput("a", a_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddInitializer("b", b_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddOutput("out", output_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddNode("N0", "MatMul", { "a", "b" }, { "out" });
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    AssertFrontendComputeOp(*graph, "linalg.generic");

    std::vector<_spe_fp16_> a(8 * 2 * 16), b(16 * 32);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f);
    }
    for (size_t i = 0; i < b.size(); ++i) {
        b[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 5) - 2) * 0.125f);
    }
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
    inputs.emplace("a",
                   ::spacemit::framework::OnnxTensorData(
                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, a_shape), a.data()));
    auto storage = std::make_shared<::spacemit::framework::SpineGraphExecutor::InitializerStorage>();
    AddInitializer(*storage, "b", ::spacemit::core::dtype::kFloat16, b_shape, b.data());
    auto mlir_graph = std::make_unique<::spacemit::framework::SpineGraph>(*graph);
    PartitionMlir(*mlir_graph);
    auto nodes = mlir_graph->GetSpineNodes();
    ASSERT_EQ(nodes.size(), 1u);
    ASSERT_EQ(nodes[0]->OpType(), "SpineMlir");
    const auto out = RunExecutor(*mlir_graph, inputs, storage, ::spacemit::core::dtype::kFloat16);
    ASSERT_EQ(out.size(), 8u * 2 * 32);
    ASSERT_TRUE(IsFiniteBuffer(out, "out"));
    for (size_t batch = 0; batch < 8; ++batch) {
        for (size_t row = 0; row < 2; ++row) {
            for (size_t col = 0; col < 32; ++col) {
                float expected = 0.0f;
                for (size_t k = 0; k < 16; ++k) {
                    expected += static_cast<float>(a[(batch * 2 + row) * 16 + k]) * static_cast<float>(b[k * 32 + col]);
                }
                const size_t index = (batch * 2 + row) * 32 + col;
                EXPECT_NEAR(out[index], expected, 0.01f) << "index " << index;
            }
        }
    }
}

void RunF16Rank2MatMulDifferential(int64_t m, bool constant_b, const std::string & graph_name) {
    constexpr int64_t     k = 16;
    constexpr int64_t     n = 16;
    const SpineDims       a_shape{ m, k };
    const SpineDims       b_shape{ k, n };
    const SpineDims       output_shape{ m, n };
    SpineGraphTestBuilder builder(graph_name);
    builder.AddInput("a", a_shape, ::spacemit::core::dtype::kFloat16);
    if (constant_b) {
        builder.AddInitializer("b", b_shape, ::spacemit::core::dtype::kFloat16);
    } else {
        builder.AddInput("b", b_shape, ::spacemit::core::dtype::kFloat16);
    }
    builder.AddOutput("out", output_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddNode("N0", "MatMul", { "a", "b" }, { "out" });
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    AssertFrontendComputeOp(*graph, "linalg.matmul");

    std::vector<_spe_fp16_> a(m * k), b(k * n);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 9) - 4) / 16.0f);
    }
    for (size_t i = 0; i < b.size(); ++i) {
        b[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 7) - 3) / 32.0f);
    }
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
    inputs.emplace("a",
                   ::spacemit::framework::OnnxTensorData(
                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, a_shape), a.data()));
    std::shared_ptr<::spacemit::framework::SpineGraphExecutor::InitializerStorage> storage;
    if (constant_b) {
        storage = std::make_shared<::spacemit::framework::SpineGraphExecutor::InitializerStorage>();
        AddInitializer(*storage, "b", ::spacemit::core::dtype::kFloat16, b_shape, b.data());
    } else {
        inputs.emplace(
            "b", ::spacemit::framework::OnnxTensorData(
                     ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, b_shape), b.data()));
    }
    RunDifferential(*graph, inputs, storage, ::spacemit::core::dtype::kFloat16, 0.01);
}

TEST(MlirE2ETest, F16MatMulConstantMatchesDefault) {
    RunF16Rank2MatMulDifferential(4, true, "mlir_e2e_matmul_constant_f16");
}

TEST(MlirE2ETest, F16MatMulOnlineMatchesDefault) {
    RunF16Rank2MatMulDifferential(4, false, "mlir_e2e_matmul_online_f16");
}

TEST(MlirE2ETest, F16MatMulMvMatchesDefault) {
    RunF16Rank2MatMulDifferential(1, true, "mlir_e2e_matmul_mv_f16");
}

TEST(MlirE2ETest, F16ConstantGemmMatchesDefault) {
    const SpineDims       a_shape{ 4, 8 };
    const SpineDims       b_shape{ 16, 8 };
    const SpineDims       bias_shape{ 16 };
    const SpineDims       output_shape{ 4, 16 };
    SpineGraphTestBuilder builder("mlir_e2e_gemm_constant_f16");
    builder.AddInput("a", a_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddInitializer("b", b_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddInitializer("bias", bias_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddOutput("out", output_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddNode("N0", "Gemm", { "a", "b", "bias" }, { "out" }).AddAttribute("transB", 1);
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    AssertFrontendComputeOp(*graph, "linalg.matmul");

    std::vector<_spe_fp16_> a(4 * 8), b(16 * 8), bias(16);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 9) - 4) / 16.0f);
    }
    for (size_t i = 0; i < b.size(); ++i) {
        b[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 7) - 3) / 32.0f);
    }
    for (size_t i = 0; i < bias.size(); ++i) {
        bias[i] = _spe_fp16_(static_cast<float>(static_cast<int>(i % 5) - 2) / 64.0f);
    }

    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
    inputs.emplace("a",
                   ::spacemit::framework::OnnxTensorData(
                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, a_shape), a.data()));
    auto storage = std::make_shared<::spacemit::framework::SpineGraphExecutor::InitializerStorage>();
    AddInitializer(*storage, "b", ::spacemit::core::dtype::kFloat16, b_shape, b.data());
    AddInitializer(*storage, "bias", ::spacemit::core::dtype::kFloat16, bias_shape, bias.data());
    RunDifferential(*graph, inputs, storage, ::spacemit::core::dtype::kFloat16, 0.01);
}

// Real EfficientNet-B0 values exercise both tails and the reciprocal estimate.
// FP16 parity is exact because this lowering intentionally mirrors the native
// range reduction and two reciprocal-refinement rounds. Both paths are also
// checked independently against the mathematical logistic function.
TEST(MlirE2ETest, F16SigmoidMatchesNativeAndLogisticReference) {
    const SpineDims       shape{ 1, 12 };
    SpineGraphTestBuilder builder("mlir_e2e_sigmoid_f16");
    builder.AddInput("x", shape, ::spacemit::core::dtype::kFloat16);
    builder.AddOutput("out", shape, ::spacemit::core::dtype::kFloat16);
    builder.AddNode("N0", "Sigmoid", { "x" }, { "out" });
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    std::vector<_spe_fp16_> x{ _spe_fp16_(4.35546875f),       _spe_fp16_(4.421875f),
                               _spe_fp16_(4.2421875f),        _spe_fp16_(-0.1854248046875f),
                               _spe_fp16_(-0.52001953125f),   _spe_fp16_(-1.66015625f),
                               _spe_fp16_(-2.728515625f),     _spe_fp16_(0.0701904296875f),
                               _spe_fp16_(-0.0882568359375f), _spe_fp16_(-5.91796875f),
                               _spe_fp16_(-6.97265625f),      _spe_fp16_(-6.46484375f) };
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
    inputs.emplace("x", ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, shape), x.data()));
    DifferentialOutputs outputs;
    RunBoth(*graph, inputs, nullptr, ::spacemit::core::dtype::kFloat16, outputs);
    ASSERT_EQ(outputs.mlir.size(), x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double reference = 1.0 / (1.0 + std::exp(-static_cast<double>(static_cast<float>(x[i]))));
        EXPECT_EQ(outputs.mlir[i], outputs.native[i]) << "parity index " << i;
        EXPECT_NEAR(outputs.mlir[i], reference, 0.005) << "MLIR reference index " << i;
        EXPECT_NEAR(outputs.native[i], reference, 0.005) << "native reference index " << i;
    }
}

void RunF16GeluAndCheck(const char * approximate, const std::string & graph_name) {
    const SpineDims       shape{ 1, 6 };
    SpineGraphTestBuilder builder(graph_name);
    builder.AddInput("x", shape, ::spacemit::core::dtype::kFloat16);
    builder.AddOutput("out", shape, ::spacemit::core::dtype::kFloat16);
    auto & gelu = builder.AddNode("N0", "Gelu", { "x" }, { "out" });
    if (approximate != nullptr) {
        gelu.AddAttribute("approximate", approximate);
    }
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    // Check the front-end IR so a return to erf cannot be hidden by a loose
    // runtime tolerance. The default follows the native QuickGELU mode.
    ::spacemit::operators::SpineMlirBuilder mlir_builder({ "0xA064", 1 });
    auto                                    module = mlir_builder.BuildModule(*graph, nullptr, "main");
    ASSERT_TRUE(mlir_builder.ok()) << mlir_builder.error();
    ASSERT_TRUE(module);
    size_t erf_count  = 0;
    size_t exp_count  = 0;
    size_t tanh_count = 0;
    module.walk([&](mlir::Operation * op) {
        const auto op_name = op->getName().getStringRef();
        erf_count += op_name == "math.erf";
        exp_count += op_name == "math.exp";
        tanh_count += op_name == "math.tanh";
    });
    if (approximate != nullptr && std::string(approximate) == "tanh") {
        EXPECT_EQ(erf_count, 0u);
        EXPECT_EQ(exp_count, 0u);
        EXPECT_EQ(tanh_count, 1u);
    } else {
        EXPECT_EQ(erf_count, 0u);
        EXPECT_EQ(exp_count, 1u);
        EXPECT_EQ(tanh_count, 0u);
    }

    std::vector<_spe_fp16_> x{ _spe_fp16_(-3.0f), _spe_fp16_(-1.25f),       _spe_fp16_(-0.1f),
                               _spe_fp16_(0.5f),  _spe_fp16_(2.216796875f), _spe_fp16_(3.0f) };
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
    inputs.emplace("x", ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, shape), x.data()));
    DifferentialOutputs outputs;
    RunBoth(*graph, inputs, nullptr, ::spacemit::core::dtype::kFloat16, outputs);
    ASSERT_EQ(outputs.mlir.size(), x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double value = static_cast<double>(static_cast<float>(x[i]));
        const double reference =
            approximate != nullptr && std::string(approximate) == "tanh" ?
                0.5 * value * (1.0 + std::tanh(0.7978845608028654 * (value + 0.044715 * value * value * value))) :
                value / (1.0 + std::exp(-1.702 * value));
        EXPECT_NEAR(outputs.mlir[i], reference, 0.005) << "MLIR reference index " << i;
        if (approximate == nullptr) {
            EXPECT_NEAR(outputs.mlir[i], outputs.native[i], 0.005) << "native parity index " << i;
        }
    }
}

TEST(MlirE2ETest, F16GeluDefaultMatchesNativeQuickGelu) {
    RunF16GeluAndCheck(nullptr, "mlir_e2e_gelu_default_f16");
}

TEST(MlirE2ETest, F16GeluTanhMatchesOnnxReference) {
    RunF16GeluAndCheck("tanh", "mlir_e2e_gelu_tanh_f16");
}

TEST(MlirLoweringValidationTest, RejectsUnsupportedGeluApproximation) {
    const SpineDims       shape{ 1, 1 };
    SpineGraphTestBuilder graph_builder("mlir_gelu_invalid_approximate");
    graph_builder.AddInput("x", shape, ::spacemit::core::dtype::kFloat16);
    graph_builder.AddOutput("out", shape, ::spacemit::core::dtype::kFloat16);
    graph_builder.AddNode("N0", "Gelu", { "x" }, { "out" }).AddAttribute("approximate", "quick");
    auto graph = graph_builder.Build();
    ASSERT_NE(graph, nullptr);

    ::spacemit::operators::SpineMlirBuilder mlir_builder({ "0xA064", 1 });
    auto                                    module = mlir_builder.BuildModule(*graph, nullptr, "main");
    EXPECT_FALSE(mlir_builder.ok());
    EXPECT_FALSE(module);
    EXPECT_NE(mlir_builder.error().find("unsupported approximate value 'quick'"), std::string::npos);
}

// Native FP16 HardSigmoid widens x and the FP16-rounded coefficients before
// multiplying and adding. Rounding the product to FP16 makes x=-2.5 become
// exactly zero, while the native result is one positive FP16 step.
TEST(MlirE2ETest, F16HardSigmoidRoundsOnlyAtOutput) {
    const SpineDims       shape{ 1, 5 };
    SpineGraphTestBuilder builder("mlir_e2e_hardsigmoid_f16");
    builder.AddInput("x", shape, ::spacemit::core::dtype::kFloat16);
    builder.AddOutput("out", shape, ::spacemit::core::dtype::kFloat16);
    builder.AddNode("N0", "HardSigmoid", { "x" }, { "out" });
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    PartitionMlir(*graph);
    auto nodes = graph->GetSpineNodes();
    ASSERT_EQ(nodes.size(), 1u);
    ASSERT_EQ(nodes[0]->OpType(), "SpineMlir");

    std::vector<_spe_fp16_> x{ _spe_fp16_(-2.5f), _spe_fp16_(-0.7f), _spe_fp16_(0.5f), _spe_fp16_(1.390625f),
                               _spe_fp16_(2.5f) };
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
    inputs.emplace("x", ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, shape), x.data()));
    const auto out = RunExecutor(*graph, inputs, nullptr, ::spacemit::core::dtype::kFloat16);
    ASSERT_EQ(out.size(), x.size());
    ASSERT_TRUE(IsFiniteBuffer(out, "out"));
    const float alpha = static_cast<float>(_spe_fp16_(0.2f));
    for (size_t i = 0; i < x.size(); ++i) {
        const float wide = std::max(0.0f, std::min(1.0f, static_cast<float>(x[i]) * alpha + 0.5f));
        EXPECT_EQ(out[i], static_cast<float>(_spe_fp16_(wide))) << "index " << i;
    }
    EXPECT_EQ(out[0], 0.0001220703125f);
}

// YOLO's box decoder slices channels [0, 2) and [2, 4) from the same
// four-channel tensor. Both slices have the same output shape, so the start
// input—not the shape—must determine which half is returned.
TEST(MlirE2ETest, F16SliceUsesStartForBothChannelHalves) {
    const SpineDims       input_shape{ 1, 4, 4 };
    const SpineDims       half_shape{ 1, 2, 4 };
    const SpineDims       index_shape{ 1 };
    SpineGraphTestBuilder builder("mlir_e2e_slice_both_channel_halves_f16");
    builder.AddInput("x", input_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddInitializer("zero", index_shape, ::spacemit::core::dtype::kInt64);
    builder.AddInitializer("two", index_shape, ::spacemit::core::dtype::kInt64);
    builder.AddInitializer("four", index_shape, ::spacemit::core::dtype::kInt64);
    builder.AddInitializer("axis", index_shape, ::spacemit::core::dtype::kInt64);
    builder.AddTensor("left", half_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddTensor("right", half_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddOutput("out", input_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddNode("N0", "Slice", { "x", "zero", "two", "axis" }, { "left" });
    builder.AddNode("N1", "Slice", { "x", "two", "four", "axis" }, { "right" });
    builder.AddNode("N2", "Concat", { "left", "right" }, { "out" }).AddAttribute("axis", 1);
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    int64_t zero = 0, two = 2, four = 4, axis = 1;
    auto    storage = std::make_shared<::spacemit::framework::SpineGraphExecutor::InitializerStorage>();
    AddInitializer(*storage, "zero", ::spacemit::core::dtype::kInt64, index_shape, &zero);
    AddInitializer(*storage, "two", ::spacemit::core::dtype::kInt64, index_shape, &two);
    AddInitializer(*storage, "four", ::spacemit::core::dtype::kInt64, index_shape, &four);
    AddInitializer(*storage, "axis", ::spacemit::core::dtype::kInt64, index_shape, &axis);

    std::vector<_spe_fp16_> x(16);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = _spe_fp16_(static_cast<float>(i + 1));
    }
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
    inputs.emplace(
        "x", ::spacemit::framework::OnnxTensorData(
                 ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, input_shape), x.data()));

    auto mlir_graph = std::make_unique<::spacemit::framework::SpineGraph>(*graph);
    PartitionMlir(*mlir_graph);
    auto nodes = mlir_graph->GetSpineNodes();
    ASSERT_EQ(nodes.size(), 1u);
    ASSERT_EQ(nodes[0]->OpType(), "SpineMlir");
    const auto mlir_out     = RunExecutor(*mlir_graph, inputs, storage, ::spacemit::core::dtype::kFloat16);
    auto       native_graph = std::make_unique<::spacemit::framework::SpineGraph>(*graph);
    PartitionDefault(*native_graph);
    const auto native_out = RunExecutor(*native_graph, inputs, storage, ::spacemit::core::dtype::kFloat16);
    ASSERT_EQ(mlir_out.size(), x.size());
    ASSERT_EQ(native_out.size(), x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        EXPECT_EQ(native_out[i], static_cast<float>(x[i])) << "index " << i;
        EXPECT_EQ(mlir_out[i], native_out[i]) << "index " << i;
    }
}

// These logits come from YOLOv8m's DFL Softmax. Validate current native parity
// and independently check a stable softmax reference and normalization.
TEST(MlirE2ETest, F16SoftmaxMatchesNativeAndStableReference) {
    const SpineDims       shape{ 1, 16, 1, 1 };
    SpineGraphTestBuilder builder("mlir_e2e_softmax_native_exp_f16");
    builder.AddInput("x", shape, ::spacemit::core::dtype::kFloat16);
    builder.AddOutput("out", shape, ::spacemit::core::dtype::kFloat16);
    builder.AddNode("N0", "Softmax", { "x" }, { "out" }).AddAttribute("axis", 1);
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    std::vector<_spe_fp16_> x{ _spe_fp16_(4.04296875f),    _spe_fp16_(4.58203125f),      _spe_fp16_(4.3046875f),
                               _spe_fp16_(2.09375f),       _spe_fp16_(1.9443359375f),    _spe_fp16_(1.8916015625f),
                               _spe_fp16_(1.16015625f),    _spe_fp16_(0.76611328125f),   _spe_fp16_(0.4345703125f),
                               _spe_fp16_(0.07861328125f), _spe_fp16_(-0.339111328125f), _spe_fp16_(-0.58447265625f),
                               _spe_fp16_(-0.9765625f),    _spe_fp16_(-1.3125f),         _spe_fp16_(-1.2451171875f),
                               _spe_fp16_(-0.86181640625f) };
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
    inputs.emplace("x", ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, shape), x.data()));
    DifferentialOutputs outputs;
    RunBoth(*graph, inputs, nullptr, ::spacemit::core::dtype::kFloat16, outputs);
    ASSERT_EQ(outputs.mlir.size(), x.size());

    const double        max_value = static_cast<double>(*std::max_element(x.begin(), x.end()));
    std::vector<double> reference(x.size());
    double              denominator = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        reference[i] = std::exp(static_cast<double>(static_cast<float>(x[i])) - max_value);
        denominator += reference[i];
    }
    double mlir_sum   = 0.0;
    double native_sum = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        reference[i] /= denominator;
        EXPECT_NEAR(outputs.mlir[i], outputs.native[i], 0.002) << "parity index " << i;
        EXPECT_NEAR(outputs.mlir[i], reference[i], 0.002) << "MLIR reference index " << i;
        EXPECT_NEAR(outputs.native[i], reference[i], 0.002) << "native reference index " << i;
        EXPECT_GE(outputs.mlir[i], 0.0f);
        EXPECT_GE(outputs.native[i], 0.0f);
        mlir_sum += outputs.mlir[i];
        native_sum += outputs.native[i];
    }
    EXPECT_NEAR(mlir_sum, 1.0, 0.002);
    EXPECT_NEAR(native_sum, 1.0, 0.002);
}
}  // namespace
}  // namespace spacemit
}  // namespace onnxruntime
