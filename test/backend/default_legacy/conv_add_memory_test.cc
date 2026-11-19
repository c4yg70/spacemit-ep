// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/operator_item.h"
#include "backend/default/spine_default_operator.h"
#include "backend/default_legacy_backend.h"
#include "backend/spine_graph_backend_partitioner.h"
#include "executor/spine_onnx_graph_executor.h"
#include "spine_graph_test_builder.h"
#include <gtest/gtest.h>

namespace spacemit {
namespace {
TEST(RuntimeMemoryPlan, InplaceResidualFollowsCallerOutputAcrossRedispatch) {
    using Dims    = core::SpineDims;
    using Builder = ::onnxruntime::spacemit::SpineGraphTestBuilder;

    struct Scope {
        std::optional<std::string> old;

        Scope() {
            if (const char * value = std::getenv("SPACEMIT_EP_DEBUG_DEFAULT_V2")) {
                old = value;
            }
            SPINE_EXPECT(setenv("SPACEMIT_EP_DEBUG_DEFAULT_V2", "1", 1) == 0, "cannot enable Default");
        }

        ~Scope() {
            if (old) {
                setenv("SPACEMIT_EP_DEBUG_DEFAULT_V2", old->c_str(), 1);
            } else {
                unsetenv("SPACEMIT_EP_DEBUG_DEFAULT_V2");
            }
        }
    } scope;

    Builder    b("inplace_residual_storage");
    const Dims xs{ 1, 3, 5, 3 }, ys{ 1, 3, 5, 5 };
    b.AddInput("x", xs, core::dtype::kInt8);
    b.AddInput("r", ys, core::dtype::kFloat32);
    // A mixed static/dynamic graph exercises executor redispatch while the
    // Conv and residual have enough initial shape facts for fusion.
    b.AddInput("side", { core::kSpineDynamicDim }, core::dtype::kFloat32);

    struct Constant {
        DLDataType           type;
        Dims                 shape;
        std::vector<uint8_t> data;
    };

    std::map<std::string, Constant> constants;
    const auto constant = [&](const std::string & name, DLDataType type, const Dims & shape, const void * data,
                              size_t bytes) {
        b.AddInitializer(name, shape, type);
        auto * raw = static_cast<const uint8_t *>(data);
        constants.emplace(name, Constant{
                                    type, shape, { raw, raw + bytes }
        });
    };
    std::vector<int8_t> weight(15, 0);
    for (int i = 0; i < 5; ++i) {
        weight[i * 3] = 1;
    }
    const std::vector<float> bias(5, .0625f);
    constant("w", core::dtype::kInt8, { 5, 3, 1, 1 }, weight.data(), weight.size());
    constant("bias", core::dtype::kFloat32, { 5 }, bias.data(), bias.size() * sizeof(float));
    const auto encoding = [&](std::string name, float scale, int8_t zero) {
        constant(name + "s", core::dtype::kFloat32, {}, &scale, sizeof(scale));
        constant(name + "z", core::dtype::kInt8, {}, &zero, sizeof(zero));
    };
    encoding("x", .125f, 3);
    encoding("w", .5f, 0);
    encoding("c", .5f, -3);
    encoding("r", .125f, 7);
    encoding("y", .125f, -8);
    b.AddTensor("xdq", xs, core::dtype::kFloat32);
    b.AddTensor("wdq", { 5, 3, 1, 1 }, core::dtype::kFloat32);
    for (const char * name : { "conv", "cdq", "rdq", "sum" }) {
        b.AddTensor(name, ys, core::dtype::kFloat32);
    }
    for (const char * name : { "cq", "rq" }) {
        b.AddTensor(name, ys, core::dtype::kInt8);
    }
    b.AddOutput("y", ys, core::dtype::kInt8);
    b.AddOutput("side_output", { core::kSpineDynamicDim }, core::dtype::kFloat32);
    b.AddNode("dx", "DequantizeLinear", { "x", "xs", "xz" }, { "xdq" });
    b.AddNode("dw", "DequantizeLinear", { "w", "ws", "wz" }, { "wdq" });
    auto & conv     = b.AddNode("conv", "Conv", { "xdq", "wdq", "bias" }, { "conv" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    b.AddNode("qc", "QuantizeLinear", { "conv", "cs", "cz" }, { "cq" });
    b.AddNode("dc", "DequantizeLinear", { "cq", "cs", "cz" }, { "cdq" });
    b.AddNode("qr", "QuantizeLinear", { "r", "rs", "rz" }, { "rq" });
    b.AddNode("dr", "DequantizeLinear", { "rq", "rs", "rz" }, { "rdq" });
    b.AddNode("add", "Add", { "cdq", "rdq" }, { "sum" });
    b.AddNode("qy", "QuantizeLinear", { "sum", "ys", "yz" }, { "y" });
    b.AddNode("forward_side", "Identity", { "side" }, { "side_output" });
    auto                                  graph = b.Build();
    backend::DefaultImplBackend           backend;
    backend::SpineGraphBackendPartitioner partitioner({ &backend });
    partitioner.Apply(*graph);
    ASSERT_EQ(graph->GetSpineNodes().size(), 1u);
    framework::SpineONNXGraphExecutor executor(*graph);
    executor.SetAllocator([](void *, size_t n) { return core::SpineMemoryAlloc(n); },
                          [](void *, void * p) { core::SpineMemoryFree(p); }, nullptr);
    executor.SetThreadNum(4);
    executor.SetOrderedInputs({ "x", "r", "side" });
    executor.SetOrderedOutputs({ "y", "side_output" });
    for (const auto & [name, c] : constants) {
        executor.BindOwnedInitializerData(name, framework::OnnxTensorInfo(c.type, c.shape), c.data);
    }
    framework::SpineGraphExecutor::CompileOptions options;
    options.backend_handle = spert::default_backend();
    SpineCoreInfo::GetSpineCoreArchInfo(options.core_arch_info,
                                        SpineCoreArchID(spert::backend_info(options.backend_handle).core_arch_id));
    executor.SetCompileOptions(options);
    std::array<std::vector<int8_t>, 3>  features, outputs;
    std::array<std::vector<float>, 3>   residuals;
    std::array<std::vector<float>, 3>   sides;
    std::array<std::vector<float>, 3>   side_outputs;
    const operator_impl::OperatorItem * initial_item     = nullptr;
    const DLTensor *                    initial_residual = nullptr;
    std::vector<const DLTensor *>       prepared;
    for (size_t run = 0; run < 3; ++run) {
        SCOPED_TRACE(run);
        const int64_t batch = run == 1 ? 2 : 1;
        const Dims    xshape{ batch, 3, 5, 3 }, yshape{ batch, 3, 5, 5 };
        features[run].assign(batch * 45, 5);
        residuals[run].assign(batch * 75, 0);
        outputs[run].assign(batch * 75, 85);
        sides[run].assign(batch, 11.f);
        side_outputs[run].assign(batch, -1.f);
        utils::spine_hash_map<std::string, framework::OnnxTensorData> bindings;
        bindings.emplace("x", framework::OnnxTensorData(framework::OnnxTensorInfo(core::dtype::kInt8, xshape),
                                                        features[run].data()));
        bindings.emplace("r", framework::OnnxTensorData(framework::OnnxTensorInfo(core::dtype::kFloat32, yshape),
                                                        residuals[run].data()));
        bindings.emplace("side", framework::OnnxTensorData(framework::OnnxTensorInfo(core::dtype::kFloat32, { batch }),
                                                           sides[run].data()));
        if (run) {
            executor.SetInputShape("x", xshape);
            executor.SetInputBuffer("x", features[run].data());
            executor.SetInputShape("r", yshape);
            executor.SetInputBuffer("r", residuals[run].data());
            executor.SetInputShape("side", { batch });
            executor.SetInputBuffer("side", sides[run].data());
        }
        executor.Compile(bindings);
        const auto * region =
            static_cast<operator_impl::SpineDefaultOperator *>(graph->GetSpineNodes()[0]->GetOperatorHandle());
        ASSERT_NE(region, nullptr);
        const operator_impl::OperatorItem * fused = nullptr;
        for (size_t i = 0; i < region->OperatorCount(); ++i) {
            if (region->OperatorAt(i).OpType() == "pd_op.conv2d_im2col_mmt4d_with_binary") {
                fused = &region->OperatorAt(i);
            }
        }
        ASSERT_NE(fused, nullptr);
        if (!run) {
            initial_item     = fused;
            initial_residual = &fused->GetInput(9);
            for (size_t i = 0; i < region->PreparationOperatorCount(); ++i) {
                for (auto * output : region->PreparationOperatorAt(i).GetOutputs()) {
                    prepared.push_back(output);
                }
            }
        } else {
            EXPECT_EQ(fused, initial_item);
            EXPECT_EQ(&fused->GetInput(9), initial_residual);
            std::vector<const DLTensor *> current;
            for (size_t i = 0; i < region->PreparationOperatorCount(); ++i) {
                for (auto * output : region->PreparationOperatorAt(i).GetOutputs()) {
                    current.push_back(output);
                }
            }
            EXPECT_EQ(current, prepared);
        }
        executor.GetOutput("y")->SetBufferRaw(outputs[run].data(), outputs[run].size());
        executor.GetOutput("side_output")->SetBufferRaw(side_outputs[run].data(), batch * sizeof(float));
        ASSERT_TRUE(executor.Predict().ok());
        EXPECT_EQ(fused->GetInput(9).data, outputs[run].data());
        EXPECT_EQ(fused->GetOutput(0).data, outputs[run].data());
        EXPECT_EQ(region->TemporaryBytes(), 0u);
        EXPECT_TRUE(std::all_of(outputs[run].begin(), outputs[run].end(), [](int8_t x) { return x == -6; }));
        EXPECT_TRUE(std::all_of(features[run].begin(), features[run].end(), [](int8_t x) { return x == 5; }));
        EXPECT_TRUE(std::all_of(residuals[run].begin(), residuals[run].end(), [](float x) { return x == 0; }));
        EXPECT_EQ(side_outputs[run], sides[run]);
    }
}
}  // namespace
}  // namespace spacemit
