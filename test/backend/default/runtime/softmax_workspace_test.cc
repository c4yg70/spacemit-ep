// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "spine_graph_test_builder.h"
#include <gtest/gtest.h>

namespace spacemit::operator_impl {
namespace {
template <typename T> void CheckSoftmaxWorkspace(core::SpineDType dtype, float tolerance) {
    onnxruntime::spacemit::SpineGraphTestBuilder builder("softmax_workspace");
    const core::SpineDims                        shape{ 2, 5, 19 };
    builder.AddInput("x", shape, dtype);
    builder.AddOutput("y", shape, dtype);
    auto & node = builder.AddNode("softmax", "pd_op.softmax", { "x" }, { "y" });
    node.AddAttribute("axis", 1);
    OperatorItem   item(&node, IRHandleType::kSpineNode);
    std::vector<T> input(190), output(192, T(-999.f));
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = T(float(int(i % 17) - 8) * .25f);
    }
    core::SpineMemref x{}, y{};
    x.base                   = input.data();
    y.base                   = output.data() + 1;
    item.GetInputs()         = { &x };
    item.GetConstantInputs() = { false };
    const std::vector<TensorSpec> specs{
        { dtype, shape }
    };
    const TensorSpec                 result{ dtype, shape };
    std::vector<core::SpineMemref *> inputs{ &x }, outputs{ &y };
    // Missing TCM and budgets below a complete CN column must retain planned
    // private scratch. Three workers also split inside an outer row.
    for (size_t capacity : { size_t(0), size_t(8), size_t(65), size_t(160) }) {
        SCOPED_TRACE(capacity);
        for (auto & value : output) {
            value = T(-999.f);
        }
        NativeKernelOptions options;
        options.workers               = 3;
        options.shared_mem_bytes      = capacity;
        auto                 dispatch = CreateSoftmaxDispatch(item, specs, result, options);
        constexpr size_t     guard    = 64;
        std::vector<uint8_t> scratch(guard + dispatch->WorkspaceBytes() + guard, 0xa5);
        for (int64_t worker = 0; worker < options.workers; ++worker) {
            dispatch->Run(inputs, outputs, scratch.data() + guard, worker, options.workers, nullptr);
        }
        EXPECT_EQ(float(output.front()), -999.f);
        EXPECT_EQ(float(output.back()), -999.f);
        for (int64_t outer = 0; outer < 2; ++outer) {
            for (int64_t inner = 0; inner < 19; ++inner) {
                double sum = 0;
                for (int64_t channel = 0; channel < 5; ++channel) {
                    sum += std::exp(double(float(input[(outer * 5 + channel) * 19 + inner])));
                }
                for (int64_t channel = 0; channel < 5; ++channel) {
                    const int64_t index    = (outer * 5 + channel) * 19 + inner;
                    const double  expected = std::exp(double(float(input[index]))) / sum;
                    EXPECT_NEAR(float(output[index + 1]), expected, tolerance);
                }
            }
        }
        EXPECT_TRUE(std::all_of(scratch.begin(), scratch.begin() + guard, [](auto v) { return v == 0xa5; }));
        EXPECT_TRUE(std::all_of(scratch.end() - guard, scratch.end(), [](auto v) { return v == 0xa5; }));
    }
}
}  // namespace

TEST(SoftmaxWorkspace, CnFp32UsesPlannedFallbackWithoutSharedMemory) {
    CheckSoftmaxWorkspace<float>(core::SpineDType::kFloat32, 1e-6f);
}

TEST(SoftmaxWorkspace, CnFp16UsesPlannedFallbackWithoutSharedMemory) {
    CheckSoftmaxWorkspace<_spe_fp16_>(core::SpineDType::kFloat16, 5e-4f);
}
}  // namespace spacemit::operator_impl
