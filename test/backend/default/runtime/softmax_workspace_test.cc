// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "pir_item_fixture.h"
#include <gtest/gtest.h>

namespace spacemit::operator_impl {
namespace {
template <typename T> void CheckSoftmaxWorkspace(DLDataType dtype, float tolerance) {
    const core::SpineDims shape{ 2, 5, 19 };
    std::vector<T>        input(190), output(192, T(-999.f));
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = T(float(int(i % 17) - 8) * .25f);
    }
    auto                    x = core::MakeTensor(input.data(), dtype, shape.size(), shape.data());
    auto                    y = core::MakeTensor(output.data() + 1, dtype, shape.size(), shape.data());
    test::PirItems          ops;
    const pir::AttributeMap attrs{
        { "axis", ops.builder.int64_attr(1) }
    };
    auto                               item = ops.Wire("pd_op.softmax", { &x }, { &y }, {}, attrs);
    const std::vector<SpineTensorInfo> specs{
        { dtype, shape }
    };
    const SpineTensorInfo result{ dtype, shape };
    // Missing TCM and budgets below a complete NC column must retain planned
    // private scratch. Three workers also split inside an outer row.
    for (size_t capacity : { size_t(0), size_t(8), size_t(65), size_t(160) }) {
        SCOPED_TRACE(capacity);
        for (auto & value : output) {
            value = T(-999.f);
        }
        NativeKernelOptions options;
        options.workers          = 3;
        options.shared_mem_bytes = capacity;
        auto dispatch            = CreateSoftmaxDispatch(*item, specs, result, options);
        dispatch->ReDispatch(*item, specs, result, options);
        constexpr size_t     guard = 64;
        std::vector<uint8_t> scratch(guard + dispatch->WorkspaceBytes() + guard, 0xa5);
        for (int64_t worker = 0; worker < options.workers; ++worker) {
            dispatch->Run(item->GetInputs(), item->GetOutputs(), scratch.data() + guard, worker, options.workers,
                          nullptr);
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

TEST(SoftmaxWorkspace, NonLastAxisKeepsColumnWorkspaceAcrossPitchChanges) {
    // One NC column fits exactly in an aligned slice. A CN row would need extra
    // row-max slots even though the logical suffix contains just one element.
    constexpr int64_t       n = core::kSpineMemoryAlignment / sizeof(float) - 1;
    const core::SpineDims   shape{ 2, n, 1 };
    const core::SpineDims   pitched{ 2 * n, 2, 1 };
    std::vector<float>      input(4 * n), output(2 * n);
    auto                    x = core::MakeTensor(input.data(), core::dtype::kFloat32, shape.size(), shape.data());
    auto                    y = core::MakeTensor(output.data(), core::dtype::kFloat32, shape.size(), shape.data());
    test::PirItems          ops;
    const pir::AttributeMap attrs{
        { "axis", ops.builder.int64_attr(-2) }
    };
    auto                item = ops.Wire("pd_op.softmax", { &x }, { &y }, {}, attrs);
    NativeKernelOptions options;
    item->KernelDispatch(options);
    EXPECT_EQ(item->WorkspaceBytes(), core::kSpineMemoryAlignment);
    x = core::MakeTensor(input.data(), core::dtype::kFloat32, shape.size(), shape.data(), pitched.data());
    item->KernelReDispatch(options);
    EXPECT_EQ(item->WorkspaceBytes(), core::kSpineMemoryAlignment);
}

TEST(SoftmaxWorkspace, NcFp32UsesPlannedFallbackWithoutSharedMemory) {
    CheckSoftmaxWorkspace<float>(core::dtype::kFloat32, 1e-6f);
}

TEST(SoftmaxWorkspace, NcFp16UsesPlannedFallbackWithoutSharedMemory) {
    CheckSoftmaxWorkspace<_spe_fp16_>(core::dtype::kFloat16, 5e-4f);
}
}  // namespace spacemit::operator_impl
