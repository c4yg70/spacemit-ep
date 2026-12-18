// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "pir_item_fixture.h"
#include <gtest/gtest.h>

namespace spacemit::operator_impl {
TEST(DefaultConvReduction, PlannedWorkspaceSurvivesMissingSharedMemoryAndEmptyRedispatch) {
    std::vector<float> input(35), weight{ .25f, -.5f, .75f, 1.f, -.25f }, output(9, -999.f), pad(5, 0.f);
    float              bias = 1.f;
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = float(int(i % 11) - 5) * .25f;
    }
    std::vector<SpineTensorInfo> specs(9);
    specs[0] = {
        core::dtype::kFloat32, { 1, 7, 5 }
    };
    specs[1] = {
        core::dtype::kFloat32, { 1, 1, 5, 1, 1 }
    };
    specs[2] = { core::dtype::kFloat32, { 1 } };
    specs[5] = { core::dtype::kFloat32, { 5 } };
    const SpineTensorInfo result{
        core::dtype::kFloat32, { 1, 7, 1 }
    };
    const auto view = [](float * data, const SpineTensorInfo & spec) {
        return core::MakeTensor(data, spec.dtype, spec.shape.size(), spec.shape.data());
    };
    auto           x = view(input.data(), specs[0]), w = view(weight.data(), specs[1]), b = view(&bias, specs[2]);
    auto           p = view(pad.data(), specs[5]), y = view(output.data() + 1, result);
    test::PirItems ops;
    const pir::AttributeMap attrs{
        { "mb",                   ops.builder.int64_attr(1)                                 },
        { "nb",                   ops.builder.int64_attr(1)                                 },
        { "kb",                   ops.builder.int64_attr(1)                                 },
        { "epilogue",             ops.builder.int64_attr(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP) },
        { "data_format",          ops.builder.str_attr("NWC")                               },
        { "kernel_size",          ops.Ints({ 1 })                                           },
        { "logical_weight_shape", ops.Ints({ 1, 5, 1 })                                     }
    };
    auto item = ops.Wire("pd_op.conv1d_im2col_mmt4d", { &x, &w, &b, nullptr, nullptr, &p, nullptr, nullptr, nullptr },
                         { &y }, { 1, 5 }, attrs);
    // All capacities must retain a fully planned private fallback, including
    // budgets too small for one aligned CN/output pair and nonaligned budgets.
    for (size_t capacity : { size_t(0), size_t(8), size_t(128), size_t(129), size_t(160) }) {
        SCOPED_TRACE(capacity);
        NativeKernelOptions options;
        options.workers          = 3;
        options.shared_mem_bytes = capacity;
        auto dispatch            = CreateConvMmt4dDispatch(*item, specs, result, options);
        dispatch->ReDispatch(*item, specs, result, options);
        constexpr size_t     guard = 64;
        std::vector<uint8_t> scratch(guard + dispatch->WorkspaceBytes() + guard, 0xa5);
        for (float current_bias : { 1.f, -2.f }) {
            bias = current_bias;
            for (int64_t worker = 0; worker < options.workers; ++worker) {
                dispatch->Run(item->GetInputs(), item->GetOutputs(), scratch.data() + guard, worker, options.workers,
                              nullptr);
            }
            EXPECT_EQ(output.front(), -999.f);
            EXPECT_EQ(output.back(), -999.f);
            for (int64_t position = 0; position < 7; ++position) {
                float expected = 0;
                for (int64_t channel = 0; channel < 5; ++channel) {
                    expected += input[position * 5 + channel] * weight[channel];
                }
                EXPECT_FLOAT_EQ(output[position + 1], expected + bias);
            }
        }
        EXPECT_TRUE(std::all_of(scratch.begin(), scratch.begin() + guard, [](auto v) { return v == 0xa5; }));
        EXPECT_TRUE(std::all_of(scratch.end() - guard, scratch.end(), [](auto v) { return v == 0xa5; }));
        auto empty     = specs;
        empty[0].shape = { 1, 0, 5 };
        dispatch->ReDispatch(*item, empty,
                             SpineTensorInfo{
                                 core::dtype::kFloat32, { 1, 0, 1 }
        },
                             options);
        EXPECT_EQ(dispatch->WorkspaceBytes(), 0u);
        std::vector<DLTensor *> absent(9, nullptr), no_output(1, nullptr);
        for (int64_t worker = 0; worker < options.workers; ++worker) {
            EXPECT_NO_THROW(dispatch->Run(absent, no_output, nullptr, worker, options.workers, nullptr));
        }
        auto changed        = specs;
        changed[1].shape[2] = 6;
        EXPECT_THROW(dispatch->ReDispatch(*item, changed, result, options), std::exception);
    }
}
}  // namespace spacemit::operator_impl
