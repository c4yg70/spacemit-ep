// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"
#include "backend/default/operator_item.h"
#include "core/memory.h"
#include "spacemit_ep_core.h"
#include "spine_graph_test_builder.h"
#include <algorithm>
#include <cstring>
#include <gtest/gtest.h>
#include <vector>

namespace {

TEST(SharedGridSampleWorkspace, DefaultAccumulatesHalfInputsWithZeroWorkspace) {
    namespace impl = spacemit::operator_impl;
    using Half     = _spe_fp16_;

    const auto                                   dtype = spacemit::core::dtype::kFloat16;
    onnxruntime::spacemit::SpineGraphTestBuilder builder("grid_sample_workspace");
    builder.AddInput("x", { 1, 1, 2, 2 }, dtype);
    builder.AddInput("grid", { 1, 1, 1, 2 }, dtype);
    builder.AddOutput("y", { 1, 1, 1, 1 }, dtype);
    auto & node = builder.AddNode("sample", "pd_op.grid_sample", { "x", "grid" }, { "y" });
    auto   item = impl::CreateGridSampleItem(&node, impl::IRHandleType::kSpineNode);

    int64_t x_shape[]{ 1, 1, 2, 2 }, grid_shape[]{ 1, 1, 1, 2 }, y_shape[]{ 1, 1, 1, 1 };
    Half    x[]{ Half(2048.f), Half(1.f), Half(-2048.f), Half(3.f) }, grid[]{ Half(0.f), Half(0.f) }, y[]{ Half(-1.f) };
    auto    image             = spacemit::core::MakeTensor(x, dtype, 4, x_shape);
    auto    coordinates       = spacemit::core::MakeTensor(grid, dtype, 4, grid_shape);
    auto    output            = spacemit::core::MakeTensor(y, dtype, 4, y_shape);
    item->GetInputs()         = { &image, &coordinates };
    item->GetOutputs()        = { &output };
    item->GetConstantInputs() = { false, false };
    impl::NativeKernelOptions options;
    item->KernelDispatch(options);
    ASSERT_EQ(item->WorkspaceBytes(), 0u);
    // Four equally weighted taps sum to one in FP32; rounding each tap sum to FP16 loses 0.25.
    item->Predict(0, 1, nullptr, nullptr);
    EXPECT_EQ(static_cast<float>(y[0]), 1.f);
}

TEST(SharedAttentionWorkspace, DefaultBorrowsPlannedScratchWithoutAWorkerContext) {
    namespace impl = spacemit::operator_impl;
    onnxruntime::spacemit::SpineGraphTestBuilder builder("attention_external");
    const spacemit::core::SpineDims              shape{ 1, 1, 9, 4 };
    for (const auto * name : { "q", "k", "v" }) {
        builder.AddInput(name, shape, ::spacemit::core::dtype::kFloat32);
    }
    builder.AddOutput("y", shape, ::spacemit::core::dtype::kFloat32);
    auto & node = builder.AddNode("attention", "pd_op.attention", { "q", "k", "v" }, { "y" });
    node.AddAttribute("q_num_heads", 1);
    impl::OperatorItem item(&node, impl::IRHandleType::kSpineNode);
    int64_t            dims[]{ 1, 1, 9, 4 }, strides[]{ 36, 36, 4, 1 };
    std::vector<float> q(36, 0), k(q), v(36), y(36, -999);
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = float(i);
    }
    DLTensor views[]{ ::spacemit::core::MakeTensor(q.data(), ::spacemit::core::dtype::kFloat32, 4, dims, strides),
                      ::spacemit::core::MakeTensor(k.data(), ::spacemit::core::dtype::kFloat32, 4, dims, strides),
                      ::spacemit::core::MakeTensor(v.data(), ::spacemit::core::dtype::kFloat32, 4, dims, strides),
                      ::spacemit::core::MakeTensor(y.data(), ::spacemit::core::dtype::kFloat32, 4, dims, strides) };
    std::vector<DLTensor *> inputs{ &views[0], &views[1], &views[2] }, outputs{ &views[3] };
    item.GetInputs()  = inputs;
    item.GetOutputs() = outputs;
    impl::NativeKernelOptions options;
    options.workers     = 3;
    options.vector_bits = 128;
    const impl::SpineTensorInfo              spec{ ::spacemit::core::dtype::kFloat32, shape };
    const std::vector<impl::SpineTensorInfo> specs{ spec, spec, spec };
    auto                                     dispatch = impl::CreateAttentionDispatch(item, specs, spec, options);
    dispatch->ReDispatch(item, specs, spec, options);
    ASSERT_GT(dispatch->WorkspaceBytes(), 0u);
    auto * scratch = static_cast<uint8_t *>(spacemit::core::SpineMemoryAlloc(dispatch->WorkspaceBytes() + 128));
    ASSERT_NE(scratch, nullptr);
    std::memset(scratch, 0xa5, dispatch->WorkspaceBytes() + 128);
    for (int id = 0; id < 3; ++id) {
        dispatch->Run(inputs, outputs, scratch + 64, id, 3, nullptr);
    }
    for (size_t i = 0; i < y.size(); ++i) {
        EXPECT_NEAR(y[i], 16.f + float(i % 4), 2e-5);
    }
    EXPECT_TRUE(std::all_of(scratch, scratch + 64, [](auto v) { return v == 0xa5; }));
    EXPECT_TRUE(std::all_of(scratch + 64 + dispatch->WorkspaceBytes(), scratch + 128 + dispatch->WorkspaceBytes(),
                            [](auto v) { return v == 0xa5; }));
    spacemit::core::SpineMemoryFree(scratch);
}
}  // namespace
