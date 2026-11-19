// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "core/memory.h"
#include "spacemit_ep_core.h"
#include "spine_graph_test_builder.h"
#include <algorithm>
#include <cstring>
#include <gtest/gtest.h>
#include <vector>

namespace {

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
