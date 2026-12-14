// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default/spine_default_capability.h"
#include "operator_test_utils.h"

#include <array>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {

struct GatherElementsCase {
    DType   data_dtype;
    DType   index_dtype;
    int64_t axis;
};

Tensor ReferenceGatherElements(const Tensor &               data,
                               const Dims &                 indices_shape,
                               const std::vector<int64_t> & indices,
                               int64_t                      axis) {
    const int64_t rank       = static_cast<int64_t>(data.shape.size());
    const int64_t norm       = axis < 0 ? axis + rank : axis;
    const size_t  elem_bytes = core::DTypeBytes(data.dtype);
    const size_t  out_count  = static_cast<size_t>(core::ShapeSize(indices_shape));
    Tensor        out{ data.dtype, indices_shape, std::vector<uint8_t>(out_count * elem_bytes) };

    std::vector<int64_t> data_strides(rank, 1);
    for (int64_t d = rank - 2; d >= 0; --d) {
        data_strides[d] = data_strides[d + 1] * data.shape[d + 1];
    }

    for (size_t linear = 0; linear < out_count; ++linear) {
        int64_t rem        = static_cast<int64_t>(linear);
        int64_t src_linear = 0;
        for (int64_t d = rank - 1; d >= 0; --d) {
            int64_t coord = rem % indices_shape[d];
            rem /= indices_shape[d];
            if (d == norm) {
                int64_t idx = indices[linear];
                if (idx < 0) {
                    idx += data.shape[norm];
                }
                coord = idx;
            }
            src_linear += coord * data_strides[d];
        }
        std::memcpy(out.bytes.data() + linear * elem_bytes,
                    data.bytes.data() + static_cast<size_t>(src_linear) * elem_bytes, elem_bytes);
    }
    return out;
}

class OperatorGatherElements : public ::testing::TestWithParam<GatherElementsCase> {};

TEST_P(OperatorGatherElements, WidthDispatchedPreservesExactBytesAcrossAxesAndIndices) {
    const auto    test = GetParam();
    const Dims    data_shape{ 2, 4, 5 };
    const Dims    idx_shape{ 2, 3, 4 };
    const int64_t norm_axis = test.axis < 0 ? test.axis + 3 : test.axis;
    const int64_t axis_dim  = data_shape[norm_axis];

    const size_t         count = static_cast<size_t>(core::ShapeSize(idx_shape));
    std::vector<int64_t> idx_vals(count);
    std::vector<double>  idx_doubles(count);
    for (size_t i = 0; i < count; ++i) {
        // Mix non-negative and negative valid indices.
        const int64_t raw = static_cast<int64_t>((i * 5 + 1) % (2 * axis_dim)) - axis_dim;
        idx_vals[i]       = raw;
        idx_doubles[i]    = static_cast<double>(raw);
    }

    GraphBuilder builder("gather_elements");
    TensorMap    initializers;
    builder.AddInput("data", data_shape, test.data_dtype);
    builder.AddOutput("y", idx_shape, test.data_dtype);
    AddInitializer(builder, initializers, "indices", test.index_dtype, idx_shape, idx_doubles);
    builder.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" })
        .AddAttribute("axis", static_cast<int>(test.axis));

    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

    const auto input    = MakeBytePatternTensor(test.data_dtype, data_shape, 31);
    const auto expected = ReferenceGatherElements(input, idx_shape, idx_vals, test.axis);
    const auto actual   = RunGraph(std::move(graph),
                                   {
                                     { "data", input }
    },
                                   initializers, 3, "gather_elements");

    ASSERT_EQ(actual.at("y").shape, idx_shape);
    ASSERT_EQ(actual.at("y").dtype, test.data_dtype);
    EXPECT_EQ(actual.at("y").bytes, expected.bytes);
}

std::vector<GatherElementsCase> GatherElementsCases() {
    std::vector<GatherElementsCase> cases;
    const std::array<DType, 12>     all_dtypes{
        core::dtype::kBool,    core::dtype::kInt8,    core::dtype::kUInt8,  core::dtype::kInt16,
        core::dtype::kUInt16,  core::dtype::kFloat16, core::dtype::kInt32,  core::dtype::kUInt32,
        core::dtype::kFloat32, core::dtype::kInt64,   core::dtype::kUInt64, core::dtype::kFloat64,
    };
    for (size_t i = 0; i < all_dtypes.size(); ++i) {
        const DType   idx_type = (i % 2 == 0) ? core::dtype::kInt64 : core::dtype::kInt32;
        const int64_t axis     = static_cast<int64_t>(i % 3) - 1;  // -1, 0, 1
        cases.push_back({ all_dtypes[i], idx_type, axis });
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(AllScalarWidths, OperatorGatherElements, ::testing::ValuesIn(GatherElementsCases()));

TEST(OperatorGatherElementsDynamic, RuntimeIndicesAndDynamicRebind) {
    constexpr auto dynamic = core::kSpineDynamicDim;
    GraphBuilder   builder("gather_elements_dynamic");
    builder.AddInput("data", { dynamic, dynamic, 4 }, core::dtype::kFloat16);
    builder.AddInput("indices", { dynamic, dynamic, 4 }, core::dtype::kInt64);
    builder.AddOutput("y", { dynamic, dynamic, 4 }, core::dtype::kFloat16);
    builder.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" }).AddAttribute("axis", 1);

    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

    std::vector<TensorMap> frames;
    std::vector<Tensor>    expected;
    for (int64_t b : { 1, 3, 2 }) {
        const Dims   data_shape{ b, 5, 4 };
        const Dims   idx_shape{ b, 2, 4 };
        const auto   data  = MakeBytePatternTensor(core::dtype::kFloat16, data_shape, static_cast<uint8_t>(11 + b));
        const size_t count = static_cast<size_t>(core::ShapeSize(idx_shape));
        std::vector<int64_t> idx_vals(count);
        std::vector<double>  idx_doubles(count);
        for (size_t i = 0; i < count; ++i) {
            idx_vals[i]    = static_cast<int64_t>((i + b) % 10) - 5;
            idx_doubles[i] = static_cast<double>(idx_vals[i]);
        }
        expected.push_back(ReferenceGatherElements(data, idx_shape, idx_vals, 1));
        frames.push_back({
            { "data", data },
            { "indices", MakeTensor(core::dtype::kInt64, idx_shape, idx_doubles) }
        });
    }

    const auto results = RunGraphSequence(std::move(graph), frames, {}, 3, "gather_elements");
    ASSERT_EQ(results.size(), expected.size());
    for (size_t i = 0; i < results.size(); ++i) {
        EXPECT_EQ(results[i].at("y").shape, expected[i].shape);
        EXPECT_EQ(results[i].at("y").bytes, expected[i].bytes);
    }
}

TEST(OperatorGatherElementsEdge, EmptyOutputSucceeds) {
    GraphBuilder builder("gather_elements_empty");
    builder.AddInput("data", { 2, 4, 3 }, core::dtype::kFloat32);
    builder.AddInput("indices", { 2, 0, 3 }, core::dtype::kInt64);
    builder.AddOutput("y", { 2, 0, 3 }, core::dtype::kFloat32);
    builder.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" }).AddAttribute("axis", 1);

    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "data", MakeBytePatternTensor(core::dtype::kFloat32, { 2, 4, 3 }, 5) },
                                     { "indices", Tensor{ core::dtype::kInt64, { 2, 0, 3 }, {} } }
    },
                                 {}, 2, "gather_elements");
    EXPECT_EQ(actual.at("y").shape, (Dims{ 2, 0, 3 }));
    EXPECT_TRUE(actual.at("y").bytes.empty());
}

TEST(OperatorGatherElementsEdge, EmptyInitializerWithNonemptyTrailingAxis) {
    GraphBuilder builder("empty_indices_initializer");
    builder.AddInput("data", { 2, 4, 3 }, core::dtype::kFloat32);
    builder.AddInitializer("indices", { 2, 0, 3 }, core::dtype::kInt64);
    builder.AddOutput("y", { 2, 0, 3 }, core::dtype::kFloat32);
    builder.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" }).AddAttribute("axis", 1);
    auto outputs = RunGraph(builder.Build(),
                            {
                                { "data", MakeBytePatternTensor(core::dtype::kFloat32, { 2, 4, 3 }, 5) }
    },
                            { { "indices", Tensor{ core::dtype::kInt64, { 2, 0, 3 }, {} } } }, 2, "gather_elements");
    EXPECT_EQ(outputs.at("y").shape, (Dims{ 2, 0, 3 }));
    EXPECT_TRUE(outputs.at("y").bytes.empty());
}

TEST(OperatorGatherElementsError, OutOfBoundsIndicesThrowNoSilentClamp) {
    for (const double bad_idx : { 4.0, -5.0 }) {
        // Runtime OOB index
        {
            GraphBuilder builder("ge_oob_runtime");
            builder.AddInput("data", { 2, 4 }, core::dtype::kFloat32);
            builder.AddInput("indices", { 2, 2 }, core::dtype::kInt64);
            builder.AddOutput("y", { 2, 2 }, core::dtype::kFloat32);
            builder.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" }).AddAttribute("axis", 1);
            EXPECT_ANY_THROW(
                RunGraph(builder.Build(),
                         {
                             { "data",    MakeBytePatternTensor(core::dtype::kFloat32, { 2, 4 }, 1)                     },
                             { "indices", MakeTensor(core::dtype::kInt64,              { 2, 2 }, { 0, bad_idx, 1, -1 }) }
            },
                         {}, 2));
        }
        // Constant OOB index
        {
            GraphBuilder builder("ge_oob_const");
            TensorMap    initializers;
            builder.AddInput("data", { 2, 4 }, core::dtype::kFloat32);
            builder.AddOutput("y", { 2, 2 }, core::dtype::kFloat32);
            AddInitializer(builder, initializers, "indices", core::dtype::kInt32, { 2, 2 }, { 0, bad_idx, 1, -1 });
            builder.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" }).AddAttribute("axis", 1);
            EXPECT_ANY_THROW(RunGraph(builder.Build(),
                                      {
                                          { "data", MakeBytePatternTensor(core::dtype::kFloat32, { 2, 4 }, 1) }
            },
                                      initializers, 2));
        }
    }
}

TEST(OperatorGatherElementsCapability, RejectsInvalidIndexTypeOrRankMismatch) {
    // Non-integer indices rejected
    {
        GraphBuilder builder("ge_bad_idx_dtype");
        builder.AddInput("data", { 2, 4 }, core::dtype::kFloat32);
        builder.AddInput("indices", { 2, 2 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 2 }, core::dtype::kFloat32);
        builder.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" }).AddAttribute("axis", 1);
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph));
    }
    // Rank mismatch rejected
    {
        GraphBuilder builder("ge_rank_mismatch");
        builder.AddInput("data", { 2, 4, 3 }, core::dtype::kFloat32);
        builder.AddInput("indices", { 2, 4 }, core::dtype::kInt64);
        builder.AddOutput("y", { 2, 4 }, core::dtype::kFloat32);
        builder.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" }).AddAttribute("axis", 1);
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph));
    }
}

}  // namespace
}  // namespace spacemit::test
