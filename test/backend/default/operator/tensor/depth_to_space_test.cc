// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
class OperatorDepthToSpace : public ::testing::TestWithParam<std::tuple<DType, std::string, bool>> {};

TEST_P(OperatorDepthToSpace, PreservesBitsThroughDcrAndCrdChannelMapping) {
    const auto [dtype, mode, nhwc] = GetParam();
    const Dims   input_shape       = nhwc ? Dims{ 2, 2, 3, 12 } : Dims{ 2, 12, 2, 3 };
    const Dims   output_shape      = nhwc ? Dims{ 2, 4, 6, 3 } : Dims{ 2, 3, 4, 6 };
    GraphBuilder builder("depth_to_space");
    builder.AddInput("x", input_shape, dtype);
    builder.AddOutput("y", output_shape, dtype);
    auto & node = builder.AddNode("rearrange", "DepthToSpace", { "x" }, { "y" });
    node.AddAttribute("blocksize", 2);
    node.AddAttribute("mode", mode);
    if (nhwc) {
        node.OpDomain() = framework::kMSInternalNHWCDomain;
    }
    const auto input    = MakeBytePatternTensor(dtype, input_shape, 19);
    auto       expected = MakeBytePatternTensor(dtype, output_shape);
    const auto bytes    = core::DTypeBytes(dtype);
    for (int n = 0; n < 2; ++n) {
        for (int h = 0; h < 4; ++h) {
            for (int w = 0; w < 6; ++w) {
                for (int c = 0; c < 3; ++c) {
                    const int offset = (h % 2) * 2 + w % 2;
                    const int ic     = mode == "DCR" ? offset * 3 + c : c * 4 + offset;
                    const int src =
                        nhwc ? ((n * 2 + h / 2) * 3 + w / 2) * 12 + ic : ((n * 12 + ic) * 2 + h / 2) * 3 + w / 2;
                    const int dst = nhwc ? ((n * 4 + h) * 6 + w) * 3 + c : ((n * 3 + c) * 4 + h) * 6 + w;
                    std::memcpy(expected.bytes.data() + dst * bytes, input.bytes.data() + src * bytes, bytes);
                }
            }
        }
    }
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 {}, 3);
    EXPECT_EQ(actual.at("y").shape, output_shape);
    EXPECT_EQ(actual.at("y").bytes, expected.bytes);
}

INSTANTIATE_TEST_SUITE_P(SourceGraphs,
                         OperatorDepthToSpace,
                         ::testing::Combine(::testing::Values(core::dtype::kFloat32,
                                                              core::dtype::kFloat16,
                                                              core::dtype::kInt8,
                                                              core::dtype::kUInt8,
                                                              core::dtype::kInt32),
                                            ::testing::Values("DCR", "CRD"),
                                            ::testing::Bool()));
}  // namespace
}  // namespace spacemit::test
