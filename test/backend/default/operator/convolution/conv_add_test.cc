// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
TEST(OperatorConvAdd, UsesLegacyRealDomainResidualEpilogue) {
    struct Case {
        int64_t channels;
        double  conv_scale, residual, expected;
    };

    // The last case uses the existing K3 ordinary-epilogue channel policy.
    const Case cases[]{
        { 3,   .5,        0,    -6 },
        { 3,   1. / 1024, .125, -6 },
        { 257, 1. / 1024, .125, -6 }
    };
    for (const auto & test : cases) {
        SCOPED_TRACE(test.channels);
        SCOPED_TRACE(test.conv_scale);
        for (int64_t workers : { 1, 4 }) {
            SCOPED_TRACE(workers);
            GraphBuilder b("operator_conv_add");
            TensorMap    constants;
            const Dims   xshape{ 1, 3, 5, test.channels }, yshape{ 1, 3, 5, 5 };
            b.AddInput("x", xshape, core::dtype::kInt8);
            b.AddInput("residual_real", yshape, core::dtype::kFloat32);
            std::vector<double> weight(5 * test.channels, 0);
            for (int64_t oc = 0; oc < 5; ++oc) {
                weight[oc * test.channels] = 1;
            }
            AddInitializer(b, constants, "w", core::dtype::kInt8, { 5, test.channels, 1, 1 }, weight);
            AddInitializer(b, constants, "bias", core::dtype::kFloat32, { 5 }, std::vector<double>(5, .0625));
            const auto encoding = [&](const std::string & name, double scale, double zero) {
                AddInitializer(b, constants, name + "s", core::dtype::kFloat32, {}, { scale });
                AddInitializer(b, constants, name + "z", core::dtype::kInt8, {}, { zero });
            };
            encoding("x", .125, 3);
            encoding("w", .5, 0);
            encoding("c", test.conv_scale, -3);
            encoding("r", .125, 7);
            encoding("y", .125, -8);
            b.AddTensor("xdq", xshape, core::dtype::kFloat32);
            b.AddTensor("wdq", { 5, test.channels, 1, 1 }, core::dtype::kFloat32);
            for (const auto * name : { "conv_real", "conv_decoded", "residual_decoded", "sum" }) {
                b.AddTensor(name, yshape, core::dtype::kFloat32);
            }
            b.AddTensor("conv_q", yshape, core::dtype::kInt8);
            b.AddTensor("residual_q", yshape, core::dtype::kInt8);
            b.AddOutput("y", yshape, core::dtype::kInt8);
            b.AddNode("decode_x", "DequantizeLinear", { "x", "xs", "xz" }, { "xdq" });
            b.AddNode("decode_w", "DequantizeLinear", { "w", "ws", "wz" }, { "wdq" });
            auto & conv     = b.AddNode("conv", "Conv", { "xdq", "wdq", "bias" }, { "conv_real" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            b.AddNode("encode_conv", "QuantizeLinear", { "conv_real", "cs", "cz" }, { "conv_q" });
            b.AddNode("decode_conv", "DequantizeLinear", { "conv_q", "cs", "cz" }, { "conv_decoded" });
            b.AddNode("encode_residual", "QuantizeLinear", { "residual_real", "rs", "rz" }, { "residual_q" });
            b.AddNode("decode_residual", "DequantizeLinear", { "residual_q", "rs", "rz" }, { "residual_decoded" });
            b.AddNode("add", "Add", { "conv_decoded", "residual_decoded" }, { "sum" });
            b.AddNode("encode_output", "QuantizeLinear", { "sum", "ys", "yz" }, { "y" });
            const TensorMap inputs{
                { "x",             MakeTensor(core::dtype::kInt8,    xshape, std::vector<double>(15 * test.channels, 5))             },
                { "residual_real", MakeTensor(core::dtype::kFloat32, yshape, std::vector<double>(75,                 test.residual)) }
            };
            const auto output = RunGraph(b.Build(), inputs, constants, workers);
            // Legacy inplace Add keeps Conv+bias in real units until the final Q.
            // c=(5-3)*.125*.5+.0625=.1875; final Q is round(1.5)-8=-6.
            // Materializing the intermediate Conv Q instead would produce -8.
            // Fractional case: preclip max=(127+3)/1024=.126953125;
            // add .125, final Q=round(2.015625)-8=-6. Reading integer clip
            // fields instead makes preclip max zero and incorrectly yields -7.
            ExpectTensorNear(output.at("y"), core::dtype::kInt8, yshape, std::vector<double>(75, test.expected), 0);
        }
    }
}
}  // namespace spacemit::test
