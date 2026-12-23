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
            // Out-of-place ConvAdd keeps Conv+bias in real units until the final Q.
            // c=(5-3)*.125*.5+.0625=.1875; final Q is round(1.5)-8=-6.
            // Materializing the intermediate Conv Q instead would produce -8.
            // Fractional case: preclip max=(127+3)/1024=.126953125;
            // add .125, final Q=round(2.015625)-8=-6. Reading integer clip
            // fields instead makes preclip max zero and incorrectly yields -7.
            ExpectTensorNear(output.at("y"), core::dtype::kInt8, yshape, std::vector<double>(75, test.expected), 0);
        }
    }
}

TEST(OperatorConvAdd, PreservesExportedAndGraphInputResidual) {
    struct Case {
        int64_t h, w, ic, oc;
        bool    self_residual;
    };

    // Exercises HP (ic<=256, multi-tile M/N) and ordinary (ic>256) paths,
    // including direct graph-input residual and feature == residual.
    const Case cases[]{
        { 5, 7, 37,  37, true  },
        { 5, 7, 19,  35, false },
        { 4, 5, 257, 35, false }
    };
    for (const auto & test : cases) {
        SCOPED_TRACE(test.ic);
        SCOPED_TRACE(test.self_residual);
        for (int64_t workers : { 1, 4 }) {
            SCOPED_TRACE(workers);
            GraphBuilder  b("operator_conv_add_oop");
            TensorMap     constants;
            const Dims    xshape{ 1, test.h, test.w, test.ic };
            const Dims    yshape{ 1, test.h, test.w, test.oc };
            const int64_t m = test.h * test.w;
            b.AddInput("x", xshape, core::dtype::kInt8);
            if (!test.self_residual) {
                b.AddInput("r", yshape, core::dtype::kInt8);
            }
            std::vector<double> weight(test.oc * test.ic, 0);
            for (int64_t oc = 0; oc < test.oc; ++oc) {
                weight[oc * test.ic + (oc % test.ic)] = 1;
            }
            AddInitializer(b, constants, "w", core::dtype::kInt8, { test.oc, test.ic, 1, 1 }, weight);
            AddInitializer(b, constants, "bias", core::dtype::kFloat32, { test.oc },
                           std::vector<double>(test.oc, .0625));
            const auto encoding = [&](const std::string & name, double scale, double zero) {
                AddInitializer(b, constants, name + "s", core::dtype::kFloat32, {}, { scale });
                AddInitializer(b, constants, name + "z", core::dtype::kInt8, {}, { zero });
            };
            encoding("x", .125, 3);
            encoding("w", .5, 0);
            encoding("c", .5, -3);
            encoding("r", .125, 7);
            encoding("y", .125, -8);
            b.AddTensor("xdq", xshape, core::dtype::kFloat32);
            b.AddTensor("wdq", { test.oc, test.ic, 1, 1 }, core::dtype::kFloat32);
            for (const auto * name : { "conv_real", "conv_decoded", "sum" }) {
                b.AddTensor(name, yshape, core::dtype::kFloat32);
            }
            b.AddTensor("conv_q", yshape, core::dtype::kInt8);
            b.AddOutput("y", yshape, core::dtype::kInt8);
            b.AddOutput("residual_out", yshape, core::dtype::kInt8);
            b.AddNode("decode_x", "DequantizeLinear", { "x", "xs", "xz" }, { "xdq" });
            b.AddNode("decode_w", "DequantizeLinear", { "w", "ws", "wz" }, { "wdq" });
            auto & conv     = b.AddNode("conv", "Conv", { "xdq", "wdq", "bias" }, { "conv_real" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            b.AddNode("encode_conv", "QuantizeLinear", { "conv_real", "cs", "cz" }, { "conv_q" });
            b.AddNode("decode_conv", "DequantizeLinear", { "conv_q", "cs", "cz" }, { "conv_decoded" });
            if (test.self_residual) {
                b.AddNode("add", "Add", { "conv_decoded", "xdq" }, { "sum" });
                b.AddNode("keep_residual", "Identity", { "x" }, { "residual_out" });
            } else {
                b.AddTensor("residual_decoded", yshape, core::dtype::kFloat32);
                b.AddNode("decode_residual", "DequantizeLinear", { "r", "rs", "rz" }, { "residual_decoded" });
                b.AddNode("add", "Add", { "conv_decoded", "residual_decoded" }, { "sum" });
                b.AddNode("keep_residual", "Identity", { "r" }, { "residual_out" });
            }
            b.AddNode("encode_output", "QuantizeLinear", { "sum", "ys", "yz" }, { "y" });
            std::vector<double> x_vals(m * test.ic);
            for (size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = static_cast<double>(static_cast<int>(i % 7) - 1);
            }
            std::vector<double> r_vals(m * test.oc);
            for (size_t i = 0; i < r_vals.size(); ++i) {
                r_vals[i] = test.self_residual ? x_vals[i] : static_cast<double>(static_cast<int>(i % 9) + 3);
            }
            TensorMap inputs{
                { "x", MakeTensor(core::dtype::kInt8, xshape, x_vals) }
            };
            if (!test.self_residual) {
                inputs.emplace("r", MakeTensor(core::dtype::kInt8, yshape, r_vals));
            }
            const auto output = RunGraph(b.Build(), inputs, constants, workers);
            ExpectTensorNear(output.at("residual_out"), core::dtype::kInt8, yshape, r_vals, 0);
            std::vector<double> expected(m * test.oc);
            const double        r_scale = .125;
            const double        r_zp    = test.self_residual ? 3.0 : 7.0;
            for (int64_t row = 0; row < m; ++row) {
                for (int64_t oc = 0; oc < test.oc; ++oc) {
                    const double x_v             = (x_vals[row * test.ic + (oc % test.ic)] - 3.0) * .125;
                    const double c_v             = x_v * .5 + .0625;
                    const double r_v             = (r_vals[row * test.oc + oc] - r_zp) * r_scale;
                    const double q               = std::clamp(std::nearbyint((c_v + r_v) / .125) - 8.0, -128.0, 127.0);
                    expected[row * test.oc + oc] = q;
                }
            }
            ExpectTensorNear(output.at("y"), core::dtype::kInt8, yshape, expected, 1);
        }
    }
}
}  // namespace spacemit::test
