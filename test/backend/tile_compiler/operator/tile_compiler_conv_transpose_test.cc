// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <vector>

#include "paddle/frontend/passes_frontend_common.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "tile_compiler_e2e_test_utils.h"
#include "tile_compiler_test_utils.h"

namespace onnxruntime::spacemit {
namespace {

using test_helpers::E2EModelRunner;

struct TransposeGeometryCase {
    const char *         name;
    std::vector<int64_t> kernel, strides;
};

const TransposeGeometryCase kTransposeGeometryCases[] = {
    { "K2S2",     { 2, 2 }, { 2, 2 } },
    { "K3S3",     { 3, 3 }, { 3, 3 } },
    { "K4S4",     { 4, 4 }, { 4, 4 } },
    { "K8S8",     { 8, 8 }, { 8, 8 } },
    { "K1X4S1X1", { 1, 4 }, { 1, 1 } },
    { "K1X8S1X8", { 1, 8 }, { 1, 8 } },
};

void CheckConvTranspose(const ConvTransposeSpec & spec, ModelPrecision precision, bool rebind_bias = false) {
    const auto dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                           ::spacemit::core::SpineDType::kFloat32;
    const auto ic = spec.groups * spec.input_channels_per_group, oc = spec.groups * spec.output_channels_per_group;
    auto input_bytes  = test_helpers::PatternBuffer(spec.batch * spec.height * spec.width * ic, dtype, -0.5f, 0.5f);
    auto weight_bytes = test_helpers::PatternBuffer(
        ic * spec.output_channels_per_group * spec.kernel[0] * spec.kernel[1], dtype, -0.25f, 0.25f, 7);
    auto       bias_bytes = test_helpers::PatternBuffer(oc, dtype, -0.25f, 0.125f, 3);
    const auto input      = test_helpers::BufferToFloat(input_bytes, dtype);
    const auto weight     = test_helpers::BufferToFloat(weight_bytes, dtype);
    const auto bias       = spec.bias ? test_helpers::BufferToFloat(bias_bytes, dtype) : std::vector<float>();
    test_helpers::InitializerData constants{
        { "w", weight_bytes }
    };
    test_helpers::InitializerData inputs{
        { "x", input_bytes }
    };
    if (spec.bias) {
        (spec.runtime_bias ? inputs : constants)["bias"] = bias_bytes;
    }
    std::vector<uint8_t> first_output;
    for (const int threads : { 1, 4 }) {
        SCOPED_TRACE(threads);
        auto           graph    = BuildConvTranspose(precision, spec);
        const auto     shape    = graph->GetGraphOutputs()[0]->Dim();
        const auto     expected = ConvTransposeScatterReference(spec, shape, precision, input, weight, bias);
        E2EModelRunner runner(std::move(graph), precision, true, threads, "", constants, inputs);
        ASSERT_TRUE(runner.IsSingleCinnRegion());
        runner.RebindOutputBuffers(0xff);
        runner.Predict();
        ASSERT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(), expected,
                                                 precision == ModelPrecision::kF16 ? 2e-3f : 2e-6f, 1e-5f));
        if (threads == 1) {
            first_output = runner.OutputBytes();
        } else {
            EXPECT_EQ(runner.OutputBytes(), first_output) << "output ownership must make worker count irrelevant";
        }

        if (rebind_bias) {
            auto changed = test_helpers::PatternBuffer(oc, dtype, 0.5f, 0.75f, 8);
            runner.RebindInputBuffer("bias", changed);
            runner.RebindOutputBuffers(0xff);
            runner.Predict();
            const auto expected_changed = ConvTransposeScatterReference(spec, shape, precision, input, weight,
                                                                        test_helpers::BufferToFloat(changed, dtype));
            EXPECT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(), expected_changed,
                                                     precision == ModelPrecision::kF16 ? 2e-3f : 2e-6f, 1e-5f));
        }
    }
}

TEST(TileCompilerConvTransposePackTest, SingleInputChannelHasTypedReadablePad) {
    ConvTransposeSpec spec;
    spec.input_channels_per_group  = 1;
    spec.output_channels_per_group = 3;
    spec.kernel                    = { 2, 2 };
    spec.strides                   = { 2, 2 };
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        CheckConvTranspose(spec, precision);
    }
}

TEST(TileCompilerConvTransposePrecisionTest, HalfReductionRoundsOnceAfterFullK) {
    ConvTransposeSpec spec;
    spec.batch = spec.height = spec.width = spec.groups = spec.output_channels_per_group = 1;
    spec.input_channels_per_group                                                        = 9;
    spec.kernel = spec.strides = { 1, 1 };
    spec.bias                  = false;
    const auto encode          = [](const std::vector<float> & values) {
        std::vector<uint8_t> bytes(values.size() * sizeof(uint16_t));
        for (size_t i = 0; i < values.size(); ++i) {
            const uint16_t half = Ort::Float16_t(values[i]).val;
            std::memcpy(bytes.data() + i * sizeof(half), &half, sizeof(half));
        }
        return bytes;
    };
    // Cancellation crosses a KB=8 boundary. Rounding an intermediate K block
    // into the FP16 col would lose the unit term and incorrectly produce zero.
    E2EModelRunner runner(BuildConvTranspose(ModelPrecision::kF16, spec), ModelPrecision::kF16, true, 1, "",
                          {
                              { "w", encode(std::vector<float>(9, 1.0f)) }
    },
                          { { "x", encode({ 2048.0f, 1.0f, 0, 0, 0, 0, 0, 0, -2048.0f }) } });
    ASSERT_TRUE(runner.IsSingleCinnRegion());
    runner.Predict();
    EXPECT_EQ(runner.OutputFloats(), std::vector<float>{ 1.0f });
}

TEST(TileCompilerConvTransposeQuantizationTest, PreparedWeightsPreserveQdqAndRuntimeInputAcrossOverlaps) {
    ConvTransposeSpec spec;
    spec.kernel       = { 1, 4 };
    spec.strides      = { 1, 1 };
    spec.pads         = { 0, 1, 0, 1 };
    const auto ic     = spec.groups * spec.input_channels_per_group;
    const auto oc     = spec.groups * spec.output_channels_per_group;
    const auto encode = [](const auto & values) {
        std::vector<uint8_t> bytes(values.size() * sizeof(values[0]));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        return bytes;
    };
    const float         input_scale = 0.125f, output_scale = 0.0625f;
    const int8_t        input_zp = -9, output_zp = 7;
    std::vector<float>  scales(spec.output_channels_per_group);
    std::vector<int8_t> zero_points(scales.size());
    for (size_t c = 0; c < scales.size(); ++c) {
        scales[c]      = 0.03125f * (c + 1);
        zero_points[c] = static_cast<int8_t>(static_cast<int>(c % 3) - 2);
    }
    std::vector<int8_t> codes(ic * spec.output_channels_per_group * spec.kernel[0] * spec.kernel[1]);
    std::vector<float>  weights(codes.size());
    for (size_t i = 0; i < codes.size(); ++i) {
        const auto c = (i / (spec.kernel[0] * spec.kernel[1])) % scales.size();
        codes[i]     = static_cast<int8_t>(static_cast<int>(i % 13) - 6);
        weights[i]   = (static_cast<int>(codes[i]) - zero_points[c]) * scales[c];
    }
    auto       bias_bytes = test_helpers::PatternBuffer(oc, ::spacemit::core::SpineDType::kFloat32, -0.0625f, 0.1875f);
    const auto bias       = test_helpers::BufferToFloat(bias_bytes, ::spacemit::core::SpineDType::kFloat32);
    test_helpers::InitializerData constants{
        { "w_q",       encode(codes)                              },
        { "w_scale",   encode(scales)                             },
        { "w_zp",      encode(zero_points)                        },
        { "x_scale",   encode(std::vector<float>{ input_scale })  },
        { "x_zp",      encode(std::vector<int8_t>{ input_zp })    },
        { "out_scale", encode(std::vector<float>{ output_scale }) },
        { "out_zp",    encode(std::vector<int8_t>{ output_zp })   },
        { "bias",      bias_bytes                                 }
    };
    const auto         initial = test_helpers::PatternBuffer(spec.batch * spec.height * spec.width * ic,
                                                             ::spacemit::core::SpineDType::kFloat32, -0.9375f, 1.0625f);
    std::vector<float> first_output;
    for (const int threads : { 1, 4 }) {
        SCOPED_TRACE(threads);
        auto           graph = BuildConvTranspose(ModelPrecision::kQdqInt8, spec);
        const auto     shape = graph->GetGraphOutputs().front()->Dim();
        E2EModelRunner runner(std::move(graph), ModelPrecision::kQdqInt8, true, threads, "", constants,
                              {
                                  { "x", initial }
        });
        ASSERT_TRUE(runner.IsSingleCinnRegion());
        for (const size_t phase : { 0U, 7U }) {
            auto input_bytes =
                test_helpers::PatternBuffer(spec.batch * spec.height * spec.width * ic,
                                            ::spacemit::core::SpineDType::kFloat32, -0.9375f, 1.0625f, phase);
            auto input = test_helpers::BufferToFloat(input_bytes, ::spacemit::core::SpineDType::kFloat32);
            for (auto & value : input) {
                value = (static_cast<int>(test_helpers::ReferenceQuantizeNormalized(value / input_scale, input_zp)) -
                         input_zp) *
                        input_scale;
            }
            auto expected = ConvTransposeScatterReference(spec, shape, ModelPrecision::kF32, input, weights, bias);
            for (auto & value : expected) {
                value = (static_cast<int>(test_helpers::ReferenceQuantizeNormalized(value / output_scale, output_zp)) -
                         output_zp) *
                        output_scale;
            }
            runner.RebindInputBuffer("x", input_bytes);
            runner.RebindOutputBuffers(0xff);
            runner.Predict();
            EXPECT_EQ(runner.OutputFloats(), expected)
                << "QDQ boundaries must survive; only constant weight DQ may run in module_init";
            if (phase == 0) {
                if (threads == 1) {
                    first_output = expected;
                } else {
                    EXPECT_EQ(runner.OutputFloats(), first_output);
                }
            } else {
                EXPECT_NE(expected, first_output) << "rebinding must exercise runtime activation DQ";
            }
        }
    }
}

template <typename T> std::vector<uint8_t> ConvTransposeBytes(const std::vector<T> & values) {
    std::vector<uint8_t> bytes(values.size() * sizeof(T));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

// Independent logical input/tap scatter, with a wider integer accumulator.
std::vector<float> NativeTransposeReference(const ConvTransposeSpec &           s,
                                            const ::spacemit::core::SpineDims & shape,
                                            const std::vector<int8_t> &         input,
                                            const std::vector<int8_t> &         weight,
                                            const std::vector<float> &          scales,
                                            const std::vector<float> &          bias) {
    const auto           icg = s.input_channels_per_group, ocg = s.output_channels_per_group;
    const auto           ic = icg * s.groups, oc = ocg * s.groups, oh = shape[1], ow = shape[2];
    std::vector<int64_t> sums(s.batch * oh * ow * oc);
    for (int64_t n = 0; n < s.batch; ++n) {
        for (int64_t ih = 0; ih < s.height; ++ih) {
            for (int64_t iw = 0; iw < s.width; ++iw) {
                for (int64_t g = 0; g < s.groups; ++g) {
                    for (int64_t ci = 0; ci < icg; ++ci) {
                        const int64_t x = int64_t(input[((n * s.height + ih) * s.width + iw) * ic + g * icg + ci]) + 9;
                        for (int64_t kh = 0; kh < s.kernel[0]; ++kh) {
                            for (int64_t kw = 0; kw < s.kernel[1]; ++kw) {
                                const auto h = ih * s.strides[0] - s.pads[0] + kh * s.dilations[0];
                                const auto w = iw * s.strides[1] - s.pads[1] + kw * s.dilations[1];
                                if (h < 0 || h >= oh || w < 0 || w >= ow) {
                                    continue;
                                }
                                for (int64_t co = 0; co < ocg; ++co) {
                                    const auto wi = (((g * icg + ci) * ocg + co) * s.kernel[0] + kh) * s.kernel[1] + kw;
                                    sums[((n * oh + h) * ow + w) * oc + g * ocg + co] += x * weight[wi];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    std::vector<float> result(sums.size());
    for (size_t i = 0; i < sums.size(); ++i) {
        const auto     c          = i % oc;
        const float    scale      = (0.0625f * scales[c % ocg]) / 0.125f;
        volatile float product    = static_cast<float>(sums[i]) * scale;
        const float    normalized = product + bias[c] / 0.125f;
        const auto     code       = test_helpers::ReferenceQuantizeNormalized(normalized, 7);
        result[i]                 = (static_cast<int>(code) - 7) * 0.125f;
    }
    return result;
}

class TileCompilerNativeConvTransposeTest : public ::testing::TestWithParam<int> {};

TEST_P(TileCompilerNativeConvTransposeTest, IntegerScatterPreservesGroupsTailsAndFinalEncoding) {
    const auto &      geometry = kTransposeGeometryCases[GetParam() % 6];
    ConvTransposeSpec s;
    s.batch                     = 2;
    s.height                    = 2;
    s.width                     = 19;
    s.groups                    = 2;
    s.input_channels_per_group  = 17;
    s.output_channels_per_group = 35;
    s.kernel                    = geometry.kernel;
    s.strides                   = geometry.strides;
    s.pads                      = { 0, 1, 0, 0 };
    s.output_padding            = { s.strides[0] > 1 ? 1 : 0, s.strides[1] > 1 ? 1 : 0 };
    if (GetParam() == 6) {
        s.dilations = { 2, 2 };
    }  // non-coprime stride/dilation, holes and overlap
    s.runtime_bias         = GetParam() == 4;
    const auto          ic = s.groups * s.input_channels_per_group, oc = s.groups * s.output_channels_per_group;
    std::vector<float>  scales(s.output_channels_per_group), bias(oc);
    std::vector<int8_t> weights(ic * s.output_channels_per_group * s.kernel[0] * s.kernel[1]);
    for (size_t c = 0; c < scales.size(); ++c) {
        scales[c] = (1 + c % 5) * 0.03125f;
    }
    for (size_t c = 0; c < bias.size(); ++c) {
        bias[c] = (static_cast<int>(c % 7) - 3) * 0.0625f;
    }
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = static_cast<int>((i * 5 + i / 17) % 19) - 9;
    }
    test_helpers::InitializerData constants{
        { "w_q", ConvTransposeBytes(weights) },
        { "w_scale", ConvTransposeBytes(scales) },
        { "w_zp", ConvTransposeBytes(std::vector<int8_t>(scales.size(), 0)) },
        { "x_scale", ConvTransposeBytes(std::vector<float>{ 0.0625f }) },
        { "x_zp", ConvTransposeBytes(std::vector<int8_t>{ -9 }) },
        { "out_scale", ConvTransposeBytes(std::vector<float>{ 0.125f }) },
        { "out_zp", ConvTransposeBytes(std::vector<int8_t>{ 7 }) }
    };
    if (!s.runtime_bias) {
        constants["bias"] = ConvTransposeBytes(bias);
    }
    std::vector<float> first;
    for (int threads : { 1, 4 }) {
        SCOPED_TRACE(threads);
        auto graph    = BuildConvTranspose(ModelPrecision::kQdqInt8, s);
        auto imported = ::cinn::tile_compiler::SpineGraphImporter::Import(*graph, constants);
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        size_t native = 0;
        for (auto & op : *imported.program->block()) {
            if (op.name() != "pd_op.conv2d_transpose") {
                continue;
            }
            ASSERT_EQ(op.num_operands(), 9U);
            ASSERT_EQ(op.attribute<::pir::StrAttribute>("precision").AsString(), "int8");
            ASSERT_TRUE(op.result(0).type().cast<::pir::DenseTensorType>().dtype().isa<::pir::Int8Type>());
            ++native;
        }
        ASSERT_EQ(native, 1U) << "floating fallback must not fake a native pass";
        const auto                    shape = graph->GetGraphOutputs().front()->Dim();
        const auto                    count = s.batch * s.height * s.width * ic;
        test_helpers::InitializerData inputs{
            { "x", ConvTransposeBytes(std::vector<float>(count)) }
        };
        if (s.runtime_bias) {
            inputs["bias"] = ConvTransposeBytes(bias);
        }
        E2EModelRunner runner(std::move(graph), ModelPrecision::kQdqInt8, true, threads, "", constants, inputs);
        ASSERT_TRUE(runner.IsSingleCinnRegion());
        for (size_t phase : { 0U, 7U }) {
            std::vector<int8_t> codes(count);
            std::vector<float>  real(count), active_bias = bias;
            for (size_t i = 0; i < codes.size(); ++i) {
                codes[i] = static_cast<int>(((i + phase) * 37) % 256) - 128;
                real[i]  = (static_cast<int>(codes[i]) + 9) * 0.0625f;
            }
            if (s.runtime_bias && phase) {
                for (auto & b : active_bias) {
                    b += 0.25f;
                }
            }
            auto input_bytes = ConvTransposeBytes(real), bias_bytes = ConvTransposeBytes(active_bias);
            runner.RebindInputBuffer("x", input_bytes);
            if (s.runtime_bias) {
                runner.RebindInputBuffer("bias", bias_bytes);
            }
            runner.RebindOutputBuffers(0xff);
            runner.Predict();
            const auto expected = NativeTransposeReference(s, shape, codes, weights, scales, active_bias);
            EXPECT_EQ(runner.OutputFloats(), expected);
            if (!phase) {
                if (threads == 1) {
                    first = expected;
                } else {
                    EXPECT_EQ(runner.OutputFloats(), first);
                }
            } else {
                EXPECT_NE(expected, first);
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(RequiredNativeGeometry,
                         TileCompilerNativeConvTransposeTest,
                         ::testing::Values(0, 1, 2, 3, 4, 5, 6));

class TileCompilerE2EConvTransposeTest : public ::testing::TestWithParam<std::tuple<int, ModelPrecision>> {};

TEST_P(TileCompilerE2EConvTransposeTest, GroupTailsAndOutputPaddingMatchScatter) {
    const auto &      geometry = kTransposeGeometryCases[std::get<0>(GetParam())];
    ConvTransposeSpec spec;
    spec.kernel         = geometry.kernel;
    spec.strides        = geometry.strides;
    spec.pads           = { 0, 1, 0, 0 };
    spec.output_padding = { spec.strides[0] > 1 ? 1 : 0, spec.strides[1] > 1 ? 1 : 0 };
    CheckConvTranspose(spec, std::get<1>(GetParam()));
}

INSTANTIATE_TEST_SUITE_P(RequiredGeometry,
                         TileCompilerE2EConvTransposeTest,
                         ::testing::Combine(::testing::Values(0, 1, 2, 3, 4, 5),
                                            ::testing::Values(ModelPrecision::kF32, ModelPrecision::kF16)),
                         [](const ::testing::TestParamInfo<TileCompilerE2EConvTransposeTest::ParamType> & info) {
                             return std::string(kTransposeGeometryCases[std::get<0>(info.param)].name) +
                                    (std::get<1>(info.param) == ModelPrecision::kF16 ? "Float16" : "Float32");
                         });

TEST(TileCompilerConvTransposeRuntimeBiasTest, OverlappingTapsFinalizeOnceAndReadReboundBias) {
    ConvTransposeSpec spec;
    spec.kernel                    = { 1, 4 };
    spec.strides                   = { 1, 1 };
    spec.input_channels_per_group  = 9;
    spec.output_channels_per_group = 35;
    spec.runtime_bias              = true;
    spec.activation                = "Clip";
    spec.activation_params         = { -0.125f, 0.5f };
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        CheckConvTranspose(spec, precision, true);
    }
}

TEST(TileCompilerConvTransposeCommonTest, DilatedAsymmetricDomainHasNoImplicitBiasOrClipping) {
    ConvTransposeSpec spec;
    spec.kernel         = { 2, 3 };
    spec.strides        = { 2, 2 };
    spec.dilations      = { 2, 3 };
    spec.pads           = { 1, 2, 0, 1 };
    spec.output_padding = { 1, 1 };
    spec.bias           = false;
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        CheckConvTranspose(spec, precision);
    }
}

TEST(TileCompilerConvTransposeOutputShapeTest, ExplicitExtendedDomainKeepsContributionsAtOriginalOrigin) {
    ConvTransposeSpec spec;
    spec.output_shape = { 11, 18 };
    spec.pads         = { 1, 2, 1, 2 };  // ignored when output_shape is present.
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        CheckConvTranspose(spec, precision);
    }
}

TEST(TileCompilerConvTransposeOutputShapeTest, SamePaddingRetainsOnnxStrideExpandedDomain) {
    ConvTransposeSpec spec;
    spec.kernel   = { 1, 1 };
    spec.strides  = { 2, 2 };
    spec.auto_pad = "SAME_UPPER";
    // ONNX specifies output=input*stride even when the natural contribution
    // extent is smaller. The remaining cells must still receive bias.
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        CheckConvTranspose(spec, precision);
    }
}

}  // namespace
}  // namespace onnxruntime::spacemit
