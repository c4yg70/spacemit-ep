// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace spacemit::test {
namespace {
constexpr double kInputScale = 1.0 / 16;
constexpr int    kInputZero  = 3;

struct PoolCase {
    bool        global;
    bool        average;
    int         spatial_rank;
    Precision   precision;
    int         batch;
    int         spatial;
    int         channels;
    int         kernel;
    int         stride;
    int         pad;
    bool        include_pad;
    Dims        spatial_shape{}, kernel_shape{}, steps{}, padding{}, dilation{};
    bool        ceil{ false };
    std::string auto_pad{ "NOTSET" }, label{};
    bool        requantize_max{ false };
};

int64_t ElementCount(const Dims & shape) {
    return std::accumulate(shape.begin(), shape.end(), int64_t{ 1 }, std::multiplies<int64_t>());
}

struct PoolGeometry {
    Dims input, output, kernel, strides, pads, dilations;
};

PoolGeometry Geometry(const PoolCase & test) {
    const auto   rank = test.spatial_rank;
    PoolGeometry g;
    g.input     = test.spatial_shape.empty() ? Dims(rank, test.spatial) : test.spatial_shape;
    g.kernel    = test.kernel_shape.empty() ? Dims(rank, test.kernel) : test.kernel_shape;
    g.strides   = test.steps.empty() ? Dims(rank, test.stride) : test.steps;
    g.pads      = test.padding.empty() ? Dims(2 * rank, test.pad) : test.padding;
    g.dilations = test.dilation.empty() ? Dims(rank, 1) : test.dilation;
    g.output.resize(rank);
    for (int axis = 0; axis < rank; ++axis) {
        if (test.global) {
            g.output[axis] = 1;
            continue;
        }
        const auto effective = (g.kernel[axis] - 1) * g.dilations[axis] + 1;
        if (test.auto_pad == "VALID") {
            g.pads[axis] = g.pads[axis + rank] = 0;
        }
        if (test.auto_pad == "SAME_UPPER" || test.auto_pad == "SAME_LOWER") {
            g.output[axis]   = (g.input[axis] + g.strides[axis] - 1) / g.strides[axis];
            const auto total = std::max<int64_t>(0, (g.output[axis] - 1) * g.strides[axis] + effective - g.input[axis]);
            g.pads[axis]     = total / 2 + (test.auto_pad == "SAME_LOWER" ? total % 2 : 0);
            g.pads[axis + rank] = total - g.pads[axis];
        } else {
            const double steps =
                double(g.input[axis] + g.pads[axis] + g.pads[axis + rank] - effective) / g.strides[axis];
            g.output[axis] = std::max<int64_t>(0, (test.ceil ? std::ceil(steps) : std::floor(steps)) + 1);
            if (test.ceil && g.output[axis] && (g.output[axis] - 1) * g.strides[axis] >= g.input[axis] + g.pads[axis]) {
                --g.output[axis];
            }
        }
    }
    return g;
}

Dims InputShape(const PoolCase & test) {
    Dims       shape{ test.batch };
    const auto spatial = Geometry(test).input;
    shape.insert(shape.end(), spatial.begin(), spatial.end());
    shape.push_back(test.channels);
    return shape;
}

Dims OutputShape(const PoolCase & test) {
    Dims       shape{ test.batch };
    const auto spatial = Geometry(test).output;
    shape.insert(shape.end(), spatial.begin(), spatial.end());
    shape.push_back(test.channels);
    return shape;
}

std::vector<double> PoolInputs(const PoolCase & test) {
    const auto          shape          = InputShape(test);
    const auto          spatial        = Geometry(test).input;
    const auto          spatial_volume = ElementCount(spatial);
    std::vector<double> values(ElementCount(shape));
    for (int batch = 0; batch < test.batch; ++batch) {
        for (int64_t position = 0; position < spatial_volume; ++position) {
            int  coordinate_sum = 0;
            auto remaining      = position;
            for (int axis = test.spatial_rank - 1; axis >= 0; --axis) {
                coordinate_sum += (remaining % spatial[axis]) % 7;
                remaining /= spatial[axis];
            }
            for (int channel = 0; channel < test.channels; ++channel) {
                const auto centered = -32 + channel % 17 + batch * 3 + coordinate_sum;
                values[(batch * spatial_volume + position) * test.channels + channel] =
                    test.precision == Precision::StaticInt8 ? centered + kInputZero : centered * kInputScale;
            }
        }
    }
    return values;
}

std::vector<double> PoolReference(const PoolCase & test, const std::vector<double> & input) {
    const auto          output_shape  = OutputShape(test);
    const auto          output_volume = ElementCount(Dims(output_shape.begin() + 1, output_shape.end() - 1));
    const auto          geometry      = Geometry(test);
    const auto          input_volume  = ElementCount(geometry.input);
    std::vector<double> result(ElementCount(output_shape));
    const auto          real_value = [&](int64_t index) {
        return test.precision == Precision::StaticInt8 ? (input[index] - kInputZero) * kInputScale : input[index];
    };
    for (int batch = 0; batch < test.batch; ++batch) {
        for (int64_t output = 0; output < output_volume; ++output) {
            for (int channel = 0; channel < test.channels; ++channel) {
                double     accumulated = test.average ? 0 : -std::numeric_limits<double>::infinity();
                int64_t    count       = 0;
                const auto consume     = [&](int64_t position) {
                    const auto value = real_value((batch * input_volume + position) * test.channels + channel);
                    accumulated      = test.average ? accumulated + value : std::max(accumulated, value);
                    ++count;
                };
                if (test.global) {
                    for (int64_t position = 0; position < input_volume; ++position) {
                        consume(position);
                    }
                } else {
                    const auto & g = geometry;
                    Dims         coordinate(test.spatial_rank);
                    auto         cursor = output;
                    for (int axis = test.spatial_rank - 1; axis >= 0; --axis) {
                        coordinate[axis] = cursor % g.output[axis];
                        cursor /= g.output[axis];
                    }
                    int64_t declared_count = 0;
                    for (int64_t tap = 0; tap < ElementCount(g.kernel); ++tap) {
                        auto    tap_cursor = tap;
                        int64_t position = 0, stride = 1;
                        bool    valid = true, declared = true;
                        for (int axis = test.spatial_rank - 1; axis >= 0; --axis) {
                            const auto point = coordinate[axis] * g.strides[axis] - g.pads[axis] +
                                               (tap_cursor % g.kernel[axis]) * g.dilations[axis];
                            tap_cursor /= g.kernel[axis];
                            valid &= point >= 0 && point < g.input[axis];
                            declared &=
                                point >= -g.pads[axis] && point < g.input[axis] + g.pads[axis + test.spatial_rank];
                            position += point * stride;
                            stride *= g.input[axis];
                        }
                        if (valid) {
                            consume(position);
                        }
                        declared_count += declared;
                    }
                    if (test.include_pad) {
                        count = declared_count;
                    }
                }
                result[(batch * output_volume + output) * test.channels + channel] =
                    test.average ? accumulated / count : accumulated;
            }
        }
    }
    return result;
}

class OperatorPool : public ::testing::TestWithParam<PoolCase> {};

TEST_P(OperatorPool, PreservesSpatialReductionAndPaddingThroughExecutor) {
    const auto   test      = GetParam();
    const auto   dtype     = StorageType(test.precision);
    const bool   quantized = test.precision == Precision::StaticInt8;
    const auto   shape = InputShape(test), output_shape = OutputShape(test);
    const double output_scale = test.average || test.requantize_max ? 1.0 / 32 : kInputScale;
    const int    output_zero  = test.average || test.requantize_max ? -5 : kInputZero;
    const auto   input        = MakeTensor(dtype, shape, PoolInputs(test));
    GraphBuilder builder("operator_pool");
    TensorMap    initializers;
    builder.AddInput("x", shape, dtype);
    builder.AddOutput("y", output_shape, dtype);
    std::string input_name = "x", output_name = "y";
    if (quantized) {
        AddInitializer(builder, initializers, "xs", core::dtype::kFloat32, { 1 }, { kInputScale });
        AddInitializer(builder, initializers, "xz", core::dtype::kInt8, { 1 }, { kInputZero });
        AddInitializer(builder, initializers, "ys", core::dtype::kFloat32, { 1 }, { output_scale });
        AddInitializer(builder, initializers, "yz", core::dtype::kInt8, { 1 }, { static_cast<double>(output_zero) });
        builder.AddTensor("x_real", shape, core::dtype::kFloat32);
        builder.AddTensor("y_real", output_shape, core::dtype::kFloat32);
        builder.AddNode("input_dq", "DequantizeLinear", { "x", "xs", "xz" }, { "x_real" });
        input_name  = "x_real";
        output_name = "y_real";
    }
    const auto * op   = test.global ? (test.average ? "GlobalAveragePool" : "GlobalMaxPool") :
                                      (test.average ? "AveragePool" : "MaxPool");
    auto &       pool = builder.AddNode("pool", op, { input_name }, { output_name });
    pool.OpDomain()   = framework::kMSInternalNHWCDomain;
    if (!test.global) {
        const auto g    = Geometry(test);
        const auto ints = [](const Dims & v) {
            return std::vector<int>(v.begin(), v.end());
        };
        pool.AddAttribute("kernel_shape", ints(g.kernel));
        pool.AddAttribute("strides", ints(g.strides));
        pool.AddAttribute("pads", ints(test.padding.empty() ? Dims(2 * test.spatial_rank, test.pad) : test.padding));
        pool.AddAttribute("dilations", ints(g.dilations));
        pool.AddAttribute("ceil_mode", test.ceil ? 1 : 0);
        if (test.auto_pad != "NOTSET") {
            pool.AddAttribute("auto_pad", test.auto_pad);
        }
        pool.AddAttribute("count_include_pad", test.include_pad ? 1 : 0);
    }
    if (quantized) {
        builder.AddNode("output_q", "QuantizeLinear", { output_name, "ys", "yz" }, { "y" });
    }
    auto expected = PoolReference(test, Values(input));
    if (quantized) {
        for (auto & value : expected) {
            value = std::clamp(std::nearbyint(value / output_scale) + output_zero, -128.0, 127.0);
        }
    } else {
        expected = Values(MakeTensor(dtype, output_shape, expected));
    }
    const auto   output = RunGraph(builder.Build(),
                                   {
                                     { "x", input }
    },
                                   initializers);
    const double atol   = quantized ? 0 : test.precision == Precision::F16 ? 2e-3 : 1e-5;
    const double rtol   = quantized ? 0 : test.precision == Precision::F16 ? 2e-3 : 1e-4;
    ExpectTensorNear(output.at("y"), dtype, output_shape, expected, atol, rtol);
}

TEST(OperatorPoolDynamic, RedispatchesLocalRanksWithNewSpatialAndChannelExtents) {
    for (const int rank : { 1, 2, 3 }) {
        const auto   precision = rank < 3 ? Precision::F32 : Precision::F16;
        const auto   dtype     = StorageType(precision);
        const bool   average   = rank < 3;
        GraphBuilder builder("dynamic_nd_pool");
        const Dims   unknown(rank + 2, core::kSpineDynamicDim);
        builder.AddInput("x", unknown, dtype);
        builder.AddOutput("y", unknown, dtype);
        auto & pool     = builder.AddNode("pool", average ? "AveragePool" : "MaxPool", { "x" }, { "y" });
        pool.OpDomain() = framework::kMSInternalNHWCDomain;
        pool.AddAttribute("kernel_shape", std::vector<int>(rank, 3));
        pool.AddAttribute("strides", std::vector<int>(rank, 2));
        pool.AddAttribute("pads", std::vector<int>(rank * 2, 1));
        pool.AddAttribute("count_include_pad", 0);
        pool.AddAttribute("ceil_mode", rank == 2 ? 1 : 0);
        const std::vector<Dims>  sizes = rank == 1 ?
                                             std::vector<Dims>{
                                                { 7  },
                                                { 13 },
                                                { 5  }
        } :
                                         rank == 2 ? std::vector<Dims>{ { 7, 9 }, { 13, 5 }, { 5, 7 } } :
                                                     std::vector<Dims>{ { 5, 7, 9 }, { 7, 5, 11 }, { 3, 5, 7 } };
        const std::array<int, 3> channels{ 37, 65, 17 };
        std::vector<PoolCase>    cases;
        std::vector<TensorMap>   inputs;
        for (size_t frame = 0; frame < sizes.size(); ++frame) {
            PoolCase test{ false, average, rank, precision, frame == 1 ? 2 : 1, 7, channels[frame], 3, 2, 1, false };
            test.spatial_shape = sizes[frame];
            test.ceil          = rank == 2;
            cases.push_back(test);
            inputs.push_back({
                { "x", MakeTensor(dtype, InputShape(test), PoolInputs(test)) }
            });
        }
        const auto outputs = RunGraphSequence(builder.Build(), inputs, {}, 4);
        ASSERT_EQ(outputs.size(), cases.size());
        for (size_t frame = 0; frame < cases.size(); ++frame) {
            const auto & test     = cases[frame];
            auto         expected = PoolReference(test, Values(inputs[frame].at("x")));
            expected              = Values(MakeTensor(dtype, OutputShape(test), expected));
            ExpectTensorNear(outputs[frame].at("y"), dtype, OutputShape(test), expected,
                             dtype == core::dtype::kFloat16 ? 2e-3 : 1e-5,
                             dtype == core::dtype::kFloat16 ? 2e-3 : 1e-4);
        }
    }
}

std::vector<PoolCase> FastPoolCases() {
    std::vector<PoolCase> cases;
    // 1. Global 1D/2D/3D (compact 3D spatial S=7 — never S=64) across Max/Avg and 3 precisions (18 cases).
    for (auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
        for (bool average : { false, true }) {
            cases.push_back({ true, average, 1, precision, 2, 13, 37, 0, 0, 0, false });
            cases.push_back({ true, average, 2, precision, 2, 9, 37, 0, 0, 0, false });
            cases.push_back({ true, average, 3, precision, 1, 7, 19, 0, 0, 0, false });
        }
    }

    // 2. Local 2D Max & Avg (both include_pad=0 and include_pad=1) across 3 precisions & windows (15 cases).
    for (auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
        cases.push_back({ false, false, 2, precision, 1, 9, 37, 2, 2, 0, false });
        cases.push_back({ false, false, 2, precision, 2, 9, 65, 3, 2, 1, false });
        cases.push_back({ false, true, 2, precision, 1, 9, 37, 3, 1, 1, false });
        cases.push_back({ false, true, 2, precision, 2, 9, 16, 3, 2, 1, true });
        cases.push_back({ false, true, 2, precision, 1, 11, 37, 5, 2, 2, false });
    }
    // Identity window (K1S1P0).
    cases.push_back({ false, false, 2, Precision::F32, 1, 7, 16, 1, 1, 0, false });

    // 3. Local 1D/3D, Generic2D ceil, anisotropic dilated, auto_pad, and Max requant (12 cases).
    for (auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
        PoolCase p1d{
            false, precision != Precision::F16, 1, precision, 2, 13, 37, 3, 2, 1, precision == Precision::F32
        };
        p1d.label = "NdCore1D";
        cases.push_back(p1d);
        PoolCase p3d{ false, precision == Precision::F16, 3, precision, 1, 7, 19, 3, 2, 1, false };
        p3d.label = "NdCore3D";
        cases.push_back(p3d);
    }
    PoolCase generic2d{ false, true, 2, Precision::F32, 2, 7, 37, 2, 2, 0, true };
    generic2d.spatial_shape = { 7, 9 };
    generic2d.kernel_shape  = { 2, 3 };
    generic2d.padding       = { 1, 0, 0, 1 };
    generic2d.ceil          = true;
    generic2d.label         = "NdGeneric2D";
    cases.push_back(generic2d);

    PoolCase ceil1d{ false, true, 1, Precision::F32, 2, 7, 37, 3, 2, 0, true };
    ceil1d.padding = { 1, 0 };
    ceil1d.ceil    = true;
    ceil1d.label   = "NdCeilDeclaredPad";
    cases.push_back(ceil1d);

    PoolCase dilated{ false, true, 3, Precision::F32, 1, 7, 19, 3, 1, 0, false };
    dilated.spatial_shape = { 5, 7, 9 };
    dilated.kernel_shape  = { 2, 3, 2 };
    dilated.steps         = { 2, 1, 2 };
    dilated.padding       = { 1, 0, 2, 0, 2, 1 };
    dilated.dilation      = { 2, 1, 2 };
    dilated.label         = "NdAnisotropicDilated";
    cases.push_back(dilated);

    PoolCase upper{ false, true, 1, Precision::F16, 1, 8, 37, 3, 2, 0, false };
    upper.auto_pad = "SAME_UPPER";
    upper.label    = "NdSameUpper";
    cases.push_back(upper);

    PoolCase lower{ false, false, 3, Precision::F32, 1, 7, 19, 3, 2, 0, false };
    lower.spatial_shape = { 6, 8, 10 };
    lower.kernel_shape  = { 3, 2, 3 };
    lower.steps         = { 2, 3, 2 };
    lower.auto_pad      = "SAME_LOWER";
    lower.label         = "NdSameLower";
    cases.push_back(lower);

    PoolCase valid{ false, true, 3, Precision::F16, 1, 7, 19, 3, 2, 3, true };
    valid.spatial_shape = { 5, 7, 9 };
    valid.auto_pad      = "VALID";
    valid.label         = "NdValid";
    cases.push_back(valid);

    PoolCase encoding{ false, false, 3, Precision::StaticInt8, 1, 7, 37, 3, 2, 1, false };
    encoding.requantize_max = true;
    encoding.label          = "NdMaxEncoding";
    cases.push_back(encoding);
    return cases;
}

std::vector<PoolCase> FullPoolCases() {
    std::vector<PoolCase> cases;

    struct Profile {
        int batch, spatial, channels;
    };

    const std::vector<Profile> profiles2d{
        { 4, 7,  128 },
        { 1, 32, 16  },
        { 1, 64, 16  },
    };
    const std::vector<std::array<int, 3>> windows{
        { 3, 1, 1 },
        { 3, 2, 1 },
        { 5, 1, 2 },
    };
    for (auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
        for (bool average : { false, true }) {
            for (size_t i = 0; i < profiles2d.size(); ++i) {
                const auto & p = profiles2d[i];
                const auto & w = windows[(i + static_cast<size_t>(precision) + (average ? 1 : 0)) % windows.size()];
                cases.push_back({ false, average, 2, precision, p.batch, p.spatial, p.channels, w[0], w[1], w[2],
                                  average && i % 2 != 0 });
                // Global 2D large spatial/channel profiles.
                if (i == 0 || i == 2) {
                    cases.push_back({ true, average, 2, precision, p.batch, p.spatial, p.channels, 0, 0, 0, false });
                }
            }
            // Bounded 3D Global S=11 (never S=64!).
            cases.push_back({ true, average, 3, precision, 1, 11, 16, 0, 0, 0, false });
            // Remaining Local 1D/3D & Generic2D combos.
            PoolCase p1d{ false, average, 1, precision, 2, 32, 64, 5, 2, 2, average };
            p1d.label = "NdExt1D";
            cases.push_back(p1d);
            PoolCase p3d{ false, average, 3, precision, 1, 9, 37, 3, 2, 1, average };
            p3d.label = "NdExt3D";
            cases.push_back(p3d);
            PoolCase gen{ false, average, 2, precision, 2, 7, 37, 2, 2, 0, average && precision != Precision::F16 };
            gen.spatial_shape = { 7, 9 };
            gen.kernel_shape  = { 2, 3 };
            gen.padding       = { 1, 0, 0, 1 };
            gen.ceil          = true;
            gen.label         = "NdGeneric2D";
            cases.push_back(gen);
        }
    }
    return cases;
}

auto PoolCaseName = [](const ::testing::TestParamInfo<PoolCase> & info) {
    const auto & test = info.param;
    auto         name = std::string(test.global ? "Global" : "Local") + std::to_string(test.spatial_rank) + "D_" +
                (test.average ? "Avg_" : "Max_") + PrecisionName(test.precision) + "_B" + std::to_string(test.batch) +
                "_S" + std::to_string(test.spatial) + "_C" + std::to_string(test.channels);
    if (!test.global) {
        name += "_K" + std::to_string(test.kernel) + "S" + std::to_string(test.stride) + "P" + std::to_string(test.pad);
        if (test.average) {
            name += test.include_pad ? "_IncludePad" : "_ExcludePad";
        }
    }
    return name + (test.label.empty() ? "" : "_" + test.label);
};

INSTANTIATE_TEST_SUITE_P(Fast, OperatorPool, ::testing::ValuesIn(FastPoolCases()), PoolCaseName);
INSTANTIATE_TEST_SUITE_P(Full, OperatorPool, ::testing::ValuesIn(FullPoolCases()), PoolCaseName);
}  // namespace
}  // namespace spacemit::test
