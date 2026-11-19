// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
struct ResizeCase {
    int   rank;
    DType dtype;
    bool  linear, half_pixel, floor, qdq;
};

int64_t Count(const Dims & shape) {
    return std::accumulate(shape.begin(), shape.end(), int64_t(1), std::multiplies<int64_t>());
}

std::vector<double> Reference(const ResizeCase & test, const Tensor & tensor, const Dims & output) {
    const auto & input  = tensor.shape;
    auto         values = Values(tensor);
    if (test.qdq) {
        for (auto & x : values) {
            x = float(float(x - 3) * .125f);
        }
    }
    std::vector<double> result(Count(output));
    const auto          channels = input.back();
    const Dims          spatial(input.begin() + 1, input.end() - 1);
    for (int64_t index = 0; index < Count(output); ++index) {
        auto                left = index / channels;
        const auto          c    = index % channels;
        Dims                coordinate(test.rank), lower(test.rank), upper(test.rank);
        std::vector<double> weight(test.rank);
        for (int axis = test.rank - 1; axis >= 0; --axis) {
            coordinate[axis] = left % output[axis + 1];
            left /= output[axis + 1];
            const double scale  = double(output[axis + 1]) / input[axis + 1];
            const double source = test.half_pixel ? (coordinate[axis] + .5) / scale - .5 : coordinate[axis] / scale;
            const auto   lo     = int64_t(std::floor(source));
            weight[axis]        = source - lo;
            const auto clamp    = [&](int64_t x) {
                return std::clamp<int64_t>(x, 0, spatial[axis] - 1);
            };
            lower[axis] = clamp(test.linear || test.floor ? lo : lo + (weight[axis] > .5));
            upper[axis] = clamp(lo + 1);
        }
        const auto read = [&](const Dims & position) {
            int64_t offset = left;
            for (int axis = 0; axis < test.rank; ++axis) {
                offset = offset * spatial[axis] + position[axis];
            }
            return values[offset * channels + c];
        };
        double sum = 0;
        if (!test.linear) {
            sum = read(lower);
        } else {
            for (int corner = 0; corner < (1 << test.rank); ++corner) {
                auto   position = lower;
                double factor   = 1;
                for (int axis = 0; axis < test.rank; ++axis) {
                    const bool high = (corner >> (test.rank - axis - 1)) & 1;
                    if (high) {
                        position[axis] = upper[axis];
                    }
                    factor *= high ? weight[axis] : 1 - weight[axis];
                }
                sum += factor * read(position);
            }
        }
        if (test.qdq) {
            sum = std::clamp(std::nearbyint(float(sum) * 8.f) + 3.f, -128.f, 127.f);
        } else if (test.dtype == core::dtype::kInt8 && test.linear) {
            sum = std::round(sum);
        }
        result[index] = sum;
    }
    return result;
}

class OperatorResize : public ::testing::TestWithParam<ResizeCase> {};

TEST_P(OperatorResize, MatchesOnnxInterpolation) {
    const auto test = GetParam();
    Dims       input{ 2 };
    const Dims spatial = test.rank == 1 ? Dims{ 7 } : test.rank == 2 ? Dims{ 3, 7 } : Dims{ 2, 3, 7 };
    input.insert(input.end(), spatial.begin(), spatial.end());
    input.push_back(35);
    auto                output = input;
    std::vector<double> scales(input.size(), 1);
    for (int axis = 0; axis < test.rank; ++axis) {
        scales[axis + 1] = axis + 1 == test.rank ? 3 : 2;
        output[axis + 1] *= int64_t(scales[axis + 1]);
    }
    std::vector<double> values(Count(input));
    for (int64_t i = 0; i < Count(input); ++i) {
        // Nonuniform scales introduce thirds. Avoid exact half-integer ties
        // in I8 linear so this tests interpolation, not F32/F64 accumulation
        // order at a discontinuous rounding boundary. Kernel tests cover
        // exactly representable half ties separately.
        values[i] = test.dtype == core::dtype::kInt8 ? (test.linear ? double(32 * (i % 7 - 3)) : double(i % 101 - 50)) :
                                                       double(i % 101 - 50) / 16;
    }
    Tensor       x = MakeTensor(test.dtype, input, values);
    GraphBuilder builder("resize_nd");
    TensorMap    initializers;
    builder.AddInput("x", input, test.dtype);
    AddInitializer(builder, initializers, "scales", core::dtype::kFloat32, { int64_t(scales.size()) }, scales);
    const auto  real   = test.qdq ? core::dtype::kFloat32 : test.dtype;
    std::string source = "x", destination = "y";
    if (test.qdq) {
        AddInitializer(builder, initializers, "scale", core::dtype::kFloat32, {}, { .125 });
        AddInitializer(builder, initializers, "zero", core::dtype::kInt8, {}, { 3 });
        builder.AddTensor("decoded", input, real);
        builder.AddTensor("resized", output, real);
        builder.AddNode("decode", "DequantizeLinear", { "x", "scale", "zero" }, { "decoded" });
        source      = "decoded";
        destination = "resized";
    }
    builder.AddOutput("y", output, test.dtype);
    auto & node     = builder.AddNode("resize", "Resize", { source, "", "scales" }, { destination });
    node.OpDomain() = framework::kMSInternalNHWCDomain;
    node.AddAttribute("mode", std::string(test.linear ? "linear" : "nearest"));
    node.AddAttribute("coordinate_transformation_mode", std::string(test.half_pixel ? "half_pixel" : "asymmetric"));
    node.AddAttribute("nearest_mode", std::string(test.floor ? "floor" : "round_prefer_floor"));
    if (test.qdq) {
        builder.AddNode("encode", "QuantizeLinear", { "resized", "scale", "zero" }, { "y" });
    }
    const auto expected = Reference(test, x, output);
    const auto result   = RunGraph(builder.Build(),
                                   {
                                     { "x", x }
    },
                                   initializers);
    ExpectTensorNear(result.at("y"), test.dtype, output, expected,
                     test.dtype == core::dtype::kInt8    ? 0 :
                     test.dtype == core::dtype::kFloat16 ? .003 :
                                                           2e-5);
}

std::vector<ResizeCase> Cases() {
    std::vector<ResizeCase> result;
    for (int rank : { 1, 2, 3 }) {
        for (auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
            for (bool half : { false, true }) {
                result.push_back({ rank, dtype, true, half, true, false });
                for (bool floor : { false, true }) {
                    result.push_back({ rank, dtype, false, half, floor, false });
                }
            }
        }
        result.push_back({ rank, core::dtype::kInt8, false, true, false, true });
    }
    return result;
}

INSTANTIATE_TEST_SUITE_P(All, OperatorResize, ::testing::ValuesIn(Cases()), [](const auto & info) {
    const auto & t = info.param;
    return "Resize" + std::to_string(t.rank) + "D_" +
           (t.dtype == core::dtype::kFloat32 ? "f32" :
            t.dtype == core::dtype::kFloat16 ? "f16" :
                                               "i8") +
           (t.linear ? "_linear" : "_nearest") + (t.half_pixel ? "_half" : "_asymmetric") +
           (t.floor ? "_floor" : "_round") + (t.qdq ? "_qdq" : "");
});
}  // namespace
}  // namespace spacemit::test
