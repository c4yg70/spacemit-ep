// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/operator_manager.h"
#include "backend/default/spine_default_capability.h"
#include "operator_test_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {

template <typename T> Tensor MakeTypedTensor(DType dtype, const Dims & shape, const std::vector<T> & values) {
    Tensor t{ dtype, shape, std::vector<uint8_t>(values.size() * sizeof(T)) };
    if (!values.empty()) {
        std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
    }
    return t;
}

template <typename T> std::vector<T> ReadTypedTensor(const Tensor & t) {
    const size_t   count = t.bytes.size() / sizeof(T);
    std::vector<T> out(count);
    if (count > 0) {
        std::memcpy(out.data(), t.bytes.data(), t.bytes.size());
    }
    return out;
}

TEST(OperatorNaryRegistry, RegistersIndependentPirNaryOps) {
    for (const auto * name : { "pd_op.sum_n", "pd_op.mean_n", "pd_op.max_n", "pd_op.min_n" }) {
        EXPECT_TRUE(operator_impl::OperatorManager::Has(name)) << name;
    }
}

TEST(OperatorNary, ExecutesSumMeanMaxMinWithMixedBroadcastAndSingleInput) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        const double tol = dtype == core::dtype::kFloat16 ? 1e-2 : 1e-5;
        // Single-input N=1 pass-through for all 4 ops
        for (const char * op : { "Sum", "Mean", "Max", "Min" }) {
            SCOPED_TRACE(std::string(op) + "_N1");
            const Dims   shape{ 2, 5 };
            GraphBuilder builder("nary_n1_" + std::string(op));
            builder.AddInput("x0", shape, dtype);
            builder.AddOutput("y", shape, dtype);
            builder.AddNode("nary", op, { "x0" }, { "y" }).SetSinceVersion(13);

            const std::vector<double> vals{ -3.5, -1.0, 0.0, 0.5, 2.25, 4.0, -0.25, 1.5, 3.0, -2.0 };
            const auto                output = RunGraph(builder.Build(),
                                                        {
                                             { "x0", MakeTensor(dtype, shape, vals) }
            },
                                                        {}, 3, "nary");
            ExpectTensorNear(output.at("y"), dtype, shape, vals, tol);
        }

        // 4-input mixed broadcast: {2, 1, 3}, {1, 4, 1}, {3}, {} -> {2, 4, 3}
        const Dims                s0{ 2, 1, 3 }, s1{ 1, 4, 1 }, s2{ 3 }, s3{}, out_shape{ 2, 4, 3 };
        const std::vector<double> v0{ 1.0, -2.0, 3.5, -4.0, 5.0, 0.5 };
        const std::vector<double> v1{ 0.25, -1.5, 2.0, 4.5 };
        const std::vector<double> v2{ -0.5, 1.5, -3.0 };
        const std::vector<double> v3{ 2.0 };

        for (const char * op : { "Sum", "Mean", "Max", "Min" }) {
            SCOPED_TRACE(std::string(op) + "_Broadcast4");
            GraphBuilder builder("nary_bcast4_" + std::string(op));
            builder.AddInput("x0", s0, dtype);
            builder.AddInput("x1", s1, dtype);
            builder.AddInput("x2", s2, dtype);
            builder.AddInput("x3", s3, dtype);
            builder.AddOutput("y", out_shape, dtype);
            builder.AddNode("nary", op, { "x0", "x1", "x2", "x3" }, { "y" }).SetSinceVersion(13);

            const auto output = RunGraph(builder.Build(),
                                         {
                                             { "x0", MakeTensor(dtype, s0, v0) },
                                             { "x1", MakeTensor(dtype, s1, v1) },
                                             { "x2", MakeTensor(dtype, s2, v2) },
                                             { "x3", MakeTensor(dtype, s3, v3) }
            },
                                         {}, 5, "nary");

            std::vector<double> expected;
            expected.reserve(2 * 4 * 3);
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 4; ++j) {
                    for (int k = 0; k < 3; ++k) {
                        const double a = v0[i * 3 + k];
                        const double b = v1[j];
                        const double c = v2[k];
                        const double d = v3[0];
                        if (std::string_view(op) == "Sum") {
                            expected.push_back(a + b + c + d);
                        } else if (std::string_view(op) == "Mean") {
                            expected.push_back((a + b + c + d) / 4.0);
                        } else if (std::string_view(op) == "Max") {
                            expected.push_back(std::max({ a, b, c, d }));
                        } else {
                            expected.push_back(std::min({ a, b, c, d }));
                        }
                    }
                }
            }
            ExpectTensorNear(output.at("y"), dtype, out_shape, expected, tol);
        }
    }
}

TEST(OperatorNary, Fp16MeanAccumulatesInFp32WithoutOverflow) {
    // 4 inputs each 20000.0 -> sum = 80000.0 (> FP16 max 65504), mean = 20000.0.
    const Dims   shape{ 2, 19 };
    GraphBuilder builder("nary_fp16_mean_acc");
    for (int i = 0; i < 4; ++i) {
        builder.AddInput("x" + std::to_string(i), shape, core::dtype::kFloat16);
    }
    builder.AddOutput("y", shape, core::dtype::kFloat16);
    builder.AddNode("mean", "Mean", { "x0", "x1", "x2", "x3" }, { "y" }).SetSinceVersion(13);

    const std::vector<double> vals(2 * 19, 20000.0);
    const auto                t      = MakeTensor(core::dtype::kFloat16, shape, vals);
    const auto                output = RunGraph(builder.Build(),
                                                {
                                     { "x0", t },
                                     { "x1", t },
                                     { "x2", t },
                                     { "x3", t }
    },
                                                {}, 3, "nary");
    ExpectTensorNear(output.at("y"), core::dtype::kFloat16, shape, vals, 1.0);
}

TEST(OperatorNary, FloatMaxMinPropagateNaNFromAnyInputSlot) {
    const Dims  shape{ 4 };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const char * op : { "Max", "Min" }) {
        SCOPED_TRACE(op);
        GraphBuilder builder("nary_nan_" + std::string(op));
        builder.AddInput("x0", shape, core::dtype::kFloat32);
        builder.AddInput("x1", shape, core::dtype::kFloat32);
        builder.AddInput("x2", shape, core::dtype::kFloat32);
        builder.AddOutput("y", shape, core::dtype::kFloat32);
        builder.AddNode("nary", op, { "x0", "x1", "x2" }, { "y" }).SetSinceVersion(13);

        const auto output =
            RunGraph(builder.Build(),
                     {
                         { "x0", MakeTypedTensor<float>(core::dtype::kFloat32, shape, { nan, 1.0f, 2.0f, -5.0f }) },
                         { "x1", MakeTypedTensor<float>(core::dtype::kFloat32, shape, { 3.0f, nan, 4.0f, 1.0f })  },
                         { "x2", MakeTypedTensor<float>(core::dtype::kFloat32, shape, { 0.0f, 5.0f, nan, 2.0f })  }
        },
                     {}, 2, "nary");
        const auto got = ReadTypedTensor<float>(output.at("y"));
        ASSERT_EQ(got.size(), 4u);
        EXPECT_TRUE(std::isnan(got[0]));
        EXPECT_TRUE(std::isnan(got[1]));
        EXPECT_TRUE(std::isnan(got[2]));
        EXPECT_FLOAT_EQ(got[3], std::string_view(op) == "Max" ? 2.0f : -5.0f);
    }
}

template <typename T>
void RunIntegerMaxMinCase(DType dtype, const std::vector<T> & a, const std::vector<T> & b, const std::vector<T> & c) {
    const Dims shape{ 2, 3 };
    const Dims c_shape{ 1, 3 };
    for (const char * op : { "Max", "Min" }) {
        GraphBuilder builder("nary_int_" + std::string(op));
        builder.AddInput("x0", shape, dtype);
        builder.AddInput("x1", shape, dtype);
        builder.AddInput("x2", c_shape, dtype);
        builder.AddOutput("y", shape, dtype);
        builder.AddNode("nary", op, { "x0", "x1", "x2" }, { "y" }).SetSinceVersion(13);

        const auto output = RunGraph(builder.Build(),
                                     {
                                         { "x0", MakeTypedTensor<T>(dtype, shape,   a) },
                                         { "x1", MakeTypedTensor<T>(dtype, shape,   b) },
                                         { "x2", MakeTypedTensor<T>(dtype, c_shape, c) }
        },
                                     {}, 3, "nary");
        const auto got    = ReadTypedTensor<T>(output.at("y"));
        ASSERT_EQ(got.size(), 6u);
        for (size_t i = 0; i < 6; ++i) {
            const T cv  = c[i % 3];
            const T ref = std::string_view(op) == "Max" ? std::max({ a[i], b[i], cv }) : std::min({ a[i], b[i], cv });
            EXPECT_EQ(got[i], ref) << op << " idx=" << i;
        }
    }
}

TEST(OperatorNary, MaxMinSupportAllEightIntegerDtypesIncludingExactInt64AndUint64) {
    RunIntegerMaxMinCase<int8_t>(core::dtype::kInt8, { -128, -5, 0, 10, 127, -1 }, { -10, 20, -3, 10, 50, 127 },
                                 { -100, 0, 100 });
    RunIntegerMaxMinCase<uint8_t>(core::dtype::kUInt8, { 0, 5, 10, 200, 255, 128 }, { 10, 2, 255, 100, 10, 128 },
                                  { 50, 128, 250 });
    RunIntegerMaxMinCase<int16_t>(core::dtype::kInt16, { -32768, -100, 0, 500, 32767, -1 },
                                  { -1000, 200, -5, 500, 1000, 32767 }, { -5000, 0, 5000 });
    RunIntegerMaxMinCase<uint16_t>(core::dtype::kUInt16, { 0, 50, 100, 50000, 65535, 32768 },
                                   { 100, 20, 65535, 1000, 50, 32768 }, { 1000, 32768, 60000 });
    RunIntegerMaxMinCase<int32_t>(core::dtype::kInt32, { INT32_MIN, -100000, 0, 50000, INT32_MAX, -1 },
                                  { -1000000, 200000, -5, 50000, 100000, INT32_MAX }, { -500000, 0, 500000 });
    RunIntegerMaxMinCase<uint32_t>(core::dtype::kUInt32, { 0u, 50u, 100u, 3000000000u, UINT32_MAX, 1u << 31 },
                                   { 100u, 20u, UINT32_MAX, 1000u, 50u, 1u << 31 }, { 1000u, 1u << 31, 4000000000u });
    // Values above 2^53 test lossless 64-bit integer comparisons.
    constexpr int64_t  kBigI64 = (int64_t{ 1 } << 55) + 3;
    constexpr uint64_t kBigU64 = (uint64_t{ 1 } << 62) + 7;
    RunIntegerMaxMinCase<int64_t>(core::dtype::kInt64, { INT64_MIN, kBigI64, 0, -kBigI64, INT64_MAX, kBigI64 + 1 },
                                  { -10, kBigI64 + 1, kBigI64, -kBigI64 - 1, 10, kBigI64 },
                                  { kBigI64 + 2, 0, -kBigI64 });
    RunIntegerMaxMinCase<uint64_t>(core::dtype::kUInt64, { 0ull, kBigU64, 1ull, kBigU64 + 2, UINT64_MAX, kBigU64 + 1 },
                                   { 10ull, kBigU64 + 1, UINT64_MAX, kBigU64, 5ull, kBigU64 },
                                   { kBigU64 + 3, 1ull, UINT64_MAX - 1 });
}

TEST(OperatorNary, DynamicShapeRedispatchAndEmptyBroadcast) {
    // Dynamic shape sequence
    {
        constexpr auto dynamic = core::kSpineDynamicDim;
        GraphBuilder   builder("nary_dynamic");
        builder.AddInput("x0", { dynamic, 3 }, core::dtype::kFloat32);
        builder.AddInput("x1", { 1, 3 }, core::dtype::kFloat32);
        builder.AddInput("x2", { dynamic, 1 }, core::dtype::kFloat32);
        builder.AddOutput("y", { dynamic, 3 }, core::dtype::kFloat32);
        builder.AddNode("sum", "Sum", { "x0", "x1", "x2" }, { "y" }).SetSinceVersion(13);

        const auto x1      = MakeTensor(core::dtype::kFloat32, { 1, 3 }, { 10.0, 20.0, 30.0 });
        const auto results = RunGraphSequence(
            builder.Build(),
            {
                { { "x0", MakeTensor(core::dtype::kFloat32, { 2, 3 }, { 1, 2, 3, 4, 5, 6 }) },
                 { "x1", x1 },
                 { "x2", MakeTensor(core::dtype::kFloat32, { 2, 1 }, { 100, 200 }) } },
                { { "x0", MakeTensor(core::dtype::kFloat32, { 3, 3 }, { 1, 0, -1, 2, 0, -2, 3, 0, -3 }) },
                 { "x1", x1 },
                 { "x2", MakeTensor(core::dtype::kFloat32, { 3, 1 }, { 1, 2, 3 }) }  }
        },
            {}, 3, "nary");
        ExpectTensorNear(results[0].at("y"), core::dtype::kFloat32, { 2, 3 }, { 111, 122, 133, 214, 225, 236 }, 1e-5);
        ExpectTensorNear(results[1].at("y"), core::dtype::kFloat32, { 3, 3 }, { 12, 21, 30, 14, 22, 30, 16, 23, 30 },
                         1e-5);
    }
    // Empty broadcast {0, 1} + {1, 3} -> {0, 3}
    {
        GraphBuilder builder("nary_empty");
        builder.AddInput("x0", { 0, 1 }, core::dtype::kFloat32);
        builder.AddInput("x1", { 1, 3 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 0, 3 }, core::dtype::kFloat32);
        builder.AddNode("sum", "Sum", { "x0", "x1" }, { "y" }).SetSinceVersion(13);

        const auto output = RunGraph(builder.Build(),
                                     {
                                         { "x0", Tensor{ core::dtype::kFloat32, { 0, 1 }, {} } },
                                         { "x1", MakeTensor(core::dtype::kFloat32, { 1, 3 }, { 1, 2, 3 }) }
        },
                                     {}, 2, "nary");
        ExpectTensorNear(output.at("y"), core::dtype::kFloat32, { 0, 3 }, {}, 0.0);
    }
}

TEST(OperatorNaryCapability, EnforcesOpsetDtypeAndBroadcastContracts) {
    auto check_nary = [](const std::string & op, DType dtype, const std::vector<Dims> & in_shapes,
                         const Dims & out_shape, int opset) {
        GraphBuilder             builder("cap_" + op);
        std::vector<std::string> names;
        for (size_t i = 0; i < in_shapes.size(); ++i) {
            const std::string name = "x" + std::to_string(i);
            builder.AddInput(name, in_shapes[i], dtype);
            names.push_back(name);
        }
        builder.AddOutput("y", out_shape, dtype);
        builder.AddNode("n", op, names, { "y" }).SetSinceVersion(opset);
        auto graph = builder.Build();
        return operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph);
    };

    // Valid cases
    EXPECT_TRUE(check_nary("Sum", core::dtype::kFloat32,
                           {
                               { 2, 1 },
                               { 1, 3 }
    },
                           { 2, 3 }, 13));
    EXPECT_TRUE(check_nary("Mean", core::dtype::kFloat16,
                           {
                               { 2, 3 },
                               { 2, 3 }
    },
                           { 2, 3 }, 6));
    EXPECT_TRUE(check_nary("Max", core::dtype::kInt32,
                           {
                               { 2, 1 },
                               { 3 }
    },
                           { 2, 3 }, 12));
    EXPECT_TRUE(check_nary("Min", core::dtype::kUInt64, { { 4 } }, { 4 }, 13));

    // Rejected cases: FP64, integer Sum/Mean, integer Max/Min before opset 12, opset 6 broadcast, incompatible shapes
    EXPECT_FALSE(check_nary("Sum", core::dtype::kFloat64,
                            {
                                { 2, 3 },
                                { 2, 3 }
    },
                            { 2, 3 }, 13));
    EXPECT_FALSE(check_nary("Max", core::dtype::kFloat64,
                            {
                                { 2, 3 },
                                { 2, 3 }
    },
                            { 2, 3 }, 13));
    EXPECT_FALSE(check_nary("Sum", core::dtype::kInt32,
                            {
                                { 2, 3 },
                                { 2, 3 }
    },
                            { 2, 3 }, 13));
    EXPECT_FALSE(check_nary("Mean", core::dtype::kInt32,
                            {
                                { 2, 3 },
                                { 2, 3 }
    },
                            { 2, 3 }, 13));
    EXPECT_FALSE(check_nary("Max", core::dtype::kBool,
                            {
                                { 2, 3 },
                                { 2, 3 }
    },
                            { 2, 3 }, 13));
    EXPECT_FALSE(check_nary("Max", core::dtype::kInt32,
                            {
                                { 2, 3 },
                                { 2, 3 }
    },
                            { 2, 3 }, 8));
    EXPECT_FALSE(check_nary("Sum", core::dtype::kFloat32,
                            {
                                { 2, 1 },
                                { 1, 3 }
    },
                            { 2, 3 }, 6));
    EXPECT_FALSE(check_nary("Sum", core::dtype::kFloat32,
                            {
                                { 2, 4 },
                                { 2, 3 }
    },
                            { 2, 4 }, 13));

    // Exp capability: FP16/FP32 accepted, FP64/INT32 rejected.
    for (const auto dtype :
         { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kFloat64, core::dtype::kInt32 }) {
        GraphBuilder builder("cap_exp");
        builder.AddInput("x", { 2, 4 }, dtype);
        builder.AddOutput("y", { 2, 4 }, dtype);
        builder.AddNode("e", "Exp", { "x" }, { "y" }).SetSinceVersion(13);
        auto       graph = builder.Build();
        const bool ok    = operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph);
        EXPECT_EQ(ok, dtype == core::dtype::kFloat32 || dtype == core::dtype::kFloat16);
    }
}

}  // namespace
}  // namespace spacemit::test
