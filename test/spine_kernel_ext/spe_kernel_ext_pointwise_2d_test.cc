// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx.h"
#include "spe_kernel_ext.h"
#include "spert_arch_info.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <type_traits>
#include <vector>
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
#include <riscv_vector.h>
#endif

namespace {
using namespace mlir::speir::spekernel;
namespace ext = mlir::speir::spekernel_ext;
using namespace cinn::backends;

template <typename T> void Same(T expected, T actual) {
    if constexpr (std::is_integral_v<T>) {
        EXPECT_EQ(expected, actual);
    } else {
        if (std::isnan(static_cast<double>(expected))) {
            EXPECT_TRUE(std::isnan(static_cast<double>(actual)));
        } else {
            EXPECT_EQ(static_cast<double>(expected), static_cast<double>(actual));
        }
    }
}

// Different pitches and nonzero offsets make touching a neighbouring channel
// observable. Full vectors are compared, including all row gaps and sentinels.
template <typename I, typename O, spe_unary_op op, bool RVV = false> void UnaryLegacyRows() {
    constexpr bool    rvv  = RVV;
    constexpr int64_t rows = 3, cols = 517, ip = cols + 7, opitch = cols + 11;
    std::vector<I>    input(rows * ip + 9, static_cast<I>(3));
    std::vector<O>    actual(rows * opitch + 13, static_cast<O>(27)), expected = actual;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            input[3 + r * ip + c] = static_cast<I>(0.125 + (c % 31) * 0.0625);
        }
    }
    spe_unary_config config{};
    config.parameters.Selu.alpha = 0.5f;
    config.parameters.Selu.gamma = 1.25f;
    config.precision_mode        = 1;
    auto legacy                  = &scalar::spe_unary<I, O, op>;
    auto candidate               = &ext::scalar::spe_unary_2d<I, O, op>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
    if constexpr (RVV) {
        if constexpr (op != spe_unary_op::RSqrt) {
            legacy = &mlir::speir::spekernel::rvv::spe_unary<I, O, op>;
        }
        candidate = &ext::rvv::spe_unary_2d<I, O, op>;
    }
#endif
    candidate(input.data(), 3 * sizeof(I), ip * sizeof(I), actual.data(), 5 * sizeof(O), opitch * sizeof(O), rows, cols,
              &config);
    for (int64_t r = 0; r < rows; ++r) {
        legacy(input.data(), (3 + r * ip) * sizeof(I), sizeof(I), expected.data(), (5 + r * opitch) * sizeof(O),
               sizeof(O), cols, &config);
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        if constexpr (RVV && op == spe_unary_op::RSqrt && std::is_same_v<O, float>) {
            // Scalar math is the contract; the old public RVV path only emits
            // a seven-bit estimate and cannot serve as an accuracy reference.
            const auto offset  = static_cast<int64_t>(i) - 5;
            const bool written = offset >= 0 && offset / opitch < rows && offset % opitch < cols;
            if (written) {
                EXPECT_NEAR(expected[i], actual[i], 2e-7f * std::abs(expected[i]));
            } else {
                Same(expected[i], actual[i]);
            }
        } else {
            Same(expected[i], actual[i]);
        }
    }
}

// Quantized bridges must see the same IEEE domain boundaries as floating
// execution: a zero input is an infinity, not the legacy estimate's NaN.
template <typename T, bool RVV> void RsqrtDomainBoundaries() {
    const float      infinity = std::numeric_limits<float>::infinity();
    std::array<T, 8> input{ T(0.0f),      T(-0.0f), T(infinity),
                            T(-infinity), T(-1),    T(std::numeric_limits<float>::quiet_NaN()),
                            T(.25f),      T(4) };
    std::array<T, 8> output;
    output.fill(T(0));
    auto kernel = &ext::scalar::spe_unary_2d<T, T, spe_unary_op::RSqrt>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
    if constexpr (RVV) {
        kernel = &ext::rvv::spe_unary_2d<T, T, spe_unary_op::RSqrt>;
    }
#endif
    kernel(input.data(), 0, sizeof(input), output.data(), 0, sizeof(output), 1, input.size(), nullptr);
    for (size_t i = 0; i < input.size(); ++i) {
        const T expected = T(1.0 / std::sqrt(double(input[i])));
        Same(expected, output[i]);
        if (!std::isnan(double(expected))) {
            EXPECT_EQ(std::signbit(double(expected)), std::signbit(double(output[i])));
        }
    }
}

TEST(Pointwise2DScalar, RsqrtPreservesIeeeDomainBoundaries) {
    RsqrtDomainBoundaries<float, false>();
    RsqrtDomainBoundaries<_spe_fp16_, false>();
}
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
TEST(Pointwise2DRvv, RsqrtPreservesIeeeDomainBoundaries) {
    RsqrtDomainBoundaries<float, true>();
    RsqrtDomainBoundaries<_spe_fp16_, true>();
}
#endif

// Large finite inputs must not overflow inside exp, and negative tails must
// survive cancellation before the final output dtype conversion.
template <typename T> void SoftplusFiniteExtremes() {
    std::array<T, 12> input{ T(-1000),
                             T(-100),
                             T(-20),
                             T(-10),
                             T(0),
                             T(10),
                             T(20),
                             T(100),
                             T(1000),
                             T(std::numeric_limits<float>::infinity()),
                             T(-std::numeric_limits<float>::infinity()),
                             T(std::numeric_limits<float>::quiet_NaN()) };
    std::array<T, 12> legacy, actual;
    legacy.fill(T(0));
    actual.fill(T(0));
    spe_unary_config config{};
    scalar::spe_unary<T, T, spe_unary_op::Softplus>(input.data(), 0, sizeof(T), legacy.data(), 0, sizeof(T),
                                                    input.size(), &config);
    ext::scalar::spe_unary_2d<T, T, spe_unary_op::Softplus>(input.data(), 0, input.size() * sizeof(T), actual.data(), 0,
                                                            input.size() * sizeof(T), 1, input.size(), &config);
    for (size_t i = 0; i < 9; ++i) {
        // long double exp has range beyond the finite regression inputs.
        const T expected = static_cast<T>(
            static_cast<double>(std::log1p(std::exp(static_cast<long double>(static_cast<double>(input[i]))))));
        EXPECT_TRUE(std::isfinite(static_cast<double>(actual[i])));
        EXPECT_TRUE(std::isfinite(static_cast<double>(legacy[i])));
        Same(expected, actual[i]);
        Same(expected, legacy[i]);
    }
    for (const auto & output : { legacy, actual }) {
        EXPECT_EQ(static_cast<double>(output[9]), std::numeric_limits<double>::infinity());
        EXPECT_EQ(static_cast<double>(output[10]), 0.0);
        EXPECT_FALSE(std::signbit(static_cast<double>(output[10])));
        EXPECT_TRUE(std::isnan(static_cast<double>(output[11])));
    }
}

TEST(Pointwise2DScalar, SoftplusFiniteExtremesF32) {
    SoftplusFiniteExtremes<float>();
}

TEST(Pointwise2DScalar, SoftplusFiniteExtremesF16) {
    SoftplusFiniteExtremes<_spe_fp16_>();
}

template <typename I, typename O, spe_unary_op op, bool RVV = false> void QuantizedUnaryLegacyRows() {
    constexpr bool rvv = RVV;
    for (int64_t cols : { 17, 517 }) {
        constexpr int64_t rows = 3;
        const int64_t     ip = cols + 7, opitch = cols + 11;
        std::vector<I>    input(rows * ip + 9, static_cast<I>(3));
        std::vector<O>    actual(rows * opitch + 13, static_cast<O>(27)), expected = actual;
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                input[3 + r * ip + c] = static_cast<I>(std::is_signed_v<I> ? c % 255 - 127 : c % 255);
            }
        }
        spe_unary_config config{};
        config.parameters.HardSigmoid.alpha = 0.25f;
        config.parameters.HardSigmoid.beta  = 0.5f;
        config.precision_mode               = 1;
        auto legacy                         = &scalar::spe_unary_quantize<I, O, op>;
        auto candidate                      = &ext::scalar::spe_unary_2d_quantize<I, O, op>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
        if constexpr (RVV) {
            legacy    = &mlir::speir::spekernel::rvv::spe_unary_quantize<I, O, op>;
            candidate = &ext::rvv::spe_unary_2d_quantize<I, O, op>;
        }
#endif
        candidate(input.data(), 3 * sizeof(I), ip * sizeof(I), actual.data(), 5 * sizeof(O), opitch * sizeof(O), rows,
                  cols, &config, 0.03125f, 3, 0.125f, 5);
        for (int64_t r = 0; r < rows; ++r) {
            if constexpr (op == spe_unary_op::Clip && std::is_same_v<I, int8_t> && std::is_same_v<O, int8_t>) {
                // Signed Clip rounds before zero; unsigned Clip retains its legacy order.
                for (int64_t c = 0; c < cols; ++c) {
                    const float decoded          = (float(input[3 + r * ip + c]) - 3) * .03125f;
                    const float bounded          = std::clamp(decoded, .25f, .5f);
                    expected[5 + r * opitch + c] = static_cast<O>(std::nearbyintf(bounded * 8.f) + 5);
                }
            } else {
                legacy(input.data(), (3 + r * ip) * sizeof(I), sizeof(I), expected.data(), (5 + r * opitch) * sizeof(O),
                       sizeof(O), cols, &config, 0.03125f, 3, 0.125f, 5);
            }
        }
        for (size_t i = 0; i < actual.size(); ++i) {
            Same(expected[i], actual[i]);
        }
    }
}

TEST(Pointwise2DScalar, QuantizedClipRoundsBeforeOddZeroPoint) {
    std::array<int8_t, 7> input{ -128, -3, -2, -1, 0, 1, 127 };
    std::array<int8_t, 7> actual{};
    spe_unary_config      config{};
    config.parameters.Clip.minimum = -.5f;
    config.parameters.Clip.maximum = 1.5f;
    ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Clip>(input.data(), 0, 7, actual.data(), 0, 7, 1,
                                                                           7, &config, .5f, -2, 1.0f, 3);
    EXPECT_EQ(actual, (std::array<int8_t, 7>{ 3, 3, 3, 3, 4, 5, 5 }));
}

template <typename I, typename O, bool RVV = false> void CastLegacyRows() {
    constexpr bool    rvv = RVV;
    std::array<I, 51> input;
    std::array<O, 67> actual, expected;
    actual.fill(static_cast<O>(27));
    expected = actual;
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<I>(i % 13 + 0.5);
    }
    auto legacy    = &scalar::spe_cast<I, O>;
    auto candidate = &ext::scalar::spe_cast_2d<I, O>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
    if constexpr (RVV) {
        legacy    = &mlir::speir::spekernel::rvv::spe_cast<I, O>;
        candidate = &ext::rvv::spe_cast_2d<I, O>;
    }
#endif
    candidate(input.data(), 3 * sizeof(I), 15 * sizeof(I), actual.data(), 5 * sizeof(O), 19 * sizeof(O), 3, 11);
    for (int r = 0; r < 3; ++r) {
        legacy(input.data(), (3 + r * 15) * sizeof(I), sizeof(I), expected.data(), (5 + r * 19) * sizeof(O), sizeof(O),
               11);
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        Same(expected[i], actual[i]);
    }
}

// ONNX rounds the normalized value before adding zero point. Odd zero points
// and exact halfway inputs distinguish this from legacy public Q arithmetic.
// Pitched rows wider than a K3 f32m4 vector also exercise repeated VL and tails.
template <typename I, typename O, bool RVV = false> void QuantizeOnnxRows() {
    constexpr int                         rows = 3, width = 137, input_pitch = 141, output_pitch = 145;
    std::array<I, 3 + rows * input_pitch> input;
    for (size_t i = 0; i < input.size(); ++i) {
        const float value = i % 19 == 0 ? (i % 2 ? -1000.f : 1000.f) : (static_cast<int>(i % 13) - 5) * 0.125f;
        input[i]          = static_cast<I>(value);
    }
    auto candidate = &ext::scalar::spe_quantize_2d<I, O>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
    if constexpr (RVV) {
        candidate = &ext::rvv::spe_quantize_2d<I, O>;
    }
#endif
    for (const float scale : { 0.25f, 0.24997f }) {
        std::array<O, 5 + rows * output_pitch> actual, expected;
        actual.fill(static_cast<O>(27));
        expected             = actual;
        constexpr int32_t zp = 5;
        candidate(input.data(), 3 * sizeof(I), input_pitch * sizeof(I), actual.data(), 5 * sizeof(O),
                  output_pitch * sizeof(O), rows, width, scale, zp);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < width; ++c) {
                const double normalized = static_cast<float>(input[3 + r * input_pitch + c]) / double(scale);
                const double lower      = std::floor(normalized);
                const double fraction   = normalized - lower;
                const double rounded =
                    lower + (fraction > 0.5 || (fraction == 0.5 && static_cast<int64_t>(lower) % 2 != 0));
                expected[5 + r * output_pitch + c] = static_cast<O>(std::clamp(
                    rounded + zp, double(std::numeric_limits<O>::lowest()), double(std::numeric_limits<O>::max())));
            }
        }
        EXPECT_EQ(actual, expected);
    }
}

template <typename I, typename O, bool RVV = false> void DequantizeLegacyRows() {
    constexpr bool    rvv = RVV;
    std::array<I, 51> input;
    std::array<O, 67> actual, expected;
    actual.fill(static_cast<O>(27));
    expected = actual;
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<I>(i % 31);
    }
    float                  scale = 0.037f;
    I                      zp    = 5;
    std::array<int64_t, 2> is = { 15 * sizeof(I), sizeof(I) }, os = { 19 * sizeof(O), sizeof(O) };
    std::array<int64_t, 1> ss = { sizeof(float) }, zs = { sizeof(I) };
    auto                   candidate = &ext::scalar::spe_dequantize_2d<I, O>;
    auto                   legacy    = &scalar::spe_dequantize<I, O>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
    if constexpr (RVV) {
        candidate = &ext::rvv::spe_dequantize_2d<I, O>;
        legacy    = &mlir::speir::spekernel::rvv::spe_dequantize<I, O>;
    }
#endif
    candidate(input.data(), 3 * sizeof(I), is[0], actual.data(), 5 * sizeof(O), os[0], 3, 11, scale, zp);
    for (int r = 0; r < 3; ++r) {
        legacy(input.data(), (3 + r * 15) * sizeof(I), is, &scale, 0, ss, &zp, 0, zs, expected.data(),
               (5 + r * 19) * sizeof(O), os, 1, 11);
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        Same(expected[i], actual[i]);
    }
}

template <typename I, typename O, bool RVV = false> void RequantizeLegacyBlock() {
    constexpr bool rvv = RVV;
    for (int64_t rows : { 1, 3, 4, 5, 8 }) {
        const int64_t  cols = 517, ip = cols + 7, op = cols + 11;
        std::vector<I> input(rows * ip + 9, static_cast<I>(3));
        std::vector<O> actual(rows * op + 13, static_cast<O>(27)), expected = actual;
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                input[3 + r * ip + c] = static_cast<I>(c % 255);
            }
        }
        auto candidate = &ext::scalar::spe_requantize_2d<I, O>;
        auto legacy    = &scalar::spe_memcpy2d_quantize<I>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
        if constexpr (RVV) {
            candidate = &ext::rvv::spe_requantize_2d<I, O>;
            legacy    = &mlir::speir::spekernel::rvv::spe_memcpy2d_quantize<I>;
        }
#endif
        candidate(input.data(), 3, ip, actual.data(), 5, op, rows, cols, 0.125f, 3, 0.25f, 5);
        if (rvv && std::is_same_v<I, uint8_t>) {
            // Old u8 omits columns after VL. An exact dyadic independent oracle
            // fixes that omission without blessing the old untouched output.
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t c = 0; c < cols; ++c) {
                    expected[5 + r * op + c] =
                        static_cast<O>(std::nearbyintf(static_cast<float>(input[3 + r * ip + c]) * 0.5f + 3.5f));
                }
            }
        } else {
            legacy(input.data(), 3, ip, expected.data(), 5, op, 0.125f, 3, 0.25f, 5, rows, cols);
        }
        for (size_t i = 0; i < actual.size(); ++i) {
            Same(expected[i], actual[i]);
        }
    }
}

// Both broadcast axes and both operand directions must preserve SUB/DIV/POW
// ordering. The legacy call sees precisely the same legal row, not a flatten.
template <typename I, typename O, spe_binary_op op, bool RVV = false> void BinaryLegacyRows() {
    constexpr bool rvv  = RVV;
    const int64_t  cols = 517, rows = 3, ip = cols + 7, rp = cols + 9, opitch = cols + 11;
    for (auto shape : std::array<std::array<int64_t, 4>, 6>{
             { { rows, cols, 1, cols },
              { rows, cols, rows, 1 },
              { rows, 1, 1, cols },
              { 1, cols, rows, 1 },
              { rows, cols, rows, cols },
              { rows, 1, rows, 1 } }
    }) {
        std::vector<I> lhs(rows * ip + 9), rhs(rows * rp + 9);
        std::vector<O> actual(rows * opitch + 13, static_cast<O>(27)), expected = actual;
        for (size_t i = 0; i < lhs.size(); ++i) {
            // PReLU must exercise its slope branch; positive data alone would
            // let an accidental identity implementation pass every broadcast.
            lhs[i] = static_cast<I>(op == spe_binary_op::PReLU ? static_cast<int>(i % 9) - 4.f : i % 7 + 1.25f);
        }
        for (size_t i = 0; i < rhs.size(); ++i) {
            rhs[i] = static_cast<I>(i % 3 + 1.5f);
        }
        auto candidate = &ext::scalar::spe_binary_2d<I, I, O, op>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
        if constexpr (RVV) {
            candidate = &ext::rvv::spe_binary_2d<I, I, O, op>;
        }
#endif
        candidate(lhs.data(), 3 * sizeof(I), ip * sizeof(I), rhs.data(), 5 * sizeof(I), rp * sizeof(I), actual.data(),
                  7 * sizeof(O), opitch * sizeof(O), shape[0], shape[1], shape[2], shape[3]);
        for (int64_t r = 0; r < rows; ++r) {
            const auto lo = (3 + (shape[0] == 1 ? 0 : r) * ip) * sizeof(I),
                       ro = (5 + (shape[2] == 1 ? 0 : r) * rp) * sizeof(I), oo = (7 + r * opitch) * sizeof(O);
            const auto width = std::max(shape[1], shape[3]);
            if constexpr (op == spe_binary_op::PReLU) {
                for (int64_t c = 0; c < width; ++c) {
                    const double x               = lhs[lo / sizeof(I) + (shape[1] == 1 ? 0 : c)];
                    const double slope           = rhs[ro / sizeof(I) + (shape[3] == 1 ? 0 : c)];
                    expected[oo / sizeof(O) + c] = static_cast<O>(x > 0.0 ? x : x * slope);
                }
                continue;
            }
            if (shape[1] == shape[3]) {
                auto legacy = &scalar::spe_binary<I, I, O, op, false>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
                if constexpr (RVV) {
                    legacy = &mlir::speir::spekernel::rvv::spe_binary<I, I, O, op, false>;
                }
#endif
                legacy(lhs.data(), lo, sizeof(I), rhs.data(), ro, sizeof(I), expected.data(), oo, sizeof(O), shape[1],
                       shape[3], width);
            } else {
                auto legacy = &scalar::spe_binary<I, I, O, op, true>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
                if constexpr (RVV) {
                    legacy = &mlir::speir::spekernel::rvv::spe_binary<I, I, O, op, true>;
                }
#endif
                legacy(lhs.data(), lo, sizeof(I), rhs.data(), ro, sizeof(I), expected.data(), oo, sizeof(O), shape[1],
                       shape[3], width);
            }
        }
        for (size_t i = 0; i < actual.size(); ++i) {
            Same(expected[i], actual[i]);
        }
    }
}

template <typename T, spe_binary_op op, bool RVV = false>
void QuantizedBinaryRows(int64_t cols = 517, int64_t rows = 3) {
    const int64_t ip = cols + 7, rp = cols + 9, opitch = cols + 11;
    for (auto shape : std::array<std::array<int64_t, 4>, 4>{
             { { rows, cols, 1, cols }, { rows, cols, rows, 1 }, { rows, 1, 1, cols }, { rows, cols, rows, cols } }
    }) {
        std::vector<T> lhs(rows * ip + 9), rhs(rows * rp + 9), actual(rows * opitch + 13, static_cast<T>(27)),
            expected = actual;
        for (size_t i = 0; i < lhs.size(); ++i) {
            lhs[i] = static_cast<T>(i % 31);
        }
        for (size_t i = 0; i < rhs.size(); ++i) {
            rhs[i] = static_cast<T>(i % 7);
        }
        auto candidate = &ext::scalar::spe_binary_2d_quantize<T, T, T, op>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
        if constexpr (RVV) {
            candidate = &ext::rvv::spe_binary_2d_quantize<T, T, T, op>;
        }
#endif
        candidate(lhs.data(), 3, ip, rhs.data(), 5, rp, actual.data(), 7, opitch, shape[0], shape[1], shape[2],
                  shape[3], 0.125f, 17, 0.25f, 3, 0.0625f, 5);
        for (int64_t r = 0; r < rows; ++r) {
            auto lo = 3 + (shape[0] == 1 ? 0 : r) * ip, ro = 5 + (shape[2] == 1 ? 0 : r) * rp, oo = 7 + r * opitch;
            if constexpr (RVV && std::is_same_v<T, uint8_t>) {
                // Legacy u8/floating fallback can reuse the first VL forever
                // on a nonmultiple width. Use its scalar f32 arithmetic here.
                for (int64_t c = 0; c < cols; ++c) {
                    const float lv    = (static_cast<int32_t>(lhs[lo + (shape[1] == 1 ? 0 : c)]) - 17) * 0.125f;
                    const float rv    = (static_cast<int32_t>(rhs[ro + (shape[3] == 1 ? 0 : c)]) - 3) * 0.25f;
                    const float value = (op == spe_binary_op::ADD ? lv + rv : lv * rv) / 0.0625f + 5;
                    expected[oo + c]  = static_cast<T>(std::nearbyintf(std::clamp(value, 0.0f, 255.0f)));
                }
                continue;
            }
            if constexpr (RVV && op == spe_binary_op::PReLU) {
                if (shape[1] == 1) {
                    for (int64_t c = 0; c < cols; ++c) {
                        double lv = (double(lhs[lo]) - 17) * 0.125f, rv = (double(rhs[ro + c]) - 3) * 0.25f;
                        double v         = std::nearbyintf((lv > 0 ? lv : lv * rv) / 0.0625f + 5);
                        expected[oo + c] = static_cast<T>(std::clamp(v, double(std::numeric_limits<T>::min()),
                                                                     double(std::numeric_limits<T>::max())));
                    }
                    continue;
                }
                // Repair the old wrapper's missing slope offset in the oracle.
                // Passing the already-shifted base keeps the original RVV math.
            }
            if (shape[1] == shape[3]) {
                auto legacy = &scalar::spe_binary_quantize<T, T, T, op, false>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
                if constexpr (RVV) {
                    legacy = &mlir::speir::spekernel::rvv::spe_binary_quantize<T, T, T, op, false>;
                }
#endif
                legacy(lhs.data(), lo, 1, rhs.data(), ro, 1, expected.data(), oo, 1, shape[1], shape[3], cols, 0.125f,
                       17, 0.25f, 3, 0.0625f, 5);
            } else {
                auto legacy = &scalar::spe_binary_quantize<T, T, T, op, true>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
                if constexpr (RVV) {
                    legacy = &mlir::speir::spekernel::rvv::spe_binary_quantize<T, T, T, op, true>;
                }
#endif
                if constexpr (RVV && op == spe_binary_op::PReLU) {
                    legacy(lhs.data(), lo, 1, rhs.data() + ro, 0, 1, expected.data(), oo, 1, shape[1], shape[3], cols,
                           0.125f, 17, 0.25f, 3, 0.0625f, 5);
                } else {
                    legacy(lhs.data(), lo, 1, rhs.data(), ro, 1, expected.data(), oo, 1, shape[1], shape[3], cols,
                           0.125f, 17, 0.25f, 3, 0.0625f, 5);
                }
            }
        }
        for (size_t i = 0; i < actual.size(); ++i) {
            Same(expected[i], actual[i]);
        }
    }
}

TEST(Pointwise2DArtifacts, PReluSemanticSelectsTheOrderedBinaryOperation) {
    EXPECT_EQ(SpeKernelBinaryOpId("pd_op.prelu"), static_cast<int>(spe_binary_op::PReLU));
}

TEST(Pointwise2DGeometry, EmptyViewsDoNotTouchNullStorage) {
    ext::scalar::spe_unary_2d<float, float, spe_unary_op::Relu>(nullptr, 0, 4, nullptr, 0, 4, 0, 11, nullptr);
    ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>(nullptr, 0, 1, nullptr, 0, 1, 3, 0,
                                                                              nullptr, 1, 0, 1, 0);
    ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::SUB>(nullptr, 0, 4, nullptr, 0, 4, nullptr, 0, 4, 0,
                                                                        11, 1, 11);
    ext::scalar::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL>(
        nullptr, 0, 1, nullptr, 0, 1, nullptr, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0);
    ext::scalar::spe_cast_2d<float, _spe_fp16_>(nullptr, 0, 4, nullptr, 0, 2, 0, 11);
    ext::scalar::spe_quantize_2d<float, int8_t>(nullptr, 0, 4, nullptr, 0, 1, 0, 11, 1, 0);
    ext::scalar::spe_dequantize_2d<int8_t, float>(nullptr, 0, 1, nullptr, 0, 4, 3, 0, 1, 0);
    ext::scalar::spe_requantize_2d<int8_t, int8_t>(nullptr, 0, 1, nullptr, 0, 1, 0, 11, 1, 0, 1, 0);
}

TEST(Pointwise2DGeometry, AssignmentDoesNotConsumeOldOutputAndExactAliasWorks) {
    std::array<float, 12> lhs{ 1, 2, 3, 90, 90, 90, 4, 5, 6, 90, 90, 90 },
        rhs{ 7, 8, 9, 90, 90, 90, 10, 11, 12, 90, 90, 90 }, out;
    out.fill(std::numeric_limits<float>::quiet_NaN());
    ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::ADD>(lhs.data(), 0, 24, rhs.data(), 0, 24,
                                                                        out.data(), 0, 24, 2, 3, 2, 3);
    EXPECT_EQ(out[0], 8);
    EXPECT_EQ(out[8], 18);
    EXPECT_TRUE(std::isnan(out[3]));
    ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::MUL_ADD>(lhs.data(), 0, 24, rhs.data(), 0, 24,
                                                                            out.data(), 0, 24, 2, 3, 2, 3);
    EXPECT_EQ(out[0], 15);
    EXPECT_EQ(out[8], 90);
    ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::SUB>(lhs.data(), 0, 24, rhs.data(), 0, 24,
                                                                        lhs.data(), 0, 24, 2, 3, 2, 3);
    EXPECT_EQ(lhs[0], -6);
    EXPECT_EQ(lhs[8], -6);
    EXPECT_EQ(lhs[3], 90);
}

TEST(Pointwise2DArtifacts, UnsupportedInstancesDoNotFallBackToThePublicABI) {
    EXPECT_THROW(SelectSpeUnary2DNs(0, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8), int(spe_unary_op::Relu)),
                 std::invalid_argument);
    EXPECT_FALSE(
        SupportsSpeUnary2D(int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32), int(spe_unary_op::Clip)));
    EXPECT_FALSE(
        SupportsSpeUnary2D(int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16), int(spe_unary_op::Clip)));
    EXPECT_THROW(
        SelectSpeUnary2DNs(0, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32), int(spe_unary_op::Clip)),
        std::invalid_argument);
    EXPECT_THROW(
        SelectSpeUnary2DNs(0, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16), int(spe_unary_op::Clip)),
        std::invalid_argument);
    EXPECT_THROW(SelectSpeCast2DNs(0, int(SpeKernelDType::kUnknown), int(SpeKernelDType::kFloat16)),
                 std::invalid_argument);
    EXPECT_THROW(SelectSpeCast2DNs(0, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kUnknown)),
                 std::invalid_argument);
    EXPECT_THROW(SelectSpeClip2DNs(0, int(SpeKernelDType::kBool)), std::invalid_argument);
    EXPECT_THROW(SelectSpeBitwiseUnary2DNs(0, int(SpeKernelDType::kFloat32), int(ext::spe_bitwise_op::Not)),
                 std::invalid_argument);
    EXPECT_THROW(SelectSpeRequantize2DNs(0, int(SpeKernelDType::kInt8), int(SpeKernelDType::kUInt8)),
                 std::invalid_argument);
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Relu) {
    UnaryLegacyRows<float, float, spe_unary_op::Relu, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_LeakyRelu) {
    UnaryLegacyRows<float, float, spe_unary_op::LeakyRelu, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Sigmoid) {
    UnaryLegacyRows<float, float, spe_unary_op::Sigmoid, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_HardSigmoid) {
    UnaryLegacyRows<float, float, spe_unary_op::HardSigmoid, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Swish) {
    UnaryLegacyRows<float, float, spe_unary_op::Swish, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_HardSwish) {
    UnaryLegacyRows<float, float, spe_unary_op::HardSwish, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Elu) {
    UnaryLegacyRows<float, float, spe_unary_op::Elu, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Selu) {
    UnaryLegacyRows<float, float, spe_unary_op::Selu, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_GeluTanh) {
    UnaryLegacyRows<float, float, spe_unary_op::GeluTanh, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_GeluErf) {
    UnaryLegacyRows<float, float, spe_unary_op::GeluErf, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Exp) {
    UnaryLegacyRows<float, float, spe_unary_op::Exp, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Sqrt) {
    UnaryLegacyRows<float, float, spe_unary_op::Sqrt, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Reciprocal) {
    UnaryLegacyRows<float, float, spe_unary_op::Reciprocal, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_RSqrt) {
    UnaryLegacyRows<float, float, spe_unary_op::RSqrt, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Abs) {
    UnaryLegacyRows<float, float, spe_unary_op::Abs, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Neg) {
    UnaryLegacyRows<float, float, spe_unary_op::Neg, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Log) {
    UnaryLegacyRows<float, float, spe_unary_op::Log, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Erf) {
    UnaryLegacyRows<float, float, spe_unary_op::Erf, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Softplus) {
    UnaryLegacyRows<float, float, spe_unary_op::Softplus, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Softsign) {
    UnaryLegacyRows<float, float, spe_unary_op::Softsign, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Sin) {
    UnaryLegacyRows<float, float, spe_unary_op::Sin, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Cos) {
    UnaryLegacyRows<float, float, spe_unary_op::Cos, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Tan) {
    UnaryLegacyRows<float, float, spe_unary_op::Tan, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Sinh) {
    UnaryLegacyRows<float, float, spe_unary_op::Sinh, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Cosh) {
    UnaryLegacyRows<float, float, spe_unary_op::Cosh, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Tanh) {
    UnaryLegacyRows<float, float, spe_unary_op::Tanh, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Floor) {
    UnaryLegacyRows<float, float, spe_unary_op::Floor, false>();
}

TEST(Pointwise2DScalar, unary_float_float_spe_unary_op_Ceil) {
    UnaryLegacyRows<float, float, spe_unary_op::Ceil, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_float_spe_unary_op_Exp) {
    UnaryLegacyRows<_spe_fp16_, float, spe_unary_op::Exp, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Relu) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Relu, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_LeakyRelu) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::LeakyRelu, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Tanh) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Tanh, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Sigmoid) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Sigmoid, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_HardSigmoid) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSigmoid, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Swish) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Swish, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_HardSwish) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSwish, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Elu) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Elu, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Selu) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Selu, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_GeluTanh) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluTanh, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_GeluErf) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluErf, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Exp) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Exp, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Sqrt) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Sqrt, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Reciprocal) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Reciprocal, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_RSqrt) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::RSqrt, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Abs) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Abs, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Neg) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Neg, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Log) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Log, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Erf) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Erf, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Softplus) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Softplus, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Softsign) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Softsign, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Sin) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Sin, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Cos) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Cos, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Tan) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Tan, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Sinh) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Sinh, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Cosh) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Cosh, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Floor) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Floor, false>();
}

TEST(Pointwise2DScalar, unary_spe_fp16_spe_fp16_spe_unary_op_Ceil) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Ceil, false>();
}

TEST(Pointwise2DScalar, unary_quantize_int8_t_int8_t_spe_unary_op_Relu) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::Relu, false>();
}

TEST(Pointwise2DScalar, unary_quantize_int8_t_int8_t_spe_unary_op_LeakyRelu) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::LeakyRelu, false>();
}

TEST(Pointwise2DScalar, unary_quantize_int8_t_int8_t_spe_unary_op_Tanh) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::Tanh, false>();
}

TEST(Pointwise2DScalar, unary_quantize_int8_t_int8_t_spe_unary_op_Sigmoid) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::Sigmoid, false>();
}

TEST(Pointwise2DScalar, unary_quantize_int8_t_int8_t_spe_unary_op_Clip) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::Clip, false>();
}

TEST(Pointwise2DScalar, unary_quantize_int8_t_int8_t_spe_unary_op_HardSigmoid) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::HardSigmoid, false>();
}

TEST(Pointwise2DScalar, unary_quantize_int8_t_int8_t_spe_unary_op_Swish) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::Swish, false>();
}

TEST(Pointwise2DScalar, unary_quantize_int8_t_int8_t_spe_unary_op_HardSwish) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::HardSwish, false>();
}

TEST(Pointwise2DScalar, unary_quantize_int8_t_int8_t_spe_unary_op_Elu) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::Elu, false>();
}

TEST(Pointwise2DScalar, unary_quantize_int8_t_int8_t_spe_unary_op_GeluTanh) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::GeluTanh, false>();
}

TEST(Pointwise2DScalar, unary_quantize_int8_t_int8_t_spe_unary_op_GeluErf) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::GeluErf, false>();
}

TEST(Pointwise2DScalar, unary_quantize_int8_t_int8_t_spe_unary_op_Abs) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::Abs, false>();
}

TEST(Pointwise2DScalar, unary_quantize_int8_t_int8_t_spe_unary_op_Erf) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::Erf, false>();
}

TEST(Pointwise2DScalar, unary_quantize_uint8_t_uint8_t_spe_unary_op_Relu) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::Relu, false>();
}

TEST(Pointwise2DScalar, unary_quantize_uint8_t_uint8_t_spe_unary_op_LeakyRelu) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::LeakyRelu, false>();
}

TEST(Pointwise2DScalar, unary_quantize_uint8_t_uint8_t_spe_unary_op_Tanh) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::Tanh, false>();
}

TEST(Pointwise2DScalar, unary_quantize_uint8_t_uint8_t_spe_unary_op_Sigmoid) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::Sigmoid, false>();
}

TEST(Pointwise2DScalar, unary_quantize_uint8_t_uint8_t_spe_unary_op_Clip) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::Clip, false>();
}

TEST(Pointwise2DScalar, unary_quantize_uint8_t_uint8_t_spe_unary_op_HardSigmoid) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::HardSigmoid, false>();
}

TEST(Pointwise2DScalar, unary_quantize_uint8_t_uint8_t_spe_unary_op_Swish) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::Swish, false>();
}

TEST(Pointwise2DScalar, unary_quantize_uint8_t_uint8_t_spe_unary_op_HardSwish) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::HardSwish, false>();
}

TEST(Pointwise2DScalar, unary_quantize_uint8_t_uint8_t_spe_unary_op_Elu) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::Elu, false>();
}

TEST(Pointwise2DScalar, unary_quantize_uint8_t_uint8_t_spe_unary_op_GeluTanh) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::GeluTanh, false>();
}

TEST(Pointwise2DScalar, unary_quantize_uint8_t_uint8_t_spe_unary_op_GeluErf) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::GeluErf, false>();
}

TEST(Pointwise2DScalar, unary_quantize_uint8_t_uint8_t_spe_unary_op_Abs) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::Abs, false>();
}

TEST(Pointwise2DScalar, unary_quantize_uint8_t_uint8_t_spe_unary_op_Erf) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::Erf, false>();
}

TEST(Pointwise2DScalar, unary_quantize_int8_t_float_spe_unary_op_Exp) {
    QuantizedUnaryLegacyRows<int8_t, float, spe_unary_op::Exp, false>();
}

TEST(Pointwise2DScalar, binary_quantize_int8_t_int8_t_int8_t_spe_binary_op_ADD) {
    QuantizedBinaryRows<int8_t, spe_binary_op::ADD, false>();
}

TEST(Pointwise2DScalar, binary_quantize_int8_t_int8_t_int8_t_spe_binary_op_MUL) {
    QuantizedBinaryRows<int8_t, spe_binary_op::MUL, false>();
}

TEST(Pointwise2DScalar, binary_quantize_int8_t_int8_t_int8_t_spe_binary_op_PReLU) {
    QuantizedBinaryRows<int8_t, spe_binary_op::PReLU, false>();
}

TEST(Pointwise2DScalar, binary_quantize_uint8_t_uint8_t_uint8_t_spe_binary_op_ADD) {
    QuantizedBinaryRows<uint8_t, spe_binary_op::ADD, false>();
}

TEST(Pointwise2DScalar, binary_quantize_uint8_t_uint8_t_uint8_t_spe_binary_op_MUL) {
    QuantizedBinaryRows<uint8_t, spe_binary_op::MUL, false>();
}

TEST(Pointwise2DScalar, cast_uint8_t_float) {
    CastLegacyRows<uint8_t, float, false>();
}

TEST(Pointwise2DScalar, cast_uint8_t_int32_t) {
    CastLegacyRows<uint8_t, int32_t, false>();
}

TEST(Pointwise2DScalar, cast_uint8_t_int64_t) {
    CastLegacyRows<uint8_t, int64_t, false>();
}

TEST(Pointwise2DScalar, cast_int32_t_float) {
    CastLegacyRows<int32_t, float, false>();
}

TEST(Pointwise2DScalar, cast_int64_t_spe_fp16) {
    CastLegacyRows<int64_t, _spe_fp16_, false>();
}

TEST(Pointwise2DScalar, cast_int32_t_uint8_t) {
    CastLegacyRows<int32_t, uint8_t, false>();
}

TEST(Pointwise2DScalar, cast_int32_t_int64_t) {
    CastLegacyRows<int32_t, int64_t, false>();
}

TEST(Pointwise2DScalar, cast_int64_t_float) {
    CastLegacyRows<int64_t, float, false>();
}

TEST(Pointwise2DScalar, cast_int64_t_uint8_t) {
    CastLegacyRows<int64_t, uint8_t, false>();
}

TEST(Pointwise2DScalar, cast_int64_t_int32_t) {
    CastLegacyRows<int64_t, int32_t, false>();
}

TEST(Pointwise2DScalar, cast_float_spe_fp16) {
    CastLegacyRows<float, _spe_fp16_, false>();
}

TEST(Pointwise2DScalar, cast_float_int32_t) {
    CastLegacyRows<float, int32_t, false>();
}

TEST(Pointwise2DScalar, cast_float_int64_t) {
    CastLegacyRows<float, int64_t, false>();
}

TEST(Pointwise2DScalar, cast_spe_fp16_float) {
    CastLegacyRows<_spe_fp16_, float, false>();
}

TEST(Pointwise2DScalar, cast_spe_fp16_int32_t) {
    CastLegacyRows<_spe_fp16_, int32_t, false>();
}

TEST(Pointwise2DScalar, cast_spe_fp16_int64_t) {
    CastLegacyRows<_spe_fp16_, int64_t, false>();
}

TEST(Pointwise2DScalar, binary_float_float_float_spe_binary_op_ADD) {
    BinaryLegacyRows<float, float, spe_binary_op::ADD, false>();
}

TEST(Pointwise2DScalar, binary_float_float_float_spe_binary_op_SUB) {
    BinaryLegacyRows<float, float, spe_binary_op::SUB, false>();
}

TEST(Pointwise2DScalar, binary_float_float_float_spe_binary_op_MUL) {
    BinaryLegacyRows<float, float, spe_binary_op::MUL, false>();
}

TEST(Pointwise2DScalar, binary_float_float_float_spe_binary_op_DIV) {
    BinaryLegacyRows<float, float, spe_binary_op::DIV, false>();
}

TEST(Pointwise2DScalar, binary_float_float_float_spe_binary_op_MUL_ADD) {
    BinaryLegacyRows<float, float, spe_binary_op::MUL_ADD, false>();
}

TEST(Pointwise2DScalar, binary_float_float_float_spe_binary_op_POW) {
    BinaryLegacyRows<float, float, spe_binary_op::POW, false>();
}

TEST(Pointwise2DScalar, binary_float_float_spe_fp16_spe_binary_op_ADD) {
    BinaryLegacyRows<float, _spe_fp16_, spe_binary_op::ADD, false>();
}

TEST(Pointwise2DScalar, binary_float_float_spe_fp16_spe_binary_op_SUB) {
    BinaryLegacyRows<float, _spe_fp16_, spe_binary_op::SUB, false>();
}

TEST(Pointwise2DScalar, binary_float_float_spe_fp16_spe_binary_op_MUL) {
    BinaryLegacyRows<float, _spe_fp16_, spe_binary_op::MUL, false>();
}

TEST(Pointwise2DScalar, binary_float_float_spe_fp16_spe_binary_op_DIV) {
    BinaryLegacyRows<float, _spe_fp16_, spe_binary_op::DIV, false>();
}

TEST(Pointwise2DScalar, binary_float_float_spe_fp16_spe_binary_op_MUL_ADD) {
    BinaryLegacyRows<float, _spe_fp16_, spe_binary_op::MUL_ADD, false>();
}

TEST(Pointwise2DScalar, binary_float_float_spe_fp16_spe_binary_op_POW) {
    BinaryLegacyRows<float, _spe_fp16_, spe_binary_op::POW, false>();
}

TEST(Pointwise2DScalar, binary_spe_fp16_spe_fp16_spe_fp16_spe_binary_op_ADD) {
    BinaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_binary_op::ADD, false>();
}

TEST(Pointwise2DScalar, binary_spe_fp16_spe_fp16_spe_fp16_spe_binary_op_SUB) {
    BinaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_binary_op::SUB, false>();
}

TEST(Pointwise2DScalar, binary_spe_fp16_spe_fp16_spe_fp16_spe_binary_op_MUL) {
    BinaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_binary_op::MUL, false>();
}

TEST(Pointwise2DScalar, binary_spe_fp16_spe_fp16_spe_fp16_spe_binary_op_DIV) {
    BinaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_binary_op::DIV, false>();
}

TEST(Pointwise2DScalar, binary_spe_fp16_spe_fp16_spe_fp16_spe_binary_op_MUL_ADD) {
    BinaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_binary_op::MUL_ADD, false>();
}

TEST(Pointwise2DScalar, binary_spe_fp16_spe_fp16_spe_fp16_spe_binary_op_POW) {
    BinaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_binary_op::POW, false>();
}

TEST(Pointwise2DScalar, binary_spe_fp16_spe_fp16_float_spe_binary_op_ADD) {
    BinaryLegacyRows<_spe_fp16_, float, spe_binary_op::ADD, false>();
}

TEST(Pointwise2DScalar, binary_spe_fp16_spe_fp16_float_spe_binary_op_SUB) {
    BinaryLegacyRows<_spe_fp16_, float, spe_binary_op::SUB, false>();
}

TEST(Pointwise2DScalar, binary_spe_fp16_spe_fp16_float_spe_binary_op_MUL) {
    BinaryLegacyRows<_spe_fp16_, float, spe_binary_op::MUL, false>();
}

TEST(Pointwise2DScalar, binary_spe_fp16_spe_fp16_float_spe_binary_op_DIV) {
    BinaryLegacyRows<_spe_fp16_, float, spe_binary_op::DIV, false>();
}

TEST(Pointwise2DScalar, binary_spe_fp16_spe_fp16_float_spe_binary_op_MUL_ADD) {
    BinaryLegacyRows<_spe_fp16_, float, spe_binary_op::MUL_ADD, false>();
}

TEST(Pointwise2DScalar, binary_spe_fp16_spe_fp16_float_spe_binary_op_POW) {
    BinaryLegacyRows<_spe_fp16_, float, spe_binary_op::POW, false>();
}

TEST(Pointwise2DScalar, binary_int64_t_int64_t_int64_t_spe_binary_op_ADD) {
    BinaryLegacyRows<int64_t, int64_t, spe_binary_op::ADD, false>();
}

TEST(Pointwise2DScalar, binary_int64_t_int64_t_int64_t_spe_binary_op_SUB) {
    BinaryLegacyRows<int64_t, int64_t, spe_binary_op::SUB, false>();
}

TEST(Pointwise2DScalar, binary_int64_t_int64_t_int64_t_spe_binary_op_MUL) {
    BinaryLegacyRows<int64_t, int64_t, spe_binary_op::MUL, false>();
}

TEST(Pointwise2DScalar, binary_int64_t_int64_t_int64_t_spe_binary_op_DIV) {
    BinaryLegacyRows<int64_t, int64_t, spe_binary_op::DIV, false>();
}

TEST(Pointwise2DScalar, binary_int64_t_int64_t_int64_t_spe_binary_op_MUL_ADD) {
    BinaryLegacyRows<int64_t, int64_t, spe_binary_op::MUL_ADD, false>();
}

TEST(Pointwise2DScalar, binary_int64_t_int64_t_int64_t_spe_binary_op_POW) {
    BinaryLegacyRows<int64_t, int64_t, spe_binary_op::POW, false>();
}

TEST(Pointwise2DScalar, binary_int32_t_int32_t_int32_t_spe_binary_op_ADD) {
    BinaryLegacyRows<int32_t, int32_t, spe_binary_op::ADD, false>();
}

TEST(Pointwise2DScalar, binary_int32_t_int32_t_int32_t_spe_binary_op_SUB) {
    BinaryLegacyRows<int32_t, int32_t, spe_binary_op::SUB, false>();
}

TEST(Pointwise2DScalar, binary_int32_t_int32_t_int32_t_spe_binary_op_MUL) {
    BinaryLegacyRows<int32_t, int32_t, spe_binary_op::MUL, false>();
}

TEST(Pointwise2DScalar, binary_int32_t_int32_t_int32_t_spe_binary_op_DIV) {
    BinaryLegacyRows<int32_t, int32_t, spe_binary_op::DIV, false>();
}

TEST(Pointwise2DScalar, binary_int32_t_int32_t_int32_t_spe_binary_op_MUL_ADD) {
    BinaryLegacyRows<int32_t, int32_t, spe_binary_op::MUL_ADD, false>();
}

TEST(Pointwise2DScalar, binary_int32_t_int32_t_int32_t_spe_binary_op_POW) {
    BinaryLegacyRows<int32_t, int32_t, spe_binary_op::POW, false>();
}

TEST(Pointwise2DScalar, binary_float_float_float_spe_binary_op_PReLU) {
    BinaryLegacyRows<float, float, spe_binary_op::PReLU, false>();
}

TEST(Pointwise2DScalar, binary_spe_fp16_spe_fp16_spe_fp16_spe_binary_op_PReLU) {
    BinaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_binary_op::PReLU, false>();
}

TEST(Pointwise2DScalar, quantize_float_int16_t) {
    QuantizeOnnxRows<float, int16_t, false>();
}

TEST(Pointwise2DScalar, quantize_float_int32_t) {
    QuantizeOnnxRows<float, int32_t, false>();
}

TEST(Pointwise2DScalar, quantize_float_uint8_t) {
    QuantizeOnnxRows<float, uint8_t, false>();
}

TEST(Pointwise2DScalar, quantize_float_int8_t) {
    QuantizeOnnxRows<float, int8_t, false>();
}

TEST(Pointwise2DScalar, quantize_spe_fp16_uint8_t) {
    QuantizeOnnxRows<_spe_fp16_, uint8_t, false>();
}

TEST(Pointwise2DScalar, quantize_spe_fp16_int8_t) {
    QuantizeOnnxRows<_spe_fp16_, int8_t, false>();
}

TEST(Pointwise2DScalar, dequantize_int16_t_float) {
    DequantizeLegacyRows<int16_t, float, false>();
}

TEST(Pointwise2DScalar, dequantize_int32_t_float) {
    DequantizeLegacyRows<int32_t, float, false>();
}

TEST(Pointwise2DScalar, dequantize_uint8_t_float) {
    DequantizeLegacyRows<uint8_t, float, false>();
}

TEST(Pointwise2DScalar, dequantize_int8_t_float) {
    DequantizeLegacyRows<int8_t, float, false>();
}

TEST(Pointwise2DScalar, requantize_int8_t_int8_t) {
    RequantizeLegacyBlock<int8_t, int8_t, false>();
}

TEST(Pointwise2DScalar, requantize_uint8_t_uint8_t) {
    RequantizeLegacyBlock<uint8_t, uint8_t, false>();
}

#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_Relu) {
    UnaryLegacyRows<float, float, spe_unary_op::Relu, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_LeakyRelu) {
    UnaryLegacyRows<float, float, spe_unary_op::LeakyRelu, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_Tanh) {
    UnaryLegacyRows<float, float, spe_unary_op::Tanh, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_Sigmoid) {
    UnaryLegacyRows<float, float, spe_unary_op::Sigmoid, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_HardSigmoid) {
    UnaryLegacyRows<float, float, spe_unary_op::HardSigmoid, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_Swish) {
    UnaryLegacyRows<float, float, spe_unary_op::Swish, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_HardSwish) {
    UnaryLegacyRows<float, float, spe_unary_op::HardSwish, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_Elu) {
    UnaryLegacyRows<float, float, spe_unary_op::Elu, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_Selu) {
    UnaryLegacyRows<float, float, spe_unary_op::Selu, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_GeluTanh) {
    UnaryLegacyRows<float, float, spe_unary_op::GeluTanh, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_GeluErf) {
    UnaryLegacyRows<float, float, spe_unary_op::GeluErf, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_Exp) {
    UnaryLegacyRows<float, float, spe_unary_op::Exp, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_Sqrt) {
    UnaryLegacyRows<float, float, spe_unary_op::Sqrt, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_Reciprocal) {
    UnaryLegacyRows<float, float, spe_unary_op::Reciprocal, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_RSqrt) {
    UnaryLegacyRows<float, float, spe_unary_op::RSqrt, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_Abs) {
    UnaryLegacyRows<float, float, spe_unary_op::Abs, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_Neg) {
    UnaryLegacyRows<float, float, spe_unary_op::Neg, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_Log) {
    UnaryLegacyRows<float, float, spe_unary_op::Log, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_Sin) {
    UnaryLegacyRows<float, float, spe_unary_op::Sin, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_Cos) {
    UnaryLegacyRows<float, float, spe_unary_op::Cos, true>();
}

TEST(Pointwise2DRvv, unary_float_float_spe_unary_op_Erf) {
    UnaryLegacyRows<float, float, spe_unary_op::Erf, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_float_spe_unary_op_Exp) {
    UnaryLegacyRows<_spe_fp16_, float, spe_unary_op::Exp, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_Relu) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Relu, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_LeakyRelu) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::LeakyRelu, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_Tanh) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Tanh, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_Sigmoid) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Sigmoid, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_HardSigmoid) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSigmoid, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_Swish) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Swish, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_HardSwish) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSwish, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_Elu) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Elu, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_Selu) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Selu, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_GeluTanh) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluTanh, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_GeluErf) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluErf, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_Exp) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Exp, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_Sqrt) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Sqrt, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_Reciprocal) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Reciprocal, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_RSqrt) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::RSqrt, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_Abs) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Abs, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_Neg) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Neg, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_Log) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Log, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_Sin) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Sin, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_Cos) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Cos, true>();
}

TEST(Pointwise2DRvv, unary_spe_fp16_spe_fp16_spe_unary_op_Erf) {
    UnaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_unary_op::Erf, true>();
}

TEST(Pointwise2DRvv, unary_quantize_int8_t_int8_t_spe_unary_op_Relu) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::Relu, true>();
}

TEST(Pointwise2DRvv, unary_quantize_int8_t_int8_t_spe_unary_op_LeakyRelu) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::LeakyRelu, true>();
}

TEST(Pointwise2DRvv, unary_quantize_int8_t_int8_t_spe_unary_op_Tanh) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::Tanh, true>();
}

TEST(Pointwise2DRvv, unary_quantize_int8_t_int8_t_spe_unary_op_Sigmoid) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::Sigmoid, true>();
}

TEST(Pointwise2DRvv, unary_quantize_int8_t_int8_t_spe_unary_op_Clip) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::Clip, true>();
}

TEST(Pointwise2DRvv, unary_quantize_int8_t_int8_t_spe_unary_op_HardSigmoid) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::HardSigmoid, true>();
}

TEST(Pointwise2DRvv, unary_quantize_int8_t_int8_t_spe_unary_op_Swish) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::Swish, true>();
}

TEST(Pointwise2DRvv, unary_quantize_int8_t_int8_t_spe_unary_op_HardSwish) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::HardSwish, true>();
}

TEST(Pointwise2DRvv, unary_quantize_int8_t_int8_t_spe_unary_op_Elu) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::Elu, true>();
}

TEST(Pointwise2DRvv, unary_quantize_int8_t_int8_t_spe_unary_op_GeluTanh) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::GeluTanh, true>();
}

TEST(Pointwise2DRvv, unary_quantize_int8_t_int8_t_spe_unary_op_GeluErf) {
    QuantizedUnaryLegacyRows<int8_t, int8_t, spe_unary_op::GeluErf, true>();
}

TEST(Pointwise2DRvv, unary_quantize_uint8_t_uint8_t_spe_unary_op_Relu) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::Relu, true>();
}

TEST(Pointwise2DRvv, unary_quantize_uint8_t_uint8_t_spe_unary_op_LeakyRelu) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::LeakyRelu, true>();
}

TEST(Pointwise2DRvv, unary_quantize_uint8_t_uint8_t_spe_unary_op_Tanh) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::Tanh, true>();
}

TEST(Pointwise2DRvv, unary_quantize_uint8_t_uint8_t_spe_unary_op_Sigmoid) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::Sigmoid, true>();
}

TEST(Pointwise2DRvv, unary_quantize_uint8_t_uint8_t_spe_unary_op_Clip) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::Clip, true>();
}

TEST(Pointwise2DRvv, unary_quantize_uint8_t_uint8_t_spe_unary_op_HardSigmoid) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::HardSigmoid, true>();
}

TEST(Pointwise2DRvv, unary_quantize_uint8_t_uint8_t_spe_unary_op_Swish) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::Swish, true>();
}

TEST(Pointwise2DRvv, unary_quantize_uint8_t_uint8_t_spe_unary_op_HardSwish) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::HardSwish, true>();
}

TEST(Pointwise2DRvv, unary_quantize_uint8_t_uint8_t_spe_unary_op_Elu) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::Elu, true>();
}

TEST(Pointwise2DRvv, unary_quantize_uint8_t_uint8_t_spe_unary_op_GeluTanh) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::GeluTanh, true>();
}

TEST(Pointwise2DRvv, unary_quantize_uint8_t_uint8_t_spe_unary_op_GeluErf) {
    QuantizedUnaryLegacyRows<uint8_t, uint8_t, spe_unary_op::GeluErf, true>();
}

TEST(Pointwise2DRvv, unary_quantize_int8_t_float_spe_unary_op_Exp) {
    QuantizedUnaryLegacyRows<int8_t, float, spe_unary_op::Exp, true>();
}

TEST(Pointwise2DRvv, binary_quantize_int8_t_int8_t_int8_t_spe_binary_op_PReLU) {
    QuantizedBinaryRows<int8_t, spe_binary_op::PReLU, true>();
}

TEST(Pointwise2DRvv, binary_quantize_int8_t_int8_t_int8_t_spe_binary_op_ADD) {
    QuantizedBinaryRows<int8_t, spe_binary_op::ADD, true>();
}

TEST(Pointwise2DRvv, binary_quantize_uint8_t_uint8_t_uint8_t_spe_binary_op_ADD) {
    QuantizedBinaryRows<uint8_t, spe_binary_op::ADD, true>();
}

TEST(Pointwise2DRvv, binary_quantize_int8_t_int8_t_int8_t_spe_binary_op_MUL) {
    QuantizedBinaryRows<int8_t, spe_binary_op::MUL, true>();
}

TEST(Pointwise2DRvv, binary_quantize_uint8_t_uint8_t_uint8_t_spe_binary_op_MUL) {
    QuantizedBinaryRows<uint8_t, spe_binary_op::MUL, true>();
}

TEST(Pointwise2DRvv, cast_uint8_t_float) {
    CastLegacyRows<uint8_t, float, true>();
}

TEST(Pointwise2DRvv, cast_uint8_t_int32_t) {
    CastLegacyRows<uint8_t, int32_t, true>();
}

TEST(Pointwise2DRvv, cast_uint8_t_int64_t) {
    CastLegacyRows<uint8_t, int64_t, true>();
}

TEST(Pointwise2DRvv, cast_int32_t_float) {
    CastLegacyRows<int32_t, float, true>();
}

TEST(Pointwise2DRvv, cast_int32_t_uint8_t) {
    CastLegacyRows<int32_t, uint8_t, true>();
}

TEST(Pointwise2DRvv, cast_int32_t_int64_t) {
    CastLegacyRows<int32_t, int64_t, true>();
}

TEST(Pointwise2DRvv, cast_int64_t_float) {
    CastLegacyRows<int64_t, float, true>();
}

TEST(Pointwise2DRvv, cast_int64_t_uint8_t) {
    CastLegacyRows<int64_t, uint8_t, true>();
}

TEST(Pointwise2DRvv, cast_int64_t_int32_t) {
    CastLegacyRows<int64_t, int32_t, true>();
}

TEST(Pointwise2DRvv, cast_float_spe_fp16) {
    CastLegacyRows<float, _spe_fp16_, true>();
}

TEST(Pointwise2DRvv, cast_float_int32_t) {
    CastLegacyRows<float, int32_t, true>();
}

TEST(Pointwise2DRvv, cast_float_int64_t) {
    CastLegacyRows<float, int64_t, true>();
}

TEST(Pointwise2DRvv, cast_spe_fp16_float) {
    CastLegacyRows<_spe_fp16_, float, true>();
}

TEST(Pointwise2DRvv, cast_spe_fp16_int32_t) {
    CastLegacyRows<_spe_fp16_, int32_t, true>();
}

TEST(Pointwise2DRvv, cast_spe_fp16_int64_t) {
    CastLegacyRows<_spe_fp16_, int64_t, true>();
}

TEST(Pointwise2DRvv, binary_float_float_float_spe_binary_op_ADD) {
    BinaryLegacyRows<float, float, spe_binary_op::ADD, true>();
}

TEST(Pointwise2DRvv, binary_float_float_float_spe_binary_op_SUB) {
    BinaryLegacyRows<float, float, spe_binary_op::SUB, true>();
}

TEST(Pointwise2DRvv, binary_float_float_float_spe_binary_op_MUL) {
    BinaryLegacyRows<float, float, spe_binary_op::MUL, true>();
}

TEST(Pointwise2DRvv, binary_float_float_float_spe_binary_op_DIV) {
    BinaryLegacyRows<float, float, spe_binary_op::DIV, true>();
}

TEST(Pointwise2DRvv, binary_float_float_float_spe_binary_op_MUL_ADD) {
    BinaryLegacyRows<float, float, spe_binary_op::MUL_ADD, true>();
}

TEST(Pointwise2DRvv, binary_float_float_float_spe_binary_op_POW) {
    BinaryLegacyRows<float, float, spe_binary_op::POW, true>();
}

TEST(Pointwise2DRvv, binary_float_float_float_spe_binary_op_PReLU) {
    BinaryLegacyRows<float, float, spe_binary_op::PReLU, true>();
}

TEST(Pointwise2DRvv, binary_spe_fp16_spe_fp16_spe_fp16_spe_binary_op_ADD) {
    BinaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_binary_op::ADD, true>();
}

TEST(Pointwise2DRvv, binary_spe_fp16_spe_fp16_spe_fp16_spe_binary_op_SUB) {
    BinaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_binary_op::SUB, true>();
}

TEST(Pointwise2DRvv, binary_spe_fp16_spe_fp16_spe_fp16_spe_binary_op_MUL) {
    BinaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_binary_op::MUL, true>();
}

TEST(Pointwise2DRvv, binary_spe_fp16_spe_fp16_spe_fp16_spe_binary_op_DIV) {
    BinaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_binary_op::DIV, true>();
}

TEST(Pointwise2DRvv, binary_spe_fp16_spe_fp16_spe_fp16_spe_binary_op_MUL_ADD) {
    BinaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_binary_op::MUL_ADD, true>();
}

TEST(Pointwise2DRvv, binary_spe_fp16_spe_fp16_spe_fp16_spe_binary_op_POW) {
    BinaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_binary_op::POW, true>();
}

TEST(Pointwise2DRvv, binary_spe_fp16_spe_fp16_spe_fp16_spe_binary_op_PReLU) {
    BinaryLegacyRows<_spe_fp16_, _spe_fp16_, spe_binary_op::PReLU, true>();
}

TEST(Pointwise2DRvv, quantize_float_int16_t) {
    QuantizeOnnxRows<float, int16_t, true>();
}

TEST(Pointwise2DRvv, quantize_float_int32_t) {
    QuantizeOnnxRows<float, int32_t, true>();
}

TEST(Pointwise2DRvv, quantize_float_uint8_t) {
    QuantizeOnnxRows<float, uint8_t, true>();
}

TEST(Pointwise2DRvv, quantize_float_int8_t) {
    QuantizeOnnxRows<float, int8_t, true>();
}

TEST(Pointwise2DRvv, quantize_spe_fp16_uint8_t) {
    QuantizeOnnxRows<_spe_fp16_, uint8_t, true>();
}

TEST(Pointwise2DRvv, quantize_spe_fp16_int8_t) {
    QuantizeOnnxRows<_spe_fp16_, int8_t, true>();
}

TEST(Pointwise2DRvv, dequantize_int16_t_float) {
    DequantizeLegacyRows<int16_t, float, true>();
}

TEST(Pointwise2DRvv, dequantize_int32_t_float) {
    DequantizeLegacyRows<int32_t, float, true>();
}

TEST(Pointwise2DRvv, dequantize_uint8_t_float) {
    DequantizeLegacyRows<uint8_t, float, true>();
}

TEST(Pointwise2DRvv, dequantize_int8_t_float) {
    DequantizeLegacyRows<int8_t, float, true>();
}

// Distinct signed row data makes reading a previous row or an ungenerated lane
// observable; complete allocations also expose stores into row gaps or guards.
void CheckDequantizeS8RowBatch(int64_t rows, int64_t cols, int64_t output_gap) {
    SCOPED_TRACE(::testing::Message() << "rows=" << rows << " cols=" << cols << " gap=" << output_gap);
    const int64_t output_pitch = cols + output_gap;
    for (int phase = 0; phase < 2; ++phase) {
        std::vector<int8_t> input(7 + rows * cols + 16, int8_t{ -101 });
        std::vector<float>  actual(3 + rows * output_pitch + 16, 27.25f), expected = actual;
        const int32_t       zero_point = phase == 0 ? -113 : 109;
        const float         scale      = phase == 0 ? 0.037f : 0.123f;
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t col = 0; col < cols; ++col) {
                const int8_t value          = static_cast<int8_t>((row * 73 + col * 31 + phase * 67) % 256 - 128);
                input[7 + row * cols + col] = value;
                expected[3 + row * output_pitch + col] = static_cast<float>(int(value) - zero_point) * scale;
            }
        }
        const auto original = input;
        ext::rvv::spe_dequantize_2d<int8_t, float>(input.data(), 7, cols, actual.data(), 3 * sizeof(float),
                                                   output_pitch * sizeof(float), rows, cols, scale, zero_point);
        EXPECT_EQ(input, original);
        EXPECT_EQ(actual, expected);
    }
}

TEST(Pointwise2DRvv, DequantizeS8RowBatchPreservesSourceAndPitchGaps) {
    const int64_t capacity   = __riscv_vsetvlmax_e8m1();
    const int64_t cols       = capacity / 5 + 1;
    const int64_t batch_rows = capacity / cols;
    ASSERT_GE(batch_rows, 2);
    // Multiple batches, then a partial batch with >=2 rows. Later rows read
    // source lanes above the reduced row VL, including across m4 registers.
    CheckDequantizeS8RowBatch(2 * batch_rows + 2, cols, 9);
    CheckDequantizeS8RowBatch(9, 7, 13);
}

TEST(Pointwise2DRvv, DequantizeS8RowBatchTailAndEligibilityBoundaries) {
    const int64_t capacity = __riscv_vsetvlmax_e8m1();
    CheckDequantizeS8RowBatch(2, capacity / 2, 5);      // exactly two rows fit
    CheckDequantizeS8RowBatch(3, capacity / 2, 5);      // singleton resumes old VL loop
    CheckDequantizeS8RowBatch(3, capacity / 2 + 1, 5);  // only one row fits
    CheckDequantizeS8RowBatch(1, 7, 5);                 // single-row call
    CheckDequantizeS8RowBatch(3, capacity + 3, 5);      // original full-VL + tail loop
    CheckDequantizeS8RowBatch(3, capacity / 3, 0);      // dense output stays dense
}

TEST(Pointwise2DRvv, requantize_int8_t_int8_t) {
    RequantizeLegacyBlock<int8_t, int8_t, true>();
}

TEST(Pointwise2DRvv, requantize_uint8_t_uint8_t) {
    RequantizeLegacyBlock<uint8_t, uint8_t, true>();
}
#endif

#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
TEST(Pointwise2DRvv, MixedMultiplyCoversVectorVectorAndBothScalarDirections) {
    std::array<float, 20>      a, b;
    std::array<_spe_fp16_, 20> out;
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = 0.25f * (i + 1);
        b[i] = 0.5f * (i + 1);
    }
    for (auto shape : std::array<std::array<int64_t, 4>, 3>{
             { { 2, 3, 2, 3 }, { 2, 3, 2, 1 }, { 2, 1, 2, 3 } }
    }) {
        out.fill(static_cast<_spe_fp16_>(27));
        ext::rvv::spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::MUL>(
            a.data(), 4, 24, b.data(), 8, 28, out.data(), 2, 16, shape[0], shape[1], shape[2], shape[3]);
        for (int r = 0; r < 2; ++r) {
            for (int c = 0; c < 3; ++c) {
                Same(static_cast<_spe_fp16_>(a[1 + r * 6 + (shape[1] == 1 ? 0 : c)] *
                                             b[2 + r * 7 + (shape[3] == 1 ? 0 : c)]),
                     out[1 + r * 8 + c]);
            }
        }
        Same(static_cast<_spe_fp16_>(27), out[4]);
    }
}
#endif

template <auto Fn> void ExportedArtifact(SpeKernelNs selected, SpeKernelArch expected) {
    static volatile auto retained = Fn;
    EXPECT_NE(retained, nullptr);
    EXPECT_EQ(selected.scope, SpeKernelScope::kSpeKernelExt);
    EXPECT_EQ(selected.arch, expected);
}

template <typename I, auto Fn> void CheckBooleanCastRows() {
    constexpr int64_t      rows = 2, cols = 517, input_pitch = cols + 3, output_pitch = cols + 7;
    constexpr I            high = sizeof(I) == 8 ? static_cast<I>(int64_t{ 1 } << 40) : I{ 256 };
    const std::array<I, 7> values{ 0, 1, -1, 256, -256, high, std::numeric_limits<I>::min() };
    std::vector<I>         input(1 + rows * input_pitch, 0);
    std::vector<uint8_t>   output(2 + rows * output_pitch, 0xa5), expected = output;
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t col = 0; col < cols; ++col) {
            const auto value                       = values[(row + col) % values.size()];
            input[1 + row * input_pitch + col]     = value;
            expected[2 + row * output_pitch + col] = value != 0;
        }
    }

    Fn(input.data(), sizeof(I), input_pitch * sizeof(I), output.data(), 2, output_pitch, rows, cols);
    EXPECT_EQ(output, expected);
}

template <typename F, auto Fn> void CheckFloatBooleanCastRows() {
    constexpr int64_t          rows = 2, cols = 517, input_pitch = cols + 3, output_pitch = cols + 7;
    const std::array<float, 8> raw{ 0.0f,
                                    -0.0f,
                                    1.0f,
                                    -0.25f,
                                    1e-4f,
                                    std::numeric_limits<float>::infinity(),
                                    -std::numeric_limits<float>::infinity(),
                                    std::numeric_limits<float>::quiet_NaN() };
    std::vector<F>             input(1 + rows * input_pitch, static_cast<F>(0.0f));
    std::vector<uint8_t>       output(2 + rows * output_pitch, 0xa5), expected = output;
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t col = 0; col < cols; ++col) {
            const float value                      = raw[(row + col) % raw.size()];
            input[1 + row * input_pitch + col]     = static_cast<F>(value);
            expected[2 + row * output_pitch + col] = (value != 0.0f) ? 1u : 0u;
        }
    }

    Fn(input.data(), sizeof(F), input_pitch * sizeof(F), output.data(), 2, output_pitch, rows, cols);
    EXPECT_EQ(output, expected);
}

TEST(Pointwise2DBooleanCast, ScalarPreservesNonzeroSemanticsAndRowGaps) {
    const auto output_dtype = SpeKernelDTypeId("bool");
    ExportedArtifact<&ext::scalar::spe_cast_2d<int32_t, bool>>(
        SelectSpeCast2DNs(0, int(SpeKernelDType::kInt32), output_dtype), SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<int64_t, bool>>(
        SelectSpeCast2DNs(0, int(SpeKernelDType::kInt64), output_dtype), SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<float, bool>>(
        SelectSpeCast2DNs(0, int(SpeKernelDType::kFloat32), output_dtype), SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<_spe_fp16_, bool>>(
        SelectSpeCast2DNs(0, int(SpeKernelDType::kFloat16), output_dtype), SpeKernelArch::kScalar);
    CheckBooleanCastRows<int32_t, &ext::scalar::spe_cast_2d<int32_t, bool>>();
    CheckBooleanCastRows<int64_t, &ext::scalar::spe_cast_2d<int64_t, bool>>();
    CheckFloatBooleanCastRows<float, &ext::scalar::spe_cast_2d<float, bool>>();
    CheckFloatBooleanCastRows<_spe_fp16_, &ext::scalar::spe_cast_2d<_spe_fp16_, bool>>();
}

#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
TEST(Pointwise2DBooleanCast, RvvPreservesNonzeroSemanticsAndVectorTails) {
    SpineArchInfoDef arch{};
    arch.fields.core_ext_info.fields.rvv = 1;
    const auto output_dtype              = SpeKernelDTypeId("bool");
    ExportedArtifact<&ext::rvv::spe_cast_2d<int32_t, bool>>(
        SelectSpeCast2DNs(arch.value, int(SpeKernelDType::kInt32), output_dtype), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<int64_t, bool>>(
        SelectSpeCast2DNs(arch.value, int(SpeKernelDType::kInt64), output_dtype), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<float, bool>>(
        SelectSpeCast2DNs(arch.value, int(SpeKernelDType::kFloat32), output_dtype), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<_spe_fp16_, bool>>(
        SelectSpeCast2DNs(arch.value, int(SpeKernelDType::kFloat16), output_dtype), SpeKernelArch::kRvv);
    CheckBooleanCastRows<int32_t, &ext::rvv::spe_cast_2d<int32_t, bool>>();
    CheckBooleanCastRows<int64_t, &ext::rvv::spe_cast_2d<int64_t, bool>>();
    CheckFloatBooleanCastRows<float, &ext::rvv::spe_cast_2d<float, bool>>();
    CheckFloatBooleanCastRows<_spe_fp16_, &ext::rvv::spe_cast_2d<_spe_fp16_, bool>>();
}
#endif

TEST(Pointwise2DArtifacts, EveryRegisteredInstanceLinksToItsDeclaredScope) {
    ExportedArtifact<&ext::scalar::spe_dequantize_2d<uint8_t, _spe_fp16_>>(
        SelectSpeDequantize2DNs(0, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kFloat16)), SpeKernelArch::kScalar);

    constexpr uint64_t scalar_arch = 0;
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Relu>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Relu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::LeakyRelu>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::LeakyRelu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Sigmoid>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Sigmoid)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::HardSigmoid>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::HardSigmoid)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Swish>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Swish)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::HardSwish>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::HardSwish)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Elu>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Elu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Selu>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Selu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Celu>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Celu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::GeluTanh>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::GeluTanh)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::GeluErf>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::GeluErf)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Exp>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Exp)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Sqrt>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Sqrt)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Reciprocal>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Reciprocal)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::RSqrt>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::RSqrt)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Abs>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Abs)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Neg>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Neg)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Log>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Log)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Erf>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Erf)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Softplus>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Softplus)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Softsign>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Softsign)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Sin>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Sin)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Cos>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Cos)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Tan>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Tan)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Sinh>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Sinh)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Cosh>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Cosh)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Tanh>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Tanh)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Floor>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Floor)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<float, float, spe_unary_op::Ceil>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Ceil)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, float, spe_unary_op::Exp>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Exp)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Relu>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Relu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::LeakyRelu>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::LeakyRelu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Tanh>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Tanh)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sigmoid>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Sigmoid)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSigmoid>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::HardSigmoid)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Swish>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Swish)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSwish>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::HardSwish)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Elu>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Elu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Selu>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Selu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Celu>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Celu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluTanh>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::GeluTanh)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluErf>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::GeluErf)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Exp>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Exp)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sqrt>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Sqrt)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Reciprocal>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Reciprocal)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::RSqrt>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::RSqrt)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Abs>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Abs)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Neg>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Neg)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Log>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Log)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Erf>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Erf)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Softplus>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Softplus)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Softsign>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Softsign)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sin>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Sin)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Cos>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Cos)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Tan>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Tan)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sinh>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Sinh)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Cosh>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Cosh)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Floor>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Floor)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Ceil>>(
        SelectSpeUnary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Ceil)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Relu>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::Relu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::LeakyRelu>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::LeakyRelu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Tanh>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::Tanh)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::Sigmoid)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Clip>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::Clip)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::HardSigmoid>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::HardSigmoid)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Swish>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::Swish)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::HardSwish>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::HardSwish)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Elu>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::Elu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::GeluTanh>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::GeluTanh)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::GeluErf>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::GeluErf)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Abs>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::Abs)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Erf>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::Erf)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Relu>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::Relu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::LeakyRelu>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::LeakyRelu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Tanh>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::Tanh)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Sigmoid>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::Sigmoid)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Clip>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::Clip)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::HardSigmoid>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::HardSigmoid)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Swish>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::Swish)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::HardSwish>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::HardSwish)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Elu>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::Elu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::GeluTanh>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::GeluTanh)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::GeluErf>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::GeluErf)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Abs>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::Abs)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Erf>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::Erf)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_unary_2d_quantize<int8_t, float, spe_unary_op::Exp>>(
        SelectSpeUnary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kFloat32),
                                   int(spe_unary_op::Exp)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD>>(
        SelectSpeBinary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                    int(SpeKernelDType::kInt8), int(spe_binary_op::ADD)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL>>(
        SelectSpeBinary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                    int(SpeKernelDType::kInt8), int(spe_binary_op::MUL)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::PReLU>>(
        SelectSpeBinary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                    int(SpeKernelDType::kInt8), int(spe_binary_op::PReLU)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::ADD>>(
        SelectSpeBinary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                    int(SpeKernelDType::kUInt8), int(spe_binary_op::ADD)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::MUL>>(
        SelectSpeBinary2DQuantizeNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                    int(SpeKernelDType::kUInt8), int(spe_binary_op::MUL)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<int8_t, int32_t>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt32)),
        SpeKernelArch::kScalar);
    {
        std::array<int8_t, 4>  in{ -128, -1, 0, 127 };
        std::array<int32_t, 4> out{};
        ext::scalar::spe_cast_2d<int8_t, int32_t>(in.data(), 0, 4, out.data(), 0, 16, 1, 4);
        EXPECT_EQ(out, (std::array<int32_t, 4>{ -128, -1, 0, 127 }));
    }
    ExportedArtifact<&ext::scalar::spe_cast_2d<uint8_t, float>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kFloat32)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<uint8_t, _spe_fp16_>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kFloat16)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<uint8_t, int32_t>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kInt32)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<uint8_t, int64_t>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kInt64)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<int32_t, float>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kInt32), int(SpeKernelDType::kFloat32)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<int32_t, _spe_fp16_>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kInt32), int(SpeKernelDType::kFloat16)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<int64_t, _spe_fp16_>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kInt64), int(SpeKernelDType::kFloat16)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<int32_t, uint8_t>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kInt32), int(SpeKernelDType::kUInt8)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<int32_t, int64_t>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kInt32), int(SpeKernelDType::kInt64)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<int64_t, float>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kInt64), int(SpeKernelDType::kFloat32)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<int64_t, uint8_t>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kInt64), int(SpeKernelDType::kUInt8)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<int64_t, int32_t>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kInt64), int(SpeKernelDType::kInt32)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<float, _spe_fp16_>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat16)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<float, int32_t>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kInt32)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<float, int64_t>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kInt64)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<_spe_fp16_, float>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat32)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<_spe_fp16_, int32_t>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kInt32)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_cast_2d<_spe_fp16_, int64_t>>(
        SelectSpeCast2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kInt64)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::ADD>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::ADD)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::SUB>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::SUB)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::MUL>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::MUL)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::DIV>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::DIV)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::MUL_ADD>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::MUL_ADD)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::POW>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::POW)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::ADD>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::ADD)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::SUB>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::SUB)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::MUL>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::MUL)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::DIV>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::DIV)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::MUL_ADD>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::MUL_ADD)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::POW>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::POW)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::ADD>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::ADD)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::SUB>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::SUB)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::MUL>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::MUL)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::DIV>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::DIV)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::MUL_ADD>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::MUL_ADD)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::POW>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::POW)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::ADD>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::ADD)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::SUB>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::SUB)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::MUL>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::MUL)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::DIV>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::DIV)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::MUL_ADD>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::MUL_ADD)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::POW>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::POW)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::ADD>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kInt64), int(SpeKernelDType::kInt64),
                            int(SpeKernelDType::kInt64), int(spe_binary_op::ADD)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::SUB>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kInt64), int(SpeKernelDType::kInt64),
                            int(SpeKernelDType::kInt64), int(spe_binary_op::SUB)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::MUL>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kInt64), int(SpeKernelDType::kInt64),
                            int(SpeKernelDType::kInt64), int(spe_binary_op::MUL)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::DIV>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kInt64), int(SpeKernelDType::kInt64),
                            int(SpeKernelDType::kInt64), int(spe_binary_op::DIV)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::MUL_ADD>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kInt64), int(SpeKernelDType::kInt64),
                            int(SpeKernelDType::kInt64), int(spe_binary_op::MUL_ADD)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::POW>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kInt64), int(SpeKernelDType::kInt64),
                            int(SpeKernelDType::kInt64), int(spe_binary_op::POW)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::ADD>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kInt32), int(SpeKernelDType::kInt32),
                            int(SpeKernelDType::kInt32), int(spe_binary_op::ADD)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::SUB>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kInt32), int(SpeKernelDType::kInt32),
                            int(SpeKernelDType::kInt32), int(spe_binary_op::SUB)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::MUL>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kInt32), int(SpeKernelDType::kInt32),
                            int(SpeKernelDType::kInt32), int(spe_binary_op::MUL)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::DIV>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kInt32), int(SpeKernelDType::kInt32),
                            int(SpeKernelDType::kInt32), int(spe_binary_op::DIV)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::MUL_ADD>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kInt32), int(SpeKernelDType::kInt32),
                            int(SpeKernelDType::kInt32), int(spe_binary_op::MUL_ADD)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::POW>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kInt32), int(SpeKernelDType::kInt32),
                            int(SpeKernelDType::kInt32), int(spe_binary_op::POW)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::PReLU>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::PReLU)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::PReLU>>(
        SelectSpeBinary2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::PReLU)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_quantize_2d<float, int16_t>>(
        SelectSpeQuantize2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kInt16)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_quantize_2d<float, int32_t>>(
        SelectSpeQuantize2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kInt32)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_quantize_2d<float, uint8_t>>(
        SelectSpeQuantize2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kUInt8)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_quantize_2d<float, int8_t>>(
        SelectSpeQuantize2DNs(scalar_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kInt8)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_quantize_2d<_spe_fp16_, uint8_t>>(
        SelectSpeQuantize2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kUInt8)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_quantize_2d<_spe_fp16_, int8_t>>(
        SelectSpeQuantize2DNs(scalar_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kInt8)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_dequantize_2d<int16_t, float>>(
        SelectSpeDequantize2DNs(scalar_arch, int(SpeKernelDType::kInt16), int(SpeKernelDType::kFloat32)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_dequantize_2d<int32_t, float>>(
        SelectSpeDequantize2DNs(scalar_arch, int(SpeKernelDType::kInt32), int(SpeKernelDType::kFloat32)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_dequantize_2d<uint8_t, float>>(
        SelectSpeDequantize2DNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kFloat32)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_dequantize_2d<int8_t, float>>(
        SelectSpeDequantize2DNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kFloat32)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_requantize_2d<int8_t, int8_t>>(
        SelectSpeRequantize2DNs(scalar_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_requantize_2d<uint8_t, uint8_t>>(
        SelectSpeRequantize2DNs(scalar_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8)),
        SpeKernelArch::kScalar);
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
    SpineArchInfoDef info{};
    info.fields.core_ext_info.fields.rvv = 1;
    const uint64_t rvv_arch              = info.value;
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::Relu>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Relu)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::LeakyRelu>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::LeakyRelu)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::Tanh>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Tanh)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::Sigmoid>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Sigmoid)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::HardSigmoid>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::HardSigmoid)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::Swish>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Swish)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::HardSwish>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::HardSwish)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::Elu>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Elu)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::Selu>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Selu)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::GeluTanh>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::GeluTanh)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::GeluErf>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::GeluErf)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::Exp>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Exp)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::Sqrt>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Sqrt)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::Reciprocal>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Reciprocal)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::RSqrt>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::RSqrt)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::Abs>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Abs)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::Neg>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Neg)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::Log>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Log)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::Sin>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Sin)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::Cos>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Cos)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<float, float, spe_unary_op::Erf>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Erf)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, float, spe_unary_op::Exp>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Exp)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Relu>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Relu)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::LeakyRelu>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::LeakyRelu)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Tanh>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Tanh)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sigmoid>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Sigmoid)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSigmoid>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::HardSigmoid)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Swish>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Swish)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSwish>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::HardSwish)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Elu>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Elu)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Selu>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Selu)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluTanh>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::GeluTanh)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluErf>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::GeluErf)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Exp>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Exp)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sqrt>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Sqrt)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Reciprocal>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Reciprocal)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::RSqrt>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::RSqrt)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Abs>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Abs)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Neg>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Neg)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Log>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Log)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sin>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Sin)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Cos>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Cos)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Erf>>(
        SelectSpeUnary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Erf)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Relu>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::Relu)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::LeakyRelu>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::LeakyRelu)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Tanh>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::Tanh)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::Sigmoid)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Clip>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::Clip)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::HardSigmoid>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::HardSigmoid)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Swish>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::Swish)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::HardSwish>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::HardSwish)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Elu>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::Elu)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::GeluTanh>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::GeluTanh)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::GeluErf>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                   int(spe_unary_op::GeluErf)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Relu>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::Relu)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::LeakyRelu>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::LeakyRelu)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Tanh>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::Tanh)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Sigmoid>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::Sigmoid)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Clip>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::Clip)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::HardSigmoid>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::HardSigmoid)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Swish>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::Swish)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::HardSwish>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::HardSwish)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Elu>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::Elu)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::GeluTanh>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::GeluTanh)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::GeluErf>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                   int(spe_unary_op::GeluErf)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_unary_2d_quantize<int8_t, float, spe_unary_op::Exp>>(
        SelectSpeUnary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kFloat32),
                                   int(spe_unary_op::Exp)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::PReLU>>(
        SelectSpeBinary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                    int(SpeKernelDType::kInt8), int(spe_binary_op::PReLU)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD>>(
        SelectSpeBinary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                    int(SpeKernelDType::kInt8), int(spe_binary_op::ADD)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::ADD>>(
        SelectSpeBinary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                    int(SpeKernelDType::kUInt8), int(spe_binary_op::ADD)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL>>(
        SelectSpeBinary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8),
                                    int(SpeKernelDType::kInt8), int(spe_binary_op::MUL)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::MUL>>(
        SelectSpeBinary2DQuantizeNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8),
                                    int(SpeKernelDType::kUInt8), int(spe_binary_op::MUL)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<uint8_t, float>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kFloat32)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<uint8_t, _spe_fp16_>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kFloat16)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<int8_t, int32_t>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt32)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<uint8_t, int32_t>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kInt32)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<uint8_t, int64_t>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kInt64)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<int32_t, float>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kInt32), int(SpeKernelDType::kFloat32)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<int32_t, _spe_fp16_>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kInt32), int(SpeKernelDType::kFloat16)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<int32_t, uint8_t>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kInt32), int(SpeKernelDType::kUInt8)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<int32_t, int64_t>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kInt32), int(SpeKernelDType::kInt64)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<int64_t, float>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kInt64), int(SpeKernelDType::kFloat32)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<int64_t, uint8_t>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kInt64), int(SpeKernelDType::kUInt8)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<int64_t, int32_t>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kInt64), int(SpeKernelDType::kInt32)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<float, _spe_fp16_>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat16)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<float, int32_t>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kInt32)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<float, int64_t>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kInt64)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<_spe_fp16_, float>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat32)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<_spe_fp16_, int32_t>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kInt32)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_cast_2d<_spe_fp16_, int64_t>>(
        SelectSpeCast2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kInt64)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::ADD>>(
        SelectSpeBinary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::ADD)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::SUB>>(
        SelectSpeBinary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::SUB)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::MUL>>(
        SelectSpeBinary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::MUL)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::DIV>>(
        SelectSpeBinary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::DIV)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::MUL_ADD>>(
        SelectSpeBinary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::MUL_ADD)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::POW>>(
        SelectSpeBinary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::POW)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::PReLU>>(
        SelectSpeBinary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::PReLU)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::ADD>>(
        SelectSpeBinary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::ADD)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::SUB>>(
        SelectSpeBinary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::SUB)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::MUL>>(
        SelectSpeBinary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::MUL)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::DIV>>(
        SelectSpeBinary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::DIV)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::MUL_ADD>>(
        SelectSpeBinary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::MUL_ADD)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::POW>>(
        SelectSpeBinary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::POW)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::PReLU>>(
        SelectSpeBinary2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::PReLU)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::MUL>>(
        SelectSpeBinary2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::MUL)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_quantize_2d<float, int16_t>>(
        SelectSpeQuantize2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kInt16)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_quantize_2d<float, int32_t>>(
        SelectSpeQuantize2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kInt32)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_quantize_2d<float, uint8_t>>(
        SelectSpeQuantize2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kUInt8)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_quantize_2d<float, int8_t>>(
        SelectSpeQuantize2DNs(rvv_arch, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kInt8)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_quantize_2d<_spe_fp16_, uint8_t>>(
        SelectSpeQuantize2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kUInt8)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_quantize_2d<_spe_fp16_, int8_t>>(
        SelectSpeQuantize2DNs(rvv_arch, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kInt8)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_dequantize_2d<int16_t, float>>(
        SelectSpeDequantize2DNs(rvv_arch, int(SpeKernelDType::kInt16), int(SpeKernelDType::kFloat32)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_dequantize_2d<int32_t, float>>(
        SelectSpeDequantize2DNs(rvv_arch, int(SpeKernelDType::kInt32), int(SpeKernelDType::kFloat32)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_dequantize_2d<uint8_t, float>>(
        SelectSpeDequantize2DNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kFloat32)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_dequantize_2d<int8_t, float>>(
        SelectSpeDequantize2DNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kFloat32)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_requantize_2d<int8_t, int8_t>>(
        SelectSpeRequantize2DNs(rvv_arch, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8)), SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_requantize_2d<uint8_t, uint8_t>>(
        SelectSpeRequantize2DNs(rvv_arch, int(SpeKernelDType::kUInt8), int(SpeKernelDType::kUInt8)),
        SpeKernelArch::kRvv);
#endif
}

template <bool RVV> void QuantizeI32SaturatesAfterZeroPoint() {
    // Normalized values can exceed i32 yet become representable after zp.
    std::array<float, 6> input{ 0.5f, -0.5f, 3e9f, -3e9f, 1e30f, -1e30f };
    for (const int32_t zp : { 1000000001, -1000000001 }) {
        std::array<int32_t, 6> output;
        auto                   candidate = &ext::scalar::spe_quantize_2d<float, int32_t>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
        if constexpr (RVV) {
            candidate = &ext::rvv::spe_quantize_2d<float, int32_t>;
        }
#endif
        candidate(input.data(), 0, sizeof(input), output.data(), 0, sizeof(output), 1, input.size(), 1.f, zp);
        for (size_t i = 0; i < input.size(); ++i) {
            const double expected =
                std::clamp(std::nearbyint(double(input[i])) + zp, double(INT32_MIN), double(INT32_MAX));
            EXPECT_EQ(output[i], static_cast<int32_t>(expected));
        }
    }
}

TEST(Pointwise2DScalar, QuantizeI32SaturatesAfterZeroPoint) {
    QuantizeI32SaturatesAfterZeroPoint<false>();
}
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
TEST(Pointwise2DRvv, QuantizeI32SaturatesAfterZeroPoint) {
    QuantizeI32SaturatesAfterZeroPoint<true>();
}
#endif

template <bool RVV> void RequantizeExactInPlace() {
    for (auto encoding : std::array<std::array<float, 2>, 3>{
             { { 0.125f, 0.25f }, { 1.0f, 0.125f }, { 65536.0f, 1.0f } }
    }) {
        constexpr int64_t   rows = 5, cols = 517, pitch = cols + 9;
        std::vector<int8_t> actual(rows * pitch + 13, 29), expected;
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                actual[3 + r * pitch + c] = static_cast<int8_t>(c % 255 - 127);
            }
        }
        expected       = actual;
        auto candidate = &ext::scalar::spe_requantize_2d<int8_t, int8_t>;
        auto legacy    = &scalar::spe_memcpy2d_quantize<int8_t>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
        if constexpr (RVV) {
            candidate = &ext::rvv::spe_requantize_2d<int8_t, int8_t>;
            legacy    = &mlir::speir::spekernel::rvv::spe_memcpy2d_quantize<int8_t>;
        }
#endif
        candidate(actual.data(), 3, pitch, actual.data(), 3, pitch, rows, cols, encoding[0], 3, encoding[1], 5);
        legacy(expected.data(), 3, pitch, expected.data(), 3, pitch, encoding[0], 3, encoding[1], 5, rows, cols);
        EXPECT_EQ(actual, expected);
    }
}

TEST(Pointwise2DScalar, RequantizeAliasPreservesSaturationAndLegacyOverflow) {
    RequantizeExactInPlace<false>();
}
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
TEST(Pointwise2DRvv, RequantizeAliasPreservesFourRowTailAndLegacyOverflow) {
    RequantizeExactInPlace<true>();
}
#endif

// A finite tiny output scale can saturate the f32->i32 conversion. Adding
// a positive zero point must not wrap that value negative before I8 clipping.
template <bool RVV> void UnarySaturatedConversionKeepsZeroPoint() {
    for (const int64_t cols : { 257, 517 }) {
        constexpr int64_t   rows  = 2;
        const int64_t       pitch = cols + 7;
        std::vector<int8_t> input(rows * pitch, 0), output(rows * pitch + 1, 29);
        spe_unary_config    config{};
        config.op             = spe_unary_op::Sigmoid;
        config.precision_mode = 1;
        auto candidate        = &ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
        if constexpr (RVV) {
            candidate = &ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>;
        }
#endif
        candidate(input.data(), 0, pitch, output.data(), 0, pitch, rows, cols, &config, 1e-20f, 0, 1e-20f, 17);
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t col = 0; col < pitch; ++col) {
                ASSERT_EQ(output[row * pitch + col], col < cols ? 127 : 29) << cols << ":" << row << ":" << col;
            }
        }
        EXPECT_EQ(output.back(), 29);
    }
}

TEST(Pointwise2DScalar, UnarySaturatedConversionKeepsZeroPoint) {
    UnarySaturatedConversionKeepsZeroPoint<false>();
}
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
TEST(Pointwise2DRvv, UnarySaturatedConversionKeepsZeroPoint) {
    UnarySaturatedConversionKeepsZeroPoint<true>();
}
#endif

// Fusion must preserve DQ -> F32 Sigmoid -> Q even at output-code
// boundaries; a one-code unary tolerance can accumulate through SE gates.
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
TEST(Pointwise2DRvv, SignedSigmoidPreservesExplicitQdqRounding) {
    spe_unary_config config{};
    config.op = spe_unary_op::Sigmoid;
    for (int mode : { 0, 1 }) {
        config.precision_mode = mode;
        for (int64_t cols : { 257, 517 }) {
            constexpr int64_t   rows  = 2;
            const int64_t       pitch = cols + 7;
            std::vector<int8_t> input(rows * pitch + 5, 29), actual(rows * pitch + 5, 29), expected = actual;
            std::vector<float>  decoded(cols), sigmoid(cols);
            for (int64_t row = 0; row < rows; ++row) {
                for (int64_t col = 0; col < cols; ++col) {
                    input[3 + row * pitch + col] = static_cast<int8_t>(col % 256 - 128);
                }
            }
            for (const float in_scale : { 0.02f, 0.125f, 1.f }) {
                for (const int in_zero : { -48, 51 }) {
                    constexpr float out_scale = 1.f / 255.f;
                    constexpr int   out_zero  = -128;
                    actual.assign(actual.size(), 29);
                    for (int64_t row = 0; row < rows; ++row) {
                        for (int64_t col = 0; col < cols; ++col) {
                            decoded[col] = (float(input[3 + row * pitch + col]) - in_zero) * in_scale;
                        }
                        ext::rvv::spe_unary_2d<float, float, spe_unary_op::Sigmoid>(
                            decoded.data(), 0, cols * sizeof(float), sigmoid.data(), 0, cols * sizeof(float), 1, cols,
                            &config);
                        for (int64_t col = 0; col < cols; ++col) {
                            const float code = std::nearbyintf(sigmoid[col] * (1.f / out_scale)) + out_zero;
                            expected[3 + row * pitch + col] = static_cast<int8_t>(std::clamp(code, -128.f, 127.f));
                        }
                    }
                    ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>(
                        input.data(), 3, pitch, actual.data(), 3, pitch, rows, cols, &config, in_scale, in_zero,
                        out_scale, out_zero);
                    ASSERT_EQ(actual, expected) << mode << ":" << cols << ":" << in_scale << ":" << in_zero;
                }
            }
        }
    }
}
#endif

#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
// Preserve the executing worker's fixed-point rounding mode. Add intentionally
// inherits vxrm; rearranging rows must neither force a mode nor change tie codes.
class ScopedVxrm {
  public:
    explicit ScopedVxrm(unsigned mode) {
        __asm__ volatile("csrr %0, vxrm" : "=r"(saved_));
        __asm__ volatile("csrw vxrm, %0" : : "r"(mode));
    }

    ~ScopedVxrm() { __asm__ volatile("csrw vxrm, %0" : : "r"(saved_)); }

    static unsigned Read() {
        unsigned value;
        __asm__ volatile("csrr %0, vxrm" : "=r"(value));
        return value;
    }

  private:
    unsigned saved_;
};

void CheckPitchedAdd(int64_t              rows,
                     int64_t              cols,
                     int64_t              lp,
                     int64_t              rp,
                     int64_t              op,
                     int                  alias,
                     std::array<float, 3> scales    = { 0.125f, 0.0625f, 0.25f },
                     bool                 all_pairs = false) {
    SCOPED_TRACE(::testing::Message() << "rows=" << rows << " cols=" << cols << " pitches=" << lp << "," << rp << ","
                                      << op << " alias=" << alias << " scale=" << scales[0]);
    const int64_t lo = 3, ro = alias == 3 ? lo : 5, oo = alias == 1 || alias == 3 ? lo : alias == 2 ? ro : 7;
    if (alias == 1 || alias == 3) {
        op = lp;
    }
    if (alias == 2) {
        op = rp;
    }
    if (alias == 3) {
        rp = lp;
    }
    std::vector<int8_t> lhs(lo + rows * lp + 19, -101), rhs(ro + rows * rp + 19, 83);
    std::vector<int8_t> out(oo + rows * op + 19, 27);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const int64_t index  = r * cols + c;
            lhs[lo + r * lp + c] = static_cast<int8_t>((all_pairs ? index / 256 : index * 73) % 256 - 128);
            rhs[ro + r * rp + c] = static_cast<int8_t>((all_pairs ? index : index * 31 + 97) % 256 - 128);
        }
    }
    const auto before_lhs = lhs, before_rhs = rhs;
    auto *     actual   = alias == 1 || alias == 3 ? &lhs : alias == 2 ? &rhs : &out;
    auto       expected = *actual;
    for (int64_t r = 0; r < rows; ++r) {
        mlir::speir::spekernel::rvv::spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD, false>(
            lhs.data(), lo + r * lp, 1, alias == 3 ? lhs.data() : rhs.data(), ro + r * rp, 1, expected.data(),
            oo + r * op, 1, cols, cols, cols, scales[0], -17, scales[1], 9, scales[2], 3);
    }
    const auto rounding = ScopedVxrm::Read();
    ext::rvv::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD>(
        lhs.data(), lo, lp, alias == 3 ? lhs.data() : rhs.data(), ro, rp, actual->data(), oo, op, rows, cols, rows,
        cols, scales[0], -17, scales[1], 9, scales[2], 3);
    EXPECT_EQ(ScopedVxrm::Read(), rounding);
    EXPECT_EQ(*actual, expected);
    if (actual != &lhs) {
        EXPECT_EQ(lhs, before_lhs);
    }
    if (actual != &rhs) {
        EXPECT_EQ(rhs, before_rhs);
    }
}

TEST(Pointwise2DRvv, AddRowBatchIndependentPitchesAndCapacityTails) {
    const int64_t capacity = __riscv_vsetvlmax_e8m2();
    CheckPitchedAdd(67, 16, 32, 16, 48, 0);
    for (const int64_t cols :
         { int64_t{ 7 }, int64_t{ 31 }, capacity / 2 - 1, capacity / 2, capacity / 2 + 1, capacity + 3 }) {
        const int64_t batch = std::max<int64_t>(1, capacity / cols);
        CheckPitchedAdd(2 * batch + 1, cols, cols + 13, cols + 7, cols + 29, 0);
        CheckPitchedAdd(2 * batch + 2, cols, cols, cols, cols, 0);
    }
    // Large independent pitches must not be narrowed while packing rows.
    CheckPitchedAdd(3, 7, 70001, 70003, 70005, 0);
}

TEST(Pointwise2DRvv, AddRowBatchBroadcastPreservesRepeatedInputs) {
    QuantizedBinaryRows<int8_t, spe_binary_op::ADD, true>(7, 37);
    QuantizedBinaryRows<int8_t, spe_binary_op::ADD, true>(16, 37);
}

TEST(Pointwise2DRvv, AddRowBatchExactAliasesPreserveNeighbouringSlices) {
    for (int alias : { 1, 2, 3 }) {
        CheckPitchedAdd(37, 16, 32, 16, 48, alias);
        CheckPitchedAdd(19, 7, 20, 16, 36, alias);
    }
}

TEST(Pointwise2DRvv, AddRowBatchAllInputPairsPreserveVxrmAndShiftFallbacks) {
    for (unsigned rounding = 0; rounding < 4; ++rounding) {
        ScopedVxrm mode(rounding);
        // Every signed input pair, including half ties and output saturation.
        for (const auto scales : {
                 std::array<float, 3>{ .125f, .0625f, .25f  },
                  std::array<float, 3>{ .037f, .091f,  .123f }
        }) {
            CheckPitchedAdd(4096, 16, 32, 16, 48, 0, scales, true);
        }
        // Shift 31 and 0 are eligible; 32 and -1 retain floating fallback.
        for (int exponent : { -11, -10, 21, 22 }) {
            const float scale = std::ldexp(1.f, exponent);
            CheckPitchedAdd(7, 7, 20, 16, 36, 0, { scale, scale * .5f, 1.f });
        }
    }
}

TEST(Pointwise2DRvv, SwishRectangleTablePreservesAllCodesAndPitchGaps) {
    for (const int64_t cols : { 7, 16, 31, 32, 64, 128, 256, 517 }) {
        for (const int64_t rows : { 1, 3, 4, 7, 8, 9, 257 }) {
            for (int encoding = 0; encoding < 3; ++encoding) {
                SCOPED_TRACE(::testing::Message() << rows << ":" << cols << ":" << encoding);
                const int64_t    ip = cols + 13, op = cols + 29;
                const float      in_scale  = encoding == 0 ? .125f : encoding == 1 ? .02f : .75f;
                const float      out_scale = encoding == 0 ? .0625f : encoding == 1 ? .037f : .25f;
                const int        in_zp = encoding == 1 ? 51 : -17, out_zp = encoding == 2 ? -29 : 5;
                spe_unary_config config{};
                config.parameters.Swish.alpha = encoding == 0 ? 1.f : encoding == 1 ? .5f : 1.75f;
                std::vector<int8_t> input(3 + rows * ip + 19, -101), actual(7 + rows * op + 19, 27);
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t c = 0; c < cols; ++c) {
                        input[3 + r * ip + c] = static_cast<int8_t>((r * cols + c) % 256 - 128);
                    }
                }
                const auto original   = input;
                auto       expected   = actual;
                config.precision_mode = 0;
                ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Swish>(
                    input.data(), 3, ip, expected.data(), 7, op, rows, cols, &config, in_scale, in_zp, out_scale,
                    out_zp);
                config.precision_mode = 1;
                ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Swish>(
                    input.data(), 3, ip, actual.data(), 7, op, rows, cols, &config, in_scale, in_zp, out_scale, out_zp);
                ASSERT_EQ(actual, expected);
                ASSERT_EQ(input, original);
                auto inplace_expected = input;
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t c = 0; c < cols; ++c) {
                        inplace_expected[3 + r * ip + c] = expected[7 + r * op + c];
                    }
                }
                ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Swish>(
                    input.data(), 3, ip, input.data(), 3, ip, rows, cols, &config, in_scale, in_zp, out_scale, out_zp);
                ASSERT_EQ(input, inplace_expected);
            }
        }
    }
}
#endif

// Independent arithmetic oracle: operand casts, division rounded to Division,
// then ties-to-even, zero-point addition and saturation. Row gaps must survive.
template <typename I, typename O, typename Division, bool RVV> void QuantizeDivisionRows() {
    constexpr int64_t rows = 3, cols = 517, ip = cols + 7, op = cols + 13;
    auto              candidate = [] {
        if constexpr (std::is_void_v<Division>) {
            return &ext::scalar::spe_quantize_2d<I, O>;
        } else {
            return &ext::scalar::spe_quantize_2d<I, O, Division>;
        }
    }();
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
    if constexpr (RVV) {
        if constexpr (std::is_void_v<Division>) {
            candidate = &ext::rvv::spe_quantize_2d<I, O>;
        } else {
            candidate = &ext::rvv::spe_quantize_2d<I, O, Division>;
        }
    }
#endif
    for (const float scale : { .1f, .912125289440155f, .25f }) {
        for (const int zero : { 0, 5 }) {
            std::vector<I> input(3 + rows * ip + 11, static_cast<I>(0));
            std::vector<O> actual(5 + rows * op + 17, static_cast<O>(27)), expected = actual;
            const float    pattern[] = { .25f,
                                         -.25f,
                                         -25.99557113647461f,
                                         1.0004f,
                                         -1.0004f,
                                         15.75f,
                                         -15.75f,
                                         1000.f,
                                         -1000.f,
                                         std::numeric_limits<float>::quiet_NaN(),
                                         std::numeric_limits<float>::infinity(),
                                         -std::numeric_limits<float>::infinity() };
            for (int64_t row = 0; row < rows; ++row) {
                for (int64_t col = 0; col < cols; ++col) {
                    const I stored            = static_cast<I>(pattern[(row * cols + col) % std::size(pattern)]);
                    input[3 + row * ip + col] = stored;
                    const double quotient     = [&] {
                        if constexpr (std::is_void_v<Division>) {
                            return double(float(stored) * (1.f / scale));
                        } else {
                            const double lhs = static_cast<double>(static_cast<Division>(stored));
                            const double rhs = static_cast<double>(static_cast<Division>(scale));
                            return static_cast<double>(static_cast<Division>(lhs / rhs));
                        }
                    }();
                    // A composed norm/Q bridge must preserve the old wrapper's
                    // NaN -> zero point rule, including a nonzero zero point.
                    const double rounded = std::isnan(quotient) ? 0 : std::nearbyint(quotient);
                    expected[5 + row * op + col] =
                        static_cast<O>(std::clamp(rounded + zero, double(std::numeric_limits<O>::lowest()),
                                                  double(std::numeric_limits<O>::max())));
                }
            }
            const auto original = input;
            candidate(input.data(), 3 * sizeof(I), ip * sizeof(I), actual.data(), 5 * sizeof(O), op * sizeof(O), rows,
                      cols, scale, zero);
            EXPECT_EQ(actual, expected);
            EXPECT_EQ(std::memcmp(input.data(), original.data(), input.size() * sizeof(I)), 0);
        }
    }
}

template <bool RVV> void ExplicitQuantizeDivisionMatrix() {
    QuantizeDivisionRows<_spe_fp16_, int8_t, void, RVV>();
    QuantizeDivisionRows<float, int8_t, float, RVV>();
    QuantizeDivisionRows<float, uint8_t, float, RVV>();
    QuantizeDivisionRows<_spe_fp16_, int8_t, float, RVV>();
    QuantizeDivisionRows<_spe_fp16_, uint8_t, float, RVV>();
    QuantizeDivisionRows<float, int8_t, _spe_fp16_, RVV>();
    QuantizeDivisionRows<float, uint8_t, _spe_fp16_, RVV>();
    QuantizeDivisionRows<_spe_fp16_, int8_t, _spe_fp16_, RVV>();
    QuantizeDivisionRows<_spe_fp16_, uint8_t, _spe_fp16_, RVV>();
}

TEST(Pointwise2DScalar, ExplicitQuantizeDivisionPreservesDeclaredRoundingAndPitches) {
    ExplicitQuantizeDivisionMatrix<false>();
    EXPECT_THROW(SelectSpeQuantize2DNs(0, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kInt32),
                                       int(SpeKernelDType::kFloat16)),
                 std::invalid_argument);
}
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
TEST(Pointwise2DRvv, ExplicitQuantizeDivisionPreservesDeclaredRoundingAndPitches) {
    ExplicitQuantizeDivisionMatrix<true>();
}
#endif

template <typename I, typename O, bool RVV> void CheckCastPair() {
    constexpr int64_t rows = 2, cols = 19, ip = 23, op = 25;
    using IStore = std::conditional_t<std::is_same_v<I, bool>, uint8_t, I>;
    using OStore = std::conditional_t<std::is_same_v<O, bool>, uint8_t, O>;
    std::vector<IStore> input(2 + rows * ip + 7, static_cast<IStore>(0));
    std::vector<OStore> actual(3 + rows * op + 9, static_cast<OStore>(0x5a)), expected = actual;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const int64_t idx = r * cols + c;
            IStore        raw{};
            if constexpr (std::is_same_v<I, bool>) {
                raw = static_cast<uint8_t>(idx % 4 == 0 ? 0 : (idx % 4 == 1 ? 1 : (idx % 4 == 2 ? 2 : 255)));
            } else if constexpr (std::is_signed_v<I> && std::is_integral_v<I>) {
                // Keep values representable in all target types when casting to unsigned/narrow.
                const int64_t v = std::is_unsigned_v<O> ? (idx % 17) : ((idx % 23) - 11);
                raw             = static_cast<IStore>(v);
            } else if constexpr (std::is_unsigned_v<I>) {
                raw = static_cast<IStore>(idx % 19);
            } else {
                const double v = std::is_unsigned_v<O> ? static_cast<double>(idx % 17) + 0.25 :
                                                         static_cast<double>((idx % 23) - 11) + 0.25;
                raw            = static_cast<IStore>(v);
            }
            input[2 + r * ip + c] = raw;

            OStore ref{};
            if constexpr (std::is_same_v<I, bool> && std::is_same_v<O, bool>) {
                ref = raw != 0 ? 1 : 0;
            } else if constexpr (std::is_same_v<I, bool>) {
                ref = static_cast<OStore>(raw != 0 ? 1 : 0);
            } else if constexpr (std::is_same_v<O, bool>) {
                if constexpr (std::is_same_v<I, _spe_fp16_>) {
                    ref = static_cast<float>(raw) != 0.0f ? 1 : 0;
                } else {
                    ref = raw != static_cast<I>(0) ? 1 : 0;
                }
            } else if constexpr (std::is_same_v<I, _spe_fp16_>) {
                ref = static_cast<OStore>(static_cast<float>(raw));
            } else if constexpr (std::is_same_v<O, _spe_fp16_>) {
                ref = static_cast<_spe_fp16_>(static_cast<float>(raw));
            } else {
                ref = static_cast<OStore>(raw);
            }
            expected[3 + r * op + c] = ref;
        }
    }
    auto fn = &ext::scalar::spe_cast_2d<I, O>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
    if constexpr (RVV) {
        fn = &ext::rvv::spe_cast_2d<I, O>;
    }
#endif
    fn(input.data(), 2 * sizeof(IStore), ip * sizeof(IStore), actual.data(), 3 * sizeof(OStore), op * sizeof(OStore),
       rows, cols);
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(OStore)), 0);
}

template <typename I, bool RVV> void CheckCastFromAll() {
    CheckCastPair<I, bool, RVV>();
    CheckCastPair<I, int8_t, RVV>();
    CheckCastPair<I, uint8_t, RVV>();
    CheckCastPair<I, int16_t, RVV>();
    CheckCastPair<I, uint16_t, RVV>();
    CheckCastPair<I, int32_t, RVV>();
    CheckCastPair<I, uint32_t, RVV>();
    CheckCastPair<I, int64_t, RVV>();
    CheckCastPair<I, uint64_t, RVV>();
    CheckCastPair<I, _spe_fp16_, RVV>();
    CheckCastPair<I, float, RVV>();
    CheckCastPair<I, double, RVV>();
}

template <bool RVV> void CheckFullCast2DMatrix() {
    CheckCastFromAll<bool, RVV>();
    CheckCastFromAll<int8_t, RVV>();
    CheckCastFromAll<uint8_t, RVV>();
    CheckCastFromAll<int16_t, RVV>();
    CheckCastFromAll<uint16_t, RVV>();
    CheckCastFromAll<int32_t, RVV>();
    CheckCastFromAll<uint32_t, RVV>();
    CheckCastFromAll<int64_t, RVV>();
    CheckCastFromAll<uint64_t, RVV>();
    CheckCastFromAll<_spe_fp16_, RVV>();
    CheckCastFromAll<float, RVV>();
    CheckCastFromAll<double, RVV>();
}

template <typename T, bool RVV> void CheckExtendedAbs() {
    constexpr int64_t rows = 2, cols = 21, ip = 25, op = 27;
    std::vector<T>    input(2 + rows * ip + 5, static_cast<T>(0));
    std::vector<T>    actual(3 + rows * op + 5, static_cast<T>(42)), expected = actual;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const int64_t idx = r * cols + c;
            T             v{};
            if constexpr (std::is_same_v<T, double>) {
                v = idx == 0 ? -0.0 : (idx == 1 ? -std::numeric_limits<double>::infinity() : (idx - 10) * 1.25);
                expected[3 + r * op + c] = std::abs(v);
            } else if constexpr (std::is_signed_v<T>) {
                v       = idx == 0 ? std::numeric_limits<T>::lowest() : static_cast<T>((idx % 29) - 14);
                using U = std::make_unsigned_t<T>;
                expected[3 + r * op + c] = v < 0 ? static_cast<T>(U{ 0 } - static_cast<U>(v)) : v;
            } else {
                v                        = static_cast<T>(idx * 3 + 1);
                expected[3 + r * op + c] = v;
            }
            input[2 + r * ip + c] = v;
        }
    }
    auto fn = &ext::scalar::spe_unary_2d<T, T, spe_unary_op::Abs>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
    if constexpr (RVV) {
        fn = &ext::rvv::spe_unary_2d<T, T, spe_unary_op::Abs>;
    }
#endif
    fn(input.data(), 2 * sizeof(T), ip * sizeof(T), actual.data(), 3 * sizeof(T), op * sizeof(T), rows, cols, nullptr);
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(T)), 0);
}

template <typename T, bool RVV> void CheckClip2D(T lo, T hi) {
    constexpr int64_t rows = 2, cols = 19, ip = 23, op = 25;
    std::vector<T>    input(2 + rows * ip + 5, static_cast<T>(0));
    std::vector<T>    actual(3 + rows * op + 5, static_cast<T>(19)), expected = actual;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const int64_t idx = r * cols + c;
            T             v{};
            if constexpr (std::is_same_v<T, _spe_fp16_> || std::is_floating_point_v<T>) {
                v               = idx == 0 ? static_cast<T>(std::numeric_limits<double>::quiet_NaN()) :
                                             static_cast<T>((idx % 25) - 12);
                const double dv = static_cast<double>(v);
                if (std::isnan(dv)) {
                    expected[3 + r * op + c] = v;
                } else {
                    const double dlo         = static_cast<double>(lo);
                    const double dhi         = static_cast<double>(hi);
                    expected[3 + r * op + c] = static_cast<T>(std::min(std::max(dv, dlo), dhi));
                }
            } else if constexpr (std::is_signed_v<T>) {
                v                        = static_cast<T>((idx % 25) - 12);
                expected[3 + r * op + c] = std::min(std::max(v, lo), hi);
            } else {
                v                        = static_cast<T>(idx * 2);
                expected[3 + r * op + c] = std::min(std::max(v, lo), hi);
            }
            input[2 + r * ip + c] = v;
        }
    }
    auto fn = &ext::scalar::spe_clip_2d<T>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
    if constexpr (RVV) {
        fn = &ext::rvv::spe_clip_2d<T>;
    }
#endif
    fn(input.data(), 2 * sizeof(T), ip * sizeof(T), actual.data(), 3 * sizeof(T), op * sizeof(T), rows, cols, lo, hi);
    for (size_t i = 0; i < actual.size(); ++i) {
        if constexpr (std::is_same_v<T, _spe_fp16_> || std::is_floating_point_v<T>) {
            if (std::isnan(static_cast<double>(expected[i]))) {
                EXPECT_TRUE(std::isnan(static_cast<double>(actual[i])));
            } else {
                EXPECT_EQ(static_cast<double>(actual[i]), static_cast<double>(expected[i]));
            }
        } else {
            EXPECT_EQ(actual[i], expected[i]);
        }
    }
}

template <bool RVV> void CheckLogical2DFamily() {
    constexpr int64_t    rows = 3, cols = 21, lp = 25, rp = 27, op = 29;
    std::vector<uint8_t> lhs(2 + rows * lp + 5, 0), rhs(4 + rows * rp + 5, 0);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            lhs[2 + r * lp + c] = static_cast<uint8_t>((r * cols + c) % 4 == 0 ? 0 : ((r + c) % 3 == 0 ? 7 : 1));
            rhs[4 + r * rp + c] = static_cast<uint8_t>((r * 5 + c) % 3 == 0 ? 0 : 255);
        }
    }
    // Unary Not
    {
        std::vector<uint8_t> actual(3 + rows * op + 5, 0xaa), expected = actual;
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                expected[3 + r * op + c] = lhs[2 + r * lp + c] == 0 ? 1 : 0;
            }
        }
        auto fn = &ext::scalar::spe_logical_unary_2d<ext::spe_logical_op::Not>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
        if constexpr (RVV) {
            fn = &ext::rvv::spe_logical_unary_2d<ext::spe_logical_op::Not>;
        }
#endif
        fn(lhs.data(), 2, lp, actual.data(), 3, op, rows, cols);
        EXPECT_EQ(actual, expected);
    }
    // Binary And / Or / Xor across broadcast modes
    auto check_bin = [&](auto fn, auto eval) {
        for (const auto [lr, lc, rr, rc] : std::vector<std::array<int64_t, 4>>{
                 { rows, cols, rows, cols },
                 { rows, cols, rows, 1    },
                 { rows, 1,    rows, cols },
                 { 1,    cols, rows, 1    },
        }) {
            std::vector<uint8_t> actual(3 + rows * op + 5, 0xaa), expected = actual;
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t c = 0; c < cols; ++c) {
                    const bool a             = lhs[2 + (lr == 1 ? 0 : r) * lp + (lc == 1 ? 0 : c)] != 0;
                    const bool b             = rhs[4 + (rr == 1 ? 0 : r) * rp + (rc == 1 ? 0 : c)] != 0;
                    expected[3 + r * op + c] = eval(a, b) ? 1 : 0;
                }
            }
            fn(lhs.data(), 2, lp, rhs.data(), 4, rp, actual.data(), 3, op, lr, lc, rr, rc);
            EXPECT_EQ(actual, expected);
        }
    };
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
    if constexpr (RVV) {
        check_bin(&ext::rvv::spe_logical_binary_2d<ext::spe_logical_op::And>, [](bool a, bool b) { return a && b; });
        check_bin(&ext::rvv::spe_logical_binary_2d<ext::spe_logical_op::Or>, [](bool a, bool b) { return a || b; });
        check_bin(&ext::rvv::spe_logical_binary_2d<ext::spe_logical_op::Xor>, [](bool a, bool b) { return a != b; });
        return;
    }
#endif
    check_bin(&ext::scalar::spe_logical_binary_2d<ext::spe_logical_op::And>, [](bool a, bool b) { return a && b; });
    check_bin(&ext::scalar::spe_logical_binary_2d<ext::spe_logical_op::Or>, [](bool a, bool b) { return a || b; });
    check_bin(&ext::scalar::spe_logical_binary_2d<ext::spe_logical_op::Xor>, [](bool a, bool b) { return a != b; });
}

template <typename T, bool RVV> void CheckBitwise2DType() {
    constexpr int64_t rows = 3, cols = 19, lp = 23, rp = 25, op = 27;
    using U = std::make_unsigned_t<T>;
    std::vector<T> lhs(2 + rows * lp + 5, static_cast<T>(0)), rhs(4 + rows * rp + 5, static_cast<T>(0));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            lhs[2 + r * lp + c] = static_cast<T>(static_cast<U>(0x5a5a5a5a5a5a5a5aULL ^ (r * 31 + c * 17)));
            rhs[4 + r * rp + c] = static_cast<T>(static_cast<U>(0x3c3c3c3c3c3c3c3cULL ^ (r * 13 + c * 7)));
        }
    }
    // BitwiseNot
    {
        std::vector<T> actual(3 + rows * op + 5, static_cast<T>(0x33)), expected = actual;
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                expected[3 + r * op + c] = static_cast<T>(~static_cast<U>(lhs[2 + r * lp + c]));
            }
        }
        auto fn = &ext::scalar::spe_bitwise_unary_2d<T, ext::spe_bitwise_op::Not>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
        if constexpr (RVV) {
            fn = &ext::rvv::spe_bitwise_unary_2d<T, ext::spe_bitwise_op::Not>;
        }
#endif
        fn(lhs.data(), 2 * sizeof(T), lp * sizeof(T), actual.data(), 3 * sizeof(T), op * sizeof(T), rows, cols);
        EXPECT_EQ(actual, expected);
    }
    // BitwiseAnd / BitwiseOr / BitwiseXor
    auto check_bin = [&](auto fn, auto eval) {
        for (const auto [lr, lc, rr, rc] : std::vector<std::array<int64_t, 4>>{
                 { rows, cols, rows, cols },
                 { rows, cols, rows, 1    },
                 { rows, 1,    rows, cols },
                 { 1,    cols, rows, 1    },
        }) {
            std::vector<T> actual(3 + rows * op + 5, static_cast<T>(0x33)), expected = actual;
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t c = 0; c < cols; ++c) {
                    const U a                = static_cast<U>(lhs[2 + (lr == 1 ? 0 : r) * lp + (lc == 1 ? 0 : c)]);
                    const U b                = static_cast<U>(rhs[4 + (rr == 1 ? 0 : r) * rp + (rc == 1 ? 0 : c)]);
                    expected[3 + r * op + c] = static_cast<T>(eval(a, b));
                }
            }
            fn(lhs.data(), 2 * sizeof(T), lp * sizeof(T), rhs.data(), 4 * sizeof(T), rp * sizeof(T), actual.data(),
               3 * sizeof(T), op * sizeof(T), lr, lc, rr, rc);
            EXPECT_EQ(actual, expected);
        }
    };
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
    if constexpr (RVV) {
        check_bin(&ext::rvv::spe_bitwise_binary_2d<T, ext::spe_bitwise_op::And>, [](U a, U b) { return a & b; });
        check_bin(&ext::rvv::spe_bitwise_binary_2d<T, ext::spe_bitwise_op::Or>, [](U a, U b) { return a | b; });
        check_bin(&ext::rvv::spe_bitwise_binary_2d<T, ext::spe_bitwise_op::Xor>, [](U a, U b) { return a ^ b; });
        return;
    }
#endif
    check_bin(&ext::scalar::spe_bitwise_binary_2d<T, ext::spe_bitwise_op::And>, [](U a, U b) { return a & b; });
    check_bin(&ext::scalar::spe_bitwise_binary_2d<T, ext::spe_bitwise_op::Or>, [](U a, U b) { return a | b; });
    check_bin(&ext::scalar::spe_bitwise_binary_2d<T, ext::spe_bitwise_op::Xor>, [](U a, U b) { return a ^ b; });
}

template <bool RVV> void CheckAllExtendedPointwise2DKernels() {
    CheckFullCast2DMatrix<RVV>();
    CheckExtendedAbs<double, RVV>();
    CheckExtendedAbs<int8_t, RVV>();
    CheckExtendedAbs<uint8_t, RVV>();
    CheckExtendedAbs<int16_t, RVV>();
    CheckExtendedAbs<uint16_t, RVV>();
    CheckExtendedAbs<int32_t, RVV>();
    CheckExtendedAbs<uint32_t, RVV>();
    CheckExtendedAbs<int64_t, RVV>();
    CheckExtendedAbs<uint64_t, RVV>();
    CheckClip2D<int8_t, RVV>(-5, 6);
    CheckClip2D<int8_t, RVV>(6, -5);  // min > max => max
    CheckClip2D<uint8_t, RVV>(4, 20);
    CheckClip2D<int16_t, RVV>(-7, 8);
    CheckClip2D<uint16_t, RVV>(3, 18);
    CheckClip2D<int32_t, RVV>(-6, 7);
    CheckClip2D<uint32_t, RVV>(5, 22);
    CheckClip2D<int64_t, RVV>(-8, 9);
    CheckClip2D<uint64_t, RVV>(2, 16);
    CheckClip2D<_spe_fp16_, RVV>(static_cast<_spe_fp16_>(-3.0f), static_cast<_spe_fp16_>(4.0f));
    CheckClip2D<_spe_fp16_, RVV>(static_cast<_spe_fp16_>(4.0f), static_cast<_spe_fp16_>(-3.0f));
    CheckClip2D<float, RVV>(-3.5f, 4.5f);
    CheckClip2D<float, RVV>(4.5f, -3.5f);
    CheckClip2D<double, RVV>(-4.5, 5.5);
    CheckClip2D<double, RVV>(5.5, -4.5);
    CheckLogical2DFamily<RVV>();
    CheckBitwise2DType<int8_t, RVV>();
    CheckBitwise2DType<uint8_t, RVV>();
    CheckBitwise2DType<int16_t, RVV>();
    CheckBitwise2DType<uint16_t, RVV>();
    CheckBitwise2DType<int32_t, RVV>();
    CheckBitwise2DType<uint32_t, RVV>();
    CheckBitwise2DType<int64_t, RVV>();
    CheckBitwise2DType<uint64_t, RVV>();
}

template <typename T, spe_binary_op op, bool RVV> void CheckGLU2D() {
    constexpr double kInvSqrt2    = 0.70710678118654752440;
    constexpr double kSqrt2OverPi = 0.79788456080286535588;
    constexpr double kGeluCoefA   = 0.044715;
    auto             ref_glu      = [](T lx, T rx) -> T {
        const float xf  = static_cast<float>(lx);
        const float gf  = static_cast<float>(rx);
        float       act = 0.0f;
        if constexpr (op == spe_binary_op::GegluErf) {
            act = (0.5f * xf) * (1.0f + static_cast<float>(std::erf(xf * kInvSqrt2)));
        } else if constexpr (op == spe_binary_op::GegluTanh) {
            act = (0.5f * xf) * (1.0f + static_cast<float>(std::tanh(kSqrt2OverPi * (xf + kGeluCoefA * xf * xf * xf))));
        } else {
            static_assert(op == spe_binary_op::Swiglu);
            act = xf * (1.0f / (1.0f + std::exp(-xf)));
        }
        return static_cast<T>(act * gf);
    };

    auto fn = &ext::scalar::spe_binary_2d<T, T, T, op>;
#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
    if constexpr (RVV) {
        fn = &ext::rvv::spe_binary_2d<T, T, T, op>;
    }
#endif

    const double atol = std::is_same_v<T, float> ? (RVV ? 5e-5 : 1e-6) : 2e-3;
    const double rtol = std::is_same_v<T, float> ? (RVV ? 1e-5 : 1e-6) : 2e-3;

    // Cover rows==1, cols==1, non-aligned tails, and cols>128 (exercises f32m4
    // multi-iteration loop back-edge even at VLEN=1024).
    for (const auto [rows, cols] : std::vector<std::pair<int64_t, int64_t>>{
             { 1, 1   },
             { 1, 7   },
             { 1, 16  },
             { 5, 71  },
             { 3, 257 },
    }) {
        SCOPED_TRACE("rows=" + std::to_string(rows) + " cols=" + std::to_string(cols));
        const int64_t  lp = cols + 5, rp = cols + 9, opitch = cols + 11;
        std::vector<T> lhs(3 + rows * lp + 7, static_cast<T>(0.0f));
        std::vector<T> rhs(5 + rows * rp + 7, static_cast<T>(0.0f));
        std::vector<T> actual(4 + rows * opitch + 9, static_cast<T>(19.5f));
        std::vector<T> expected = actual;

        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                const int64_t idx = r * cols + c;
                // Sweep across [-6.5, +6.5] straddling ErfUpperAbsRange * sqrt(2) ~= 5.55.
                float         xv  = -6.5f + static_cast<float>(idx % 131) * 0.1f;
                float         gv  = -2.5f + static_cast<float>((idx * 7) % 51) * 0.1f;
                // Probe large magnitudes beyond legacy +/-256 gelu_tanh clamp.
                if (r == rows - 1 && c < 4 && cols >= 4) {
                    const float large_x = std::is_same_v<T, float> ? 300.0f : 12.0f;
                    xv                  = (c % 2 == 0) ? large_x : -large_x;
                    gv                  = (c < 2) ? 1.5f : -2.0f;
                }
                const T lx                   = static_cast<T>(xv);
                const T rx                   = static_cast<T>(gv);
                lhs[3 + r * lp + c]          = lx;
                rhs[5 + r * rp + c]          = rx;
                expected[4 + r * opitch + c] = ref_glu(lx, rx);
            }
        }

        fn(lhs.data(), 3 * sizeof(T), lp * sizeof(T), rhs.data(), 5 * sizeof(T), rp * sizeof(T), actual.data(),
           4 * sizeof(T), opitch * sizeof(T), rows, cols, rows, cols);

        for (size_t i = 0; i < actual.size(); ++i) {
            const auto offset  = static_cast<int64_t>(i) - 4;
            const bool written = offset >= 0 && offset / opitch < rows && offset % opitch < cols;
            if (written) {
                const double exp_v = static_cast<double>(expected[i]);
                const double act_v = static_cast<double>(actual[i]);
                EXPECT_NEAR(act_v, exp_v, atol + rtol * std::abs(exp_v)) << "index " << i;
            } else {
                Same(expected[i], actual[i]);
            }
        }
    }

    // In-place aliasing (out==lhs, out==rhs, lhs==rhs) and shared Split->GeGLU
    // strided view (lhs at offset 0, rhs at offset D*sizeof(T), stride 2*D*sizeof(T)).
    {
        constexpr int64_t rows = 4, cols = 137;
        std::vector<T>    a(rows * cols), b(rows * cols), expected(rows * cols);
        for (int64_t i = 0; i < rows * cols; ++i) {
            a[static_cast<size_t>(i)]        = static_cast<T>(-3.0f + static_cast<float>(i % 61) * 0.1f);
            b[static_cast<size_t>(i)]        = static_cast<T>(-1.5f + static_cast<float>((i * 5) % 31) * 0.1f);
            expected[static_cast<size_t>(i)] = ref_glu(a[static_cast<size_t>(i)], b[static_cast<size_t>(i)]);
        }
        const int64_t  pitch      = cols * static_cast<int64_t>(sizeof(T));
        // out == lhs
        std::vector<T> in_out_lhs = a;
        fn(in_out_lhs.data(), 0, pitch, b.data(), 0, pitch, in_out_lhs.data(), 0, pitch, rows, cols, rows, cols);
        // out == rhs
        std::vector<T> in_out_rhs = b;
        fn(a.data(), 0, pitch, in_out_rhs.data(), 0, pitch, in_out_rhs.data(), 0, pitch, rows, cols, rows, cols);
        for (size_t i = 0; i < expected.size(); ++i) {
            const double exp_v = static_cast<double>(expected[i]);
            EXPECT_NEAR(static_cast<double>(in_out_lhs[i]), exp_v, atol + rtol * std::abs(exp_v));
            EXPECT_NEAR(static_cast<double>(in_out_rhs[i]), exp_v, atol + rtol * std::abs(exp_v));
        }
        // lhs == rhs
        std::vector<T> same_out(rows * cols);
        fn(a.data(), 0, pitch, a.data(), 0, pitch, same_out.data(), 0, pitch, rows, cols, rows, cols);
        for (size_t i = 0; i < same_out.size(); ++i) {
            const double exp_v = static_cast<double>(ref_glu(a[i], a[i]));
            EXPECT_NEAR(static_cast<double>(same_out[i]), exp_v, atol + rtol * std::abs(exp_v));
        }
        // Split->GeGLU shared buffer [rows, 2*cols]
        std::vector<T> packed(rows * 2 * cols);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                packed[static_cast<size_t>(r * 2 * cols + c)]        = a[static_cast<size_t>(r * cols + c)];
                packed[static_cast<size_t>(r * 2 * cols + cols + c)] = b[static_cast<size_t>(r * cols + c)];
            }
        }
        std::vector<T> split_out(rows * cols);
        fn(packed.data(), 0, 2 * pitch, packed.data(), pitch, 2 * pitch, split_out.data(), 0, pitch, rows, cols, rows,
           cols);
        for (size_t i = 0; i < split_out.size(); ++i) {
            const double exp_v = static_cast<double>(expected[i]);
            EXPECT_NEAR(static_cast<double>(split_out[i]), exp_v, atol + rtol * std::abs(exp_v));
        }
    }

    // Special & extreme floating-point values (including x > FLT_MAX/2 in FP32
    // so GegluTanh does not spuriously overflow x * (1 + tanh(t)) before * 0.5).
    {
        const float                          inf      = std::numeric_limits<float>::infinity();
        const float                          nan      = std::numeric_limits<float>::quiet_NaN();
        std::vector<std::pair<float, float>> specials = {
            { 0.0f,   1.0f  },
            { -0.0f,  1.0f  },
            { 0.0f,   -0.0f },
            { 1e-4f,  1.0f  },
            { -1e-4f, 1.0f  },
            { 5.55f,  1.0f  },
            { -5.55f, 1.0f  },
            { 10.0f,  1.0f  },
            { -10.0f, 1.0f  },
            { inf,    1.0f  },
            { -inf,   1.0f  },
            { inf,    0.0f  },
            { -inf,   0.0f  },
            { nan,    1.0f  },
            { -nan,   1.0f  },
            { 1.0f,   nan   },
        };
        if constexpr (std::is_same_v<T, float>) {
            specials.push_back({ 87.0f, 1.0f });
            specials.push_back({ -87.0f, 1.0f });
            specials.push_back({ 0x1.5D589Ep+6f, 1.0f });  // exact Swiglu vdenorm_cutoff
            specials.push_back({ -0x1.5D589Ep+6f, 1.0f });
            specials.push_back({ 87.33653f, 1.0f });
            specials.push_back({ -87.33653f, 1.0f });
            specials.push_back({ 88.0f, 1.0f });
            specials.push_back({ -88.0f, 1.0f });
            specials.push_back({ 2.0e38f, 1.0f });
            specials.push_back({ 2.0e38f, 0.0f });
            specials.push_back({ -2.0e38f, 1.0f });
            specials.push_back({ 1e-40f, 1.0f });  // subnormal
        } else {
            specials.push_back({ 65504.0f, 1.0f });
            specials.push_back({ -65504.0f, 1.0f });
            specials.push_back({ 65504.0f, 0.0f });
            specials.push_back({ 1e-6f, 1.0f });  // fp16 subnormal
        }
        const int64_t  n = static_cast<int64_t>(specials.size());
        std::vector<T> lx(n), rx(n), act(n), exp_scalar(n);
        for (int64_t i = 0; i < n; ++i) {
            lx[static_cast<size_t>(i)] = static_cast<T>(specials[static_cast<size_t>(i)].first);
            rx[static_cast<size_t>(i)] = static_cast<T>(specials[static_cast<size_t>(i)].second);
        }
        const int64_t stride = n * static_cast<int64_t>(sizeof(T));
        ext::scalar::spe_binary_2d<T, T, T, op>(lx.data(), 0, stride, rx.data(), 0, stride, exp_scalar.data(), 0,
                                                stride, 1, n, 1, n);
        fn(lx.data(), 0, stride, rx.data(), 0, stride, act.data(), 0, stride, 1, n, 1, n);
        for (int64_t i = 0; i < n; ++i) {
            const float ev = static_cast<float>(exp_scalar[static_cast<size_t>(i)]);
            const float av = static_cast<float>(act[static_cast<size_t>(i)]);
            if (std::isnan(ev)) {
                EXPECT_TRUE(std::isnan(av)) << "special idx " << i;
            } else if (std::isinf(ev)) {
                EXPECT_TRUE(std::isinf(av) && std::signbit(av) == std::signbit(ev)) << "special idx " << i;
            } else {
                EXPECT_TRUE(std::isfinite(av)) << "special idx " << i << " exp=" << ev << " act=" << av;
                EXPECT_NEAR(av, ev, atol + rtol * std::abs(static_cast<double>(ev))) << "special idx " << i;
            }
        }
    }

    // Empty same-shape rectangles return without mutating output.
    constexpr int64_t rows = 5, cols = 71;
    std::vector<T>    dummy_l(rows * cols, static_cast<T>(1.0f));
    std::vector<T>    dummy_r(rows * cols, static_cast<T>(1.0f));
    std::vector<T>    untouched(4, static_cast<T>(7.5f));
    const auto        snapshot = untouched;
    const int64_t     stride   = cols * static_cast<int64_t>(sizeof(T));
    fn(dummy_l.data(), 0, stride, dummy_r.data(), 0, stride, untouched.data(), 0, 4 * sizeof(T), 0, cols, 0, cols);
    fn(dummy_l.data(), 0, stride, dummy_r.data(), 0, stride, untouched.data(), 0, 4 * sizeof(T), rows, 0, rows, 0);
    EXPECT_EQ(untouched, snapshot);

    // Broadcasted (including empty-with-broadcast) or negative shapes must be rejected.
    std::vector<T> dummy_out(rows * cols, static_cast<T>(0.0f));
    for (const auto [lr, lc, rr, rc] : std::vector<std::array<int64_t, 4>>{
             { rows, cols, rows, 1    },
             { rows, 1,    rows, cols },
             { 1,    cols, rows, cols },
             { rows, cols, 1,    cols },
             { 0,    cols, 1,    cols },
             { rows, 0,    rows, 1    },
             { -1,   cols, -1,   cols },
             { -1,   cols, rows, cols },
             { rows, -1,   rows, cols },
             { rows, cols, -1,   cols },
             { rows, cols, rows, -1   },
    }) {
        EXPECT_THROW(
            fn(dummy_l.data(), 0, stride, dummy_r.data(), 0, stride, dummy_out.data(), 0, stride, lr, lc, rr, rc),
            std::invalid_argument);
    }
}

TEST(Pointwise2DScalar, ExtendedCastAbsClipLogicalAndBitwiseKernels) {
    CheckAllExtendedPointwise2DKernels<false>();
}

TEST(Pointwise2DScalar, GeGLUKernelsAndArtifactSelection) {
    EXPECT_EQ(SpeKernelBinaryOpId("pd_op.geglu"), static_cast<int>(spe_binary_op::GegluErf));
    EXPECT_EQ(SpeKernelBinaryOpId("pd_op.geglu_tanh"), static_cast<int>(spe_binary_op::GegluTanh));
    EXPECT_EQ(SpeKernelBinaryOpId("pd_op.geglu_erf"), static_cast<int>(spe_binary_op::BINARY_NONE));
    SpineArchInfoDef rvv_arch{};
    rvv_arch.fields.core_ext_info.fields.rvv = 1;
    for (const auto op : { spe_binary_op::GegluErf, spe_binary_op::GegluTanh }) {
        const int op_id = static_cast<int>(op);
        for (const auto dt : { SpeKernelDType::kFloat32, SpeKernelDType::kFloat16 }) {
            const int d = static_cast<int>(dt);
            EXPECT_TRUE(SupportsSpeBinary2D(d, d, d, op_id));
            const auto scalar_ns = SelectSpeBinary2DNs(0, d, d, d, op_id);
            EXPECT_EQ(scalar_ns.scope, SpeKernelScope::kSpeKernelExt);
            EXPECT_EQ(scalar_ns.arch, SpeKernelArch::kScalar);
            const auto cap0_ns = SelectSpeBinary2DNs(SpeKernelTarget(rvv_arch.value, 0), d, d, d, op_id);
            EXPECT_EQ(cap0_ns.scope, SpeKernelScope::kSpeKernelExt);
            EXPECT_EQ(cap0_ns.arch, SpeKernelArch::kScalar);
            const auto rvv_ns = SelectSpeBinary2DNs(SpeKernelTarget(rvv_arch.value, kSpeKernelRvv), d, d, d, op_id);
            EXPECT_EQ(rvv_ns.scope, SpeKernelScope::kSpeKernelExt);
            EXPECT_EQ(rvv_ns.arch, SpeKernelArch::kRvv);
            // Legacy 1D binary selector must reject GeGLU explicitly.
            EXPECT_THROW(SelectSpeBinaryNs(0, d, d, d, op_id, false), std::invalid_argument);
            EXPECT_THROW(SelectSpeBinaryNs(SpeKernelTarget(rvv_arch.value, kSpeKernelRvv), d, d, d, op_id, false),
                         std::invalid_argument);
        }
        // Unsupported dtypes & mixed dtypes must be rejected.
        for (const auto bad_dt : { SpeKernelDType::kFloat64, SpeKernelDType::kInt32, SpeKernelDType::kInt64,
                                   SpeKernelDType::kInt8, SpeKernelDType::kUInt8 }) {
            const int d = static_cast<int>(bad_dt);
            EXPECT_FALSE(SupportsSpeBinary2D(d, d, d, op_id));
            EXPECT_THROW(SelectSpeBinary2DNs(0, d, d, d, op_id), std::invalid_argument);
            EXPECT_FALSE(SupportsSpeBinary2DQuantize(d, d, d, op_id));
            EXPECT_THROW(SelectSpeBinary2DQuantizeNs(0, d, d, d, op_id), std::invalid_argument);
        }
        EXPECT_FALSE(SupportsSpeBinary2D(static_cast<int>(SpeKernelDType::kFloat32),
                                         static_cast<int>(SpeKernelDType::kFloat32),
                                         static_cast<int>(SpeKernelDType::kFloat16), op_id));
        EXPECT_THROW(SelectSpeBinary2DNs(0, static_cast<int>(SpeKernelDType::kFloat32),
                                         static_cast<int>(SpeKernelDType::kFloat16),
                                         static_cast<int>(SpeKernelDType::kFloat32), op_id),
                     std::invalid_argument);
        EXPECT_THROW(SelectSpeBinary2DNs(0, static_cast<int>(SpeKernelDType::kFloat16),
                                         static_cast<int>(SpeKernelDType::kFloat16),
                                         static_cast<int>(SpeKernelDType::kFloat32), op_id),
                     std::invalid_argument);
    }
    ExportedArtifact<&ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::GegluErf>>(
        SelectSpeBinary2DNs(0, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::GegluErf)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::GegluTanh>>(
        SelectSpeBinary2DNs(0, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::GegluTanh)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::GegluErf>>(
        SelectSpeBinary2DNs(0, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::GegluErf)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::GegluTanh>>(
        SelectSpeBinary2DNs(0, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::GegluTanh)),
        SpeKernelArch::kScalar);
    CheckGLU2D<float, spe_binary_op::GegluErf, false>();
    CheckGLU2D<float, spe_binary_op::GegluTanh, false>();
    CheckGLU2D<_spe_fp16_, spe_binary_op::GegluErf, false>();
    CheckGLU2D<_spe_fp16_, spe_binary_op::GegluTanh, false>();
}

TEST(Pointwise2DScalar, SwiGLUKernelsAndArtifactSelection) {
    EXPECT_EQ(SpeKernelBinaryOpId("pd_op.swiglu"), static_cast<int>(spe_binary_op::Swiglu));
    SpineArchInfoDef rvv_arch{};
    rvv_arch.fields.core_ext_info.fields.rvv = 1;
    const int op_id                          = static_cast<int>(spe_binary_op::Swiglu);
    for (const auto dt : { SpeKernelDType::kFloat32, SpeKernelDType::kFloat16 }) {
        const int d = static_cast<int>(dt);
        EXPECT_TRUE(SupportsSpeBinary2D(d, d, d, op_id));
        const auto scalar_ns = SelectSpeBinary2DNs(0, d, d, d, op_id);
        EXPECT_EQ(scalar_ns.scope, SpeKernelScope::kSpeKernelExt);
        EXPECT_EQ(scalar_ns.arch, SpeKernelArch::kScalar);
        const auto cap0_ns = SelectSpeBinary2DNs(SpeKernelTarget(rvv_arch.value, 0), d, d, d, op_id);
        EXPECT_EQ(cap0_ns.scope, SpeKernelScope::kSpeKernelExt);
        EXPECT_EQ(cap0_ns.arch, SpeKernelArch::kScalar);
        const auto rvv_ns = SelectSpeBinary2DNs(SpeKernelTarget(rvv_arch.value, kSpeKernelRvv), d, d, d, op_id);
        EXPECT_EQ(rvv_ns.scope, SpeKernelScope::kSpeKernelExt);
        EXPECT_EQ(rvv_ns.arch, SpeKernelArch::kRvv);
        EXPECT_THROW(SelectSpeBinaryNs(0, d, d, d, op_id, false), std::invalid_argument);
        EXPECT_THROW(SelectSpeBinaryNs(SpeKernelTarget(rvv_arch.value, kSpeKernelRvv), d, d, d, op_id, false),
                     std::invalid_argument);
    }
    for (const auto bad_dt : { SpeKernelDType::kFloat64, SpeKernelDType::kInt32, SpeKernelDType::kInt64,
                               SpeKernelDType::kInt8, SpeKernelDType::kUInt8 }) {
        const int d = static_cast<int>(bad_dt);
        EXPECT_FALSE(SupportsSpeBinary2D(d, d, d, op_id));
        EXPECT_THROW(SelectSpeBinary2DNs(0, d, d, d, op_id), std::invalid_argument);
        EXPECT_FALSE(SupportsSpeBinary2DQuantize(d, d, d, op_id));
        EXPECT_THROW(SelectSpeBinary2DQuantizeNs(0, d, d, d, op_id), std::invalid_argument);
    }
    EXPECT_FALSE(SupportsSpeBinary2D(static_cast<int>(SpeKernelDType::kFloat32),
                                     static_cast<int>(SpeKernelDType::kFloat32),
                                     static_cast<int>(SpeKernelDType::kFloat16), op_id));
    EXPECT_THROW(
        SelectSpeBinary2DNs(0, static_cast<int>(SpeKernelDType::kFloat32), static_cast<int>(SpeKernelDType::kFloat16),
                            static_cast<int>(SpeKernelDType::kFloat32), op_id),
        std::invalid_argument);
    ExportedArtifact<&ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::Swiglu>>(
        SelectSpeBinary2DNs(0, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::Swiglu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::Swiglu>>(
        SelectSpeBinary2DNs(0, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::Swiglu)),
        SpeKernelArch::kScalar);
    CheckGLU2D<float, spe_binary_op::Swiglu, false>();
    CheckGLU2D<_spe_fp16_, spe_binary_op::Swiglu, false>();
}

#if defined(SPINE_KERNEL_EXT_POINTWISE_TEST_RVV)
TEST(Pointwise2DRvv, ExtendedCastAbsClipLogicalAndBitwiseKernels) {
    CheckAllExtendedPointwise2DKernels<true>();
}

TEST(Pointwise2DRvv, GeGLUKernels) {
    SpineArchInfoDef rvv_arch{};
    rvv_arch.fields.core_ext_info.fields.rvv = 1;
    ExportedArtifact<&ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::GegluErf>>(
        SelectSpeBinary2DNs(rvv_arch.value, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::GegluErf)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::GegluTanh>>(
        SelectSpeBinary2DNs(rvv_arch.value, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::GegluTanh)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::GegluErf>>(
        SelectSpeBinary2DNs(rvv_arch.value, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::GegluErf)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::GegluTanh>>(
        SelectSpeBinary2DNs(rvv_arch.value, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::GegluTanh)),
        SpeKernelArch::kRvv);
    CheckGLU2D<float, spe_binary_op::GegluErf, true>();
    CheckGLU2D<float, spe_binary_op::GegluTanh, true>();
    CheckGLU2D<_spe_fp16_, spe_binary_op::GegluErf, true>();
    CheckGLU2D<_spe_fp16_, spe_binary_op::GegluTanh, true>();
}

TEST(Pointwise2DRvv, SwiGLUKernels) {
    SpineArchInfoDef rvv_arch{};
    rvv_arch.fields.core_ext_info.fields.rvv = 1;
    ExportedArtifact<&ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::Swiglu>>(
        SelectSpeBinary2DNs(rvv_arch.value, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::Swiglu)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::Swiglu>>(
        SelectSpeBinary2DNs(rvv_arch.value, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::Swiglu)),
        SpeKernelArch::kRvv);
    CheckGLU2D<float, spe_binary_op::Swiglu, true>();
    CheckGLU2D<_spe_fp16_, spe_binary_op::Swiglu, true>();
}
#endif

}  // namespace
