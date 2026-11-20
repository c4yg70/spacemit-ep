// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "spe_kernel_ext.h"

namespace {
namespace scalar = mlir::speir::spekernel_ext::scalar;
namespace rvv    = mlir::speir::spekernel_ext::rvv;

TEST(SpeColumnPreparationRvv, ColsumPreservesPackedStridesAndPartialBlocks) {
    constexpr int64_t active_channels = 67;
    constexpr int32_t guard           = 0x12345678;
    for (int64_t inner_reduction : { 1, 7, 16, 257 }) {
        const std::array<int64_t, 5> shape{ 2, 2, 129, active_channels + 2, inner_reduction };
        const auto                   input_stride  = shape[1] * shape[2] * shape[3] * shape[4] + 13;
        const auto                   output_stride = shape[3] + 5;
        std::vector<int8_t>          input(shape[0] * input_stride + 1);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<int8_t>(static_cast<int>((i * 7 + i / 97) % 157) - 128);
        }
        // A column of INT8_MIN reaches the exact i16 limit after 256 packed
        // K rows. The following rows must go into a fresh i16 partial sum.
        for (int64_t nc = 0; nc < shape[0]; ++nc) {
            for (int64_t row = 0; row < shape[1] * shape[2]; ++row) {
                std::fill_n(input.data() + 1 + nc * input_stride + row * shape[3] * shape[4], shape[4], int8_t{ -128 });
            }
        }
        for (int8_t zp : { int8_t{ -7 }, int8_t{ 0 }, int8_t{ 42 } }) {
            SCOPED_TRACE(inner_reduction);
            SCOPED_TRACE(int(zp));
            std::vector<int32_t> expected(shape[0] * output_stride + 1, guard);
            std::vector<int32_t> actual(expected);
            scalar::spe_colsum<int8_t>(input.data() + 1, expected.data() + 1, shape, input_stride, output_stride,
                                       active_channels, zp);
            rvv::spe_colsum<int8_t>(input.data() + 1, actual.data() + 1, shape, input_stride, output_stride,
                                    active_channels, zp);
            EXPECT_EQ(actual, expected);
        }
    }
}

TEST(SpeColumnPreparationRvv, ColsumRejectsOverflowButAcceptsExactInt32Minimum) {
    constexpr int64_t            reduction = int64_t{ 1 } << 17;
    const std::array<int64_t, 5> shape{ 1, reduction, 1, 1, 1 };
    std::vector<int8_t>          input(reduction, -128);
    int32_t                      result = 17;
    rvv::spe_colsum<int8_t>(input.data(), &result, shape, reduction, 1, 1, int8_t{ -128 });
    EXPECT_EQ(result, std::numeric_limits<int32_t>::min());

    input.push_back(-128);
    auto overflow = shape;
    ++overflow[1];
    EXPECT_THROW(rvv::spe_colsum<int8_t>(input.data(), &result, overflow, overflow[1], 1, 1, int8_t{ -128 }),
                 std::overflow_error);
    EXPECT_EQ(result, std::numeric_limits<int32_t>::min());
}

TEST(SpeColumnPreparationRvv, ColScalePreservesRoundingsSignedZeroAndOutputBounds) {
    constexpr int64_t  channels     = 137;
    float              input_scale  = 0.37f;
    float              output_scale = 0.13f;
    std::vector<float> weights(channels + 1);
    for (int64_t i = 0; i < channels; ++i) {
        weights[i + 1] = 0.01f * (i - 41);
    }
    weights[1] = -0.0f;
    for (int64_t count : { channels, int64_t{ 1 } }) {
        std::vector<float> expected(channels + 2, 999.f);
        std::vector<float> actual(expected);
        scalar::spe_col_scale<float, float>(&input_scale, weights.data() + 1, &output_scale, expected.data() + 1,
                                            channels, count);
        rvv::spe_col_scale<float, float>(&input_scale, weights.data() + 1, &output_scale, actual.data() + 1, channels,
                                         count);
        EXPECT_EQ(actual, expected);
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_EQ(std::signbit(actual[i]), std::signbit(expected[i]));
        }
    }
}

TEST(SpeColumnPreparationRvv, ColsumColscaleHpCompactsGroupedTailChannels) {
    constexpr int64_t            groups = 3, channels_per_group = 75, channels = groups * channels_per_group;
    constexpr int64_t            nb = 69, nc_per_group = 2, reduction = 2 * 3 * 7;
    constexpr int64_t            input_stride = nb * reduction + 17;
    const std::array<int64_t, 5> shape{ groups * nc_per_group, 2, 3, nb, 7 };
    std::vector<int8_t>          packed(shape[0] * input_stride + 1, 99);
    std::vector<float>           bias(channels), weight_scale(channels);
    for (int64_t c = 0; c < channels; ++c) {
        bias[c]                  = static_cast<float>(c - 88) / 17.f;
        weight_scale[c]          = static_cast<float>(c + 1) / 251.f;
        const auto local_channel = c % channels_per_group;
        const auto block         = c / channels_per_group * nc_per_group + local_channel / nb;
        const auto lane          = local_channel % nb;
        for (int64_t k = 0; k < reduction; ++k) {
            packed[1 + block * input_stride + ((k / 7) * nb + lane) * 7 + k % 7] =
                k < reduction - 3 ? static_cast<int8_t>((c * 7 + k * 3) % 19 - 9) : int8_t{ 0 };
        }
    }
    float      input_scale = 0.37f, output_scale = 0.13f;
    const auto guard = static_cast<_spe_fp16_>(77.f);
    for (const auto & [has_bias, scale_count, in_zp] : {
             std::tuple{ true,  channels,     int8_t{ -7 } },
             std::tuple{ false, int64_t{ 1 }, int8_t{ 3 }  },
             std::tuple{ true,  int64_t{ 1 }, int8_t{ 0 }  }
    }) {
        SCOPED_TRACE(int(in_zp));
        auto *                  input_bias = has_bias ? bias.data() : nullptr;
        std::vector<_spe_fp16_> expected_bias(channels + 2, guard), expected_scale(channels + 2, guard);
        std::vector<_spe_fp16_> actual_bias(expected_bias), actual_scale(expected_scale);
        scalar::spe_colsum_colscale_hp<int8_t, _spe_fp16_>(packed.data() + 1, input_bias, &input_scale,
                                                           weight_scale.data(), &output_scale, expected_bias.data() + 1,
                                                           expected_scale.data() + 1, shape, input_stride, groups,
                                                           channels_per_group, scale_count, in_zp, int8_t{ 11 });
        rvv::spe_colsum_colscale_hp<int8_t, _spe_fp16_>(
            packed.data() + 1, input_bias, &input_scale, weight_scale.data(), &output_scale, actual_bias.data() + 1,
            actual_scale.data() + 1, shape, input_stride, groups, channels_per_group, scale_count, in_zp, int8_t{ 11 });
        for (size_t i = 0; i < actual_bias.size(); ++i) {
            ASSERT_EQ(static_cast<float>(actual_bias[i]), static_cast<float>(expected_bias[i])) << i;
            ASSERT_EQ(static_cast<float>(actual_scale[i]), static_cast<float>(expected_scale[i])) << i;
        }
    }
}

TEST(SpeColumnPreparationRvv, ColsumColscaleHpRoundsCorrectionBeforeAddingBias) {
    int8_t     weight = 3;
    float      one = 1.f, weight_scale = 0x1.000002p0f;
    // Exactly cancels the rounded F32 product. Contracting the multiply with
    // the bias addition leaves -2^-23, representable in the FP16 output.
    float      bias = -0x1.800004p1f;
    _spe_fp16_ hp_bias{}, hp_scale{};
    rvv::spe_colsum_colscale_hp<int8_t, _spe_fp16_>(&weight, &bias, &one, &weight_scale, &one, &hp_bias, &hp_scale,
                                                    { 1, 1, 1, 1, 1 }, 1, 1, 1, 1, int8_t{ -1 }, int8_t{ 0 });
    EXPECT_EQ(static_cast<float>(hp_bias), 0.f);
    EXPECT_EQ(static_cast<float>(hp_scale), 1.f);
}

TEST(SpeColumnPreparationRvv, ColsumColscaleHpKeepsScalarValidationAndOverflowBehavior) {
    constexpr int64_t            reduction = (int64_t{ 1 } << 17) + 1;
    const std::array<int64_t, 5> shape{ 1, 1, 1, 2, reduction };
    std::vector<int8_t>          weights(2 * reduction, -128);
    std::fill_n(weights.data(), reduction, int8_t{ 0 });
    weights[0]                      = 1;
    const auto                guard = static_cast<_spe_fp16_>(77.f);
    std::array<_spe_fp16_, 2> hp_bias{ guard, guard }, hp_scale{ guard, guard };
    float                     one = 1.f;
    auto                      run = [&](int64_t stride) {
        rvv::spe_colsum_colscale_hp<int8_t, _spe_fp16_>(weights.data(), nullptr, &one, &one, &one, hp_bias.data(),
                                                                             hp_scale.data(), shape, stride, 1, 2, 1, int8_t{ -128 },
                                                                             int8_t{ 3 });
    };
    EXPECT_THROW(run(2 * reduction - 1), std::invalid_argument);
    EXPECT_EQ(static_cast<float>(hp_bias[0]), 77.f);
    EXPECT_EQ(static_cast<float>(hp_scale[0]), 77.f);

    EXPECT_THROW(run(2 * reduction), std::overflow_error);
    EXPECT_EQ(static_cast<float>(hp_bias[0]), 131.f);
    EXPECT_EQ(static_cast<float>(hp_scale[0]), 1.f);
    EXPECT_EQ(static_cast<float>(hp_bias[1]), 77.f);
    EXPECT_EQ(static_cast<float>(hp_scale[1]), 77.f);
}
}  // namespace
