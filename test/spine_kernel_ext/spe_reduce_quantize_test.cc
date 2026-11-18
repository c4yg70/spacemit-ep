// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_ext.h"
#include "spine_kernel_artifacts.h"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <vector>

namespace {
namespace ext = mlir::speir::spekernel_ext;
using Kernel  = decltype(&ext::scalar::spe_reduce_sum_quantize_nc<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT>);

TEST(SpeReduceQuantized, CompleteCenteredSumPrecedesConversionWithBytePitchesAndChannelTails) {
    constexpr int64_t   rows = 113, channels = 37, pitch = 41;
    std::vector<int8_t> input(3 + rows * pitch, -99);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < channels; ++c) {
            input[3 + r * pitch + c] = (r * 7 + c * 13) % 255 - 128;
        }
    }
    for (bool mean : { false, true }) {
        for (int64_t out_pitch : { 1, 3 }) {
            std::vector<Kernel> kernels{
                mean ? ext::scalar::spe_reduce_avg_quantize_nc<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT> :
                       ext::scalar::spe_reduce_sum_quantize_nc<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT>
            };
#ifdef REDUCE_QUANT_TEST_RVV
            kernels.push_back(
                mean ? ext::rvv::spe_reduce_avg_quantize_nc<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT> :
                       ext::rvv::spe_reduce_sum_quantize_nc<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT>);
#endif
            for (auto kernel : kernels) {
                std::vector<int8_t> output(5 + channels * out_pitch, 77);
                kernel(input.data(), 3, { pitch, 1 }, output.data(), 2, { out_pitch, out_pitch }, rows, channels, 0,
                       .125f, -7, .25f, 11, nullptr);
                for (int64_t c = 0; c < channels; ++c) {
                    int64_t sum = 0;
                    for (int64_t r = 0; r < rows; ++r) {
                        sum += int(input[3 + r * pitch + c]) + 7;
                    }
                    const double expected =
                        std::clamp(std::nearbyint(double(sum) * .125 / (mean ? rows : 1) / .25) + 11, -128., 127.);
                    EXPECT_NEAR(output[2 + c * out_pitch], expected, 1);
                }
                for (size_t i = 0; i < output.size(); ++i) {
                    if (i < 2 || i >= size_t(2 + channels * out_pitch) || (i - 2) % out_pitch) {
                        EXPECT_EQ(output[i], 77);
                    }
                }
            }
        }
    }
}

TEST(SpeReduceQuantized, SumFallsBackBeforeCenteredInt32Overflow) {
    const int64_t       count = int64_t(std::numeric_limits<int32_t>::max()) / 255 + 1;
    std::vector<int8_t> input(count, 127);
    std::vector<Kernel> kernels{
        ext::scalar::spe_reduce_sum_quantize_nc<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT>
    };
#ifdef REDUCE_QUANT_TEST_RVV
    kernels.push_back(ext::rvv::spe_reduce_sum_quantize_nc<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT>);
#endif
    for (auto kernel : kernels) {
        int8_t output = 0;
        kernel(input.data(), 0, { 1, 1 }, &output, 0, { 1, 1 }, count, 1, 0, 1, -128, 33554432.f, -3, nullptr);
        const auto expected = std::nearbyint(double(count) * 255 / 33554432.) - 3;
        EXPECT_EQ(output, expected);
    }
}
}  // namespace
