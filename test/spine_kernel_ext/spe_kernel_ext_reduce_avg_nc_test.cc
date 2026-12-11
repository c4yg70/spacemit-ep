// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "spe_kernel_ext.h"

namespace {

template <typename T> void RunContractCase() {
    constexpr int64_t kReduceSize = 3;
    constexpr int64_t kChannels   = 5;
    constexpr int64_t kRowPitch   = 7;

    // Three logical NHWC spatial rows, each with five contiguous channels.
    // Padding and byte offsets make a swapped axis/stride interpretation fail.
    std::vector<T>                                   input(1 + kReduceSize * kRowPitch, static_cast<T>(-99.0f));
    const std::array<float, kReduceSize * kChannels> logical_input{
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    };
    for (int64_t row = 0; row < kReduceSize; ++row) {
        for (int64_t channel = 0; channel < kChannels; ++channel) {
            input[1 + row * kRowPitch + channel] = static_cast<T>(logical_input[row * kChannels + channel]);
        }
    }

    std::vector<T>                                       output(1 + kChannels, static_cast<T>(-77.0f));
    mlir::speir::spekernel::spe_epilogue_params_t<float> params{};
    params.parameters.MinMaxClip.f_min_value = 6.5f;
    params.parameters.MinMaxClip.f_max_value = 9.5f;

    const std::array<float, kChannels> expected{ 6.5f, 7.0f, 8.0f, 9.0f, 9.5f };
    const auto                         check_output = [&] {
        EXPECT_FLOAT_EQ(static_cast<float>(output[0]), -77.0f);
        for (int64_t channel = 0; channel < kChannels; ++channel) {
            const float tolerance = std::is_same_v<T, float> ? 1.0e-6f : 1.0e-3f;
            EXPECT_NEAR(static_cast<float>(output[1 + channel]), expected[channel], tolerance) << "channel=" << channel;
        }
    };

#define RUN_EXT_REDUCE_AVG_CN(arch)                                                                                  \
    mlir::speir::spekernel_ext::arch::spe_reduce_avg_cn<T, T, EPILOGUE_TYPE_MINMAXCLIP>(                             \
        input.data(), sizeof(T), { kRowPitch * static_cast<int64_t>(sizeof(T)), static_cast<int64_t>(sizeof(T)) },   \
        output.data(), sizeof(T), { static_cast<int64_t>(sizeof(T)), static_cast<int64_t>(sizeof(T)) }, kReduceSize, \
        kChannels, 0, &params)

    RUN_EXT_REDUCE_AVG_CN(scalar);
    check_output();

#if defined(SPINE_KERNEL_EXT_REDUCE_AVG_NC_TEST_RVV)
    std::fill(output.begin() + 1, output.end(), static_cast<T>(-77.0f));
    RUN_EXT_REDUCE_AVG_CN(rvv);
    check_output();
#endif

#undef RUN_EXT_REDUCE_AVG_CN
}

TEST(SpeReduceAvgNcTest, F32ReducesSpatialRowsAndClipsEachChannel) {
    RunContractCase<float>();
}

TEST(SpeReduceAvgNcTest, F16ReducesSpatialRowsAndClipsChannelTail) {
    RunContractCase<_spe_fp16_>();
}

}  // namespace
