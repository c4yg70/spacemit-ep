// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using mlir::speir::spekernel_ext::scalar::spe_gather;

template <size_t Width, typename Index> void CheckUnalignedIndexStripe() {
    // Byte patterns test bit preservation, including values that are not floats.
    std::vector<uint8_t> data(1 + 5 * 2 * Width, 0xA5);
    for (size_t i = 0; i < 5; ++i) {
        for (size_t b = 0; b < Width; ++b) {
            data[1 + 2 * i * Width + b] = 17 * i + b;
        }
    }
    const std::array<Index, 4> values{ -1, 0, -5, 3 };
    std::vector<uint8_t>       indices(1 + 8 * sizeof(Index), 0xEE);
    for (size_t i = 0; i < values.size(); ++i) {
        std::memcpy(indices.data() + 1 + 2 * i * sizeof(Index), &values[i], sizeof(Index));
    }
    std::vector<uint8_t>        output(1 + 8 * Width, 0xCC);
    auto                        expected = output;
    const std::array<size_t, 4> selected{ 4, 0, 0, 3 };
    for (size_t i = 0; i < selected.size(); ++i) {
        for (size_t b = 0; b < Width; ++b) {
            expected[1 + 2 * i * Width + b] = 17 * selected[i] + b;
        }
    }
    spe_gather<Width, Index>(data.data() + 1, indices.data() + 1, output.data() + 1, 5, 2, 0, 2, 2, 4);
    EXPECT_EQ(output, expected);
}

TEST(SpeGatherTest, AllInstancesPreserveUnalignedStridedBits) {
    CheckUnalignedIndexStripe<1, int32_t>();
    CheckUnalignedIndexStripe<2, int32_t>();
    CheckUnalignedIndexStripe<4, int32_t>();
    CheckUnalignedIndexStripe<8, int32_t>();
    CheckUnalignedIndexStripe<1, int64_t>();
    CheckUnalignedIndexStripe<2, int64_t>();
    CheckUnalignedIndexStripe<4, int64_t>();
    CheckUnalignedIndexStripe<8, int64_t>();
}

TEST(SpeGatherTest, SignedStridesUseAdjustedLogicalOrigins) {
    const std::array<int32_t, 6> data{ 10, 11, 12, 13, 14, 15 };
    const std::array<int64_t, 3> indices{ 0, -1, 2 };
    std::array<int32_t, 3>       output{};
    spe_gather<4, int64_t>(data.data() + 5, indices.data() + 2, output.data() + 2, 6, -1, 0, -1, -1, 3);
    EXPECT_EQ(output, (std::array<int32_t, 3>{ 15, 10, 13 }));
}

TEST(SpeGatherTest, SingleIndexSupportsDisjointRetainedAxisStripes) {
    // Four independent callers partition seven output elements, not one index.
    const std::array<int32_t, 14> data{ 0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16 };
    const int32_t                 index = -1;
    std::array<int32_t, 7>        output{};
    for (int64_t worker = 0; worker < 4; ++worker) {
        const int64_t begin = worker * 7 / 4;
        const int64_t end   = (worker + 1) * 7 / 4;
        spe_gather<4, int32_t>(data.data() + begin, &index, output.data() + begin, 2, 7, 1, 0, 1, end - begin);
    }
    EXPECT_EQ(output, (std::array<int32_t, 7>{ 10, 11, 12, 13, 14, 15, 16 }));
    // A retained-axis reverse view is independent of the gathered-axis stride.
    spe_gather<4, int32_t>(data.data() + 6, &index, output.data(), 2, 7, -1, 0, 1, 7);
    EXPECT_EQ(output, (std::array<int32_t, 7>{ 16, 15, 14, 13, 12, 11, 10 }));
}

TEST(SpeGatherTest, ContiguousStripesPreserveOpaqueBytesAndGuardRegions) {
    constexpr int64_t    count = 65537;
    std::vector<uint8_t> data(1 + 2 * count * 8);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = (i * 37 + 11) % 251;
    }
    const int64_t                          index = -1;
    std::array<uint8_t, 1 + sizeof(index)> indices{};
    std::memcpy(indices.data() + 1, &index, sizeof(index));
    std::vector<uint8_t> actual(2 + count * 8, 0xCC), expected = actual;
    std::memcpy(expected.data() + 1, data.data() + 1 + count * 8, count * 8);
    spe_gather<8, int64_t>(data.data() + 1, indices.data() + 1, actual.data() + 1, 2, count, 1, 0, 1, count);
    EXPECT_EQ(actual, expected);
}

TEST(SpeGatherTest, EmptyCallsAndInvalidGeometryFailBeforeDereference) {
    EXPECT_NO_THROW((spe_gather<1, int32_t>(nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, 0)));
    EXPECT_THROW(
        (spe_gather<8, int64_t>(nullptr, nullptr, nullptr, 1, 0, 1, 0, 1, std::numeric_limits<int64_t>::max() / 8 + 1)),
        std::invalid_argument);
    EXPECT_THROW((spe_gather<1, int32_t>(nullptr, nullptr, nullptr, 1, 1, 0, 0, 1, -1)), std::invalid_argument);
    EXPECT_THROW((spe_gather<1, int32_t>(nullptr, nullptr, nullptr, 0, 1, 0, 0, 1, 1)), std::invalid_argument);
    EXPECT_THROW((spe_gather<1, int32_t>(nullptr, nullptr, nullptr, 1, 1, 0, 0, 0, 2)), std::invalid_argument);
}

TEST(SpeGatherTest, InvalidIndicesCannotFormDataAddresses) {
    uint8_t output = 0xCC;
    for (int64_t index : { std::numeric_limits<int64_t>::min(), int64_t{ -4 }, int64_t{ 3 } }) {
        EXPECT_THROW((spe_gather<1, int64_t>(nullptr, &index, &output, 3, 1, 0, 0, 1, 1)), std::out_of_range);
        EXPECT_EQ(output, 0xCC);
    }
    const uint8_t data = 7;
    const int64_t last = -1;
    // Large extents must not narrow the normalization to the Index type.
    spe_gather<1, int64_t>(&data, &last, &output, std::numeric_limits<int64_t>::max(), 0, 0, 0, 1, 1);
    EXPECT_EQ(output, 7);
    const int32_t low = std::numeric_limits<int32_t>::min();
    spe_gather<1, int32_t>(&data, &low, &output, int64_t{ 1 } << 32, 0, 0, 0, 1, 1);
    EXPECT_EQ(output, 7);
}
}  // namespace
