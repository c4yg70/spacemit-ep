// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext.h"
#include <array>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
namespace scalar = mlir::speir::spekernel_ext::scalar;
namespace rvv    = mlir::speir::spekernel_ext::rvv;

template <size_t Width, typename Index> void CheckStripes() {
    for (int64_t count : { 1, 7, 31, 257, 2051, 65537 }) {
        // Deliberately unaligned storage and uneven worker ranges exercise byte copies.
        std::vector<uint8_t> data(2 + 3 * count * Width);
        for (size_t b = 0; b < data.size(); ++b) {
            data[b] = (b * 37 + 11) % 251;
        }
        std::array<uint8_t, sizeof(Index) + 1> indices{};
        for (Index index : { Index{ 0 }, Index{ -1 }, Index{ -3 } }) {
            std::memcpy(indices.data() + 1, &index, sizeof(Index));
            for (int64_t direction : { int64_t{ 1 }, int64_t{ -1 } }) {
                auto *               origin = data.data() + 1 + (direction < 0 ? 2 * count * Width : 0);
                std::vector<uint8_t> expected(2 + count * Width, 0xCC), actual = expected;
                // Independent byte oracle: scalar and RVV must not share a
                // coalescing error or write beyond a worker's clipped range.
                const int64_t        selected = index < 0 ? index + 3 : index;
                std::memcpy(expected.data() + 1, origin + selected * direction * count * static_cast<int64_t>(Width),
                            count * Width);
                // Independent worker stripes must use the same broadcast index.
                for (int64_t worker = 0; worker < 4; ++worker) {
                    const int64_t begin = worker * count / 4, end = (worker + 1) * count / 4;
                    rvv::spe_gather<Width, Index>(origin + begin * Width, indices.data() + 1,
                                                  actual.data() + 1 + begin * Width, 3, direction * count, 1, 0, 1,
                                                  end - begin);
                }
                EXPECT_EQ(actual, expected);
            }
        }
    }
}

TEST(SpeGatherRvvTest, ContiguousStripesPreserveAllEightInstancesAndWorkerBoundaries) {
    CheckStripes<1, int32_t>();
    CheckStripes<2, int32_t>();
    CheckStripes<4, int32_t>();
    CheckStripes<8, int32_t>();
    CheckStripes<1, int64_t>();
    CheckStripes<2, int64_t>();
    CheckStripes<4, int64_t>();
    CheckStripes<8, int64_t>();
}

TEST(SpeGatherRvvTest, VaryingIndicesAndSignedStridesMatchScalar) {
    const std::array<int32_t, 6> data{ 10, 11, 12, 13, 14, 15 };
    const std::array<int64_t, 3> indices{ 0, -1, 2 };
    std::array<int32_t, 3>       expected{}, actual{};
    scalar::spe_gather<4, int64_t>(data.data() + 5, indices.data() + 2, expected.data() + 2, 6, -1, 0, -1, -1, 3);
    rvv::spe_gather<4, int64_t>(data.data() + 5, indices.data() + 2, actual.data() + 2, 6, -1, 0, -1, -1, 3);
    EXPECT_EQ(actual, expected);
    const int64_t index = 0;
    scalar::spe_gather<4, int64_t>(data.data() + 5, &index, expected.data(), 1, 0, -2, 0, 1, 3);
    rvv::spe_gather<4, int64_t>(data.data() + 5, &index, actual.data(), 1, 0, -2, 0, 1, 3);
    EXPECT_EQ(actual, expected);
}

TEST(SpeGatherRvvTest, InvalidGeometryAndIndexFailBeforeElementCopy) {
    EXPECT_NO_THROW((rvv::spe_gather<8, int64_t>(nullptr, nullptr, nullptr, 0, 0, 1, 0, 1, 0)));
    EXPECT_THROW((rvv::spe_gather<8, int64_t>(nullptr, nullptr, nullptr, 1, 1, 1, 0, 1, -1)), std::invalid_argument);
    EXPECT_THROW((rvv::spe_gather<8, int64_t>(nullptr, nullptr, nullptr, 0, 1, 1, 0, 1, 1)), std::invalid_argument);
    EXPECT_THROW((rvv::spe_gather<8, int64_t>(nullptr, nullptr, nullptr, 1, 1, 1, 0, 0, 2)), std::invalid_argument);
    EXPECT_THROW((rvv::spe_gather<8, int64_t>(nullptr, nullptr, nullptr, 1, 0, 1, 0, 1,
                                              std::numeric_limits<int64_t>::max() / 8 + 1)),
                 std::invalid_argument);
    uint8_t output = 0xCC;
    for (int64_t index : { std::numeric_limits<int64_t>::min(), int64_t{ -4 }, int64_t{ 3 } }) {
        EXPECT_THROW((rvv::spe_gather<1, int64_t>(nullptr, &index, &output, 3, 1, 1, 0, 1, 1)), std::out_of_range);
        EXPECT_EQ(output, 0xCC);
    }
    // A late invalid index preserves only the preceding valid lane's write.
    const std::array<int32_t, 2> data{ 10, 11 };
    const std::array<int64_t, 2> indices{ 1, 2 };
    std::array<int32_t, 2>       result{ -1, -1 };
    EXPECT_THROW((rvv::spe_gather<4, int64_t>(data.data(), indices.data(), result.data(), 2, 1, 0, 1, 1, 2)),
                 std::out_of_range);
    EXPECT_EQ(result, (std::array<int32_t, 2>{ 11, -1 }));
}
}  // namespace
