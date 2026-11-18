// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/spine_binary_broadcast_schedule.h"
#include <gtest/gtest.h>

namespace spacemit::operator_impl::detail {
namespace {
int64_t BroadcastIndex(int64_t flat, const core::SpineDims & output, const core::SpineDims & input) {
    int64_t index = 0, stride = 1;
    for (size_t axis = output.size(); axis > 0; --axis) {
        const int64_t coordinate = flat % output[axis - 1];
        flat /= output[axis - 1];
        if (axis > output.size() - input.size()) {
            const int64_t extent = input[axis - 1 - (output.size() - input.size())];
            if (extent != 1) {
                index += coordinate * stride;
            }
            stride *= extent;
        }
    }
    return index;
}

TEST(BinaryBroadcastSchedule, CoalescesWholeTensorWithoutChangingScalarOperandRoles) {
    const core::SpineDims   shape{ 3, 1, 5, 1, 17 };
    BinaryBroadcastSchedule schedule;
    for (const bool lhs_scalar : { false, true }) {
        for (const bool rhs_scalar : { false, true }) {
            if (lhs_scalar && rhs_scalar) {
                continue;
            }
            schedule.Schedule(lhs_scalar ? core::SpineDims{} : shape, rhs_scalar ? core::SpineDims{ 1, 1, 1 } : shape,
                              shape);
            const auto slice = schedule.Slice(7, 249);
            // A worker crossing original row boundaries must keep one contiguous
            // vector, while a global scalar must retain its original operand slot.
            EXPECT_EQ(slice.rows, 1);
            EXPECT_EQ(slice.cols, 242);
            EXPECT_EQ(slice.lhs_cols, lhs_scalar ? 1 : 242);
            EXPECT_EQ(slice.rhs_cols, rhs_scalar ? 1 : 242);
            EXPECT_EQ(slice.lhs_offset, lhs_scalar ? 0 : 7);
            EXPECT_EQ(slice.rhs_offset, rhs_scalar ? 0 : 7);
        }
    }
    BinaryBroadcastSchedule scalar;
    scalar.Schedule({}, {}, {});
    EXPECT_EQ(scalar.Count(), 1);
    EXPECT_EQ(scalar.Slice(0, 1).cols, 1);
}

TEST(BinaryBroadcastSchedule, PreservesBroadcastBoundariesAndBoundedScratchRectangles) {
    struct Geometry {
        core::SpineDims lhs, rhs, output;
    };

    for (const auto & geometry : std::vector<Geometry>{
             { { 2, 3, 5, 7 },    { 2, 3, 1, 1 },    { 2, 3, 5, 7 }    },
             { { 2, 1, 5, 7 },    { 1, 3, 1, 1 },    { 2, 3, 5, 7 }    },
             { { 1, 3, 1, 1 },    { 2, 1, 5, 7 },    { 2, 3, 5, 7 }    },
             { { 2, 1, 5, 1, 7 }, { 1, 3, 1, 1, 7 }, { 2, 3, 5, 1, 7 } },
             { { 3, 1 },          { 1, 17 },         { 3, 17 }         },
             { { 3, 17 },         {},                { 3, 17 }         },
             { {},                { 3, 17 },         { 3, 17 }         }
    }) {
        BinaryBroadcastSchedule schedule;
        schedule.Schedule(geometry.lhs, geometry.rhs, geometry.output);
        for (const int64_t capacity : { int64_t(1), int64_t(13), int64_t(64), INT64_MAX }) {
            for (const int64_t workers : { 1, 4 }) {
                for (int64_t worker = 0; worker < workers; ++worker) {
                    int64_t    begin = PartitionStart(schedule.Count(), worker, workers);
                    const auto end   = PartitionStart(schedule.Count(), worker + 1, workers);
                    while (begin < end) {
                        const auto slice = schedule.Slice(begin, end, capacity);
                        ASSERT_GT(slice.rows, 0);
                        ASSERT_GT(slice.cols, 0);
                        ASSERT_LE(slice.rows * slice.cols, std::min(end - begin, capacity));
                        for (int64_t row = 0; row < slice.rows; ++row) {
                            for (int64_t col = 0; col < slice.cols; ++col) {
                                const auto flat = begin + row * slice.cols + col;
                                EXPECT_EQ(slice.lhs_offset + (slice.lhs_rows == 1 ? 0 : row * slice.lhs_pitch) +
                                              (slice.lhs_cols == 1 ? 0 : col),
                                          BroadcastIndex(flat, geometry.output, geometry.lhs));
                                EXPECT_EQ(slice.rhs_offset + (slice.rhs_rows == 1 ? 0 : row * slice.rhs_pitch) +
                                              (slice.rhs_cols == 1 ? 0 : col),
                                          BroadcastIndex(flat, geometry.output, geometry.rhs));
                            }
                        }
                        begin += slice.rows * slice.cols;
                    }
                }
            }
        }
    }
}

TEST(BinaryBroadcastSchedule, RejectsInvalidShapesAndSkipsEmptyAddressProducts) {
    BinaryBroadcastSchedule schedule;
    EXPECT_ANY_THROW(schedule.Schedule({ 2, 3 }, { 4 }, { 2, 3 }));
    EXPECT_ANY_THROW(schedule.Schedule({ 2, 3 }, { 3 }, { 6 }));
    EXPECT_ANY_THROW(schedule.Schedule({ -1 }, { 1 }, { -1 }));
    EXPECT_NO_THROW(schedule.Schedule({ INT64_MAX, INT64_MAX, 0 }, { 1 }, { INT64_MAX, INT64_MAX, 0 }));
    EXPECT_EQ(schedule.Count(), 0);
}
}  // namespace
}  // namespace spacemit::operator_impl::detail
