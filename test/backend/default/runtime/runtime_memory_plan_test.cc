// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/runtime_memory_plan.h"
#include <gtest/gtest.h>

namespace spacemit::operator_impl {
TEST(RuntimeMemoryPlan, ReusesExpiredStorageButKeepsSameItemInputsLive) {
    DLTensor          first{}, second{}, third{};
    RuntimeMemoryPlan plan;
    // Item1 consumes first and creates second. Only item2 may reuse first.
    plan.Plan({
        { &first,  13, 0, 2 },
        { &second, 29, 1, 3 },
        { &third,  11, 2, 4 }
    });
    EXPECT_NE(first.data, second.data);
    EXPECT_EQ(first.data, third.data);
    EXPECT_EQ(plan.Bytes(), 2 * core::kSpineMemoryAlignment);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(second.data) % core::kSpineMemoryAlignment, 0u);
}

TEST(RuntimeMemoryPlan, CoalescesAdjacentExpiredRanges) {
    DLTensor          a{}, b{}, c{}, combined{};
    RuntimeMemoryPlan plan;
    plan.Plan({
        { &a,        64,  0, 2 },
        { &b,        64,  0, 2 },
        { &c,        64,  0, 4 },
        { &combined, 128, 2, 3 }
    });
    EXPECT_EQ(combined.data, a.data);
    EXPECT_NE(combined.data, c.data);
    EXPECT_EQ(plan.Bytes(), 192u);
}

TEST(RuntimeMemoryPlan, HonorsArenaBoundaryAndDedicatedOversizedStorage) {
    constexpr size_t group = 8 * 1024 * 1024;
    DLTensor         a{}, b{}, spill{}, large{}, reused{}, empty{};
    empty.data = &empty;
    RuntimeMemoryPlan plan;
    plan.Plan({
        { &a,      group / 2,  0, 5 },
        { &b,      group / 2,  1, 5 },
        { &spill,  1,          2, 3 },
        { &large,  group + 64, 3, 4 },
        { &reused, group + 1,  4, 5 },
        { &empty,  0,          0, 6 }
    });
    EXPECT_EQ(plan.BlockBytes(), (std::vector<size_t>{ group, 64, group + 64 }));
    EXPECT_EQ(static_cast<uint8_t *>(a.data) + group / 2, b.data);
    EXPECT_EQ(large.data, reused.data);
    EXPECT_EQ(empty.data, nullptr);
    plan.Plan({
        { &a, 32, 0, 1 }
    });
    EXPECT_EQ(plan.BlockBytes(), (std::vector<size_t>{ 64 }));
    EXPECT_NE(a.data, nullptr);
    plan.Plan({});
    EXPECT_EQ(plan.Bytes(), 0u);
    EXPECT_TRUE(plan.BlockBytes().empty());
}

TEST(RuntimeMemoryPlan, RejectsOverflowAndEmptyLifetimesBeforeAllocation) {
    DLTensor          value{};
    RuntimeMemoryPlan plan;
    EXPECT_ANY_THROW(plan.Plan({
        { &value, SIZE_MAX, 0, 1 }
    }));
    EXPECT_ANY_THROW(plan.Plan({
        { &value, 64, 1, 1 }
    }));
}

}  // namespace spacemit::operator_impl
