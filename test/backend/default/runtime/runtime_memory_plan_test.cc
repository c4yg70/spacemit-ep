// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/runtime_memory_plan.h"
#include "core/core.h"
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
    EXPECT_EQ(plan.Bytes(), 2 * SPINE_CACHE_LINE);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(second.data) % SPINE_CACHE_LINE, 0u);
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

TEST(RuntimeMemoryPlan, ReplaysOffsetsOnCurrentStorageAndDescriptors) {
    constexpr size_t large = 8 * 1024 * 1024 + 64;
    DLTensor         first{}, second{}, tail{}, empty{};
    empty.data = &empty;
    // Allocation order differs from lifetime order. Build must not bind
    // descriptors, including the empty owner.
    const std::vector<RuntimeMemoryPlan::Allocation> original{
        { &second, 4,     1, 3 },
        { &first,  12,    0, 3 },
        { &tail,   large, 2, 3 },
        { &empty,  0,     0, 3 }
    };
    const auto placement = RuntimeMemoryPlan::Build(original);
    EXPECT_EQ(empty.data, &empty);
    EXPECT_EQ(first.data, nullptr);

    RuntimeMemoryPlan plan;
    plan.Apply(original, placement);
    EXPECT_EQ(empty.data, nullptr);
    // A different shape grows block zero and releases the dedicated tail.
    plan.Plan({
        { &empty, 192, 0, 1 }
    });
    ASSERT_EQ(plan.BlockBytes(), (std::vector<size_t>{ 192 }));
    auto * retained = static_cast<uint8_t *>(empty.data);
    ASSERT_NE(retained, nullptr);

    DLTensor a{}, b{}, c{};
    auto     rebound = original;
    rebound[0].view  = &b;
    rebound[1].view  = &a;
    rebound[2].view  = &c;
    plan.Apply(rebound, placement);
    EXPECT_EQ(a.data, retained);
    EXPECT_EQ(b.data, retained + 64);
    EXPECT_NE(c.data, nullptr);
    EXPECT_TRUE(plan.Overlaps(c.data, large));
    EXPECT_EQ(empty.data, nullptr);
    EXPECT_EQ(plan.BlockBytes(), (std::vector<size_t>{ 128, large }));
    EXPECT_EQ(plan.Bytes(), 128 + large);
}

TEST(RuntimeMemoryPlan, RejectsChangedSpansOrLifetimeBeforeRebinding) {
    DLTensor                                   a{}, b{};
    std::vector<RuntimeMemoryPlan::Allocation> allocations{
        { &a, 8, 0, 1 },
        { &b, 8, 1, 2 }
    };
    const auto        placement = RuntimeMemoryPlan::Build(allocations);
    RuntimeMemoryPlan plan;
    // Reusing this placement after extending A would alias live values.
    a.data             = &a;
    allocations[0].end = 2;
    EXPECT_ANY_THROW(plan.Apply(allocations, placement));
    allocations[0].end   = 1;
    allocations[1].bytes = 128;
    EXPECT_ANY_THROW(plan.Apply(allocations, placement));
    EXPECT_EQ(a.data, &a);
    EXPECT_EQ(plan.Bytes(), 0u);
}

TEST(RuntimeMemoryPlan, RejectsOverflowAndEmptyLifetimesBeforeAllocation) {
    DLTensor          value{};
    RuntimeMemoryPlan plan;
    EXPECT_ANY_THROW(plan.Plan({
        { &value, SIZE_MAX, 0, 1 }
    }));
    // Two individually valid aligned blocks overflow the total. No arena
    // may be allocated before the complete placement has been checked.
    constexpr size_t half = static_cast<size_t>(INT64_MAX) / 2;
    EXPECT_ANY_THROW(RuntimeMemoryPlan::Build({
        { &value, half, 0, 1 },
        { &value, half, 0, 1 }
    }));
    EXPECT_ANY_THROW(plan.Plan({
        { &value, 64, 1, 1 }
    }));
}

}  // namespace spacemit::operator_impl
