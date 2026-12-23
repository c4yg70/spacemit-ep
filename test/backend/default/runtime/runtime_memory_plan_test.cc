// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/runtime_memory_plan.h"
#include "core/core.h"
#include <algorithm>
#include <gtest/gtest.h>
#include <random>

namespace spacemit::operator_impl {
namespace {
constexpr size_t kAlign = SPINE_CACHE_LINE;

size_t Align64(size_t bytes) {
    return bytes ? (bytes + kAlign - 1) / kAlign * kAlign : 0;
}

void VerifyPairwiseNonOverlap(const std::vector<RuntimeMemoryPlan::Lifetime> & lifetimes,
                              const std::vector<size_t> &                      sizes,
                              const RuntimeMemoryPlan::Placement &             placement) {
    ASSERT_EQ(placement.SlotCount(), lifetimes.size());
    ASSERT_EQ(sizes.size(), lifetimes.size());
    for (size_t i = 0; i < lifetimes.size(); ++i) {
        const size_t ai = Align64(sizes[i]);
        EXPECT_EQ(placement.SlotBytes(i), sizes[i]);
        if (ai == 0) {
            continue;
        }
        const size_t oi = placement.Offset(i);
        EXPECT_EQ(oi % kAlign, 0u);
        EXPECT_LE(oi + ai, placement.Bytes());
        for (size_t j = i + 1; j < lifetimes.size(); ++j) {
            const size_t aj = Align64(sizes[j]);
            if (aj == 0) {
                continue;
            }
            const bool time_overlap = lifetimes[i].begin < lifetimes[j].end && lifetimes[j].begin < lifetimes[i].end;
            if (!time_overlap) {
                continue;
            }
            const size_t oj = placement.Offset(j);
            EXPECT_TRUE(oi + ai <= oj || oj + aj <= oi)
                << "slots " << i << " [" << lifetimes[i].begin << "," << lifetimes[i].end << ")@" << oi << "+" << ai
                << " and " << j << " [" << lifetimes[j].begin << "," << lifetimes[j].end << ")@" << oj << "+" << aj
                << " overlap";
        }
    }
}
}  // namespace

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

TEST(RuntimeMemoryPlan, SingleArenaReusesAcrossFormerBlockBoundaryAndRetainsHighWater) {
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
    // Single arena removes the 8 MiB chunk wall: spill/large/reused share one slot
    // alongside live a and b, hitting exact lower bound 2 * group + 64.
    EXPECT_EQ(plan.Bytes(), 2 * group + 64);
    EXPECT_EQ(plan.Capacity(), 2 * group + 64);
    EXPECT_EQ(large.data, reused.data);
    EXPECT_EQ(empty.data, nullptr);

    const void * retained = plan.Data();
    ASSERT_NE(retained, nullptr);
    plan.Plan({
        { &a, 32, 0, 1 }
    });
    EXPECT_EQ(plan.Bytes(), 64u);
    EXPECT_EQ(plan.Capacity(), 2 * group + 64);
    EXPECT_EQ(plan.Data(), retained);
    EXPECT_EQ(a.data, retained);

    // High-water capacity stays owned even when active demand drops to zero.
    plan.Plan({});
    EXPECT_EQ(plan.Bytes(), 0u);
    EXPECT_EQ(plan.Capacity(), 2 * group + 64);
    EXPECT_EQ(plan.Data(), retained);
    EXPECT_TRUE(plan.Overlaps(static_cast<const uint8_t *>(retained) + group, 64));
    EXPECT_FALSE(plan.Overlaps(static_cast<const uint8_t *>(retained) + 2 * group + 64, 1));
    EXPECT_FALSE(plan.Overlaps(retained, 0));
}

TEST(RuntimeMemoryPlan, ReplaysOffsetsOnCurrentStorageAndDescriptors) {
    constexpr size_t large = 8 * 1024 * 1024 + 64;
    DLTensor         first{}, second{}, tail{}, empty{};
    empty.data = &empty;
    const std::vector<RuntimeMemoryPlan::Allocation> original{
        { &second, 4,     1, 3 },
        { &first,  12,    0, 3 },
        { &tail,   large, 2, 3 },
        { &empty,  0,     0, 3 }
    };
    const auto placement = RuntimeMemoryPlan::Build(original);
    EXPECT_EQ(empty.data, &empty);
    EXPECT_EQ(first.data, nullptr);
    EXPECT_EQ(placement.Bytes(), large + 128);

    RuntimeMemoryPlan plan;
    plan.Apply(original, placement);
    EXPECT_EQ(empty.data, nullptr);

    // Trigger true arena growth to a larger high-water block, then replay original
    // placement onto brand-new descriptors without reallocating.
    DLTensor big{};
    plan.Plan({
        { &big, large + 1024, 0, 1 }
    });
    ASSERT_EQ(plan.Bytes(), large + 1024);
    ASSERT_GE(plan.Capacity(), large + 1024);
    auto * retained = static_cast<uint8_t *>(plan.Data());
    ASSERT_NE(retained, nullptr);

    DLTensor a{}, b{}, c{};
    auto     rebound = original;
    rebound[0].view  = &b;
    rebound[1].view  = &a;
    rebound[2].view  = &c;
    plan.Apply(rebound, placement);
    EXPECT_EQ(plan.Data(), retained);
    EXPECT_EQ(b.data, retained + placement.Offset(0));
    EXPECT_EQ(a.data, retained + placement.Offset(1));
    EXPECT_EQ(c.data, retained + placement.Offset(2));
    EXPECT_EQ(empty.data, nullptr);
    EXPECT_EQ(plan.Bytes(), large + 128);
    EXPECT_GE(plan.Capacity(), large + 1024);
    EXPECT_TRUE(plan.Overlaps(c.data, large));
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

TEST(RuntimeMemoryPlan, StableBeginSolvesFourSlotAndEightSlotCases) {
    // 4-slot regression guard: Largest/Pressure/Area alone give 192 B, Stable-Begin gives 128 B.
    {
        const std::vector<RuntimeMemoryPlan::Lifetime> lifetimes{
            { 0, 3 },
            { 2, 4 },
            { 3, 5 },
            { 4, 7 },
        };
        const std::vector<size_t> sizes(4, kAlign);
        const auto                topo      = RuntimeMemoryPlan::Analyze(lifetimes);
        const auto                placement = RuntimeMemoryPlan::BuildFromTopology(topo, sizes);
        EXPECT_EQ(placement.Bytes(), 2 * kAlign);
        VerifyPairwiseNonOverlap(lifetimes, sizes, placement);
    }

    // 8-slot 2-partition case (original A, B order): Stable-Begin hits exact lower bound 8U = 512 B.
    {
        const std::vector<RuntimeMemoryPlan::Lifetime> lifetimes{
            { 0, 1  }, // P (partition 0)
            { 1, 2  }, // A (partition 1)
            { 1, 4  }, // B
            { 3, 5  }, // C
            { 4, 7  }, // D
            { 6, 8  }, // E
            { 7, 9  }, // F
            { 8, 11 }, // G
        };
        const std::vector<size_t> sizes{
            8 * kAlign, 4 * kAlign, 4 * kAlign, 3 * kAlign, 5 * kAlign, 2 * kAlign, 2 * kAlign, 4 * kAlign,
        };
        const auto topo      = RuntimeMemoryPlan::Analyze(lifetimes);
        const auto placement = RuntimeMemoryPlan::BuildFromTopology(topo, sizes);
        EXPECT_EQ(placement.Bytes(), 8 * kAlign);
        VerifyPairwiseNonOverlap(lifetimes, sizes, placement);
    }

    // Swapped (B, A) order exercises Largest-First / Pressure-First on partition 1 (9 non-power-of-2 segments).
    {
        const std::vector<RuntimeMemoryPlan::Lifetime> lifetimes{
            { 0, 1  }, // P (partition 0)
            { 1, 4  }, // B first
            { 1, 2  }, // A second
            { 3, 5  }, // C
            { 4, 7  }, // D
            { 6, 8  }, // E
            { 7, 9  }, // F
            { 8, 11 }, // G
        };
        const std::vector<size_t> sizes{
            8 * kAlign, 4 * kAlign, 4 * kAlign, 3 * kAlign, 5 * kAlign, 2 * kAlign, 2 * kAlign, 4 * kAlign,
        };
        const auto topo      = RuntimeMemoryPlan::Analyze(lifetimes);
        const auto placement = RuntimeMemoryPlan::BuildFromTopology(topo, sizes);
        EXPECT_LE(placement.Bytes(), 9 * kAlign);
        VerifyPairwiseNonOverlap(lifetimes, sizes, placement);
    }
}

TEST(RuntimeMemoryPlan, TailContractionAvoidsSpillingOverExpiredTail) {
    const std::vector<RuntimeMemoryPlan::Lifetime> lifetimes{
        { 0, 2 },
        { 1, 3 },
        { 2, 4 },
        { 3, 5 },
    };
    const std::vector<size_t> sizes{ kAlign, kAlign, kAlign, 2 * kAlign };
    const auto                topo      = RuntimeMemoryPlan::Analyze(lifetimes);
    const auto                placement = RuntimeMemoryPlan::BuildFromTopology(topo, sizes);
    EXPECT_EQ(placement.Bytes(), 3 * kAlign);
    VerifyPairwiseNonOverlap(lifetimes, sizes, placement);
}

TEST(RuntimeMemoryPlan, CandidateOverflowFallsBackToFeasibleStrategy) {
    // Swapped (B, A) 8-slot layout with U = 3 * 2^58:
    // Stable-Begin needs 12U > INT64_MAX (aborted), Largest-First succeeds at 9U <= INT64_MAX.
    constexpr size_t                               U = size_t{ 3 } << 58;
    const std::vector<RuntimeMemoryPlan::Lifetime> lifetimes{
        { 0, 1  },
        { 1, 4  },
        { 1, 2  },
        { 3, 5  },
        { 4, 7  },
        { 6, 8  },
        { 7, 9  },
        { 8, 11 },
    };
    const std::vector<size_t> sizes{ 8 * U, 4 * U, 4 * U, 3 * U, 5 * U, 2 * U, 2 * U, 4 * U };
    const auto                topo      = RuntimeMemoryPlan::Analyze(lifetimes);
    const auto                placement = RuntimeMemoryPlan::BuildFromTopology(topo, sizes);
    EXPECT_EQ(placement.Bytes(), 9 * U);
    VerifyPairwiseNonOverlap(lifetimes, sizes, placement);
}

TEST(RuntimeMemoryPlan, ReverseEndRecoversLargePartitionExceedingOfflineLimit) {
    // k = 341 -> 1025 non-universal slots (exceeds offline limit 1024).
    // Forward Stable-Begin needs 4kU > INT64_MAX; Reverse-End recovers exact lower bound 3kU.
    constexpr size_t                         k = 341;
    constexpr size_t                         U = size_t{ 1 } << 53;
    std::vector<RuntimeMemoryPlan::Lifetime> lifetimes;
    std::vector<size_t>                      sizes;
    lifetimes.reserve(3 * k + 2);
    sizes.reserve(3 * k + 2);
    for (size_t i = 0; i < k; ++i) {
        lifetimes.push_back({ 2 * i, 2 * k });
        sizes.push_back(U);
        lifetimes.push_back({ 2 * i + 1, 2 * k + 1 });
        sizes.push_back(U);
    }
    for (size_t i = 0; i < k; ++i) {
        lifetimes.push_back({ 2 * k, 2 * k + 2 });
        sizes.push_back(2 * U);
    }
    lifetimes.push_back({ 2 * k + 1, 2 * k + 2 });
    sizes.push_back(U);
    lifetimes.push_back({ 2 * k + 1, 2 * k + 2 });
    sizes.push_back(U);

    const auto topo      = RuntimeMemoryPlan::Analyze(lifetimes);
    const auto placement = RuntimeMemoryPlan::BuildFromTopology(topo, sizes);
    EXPECT_EQ(placement.Bytes(), 3 * k * U);
    VerifyPairwiseNonOverlap(lifetimes, sizes, placement);
}

TEST(RuntimeMemoryPlan, ReverseEndMatchesLowerBoundWhenTailContractionFragments) {
    // 5-owner regression case: Stable-Begin tail contraction and offline heuristics
    // all hit 8U, while Reverse-End matches the exact simultaneous-live lower bound 7U.
    constexpr size_t                               U = 1024 * 1024;
    const std::vector<RuntimeMemoryPlan::Lifetime> lifetimes{
        { 0, 5 },
        { 1, 3 },
        { 3, 8 },
        { 5, 8 },
        { 6, 8 },
    };
    const std::vector<size_t> sizes{ 4 * U, 1 * U, 2 * U, 3 * U, 2 * U };
    const auto                topo = RuntimeMemoryPlan::Analyze(lifetimes);
    for (bool extended : { false, true }) {
        const auto placement = RuntimeMemoryPlan::BuildFromTopology(topo, sizes, { extended });
        EXPECT_EQ(placement.Bytes(), 7 * U);
        VerifyPairwiseNonOverlap(lifetimes, sizes, placement);
    }
}

TEST(RuntimeMemoryPlan, MoveClearsSourceCapacityAndAllowsReuse) {
    DLTensor          a{}, b{}, c{};
    RuntimeMemoryPlan source;
    source.Plan({
        { &a, 2 * kAlign, 0, 1 }
    });
    const void * const original_base = source.Data();
    ASSERT_NE(original_base, nullptr);

    RuntimeMemoryPlan destination = std::move(source);
    EXPECT_EQ(destination.Data(), original_base);
    EXPECT_EQ(destination.Capacity(), 2 * kAlign);
    EXPECT_EQ(destination.Bytes(), 2 * kAlign);
    EXPECT_EQ(source.Data(), nullptr);
    EXPECT_EQ(source.Capacity(), 0u);
    EXPECT_EQ(source.Bytes(), 0u);

    // Reusing the moved-from source must allocate fresh storage instead of offsetting nullptr.
    source.Plan({
        { &b, kAlign, 0, 1 },
        { &c, kAlign, 0, 1 }
    });
    ASSERT_NE(source.Data(), nullptr);
    EXPECT_EQ(source.Capacity(), 2 * kAlign);
    EXPECT_EQ(source.Bytes(), 2 * kAlign);
    EXPECT_EQ(b.data, source.Data());
    EXPECT_EQ(c.data, static_cast<uint8_t *>(source.Data()) + kAlign);

    RuntimeMemoryPlan assigned;
    assigned = std::move(destination);
    EXPECT_EQ(assigned.Data(), original_base);
    EXPECT_EQ(destination.Data(), nullptr);
    EXPECT_EQ(destination.Capacity(), 0u);
    EXPECT_EQ(destination.Bytes(), 0u);
}

TEST(RuntimeMemoryPlan, GeometricGrowthFallbackAndDoubleOomReset) {
    static size_t              g_fail_threshold = SIZE_MAX;
    static std::vector<size_t> g_attempts;
    const auto                 guarded_alloc = [](size_t bytes) -> void * {
        g_attempts.push_back(bytes);
        if (bytes >= g_fail_threshold) {
            return nullptr;
        }
        return spert::Alloc(bytes);
    };

    DLTensor          v{};
    RuntimeMemoryPlan plan({ guarded_alloc, &spert::Free });

    // First allocation succeeds at exact 1024 bytes.
    g_attempts.clear();
    g_fail_threshold = SIZE_MAX;
    plan.Plan(
        {
            { &v, 1024, 0, 1 }
    },
        {}, RuntimeMemoryPlan::GrowthPolicy::kGeometric);
    ASSERT_EQ(plan.Capacity(), 1024u);
    ASSERT_NE(v.data, nullptr);
    EXPECT_EQ(g_attempts, (std::vector<size_t>{ 1024 }));

    // Speculative 1.25x geometric target (1280) fails, exact fallback (1088) succeeds.
    g_attempts.clear();
    g_fail_threshold = 1200;
    plan.Plan(
        {
            { &v, 1088, 0, 1 }
    },
        {}, RuntimeMemoryPlan::GrowthPolicy::kGeometric);
    EXPECT_EQ(plan.Bytes(), 1088u);
    EXPECT_EQ(plan.Capacity(), 1088u);
    ASSERT_NE(v.data, nullptr);
    EXPECT_EQ(g_attempts, (std::vector<size_t>{ 1280, 1088 }));

    // Both geometric target (AlignUp(1088 + 272) = 1408) and exact fallback (1216) fail:
    // old arena is freed, view cleared, and state reset.
    g_attempts.clear();
    g_fail_threshold = 1200;
    EXPECT_ANY_THROW(plan.Plan(
        {
            { &v, 1216, 0, 1 }
    },
        {}, RuntimeMemoryPlan::GrowthPolicy::kGeometric));
    EXPECT_EQ(g_attempts, (std::vector<size_t>{ 1408, 1216 }));
    EXPECT_EQ(plan.Data(), nullptr);
    EXPECT_EQ(plan.Capacity(), 0u);
    EXPECT_EQ(plan.Bytes(), 0u);
    EXPECT_EQ(v.data, nullptr);

    // Subsequent valid allocation recovers cleanly.
    g_attempts.clear();
    g_fail_threshold = SIZE_MAX;
    plan.Plan(
        {
            { &v, 1216, 0, 1 }
    },
        {}, RuntimeMemoryPlan::GrowthPolicy::kGeometric);
    EXPECT_EQ(plan.Bytes(), 1216u);
    EXPECT_EQ(plan.Capacity(), 1216u);
    ASSERT_NE(v.data, nullptr);
    EXPECT_EQ(g_attempts, (std::vector<size_t>{ 1216 }));
}

TEST(RuntimeMemoryPlan, GeometricGrowthKeepsFirstExactThenGrowsByQuarter) {
    DLTensor          v{};
    RuntimeMemoryPlan plan;
    // First allocation is exact.
    plan.Plan(
        {
            { &v, 1024, 0, 1 }
    },
        {}, RuntimeMemoryPlan::GrowthPolicy::kGeometric);
    EXPECT_EQ(plan.Bytes(), 1024u);
    EXPECT_EQ(plan.Capacity(), 1024u);

    // Second growth adds 1.25x headroom (1024 -> 1280).
    plan.Plan(
        {
            { &v, 1088, 0, 1 }
    },
        {}, RuntimeMemoryPlan::GrowthPolicy::kGeometric);
    EXPECT_EQ(plan.Bytes(), 1088u);
    EXPECT_EQ(plan.Capacity(), 1280u);
    const void * grown_base = plan.Data();

    // Third modest growth fits within headroom without reallocating.
    plan.Plan(
        {
            { &v, 1280, 0, 1 }
    },
        {}, RuntimeMemoryPlan::GrowthPolicy::kGeometric);
    EXPECT_EQ(plan.Bytes(), 1280u);
    EXPECT_EQ(plan.Capacity(), 1280u);
    EXPECT_EQ(plan.Data(), grown_base);
}

TEST(RuntimeMemoryPlan, MixesSingleEpochOwnersAndWorkspacesAndValidatesTopology) {
    // Owner 0 has single-epoch lifetime [0, 1); owner 1 has [0, 3); workspace has [1, 2).
    const std::vector<RuntimeMemoryPlan::Lifetime> owners{
        { 0, 1 },
        { 0, 3 },
    };
    const std::vector<RuntimeMemoryPlan::Lifetime> workspaces{
        { 1, 2 },
    };
    const auto topo = RuntimeMemoryPlan::Analyze(owners, workspaces);
    EXPECT_EQ(topo.OwnerCount(), 2u);
    EXPECT_EQ(topo.WorkspaceCount(), 1u);
    EXPECT_EQ(topo.SlotCount(), 3u);

    const std::vector<size_t> sizes{ 64, 128, 64 };
    const auto                placement = RuntimeMemoryPlan::BuildFromTopology(topo, sizes);
    // Owner 0 [0,1) and workspace [1,2) are disjoint and share offset alongside owner 1 [0,3).
    EXPECT_EQ(placement.Bytes(), 192u);
    EXPECT_EQ(placement.Offset(0), placement.Offset(2));
    EXPECT_NE(placement.Offset(0), placement.Offset(1));

    DLTensor          o0{}, o1{};
    RuntimeMemoryPlan plan;
    plan.ApplyFromTopology(topo, { &o0, &o1 }, sizes, placement);
    EXPECT_NE(o0.data, nullptr);
    EXPECT_NE(o1.data, nullptr);
    EXPECT_NE(o0.data, o1.data);

    // Applying a placement built for another topology with identical sizes must fail before mutating.
    const auto other_topo = RuntimeMemoryPlan::Analyze(
        {
            { 0, 2 },
            { 0, 3 }
    },
        { { 1, 2 } });
    void * saved_o0 = o0.data;
    EXPECT_ANY_THROW(plan.ApplyFromTopology(other_topo, { &o0, &o1 }, sizes, placement));
    EXPECT_ANY_THROW(plan.ApplyFromTopology(topo, { &o0 }, sizes, placement));
    EXPECT_EQ(o0.data, saved_o0);
}

TEST(RuntimeMemoryPlan, HandlesSparseEndpointsAndUniversalPartition) {
    // Sparse timestamps must not allocate giant time arrays.
    const auto sparse_topo = RuntimeMemoryPlan::Analyze({
        { 1000000, 2000000 },
        { 2000000, 3000000 }
    });
    const auto sparse_plan = RuntimeMemoryPlan::BuildFromTopology(sparse_topo, { 128, 128 });
    EXPECT_EQ(sparse_plan.Bytes(), 128u);

    // 2000 mutually overlapping items hit the linear-time Universal-Conflict fast path.
    std::vector<RuntimeMemoryPlan::Lifetime> universal(2000, { 0, 2 });
    std::vector<size_t>                      u_sizes(2000, kAlign);
    const auto                               u_topo = RuntimeMemoryPlan::Analyze(universal);
    const auto                               u_plan = RuntimeMemoryPlan::BuildFromTopology(u_topo, u_sizes);
    EXPECT_EQ(u_plan.Bytes(), 2000 * kAlign);
}

TEST(RuntimeMemoryPlan, RandomIntervalStressSatisfiesPairwiseNonOverlapAndAlignment) {
    std::mt19937 rng(20261222);
    for (int trial = 0; trial < 40; ++trial) {
        const size_t                             num_epochs = 8 + (rng() % 25);
        const size_t                             num_owners = 6 + (rng() % 40);
        const size_t                             num_ws     = rng() % 15;
        std::vector<RuntimeMemoryPlan::Lifetime> owners, workspaces, all;
        std::vector<size_t>                      sizes;
        for (size_t i = 0; i < num_owners; ++i) {
            const size_t b = rng() % num_epochs;
            const size_t e = b + 1 + (rng() % (num_epochs - b));
            owners.push_back({ b, e });
            all.push_back({ b, e });
            sizes.push_back((rng() % 5 == 0) ? 0 : (1 + (rng() % 2048)));
        }
        for (size_t i = 0; i < num_ws; ++i) {
            const size_t t = rng() % num_epochs;
            workspaces.push_back({ t, t + 1 });
            all.push_back({ t, t + 1 });
            sizes.push_back((rng() % 3 == 0) ? 0 : (1 + (rng() % 1024)));
        }
        const auto topo = RuntimeMemoryPlan::Analyze(owners, workspaces);
        for (bool extended : { false, true }) {
            const auto placement = RuntimeMemoryPlan::BuildFromTopology(topo, sizes, { extended });
            VerifyPairwiseNonOverlap(all, sizes, placement);
            // Determinism check: repeated Build produces identical offsets and peak.
            const auto repeat = RuntimeMemoryPlan::BuildFromTopology(topo, sizes, { extended });
            EXPECT_EQ(repeat.Bytes(), placement.Bytes());
            for (size_t i = 0; i < all.size(); ++i) {
                EXPECT_EQ(repeat.Offset(i), placement.Offset(i));
            }
        }
    }
}

}  // namespace spacemit::operator_impl
