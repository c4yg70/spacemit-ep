// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"
#include "spert_arch_info.h"

#include <algorithm>
#include <array>
#include <gtest/gtest.h>
#include <stdexcept>

namespace {

// Cross several vector lengths and leave a tail for 1/2/4/8-byte elements.
constexpr int64_t kCount  = 2049;
constexpr size_t  kGuard  = alignof(uint64_t);
constexpr uint8_t kPoison = 0xd3;
using WhereKernel         = void (*)(const uint8_t *, const void *, const void *, void *, int64_t, bool, bool, bool);

template <size_t ElementBytes> struct WhereBuffers {
    WhereBuffers() {
        constexpr std::array<uint8_t, 5> masks{ 0, 1, 255, 0, 2 };
        for (int64_t i = 0; i < kCount; ++i) {
            condition[i] = masks[i % masks.size()];
        }
        for (size_t byte = 0; byte < x.size(); ++byte) {
            x[byte] = static_cast<uint8_t>(byte * 7 + byte / 5);
            y[byte] = static_cast<uint8_t>(byte * 11 + byte / 7 + 1);
        }
    }

    auto Expected(bool condition_broadcast, bool x_broadcast, bool y_broadcast) const {
        std::array<uint8_t, kCount * ElementBytes> expected;
        for (int64_t i = 0; i < kCount; ++i) {
            const bool   select_x  = condition[condition_broadcast ? 0 : i] != 0;
            const auto & source    = select_x ? x : y;
            const auto   broadcast = select_x ? x_broadcast : y_broadcast;
            std::copy_n(source.data() + (broadcast ? 0 : i) * ElementBytes, ElementBytes,
                        expected.data() + i * ElementBytes);
        }
        return expected;
    }

    std::array<uint8_t, kCount> condition;
    alignas(uint64_t) std::array<uint8_t, kCount * ElementBytes> x;
    alignas(uint64_t) std::array<uint8_t, kCount * ElementBytes> y;
};

template <size_t ElementBytes> void CheckBroadcastAndTail(WhereKernel kernel) {
    WhereBuffers<ElementBytes>                                                inputs;
    alignas(uint64_t) std::array<uint8_t, kCount * ElementBytes + 2 * kGuard> output;
    for (const bool condition_broadcast : { false, true }) {
        for (const bool x_broadcast : { false, true }) {
            for (const bool y_broadcast : { false, true }) {
                for (const uint8_t first_mask : { 0, 255 }) {
                    SCOPED_TRACE(::testing::Message()
                                 << ElementBytes << " bytes, broadcast " << condition_broadcast << x_broadcast
                                 << y_broadcast << ", first mask " << int(first_mask));
                    inputs.condition[0] = first_mask;
                    output.fill(kPoison);
                    const auto expected = inputs.Expected(condition_broadcast, x_broadcast, y_broadcast);
                    kernel(inputs.condition.data(), inputs.x.data(), inputs.y.data(), output.data() + kGuard, kCount,
                           condition_broadcast, x_broadcast, y_broadcast);
                    EXPECT_TRUE(std::equal(expected.begin(), expected.end(), output.begin() + kGuard));
                    EXPECT_TRUE(std::all_of(output.begin(), output.begin() + kGuard,
                                            [](uint8_t value) { return value == kPoison; }));
                    EXPECT_TRUE(std::all_of(output.end() - kGuard, output.end(),
                                            [](uint8_t value) { return value == kPoison; }));
                }
            }
        }
    }
}

template <size_t ElementBytes> void CheckExactAlias(WhereKernel kernel) {
    for (const bool alias_x : { false, true }) {
        WhereBuffers<ElementBytes> inputs;
        const auto                 expected = inputs.Expected(false, false, false);
        auto &                     output   = alias_x ? inputs.x : inputs.y;
        kernel(inputs.condition.data(), inputs.x.data(), inputs.y.data(), output.data(), kCount, false, false, false);
        EXPECT_EQ(expected, output);
    }
    if constexpr (ElementBytes == 1) {
        WhereBuffers<ElementBytes> inputs;
        const auto                 expected = inputs.Expected(false, false, false);
        kernel(inputs.condition.data(), inputs.x.data(), inputs.y.data(), inputs.condition.data(), kCount, false, false,
               false);
        EXPECT_EQ(expected, inputs.condition);
    }
}

namespace scalar = mlir::speir::spekernel_ext::scalar;

TEST(SpeWhere1dScalar, BroadcastAndTailPreserveSelectedBytes) {
    CheckBroadcastAndTail<1>(scalar::spe_where_1d<1>);
    CheckBroadcastAndTail<2>(scalar::spe_where_1d<2>);
    CheckBroadcastAndTail<4>(scalar::spe_where_1d<4>);
    CheckBroadcastAndTail<8>(scalar::spe_where_1d<8>);
}

TEST(SpeWhere1dScalar, PreservesExactlyAliasedInput) {
    CheckExactAlias<1>(scalar::spe_where_1d<1>);
    CheckExactAlias<2>(scalar::spe_where_1d<2>);
    CheckExactAlias<4>(scalar::spe_where_1d<4>);
    CheckExactAlias<8>(scalar::spe_where_1d<8>);
}

TEST(SpeWhere1dScalar, NonPositiveCountTouchesNoBuffer) {
    scalar::spe_where_1d<8>(nullptr, nullptr, nullptr, nullptr, 0, true, true, false);
    scalar::spe_where_1d<8>(nullptr, nullptr, nullptr, nullptr, -1, false, false, false);
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
namespace rvv = mlir::speir::spekernel_ext::rvv;

TEST(SpeWhere1dRvv, BroadcastAndTailPreserveSelectedBytes) {
    CheckBroadcastAndTail<1>(rvv::spe_where_1d<1>);
    CheckBroadcastAndTail<2>(rvv::spe_where_1d<2>);
    CheckBroadcastAndTail<4>(rvv::spe_where_1d<4>);
    CheckBroadcastAndTail<8>(rvv::spe_where_1d<8>);
}

TEST(SpeWhere1dRvv, PreservesExactlyAliasedInput) {
    CheckExactAlias<1>(rvv::spe_where_1d<1>);
    CheckExactAlias<2>(rvv::spe_where_1d<2>);
    CheckExactAlias<4>(rvv::spe_where_1d<4>);
    CheckExactAlias<8>(rvv::spe_where_1d<8>);
}

TEST(SpeWhere1dRvv, NonPositiveCountTouchesNoBuffer) {
    rvv::spe_where_1d<8>(nullptr, nullptr, nullptr, nullptr, 0, true, true, false);
    rvv::spe_where_1d<8>(nullptr, nullptr, nullptr, nullptr, -1, false, false, false);
}
#endif

TEST(SpeWhere1dArtifacts, FollowsArchitectureAndPackageCapabilities) {
    using namespace cinn::backends;
    SpineArchInfoDef device{};
    device.fields.vector_info              = 32;
    device.fields.core_ext_info.fields.rvv = 1;
    for (const int width : { 1, 2, 4, 8 }) {
        EXPECT_EQ(SelectSpeWhere1dNs({ 0, kSpeKernelRvv }, width).arch, SpeKernelArch::kScalar);
        EXPECT_EQ(SelectSpeWhere1dNs({ device.value, 0 }, width).arch, SpeKernelArch::kScalar);
        const auto selected = SelectSpeWhere1dNs({ device.value, kSpeKernelRvv }, width);
        EXPECT_EQ(selected.arch, SpeKernelArch::kRvv);
        EXPECT_EQ(selected.scope, SpeKernelScope::kSpeKernelExt);
    }
    EXPECT_THROW(SelectSpeWhere1dNs({ 0, 0 }, 3), std::invalid_argument);
}

}  // namespace
