// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/cinn/common/target.h"
#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/cinn/hlir/framework/tile_compiler.h"

#include <gtest/gtest.h>

namespace cinn::common {
namespace {
#if defined(__x86_64__)
struct BackendCase {
    const char * name;
    Target (*make_named_target)();
    SpineCoreArchID arch;
    int64_t         vlen_bits;
    bool            ime2;
    int64_t         tcm_bytes;
};

class TileCompilerNamedTarget : public ::testing::TestWithParam<BackendCase> {};

// Named backends initialize their own worker/TCM resources. Run this metadata
// matrix on the host, not by initializing foreign SoC backends on a real board.
TEST_P(TileCompilerNamedTarget, PreservesNamedBackendAndArchitectureCapabilities) {
    const auto test   = GetParam();
    const auto named  = test.make_named_target();
    const auto handle = spert::backend(test.name);
    ASSERT_TRUE(handle.valid());
    EXPECT_EQ(named.backend_handle().raw(), handle.raw());
    const auto selected = MakeSpacemiTTarget(handle, Target::OS::Windows);
    EXPECT_EQ(selected.backend_handle().raw(), handle.raw());
    EXPECT_EQ(named.os, Target::OS::Linux);
    EXPECT_EQ(selected.os, Target::OS::Windows);
    for (const auto & target : { named, selected }) {
        EXPECT_EQ(target.bits, Target::Bit::k64);
        const auto caps = hlir::framework::MakeTargetCapabilities(target);
        EXPECT_EQ(caps.arch_info.fields.core_arch_id, test.arch);
        EXPECT_TRUE(caps.HasRvv());
        EXPECT_TRUE(caps.HasIme1());
        EXPECT_EQ(caps.HasIme2(), test.ime2);
        EXPECT_EQ(caps.VlenBits(), test.vlen_bits);
        EXPECT_EQ(caps.PerCoreTcmBytes(), test.tcm_bytes);
    }
}

INSTANTIATE_TEST_SUITE_P(BackendProfiles,
                         TileCompilerNamedTarget,
                         ::testing::Values(BackendCase{ "spacemit-k1", []() -> Target { return SpacemiTK1Target{}; },
                                                        SpineCoreArchID::CoreArchA60, 256, false, 128 * 1024 },
                                           BackendCase{ "spacemit-k3", []() -> Target { return SpacemiTK3Target{}; },
                                                        SpineCoreArchID::CoreArchA100, 1024, true, 384 * 1024 },
                                           BackendCase{ "spacemit-k3-x100",
                                                        []() -> Target { return SpacemiTK3X100Target{}; },
                                                        SpineCoreArchID::CoreArchX100, 256, false, 384 * 1024 }),
                         [](const ::testing::TestParamInfo<BackendCase> & info) {
                             return info.param.arch == SpineCoreArchID::CoreArchA60  ? "K1" :
                                    info.param.arch == SpineCoreArchID::CoreArchX100 ? "K3X100" :
                                                                                       "K3";
                         });
#endif

TEST(TileCompilerTarget, KeepsTheSuppliedRuntimeInstanceIncludingGenericSimulation) {
    // Separate host processes can select each simulated SoC through the
    // existing SPERT_BACKEND switch. The selector must retain that generic
    // instance instead of initializing a named real-board backend from its ID.
    const auto handle = spert::default_backend();
    ASSERT_TRUE(handle.valid());
    const auto target = MakeSpacemiTTarget(handle);
    EXPECT_EQ(target.backend_handle().raw(), handle.raw());
    EXPECT_EQ(MakeSpacemiTTarget().backend_handle().raw(), handle.raw());
    EXPECT_EQ(hlir::framework::TileCompilerOption{}.target.backend_handle().raw(), handle.raw());
    const auto info = spert::backend_info(handle);
    const auto caps = hlir::framework::MakeTargetCapabilities(target);
    EXPECT_EQ(static_cast<int64_t>(caps.arch_info.fields.core_arch_id), info.core_arch_id);
    EXPECT_EQ(caps.VlenBytes(), info.vlen);
    EXPECT_EQ(caps.PerCoreTcmBytes(), info.shared_mem_size);
}

TEST(TileCompilerTarget, RejectsMissingBackendInsteadOfAssumingK3) {
    EXPECT_ANY_THROW(MakeSpacemiTTarget(spert::BackendHandle{}));
}
}  // namespace
}  // namespace cinn::common
