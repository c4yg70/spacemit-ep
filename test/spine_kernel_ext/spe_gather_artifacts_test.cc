// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spine_arch_info.h"
#include "spine_kernel_artifacts.h"
#include <gtest/gtest.h>
#include <stdexcept>

TEST(SpeGatherArtifactsTest, ExactEightInstancesFollowTargetPackageCapabilities) {
    using namespace cinn::backends;
    SpineArchInfoDef device{};
    device.fields.vector_info              = 32;
    device.fields.core_ext_info.fields.rvv = 1;
    device.fields.core_ext_info.fields.ime = 2;
    for (const auto target : {
             SpeKernelTarget{ 0,            0                              },
             SpeKernelTarget{ 0,            kSpeKernelRvv                  },
             SpeKernelTarget{ device.value, 0                              },
             SpeKernelTarget{ device.value, kSpeKernelRvv | kSpeKernelIme2 }
    }) {
        for (int width : { 1, 2, 4, 8 }) {
            for (const auto dtype : { SpeKernelDType::kInt32, SpeKernelDType::kInt64 }) {
                const auto selected = SelectSpeGatherNs(target, width, static_cast<int>(dtype));
                EXPECT_EQ(selected.scope, SpeKernelScope::kSpeKernelExt);
                const bool target_rvv = target.arch == device.value && (target.capabilities & kSpeKernelRvv);
                EXPECT_EQ(selected.arch, target_rvv ? SpeKernelArch::kRvv : SpeKernelArch::kScalar);
            }
        }
        EXPECT_THROW(SelectSpeGatherNs(target, 3, static_cast<int>(SpeKernelDType::kInt32)), std::invalid_argument);
        EXPECT_THROW(SelectSpeGatherNs(target, 4, static_cast<int>(SpeKernelDType::kFloat32)), std::invalid_argument);
    }
}
