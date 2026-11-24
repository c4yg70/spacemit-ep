// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_ext.h"
#include "spine_arch_info.h"
#include "spine_kernel_artifacts.h"
#include <array>
#include <gtest/gtest.h>
#include <stdexcept>

namespace {
using namespace cinn::backends;

TEST(ConvTransposeArtifacts, AllFloatingDataKernelsHaveRealVectorTargets) {
    constexpr int geometry[][4] = {
        { 2, 2, 2, 2 },
        { 3, 3, 3, 3 },
        { 4, 4, 4, 4 },
        { 8, 8, 8, 8 },
        { 1, 4, 1, 1 },
        { 1, 8, 1, 8 }
    };
    for (int bytes : { 32, 128 }) {
        SpineArchInfoDef arch{};
        arch.fields.vector_info              = bytes;
        arch.fields.core_ext_info.fields.rvv = 1;
        for (uint32_t caps : { 0U, kSpeKernelRvv }) {
            const SpeKernelTarget target{ arch.value, caps };
            const auto            expected = caps ? SpeKernelArch::kRvv : SpeKernelArch::kScalar;
            for (const char * type : { "float", "_spe_fp16_" }) {
                const int dt    = SpeKernelDTypeId(type);
                auto      check = [&](SpeKernelNs ns) {
                    EXPECT_EQ(ns.scope, SpeKernelScope::kSpeKernelExt);
                    EXPECT_EQ(ns.arch, expected);
                };
                for (const auto & g : geometry) {
                    EXPECT_TRUE(IsSpeCol2im2dNcSpecialized(dt, SpeKernelDTypeId("float"), g[0], g[1], g[2], g[3]));
                    check(SelectSpeCol2im2dNcNs(target, dt, SpeKernelDTypeId("float"), g[0], g[1], g[2], g[3]));
                }
                check(SelectSpeCol2im2dNcCommonNs(target, dt, SpeKernelDTypeId("float")));
                check(SelectSpeConv2dTransposeMmt4dPackWeightNs(target, dt, 32, 8, false));
                check(SelectSpeConv2dTransposeMmt4dPackWeightNs(target, dt, 32, 8, true));
                check(SelectSpeConv2dTransposeMmt4dPackWeightNs(target, dt, 16, 8, true));
                check(SelectSpeConv2dTransposeFinalizeNs(target, dt));
            }
        }
    }
}

TEST(ConvTransposeArtifacts, IntegerAccumulationSelectsOnlyRetainedTuples) {
    const int        i8 = SpeKernelDTypeId("int8_t"), i32 = SpeKernelDTypeId("int32_t");
    SpineArchInfoDef arch{};
    arch.fields.vector_info              = 128;
    arch.fields.core_ext_info.fields.rvv = 1;
    arch.fields.core_ext_info.fields.ime = 2;
    for (uint32_t caps : { 0U, kSpeKernelRvv, kSpeKernelRvv | kSpeKernelIme2 }) {
        const SpeKernelTarget target{ arch.value, caps };
        const auto            expected      = caps & kSpeKernelRvv ? SpeKernelArch::kRvv : SpeKernelArch::kScalar;
        const int             geometry[][4] = {
            { 2, 2, 2, 2 },
            { 3, 3, 3, 3 },
            { 4, 4, 4, 4 },
            { 8, 8, 8, 8 },
            { 1, 4, 1, 1 },
            { 1, 8, 1, 8 }
        };
        for (const auto & g : geometry) {
            EXPECT_TRUE(IsSpeCol2im2dNcSpecialized(i32, i32, g[0], g[1], g[2], g[3]));
            const auto ns = SelectSpeCol2im2dNcNs(target, i32, i32, g[0], g[1], g[2], g[3]);
            EXPECT_EQ(ns.arch, expected);
            EXPECT_EQ(ns.scope, SpeKernelScope::kSpeKernelExt);
        }
        EXPECT_EQ(SelectSpeCol2im2dNcCommonNs(target, i32, i32).arch, expected);
        EXPECT_EQ(SelectSpeConv2dTransposeFinalizeQuantizeNs(target).arch, expected);
        EXPECT_EQ(SelectSpeConv2dTransposeMmt4dPackWeightNs(target, i8, 32, 16, false).arch, expected);
        const auto matrix = SelectSpeMmt4dQuantizeNs(target, i8, i8, i32, 16, 32, 16, EPILOGUE_TYPE_NONE);
        EXPECT_EQ(matrix.scope, SpeKernelScope::kSpeKernel);
        EXPECT_EQ(matrix.arch, caps & kSpeKernelIme2 ? SpeKernelArch::kIme2 : SpeKernelArch::kScalar);
    }
    EXPECT_THROW(SelectSpeCol2im2dNcNs(0, i32, i32, 3, 3, 1, 1), std::invalid_argument);
    EXPECT_THROW(SelectSpeConv2dTransposeMmt4dPackWeightNs(0, i8, 32, 16, true), std::invalid_argument);
    EXPECT_THROW(SelectSpeConv2dTransposeMmt4dPackWeightNs(0, i8, 32, 8, false), std::invalid_argument);
    EXPECT_THROW(SelectSpeMmt4dQuantizeNs(0, i8, i8, i32, 32, 32, 16, EPILOGUE_TYPE_NONE), std::invalid_argument);
    EXPECT_THROW(SelectSpeMmt4dQuantizeNs(0, i8, i8, i8, 16, 32, 16, EPILOGUE_TYPE_NONE), std::invalid_argument);
}

TEST(ConvTransposeArtifacts, Col2imSelectsExactlyFourInputOutputPairs) {
    const int        f16 = SpeKernelDTypeId("_spe_fp16_"), f32 = SpeKernelDTypeId("float");
    const int        i8 = SpeKernelDTypeId("int8_t"), i32 = SpeKernelDTypeId("int32_t");
    SpineArchInfoDef arch{};
    arch.fields.vector_info              = 128;
    arch.fields.core_ext_info.fields.rvv = 1;
    for (uint32_t caps : { 0U, kSpeKernelRvv }) {
        const SpeKernelTarget target{ arch.value, caps };
        for (int in : { f16, f32, i8, i32, -1 }) {
            for (int out : { f16, f32, i8, i32, -1 }) {
                const bool supported =
                    (in == f16 && (out == f16 || out == f32)) || (in == f32 && out == f32) || (in == i32 && out == i32);
                EXPECT_EQ(IsSpeCol2im2dNcSpecialized(in, out, 2, 2, 2, 2), supported);
                if (supported) {
                    const auto expected = caps ? SpeKernelArch::kRvv : SpeKernelArch::kScalar;
                    EXPECT_EQ(SelectSpeCol2im2dNcNs(target, in, out, 2, 2, 2, 2).arch, expected);
                    EXPECT_EQ(SelectSpeCol2im2dNcCommonNs(target, in, out).arch, expected);
                } else {
                    EXPECT_THROW(SelectSpeCol2im2dNcNs(target, in, out, 2, 2, 2, 2), std::invalid_argument);
                    EXPECT_THROW(SelectSpeCol2im2dNcCommonNs(target, in, out), std::invalid_argument);
                }
            }
        }
    }
}

TEST(ConvTransposeArtifacts, MissingInstancesFailBeforeEmittingAnUndefinedSymbol) {
    const int f = SpeKernelDTypeId("float"), i = SpeKernelDTypeId("int8_t");
    EXPECT_FALSE(IsSpeCol2im2dNcSpecialized(f, f, 3, 3, 1, 1));
    EXPECT_FALSE(IsSpeCol2im2dNcSpecialized(i, i, 2, 2, 2, 2));
    EXPECT_THROW(SelectSpeCol2im2dNcNs(0, f, f, 3, 3, 1, 1), std::invalid_argument);
    EXPECT_THROW(SelectSpeCol2im2dNcCommonNs(0, i, i), std::invalid_argument);
    EXPECT_THROW(SelectSpeConv2dTransposeMmt4dPackWeightNs(0, f, 16, 8, false), std::invalid_argument);
}
}  // namespace
