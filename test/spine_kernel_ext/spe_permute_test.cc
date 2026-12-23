// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx.h"
#include "spe_kernel_cxx_helper.h"
#include "spert_arch_info.h"

namespace {

namespace sk = mlir::speir::spekernel;

std::vector<std::pair<const char *, sk::spe_permute_function_def>> ActiveKernels() {
    std::vector<std::pair<const char *, sk::spe_permute_function_def>> kernels{
        { "scalar", &sk::scalar::spe_permute<8> },
    };
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
    kernels.emplace_back("rvv", &sk::rvv::spe_permute<8>);
#endif
    return kernels;
}

TEST(SpePermute8Test, ContiguousAndPitchedMatricesPreserveExact64BitPatterns) {
    constexpr uint64_t kSentinel = 0xfeedfacecafebeefULL;
    for (int64_t m : { 0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 33 }) {
        for (int64_t n : { 0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 33 }) {
            for (int64_t in_pad : { 0, 3 }) {
                for (int64_t out_pad : { 0, 2 }) {
                    const int64_t in_pitch  = (n + in_pad) * 8;
                    const int64_t out_pitch = (m + out_pad) * 8;
                    const int64_t in_off    = 1;
                    const int64_t out_off   = 1;

                    std::vector<uint64_t> input(static_cast<size_t>(in_off + m * (n + in_pad) + 1), kSentinel);
                    for (int64_t i = 0; i < m; ++i) {
                        for (int64_t j = 0; j < n; ++j) {
                            input[static_cast<size_t>(in_off + i * (n + in_pad) + j)] =
                                (static_cast<uint64_t>(i + 1) << 40) ^ (static_cast<uint64_t>(j + 1) << 16) ^
                                0x80000000000000a5ULL;
                        }
                    }

                    for (const auto & [tag, fn] : ActiveKernels()) {
                        std::vector<uint64_t> output(static_cast<size_t>(out_off + n * (m + out_pad) + 1), kSentinel);
                        fn(input.data(), in_off * 8, std::array<int64_t, 2>{ in_pitch, 8 }, output.data(), out_off * 8,
                           std::array<int64_t, 2>{ out_pitch, 8 }, std::array<int64_t, 2>{ m, n }, nullptr);

                        EXPECT_EQ(output.front(), kSentinel) << tag << " m=" << m << " n=" << n;
                        EXPECT_EQ(output.back(), kSentinel) << tag << " m=" << m << " n=" << n;
                        for (int64_t j = 0; j < n; ++j) {
                            for (int64_t i = 0; i < m; ++i) {
                                const uint64_t expected = input[static_cast<size_t>(in_off + i * (n + in_pad) + j)];
                                const uint64_t actual   = output[static_cast<size_t>(out_off + j * (m + out_pad) + i)];
                                EXPECT_EQ(actual, expected)
                                    << tag << " m=" << m << " n=" << n << " i=" << i << " j=" << j;
                            }
                            for (int64_t p = 0; p < out_pad; ++p) {
                                EXPECT_EQ(output[static_cast<size_t>(out_off + j * (m + out_pad) + m + p)], kSentinel)
                                    << tag;
                            }
                        }
                    }
                }
            }
        }
    }
}

TEST(SpePermute8Test, PublicFactoryAndArtifactSelectorResolveEightBytePermute) {
    SpineArchInfoDef rvv{};
    rvv.fields.vector_info              = 128;
    rvv.fields.core_ext_info.fields.rvv = 1;
    EXPECT_NE(sk::get_spe_permute_function(0, 8), nullptr);
    EXPECT_NE(sk::get_spe_permute_function(rvv.value, 8), nullptr);

    const auto rvv_ns = cinn::backends::SelectSpePermuteNs(rvv.value, 8);
    EXPECT_EQ(rvv_ns.scope, cinn::backends::SpeKernelScope::kSpeKernel);
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
    EXPECT_EQ(rvv_ns.arch, cinn::backends::SpeKernelArch::kRvv);
#else
    EXPECT_EQ(rvv_ns.arch, cinn::backends::SpeKernelArch::kScalar);
#endif
    const auto scalar_ns = cinn::backends::SelectSpePermuteNs(0, 8);
    EXPECT_EQ(scalar_ns.scope, cinn::backends::SpeKernelScope::kSpeKernel);
    EXPECT_EQ(scalar_ns.arch, cinn::backends::SpeKernelArch::kScalar);
}

}  // namespace
