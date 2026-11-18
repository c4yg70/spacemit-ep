// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

#include "spe_kernel_cxx.h"
#include "spe_kernel_cxx_helper.h"
#include "spine_arch_info.h"
#include "spine_kernel_artifacts.h"
#if defined(SPINE_KERNEL_PUBLIC_IM2COL_PACK_TEST_RVV)
#include <riscv_vector.h>
#endif

namespace {
namespace sk = mlir::speir::spekernel;
using namespace cinn::backends;

void CheckWindows(const sk::spe_im2col_pack_2d_function_def & pack,
                  int64_t                                     pixel_pitch,
                  int64_t                                     out_w,
                  int64_t                                     start,
                  int64_t                                     count) {
    SCOPED_TRACE(::testing::Message() << "pixel_pitch=" << pixel_pitch << " out_w=" << out_w << " start=" << start
                                      << " count=" << count);
    constexpr int64_t            mb = 8, kb = 8, kh = 3, kw = 4, in_offset = 11, out_offset = 7;
    constexpr int8_t             pad = -17, guard = 109;
    const int64_t                out_h = (start + count + out_w - 1) / out_w;
    const std::array<int64_t, 2> in_shape{ 2 * out_h + 1, 2 * out_w + 2 }, out_shape{ out_h, out_w };
    const std::array<int64_t, 2> in_stride{ in_shape[1] * pixel_pitch + 13, pixel_pitch };
    const int64_t                row_kc = (kw * pixel_pitch + kb - 1) / kb, mc = (count + mb - 1) / mb;
    // The ABI advances kernel rows by row_kc*out_stride[1]; KC panels
    // within one kernel row stay tightly packed, as in the scalar reference.
    const std::array<int64_t, 2> out_stride{ kh * row_kc * 77 + 19, 77 };
    std::vector<int8_t>          input(in_offset + in_shape[0] * in_stride[0] + 23, guard);
    for (int64_t h = 0; h < in_shape[0]; ++h) {
        for (int64_t w = 0; w < in_shape[1]; ++w) {
            for (int64_t c = 0; c < pixel_pitch; ++c) {
                input[in_offset + h * in_stride[0] + w * pixel_pitch + c] =
                    c == 3 ? pad : static_cast<int8_t>((h * 53 + w * 29 + c * 11) % 127 - 63);
            }
        }
    }
    const auto          original = input;
    std::vector<int8_t> expected(out_offset + mc * out_stride[0] + 29, guard), actual = expected, scalar = expected;
    // Independent NHWC-window oracle. Padding belongs to each kernel-row
    // K tail and every unused M lane, even with a nonzero input zero point.
    for (int64_t m = 0; m < mc * mb; ++m) {
        const int64_t pos = start + m;
        for (int64_t h = 0; h < kh; ++h) {
            for (int64_t k = 0; k < row_kc * kb; ++k) {
                const int64_t dst = out_offset + m / mb * out_stride[0] + h * row_kc * out_stride[1] +
                                    k / kb * mb * kb + m % mb * kb + k % kb;
                expected[dst] = m < count && k < kw * pixel_pitch ?
                                    input[in_offset + (2 * (pos / out_w) + h) * in_stride[0] +
                                          2 * (pos % out_w) * pixel_pitch + k] :
                                    pad;
            }
        }
    }
    int8_t padding_value = pad;
    sk::scalar::spe_im2col_pack_2d<1, 1, 8, 8, 3, 4, 2, 2, 1, 1>(input.data(), in_offset, in_stride, scalar.data(),
                                                                 out_offset, out_stride, in_shape.data(),
                                                                 out_shape.data(), start, count, &padding_value);
    pack(input.data(), in_offset, in_stride, actual.data(), out_offset, out_stride, in_shape.data(), out_shape.data(),
         start, count, &padding_value);
    EXPECT_EQ(expected, scalar);
    EXPECT_EQ(scalar, actual);
    EXPECT_EQ(original, input);
}

void CheckRanges(const sk::spe_im2col_pack_2d_function_def & pack) {
    CheckWindows(pack, 4, 17, 2, 19);  // Full C4 vectors, row-crossing MB, final M tail.
    CheckWindows(pack, 4, 3, 1, 10);   // One MB crosses several output rows.
    CheckWindows(pack, 5, 5, 3, 11);   // Non-C4 pitch and a K tail in every kernel row.
    CheckWindows(pack, 4, 3, 2, 0);    // Empty range leaves every guard untouched.
}

TEST(SpeIm2colPackTest, ScalarMatchesPitchedWindowsAndLeavesGuardsUntouched) {
    CheckRanges(&sk::scalar::spe_im2col_pack_2d<1, 1, 8, 8, 3, 4, 2, 2, 1, 1>);
}

TEST(SpeIm2colPackTest, ArtifactSelectionUsesRvvAcrossVectorLengthsAndPreservesIme2) {
    for (const uint8_t vector_bytes : { 16, 32, 64, 128 }) {
        SpineArchInfoDef info{};
        info.fields.vector_info              = vector_bytes;
        info.fields.core_ext_info.fields.rvv = 1;
        info.fields.core_ext_info.fields.ime = 3;
        const auto selected = SelectSpeIm2colPack2dNs({ info.value, kSpeKernelRvv }, 1, 8, 8, 3, 4, 2, 2, 1, 1);
        EXPECT_EQ(selected.scope, SpeKernelScope::kSpeKernel);
        EXPECT_EQ(selected.arch, SpeKernelArch::kRvv);
        EXPECT_EQ(SelectSpeIm2colPack2dNs({ info.value, 0 }, 1, 8, 8, 3, 4, 2, 2, 1, 1).arch, SpeKernelArch::kScalar);
        EXPECT_EQ(SelectSpeIm2colPack2dNs({ info.value, kSpeKernelRvv }, 1, 8, 8, 6, 6, 2, 2, 1, 1).arch,
                  SpeKernelArch::kScalar);
        const auto wide = SelectSpeIm2colPack2dNs({ info.value, kSpeKernelIme2 }, 1, 16, 16, 3, 4, 2, 2, 1, 1);
        EXPECT_EQ(wide.arch, vector_bytes == 128 ? SpeKernelArch::kIme2 : SpeKernelArch::kScalar);
    }
}

#if defined(SPINE_KERNEL_PUBLIC_IM2COL_PACK_TEST_RVV)
TEST(SpeIm2colPackTest, PublicGetterSelectsRvvAndMatchesScalarWindows) {
    SpineArchInfoDef info{};
    info.fields.vector_info              = __riscv_vlenb();
    info.fields.core_ext_info.fields.rvv = 1;
    auto pack = sk::get_spe_im2col_pack_2d_function(info.value, 1, 1, 8, 8, { 3, 4 }, { 2, 2 }, { 1, 1 });
    ASSERT_TRUE(pack);
    using Fn              = decltype(&sk::rvv::spe_im2col_pack_2d<1, 1, 8, 8, 3, 4, 2, 2, 1, 1>);
    const auto * selected = pack.target<Fn>();
    ASSERT_NE(selected, nullptr);
    const Fn expected = &sk::rvv::spe_im2col_pack_2d<1, 1, 8, 8, 3, 4, 2, 2, 1, 1>;
    ASSERT_EQ(*selected, expected);
    CheckRanges(pack);
}
#endif
}  // namespace
