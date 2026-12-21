// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Row-table grouped depthwise conv2d (channel_multiplier in {2, 4}), RVV
// specialization for FP32 and FP16.
//
// Design highlights:
// - Single input vector load per tap reused across all `mult` multipliers, and
//   single RVV segmented store (`vsseg2e` / `vsseg4e`) per output pixel.
// - Pre-deinterleaves `bias` once per channel strip into a small aligned stack
//   buffer so MAC loops hold zero bias registers live (zero register spills).
// - Checks `HasNonZero(pad)` once per channel strip to skip padding MACs when
//   pad is null or all zero.
// - Piecewise-constant `(k_lo, k_hi)` run loop computes multi-output blocks
//   across both interior and edge rows; hot interior geometries (`7x7 s2` with
//   even/odd tap split, `3x3 s1/s2`, `5x5 s1/s2`, `7x7 s1`) reuse both input
//   columns and weight vectors with bounded register pressure.

#include <riscv_vector.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include "spe_kernel_ext_utils.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {

struct GdwF32M1Ops {
    using Element                      = float;
    using InputVector                  = vfloat32m1_t;
    using Accumulator                  = vfloat32m1_t;
    static constexpr int kMaxOutputsM2 = 4;
    static constexpr int kMaxOutputsM4 = 4;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e32m1(count); }

    static Accumulator Zero(size_t vl) { return __riscv_vfmv_v_f_f32m1(0.0f, vl); }

    static InputVector LoadInput(const Element * p, size_t vl) { return __riscv_vle32_v_f32m1(p, vl); }

    static InputVector LoadWeight(const Element * p, size_t vl) { return __riscv_vle32_v_f32m1(p, vl); }

    static Accumulator LoadBias(const float * p, size_t vl) { return __riscv_vle32_v_f32m1(p, vl); }

    static bool HasNonZero(InputVector v, size_t vl) {
        return __riscv_vcpop_m_b32(__riscv_vmfne_vf_f32m1_b32(v, 0.0f, vl), vl) != 0;
    }

    static Accumulator Fma(Accumulator acc, InputVector in, InputVector w, size_t vl) {
        return __riscv_vfmacc_vv_f32m1(acc, in, w, vl);
    }

    static Accumulator Add(Accumulator a, Accumulator b, size_t vl) { return __riscv_vfadd_vv_f32m1(a, b, vl); }

    static Accumulator Clip(Accumulator v, float lo, float hi, size_t vl) {
        return __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(v, lo, vl), hi, vl);
    }

    static InputVector Narrow(Accumulator v, size_t) { return v; }

    static void StoreSeg2(Element * dst, InputVector v0, InputVector v1, size_t vl) {
        __riscv_vsseg2e32_v_f32m1x2(dst, __riscv_vcreate_v_f32m1x2(v0, v1), vl);
    }

    static void StoreSeg4(Element * dst, InputVector v0, InputVector v1, InputVector v2, InputVector v3, size_t vl) {
        __riscv_vsseg4e32_v_f32m1x4(dst, __riscv_vcreate_v_f32m1x4(v0, v1, v2, v3), vl);
    }
};

struct GdwF16Mf2M1Ops {
    using Element                      = _spe_fp16_;
    using InputVector                  = vfloat16mf2_t;
    using Accumulator                  = vfloat32m1_t;
    static constexpr int kMaxOutputsM2 = 4;
    static constexpr int kMaxOutputsM4 = 4;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e16mf2(count); }

    static Accumulator Zero(size_t vl) { return __riscv_vfmv_v_f_f32m1(0.0f, vl); }

    static InputVector LoadInput(const Element * p, size_t vl) { return __riscv_vle16_v_f16mf2(p, vl); }

    static InputVector LoadWeight(const Element * p, size_t vl) { return __riscv_vle16_v_f16mf2(p, vl); }

    static Accumulator LoadBias(const float * p, size_t vl) { return __riscv_vle32_v_f32m1(p, vl); }

    static bool HasNonZero(InputVector v, size_t vl) {
        return __riscv_vcpop_m_b32(__riscv_vmfne_vf_f16mf2_b32(v, static_cast<_spe_fp16_>(0.0f), vl), vl) != 0;
    }

    static Accumulator Fma(Accumulator acc, InputVector in, InputVector w, size_t vl) {
        return __riscv_vfwmacc_vv_f32m1(acc, in, w, vl);
    }

    static Accumulator Add(Accumulator a, Accumulator b, size_t vl) { return __riscv_vfadd_vv_f32m1(a, b, vl); }

    static Accumulator Clip(Accumulator v, float lo, float hi, size_t vl) {
        return __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(v, lo, vl), hi, vl);
    }

    static InputVector Narrow(Accumulator v, size_t vl) { return __riscv_vfncvt_f_f_w_f16mf2(v, vl); }

    static void StoreSeg2(Element * dst, InputVector v0, InputVector v1, size_t vl) {
        __riscv_vsseg2e16_v_f16mf2x2(dst, __riscv_vcreate_v_f16mf2x2(v0, v1), vl);
    }

    static void StoreSeg4(Element * dst, InputVector v0, InputVector v1, InputVector v2, InputVector v3, size_t vl) {
        __riscv_vsseg4e16_v_f16mf2x4(dst, __riscv_vcreate_v_f16mf2x4(v0, v1, v2, v3), vl);
    }
};

struct GdwF16M1M2Ops {
    using Element                      = _spe_fp16_;
    using InputVector                  = vfloat16m1_t;
    using Accumulator                  = vfloat32m2_t;
    static constexpr int kMaxOutputsM2 = 4;
    static constexpr int kMaxOutputsM4 = 2;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e16m1(count); }

    static Accumulator Zero(size_t vl) { return __riscv_vfmv_v_f_f32m2(0.0f, vl); }

    static InputVector LoadInput(const Element * p, size_t vl) { return __riscv_vle16_v_f16m1(p, vl); }

    static InputVector LoadWeight(const Element * p, size_t vl) { return __riscv_vle16_v_f16m1(p, vl); }

    static Accumulator LoadBias(const float * p, size_t vl) { return __riscv_vle32_v_f32m2(p, vl); }

    static bool HasNonZero(InputVector v, size_t vl) {
        return __riscv_vcpop_m_b16(__riscv_vmfne_vf_f16m1_b16(v, static_cast<_spe_fp16_>(0.0f), vl), vl) != 0;
    }

    static Accumulator Fma(Accumulator acc, InputVector in, InputVector w, size_t vl) {
        return __riscv_vfwmacc_vv_f32m2(acc, in, w, vl);
    }

    static Accumulator Add(Accumulator a, Accumulator b, size_t vl) { return __riscv_vfadd_vv_f32m2(a, b, vl); }

    static Accumulator Clip(Accumulator v, float lo, float hi, size_t vl) {
        return __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(v, lo, vl), hi, vl);
    }

    static InputVector Narrow(Accumulator v, size_t vl) { return __riscv_vfncvt_f_f_w_f16m1(v, vl); }

    static void StoreSeg2(Element * dst, InputVector v0, InputVector v1, size_t vl) {
        __riscv_vsseg2e16_v_f16m1x2(dst, __riscv_vcreate_v_f16m1x2(v0, v1), vl);
    }

    static void StoreSeg4(Element * dst, InputVector v0, InputVector v1, InputVector v2, InputVector v3, size_t vl) {
        __riscv_vsseg4e16_v_f16m1x4(dst, __riscv_vcreate_v_f16m1x4(v0, v1, v2, v3), vl);
    }
};

template <typename Ops, size_t nb>
inline void StorePixelM2(typename Ops::Element *   dst,
                         typename Ops::Accumulator a0,
                         typename Ops::Accumulator a1,
                         const float (*bias_buf)[nb],
                         bool   has_bias,
                         float  min_v,
                         float  max_v,
                         size_t vl) {
    if (has_bias) {
        a0 = Ops::Add(a0, Ops::LoadBias(bias_buf[0], vl), vl);
        a1 = Ops::Add(a1, Ops::LoadBias(bias_buf[1], vl), vl);
    }
    const auto v0 = Ops::Narrow(Ops::Clip(a0, min_v, max_v, vl), vl);
    const auto v1 = Ops::Narrow(Ops::Clip(a1, min_v, max_v, vl), vl);
    Ops::StoreSeg2(dst, v0, v1, vl);
}

template <typename Ops, size_t nb>
inline void StorePixelM4(typename Ops::Element *   dst,
                         typename Ops::Accumulator a0,
                         typename Ops::Accumulator a1,
                         typename Ops::Accumulator a2,
                         typename Ops::Accumulator a3,
                         const float (*bias_buf)[nb],
                         bool   has_bias,
                         float  min_v,
                         float  max_v,
                         size_t vl) {
    if (has_bias) {
        a0 = Ops::Add(a0, Ops::LoadBias(bias_buf[0], vl), vl);
        a1 = Ops::Add(a1, Ops::LoadBias(bias_buf[1], vl), vl);
        a2 = Ops::Add(a2, Ops::LoadBias(bias_buf[2], vl), vl);
        a3 = Ops::Add(a3, Ops::LoadBias(bias_buf[3], vl), vl);
    }
    const auto v0 = Ops::Narrow(Ops::Clip(a0, min_v, max_v, vl), vl);
    const auto v1 = Ops::Narrow(Ops::Clip(a1, min_v, max_v, vl), vl);
    const auto v2 = Ops::Narrow(Ops::Clip(a2, min_v, max_v, vl), vl);
    const auto v3 = Ops::Narrow(Ops::Clip(a3, min_v, max_v, vl), vl);
    Ops::StoreSeg4(dst, v0, v1, v2, v3, vl);
}

// Fast interior 4-output kernel for M=2, 7x7 stride 2 dilation 1 (FastVLM hot
// path). Splitting each tap row into even taps {0,2,4,6} and odd taps {1,3,5}
// loads every input column ONCE (13 loads instead of 28) and every weight
// vector ONCE (14 loads instead of 56) while staying <= 25 vector registers.
template <typename Ops, size_t nb>
inline void ConvInterior7x7S2M2O4(const typename Ops::Element * const * rows,
                                  const typename Ops::Element *         weights,
                                  typename Ops::Element *               out_col,
                                  int64_t                               row_start,
                                  int64_t                               w_begin,
                                  int64_t                               owi,
                                  int64_t                               iw_stride,
                                  int64_t                               channel,
                                  int64_t                               ow_stride,
                                  const float (*bias_buf)[nb],
                                  bool   has_bias,
                                  float  min_v,
                                  float  max_v,
                                  size_t vl) {
    constexpr int64_t kNb = static_cast<int64_t>(nb);
    auto              a00 = Ops::Zero(vl), a01 = Ops::Zero(vl);
    auto              a10 = Ops::Zero(vl), a11 = Ops::Zero(vl);
    auto              a20 = Ops::Zero(vl), a21 = Ops::Zero(vl);
    auto              a30 = Ops::Zero(vl), a31 = Ops::Zero(vl);
    const int64_t     col_off0 = (owi * 2 - w_begin) * iw_stride + channel;

#pragma GCC unroll 1
    for (int64_t khi = 0; khi < 7; ++khi) {
        const auto * row  = rows[row_start + khi] + col_off0;
        const auto * taps = weights + khi * 7 * 2 * kNb + channel;
        // Even taps {0, 2, 4, 6} -> 8 weight regs + 1 input reg + 16 acc = 25 regs.
        {
            const auto w00 = Ops::LoadWeight(taps + 0 * 2 * kNb, vl);
            const auto w01 = Ops::LoadWeight(taps + (0 * 2 + 1) * kNb, vl);
            const auto w20 = Ops::LoadWeight(taps + 2 * 2 * kNb, vl);
            const auto w21 = Ops::LoadWeight(taps + (2 * 2 + 1) * kNb, vl);
            const auto w40 = Ops::LoadWeight(taps + 4 * 2 * kNb, vl);
            const auto w41 = Ops::LoadWeight(taps + (4 * 2 + 1) * kNb, vl);
            const auto w60 = Ops::LoadWeight(taps + 6 * 2 * kNb, vl);
            const auto w61 = Ops::LoadWeight(taps + (6 * 2 + 1) * kNb, vl);

            auto in = Ops::LoadInput(row + 0 * iw_stride, vl);
            a00     = Ops::Fma(a00, in, w00, vl);
            a01     = Ops::Fma(a01, in, w01, vl);

            in  = Ops::LoadInput(row + 2 * iw_stride, vl);
            a00 = Ops::Fma(a00, in, w20, vl);
            a01 = Ops::Fma(a01, in, w21, vl);
            a10 = Ops::Fma(a10, in, w00, vl);
            a11 = Ops::Fma(a11, in, w01, vl);

            in  = Ops::LoadInput(row + 4 * iw_stride, vl);
            a00 = Ops::Fma(a00, in, w40, vl);
            a01 = Ops::Fma(a01, in, w41, vl);
            a10 = Ops::Fma(a10, in, w20, vl);
            a11 = Ops::Fma(a11, in, w21, vl);
            a20 = Ops::Fma(a20, in, w00, vl);
            a21 = Ops::Fma(a21, in, w01, vl);

            in  = Ops::LoadInput(row + 6 * iw_stride, vl);
            a00 = Ops::Fma(a00, in, w60, vl);
            a01 = Ops::Fma(a01, in, w61, vl);
            a10 = Ops::Fma(a10, in, w40, vl);
            a11 = Ops::Fma(a11, in, w41, vl);
            a20 = Ops::Fma(a20, in, w20, vl);
            a21 = Ops::Fma(a21, in, w21, vl);
            a30 = Ops::Fma(a30, in, w00, vl);
            a31 = Ops::Fma(a31, in, w01, vl);

            in  = Ops::LoadInput(row + 8 * iw_stride, vl);
            a10 = Ops::Fma(a10, in, w60, vl);
            a11 = Ops::Fma(a11, in, w61, vl);
            a20 = Ops::Fma(a20, in, w40, vl);
            a21 = Ops::Fma(a21, in, w41, vl);
            a30 = Ops::Fma(a30, in, w20, vl);
            a31 = Ops::Fma(a31, in, w21, vl);

            in  = Ops::LoadInput(row + 10 * iw_stride, vl);
            a20 = Ops::Fma(a20, in, w60, vl);
            a21 = Ops::Fma(a21, in, w61, vl);
            a30 = Ops::Fma(a30, in, w40, vl);
            a31 = Ops::Fma(a31, in, w41, vl);

            in  = Ops::LoadInput(row + 12 * iw_stride, vl);
            a30 = Ops::Fma(a30, in, w60, vl);
            a31 = Ops::Fma(a31, in, w61, vl);
        }
        // Odd taps {1, 3, 5} -> 6 weight regs + 1 input reg + 16 acc = 23 regs.
        {
            const auto w10 = Ops::LoadWeight(taps + 1 * 2 * kNb, vl);
            const auto w11 = Ops::LoadWeight(taps + (1 * 2 + 1) * kNb, vl);
            const auto w30 = Ops::LoadWeight(taps + 3 * 2 * kNb, vl);
            const auto w31 = Ops::LoadWeight(taps + (3 * 2 + 1) * kNb, vl);
            const auto w50 = Ops::LoadWeight(taps + 5 * 2 * kNb, vl);
            const auto w51 = Ops::LoadWeight(taps + (5 * 2 + 1) * kNb, vl);

            auto in = Ops::LoadInput(row + 1 * iw_stride, vl);
            a00     = Ops::Fma(a00, in, w10, vl);
            a01     = Ops::Fma(a01, in, w11, vl);

            in  = Ops::LoadInput(row + 3 * iw_stride, vl);
            a00 = Ops::Fma(a00, in, w30, vl);
            a01 = Ops::Fma(a01, in, w31, vl);
            a10 = Ops::Fma(a10, in, w10, vl);
            a11 = Ops::Fma(a11, in, w11, vl);

            in  = Ops::LoadInput(row + 5 * iw_stride, vl);
            a00 = Ops::Fma(a00, in, w50, vl);
            a01 = Ops::Fma(a01, in, w51, vl);
            a10 = Ops::Fma(a10, in, w30, vl);
            a11 = Ops::Fma(a11, in, w31, vl);
            a20 = Ops::Fma(a20, in, w10, vl);
            a21 = Ops::Fma(a21, in, w11, vl);

            in  = Ops::LoadInput(row + 7 * iw_stride, vl);
            a10 = Ops::Fma(a10, in, w50, vl);
            a11 = Ops::Fma(a11, in, w51, vl);
            a20 = Ops::Fma(a20, in, w30, vl);
            a21 = Ops::Fma(a21, in, w31, vl);
            a30 = Ops::Fma(a30, in, w10, vl);
            a31 = Ops::Fma(a31, in, w11, vl);

            in  = Ops::LoadInput(row + 9 * iw_stride, vl);
            a20 = Ops::Fma(a20, in, w50, vl);
            a21 = Ops::Fma(a21, in, w51, vl);
            a30 = Ops::Fma(a30, in, w30, vl);
            a31 = Ops::Fma(a31, in, w31, vl);

            in  = Ops::LoadInput(row + 11 * iw_stride, vl);
            a30 = Ops::Fma(a30, in, w50, vl);
            a31 = Ops::Fma(a31, in, w51, vl);
        }
    }

    StorePixelM2<Ops, nb>(out_col + 0 * ow_stride, a00, a01, bias_buf, has_bias, min_v, max_v, vl);
    StorePixelM2<Ops, nb>(out_col + 1 * ow_stride, a10, a11, bias_buf, has_bias, min_v, max_v, vl);
    StorePixelM2<Ops, nb>(out_col + 2 * ow_stride, a20, a21, bias_buf, has_bias, min_v, max_v, vl);
    StorePixelM2<Ops, nb>(out_col + 3 * ow_stride, a30, a31, bias_buf, has_bias, min_v, max_v, vl);
}

// Fast interior 4-output kernel for M=2, 3x3 stride 1 or 2, dilation 1.
template <typename Ops, size_t nb, int64_t sw>
inline void ConvInterior3x3M2O4(const typename Ops::Element * const * rows,
                                const typename Ops::Element *         weights,
                                typename Ops::Element *               out_col,
                                int64_t                               row_start,
                                int64_t                               w_begin,
                                int64_t                               owi,
                                int64_t                               iw_stride,
                                int64_t                               channel,
                                int64_t                               ow_stride,
                                const float (*bias_buf)[nb],
                                bool   has_bias,
                                float  min_v,
                                float  max_v,
                                size_t vl) {
    constexpr int64_t kNb = static_cast<int64_t>(nb);
    auto              a00 = Ops::Zero(vl), a01 = Ops::Zero(vl);
    auto              a10 = Ops::Zero(vl), a11 = Ops::Zero(vl);
    auto              a20 = Ops::Zero(vl), a21 = Ops::Zero(vl);
    auto              a30 = Ops::Zero(vl), a31 = Ops::Zero(vl);
    const int64_t     col_off0 = (owi * sw - w_begin) * iw_stride + channel;

#pragma GCC unroll 1
    for (int64_t khi = 0; khi < 3; ++khi) {
        const auto * row  = rows[row_start + khi] + col_off0;
        const auto * taps = weights + khi * 3 * 2 * kNb + channel;
        const auto   w00  = Ops::LoadWeight(taps + 0 * kNb, vl);
        const auto   w01  = Ops::LoadWeight(taps + 1 * kNb, vl);
        const auto   w10  = Ops::LoadWeight(taps + 2 * kNb, vl);
        const auto   w11  = Ops::LoadWeight(taps + 3 * kNb, vl);
        const auto   w20  = Ops::LoadWeight(taps + 4 * kNb, vl);
        const auto   w21  = Ops::LoadWeight(taps + 5 * kNb, vl);

        if constexpr (sw == 1) {
            auto in = Ops::LoadInput(row + 0 * iw_stride, vl);
            a00     = Ops::Fma(a00, in, w00, vl);
            a01     = Ops::Fma(a01, in, w01, vl);

            in  = Ops::LoadInput(row + 1 * iw_stride, vl);
            a00 = Ops::Fma(a00, in, w10, vl);
            a01 = Ops::Fma(a01, in, w11, vl);
            a10 = Ops::Fma(a10, in, w00, vl);
            a11 = Ops::Fma(a11, in, w01, vl);

            in  = Ops::LoadInput(row + 2 * iw_stride, vl);
            a00 = Ops::Fma(a00, in, w20, vl);
            a01 = Ops::Fma(a01, in, w21, vl);
            a10 = Ops::Fma(a10, in, w10, vl);
            a11 = Ops::Fma(a11, in, w11, vl);
            a20 = Ops::Fma(a20, in, w00, vl);
            a21 = Ops::Fma(a21, in, w01, vl);

            in  = Ops::LoadInput(row + 3 * iw_stride, vl);
            a10 = Ops::Fma(a10, in, w20, vl);
            a11 = Ops::Fma(a11, in, w21, vl);
            a20 = Ops::Fma(a20, in, w10, vl);
            a21 = Ops::Fma(a21, in, w11, vl);
            a30 = Ops::Fma(a30, in, w00, vl);
            a31 = Ops::Fma(a31, in, w01, vl);

            in  = Ops::LoadInput(row + 4 * iw_stride, vl);
            a20 = Ops::Fma(a20, in, w20, vl);
            a21 = Ops::Fma(a21, in, w21, vl);
            a30 = Ops::Fma(a30, in, w10, vl);
            a31 = Ops::Fma(a31, in, w11, vl);

            in  = Ops::LoadInput(row + 5 * iw_stride, vl);
            a30 = Ops::Fma(a30, in, w20, vl);
            a31 = Ops::Fma(a31, in, w21, vl);
        } else {
            auto in = Ops::LoadInput(row + 0 * iw_stride, vl);
            a00     = Ops::Fma(a00, in, w00, vl);
            a01     = Ops::Fma(a01, in, w01, vl);

            in  = Ops::LoadInput(row + 1 * iw_stride, vl);
            a00 = Ops::Fma(a00, in, w10, vl);
            a01 = Ops::Fma(a01, in, w11, vl);

            in  = Ops::LoadInput(row + 2 * iw_stride, vl);
            a00 = Ops::Fma(a00, in, w20, vl);
            a01 = Ops::Fma(a01, in, w21, vl);
            a10 = Ops::Fma(a10, in, w00, vl);
            a11 = Ops::Fma(a11, in, w01, vl);

            in  = Ops::LoadInput(row + 3 * iw_stride, vl);
            a10 = Ops::Fma(a10, in, w10, vl);
            a11 = Ops::Fma(a11, in, w11, vl);

            in  = Ops::LoadInput(row + 4 * iw_stride, vl);
            a10 = Ops::Fma(a10, in, w20, vl);
            a11 = Ops::Fma(a11, in, w21, vl);
            a20 = Ops::Fma(a20, in, w00, vl);
            a21 = Ops::Fma(a21, in, w01, vl);

            in  = Ops::LoadInput(row + 5 * iw_stride, vl);
            a20 = Ops::Fma(a20, in, w10, vl);
            a21 = Ops::Fma(a21, in, w11, vl);

            in  = Ops::LoadInput(row + 6 * iw_stride, vl);
            a20 = Ops::Fma(a20, in, w20, vl);
            a21 = Ops::Fma(a21, in, w21, vl);
            a30 = Ops::Fma(a30, in, w00, vl);
            a31 = Ops::Fma(a31, in, w01, vl);

            in  = Ops::LoadInput(row + 7 * iw_stride, vl);
            a30 = Ops::Fma(a30, in, w10, vl);
            a31 = Ops::Fma(a31, in, w11, vl);

            in  = Ops::LoadInput(row + 8 * iw_stride, vl);
            a30 = Ops::Fma(a30, in, w20, vl);
            a31 = Ops::Fma(a31, in, w21, vl);
        }
    }

    StorePixelM2<Ops, nb>(out_col + 0 * ow_stride, a00, a01, bias_buf, has_bias, min_v, max_v, vl);
    StorePixelM2<Ops, nb>(out_col + 1 * ow_stride, a10, a11, bias_buf, has_bias, min_v, max_v, vl);
    StorePixelM2<Ops, nb>(out_col + 2 * ow_stride, a20, a21, bias_buf, has_bias, min_v, max_v, vl);
    StorePixelM2<Ops, nb>(out_col + 3 * ow_stride, a30, a31, bias_buf, has_bias, min_v, max_v, vl);
}

// General multi-output run block for M=2 (handles both interior and edge rows,
// arbitrary kh/kw/sh/sw/dh/dw, and 1D 1xK).
template <typename Ops, int outputs, size_t nb>
inline void ConvRunBlockM2(const typename Ops::Element * const * input_rows,
                           int64_t                               input_row_count,
                           int64_t                               row_start,
                           int64_t                               kh,
                           int64_t                               kw,
                           int64_t                               dh,
                           int64_t                               dw,
                           int64_t                               sw,
                           int64_t                               k_lo,
                           int64_t                               k_hi,
                           int64_t                               valid_w_begin,
                           int64_t                               owi,
                           int64_t                               iw_stride,
                           int64_t                               channel,
                           const typename Ops::Element *         weights,
                           typename Ops::Accumulator             init0,
                           typename Ops::Accumulator             init1,
                           typename Ops::Element *               out_col,
                           int64_t                               ow_stride,
                           const float (*bias_buf)[nb],
                           bool   has_bias,
                           float  min_v,
                           float  max_v,
                           size_t vl) {
    static_assert(outputs == 1 || outputs == 2 || outputs == 4);
    constexpr int64_t kNb      = static_cast<int64_t>(nb);
    const int64_t     tap_step = dw * iw_stride;
    const int64_t     out_step = sw * iw_stride;
    const int64_t     col_off0 = (owi * sw + k_lo * dw - valid_w_begin) * iw_stride + channel;

    auto a00 = init0, a01 = init1;
    auto a10 = init0, a11 = init1;
    auto a20 = init0, a21 = init1;
    auto a30 = init0, a31 = init1;

    for (int64_t khi = 0; khi < kh; ++khi) {
        const int64_t row_index = row_start + khi * dh;
        const auto *  row       = row_index >= 0 && row_index < input_row_count ? input_rows[row_index] : nullptr;
        if (row == nullptr) {
            continue;
        }
        const auto * w_row = weights + khi * kw * 2 * kNb + channel;
        const auto * p     = row + col_off0;
        for (int64_t kwi = k_lo; kwi < k_hi; ++kwi, p += tap_step) {
            const auto w0 = Ops::LoadWeight(w_row + (kwi * 2 + 0) * kNb, vl);
            const auto w1 = Ops::LoadWeight(w_row + (kwi * 2 + 1) * kNb, vl);
            const auto i0 = Ops::LoadInput(p, vl);
            a00           = Ops::Fma(a00, i0, w0, vl);
            a01           = Ops::Fma(a01, i0, w1, vl);
            if constexpr (outputs > 1) {
                const auto i1 = Ops::LoadInput(p + 1 * out_step, vl);
                a10           = Ops::Fma(a10, i1, w0, vl);
                a11           = Ops::Fma(a11, i1, w1, vl);
            }
            if constexpr (outputs > 2) {
                const auto i2 = Ops::LoadInput(p + 2 * out_step, vl);
                a20           = Ops::Fma(a20, i2, w0, vl);
                a21           = Ops::Fma(a21, i2, w1, vl);
                const auto i3 = Ops::LoadInput(p + 3 * out_step, vl);
                a30           = Ops::Fma(a30, i3, w0, vl);
                a31           = Ops::Fma(a31, i3, w1, vl);
            }
        }
    }

    StorePixelM2<Ops, nb>(out_col + 0 * ow_stride, a00, a01, bias_buf, has_bias, min_v, max_v, vl);
    if constexpr (outputs > 1) {
        StorePixelM2<Ops, nb>(out_col + 1 * ow_stride, a10, a11, bias_buf, has_bias, min_v, max_v, vl);
    }
    if constexpr (outputs > 2) {
        StorePixelM2<Ops, nb>(out_col + 2 * ow_stride, a20, a21, bias_buf, has_bias, min_v, max_v, vl);
        StorePixelM2<Ops, nb>(out_col + 3 * ow_stride, a30, a31, bias_buf, has_bias, min_v, max_v, vl);
    }
}

// General multi-output run block for M=4 (outputs in {1, 2, 4}).
template <typename Ops, int outputs, size_t nb>
inline void ConvRunBlockM4(const typename Ops::Element * const * input_rows,
                           int64_t                               input_row_count,
                           int64_t                               row_start,
                           int64_t                               kh,
                           int64_t                               kw,
                           int64_t                               dh,
                           int64_t                               dw,
                           int64_t                               sw,
                           int64_t                               k_lo,
                           int64_t                               k_hi,
                           int64_t                               valid_w_begin,
                           int64_t                               owi,
                           int64_t                               iw_stride,
                           int64_t                               channel,
                           const typename Ops::Element *         weights,
                           typename Ops::Accumulator             init0,
                           typename Ops::Accumulator             init1,
                           typename Ops::Accumulator             init2,
                           typename Ops::Accumulator             init3,
                           typename Ops::Element *               out_col,
                           int64_t                               ow_stride,
                           const float (*bias_buf)[nb],
                           bool   has_bias,
                           float  min_v,
                           float  max_v,
                           size_t vl) {
    static_assert(outputs == 1 || outputs == 2 || outputs == 4);
    constexpr int64_t kNb      = static_cast<int64_t>(nb);
    const int64_t     tap_step = dw * iw_stride;
    const int64_t     out_step = sw * iw_stride;
    const int64_t     col_off0 = (owi * sw + k_lo * dw - valid_w_begin) * iw_stride + channel;

    auto a00 = init0, a01 = init1, a02 = init2, a03 = init3;
    auto a10 = init0, a11 = init1, a12 = init2, a13 = init3;
    auto a20 = init0, a21 = init1, a22 = init2, a23 = init3;
    auto a30 = init0, a31 = init1, a32 = init2, a33 = init3;

    for (int64_t khi = 0; khi < kh; ++khi) {
        const int64_t row_index = row_start + khi * dh;
        const auto *  row       = row_index >= 0 && row_index < input_row_count ? input_rows[row_index] : nullptr;
        if (row == nullptr) {
            continue;
        }
        const auto * w_row = weights + khi * kw * 4 * kNb + channel;
        const auto * p     = row + col_off0;
        for (int64_t kwi = k_lo; kwi < k_hi; ++kwi, p += tap_step) {
            const auto w0 = Ops::LoadWeight(w_row + (kwi * 4 + 0) * kNb, vl);
            const auto w1 = Ops::LoadWeight(w_row + (kwi * 4 + 1) * kNb, vl);
            const auto w2 = Ops::LoadWeight(w_row + (kwi * 4 + 2) * kNb, vl);
            const auto w3 = Ops::LoadWeight(w_row + (kwi * 4 + 3) * kNb, vl);
            const auto i0 = Ops::LoadInput(p, vl);
            a00           = Ops::Fma(a00, i0, w0, vl);
            a01           = Ops::Fma(a01, i0, w1, vl);
            a02           = Ops::Fma(a02, i0, w2, vl);
            a03           = Ops::Fma(a03, i0, w3, vl);
            if constexpr (outputs > 1) {
                const auto i1 = Ops::LoadInput(p + 1 * out_step, vl);
                a10           = Ops::Fma(a10, i1, w0, vl);
                a11           = Ops::Fma(a11, i1, w1, vl);
                a12           = Ops::Fma(a12, i1, w2, vl);
                a13           = Ops::Fma(a13, i1, w3, vl);
            }
            if constexpr (outputs > 2) {
                const auto i2 = Ops::LoadInput(p + 2 * out_step, vl);
                a20           = Ops::Fma(a20, i2, w0, vl);
                a21           = Ops::Fma(a21, i2, w1, vl);
                a22           = Ops::Fma(a22, i2, w2, vl);
                a23           = Ops::Fma(a23, i2, w3, vl);
                const auto i3 = Ops::LoadInput(p + 3 * out_step, vl);
                a30           = Ops::Fma(a30, i3, w0, vl);
                a31           = Ops::Fma(a31, i3, w1, vl);
                a32           = Ops::Fma(a32, i3, w2, vl);
                a33           = Ops::Fma(a33, i3, w3, vl);
            }
        }
    }

    StorePixelM4<Ops, nb>(out_col + 0 * ow_stride, a00, a01, a02, a03, bias_buf, has_bias, min_v, max_v, vl);
    if constexpr (outputs > 1) {
        StorePixelM4<Ops, nb>(out_col + 1 * ow_stride, a10, a11, a12, a13, bias_buf, has_bias, min_v, max_v, vl);
    }
    if constexpr (outputs > 2) {
        StorePixelM4<Ops, nb>(out_col + 2 * ow_stride, a20, a21, a22, a23, bias_buf, has_bias, min_v, max_v, vl);
        StorePixelM4<Ops, nb>(out_col + 3 * ow_stride, a30, a31, a32, a33, bias_buf, has_bias, min_v, max_v, vl);
    }
}

template <typename Ops, size_t nb, size_t mult>
void RunFloatGdw(const typename Ops::Element * const * input_rows,
                 const typename Ops::Element *         weights,
                 typename Ops::Element *               out,
                 int64_t                               input_row_count,
                 int64_t                               valid_w_begin,
                 int64_t                               valid_w_end,
                 int64_t                               iw_stride,
                 int64_t                               cin,
                 int64_t                               oh,
                 int64_t                               ow,
                 int64_t                               oh_stride,
                 int64_t                               ow_stride,
                 int64_t                               kh,
                 int64_t                               kw,
                 int64_t                               sh,
                 int64_t                               sw,
                 int64_t                               dh,
                 int64_t                               dw,
                 const float *                         bias,
                 float                                 min_v,
                 float                                 max_v,
                 const typename Ops::Element *         pad) {
    constexpr int64_t kNb   = static_cast<int64_t>(nb);
    constexpr int64_t kMult = static_cast<int64_t>(mult);
    alignas(64) float bias_buf[mult][nb];

    for (int64_t channel = 0; channel < cin;) {
        const size_t vl       = Ops::SetVl(cin - channel);
        const bool   has_bias = bias != nullptr;
        if (has_bias) {
            const float * b_src = bias + channel * kMult;
            for (size_t c = 0; c < vl; ++c) {
                for (int64_t m = 0; m < kMult; ++m) {
                    bias_buf[m][c] = b_src[static_cast<int64_t>(c) * kMult + m];
                }
            }
        }
        const auto pad_vec = pad != nullptr ? Ops::LoadInput(pad + channel, vl) : Ops::LoadInput(weights + channel, vl);
        const bool has_pad = pad != nullptr && Ops::HasNonZero(pad_vec, vl);

        for (int64_t ohi = 0; ohi < oh; ++ohi) {
            const int64_t row_start     = ohi * sh;
            bool          has_valid_row = false;
            bool          all_valid_row = true;
            auto          r0 = Ops::Zero(vl), r1 = Ops::Zero(vl), r2 = Ops::Zero(vl), r3 = Ops::Zero(vl);
            for (int64_t khi = 0; khi < kh; ++khi) {
                const int64_t row_index = row_start + khi * dh;
                const auto *  row = row_index >= 0 && row_index < input_row_count ? input_rows[row_index] : nullptr;
                if (row != nullptr) {
                    has_valid_row = true;
                } else {
                    all_valid_row = false;
                    if (has_pad) {
                        const auto * w_row = weights + khi * kw * kMult * kNb + channel;
                        for (int64_t kwi = 0; kwi < kw; ++kwi) {
                            r0 = Ops::Fma(r0, pad_vec, Ops::LoadWeight(w_row + (kwi * kMult + 0) * kNb, vl), vl);
                            r1 = Ops::Fma(r1, pad_vec, Ops::LoadWeight(w_row + (kwi * kMult + 1) * kNb, vl), vl);
                            if constexpr (mult == 4) {
                                r2 = Ops::Fma(r2, pad_vec, Ops::LoadWeight(w_row + (kwi * kMult + 2) * kNb, vl), vl);
                                r3 = Ops::Fma(r3, pad_vec, Ops::LoadWeight(w_row + (kwi * kMult + 3) * kNb, vl), vl);
                            }
                        }
                    }
                }
            }

            auto * row_out = out + ohi * oh_stride + channel * kMult;
            if (!has_valid_row) {
                for (int64_t owi = 0; owi < ow; ++owi) {
                    if constexpr (mult == 2) {
                        StorePixelM2<Ops, nb>(row_out + owi * ow_stride, r0, r1, bias_buf, has_bias, min_v, max_v, vl);
                    } else {
                        StorePixelM4<Ops, nb>(row_out + owi * ow_stride, r0, r1, r2, r3, bias_buf, has_bias, min_v,
                                              max_v, vl);
                    }
                }
                continue;
            }

            int64_t owi = 0;
            while (owi < ow) {
                const int64_t w        = owi * sw;
                const int64_t k_lo     = DepthwiseTapLower(valid_w_begin, w, dw, kw);
                const int64_t k_hi     = DepthwiseTapLower(valid_w_end, w, dw, kw);
                const int64_t next_lo  = DepthwiseNextTapChange(valid_w_begin, k_lo, owi, sw, dw, ow);
                const int64_t next_hi  = DepthwiseNextTapChange(valid_w_end, k_hi, owi, sw, dw, ow);
                const int64_t run_end  = next_lo < next_hi ? next_lo : next_hi;
                const int64_t k_hi_eff = k_hi > k_lo ? k_hi : k_lo;

                auto i0 = r0, i1 = r1, i2 = r2, i3 = r3;
                if (has_pad && (k_lo > 0 || k_hi_eff < kw)) {
                    for (int64_t khi = 0; khi < kh; ++khi) {
                        const int64_t row_index = row_start + khi * dh;
                        const auto *  row =
                            row_index >= 0 && row_index < input_row_count ? input_rows[row_index] : nullptr;
                        if (row == nullptr) {
                            continue;
                        }
                        const auto * w_row = weights + khi * kw * kMult * kNb + channel;
                        for (int64_t kwi = 0; kwi < k_lo; ++kwi) {
                            i0 = Ops::Fma(i0, pad_vec, Ops::LoadWeight(w_row + (kwi * kMult + 0) * kNb, vl), vl);
                            i1 = Ops::Fma(i1, pad_vec, Ops::LoadWeight(w_row + (kwi * kMult + 1) * kNb, vl), vl);
                            if constexpr (mult == 4) {
                                i2 = Ops::Fma(i2, pad_vec, Ops::LoadWeight(w_row + (kwi * kMult + 2) * kNb, vl), vl);
                                i3 = Ops::Fma(i3, pad_vec, Ops::LoadWeight(w_row + (kwi * kMult + 3) * kNb, vl), vl);
                            }
                        }
                        for (int64_t kwi = k_hi_eff; kwi < kw; ++kwi) {
                            i0 = Ops::Fma(i0, pad_vec, Ops::LoadWeight(w_row + (kwi * kMult + 0) * kNb, vl), vl);
                            i1 = Ops::Fma(i1, pad_vec, Ops::LoadWeight(w_row + (kwi * kMult + 1) * kNb, vl), vl);
                            if constexpr (mult == 4) {
                                i2 = Ops::Fma(i2, pad_vec, Ops::LoadWeight(w_row + (kwi * kMult + 2) * kNb, vl), vl);
                                i3 = Ops::Fma(i3, pad_vec, Ops::LoadWeight(w_row + (kwi * kMult + 3) * kNb, vl), vl);
                            }
                        }
                    }
                }

                if (k_lo == k_hi_eff) {
                    for (; owi < run_end; ++owi) {
                        if constexpr (mult == 2) {
                            StorePixelM2<Ops, nb>(row_out + owi * ow_stride, i0, i1, bias_buf, has_bias, min_v, max_v,
                                                  vl);
                        } else {
                            StorePixelM4<Ops, nb>(row_out + owi * ow_stride, i0, i1, i2, i3, bias_buf, has_bias, min_v,
                                                  max_v, vl);
                        }
                    }
                    continue;
                }

                if constexpr (mult == 2) {
                    if (all_valid_row && k_lo == 0 && k_hi_eff == kw && dh == 1 && dw == 1) {
                        if (kh == 7 && kw == 7 && sw == 2) {
                            while (owi + 4 <= run_end) {
                                ConvInterior7x7S2M2O4<Ops, nb>(input_rows, weights, row_out + owi * ow_stride,
                                                               row_start, valid_w_begin, owi, iw_stride, channel,
                                                               ow_stride, bias_buf, has_bias, min_v, max_v, vl);
                                owi += 4;
                            }
                        } else if (kh == 3 && kw == 3 && sw == 1) {
                            while (owi + 4 <= run_end) {
                                ConvInterior3x3M2O4<Ops, nb, 1>(input_rows, weights, row_out + owi * ow_stride,
                                                                row_start, valid_w_begin, owi, iw_stride, channel,
                                                                ow_stride, bias_buf, has_bias, min_v, max_v, vl);
                                owi += 4;
                            }
                        } else if (kh == 3 && kw == 3 && sw == 2) {
                            while (owi + 4 <= run_end) {
                                ConvInterior3x3M2O4<Ops, nb, 2>(input_rows, weights, row_out + owi * ow_stride,
                                                                row_start, valid_w_begin, owi, iw_stride, channel,
                                                                ow_stride, bias_buf, has_bias, min_v, max_v, vl);
                                owi += 4;
                            }
                        }
                    }
                    while (owi + 4 <= run_end) {
                        ConvRunBlockM2<Ops, 4, nb>(input_rows, input_row_count, row_start, kh, kw, dh, dw, sw, k_lo,
                                                   k_hi_eff, valid_w_begin, owi, iw_stride, channel, weights, i0, i1,
                                                   row_out + owi * ow_stride, ow_stride, bias_buf, has_bias, min_v,
                                                   max_v, vl);
                        owi += 4;
                    }
                    if (owi + 2 <= run_end) {
                        ConvRunBlockM2<Ops, 2, nb>(input_rows, input_row_count, row_start, kh, kw, dh, dw, sw, k_lo,
                                                   k_hi_eff, valid_w_begin, owi, iw_stride, channel, weights, i0, i1,
                                                   row_out + owi * ow_stride, ow_stride, bias_buf, has_bias, min_v,
                                                   max_v, vl);
                        owi += 2;
                    }
                    if (owi < run_end) {
                        ConvRunBlockM2<Ops, 1, nb>(input_rows, input_row_count, row_start, kh, kw, dh, dw, sw, k_lo,
                                                   k_hi_eff, valid_w_begin, owi, iw_stride, channel, weights, i0, i1,
                                                   row_out + owi * ow_stride, ow_stride, bias_buf, has_bias, min_v,
                                                   max_v, vl);
                        ++owi;
                    }
                } else {
                    if constexpr (Ops::kMaxOutputsM4 >= 4) {
                        while (owi + 4 <= run_end) {
                            ConvRunBlockM4<Ops, 4, nb>(input_rows, input_row_count, row_start, kh, kw, dh, dw, sw, k_lo,
                                                       k_hi_eff, valid_w_begin, owi, iw_stride, channel, weights, i0,
                                                       i1, i2, i3, row_out + owi * ow_stride, ow_stride, bias_buf,
                                                       has_bias, min_v, max_v, vl);
                            owi += 4;
                        }
                    }
                    while (owi + 2 <= run_end) {
                        ConvRunBlockM4<Ops, 2, nb>(input_rows, input_row_count, row_start, kh, kw, dh, dw, sw, k_lo,
                                                   k_hi_eff, valid_w_begin, owi, iw_stride, channel, weights, i0, i1,
                                                   i2, i3, row_out + owi * ow_stride, ow_stride, bias_buf, has_bias,
                                                   min_v, max_v, vl);
                        owi += 2;
                    }
                    if (owi < run_end) {
                        ConvRunBlockM4<Ops, 1, nb>(input_rows, input_row_count, row_start, kh, kw, dh, dw, sw, k_lo,
                                                   k_hi_eff, valid_w_begin, owi, iw_stride, channel, weights, i0, i1,
                                                   i2, i3, row_out + owi * ow_stride, ow_stride, bias_buf, has_bias,
                                                   min_v, max_v, vl);
                        ++owi;
                    }
                }
            }
        }
        channel += static_cast<int64_t>(vl);
    }
}

template <typename T, size_t nb, size_t mult, size_t epilogue_type>
void FloatGdwEntry(const T * const * input_rows,
                   void *            weight,
                   void *            out,
                   int64_t           input_row_count,
                   int64_t           valid_w_begin,
                   int64_t           valid_w_end,
                   int64_t           iw_stride,
                   int64_t           cin,
                   int64_t           oh,
                   int64_t           ow,
                   int64_t           oh_stride,
                   int64_t           ow_stride,
                   int64_t           kh,
                   int64_t           kw,
                   int64_t           sh,
                   int64_t           sw,
                   int64_t           dh,
                   int64_t           dw,
                   void *            epilogue,
                   void *            pad) {
    static_assert(mult == 2 || mult == 4);
    static_assert(epilogue_type == DepthwiseEpilogue(false));
    if (static_cast<int64_t>(nb) > cinn::backends::GdwChannelCapacity(__riscv_vlenb() * 8, sizeof(T) * 8)) {
        throw std::invalid_argument("grouped depthwise NB exceeds the device capacity");
    }
    if (kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0) {
        throw std::invalid_argument("grouped depthwise geometry parameters must be positive");
    }
    if (cin <= 0 || cin > static_cast<int64_t>(nb)) {
        throw std::invalid_argument("grouped depthwise live channels must be within the packed NB");
    }
    if (oh <= 0 || ow <= 0) {
        return;
    }

    const auto *  epi   = static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const float * bias  = epi ? epi->parameters.AddBias.bias : nullptr;
    const float   min_v = epi ? epi->parameters.MinMaxClip.f_min_value : numeric_limits_min<T>();
    const float   max_v = epi ? epi->parameters.MinMaxClip.f_max_value : numeric_limits_max<T>();
    const auto *  w_ptr = static_cast<const T *>(weight);
    auto *        o_ptr = static_cast<T *>(out);
    const auto *  p_ptr = static_cast<const T *>(pad);

    if constexpr (std::is_same_v<T, float>) {
        RunFloatGdw<GdwF32M1Ops, nb, mult>(input_rows, w_ptr, o_ptr, input_row_count, valid_w_begin, valid_w_end,
                                           iw_stride, cin, oh, ow, oh_stride, ow_stride, kh, kw, sh, sw, dh, dw, bias,
                                           min_v, max_v, p_ptr);
    } else {
        if (static_cast<size_t>(cin) <= __riscv_vsetvlmax_e16mf2()) {
            RunFloatGdw<GdwF16Mf2M1Ops, nb, mult>(input_rows, w_ptr, o_ptr, input_row_count, valid_w_begin, valid_w_end,
                                                  iw_stride, cin, oh, ow, oh_stride, ow_stride, kh, kw, sh, sw, dh, dw,
                                                  bias, min_v, max_v, p_ptr);
        } else {
            RunFloatGdw<GdwF16M1M2Ops, nb, mult>(input_rows, w_ptr, o_ptr, input_row_count, valid_w_begin, valid_w_end,
                                                 iw_stride, cin, oh, ow, oh_stride, ow_stride, kh, kw, sh, sw, dh, dw,
                                                 bias, min_v, max_v, p_ptr);
        }
    }
}

}  // namespace

#define INSTANTIATE_GDW_RVV_FLOAT(T, EPILOGUE, NB, MULT)                                                            \
    template <>                                                                                                     \
    void spe_conv2d_gdw_nc<T, NB, MULT, EPILOGUE>(                                                                  \
        const T * const * input_rows, void * weight, void * out, int64_t input_row_count, int64_t valid_w_begin,    \
        int64_t valid_w_end, int64_t iw_stride, int64_t cin, int64_t oh, int64_t ow, int64_t oh_stride,             \
        int64_t ow_stride, int64_t kh, int64_t kw, int64_t sh, int64_t sw, int64_t dh, int64_t dw, void * epilogue, \
        void * pad) {                                                                                               \
        FloatGdwEntry<T, NB, MULT, EPILOGUE>(input_rows, weight, out, input_row_count, valid_w_begin, valid_w_end,  \
                                             iw_stride, cin, oh, ow, oh_stride, ow_stride, kh, kw, sh, sw, dh, dw,  \
                                             epilogue, pad);                                                        \
    }

SPE_GDW_FP32_INSTANCES(INSTANTIATE_GDW_RVV_FLOAT)
SPE_GDW_FP16_INSTANCES(INSTANTIATE_GDW_RVV_FLOAT)

#undef INSTANTIATE_GDW_RVV_FLOAT
}  // namespace mlir::speir::spekernel_ext::rvv
