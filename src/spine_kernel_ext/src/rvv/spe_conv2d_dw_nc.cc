// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// v2 row-table depthwise conv2d, RVV specialization (design §10):
//
//   interior — the call's window is fully valid (every accessed row pointer
//              non-null, valid_w_begin == 0, valid_w_end >= required width):
//              the unchecked multi-output ConvBlock of the v1 kernel, with
//              WindowRowOffset replaced by direct input_rows[] reads and the
//              dilated tap columns (kwi*dw) in the template.
//   edge      — the valid kwi range per (khi, owi) follows ARITHMETICALLY
//              from [valid_w_begin, valid_w_end) (no tap array, no dependent
//              load chain), and the whole channel block runs as vector FMA
//              over the valid taps. No boundary branch lives inside the
//              channel lanes.
//
// The row table makes the dense/ring/direct distinction invisible: every row
// arrives as a plain pointer, so the v1 runtime `row_offsets != nullptr`
// branch and the shared-H-stride assumption are gone.

#include <riscv_vector.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include "spe_kernel_ext_utils.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {

struct F32M1Ops {
    using Element                            = float;
    using InputVector                        = vfloat32m1_t;
    using Accumulator                        = vfloat32m1_t;
    static constexpr size_t kMaxSlideOutputs = 8;
    static constexpr size_t kMax1xKOutputs   = 8;
    static constexpr size_t kMaxKx1Outputs   = 16;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e32m1(count); }

    static Accumulator Zero(size_t vl) { return __riscv_vfmv_v_f_f32m1(0.0f, vl); }

    static InputVector LoadInput(const Element * source, size_t vl) { return __riscv_vle32_v_f32m1(source, vl); }

    static InputVector LoadWeight(const Element * source, size_t vl) { return __riscv_vle32_v_f32m1(source, vl); }

    static Accumulator LoadBias(const float * source, size_t vl) { return __riscv_vle32_v_f32m1(source, vl); }

    static void StoreAcc(float * destination, Accumulator value, size_t vl) {
        __riscv_vse32_v_f32m1(destination, value, vl);
    }

    static bool HasNonZero(InputVector value, size_t vl) {
        return __riscv_vcpop_m_b32(__riscv_vmfne_vf_f32m1_b32(value, 0.0f, vl), vl) != 0;
    }

    static Accumulator Fma(Accumulator acc, InputVector input, InputVector weight, size_t vl) {
        return __riscv_vfmacc_vv_f32m1(acc, input, weight, vl);
    }

    static Accumulator Clip(Accumulator value, float min_v, float max_v, size_t vl) {
        return __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(value, min_v, vl), max_v, vl);
    }

    static void Store(Element * destination, Accumulator value, size_t vl) {
        __riscv_vse32_v_f32m1(destination, value, vl);
    }
};

struct F32M2Ops {
    using Element                            = float;
    using InputVector                        = vfloat32m2_t;
    using Accumulator                        = vfloat32m2_t;
    static constexpr size_t kMaxSlideOutputs = 4;
    static constexpr size_t kMax1xKOutputs   = 4;
    static constexpr size_t kMaxKx1Outputs   = 8;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e32m2(count); }

    static Accumulator Zero(size_t vl) { return __riscv_vfmv_v_f_f32m2(0.0f, vl); }

    static InputVector LoadInput(const Element * source, size_t vl) { return __riscv_vle32_v_f32m2(source, vl); }

    static InputVector LoadWeight(const Element * source, size_t vl) { return __riscv_vle32_v_f32m2(source, vl); }

    static Accumulator LoadBias(const float * source, size_t vl) { return __riscv_vle32_v_f32m2(source, vl); }

    static void StoreAcc(float * destination, Accumulator value, size_t vl) {
        __riscv_vse32_v_f32m2(destination, value, vl);
    }

    static bool HasNonZero(InputVector value, size_t vl) {
        return __riscv_vcpop_m_b16(__riscv_vmfne_vf_f32m2_b16(value, 0.0f, vl), vl) != 0;
    }

    static Accumulator Fma(Accumulator acc, InputVector input, InputVector weight, size_t vl) {
        return __riscv_vfmacc_vv_f32m2(acc, input, weight, vl);
    }

    static Accumulator Clip(Accumulator value, float min_v, float max_v, size_t vl) {
        return __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(value, min_v, vl), max_v, vl);
    }

    static void Store(Element * destination, Accumulator value, size_t vl) {
        __riscv_vse32_v_f32m2(destination, value, vl);
    }
};

struct F16Mf2M1Ops {
    using Element                            = _spe_fp16_;
    using InputVector                        = vfloat16mf2_t;
    using Accumulator                        = vfloat32m1_t;
    static constexpr size_t kMaxSlideOutputs = 8;
    static constexpr size_t kMax1xKOutputs   = 8;
    static constexpr size_t kMaxKx1Outputs   = 16;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e16mf2(count); }

    static Accumulator Zero(size_t vl) { return __riscv_vfmv_v_f_f32m1(0.0f, vl); }

    static InputVector LoadInput(const Element * source, size_t vl) { return __riscv_vle16_v_f16mf2(source, vl); }

    static InputVector LoadWeight(const Element * source, size_t vl) { return __riscv_vle16_v_f16mf2(source, vl); }

    static Accumulator LoadBias(const float * source, size_t vl) { return __riscv_vle32_v_f32m1(source, vl); }

    static void StoreAcc(float * destination, Accumulator value, size_t vl) {
        __riscv_vse32_v_f32m1(destination, value, vl);
    }

    static bool HasNonZero(InputVector value, size_t vl) {
        return __riscv_vcpop_m_b32(__riscv_vmfne_vf_f16mf2_b32(value, static_cast<_spe_fp16_>(0.0f), vl), vl) != 0;
    }

    static Accumulator Fma(Accumulator acc, InputVector input, InputVector weight, size_t vl) {
        return __riscv_vfwmacc_vv_f32m1(acc, input, weight, vl);
    }

    static Accumulator Clip(Accumulator value, float min_v, float max_v, size_t vl) {
        return __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(value, min_v, vl), max_v, vl);
    }

    static void Store(Element * destination, Accumulator value, size_t vl) {
        __riscv_vse16_v_f16mf2(destination, __riscv_vfncvt_f_f_w_f16mf2(value, vl), vl);
    }
};

struct F16M1M2Ops {
    using Element                            = _spe_fp16_;
    using InputVector                        = vfloat16m1_t;
    using Accumulator                        = vfloat32m2_t;
    static constexpr size_t kMaxSlideOutputs = 8;
    static constexpr size_t kMax1xKOutputs   = 8;
    static constexpr size_t kMaxKx1Outputs   = 8;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e16m1(count); }

    static Accumulator Zero(size_t vl) { return __riscv_vfmv_v_f_f32m2(0.0f, vl); }

    static InputVector LoadInput(const Element * source, size_t vl) { return __riscv_vle16_v_f16m1(source, vl); }

    static InputVector LoadWeight(const Element * source, size_t vl) { return __riscv_vle16_v_f16m1(source, vl); }

    static Accumulator LoadBias(const float * source, size_t vl) { return __riscv_vle32_v_f32m2(source, vl); }

    static void StoreAcc(float * destination, Accumulator value, size_t vl) {
        __riscv_vse32_v_f32m2(destination, value, vl);
    }

    static bool HasNonZero(InputVector value, size_t vl) {
        return __riscv_vcpop_m_b16(__riscv_vmfne_vf_f16m1_b16(value, static_cast<_spe_fp16_>(0.0f), vl), vl) != 0;
    }

    static Accumulator Fma(Accumulator acc, InputVector input, InputVector weight, size_t vl) {
        return __riscv_vfwmacc_vv_f32m2(acc, input, weight, vl);
    }

    static Accumulator Clip(Accumulator value, float min_v, float max_v, size_t vl) {
        return __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(value, min_v, vl), max_v, vl);
    }

    static void Store(Element * destination, Accumulator value, size_t vl) {
        __riscv_vse16_v_f16m1(destination, __riscv_vfncvt_f_f_w_f16m1(value, vl), vl);
    }
};

struct F16M2M4Ops {
    using Element                            = _spe_fp16_;
    using InputVector                        = vfloat16m2_t;
    using Accumulator                        = vfloat32m4_t;
    static constexpr size_t kMaxSlideOutputs = 4;
    static constexpr size_t kMax1xKOutputs   = 4;
    static constexpr size_t kMaxKx1Outputs   = 4;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e16m2(count); }

    static Accumulator Zero(size_t vl) { return __riscv_vfmv_v_f_f32m4(0.0f, vl); }

    static InputVector LoadInput(const Element * source, size_t vl) { return __riscv_vle16_v_f16m2(source, vl); }

    static InputVector LoadWeight(const Element * source, size_t vl) { return __riscv_vle16_v_f16m2(source, vl); }

    static Accumulator LoadBias(const float * source, size_t vl) { return __riscv_vle32_v_f32m4(source, vl); }

    static void StoreAcc(float * destination, Accumulator value, size_t vl) {
        __riscv_vse32_v_f32m4(destination, value, vl);
    }

    static bool HasNonZero(InputVector value, size_t vl) {
        return __riscv_vcpop_m_b8(__riscv_vmfne_vf_f16m2_b8(value, static_cast<_spe_fp16_>(0.0f), vl), vl) != 0;
    }

    static Accumulator Fma(Accumulator acc, InputVector input, InputVector weight, size_t vl) {
        return __riscv_vfwmacc_vv_f32m4(acc, input, weight, vl);
    }

    static Accumulator Clip(Accumulator value, float min_v, float max_v, size_t vl) {
        return __riscv_vfmin_vf_f32m4(__riscv_vfmax_vf_f32m4(value, min_v, vl), max_v, vl);
    }

    static void Store(Element * destination, Accumulator value, size_t vl) {
        __riscv_vse16_v_f16m2(destination, __riscv_vfncvt_f_f_w_f16m2(value, vl), vl);
    }
};

// One unchecked W-block of `outputs` adjacent output columns. Every tap's
// column (owi*sw + j*sw + kwi*dw, j < outputs) is inside the valid window —
// the caller only reaches this block on the interior path. Rows arrive as
// plain pointers: rows[khi] is THIS ohi's row ohi*sh + khi*dh, and `w_base`
// is the block's first input column offset (owi*sw*iw_stride elements).
template <typename Ops, size_t outputs, size_t nb, size_t kh, size_t kw, size_t sw, size_t dh, size_t dw>
__attribute__((noinline)) void ConvBlock(const typename Ops::Element * const * rows,
                                         int64_t                               w_base,
                                         const typename Ops::Element *         weight,
                                         const float *                         bias,
                                         typename Ops::Element *               output,
                                         float                                 min_v,
                                         float                                 max_v,
                                         int64_t                               cin,
                                         int64_t                               iw_stride,
                                         int64_t                               ow_stride) {
    static_assert(outputs == 1 || outputs == 2 || outputs == 4 || outputs == 8);

    const size_t vl      = Ops::SetVl(cin);
    const auto   initial = bias != nullptr ? Ops::LoadBias(bias, vl) : Ops::Zero(vl);
    auto         sum0    = initial;
    auto         sum1    = initial;
    auto         sum2    = initial;
    auto         sum3    = initial;
    auto         sum4    = initial;
    auto         sum5    = initial;
    auto         sum6    = initial;
    auto         sum7    = initial;

    for (size_t khi = 0; khi < kh; ++khi) {
        const typename Ops::Element * row = rows[khi];
        for (size_t kwi = 0; kwi < kw; ++kwi) {
            const auto w = Ops::LoadWeight(weight + (khi * kw + kwi) * nb, vl);
            sum0         = Ops::Fma(sum0, Ops::LoadInput(row + w_base + (kwi * dw + 0 * sw) * iw_stride, vl), w, vl);
            if constexpr (outputs > 1) {
                sum1 = Ops::Fma(sum1, Ops::LoadInput(row + w_base + (kwi * dw + 1 * sw) * iw_stride, vl), w, vl);
            }
            if constexpr (outputs > 2) {
                sum2 = Ops::Fma(sum2, Ops::LoadInput(row + w_base + (kwi * dw + 2 * sw) * iw_stride, vl), w, vl);
                sum3 = Ops::Fma(sum3, Ops::LoadInput(row + w_base + (kwi * dw + 3 * sw) * iw_stride, vl), w, vl);
            }
            if constexpr (outputs > 4) {
                sum4 = Ops::Fma(sum4, Ops::LoadInput(row + w_base + (kwi * dw + 4 * sw) * iw_stride, vl), w, vl);
                sum5 = Ops::Fma(sum5, Ops::LoadInput(row + w_base + (kwi * dw + 5 * sw) * iw_stride, vl), w, vl);
                sum6 = Ops::Fma(sum6, Ops::LoadInput(row + w_base + (kwi * dw + 6 * sw) * iw_stride, vl), w, vl);
                sum7 = Ops::Fma(sum7, Ops::LoadInput(row + w_base + (kwi * dw + 7 * sw) * iw_stride, vl), w, vl);
            }
        }
    }

    Ops::Store(output, Ops::Clip(sum0, min_v, max_v, vl), vl);
    if constexpr (outputs > 1) {
        Ops::Store(output + ow_stride, Ops::Clip(sum1, min_v, max_v, vl), vl);
    }
    if constexpr (outputs > 2) {
        Ops::Store(output + 2 * ow_stride, Ops::Clip(sum2, min_v, max_v, vl), vl);
        Ops::Store(output + 3 * ow_stride, Ops::Clip(sum3, min_v, max_v, vl), vl);
    }
    if constexpr (outputs > 4) {
        Ops::Store(output + 4 * ow_stride, Ops::Clip(sum4, min_v, max_v, vl), vl);
        Ops::Store(output + 5 * ow_stride, Ops::Clip(sum5, min_v, max_v, vl), vl);
        Ops::Store(output + 6 * ow_stride, Ops::Clip(sum6, min_v, max_v, vl), vl);
        Ops::Store(output + 7 * ow_stride, Ops::Clip(sum7, min_v, max_v, vl), vl);
    }
}

// 3x3 s1d1 interior fast path (the A100 vlen=1024 8-output shape): hoist the
// whole [3,3] weight block into registers ONCE per call and preload each row's
// 10 distinct input columns, so an 8-output block issues 30 input loads + 72
// FMAs instead of the generic ConvBlock's 72 input + 9 weight loads. RVV vector
// types cannot sit in C arrays and this toolchain has no tuple types, so every
// register is a named local.
template <typename Ops, size_t nb>
__attribute__((noinline)) void Conv3x3S1D1Fast8(const typename Ops::Element * const * input_rows,
                                                const typename Ops::Element *         weight,
                                                const float *                         bias,
                                                typename Ops::Element *               output,
                                                float                                 min_v,
                                                float                                 max_v,
                                                int64_t                               cin,
                                                int64_t                               oh,
                                                int64_t                               ow,
                                                int64_t                               iw_stride,
                                                int64_t                               oh_stride,
                                                int64_t                               ow_stride) {
    constexpr int64_t kOutputs = 8;
    const size_t      vl       = Ops::SetVl(cin);

    const auto w00 = Ops::LoadWeight(weight + 0 * nb, vl);
    const auto w01 = Ops::LoadWeight(weight + 1 * nb, vl);
    const auto w02 = Ops::LoadWeight(weight + 2 * nb, vl);
    const auto w10 = Ops::LoadWeight(weight + 3 * nb, vl);
    const auto w11 = Ops::LoadWeight(weight + 4 * nb, vl);
    const auto w12 = Ops::LoadWeight(weight + 5 * nb, vl);
    const auto w20 = Ops::LoadWeight(weight + 6 * nb, vl);
    const auto w21 = Ops::LoadWeight(weight + 7 * nb, vl);
    const auto w22 = Ops::LoadWeight(weight + 8 * nb, vl);

    const auto initial = bias != nullptr ? Ops::LoadBias(bias, vl) : Ops::Zero(vl);

// One kernel row (khi): preload the 10 distinct input columns of this 8-output
// block and FMA the kw-wide sliding window into the 8 accumulators.
#define DW3X3_ROW(ROW, W0, W1, W2)                                                \
    {                                                                             \
        const typename Ops::Element * p  = (ROW) + owi * iw_stride;               \
        const auto                    c0 = Ops::LoadInput(p + 0 * iw_stride, vl); \
        const auto                    c1 = Ops::LoadInput(p + 1 * iw_stride, vl); \
        const auto                    c2 = Ops::LoadInput(p + 2 * iw_stride, vl); \
        const auto                    c3 = Ops::LoadInput(p + 3 * iw_stride, vl); \
        const auto                    c4 = Ops::LoadInput(p + 4 * iw_stride, vl); \
        const auto                    c5 = Ops::LoadInput(p + 5 * iw_stride, vl); \
        const auto                    c6 = Ops::LoadInput(p + 6 * iw_stride, vl); \
        const auto                    c7 = Ops::LoadInput(p + 7 * iw_stride, vl); \
        const auto                    c8 = Ops::LoadInput(p + 8 * iw_stride, vl); \
        const auto                    c9 = Ops::LoadInput(p + 9 * iw_stride, vl); \
        __asm__ volatile("" ::: "memory");                                        \
        s0 = Ops::Fma(s0, c0, W0, vl);                                            \
        s1 = Ops::Fma(s1, c1, W0, vl);                                            \
        s2 = Ops::Fma(s2, c2, W0, vl);                                            \
        s3 = Ops::Fma(s3, c3, W0, vl);                                            \
        s4 = Ops::Fma(s4, c4, W0, vl);                                            \
        s5 = Ops::Fma(s5, c5, W0, vl);                                            \
        s6 = Ops::Fma(s6, c6, W0, vl);                                            \
        s7 = Ops::Fma(s7, c7, W0, vl);                                            \
        s0 = Ops::Fma(s0, c1, W1, vl);                                            \
        s1 = Ops::Fma(s1, c2, W1, vl);                                            \
        s2 = Ops::Fma(s2, c3, W1, vl);                                            \
        s3 = Ops::Fma(s3, c4, W1, vl);                                            \
        s4 = Ops::Fma(s4, c5, W1, vl);                                            \
        s5 = Ops::Fma(s5, c6, W1, vl);                                            \
        s6 = Ops::Fma(s6, c7, W1, vl);                                            \
        s7 = Ops::Fma(s7, c8, W1, vl);                                            \
        s0 = Ops::Fma(s0, c2, W2, vl);                                            \
        s1 = Ops::Fma(s1, c3, W2, vl);                                            \
        s2 = Ops::Fma(s2, c4, W2, vl);                                            \
        s3 = Ops::Fma(s3, c5, W2, vl);                                            \
        s4 = Ops::Fma(s4, c6, W2, vl);                                            \
        s5 = Ops::Fma(s5, c7, W2, vl);                                            \
        s6 = Ops::Fma(s6, c8, W2, vl);                                            \
        s7 = Ops::Fma(s7, c9, W2, vl);                                            \
    }

    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        const typename Ops::Element * rows[3] = { input_rows[ohi + 0], input_rows[ohi + 1], input_rows[ohi + 2] };
        typename Ops::Element *       out     = output + ohi * oh_stride;

        int64_t owi = 0;
        for (; owi + kOutputs <= ow; owi += kOutputs) {
            auto s0 = initial, s1 = initial, s2 = initial, s3 = initial;
            auto s4 = initial, s5 = initial, s6 = initial, s7 = initial;

            DW3X3_ROW(rows[0], w00, w01, w02);
            DW3X3_ROW(rows[1], w10, w11, w12);
            DW3X3_ROW(rows[2], w20, w21, w22);

            Ops::Store(out + (owi + 0) * ow_stride, Ops::Clip(s0, min_v, max_v, vl), vl);
            Ops::Store(out + (owi + 1) * ow_stride, Ops::Clip(s1, min_v, max_v, vl), vl);
            Ops::Store(out + (owi + 2) * ow_stride, Ops::Clip(s2, min_v, max_v, vl), vl);
            Ops::Store(out + (owi + 3) * ow_stride, Ops::Clip(s3, min_v, max_v, vl), vl);
            Ops::Store(out + (owi + 4) * ow_stride, Ops::Clip(s4, min_v, max_v, vl), vl);
            Ops::Store(out + (owi + 5) * ow_stride, Ops::Clip(s5, min_v, max_v, vl), vl);
            Ops::Store(out + (owi + 6) * ow_stride, Ops::Clip(s6, min_v, max_v, vl), vl);
            Ops::Store(out + (owi + 7) * ow_stride, Ops::Clip(s7, min_v, max_v, vl), vl);
        }
        // Tail columns ride the single-output ConvBlock (weight re-load per tail
        // column is negligible).
        for (; owi < ow; ++owi) {
            ConvBlock<Ops, 1, nb, 3, 3, 1, 1, 1>(rows, owi * iw_stride, weight, bias, out + owi * ow_stride, min_v,
                                                 max_v, cin, iw_stride, ow_stride);
        }
    }

#undef DW3X3_ROW
}

// The column cascade over [owi_begin, owi_end): the unchecked multi-output
// ConvBlocks from an arbitrary start column. `rows` are THIS output row's taps
// (all non-null, caller-checked) already REBASED to window column 0
// (row - valid_w_begin*iw_stride), so the window-absolute offsets ConvBlock
// computes land at or after the row base for every dense column.
template <typename Ops, size_t max_outputs, size_t nb, size_t kh, size_t kw, size_t sw, size_t dh, size_t dw>
void ConvFastColumns(const typename Ops::Element * const * rows,
                     int64_t                               owi_begin,
                     int64_t                               owi_end,
                     const typename Ops::Element *         weight,
                     const float *                         bias,
                     typename Ops::Element *               row_output,
                     float                                 min_v,
                     float                                 max_v,
                     int64_t                               cin,
                     int64_t                               iw_stride,
                     int64_t                               ow_stride) {
    static_assert(max_outputs == 2 || max_outputs == 4 || max_outputs == 8);
    int64_t owi = owi_begin;
    while (owi + max_outputs <= owi_end) {
        ConvBlock<Ops, max_outputs, nb, kh, kw, sw, dh, dw>(rows, owi * sw * iw_stride, weight, bias,
                                                            row_output + owi * ow_stride, min_v, max_v, cin, iw_stride,
                                                            ow_stride);
        owi += max_outputs;
    }
    if constexpr (max_outputs == 8) {
        if (owi + 4 <= owi_end) {
            ConvBlock<Ops, 4, nb, kh, kw, sw, dh, dw>(rows, owi * sw * iw_stride, weight, bias,
                                                      row_output + owi * ow_stride, min_v, max_v, cin, iw_stride,
                                                      ow_stride);
            owi += 4;
        }
    }
    if (owi + 2 <= owi_end) {
        ConvBlock<Ops, 2, nb, kh, kw, sw, dh, dw>(rows, owi * sw * iw_stride, weight, bias,
                                                  row_output + owi * ow_stride, min_v, max_v, cin, iw_stride,
                                                  ow_stride);
        owi += 2;
    }
    if (owi < owi_end) {
        ConvBlock<Ops, 1, nb, kh, kw, sw, dh, dw>(rows, owi * sw * iw_stride, weight, bias,
                                                  row_output + owi * ow_stride, min_v, max_v, cin, iw_stride,
                                                  ow_stride);
    }
}

// Smallest kwi with `owi*sw + kwi*dw >= bound` (dw > 0), clamped into [0, kw].
inline int64_t TapLower(int64_t bound, int64_t w, int64_t dw, int64_t kw) {
    const int64_t num = bound - w;
    const int64_t k   = num >= 0 ? (num + dw - 1) / dw : -((-num) / dw);
    return k < 0 ? 0 : (k > kw ? kw : k);
}

// The interior fast path: the row table is fully valid, so the W loop runs the
// v1 merged ConvBlocks with zero bounds checks. Row pointers for the current
// output row are hoisted into a small array once (§10.4).
template <typename Ops, size_t max_outputs, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw>
void ConvFast(const typename Ops::Element * const * input_rows,
              const typename Ops::Element *         weight,
              const float *                         bias,
              typename Ops::Element *               output,
              float                                 min_v,
              float                                 max_v,
              int64_t                               cin,
              int64_t                               oh,
              int64_t                               ow,
              int64_t                               iw_stride,
              int64_t                               oh_stride,
              int64_t                               ow_stride) {
    static_assert(max_outputs == 2 || max_outputs == 4 || max_outputs == 8);

    if constexpr (std::is_same<typename Ops::Element, float>::value && max_outputs == 8 && kh == 3 && kw == 3 &&
                  sh == 1 && sw == 1 && dh == 1 && dw == 1) {
        Conv3x3S1D1Fast8<Ops, nb>(input_rows, weight, bias, output, min_v, max_v, cin, oh, ow, iw_stride, oh_stride,
                                  ow_stride);
        return;
    }

    const typename Ops::Element * rows[kh];
    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        for (size_t khi = 0; khi < kh; ++khi) {
            rows[khi] = input_rows[ohi * sh + khi * dh];
        }
        ConvFastColumns<Ops, max_outputs, nb, kh, kw, sw, dh, dw>(rows, 0, ow, weight, bias, output + ohi * oh_stride,
                                                                  min_v, max_v, cin, iw_stride, ow_stride);
    }
}

// The checked per-column body for ONE output row over [owi_begin, owi_end):
// the valid kwi range per (khi, owi) follows arithmetically from
// [valid_w_begin, valid_w_end) — the khi loop unrolls (kh is a template
// parameter) and the kwi loop addresses the row and its weight directly, so
// no tap array or dependent load chain sits between the validity check and
// the vector FMA. rows[khi] may be null (image-padding row). `pad` is the
// per-input-channel window fill value (may be null = literal zero): every
// image-padding tap (null row, or kwi outside the valid range) contributes
// pad[c] * w instead of nothing.
template <typename Ops, size_t nb, size_t kh, size_t kw, size_t sw, size_t dh, size_t dw>
void ConvEdgeColumns(const typename Ops::Element * const * rows,
                     const typename Ops::Element *         weight,
                     const float *                         bias,
                     int64_t                               valid_w_begin,
                     int64_t                               valid_w_end,
                     int64_t                               iw_stride,
                     int64_t                               cin,
                     int64_t                               owi_begin,
                     int64_t                               owi_end,
                     typename Ops::Element *               out_row,
                     float                                 min_v,
                     float                                 max_v,
                     int64_t                               ow_stride,
                     const typename Ops::Element *         pad) {
    for (int64_t owi = owi_begin; owi < owi_end; ++owi) {
        const int64_t w   = owi * static_cast<int64_t>(sw);
        auto *        out = out_row + owi * ow_stride;
        for (int64_t channel = 0; channel < cin;) {
            const size_t vl  = Ops::SetVl(cin - channel);
            auto         sum = bias != nullptr ? Ops::LoadBias(bias + channel, vl) : Ops::Zero(vl);
            for (size_t khi = 0; khi < kh; ++khi) {
                const auto * row       = rows[khi];
                const auto * weight_kh = weight + static_cast<int64_t>(khi * kw) * nb;
                if (row == nullptr) {
                    if (pad != nullptr) {
                        // Fully padded row: every tap takes the fill value.
                        for (size_t kwi = 0; kwi < kw; ++kwi) {
                            sum = Ops::Fma(sum, Ops::LoadInput(pad + channel, vl),
                                           Ops::LoadWeight(weight_kh + kwi * nb + channel, vl), vl);
                        }
                    }
                    continue;
                }
                const int64_t k_lo     = TapLower(valid_w_begin, w, dw, kw);
                const int64_t k_hi     = TapLower(valid_w_end, w, dw, kw);
                const auto *  row_base = row - valid_w_begin * iw_stride;
                if (pad != nullptr) {
                    for (int64_t kwi = 0; kwi < k_lo; ++kwi) {
                        sum = Ops::Fma(sum, Ops::LoadInput(pad + channel, vl),
                                       Ops::LoadWeight(weight_kh + kwi * nb + channel, vl), vl);
                    }
                }
                for (int64_t kwi = k_lo; kwi < k_hi; ++kwi) {
                    sum = Ops::Fma(sum, Ops::LoadInput(row_base + (w + kwi * dw) * iw_stride + channel, vl),
                                   Ops::LoadWeight(weight_kh + kwi * nb + channel, vl), vl);
                }
                if (pad != nullptr) {
                    for (int64_t kwi = k_hi; kwi < static_cast<int64_t>(kw); ++kwi) {
                        sum = Ops::Fma(sum, Ops::LoadInput(pad + channel, vl),
                                       Ops::LoadWeight(weight_kh + kwi * nb + channel, vl), vl);
                    }
                }
            }
            Ops::Store(out + channel, Ops::Clip(sum, min_v, max_v, vl), vl);
            channel += static_cast<int64_t>(vl);
        }
    }
}

// Interior test (design §10.2): every accessed row pointer non-null AND the
// whole W span valid. The row requirement derives from the call's OUTPUT ROW
// count (oh) and the column requirement from its output width (ow) — deriving
// rows from ow (the historical copy-paste) misroutes every oh != ow call to
// the edge path, which is every oh==1 wide call the compiler emits and every
// multi-row call with a wider W block.
template <typename T, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw>
inline bool WindowFullyValid(const T * const * input_rows,
                             int64_t           input_row_count,
                             int64_t           valid_w_begin,
                             int64_t           valid_w_end,
                             int64_t           oh,
                             int64_t           ow) {
    if (valid_w_begin != 0) {
        return false;
    }
    const int64_t required_rows = (0 < oh ? (oh - 1) : 0) * static_cast<int64_t>(sh) +
                                  (static_cast<int64_t>(kh) - 1) * static_cast<int64_t>(dh) + 1;
    const int64_t required_w = (0 < ow ? (ow - 1) : 0) * static_cast<int64_t>(sw) +
                               (static_cast<int64_t>(kw) - 1) * static_cast<int64_t>(dw) + 1;
    if (input_row_count < required_rows || valid_w_end < required_w) {
        return false;
    }
    for (int64_t r = 0; r < required_rows; ++r) {
        if (input_rows[r] == nullptr) {
            return false;
        }
    }
    return true;
}

// Compacted valid-row ConvBlock for non-unit-stride / dilated geometries on
// rows that may have top/bottom null rows (with null-row pad contribution
// already folded into `init_ptr`).
template <typename Ops, size_t outputs, size_t kw, size_t sw, size_t dw>
__attribute__((noinline)) void ConvBlockValidRows(const typename Ops::Element * const * vrows,
                                                  const typename Ops::Element * const * vweights,
                                                  int64_t                               vcount,
                                                  int64_t                               nb,
                                                  int64_t                               col_off,
                                                  const float *                         init_ptr,
                                                  typename Ops::Element *               output,
                                                  float                                 min_v,
                                                  float                                 max_v,
                                                  size_t                                vl,
                                                  int64_t                               iw_stride,
                                                  int64_t                               ow_stride) {
    static_assert(outputs == 1 || outputs == 2 || outputs == 4 || outputs == 8);

    const auto initial = init_ptr != nullptr ? Ops::LoadBias(init_ptr, vl) : Ops::Zero(vl);
    auto       sum0    = initial;
    auto       sum1    = initial;
    auto       sum2    = initial;
    auto       sum3    = initial;
    auto       sum4    = initial;
    auto       sum5    = initial;
    auto       sum6    = initial;
    auto       sum7    = initial;

    for (int64_t r = 0; r < vcount; ++r) {
        const typename Ops::Element * row = vrows[r] + col_off;
        const typename Ops::Element * wp  = vweights[r];
        for (size_t kwi = 0; kwi < kw; ++kwi) {
            const auto w = Ops::LoadWeight(wp + kwi * nb, vl);
            sum0         = Ops::Fma(sum0, Ops::LoadInput(row + (kwi * dw + 0 * sw) * iw_stride, vl), w, vl);
            if constexpr (outputs > 1) {
                sum1 = Ops::Fma(sum1, Ops::LoadInput(row + (kwi * dw + 1 * sw) * iw_stride, vl), w, vl);
            }
            if constexpr (outputs > 2) {
                sum2 = Ops::Fma(sum2, Ops::LoadInput(row + (kwi * dw + 2 * sw) * iw_stride, vl), w, vl);
                sum3 = Ops::Fma(sum3, Ops::LoadInput(row + (kwi * dw + 3 * sw) * iw_stride, vl), w, vl);
            }
            if constexpr (outputs > 4) {
                sum4 = Ops::Fma(sum4, Ops::LoadInput(row + (kwi * dw + 4 * sw) * iw_stride, vl), w, vl);
                sum5 = Ops::Fma(sum5, Ops::LoadInput(row + (kwi * dw + 5 * sw) * iw_stride, vl), w, vl);
                sum6 = Ops::Fma(sum6, Ops::LoadInput(row + (kwi * dw + 6 * sw) * iw_stride, vl), w, vl);
                sum7 = Ops::Fma(sum7, Ops::LoadInput(row + (kwi * dw + 7 * sw) * iw_stride, vl), w, vl);
            }
        }
    }

    Ops::Store(output, Ops::Clip(sum0, min_v, max_v, vl), vl);
    if constexpr (outputs > 1) {
        Ops::Store(output + ow_stride, Ops::Clip(sum1, min_v, max_v, vl), vl);
    }
    if constexpr (outputs > 2) {
        Ops::Store(output + 2 * ow_stride, Ops::Clip(sum2, min_v, max_v, vl), vl);
        Ops::Store(output + 3 * ow_stride, Ops::Clip(sum3, min_v, max_v, vl), vl);
    }
    if constexpr (outputs > 4) {
        Ops::Store(output + 4 * ow_stride, Ops::Clip(sum4, min_v, max_v, vl), vl);
        Ops::Store(output + 5 * ow_stride, Ops::Clip(sum5, min_v, max_v, vl), vl);
        Ops::Store(output + 6 * ow_stride, Ops::Clip(sum6, min_v, max_v, vl), vl);
        Ops::Store(output + 7 * ow_stride, Ops::Clip(sum7, min_v, max_v, vl), vl);
    }
}

template <typename Ops, size_t max_outputs, size_t kw, size_t sw, size_t dw>
void ConvFastColumnsValidRows(const typename Ops::Element * const * vrows,
                              const typename Ops::Element * const * vweights,
                              int64_t                               vcount,
                              int64_t                               nb,
                              int64_t                               valid_w_begin,
                              int64_t                               owi_begin,
                              int64_t                               owi_end,
                              const float *                         init_ptr,
                              typename Ops::Element *               row_output,
                              float                                 min_v,
                              float                                 max_v,
                              size_t                                vl,
                              int64_t                               iw_stride,
                              int64_t                               ow_stride) {
    static_assert(max_outputs == 2 || max_outputs == 4 || max_outputs == 8);
    int64_t owi = owi_begin;
    while (owi + static_cast<int64_t>(max_outputs) <= owi_end) {
        ConvBlockValidRows<Ops, max_outputs, kw, sw, dw>(
            vrows, vweights, vcount, nb, (owi * static_cast<int64_t>(sw) - valid_w_begin) * iw_stride, init_ptr,
            row_output + owi * ow_stride, min_v, max_v, vl, iw_stride, ow_stride);
        owi += static_cast<int64_t>(max_outputs);
    }
    if constexpr (max_outputs == 8) {
        if (owi + 4 <= owi_end) {
            ConvBlockValidRows<Ops, 4, kw, sw, dw>(
                vrows, vweights, vcount, nb, (owi * static_cast<int64_t>(sw) - valid_w_begin) * iw_stride, init_ptr,
                row_output + owi * ow_stride, min_v, max_v, vl, iw_stride, ow_stride);
            owi += 4;
        }
    }
    if (owi + 2 <= owi_end) {
        ConvBlockValidRows<Ops, 2, kw, sw, dw>(vrows, vweights, vcount, nb,
                                               (owi * static_cast<int64_t>(sw) - valid_w_begin) * iw_stride, init_ptr,
                                               row_output + owi * ow_stride, min_v, max_v, vl, iw_stride, ow_stride);
        owi += 2;
    }
    if (owi < owi_end) {
        ConvBlockValidRows<Ops, 1, kw, sw, dw>(vrows, vweights, vcount, nb,
                                               (owi * static_cast<int64_t>(sw) - valid_w_begin) * iw_stride, init_ptr,
                                               row_output + owi * ow_stride, min_v, max_v, vl, iw_stride, ow_stride);
    }
}

// Zero-spill horizontal sliding-window inner kernels for sw == 1 && dw == 1
// (K in {3, 5, 7}). Each valid row preloads `outputs` input vectors into a
// compile-time rotated register ring and double-buffers weight loads across
// independent accumulator FMAs (zero register spills, zero vmv shifts, zero
// reads past p + (outputs + K - 2) * iw_stride).
//
// Register allocation (independent of VLEN, works on both K1 VLEN=256 and K3 VLEN=1024):
//   - F16Mf2M1 (8 outputs): v0..v7 acc (8), v16..v23 ring (8), v24..v25 weights (2) = 18 regs
//   - F16M1M2  (8 outputs): v0,2..14 acc (16), v16..v23 ring (8), v24..v25 weights (2) = 26 regs
//   - F16M2M4  (4 outputs): v0,4,8,12 acc (16), v16,18,20,22 ring (8), v24,26 weights (4) = 28 regs
//   - F32M1    (8 outputs): v0..v7 acc (8), v16..v23 ring (8), v24..v25 weights (2) = 18 regs
//   - F32M2    (4 outputs): v0,2,4,6 acc (8), v16,18,20,22 ring (8), v24,26 weights (4) = 20 regs
#define DW_SLIDE8_STEP(FMA, LD, WCUR, WNEXT, R0, R1, R2, R3, R4, R5, R6, R7, ADVANCE_PTRS)                        \
    LD " " WNEXT ", (t1)\n\t" ADVANCE_PTRS FMA " " DW_A0 ", " R0 ", " WCUR "\n\t" FMA " " DW_A1 ", " R1 ", " WCUR \
       "\n\t" FMA " " DW_A2 ", " R2 ", " WCUR "\n\t" FMA " " DW_A3 ", " R3 ", " WCUR "\n\t" LD " " R0             \
       ", (t0)\n\t"                                                                                               \
       "add t0, t0, %[iwb]\n\t" FMA " " DW_A4 ", " R4 ", " WCUR "\n\t" FMA " " DW_A5 ", " R5 ", " WCUR "\n\t" FMA \
       " " DW_A6 ", " R6 ", " WCUR "\n\t" FMA " " DW_A7 ", " R7 ", " WCUR "\n\t"

#define DW_SLIDE8_LAST_PRELOAD(FMA, LD, WCUR, WNEXT, R0, R1, R2, R3, R4, R5, R6, R7)                                  \
    LD " " WNEXT ", (t1)\n\t" FMA " " DW_A0 ", " R0 ", " WCUR "\n\t" FMA " " DW_A1 ", " R1 ", " WCUR "\n\t" FMA       \
       " " DW_A2 ", " R2 ", " WCUR "\n\t" FMA " " DW_A3 ", " R3 ", " WCUR "\n\t" LD " " R0 ", (t0)\n\t" FMA " " DW_A4 \
       ", " R4 ", " WCUR "\n\t" FMA " " DW_A5 ", " R5 ", " WCUR "\n\t" FMA " " DW_A6 ", " R6 ", " WCUR "\n\t" FMA     \
       " " DW_A7 ", " R7 ", " WCUR "\n\t"

#define DW_SLIDE8_FINAL(FMA, WCUR, R0, R1, R2, R3, R4, R5, R6, R7)                                                 \
    FMA " " DW_A0 ", " R0 ", " WCUR "\n\t" FMA " " DW_A1 ", " R1 ", " WCUR "\n\t" FMA " " DW_A2 ", " R2 ", " WCUR  \
        "\n\t" FMA " " DW_A3 ", " R3 ", " WCUR "\n\t" FMA " " DW_A4 ", " R4 ", " WCUR "\n\t" FMA " " DW_A5 ", " R5 \
        ", " WCUR "\n\t" FMA " " DW_A6 ", " R6 ", " WCUR "\n\t" FMA " " DW_A7 ", " R7 ", " WCUR "\n\t"

#define DW_SLIDE8_BODY_K3(FMA, LD)                                                                        \
    DW_SLIDE8_STEP(FMA, LD, "v24", "v25", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",         \
                   "add t1, t1, %[nbb]\n\t")                                                              \
    DW_SLIDE8_LAST_PRELOAD(FMA, LD, "v25", "v24", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v16") \
    DW_SLIDE8_FINAL(FMA, "v24", "v18", "v19", "v20", "v21", "v22", "v23", "v16", "v17")

#define DW_SLIDE8_BODY_K5(FMA, LD)                                                                        \
    DW_SLIDE8_STEP(FMA, LD, "v24", "v25", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",         \
                   "add t1, t1, %[nbb]\n\t")                                                              \
    DW_SLIDE8_STEP(FMA, LD, "v25", "v24", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v16",         \
                   "add t1, t1, %[nbb]\n\t")                                                              \
    DW_SLIDE8_STEP(FMA, LD, "v24", "v25", "v18", "v19", "v20", "v21", "v22", "v23", "v16", "v17",         \
                   "add t1, t1, %[nbb]\n\t")                                                              \
    DW_SLIDE8_LAST_PRELOAD(FMA, LD, "v25", "v24", "v19", "v20", "v21", "v22", "v23", "v16", "v17", "v18") \
    DW_SLIDE8_FINAL(FMA, "v24", "v20", "v21", "v22", "v23", "v16", "v17", "v18", "v19")

#define DW_SLIDE8_BODY_K7(FMA, LD)                                                                        \
    DW_SLIDE8_STEP(FMA, LD, "v24", "v25", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",         \
                   "add t1, t1, %[nbb]\n\t")                                                              \
    DW_SLIDE8_STEP(FMA, LD, "v25", "v24", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v16",         \
                   "add t1, t1, %[nbb]\n\t")                                                              \
    DW_SLIDE8_STEP(FMA, LD, "v24", "v25", "v18", "v19", "v20", "v21", "v22", "v23", "v16", "v17",         \
                   "add t1, t1, %[nbb]\n\t")                                                              \
    DW_SLIDE8_STEP(FMA, LD, "v25", "v24", "v19", "v20", "v21", "v22", "v23", "v16", "v17", "v18",         \
                   "add t1, t1, %[nbb]\n\t")                                                              \
    DW_SLIDE8_STEP(FMA, LD, "v24", "v25", "v20", "v21", "v22", "v23", "v16", "v17", "v18", "v19",         \
                   "add t1, t1, %[nbb]\n\t")                                                              \
    DW_SLIDE8_LAST_PRELOAD(FMA, LD, "v25", "v24", "v21", "v22", "v23", "v16", "v17", "v18", "v19", "v20") \
    DW_SLIDE8_FINAL(FMA, "v24", "v22", "v23", "v16", "v17", "v18", "v19", "v20", "v21")

#define DW_SLIDE4_STEP(FMA, LD, WCUR, WNEXT, R0, R1, R2, R3, ADVANCE_W)                                        \
    LD " " WNEXT ", (t1)\n\t" ADVANCE_W FMA " " DW_B0 ", " R0 ", " WCUR "\n\t" FMA " " DW_B1 ", " R1 ", " WCUR \
       "\n\t" LD " " R0                                                                                        \
       ", (t0)\n\t"                                                                                            \
       "add t0, t0, %[iwb]\n\t" FMA " " DW_B2 ", " R2 ", " WCUR "\n\t" FMA " " DW_B3 ", " R3 ", " WCUR "\n\t"

#define DW_SLIDE4_LAST_PRELOAD(FMA, LD, WCUR, WNEXT, R0, R1, R2, R3)                                                  \
    LD " " WNEXT ", (t1)\n\t" FMA " " DW_B0 ", " R0 ", " WCUR "\n\t" FMA " " DW_B1 ", " R1 ", " WCUR "\n\t" LD " " R0 \
       ", (t0)\n\t" FMA " " DW_B2 ", " R2 ", " WCUR "\n\t" FMA " " DW_B3 ", " R3 ", " WCUR "\n\t"

#define DW_SLIDE4_FINAL(FMA, WCUR, R0, R1, R2, R3)                                                                \
    FMA " " DW_B0 ", " R0 ", " WCUR "\n\t" FMA " " DW_B1 ", " R1 ", " WCUR "\n\t" FMA " " DW_B2 ", " R2 ", " WCUR \
        "\n\t" FMA " " DW_B3 ", " R3 ", " WCUR "\n\t"

#define DW_SLIDE4_BODY_K3(FMA, LD)                                                              \
    DW_SLIDE4_STEP(FMA, LD, "v24", "v26", "v16", "v18", "v20", "v22", "add t1, t1, %[nbb]\n\t") \
    DW_SLIDE4_LAST_PRELOAD(FMA, LD, "v26", "v24", "v18", "v20", "v22", "v16")                   \
    DW_SLIDE4_FINAL(FMA, "v24", "v20", "v22", "v16", "v18")

#define DW_SLIDE4_BODY_K5(FMA, LD)                                                              \
    DW_SLIDE4_STEP(FMA, LD, "v24", "v26", "v16", "v18", "v20", "v22", "add t1, t1, %[nbb]\n\t") \
    DW_SLIDE4_STEP(FMA, LD, "v26", "v24", "v18", "v20", "v22", "v16", "add t1, t1, %[nbb]\n\t") \
    DW_SLIDE4_STEP(FMA, LD, "v24", "v26", "v20", "v22", "v16", "v18", "add t1, t1, %[nbb]\n\t") \
    DW_SLIDE4_LAST_PRELOAD(FMA, LD, "v26", "v24", "v22", "v16", "v18", "v20")                   \
    DW_SLIDE4_FINAL(FMA, "v24", "v16", "v18", "v20", "v22")

#define DW_SLIDE4_BODY_K7(FMA, LD)                                                              \
    DW_SLIDE4_STEP(FMA, LD, "v24", "v26", "v16", "v18", "v20", "v22", "add t1, t1, %[nbb]\n\t") \
    DW_SLIDE4_STEP(FMA, LD, "v26", "v24", "v18", "v20", "v22", "v16", "add t1, t1, %[nbb]\n\t") \
    DW_SLIDE4_STEP(FMA, LD, "v24", "v26", "v20", "v22", "v16", "v18", "add t1, t1, %[nbb]\n\t") \
    DW_SLIDE4_STEP(FMA, LD, "v26", "v24", "v22", "v16", "v18", "v20", "add t1, t1, %[nbb]\n\t") \
    DW_SLIDE4_STEP(FMA, LD, "v24", "v26", "v16", "v18", "v20", "v22", "add t1, t1, %[nbb]\n\t") \
    DW_SLIDE4_LAST_PRELOAD(FMA, LD, "v26", "v24", "v18", "v20", "v22", "v16")                   \
    DW_SLIDE4_FINAL(FMA, "v24", "v20", "v22", "v16", "v18")

#define DEFINE_DW_ASM_SLIDE8_F16(FN_NAME, IN_LMUL, ACC_LMUL, VMV_ACC)                                             \
    template <size_t kw>                                                                                          \
    __attribute__((noinline)) void FN_NAME(const _spe_fp16_ * const * vrows, const _spe_fp16_ * const * vweights, \
                                           int64_t vcount, int64_t nb, int64_t blocks, int64_t col_off0,          \
                                           int64_t iw_stride, const float * init_ptr, _spe_fp16_ * out_ptr,       \
                                           float min_v, float max_v, int64_t ow_stride, size_t vl) {              \
        static_assert(kw == 3 || kw == 5 || kw == 7);                                                             \
        const int64_t iw_bytes  = iw_stride * 2;                                                                  \
        const int64_t ow_bytes  = ow_stride * 2;                                                                  \
        const int64_t col_bytes = col_off0 * 2;                                                                   \
        const int64_t nb_bytes  = nb * 2;                                                                         \
        for (int64_t blk = 0; blk < blocks; ++blk) {                                                              \
            const int64_t              cur_col_b = col_bytes + blk * 8 * iw_bytes;                                \
            uint8_t *                  outp      = reinterpret_cast<uint8_t *>(out_ptr) + blk * 8 * ow_bytes;     \
            const _spe_fp16_ * const * rp        = vrows;                                                         \
            const _spe_fp16_ * const * wp        = vweights;                                                      \
            int64_t                    rc        = vcount;                                                        \
            if constexpr (kw == 3) {                                                                              \
                DW_F16_SLIDE8_ASM(IN_LMUL, ACC_LMUL, VMV_ACC, DW_SLIDE8_BODY_K3("vfwmacc.vv", "vle16.v"));        \
            } else if constexpr (kw == 5) {                                                                       \
                DW_F16_SLIDE8_ASM(IN_LMUL, ACC_LMUL, VMV_ACC, DW_SLIDE8_BODY_K5("vfwmacc.vv", "vle16.v"));        \
            } else {                                                                                              \
                DW_F16_SLIDE8_ASM(IN_LMUL, ACC_LMUL, VMV_ACC, DW_SLIDE8_BODY_K7("vfwmacc.vv", "vle16.v"));        \
            }                                                                                                     \
        }                                                                                                         \
    }

#define DW_F16_SLIDE8_ASM(IN_LMUL, ACC_LMUL, VMV_ACC, BODY)                                                            \
    __asm__ volatile("vsetvli zero, %[vl], e32, " ACC_LMUL                                                             \
                     ", ta, ma\n\t"                                                                                    \
                     "beqz %[init], 1f\n\t"                                                                            \
                     "vle32.v " DW_A0                                                                                  \
                     ", (%[init])\n\t"                                                                                 \
                     "j 2f\n\t"                                                                                        \
                     "1:\n\t"                                                                                          \
                     "vmv.v.i " DW_A0                                                                                  \
                     ", 0\n\t"                                                                                         \
                     "2:\n\t" VMV_ACC " " DW_A1 ", " DW_A0 "\n\t" VMV_ACC " " DW_A2 ", " DW_A0 "\n\t" VMV_ACC          \
                     " " DW_A3 ", " DW_A0 "\n\t" VMV_ACC " " DW_A4 ", " DW_A0 "\n\t" VMV_ACC " " DW_A5 ", " DW_A0      \
                     "\n\t" VMV_ACC " " DW_A6 ", " DW_A0 "\n\t" VMV_ACC " " DW_A7 ", " DW_A0                           \
                     "\n\t"                                                                                            \
                     "vsetvli zero, %[vl], e16, " IN_LMUL                                                              \
                     ", ta, ma\n\t"                                                                                    \
                     "3:\n\t"                                                                                          \
                     "ld t0, 0(%[rp])\n\tld t1, 0(%[wp])\n\tadd t0, t0, %[colb]\n\t"                                   \
                     "addi %[rp], %[rp], 8\n\taddi %[wp], %[wp], 8\n\t"                                                \
                     "vle16.v v16, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                     \
                     "vle16.v v24, (t1)\n\tadd t1, t1, %[nbb]\n\t"                                                     \
                     "vle16.v v17, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                     \
                     "vle16.v v18, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                     \
                     "vle16.v v19, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                     \
                     "vle16.v v20, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                     \
                     "vle16.v v21, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                     \
                     "vle16.v v22, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                     \
                     "vle16.v v23, (t0)\n\tadd t0, t0, %[iwb]\n\t" BODY                                                \
                     "addi %[rc], %[rc], -1\n\tbnez %[rc], 3b\n\t"                                                     \
                     "vsetvli zero, %[vl], e32, " ACC_LMUL                                                             \
                     ", ta, ma\n\t"                                                                                    \
                     "vfmax.vf " DW_A0 ", " DW_A0 ", %[lo]\n\tvfmin.vf " DW_A0 ", " DW_A0                              \
                     ", %[hi]\n\t"                                                                                     \
                     "vfmax.vf " DW_A1 ", " DW_A1 ", %[lo]\n\tvfmin.vf " DW_A1 ", " DW_A1                              \
                     ", %[hi]\n\t"                                                                                     \
                     "vfmax.vf " DW_A2 ", " DW_A2 ", %[lo]\n\tvfmin.vf " DW_A2 ", " DW_A2                              \
                     ", %[hi]\n\t"                                                                                     \
                     "vfmax.vf " DW_A3 ", " DW_A3 ", %[lo]\n\tvfmin.vf " DW_A3 ", " DW_A3                              \
                     ", %[hi]\n\t"                                                                                     \
                     "vfmax.vf " DW_A4 ", " DW_A4 ", %[lo]\n\tvfmin.vf " DW_A4 ", " DW_A4                              \
                     ", %[hi]\n\t"                                                                                     \
                     "vfmax.vf " DW_A5 ", " DW_A5 ", %[lo]\n\tvfmin.vf " DW_A5 ", " DW_A5                              \
                     ", %[hi]\n\t"                                                                                     \
                     "vfmax.vf " DW_A6 ", " DW_A6 ", %[lo]\n\tvfmin.vf " DW_A6 ", " DW_A6                              \
                     ", %[hi]\n\t"                                                                                     \
                     "vfmax.vf " DW_A7 ", " DW_A7 ", %[lo]\n\tvfmin.vf " DW_A7 ", " DW_A7                              \
                     ", %[hi]\n\t"                                                                                     \
                     "vsetvli zero, %[vl], e16, " IN_LMUL                                                              \
                     ", ta, ma\n\t"                                                                                    \
                     "vfncvt.f.f.w v16, " DW_A0                                                                        \
                     "\n\tvse16.v v16, (%[outp])\n\tadd %[outp], %[outp], %[owb]\n\t"                                  \
                     "vfncvt.f.f.w v17, " DW_A1                                                                        \
                     "\n\tvse16.v v17, (%[outp])\n\tadd %[outp], %[outp], %[owb]\n\t"                                  \
                     "vfncvt.f.f.w v18, " DW_A2                                                                        \
                     "\n\tvse16.v v18, (%[outp])\n\tadd %[outp], %[outp], %[owb]\n\t"                                  \
                     "vfncvt.f.f.w v19, " DW_A3                                                                        \
                     "\n\tvse16.v v19, (%[outp])\n\tadd %[outp], %[outp], %[owb]\n\t"                                  \
                     "vfncvt.f.f.w v20, " DW_A4                                                                        \
                     "\n\tvse16.v v20, (%[outp])\n\tadd %[outp], %[outp], %[owb]\n\t"                                  \
                     "vfncvt.f.f.w v21, " DW_A5                                                                        \
                     "\n\tvse16.v v21, (%[outp])\n\tadd %[outp], %[outp], %[owb]\n\t"                                  \
                     "vfncvt.f.f.w v22, " DW_A6                                                                        \
                     "\n\tvse16.v v22, (%[outp])\n\tadd %[outp], %[outp], %[owb]\n\t"                                  \
                     "vfncvt.f.f.w v23, " DW_A7 "\n\tvse16.v v23, (%[outp])\n\t"                                       \
                     : [rp] "+&r"(rp), [wp] "+&r"(wp), [rc] "+&r"(rc), [outp] "+&r"(outp)                              \
                     : [vl] "r"(vl), [init] "r"(init_ptr), [colb] "r"(cur_col_b), [iwb] "r"(iw_bytes),                 \
                       [owb] "r"(ow_bytes), [nbb] "r"(nb_bytes), [lo] "f"(min_v), [hi] "f"(max_v)                      \
                     : "t0", "t1", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", \
                       "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24",      \
                       "v25")

#define DW_A0 "v0"
#define DW_A1 "v1"
#define DW_A2 "v2"
#define DW_A3 "v3"
#define DW_A4 "v4"
#define DW_A5 "v5"
#define DW_A6 "v6"
#define DW_A7 "v7"
DEFINE_DW_ASM_SLIDE8_F16(AsmSlide8F16Mf2M1, "mf2", "m1", "vmv1r.v")

template <size_t kw>
__attribute__((noinline)) void AsmSlide8F32M1(const float * const * vrows,
                                              const float * const * vweights,
                                              int64_t               vcount,
                                              int64_t               nb,
                                              int64_t               blocks,
                                              int64_t               col_off0,
                                              int64_t               iw_stride,
                                              const float *         init_ptr,
                                              float *               out_ptr,
                                              float                 min_v,
                                              float                 max_v,
                                              int64_t               ow_stride,
                                              size_t                vl) {
    static_assert(kw == 3 || kw == 5 || kw == 7);
    const int64_t iw_bytes  = iw_stride * 4;
    const int64_t ow_bytes  = ow_stride * 4;
    const int64_t col_bytes = col_off0 * 4;
    const int64_t nb_bytes  = nb * 4;
    for (int64_t blk = 0; blk < blocks; ++blk) {
        const int64_t         cur_col_b = col_bytes + blk * 8 * iw_bytes;
        uint8_t *             outp      = reinterpret_cast<uint8_t *>(out_ptr) + blk * 8 * ow_bytes;
        const float * const * rp        = vrows;
        const float * const * wp        = vweights;
        int64_t               rc        = vcount;
#define DW_F32_SLIDE8_ASM(BODY)                                                                                    \
    __asm__ volatile(                                                                                              \
        "vsetvli zero, %[vl], e32, m1, ta, ma\n\t"                                                                 \
        "beqz %[init], 1f\n\t"                                                                                     \
        "vle32.v v0, (%[init])\n\t"                                                                                \
        "j 2f\n\t"                                                                                                 \
        "1:\n\t"                                                                                                   \
        "vmv.v.i v0, 0\n\t"                                                                                        \
        "2:\n\t"                                                                                                   \
        "vmv1r.v v1, v0\n\tvmv1r.v v2, v0\n\tvmv1r.v v3, v0\n\t"                                                   \
        "vmv1r.v v4, v0\n\tvmv1r.v v5, v0\n\tvmv1r.v v6, v0\n\tvmv1r.v v7, v0\n\t"                                 \
        "3:\n\t"                                                                                                   \
        "ld t0, 0(%[rp])\n\tld t1, 0(%[wp])\n\tadd t0, t0, %[colb]\n\t"                                            \
        "addi %[rp], %[rp], 8\n\taddi %[wp], %[wp], 8\n\t"                                                         \
        "vle32.v v16, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                              \
        "vle32.v v24, (t1)\n\tadd t1, t1, %[nbb]\n\t"                                                              \
        "vle32.v v17, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                              \
        "vle32.v v18, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                              \
        "vle32.v v19, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                              \
        "vle32.v v20, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                              \
        "vle32.v v21, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                              \
        "vle32.v v22, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                              \
        "vle32.v v23, (t0)\n\tadd t0, t0, %[iwb]\n\t" BODY                                                         \
        "addi %[rc], %[rc], -1\n\tbnez %[rc], 3b\n\t"                                                              \
        "vfmax.vf v0, v0, %[lo]\n\tvfmin.vf v0, v0, %[hi]\n\tvse32.v v0, (%[outp])\n\tadd %[outp], %[outp], "      \
        "%[owb]\n\t"                                                                                               \
        "vfmax.vf v1, v1, %[lo]\n\tvfmin.vf v1, v1, %[hi]\n\tvse32.v v1, (%[outp])\n\tadd %[outp], %[outp], "      \
        "%[owb]\n\t"                                                                                               \
        "vfmax.vf v2, v2, %[lo]\n\tvfmin.vf v2, v2, %[hi]\n\tvse32.v v2, (%[outp])\n\tadd %[outp], %[outp], "      \
        "%[owb]\n\t"                                                                                               \
        "vfmax.vf v3, v3, %[lo]\n\tvfmin.vf v3, v3, %[hi]\n\tvse32.v v3, (%[outp])\n\tadd %[outp], %[outp], "      \
        "%[owb]\n\t"                                                                                               \
        "vfmax.vf v4, v4, %[lo]\n\tvfmin.vf v4, v4, %[hi]\n\tvse32.v v4, (%[outp])\n\tadd %[outp], %[outp], "      \
        "%[owb]\n\t"                                                                                               \
        "vfmax.vf v5, v5, %[lo]\n\tvfmin.vf v5, v5, %[hi]\n\tvse32.v v5, (%[outp])\n\tadd %[outp], %[outp], "      \
        "%[owb]\n\t"                                                                                               \
        "vfmax.vf v6, v6, %[lo]\n\tvfmin.vf v6, v6, %[hi]\n\tvse32.v v6, (%[outp])\n\tadd %[outp], %[outp], "      \
        "%[owb]\n\t"                                                                                               \
        "vfmax.vf v7, v7, %[lo]\n\tvfmin.vf v7, v7, %[hi]\n\tvse32.v v7, (%[outp])\n\t"                            \
        : [rp] "+&r"(rp), [wp] "+&r"(wp), [rc] "+&r"(rc), [outp] "+&r"(outp)                                       \
        : [vl] "r"(vl), [init] "r"(init_ptr), [colb] "r"(cur_col_b), [iwb] "r"(iw_bytes), [owb] "r"(ow_bytes),     \
          [nbb] "r"(nb_bytes), [lo] "f"(min_v), [hi] "f"(max_v)                                                    \
        : "t0", "t1", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", \
          "v21", "v22", "v23", "v24", "v25")
        if constexpr (kw == 3) {
            DW_F32_SLIDE8_ASM(DW_SLIDE8_BODY_K3("vfmacc.vv", "vle32.v"));
        } else if constexpr (kw == 5) {
            DW_F32_SLIDE8_ASM(DW_SLIDE8_BODY_K5("vfmacc.vv", "vle32.v"));
        } else {
            DW_F32_SLIDE8_ASM(DW_SLIDE8_BODY_K7("vfmacc.vv", "vle32.v"));
        }
#undef DW_F32_SLIDE8_ASM
    }
}

#undef DW_A0
#undef DW_A1
#undef DW_A2
#undef DW_A3
#undef DW_A4
#undef DW_A5
#undef DW_A6
#undef DW_A7

#define DW_A0 "v0"
#define DW_A1 "v2"
#define DW_A2 "v4"
#define DW_A3 "v6"
#define DW_A4 "v8"
#define DW_A5 "v10"
#define DW_A6 "v12"
#define DW_A7 "v14"
DEFINE_DW_ASM_SLIDE8_F16(AsmSlide8F16M1M2, "m1", "m2", "vmv2r.v")
#undef DW_A0
#undef DW_A1
#undef DW_A2
#undef DW_A3
#undef DW_A4
#undef DW_A5
#undef DW_A6
#undef DW_A7
#undef DEFINE_DW_ASM_SLIDE8_F16
#undef DW_F16_SLIDE8_ASM

#define DW_B0 "v0"
#define DW_B1 "v4"
#define DW_B2 "v8"
#define DW_B3 "v12"

template <size_t kw>
__attribute__((noinline)) void AsmSlide4F16M2M4(const _spe_fp16_ * const * vrows,
                                                const _spe_fp16_ * const * vweights,
                                                int64_t                    vcount,
                                                int64_t                    nb,
                                                int64_t                    blocks,
                                                int64_t                    col_off0,
                                                int64_t                    iw_stride,
                                                const float *              init_ptr,
                                                _spe_fp16_ *               out_ptr,
                                                float                      min_v,
                                                float                      max_v,
                                                int64_t                    ow_stride,
                                                size_t                     vl) {
    static_assert(kw == 3 || kw == 5 || kw == 7);
    const int64_t iw_bytes  = iw_stride * 2;
    const int64_t ow_bytes  = ow_stride * 2;
    const int64_t col_bytes = col_off0 * 2;
    const int64_t nb_bytes  = nb * 2;
    for (int64_t blk = 0; blk < blocks; ++blk) {
        const int64_t              cur_col_b = col_bytes + blk * 4 * iw_bytes;
        uint8_t *                  outp      = reinterpret_cast<uint8_t *>(out_ptr) + blk * 4 * ow_bytes;
        const _spe_fp16_ * const * rp        = vrows;
        const _spe_fp16_ * const * wp        = vweights;
        int64_t                    rc        = vcount;
#define DW_F16M2M4_SLIDE4_ASM(BODY)                                                                              \
    __asm__ volatile(                                                                                            \
        "vsetvli zero, %[vl], e32, m4, ta, ma\n\t"                                                               \
        "beqz %[init], 1f\n\t"                                                                                   \
        "vle32.v v0, (%[init])\n\t"                                                                              \
        "j 2f\n\t"                                                                                               \
        "1:\n\t"                                                                                                 \
        "vmv.v.i v0, 0\n\t"                                                                                      \
        "2:\n\t"                                                                                                 \
        "vmv4r.v v4, v0\n\tvmv4r.v v8, v0\n\tvmv4r.v v12, v0\n\t"                                                \
        "vsetvli zero, %[vl], e16, m2, ta, ma\n\t"                                                               \
        "3:\n\t"                                                                                                 \
        "ld t0, 0(%[rp])\n\tld t1, 0(%[wp])\n\tadd t0, t0, %[colb]\n\t"                                          \
        "addi %[rp], %[rp], 8\n\taddi %[wp], %[wp], 8\n\t"                                                       \
        "vle16.v v16, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                            \
        "vle16.v v24, (t1)\n\tadd t1, t1, %[nbb]\n\t"                                                            \
        "vle16.v v18, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                            \
        "vle16.v v20, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                            \
        "vle16.v v22, (t0)\n\tadd t0, t0, %[iwb]\n\t" BODY                                                       \
        "addi %[rc], %[rc], -1\n\tbnez %[rc], 3b\n\t"                                                            \
        "vsetvli zero, %[vl], e32, m4, ta, ma\n\t"                                                               \
        "vfmax.vf v0, v0, %[lo]\n\tvfmin.vf v0, v0, %[hi]\n\t"                                                   \
        "vfmax.vf v4, v4, %[lo]\n\tvfmin.vf v4, v4, %[hi]\n\t"                                                   \
        "vfmax.vf v8, v8, %[lo]\n\tvfmin.vf v8, v8, %[hi]\n\t"                                                   \
        "vfmax.vf v12, v12, %[lo]\n\tvfmin.vf v12, v12, %[hi]\n\t"                                               \
        "vsetvli zero, %[vl], e16, m2, ta, ma\n\t"                                                               \
        "vfncvt.f.f.w v16, v0\n\tvse16.v v16, (%[outp])\n\tadd %[outp], %[outp], %[owb]\n\t"                     \
        "vfncvt.f.f.w v18, v4\n\tvse16.v v18, (%[outp])\n\tadd %[outp], %[outp], %[owb]\n\t"                     \
        "vfncvt.f.f.w v20, v8\n\tvse16.v v20, (%[outp])\n\tadd %[outp], %[outp], %[owb]\n\t"                     \
        "vfncvt.f.f.w v22, v12\n\tvse16.v v22, (%[outp])\n\t"                                                    \
        : [rp] "+&r"(rp), [wp] "+&r"(wp), [rc] "+&r"(rc), [outp] "+&r"(outp)                                     \
        : [vl] "r"(vl), [init] "r"(init_ptr), [colb] "r"(cur_col_b), [iwb] "r"(iw_bytes), [owb] "r"(ow_bytes),   \
          [nbb] "r"(nb_bytes), [lo] "f"(min_v), [hi] "f"(max_v)                                                  \
        : "t0", "t1", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", \
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27")
        if constexpr (kw == 3) {
            DW_F16M2M4_SLIDE4_ASM(DW_SLIDE4_BODY_K3("vfwmacc.vv", "vle16.v"));
        } else if constexpr (kw == 5) {
            DW_F16M2M4_SLIDE4_ASM(DW_SLIDE4_BODY_K5("vfwmacc.vv", "vle16.v"));
        } else {
            DW_F16M2M4_SLIDE4_ASM(DW_SLIDE4_BODY_K7("vfwmacc.vv", "vle16.v"));
        }
#undef DW_F16M2M4_SLIDE4_ASM
    }
}

#undef DW_B0
#undef DW_B1
#undef DW_B2
#undef DW_B3

#define DW_B0 "v0"
#define DW_B1 "v2"
#define DW_B2 "v4"
#define DW_B3 "v6"

template <size_t kw>
__attribute__((noinline)) void AsmSlide4F32M2(const float * const * vrows,
                                              const float * const * vweights,
                                              int64_t               vcount,
                                              int64_t               nb,
                                              int64_t               blocks,
                                              int64_t               col_off0,
                                              int64_t               iw_stride,
                                              const float *         init_ptr,
                                              float *               out_ptr,
                                              float                 min_v,
                                              float                 max_v,
                                              int64_t               ow_stride,
                                              size_t                vl) {
    static_assert(kw == 3 || kw == 5 || kw == 7);
    const int64_t iw_bytes  = iw_stride * 4;
    const int64_t ow_bytes  = ow_stride * 4;
    const int64_t col_bytes = col_off0 * 4;
    const int64_t nb_bytes  = nb * 4;
    for (int64_t blk = 0; blk < blocks; ++blk) {
        const int64_t         cur_col_b = col_bytes + blk * 4 * iw_bytes;
        uint8_t *             outp      = reinterpret_cast<uint8_t *>(out_ptr) + blk * 4 * ow_bytes;
        const float * const * rp        = vrows;
        const float * const * wp        = vweights;
        int64_t               rc        = vcount;
#define DW_F32M2_SLIDE4_ASM(BODY)                                                                                  \
    __asm__ volatile(                                                                                              \
        "vsetvli zero, %[vl], e32, m2, ta, ma\n\t"                                                                 \
        "beqz %[init], 1f\n\t"                                                                                     \
        "vle32.v v0, (%[init])\n\t"                                                                                \
        "j 2f\n\t"                                                                                                 \
        "1:\n\t"                                                                                                   \
        "vmv.v.i v0, 0\n\t"                                                                                        \
        "2:\n\t"                                                                                                   \
        "vmv2r.v v2, v0\n\tvmv2r.v v4, v0\n\tvmv2r.v v6, v0\n\t"                                                   \
        "3:\n\t"                                                                                                   \
        "ld t0, 0(%[rp])\n\tld t1, 0(%[wp])\n\tadd t0, t0, %[colb]\n\t"                                            \
        "addi %[rp], %[rp], 8\n\taddi %[wp], %[wp], 8\n\t"                                                         \
        "vle32.v v16, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                              \
        "vle32.v v24, (t1)\n\tadd t1, t1, %[nbb]\n\t"                                                              \
        "vle32.v v18, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                              \
        "vle32.v v20, (t0)\n\tadd t0, t0, %[iwb]\n\t"                                                              \
        "vle32.v v22, (t0)\n\tadd t0, t0, %[iwb]\n\t" BODY                                                         \
        "addi %[rc], %[rc], -1\n\tbnez %[rc], 3b\n\t"                                                              \
        "vfmax.vf v0, v0, %[lo]\n\tvfmin.vf v0, v0, %[hi]\n\tvse32.v v0, (%[outp])\n\tadd %[outp], %[outp], "      \
        "%[owb]\n\t"                                                                                               \
        "vfmax.vf v2, v2, %[lo]\n\tvfmin.vf v2, v2, %[hi]\n\tvse32.v v2, (%[outp])\n\tadd %[outp], %[outp], "      \
        "%[owb]\n\t"                                                                                               \
        "vfmax.vf v4, v4, %[lo]\n\tvfmin.vf v4, v4, %[hi]\n\tvse32.v v4, (%[outp])\n\tadd %[outp], %[outp], "      \
        "%[owb]\n\t"                                                                                               \
        "vfmax.vf v6, v6, %[lo]\n\tvfmin.vf v6, v6, %[hi]\n\tvse32.v v6, (%[outp])\n\t"                            \
        : [rp] "+&r"(rp), [wp] "+&r"(wp), [rc] "+&r"(rc), [outp] "+&r"(outp)                                       \
        : [vl] "r"(vl), [init] "r"(init_ptr), [colb] "r"(cur_col_b), [iwb] "r"(iw_bytes), [owb] "r"(ow_bytes),     \
          [nbb] "r"(nb_bytes), [lo] "f"(min_v), [hi] "f"(max_v)                                                    \
        : "t0", "t1", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", \
          "v21", "v22", "v23", "v24", "v25", "v26", "v27")
        if constexpr (kw == 3) {
            DW_F32M2_SLIDE4_ASM(DW_SLIDE4_BODY_K3("vfmacc.vv", "vle32.v"));
        } else if constexpr (kw == 5) {
            DW_F32M2_SLIDE4_ASM(DW_SLIDE4_BODY_K5("vfmacc.vv", "vle32.v"));
        } else {
            DW_F32M2_SLIDE4_ASM(DW_SLIDE4_BODY_K7("vfmacc.vv", "vle32.v"));
        }
#undef DW_F32M2_SLIDE4_ASM
    }
}

#undef DW_B0
#undef DW_B1
#undef DW_B2
#undef DW_B3
#undef DW_SLIDE8_STEP
#undef DW_SLIDE8_LAST_PRELOAD
#undef DW_SLIDE8_FINAL
#undef DW_SLIDE8_BODY_K3
#undef DW_SLIDE8_BODY_K5
#undef DW_SLIDE8_BODY_K7
#undef DW_SLIDE4_STEP
#undef DW_SLIDE4_LAST_PRELOAD
#undef DW_SLIDE4_FINAL
#undef DW_SLIDE4_BODY_K3
#undef DW_SLIDE4_BODY_K5
#undef DW_SLIDE4_BODY_K7

// Tail dense sliding-window block for 4/2/1 remaining outputs (sw == 1 && dw == 1).
template <typename Ops, size_t outputs, size_t kw>
__attribute__((noinline)) void ConvSlideDenseTail(const typename Ops::Element * const * vrows,
                                                  const typename Ops::Element * const * vweights,
                                                  int64_t                               vcount,
                                                  int64_t                               nb,
                                                  int64_t                               col_off,
                                                  int64_t                               iw_stride,
                                                  const float *                         init_ptr,
                                                  typename Ops::Element *               outp,
                                                  float                                 min_v,
                                                  float                                 max_v,
                                                  int64_t                               ow_stride,
                                                  size_t                                vl) {
    static_assert(outputs == 1 || outputs == 2 || outputs == 4);
    const int64_t kNb  = nb;
    const auto    init = init_ptr != nullptr ? Ops::LoadBias(init_ptr, vl) : Ops::Zero(vl);
    if constexpr (outputs == 4) {
        auto s0 = init, s1 = init, s2 = init, s3 = init;
        for (int64_t r = 0; r < vcount; ++r) {
            const auto * p  = vrows[r] + col_off;
            const auto * wp = vweights[r];
            auto         x0 = Ops::LoadInput(p + 0 * iw_stride, vl);
            auto         x1 = Ops::LoadInput(p + 1 * iw_stride, vl);
            auto         x2 = Ops::LoadInput(p + 2 * iw_stride, vl);
            auto         x3 = Ops::LoadInput(p + 3 * iw_stride, vl);
#define DW_TAIL4_STEP(A0, A1, A2, A3, T)                    \
    do {                                                    \
        __asm__ volatile("" ::: "memory");                  \
        const auto w = Ops::LoadWeight(wp + (T) * kNb, vl); \
        s0           = Ops::Fma(s0, (A0), w, vl);           \
        s1           = Ops::Fma(s1, (A1), w, vl);           \
        s2           = Ops::Fma(s2, (A2), w, vl);           \
        s3           = Ops::Fma(s3, (A3), w, vl);           \
        __asm__ volatile("" ::: "memory");                  \
    } while (0)
            if constexpr (kw == 3) {
                DW_TAIL4_STEP(x0, x1, x2, x3, 0);
                x0 = Ops::LoadInput(p + 4 * iw_stride, vl);
                DW_TAIL4_STEP(x1, x2, x3, x0, 1);
                x1 = Ops::LoadInput(p + 5 * iw_stride, vl);
                DW_TAIL4_STEP(x2, x3, x0, x1, 2);
            } else if constexpr (kw == 5) {
                DW_TAIL4_STEP(x0, x1, x2, x3, 0);
                x0 = Ops::LoadInput(p + 4 * iw_stride, vl);
                DW_TAIL4_STEP(x1, x2, x3, x0, 1);
                x1 = Ops::LoadInput(p + 5 * iw_stride, vl);
                DW_TAIL4_STEP(x2, x3, x0, x1, 2);
                x2 = Ops::LoadInput(p + 6 * iw_stride, vl);
                DW_TAIL4_STEP(x3, x0, x1, x2, 3);
                x3 = Ops::LoadInput(p + 7 * iw_stride, vl);
                DW_TAIL4_STEP(x0, x1, x2, x3, 4);
            } else {
                DW_TAIL4_STEP(x0, x1, x2, x3, 0);
                x0 = Ops::LoadInput(p + 4 * iw_stride, vl);
                DW_TAIL4_STEP(x1, x2, x3, x0, 1);
                x1 = Ops::LoadInput(p + 5 * iw_stride, vl);
                DW_TAIL4_STEP(x2, x3, x0, x1, 2);
                x2 = Ops::LoadInput(p + 6 * iw_stride, vl);
                DW_TAIL4_STEP(x3, x0, x1, x2, 3);
                x3 = Ops::LoadInput(p + 7 * iw_stride, vl);
                DW_TAIL4_STEP(x0, x1, x2, x3, 4);
                x0 = Ops::LoadInput(p + 8 * iw_stride, vl);
                DW_TAIL4_STEP(x1, x2, x3, x0, 5);
                x1 = Ops::LoadInput(p + 9 * iw_stride, vl);
                DW_TAIL4_STEP(x2, x3, x0, x1, 6);
            }
#undef DW_TAIL4_STEP
        }
        Ops::Store(outp + 0 * ow_stride, Ops::Clip(s0, min_v, max_v, vl), vl);
        Ops::Store(outp + 1 * ow_stride, Ops::Clip(s1, min_v, max_v, vl), vl);
        Ops::Store(outp + 2 * ow_stride, Ops::Clip(s2, min_v, max_v, vl), vl);
        Ops::Store(outp + 3 * ow_stride, Ops::Clip(s3, min_v, max_v, vl), vl);
    } else if constexpr (outputs == 2) {
        auto s0 = init, s1 = init;
        for (int64_t r = 0; r < vcount; ++r) {
            const auto * p  = vrows[r] + col_off;
            const auto * wp = vweights[r];
            auto         x0 = Ops::LoadInput(p + 0 * iw_stride, vl);
            auto         x1 = Ops::LoadInput(p + 1 * iw_stride, vl);
            for (size_t t = 0; t < kw; ++t) {
                const auto w = Ops::LoadWeight(wp + static_cast<int64_t>(t) * kNb, vl);
                if ((t & 1) == 0) {
                    s0 = Ops::Fma(s0, x0, w, vl);
                    s1 = Ops::Fma(s1, x1, w, vl);
                    if (t + 1 < kw) {
                        x0 = Ops::LoadInput(p + static_cast<int64_t>(t + 2) * iw_stride, vl);
                    }
                } else {
                    s0 = Ops::Fma(s0, x1, w, vl);
                    s1 = Ops::Fma(s1, x0, w, vl);
                    if (t + 1 < kw) {
                        x1 = Ops::LoadInput(p + static_cast<int64_t>(t + 2) * iw_stride, vl);
                    }
                }
            }
        }
        Ops::Store(outp + 0 * ow_stride, Ops::Clip(s0, min_v, max_v, vl), vl);
        Ops::Store(outp + 1 * ow_stride, Ops::Clip(s1, min_v, max_v, vl), vl);
    } else {
        auto s0 = init;
        for (int64_t r = 0; r < vcount; ++r) {
            const auto * p  = vrows[r] + col_off;
            const auto * wp = vweights[r];
            for (size_t t = 0; t < kw; ++t) {
                s0 = Ops::Fma(s0, Ops::LoadInput(p + static_cast<int64_t>(t) * iw_stride, vl),
                              Ops::LoadWeight(wp + static_cast<int64_t>(t) * kNb, vl), vl);
            }
        }
        Ops::Store(outp, Ops::Clip(s0, min_v, max_v, vl), vl);
    }
}

// Multi-output weight-outer edge block for sw == 1 && dw == 1: computes
// `outputs` adjacent edge columns [owi, owi + outputs) over compacted valid
// rows `vrows[0..vcount-1]` (null-row pad contributions already live in
// `init_ptr`). Each tap weight loads ONCE across all `outputs` columns,
// zero-pad taps are skipped completely when `!has_pad`, and interior taps
// execute branch-free across all outputs.
template <typename Ops, size_t outputs, size_t kw>
__attribute__((noinline)) void ConvEdgeBlockS1D1(const typename Ops::Element * const * vrows,
                                                 const typename Ops::Element * const * vweights,
                                                 int64_t                               vcount,
                                                 int64_t                               nb,
                                                 int64_t                               owi,
                                                 int64_t                               valid_w_begin,
                                                 int64_t                               valid_w_end,
                                                 int64_t                               iw_stride,
                                                 const float *                         init_ptr,
                                                 const typename Ops::Element *         pad,
                                                 bool                                  has_pad,
                                                 typename Ops::Element *               outp,
                                                 float                                 min_v,
                                                 float                                 max_v,
                                                 int64_t                               ow_stride,
                                                 size_t                                vl) {
    static_assert(outputs == 1 || outputs == 2 || outputs == 3 || outputs == 4 || outputs == 8);
    const int64_t     kNb  = nb;
    constexpr int64_t kOut = static_cast<int64_t>(outputs);
    const auto        init = init_ptr != nullptr ? Ops::LoadBias(init_ptr, vl) : Ops::Zero(vl);
    const auto        pvec = has_pad ? Ops::LoadInput(pad, vl) : Ops::LoadWeight(vweights[0], vl);

    auto s0 = init, s1 = init, s2 = init, s3 = init;
    auto s4 = init, s5 = init, s6 = init, s7 = init;

    int64_t k_beg = 0;
    int64_t k_end = static_cast<int64_t>(kw);
    if (!has_pad) {
        const int64_t lo = valid_w_begin - (owi + kOut - 1);
        const int64_t hi = valid_w_end - owi;
        if (lo > k_beg) {
            k_beg = lo;
        }
        if (hi < k_end) {
            k_end = hi;
        }
    }

    for (int64_t r = 0; r < vcount; ++r) {
        const auto * row = vrows[r];
        const auto * wp  = vweights[r];
        for (int64_t kwi = k_beg; kwi < k_end; ++kwi) {
            const auto    w  = Ops::LoadWeight(wp + kwi * kNb, vl);
            const int64_t w0 = owi + kwi;
            if (w0 >= valid_w_begin && w0 + kOut <= valid_w_end) {
                const auto * p = row + (w0 - valid_w_begin) * iw_stride;
                s0             = Ops::Fma(s0, Ops::LoadInput(p + 0 * iw_stride, vl), w, vl);
                if constexpr (outputs > 1) {
                    s1 = Ops::Fma(s1, Ops::LoadInput(p + 1 * iw_stride, vl), w, vl);
                }
                if constexpr (outputs > 2) {
                    s2 = Ops::Fma(s2, Ops::LoadInput(p + 2 * iw_stride, vl), w, vl);
                }
                if constexpr (outputs > 3) {
                    s3 = Ops::Fma(s3, Ops::LoadInput(p + 3 * iw_stride, vl), w, vl);
                }
                if constexpr (outputs > 4) {
                    s4 = Ops::Fma(s4, Ops::LoadInput(p + 4 * iw_stride, vl), w, vl);
                    s5 = Ops::Fma(s5, Ops::LoadInput(p + 5 * iw_stride, vl), w, vl);
                    s6 = Ops::Fma(s6, Ops::LoadInput(p + 6 * iw_stride, vl), w, vl);
                    s7 = Ops::Fma(s7, Ops::LoadInput(p + 7 * iw_stride, vl), w, vl);
                }
            } else {
#define DW_EDGE_LANE(J, ACC)                                                                             \
    do {                                                                                                 \
        const int64_t col = w0 + (J);                                                                    \
        if (col >= valid_w_begin && col < valid_w_end) {                                                 \
            (ACC) = Ops::Fma((ACC), Ops::LoadInput(row + (col - valid_w_begin) * iw_stride, vl), w, vl); \
        } else if (has_pad) {                                                                            \
            (ACC) = Ops::Fma((ACC), pvec, w, vl);                                                        \
        }                                                                                                \
    } while (0)
                DW_EDGE_LANE(0, s0);
                if constexpr (outputs > 1) {
                    DW_EDGE_LANE(1, s1);
                }
                if constexpr (outputs > 2) {
                    DW_EDGE_LANE(2, s2);
                }
                if constexpr (outputs > 3) {
                    DW_EDGE_LANE(3, s3);
                }
                if constexpr (outputs > 4) {
                    DW_EDGE_LANE(4, s4);
                    DW_EDGE_LANE(5, s5);
                    DW_EDGE_LANE(6, s6);
                    DW_EDGE_LANE(7, s7);
                }
#undef DW_EDGE_LANE
            }
        }
    }

    Ops::Store(outp + 0 * ow_stride, Ops::Clip(s0, min_v, max_v, vl), vl);
    if constexpr (outputs > 1) {
        Ops::Store(outp + 1 * ow_stride, Ops::Clip(s1, min_v, max_v, vl), vl);
    }
    if constexpr (outputs > 2) {
        Ops::Store(outp + 2 * ow_stride, Ops::Clip(s2, min_v, max_v, vl), vl);
    }
    if constexpr (outputs > 3) {
        Ops::Store(outp + 3 * ow_stride, Ops::Clip(s3, min_v, max_v, vl), vl);
    }
    if constexpr (outputs > 4) {
        Ops::Store(outp + 4 * ow_stride, Ops::Clip(s4, min_v, max_v, vl), vl);
        Ops::Store(outp + 5 * ow_stride, Ops::Clip(s5, min_v, max_v, vl), vl);
        Ops::Store(outp + 6 * ow_stride, Ops::Clip(s6, min_v, max_v, vl), vl);
        Ops::Store(outp + 7 * ow_stride, Ops::Clip(s7, min_v, max_v, vl), vl);
    }
}

// Unified sliding-window path for unit-stride unit-dilation fixed geometries
// (3x3, 5x5, 7x7, s=1, d=1): handles interior, top/bottom null rows, and
// left/right edge columns uniformly by compacting non-null rows per output row,
// hoisting non-zero pad contributions once, running double-buffered zero-spill
// sliding-window blocks across the dense middle, and using multi-output edge
// blocks on left/right borders and narrow widths.
template <typename Ops, size_t kh, size_t kw, size_t sh, size_t dh>
void DispatchSlidingS1D1(const typename Ops::Element * const * input_rows,
                         const typename Ops::Element *         weight,
                         const float *                         bias,
                         typename Ops::Element *               output,
                         float                                 min_v,
                         float                                 max_v,
                         int64_t                               nb,
                         int64_t                               input_row_count,
                         int64_t                               valid_w_begin,
                         int64_t                               valid_w_end,
                         int64_t                               iw_stride,
                         int64_t                               cin,
                         int64_t                               oh,
                         int64_t                               ow,
                         int64_t                               oh_stride,
                         int64_t                               ow_stride,
                         const typename Ops::Element *         pad) {
    static_assert(kw == 3 || kw == 5 || kw == 7);
    constexpr size_t kMaxOut = Ops::kMaxSlideOutputs;
    const int64_t    kNb     = nb;

    const size_t vl      = Ops::SetVl(cin);
    const auto   pad_vec = pad != nullptr ? Ops::LoadInput(pad, vl) : Ops::LoadWeight(weight, vl);
    const bool   has_pad = pad != nullptr && Ops::HasNonZero(pad_vec, vl);
    const auto   initial = bias != nullptr ? Ops::LoadBias(bias, vl) : Ops::Zero(vl);
    const bool   empty_w = valid_w_begin >= valid_w_end;

    int64_t lo_clamped = 0;
    int64_t hi_clamped = 0;
    if (!empty_w) {
        const int64_t lo       = valid_w_begin <= 0 ? 0 : valid_w_begin;
        const int64_t last_col = valid_w_end - 1 - static_cast<int64_t>(kw - 1);
        int64_t       hi       = last_col < 0 ? 0 : last_col + 1;
        if (hi < lo) {
            hi = lo;
        }
        lo_clamped = lo < ow ? lo : ow;
        hi_clamped = hi < ow ? hi : ow;
    }

    alignas(64) float             row_init_buf[128];
    const typename Ops::Element * vrows[kh];
    const typename Ops::Element * vweights[kh];

    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        auto    row_base_acc  = initial;
        bool    added_pad_acc = false;
        int64_t vcount        = 0;

        for (size_t khi = 0; khi < kh; ++khi) {
            const int64_t row_index = ohi * static_cast<int64_t>(sh) + static_cast<int64_t>(khi * dh);
            const auto *  row       = row_index < input_row_count ? input_rows[row_index] : nullptr;
            const auto *  w_row     = weight + static_cast<int64_t>(khi * kw) * kNb;
            if (row != nullptr) {
                vrows[vcount]    = row;
                vweights[vcount] = w_row;
                ++vcount;
            } else if (has_pad) {
                for (size_t kwi = 0; kwi < kw; ++kwi) {
                    row_base_acc = Ops::Fma(row_base_acc, pad_vec,
                                            Ops::LoadWeight(w_row + static_cast<int64_t>(kwi) * kNb, vl), vl);
                }
                added_pad_acc = true;
            }
        }

        typename Ops::Element * row_output = output + ohi * oh_stride;
        if (vcount == 0 || empty_w) {
            if (empty_w && has_pad) {
                for (int64_t r = 0; r < vcount; ++r) {
                    for (size_t kwi = 0; kwi < kw; ++kwi) {
                        row_base_acc = Ops::Fma(row_base_acc, pad_vec,
                                                Ops::LoadWeight(vweights[r] + static_cast<int64_t>(kwi) * kNb, vl), vl);
                    }
                }
            }
            const auto clipped = Ops::Clip(row_base_acc, min_v, max_v, vl);
            for (int64_t owi = 0; owi < ow; ++owi) {
                Ops::Store(row_output + owi * ow_stride, clipped, vl);
            }
            continue;
        }

        const float * init_ptr = bias;
        if (added_pad_acc) {
            Ops::StoreAcc(row_init_buf, row_base_acc, vl);
            init_ptr = row_init_buf;
        }

        auto run_edge_span = [&](int64_t beg, int64_t end) {
            int64_t owi = beg;
            if constexpr (kMaxOut >= 8) {
                while (owi + 8 <= end) {
                    ConvEdgeBlockS1D1<Ops, 8, kw>(vrows, vweights, vcount, kNb, owi, valid_w_begin, valid_w_end,
                                                  iw_stride, init_ptr, pad, has_pad, row_output + owi * ow_stride,
                                                  min_v, max_v, ow_stride, vl);
                    owi += 8;
                }
            }
            while (owi + 4 <= end) {
                ConvEdgeBlockS1D1<Ops, 4, kw>(vrows, vweights, vcount, kNb, owi, valid_w_begin, valid_w_end, iw_stride,
                                              init_ptr, pad, has_pad, row_output + owi * ow_stride, min_v, max_v,
                                              ow_stride, vl);
                owi += 4;
            }
            if (owi + 3 <= end) {
                ConvEdgeBlockS1D1<Ops, 3, kw>(vrows, vweights, vcount, kNb, owi, valid_w_begin, valid_w_end, iw_stride,
                                              init_ptr, pad, has_pad, row_output + owi * ow_stride, min_v, max_v,
                                              ow_stride, vl);
                owi += 3;
            }
            if (owi + 2 <= end) {
                ConvEdgeBlockS1D1<Ops, 2, kw>(vrows, vweights, vcount, kNb, owi, valid_w_begin, valid_w_end, iw_stride,
                                              init_ptr, pad, has_pad, row_output + owi * ow_stride, min_v, max_v,
                                              ow_stride, vl);
                owi += 2;
            }
            if (owi < end) {
                ConvEdgeBlockS1D1<Ops, 1, kw>(vrows, vweights, vcount, kNb, owi, valid_w_begin, valid_w_end, iw_stride,
                                              init_ptr, pad, has_pad, row_output + owi * ow_stride, min_v, max_v,
                                              ow_stride, vl);
            }
        };

        if (hi_clamped - lo_clamped < static_cast<int64_t>(kMaxOut) && (lo_clamped > 0 || hi_clamped < ow)) {
            run_edge_span(0, ow);
            continue;
        }

        if (lo_clamped > 0) {
            run_edge_span(0, lo_clamped);
        }

        if (lo_clamped < hi_clamped) {
            int64_t owi = lo_clamped;
            if (owi + static_cast<int64_t>(kMaxOut) <= hi_clamped) {
                const int64_t blocks = (hi_clamped - owi) / static_cast<int64_t>(kMaxOut);
                const int64_t off0   = (owi - valid_w_begin) * iw_stride;
                if constexpr (std::is_same_v<Ops, F16Mf2M1Ops>) {
                    AsmSlide8F16Mf2M1<kw>(vrows, vweights, vcount, kNb, blocks, off0, iw_stride, init_ptr,
                                          row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
                } else if constexpr (std::is_same_v<Ops, F16M1M2Ops>) {
                    AsmSlide8F16M1M2<kw>(vrows, vweights, vcount, kNb, blocks, off0, iw_stride, init_ptr,
                                         row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
                } else if constexpr (std::is_same_v<Ops, F16M2M4Ops>) {
                    AsmSlide4F16M2M4<kw>(vrows, vweights, vcount, kNb, blocks, off0, iw_stride, init_ptr,
                                         row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
                } else if constexpr (std::is_same_v<Ops, F32M1Ops>) {
                    AsmSlide8F32M1<kw>(vrows, vweights, vcount, kNb, blocks, off0, iw_stride, init_ptr,
                                       row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
                } else {
                    AsmSlide4F32M2<kw>(vrows, vweights, vcount, kNb, blocks, off0, iw_stride, init_ptr,
                                       row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
                }
                owi += blocks * static_cast<int64_t>(kMaxOut);
            }
            if constexpr (kMaxOut == 8) {
                if (owi + 4 <= hi_clamped) {
                    ConvSlideDenseTail<Ops, 4, kw>(vrows, vweights, vcount, kNb, (owi - valid_w_begin) * iw_stride,
                                                   iw_stride, init_ptr, row_output + owi * ow_stride, min_v, max_v,
                                                   ow_stride, vl);
                    owi += 4;
                }
            }
            if (owi + 2 <= hi_clamped) {
                ConvSlideDenseTail<Ops, 2, kw>(vrows, vweights, vcount, kNb, (owi - valid_w_begin) * iw_stride,
                                               iw_stride, init_ptr, row_output + owi * ow_stride, min_v, max_v,
                                               ow_stride, vl);
                owi += 2;
            }
            if (owi < hi_clamped) {
                ConvSlideDenseTail<Ops, 1, kw>(vrows, vweights, vcount, kNb, (owi - valid_w_begin) * iw_stride,
                                               iw_stride, init_ptr, row_output + owi * ow_stride, min_v, max_v,
                                               ow_stride, vl);
            }
        }

        if (hi_clamped < ow) {
            run_edge_span(hi_clamped, ow);
        }
    }
}

// The mixed path for non-unit-stride / dilated geometries: compacts valid rows
// per output row, skips zero padding via HasNonZero, hoists non-zero null-row
// pad contributions once, runs unchecked multi-output blocks over the dense
// middle even on top/bottom border rows, and leaves only left/right edge
// columns on ConvEdgeColumns.
template <typename Ops, size_t max_outputs, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw>
void ConvHybrid(const typename Ops::Element * const * input_rows,
                const typename Ops::Element *         weight,
                const float *                         bias,
                typename Ops::Element *               output,
                float                                 min_v,
                float                                 max_v,
                int64_t                               input_row_count,
                int64_t                               valid_w_begin,
                int64_t                               valid_w_end,
                int64_t                               iw_stride,
                int64_t                               cin,
                int64_t                               oh,
                int64_t                               ow,
                int64_t                               oh_stride,
                int64_t                               ow_stride,
                const typename Ops::Element *         pad) {
    static_assert(nb <= 128);
    constexpr int64_t kNb     = static_cast<int64_t>(nb);
    const size_t      vl      = Ops::SetVl(cin);
    const auto        pad_vec = pad != nullptr ? Ops::LoadInput(pad, vl) : Ops::LoadWeight(weight, vl);
    const bool        has_pad = pad != nullptr && Ops::HasNonZero(pad_vec, vl);
    const auto        initial = bias != nullptr ? Ops::LoadBias(bias, vl) : Ops::Zero(vl);
    const auto *      eff_pad = has_pad ? pad : nullptr;
    const bool        empty_w = valid_w_begin >= valid_w_end;

    int64_t lo_clamped = 0;
    int64_t hi_clamped = 0;
    if (!empty_w) {
        const int64_t lo =
            valid_w_begin <= 0 ? 0 : (valid_w_begin + static_cast<int64_t>(sw) - 1) / static_cast<int64_t>(sw);
        const int64_t last_col = valid_w_end - 1 - static_cast<int64_t>((kw - 1) * dw);
        int64_t       hi       = last_col < 0 ? 0 : last_col / static_cast<int64_t>(sw) + 1;
        if (hi < lo) {
            hi = lo;
        }
        lo_clamped = lo < ow ? lo : ow;
        hi_clamped = hi < ow ? hi : ow;
    }

    alignas(64) float             row_init_buf[128];
    const typename Ops::Element * rows[kh];
    const typename Ops::Element * vrows[kh];
    const typename Ops::Element * vweights[kh];

    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        auto    row_base_acc  = initial;
        bool    added_pad_acc = false;
        int64_t vcount        = 0;
        for (size_t khi = 0; khi < kh; ++khi) {
            const int64_t row_index = ohi * static_cast<int64_t>(sh) + static_cast<int64_t>(khi * dh);
            rows[khi]               = row_index < input_row_count ? input_rows[row_index] : nullptr;
            const auto * w_row      = weight + static_cast<int64_t>(khi * kw) * kNb;
            if (rows[khi] != nullptr) {
                vrows[vcount]    = rows[khi];
                vweights[vcount] = w_row;
                ++vcount;
            } else if (has_pad) {
                for (size_t kwi = 0; kwi < kw; ++kwi) {
                    row_base_acc = Ops::Fma(row_base_acc, pad_vec,
                                            Ops::LoadWeight(w_row + static_cast<int64_t>(kwi) * kNb, vl), vl);
                }
                added_pad_acc = true;
            }
        }
        typename Ops::Element * row_output = output + ohi * oh_stride;
        if (vcount == 0 || empty_w) {
            if (empty_w && has_pad) {
                for (int64_t r = 0; r < vcount; ++r) {
                    for (size_t kwi = 0; kwi < kw; ++kwi) {
                        row_base_acc = Ops::Fma(row_base_acc, pad_vec,
                                                Ops::LoadWeight(vweights[r] + static_cast<int64_t>(kwi) * kNb, vl), vl);
                    }
                }
            }
            const auto clipped = Ops::Clip(row_base_acc, min_v, max_v, vl);
            for (int64_t owi = 0; owi < ow; ++owi) {
                Ops::Store(row_output + owi * ow_stride, clipped, vl);
            }
            continue;
        }
        if (lo_clamped < hi_clamped) {
            const float * init_ptr = bias;
            if (added_pad_acc) {
                Ops::StoreAcc(row_init_buf, row_base_acc, vl);
                init_ptr = row_init_buf;
            }
            ConvFastColumnsValidRows<Ops, max_outputs, kw, sw, dw>(vrows, vweights, vcount, kNb, valid_w_begin,
                                                                   lo_clamped, hi_clamped, init_ptr, row_output, min_v,
                                                                   max_v, vl, iw_stride, ow_stride);
            if (lo_clamped > 0) {
                ConvEdgeColumns<Ops, nb, kh, kw, sw, dh, dw>(rows, weight, bias, valid_w_begin, valid_w_end, iw_stride,
                                                             cin, 0, lo_clamped, row_output, min_v, max_v, ow_stride,
                                                             eff_pad);
            }
            if (hi_clamped < ow) {
                ConvEdgeColumns<Ops, nb, kh, kw, sw, dh, dw>(rows, weight, bias, valid_w_begin, valid_w_end, iw_stride,
                                                             cin, hi_clamped, ow, row_output, min_v, max_v, ow_stride,
                                                             eff_pad);
            }
        } else {
            ConvEdgeColumns<Ops, nb, kh, kw, sw, dh, dw>(rows, weight, bias, valid_w_begin, valid_w_end, iw_stride, cin,
                                                         0, ow, row_output, min_v, max_v, ow_stride, eff_pad);
        }
    }
}

// Unit-stride unit-dilation fixed geometries -> horizontal sliding-window
// engine (retaining Conv3x3S1D1Fast8 on fully-valid FP32 3x3 M1); other
// geometries -> interior fast path or row-compacted hybrid.
template <typename Ops, size_t max_outputs, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw>
void Dispatch(const typename Ops::Element * const * input_rows,
              const typename Ops::Element *         weight,
              const float *                         bias,
              typename Ops::Element *               output,
              float                                 min_v,
              float                                 max_v,
              int64_t                               input_row_count,
              int64_t                               valid_w_begin,
              int64_t                               valid_w_end,
              int64_t                               iw_stride,
              int64_t                               cin,
              int64_t                               oh,
              int64_t                               ow,
              int64_t                               oh_stride,
              int64_t                               ow_stride,
              const typename Ops::Element *         pad) {
    if constexpr (sw == 1 && dw == 1 && (kw == 3 || kw == 5 || kw == 7)) {
        if constexpr (std::is_same_v<typename Ops::Element, float> && max_outputs == 8 && kh == 3 && kw == 3 &&
                      sh == 1 && dh == 1) {
            if (WindowFullyValid<typename Ops::Element, kh, kw, sh, sw, dh, dw>(input_rows, input_row_count,
                                                                                valid_w_begin, valid_w_end, oh, ow)) {
                Conv3x3S1D1Fast8<Ops, nb>(input_rows, weight, bias, output, min_v, max_v, cin, oh, ow, iw_stride,
                                          oh_stride, ow_stride);
                return;
            }
        }
        DispatchSlidingS1D1<Ops, kh, kw, sh, dh>(input_rows, weight, bias, output, min_v, max_v,
                                                 static_cast<int64_t>(nb), input_row_count, valid_w_begin, valid_w_end,
                                                 iw_stride, cin, oh, ow, oh_stride, ow_stride, pad);
        return;
    }
    if (WindowFullyValid<typename Ops::Element, kh, kw, sh, sw, dh, dw>(input_rows, input_row_count, valid_w_begin,
                                                                        valid_w_end, oh, ow)) {
        ConvFast<Ops, max_outputs, nb, kh, kw, sh, sw, dh, dw>(input_rows, weight, bias, output, min_v, max_v, cin, oh,
                                                               ow, iw_stride, oh_stride, ow_stride);
    } else {
        ConvHybrid<Ops, max_outputs, nb, kh, kw, sh, sw, dh, dw>(input_rows, weight, bias, output, min_v, max_v,
                                                                 input_row_count, valid_w_begin, valid_w_end, iw_stride,
                                                                 cin, oh, ow, oh_stride, ow_stride, pad);
    }
}

// One unchecked W-block of `outputs` adjacent output columns for runtime
// (kh, kw, sw, dh, dw) over a piecewise-constant valid tap range [k_lo, k_hi).
template <typename Ops, size_t outputs, size_t nb>
__attribute__((noinline)) void ConvRunBlockCommon(const typename Ops::Element * const * input_rows,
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
                                                  const typename Ops::Element *         weight,
                                                  typename Ops::Accumulator             run_init,
                                                  typename Ops::Element *               output,
                                                  float                                 min_v,
                                                  float                                 max_v,
                                                  int64_t                               ow_stride,
                                                  size_t                                vl) {
    static_assert(outputs == 1 || outputs == 2 || outputs == 4 || outputs == 8);
    const int64_t tap_step = dw * iw_stride;
    const int64_t out_step = sw * iw_stride;
    const int64_t col_off0 = (owi * sw + k_lo * dw - valid_w_begin) * iw_stride;

    auto sum0 = run_init;
    auto sum1 = run_init;
    auto sum2 = run_init;
    auto sum3 = run_init;
    auto sum4 = run_init;
    auto sum5 = run_init;
    auto sum6 = run_init;
    auto sum7 = run_init;

    for (int64_t khi = 0; khi < kh; ++khi) {
        const int64_t row_index = row_start + khi * dh;
        const auto *  row       = row_index >= 0 && row_index < input_row_count ? input_rows[row_index] : nullptr;
        if (row == nullptr) {
            continue;
        }
        const auto * w_row = weight + khi * kw * static_cast<int64_t>(nb);
        const auto * p     = row + col_off0;
        for (int64_t kwi = k_lo; kwi < k_hi; ++kwi, p += tap_step) {
            const auto w = Ops::LoadWeight(w_row + kwi * static_cast<int64_t>(nb), vl);
            sum0         = Ops::Fma(sum0, Ops::LoadInput(p, vl), w, vl);
            if constexpr (outputs > 1) {
                sum1 = Ops::Fma(sum1, Ops::LoadInput(p + 1 * out_step, vl), w, vl);
            }
            if constexpr (outputs > 2) {
                sum2 = Ops::Fma(sum2, Ops::LoadInput(p + 2 * out_step, vl), w, vl);
                sum3 = Ops::Fma(sum3, Ops::LoadInput(p + 3 * out_step, vl), w, vl);
            }
            if constexpr (outputs > 4) {
                sum4 = Ops::Fma(sum4, Ops::LoadInput(p + 4 * out_step, vl), w, vl);
                sum5 = Ops::Fma(sum5, Ops::LoadInput(p + 5 * out_step, vl), w, vl);
                sum6 = Ops::Fma(sum6, Ops::LoadInput(p + 6 * out_step, vl), w, vl);
                sum7 = Ops::Fma(sum7, Ops::LoadInput(p + 7 * out_step, vl), w, vl);
            }
        }
    }

    Ops::Store(output, Ops::Clip(sum0, min_v, max_v, vl), vl);
    if constexpr (outputs > 1) {
        Ops::Store(output + ow_stride, Ops::Clip(sum1, min_v, max_v, vl), vl);
    }
    if constexpr (outputs > 2) {
        Ops::Store(output + 2 * ow_stride, Ops::Clip(sum2, min_v, max_v, vl), vl);
        Ops::Store(output + 3 * ow_stride, Ops::Clip(sum3, min_v, max_v, vl), vl);
    }
    if constexpr (outputs > 4) {
        Ops::Store(output + 4 * ow_stride, Ops::Clip(sum4, min_v, max_v, vl), vl);
        Ops::Store(output + 5 * ow_stride, Ops::Clip(sum5, min_v, max_v, vl), vl);
        Ops::Store(output + 6 * ow_stride, Ops::Clip(sum6, min_v, max_v, vl), vl);
        Ops::Store(output + 7 * ow_stride, Ops::Clip(sum7, min_v, max_v, vl), vl);
    }
}

// Register ring-buffer sliding window for 1xK unit-stride unit-dilation runs
// (kh == 1, sw == 1, dw == 1): computes `blocks` consecutive blocks of
// `outputs` adjacent output columns over a constant valid tap span [k_lo,
// k_hi). Each block preloads `outputs` inputs and shifts in 1 new input per
// tap via compile-time register rotation (zero vector moves, zero out-of-bounds
// reads beyond p + (k_len + outputs - 2) * iw_stride), cutting input loads from
// outputs * k_len down to k_len + outputs - 1.
template <typename Ops, size_t outputs, size_t nb>
__attribute__((noinline)) void Conv1xKRunLoop(const typename Ops::Element * row_start_ptr,
                                              int64_t                       blocks,
                                              int64_t                       k_len,
                                              int64_t                       iw_stride,
                                              const typename Ops::Element * weight_start,
                                              const float *                 init_buf,
                                              typename Ops::Element *       output,
                                              float                         min_v,
                                              float                         max_v,
                                              int64_t                       ow_stride,
                                              size_t                        vl) {
    static_assert(outputs == 2 || outputs == 4 || outputs == 8);
    constexpr int64_t kNb = static_cast<int64_t>(nb);

    for (int64_t blk = 0; blk < blocks; ++blk) {
        const auto * p    = row_start_ptr + blk * static_cast<int64_t>(outputs) * iw_stride;
        const auto * wp   = weight_start;
        auto *       outp = output + blk * static_cast<int64_t>(outputs) * ow_stride;
        const auto   init = init_buf != nullptr ? Ops::LoadBias(init_buf, vl) : Ops::Zero(vl);

        if constexpr (outputs == 8) {
            auto s0 = init, s1 = init, s2 = init, s3 = init;
            auto s4 = init, s5 = init, s6 = init, s7 = init;

            auto x0 = Ops::LoadInput(p + 0 * iw_stride, vl);
            auto x1 = Ops::LoadInput(p + 1 * iw_stride, vl);
            auto x2 = Ops::LoadInput(p + 2 * iw_stride, vl);
            auto x3 = Ops::LoadInput(p + 3 * iw_stride, vl);
            auto x4 = Ops::LoadInput(p + 4 * iw_stride, vl);
            auto x5 = Ops::LoadInput(p + 5 * iw_stride, vl);
            auto x6 = Ops::LoadInput(p + 6 * iw_stride, vl);
            auto x7 = Ops::LoadInput(p + 7 * iw_stride, vl);
            p += 8 * iw_stride;

#define DW1XK_STEP8(A0, A1, A2, A3, A4, A5, A6, A7, W_OFF) \
    do {                                                   \
        const auto w = Ops::LoadWeight(wp + (W_OFF), vl);  \
        s0           = Ops::Fma(s0, (A0), w, vl);          \
        s1           = Ops::Fma(s1, (A1), w, vl);          \
        s2           = Ops::Fma(s2, (A2), w, vl);          \
        s3           = Ops::Fma(s3, (A3), w, vl);          \
        s4           = Ops::Fma(s4, (A4), w, vl);          \
        s5           = Ops::Fma(s5, (A5), w, vl);          \
        s6           = Ops::Fma(s6, (A6), w, vl);          \
        s7           = Ops::Fma(s7, (A7), w, vl);          \
    } while (0)

            int64_t t = 0;
            for (; t + 8 <= k_len; t += 8, wp += 8 * kNb) {
                DW1XK_STEP8(x0, x1, x2, x3, x4, x5, x6, x7, 0 * kNb);
                x0 = Ops::LoadInput(p, vl);
                p += iw_stride;
                DW1XK_STEP8(x1, x2, x3, x4, x5, x6, x7, x0, 1 * kNb);
                x1 = Ops::LoadInput(p, vl);
                p += iw_stride;
                DW1XK_STEP8(x2, x3, x4, x5, x6, x7, x0, x1, 2 * kNb);
                x2 = Ops::LoadInput(p, vl);
                p += iw_stride;
                DW1XK_STEP8(x3, x4, x5, x6, x7, x0, x1, x2, 3 * kNb);
                x3 = Ops::LoadInput(p, vl);
                p += iw_stride;
                DW1XK_STEP8(x4, x5, x6, x7, x0, x1, x2, x3, 4 * kNb);
                x4 = Ops::LoadInput(p, vl);
                p += iw_stride;
                DW1XK_STEP8(x5, x6, x7, x0, x1, x2, x3, x4, 5 * kNb);
                x5 = Ops::LoadInput(p, vl);
                p += iw_stride;
                DW1XK_STEP8(x6, x7, x0, x1, x2, x3, x4, x5, 6 * kNb);
                x6 = Ops::LoadInput(p, vl);
                p += iw_stride;
                DW1XK_STEP8(x7, x0, x1, x2, x3, x4, x5, x6, 7 * kNb);
                if (t + 8 < k_len) {
                    x7 = Ops::LoadInput(p, vl);
                    p += iw_stride;
                }
            }
            const int64_t rem = k_len - t;
            if (rem >= 1) {
                DW1XK_STEP8(x0, x1, x2, x3, x4, x5, x6, x7, 0 * kNb);
                if (rem > 1) {
                    x0 = Ops::LoadInput(p, vl);
                    p += iw_stride;
                    DW1XK_STEP8(x1, x2, x3, x4, x5, x6, x7, x0, 1 * kNb);
                    if (rem > 2) {
                        x1 = Ops::LoadInput(p, vl);
                        p += iw_stride;
                        DW1XK_STEP8(x2, x3, x4, x5, x6, x7, x0, x1, 2 * kNb);
                        if (rem > 3) {
                            x2 = Ops::LoadInput(p, vl);
                            p += iw_stride;
                            DW1XK_STEP8(x3, x4, x5, x6, x7, x0, x1, x2, 3 * kNb);
                            if (rem > 4) {
                                x3 = Ops::LoadInput(p, vl);
                                p += iw_stride;
                                DW1XK_STEP8(x4, x5, x6, x7, x0, x1, x2, x3, 4 * kNb);
                                if (rem > 5) {
                                    x4 = Ops::LoadInput(p, vl);
                                    p += iw_stride;
                                    DW1XK_STEP8(x5, x6, x7, x0, x1, x2, x3, x4, 5 * kNb);
                                    if (rem > 6) {
                                        x5 = Ops::LoadInput(p, vl);
                                        p += iw_stride;
                                        DW1XK_STEP8(x6, x7, x0, x1, x2, x3, x4, x5, 6 * kNb);
                                    }
                                }
                            }
                        }
                    }
                }
            }
#undef DW1XK_STEP8

            Ops::Store(outp + 0 * ow_stride, Ops::Clip(s0, min_v, max_v, vl), vl);
            Ops::Store(outp + 1 * ow_stride, Ops::Clip(s1, min_v, max_v, vl), vl);
            Ops::Store(outp + 2 * ow_stride, Ops::Clip(s2, min_v, max_v, vl), vl);
            Ops::Store(outp + 3 * ow_stride, Ops::Clip(s3, min_v, max_v, vl), vl);
            Ops::Store(outp + 4 * ow_stride, Ops::Clip(s4, min_v, max_v, vl), vl);
            Ops::Store(outp + 5 * ow_stride, Ops::Clip(s5, min_v, max_v, vl), vl);
            Ops::Store(outp + 6 * ow_stride, Ops::Clip(s6, min_v, max_v, vl), vl);
            Ops::Store(outp + 7 * ow_stride, Ops::Clip(s7, min_v, max_v, vl), vl);
        } else if constexpr (outputs == 4) {
            auto s0 = init, s1 = init, s2 = init, s3 = init;

            auto x0 = Ops::LoadInput(p + 0 * iw_stride, vl);
            auto x1 = Ops::LoadInput(p + 1 * iw_stride, vl);
            auto x2 = Ops::LoadInput(p + 2 * iw_stride, vl);
            auto x3 = Ops::LoadInput(p + 3 * iw_stride, vl);
            p += 4 * iw_stride;

#define DW1XK_STEP4(A0, A1, A2, A3, W_OFF)                \
    do {                                                  \
        const auto w = Ops::LoadWeight(wp + (W_OFF), vl); \
        s0           = Ops::Fma(s0, (A0), w, vl);         \
        s1           = Ops::Fma(s1, (A1), w, vl);         \
        s2           = Ops::Fma(s2, (A2), w, vl);         \
        s3           = Ops::Fma(s3, (A3), w, vl);         \
    } while (0)

            int64_t t = 0;
            for (; t + 4 <= k_len; t += 4, wp += 4 * kNb) {
                DW1XK_STEP4(x0, x1, x2, x3, 0 * kNb);
                x0 = Ops::LoadInput(p, vl);
                p += iw_stride;
                DW1XK_STEP4(x1, x2, x3, x0, 1 * kNb);
                x1 = Ops::LoadInput(p, vl);
                p += iw_stride;
                DW1XK_STEP4(x2, x3, x0, x1, 2 * kNb);
                x2 = Ops::LoadInput(p, vl);
                p += iw_stride;
                DW1XK_STEP4(x3, x0, x1, x2, 3 * kNb);
                if (t + 4 < k_len) {
                    x3 = Ops::LoadInput(p, vl);
                    p += iw_stride;
                }
            }
            const int64_t rem = k_len - t;
            if (rem >= 1) {
                DW1XK_STEP4(x0, x1, x2, x3, 0 * kNb);
                if (rem > 1) {
                    x0 = Ops::LoadInput(p, vl);
                    p += iw_stride;
                    DW1XK_STEP4(x1, x2, x3, x0, 1 * kNb);
                    if (rem > 2) {
                        x1 = Ops::LoadInput(p, vl);
                        p += iw_stride;
                        DW1XK_STEP4(x2, x3, x0, x1, 2 * kNb);
                    }
                }
            }
#undef DW1XK_STEP4

            Ops::Store(outp + 0 * ow_stride, Ops::Clip(s0, min_v, max_v, vl), vl);
            Ops::Store(outp + 1 * ow_stride, Ops::Clip(s1, min_v, max_v, vl), vl);
            Ops::Store(outp + 2 * ow_stride, Ops::Clip(s2, min_v, max_v, vl), vl);
            Ops::Store(outp + 3 * ow_stride, Ops::Clip(s3, min_v, max_v, vl), vl);
        } else {
            auto s0 = init, s1 = init;
            auto x0 = Ops::LoadInput(p + 0 * iw_stride, vl);
            auto x1 = Ops::LoadInput(p + 1 * iw_stride, vl);
            p += 2 * iw_stride;

            int64_t t = 0;
            for (; t + 2 <= k_len; t += 2, wp += 2 * kNb) {
                const auto w0 = Ops::LoadWeight(wp + 0 * kNb, vl);
                s0            = Ops::Fma(s0, x0, w0, vl);
                s1            = Ops::Fma(s1, x1, w0, vl);
                x0            = Ops::LoadInput(p, vl);
                p += iw_stride;
                const auto w1 = Ops::LoadWeight(wp + 1 * kNb, vl);
                s0            = Ops::Fma(s0, x1, w1, vl);
                s1            = Ops::Fma(s1, x0, w1, vl);
                if (t + 2 < k_len) {
                    x1 = Ops::LoadInput(p, vl);
                    p += iw_stride;
                }
            }
            if (t < k_len) {
                const auto w0 = Ops::LoadWeight(wp, vl);
                s0            = Ops::Fma(s0, x0, w0, vl);
                s1            = Ops::Fma(s1, x1, w0, vl);
            }

            Ops::Store(outp + 0 * ow_stride, Ops::Clip(s0, min_v, max_v, vl), vl);
            Ops::Store(outp + 1 * ow_stride, Ops::Clip(s1, min_v, max_v, vl), vl);
        }
    }
}

// Multi-output edge block for 1xK unit-stride unit-dilation (kh == 1, sw == 1,
// dw == 1): computes `outputs` adjacent columns [owi, owi + outputs) that have
// varying left/right valid tap intervals (edge columns or narrow widths where
// ow < kw). Sharing the weight load across all valid outputs in the block and
// keeping `outputs` independent accumulators eliminates the serial 1-way FMA
// latency stall of single-column edge execution.
template <typename Ops, size_t outputs, size_t nb>
__attribute__((noinline)) void Conv1xKEdgeBlock(const typename Ops::Element * row,
                                                int64_t                       owi,
                                                int64_t                       kw,
                                                int64_t                       valid_w_begin,
                                                int64_t                       valid_w_end,
                                                int64_t                       iw_stride,
                                                const typename Ops::Element * weight,
                                                const float *                 bias,
                                                const typename Ops::Element * pad,
                                                bool                          has_pad,
                                                typename Ops::Element *       outp,
                                                float                         min_v,
                                                float                         max_v,
                                                int64_t                       ow_stride,
                                                size_t                        vl) {
    static_assert(outputs == 4 || outputs == 8);
    constexpr int64_t kNb  = static_cast<int64_t>(nb);
    constexpr int64_t kOut = static_cast<int64_t>(outputs);
    const auto        init = bias != nullptr ? Ops::LoadBias(bias, vl) : Ops::Zero(vl);
    const auto        pvec = has_pad ? Ops::LoadInput(pad, vl) : Ops::LoadInput(weight, vl);
    const auto *      base = row + (owi - valid_w_begin) * iw_stride;

    auto s0 = init, s1 = init, s2 = init, s3 = init;
    auto s4 = init, s5 = init, s6 = init, s7 = init;

    // If !has_pad, only taps that touch at least one valid column in [owi, owi + outputs) contribute.
    int64_t k_begin = 0;
    int64_t k_end   = kw;
    if (!has_pad) {
        const int64_t lo = valid_w_begin - (owi + kOut - 1);
        const int64_t hi = valid_w_end - owi;
        if (lo > k_begin) {
            k_begin = lo;
        }
        if (hi < k_end) {
            k_end = hi;
        }
    }

    for (int64_t kwi = k_begin; kwi < k_end; ++kwi) {
        const auto    w  = Ops::LoadWeight(weight + kwi * kNb, vl);
        const int64_t w0 = owi + kwi;
        const auto *  p  = base + kwi * iw_stride;
        if (w0 >= valid_w_begin && w0 + kOut <= valid_w_end) {
            s0 = Ops::Fma(s0, Ops::LoadInput(p + 0 * iw_stride, vl), w, vl);
            s1 = Ops::Fma(s1, Ops::LoadInput(p + 1 * iw_stride, vl), w, vl);
            s2 = Ops::Fma(s2, Ops::LoadInput(p + 2 * iw_stride, vl), w, vl);
            s3 = Ops::Fma(s3, Ops::LoadInput(p + 3 * iw_stride, vl), w, vl);
            if constexpr (outputs == 8) {
                s4 = Ops::Fma(s4, Ops::LoadInput(p + 4 * iw_stride, vl), w, vl);
                s5 = Ops::Fma(s5, Ops::LoadInput(p + 5 * iw_stride, vl), w, vl);
                s6 = Ops::Fma(s6, Ops::LoadInput(p + 6 * iw_stride, vl), w, vl);
                s7 = Ops::Fma(s7, Ops::LoadInput(p + 7 * iw_stride, vl), w, vl);
            }
        } else {
#define DW1XK_EDGE_LANE(J, ACC)                                                      \
    do {                                                                             \
        const int64_t pos = w0 + (J);                                                \
        if (pos >= valid_w_begin && pos < valid_w_end) {                             \
            (ACC) = Ops::Fma((ACC), Ops::LoadInput(p + (J) * iw_stride, vl), w, vl); \
        } else if (has_pad) {                                                        \
            (ACC) = Ops::Fma((ACC), pvec, w, vl);                                    \
        }                                                                            \
    } while (0)
            DW1XK_EDGE_LANE(0, s0);
            DW1XK_EDGE_LANE(1, s1);
            DW1XK_EDGE_LANE(2, s2);
            DW1XK_EDGE_LANE(3, s3);
            if constexpr (outputs == 8) {
                DW1XK_EDGE_LANE(4, s4);
                DW1XK_EDGE_LANE(5, s5);
                DW1XK_EDGE_LANE(6, s6);
                DW1XK_EDGE_LANE(7, s7);
            }
#undef DW1XK_EDGE_LANE
        }
    }

    Ops::Store(outp + 0 * ow_stride, Ops::Clip(s0, min_v, max_v, vl), vl);
    Ops::Store(outp + 1 * ow_stride, Ops::Clip(s1, min_v, max_v, vl), vl);
    Ops::Store(outp + 2 * ow_stride, Ops::Clip(s2, min_v, max_v, vl), vl);
    Ops::Store(outp + 3 * ow_stride, Ops::Clip(s3, min_v, max_v, vl), vl);
    if constexpr (outputs == 8) {
        Ops::Store(outp + 4 * ow_stride, Ops::Clip(s4, min_v, max_v, vl), vl);
        Ops::Store(outp + 5 * ow_stride, Ops::Clip(s5, min_v, max_v, vl), vl);
        Ops::Store(outp + 6 * ow_stride, Ops::Clip(s6, min_v, max_v, vl), vl);
        Ops::Store(outp + 7 * ow_stride, Ops::Clip(s7, min_v, max_v, vl), vl);
    }
}

// Fast path for kh == 1, sw == 1, dw == 1 (1xK horizontal strip DWConv).
template <typename Ops, size_t nb>
void DispatchCommon1xK(const typename Ops::Element * const * input_rows,
                       const typename Ops::Element *         weight,
                       const float *                         bias,
                       typename Ops::Element *               output,
                       float                                 min_v,
                       float                                 max_v,
                       int64_t                               input_row_count,
                       int64_t                               valid_w_begin,
                       int64_t                               valid_w_end,
                       int64_t                               iw_stride,
                       int64_t                               oh,
                       int64_t                               ow,
                       int64_t                               oh_stride,
                       int64_t                               ow_stride,
                       int64_t                               kw,
                       int64_t                               sh,
                       const typename Ops::Element *         pad,
                       bool                                  has_pad,
                       size_t                                vl) {
    constexpr size_t  kMaxOutputs  = Ops::kMax1xKOutputs;
    constexpr size_t  kEdgeOutputs = kMaxOutputs == 8 ? 8 : 4;
    constexpr int64_t kNb          = static_cast<int64_t>(nb);
    const auto        initial      = bias != nullptr ? Ops::LoadBias(bias, vl) : Ops::Zero(vl);
    const auto        pad_vec      = has_pad ? Ops::LoadInput(pad, vl) : Ops::LoadInput(weight, vl);

    // Dense interior span [dense_lo, dense_hi) where every tap [0, kw) is valid.
    int64_t dense_lo = valid_w_begin > 0 ? valid_w_begin : 0;
    int64_t dense_hi = valid_w_end - kw + 1;
    if (dense_lo > ow) {
        dense_lo = ow;
    }
    if (dense_hi < dense_lo) {
        dense_hi = dense_lo;
    }
    if (dense_hi > ow) {
        dense_hi = ow;
    }

    auto process_edge_span = [&](const typename Ops::Element * row, typename Ops::Element * row_output, int64_t beg,
                                 int64_t end) {
        int64_t owi = beg;
        while (owi + static_cast<int64_t>(kEdgeOutputs) <= end) {
            Conv1xKEdgeBlock<Ops, kEdgeOutputs, nb>(row, owi, kw, valid_w_begin, valid_w_end, iw_stride, weight, bias,
                                                    pad, has_pad, row_output + owi * ow_stride, min_v, max_v, ow_stride,
                                                    vl);
            owi += static_cast<int64_t>(kEdgeOutputs);
        }
        if constexpr (kEdgeOutputs == 8) {
            if (owi + 4 <= end) {
                Conv1xKEdgeBlock<Ops, 4, nb>(row, owi, kw, valid_w_begin, valid_w_end, iw_stride, weight, bias, pad,
                                             has_pad, row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
                owi += 4;
            }
        }
        while (owi < end) {
            const int64_t k_lo     = DepthwiseTapLower(valid_w_begin, owi, 1, kw);
            const int64_t k_hi     = DepthwiseTapLower(valid_w_end, owi, 1, kw);
            const int64_t k_hi_eff = k_hi > k_lo ? k_hi : k_lo;
            const int64_t k_len    = k_hi_eff - k_lo;
            auto          sum0     = initial;
            if (has_pad) {
                for (int64_t kwi = 0; kwi < k_lo; ++kwi) {
                    sum0 = Ops::Fma(sum0, pad_vec, Ops::LoadWeight(weight + kwi * kNb, vl), vl);
                }
                for (int64_t kwi = k_hi_eff; kwi < kw; ++kwi) {
                    sum0 = Ops::Fma(sum0, pad_vec, Ops::LoadWeight(weight + kwi * kNb, vl), vl);
                }
            }
            const auto * p  = row + (owi + k_lo - valid_w_begin) * iw_stride;
            const auto * wp = weight + k_lo * kNb;
            for (int64_t t = 0; t < k_len; ++t, p += iw_stride, wp += kNb) {
                sum0 = Ops::Fma(sum0, Ops::LoadInput(p, vl), Ops::LoadWeight(wp, vl), vl);
            }
            Ops::Store(row_output + owi * ow_stride, Ops::Clip(sum0, min_v, max_v, vl), vl);
            ++owi;
        }
    };

    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        const int64_t           row_index = ohi * sh;
        const auto *            row = row_index >= 0 && row_index < input_row_count ? input_rows[row_index] : nullptr;
        typename Ops::Element * row_output = output + ohi * oh_stride;
        if (row == nullptr) {
            auto row_acc = initial;
            if (has_pad) {
                for (int64_t kwi = 0; kwi < kw; ++kwi) {
                    row_acc = Ops::Fma(row_acc, pad_vec, Ops::LoadWeight(weight + kwi * kNb, vl), vl);
                }
            }
            const auto clipped = Ops::Clip(row_acc, min_v, max_v, vl);
            for (int64_t owi = 0; owi < ow; ++owi) {
                Ops::Store(row_output + owi * ow_stride, clipped, vl);
            }
            continue;
        }

        if (dense_lo > 0) {
            process_edge_span(row, row_output, 0, dense_lo);
        }

        int64_t owi = dense_lo;
        if (owi < dense_hi) {
            if (owi + static_cast<int64_t>(kMaxOutputs) <= dense_hi) {
                const int64_t blocks = (dense_hi - owi) / static_cast<int64_t>(kMaxOutputs);
                Conv1xKRunLoop<Ops, kMaxOutputs, nb>(row + (owi - valid_w_begin) * iw_stride, blocks, kw, iw_stride,
                                                     weight, bias, row_output + owi * ow_stride, min_v, max_v,
                                                     ow_stride, vl);
                owi += blocks * static_cast<int64_t>(kMaxOutputs);
            }
            if constexpr (kMaxOutputs == 8) {
                if (owi + 4 <= dense_hi) {
                    Conv1xKRunLoop<Ops, 4, nb>(row + (owi - valid_w_begin) * iw_stride, 1, kw, iw_stride, weight, bias,
                                               row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
                    owi += 4;
                }
            }
            if (owi + 2 <= dense_hi) {
                Conv1xKRunLoop<Ops, 2, nb>(row + (owi - valid_w_begin) * iw_stride, 1, kw, iw_stride, weight, bias,
                                           row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
                owi += 2;
            }
            if (owi < dense_hi) {
                auto         sum0 = initial;
                const auto * p    = row + (owi - valid_w_begin) * iw_stride;
                const auto * wp   = weight;
                for (int64_t t = 0; t < kw; ++t, p += iw_stride, wp += kNb) {
                    sum0 = Ops::Fma(sum0, Ops::LoadInput(p, vl), Ops::LoadWeight(wp, vl), vl);
                }
                Ops::Store(row_output + owi * ow_stride, Ops::Clip(sum0, min_v, max_v, vl), vl);
                ++owi;
            }
        }

        if (dense_hi < ow) {
            process_edge_span(row, row_output, dense_hi, ow);
        }
    }
}

// Compacted Kx1 vertical strip loop (kw == 1): valid (rebased_row, weight)
// pairs are compacted once per output row by the caller, removing all per-block
// row bounds checks, null-row branches, and 1-iteration kwi loops. Because no
// horizontal input ring registers are needed, column blocking widens up to 16 /
// 8 / 4 outputs without spilling.
template <typename Ops, size_t outputs>
__attribute__((noinline)) void ConvKx1RunLoop(const typename Ops::Element * const * valid_rows,
                                              const typename Ops::Element * const * valid_weights,
                                              int64_t                               valid_count,
                                              int64_t                               blocks,
                                              int64_t                               base_col_off,
                                              int64_t                               out_step,
                                              const float *                         init_buf,
                                              typename Ops::Element *               output,
                                              float                                 min_v,
                                              float                                 max_v,
                                              int64_t                               ow_stride,
                                              size_t                                vl) {
    static_assert(outputs == 1 || outputs == 2 || outputs == 4 || outputs == 8 || outputs == 16);

    for (int64_t blk = 0; blk < blocks; ++blk) {
        const int64_t col_off = base_col_off + blk * static_cast<int64_t>(outputs) * out_step;
        auto *        outp    = output + blk * static_cast<int64_t>(outputs) * ow_stride;
        const auto    init    = init_buf != nullptr ? Ops::LoadBias(init_buf, vl) : Ops::Zero(vl);

        auto s0  = init;
        auto s1  = init;
        auto s2  = init;
        auto s3  = init;
        auto s4  = init;
        auto s5  = init;
        auto s6  = init;
        auto s7  = init;
        auto s8  = init;
        auto s9  = init;
        auto s10 = init;
        auto s11 = init;
        auto s12 = init;
        auto s13 = init;
        auto s14 = init;
        auto s15 = init;

        for (int64_t t = 0; t < valid_count; ++t) {
            const auto   w = Ops::LoadWeight(valid_weights[t], vl);
            const auto * p = valid_rows[t] + col_off;
            s0             = Ops::Fma(s0, Ops::LoadInput(p + 0 * out_step, vl), w, vl);
            if constexpr (outputs > 1) {
                s1 = Ops::Fma(s1, Ops::LoadInput(p + 1 * out_step, vl), w, vl);
            }
            if constexpr (outputs > 2) {
                s2 = Ops::Fma(s2, Ops::LoadInput(p + 2 * out_step, vl), w, vl);
                s3 = Ops::Fma(s3, Ops::LoadInput(p + 3 * out_step, vl), w, vl);
            }
            if constexpr (outputs > 4) {
                s4 = Ops::Fma(s4, Ops::LoadInput(p + 4 * out_step, vl), w, vl);
                s5 = Ops::Fma(s5, Ops::LoadInput(p + 5 * out_step, vl), w, vl);
                s6 = Ops::Fma(s6, Ops::LoadInput(p + 6 * out_step, vl), w, vl);
                s7 = Ops::Fma(s7, Ops::LoadInput(p + 7 * out_step, vl), w, vl);
            }
            if constexpr (outputs > 8) {
                s8  = Ops::Fma(s8, Ops::LoadInput(p + 8 * out_step, vl), w, vl);
                s9  = Ops::Fma(s9, Ops::LoadInput(p + 9 * out_step, vl), w, vl);
                s10 = Ops::Fma(s10, Ops::LoadInput(p + 10 * out_step, vl), w, vl);
                s11 = Ops::Fma(s11, Ops::LoadInput(p + 11 * out_step, vl), w, vl);
                s12 = Ops::Fma(s12, Ops::LoadInput(p + 12 * out_step, vl), w, vl);
                s13 = Ops::Fma(s13, Ops::LoadInput(p + 13 * out_step, vl), w, vl);
                s14 = Ops::Fma(s14, Ops::LoadInput(p + 14 * out_step, vl), w, vl);
                s15 = Ops::Fma(s15, Ops::LoadInput(p + 15 * out_step, vl), w, vl);
            }
        }

        Ops::Store(outp + 0 * ow_stride, Ops::Clip(s0, min_v, max_v, vl), vl);
        if constexpr (outputs > 1) {
            Ops::Store(outp + 1 * ow_stride, Ops::Clip(s1, min_v, max_v, vl), vl);
        }
        if constexpr (outputs > 2) {
            Ops::Store(outp + 2 * ow_stride, Ops::Clip(s2, min_v, max_v, vl), vl);
            Ops::Store(outp + 3 * ow_stride, Ops::Clip(s3, min_v, max_v, vl), vl);
        }
        if constexpr (outputs > 4) {
            Ops::Store(outp + 4 * ow_stride, Ops::Clip(s4, min_v, max_v, vl), vl);
            Ops::Store(outp + 5 * ow_stride, Ops::Clip(s5, min_v, max_v, vl), vl);
            Ops::Store(outp + 6 * ow_stride, Ops::Clip(s6, min_v, max_v, vl), vl);
            Ops::Store(outp + 7 * ow_stride, Ops::Clip(s7, min_v, max_v, vl), vl);
        }
        if constexpr (outputs > 8) {
            Ops::Store(outp + 8 * ow_stride, Ops::Clip(s8, min_v, max_v, vl), vl);
            Ops::Store(outp + 9 * ow_stride, Ops::Clip(s9, min_v, max_v, vl), vl);
            Ops::Store(outp + 10 * ow_stride, Ops::Clip(s10, min_v, max_v, vl), vl);
            Ops::Store(outp + 11 * ow_stride, Ops::Clip(s11, min_v, max_v, vl), vl);
            Ops::Store(outp + 12 * ow_stride, Ops::Clip(s12, min_v, max_v, vl), vl);
            Ops::Store(outp + 13 * ow_stride, Ops::Clip(s13, min_v, max_v, vl), vl);
            Ops::Store(outp + 14 * ow_stride, Ops::Clip(s14, min_v, max_v, vl), vl);
            Ops::Store(outp + 15 * ow_stride, Ops::Clip(s15, min_v, max_v, vl), vl);
        }
    }
}

// Fast path for kw == 1 with kh <= 64 (Kx1 vertical strip DWConv).
template <typename Ops, size_t nb>
void DispatchCommonKx1(const typename Ops::Element * const * input_rows,
                       const typename Ops::Element *         weight,
                       const float *                         bias,
                       typename Ops::Element *               output,
                       float                                 min_v,
                       float                                 max_v,
                       int64_t                               input_row_count,
                       int64_t                               valid_w_begin,
                       int64_t                               valid_w_end,
                       int64_t                               iw_stride,
                       int64_t                               oh,
                       int64_t                               ow,
                       int64_t                               oh_stride,
                       int64_t                               ow_stride,
                       int64_t                               kh,
                       int64_t                               sh,
                       int64_t                               sw,
                       int64_t                               dh,
                       const typename Ops::Element *         pad,
                       bool                                  has_pad,
                       size_t                                vl) {
    constexpr size_t  kMaxOutputs     = Ops::kMaxKx1Outputs;
    constexpr int64_t kMaxCompactRows = 64;
    constexpr int64_t kNb             = static_cast<int64_t>(nb);

    const auto        initial  = bias != nullptr ? Ops::LoadBias(bias, vl) : Ops::Zero(vl);
    const auto        pad_vec  = has_pad ? Ops::LoadInput(pad, vl) : Ops::LoadInput(weight, vl);
    const int64_t     out_step = sw * iw_stride;
    alignas(64) float row_init_storage[128];

    // Valid output column span [col_lo, col_hi) where valid_w_begin <= owi*sw < valid_w_end.
    int64_t col_lo = valid_w_begin <= 0 ? 0 : (valid_w_begin + sw - 1) / sw;
    int64_t col_hi = valid_w_end <= 0 ? 0 : (valid_w_end + sw - 1) / sw;
    if (col_lo > ow) {
        col_lo = ow;
    }
    if (col_hi > ow) {
        col_hi = ow;
    }
    if (col_hi < col_lo) {
        col_hi = col_lo;
    }

    const typename Ops::Element * valid_rows[kMaxCompactRows];
    const typename Ops::Element * valid_weights[kMaxCompactRows];

    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        const int64_t row_start     = ohi * sh;
        auto          row_base_acc  = initial;
        bool          added_pad_acc = false;
        int64_t       valid_count   = 0;

        for (int64_t khi = 0; khi < kh; ++khi) {
            const int64_t row_index = row_start + khi * dh;
            const auto *  row       = row_index >= 0 && row_index < input_row_count ? input_rows[row_index] : nullptr;
            const auto *  w_ptr     = weight + khi * kNb;
            if (row != nullptr) {
                valid_rows[valid_count]    = row;
                valid_weights[valid_count] = w_ptr;
                ++valid_count;
            } else if (has_pad) {
                row_base_acc  = Ops::Fma(row_base_acc, pad_vec, Ops::LoadWeight(w_ptr, vl), vl);
                added_pad_acc = true;
            }
        }

        typename Ops::Element * row_output = output + ohi * oh_stride;
        if (valid_count == 0) {
            const auto clipped = Ops::Clip(row_base_acc, min_v, max_v, vl);
            for (int64_t owi = 0; owi < ow; ++owi) {
                Ops::Store(row_output + owi * ow_stride, clipped, vl);
            }
            continue;
        }

        if (col_lo > 0 || col_hi < ow) {
            auto pad_col_acc = row_base_acc;
            if (has_pad) {
                for (int64_t t = 0; t < valid_count; ++t) {
                    pad_col_acc = Ops::Fma(pad_col_acc, pad_vec, Ops::LoadWeight(valid_weights[t], vl), vl);
                }
            }
            const auto clipped = Ops::Clip(pad_col_acc, min_v, max_v, vl);
            for (int64_t owi = 0; owi < col_lo; ++owi) {
                Ops::Store(row_output + owi * ow_stride, clipped, vl);
            }
            for (int64_t owi = col_hi; owi < ow; ++owi) {
                Ops::Store(row_output + owi * ow_stride, clipped, vl);
            }
        }

        if (col_lo == col_hi) {
            continue;
        }

        const float * init_ptr = bias;
        if (added_pad_acc) {
            Ops::StoreAcc(row_init_storage, row_base_acc, vl);
            init_ptr = row_init_storage;
        }

        int64_t owi = col_lo;
        if (owi + static_cast<int64_t>(kMaxOutputs) <= col_hi) {
            const int64_t blocks = (col_hi - owi) / static_cast<int64_t>(kMaxOutputs);
            ConvKx1RunLoop<Ops, kMaxOutputs>(valid_rows, valid_weights, valid_count, blocks,
                                             (owi * sw - valid_w_begin) * iw_stride, out_step, init_ptr,
                                             row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
            owi += blocks * static_cast<int64_t>(kMaxOutputs);
        }
        if constexpr (kMaxOutputs >= 16) {
            if (owi + 8 <= col_hi) {
                ConvKx1RunLoop<Ops, 8>(valid_rows, valid_weights, valid_count, 1,
                                       (owi * sw - valid_w_begin) * iw_stride, out_step, init_ptr,
                                       row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
                owi += 8;
            }
        }
        if constexpr (kMaxOutputs >= 8) {
            if (owi + 4 <= col_hi) {
                ConvKx1RunLoop<Ops, 4>(valid_rows, valid_weights, valid_count, 1,
                                       (owi * sw - valid_w_begin) * iw_stride, out_step, init_ptr,
                                       row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
                owi += 4;
            }
        }
        if (owi + 2 <= col_hi) {
            ConvKx1RunLoop<Ops, 2>(valid_rows, valid_weights, valid_count, 1, (owi * sw - valid_w_begin) * iw_stride,
                                   out_step, init_ptr, row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
            owi += 2;
        }
        if (owi < col_hi) {
            ConvKx1RunLoop<Ops, 1>(valid_rows, valid_weights, valid_count, 1, (owi * sw - valid_w_begin) * iw_stride,
                                   out_step, init_ptr, row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
        }
    }
}

// Piecewise-constant valid-tap run decomposition for arbitrary (kh, kw, sh,
// sw, dh, dw): every contiguous column run sharing the same valid tap interval
// [k_lo, k_hi) hoists all padding contributions once and executes unchecked
// multi-output RVV blocks.
template <typename Ops, size_t max_outputs, size_t nb>
void DispatchCommon(const typename Ops::Element * const * input_rows,
                    const typename Ops::Element *         weight,
                    const float *                         bias,
                    typename Ops::Element *               output,
                    float                                 min_v,
                    float                                 max_v,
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
                    const typename Ops::Element *         pad) {
    static_assert(max_outputs == 2 || max_outputs == 4 || max_outputs == 8);
    const size_t vl      = Ops::SetVl(cin);
    const auto   pad_vec = pad != nullptr ? Ops::LoadInput(pad, vl) : Ops::LoadInput(weight, vl);
    const bool   has_pad = pad != nullptr && Ops::HasNonZero(pad_vec, vl);

    if (kh == 1 && sw == 1 && dw == 1) {
        DispatchCommon1xK<Ops, nb>(input_rows, weight, bias, output, min_v, max_v, input_row_count, valid_w_begin,
                                   valid_w_end, iw_stride, oh, ow, oh_stride, ow_stride, kw, sh, pad, has_pad, vl);
        return;
    }
    if (kw == 1 && kh <= 64) {
        DispatchCommonKx1<Ops, nb>(input_rows, weight, bias, output, min_v, max_v, input_row_count, valid_w_begin,
                                   valid_w_end, iw_stride, oh, ow, oh_stride, ow_stride, kh, sh, sw, dh, pad, has_pad,
                                   vl);
        return;
    }

    const auto initial = bias != nullptr ? Ops::LoadBias(bias, vl) : Ops::Zero(vl);

    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        const int64_t row_start     = ohi * sh;
        auto          row_base_acc  = initial;
        bool          has_valid_row = false;
        for (int64_t khi = 0; khi < kh; ++khi) {
            const int64_t row_index = row_start + khi * dh;
            const auto *  row       = row_index >= 0 && row_index < input_row_count ? input_rows[row_index] : nullptr;
            if (row != nullptr) {
                has_valid_row = true;
            } else if (has_pad) {
                const auto * w_row = weight + khi * kw * static_cast<int64_t>(nb);
                for (int64_t kwi = 0; kwi < kw; ++kwi) {
                    row_base_acc = Ops::Fma(row_base_acc, pad_vec,
                                            Ops::LoadWeight(w_row + kwi * static_cast<int64_t>(nb), vl), vl);
                }
            }
        }

        typename Ops::Element * row_output = output + ohi * oh_stride;
        if (!has_valid_row) {
            const auto clipped = Ops::Clip(row_base_acc, min_v, max_v, vl);
            for (int64_t owi = 0; owi < ow; ++owi) {
                Ops::Store(row_output + owi * ow_stride, clipped, vl);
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

            auto run_init = row_base_acc;
            if (has_pad && (k_lo > 0 || k_hi_eff < kw)) {
                for (int64_t khi = 0; khi < kh; ++khi) {
                    const int64_t row_index = row_start + khi * dh;
                    const auto *  row = row_index >= 0 && row_index < input_row_count ? input_rows[row_index] : nullptr;
                    if (row == nullptr) {
                        continue;
                    }
                    const auto * w_row = weight + khi * kw * static_cast<int64_t>(nb);
                    for (int64_t kwi = 0; kwi < k_lo; ++kwi) {
                        run_init = Ops::Fma(run_init, pad_vec,
                                            Ops::LoadWeight(w_row + kwi * static_cast<int64_t>(nb), vl), vl);
                    }
                    for (int64_t kwi = k_hi_eff; kwi < kw; ++kwi) {
                        run_init = Ops::Fma(run_init, pad_vec,
                                            Ops::LoadWeight(w_row + kwi * static_cast<int64_t>(nb), vl), vl);
                    }
                }
            }

            if (k_lo == k_hi_eff) {
                const auto clipped = Ops::Clip(run_init, min_v, max_v, vl);
                for (; owi < run_end; ++owi) {
                    Ops::Store(row_output + owi * ow_stride, clipped, vl);
                }
                continue;
            }

            while (owi + static_cast<int64_t>(max_outputs) <= run_end) {
                ConvRunBlockCommon<Ops, max_outputs, nb>(
                    input_rows, input_row_count, row_start, kh, kw, dh, dw, sw, k_lo, k_hi_eff, valid_w_begin, owi,
                    iw_stride, weight, run_init, row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
                owi += static_cast<int64_t>(max_outputs);
            }
            if constexpr (max_outputs == 8) {
                if (owi + 4 <= run_end) {
                    ConvRunBlockCommon<Ops, 4, nb>(input_rows, input_row_count, row_start, kh, kw, dh, dw, sw, k_lo,
                                                   k_hi_eff, valid_w_begin, owi, iw_stride, weight, run_init,
                                                   row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
                    owi += 4;
                }
            }
            if (owi + 2 <= run_end) {
                ConvRunBlockCommon<Ops, 2, nb>(input_rows, input_row_count, row_start, kh, kw, dh, dw, sw, k_lo,
                                               k_hi_eff, valid_w_begin, owi, iw_stride, weight, run_init,
                                               row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
                owi += 2;
            }
            if (owi < run_end) {
                ConvRunBlockCommon<Ops, 1, nb>(input_rows, input_row_count, row_start, kh, kw, dh, dw, sw, k_lo,
                                               k_hi_eff, valid_w_begin, owi, iw_stride, weight, run_init,
                                               row_output + owi * ow_stride, min_v, max_v, ow_stride, vl);
                ++owi;
            }
        }
    }
}

}  // namespace

// The trailing `void*`s are the spe_mmt4d-style epilogue (AddBias.bias (f32,
// already offset to this ci block, may be null) + MinMaxClip.f_* clip bounds;
// nullptr -> no bias / unbounded clip) and the per-input-channel window pad
// fill value (nullptr -> literal zero).
template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_conv2d_dw_nc(const T * const * input_rows,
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
                      void *            epilogue,
                      void *            pad) {
    if (nb > cinn::backends::DepthwiseLmul2Capacity(__riscv_vlenb() * 8, sizeof(T) * 8)) {
        throw std::invalid_argument("depthwise NB exceeds the device LMUL=2 capacity");
    }
    if (cin <= 0 || cin > static_cast<int64_t>(nb)) {
        throw std::invalid_argument("depthwise live channels must be within the packed NB");
    }
    if (oh <= 0 || ow <= 0) {
        return;
    }
    static_assert(epilogue_type == DepthwiseEpilogue(false));
    const auto *  epi   = static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const float * bias  = (epi != nullptr) ? epi->parameters.AddBias.bias : nullptr;
    const float   min_v = (epi != nullptr) ? epi->parameters.MinMaxClip.f_min_value : numeric_limits_min<T>();
    const float   max_v = (epi != nullptr) ? epi->parameters.MinMaxClip.f_max_value : numeric_limits_max<T>();
    const T *     pad_t = static_cast<const T *>(pad);
    if constexpr (std::is_same<T, float>::value) {
        if (__riscv_vsetvlmax_e32m1() >= static_cast<size_t>(cin)) {
            Dispatch<F32M1Ops, 8, nb, kh, kw, sh, sw, dh, dw>(
                input_rows, static_cast<const float *>(weight), bias, static_cast<float *>(out), min_v, max_v,
                input_row_count, valid_w_begin, valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, pad_t);
        } else {
            Dispatch<F32M2Ops, 4, nb, kh, kw, sh, sw, dh, dw>(
                input_rows, static_cast<const float *>(weight), bias, static_cast<float *>(out), min_v, max_v,
                input_row_count, valid_w_begin, valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, pad_t);
        }
    } else {
        if (__riscv_vsetvlmax_e16mf2() >= static_cast<size_t>(cin)) {
            Dispatch<F16Mf2M1Ops, 8, nb, kh, kw, sh, sw, dh, dw>(
                input_rows, static_cast<const _spe_fp16_ *>(weight), bias, static_cast<_spe_fp16_ *>(out), min_v, max_v,
                input_row_count, valid_w_begin, valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, pad_t);
        } else if (__riscv_vsetvlmax_e16m1() >= static_cast<size_t>(cin)) {
            Dispatch<F16M1M2Ops, 4, nb, kh, kw, sh, sw, dh, dw>(
                input_rows, static_cast<const _spe_fp16_ *>(weight), bias, static_cast<_spe_fp16_ *>(out), min_v, max_v,
                input_row_count, valid_w_begin, valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, pad_t);
        } else {
            Dispatch<F16M2M4Ops, 2, nb, kh, kw, sh, sw, dh, dw>(
                input_rows, static_cast<const _spe_fp16_ *>(weight), bias, static_cast<_spe_fp16_ *>(out), min_v, max_v,
                input_row_count, valid_w_begin, valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, pad_t);
        }
    }
}

#define INSTANTIATE_DW(T, EPILOGUE, NB, K, S, D)                                                                   \
    template void mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<T, NB, K, K, S, S, D, D, EPILOGUE>(            \
        const T * const *, void *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, \
        int64_t, void *, void *);

SPE_DEPTHWISE_INSTANCES(INSTANTIATE_DW, float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)
SPE_DEPTHWISE_INSTANCES(INSTANTIATE_DW, _spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)

#undef INSTANTIATE_DW

template <typename T, size_t nb, size_t epilogue_type>
void spe_conv2d_dw_nc_common(const T * const * input_rows,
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
    if (nb > cinn::backends::DepthwiseLmul2Capacity(__riscv_vlenb() * 8, sizeof(T) * 8)) {
        throw std::invalid_argument("depthwise NB exceeds the device LMUL=2 capacity");
    }
    if (cin <= 0 || cin > static_cast<int64_t>(nb)) {
        throw std::invalid_argument("depthwise live channels must be within the packed NB");
    }
    if (kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0) {
        throw std::invalid_argument("depthwise geometry parameters must be positive");
    }
    if (oh <= 0 || ow <= 0) {
        return;
    }
    static_assert(epilogue_type == DepthwiseEpilogue(false));
    const auto *  epi   = static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const float * bias  = (epi != nullptr) ? epi->parameters.AddBias.bias : nullptr;
    const float   min_v = (epi != nullptr) ? epi->parameters.MinMaxClip.f_min_value : numeric_limits_min<T>();
    const float   max_v = (epi != nullptr) ? epi->parameters.MinMaxClip.f_max_value : numeric_limits_max<T>();
    const T *     pad_t = static_cast<const T *>(pad);
    if constexpr (std::is_same<T, float>::value) {
        if (__riscv_vsetvlmax_e32m1() >= static_cast<size_t>(cin)) {
            DispatchCommon<F32M1Ops, 8, nb>(input_rows, static_cast<const float *>(weight), bias,
                                            static_cast<float *>(out), min_v, max_v, input_row_count, valid_w_begin,
                                            valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, kh, kw, sh, sw,
                                            dh, dw, pad_t);
        } else {
            DispatchCommon<F32M2Ops, 4, nb>(input_rows, static_cast<const float *>(weight), bias,
                                            static_cast<float *>(out), min_v, max_v, input_row_count, valid_w_begin,
                                            valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, kh, kw, sh, sw,
                                            dh, dw, pad_t);
        }
    } else {
        if (__riscv_vsetvlmax_e16mf2() >= static_cast<size_t>(cin)) {
            DispatchCommon<F16Mf2M1Ops, 8, nb>(input_rows, static_cast<const _spe_fp16_ *>(weight), bias,
                                               static_cast<_spe_fp16_ *>(out), min_v, max_v, input_row_count,
                                               valid_w_begin, valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride,
                                               kh, kw, sh, sw, dh, dw, pad_t);
        } else if (__riscv_vsetvlmax_e16m1() >= static_cast<size_t>(cin)) {
            DispatchCommon<F16M1M2Ops, 4, nb>(input_rows, static_cast<const _spe_fp16_ *>(weight), bias,
                                              static_cast<_spe_fp16_ *>(out), min_v, max_v, input_row_count,
                                              valid_w_begin, valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride,
                                              kh, kw, sh, sw, dh, dw, pad_t);
        } else {
            DispatchCommon<F16M2M4Ops, 2, nb>(input_rows, static_cast<const _spe_fp16_ *>(weight), bias,
                                              static_cast<_spe_fp16_ *>(out), min_v, max_v, input_row_count,
                                              valid_w_begin, valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride,
                                              kh, kw, sh, sw, dh, dw, pad_t);
        }
    }
}

#define INSTANTIATE_DW_COMMON(T, EPILOGUE, NB)                                                                     \
    template void mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc_common<T, NB, EPILOGUE>(                       \
        const T * const *, void *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, \
        int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void *, void *);

SPE_DEPTHWISE_COMMON_INSTANCES(INSTANTIATE_DW_COMMON, float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)
SPE_DEPTHWISE_COMMON_INSTANCES(INSTANTIATE_DW_COMMON, _spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)

#undef INSTANTIATE_DW_COMMON

}  // namespace mlir::speir::spekernel_ext::rvv
