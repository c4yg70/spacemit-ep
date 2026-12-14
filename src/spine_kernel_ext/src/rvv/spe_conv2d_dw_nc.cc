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
    using Element     = float;
    using InputVector = vfloat32m1_t;
    using Accumulator = vfloat32m1_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e32m1(count); }

    static Accumulator Zero(size_t vl) { return __riscv_vfmv_v_f_f32m1(0.0f, vl); }

    static InputVector LoadInput(const Element * source, size_t vl) { return __riscv_vle32_v_f32m1(source, vl); }

    static InputVector LoadWeight(const Element * source, size_t vl) { return __riscv_vle32_v_f32m1(source, vl); }

    static Accumulator LoadBias(const float * source, size_t vl) { return __riscv_vle32_v_f32m1(source, vl); }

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
    using Element     = float;
    using InputVector = vfloat32m2_t;
    using Accumulator = vfloat32m2_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e32m2(count); }

    static Accumulator Zero(size_t vl) { return __riscv_vfmv_v_f_f32m2(0.0f, vl); }

    static InputVector LoadInput(const Element * source, size_t vl) { return __riscv_vle32_v_f32m2(source, vl); }

    static InputVector LoadWeight(const Element * source, size_t vl) { return __riscv_vle32_v_f32m2(source, vl); }

    static Accumulator LoadBias(const float * source, size_t vl) { return __riscv_vle32_v_f32m2(source, vl); }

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
    using Element     = _spe_fp16_;
    using InputVector = vfloat16mf2_t;
    using Accumulator = vfloat32m1_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e16mf2(count); }

    static Accumulator Zero(size_t vl) { return __riscv_vfmv_v_f_f32m1(0.0f, vl); }

    static InputVector LoadInput(const Element * source, size_t vl) { return __riscv_vle16_v_f16mf2(source, vl); }

    static InputVector LoadWeight(const Element * source, size_t vl) { return __riscv_vle16_v_f16mf2(source, vl); }

    static Accumulator LoadBias(const float * source, size_t vl) { return __riscv_vle32_v_f32m1(source, vl); }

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
    using Element     = _spe_fp16_;
    using InputVector = vfloat16m1_t;
    using Accumulator = vfloat32m2_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e16m1(count); }

    static Accumulator Zero(size_t vl) { return __riscv_vfmv_v_f_f32m2(0.0f, vl); }

    static InputVector LoadInput(const Element * source, size_t vl) { return __riscv_vle16_v_f16m1(source, vl); }

    static InputVector LoadWeight(const Element * source, size_t vl) { return __riscv_vle16_v_f16m1(source, vl); }

    static Accumulator LoadBias(const float * source, size_t vl) { return __riscv_vle32_v_f32m2(source, vl); }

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
    using Element     = _spe_fp16_;
    using InputVector = vfloat16m2_t;
    using Accumulator = vfloat32m4_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e16m2(count); }

    static Accumulator Zero(size_t vl) { return __riscv_vfmv_v_f_f32m4(0.0f, vl); }

    static InputVector LoadInput(const Element * source, size_t vl) { return __riscv_vle16_v_f16m2(source, vl); }

    static InputVector LoadWeight(const Element * source, size_t vl) { return __riscv_vle16_v_f16m2(source, vl); }

    static Accumulator LoadBias(const float * source, size_t vl) { return __riscv_vle32_v_f32m4(source, vl); }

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

// The mixed path: denseness is a PER-POSITION property, not a per-call one.
// Output column owi is dense iff its whole tap span [owi*sw, owi*sw +
// (kw-1)*dw] lies inside [valid_w_begin, valid_w_end); output row ohi is
// dense iff all its kh row table entries are non-null. A SAME-padded plane
// folds the pad into the call's W range (valid_w_begin > 0) or brings null
// rows at the strip edges, which the whole-call interior test rejects — yet
// only the boundary positions need the checked path, so each row's dense
// middle runs the unchecked cascade and only its boundary columns (and fully
// padded rows) take the edge path.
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
    // Dense column range [lo, hi) clamped into [0, ow]: the first output
    // column whose taps start at/after valid_w_begin, and one past the last
    // whose taps end before valid_w_end.
    const int64_t lo =
        valid_w_begin <= 0 ? 0 : (valid_w_begin + static_cast<int64_t>(sw) - 1) / static_cast<int64_t>(sw);
    const int64_t last_col = valid_w_end - 1 - static_cast<int64_t>((kw - 1) * dw);
    int64_t       hi       = last_col < 0 ? 0 : last_col / static_cast<int64_t>(sw) + 1;
    if (hi < lo) {
        hi = lo;
    }
    const int64_t lo_clamped = lo < ow ? lo : ow;
    const int64_t hi_clamped = hi < ow ? hi : ow;

    const typename Ops::Element * rows[kh];
    const typename Ops::Element * rebased[kh];
    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        bool rows_valid = true;
        for (size_t khi = 0; khi < kh; ++khi) {
            const int64_t row_index = ohi * sh + khi * dh;
            rows[khi]               = row_index < input_row_count ? input_rows[row_index] : nullptr;
            if (rows[khi] == nullptr) {
                rows_valid = false;
            }
        }
        typename Ops::Element * row_output = output + ohi * oh_stride;
        if (rows_valid && lo_clamped < hi_clamped) {
            // Rebase to window column 0 (ConvBlock's offsets are
            // window-absolute). The rebased pointer value may sit before the
            // row's object on pad-shifted windows, but every dense column's
            // load lands at or after the row base — the same convention
            // ConvEdgeColumns' row_base uses.
            for (size_t khi = 0; khi < kh; ++khi) {
                rebased[khi] = rows[khi] - valid_w_begin * iw_stride;
            }
            ConvFastColumns<Ops, max_outputs, nb, kh, kw, sw, dh, dw>(
                rebased, lo_clamped, hi_clamped, weight, bias, row_output, min_v, max_v, cin, iw_stride, ow_stride);
            if (lo_clamped > 0) {
                ConvEdgeColumns<Ops, nb, kh, kw, sw, dh, dw>(rows, weight, bias, valid_w_begin, valid_w_end, iw_stride,
                                                             cin, 0, lo_clamped, row_output, min_v, max_v, ow_stride,
                                                             pad);
            }
            if (hi_clamped < ow) {
                ConvEdgeColumns<Ops, nb, kh, kw, sw, dh, dw>(rows, weight, bias, valid_w_begin, valid_w_end, iw_stride,
                                                             cin, hi_clamped, ow, row_output, min_v, max_v, ow_stride,
                                                             pad);
            }
        } else {
            ConvEdgeColumns<Ops, nb, kh, kw, sw, dh, dw>(rows, weight, bias, valid_w_begin, valid_w_end, iw_stride, cin,
                                                         0, ow, row_output, min_v, max_v, ow_stride, pad);
        }
    }
}

// Interior -> merged fast path; anything else -> the per-position hybrid. The
// caller has already selected an LMUL that covers the live channel count.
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
    const auto   initial = bias != nullptr ? Ops::LoadBias(bias, vl) : Ops::Zero(vl);
    const auto   pad_vec = pad != nullptr ? Ops::LoadInput(pad, vl) : Ops::LoadInput(weight, vl);

    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        const int64_t row_start     = ohi * sh;
        auto          row_base_acc  = initial;
        bool          has_valid_row = false;
        for (int64_t khi = 0; khi < kh; ++khi) {
            const int64_t row_index = row_start + khi * dh;
            const auto *  row       = row_index >= 0 && row_index < input_row_count ? input_rows[row_index] : nullptr;
            if (row != nullptr) {
                has_valid_row = true;
            } else if (pad != nullptr) {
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
            if (pad != nullptr && (k_lo > 0 || k_hi_eff < kw)) {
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
