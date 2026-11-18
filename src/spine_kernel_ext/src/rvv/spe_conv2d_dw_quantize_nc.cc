// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_ext.h"
#include <algorithm>
#include <cassert>
#include <limits>
#include <riscv_vector.h>
#include <utility>

namespace mlir::speir::spekernel_ext::rvv {
namespace {

// Register groups follow the live channel count and VLEN, independently of
// packed NB. Four interior outputs use at most eight accumulator registers
// with m2; m1 covers a complete live block when capacity permits.
template <int lmul> struct QuantizedOps;

template <> struct QuantizedOps<1> {
    using Wide  = vint16mf2_t;
    using Sum   = vint32m1_t;
    using Float = vfloat32m1_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e8mf4(count); }

    static Wide LoadWide(const int8_t * p, size_t vl) {
        return __riscv_vsext_vf2_i16mf2(__riscv_vle8_v_i8mf4(p, vl), vl);
    }

    static Sum Mac(Sum sum, Wide input, Wide weight, size_t vl) {
        return __riscv_vwmacc_vv_i32m1(sum, input, weight, vl);
    }

    static Sum Correction(const int32_t * p, size_t vl) {
        return p ? __riscv_vle32_v_i32m1(p, vl) : __riscv_vmv_v_x_i32m1(0, vl);
    }

    static Float LoadScale(const float * p, size_t vl) { return __riscv_vle32_v_f32m1(p, vl); }

    static Float Bias(const float * p, size_t vl) {
        return p ? __riscv_vle32_v_f32m1(p, vl) : __riscv_vfmv_v_f_f32m1(0.0f, vl);
    }

    static Sum AddProduct(Sum sum, const int8_t * input, Wide weight, size_t vl) {
        return input ? Mac(sum, LoadWide(input, vl), weight, vl) : sum;
    }

    static void StoreRequantized(int8_t *     out,
                                 vint32m1_t   sum,
                                 vfloat32m1_t scale,
                                 vfloat32m1_t bias,
                                 int32_t      zp,
                                 float        lower,
                                 float        upper,
                                 size_t       vl) {
        // Same f32 multiply-add as the scalar RISC-V requantizing epilogue.
        auto       normalized = __riscv_vfmacc_vv_f32m1(bias, __riscv_vfcvt_f_x_v_f32m1(sum, vl), scale, vl);
        const auto nan        = __riscv_vmfne_vv_f32m1_b32(normalized, normalized, vl);
        normalized            = __riscv_vfmerge_vfm_f32m1(normalized, 0.0f, nan, vl);
        // Integer clip bounds are shifted out of the output encoding once per
        // call. Clamping before conversion also handles infinite arithmetic.
        normalized            = __riscv_vfmax_vf_f32m1(normalized, lower, vl);
        normalized            = __riscv_vfmin_vf_f32m1(normalized, upper, vl);
        auto rounded          = __riscv_vfcvt_x_f_v_i32m1_rm(normalized, __RISCV_FRM_RNE, vl);
        rounded               = __riscv_vadd_vx_i32m1(rounded, zp, vl);
        __riscv_vse8_v_i8mf4(out, __riscv_vncvt_x_x_w_i8mf4(__riscv_vncvt_x_x_w_i16mf2(rounded, vl), vl), vl);
    }
};

template <> struct QuantizedOps<2> {
    using Wide  = vint16m1_t;
    using Sum   = vint32m2_t;
    using Float = vfloat32m2_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e8mf2(count); }

    static Wide LoadWide(const int8_t * p, size_t vl) {
        return __riscv_vsext_vf2_i16m1(__riscv_vle8_v_i8mf2(p, vl), vl);
    }

    static Sum Mac(Sum sum, Wide input, Wide weight, size_t vl) {
        return __riscv_vwmacc_vv_i32m2(sum, input, weight, vl);
    }

    static Sum Correction(const int32_t * p, size_t vl) {
        return p ? __riscv_vle32_v_i32m2(p, vl) : __riscv_vmv_v_x_i32m2(0, vl);
    }

    static Float LoadScale(const float * p, size_t vl) { return __riscv_vle32_v_f32m2(p, vl); }

    static Float Bias(const float * p, size_t vl) {
        return p ? __riscv_vle32_v_f32m2(p, vl) : __riscv_vfmv_v_f_f32m2(0.0f, vl);
    }

    static Sum AddProduct(Sum sum, const int8_t * input, Wide weight, size_t vl) {
        return input ? Mac(sum, LoadWide(input, vl), weight, vl) : sum;
    }

    static void StoreRequantized(int8_t *     out,
                                 vint32m2_t   sum,
                                 vfloat32m2_t scale,
                                 vfloat32m2_t bias,
                                 int32_t      zp,
                                 float        lower,
                                 float        upper,
                                 size_t       vl) {
        // Same f32 multiply-add as the scalar RISC-V requantizing epilogue.
        auto       normalized = __riscv_vfmacc_vv_f32m2(bias, __riscv_vfcvt_f_x_v_f32m2(sum, vl), scale, vl);
        const auto nan        = __riscv_vmfne_vv_f32m2_b16(normalized, normalized, vl);
        normalized            = __riscv_vfmerge_vfm_f32m2(normalized, 0.0f, nan, vl);
        // Integer clip bounds are shifted out of the output encoding once per
        // call. Clamping before conversion also handles infinite arithmetic.
        normalized            = __riscv_vfmax_vf_f32m2(normalized, lower, vl);
        normalized            = __riscv_vfmin_vf_f32m2(normalized, upper, vl);
        auto rounded          = __riscv_vfcvt_x_f_v_i32m2_rm(normalized, __RISCV_FRM_RNE, vl);
        rounded               = __riscv_vadd_vx_i32m2(rounded, zp, vl);
        __riscv_vse8_v_i8mf2(out, __riscv_vncvt_x_x_w_i8mf2(__riscv_vncvt_x_x_w_i16m1(rounded, vl), vl), vl);
    }
};

template <typename Ops, int outputs, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw>
inline void ConvBlock(const int8_t * const * rows,
                      const int8_t *         weights,
                      int8_t *               out,
                      int64_t                row_count,
                      int64_t                w_begin,
                      int64_t                w_end,
                      int64_t                iw_stride,
                      int64_t                h,
                      int64_t                w,
                      int64_t                channel,
                      int64_t                oh_stride,
                      int64_t                ow_stride,
                      const int8_t *         pad,
                      typename Ops::Sum      correction,
                      typename Ops::Float    scale,
                      typename Ops::Float    bias,
                      int32_t                zp,
                      float                  lower,
                      float                  upper,
                      size_t                 vl) {
    auto sum0 = correction;
    auto sum1 = correction;
    for (size_t y = 0; y < kh; ++y) {
        const int64_t ri  = h * sh + y * dh;
        const auto *  row = ri < row_count ? rows[ri] : nullptr;
        for (size_t x = 0; x < kw; ++x) {
            const int64_t  col    = w * sw + x * dw;
            const auto     weight = Ops::LoadWide(weights + (y * kw + x) * nb + channel, vl);
            const int8_t * in0 =
                row && col >= w_begin && col < w_end ? row + (col - w_begin) * iw_stride + channel : pad;
            sum0 = Ops::AddProduct(sum0, in0, weight, vl);
            if constexpr (outputs == 2) {
                const int64_t  col1 = col + static_cast<int64_t>(sw);
                const int8_t * in1 =
                    row && col1 >= w_begin && col1 < w_end ? row + (col1 - w_begin) * iw_stride + channel : pad;
                sum1 = Ops::AddProduct(sum1, in1, weight, vl);
            }
        }
    }
    Ops::StoreRequantized(out + h * oh_stride + w * ow_stride + channel, sum0, scale, bias, zp, lower, upper, vl);
    if constexpr (outputs == 2) {
        Ops::StoreRequantized(out + h * oh_stride + (w + 1) * ow_stride + channel, sum1, scale, bias, zp, lower, upper,
                              vl);
    }
}

// Select at compile time: vector types cannot be stored in C++ arrays.
template <int index, typename Ops>
inline typename Ops::Wide TapWeight(typename Ops::Wide w0,
                                    typename Ops::Wide w1,
                                    typename Ops::Wide w2,
                                    typename Ops::Wide w3,
                                    typename Ops::Wide w4) {
    if constexpr (index == 0) {
        return w0;
    } else if constexpr (index == 1) {
        return w1;
    } else if constexpr (index == 2) {
        return w2;
    } else if constexpr (index == 3) {
        return w3;
    } else {
        return w4;
    }
}

// Each union input column loads once. Each accumulator still receives taps
// in increasing row/column order; i32 dot products remain exact and do not
// introduce an i16 partial-sum overflow.
template <int column, size_t kw, size_t sw, typename Ops>
inline void UnionColumn(const int8_t *      row,
                        int64_t             pitch,
                        size_t              vl,
                        typename Ops::Wide  w0,
                        typename Ops::Wide  w1,
                        typename Ops::Wide  w2,
                        typename Ops::Wide  w3,
                        typename Ops::Wide  w4,
                        typename Ops::Sum & s0,
                        typename Ops::Sum & s1,
                        typename Ops::Sum & s2,
                        typename Ops::Sum & s3) {
    const auto input = Ops::LoadWide(row + column * pitch, vl);
    if constexpr (column < kw) {
        s0 = Ops::Mac(s0, input, TapWeight<column, Ops>(w0, w1, w2, w3, w4), vl);
    }
    if constexpr (column >= sw && column < sw + kw) {
        s1 = Ops::Mac(s1, input, TapWeight<column - sw, Ops>(w0, w1, w2, w3, w4), vl);
    }
    if constexpr (column >= 2 * sw && column < 2 * sw + kw) {
        s2 = Ops::Mac(s2, input, TapWeight<column - 2 * sw, Ops>(w0, w1, w2, w3, w4), vl);
    }
    if constexpr (column >= 3 * sw && column < 3 * sw + kw) {
        s3 = Ops::Mac(s3, input, TapWeight<column - 3 * sw, Ops>(w0, w1, w2, w3, w4), vl);
    }
}

template <size_t kw, size_t sw, typename Ops, size_t... columns>
inline void UnionRow(const int8_t *      row,
                     int64_t             pitch,
                     size_t              vl,
                     typename Ops::Wide  w0,
                     typename Ops::Wide  w1,
                     typename Ops::Wide  w2,
                     typename Ops::Wide  w3,
                     typename Ops::Wide  w4,
                     typename Ops::Sum & s0,
                     typename Ops::Sum & s1,
                     typename Ops::Sum & s2,
                     typename Ops::Sum & s3,
                     std::index_sequence<columns...>) {
    (UnionColumn<columns, kw, sw, Ops>(row, pitch, vl, w0, w1, w2, w3, w4, s0, s1, s2, s3), ...);
}

template <typename Ops, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh>
inline void ConvInterior4(const int8_t * const * rows,
                          const int8_t *         weights,
                          int8_t *               out,
                          int64_t                w_begin,
                          int64_t                pitch,
                          int64_t                h,
                          int64_t                w,
                          int64_t                channel,
                          int64_t                oh_stride,
                          int64_t                ow_stride,
                          typename Ops::Sum      correction,
                          typename Ops::Float    scale,
                          typename Ops::Float    bias,
                          int32_t                zp,
                          float                  lower,
                          float                  upper,
                          size_t                 vl) {
    auto sum0 = correction, sum1 = correction, sum2 = correction, sum3 = correction;
    // Keep one tap row live: unrolling all kh rows can hoist their input and
    // weight vectors together and defeat the bounded four-output register set.
#pragma GCC unroll 1
    for (size_t y = 0; y < kh; ++y) {
        const auto * taps = weights + y * kw * nb + channel;
        const auto   w0   = Ops::LoadWide(taps, vl);
        const auto   w1   = Ops::LoadWide(taps + nb, vl);
        const auto   w2   = Ops::LoadWide(taps + 2 * nb, vl);
        const auto * row  = rows[h * sh + y * dh] + (w * sw - w_begin) * pitch + channel;
        if constexpr (kw == 5) {
            const auto w3 = Ops::LoadWide(taps + 3 * nb, vl);
            const auto w4 = Ops::LoadWide(taps + 4 * nb, vl);
            UnionRow<kw, sw, Ops>(row, pitch, vl, w0, w1, w2, w3, w4, sum0, sum1, sum2, sum3,
                                  std::make_index_sequence<kw + 3 * sw>{});
        } else {
            UnionRow<kw, sw, Ops>(row, pitch, vl, w0, w1, w2, w0, w0, sum0, sum1, sum2, sum3,
                                  std::make_index_sequence<kw + 3 * sw>{});
        }
    }
    auto * destination = out + h * oh_stride + w * ow_stride + channel;
    Ops::StoreRequantized(destination, sum0, scale, bias, zp, lower, upper, vl);
    Ops::StoreRequantized(destination + ow_stride, sum1, scale, bias, zp, lower, upper, vl);
    Ops::StoreRequantized(destination + 2 * ow_stride, sum2, scale, bias, zp, lower, upper, vl);
    Ops::StoreRequantized(destination + 3 * ow_stride, sum3, scale, bias, zp, lower, upper, vl);
}

template <typename Ops, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw>
void QuantizedDepthwiseVector(const int8_t * const *                                       rows,
                              void *                                                       weight,
                              void *                                                       out,
                              int64_t                                                      row_count,
                              int64_t                                                      w_begin,
                              int64_t                                                      w_end,
                              int64_t                                                      iw_stride,
                              int64_t                                                      cin,
                              int64_t                                                      oh,
                              int64_t                                                      ow,
                              int64_t                                                      oh_stride,
                              int64_t                                                      ow_stride,
                              const mlir::speir::spekernel::spe_epilogue_params_t<float> * epi,
                              void *                                                       pad,
                              int32_t                                                      zp,
                              float                                                        lower,
                              float                                                        upper) {
    const auto & p = epi->parameters;
    for (int64_t channel = 0; channel < cin;) {
        const size_t vl          = Ops::SetVl(cin - channel);
        const auto   correction  = Ops::Correction(p.MMT4D.cols_sum ? p.MMT4D.cols_sum + channel : nullptr, vl);
        const auto   scale       = Ops::LoadScale(p.ReQuantAndDeQuant.scale + channel, vl);
        const auto   bias        = Ops::Bias(p.AddBias.bias ? p.AddBias.bias + channel : nullptr, vl);
        const auto * pad_channel = pad ? static_cast<const int8_t *>(pad) + channel : nullptr;
        for (int64_t h = 0; h < oh; ++h) {
            int64_t w = 0;
            if constexpr ((kw == 3 || kw == 5) && dw == 1) {
                bool valid_rows = true;
                for (size_t y = 0; y < kh; ++y) {
                    const auto r = h * sh + y * dh;
                    valid_rows &= r < row_count && rows[r] != nullptr;
                }
                if (valid_rows) {
                    // Peel the left edge, then process complete interior groups.
                    for (; w < ow && w * int64_t(sw) < w_begin; ++w) {
                        ConvBlock<Ops, 1, nb, kh, kw, sh, sw, dh, dw>(
                            rows, static_cast<const int8_t *>(weight), static_cast<int8_t *>(out), row_count, w_begin,
                            w_end, iw_stride, h, w, channel, oh_stride, ow_stride, pad_channel, correction, scale, bias,
                            zp, lower, upper, vl);
                    }
                    for (; w + 3 < ow && (w + 3) * int64_t(sw) + int64_t(kw - 1) < w_end; w += 4) {
                        ConvInterior4<Ops, nb, kh, kw, sh, sw, dh>(
                            rows, static_cast<const int8_t *>(weight), static_cast<int8_t *>(out), w_begin, iw_stride,
                            h, w, channel, oh_stride, ow_stride, correction, scale, bias, zp, lower, upper, vl);
                    }
                }
            }
            for (; w + 1 < ow; w += 2) {
                ConvBlock<Ops, 2, nb, kh, kw, sh, sw, dh, dw>(
                    rows, static_cast<const int8_t *>(weight), static_cast<int8_t *>(out), row_count, w_begin, w_end,
                    iw_stride, h, w, channel, oh_stride, ow_stride, pad_channel, correction, scale, bias, zp, lower,
                    upper, vl);
            }
            if (w < ow) {
                ConvBlock<Ops, 1, nb, kh, kw, sh, sw, dh, dw>(
                    rows, static_cast<const int8_t *>(weight), static_cast<int8_t *>(out), row_count, w_begin, w_end,
                    iw_stride, h, w, channel, oh_stride, ow_stride, pad_channel, correction, scale, bias, zp, lower,
                    upper, vl);
            }
        }
        channel += vl;
    }
}

template <size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw>
void QuantizedDepthwise(const int8_t * const * rows,
                        void *                 weight,
                        void *                 out,
                        int64_t                row_count,
                        int64_t                w_begin,
                        int64_t                w_end,
                        int64_t                iw_stride,
                        int64_t                cin,
                        int64_t                oh,
                        int64_t                ow,
                        int64_t                oh_stride,
                        int64_t                ow_stride,
                        void *                 epilogue,
                        void *                 pad) {
    constexpr int64_t min_input = std::numeric_limits<int8_t>::min();
    constexpr int64_t max_dot   = static_cast<int64_t>(kh * kw) * min_input * min_input;
    static_assert(max_dot < std::numeric_limits<int32_t>::max());
    const auto * epi = static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    assert(cin > 0 && cin <= nb && epi && epi->parameters.ReQuantAndDeQuant.scale);
    const auto &  p               = epi->parameters;
    const int32_t zp              = p.ReQuantAndDeQuant.zero_point;
    // Real colsum compensation from i8 feature zp always fits. Preserve the
    // scalar int64 contract for arbitrary caller-provided corrections as well.
    bool          wide_correction = false;
    if (p.MMT4D.cols_sum) {
        for (int64_t c = 0; c < cin; ++c) {
            const int64_t correction = p.MMT4D.cols_sum[c];
            wide_correction |= correction < std::numeric_limits<int32_t>::min() + max_dot ||
                               correction > std::numeric_limits<int32_t>::max() - max_dot;
        }
    }
    if (wide_correction || zp < -128 || zp > 127) {
        scalar::spe_conv2d_dw_nc<int8_t, nb, kh, kw, sh, sw, dh, dw, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
            rows, weight, out, row_count, w_begin, w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, epilogue, pad);
        return;
    }
    const float lower = static_cast<float>(std::clamp(p.MinMaxClip.min_value, -128, 127) - zp);
    const float upper = static_cast<float>(std::clamp(p.MinMaxClip.max_value, -128, 127) - zp);
    if (uint64_t(cin) <= __riscv_vsetvlmax_e32m1()) {
        QuantizedDepthwiseVector<QuantizedOps<1>, nb, kh, kw, sh, sw, dh, dw>(rows, weight, out, row_count, w_begin,
                                                                              w_end, iw_stride, cin, oh, ow, oh_stride,
                                                                              ow_stride, epi, pad, zp, lower, upper);
    } else {
        QuantizedDepthwiseVector<QuantizedOps<2>, nb, kh, kw, sh, sw, dh, dw>(rows, weight, out, row_count, w_begin,
                                                                              w_end, iw_stride, cin, oh, ow, oh_stride,
                                                                              ow_stride, epi, pad, zp, lower, upper);
    }
}
}  // namespace

#define INSTANTIATE_QUANTIZED_DW(NB, KH, KW, SH, SW, DH, DW)                                                           \
    template <>                                                                                                        \
    void spe_conv2d_dw_nc<int8_t, NB, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(              \
        const int8_t * const * rows, void * weight, void * out, int64_t row_count, int64_t w_begin, int64_t w_end,     \
        int64_t iw_stride, int64_t cin, int64_t oh, int64_t ow, int64_t oh_stride, int64_t ow_stride, void * epilogue, \
        void * pad) {                                                                                                  \
        QuantizedDepthwise<NB, KH, KW, SH, SW, DH, DW>(rows, weight, out, row_count, w_begin, w_end, iw_stride, cin,   \
                                                       oh, ow, oh_stride, ow_stride, epilogue, pad);                   \
    }
INSTANTIATE_QUANTIZED_DW(32, 3, 3, 1, 1, 1, 1);
INSTANTIATE_QUANTIZED_DW(64, 3, 3, 1, 1, 1, 1);
INSTANTIATE_QUANTIZED_DW(32, 3, 3, 2, 2, 1, 1);
INSTANTIATE_QUANTIZED_DW(64, 3, 3, 2, 2, 1, 1);
INSTANTIATE_QUANTIZED_DW(32, 5, 5, 1, 1, 1, 1);
INSTANTIATE_QUANTIZED_DW(64, 5, 5, 1, 1, 1, 1);
INSTANTIATE_QUANTIZED_DW(32, 5, 5, 2, 2, 1, 1);
INSTANTIATE_QUANTIZED_DW(64, 5, 5, 2, 2, 1, 1);
INSTANTIATE_QUANTIZED_DW(32, 3, 3, 1, 1, 2, 2);
INSTANTIATE_QUANTIZED_DW(64, 3, 3, 1, 1, 2, 2);
INSTANTIATE_QUANTIZED_DW(32, 7, 7, 1, 1, 1, 1);
INSTANTIATE_QUANTIZED_DW(64, 7, 7, 1, 1, 1, 1);
#undef INSTANTIATE_QUANTIZED_DW
}  // namespace mlir::speir::spekernel_ext::rvv
