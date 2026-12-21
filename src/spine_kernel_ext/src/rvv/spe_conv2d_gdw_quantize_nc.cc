// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Row-table quantized INT8 grouped depthwise conv2d (channel_multiplier in
// {2, 4}), RVV specialization.
//
// Pre-deinterleaves `scale` and `bias` once per channel strip into small
// aligned L1 stack buffers (`[mult][nb]`), keeping vector register pressure
// strictly <= 25 registers even for M=4 LMUL=2. `cols_sum` arrives already
// block-deinterleaved `[mult, nb]` directly from `ColSumOp("nc_kh_kw_m_nb")`.

#include <riscv_vector.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include "spe_kernel_ext_utils.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {

template <int lmul> struct QuantizedGdwOps;

template <> struct QuantizedGdwOps<1> {
    using Wide                         = vint16mf2_t;
    using Sum                          = vint32m1_t;
    using Float                        = vfloat32m1_t;
    using Narrow                       = vint8mf4_t;
    static constexpr int kMaxOutputsM2 = 4;
    static constexpr int kMaxOutputsM4 = 4;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e8mf4(count); }

    static Wide LoadWide(const int8_t * p, size_t vl) {
        return __riscv_vsext_vf2_i16mf2(__riscv_vle8_v_i8mf4(p, vl), vl);
    }

    static bool HasNonZero(const int8_t * p, size_t vl) {
        const auto v = __riscv_vle8_v_i8mf4(p, vl);
        return __riscv_vcpop_m_b32(__riscv_vmsne_vx_i8mf4_b32(v, 0, vl), vl) != 0;
    }

    static Sum Mac(Sum sum, Wide input, Wide weight, size_t vl) {
        return __riscv_vwmacc_vv_i32m1(sum, input, weight, vl);
    }

    static Sum Correction(const int32_t * p, size_t vl) {
        return p ? __riscv_vle32_v_i32m1(p, vl) : __riscv_vmv_v_x_i32m1(0, vl);
    }

    static Narrow Requantize(vint32m1_t    sum,
                             const float * scale_p,
                             const float * bias_p,
                             bool          has_bias,
                             int32_t       zp,
                             float         lower,
                             float         upper,
                             size_t        vl) {
        const auto scale      = __riscv_vle32_v_f32m1(scale_p, vl);
        const auto bias       = has_bias ? __riscv_vle32_v_f32m1(bias_p, vl) : __riscv_vfmv_v_f_f32m1(0.0f, vl);
        auto       normalized = __riscv_vfmacc_vv_f32m1(bias, __riscv_vfcvt_f_x_v_f32m1(sum, vl), scale, vl);
        const auto nan        = __riscv_vmfne_vv_f32m1_b32(normalized, normalized, vl);
        normalized            = __riscv_vfmerge_vfm_f32m1(normalized, 0.0f, nan, vl);
        normalized            = __riscv_vfmax_vf_f32m1(normalized, lower, vl);
        normalized            = __riscv_vfmin_vf_f32m1(normalized, upper, vl);
        auto rounded          = __riscv_vfcvt_x_f_v_i32m1_rm(normalized, __RISCV_FRM_RNE, vl);
        rounded               = __riscv_vadd_vx_i32m1(rounded, zp, vl);
        return __riscv_vncvt_x_x_w_i8mf4(__riscv_vncvt_x_x_w_i16mf2(rounded, vl), vl);
    }

    static void StoreSeg2(int8_t * dst, Narrow v0, Narrow v1, size_t vl) {
        __riscv_vsseg2e8_v_i8mf4x2(dst, __riscv_vcreate_v_i8mf4x2(v0, v1), vl);
    }

    static void StoreSeg4(int8_t * dst, Narrow v0, Narrow v1, Narrow v2, Narrow v3, size_t vl) {
        __riscv_vsseg4e8_v_i8mf4x4(dst, __riscv_vcreate_v_i8mf4x4(v0, v1, v2, v3), vl);
    }
};

template <> struct QuantizedGdwOps<2> {
    using Wide                         = vint16m1_t;
    using Sum                          = vint32m2_t;
    using Float                        = vfloat32m2_t;
    using Narrow                       = vint8mf2_t;
    static constexpr int kMaxOutputsM2 = 4;
    static constexpr int kMaxOutputsM4 = 2;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e8mf2(count); }

    static Wide LoadWide(const int8_t * p, size_t vl) {
        return __riscv_vsext_vf2_i16m1(__riscv_vle8_v_i8mf2(p, vl), vl);
    }

    static bool HasNonZero(const int8_t * p, size_t vl) {
        const auto v = __riscv_vle8_v_i8mf2(p, vl);
        return __riscv_vcpop_m_b16(__riscv_vmsne_vx_i8mf2_b16(v, 0, vl), vl) != 0;
    }

    static Sum Mac(Sum sum, Wide input, Wide weight, size_t vl) {
        return __riscv_vwmacc_vv_i32m2(sum, input, weight, vl);
    }

    static Sum Correction(const int32_t * p, size_t vl) {
        return p ? __riscv_vle32_v_i32m2(p, vl) : __riscv_vmv_v_x_i32m2(0, vl);
    }

    static Narrow Requantize(vint32m2_t    sum,
                             const float * scale_p,
                             const float * bias_p,
                             bool          has_bias,
                             int32_t       zp,
                             float         lower,
                             float         upper,
                             size_t        vl) {
        const auto scale      = __riscv_vle32_v_f32m2(scale_p, vl);
        const auto bias       = has_bias ? __riscv_vle32_v_f32m2(bias_p, vl) : __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto       normalized = __riscv_vfmacc_vv_f32m2(bias, __riscv_vfcvt_f_x_v_f32m2(sum, vl), scale, vl);
        const auto nan        = __riscv_vmfne_vv_f32m2_b16(normalized, normalized, vl);
        normalized            = __riscv_vfmerge_vfm_f32m2(normalized, 0.0f, nan, vl);
        normalized            = __riscv_vfmax_vf_f32m2(normalized, lower, vl);
        normalized            = __riscv_vfmin_vf_f32m2(normalized, upper, vl);
        auto rounded          = __riscv_vfcvt_x_f_v_i32m2_rm(normalized, __RISCV_FRM_RNE, vl);
        rounded               = __riscv_vadd_vx_i32m2(rounded, zp, vl);
        return __riscv_vncvt_x_x_w_i8mf2(__riscv_vncvt_x_x_w_i16m1(rounded, vl), vl);
    }

    static void StoreSeg2(int8_t * dst, Narrow v0, Narrow v1, size_t vl) {
        __riscv_vsseg2e8_v_i8mf2x2(dst, __riscv_vcreate_v_i8mf2x2(v0, v1), vl);
    }

    static void StoreSeg4(int8_t * dst, Narrow v0, Narrow v1, Narrow v2, Narrow v3, size_t vl) {
        __riscv_vsseg4e8_v_i8mf2x4(dst, __riscv_vcreate_v_i8mf2x4(v0, v1, v2, v3), vl);
    }
};

template <typename Ops, size_t nb>
inline void StoreQuantPixelM2(int8_t *          dst,
                              typename Ops::Sum s0,
                              typename Ops::Sum s1,
                              const float (*scale_buf)[nb],
                              const float (*bias_buf)[nb],
                              bool    has_bias,
                              int32_t zp,
                              float   lower,
                              float   upper,
                              size_t  vl) {
    const auto q0 = Ops::Requantize(s0, scale_buf[0], bias_buf[0], has_bias, zp, lower, upper, vl);
    const auto q1 = Ops::Requantize(s1, scale_buf[1], bias_buf[1], has_bias, zp, lower, upper, vl);
    Ops::StoreSeg2(dst, q0, q1, vl);
}

template <typename Ops, size_t nb>
inline void StoreQuantPixelM4(int8_t *          dst,
                              typename Ops::Sum s0,
                              typename Ops::Sum s1,
                              typename Ops::Sum s2,
                              typename Ops::Sum s3,
                              const float (*scale_buf)[nb],
                              const float (*bias_buf)[nb],
                              bool    has_bias,
                              int32_t zp,
                              float   lower,
                              float   upper,
                              size_t  vl) {
    const auto q0 = Ops::Requantize(s0, scale_buf[0], bias_buf[0], has_bias, zp, lower, upper, vl);
    const auto q1 = Ops::Requantize(s1, scale_buf[1], bias_buf[1], has_bias, zp, lower, upper, vl);
    const auto q2 = Ops::Requantize(s2, scale_buf[2], bias_buf[2], has_bias, zp, lower, upper, vl);
    const auto q3 = Ops::Requantize(s3, scale_buf[3], bias_buf[3], has_bias, zp, lower, upper, vl);
    Ops::StoreSeg4(dst, q0, q1, q2, q3, vl);
}

template <typename Ops, int outputs, size_t nb>
inline void ConvRunBlockQuantM2(const int8_t * const * input_rows,
                                int64_t                input_row_count,
                                int64_t                row_start,
                                int64_t                kh,
                                int64_t                kw,
                                int64_t                dh,
                                int64_t                dw,
                                int64_t                sw,
                                int64_t                k_lo,
                                int64_t                k_hi,
                                int64_t                valid_w_begin,
                                int64_t                owi,
                                int64_t                iw_stride,
                                int64_t                channel,
                                const int8_t *         weights,
                                typename Ops::Sum      init0,
                                typename Ops::Sum      init1,
                                int8_t *               out_col,
                                int64_t                ow_stride,
                                const float (*scale_buf)[nb],
                                const float (*bias_buf)[nb],
                                bool    has_bias,
                                int32_t zp,
                                float   lower,
                                float   upper,
                                size_t  vl) {
    static_assert(outputs == 1 || outputs == 2 || outputs == 4);
    constexpr int64_t kNb      = static_cast<int64_t>(nb);
    const int64_t     tap_step = dw * iw_stride;
    const int64_t     out_step = sw * iw_stride;
    const int64_t     col_off0 = (owi * sw + k_lo * dw - valid_w_begin) * iw_stride + channel;

    auto s00 = init0, s01 = init1;
    auto s10 = init0, s11 = init1;
    auto s20 = init0, s21 = init1;
    auto s30 = init0, s31 = init1;

    for (int64_t khi = 0; khi < kh; ++khi) {
        const int64_t row_index = row_start + khi * dh;
        const auto *  row       = row_index >= 0 && row_index < input_row_count ? input_rows[row_index] : nullptr;
        if (row == nullptr) {
            continue;
        }
        const auto * w_row = weights + khi * kw * 2 * kNb + channel;
        const auto * p     = row + col_off0;
        for (int64_t kwi = k_lo; kwi < k_hi; ++kwi, p += tap_step) {
            const auto w0 = Ops::LoadWide(w_row + (kwi * 2 + 0) * kNb, vl);
            const auto w1 = Ops::LoadWide(w_row + (kwi * 2 + 1) * kNb, vl);
            const auto i0 = Ops::LoadWide(p, vl);
            s00           = Ops::Mac(s00, i0, w0, vl);
            s01           = Ops::Mac(s01, i0, w1, vl);
            if constexpr (outputs > 1) {
                const auto i1 = Ops::LoadWide(p + 1 * out_step, vl);
                s10           = Ops::Mac(s10, i1, w0, vl);
                s11           = Ops::Mac(s11, i1, w1, vl);
            }
            if constexpr (outputs > 2) {
                const auto i2 = Ops::LoadWide(p + 2 * out_step, vl);
                s20           = Ops::Mac(s20, i2, w0, vl);
                s21           = Ops::Mac(s21, i2, w1, vl);
                const auto i3 = Ops::LoadWide(p + 3 * out_step, vl);
                s30           = Ops::Mac(s30, i3, w0, vl);
                s31           = Ops::Mac(s31, i3, w1, vl);
            }
        }
    }

    StoreQuantPixelM2<Ops, nb>(out_col + 0 * ow_stride, s00, s01, scale_buf, bias_buf, has_bias, zp, lower, upper, vl);
    if constexpr (outputs > 1) {
        StoreQuantPixelM2<Ops, nb>(out_col + 1 * ow_stride, s10, s11, scale_buf, bias_buf, has_bias, zp, lower, upper,
                                   vl);
    }
    if constexpr (outputs > 2) {
        StoreQuantPixelM2<Ops, nb>(out_col + 2 * ow_stride, s20, s21, scale_buf, bias_buf, has_bias, zp, lower, upper,
                                   vl);
        StoreQuantPixelM2<Ops, nb>(out_col + 3 * ow_stride, s30, s31, scale_buf, bias_buf, has_bias, zp, lower, upper,
                                   vl);
    }
}

template <typename Ops, int outputs, size_t nb>
inline void ConvRunBlockQuantM4(const int8_t * const * input_rows,
                                int64_t                input_row_count,
                                int64_t                row_start,
                                int64_t                kh,
                                int64_t                kw,
                                int64_t                dh,
                                int64_t                dw,
                                int64_t                sw,
                                int64_t                k_lo,
                                int64_t                k_hi,
                                int64_t                valid_w_begin,
                                int64_t                owi,
                                int64_t                iw_stride,
                                int64_t                channel,
                                const int8_t *         weights,
                                typename Ops::Sum      init0,
                                typename Ops::Sum      init1,
                                typename Ops::Sum      init2,
                                typename Ops::Sum      init3,
                                int8_t *               out_col,
                                int64_t                ow_stride,
                                const float (*scale_buf)[nb],
                                const float (*bias_buf)[nb],
                                bool    has_bias,
                                int32_t zp,
                                float   lower,
                                float   upper,
                                size_t  vl) {
    static_assert(outputs == 1 || outputs == 2 || outputs == 4);
    constexpr int64_t kNb      = static_cast<int64_t>(nb);
    const int64_t     tap_step = dw * iw_stride;
    const int64_t     out_step = sw * iw_stride;
    const int64_t     col_off0 = (owi * sw + k_lo * dw - valid_w_begin) * iw_stride + channel;

    auto s00 = init0, s01 = init1, s02 = init2, s03 = init3;
    auto s10 = init0, s11 = init1, s12 = init2, s13 = init3;
    auto s20 = init0, s21 = init1, s22 = init2, s23 = init3;
    auto s30 = init0, s31 = init1, s32 = init2, s33 = init3;

    for (int64_t khi = 0; khi < kh; ++khi) {
        const int64_t row_index = row_start + khi * dh;
        const auto *  row       = row_index >= 0 && row_index < input_row_count ? input_rows[row_index] : nullptr;
        if (row == nullptr) {
            continue;
        }
        const auto * w_row = weights + khi * kw * 4 * kNb + channel;
        const auto * p     = row + col_off0;
        for (int64_t kwi = k_lo; kwi < k_hi; ++kwi, p += tap_step) {
            const auto w0 = Ops::LoadWide(w_row + (kwi * 4 + 0) * kNb, vl);
            const auto w1 = Ops::LoadWide(w_row + (kwi * 4 + 1) * kNb, vl);
            const auto w2 = Ops::LoadWide(w_row + (kwi * 4 + 2) * kNb, vl);
            const auto w3 = Ops::LoadWide(w_row + (kwi * 4 + 3) * kNb, vl);
            const auto i0 = Ops::LoadWide(p, vl);
            s00           = Ops::Mac(s00, i0, w0, vl);
            s01           = Ops::Mac(s01, i0, w1, vl);
            s02           = Ops::Mac(s02, i0, w2, vl);
            s03           = Ops::Mac(s03, i0, w3, vl);
            if constexpr (outputs > 1) {
                const auto i1 = Ops::LoadWide(p + 1 * out_step, vl);
                s10           = Ops::Mac(s10, i1, w0, vl);
                s11           = Ops::Mac(s11, i1, w1, vl);
                s12           = Ops::Mac(s12, i1, w2, vl);
                s13           = Ops::Mac(s13, i1, w3, vl);
            }
            if constexpr (outputs > 2) {
                const auto i2 = Ops::LoadWide(p + 2 * out_step, vl);
                s20           = Ops::Mac(s20, i2, w0, vl);
                s21           = Ops::Mac(s21, i2, w1, vl);
                s22           = Ops::Mac(s22, i2, w2, vl);
                s23           = Ops::Mac(s23, i2, w3, vl);
                const auto i3 = Ops::LoadWide(p + 3 * out_step, vl);
                s30           = Ops::Mac(s30, i3, w0, vl);
                s31           = Ops::Mac(s31, i3, w1, vl);
                s32           = Ops::Mac(s32, i3, w2, vl);
                s33           = Ops::Mac(s33, i3, w3, vl);
            }
        }
    }

    StoreQuantPixelM4<Ops, nb>(out_col + 0 * ow_stride, s00, s01, s02, s03, scale_buf, bias_buf, has_bias, zp, lower,
                               upper, vl);
    if constexpr (outputs > 1) {
        StoreQuantPixelM4<Ops, nb>(out_col + 1 * ow_stride, s10, s11, s12, s13, scale_buf, bias_buf, has_bias, zp,
                                   lower, upper, vl);
    }
    if constexpr (outputs > 2) {
        StoreQuantPixelM4<Ops, nb>(out_col + 2 * ow_stride, s20, s21, s22, s23, scale_buf, bias_buf, has_bias, zp,
                                   lower, upper, vl);
        StoreQuantPixelM4<Ops, nb>(out_col + 3 * ow_stride, s30, s31, s32, s33, scale_buf, bias_buf, has_bias, zp,
                                   lower, upper, vl);
    }
}

template <typename Ops, size_t nb, size_t mult>
void RunQuantizedGdw(const int8_t * const *                                       rows,
                     const int8_t *                                               weights,
                     int8_t *                                                     out,
                     int64_t                                                      row_count,
                     int64_t                                                      w_begin,
                     int64_t                                                      w_end,
                     int64_t                                                      iw_stride,
                     int64_t                                                      cin,
                     int64_t                                                      oh,
                     int64_t                                                      ow,
                     int64_t                                                      oh_stride,
                     int64_t                                                      ow_stride,
                     int64_t                                                      kh,
                     int64_t                                                      kw,
                     int64_t                                                      sh,
                     int64_t                                                      sw,
                     int64_t                                                      dh,
                     int64_t                                                      dw,
                     const mlir::speir::spekernel::spe_epilogue_params_t<float> * epi,
                     const int8_t *                                               pad,
                     int32_t                                                      zp,
                     float                                                        lower,
                     float                                                        upper) {
    constexpr int64_t kNb   = static_cast<int64_t>(nb);
    constexpr int64_t kMult = static_cast<int64_t>(mult);
    const auto &      p     = epi->parameters;
    alignas(64) float scale_buf[mult][nb];
    alignas(64) float bias_buf[mult][nb];

    for (int64_t channel = 0; channel < cin;) {
        const size_t vl       = Ops::SetVl(cin - channel);
        const bool   has_bias = p.AddBias.bias != nullptr;
        {
            const float * s_src = p.ReQuantAndDeQuant.scale + channel * kMult;
            const float * b_src = has_bias ? p.AddBias.bias + channel * kMult : nullptr;
            for (size_t c = 0; c < vl; ++c) {
                for (int64_t m = 0; m < kMult; ++m) {
                    const int64_t idx = static_cast<int64_t>(c) * kMult + m;
                    scale_buf[m][c]   = s_src[idx];
                    if (has_bias) {
                        bias_buf[m][c] = b_src[idx];
                    }
                }
            }
        }
        const auto c0 = Ops::Correction(p.MMT4D.cols_sum ? p.MMT4D.cols_sum + 0 * kNb + channel : nullptr, vl);
        const auto c1 = Ops::Correction(p.MMT4D.cols_sum ? p.MMT4D.cols_sum + 1 * kNb + channel : nullptr, vl);
        const auto c2 =
            Ops::Correction(mult == 4 && p.MMT4D.cols_sum ? p.MMT4D.cols_sum + 2 * kNb + channel : nullptr, vl);
        const auto c3 =
            Ops::Correction(mult == 4 && p.MMT4D.cols_sum ? p.MMT4D.cols_sum + 3 * kNb + channel : nullptr, vl);
        const bool has_pad  = pad != nullptr && Ops::HasNonZero(pad + channel, vl);
        const auto pad_wide = has_pad ? Ops::LoadWide(pad + channel, vl) : Ops::LoadWide(weights + channel, vl);

        for (int64_t ohi = 0; ohi < oh; ++ohi) {
            const int64_t row_start = ohi * sh;
            auto          r0 = c0, r1 = c1, r2 = c2, r3 = c3;
            bool          has_valid_row = false;
            for (int64_t khi = 0; khi < kh; ++khi) {
                const int64_t row_index = row_start + khi * dh;
                const auto *  row       = row_index >= 0 && row_index < row_count ? rows[row_index] : nullptr;
                if (row != nullptr) {
                    has_valid_row = true;
                } else if (has_pad) {
                    const auto * w_row = weights + khi * kw * kMult * kNb + channel;
                    for (int64_t kwi = 0; kwi < kw; ++kwi) {
                        r0 = Ops::Mac(r0, pad_wide, Ops::LoadWide(w_row + (kwi * kMult + 0) * kNb, vl), vl);
                        r1 = Ops::Mac(r1, pad_wide, Ops::LoadWide(w_row + (kwi * kMult + 1) * kNb, vl), vl);
                        if constexpr (mult == 4) {
                            r2 = Ops::Mac(r2, pad_wide, Ops::LoadWide(w_row + (kwi * kMult + 2) * kNb, vl), vl);
                            r3 = Ops::Mac(r3, pad_wide, Ops::LoadWide(w_row + (kwi * kMult + 3) * kNb, vl), vl);
                        }
                    }
                }
            }

            int8_t * row_out = out + ohi * oh_stride + channel * kMult;
            if (!has_valid_row) {
                for (int64_t owi = 0; owi < ow; ++owi) {
                    if constexpr (mult == 2) {
                        StoreQuantPixelM2<Ops, nb>(row_out + owi * ow_stride, r0, r1, scale_buf, bias_buf, has_bias, zp,
                                                   lower, upper, vl);
                    } else {
                        StoreQuantPixelM4<Ops, nb>(row_out + owi * ow_stride, r0, r1, r2, r3, scale_buf, bias_buf,
                                                   has_bias, zp, lower, upper, vl);
                    }
                }
                continue;
            }

            int64_t owi = 0;
            while (owi < ow) {
                const int64_t w        = owi * sw;
                const int64_t k_lo     = DepthwiseTapLower(w_begin, w, dw, kw);
                const int64_t k_hi     = DepthwiseTapLower(w_end, w, dw, kw);
                const int64_t next_lo  = DepthwiseNextTapChange(w_begin, k_lo, owi, sw, dw, ow);
                const int64_t next_hi  = DepthwiseNextTapChange(w_end, k_hi, owi, sw, dw, ow);
                const int64_t run_end  = next_lo < next_hi ? next_lo : next_hi;
                const int64_t k_hi_eff = k_hi > k_lo ? k_hi : k_lo;

                auto i0 = r0, i1 = r1, i2 = r2, i3 = r3;
                if (has_pad && (k_lo > 0 || k_hi_eff < kw)) {
                    for (int64_t khi = 0; khi < kh; ++khi) {
                        const int64_t row_index = row_start + khi * dh;
                        const auto *  row       = row_index >= 0 && row_index < row_count ? rows[row_index] : nullptr;
                        if (row == nullptr) {
                            continue;
                        }
                        const auto * w_row = weights + khi * kw * kMult * kNb + channel;
                        for (int64_t kwi = 0; kwi < k_lo; ++kwi) {
                            i0 = Ops::Mac(i0, pad_wide, Ops::LoadWide(w_row + (kwi * kMult + 0) * kNb, vl), vl);
                            i1 = Ops::Mac(i1, pad_wide, Ops::LoadWide(w_row + (kwi * kMult + 1) * kNb, vl), vl);
                            if constexpr (mult == 4) {
                                i2 = Ops::Mac(i2, pad_wide, Ops::LoadWide(w_row + (kwi * kMult + 2) * kNb, vl), vl);
                                i3 = Ops::Mac(i3, pad_wide, Ops::LoadWide(w_row + (kwi * kMult + 3) * kNb, vl), vl);
                            }
                        }
                        for (int64_t kwi = k_hi_eff; kwi < kw; ++kwi) {
                            i0 = Ops::Mac(i0, pad_wide, Ops::LoadWide(w_row + (kwi * kMult + 0) * kNb, vl), vl);
                            i1 = Ops::Mac(i1, pad_wide, Ops::LoadWide(w_row + (kwi * kMult + 1) * kNb, vl), vl);
                            if constexpr (mult == 4) {
                                i2 = Ops::Mac(i2, pad_wide, Ops::LoadWide(w_row + (kwi * kMult + 2) * kNb, vl), vl);
                                i3 = Ops::Mac(i3, pad_wide, Ops::LoadWide(w_row + (kwi * kMult + 3) * kNb, vl), vl);
                            }
                        }
                    }
                }

                if (k_lo == k_hi_eff) {
                    for (; owi < run_end; ++owi) {
                        if constexpr (mult == 2) {
                            StoreQuantPixelM2<Ops, nb>(row_out + owi * ow_stride, i0, i1, scale_buf, bias_buf, has_bias,
                                                       zp, lower, upper, vl);
                        } else {
                            StoreQuantPixelM4<Ops, nb>(row_out + owi * ow_stride, i0, i1, i2, i3, scale_buf, bias_buf,
                                                       has_bias, zp, lower, upper, vl);
                        }
                    }
                    continue;
                }

                if constexpr (mult == 2) {
                    while (owi + 4 <= run_end) {
                        ConvRunBlockQuantM2<Ops, 4, nb>(rows, row_count, row_start, kh, kw, dh, dw, sw, k_lo, k_hi_eff,
                                                        w_begin, owi, iw_stride, channel, weights, i0, i1,
                                                        row_out + owi * ow_stride, ow_stride, scale_buf, bias_buf,
                                                        has_bias, zp, lower, upper, vl);
                        owi += 4;
                    }
                    if (owi + 2 <= run_end) {
                        ConvRunBlockQuantM2<Ops, 2, nb>(rows, row_count, row_start, kh, kw, dh, dw, sw, k_lo, k_hi_eff,
                                                        w_begin, owi, iw_stride, channel, weights, i0, i1,
                                                        row_out + owi * ow_stride, ow_stride, scale_buf, bias_buf,
                                                        has_bias, zp, lower, upper, vl);
                        owi += 2;
                    }
                    if (owi < run_end) {
                        ConvRunBlockQuantM2<Ops, 1, nb>(rows, row_count, row_start, kh, kw, dh, dw, sw, k_lo, k_hi_eff,
                                                        w_begin, owi, iw_stride, channel, weights, i0, i1,
                                                        row_out + owi * ow_stride, ow_stride, scale_buf, bias_buf,
                                                        has_bias, zp, lower, upper, vl);
                        ++owi;
                    }
                } else {
                    if constexpr (Ops::kMaxOutputsM4 >= 4) {
                        while (owi + 4 <= run_end) {
                            ConvRunBlockQuantM4<Ops, 4, nb>(rows, row_count, row_start, kh, kw, dh, dw, sw, k_lo,
                                                            k_hi_eff, w_begin, owi, iw_stride, channel, weights, i0, i1,
                                                            i2, i3, row_out + owi * ow_stride, ow_stride, scale_buf,
                                                            bias_buf, has_bias, zp, lower, upper, vl);
                            owi += 4;
                        }
                    }
                    while (owi + 2 <= run_end) {
                        ConvRunBlockQuantM4<Ops, 2, nb>(rows, row_count, row_start, kh, kw, dh, dw, sw, k_lo, k_hi_eff,
                                                        w_begin, owi, iw_stride, channel, weights, i0, i1, i2, i3,
                                                        row_out + owi * ow_stride, ow_stride, scale_buf, bias_buf,
                                                        has_bias, zp, lower, upper, vl);
                        owi += 2;
                    }
                    if (owi < run_end) {
                        ConvRunBlockQuantM4<Ops, 1, nb>(rows, row_count, row_start, kh, kw, dh, dw, sw, k_lo, k_hi_eff,
                                                        w_begin, owi, iw_stride, channel, weights, i0, i1, i2, i3,
                                                        row_out + owi * ow_stride, ow_stride, scale_buf, bias_buf,
                                                        has_bias, zp, lower, upper, vl);
                        ++owi;
                    }
                }
            }
        }
        channel += static_cast<int64_t>(vl);
    }
}

template <size_t nb, size_t mult>
void QuantizedGdwEntry(const int8_t * const * rows,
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
                       int64_t                kh,
                       int64_t                kw,
                       int64_t                sh,
                       int64_t                sw,
                       int64_t                dh,
                       int64_t                dw,
                       void *                 epilogue,
                       void *                 pad) {
    static_assert(mult == 2 || mult == 4);
    if (static_cast<int64_t>(nb) > cinn::backends::GdwChannelCapacity(__riscv_vlenb() * 8, 8)) {
        throw std::invalid_argument("grouped depthwise NB exceeds the device capacity");
    }
    if (cin <= 0 || cin > static_cast<int64_t>(nb)) {
        throw std::invalid_argument("grouped depthwise live channels must be within the packed NB");
    }
    if (kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0) {
        throw std::invalid_argument("grouped depthwise geometry parameters must be positive");
    }
    if (oh <= 0 || ow <= 0) {
        return;
    }
    const auto * epi = static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    assert(epi && epi->parameters.ReQuantAndDeQuant.scale);
    const auto &      p            = epi->parameters;
    const int32_t     zp           = p.ReQuantAndDeQuant.zero_point;
    constexpr int64_t kMaxElemProd = 128 * 128;
    constexpr int64_t kMaxSafeTaps = (std::numeric_limits<int32_t>::max() / 2) / kMaxElemProd;
    bool              wide_dot     = kh > kMaxSafeTaps / kw;
    int64_t           max_dot      = wide_dot ? 0 : kh * kw * kMaxElemProd;
    if (!wide_dot && p.MMT4D.cols_sum) {
        for (size_t m = 0; m < mult; ++m) {
            for (int64_t c = 0; c < cin; ++c) {
                const int64_t correction = p.MMT4D.cols_sum[static_cast<int64_t>(m * nb) + c];
                wide_dot |= correction < std::numeric_limits<int32_t>::min() + max_dot ||
                            correction > std::numeric_limits<int32_t>::max() - max_dot;
            }
        }
    }
    if (wide_dot || zp < -128 || zp > 127) {
        scalar::spe_conv2d_gdw_nc<int8_t, nb, mult, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
            rows, weight, out, row_count, w_begin, w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, kh, kw, sh, sw,
            dh, dw, epilogue, pad);
        return;
    }
    const float lower = static_cast<float>(std::clamp(p.MinMaxClip.min_value, -128, 127) - zp);
    const float upper = static_cast<float>(std::clamp(p.MinMaxClip.max_value, -128, 127) - zp);
    if (static_cast<uint64_t>(cin) <= __riscv_vsetvlmax_e32m1()) {
        RunQuantizedGdw<QuantizedGdwOps<1>, nb, mult>(rows, static_cast<const int8_t *>(weight),
                                                      static_cast<int8_t *>(out), row_count, w_begin, w_end, iw_stride,
                                                      cin, oh, ow, oh_stride, ow_stride, kh, kw, sh, sw, dh, dw, epi,
                                                      static_cast<const int8_t *>(pad), zp, lower, upper);
    } else {
        RunQuantizedGdw<QuantizedGdwOps<2>, nb, mult>(rows, static_cast<const int8_t *>(weight),
                                                      static_cast<int8_t *>(out), row_count, w_begin, w_end, iw_stride,
                                                      cin, oh, ow, oh_stride, ow_stride, kh, kw, sh, sw, dh, dw, epi,
                                                      static_cast<const int8_t *>(pad), zp, lower, upper);
    }
}

}  // namespace

#define INSTANTIATE_GDW_RVV_INT8(T, EPILOGUE, NB, MULT)                                                              \
    template <>                                                                                                      \
    void spe_conv2d_gdw_nc<T, NB, MULT, EPILOGUE>(                                                                   \
        const int8_t * const * rows, void * weight, void * out, int64_t row_count, int64_t w_begin, int64_t w_end,   \
        int64_t iw_stride, int64_t cin, int64_t oh, int64_t ow, int64_t oh_stride, int64_t ow_stride, int64_t kh,    \
        int64_t kw, int64_t sh, int64_t sw, int64_t dh, int64_t dw, void * epilogue, void * pad) {                   \
        QuantizedGdwEntry<NB, MULT>(rows, weight, out, row_count, w_begin, w_end, iw_stride, cin, oh, ow, oh_stride, \
                                    ow_stride, kh, kw, sh, sw, dh, dw, epilogue, pad);                               \
    }

SPE_GDW_INT8_INSTANCES(INSTANTIATE_GDW_RVV_INT8)

#undef INSTANTIATE_GDW_RVV_INT8
}  // namespace mlir::speir::spekernel_ext::rvv
