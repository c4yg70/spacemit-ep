// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Row-table grouped depthwise conv2d (channel_multiplier in {2, 4}), scalar
// semantic reference.
//
// Layout contract:
// - weight: one packed input-channel block [kh, kw, mult, nb] (tail lanes 0).
// - input_rows[ri]: points to (n, ri, valid_w_begin, ic_block_start) or null.
// - out: points to (n, oh_start, ow_start, ic_block_start * mult), written at
//   out[ohi * oh_stride + owi * ow_stride + cc * mult + m].
// - pad: optional [cin] input-channel fill values (null => literal zero).
// - epilogue->parameters.AddBias.bias: optional [cin * mult] interleaved.
// - epilogue->parameters.ReQuantAndDeQuant.scale (int8): [cin * mult] interleaved.
// - epilogue->parameters.MMT4D.cols_sum (int8): optional [mult, nb] deinterleaved
//   (matching ColSumOp on nc_kh_kw_m_nb, lane at cols_sum[m * nb + cc]).

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include "spe_kernel_ext_utils.h"

namespace mlir::speir::spekernel_ext {
namespace scalar {

template <typename T, size_t nb, size_t mult, size_t epilogue_type>
inline void spe_conv2d_gdw_nc(const T * const * input_rows,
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
    if (kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0) {
        throw std::invalid_argument("grouped depthwise geometry parameters must be positive");
    }
    if (cin <= 0 || cin > static_cast<int64_t>(nb)) {
        throw std::invalid_argument("grouped depthwise live channels must be within the packed NB");
    }
    if (oh <= 0 || ow <= 0) {
        return;
    }

    const T * w_t   = static_cast<const T *>(weight);
    T *       out_t = static_cast<T *>(out);
    const T * pad_t = static_cast<const T *>(pad);

    constexpr bool kRequant = std::is_same_v<T, int8_t>;
    static_assert(epilogue_type == DepthwiseEpilogue(kRequant));
    const auto *  epi   = static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const float * b_t   = epi ? epi->parameters.AddBias.bias : nullptr;
    const float   min_v = !kRequant && epi ? epi->parameters.MinMaxClip.f_min_value : numeric_limits_min<T>();
    const float   max_v = !kRequant && epi ? epi->parameters.MinMaxClip.f_max_value : numeric_limits_max<T>();

    struct Tap {
        const T * row;
        int64_t   w_off;
        int64_t   weight_off;
    };

    constexpr int64_t   kStackTapCap = 64;
    std::array<Tap, 64> stack_taps;
    std::vector<Tap>    heap_taps;
    Tap *               taps = stack_taps.data();
    if (kh > kStackTapCap / kw) {
        heap_taps.resize(static_cast<size_t>(kh) * static_cast<size_t>(kw));
        taps = heap_taps.data();
    }

    constexpr int64_t kNb   = static_cast<int64_t>(nb);
    constexpr int64_t kMult = static_cast<int64_t>(mult);

    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        for (int64_t owi = 0; owi < ow; ++owi) {
            int64_t tap_count = 0;
            for (int64_t khi = 0; khi < kh; ++khi) {
                const int64_t row_index = ohi * sh + khi * dh;
                const T *     row = row_index >= 0 && row_index < input_row_count ? input_rows[row_index] : nullptr;
                for (int64_t kwi = 0; kwi < kw; ++kwi) {
                    const int64_t col_index = owi * sw + kwi * dw;
                    const bool    image_ok  = row != nullptr && col_index >= valid_w_begin && col_index < valid_w_end;
                    if (image_ok) {
                        taps[tap_count].row   = row;
                        taps[tap_count].w_off = (col_index - valid_w_begin) * iw_stride;
                    } else if (pad_t != nullptr) {
                        taps[tap_count].row   = pad_t;
                        taps[tap_count].w_off = 0;
                    } else {
                        continue;
                    }
                    taps[tap_count].weight_off = (khi * kw + kwi) * kMult * kNb;
                    ++tap_count;
                }
            }

            T * dst_pixel = out_t + ohi * oh_stride + owi * ow_stride;
            for (int64_t cc = 0; cc < cin; ++cc) {
                if constexpr (kRequant) {
                    assert(epi && epi->parameters.ReQuantAndDeQuant.scale);
                    const auto & p = epi->parameters;
                    for (int64_t m = 0; m < kMult; ++m) {
                        int64_t accumulator = 0;
                        for (int64_t t = 0; t < tap_count; ++t) {
                            accumulator += static_cast<int32_t>(taps[t].row[taps[t].w_off + cc]) *
                                           static_cast<int32_t>(w_t[taps[t].weight_off + m * kNb + cc]);
                        }
                        const int64_t correction = p.MMT4D.cols_sum ? p.MMT4D.cols_sum[m * kNb + cc] : 0;
                        const int64_t ch_out     = cc * kMult + m;
                        const float   bias_val   = b_t ? b_t[ch_out] : 0.0f;
                        const float   normalized = std::fma(static_cast<float>(accumulator + correction),
                                                            p.ReQuantAndDeQuant.scale[ch_out], bias_val);
                        dst_pixel[ch_out]        = QuantizeInt8(normalized, p.ReQuantAndDeQuant.zero_point,
                                                                p.MinMaxClip.min_value, p.MinMaxClip.max_value);
                    }
                    continue;
                }
                for (int64_t m = 0; m < kMult; ++m) {
                    float acc = 0.0f;
                    for (int64_t t = 0; t < tap_count; ++t) {
                        acc += static_cast<float>(taps[t].row[taps[t].w_off + cc]) *
                               static_cast<float>(w_t[taps[t].weight_off + m * kNb + cc]);
                    }
                    const int64_t ch_out = cc * kMult + m;
                    if (b_t != nullptr) {
                        acc += b_t[ch_out];
                    }
                    acc               = std::min(std::max(acc, min_v), max_v);
                    dst_pixel[ch_out] = static_cast<T>(acc);
                }
            }
        }
    }
}

}  // namespace scalar
}  // namespace mlir::speir::spekernel_ext

#define INSTANTIATE_GDW_SCALAR(T, EPILOGUE, NB, MULT)                                                              \
    template void mlir::speir::spekernel_ext::scalar::spe_conv2d_gdw_nc<T, NB, MULT, EPILOGUE>(                    \
        const T * const *, void *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, \
        int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void *, void *);

SPE_GDW_FP32_INSTANCES(INSTANTIATE_GDW_SCALAR)
SPE_GDW_FP16_INSTANCES(INSTANTIATE_GDW_SCALAR)
SPE_GDW_INT8_INSTANCES(INSTANTIATE_GDW_SCALAR)

#undef INSTANTIATE_GDW_SCALAR
