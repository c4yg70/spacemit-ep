// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_quantization_utils.h"

namespace mlir::speir::spekernel_ext::scalar {

// Padding contributes real zero to the optional full-window divisor.
template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void QuantizedPool(const T * const * rows,
                   void *            out,
                   int64_t           row_count,
                   int64_t           w_begin,
                   int64_t           w_end,
                   int64_t           iw_stride,
                   int64_t           channels,
                   int64_t           oh,
                   int64_t           ow,
                   int64_t           oh_stride,
                   int64_t           ow_stride,
                   int64_t           include_pad,
                   float             in_scale,
                   int32_t           in_zp,
                   float             out_scale,
                   int32_t           out_zp) {
    static_assert(std::is_same_v<T, int8_t>);
    static_assert(epilogue_type == EPILOGUE_TYPE_NONE || epilogue_type == EPILOGUE_TYPE_MINMAXCLIP);
    (void) nb;
    auto *                                          output = static_cast<int8_t *>(out);
    std::array<QuantizedAverageParams, kh * kw + 1> params;
    for (size_t count = 0; count <= kh * kw; ++count) {
        params[count] = PrepareQuantizedAverage(count, include_pad ? kh * kw : count, in_scale, in_zp, out_scale);
    }
    for (int64_t h = 0; h < oh; ++h) {
        for (int64_t w = 0; w < ow; ++w) {
            std::array<const T *, kh * kw> taps;
            size_t                         count = 0;
            for (size_t y = 0; y < kh; ++y) {
                const int64_t row_index = h * sh + y * dh;
                const auto *  row       = row_index < row_count ? rows[row_index] : nullptr;
                if (!row) {
                    continue;
                }
                for (size_t x = 0; x < kw; ++x) {
                    const int64_t column = w * sw + x * dw;
                    if (column >= w_begin && column < w_end) {
                        taps[count++] = row + (column - w_begin) * iw_stride;
                    }
                }
            }
            for (int64_t c = 0; c < channels; ++c) {
                int64_t sum = -params[count].colsum;
                for (size_t i = 0; i < count; ++i) {
                    sum += taps[i][c];
                }
                float normalized = static_cast<float>(sum) * params[count].scale;
                if constexpr (epilogue_type == EPILOGUE_TYPE_MINMAXCLIP) {
                    normalized = std::max(normalized, 0.0f);
                }
                output[h * oh_stride + w * ow_stride + c] = QuantizeInt8(normalized, out_zp);
            }
        }
    }
}

template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_pool2d_avg_quantize_nc(const T * const * rows,
                                void *            out,
                                int64_t           row_count,
                                int64_t           w_begin,
                                int64_t           w_end,
                                int64_t           iw_stride,
                                int64_t           channels,
                                int64_t           oh,
                                int64_t           ow,
                                int64_t           oh_stride,
                                int64_t           ow_stride,
                                int64_t           include_pad,
                                float             in_scale,
                                int32_t           in_zp,
                                float             out_scale,
                                int32_t           out_zp) {
    QuantizedPool<T, nb, kh, kw, sh, sw, dh, dw, epilogue_type>(rows, out, row_count, w_begin, w_end, iw_stride,
                                                                channels, oh, ow, oh_stride, ow_stride, include_pad,
                                                                in_scale, in_zp, out_scale, out_zp);
}

#define INSTANTIATE_POOL(NB, KH, KW, SH, SW, DH, DW, EPI)                                                       \
    template void spe_pool2d_avg_quantize_nc<int8_t, NB, KH, KW, SH, SW, DH, DW, EPI>(                          \
        const int8_t * const *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, \
        int64_t, int64_t, float, int32_t, float, int32_t)
#define INSTANTIATE_GEOMETRY(KH, KW, SH, SW, DH, DW)                        \
    INSTANTIATE_POOL(32, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_NONE);       \
    INSTANTIATE_POOL(128, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_NONE);      \
    INSTANTIATE_POOL(32, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_MINMAXCLIP); \
    INSTANTIATE_POOL(128, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_MINMAXCLIP)
INSTANTIATE_GEOMETRY(2, 2, 2, 2, 1, 1);
INSTANTIATE_GEOMETRY(3, 3, 1, 1, 1, 1);
INSTANTIATE_GEOMETRY(3, 3, 2, 2, 1, 1);
INSTANTIATE_GEOMETRY(5, 5, 1, 1, 1, 1);
INSTANTIATE_GEOMETRY(5, 5, 2, 2, 1, 1);
INSTANTIATE_GEOMETRY(7, 7, 2, 2, 1, 1);
INSTANTIATE_GEOMETRY(3, 3, 1, 1, 2, 2);
#undef INSTANTIATE_GEOMETRY
#undef INSTANTIATE_POOL
}  // namespace mlir::speir::spekernel_ext::scalar
