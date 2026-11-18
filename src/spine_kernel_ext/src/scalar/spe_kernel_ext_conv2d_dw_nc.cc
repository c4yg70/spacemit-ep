// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// v2 row-table depthwise conv2d — the semantic reference implementation of the
// pool2d-dwconv row-table ABI contract (see spe_kernel_ext.h). Every tap's
// validity is resolved ONCE per output position, before the channel loop: the
// kernel walks a precomputed valid-tap list per (ohi, owi), which is the
// structure the RVV interior/edge paths (design §10) specialize.
//
// Weight stays the current channel block's [kh, kw, cin]; the epilogue stays
// spe_mmt4d-style (ADD_BIAS_MINMAXCLIP, bias/clip read at runtime through the
// trailing pointer). Dilated taps land on rows khi*dh and columns kwi*dw.

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_quantization_utils.h"

namespace mlir::speir::spekernel_ext {
namespace scalar {

template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
inline void spe_conv2d_dw_nc(const T * const * input_rows,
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
    // The weight argument is ONE packed channel block in the [KH, KW, NB]
    // layout (the pack kernel's per-block plane, zero-padded beyond the real
    // channel count): taps stride by the template NB, and only the first
    // `cin` lanes of each tap are read.
    const T * w_t   = static_cast<const T *>(weight);
    T *       out_t = static_cast<T *>(out);
    // Per-input-channel window fill value: nullptr is the literal-zero fast
    // path (an image-padding tap contributes nothing).
    const T * pad_t = static_cast<const T *>(pad);

    constexpr bool kHasBias = (epilogue_type & 8) != 0;    // SpineEpilogue::kAddBias
    constexpr bool kHasClip = (epilogue_type & 128) != 0;  // SpineEpilogue::kRelu

    const auto *  epi = static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const float * b_t = (kHasBias && epi != nullptr) ? epi->parameters.AddBias.bias : nullptr;
    const float min_v = (kHasClip && epi != nullptr) ? epi->parameters.MinMaxClip.f_min_value : numeric_limits_min<T>();
    const float max_v = (kHasClip && epi != nullptr) ? epi->parameters.MinMaxClip.f_max_value : numeric_limits_max<T>();

    // One tap descriptor per valid (khi, kwi): a row pointer (already offset to
    // valid_w_begin), the W element offset of this tap within the row, and the
    // weight element offset. Capacity kh*kw is a compile-time constant.
    struct Tap {
        const T * row;
        int64_t   w_off;
        int64_t   weight_off;
    };

    Tap taps[kh * kw];

    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        for (int64_t owi = 0; owi < ow; ++owi) {
            int tap_count = 0;
            for (size_t khi = 0; khi < kh; ++khi) {
                const int64_t row_index = ohi * sh + khi * dh;
                const T *     row       = row_index < input_row_count ? input_rows[row_index] : nullptr;
                for (size_t kwi = 0; kwi < kw; ++kwi) {
                    const int64_t col_index = owi * sw + kwi * dw;
                    const bool    image_ok  = row != nullptr && col_index >= valid_w_begin && col_index < valid_w_end;
                    if (image_ok) {
                        taps[tap_count].row   = row;
                        taps[tap_count].w_off = (col_index - valid_w_begin) * iw_stride;
                    } else if (pad_t != nullptr) {
                        // Image-padding tap with a fill value: the pad vector's
                        // lane c is the value at EVERY column, so the tap reads
                        // it at offset 0 and the accumulate loop stays uniform.
                        taps[tap_count].row   = pad_t;
                        taps[tap_count].w_off = 0;
                    } else {
                        continue;  // image-padding tap, literal-zero fill: contributes 0
                    }
                    taps[tap_count].weight_off = static_cast<int64_t>(khi * kw + kwi) * nb;
                    ++tap_count;
                }
            }

            for (int64_t cc = 0; cc < cin; ++cc) {
                if constexpr (std::is_same_v<T, int8_t>) {
                    static_assert(epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
                    assert(epi && epi->parameters.ReQuantAndDeQuant.scale);
                    int64_t accumulator = 0;
                    for (int t = 0; t < tap_count; ++t) {
                        accumulator += static_cast<int32_t>(taps[t].row[taps[t].w_off + cc]) *
                                       static_cast<int32_t>(w_t[taps[t].weight_off + cc]);
                    }
                    out_t[ohi * oh_stride + owi * ow_stride + cc] = RequantizeAccumulator(accumulator, cc, *epi);
                    continue;
                }
                // Accumulate in float: _spe_fp16_ has no operator+= and the
                // reference reduces in float.
                float acc = 0.0f;
                for (int t = 0; t < tap_count; ++t) {
                    acc += static_cast<float>(taps[t].row[taps[t].w_off + cc]) *
                           static_cast<float>(w_t[taps[t].weight_off + cc]);
                }
                if constexpr (kHasBias) {
                    if (b_t != nullptr) {
                        acc += b_t[cc];
                    }
                }
                if constexpr (kHasClip) {
                    acc = std::min(std::max(acc, min_v), max_v);
                }
                out_t[ohi * oh_stride + owi * ow_stride + cc] = static_cast<T>(acc);
            }
        }
    }
}

}  // namespace scalar
}  // namespace mlir::speir::spekernel_ext

// The v1 geometries plus dilated 3x3/d2 and 7x7/s1 row-table instances.
// The epilogue stays the single ADD_BIAS_MINMAXCLIP (136) shape: bias-only,
// relu and clip all collapse into it at runtime.
#define INSTANTIATE_DW_V2(T, NB, KH, KW, SH, SW, DH, DW)                                                           \
    template void mlir::speir::spekernel_ext::scalar::spe_conv2d_dw_nc<T, NB, KH, KW, SH, SW, DH, DW,              \
                                                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(         \
        const T * const *, void *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, \
        int64_t, void *, void *)

INSTANTIATE_DW_V2(float, 32, 3, 3, 1, 1, 1, 1);
INSTANTIATE_DW_V2(float, 64, 3, 3, 1, 1, 1, 1);
INSTANTIATE_DW_V2(_spe_fp16_, 32, 3, 3, 1, 1, 1, 1);
INSTANTIATE_DW_V2(_spe_fp16_, 64, 3, 3, 1, 1, 1, 1);
INSTANTIATE_DW_V2(float, 32, 3, 3, 2, 2, 1, 1);
INSTANTIATE_DW_V2(float, 64, 3, 3, 2, 2, 1, 1);
INSTANTIATE_DW_V2(_spe_fp16_, 32, 3, 3, 2, 2, 1, 1);
INSTANTIATE_DW_V2(_spe_fp16_, 64, 3, 3, 2, 2, 1, 1);
INSTANTIATE_DW_V2(float, 32, 5, 5, 1, 1, 1, 1);
INSTANTIATE_DW_V2(float, 64, 5, 5, 1, 1, 1, 1);
INSTANTIATE_DW_V2(_spe_fp16_, 32, 5, 5, 1, 1, 1, 1);
INSTANTIATE_DW_V2(_spe_fp16_, 64, 5, 5, 1, 1, 1, 1);
INSTANTIATE_DW_V2(float, 32, 5, 5, 2, 2, 1, 1);
INSTANTIATE_DW_V2(float, 64, 5, 5, 2, 2, 1, 1);
INSTANTIATE_DW_V2(_spe_fp16_, 32, 5, 5, 2, 2, 1, 1);
INSTANTIATE_DW_V2(_spe_fp16_, 64, 5, 5, 2, 2, 1, 1);
INSTANTIATE_DW_V2(float, 32, 3, 3, 1, 1, 2, 2);
INSTANTIATE_DW_V2(float, 64, 3, 3, 1, 1, 2, 2);
INSTANTIATE_DW_V2(_spe_fp16_, 32, 3, 3, 1, 1, 2, 2);
INSTANTIATE_DW_V2(_spe_fp16_, 64, 3, 3, 1, 1, 2, 2);

INSTANTIATE_DW_V2(float, 32, 7, 7, 1, 1, 1, 1);
INSTANTIATE_DW_V2(float, 64, 7, 7, 1, 1, 1, 1);
INSTANTIATE_DW_V2(_spe_fp16_, 32, 7, 7, 1, 1, 1, 1);
INSTANTIATE_DW_V2(_spe_fp16_, 64, 7, 7, 1, 1, 1, 1);

#undef INSTANTIATE_DW_V2

#define INSTANTIATE_QUANTIZED_DW(NB, KH, KW, SH, SW, DH, DW)                                                       \
    template void mlir::speir::spekernel_ext::scalar::spe_conv2d_dw_nc<int8_t, NB, KH, KW, SH, SW, DH, DW,         \
                                                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>( \
        const int8_t * const *, void *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,     \
        int64_t, int64_t, void *, void *)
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
