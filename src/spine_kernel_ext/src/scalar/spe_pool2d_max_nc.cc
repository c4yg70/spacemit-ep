// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// v2 row-table window max pooling — the semantic reference implementation of
// the pool2d-dwconv row-table ABI contract (see spe_kernel_ext.h).
//
// Padding taps are IGNORED, never read: unlike the v1 staged-frame kernel (a
// physically zero-filled pad tap participates in max and lifts an all-negative
// window to 0), the floating accumulator starts at -infinity (integers at
// their minimum) and only valid taps compare. NaN never replaces a number,
// and positive zero wins over negative zero, matching RVV vfmax and ND pooling.
//
// Tap validity is resolved once per output position, before the channel loop.

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext {
namespace scalar {

template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
inline void spe_pool2d_max_nc(const T * const * input_rows,
                              void *            out,
                              int64_t           input_row_count,
                              int64_t           valid_w_begin,
                              int64_t           valid_w_end,
                              int64_t           iw_stride,
                              int64_t           cin,
                              int64_t           oh,
                              int64_t           ow,
                              int64_t           oh_stride,
                              int64_t           ow_stride) {
    (void) nb;
    (void) epilogue_type;  // max pooling carries no epilogue (v1 keeps NONE too)
    T * out_t = static_cast<T *>(out);

    struct Tap {
        const T * row;
        int64_t   w_off;
    };

    Tap taps[kh * kw];

    // Keep the floating seed for emulated _spe_fp16_, whose numeric_limits
    // specialization is absent. Integer seeds must stay in range: converting
    // -FLT_MAX to int8_t is undefined even if a compiler happens to emit -128.
    T seed;
    if constexpr (std::is_same_v<T, int8_t>) {
        seed = std::numeric_limits<int8_t>::lowest();
    } else {
        seed = static_cast<T>(-std::numeric_limits<float>::infinity());
    }

    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        for (int64_t owi = 0; owi < ow; ++owi) {
            int tap_count = 0;
            for (size_t khi = 0; khi < kh; ++khi) {
                const int64_t row_index = ohi * sh + khi * dh;
                const T *     row       = row_index < input_row_count ? input_rows[row_index] : nullptr;
                if (row == nullptr) {
                    continue;
                }
                for (size_t kwi = 0; kwi < kw; ++kwi) {
                    const int64_t col_index = owi * sw + kwi * dw;
                    if (col_index < valid_w_begin || col_index >= valid_w_end) {
                        continue;
                    }
                    taps[tap_count].row   = row;
                    taps[tap_count].w_off = (col_index - valid_w_begin) * iw_stride;
                    ++tap_count;
                }
            }

            for (int64_t cc = 0; cc < cin; ++cc) {
                T acc = seed;
                for (int t = 0; t < tap_count; ++t) {
                    const T v = taps[t].row[taps[t].w_off + cc];
                    if constexpr (std::is_same_v<T, int8_t>) {
                        acc = v > acc ? v : acc;
                    } else {
                        // C++ fmax need not prefer +0 on every host, while RVV
                        // vfmax does. Make the shared mathematical contract explicit.
                        const float lhs = float(acc), rhs = float(v);
                        acc = T(lhs == 0.0f && rhs == 0.0f ? (std::signbit(lhs) && std::signbit(rhs) ? -0.0f : 0.0f) :
                                                             std::fmax(lhs, rhs));
                    }
                }
                out_t[ohi * oh_stride + owi * ow_stride + cc] = acc;
            }
        }
    }
}

}  // namespace scalar
}  // namespace mlir::speir::spekernel_ext

// Same instantiation surface as the v1 kernel plus the dilated 3x3/d2 shape.
// Max pooling keeps the NONE epilogue tag.
#define INSTANTIATE_MAX_V2(T, KH, KW, SH, SW, DH, DW)                                                         \
    template void                                                                                             \
    mlir::speir::spekernel_ext::scalar::spe_pool2d_max_nc<T, 32, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_NONE>( \
        const T * const *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t)

INSTANTIATE_MAX_V2(float, 3, 3, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(_spe_fp16_, 3, 3, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(float, 3, 3, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(_spe_fp16_, 3, 3, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(float, 5, 5, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(_spe_fp16_, 5, 5, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(float, 3, 3, 1, 1, 2, 2);
INSTANTIATE_MAX_V2(_spe_fp16_, 3, 3, 1, 1, 2, 2);

INSTANTIATE_MAX_V2(int8_t, 2, 2, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 3, 3, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 3, 3, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 5, 5, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 5, 5, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 7, 7, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 3, 3, 1, 1, 2, 2);

#undef INSTANTIATE_MAX_V2

#define INSTANTIATE_MAX_INT8_128(KH, KW, SH, SW, DH, DW)                                                            \
    template void                                                                                                   \
    mlir::speir::spekernel_ext::scalar::spe_pool2d_max_nc<int8_t, 128, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_NONE>( \
        const int8_t * const *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,     \
        int64_t)
INSTANTIATE_MAX_INT8_128(2, 2, 2, 2, 1, 1);
INSTANTIATE_MAX_INT8_128(3, 3, 1, 1, 1, 1);
INSTANTIATE_MAX_INT8_128(3, 3, 2, 2, 1, 1);
INSTANTIATE_MAX_INT8_128(5, 5, 1, 1, 1, 1);
INSTANTIATE_MAX_INT8_128(5, 5, 2, 2, 1, 1);
INSTANTIATE_MAX_INT8_128(7, 7, 2, 2, 1, 1);
INSTANTIATE_MAX_INT8_128(3, 3, 1, 1, 2, 2);
#undef INSTANTIATE_MAX_INT8_128
