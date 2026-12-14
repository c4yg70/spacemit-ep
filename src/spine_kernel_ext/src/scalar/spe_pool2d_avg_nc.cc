// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// v2 row-table window average pooling — the semantic reference implementation
// of the pool2d-dwconv row-table ABI contract (see spe_kernel_ext.h).
//
// Divisor semantics (design §9.3):
//   count_include_pad == 1 -> divisor = kh * kw (padding taps contribute 0 to
//                             the sum but stay in the divisor);
//   count_include_pad == 0 -> divisor = this output position's valid tap count
//                             (padding taps contribute neither sum nor
//                             divisor). A zero-valid-tap window stores 0 —
//                             specialization guarantees at least one valid tap
//                             per legal output, and the scalar reference stays
//                             safe rather than dividing by zero.
//
// Tap validity is resolved once per output position, before the channel loop
// (the RVV interior/edge paths specialize this structure).

#include <cstdint>

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_utils.h"

namespace mlir::speir::spekernel_ext {
namespace scalar {

template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
inline void spe_pool2d_avg_nc(const T * const * input_rows,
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
                              int64_t           count_include_pad) {
    (void) nb;
    T * out_t = static_cast<T *>(out);

    constexpr bool    kRelu     = AveragePoolRelu<epilogue_type>();
    constexpr int64_t kFullTaps = static_cast<int64_t>(kh) * static_cast<int64_t>(kw);

    struct Tap {
        const T * row;
        int64_t   w_off;
    };

    Tap taps[kh * kw];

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

            const float divisor =
                (count_include_pad != 0) ? static_cast<float>(kFullTaps) : static_cast<float>(tap_count);
            for (int64_t cc = 0; cc < cin; ++cc) {
                // Accumulate in float: per-step fp16 rounding would bias the
                // average.
                float acc = 0.0f;
                for (int t = 0; t < tap_count; ++t) {
                    acc += static_cast<float>(taps[t].row[taps[t].w_off + cc]);
                }
                acc = tap_count > 0 ? acc / divisor : 0.0f;
                if constexpr (kRelu) {
                    acc = acc < 0.0f ? 0.0f : acc;
                }
                out_t[ohi * oh_stride + owi * ow_stride + cc] = static_cast<T>(acc);
            }
        }
    }
}

}  // namespace scalar
}  // namespace mlir::speir::spekernel_ext

// Compiler-selected geometries, including scalar-only k3s2 channel blocks.
#define INSTANTIATE_AVG_V2_EPILOGUE(T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE)                                        \
    template void mlir::speir::spekernel_ext::scalar::spe_pool2d_avg_nc<T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE>(   \
        const T * const *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, \
        int64_t)

// Plain ONNX AveragePool and legacy ReLU callers have distinct epilogues.
#define INSTANTIATE_AVG_V2(T, NB, KH, KW, SH, SW, DH, DW)                           \
    INSTANTIATE_AVG_V2_EPILOGUE(T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_NONE); \
    INSTANTIATE_AVG_V2_EPILOGUE(T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_MINMAXCLIP)

INSTANTIATE_AVG_V2(float, 32, 2, 2, 2, 2, 1, 1);
INSTANTIATE_AVG_V2(float, 32, 3, 3, 1, 1, 1, 1);
INSTANTIATE_AVG_V2(_spe_fp16_, 32, 3, 3, 1, 1, 1, 1);
INSTANTIATE_AVG_V2(float, 32, 3, 3, 2, 2, 1, 1);
INSTANTIATE_AVG_V2(_spe_fp16_, 64, 3, 3, 2, 2, 1, 1);
INSTANTIATE_AVG_V2(float, 32, 7, 7, 2, 2, 1, 1);
INSTANTIATE_AVG_V2(_spe_fp16_, 64, 7, 7, 2, 2, 1, 1);
INSTANTIATE_AVG_V2(float, 32, 3, 3, 1, 1, 2, 2);
INSTANTIATE_AVG_V2(_spe_fp16_, 32, 3, 3, 1, 1, 2, 2);

#undef INSTANTIATE_AVG_V2
#undef INSTANTIATE_AVG_V2_EPILOGUE
