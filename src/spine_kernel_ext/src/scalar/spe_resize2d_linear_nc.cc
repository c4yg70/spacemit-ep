// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// NHWC 2D bilinear resize for pd_op.resize2d (linear). Each output pixel blends
// the four neighbouring input pixels' channel vectors: taps are the floor /
// floor+1 source indices clamped into the input view (ONNX edge semantics —
// out-of-bound coordinates use the boundary value; when both taps clamp to the
// same edge pixel the blend degenerates to that pixel regardless of frac).
// Accumulation is float with a single rounding on the final store (the
// family convention; int8 uses std::round — see spe_pool2d_avg_nc for the
// fp16 accumulate-in-float rationale).

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext {
namespace scalar {

template <typename T, size_t nb, mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
inline void spe_resize2d_linear_nc(void *                 in,
                                   void *                 out,
                                   int64_t                cin,
                                   std::array<int64_t, 2> i_full,
                                   std::array<int64_t, 2> o_full,
                                   std::array<int64_t, 2> i_view,
                                   std::array<int64_t, 2> i_origin,
                                   std::array<int64_t, 2> o_start,
                                   std::array<int64_t, 2> o_size,
                                   std::array<int64_t, 2> i_stride,
                                   std::array<int64_t, 2> o_stride) {
    const T * in_t  = static_cast<const T *>(in);
    T *       out_t = static_cast<T *>(out);
    (void) nb;

    for (int64_t ohi = 0; ohi < o_size[0]; ++ohi) {
        int64_t num_h = 0, den_h = 0;
        ResizeSrcCoord<coordinate_mode>(o_start[0] + ohi, i_full[0], o_full[0], &num_h, &den_h);
        const int64_t q_h = ResizeFloorDiv(num_h, den_h);
        const int64_t l0h = ResizeClampView(q_h, i_origin[0], i_view[0]);
        const int64_t l1h = ResizeClampView(q_h + 1, i_origin[0], i_view[0]);
        const float   fh  = static_cast<float>(num_h - q_h * den_h) / static_cast<float>(den_h);
        for (int64_t owi = 0; owi < o_size[1]; ++owi) {
            int64_t num_w = 0, den_w = 0;
            ResizeSrcCoord<coordinate_mode>(o_start[1] + owi, i_full[1], o_full[1], &num_w, &den_w);
            const int64_t q_w = ResizeFloorDiv(num_w, den_w);
            const int64_t l0w = ResizeClampView(q_w, i_origin[1], i_view[1]);
            const int64_t l1w = ResizeClampView(q_w + 1, i_origin[1], i_view[1]);
            const float   fw  = static_cast<float>(num_w - q_w * den_w) / static_cast<float>(den_w);
            const T *     p00 = in_t + l0h * i_stride[0] + l0w * i_stride[1];
            const T *     p01 = in_t + l0h * i_stride[0] + l1w * i_stride[1];
            const T *     p10 = in_t + l1h * i_stride[0] + l0w * i_stride[1];
            const T *     p11 = in_t + l1h * i_stride[0] + l1w * i_stride[1];
            T *           dst = out_t + ohi * o_stride[0] + owi * o_stride[1];
            const float   w00 = (1.0f - fh) * (1.0f - fw);
            const float   w01 = (1.0f - fh) * fw;
            const float   w10 = fh * (1.0f - fw);
            const float   w11 = fh * fw;
            for (int64_t c = 0; c < cin; ++c) {
                const float acc = static_cast<float>(p00[c]) * w00 + static_cast<float>(p01[c]) * w01 +
                                  static_cast<float>(p10[c]) * w10 + static_cast<float>(p11[c]) * w11;
                if constexpr (std::is_integral_v<T>) {
                    dst[c] = static_cast<T>(std::round(acc));
                } else {
                    dst[c] = static_cast<T>(acc);
                }
            }
        }
    }
}

}  // namespace scalar
}  // namespace mlir::speir::spekernel_ext

#define INSTANTIATE_RESIZE2D_LINEAR(T, COORD)                                                            \
    template void mlir::speir::spekernel_ext::scalar::spe_resize2d_linear_nc<                            \
        T, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORD>(                            \
        void *, void *, int64_t, std::array<int64_t, 2>, std::array<int64_t, 2>, std::array<int64_t, 2>, \
        std::array<int64_t, 2>, std::array<int64_t, 2>, std::array<int64_t, 2>, std::array<int64_t, 2>,  \
        std::array<int64_t, 2>)

INSTANTIATE_RESIZE2D_LINEAR(float, COORDINATE_MODE_ASYMMETRIC);
INSTANTIATE_RESIZE2D_LINEAR(float, COORDINATE_MODE_HALF_PIXEL);
INSTANTIATE_RESIZE2D_LINEAR(_spe_fp16_, COORDINATE_MODE_ASYMMETRIC);
INSTANTIATE_RESIZE2D_LINEAR(_spe_fp16_, COORDINATE_MODE_HALF_PIXEL);
INSTANTIATE_RESIZE2D_LINEAR(int8_t, COORDINATE_MODE_ASYMMETRIC);
INSTANTIATE_RESIZE2D_LINEAR(int8_t, COORDINATE_MODE_HALF_PIXEL);

#undef INSTANTIATE_RESIZE2D_LINEAR
