// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// NHWC 2D nearest resize for pd_op.resize2d (nearest). Pure per-pixel gather:
// each output pixel copies one input pixel's channel vector, so this is a
// strided copy whose source index comes from the exact int64 coordinate map
// (see spe_kernel_ext.h for the view/block contract and the caller coverage
// rule). Coordinate modes and rounding are template parameters.

#include <cstdint>

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext {
namespace scalar {

template <typename T,
          size_t                                                nb,
          mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode,
          spe_resize2d_nearest_mode                             nearest_mode>
inline void spe_resize2d_nearest_nc(void *                 in,   // view [i_view[0], i_view[1], cin]
                                    void *                 out,  // block [o_size[0], o_size[1], cin]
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
        const int64_t src_h = ResizeClampView(ResizeNearestIndex<nearest_mode>(num_h, den_h), i_origin[0], i_view[0]);
        for (int64_t owi = 0; owi < o_size[1]; ++owi) {
            int64_t num_w = 0, den_w = 0;
            ResizeSrcCoord<coordinate_mode>(o_start[1] + owi, i_full[1], o_full[1], &num_w, &den_w);
            const int64_t src_w =
                ResizeClampView(ResizeNearestIndex<nearest_mode>(num_w, den_w), i_origin[1], i_view[1]);
            const T * src = in_t + src_h * i_stride[0] + src_w * i_stride[1];
            T *       dst = out_t + ohi * o_stride[0] + owi * o_stride[1];
            for (int64_t c = 0; c < cin; ++c) {
                dst[c] = src[c];
            }
        }
    }
}

}  // namespace scalar
}  // namespace mlir::speir::spekernel_ext

#define INSTANTIATE_RESIZE2D_NEAREST(T, COORD, NEAREST)                                                  \
    template void mlir::speir::spekernel_ext::scalar::spe_resize2d_nearest_nc<                           \
        T, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORD,                             \
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST>(                                 \
        void *, void *, int64_t, std::array<int64_t, 2>, std::array<int64_t, 2>, std::array<int64_t, 2>, \
        std::array<int64_t, 2>, std::array<int64_t, 2>, std::array<int64_t, 2>, std::array<int64_t, 2>,  \
        std::array<int64_t, 2>)

INSTANTIATE_RESIZE2D_NEAREST(float, COORDINATE_MODE_ASYMMETRIC, NEAREST_MODE_FLOOR);
INSTANTIATE_RESIZE2D_NEAREST(float, COORDINATE_MODE_ASYMMETRIC, NEAREST_MODE_ROUND_PREFER_FLOOR);
INSTANTIATE_RESIZE2D_NEAREST(float, COORDINATE_MODE_HALF_PIXEL, NEAREST_MODE_FLOOR);
INSTANTIATE_RESIZE2D_NEAREST(float, COORDINATE_MODE_HALF_PIXEL, NEAREST_MODE_ROUND_PREFER_FLOOR);
INSTANTIATE_RESIZE2D_NEAREST(_spe_fp16_, COORDINATE_MODE_ASYMMETRIC, NEAREST_MODE_FLOOR);
INSTANTIATE_RESIZE2D_NEAREST(_spe_fp16_, COORDINATE_MODE_ASYMMETRIC, NEAREST_MODE_ROUND_PREFER_FLOOR);
INSTANTIATE_RESIZE2D_NEAREST(_spe_fp16_, COORDINATE_MODE_HALF_PIXEL, NEAREST_MODE_FLOOR);
INSTANTIATE_RESIZE2D_NEAREST(_spe_fp16_, COORDINATE_MODE_HALF_PIXEL, NEAREST_MODE_ROUND_PREFER_FLOOR);
INSTANTIATE_RESIZE2D_NEAREST(int8_t, COORDINATE_MODE_ASYMMETRIC, NEAREST_MODE_FLOOR);
INSTANTIATE_RESIZE2D_NEAREST(int8_t, COORDINATE_MODE_ASYMMETRIC, NEAREST_MODE_ROUND_PREFER_FLOOR);
INSTANTIATE_RESIZE2D_NEAREST(int8_t, COORDINATE_MODE_HALF_PIXEL, NEAREST_MODE_FLOOR);
INSTANTIATE_RESIZE2D_NEAREST(int8_t, COORDINATE_MODE_HALF_PIXEL, NEAREST_MODE_ROUND_PREFER_FLOOR);

#undef INSTANTIATE_RESIZE2D_NEAREST
