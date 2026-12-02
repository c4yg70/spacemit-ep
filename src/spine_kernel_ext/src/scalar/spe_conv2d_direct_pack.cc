// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_cxx.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::scalar {

template <typename T, size_t mb, size_t kb>
void spe_conv2d_direct_pack(void *                 data_im,
                            void *                 data_col,
                            std::array<int64_t, 2> i_size,
                            std::array<int64_t, 2> i_stride,
                            std::array<int64_t, 2> o_start,
                            std::array<int64_t, 3> o_size,
                            int64_t                pad_t,
                            int64_t                pad_l,
                            int64_t                input_channels,
                            void *                 pad) {
    detail::PackDirectConvRows<ConstPackedPtr<T, Tile2D<1, 1>>, PackedPtr<T, Tile2D<mb, kb>>,
                               spekernel::scalar::spe_pack_v2, spekernel::scalar::spe_pack_slide_v2,
                               spekernel::scalar::spe_fill_n<sizeof(T)>>(data_im, data_col, i_size, i_stride, o_start,
                                                                         o_size, pad_t, pad_l, input_channels, pad);
}

template void spe_conv2d_direct_pack<_spe_fp16_, 16, 8>(void *,
                                                        void *,
                                                        std::array<int64_t, 2>,
                                                        std::array<int64_t, 2>,
                                                        std::array<int64_t, 2>,
                                                        std::array<int64_t, 3>,
                                                        int64_t,
                                                        int64_t,
                                                        int64_t,
                                                        void *);
template void spe_conv2d_direct_pack<int8_t, 16, 16>(void *,
                                                     void *,
                                                     std::array<int64_t, 2>,
                                                     std::array<int64_t, 2>,
                                                     std::array<int64_t, 2>,
                                                     std::array<int64_t, 3>,
                                                     int64_t,
                                                     int64_t,
                                                     int64_t,
                                                     void *);
template void spe_conv2d_direct_pack<int8_t, 8, 8>(void *,
                                                   void *,
                                                   std::array<int64_t, 2>,
                                                   std::array<int64_t, 2>,
                                                   std::array<int64_t, 2>,
                                                   std::array<int64_t, 3>,
                                                   int64_t,
                                                   int64_t,
                                                   int64_t,
                                                   void *);

}  // namespace mlir::speir::spekernel_ext::scalar
