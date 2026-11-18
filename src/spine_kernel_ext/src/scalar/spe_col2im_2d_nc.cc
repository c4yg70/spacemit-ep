// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_col2im_2d_nc_impl.h"
#include "spe_convtranspose_instances.h"
#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext::scalar {

template <typename in_type, typename out_type>
void spe_col2im_2d_nc_common(const in_type *        data_col,
                             out_type *             data_acc,
                             std::array<int64_t, 2> input_size,
                             std::array<int64_t, 2> col_start,
                             std::array<int64_t, 2> col_size,
                             std::array<int64_t, 3> col_stride,
                             int64_t                tap_start,
                             int64_t                tap_count,
                             std::array<int64_t, 2> output_start,
                             std::array<int64_t, 2> output_size,
                             std::array<int64_t, 2> acc_stride,
                             int64_t                channels,
                             int64_t                kh,
                             int64_t                kw,
                             int64_t                sh,
                             int64_t                sw,
                             int64_t                dh,
                             int64_t                dw,
                             int64_t                pad_t,
                             int64_t                pad_l) {
    detail::Col2imContributions(
        input_size, col_start, col_size, col_stride, tap_start, tap_count, output_start, output_size, acc_stride,
        channels, kh, kw, sh, sw, dh, dw, pad_t, pad_l, [&](int64_t src, int64_t dst) {
            for (int64_t c = 0; c < channels; ++c) {
                data_acc[dst + c] = data_acc[dst + c] + static_cast<out_type>(data_col[src + c]);
            }
        });
}

template <typename in_type, typename out_type, size_t kh, size_t kw, size_t sh, size_t sw>
void spe_col2im_2d_nc(const in_type *        data_col,
                      out_type *             data_acc,
                      std::array<int64_t, 2> input_size,
                      std::array<int64_t, 2> col_start,
                      std::array<int64_t, 2> col_size,
                      std::array<int64_t, 3> col_stride,
                      int64_t                tap_start,
                      int64_t                tap_count,
                      std::array<int64_t, 2> output_start,
                      std::array<int64_t, 2> output_size,
                      std::array<int64_t, 2> acc_stride,
                      int64_t                channels,
                      int64_t                pad_t,
                      int64_t                pad_l) {
    spe_col2im_2d_nc_common<in_type, out_type>(data_col, data_acc, input_size, col_start, col_size, col_stride,
                                               tap_start, tap_count, output_start, output_size, acc_stride, channels,
                                               kh, kw, sh, sw, 1, 1, pad_t, pad_l);
}
SPE_COL2IM_INSTANTIATE(float, float)
SPE_COL2IM_INSTANTIATE(_spe_fp16_, float)
SPE_COL2IM_INSTANTIATE(_spe_fp16_, _spe_fp16_)
SPE_COL2IM_INSTANTIATE(int32_t, int32_t)
}  // namespace mlir::speir::spekernel_ext::scalar
