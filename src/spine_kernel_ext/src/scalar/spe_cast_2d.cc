// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Arithmetic migrated from thirdparty/spine-kernel; see pointwise_2d.md.

#include "spe_kernel_common_inner.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include <type_traits>

namespace mlir::speir::spekernel_ext::scalar {
using namespace mlir::speir::spekernel;

template <typename in_type, typename out_type>
void spe_cast_2d(void *  in,
                 int64_t in_offset,
                 int64_t in_stride,
                 void *  out,
                 int64_t out_offset,
                 int64_t out_stride,
                 int64_t x0,
                 int64_t x1) {
    if (pointwise_detail::Empty(x0, x1)) {
        return;
    }
    // The BOOL tensor ABI stores each logical value in one byte.
    using OutStorage = std::conditional_t<std::is_same_v<out_type, bool>, uint8_t, out_type>;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = pointwise_detail::Row<in_type>(in, in_offset, in_stride, row);
        auto * out_ptr = pointwise_detail::Row<OutStorage>(out, out_offset, out_stride, row);
        for (int64_t i = 0; i < x1; ++i) {
            out_ptr[i] = static_cast<out_type>(in_ptr[i]);
        }
    }
}

template void spe_cast_2d<int8_t, int32_t>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<uint8_t, float>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<uint8_t, _spe_fp16_>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<uint8_t, int32_t>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<uint8_t, int64_t>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<int32_t, float>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<int32_t, _spe_fp16_>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<int64_t, _spe_fp16_>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<int32_t, uint8_t>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<int32_t, int64_t>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<int64_t, float>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<int64_t, uint8_t>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<int64_t, int32_t>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<int32_t, bool>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<int64_t, bool>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<float, _spe_fp16_>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<float, int32_t>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<float, int64_t>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<_spe_fp16_, float>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<_spe_fp16_, int32_t>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);
template void spe_cast_2d<_spe_fp16_, int64_t>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);

}  // namespace mlir::speir::spekernel_ext::scalar
