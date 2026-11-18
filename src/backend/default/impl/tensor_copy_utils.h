// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/impl/native_kernel_utils.h"

namespace spacemit::operator_impl::detail {
inline mlir::speir::spekernel::spe_memcpy2d_function_def SelectTensorCopy(core::SpineDType dtype, uint64_t arch) {
    const auto bytes = core::SpineDTypeToBytes(dtype);
    SPINE_EXPECT(bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8,
                 "tensor movement requires 1/2/4/8-byte elements");
    auto kernel = mlir::speir::spekernel::get_spe_memcpy2d_function(arch, bytes);
    SPINE_EXPECT(kernel, "tensor movement copy kernel unavailable");
    return kernel;
}

inline int64_t TensorAxis(int64_t axis, size_t rank) {
    const auto n = static_cast<int64_t>(rank);
    SPINE_EXPECT(axis >= -n && axis < n, "tensor movement axis is outside the rank");
    return axis < 0 ? axis + n : axis;
}

// Semantic movement between physical layouts. No activation adaptation is
// inserted before unrelated consumers.
inline void CopyPhysicalRange(void *               input,
                              const TensorLayout & source,
                              int64_t              input_begin,
                              void *               output,
                              const TensorLayout & destination,
                              int64_t              output_begin,
                              int64_t              count) {
    while (count > 0) {
        const auto length =
            std::min(source.Run(input_begin, input_begin + count), destination.Run(output_begin, output_begin + count));
        spe_memcpy(static_cast<uint8_t *>(output) + destination.Offset(output_begin),
                   static_cast<const uint8_t *>(input) + source.Offset(input_begin), length * source.element_bytes);
        input_begin += length;
        output_begin += length;
        count -= length;
    }
}

// Split/Concat partition logical elements, so a large axis-zero copy also
// uses every worker. Full rows share one call; worker-boundary rows are clipped.
inline void CopyTensorRows(const mlir::speir::spekernel::spe_memcpy2d_function_def & kernel,
                           void *                                                    input,
                           int64_t                                                   input_offset,
                           int64_t                                                   input_pitch,
                           void *                                                    output,
                           int64_t                                                   output_offset,
                           int64_t                                                   output_pitch,
                           int64_t                                                   columns,
                           int64_t                                                   bytes,
                           int64_t                                                   begin,
                           int64_t                                                   end) {
    while (begin < end) {
        const auto row = begin / columns, column = begin % columns;
        const auto width = std::min(columns - column, end - begin);
        const auto rows  = column == 0 && width == columns ? (end - begin) / columns : 1;
        kernel(input, input_offset + row * input_pitch + column * bytes, input_pitch, output,
               output_offset + row * output_pitch + column * bytes, output_pitch, rows, width);
        begin += rows * width;
    }
}
}  // namespace spacemit::operator_impl::detail
