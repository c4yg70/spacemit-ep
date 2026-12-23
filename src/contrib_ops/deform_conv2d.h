// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "contrib_ops/whole_operator_workspace.h"
#include "spe_kernel_cxx_v2.h"
#include "spe_kernel_ext.h"

namespace mlir::speir::speoperator::deform_conv2d {
using Pack = void (*)(const void *, const void *, const spekernel_ext::DeformPack2D &, int64_t, int64_t, void *);

Pack SelectPack(uint64_t arch, DLDataType dtype, int64_t mb, int64_t kb, int64_t channels);

// Bound metadata only. Pitches and packed matrix strides are bytes.
struct Plan {
    Pack                              pack{};
    spekernel::spe_mmt4d_function_def matrix;
    spekernel_ext::DeformPack2D       geometry{};
    int64_t                           mb, nb, n, k, image_pixels, blocks_per_image, tasks;
    int64_t                           x_batch, offset_batch, y_batch, y_row, y_pixel;
    std::array<int64_t, 2>            a_stride, b_stride, y_stride;
    int64_t                           a_bytes, worker_bytes;
    bool                              flat_output;
};

void Forward(const Plan &            plan,
             const void *            x,
             void *                  weights,
             const void *            offsets,
             float *                 bias,
             void *                  output,
             int64_t                 worker,
             int64_t                 workers,
             spert::SharedBufferView shared,
             void *                  workspace);
}  // namespace mlir::speir::speoperator::deform_conv2d
