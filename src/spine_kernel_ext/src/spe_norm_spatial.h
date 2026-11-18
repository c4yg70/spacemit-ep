// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "spe_kernel_ext.h"
#include "spe_norm_policy.h"
#include <cstddef>

namespace mlir::speir::spekernel_ext::norm_detail {
struct SpatialArgs {
    NormView     input, output;  // Row is the spatial coordinate, channel is C.
    const void * gamma;
    const void * beta;
    int64_t      spatial, channels, groups;
    float        epsilon;
    float *      workspace;
};

template <typename T> inline bool ValidateSpatial(const SpatialArgs & args) {
    if (args.spatial <= 0 || args.channels <= 0) {
        return false;
    }
    if (args.groups <= 0 || args.channels % args.groups || !std::isfinite(args.epsilon) || args.epsilon < 0 ||
        !args.gamma || !args.workspace || reinterpret_cast<uintptr_t>(args.workspace) % alignof(float)) {
        throw std::invalid_argument("Invalid spatial normalization geometry or workspace");
    }
    (void) SpatialNormWorkspaceElements(args.channels);
    if (args.spatial > INT64_MAX / (args.channels / args.groups)) {
        throw std::overflow_error("Spatial normalization reduction size overflows");
    }
    for (const auto & view : { args.input, args.output }) {
        if (!view.data || view.offset < 0 || view.offset % sizeof(T) || view.row_stride <= 0 ||
            view.channel_stride <= 0 || view.row_stride % sizeof(T) || view.channel_stride % sizeof(T) ||
            reinterpret_cast<uintptr_t>(view.data) % alignof(T)) {
            throw std::invalid_argument("Invalid spatial normalization byte view");
        }
        int64_t remaining = PTRDIFF_MAX - int64_t(sizeof(T));
        if (view.offset > remaining) {
            throw std::overflow_error("Spatial normalization view overflows");
        }
        remaining -= view.offset;
        if (args.spatial - 1 > remaining / view.row_stride) {
            throw std::overflow_error("Spatial normalization spatial pitch overflows");
        }
        remaining -= (args.spatial - 1) * view.row_stride;
        if (args.channels - 1 > remaining / view.channel_stride) {
            throw std::overflow_error("Spatial normalization channel pitch overflows");
        }
    }
    return true;
}
}  // namespace mlir::speir::spekernel_ext::norm_detail
