// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <memory>

#include "paddle/pir/include/pass/pass.h"

namespace pir {

struct SharedWeightBatchMergeOptions {
    // Minimum unique shared weight bytes across a matched isomorphic region to
    // amortize boundary view/copy and dispatch overhead. Must be >= 0.
    int64_t min_shared_weight_bytes = 32 * 1024;
    // Minimum ratio of unique shared weight bytes to total boundary copy bytes
    // (entry axis-0 Concats plus escaping Splits/Slices). Must be finite and >= 0.0.
    double min_weight_to_boundary_ratio = 1.0;
    // Upper bound on any single merged activation tensor (bytes) to avoid
    // excessive peak memory/arena growth on large feature maps. Must be > 0.
    int64_t max_merged_tensor_bytes = 64 * 1024 * 1024;
};

// Merge connected isomorphic dual branches that share constant weights (such as
// Siamese encoders) along batch axis 0: 2 x [B, ...] -> 1 x [2B, ...].
// Boundary axis-0 Concats and Splits/Slices are emitted around the merged
// region; adjacent inverse views are cleaned up by ConcatSliceEliminationPass.
// When `merged_regions_out` is non-null, it receives the number of merged
// regions rewritten during Run().
std::unique_ptr<Pass> CreateSharedWeightBatchMergePass(SharedWeightBatchMergeOptions options            = {},
                                                       int64_t *                     merged_regions_out = nullptr);

}  // namespace pir
