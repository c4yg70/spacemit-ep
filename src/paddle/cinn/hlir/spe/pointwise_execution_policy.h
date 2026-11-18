// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/cinn/hlir/spe/pointwise_call.h"
#include <optional>

namespace cinn::hlir::spe {
struct PointwiseExecutionCost {
    // K3 A100 calibration, microseconds. See doc/tile_compiler/bufferization.md.
    double  call_us{ 0.0631754674 };
    double  vector_us{ 0.1229017284 };
    double  copy_row_us{ 0.0067918451 };
    double  ddr_kib_worker_us{ 0.0045694669 };
    double  stream_kib_worker_us{ 0.0007834497 };
    double  max_cost_fraction{ 0.6 };
    int64_t stream_window_bytes{ 4096 };
};

struct PointwiseExecutionProfile {
    PointwiseExecutionCost cost;
    int64_t                vector_elements;
    int64_t                max_workers;
};

// A profile certifies both flattening semantics and measured performance for
// an actual implementation. RVV namespace alone is not such a certificate.
std::optional<PointwiseExecutionProfile> ResolvePointwiseExecutionProfile(
    const Binary2DCall &                  call,
    const framework::TargetCapabilities & capabilities);
}  // namespace cinn::hlir::spe
