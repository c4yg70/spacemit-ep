// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "paddle/cinn/common/type.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/axis_role_analysis.h"
#include "paddle/cinn/hlir/framework/spine_bufferization.h"
#include "paddle/pir/include/core/operation.h"

namespace cinn::hlir::framework {

// Checked non-negative arithmetic helpers; negative operands or int64 overflow
// throw InvalidArgument via PADDLE_ENFORCE.
int64_t CheckedAddBytes(int64_t a, int64_t b);
int64_t CheckedMulBytes(int64_t a, int64_t b);
int64_t CheckedAddCount(int64_t a, int64_t b);
int64_t ViewElementCount(const std::vector<int64_t> & shape);
std::vector<int64_t> DenseElementStrides(const std::vector<int64_t> & shape);
// Matches contiguous chunks from the innermost axis without crossing any gap;
// returns std::nullopt when the requested shape cannot alias source storage.
std::optional<std::vector<int64_t>> ReshapeViewStrides(const SpineBufferView & source,
                                                       const std::vector<int64_t> & shape);
bool SameBufferViewLayout(const SpineBufferView & a, const SpineBufferView & b);
// Symmetric proof over both views' positive row periods in bytes, covering
// single-row vs multi-row and cross-rank strided sections.
bool BufferViewsDisjoint(const SpineBufferView & a, const SpineBufferView & b);
bool IsStorageViewOp(const ::pir::Operation & op);

// Borrowed inputs for RunSpineZeroCopyAnalysis. All referenced objects must
// outlive the call, and `result` must not be moved or reallocated while
// analysis is running.
struct SpineZeroCopyContext {
    SpineBufferizationResult &                                               result;
    const cinn::dialect::ir::AxisRoleMap &                                   roles;
    const std::unordered_map<SpineBufferViewId, const ::pir::Operation *> &  producers;
    const std::vector<::pir::Value> &                                        outputs;
    const std::vector<std::pair<::pir::Value, SpineBufferViewId>> &          extra_outputs;
    bool                                                                     allow_concat_write_through{ true };
    bool                                                                     allow_segmented_reads{ true };
};

// Resolves forward view aliases, section-family redirections, copy-driven
// destination constraints, single-consumer slice-copy forwarding, and
// read-side segmented tile-copy composition, while validating consumer/producer
// layouts and disjointness on protected buffers.
void RunSpineZeroCopyAnalysis(SpineZeroCopyContext & context);

}  // namespace cinn::hlir::framework
