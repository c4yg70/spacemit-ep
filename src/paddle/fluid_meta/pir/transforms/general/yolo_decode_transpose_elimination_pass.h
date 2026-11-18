// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

/// Removes the layout transposes that precede a `pd_op.yolo_decode`.
///
/// The EP runs in NHWC, so every detector branch restores NCHW with a
/// `transpose[0,3,1,2]` before the reshape that flattens the spatial axes into
/// the decoder's position axis. That transpose is a full-tensor data movement
/// (its own atomic group and barrier) whose only purpose is to feed the
/// decoder's channel-major raw. This pass keeps the branch in place and changes
/// the decoder instead: the branch is reshaped straight to `[N, F, C]`, the
/// concat that joins the branches moves to the position axis, and the decoder
/// reads `data_format: "NWC"`.
///
/// The rewrite is a contract change, not an approximation: transpose followed
/// by a reshape that only merges the last two axes reinterprets the same bytes,
/// so dropping it moves no data. Every consumer of the raw is retargeted in the
/// same rewrite (the reshape shape, the concat axis, the decoder attributes);
/// anything that does not match the whole chain exactly is left untouched.
class YoloDecodeTransposeEliminationPass : public ::pir::Pass {
  public:
    YoloDecodeTransposeEliminationPass();

  protected:
    void Run(::pir::Operation * op) override;
};

std::unique_ptr<::pir::Pass> CreateYoloDecodeTransposeEliminationPass();

}  // namespace pir
