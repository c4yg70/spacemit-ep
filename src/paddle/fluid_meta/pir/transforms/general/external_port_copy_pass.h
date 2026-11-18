// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Caller-port adaptation for the atomic view ops: every pd_op.concat operand
// and every pd_op.split result bound to a graph input or a graph output gets its
// own internally-owned storage through an explicit pd_op.copy, inserted on that
// edge only.
//
// Bufferization folds an atomic view op (concat / split) onto the buffers it
// reads and writes, but a caller port cannot be re-laid-out: the input buffer
// belongs to the caller, and an output port must receive the value at its bound
// address. Bufferization therefore materializes such an edge as a copy action
// INSIDE the atomic group — and an atomic group runs untiled on a single worker,
// so the whole section moves serially while the other workers idle. An explicit
// pd_op.copy is an ordinary tileable op: the same bytes move, but as a normal
// group, and the view op becomes a pure alias (an empty tile body, no completion
// barrier, no profiling bracket).
//
// Only the direct graph-input / graph-output edge is adapted. A view op reached
// through another view op (e.g. `input -> split -> section` feeding a concat)
// keeps its bufferization decision, which is already correct.

#pragma once

#include <memory>
#include <vector>

#include "paddle/pir/include/core/value.h"
#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

/// Materializes caller-port edges of pd_op.concat / pd_op.split with pd_op.copy.
/// `inputs` are the graph input values; graph outputs travel through the
/// standard `kGraphOutputsAttr` attachment, which the pass updates in place when
/// it re-points an output handle at a materializing copy.
class ExternalPortCopyPass : public ::pir::Pass {
  public:
    explicit ExternalPortCopyPass(std::vector<::pir::Value> inputs = {});

  protected:
    void Run(::pir::Operation * op) override;

  private:
    std::vector<::pir::Value> inputs_;
};

std::unique_ptr<::pir::Pass> CreateExternalPortCopyPass(std::vector<::pir::Value> inputs = {});

}  // namespace pir
