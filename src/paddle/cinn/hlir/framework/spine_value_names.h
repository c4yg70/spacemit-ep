// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>
#include <unordered_map>

#include "paddle/cinn/hlir/framework/spine_bufferization.h"
#include "paddle/pir/include/core/program.h"
#include "paddle/pir/include/core/value.h"

namespace cinn::hlir::framework {

/// Resolve a value through a chain of `pd_op.extract_tensor` views to the
/// ultimate DDR source. The view ops stay in the dataflow (a compute op's
/// operand is the extract result); lowering skips past them and reads the
/// source, while the extract's offsets()/sizes() are the boundary slice
/// (identity today, consumed by memplan). Does NOT resolve through a zero-copy
/// view op or view alias — that would change the tensor's rank and corrupt the
/// shape GetTensor builds.
::pir::Value ResolveTensorViewSource(::pir::Value value);

/// A read-only, program-wide value→name table, built once (serially) BEFORE the
/// Stage-4 lowering fan-out. It supplies the two properties the region composer
/// needs — it merges per-group function arguments and temp buffers BY NAME:
///
///   * one name per value across every group, so a value produced by one group
///     and consumed by a later one stitches into a single argument, and
///   * distinct storage never shares a name, or two unrelated tensors would
///     silently merge into one argument / one scratch buffer.
///
/// The ORDER in which names are assigned is irrelevant and the TEXT of a name is
/// not part of the compile result: only consistency and uniqueness are
/// load-bearing. That is what makes a single program-order walk sufficient and
/// lets the lowering run concurrently (a per-group namer would restart its
/// counter in every group and hand two distinct values the same name).
class SpineValueNames {
  public:
    /// Walk the program and every value a lowering may name, resolving each one:
    ///   buffers.Contains(v)                          -> buffers.Tensor(v)->name
    ///   buffers.Contains(ResolveTensorViewSource(v)) -> that view's name
    ///   otherwise                                    -> a fresh unique name
    SpineValueNames(const SpineBufferizationResult & buffers, const ::pir::Program & program);

    /// Fails loud on a miss: only values this walk covered may be named, so an
    /// uncovered naming site (a new `ValueName` consumer) cannot silently
    /// produce a duplicate argument.
    const std::string & Name(::pir::Value value) const;

  private:
    std::unordered_map<::pir::Value, std::string> names_;
};

}  // namespace cinn::hlir::framework
