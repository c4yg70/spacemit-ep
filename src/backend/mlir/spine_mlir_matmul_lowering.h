// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

namespace spacemit::framework {
class SpineNode;
}  // namespace spacemit::framework

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

class SpineMlirLoweringContext;

class SpineMlirMatMulLowering {
  public:
    static bool Apply(SpineMlirLoweringContext & context, SpineNode * node);

    // Accepts an optional third input and folds it into the contraction
    // accumulator. This entry point is used by fused BatchGemm only.
    static bool ApplyWithBias(SpineMlirLoweringContext & context, SpineNode * node);
};

}  // namespace spacemit::backend
