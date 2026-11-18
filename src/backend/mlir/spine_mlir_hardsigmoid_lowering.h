// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/mlir/spine_mlir_lowering_context.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

class SpineMlirHardSigmoidLowering {
  public:
    static bool Apply(SpineMlirLoweringContext & context, SpineNode * node);
};

}  // namespace spacemit::backend
