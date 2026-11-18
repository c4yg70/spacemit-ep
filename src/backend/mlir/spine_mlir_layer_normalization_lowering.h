// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

namespace spacemit::framework {
class SpineNode;
}  // namespace spacemit::framework

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

class SpineMlirLoweringContext;

class SpineMlirLayerNormalizationLowering {
  public:
    static bool Apply(SpineMlirLoweringContext & context, SpineNode * node);
};

}  // namespace spacemit::backend
