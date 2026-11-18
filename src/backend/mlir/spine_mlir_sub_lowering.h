// SPDX-License-Identifier: MIT
#pragma once

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

class SpineMlirSubLowering {
  public:
    static bool Apply(class SpineMlirLoweringContext & context, class SpineNode * node);
};
}  // namespace spacemit::backend
