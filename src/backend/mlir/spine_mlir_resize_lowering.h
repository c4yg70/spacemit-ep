// SPDX-License-Identifier: MIT
#pragma once

namespace spacemit::framework {
class SpineNode;
}

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

class SpineMlirResizeLowering {
  public:
    static bool Apply(class SpineMlirLoweringContext & context, SpineNode * node);
};
}  // namespace spacemit::backend
