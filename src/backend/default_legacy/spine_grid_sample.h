// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

enum class GridSampleMode {
    Bilinear = 0,
    Nearest  = 1,
};

enum class GridSamplePaddingMode {
    Zeros = 0,
};

class SpineGridSampleOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineGridSampleOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                             SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    GridSampleMode GetMode() const { return mode_; }

    GridSamplePaddingMode GetPaddingMode() const { return padding_mode_; }

    bool GetAlignCorners() const { return align_corners_; }

  private:
    GridSampleMode        mode_{ GridSampleMode::Bilinear };
    GridSamplePaddingMode padding_mode_{ GridSamplePaddingMode::Zeros };
    bool                  align_corners_{ false };
};

}  // namespace spacemit::operators
