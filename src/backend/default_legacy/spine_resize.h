// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

enum ResizeCoordinateTransformationMode {
    HALF_PIXEL           = 0,
    ASYMMETRIC           = 1,
    PYTORCH_HALF_PIXEL   = 2,
    TF_HALF_PIXEL_FOR_NN = 3,
    ALIGN_CORNERS        = 4,
    TF_CROP_AND_RESIZE   = 5,
    HALF_PIXEL_SYMMETRIC = 6,
};

enum ResizeMode {
    NN     = 0,  // nearest neighbor
    LINEAR = 1,  // linear interpolation
    CUBIC  = 2,  // cubic interpolation
};

enum ResizeNearestMode {
    SIMPLE             = 0,  // For resize op 10
    ROUND_PREFER_FLOOR = 1,
    ROUND_PREFER_CEIL  = 2,
    FLOOR              = 3,
    CEIL               = 4,
};

enum class AspectRatioPolicy {
    STRETCH,
    NOT_LARGER,
    NOT_SMALLER,
};

class SpineResizeOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineResizeOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                         SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    ResizeMode GetMode() { return mode_; }

    ResizeNearestMode GetNearestMode() { return nearest_mode_; }

    ResizeCoordinateTransformationMode GetCoordinateTransformationMode() { return coordinate_transform_mode_; }

  protected:
    float                              cubic_coeff_a_{ -0.75f };
    ResizeCoordinateTransformationMode coordinate_transform_mode_{ HALF_PIXEL };
    ResizeNearestMode                  nearest_mode_{ ROUND_PREFER_FLOOR };
    ResizeMode                         mode_{ LINEAR };
};

}  // namespace spacemit::operators
