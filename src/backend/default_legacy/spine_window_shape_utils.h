// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

using ::spacemit::operators::OnnxTensorData;

using ::spacemit::core::SpineDims;

SpineDims ReadInt64ShapeTensor(OnnxTensorData * tensor, const std::string & name);

SpineDims MaterializeWindowShape(const SpineDims & input_shape, const SpineDims & requested_shape);

SpineDims ComputeWindowTransposedShape(const SpineDims & input_shape, const std::string & op_name);

void ValidateRequestedWindowShapeCompatible(const SpineDims &   actual_shape,
                                            const SpineDims &   requested_shape,
                                            const std::string & shape_name);

}  // namespace spacemit::operators
