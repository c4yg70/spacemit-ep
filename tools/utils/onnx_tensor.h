// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "tensor.h"
#include <onnxruntime_cxx_api.h>

namespace spacemit::testing {
std::string OnnxDtype(ONNXTensorElementDataType type);
Ort::Value  MakeOnnxTensor(const Tensor & tensor);
Tensor      CopyOnnxTensor(const Ort::Value & value);
}  // namespace spacemit::testing
