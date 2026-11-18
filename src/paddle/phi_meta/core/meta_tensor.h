// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Shape/dtype-only tensor view used as the infermeta function input.

#pragma once

#include "paddle/phi_meta/core/tensor_meta.h"

namespace phi {

class MetaTensor {
  public:
    MetaTensor() = default;

    explicit MetaTensor(const TensorMeta & meta) : meta_(meta) {}

    const common::DDim & dims() const { return meta_.dims; }
    DataType            dtype() const { return meta_.dtype; }
    DataLayout          layout() const { return meta_.layout; }
    int64_t             numel() const { return meta_.numel(); }

    void set_dims(const common::DDim & d) { meta_.dims = d; }
    void set_dtype(DataType t) { meta_.dtype = t; }
    void set_layout(DataLayout l) { meta_.layout = l; }

  private:
    TensorMeta meta_;
};

}  // namespace phi
