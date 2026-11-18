// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Minimal tensor metadata: shape + dtype + layout.

#pragma once

#include "paddle/common/ddim.h"
#include "paddle/common/layout.h"
#include "paddle/phi_meta/common/data_type.h"

namespace phi {

struct TensorMeta {
    common::DDim dims;
    DataType      dtype = DataType::UNDEFINED;
    DataLayout    layout = DataLayout::NCHW;

    TensorMeta() = default;

    TensorMeta(const common::DDim & d,
               DataType             t,
               DataLayout           l = DataLayout::NCHW)
        : dims(d), dtype(t), layout(l) {}

    int64_t numel() const { return common::product(dims); }
};

}  // namespace phi
