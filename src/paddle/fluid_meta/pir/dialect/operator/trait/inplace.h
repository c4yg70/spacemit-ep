// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Adapted from upstream .../operator/trait/inplace.h.

#pragma once

#include "paddle/pir/include/core/op_base.h"

namespace paddle {
namespace dialect {

class InplaceTrait : public pir::OpTraitBase<InplaceTrait> {
  public:
    explicit InplaceTrait(const pir::Operation * op) : pir::OpTraitBase<InplaceTrait>(op) {}
};

}  // namespace dialect
}  // namespace paddle

IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::InplaceTrait)
