// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
class OperatorManager {
  public:
    using Creator = std::unique_ptr<OperatorItem> (*)(void *, IRHandleType);
    static bool                          Register(const std::string &, Creator);
    static bool                          Has(const std::string &);
    static std::unique_ptr<OperatorItem> CreateOperator(void *, IRHandleType);
};
}  // namespace spacemit::operator_impl
