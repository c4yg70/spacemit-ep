// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/operator_manager.h"

namespace spacemit::operator_impl {
std::unique_ptr<ComputeDispatch> SelectUnaryDispatch(const DispatchInputs &);
std::unique_ptr<ComputeDispatch> SelectBinaryDispatch(const DispatchInputs &);
std::unique_ptr<ComputeDispatch> SelectAssignValueDispatch(const DispatchInputs &);
}  // namespace spacemit::operator_impl
