// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "paddle/pir/include/pass/pass.h"
namespace pir {
std::unique_ptr<Pass> CreateMatmulTransposeFoldPass();
std::unique_ptr<Pass> CreateMatmulViewFoldPass();
std::unique_ptr<Pass> CreateMatmulSplitBiasPass();
std::unique_ptr<Pass> CreateMatmulBiasFusionPass();
}  // namespace pir
