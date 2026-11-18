// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
class YoloDecodeFusionPass : public ::pir::Pass {
 public:
    YoloDecodeFusionPass();
 protected:
    void Run(::pir::Operation * op) override;
};
std::unique_ptr<::pir::Pass> CreateYoloDecodeFusionPass();
}  // namespace pir
