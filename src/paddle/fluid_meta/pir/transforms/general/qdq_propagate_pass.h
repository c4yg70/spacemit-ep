// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>
#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
// Move explicit Q/DQ boundaries through encoding-preserving operations before
// fusion binds compute precision. Unsupported schemas remain explicit.
class QdqPropagatePass : public Pass {
 public:
    explicit QdqPropagatePass(bool default_consumer = false);
 protected:
    void Run(Operation * op) override;
 private:
    bool default_consumer_;
};
std::unique_ptr<Pass> CreateQdqPropagatePass(bool default_consumer = false);
}  // namespace pir
