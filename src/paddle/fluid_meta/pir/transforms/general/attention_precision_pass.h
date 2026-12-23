// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/pir/include/pass/pass.h"

namespace pir {
// Lower precision inside closed quantized Attention boundaries, and optionally
// cast FP32 Attention/SwinAttention operations to FP16 when requested by
// dense accuracy policy (SPACEMIT_EP_DENSE_ACCURACY_LEVEL=1).
class AttentionPrecisionPass : public ::pir::Pass {
 public:
    explicit AttentionPrecisionPass(bool cast_fp32_to_fp16 = false, bool move_casts = false);
    void Run(::pir::Operation * op) override;

 private:
    bool cast_fp32_to_fp16_{false};
    bool move_casts_{false};
};
std::unique_ptr<::pir::Pass> CreateAttentionPrecisionPass(bool cast_fp32_to_fp16 = false, bool move_casts = false);
}  // namespace pir
