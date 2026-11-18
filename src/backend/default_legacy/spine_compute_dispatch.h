// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include <math.h>

namespace spacemit::operators {
struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
}  // namespace spacemit::operators

namespace spacemit::operators {
struct SpineOperatorPackedTensor;
}  // namespace spacemit::operators

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

class SpineOperator;

constexpr int64_t PACKED_LAYOUT_RANK = 4;
constexpr int64_t PACKED_LAYOUT_M    = 8;
constexpr int64_t PACKED_LAYOUT_N    = 8;

struct SpineComputeDispatch {
    explicit SpineComputeDispatch(SpineDefaultLegacyGraphExecutor & executor);
    virtual ~SpineComputeDispatch() = default;

    virtual void operator()(SpineComputeContext *       context,
                            SpineOperatorPackedTensor * input_tensors,
                            int64_t                     input_tensor_size,
                            SpineOperatorPackedTensor * output_tensors,
                            int64_t                     output_tensor_size,
                            void *                      prologue_args,
                            void *                      epilogue_args) {};

    virtual void Dispatch(SpineDefaultLegacyGraphExecutor &, SpineOperator *) {};

    virtual void ReDispatch(SpineDefaultLegacyGraphExecutor &, SpineOperator *) {};

    virtual bool Support(SpineDefaultLegacyGraphExecutor &, SpineOperator *) { return true; }

    virtual bool SpecialLayout(SpineDefaultLegacyGraphExecutor &, SpineOperator *) { return false; }

    virtual void ReCompileLayout(SpineDefaultLegacyGraphExecutor &, SpineOperator *) {};

    virtual void ReCompileLayoutPost(SpineDefaultLegacyGraphExecutor &, SpineOperator *) {};

    const uint64_t GetThreadMask() { return thread_mask; }

    int64_t GetThreadNum(SpineDefaultLegacyGraphExecutor &);

    std::array<int64_t, 3> kernel_tile;

    int64_t  mb{ 0 };
    int64_t  nb{ 0 };
    int64_t  kb{ 0 };
    int64_t  vlen{ 0 };
    uint64_t thread_mask{ 0xFFFFFFFFFFFFFFFF };
};

}  // namespace spacemit::operators
