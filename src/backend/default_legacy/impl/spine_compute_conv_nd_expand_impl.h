// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once
#include "backend/default_legacy/impl/spine_compute_conv_nd_impl.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;

struct SpineConvNDExpandDispatchMMT4D : SpineConvNDDispatchMMT4D {
    using SpineConvNDDispatchMMT4D::SpineConvNDDispatchMMT4D;

    std::array<int64_t, 3>                                  expand_kernel_shape;
    mlir::speir::spekernel::spe_im2col_pack_2d_function_def im2col_pack_function;

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
};
}  // namespace spacemit::operators
