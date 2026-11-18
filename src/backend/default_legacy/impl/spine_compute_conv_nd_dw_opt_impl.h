// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include "backend/default_legacy/impl/spine_compute_conv_nd_impl.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

struct SpineConvNDDispatchDWOptConv : SpineConvNDDispatchBase {
    using dwconv_packa_function_def = std::function<void(void *  in,
                                                         int64_t in_stride_0,
                                                         int64_t in_stride_1,
                                                         int64_t h,
                                                         int64_t w,
                                                         int64_t c_remain,
                                                         int64_t cb,
                                                         int64_t pl,
                                                         int64_t pr,
                                                         int64_t pt,
                                                         int64_t pd,
                                                         float   pad,
                                                         void *  out)>;

    dwconv_packa_function_def                            dwconv_packa_function;
    mlir::speir::spekernel::spe_dwconv2d_nc_function_def dwconv_opt_kernel_function;

    void InitDenseEpilogue(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                           SpineOperator *                   operator_impl,
                           int64_t                           group) override;

    void SetDenseEpilogue(SpineComputeContext *       context,
                          SpineOperatorPackedTensor & feature_tensor_pkg,
                          SpineOperatorPackedTensor & weight_tensor_pkg,
                          SpineOperatorPackedTensor & output_tensor_pkg,
                          SpineOperatorPackedTensor * bias_tensor_pkg,
                          SpineOperatorPackedTensor * binary_tensor_pkg,
                          void *                      weight_src_data,
                          int64_t                     group,
                          void *                      epilogue_raw) override;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) final;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

  private:
    using SpineConvNDDispatchBase::SpineConvNDDispatchBase;

    int64_t c_tile    = 1;
    int64_t h_tile    = 1;
    int64_t w_tile    = 1;
    int64_t pad_value = 0;
    bool    packed_acc_to_tcm{ false };
    int64_t packed_acc_offset{ 0 };
    int64_t acc_buffer_size = 0;
};

}  // namespace spacemit::operators
