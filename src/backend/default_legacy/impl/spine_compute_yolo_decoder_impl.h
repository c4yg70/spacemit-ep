// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

struct SpineYoloDecoderImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    mlir::speir::spekernel::spe_unary_function_def   sigmoid_kernel_function{ nullptr };
    mlir::speir::spekernel::spe_softmax_function_def softmax_cn_kernel_function{ nullptr };
    mlir::speir::spekernel::spe_binary_function_def  sub_vv_kernel_function{ nullptr };
    mlir::speir::spekernel::spe_binary_function_def  add_vv_kernel_function{ nullptr };
    mlir::speir::spekernel::spe_binary_function_def  mul_vv_kernel_function{ nullptr };
    mlir::speir::spekernel::spe_binary_function_def  mul_vf_kernel_function{ nullptr };
    mlir::speir::spekernel::spe_binary_function_def  vfmacc_vf_kernel_function{ nullptr };

    int64_t output_numel{ 0 };
    int64_t input_byte_size{ 0 };
    int64_t output_byte_size{ 0 };

    int64_t batch_size{ 0 };
    int64_t num_class{ 0 };
    int64_t reg_max{ 0 };
    int64_t width{ 0 };
    int64_t input_channels{ 0 };
    int64_t output_channels{ 0 };
    int64_t tile_w{ 0 };
    int64_t tcm_capacity{ 0 };
    int64_t bbox_softmax_offset{ 0 };
    int64_t decoded_offset{ 0 };
    int64_t div_offset{ 0 };
    int64_t sub2_offset{ 0 };
    int64_t softmax_cache_offset{ 0 };
    int64_t tcm_required_bytes{ 0 };

    float      half_scale{ 0.5f };
    _spe_fp16_ half_scale_fp16{ static_cast<_spe_fp16_>(0.5f) };
    int8_t *   half_scale_data{ nullptr };

    SpineDims input_shape;
    SpineDims output_shape;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) final;
};

}  // namespace spacemit::operators
