// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default_legacy/impl/spine_compute_cast_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

void SpineCastImpl::operator()(SpineComputeContext *       context,
                               SpineOperatorPackedTensor * input_tensors,
                               int64_t                     input_tensor_size,
                               SpineOperatorPackedTensor * output_tensors,
                               int64_t                     output_tensor_size,
                               void *                      prologue_args,
                               void *                      epilogue_args) {
    auto ith = context->tid;
    auto nth = context->tnum;

    auto * input_ptr  = input_tensors[0].tensor->GetBufferRaw();
    auto * output_ptr = output_tensors[0].tensor->GetBufferRaw();

    auto numel_per_thread = ::spacemit::utils::ceil_divide(numel, nth);
    for (int64_t i = ith * numel_per_thread; i < numel; i += nth * numel_per_thread) {
        auto cur_numel = std::min(numel_per_thread, numel - i);
        kernel_function(input_ptr, i * input_byte_size, input_byte_size, output_ptr, i * output_byte_size,
                        output_byte_size, cur_numel);
    }
}

void SpineCastImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto & in_tensor_pkg  = operator_impl->GetInputTensor(0);
    auto & out_tensor_pkg = operator_impl->GetOutputTensor(0);

    auto input_type  = in_tensor_pkg.tensor->tensor_info.dtype;
    auto output_type = out_tensor_pkg.tensor->tensor_info.dtype;

    input_byte_size  = ::spacemit::core::DTypeBytes(input_type);
    output_byte_size = ::spacemit::core::DTypeBytes(output_type);

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    switch (core::DTypeKey(input_type)) {
        case core::DTypeKey(core::dtype::kFloat32):
            if (output_type == core::dtype::kFloat16) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(float), typeid(_spe_fp16_));
            } else if (output_type == core::dtype::kInt32) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(float), typeid(int32_t));
            } else if (output_type == core::dtype::kInt64) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(float), typeid(int64_t));
            }
            break;
        case core::DTypeKey(core::dtype::kFloat16):
            if (output_type == core::dtype::kFloat32) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(_spe_fp16_), typeid(float));
            } else if (output_type == core::dtype::kInt32) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(_spe_fp16_), typeid(int32_t));
            } else if (output_type == core::dtype::kInt64) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(_spe_fp16_), typeid(int64_t));
            }
            break;
        case core::DTypeKey(core::dtype::kUInt8):
            if (output_type == core::dtype::kFloat32) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(uint8_t), typeid(float));
            } else if (output_type == core::dtype::kFloat16) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(uint8_t), typeid(_spe_fp16_));
            } else if (output_type == core::dtype::kInt32) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(uint8_t), typeid(int32_t));
            } else if (output_type == core::dtype::kInt64) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(uint8_t), typeid(int64_t));
            }
            break;
        case core::DTypeKey(core::dtype::kInt32):
            if (output_type == core::dtype::kFloat32) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(int32_t), typeid(float));
            } else if (output_type == core::dtype::kFloat16) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(int32_t), typeid(_spe_fp16_));
            } else if (output_type == core::dtype::kInt64) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(int32_t), typeid(int64_t));
            } else if (output_type == core::dtype::kUInt8) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(int32_t), typeid(uint8_t));
            }
            break;
        case core::DTypeKey(core::dtype::kInt64):
            if (output_type == core::dtype::kFloat32) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(int64_t), typeid(float));
            } else if (output_type == core::dtype::kFloat16) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(int64_t), typeid(_spe_fp16_));
            } else if (output_type == core::dtype::kInt32) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(int64_t), typeid(int32_t));
            } else if (output_type == core::dtype::kUInt8) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_cast_function(core_info_u64, typeid(int64_t), typeid(uint8_t));
            }
            break;
        default:
            break;
    }

    SPINE_EXPECT(kernel_function, "can not find kernel function for cast, in: {}, out: {}",
                 ::spacemit::core::DTypeName(input_type), ::spacemit::core::DTypeName(output_type));
}

void SpineCastImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto & output_dims = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;
    numel              = ::spacemit::core::ShapeSize(output_dims);
}

bool SpineCastImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    return true;
}

}  // namespace spacemit::operators
