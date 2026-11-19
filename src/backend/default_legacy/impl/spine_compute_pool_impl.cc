// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default_legacy/impl/spine_compute_pool_impl.h"

#include "backend/default_legacy/impl/spine_compute_window1d_impl.h"
#include "backend/default_legacy/impl/spine_compute_window2d_impl.h"
#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_pool.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

void SpineCommonPoolDispatch::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                       SpineOperator *                   operator_impl_raw) {
    auto * pool_operator   = static_cast<SpinePoolOperatorBase *>(operator_impl_raw);
    auto * epilogue_params = new mlir::speir::spekernel::spe_epilogue_params_t<float>();
    operator_impl_raw->SetKernelEpilogue(reinterpret_cast<uint8_t *>(epilogue_params));
    auto & node_type = operator_impl_raw->GetNode()->OpType();
    auto   group     = pool_operator->Group();

    auto & input_tensor_pkg  = operator_impl_raw->GetInputTensor(0);
    auto & output_tensor_pkg = operator_impl_raw->GetOutputTensor(0);

    auto output_type = output_tensor_pkg.tensor->tensor_info.dtype;
    a_byte_size      = ::spacemit::core::DTypeBytes(output_type);
    b_byte_size      = ::spacemit::core::DTypeBytes(output_type);
    c_byte_size      = ::spacemit::core::DTypeBytes(output_type);

    auto * temp_allocate_buffer = reinterpret_cast<int8_t *>(
        subgraph_executor.AllocateData(sizeof(int32_t) + sizeof(float) + a_byte_size * group));
    int32_t input_zero_point = 0;
    if (operator_impl_raw->IsStaticQuantized()) {
        epilogue_params->parameters.MMT4D.cols_sum = reinterpret_cast<int32_t *>(temp_allocate_buffer);
        epilogue_params->parameters.ReQuantAndDeQuant.scale =
            reinterpret_cast<float *>(temp_allocate_buffer + sizeof(int32_t));
        epilogue_params->parameters.ReQuantAndDeQuant.scale[0] =
            input_tensor_pkg.scale_value / output_tensor_pkg.scale_value;
        epilogue_params->parameters.ReQuantAndDeQuant.zero_point = output_tensor_pkg.zero_point_value;
    }

    input_zero_point = input_tensor_pkg.zero_point_value;
    pad_buffer       = temp_allocate_buffer + (sizeof(int32_t) + sizeof(float));

    switch (core::DTypeKey(output_type)) {
        case core::DTypeKey(core::dtype::kFloat32):
            {
                epilogue_params->parameters.MinMaxClip.f_min_value = mlir::speir::numeric_limits_min<float>();
                epilogue_params->parameters.MinMaxClip.f_max_value = mlir::speir::numeric_limits_max<float>();

                auto * pad_raw_ptr = reinterpret_cast<float *>(pad_buffer);
                auto   pad_val     = node_type == "MaxPool" ? mlir::speir::numeric_limits_min<float>() : 0.0f;
                for (int i = 0; i < group; i++) {
                    pad_raw_ptr[i] = pad_val;
                }
            }
            break;
        case core::DTypeKey(core::dtype::kFloat16):
            {
                epilogue_params->parameters.MinMaxClip.f_min_value = mlir::speir::numeric_limits_min<_spe_fp16_>();
                epilogue_params->parameters.MinMaxClip.f_max_value = mlir::speir::numeric_limits_max<_spe_fp16_>();

                auto * pad_raw_ptr = reinterpret_cast<_spe_fp16_ *>(pad_buffer);
                auto   pad_val     = node_type == "MaxPool" ? mlir::speir::numeric_limits_min<_spe_fp16_>() : 0.0f;
                for (int i = 0; i < group; i++) {
                    pad_raw_ptr[i] = static_cast<_spe_fp16_>(pad_val);
                }
            }
            break;
        case core::DTypeKey(core::dtype::kUInt8):
            {
                epilogue_params->parameters.MinMaxClip.min_value = mlir::speir::numeric_limits_min<uint8_t>();
                epilogue_params->parameters.MinMaxClip.max_value = mlir::speir::numeric_limits_max<uint8_t>();

                auto *     pad_raw_ptr = reinterpret_cast<uint8_t *>(pad_buffer);
                const auto pad_value =
                    node_type == "MaxPool" ? mlir::speir::numeric_limits_min<uint8_t>() : input_zero_point;
                for (int i = 0; i < group; i++) {
                    pad_raw_ptr[i] = pad_value;
                }
            }
            break;
        case core::DTypeKey(core::dtype::kInt8):
            {
                epilogue_params->parameters.MinMaxClip.min_value = mlir::speir::numeric_limits_min<int8_t>();
                epilogue_params->parameters.MinMaxClip.max_value = mlir::speir::numeric_limits_max<int8_t>();

                auto *     pad_raw_ptr = reinterpret_cast<int8_t *>(pad_buffer);
                // MaxPool ignores padding; encoded real zero would incorrectly
                // win a window whose valid values are all negative.
                const auto pad_value =
                    node_type == "MaxPool" ? mlir::speir::numeric_limits_min<int8_t>() : input_zero_point;
                for (int i = 0; i < group; i++) {
                    pad_raw_ptr[i] = pad_value;
                }
            }
            break;
        default:
            SPINE_THROW_EX("unsupported dtype for SpineCommonPoolDispatch, got: {}",
                           ::spacemit::core::DTypeName(output_type));
    }
}

bool SpineCommonPoolDispatch::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                      SpineOperator *                   operator_impl) {
    return true;
}

void SpineWindowPoolDispatch::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                       SpineOperator *                   operator_impl_raw) {
    SpineCommonPoolDispatch::Dispatch(subgraph_executor, operator_impl_raw);
    auto * operator_impl     = static_cast<SpinePoolOperator *>(operator_impl_raw);
    auto & input_tensor_pkg  = operator_impl_raw->GetInputTensor(0);
    auto & output_tensor_pkg = operator_impl_raw->GetOutputTensor(0);

    auto output_type = output_tensor_pkg.tensor->tensor_info.dtype;

    kb = 9;

    auto & kernel_shape = operator_impl->KernelShape();
    auto & strides      = operator_impl->Strides();
    auto & dilations    = operator_impl->Dilations();
    auto & pads         = operator_impl->Pads();
    kernel_rank         = kernel_shape.size();
    schedule_function   = kernel_rank == 1 ? ComputeWindow1DNWC<SpineWindowPoolDispatch, false> :
                                             ComputeWindow2DNHWC<SpineWindowPoolDispatch, false>;

    std::copy(kernel_shape.begin(), kernel_shape.end(), format_kernel_shape.begin());
    std::copy(strides.begin(), strides.end(), format_strides.begin());
    std::copy(dilations.begin(), dilations.end(), format_dilations.begin());
    std::copy(pads.begin(), pads.end(), format_pads.begin());

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();

    if (operator_impl->PoolAlgorithm() == SpinePoolAlgorithm::SpinePoolMaxEnum) {
        switch (core::DTypeKey(output_type)) {
            case core::DTypeKey(core::dtype::kFloat32):
                kernel_function = mlir::speir::spekernel::get_spe_maxpool_nc_function(
                    core_info_u64, typeid(float), typeid(float), kb, EPILOGUE_TYPE_MINMAXCLIP);
                break;
            case core::DTypeKey(core::dtype::kFloat16):
                kernel_function = mlir::speir::spekernel::get_spe_maxpool_nc_function(
                    core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), kb, EPILOGUE_TYPE_MINMAXCLIP);
                break;
            case core::DTypeKey(core::dtype::kUInt8):
                kernel_function = mlir::speir::spekernel::get_spe_maxpool_nc_function(
                    core_info_u64, typeid(uint8_t), typeid(uint8_t), kb, EPILOGUE_TYPE_MINMAXCLIP);
                break;
            case core::DTypeKey(core::dtype::kInt8):
                kernel_function = mlir::speir::spekernel::get_spe_maxpool_nc_function(
                    core_info_u64, typeid(int8_t), typeid(int8_t), kb, EPILOGUE_TYPE_MINMAXCLIP);
                break;
            default:
                break;
        }
    } else if (operator_impl->PoolAlgorithm() == SpinePoolAlgorithm::SpinePoolAvgEnum) {
        if (operator_impl->IsStaticQuantized()) {
            switch (core::DTypeKey(output_type)) {
                case core::DTypeKey(core::dtype::kUInt8):
                    kernel_function = mlir::speir::spekernel::get_spe_avgpool_nc_quantize_single_function(
                        core_info_u64, typeid(uint8_t), typeid(uint8_t), kb, EPILOGUE_TYPE_MINMAXCLIP);
                    break;
                case core::DTypeKey(core::dtype::kInt8):
                    kernel_function = mlir::speir::spekernel::get_spe_avgpool_nc_quantize_single_function(
                        core_info_u64, typeid(int8_t), typeid(int8_t), kb, EPILOGUE_TYPE_MINMAXCLIP);
                    break;
                default:
                    break;
            }
        } else {
            switch (core::DTypeKey(output_type)) {
                case core::DTypeKey(core::dtype::kFloat32):
                    kernel_function = mlir::speir::spekernel::get_spe_avgpool_nc_function(
                        core_info_u64, typeid(float), typeid(float), kb, EPILOGUE_TYPE_MINMAXCLIP);
                    break;
                case core::DTypeKey(core::dtype::kFloat16):
                    kernel_function = mlir::speir::spekernel::get_spe_avgpool_nc_function(
                        core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), kb, EPILOGUE_TYPE_MINMAXCLIP);
                    break;
                default:
                    break;
            }
        }
    }

    if (!kernel_function) {
        throw std::invalid_argument("cannot find kernel function");
    }
}

void SpineWindowPoolDispatch::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                         SpineOperator *                   operator_impl_raw) {
    auto * pool_operator    = static_cast<SpinePoolOperator *>(operator_impl_raw);
    auto & input_tensor_pkg = operator_impl_raw->GetInputTensor(0);
    auto * epilogue_params  = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(
        operator_impl_raw->GetKernelEpilogue());
    auto & kernel_shape = pool_operator->KernelShape();

    kernel_element_size = ::spacemit::core::ShapeSize(kernel_shape);
    if (pool_operator->IsStaticQuantized()) {
        if (epilogue_params && epilogue_params->parameters.MMT4D.cols_sum) {
            epilogue_params->parameters.MMT4D.cols_sum[0] =
                -::spacemit::utils::ceil_align(kernel_element_size, kb) * input_tensor_pkg.zero_point_value;
        }
    }
}

void SpineWindowPoolDispatch::operator()(SpineComputeContext *       context,
                                         SpineOperatorPackedTensor * input_tensors,
                                         int64_t                     input_tensor_size,
                                         SpineOperatorPackedTensor * output_tensors,
                                         int64_t                     output_tensor_size,
                                         void *                      prologue,
                                         void *                      epilogue) {
    mlir::speir::spekernel::spe_epilogue_params_t<float> threaded_epilogue_params;
    auto *                                               epilogue_args = &threaded_epilogue_params;
    if (epilogue) {
        memcpy(&threaded_epilogue_params, epilogue, sizeof(threaded_epilogue_params));
    } else {
        epilogue_args = nullptr;
    }

    SpineDims kernel_shape(kernel_rank);
    SpineDims strides(kernel_rank);
    SpineDims dilations(kernel_rank);
    SpineDims pads(kernel_rank * 2);

    for (int64_t i = 0; i < kernel_rank; i++) {
        kernel_shape[i] = format_kernel_shape[i];
        strides[i]      = format_strides[i];
        dilations[i]    = format_dilations[i];
        pads[2 * i]     = format_pads[i];
        pads[2 * i + 1] = format_pads[2 * i + 1];
    }

    auto & output_shape = output_tensors[0].tensor->tensor_info.shape;
    schedule_function(context, this, &(input_tensors[0]), nullptr, &(output_tensors[0]),
                      input_tensors[0].tensor->tensor_info.shape, input_tensors[0].tensor->tensor_info.shape,
                      output_tensors[0].tensor->tensor_info.shape, kernel_shape, strides, pads, dilations,
                      output_shape[output_shape.size() - 1], epilogue_args);
}

}  // namespace spacemit::operators
