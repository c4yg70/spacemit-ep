// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_conv_nd_dw_impl.h"

#include "backend/default_legacy/impl/spine_compute_window2d_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_dense_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

void SpineConvNDDispatchDWConv::InitDenseEpilogue(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                  SpineOperator *                   operator_impl,
                                                  int64_t                           group) {
    auto & weight_tensor_pkg = operator_impl->GetInputTensor(1);

    b_block_ptr.SetDim(0, kernel_element_size);
    b_block_ptr.SetDim(1, group);

    b_block_ptr.SetStride(1, b_byte_size);
    b_block_ptr.SetStride(0, b_block_ptr.Stride(1) * b_block_ptr.Dim(1));

    auto is_quantized = operator_impl->IsDynamicQuantized() || operator_impl->IsStaticQuantized();

    const int64_t epilogue_byte_size         = fp16_epilogue && is_quantized ? sizeof(uint16_t) : sizeof(float);
    const int64_t epilogue_item_size         = fp16_epilogue && is_quantized ? 2 : (is_quantized ? 3 : 1);
    const int64_t packed_epilogue_blk_stride = epilogue_byte_size * nb * epilogue_item_size;
    const int64_t packed_weight_size = b_block_ptr.Stride(0) * b_block_ptr.Dim(0) + group * packed_epilogue_blk_stride;

    auto * packd_buffer_alloc = reinterpret_cast<uint8_t *>(
        subgraph_executor.AllocateData(packed_weight_size, ::spacemit::core::SpineMemoryType::MMZ));

    auto * epilogue_args = new mlir::speir::spekernel::spe_epilogue_params_t<float>();
    operator_impl->SetKernelEpilogue(reinterpret_cast<uint8_t *>(epilogue_args));

    if (is_quantized) {
        epilogue_offset[0] = 0;
        epilogue_offset[1] = fp16_epilogue ? 0 : epilogue_offset[0] + group * epilogue_byte_size;
        epilogue_offset[2] = epilogue_offset[1] + group * epilogue_byte_size;
    } else {
        epilogue_offset[0] = 0;
        epilogue_offset[1] = 0;
        epilogue_offset[2] = 0;
    }
    // weight
    weight_tensor_pkg.tensor->SetPackedBufferRaw(packd_buffer_alloc, b_block_ptr.Stride(0) * b_block_ptr.Dim(0));

    auto packed_weight_tensor_info =
        OnnxTensorInfo(weight_tensor_pkg.tensor->tensor_info.data_type, { kernel_element_size, group });
    weight_tensor_pkg.tensor->SetPackedLayout(packed_weight_tensor_info);

    b_block_ptr.SetAddress(packd_buffer_alloc);

    packd_buffer_alloc += b_block_ptr.Stride(0) * b_block_ptr.Dim(0);

    epilogue_buffer      = packd_buffer_alloc;
    epilogue_buffer_size = packed_epilogue_blk_stride * group;
    // col sum
    epilogue_args->parameters.MMT4D.cols_sum =
        fp16_epilogue ? nullptr : reinterpret_cast<int32_t *>((intptr_t) epilogue_buffer + epilogue_offset[0]);
    epilogue_args->parameters.MMT4D.cols_sum_stride_0 = epilogue_byte_size;
    epilogue_args->parameters.MMT4D.cols_sum_stride_1 = epilogue_byte_size;
    // scale
    epilogue_args->parameters.ReQuantAndDeQuant.scale =
        reinterpret_cast<float *>((intptr_t) epilogue_buffer + epilogue_offset[1]);
    epilogue_args->parameters.ReQuantAndDeQuant.scale_stride_0 = epilogue_byte_size;
    epilogue_args->parameters.ReQuantAndDeQuant.scale_stride_1 = epilogue_byte_size;
    // bias
    epilogue_args->parameters.AddBias.bias = reinterpret_cast<float *>((intptr_t) epilogue_buffer + epilogue_offset[2]);
    epilogue_args->parameters.AddBias.bias_stride_0 = epilogue_byte_size;
    epilogue_args->parameters.AddBias.bias_stride_1 = epilogue_byte_size;
}

void SpineConvNDDispatchDWConv::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                         SpineOperator *                   operator_impl_raw) {
    SpineDenseDispatch::Dispatch(subgraph_executor, operator_impl_raw);
    SpineConvNDDispatchBase::SetConvNDParams(subgraph_executor, operator_impl_raw);

    auto * operator_impl        = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & feature_tensor_pkg   = operator_impl->GetInputTensor(0);
    auto & weight_tensor_pkg    = operator_impl->GetInputTensor(1);
    auto & output_tensor_pkg    = operator_impl->GetOutputTensor(0);
    auto * packed_weight_tensor = weight_tensor_pkg.tensor;

    auto feature_type = feature_tensor_pkg.tensor->tensor_info.data_type;
    auto weight_type  = weight_tensor_pkg.tensor->tensor_info.data_type;

    InitDenseQuantParameters(subgraph_executor, operator_impl, group, false);

    kb = kernel_element_size;
    mb = 1;
    nb = 1;

    if (kernel_rank < 2) {
        format_kernel_shape[1] = format_kernel_shape[0];
        format_kernel_shape[0] = 1;

        format_strides[1] = format_strides[0];
        format_strides[0] = 1;

        format_dilations[1] = format_dilations[0];
        format_dilations[0] = 1;

        format_pads[3] = format_pads[1];
        format_pads[2] = 0;
        format_pads[1] = format_pads[0];
        format_pads[0] = 0;
    }

    SpineConvNDDispatchDWConv::InitDenseEpilogue(subgraph_executor, operator_impl, group);
    auto * epilogue_args =
        reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(operator_impl->GetKernelEpilogue());
    SetActivationEpilogue(subgraph_executor, operator_impl_raw, epilogue_args);
    SetPadBuffer(feature_tensor_pkg);
    auto * bias_tensor_pkg   = operator_impl->InputTensorCount() > 2 ? &(operator_impl->GetInputTensor(2)) : nullptr;
    auto * binary_tensor_pkg = operator_impl->InputTensorCount() > 3 ? &(operator_impl->GetInputTensor(3)) : nullptr;
    SetDenseEpilogue(nullptr, feature_tensor_pkg, weight_tensor_pkg, output_tensor_pkg, bias_tensor_pkg,
                     binary_tensor_pkg, nullptr, group, epilogue_args);

    auto * weight_src_data = reinterpret_cast<int8_t *>(weight_tensor_pkg.tensor->GetBufferRaw());
    switch (weight_type) {
        case SpineDType::kInt8:
            SpineReorderConvFilter<int8_t>(weight_src_data, (int8_t *) (packed_weight_tensor->GetPackedBufferRaw()), 1,
                                           group, kernel_element_size);
            break;
        case SpineDType::kFloat32:
            SpineReorderConvFilter<float>((const float *) weight_src_data,
                                          (float *) (packed_weight_tensor->GetPackedBufferRaw()), 1, group,
                                          kernel_element_size);
            break;
        case SpineDType::kFloat16:
            SpineReorderConvFilter<_spe_fp16_>((const _spe_fp16_ *) weight_src_data,
                                               (_spe_fp16_ *) (packed_weight_tensor->GetPackedBufferRaw()), 1, group,
                                               kernel_element_size);
            break;
        default:
            break;
    }

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    if ((operator_impl->IsStaticQuantized() || operator_impl->IsDynamicQuantized())) {
        if (weight_type == SpineDType::kInt8) {
            size_t epilogue_type = (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);
            if (operator_impl->IsDynamicQuantized()) {
                if (fp16_epilogue) {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_DEQUANT) |
                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_ADD_BIAS);
                } else {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::DEQUANT) |
                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS);
                }
                dwconv_kernel_function = mlir::speir::spekernel::get_spe_dwconv_nc_quantize_channel_function(
                    core_info_u64, typeid(int8_t), typeid(float), kb, epilogue_type);
            } else if (operator_impl->IsStaticQuantized()) {
                if (fp16_epilogue) {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_REQUANT) |
                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_ADD_BIAS);
                } else {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::REQUANT) |
                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS);
                }
                dwconv_kernel_function = mlir::speir::spekernel::get_spe_dwconv_nc_quantize_channel_function(
                    core_info_u64, typeid(int8_t), typeid(int8_t), kb, epilogue_type);
            }
        } else {
            SPINE_THROW_EX("feature dtype {0} not implemented for quantize.",
                           ::spacemit::core::SpineDTypeToString(feature_type));
        }
    } else if (feature_type == SpineDType::kFloat16 && weight_type == SpineDType::kFloat16) {
        size_t epilogue_type   = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
        dwconv_kernel_function = mlir::speir::spekernel::get_spe_dwconv_nc_function(
            core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), kb, epilogue_type);
    } else if (feature_type == SpineDType::kFloat32 && weight_type == SpineDType::kFloat32) {
        size_t epilogue_type   = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
        dwconv_kernel_function = mlir::speir::spekernel::get_spe_dwconv_nc_function(core_info_u64, typeid(float),
                                                                                    typeid(float), kb, epilogue_type);
    } else {
        SPINE_THROW_EX("feature dtype {0} and weight dtype {1} not implemented for conv nd.",
                       ::spacemit::core::SpineDTypeToString(feature_type),
                       ::spacemit::core::SpineDTypeToString(weight_type));
    }
}

void SpineConvNDDispatchDWConv::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                           SpineOperator *                   operator_impl_raw) {
    auto *        operator_impl     = static_cast<SpineDenseOperator *>(operator_impl_raw);
    const int64_t tcm_size          = subgraph_executor.GetSharedMemSize();
    auto &        weight_tensor_pkg = operator_impl->GetInputTensor(1);
    auto &        feature_shape     = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    auto &        weight_shape      = operator_impl->GetInputTensor(1).tensor->tensor_info.shape;
    auto &        output_shape      = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;

    if (kernel_rank < 2) {
        output_image_shape[0] = 1;
        output_image_shape[1] = output_shape[1];

        input_image_shape[0] = 1;
        input_image_shape[1] = feature_shape[1];
    } else {
        output_image_shape[0] = output_shape[1];
        output_image_shape[1] = output_shape[2];

        input_image_shape[0] = feature_shape[1];
        input_image_shape[1] = feature_shape[2];
    }

    packed_a_to_tcm = false;
    packed_b_to_tcm = false;

    packed_b_buffer_size = weight_tensor_pkg.tensor->GetPackedBufferRawSize();
    packed_b_to_tcm      = packed_b_buffer_size <= tcm_size;

    dwconv_schedule_function = ComputeWindow2DNHWC<SpineConvNDDispatchDWConv, true>;

    packed_b_offset = 0;
    packed_a_offset =
        packed_b_offset + ::spacemit::utils::ceil_align(packed_b_buffer_size, int64_t{ SPINE_CACHE_LINE });

    extra_tcm_offset = packed_a_offset;
    extra_tcm_size   = tcm_size - ::spacemit::utils::ceil_align(packed_b_buffer_size, int64_t{ SPINE_CACHE_LINE });
}

bool SpineConvNDDispatchDWConv::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                        SpineOperator *                   operator_impl_raw) {
    auto *  operator_impl = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto &  kernel_shape  = operator_impl->KernelShape();
    auto &  strides       = operator_impl->Strides();
    auto &  dilations     = operator_impl->Dilations();
    auto    group         = operator_impl->Group();
    auto &  weight_shape  = operator_impl->GetInputTensor(1).tensor->tensor_info.shape;
    auto &  feature_shape = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    int64_t ic            = feature_shape[feature_shape.size() - 1];

    if (!operator_impl->GetInputTensor(1).tensor->IsConstant()) {
        return false;
    }

    // ComputeWindow2DNHWC ignores dilation when building kernel taps. Dilated
    // depthwise (DeepLab ASPP) must fall through to the im2col MMT4D path.
    if (!std::all_of(dilations.begin(), dilations.end(), [](const int64_t di) { return di == 1; })) {
        return false;
    }

    if ((weight_shape[0] == group && ic == group) && (weight_shape.size() == 4 || weight_shape.size() == 3) &&
        group != 1) {
        return true;
    }

    return false;
}

void SpineConvNDDispatchDWConv::operator()(SpineComputeContext *       context,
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
    CopyEpilogueToTCM(context, epilogue_args);

    auto ith = context->tid;
    auto nth = context->tnum;
    if (dynamic_quantized) {
        DynamicQuantizeInputUpdate(context, input_tensors, input_tensor_size);
        DynamicQuantizeEpilogueUpdate(context, input_tensors, input_tensor_size, output_tensors, output_tensor_size, 0,
                                      0, group, epilogue_args);
        context->LocalBarrier();
    }

    SpineDims kernel_shape(2);
    SpineDims strides(2);
    SpineDims dilations(2);
    SpineDims pads(4);
    SpineDims input_shape(4);
    SpineDims weight_shape(4);
    SpineDims output_shape(4);

    input_shape[0] = input_tensors[0].tensor->tensor_info.shape[0];
    input_shape[1] = input_image_shape[0];
    input_shape[2] = input_image_shape[1];
    input_shape[3] = input_tensors[0].tensor->tensor_info.shape[kernel_rank + 1];

    output_shape[0] = output_tensors[0].tensor->tensor_info.shape[0];
    output_shape[1] = output_image_shape[0];
    output_shape[2] = output_image_shape[1];
    output_shape[3] = output_tensors[0].tensor->tensor_info.shape[kernel_rank + 1];

    for (int64_t i = 0; i < 2; i++) {
        kernel_shape[i] = format_kernel_shape[i];
        strides[i]      = format_strides[i];
        dilations[i]    = format_dilations[i];
        pads[2 * i]     = format_pads[2 * i];
        pads[2 * i + 1] = format_pads[2 * i + 1];
    }

    dwconv_schedule_function(context, this, &(input_tensors[0]), &(input_tensors[1]), &(output_tensors[0]), input_shape,
                             weight_shape, output_shape, kernel_shape, strides, pads, dilations, group, epilogue_args);
}

}  // namespace spacemit::operators
