// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License
// TODO: AI

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_convtranspose_direct_dw_impl.h"

#include "backend/default_legacy/spine_conv_transpose.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

namespace {
template <typename weight_type>
void PackDepthwiseKernelKMajor(const weight_type * input, weight_type * output, size_t channels, size_t kernel_size) {
    for (size_t k = 0; k < kernel_size; ++k) {
        for (size_t ch = 0; ch < channels; ++ch) {
            output[k * channels + ch] = input[ch * kernel_size + k];
        }
    }
}

bool IsDirectDepthwiseConvTransposeFloat(SpineConvTransposeOperator * operator_impl) {
    auto & feature_tensor_pkg = operator_impl->GetInputTensor(0);
    auto & weight_tensor_pkg  = operator_impl->GetInputTensor(1);
    auto & output_tensor_pkg  = operator_impl->GetOutputTensor(0);

    const auto & feature_shape = feature_tensor_pkg.tensor->tensor_info.shape;
    const auto & weight_shape  = weight_tensor_pkg.tensor->tensor_info.shape;
    const auto & output_shape  = output_tensor_pkg.tensor->tensor_info.shape;
    const auto   group         = operator_impl->Group();

    if (feature_shape.empty() || output_shape.empty() || weight_shape.size() < 4 || group <= 0 ||
        weight_shape[0] % group != 0) {
        return false;
    }

    const auto kernel_rank        = static_cast<int64_t>(operator_impl->KernelShape().size());
    const auto in_channels        = feature_shape.back();
    const auto out_channels       = output_shape.back();
    const auto group_in_channels  = weight_shape[0] / group;
    const auto group_out_channels = weight_shape[1];
    const auto feature_type       = feature_tensor_pkg.tensor->tensor_info.data_type;
    const auto weight_type        = weight_tensor_pkg.tensor->tensor_info.data_type;
    const auto output_type        = output_tensor_pkg.tensor->tensor_info.data_type;

    const bool all_f32 = feature_type == SpineDType::kFloat32 && weight_type == SpineDType::kFloat32 &&
                         output_type == SpineDType::kFloat32;
    const bool all_f16 = feature_type == SpineDType::kFloat16 && weight_type == SpineDType::kFloat16 &&
                         output_type == SpineDType::kFloat16;

    return kernel_rank == 2 && group_in_channels == 1 && group_out_channels == 1 && group == in_channels &&
           group == out_channels && (all_f32 || all_f16) && !operator_impl->IsStaticQuantized() &&
           !operator_impl->IsDynamicQuantized() && operator_impl->FusedWithBinary() == 0;
}
}  // namespace

bool SpineConvTransposeNDDispatchDirectDW::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                   SpineOperator *                   operator_impl_raw) {
    (void) subgraph_executor;
    auto * operator_impl = static_cast<SpineConvTransposeOperator *>(operator_impl_raw);

    if (!operator_impl->GetInputTensor(1).tensor->IsConstant()) {
        return false;
    }

    return IsDirectDepthwiseConvTransposeFloat(operator_impl);
}

void SpineConvTransposeNDDispatchDirectDW::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                    SpineOperator *                   operator_impl_raw) {
    SpineDenseDispatch::Dispatch(subgraph_executor, operator_impl_raw);
    SpineConvNDDispatchBase::SetConvNDParams(subgraph_executor, operator_impl_raw);

    auto * operator_impl      = static_cast<SpineConvTransposeOperator *>(operator_impl_raw);
    auto & feature_tensor_pkg = operator_impl->GetInputTensor(0);
    auto & weight_tensor_pkg  = operator_impl->GetInputTensor(1);
    auto & output_tensor_pkg  = operator_impl->GetOutputTensor(0);
    auto & weight_shape       = weight_tensor_pkg.tensor->tensor_info.shape;
    auto   weight_type        = weight_tensor_pkg.tensor->tensor_info.data_type;

    group_in_channels  = weight_shape[0] / group;
    group_out_channels = weight_shape[1];
    gemm_k             = group_in_channels;
    gemm_n             = kernel_element_size * group_out_channels;

    auto & output_pads = operator_impl->GetOutputPadding();
    std::copy(output_pads.begin(), output_pads.end(), format_output_pads.begin());

    InitDenseQuantParameters(subgraph_executor, operator_impl, group, false);
    SpineGemmDispatchMMT4D::SetMMT4DKernelConfig(subgraph_executor, operator_impl);
    InitDenseEpilogue(subgraph_executor, operator_impl, group);

    is_fp16 = (weight_type == SpineDType::kFloat16);
    if (is_fp16) {
        direct_dwconvtranspose_kernel_function_f16 =
            mlir::speir::spekernel::get_spe_direct_depthwise_convtranspose2d_f16_function(
                subgraph_executor.GetCoreInfoU64());
        SPINE_EXPECT(direct_dwconvtranspose_kernel_function_f16, "Direct depthwise ConvTranspose f16 kernel is null");
    } else {
        direct_dwconvtranspose_kernel_function =
            mlir::speir::spekernel::get_spe_direct_depthwise_convtranspose2d_f32_function(
                subgraph_executor.GetCoreInfoU64());
        SPINE_EXPECT(direct_dwconvtranspose_kernel_function, "Direct depthwise ConvTranspose kernel is null");
    }

    auto * epilogue_args =
        reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(operator_impl->GetKernelEpilogue());
    SetMinMaxEpilogue(subgraph_executor, operator_impl_raw, epilogue_args);
    SetPadBuffer(feature_tensor_pkg);

    const int64_t packed_weight_size = group * kernel_element_size * b_byte_size;
    auto *        packed_weight_data = reinterpret_cast<uint8_t *>(
        subgraph_executor.AllocateData(packed_weight_size, ::spacemit::core::SpineMemoryType::MMZ));
    weight_tensor_pkg.tensor->SetPackedBufferRaw(packed_weight_data, packed_weight_size);
    weight_tensor_pkg.tensor->SetPackedLayout(OnnxTensorInfo(weight_type, { kernel_element_size, group }));

    auto * weight_src_data = weight_tensor_pkg.tensor->GetBufferRaw();
    if (is_fp16) {
        PackDepthwiseKernelKMajor(reinterpret_cast<const _spe_fp16_ *>(weight_src_data),
                                  reinterpret_cast<_spe_fp16_ *>(packed_weight_data), group, kernel_element_size);
    } else {
        PackDepthwiseKernelKMajor(reinterpret_cast<const float *>(weight_src_data),
                                  reinterpret_cast<float *>(packed_weight_data), group, kernel_element_size);
    }

    auto * bias_tensor_pkg   = operator_impl->InputTensorCount() > 2 ? &(operator_impl->GetInputTensor(2)) : nullptr;
    auto * binary_tensor_pkg = operator_impl->InputTensorCount() > 3 ? &(operator_impl->GetInputTensor(3)) : nullptr;
    SetDenseEpilogue(nullptr, feature_tensor_pkg, weight_tensor_pkg, output_tensor_pkg, bias_tensor_pkg,
                     binary_tensor_pkg, nullptr, group, epilogue_args);
}

void SpineConvTransposeNDDispatchDirectDW::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                      SpineOperator *                   operator_impl_raw) {
    (void) subgraph_executor;
    auto * operator_impl = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & feature_shape = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    auto & output_shape  = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;

    // is_fp16 is intentionally not re-derived here: data types are invariant across
    // re-dispatches for the same operator instance (only shapes change on dynamic
    // re-dispatch), so the kernel/dtype selection made in Dispatch() stays valid.
    std::copy(feature_shape.begin() + 1, feature_shape.begin() + kernel_rank + 1, input_image_shape.begin());
    std::copy(output_shape.begin() + 1, output_shape.begin() + kernel_rank + 1, output_image_shape.begin());
}

void SpineConvTransposeNDDispatchDirectDW::operator()(SpineComputeContext *       context,
                                                      SpineOperatorPackedTensor * input_tensors,
                                                      int64_t                     input_tensor_size,
                                                      SpineOperatorPackedTensor * output_tensors,
                                                      int64_t                     output_tensor_size,
                                                      void *                      prologue,
                                                      void *                      epilogue) {
    (void) input_tensor_size;
    (void) output_tensor_size;
    (void) prologue;

    mlir::speir::spekernel::spe_epilogue_params_t<float> threaded_epilogue_params;
    auto *                                               epilogue_args = &threaded_epilogue_params;
    SPINE_EXPECT(epilogue != nullptr, "Direct depthwise ConvTranspose epilogue is null");
    memcpy(&threaded_epilogue_params, epilogue, sizeof(threaded_epilogue_params));

    const auto &  output_shape = output_tensors[0].tensor->tensor_info.shape;
    const int64_t batch_size   = output_shape[0];
    const int64_t channels     = output_shape.back();
    const int64_t output_hw    = output_image_shape[0] * output_image_shape[1];
    const int64_t tasks        = batch_size * output_hw;
    const int64_t per_task     = ::spacemit::utils::ceil_divide(tasks, static_cast<int64_t>(context->tnum));
    const int64_t task_beg     = context->tid * per_task;
    const int64_t task_end     = std::min(task_beg + per_task, tasks);

    const std::array<int64_t, 2> kernel_shape{ format_kernel_shape[0], format_kernel_shape[1] };
    const std::array<int64_t, 2> strides{ format_strides[0], format_strides[1] };
    const std::array<int64_t, 2> dilations{ format_dilations[0], format_dilations[1] };
    const std::array<int64_t, 4> pads{ format_pads[0], format_pads[1], format_pads[2], format_pads[3] };

    if (is_fp16) {
        direct_dwconvtranspose_kernel_function_f16(
            input_tensors[0].tensor->GetBuffer<_spe_fp16_>(), input_tensors[1].tensor->GetPackedBuffer<_spe_fp16_>(),
            output_tensors[0].tensor->GetBuffer<_spe_fp16_>(), { input_image_shape[0], input_image_shape[1] },
            { output_image_shape[0], output_image_shape[1] }, kernel_shape, strides, dilations, pads, batch_size,
            channels, task_beg, task_end, epilogue_args);
    } else {
        direct_dwconvtranspose_kernel_function(
            input_tensors[0].tensor->GetBuffer<float>(), input_tensors[1].tensor->GetPackedBuffer<float>(),
            output_tensors[0].tensor->GetBuffer<float>(), { input_image_shape[0], input_image_shape[1] },
            { output_image_shape[0], output_image_shape[1] }, kernel_shape, strides, dilations, pads, batch_size,
            channels, task_beg, task_end, epilogue_args);
    }
}

}  // namespace spacemit::operators
