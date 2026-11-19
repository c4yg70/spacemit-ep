// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License
// TODO: AI

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_conv_nd_dw_direct_impl.h"

#include "backend/default_legacy/spine_dense_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

namespace {
template <typename zero_point_type> bool IsAllZeroPoint(const SpineOperatorPackedTensor & tensor_pkg) {
    auto * zero_point_data = tensor_pkg.zero_point->GetBuffer<zero_point_type>();
    return std::all_of(zero_point_data, zero_point_data + tensor_pkg.zero_point_size,
                       [](zero_point_type zero_point) { return zero_point == 0; });
}

bool HasOnlyZeroWeightZeroPoint(const SpineOperatorPackedTensor & tensor_pkg) {
    if (tensor_pkg.zero_point == nullptr || tensor_pkg.zero_point_size <= 0 ||
        tensor_pkg.zero_point->GetBufferRaw() == nullptr) {
        return tensor_pkg.zero_point_value == 0;
    }

    switch (core::DTypeKey(tensor_pkg.zero_point->tensor_info.dtype)) {
        case core::DTypeKey(core::dtype::kInt8):
            return IsAllZeroPoint<int8_t>(tensor_pkg);
        case core::DTypeKey(core::dtype::kUInt8):
            return IsAllZeroPoint<uint8_t>(tensor_pkg);
        case core::DTypeKey(core::dtype::kInt32):
            return IsAllZeroPoint<int32_t>(tensor_pkg);
        default:
            return false;
    }
}

bool IsDirectDepthwiseDynS8F32(SpineDenseOperator * operator_impl) {
    auto & feature_tensor_pkg = operator_impl->GetInputTensor(0);
    auto & weight_tensor_pkg  = operator_impl->GetInputTensor(1);
    auto & output_tensor_pkg  = operator_impl->GetOutputTensor(0);

    const auto & feature_shape = feature_tensor_pkg.tensor->tensor_info.shape;
    const auto & weight_shape  = weight_tensor_pkg.tensor->tensor_info.shape;
    const auto & output_shape  = output_tensor_pkg.tensor->tensor_info.shape;
    const auto   group         = operator_impl->Group();

    if (feature_shape.size() != 4 || output_shape.size() != 4 || weight_shape.size() != 4 || group <= 0 ||
        weight_shape[0] % group != 0) {
        return false;
    }

    const auto kernel_rank        = static_cast<int64_t>(weight_shape.size()) - 2;
    const auto in_channels        = feature_shape.back();
    const auto out_channels       = output_shape.back();
    const auto group_in_channels  = weight_shape[1];
    const auto group_out_channels = weight_shape[0] / group;
    const auto feature_type       = feature_tensor_pkg.tensor->tensor_info.dtype;
    const auto weight_type        = weight_tensor_pkg.tensor->tensor_info.dtype;
    const auto output_type        = output_tensor_pkg.tensor->tensor_info.dtype;

    return kernel_rank == 2 && group_in_channels == 1 && group_out_channels == 1 && group == in_channels &&
           group == out_channels && feature_type == core::dtype::kInt8 && weight_type == core::dtype::kInt8 &&
           output_type == core::dtype::kFloat32 && operator_impl->IsDynamicQuantized() &&
           HasOnlyZeroWeightZeroPoint(weight_tensor_pkg) && operator_impl->FusedWithBinary() == 0;
}
}  // namespace

bool SpineConvNDDispatchDWDirectS8F32::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                               SpineOperator *                   operator_impl_raw) {
    (void) subgraph_executor;
    auto * operator_impl = static_cast<SpineDenseOperator *>(operator_impl_raw);
    if (!operator_impl->GetInputTensor(1).tensor->IsConstant()) {
        return false;
    }
    // Direct kernel applies dilation per tap, so dilated DW is supported here.
    return IsDirectDepthwiseDynS8F32(operator_impl);
}

void SpineConvNDDispatchDWDirectS8F32::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                SpineOperator *                   operator_impl) {
    SpineConvNDDispatchDWConv::Dispatch(subgraph_executor, operator_impl);
    direct_dwconv_kernel_function =
        mlir::speir::spekernel::get_spe_direct_depthwise_conv2d_dyn_s8f32_function(subgraph_executor.GetCoreInfoU64());
    SPINE_EXPECT(direct_dwconv_kernel_function, "Direct dynamic depthwise conv kernel is null");
}

void SpineConvNDDispatchDWDirectS8F32::operator()(SpineComputeContext *       context,
                                                  SpineOperatorPackedTensor * input_tensors,
                                                  int64_t                     input_tensor_size,
                                                  SpineOperatorPackedTensor * output_tensors,
                                                  int64_t                     output_tensor_size,
                                                  void *                      prologue,
                                                  void *                      epilogue) {
    (void) prologue;

    mlir::speir::spekernel::spe_epilogue_params_t<float> threaded_epilogue_params;
    auto *                                               epilogue_args = &threaded_epilogue_params;
    SPINE_EXPECT(epilogue != nullptr, "Direct dynamic depthwise conv epilogue is null");
    memcpy(&threaded_epilogue_params, epilogue, sizeof(threaded_epilogue_params));
    CopyEpilogueToTCM(context, epilogue_args);

    if (dynamic_quantized) {
        DynamicQuantizeInputUpdate(context, input_tensors, input_tensor_size);
        DynamicQuantizeEpilogueUpdate(context, input_tensors, input_tensor_size, output_tensors, output_tensor_size, 0,
                                      0, group, epilogue_args);
        context->LocalBarrier();
    }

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

    direct_dwconv_kernel_function(
        input_tensors[0].tensor->GetBuffer<int8_t>(), input_tensors[1].tensor->GetPackedBuffer<int8_t>(),
        output_tensors[0].tensor->GetBuffer<float>(), { input_image_shape[0], input_image_shape[1] },
        { output_image_shape[0], output_image_shape[1] }, kernel_shape, strides, dilations, pads, batch_size, channels,
        task_beg, task_end, input_tensors[0].zero_point_value, epilogue_args);
}

}  // namespace spacemit::operators
