// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/impl/spine_compute_dense_dispatch.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_dense_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

void SpineDenseDispatch::SetMinMaxEpilogue(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                           SpineOperator *                   operator_impl_raw,
                                           void *                            epilogue) {
    if (epilogue == nullptr) {
        return;
    }
    auto * epilogue_args     = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    auto * operator_impl     = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & output_tensor_pkg = operator_impl->GetOutputTensor(0);
    auto   output_type       = output_tensor_pkg.tensor->tensor_info.data_type;

    float   output_scale = 1.0f;
    int32_t output_zp    = 0;
    if (operator_impl->IsStaticQuantized()) {
        output_scale = output_tensor_pkg.scale_value;
        output_zp    = output_tensor_pkg.zero_point_value;
    }

    auto & clip_min_max = operator_impl->ClipMinMax();
    if (output_type == SpineDType::kFloat32) {
        float clip_min = std::numeric_limits<float>::lowest();
        float clip_max = std::numeric_limits<float>::max();

        if (clip_min_max) {
            clip_min = clip_min_max->first;
            clip_max = clip_min_max->second;
        }

        epilogue_args->parameters.MinMaxClip.f_min_value = clip_min;
        epilogue_args->parameters.MinMaxClip.f_max_value = clip_max;
    } else if (output_type == SpineDType::kFloat16) {
        float clip_min = mlir::speir::numeric_limits_min<_spe_fp16_>();
        float clip_max = mlir::speir::numeric_limits_max<_spe_fp16_>();

        if (clip_min_max) {
            clip_min = clip_min_max->first;
            clip_max = clip_min_max->second;
        }

        epilogue_args->parameters.MinMaxClip.f_min_value = clip_min;
        epilogue_args->parameters.MinMaxClip.f_max_value = clip_max;
    } else if (output_type == SpineDType::kInt8) {
        int32_t clip_min = std::numeric_limits<int8_t>::min();
        int32_t clip_max = std::numeric_limits<int8_t>::max();
        if (clip_min_max) {
            float clip_min_param = clip_min_max->first;
            float clip_max_param = clip_min_max->second;

            if (operator_impl->IsStaticQuantized()) {
                clip_min = std::max(clip_min,
                                    static_cast<int32_t>(std::nearbyintf(clip_min_param / output_scale + output_zp)));
                clip_max = std::min(clip_max,
                                    static_cast<int32_t>(std::nearbyintf(clip_max_param / output_scale + output_zp)));
            } else {
                clip_min = std::max(clip_min, static_cast<int32_t>(std::nearbyintf(clip_min_param)));
                clip_max = std::min(clip_max, static_cast<int32_t>(std::nearbyintf(clip_max_param)));
            }
        }

        epilogue_args->parameters.MinMaxClip.min_value   = clip_min;
        epilogue_args->parameters.MinMaxClip.max_value   = clip_max;
        epilogue_args->parameters.MinMaxClip.f_min_value = -INFINITY;
        epilogue_args->parameters.MinMaxClip.f_max_value = INFINITY;

        auto & pre_min_max = operator_impl->PreMinMax();
        if (pre_min_max) {
            epilogue_args->parameters.MinMaxClip.f_min_value = pre_min_max->first;
            epilogue_args->parameters.MinMaxClip.f_max_value = pre_min_max->second;
        }
    } else {
        throw std::invalid_argument("output_type not implemented for clip minmax");
    }

    (void) subgraph_executor;
}

void SpineDenseDispatch::SetActivationEpilogue(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                               SpineOperator *                   operator_impl,
                                               void *                            epilogue) {
    SetMinMaxEpilogue(subgraph_executor, operator_impl, epilogue);
    SetLeakyReluEpilogue(subgraph_executor, operator_impl, epilogue);
}

void SpineDenseDispatch::SetLeakyReluEpilogue(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                              SpineOperator *                   operator_impl_raw,
                                              void *                            epilogue) {
    if (epilogue == nullptr) {
        return;
    }
    auto * epilogue_args = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    auto * operator_impl = static_cast<SpineDenseOperator *>(operator_impl_raw);

    const auto activation_type = operator_impl->ActivationType();
    if (activation_type == "LeakyRelu") {
        const auto & leakyrelu_alpha = operator_impl->LeakyReluAlpha();
        if (leakyrelu_alpha) {
            epilogue_args->parameters.LeakyRelu.alpha = *leakyrelu_alpha;
        }
    }

    (void) subgraph_executor;
}

void SpineDenseDispatch::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                  SpineOperator *                   operator_impl_raw) {
    auto * operator_impl      = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & feature_tensor_pkg = operator_impl->GetInputTensor(0);
    auto & weight_tensor_pkg  = operator_impl->GetInputTensor(1);
    auto & output_tensor_pkg  = operator_impl->GetOutputTensor(0);

    auto feature_type = feature_tensor_pkg.tensor->tensor_info.data_type;
    auto output_type  = output_tensor_pkg.tensor->tensor_info.data_type;
    auto weight_type  = weight_tensor_pkg.tensor->tensor_info.data_type;

    auto & feature_shape = feature_tensor_pkg.tensor->tensor_info.shape;

    a_byte_size = ::spacemit::core::SpineDTypeToBytes(feature_type);
    b_byte_size = ::spacemit::core::SpineDTypeToBytes(weight_type);
    c_byte_size = ::spacemit::core::SpineDTypeToBytes(output_type);

    fused_with_binary = operator_impl->FusedWithBinary();
    transB            = operator_impl->TransB();

    auto feature_channel = feature_shape[feature_shape.size() - 1];
    pad_buffer_size      = a_byte_size * feature_channel;
    pad_buffer           = subgraph_executor.AllocateData(pad_buffer_size);

    dynamic_quantized = operator_impl->IsDynamicQuantized();
    static_quantized  = operator_impl->IsStaticQuantized();
}

void SpineDenseDispatch::SetPadBuffer(SpineOperatorPackedTensor & feature_tensor_pkg) {
    auto feature_type    = feature_tensor_pkg.tensor->tensor_info.data_type;
    auto feature_shape   = feature_tensor_pkg.tensor->tensor_info.shape;
    auto feature_channel = feature_shape[feature_shape.size() - 1];
    auto feature_zp      = feature_tensor_pkg.zero_point_value;

    if (pad_buffer == nullptr) {
        throw std::invalid_argument("pad_buffer is nullptr in SetPadBuffer");
    }

    if (feature_type == SpineDType::kInt8) {
        int8_t * pad_data = reinterpret_cast<int8_t *>(pad_buffer);
        for (int64_t i = 0; i < feature_channel; i++) {
            pad_data[i] = feature_zp;
        }
    } else if (feature_type == SpineDType::kUInt8) {
        uint8_t * pad_data = reinterpret_cast<uint8_t *>(pad_buffer);
        for (int64_t i = 0; i < feature_channel; i++) {
            pad_data[i] = feature_zp;
        }
    } else if (feature_type == SpineDType::kFloat16) {
        _spe_fp16_ * pad_data = reinterpret_cast<_spe_fp16_ *>(pad_buffer);
        for (int64_t i = 0; i < feature_channel; i++) {
            pad_data[i] = (_spe_fp16_) (0.0f);
        }
    } else if (feature_type == SpineDType::kFloat32) {
        float * pad_data = reinterpret_cast<float *>(pad_buffer);
        for (int64_t i = 0; i < feature_channel; i++) {
            pad_data[i] = 0.0f;
        }
    } else {
        throw std::invalid_argument("feature_type not implemented");
    }
}

void SpineDenseDispatch::CopyEpilogueToTCM(SpineComputeContext * context, void * epilogue) {
    auto ith = context->tid;

    void * tcm_buffer = context->GetTCMBuffer(ith);

    auto * threaded_epilogue_params =
        reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    if (tcm_buffer && threaded_epilogue_params && extra_tcm_size > epilogue_buffer_size) {
        ::spacemit::core::SpineThreadedBufAlloc(packed_a_buffer_size);
        auto * epilogue_tcm_buffer = reinterpret_cast<int8_t *>(tcm_buffer) + extra_tcm_offset;

        spe_memcpy(epilogue_tcm_buffer, epilogue_buffer, epilogue_buffer_size);
        if (threaded_epilogue_params->parameters.MMT4D.cols_sum) {
            threaded_epilogue_params->parameters.MMT4D.cols_sum =
                reinterpret_cast<int32_t *>(epilogue_tcm_buffer + epilogue_offset[0]);
        }

        if (threaded_epilogue_params->parameters.ReQuantAndDeQuant.scale) {
            threaded_epilogue_params->parameters.ReQuantAndDeQuant.scale =
                reinterpret_cast<float *>(epilogue_tcm_buffer + epilogue_offset[1]);
        }

        if (threaded_epilogue_params->parameters.AddBias.bias) {
            threaded_epilogue_params->parameters.AddBias.bias =
                reinterpret_cast<float *>(epilogue_tcm_buffer + epilogue_offset[2]);
        }
    }
}

}  // namespace spacemit::operators
