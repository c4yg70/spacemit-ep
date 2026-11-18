// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_convtranspose_impl.h"

#include "backend/default_legacy/impl/spine_compute_dense_schedule_impl.h"
#include "backend/default_legacy/spine_conv_transpose.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

namespace {

// [g, ic, oc, k] -> [g, k, oc, ic]
template <typename weight_type>
void SpineReorderConvTransposeFilter(const weight_type * input,
                                     weight_type *       output,
                                     size_t              group,
                                     size_t              input_channels,
                                     size_t              output_channels,
                                     size_t              kernel_size) {
    size_t io_group_stride = input_channels * output_channels * kernel_size;
    size_t input_ic_stride = output_channels * kernel_size;
    size_t output_k_stride = input_channels * output_channels;

    for (size_t gi = 0; gi < group; gi++, output += io_group_stride, input += io_group_stride) {
        for (size_t oc = 0; oc < output_channels; oc++) {
            for (size_t k = 0; k < kernel_size; k++) {
                for (size_t ic = 0; ic < input_channels; ic++) {
                    output[k * output_k_stride + oc * input_channels + ic] =
                        input[oc * kernel_size + ic * input_ic_stride + k];
                }
            }
        }
    }
}

}  // namespace

void SpineConvTransposeNDDispatchMMT4D::InitDenseEpilogue(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                          SpineOperator *                   operator_impl,
                                                          int64_t                           group) {
    auto & weight_tensor_pkg = operator_impl->GetInputTensor(1);
    auto * weight_tensor     = weight_tensor_pkg.tensor;

    const int64_t nc = ::spacemit::utils::ceil_divide(gemm_n, nb);
    const int64_t kc = ::spacemit::utils::ceil_divide(gemm_k, kb);

    b_block_ptr.SetDim(0, nc);
    b_block_ptr.SetDim(1, kc);

    b_block_ptr.SetStride(1, b_byte_size * kb * nb);
    b_block_ptr.SetStride(0, b_block_ptr.Stride(1) * kc);

    auto is_quantized = operator_impl->IsDynamicQuantized() || operator_impl->IsStaticQuantized();
    bool has_bias     = operator_impl->InputTensorCount() > 2;

    const int64_t epilogue_byte_size = sizeof(float);
    epilogue_buffer_size             = 0;
    if (has_bias) {
        epilogue_buffer_size += group * group_out_channels * epilogue_byte_size;
    }
    if (is_quantized) {
        // col_sum
        epilogue_buffer_size += group * ::spacemit::utils::ceil_align(gemm_n, nb) * epilogue_byte_size;
        // scale
        epilogue_buffer_size += group * group_out_channels * epilogue_byte_size;
    }

    const int64_t packed_weight_size = group * nc * b_block_ptr.Stride(0) * b_block_ptr.Dim(0) + epilogue_buffer_size;
    auto *        packd_buffer_alloc = reinterpret_cast<uint8_t *>(
        subgraph_executor.AllocateData(packed_weight_size, ::spacemit::core::SpineMemoryType::MMZ));

    auto * epilogue_args = new mlir::speir::spekernel::spe_epilogue_params_t<float>();
    operator_impl->SetKernelEpilogue(reinterpret_cast<uint8_t *>(epilogue_args));

    if (is_quantized) {
        epilogue_offset[0] = 0;
        epilogue_offset[1] = group * nc * nb * epilogue_byte_size;
        epilogue_offset[2] = epilogue_offset[1] + group * group_out_channels * epilogue_byte_size;
    } else {
        epilogue_offset[0] = 0;
        epilogue_offset[1] = 0;
        epilogue_offset[2] = 0;
    }

    // weight
    weight_tensor->SetPackedBufferRaw(packd_buffer_alloc, packed_weight_size);
    auto packed_weight_tensor_info =
        OnnxTensorInfo(weight_tensor_pkg.tensor->tensor_info.data_type, { group, nc, kc, nb, kb });
    weight_tensor->SetPackedLayout(packed_weight_tensor_info);

    b_block_ptr.SetAddress(packd_buffer_alloc);
    packd_buffer_alloc += b_block_ptr.Stride(0) * b_block_ptr.Dim(0) * group;

    epilogue_buffer = packd_buffer_alloc;

    // col sum
    epilogue_args->parameters.MMT4D.cols_sum =
        is_quantized ? reinterpret_cast<int32_t *>((intptr_t) epilogue_buffer + epilogue_offset[0]) : nullptr;
    epilogue_args->parameters.MMT4D.cols_sum_stride_0 = is_quantized ? nb * epilogue_byte_size : 0;
    epilogue_args->parameters.MMT4D.cols_sum_stride_1 = is_quantized ? epilogue_byte_size : 0;

    // scale
    epilogue_args->parameters.ReQuantAndDeQuant.scale =
        is_quantized ? reinterpret_cast<float *>((intptr_t) epilogue_buffer + epilogue_offset[1]) : nullptr;
    epilogue_args->parameters.ReQuantAndDeQuant.scale_stride_0 = is_quantized ? epilogue_byte_size : 0;
    epilogue_args->parameters.ReQuantAndDeQuant.scale_stride_1 = is_quantized ? epilogue_byte_size : 0;

    // bias
    epilogue_args->parameters.AddBias.bias =
        has_bias ? reinterpret_cast<float *>((intptr_t) epilogue_buffer + epilogue_offset[2]) : nullptr;
    epilogue_args->parameters.AddBias.bias_stride_0 = has_bias ? epilogue_byte_size : 0;
    epilogue_args->parameters.AddBias.bias_stride_1 = has_bias ? epilogue_byte_size : 0;
}

void SpineConvTransposeNDDispatchMMT4D::SetDenseEpilogue(SpineComputeContext *       context,
                                                         SpineOperatorPackedTensor & feature_tensor_pkg,
                                                         SpineOperatorPackedTensor & weight_tensor_pkg,
                                                         SpineOperatorPackedTensor & output_tensor_pkg,
                                                         SpineOperatorPackedTensor * bias_tensor_pkg,
                                                         SpineOperatorPackedTensor * binary_tensor_pkg,
                                                         void *                      weight_src_data,
                                                         int64_t                     group,
                                                         void *                      epilogue_raw) {
    if (epilogue_raw == nullptr) {
        return;
    }

    auto * epilogue_args = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue_raw);
    auto   weight_type   = weight_tensor_pkg.tensor->tensor_info.data_type;
    auto * weight_data   = weight_src_data != nullptr ? weight_src_data : weight_tensor_pkg.tensor->GetBufferRaw();

    auto    bias_type = SpineDType::kUndefined;
    void *  bias_ptr  = nullptr;
    int64_t bias_size = 0;
    if (bias_tensor_pkg) {
        bias_type = bias_tensor_pkg->tensor->tensor_info.data_type;
        bias_ptr  = bias_tensor_pkg->tensor->GetBufferRaw();
        bias_size = ::spacemit::core::ShapeSize(bias_tensor_pkg->tensor->tensor_info.shape);
    }

    int64_t       gemm_n_stride     = gemm_k * b_byte_size;
    int64_t       gemm_group_stride = gemm_n_stride * gemm_n;
    const int64_t nc                = gemm_n == 1 ? 1 : ::spacemit::utils::ceil_divide(gemm_n, nb);

    if (weight_tensor_pkg.scale) {
        // For quantization
        auto * weight_scale_data = weight_tensor_pkg.scale->GetBuffer<float>();
        auto   weight_scale_size = weight_tensor_pkg.scale_size;
        auto * weight_zp_data    = weight_tensor_pkg.zero_point->GetBufferRaw();
        auto   weight_zp_size    = weight_tensor_pkg.zero_point_size;

        auto feature_zp    = feature_tensor_pkg.zero_point_value;
        auto weight_zp     = weight_tensor_pkg.zero_point_value;
        auto output_zp     = output_tensor_pkg.zero_point_value;
        auto feature_scale = feature_tensor_pkg.scale_value;
        auto output_scale  = output_tensor_pkg.scale_value;

        epilogue_args->parameters.ReQuantAndDeQuant.zero_point = output_zp;

        SPINE_EXPECT(weight_zp == 0, "weight zero point must be 0");

        auto * kernel_col_sum_tmp = kernel_col_sum;
        auto   cols_sum_raw       = (intptr_t) epilogue_args->parameters.MMT4D.cols_sum;
        auto * scale              = epilogue_args->parameters.ReQuantAndDeQuant.scale;
        auto * bias               = epilogue_args->parameters.AddBias.bias;
        for (int64_t gidx = 0; gidx < group; gidx++,
                     cols_sum_raw += nc * epilogue_args->parameters.MMT4D.cols_sum_stride_0,
                     kernel_col_sum_tmp += nc * nb, scale += group_out_channels, bias += group_out_channels) {
            if (context == nullptr) {
                SpineGemmColSumNK<int8_t>(reinterpret_cast<int8_t *>((intptr_t) weight_data + gidx * gemm_group_stride),
                                          gemm_n_stride, b_byte_size, kernel_col_sum_tmp, gemm_n, gemm_k, nb, kb,
                                          weight_zp);
            }
            auto * cols_sum = reinterpret_cast<int32_t *>(cols_sum_raw);
            for (int64_t nidx = 0; nidx < gemm_n; nidx++) {
                cols_sum[nidx] = kernel_col_sum_tmp[nidx] * (-feature_zp);
            }
            for (int64_t nidx = 0; nidx < group_out_channels; nidx++) {
                auto weight_scale =
                    weight_scale_size > 1 ? weight_scale_data[gidx * group_out_channels + nidx] : weight_scale_data[0];
                scale[nidx] = feature_scale * weight_scale / output_scale;
            }
            if (bias_ptr && epilogue_args->parameters.AddBias.bias) {
                if (bias_type == SpineDType::kFloat32) {
                    auto * bias_src = reinterpret_cast<float *>(bias_ptr);
                    for (int64_t nidx = 0; nidx < group_out_channels; nidx++) {
                        bias[nidx] = bias_src[nidx + gidx * group_out_channels] / output_scale;
                    }
                } else {
                    auto * bias_src = reinterpret_cast<_spe_fp16_ *>(bias_ptr);
                    for (int64_t nidx = 0; nidx < group_out_channels; nidx++) {
                        bias[nidx] = static_cast<float>(bias_src[nidx + gidx * group_out_channels]) / output_scale;
                    }
                }
            }
        }
    } else if (bias_ptr && epilogue_args->parameters.AddBias.bias) {
        auto * bias = epilogue_args->parameters.AddBias.bias;
        for (int64_t gidx = 0; gidx < group; gidx++, bias += group_out_channels) {
            if (bias_type == SpineDType::kFloat32) {
                auto * bias_src = reinterpret_cast<float *>(bias_ptr);
                for (int64_t nidx = 0; nidx < group_out_channels; nidx++) {
                    bias[nidx] = bias_src[nidx + gidx * group_out_channels];
                }
            } else {
                auto * bias_src = reinterpret_cast<_spe_fp16_ *>(bias_ptr);
                for (int64_t nidx = 0; nidx < group_out_channels; nidx++) {
                    bias[nidx] = static_cast<float>(bias_src[nidx + gidx * group_out_channels]);
                }
            }
        }
    }
}

void SpineConvTransposeNDDispatchMMT4D::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                 SpineOperator *                   operator_impl_raw) {
    SpineDenseDispatch::Dispatch(subgraph_executor, operator_impl_raw);
    SpineConvNDDispatchBase::SetConvNDParams(subgraph_executor, operator_impl_raw);

    auto * operator_impl      = static_cast<SpineConvTransposeOperator *>(operator_impl_raw);
    auto & feature_tensor_pkg = operator_impl->GetInputTensor(0);
    auto & weight_tensor_pkg  = operator_impl->GetInputTensor(1);
    auto & output_tensor_pkg  = operator_impl->GetOutputTensor(0);

    auto & weight_shape  = weight_tensor_pkg.tensor->tensor_info.shape;
    auto & feature_shape = feature_tensor_pkg.tensor->tensor_info.shape;
    auto   feature_type  = feature_tensor_pkg.tensor->tensor_info.data_type;
    auto   output_type   = output_tensor_pkg.tensor->tensor_info.data_type;
    auto   weight_type   = weight_tensor_pkg.tensor->tensor_info.data_type;

    // Spec ConvTranspose Attrs
    group_in_channels  = weight_shape[0] / group;
    group_out_channels = weight_shape[1];

    // [n, h, w, gi] -> [n, h, w, k, go]
    gemm_k = group_in_channels;
    gemm_n = kernel_element_size * group_out_channels;

    auto & output_pads = operator_impl->GetOutputPadding();
    std::copy(output_pads.begin(), output_pads.end(), format_output_pads.begin());

    InitDenseQuantParameters(subgraph_executor, operator_impl, group, false);

    SpineGemmDispatchMMT4D::SetMMT4DKernelConfig(subgraph_executor, operator_impl);

    InitDenseEpilogue(subgraph_executor, operator_impl, group);
    auto * epilogue_args =
        reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(operator_impl->GetKernelEpilogue());
    SetActivationEpilogue(subgraph_executor, operator_impl_raw, epilogue_args);
    SetPadBuffer(feature_tensor_pkg);

    auto * weight_src_data = reinterpret_cast<int8_t *>(weight_tensor_pkg.tensor->GetBufferRaw());
    // group group_ic group_oc k -> group k group_oc group_ic
    subgraph_executor.AllocateWorkspaceBuffer(group * gemm_n * gemm_k * b_byte_size);
    auto * weight_src_data_temp = reinterpret_cast<int8_t *>(subgraph_executor.GetWorkspaceBuffer());
    if (weight_type == SpineDType::kInt8) {
        SpineReorderConvTransposeFilter<int8_t>(weight_src_data, weight_src_data_temp, group, group_in_channels,
                                                group_out_channels, kernel_element_size);
    } else if (weight_type == SpineDType::kFloat16) {
        SpineReorderConvTransposeFilter<_spe_fp16_>((_spe_fp16_ *) weight_src_data, (_spe_fp16_ *) weight_src_data_temp,
                                                    group, group_in_channels, group_out_channels, kernel_element_size);
    } else if (weight_type == SpineDType::kFloat32) {
        SpineReorderConvTransposeFilter<float>((float *) weight_src_data, (float *) weight_src_data_temp, group,
                                               group_in_channels, group_out_channels, kernel_element_size);
    }

    weight_src_data          = weight_src_data_temp;
    auto * bias_tensor_pkg   = operator_impl->InputTensorCount() > 2 ? &(operator_impl->GetInputTensor(2)) : nullptr;
    auto * binary_tensor_pkg = operator_impl->InputTensorCount() > 3 ? &(operator_impl->GetInputTensor(3)) : nullptr;
    SetDenseEpilogue(nullptr, feature_tensor_pkg, weight_tensor_pkg, output_tensor_pkg, bias_tensor_pkg,
                     binary_tensor_pkg, weight_src_data, group, epilogue_args);

    uint64_t   pack_zp_temp  = 0;
    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    if (weight_type == SpineDType::kInt8) {
        *(reinterpret_cast<int8_t *>(&pack_zp_temp)) = weight_tensor_pkg.zero_point_value;
        pack_b_function = mlir::speir::spekernel::get_spe_pack_function(core_info_u64, b_byte_size, b_byte_size, nb, kb,
                                                                        false, false);
    } else if (weight_type == SpineDType::kFloat16) {
        *(reinterpret_cast<_spe_fp16_ *>(&pack_zp_temp)) = (_spe_fp16_) 0.0f;
        if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX100) {
            pack_b_function = mlir::speir::spekernel::get_spe_pack_function(core_info_u64, b_byte_size, b_byte_size, nb,
                                                                            kb, true, false);
        } else if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100) {
            pack_b_function = mlir::speir::spekernel::get_spe_pack_function(core_info_u64, b_byte_size, b_byte_size, nb,
                                                                            kb, false, false);
        } else {
            SPINE_THROW_EX("unknown arch 0x{:x}.", (uint16_t) subgraph_executor.GetCoreArchID());
        }
    } else if (weight_type == SpineDType::kFloat32) {
        *(reinterpret_cast<float *>(&pack_zp_temp)) = 0.0f;
        if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX100 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100) {
            pack_b_function = mlir::speir::spekernel::get_spe_pack_function(core_info_u64, b_byte_size, b_byte_size, nb,
                                                                            kb, true, false);
        } else {
            SPINE_THROW_EX("unknown arch 0x{:x}.", (uint16_t) subgraph_executor.GetCoreArchID());
        }
    } else {
        SPINE_THROW_EX("weight dtype {0} not implemented.", ::spacemit::core::SpineDTypeToString(weight_type));
    }

    {
        const int64_t weight_src_stride_0 = gemm_k * b_byte_size;
        for (int64_t gidx = 0; gidx < group; ++gidx, b_block_ptr.Advance(b_block_ptr.Dim(0), 0)) {
            int64_t weight_src_offset = (gidx * gemm_n) * weight_src_stride_0;
            pack_b_function(weight_src_data, weight_src_offset, { weight_src_stride_0, b_byte_size },
                            b_block_ptr.GetRawPtr(), 0, { b_block_ptr.Stride(0), b_block_ptr.Stride(1) },
                            { gemm_n, gemm_k }, { b_block_ptr.Dim(0), b_block_ptr.Dim(1), nb, kb }, &pack_zp_temp);
        }
        b_block_ptr.Reset();
    }

    pack_function =
        mlir::speir::spekernel::get_spe_pack_function(core_info_u64, a_byte_size, a_byte_size, mb, kb, false, false);

    if ((operator_impl->IsStaticQuantized() || operator_impl->IsDynamicQuantized())) {
        col2im_type      = SpineDType::kInt32;
        col2im_byte_size = ::spacemit::core::SpineDTypeToBytes(col2im_type);
        if (feature_type == SpineDType::kInt8 && weight_type == SpineDType::kInt8) {
            kernel_function = mlir::speir::spekernel::get_spe_mmt4d_quantize_function(
                core_info_u64, typeid(int8_t), typeid(int8_t), typeid(int32_t), { mb, nb, kb }, false,
                EPILOGUE_TYPE_NONE);
            if (operator_impl->IsStaticQuantized()) {
                col2im_nwc_function = mlir::speir::spekernel::get_spe_col2im_nwc_function(
                    core_info_u64, typeid(int32_t), typeid(int8_t), kernel_rank,
                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
            } else {
                col2im_nwc_function = mlir::speir::spekernel::get_spe_col2im_nwc_function(
                    core_info_u64, typeid(int32_t), typeid(float), kernel_rank,
                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
            }
        } else {
            SPINE_THROW_EX("feature dtype {0} not implemented for quantize.",
                           ::spacemit::core::SpineDTypeToString(feature_type));
        }
    } else if (feature_type == SpineDType::kFloat16 && weight_type == SpineDType::kFloat16) {
        col2im_type      = SpineDType::kFloat16;
        col2im_byte_size = ::spacemit::core::SpineDTypeToBytes(col2im_type);
        if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX100) {
            kernel_function = mlir::speir::spekernel::get_spe_mmt4d_transb_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { mb, nb, kb }, false,
                EPILOGUE_TYPE_NONE);
        } else if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100) {
            kernel_function = mlir::speir::spekernel::get_spe_mmt4d_function(core_info_u64, typeid(_spe_fp16_),
                                                                             typeid(_spe_fp16_), typeid(_spe_fp16_),
                                                                             { mb, nb, kb }, false, EPILOGUE_TYPE_NONE);
        } else {
            SPINE_THROW_EX("unknown arch 0x{:x}.", (uint16_t) subgraph_executor.GetCoreArchID());
        }
        col2im_nwc_function = mlir::speir::spekernel::get_spe_col2im_nwc_function(
            core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), kernel_rank, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    } else if (feature_type == SpineDType::kFloat32 && weight_type == SpineDType::kFloat32) {
        col2im_type      = SpineDType::kFloat32;
        col2im_byte_size = ::spacemit::core::SpineDTypeToBytes(col2im_type);
        if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX100 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100) {
            kernel_function = mlir::speir::spekernel::get_spe_mmt4d_transb_function(
                core_info_u64, typeid(float), typeid(float), typeid(float), { mb, nb, kb }, false, EPILOGUE_TYPE_NONE);
        } else {
            SPINE_THROW_EX("unknown arch 0x{:x}.", (uint16_t) subgraph_executor.GetCoreArchID());
        }
        col2im_nwc_function = mlir::speir::spekernel::get_spe_col2im_nwc_function(
            core_info_u64, typeid(float), typeid(float), kernel_rank, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    } else {
        SPINE_THROW_EX("feature dtype {0} and weight dtype {1} not implemented for convtranspose nd.",
                       ::spacemit::core::SpineDTypeToString(feature_type),
                       ::spacemit::core::SpineDTypeToString(weight_type));
    }
}

void SpineConvTransposeNDDispatchMMT4D::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                   SpineOperator *                   operator_impl_raw) {
    auto *        operator_impl = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto &        feature_shape = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    auto &        weight_shape  = operator_impl->GetInputTensor(1).tensor->tensor_info.shape;
    auto &        output_shape  = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;
    const int64_t output_reduce_size =
        ::spacemit::core::ShapeSize(output_shape.begin() + 1, output_shape.begin() + kernel_rank + 1);
    const int64_t input_reduce_size =
        ::spacemit::core::ShapeSize(feature_shape.begin() + 1, feature_shape.begin() + kernel_rank + 1);
    const int64_t batch_size = feature_shape[0];
    gemm_m                   = input_reduce_size * batch_size;

    std::copy(feature_shape.begin() + 1, feature_shape.begin() + kernel_rank + 1, input_image_shape.begin());
    std::copy(output_shape.begin() + 1, output_shape.begin() + kernel_rank + 1, output_image_shape.begin());

    int64_t thread_num = GetThreadNum(subgraph_executor);
    if (group > 1) {
        thread_num          = 1;
        convnd_group_thread = thread_num;
    } else {
        convnd_group_thread = 1;
    }
    SetMMT4DTile(subgraph_executor, operator_impl_raw, gemm_m, thread_num);

    // for col2im
    subgraph_executor.AllocateWorkspaceBuffer(group * gemm_m * gemm_n * sizeof(float));

    auto n_loop = ::spacemit::utils::ceil_divide(gemm_n, gemm_n_tile * gemm_n_thread);

    if (n_loop > 1) {
        gemm_block_function =
            ComputeMMT4DBlockThreaded<SpineConvTransposeNDDispatchMMT4D, MMT4DPrologueBase, MMT4DScheduleType::NM>;
    } else {
        gemm_block_function =
            ComputeMMT4DBlockThreaded<SpineConvTransposeNDDispatchMMT4D, MMT4DPrologueBase, MMT4DScheduleType::MN>;
    }
}

bool SpineConvTransposeNDDispatchMMT4D::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                SpineOperator *                   operator_impl_raw) {
    auto * operator_impl = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & kernel_shape  = operator_impl->KernelShape();
    auto & strides       = operator_impl->Strides();
    auto & dilations     = operator_impl->Dilations();
    auto   group         = operator_impl->Group();

    if (!operator_impl->GetInputTensor(1).tensor->IsConstant()) {
        return false;
    }

    return true;
}

void SpineConvTransposeNDDispatchMMT4D::operator()(SpineComputeContext *       context,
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

    auto ith = context->tid;
    auto nth = context->tnum;

    CopyEpilogueToTCM(context, epilogue_args);

    if (dynamic_quantized) {
        DynamicQuantizeInputUpdate(context, input_tensors, input_tensor_size);
    }

    auto & a_tensor_pkg = input_tensors[0];
    auto & b_tensor_pkg = input_tensors[1];
    auto & c_tensor_pkg = output_tensors[0];

    auto & input_shape  = a_tensor_pkg.tensor->tensor_info.shape;
    auto & output_shape = c_tensor_pkg.tensor->tensor_info.shape;

    const int64_t input_reduce_size =
        ::spacemit::core::ShapeSize(input_shape.begin() + 1, input_shape.begin() + kernel_rank + 1);
    const int64_t output_reduce_size =
        ::spacemit::core::ShapeSize(output_shape.begin() + 1, output_shape.begin() + kernel_rank + 1);

    // batch, image_size, in_channels
    // batch, image_size, out_channels
    const int64_t batch_size     = output_shape[0];
    const int64_t output_channel = output_shape[output_shape.size() - 1];

    auto * a_ptr = a_tensor_pkg.tensor->GetBuffer<int8_t>();
    auto * c_ptr = c_tensor_pkg.tensor->GetBuffer<int8_t>();

    auto nc = ::spacemit::utils::ceil_divide(gemm_n, nb);

    auto per_thread_m = ::spacemit::utils::ceil_divide(gemm_m, gemm_m_thread);
    auto per_thread_n = ::spacemit::utils::ceil_divide(nc, gemm_n_thread) * nb;
    auto per_thread_g = ::spacemit::utils::ceil_divide(group, convnd_group_thread);

    auto threaded_m_start = (ith % gemm_m_thread) * per_thread_m;
    auto threaded_m_end   = std::min(threaded_m_start + per_thread_m, gemm_m);

    auto threaded_n_start = (ith % gemm_n_thread) * per_thread_n;
    auto threaded_n_end   = std::min(threaded_n_start + per_thread_n, gemm_n);

    auto threaded_g_start = (ith % convnd_group_thread) * per_thread_g;
    auto threaded_g_end   = std::min(threaded_g_start + per_thread_g, group);

    auto threaded_m_tile = threaded_m_end - threaded_m_start;
    auto threaded_n_tile = threaded_n_end - threaded_n_start;
    auto threaded_g_tile = threaded_g_end - threaded_g_start;

    auto * workspace_buffer = reinterpret_cast<int8_t *>(context->GetWorkspaceBuffer());

    if (dynamic_quantized) {
        SetDenseEpilogue(context, a_tensor_pkg, b_tensor_pkg, c_tensor_pkg,
                         input_tensor_size > 2 ? &(input_tensors[2]) : nullptr, nullptr, nullptr, group, epilogue_args);
        context->LocalBarrier();
    }

    // n h w ic -> g * (n h w) * (k oc)

    auto cols_sum_ptr = (intptr_t) epilogue_args->parameters.MMT4D.cols_sum;
    if (threaded_g_start > 0 && cols_sum_ptr != 0) {
        cols_sum_ptr += threaded_g_start * nc * epilogue_args->parameters.MMT4D.cols_sum_stride_0;
    }
    for (int64_t gi = threaded_g_start; gi < threaded_g_end; gi++) {
        if (cols_sum_ptr != 0) {
            epilogue_args->parameters.MMT4D.cols_sum = reinterpret_cast<int32_t *>(cols_sum_ptr);
            cols_sum_ptr += nc * epilogue_args->parameters.MMT4D.cols_sum_stride_0;
        }

        auto threaded_a_block_ptr =
            makeBlockPtr<2>(a_tensor_pkg.tensor->tensor_info.data_type, a_ptr + gi * group_in_channels * a_byte_size,
                            input_reduce_size * batch_size, in_channels, in_channels * a_byte_size, a_byte_size);

        auto threaded_b_block_ptr = b_block_ptr;
        threaded_b_block_ptr.Advance(threaded_n_start / nb + gi * threaded_b_block_ptr.Dim(0), 0);
        threaded_b_block_ptr.SetAddress(threaded_b_block_ptr.GetRawPtr());

        auto threaded_col_c_block_ptr =
            makeBlockPtr<2>(col2im_type, workspace_buffer + gi * gemm_m * gemm_n * col2im_byte_size, gemm_m, gemm_n,
                            gemm_n * col2im_byte_size, col2im_byte_size);

        threaded_col_c_block_ptr.Advance(threaded_m_start, threaded_n_start);
        threaded_col_c_block_ptr.SetAddress(threaded_col_c_block_ptr.GetRawPtr());

        threaded_a_block_ptr.Advance(threaded_m_start, 0);
        threaded_a_block_ptr.SetAddress(threaded_a_block_ptr.GetRawPtr());

        gemm_block_function(context, this, threaded_a_block_ptr, threaded_b_block_ptr, threaded_col_c_block_ptr,
                            threaded_m_start, threaded_m_end, threaded_n_start, threaded_n_end, prologue, epilogue_args,
                            nullptr);
    }

    context->LocalBarrier();

    int64_t col2im_thread          = convnd_group_thread == 1 ? nth : 1;
    int64_t per_thread_output_size = ::spacemit::utils::ceil_divide(output_reduce_size, col2im_thread);
    auto    threaded_out_start     = (ith % col2im_thread) * per_thread_output_size;
    auto    threaded_out_end       = std::min(threaded_out_start + per_thread_output_size, output_reduce_size);

    // g * (n h w) * (k oc)
    if (threaded_g_start > 0) {
        epilogue_args->Advance(0, threaded_g_start * group_out_channels, 0);
    }
    if (threaded_out_end > threaded_out_start) {
        for (int64_t gi = threaded_g_start; gi < threaded_g_end;
             gi++, epilogue_args->Advance(0, group_out_channels, 0)) {
            for (int64_t bi = 0; bi < batch_size; bi++) {
                SPINE_KERNEL_DEBUG_PROFILE(
                    col2im_nwc_function(
                        workspace_buffer + (gi * gemm_m + bi * input_reduce_size) * gemm_n * col2im_byte_size,
                        group_out_channels, output_channel, output_image_shape.data(), format_kernel_shape.data(),
                        format_strides.data(), format_dilations.data(), format_pads.data(), kernel_rank,
                        threaded_out_start, threaded_out_end - threaded_out_start,
                        c_ptr + gi * group_out_channels * c_byte_size +
                            (bi * output_reduce_size + threaded_out_start) * output_channel * c_byte_size,
                        pad_buffer, epilogue_args),
                    "col2im", context, context->tid,
                    { "co2im_size", std::to_string(threaded_out_end - threaded_out_start) });
            }
        }
    }
}

}  // namespace spacemit::operators
