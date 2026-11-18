// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/impl/spine_compute_conv_nd_impl.h"

#include "backend/default_legacy/impl/spine_compute_dense_schedule_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_dense_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

namespace {
struct ConvNDPrologueBase : MMT4DPrologueBase {
    static void Im2ColTransform(SpineComputeContext *      context,
                                SpineConvNDDispatchMMT4D * dispatch,
                                BlockPtr<2> &              a_block_ptr,
                                BlockPtr<2> &              im2col_a_block_ptr,
                                int64_t                    mi) {
        dispatch->im2col_function(a_block_ptr.GetRawPtr(), dispatch->group_in_channels, dispatch->in_channels,
                                  dispatch->input_image_shape.data(), dispatch->output_image_shape.data(),
                                  dispatch->format_kernel_shape.data(), dispatch->format_strides.data(),
                                  dispatch->format_dilations.data(), dispatch->format_pads.data(),
                                  dispatch->kernel_rank, mi, im2col_a_block_ptr.Dim(0), im2col_a_block_ptr.GetRawPtr(),
                                  dispatch->pad_buffer);
    }
};
}  // namespace

void SpineConvNDDispatchBase::SetConvNDParams(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                              SpineOperator *                   operator_impl_raw) {
    auto * operator_impl      = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & feature_tensor_pkg = operator_impl->GetInputTensor(0);
    auto & weight_tensor_pkg  = operator_impl->GetInputTensor(1);
    auto & output_tensor_pkg  = operator_impl->GetOutputTensor(0);

    auto & weight_shape  = weight_tensor_pkg.tensor->tensor_info.shape;
    auto & feature_shape = feature_tensor_pkg.tensor->tensor_info.shape;
    auto & output_shape  = output_tensor_pkg.tensor->tensor_info.shape;

    auto & kernel_shape = operator_impl->KernelShape();
    auto & strides      = operator_impl->Strides();
    auto & dilations    = operator_impl->Dilations();
    auto & pads         = operator_impl->Pads();

    group               = operator_impl->Group();
    kernel_rank         = weight_shape.size() - 2;
    kernel_element_size = ::spacemit::core::ShapeSize(kernel_shape);
    in_channels         = feature_shape[feature_shape.size() - 1];
    out_channels        = output_shape[output_shape.size() - 1];
    group_in_channels   = weight_shape[1];
    group_out_channels  = weight_shape[0] / group;

    gemm_k = group_in_channels * kernel_element_size;
    gemm_n = group_out_channels;

    std::copy(kernel_shape.begin(), kernel_shape.end(), format_kernel_shape.begin());
    std::copy(strides.begin(), strides.end(), format_strides.begin());
    std::copy(dilations.begin(), dilations.end(), format_dilations.begin());
    std::copy(pads.begin(), pads.end(), format_pads.begin());

    if (std::all_of(kernel_shape.begin(), kernel_shape.end(), [](const int64_t ki) { return ki == 1; }) &&
        std::all_of(strides.begin(), strides.end(), [](const int64_t si) { return si == 1; }) &&
        std::all_of(dilations.begin(), dilations.end(), [](const int64_t di) { return di == 1; }) &&
        std::all_of(pads.begin(), pads.end(), [](const int64_t pi) { return pi == 0; }) && group == 1) {
        with_im2col = false;
    } else {
        with_im2col = true;
    }
}

void SpineConvNDDispatchMMT4D::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                        SpineOperator *                   operator_impl_raw) {
    SpineDenseDispatch::Dispatch(subgraph_executor, operator_impl_raw);
    SpineConvNDDispatchBase::SetConvNDParams(subgraph_executor, operator_impl_raw);

    auto * operator_impl      = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & feature_tensor_pkg = operator_impl->GetInputTensor(0);
    auto & weight_tensor_pkg  = operator_impl->GetInputTensor(1);
    auto & output_tensor_pkg  = operator_impl->GetOutputTensor(0);

    auto & weight_shape  = weight_tensor_pkg.tensor->tensor_info.shape;
    auto & feature_shape = feature_tensor_pkg.tensor->tensor_info.shape;
    auto   feature_type  = feature_tensor_pkg.tensor->tensor_info.data_type;
    auto   output_type   = output_tensor_pkg.tensor->tensor_info.data_type;
    auto   weight_type   = weight_tensor_pkg.tensor->tensor_info.data_type;

    InitDenseQuantParameters(subgraph_executor, operator_impl, group, true);

    SpineGemmDispatchMMT4D::SetMMT4DKernelConfig(subgraph_executor, operator_impl);

    InitDenseEpilogue(subgraph_executor, operator_impl, group);
    auto * epilogue_args =
        reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(operator_impl->GetKernelEpilogue());
    SetActivationEpilogue(subgraph_executor, operator_impl_raw, epilogue_args);
    SetPadBuffer(feature_tensor_pkg);
    auto * bias_tensor_pkg   = operator_impl->InputTensorCount() > 2 ? &(operator_impl->GetInputTensor(2)) : nullptr;
    auto * binary_tensor_pkg = operator_impl->InputTensorCount() > 3 ? &(operator_impl->GetInputTensor(3)) : nullptr;
    SetDenseEpilogue(nullptr, feature_tensor_pkg, weight_tensor_pkg, output_tensor_pkg, bias_tensor_pkg,
                     binary_tensor_pkg, nullptr, group, epilogue_args);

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

    auto * weight_src_data = reinterpret_cast<int8_t *>(weight_tensor_pkg.tensor->GetBufferRaw());
    if (kernel_element_size > 1) {
        // transpose oc ic k -> oc k ic
        subgraph_executor.AllocateWorkspaceBuffer(group * group_out_channels * group_in_channels * kernel_element_size *
                                                  b_byte_size);
        switch (weight_type) {
            case SpineDType::kInt8:
                {
                    auto * weight_src_data_temp = reinterpret_cast<int8_t *>(subgraph_executor.GetWorkspaceBuffer());
                    SpineReorderConvFilter<int8_t>(weight_src_data, weight_src_data_temp, group * group_out_channels,
                                                   group_in_channels, kernel_element_size);
                    weight_src_data = (int8_t *) weight_src_data_temp;
                }
                break;
            case SpineDType::kFloat16:
                {
                    auto * weight_src_data_temp =
                        reinterpret_cast<_spe_fp16_ *>(subgraph_executor.GetWorkspaceBuffer());
                    SpineReorderConvFilter<_spe_fp16_>((const _spe_fp16_ *) weight_src_data, weight_src_data_temp,
                                                       group * group_out_channels, group_in_channels,
                                                       kernel_element_size);
                    weight_src_data = (int8_t *) weight_src_data_temp;
                }
                break;
            case SpineDType::kFloat32:
                {
                    auto * weight_src_data_temp = reinterpret_cast<float *>(subgraph_executor.GetWorkspaceBuffer());
                    SpineReorderConvFilter<float>((const float *) weight_src_data, weight_src_data_temp,
                                                  group * group_out_channels, group_in_channels, kernel_element_size);
                    weight_src_data = (int8_t *) weight_src_data_temp;
                }
                break;
            default:
                break;
        }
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

    im2col_function = mlir::speir::spekernel::get_spe_im2col_function(core_info_u64, a_byte_size, kernel_rank);
    pack_function =
        mlir::speir::spekernel::get_spe_pack_function(core_info_u64, a_byte_size, a_byte_size, mb, kb, false, false);

    // TODO Hardcode for now
    if (a_byte_size == c_byte_size) {
        repack_function = mlir::speir::spekernel::get_spe_repack_function(core_info_u64, a_byte_size, mb, kb);
    }

    if ((operator_impl->IsStaticQuantized() || operator_impl->IsDynamicQuantized())) {
        if (feature_type == SpineDType::kInt8 && weight_type == SpineDType::kInt8) {
            size_t epilogue_type = (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);
            if (operator_impl->IsDynamicQuantized()) {
                if (fp16_epilogue) {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_DEQUANT) |
                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_ADD_BIAS);
                } else {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::DEQUANT) |
                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS);
                }

                kernel_function = mlir::speir::spekernel::get_spe_mmt4d_quantize_function(
                    core_info_u64, typeid(int8_t), typeid(int8_t), typeid(float), { mb, nb, kb }, false, epilogue_type);
            } else if (operator_impl->IsStaticQuantized()) {
                if (fp16_epilogue) {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_REQUANT) |
                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_ADD_BIAS);
                } else {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::REQUANT) |
                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS);
                }

                if (fused_with_binary == 1) {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::InplaceADD);
                }

                if (operator_impl->ActivationType() == "Swish") {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::Swish);
                }

                kernel_repack_function = mlir::speir::spekernel::get_spe_mmt4d_repack_quantize_function(
                    core_info_u64, typeid(int8_t), typeid(int8_t), typeid(int8_t), { mb, nb, kb }, epilogue_type);

                kernel_function = mlir::speir::spekernel::get_spe_mmt4d_quantize_function(
                    core_info_u64, typeid(int8_t), typeid(int8_t), typeid(int8_t), { mb, nb, kb }, false,
                    epilogue_type);
            }
        } else {
            SPINE_THROW_EX("feature dtype {0} not implemented for quantize.",
                           ::spacemit::core::SpineDTypeToString(feature_type));
        }
    } else if (feature_type == SpineDType::kFloat16 && weight_type == SpineDType::kFloat16) {
        size_t epilogue_type = 0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip;
        epilogue_type        = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS);

        const auto & activation_type = operator_impl->ActivationType();
        if (activation_type == "LeakyRelu") {
            epilogue_type |= (0x01 << mlir::speir::spekernel::spe_epilogue_type::LeakyRelu);
        }

        if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX100) {
            kernel_function = mlir::speir::spekernel::get_spe_mmt4d_transb_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { mb, nb, kb }, false,
                epilogue_type);
        } else if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100) {
            kernel_function = mlir::speir::spekernel::get_spe_mmt4d_function(core_info_u64, typeid(_spe_fp16_),
                                                                             typeid(_spe_fp16_), typeid(_spe_fp16_),
                                                                             { mb, nb, kb }, false, epilogue_type);
        } else {
            SPINE_THROW_EX("unknown arch 0x{:x}.", (uint16_t) subgraph_executor.GetCoreArchID());
        }
    } else if (feature_type == SpineDType::kFloat32 && weight_type == SpineDType::kFloat32) {
        size_t epilogue_type = 0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip;
        epilogue_type        = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS);

        const auto & activation_type = operator_impl->ActivationType();
        if (activation_type == "LeakyRelu") {
            epilogue_type |= (0x01 << mlir::speir::spekernel::spe_epilogue_type::LeakyRelu);
        }

        if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX100 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100) {
            kernel_function = mlir::speir::spekernel::get_spe_mmt4d_transb_function(
                core_info_u64, typeid(float), typeid(float), typeid(float), { mb, nb, kb }, false, epilogue_type);
        } else {
            SPINE_THROW_EX("unknown arch 0x{:x}.", (uint16_t) subgraph_executor.GetCoreArchID());
        }
    } else {
        SPINE_THROW_EX("feature dtype {0} and weight dtype {1} not implemented for conv nd.",
                       ::spacemit::core::SpineDTypeToString(feature_type),
                       ::spacemit::core::SpineDTypeToString(weight_type));
    }
}

void SpineConvNDDispatchMMT4D::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                          SpineOperator *                   operator_impl_raw) {
    auto *        operator_impl = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto &        feature_shape = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    auto &        weight_shape  = operator_impl->GetInputTensor(1).tensor->tensor_info.shape;
    auto &        output_shape  = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;
    const int64_t output_reduce_size =
        ::spacemit::core::ShapeSize(output_shape.begin() + 1, output_shape.begin() + kernel_rank + 1);
    const int64_t input_reduce_size =
        ::spacemit::core::ShapeSize(feature_shape.begin() + 1, feature_shape.begin() + kernel_rank + 1);
    const int64_t batch_size = output_shape[0];
    gemm_m                   = output_reduce_size * batch_size;

    int64_t thread_num = GetThreadNum(subgraph_executor);
    if (group > 1) {
        thread_num          = 1;
        convnd_group_thread = thread_num;
    } else {
        convnd_group_thread = 1;
    }

    SetMMT4DTile(subgraph_executor, operator_impl_raw, gemm_m, thread_num);

    if (with_im2col) {
        subgraph_executor.AllocateWorkspaceBuffer(group * gemm_m * gemm_k * a_byte_size);
    }

    std::copy(feature_shape.begin() + 1, feature_shape.begin() + kernel_rank + 1, input_image_shape.begin());
    std::copy(output_shape.begin() + 1, output_shape.begin() + kernel_rank + 1, output_image_shape.begin());

    auto n_loop = ::spacemit::utils::ceil_divide(gemm_n, gemm_n_tile * gemm_n_thread);

    if (n_loop > 1) {
        gemm_block_function =
            ComputeMMT4DBlockThreaded<SpineConvNDDispatchMMT4D, MMT4DPrologueBase, MMT4DScheduleType::NM>;
    } else {
        gemm_block_function =
            ComputeMMT4DBlockThreaded<SpineConvNDDispatchMMT4D, MMT4DPrologueBase, MMT4DScheduleType::MN>;
    }
}

bool SpineConvNDDispatchMMT4D::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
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

bool SpineConvNDDispatchMMT4D::SpecialLayout(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                             SpineOperator *                   operator_impl_raw) {
    return operator_impl_raw->IsStaticQuantized() && mb % PACKED_LAYOUT_M == 0 && nb % PACKED_LAYOUT_N == 0 &&
           kernel_repack_function != nullptr && repack_function != nullptr && group == 1;
}

void SpineConvNDDispatchMMT4D::ReCompileLayout(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                               SpineOperator *                   operator_impl_raw) {
    auto * operator_impl     = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & input_tensor_pkg  = operator_impl_raw->GetInputTensor(0);
    auto & output_tensor_pkg = operator_impl_raw->GetOutputTensor(0);
    auto & output_shape      = output_tensor_pkg.tensor->tensor_info.shape;
    auto   output_rank       = output_shape.size();

    if (operator_impl->FusedWithBinary() > 0 &&
        (operator_impl->InputTensorCount() <= 3 || !operator_impl->GetInputTensor(3).tensor ||
         !operator_impl->GetInputTensor(3).tensor->IsPackedLayout())) {
        return;
    }

    auto output_reduce_size = ::spacemit::core::ShapeSize(output_shape.begin(), output_shape.begin() + output_rank - 1);

    auto packed_output_tensor_info =
        OnnxTensorInfo(output_tensor_pkg.tensor->tensor_info.data_type,
                       { ::spacemit::utils::ceil_divide(output_reduce_size, PACKED_LAYOUT_M),
                         ::spacemit::utils::ceil_divide(output_shape[output_shape.size() - 1], PACKED_LAYOUT_N),
                         PACKED_LAYOUT_M, PACKED_LAYOUT_N });

    input_tensor_pkg.use_packed_layout = !with_im2col;

    output_tensor_pkg.tensor->SetPackedLayout(packed_output_tensor_info);
}

void SpineConvNDDispatchMMT4D::ReCompileLayoutPost(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                   SpineOperator *                   operator_impl_raw) {
    auto & input_tensor_pkg  = operator_impl_raw->GetInputTensor(0);
    auto & output_tensor_pkg = operator_impl_raw->GetOutputTensor(0);
    auto & output_shape      = output_tensor_pkg.tensor->tensor_info.shape;

    if (output_tensor_pkg.tensor->IsPackedLayout()) {
        auto output_rank = output_shape.size();

        auto output_reduce_size =
            ::spacemit::core::ShapeSize(output_shape.begin(), output_shape.begin() + output_rank - 1);

        auto packed_output_tensor_info =
            OnnxTensorInfo(output_tensor_pkg.tensor->tensor_info.data_type,
                           { ::spacemit::utils::ceil_divide(output_reduce_size, PACKED_LAYOUT_M),
                             ::spacemit::utils::ceil_divide(output_shape[output_shape.size() - 1], PACKED_LAYOUT_N),
                             PACKED_LAYOUT_M, PACKED_LAYOUT_N });

        output_tensor_pkg.tensor->SetPackedLayout(packed_output_tensor_info);
    }
}

void SpineConvNDDispatchMMT4D::operator()(SpineComputeContext *       context,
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
    const int64_t batch_size = output_shape[0];

    auto * a_ptr = a_tensor_pkg.tensor->GetBuffer<int8_t>();
    auto * c_ptr = c_tensor_pkg.tensor->GetBuffer<int8_t>();

    if (a_tensor_pkg.tensor->IsPackedLayout() && a_tensor_pkg.use_packed_layout) {
        a_ptr = a_tensor_pkg.tensor->GetPackedBuffer<int8_t>();
    }

    if (c_tensor_pkg.tensor->IsPackedLayout()) {
        c_ptr = c_tensor_pkg.tensor->GetPackedBuffer<int8_t>();
    }

    auto mc          = ::spacemit::utils::ceil_divide(gemm_m, mb);
    auto nc          = ::spacemit::utils::ceil_divide(gemm_n, nb);
    auto mtile_count = ::spacemit::utils::ceil_divide(gemm_m, gemm_m_tile);
    auto ntile_count = ::spacemit::utils::ceil_divide(gemm_n, gemm_n_tile);

    // TODO For balance
    auto per_thread_m = ::spacemit::utils::ceil_divide(mtile_count, gemm_m_thread) * gemm_m_tile;
    auto per_thread_n = ::spacemit::utils::ceil_divide(ntile_count, gemm_n_thread) * gemm_n_tile;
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

    auto im2col_outside = with_im2col && !with_im2col_in_kernel;

    // Clear workspace buffer for im2col to avoid uninitialized fp16 values.
    // operator() runs on every thread (SPMD), so let only ith==0 memset the
    // shared buffer, then barrier so the clear finishes before any thread
    // starts writing im2col results into it. Without the barrier a late
    // thread's memset could wipe another thread's already-written im2col data.
    if (im2col_outside && workspace_buffer != nullptr) {
        if (ith == 0) {
            size_t workspace_size = group * gemm_m * gemm_k * a_byte_size;
            std::memset(workspace_buffer, 0, workspace_size);
        }
        context->LocalBarrier();
    }

    if (im2col_outside) {
        schedule::ParallelScheduleForRange<2>(
            ith, nth, { group, gemm_m },
            [&](std::array<std::tuple<int64_t, int64_t>, 2> & range_index_cur, void *) {
                const auto im2col_g_start = std::get<0>(range_index_cur[0]);
                const auto im2col_g_end   = std::get<1>(range_index_cur[0]);

                const auto im2col_m_start = std::get<0>(range_index_cur[1]);
                const auto im2col_m_end   = std::get<1>(range_index_cur[1]);

                auto threaded_a_block_ptr = makeBlockPtr<2>(
                    a_tensor_pkg.tensor->tensor_info.data_type,
                    a_ptr + im2col_m_start / output_reduce_size * input_reduce_size * in_channels * a_byte_size +
                        im2col_g_start * group_in_channels * a_byte_size,
                    input_reduce_size * batch_size, in_channels, input_reduce_size * in_channels * a_byte_size,
                    a_byte_size);

                auto im2col_a_block_ptr = makeBlockPtr<2>(
                    a_tensor_pkg.tensor->tensor_info.data_type,
                    workspace_buffer + (im2col_g_start * gemm_m + im2col_m_start) * gemm_k * a_byte_size,
                    im2col_m_end - im2col_m_start, gemm_k, gemm_k * a_byte_size, a_byte_size);

                for (int64_t gi = im2col_g_start; gi < im2col_g_end;
                     gi++, im2col_a_block_ptr.Advance(gemm_m, 0), threaded_a_block_ptr.Advance(0, group_in_channels)) {
                    auto threaded_a_block_ptr_tmp = threaded_a_block_ptr;
                    auto im2col_a_block_ptr_tmp   = im2col_a_block_ptr;

                    for (int64_t cur_mi = im2col_m_start, batch_id_prev = im2col_m_start / output_reduce_size;
                         cur_mi < im2col_m_end;) {
                        int64_t batch_id        = cur_mi / output_reduce_size;
                        int64_t cur_mi_in_batch = cur_mi % output_reduce_size;
                        int64_t gemm_m_tile     = std::min(im2col_m_end - cur_mi, output_reduce_size - cur_mi_in_batch);

                        im2col_a_block_ptr_tmp.SetDim(0, gemm_m_tile);

                        threaded_a_block_ptr_tmp.Advance(batch_id - batch_id_prev, 0);

                        SPINE_KERNEL_DEBUG_PROFILE(
                            ConvNDPrologueBase::Im2ColTransform(context, this, threaded_a_block_ptr_tmp,
                                                                im2col_a_block_ptr_tmp, cur_mi_in_batch),
                            "im2col", context, context->tid, { "M", std::to_string(gemm_m_tile) });

                        cur_mi += gemm_m_tile;
                        batch_id_prev = batch_id;
                        im2col_a_block_ptr_tmp.Advance(gemm_m_tile, 0);
                    }
                }
            },
            nullptr);
        context->LocalBarrier();
    }

    if (threaded_g_start > 0) {
        epilogue_args->Advance(0, threaded_g_start * nc, 0);
    }
    for (int64_t gi = threaded_g_start; gi < threaded_g_end; gi++, epilogue_args->Advance(0, nc, 0)) {
        if (dynamic_quantized) {
            DynamicQuantizeEpilogueUpdate(context, input_tensors, input_tensor_size, output_tensors, output_tensor_size,
                                          gi, threaded_n_start, threaded_n_end, epilogue_args);
        }

        auto threaded_a_block_ptr =
            makeBlockPtr<2>(a_tensor_pkg.tensor->tensor_info.data_type, a_ptr + gi * group_in_channels * a_byte_size,
                            input_reduce_size, in_channels, in_channels * a_byte_size, a_byte_size);

        if (a_tensor_pkg.tensor->IsPackedLayout() && a_tensor_pkg.use_packed_layout) {
            threaded_a_block_ptr.SetDim(
                0, a_tensor_pkg.tensor->packed_tensor_info.shape[0] * a_tensor_pkg.tensor->packed_tensor_info.shape[2]);
            threaded_a_block_ptr.SetDim(
                1, a_tensor_pkg.tensor->packed_tensor_info.shape[1] * a_tensor_pkg.tensor->packed_tensor_info.shape[3]);

            threaded_a_block_ptr.SetDimStride(0, a_tensor_pkg.tensor->packed_tensor_info.shape[2]);
            threaded_a_block_ptr.SetDimStride(1, a_tensor_pkg.tensor->packed_tensor_info.shape[3]);
            threaded_a_block_ptr.SetStride(0, a_tensor_pkg.tensor->packed_tensor_info.shape[1] *
                                                  a_tensor_pkg.tensor->packed_tensor_info.shape[2] *
                                                  a_tensor_pkg.tensor->packed_tensor_info.shape[3] * a_byte_size);
            threaded_a_block_ptr.SetStride(1, a_tensor_pkg.tensor->packed_tensor_info.shape[2] *
                                                  a_tensor_pkg.tensor->packed_tensor_info.shape[3] * a_byte_size);
        }

        auto threaded_b_block_ptr = b_block_ptr;
        threaded_b_block_ptr.Advance(threaded_n_start / nb + gi * threaded_b_block_ptr.Dim(0), 0);
        threaded_b_block_ptr.SetAddress(threaded_b_block_ptr.GetRawPtr());

        auto threaded_c_block_ptr =
            makeBlockPtr<2>(c_tensor_pkg.tensor->tensor_info.data_type, c_ptr + gi * group_out_channels * c_byte_size,
                            output_reduce_size, out_channels, out_channels * c_byte_size, c_byte_size);

        if (c_tensor_pkg.tensor->IsPackedLayout()) {
            threaded_c_block_ptr.SetDim(
                0, c_tensor_pkg.tensor->packed_tensor_info.shape[0] * c_tensor_pkg.tensor->packed_tensor_info.shape[2]);
            threaded_c_block_ptr.SetDim(
                1, c_tensor_pkg.tensor->packed_tensor_info.shape[1] * c_tensor_pkg.tensor->packed_tensor_info.shape[3]);

            threaded_c_block_ptr.SetDimStride(0, c_tensor_pkg.tensor->packed_tensor_info.shape[2]);
            threaded_c_block_ptr.SetDimStride(1, c_tensor_pkg.tensor->packed_tensor_info.shape[3]);
            threaded_c_block_ptr.SetStride(0, c_tensor_pkg.tensor->packed_tensor_info.shape[1] *
                                                  c_tensor_pkg.tensor->packed_tensor_info.shape[2] *
                                                  c_tensor_pkg.tensor->packed_tensor_info.shape[3] * c_byte_size);
            threaded_c_block_ptr.SetStride(1, c_tensor_pkg.tensor->packed_tensor_info.shape[2] *
                                                  c_tensor_pkg.tensor->packed_tensor_info.shape[3] * c_byte_size);
        }

        threaded_c_block_ptr.Advance(threaded_m_start, threaded_n_start);
        threaded_c_block_ptr.SetAddress(threaded_c_block_ptr.GetRawPtr());

        if (with_im2col) {
            auto im2col_a_block_ptr = makeBlockPtr<2>(a_tensor_pkg.tensor->tensor_info.data_type,
                                                      workspace_buffer + gi * gemm_m * gemm_k * a_byte_size, gemm_m,
                                                      gemm_k, gemm_k * a_byte_size, a_byte_size);
            if (im2col_outside) {
                im2col_a_block_ptr.Advance(threaded_m_start, 0);
                im2col_a_block_ptr.SetAddress(im2col_a_block_ptr.GetRawPtr());

                gemm_block_function(context, this, im2col_a_block_ptr, threaded_b_block_ptr, threaded_c_block_ptr,
                                    threaded_m_start, threaded_m_end, threaded_n_start, threaded_n_end, prologue,
                                    epilogue_args, context->GetWorkspaceBuffer());
            } else {
                gemm_block_function(context, this, threaded_a_block_ptr, threaded_b_block_ptr, threaded_c_block_ptr,
                                    threaded_m_start, threaded_m_end, threaded_n_start, threaded_n_end, prologue,
                                    epilogue_args, im2col_a_block_ptr.GetRawPtr());
            }
        } else {
            threaded_a_block_ptr.Advance(threaded_m_start, 0);
            threaded_a_block_ptr.SetAddress(threaded_a_block_ptr.GetRawPtr());

            gemm_block_function(context, this, threaded_a_block_ptr, threaded_b_block_ptr, threaded_c_block_ptr,
                                threaded_m_start, threaded_m_end, threaded_n_start, threaded_n_end, prologue,
                                epilogue_args, context->GetWorkspaceBuffer());
        }
    }
}

}  // namespace spacemit::operators
