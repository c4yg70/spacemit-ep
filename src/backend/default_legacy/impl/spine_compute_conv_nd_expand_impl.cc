// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/impl/spine_compute_conv_nd_expand_impl.h"

#include "backend/default_legacy/impl/spine_compute_dense_analysis.h"
#include "backend/default_legacy/impl/spine_compute_dense_schedule_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_dense_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;

namespace {
struct ConvNDExpandPrologueBase : MMT4DPrologueBase {
    static void Im2ColPackTransform(SpineComputeContext *     context,
                                    SpineConvNDDispatchBase * dispatch_raw,
                                    BlockPtr<2> &             a_block_ptr,
                                    BlockPtr<2> &             im2col_a_packed_block_ptr,
                                    int64_t                   mi,
                                    int64_t                   mtile) {
        auto * dispatch = static_cast<SpineConvNDExpandDispatchMMT4D *>(dispatch_raw);
        // TransposeExpand has already materialized the spatial padding.
        dispatch->im2col_pack_function(
            a_block_ptr.GetRawPtr(), 0,
            { a_block_ptr.Stride(0) * dispatch->input_image_shape[1], a_block_ptr.Stride(0) },
            im2col_a_packed_block_ptr.GetRawPtr(), 0,
            { im2col_a_packed_block_ptr.Stride(0), im2col_a_packed_block_ptr.Stride(1) },
            dispatch->input_image_shape.data(), dispatch->output_image_shape.data(), 0, 0, 0, 0, mi, mtile,
            dispatch->pad_buffer);
    }
};

}  // namespace

void SpineConvNDExpandDispatchMMT4D::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                              SpineOperator *                   operator_impl_raw) {
    SpineDenseDispatch::Dispatch(subgraph_executor, operator_impl_raw);
    SpineConvNDDispatchBase::SetConvNDParams(subgraph_executor, operator_impl_raw);

    auto * operator_impl      = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & feature_tensor_pkg = operator_impl->GetInputTensor(0);
    auto & weight_tensor_pkg  = operator_impl->GetInputTensor(1);
    auto & output_tensor_pkg  = operator_impl->GetOutputTensor(0);

    auto & weight_shape  = weight_tensor_pkg.tensor->tensor_info.shape;
    auto & feature_shape = feature_tensor_pkg.tensor->tensor_info.shape;
    auto   feature_type  = feature_tensor_pkg.tensor->tensor_info.dtype;
    auto   output_type   = output_tensor_pkg.tensor->tensor_info.dtype;
    auto   weight_type   = weight_tensor_pkg.tensor->tensor_info.dtype;

    InitDenseQuantParameters(subgraph_executor, operator_impl, group, true);

    SpineGemmDispatchMMT4D::SetMMT4DKernelConfig(subgraph_executor, operator_impl);

    // for gemm k expand
    const int64_t src_kernel_element_size = kernel_element_size;
    const int64_t src_group_in_channels   = group_in_channels;
    expand_kernel_shape[0]                = format_kernel_shape[0];
    expand_kernel_shape[1]                = format_kernel_shape[1];
    expand_kernel_shape[2]                = 0;

    group_in_channels = feature_shape[feature_shape.size() - 1];
    if ((group_in_channels * expand_kernel_shape[1]) % kb != 0) {
        expand_kernel_shape[1] = ::spacemit::utils::ceil_align(expand_kernel_shape[1], int64_t{ 4 });
    }
    kernel_element_size = expand_kernel_shape[0] * expand_kernel_shape[1];
    gemm_k              = kernel_element_size * group_in_channels;

    InitDenseEpilogue(subgraph_executor, operator_impl, group);
    auto * epilogue_args =
        reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(operator_impl->GetKernelEpilogue());
    SetActivationEpilogue(subgraph_executor, operator_impl_raw, epilogue_args);
    SetPadBuffer(feature_tensor_pkg);

    auto * weight_src_data = reinterpret_cast<int8_t *>(weight_tensor_pkg.tensor->GetBufferRaw());
    if (weight_type == core::dtype::kInt8) {
        int8_t weight_zp_s8 = (int8_t) (weight_tensor_pkg.zero_point_value);
        subgraph_executor.AllocateWorkspaceBuffer(group * group_out_channels * group_in_channels * kernel_element_size *
                                                  b_byte_size);
        auto * weight_src_data_temp = reinterpret_cast<int8_t *>(subgraph_executor.GetWorkspaceBuffer());
        SpineReorderConv2DFilter<int8_t>(weight_src_data, weight_src_data_temp, group * group_out_channels,
                                         src_group_in_channels, format_kernel_shape[0], format_kernel_shape[1],
                                         expand_kernel_shape[1] - format_kernel_shape[1],
                                         group_in_channels - src_group_in_channels, weight_zp_s8);
        weight_src_data = weight_src_data_temp;
    } else {
        throw std::invalid_argument("not support weight type " + ::spacemit::core::DTypeName(weight_type));
    }

    auto * bias_tensor_pkg   = operator_impl->InputTensorCount() > 2 ? &(operator_impl->GetInputTensor(2)) : nullptr;
    auto * binary_tensor_pkg = operator_impl->InputTensorCount() > 3 ? &(operator_impl->GetInputTensor(3)) : nullptr;
    SetDenseEpilogue(nullptr, feature_tensor_pkg, weight_tensor_pkg, output_tensor_pkg, bias_tensor_pkg,
                     binary_tensor_pkg, weight_src_data, group, epilogue_args);

    uint64_t   pack_zp_temp  = 0;
    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();

    if (weight_type == core::dtype::kInt8) {
        *(reinterpret_cast<int8_t *>(&pack_zp_temp)) = weight_tensor_pkg.zero_point_value;
        pack_b_function = mlir::speir::spekernel::get_spe_pack_function(core_info_u64, b_byte_size, b_byte_size, nb, kb,
                                                                        false, false);
    } else if (weight_type == core::dtype::kFloat16) {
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
    } else if (weight_type == core::dtype::kFloat32) {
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
        SPINE_THROW_EX("weight dtype {0} not implemented.", ::spacemit::core::DTypeName(weight_type));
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
    im2col_function      = mlir::speir::spekernel::get_spe_im2col_function(core_info_u64, a_byte_size, kernel_rank);
    im2col_pack_function = mlir::speir::spekernel::get_spe_im2col_pack_2d_function(
        core_info_u64, a_byte_size, a_byte_size, mb, kb, { expand_kernel_shape[0], expand_kernel_shape[1] },
        { format_strides[0], format_strides[1] }, { format_dilations[0], format_dilations[1] });

    if (operator_impl->IsStaticQuantized() || operator_impl->IsDynamicQuantized()) {
        if (feature_type == core::dtype::kInt8 && weight_type == core::dtype::kInt8) {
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
                kernel_function = mlir::speir::spekernel::get_spe_mmt4d_quantize_function(
                    core_info_u64, typeid(int8_t), typeid(int8_t), typeid(int8_t), { mb, nb, kb }, false,
                    epilogue_type);
            }
        } else {
            throw std::invalid_argument("unsupport float infer");
        }
    } else {
        throw std::invalid_argument("unsupport float infer");
    }
};

bool SpineConvNDExpandDispatchMMT4D::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                             SpineOperator *                   operator_impl_raw) {
    auto * operator_impl = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & kernel_shape  = operator_impl->KernelShape();
    auto & strides       = operator_impl->Strides();
    auto & dilations     = operator_impl->Dilations();
    auto   group         = operator_impl->Group();

    if (!operator_impl->GetInputTensor(1).tensor->IsConstant()) {
        return false;
    }

    // TODO For More Limitation
    if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA60 ||
        subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX60 ||
        subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX100 ||
        subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100) {
        if (operator_impl->IsStaticQuantized() || operator_impl->IsDynamicQuantized()) {
            // 7X7 s2, 6x6 s2, 3x3 s2
            if (kernel_shape.size() == 2 &&
                std::all_of(kernel_shape.begin(), kernel_shape.end(),
                            [](const int64_t ki) { return ki == 7 || ki == 6 || ki == 3; }) &&
                std::all_of(strides.begin(), strides.end(), [](const int64_t si) { return si == 2; }) &&
                std::all_of(dilations.begin(), dilations.end(), [](const int64_t di) { return di == 1; }) &&
                group == 1) {
                return true;
            }
        }
    }

    return false;
};

void SpineConvNDExpandDispatchMMT4D::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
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

    std::copy(feature_shape.begin() + 1, feature_shape.begin() + kernel_rank + 1, input_image_shape.begin());
    std::copy(output_shape.begin() + 1, output_shape.begin() + kernel_rank + 1, output_image_shape.begin());

    SetMMT4DTile(subgraph_executor, operator_impl_raw, gemm_m, thread_num);
    gemm_m_tile = (gemm_m_tile / output_image_shape[1]) * output_image_shape[1];
    gemm_m_tile = std::max(gemm_m_tile, output_image_shape[1]);

    if (with_im2col) {
        subgraph_executor.AllocateWorkspaceBuffer(group * gemm_m * gemm_k * a_byte_size);
    }

    gemm_block_function =
        ComputeMMT4DBlockThreaded<SpineConvNDExpandDispatchMMT4D, ConvNDExpandPrologueBase, MMT4DScheduleType::MN>;
    with_im2col_in_kernel = true;
}

}  // namespace spacemit::operators
