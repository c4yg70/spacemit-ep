// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/impl/spine_compute_conv_2d_impl.h"

#include "backend/default_legacy/impl/spine_compute_conv_2d_schedule_impl.h"
#include "backend/default_legacy/impl/spine_compute_dense_analysis.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_dense_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

namespace {
template <typename T>
void SpineReorderConv2DFilter(MEMREF_ARGDEF_STRIDEN_CXX(T, in, 2),
                              MEMREF_ARGDEF_STRIDEN_CXX(T, out, 2),
                              int64_t mb,
                              int64_t nb,
                              int64_t m,
                              int64_t n,
                              int64_t k,
                              T       pad_val) {
    assert(out_stride[1] == sizeof(T) * k * mb * nb);

    auto * in_data_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_data_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t in_type_stride_0 = in_stride[0] / sizeof(T);
    int64_t in_type_stride_1 = in_stride[1] / sizeof(T);

    for (int64_t m_idx = 0, mc = 0; m_idx < m; m_idx += mb, mc++) {
        int64_t real_mb = std::min(mb, m - m_idx);
        for (int64_t n_idx = 0, nc = 0; n_idx < n; n_idx += nb, nc++) {
            int64_t real_nb = std::min(nb, n - n_idx);

            auto * out_data_temp = reinterpret_cast<T *>(out_data_raw + mc * out_stride[0] + nc * out_stride[1]);

            int64_t src_offset = m_idx * in_stride[0] + n_idx * in_stride[1];

            // [k, mb, nb]
            for (int64_t k_idx = 0; k_idx < k; k_idx++) {
                auto * in_data_temp = reinterpret_cast<T *>(in_data_raw + src_offset + k_idx * sizeof(T));

                int64_t i = 0, j = 0;
                for (; i < real_mb; i++) {
                    j = 0;
                    for (; j < real_nb; j++) {
                        out_data_temp[j + i * nb] = in_data_temp[j * in_type_stride_1];
                    }
                    for (; j < nb; j++) {
                        out_data_temp[j + i * nb] = pad_val;
                    }
                    in_data_temp += in_type_stride_0;
                }

                for (; i < mb; i++) {
                    j = 0;
                    for (; j < nb; j++) {
                        out_data_temp[j + i * nb] = pad_val;
                    }
                }
                out_data_temp += mb * nb;
            }
        }
    }
}
}  // namespace

void SpineConv2DDispatchDirectConv::InitDenseEpilogue(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                      SpineOperator *                   operator_impl,
                                                      int64_t                           group) {
    auto & weight_tensor_pkg         = operator_impl->GetInputTensor(1);
    auto * packed_weight_tensor      = weight_tensor_pkg.tensor;
    auto & packed_weight_tensor_info = packed_weight_tensor->packed_tensor_info;

    const int64_t nc = ::spacemit::utils::ceil_divide(group_out_channels, nb);
    const int64_t kc = ::spacemit::utils::ceil_divide(group_in_channels, kb);

    packed_weight_tensor_info.data_type = weight_tensor_pkg.tensor->tensor_info.data_type;
    packed_weight_tensor_info.shape     = { group, nc, kc, kernel_element_size, nb, kb };

    b_block_ptr.SetDim(0, nc);
    b_block_ptr.SetDim(1, kc);

    b_block_ptr.SetStride(1, kernel_element_size * b_byte_size * kb * nb);
    b_block_ptr.SetStride(0, b_block_ptr.Stride(1) * kc);

    auto is_quantized = operator_impl->IsDynamicQuantized() || operator_impl->IsStaticQuantized();

    const int64_t epilogue_byte_size         = fp16_epilogue && is_quantized ? sizeof(uint16_t) : sizeof(float);
    const int64_t epilogue_item_size         = fp16_epilogue && is_quantized ? 2 : (is_quantized ? 3 : 1);
    const int64_t packed_epilogue_blk_stride = epilogue_byte_size * nb * epilogue_item_size;
    const int64_t packed_weight_size =
        group * b_block_ptr.Dim(0) * (b_block_ptr.Stride(0) + packed_epilogue_blk_stride);

    auto * packd_buffer_alloc = reinterpret_cast<uint8_t *>(
        subgraph_executor.AllocateData(packed_weight_size, ::spacemit::core::SpineMemoryType::MMZ));

    auto * epilogue_args = new mlir::speir::spekernel::spe_epilogue_params_t<float>();
    operator_impl->SetKernelEpilogue(reinterpret_cast<uint8_t *>(epilogue_args));

    if (is_quantized) {
        epilogue_offset[0] = 0;
        epilogue_offset[1] = fp16_epilogue ? 0 : epilogue_offset[0] + nb * epilogue_byte_size;
        epilogue_offset[2] = epilogue_offset[1] + nb * epilogue_byte_size;
    } else {
        epilogue_offset[0] = 0;
        epilogue_offset[1] = 0;
        epilogue_offset[2] = 0;
    }
    // weight
    weight_tensor_pkg.tensor->SetPackedBufferRaw(packd_buffer_alloc, packed_weight_size);
    b_block_ptr.SetAddress(packd_buffer_alloc);

    packd_buffer_alloc += b_block_ptr.Stride(0) * b_block_ptr.Dim(0) * group;

    epilogue_buffer      = packd_buffer_alloc;
    epilogue_buffer_size = packed_epilogue_blk_stride * b_block_ptr.Dim(0) * group;
    // col sum
    epilogue_args->parameters.MMT4D.cols_sum =
        fp16_epilogue ? nullptr : reinterpret_cast<int32_t *>((intptr_t) epilogue_buffer + epilogue_offset[0]);
    epilogue_args->parameters.MMT4D.cols_sum_stride_0 = packed_epilogue_blk_stride;
    epilogue_args->parameters.MMT4D.cols_sum_stride_1 = epilogue_byte_size;
    // scale
    epilogue_args->parameters.ReQuantAndDeQuant.scale =
        reinterpret_cast<float *>((intptr_t) epilogue_buffer + epilogue_offset[1]);
    epilogue_args->parameters.ReQuantAndDeQuant.scale_stride_0 = packed_epilogue_blk_stride;
    epilogue_args->parameters.ReQuantAndDeQuant.scale_stride_1 = epilogue_byte_size;
    // bias
    epilogue_args->parameters.AddBias.bias = reinterpret_cast<float *>((intptr_t) epilogue_buffer + epilogue_offset[2]);
    epilogue_args->parameters.AddBias.bias_stride_0 = packed_epilogue_blk_stride;
    epilogue_args->parameters.AddBias.bias_stride_1 = epilogue_byte_size;
}

void SpineConv2DDispatchDirectConv::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                             SpineOperator *                   operator_impl_raw) {
    SpineDenseDispatch::Dispatch(subgraph_executor, operator_impl_raw);
    SpineConvNDDispatchBase::SetConvNDParams(subgraph_executor, operator_impl_raw);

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

    auto * operator_impl      = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & feature_tensor_pkg = operator_impl->GetInputTensor(0);
    auto & weight_tensor_pkg  = operator_impl->GetInputTensor(1);
    auto & output_tensor_pkg  = operator_impl->GetOutputTensor(0);

    auto & weight_shape  = weight_tensor_pkg.tensor->tensor_info.shape;
    auto & feature_shape = feature_tensor_pkg.tensor->tensor_info.shape;
    auto   feature_type  = feature_tensor_pkg.tensor->tensor_info.data_type;
    auto   output_type   = output_tensor_pkg.tensor->tensor_info.data_type;
    auto   weight_type   = weight_tensor_pkg.tensor->tensor_info.data_type;

    InitDenseQuantParameters(subgraph_executor, operator_impl, group, false);
    if (weight_type == SpineDType::kFloat16) {
        if (vlen == 1024) {
            kb = 8;
            mb = 16;
            nb = 32;
        } else {
            SPINE_THROW_EX("vlen is not supported for over 1024.");
        }
    } else if (weight_type == SpineDType::kInt8) {
        if (vlen == 256) {
            kb = 8;
            mb = 8;
            nb = 16;
        } else if (vlen == 1024) {
            kb = 16;
            mb = 16;
            nb = 32;
        } else {
            kb = 8;
            mb = 8;
            nb = 16;
        }
    } else {
        SPINE_THROW_EX("weight type not s8.");
    }

    SpineConv2DDispatchDirectConv::InitDenseEpilogue(subgraph_executor, operator_impl, group);
    auto * epilogue_args =
        reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(operator_impl->GetKernelEpilogue());
    SetActivationEpilogue(subgraph_executor, operator_impl_raw, epilogue_args);
    SetPadBuffer(feature_tensor_pkg);

    auto * bias_tensor_pkg   = operator_impl->InputTensorCount() > 2 ? &(operator_impl->GetInputTensor(2)) : nullptr;
    auto * binary_tensor_pkg = operator_impl->InputTensorCount() > 3 ? &(operator_impl->GetInputTensor(3)) : nullptr;
    SetDenseEpilogue(nullptr, feature_tensor_pkg, weight_tensor_pkg, output_tensor_pkg, bias_tensor_pkg,
                     binary_tensor_pkg, nullptr, group, epilogue_args);

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();

    pack_slide_function = mlir::speir::spekernel::get_spe_pack_slide_function(core_info_u64, a_byte_size, a_byte_size,
                                                                              mb, kb, false, false);
    pack_slide_shuffle_function = mlir::speir::spekernel::get_spe_pack_slide_shuffle_function(
        core_info_u64, a_byte_size, a_byte_size, mb, kb, false, false);
    pack_function =
        mlir::speir::spekernel::get_spe_pack_function(core_info_u64, a_byte_size, a_byte_size, mb, kb, false, false);
    const int64_t weight_src_stride_0 = gemm_k * b_byte_size;

    if (weight_type == SpineDType::kInt8) {
        auto * weight_src_data = reinterpret_cast<int8_t *>(weight_tensor_pkg.tensor->GetBufferRaw());
        int8_t weight_zp_s8    = (int8_t) (weight_tensor_pkg.zero_point_value);
        for (int64_t gidx = 0; gidx < group; ++gidx, b_block_ptr.Advance(b_block_ptr.Dim(0), 0)) {
            int64_t weight_src_offset = (gidx * gemm_n) * weight_src_stride_0;
            SpineReorderConv2DFilter<int8_t>(
                weight_src_data, weight_src_offset, { weight_src_stride_0, kernel_element_size * b_byte_size },
                b_block_ptr.GetRawPtr(), 0, { b_block_ptr.Stride(0), b_block_ptr.Stride(1) }, nb, kb,
                group_out_channels, group_in_channels, kernel_element_size, weight_zp_s8);
        }
        b_block_ptr.Reset();
    } else if (weight_type == SpineDType::kFloat16) {
        auto *     weight_src_data = reinterpret_cast<_spe_bf16_ *>(weight_tensor_pkg.tensor->GetBufferRaw());
        _spe_fp16_ weight_zp_f16   = (_spe_fp16_) (0.0);
        for (int64_t gidx = 0; gidx < group; ++gidx, b_block_ptr.Advance(b_block_ptr.Dim(0), 0)) {
            int64_t weight_src_offset = (gidx * gemm_n) * weight_src_stride_0;
            SpineReorderConv2DFilter<_spe_fp16_>(
                weight_src_data, weight_src_offset, { weight_src_stride_0, kernel_element_size * b_byte_size },
                b_block_ptr.GetRawPtr(), 0, { b_block_ptr.Stride(0), b_block_ptr.Stride(1) }, nb, kb,
                group_out_channels, group_in_channels, kernel_element_size, weight_zp_f16);
        }
        b_block_ptr.Reset();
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

                if (kernel_rank == 1) {
                    SPINE_EXPECT(format_dilations[1] == 1 || pack_slide_shuffle_function != nullptr,
                                 "direct conv1d dilation {} requires pack_slide_shuffle_function", format_dilations[1]);
                    direct_conv2d_kernel_function = nullptr;
                    direct_conv1d_quantize_channel_function =
                        mlir::speir::spekernel::get_spe_direct_conv1d_quantize_channel_function(
                            core_info_u64, typeid(int8_t), typeid(int8_t), typeid(float), { mb, nb, kb },
                            weight_shape[2], epilogue_type);
                } else {
                    direct_conv2d_kernel_function =
                        mlir::speir::spekernel::get_spe_direct_conv2d_quantize_channel_function(
                            core_info_u64, typeid(int8_t), typeid(int8_t), typeid(float), { mb, nb, kb }, 1,
                            { format_kernel_shape[0], format_kernel_shape[1] },
                            { format_strides[0], format_strides[1] }, { format_dilations[0], format_dilations[1] },
                            epilogue_type);
                }
            } else if (operator_impl->IsStaticQuantized()) {
                if (fp16_epilogue) {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_REQUANT) |
                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_ADD_BIAS);
                } else {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::REQUANT) |
                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS);
                }
                direct_conv2d_kernel_function = mlir::speir::spekernel::get_spe_direct_conv2d_quantize_channel_function(
                    core_info_u64, typeid(int8_t), typeid(int8_t), typeid(int8_t), { mb, nb, kb }, 1,
                    { format_kernel_shape[0], format_kernel_shape[1] }, { format_strides[0], format_strides[1] },
                    { format_dilations[0], format_dilations[1] }, epilogue_type);
            }
        } else {
            SPINE_THROW_EX("feature dtype {0} and weight dtype {1} not implemented for conv 2d quantize.",
                           ::spacemit::core::SpineDTypeToString(feature_type),
                           ::spacemit::core::SpineDTypeToString(weight_type));
        }
    } else if (feature_type == SpineDType::kFloat16 && weight_type == SpineDType::kFloat16) {
        size_t epilogue_type = 0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip;
        epilogue_type        = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS);

        const auto & activation_type = operator_impl->ActivationType();
        if (activation_type == "LeakyRelu") {
            epilogue_type |= (0x01 << mlir::speir::spekernel::spe_epilogue_type::LeakyRelu);
        }

        if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100) {
            direct_conv2d_kernel_function = mlir::speir::spekernel::get_spe_direct_conv2d_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { mb, nb, kb }, 1,
                { format_kernel_shape[0], format_kernel_shape[1] }, { format_strides[0], format_strides[1] },
                { format_dilations[0], format_dilations[1] }, epilogue_type);
        } else {
            SPINE_THROW_EX("unknown arch 0x{:x}.", (uint16_t) subgraph_executor.GetCoreArchID());
        }
    } else {
        SPINE_THROW_EX("feature dtype {0} and weight dtype {1} not implemented for conv nd.",
                       ::spacemit::core::SpineDTypeToString(feature_type),
                       ::spacemit::core::SpineDTypeToString(weight_type));
    }
}

void SpineConv2DDispatchDirectConv::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                               SpineOperator *                   operator_impl_raw) {
    auto * operator_impl = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & feature_shape = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    auto & weight_shape  = operator_impl->GetInputTensor(1).tensor->tensor_info.shape;
    auto & output_shape  = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;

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

    const int64_t batch_size = output_shape[0];
    const int64_t padh       = format_pads[0];
    const int64_t padw       = format_pads[1];
    const int64_t strideh    = format_strides[0];
    const int64_t stridew    = format_strides[1];
    const int64_t kernelh    = format_kernel_shape[0];
    const int64_t kernelw    = format_kernel_shape[1];

    int64_t thread_num = GetThreadNum(subgraph_executor);
    if (group > 1) {
        thread_num          = 1;
        convnd_group_thread = thread_num;
    } else {
        convnd_group_thread = 1;
    }

    auto _input_expand_w = [&](int64_t w_cur_tile) {
        return ::spacemit::utils::ceil_align(((w_cur_tile - 1) * stridew + (kernelw - 1) * format_dilations[1] + 1),
                                             mb);
    };
    auto _input_expand_h = [&](int64_t h_cur_tile) {
        return ((h_cur_tile - 1) * strideh + (kernelh - 1) * format_dilations[0] + 1);
    };

    const int64_t per_w_packed_feature_size = ::spacemit::utils::ceil_align(group_in_channels, kb) * a_byte_size;
    const int64_t per_nc_packed_weight_size = b_block_ptr.Stride(0);

    if (kernel_rank == 2) {
        conv2d_w_tile = output_image_shape[1];
    } else {
        conv2d_h_tile = 1;
    }

    auto a_to_tcm_size = [&](int64_t cur_m, int64_t cur_k) {
        if (kernel_rank == 2) {
            // m for h
            return ::spacemit::utils::ceil_align(
                batch_size * _input_expand_h(cur_m) * _input_expand_w(conv2d_w_tile) * per_w_packed_feature_size,
                int64_t{ SPINE_CACHE_LINE });
        } else if (format_dilations[1] > 1) {
            const int64_t max_group_w = ::spacemit::utils::ceil_align(
                ::spacemit::utils::ceil_divide(cur_m, format_dilations[1]) + kernelw - 1, mb);
            return ::spacemit::utils::ceil_align(
                batch_size * format_dilations[1] * max_group_w * per_w_packed_feature_size,
                int64_t{ SPINE_CACHE_LINE });
        } else {
            // m for w
            return ::spacemit::utils::ceil_align(batch_size * _input_expand_w(cur_m) * per_w_packed_feature_size,
                                                 int64_t{ SPINE_CACHE_LINE });
        }
    };
    auto b_to_tcm_size = [&](int64_t cur_n, int64_t cur_k) {
        return ::spacemit::utils::ceil_align(::spacemit::utils::ceil_divide(cur_n, nb) * per_nc_packed_weight_size,
                                             int64_t{ SPINE_CACHE_LINE });
    };

    const int64_t tcm_size = subgraph_executor.GetSharedMemSize();

    constexpr int64_t packed_a_remaining_size = 1024 * 4;
    int64_t           tcm_remaining_size      = packed_a_remaining_size + epilogue_buffer_size;

    if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100) {
        tcm_remaining_size = std::max(tcm_remaining_size, int64_t{ 16 * 1024 });
    }

    tcm_remaining_size = ::spacemit::utils::ceil_align(tcm_remaining_size, int64_t{ SPINE_CACHE_LINE });

    auto analysis_m = kernel_rank == 2 ? output_image_shape[0] : output_image_shape[1];
    auto analysis_n = gemm_n;

    auto matmul_analysis = MatMulTileAnalysis(
        analysis_m, analysis_n, ::spacemit::utils::ceil_align(group_in_channels, kb), thread_num, a_to_tcm_size,
        b_to_tcm_size, tcm_size - tcm_remaining_size, subgraph_executor.GetCoreArchID());

    if (kernel_rank == 2) {
        MatMulTileConfig tile_config{ 1, nb, kb, 0, 0 };
        matmul_analysis.BestTileConfig(tile_config);

        conv2d_h_tile = tile_config.m_tile;
        gemm_n_tile   = tile_config.n_tile;

        conv2d_h_thread = tile_config.m_thread;
        conv2d_w_thread = 1;
        gemm_n_thread   = tile_config.n_thread;

        packed_a_buffer_size = a_to_tcm_size(conv2d_h_tile, ::spacemit::utils::ceil_align(group_in_channels, kb));
    } else {
        MatMulTileConfig tile_config{ mb, nb, kb, 0, 0 };
        matmul_analysis.BestTileConfig(tile_config);

        conv2d_w_tile = tile_config.m_tile;
        gemm_n_tile   = tile_config.n_tile;

        conv2d_h_thread = 1;
        conv2d_w_thread = tile_config.m_thread;
        gemm_n_thread   = tile_config.n_thread;

        packed_a_buffer_size = a_to_tcm_size(conv2d_w_tile, ::spacemit::utils::ceil_align(group_in_channels, kb));
    }
    packed_b_buffer_size = b_to_tcm_size(gemm_n_tile, ::spacemit::utils::ceil_align(group_in_channels, kb));

    packed_a_to_tcm = false;
    packed_b_to_tcm = false;
    if (packed_b_buffer_size <= tcm_size) {
        packed_b_to_tcm = true;
    }

    extra_tcm_size = tcm_size - packed_b_buffer_size;
    if (packed_a_buffer_size <= extra_tcm_size) {
        packed_a_to_tcm = true;
        extra_tcm_size -= (packed_a_buffer_size + packed_a_remaining_size);
    }

    int64_t tcm_offset = 0;

    if (packed_b_to_tcm) {
        packed_b_offset = tcm_offset;
        tcm_offset += packed_b_buffer_size;
    }

    if (packed_a_to_tcm) {
        packed_a_offset = tcm_offset;
        tcm_offset += packed_a_buffer_size + packed_a_remaining_size;
    }

    extra_tcm_offset = tcm_offset;

    auto n_loop = ::spacemit::utils::ceil_divide(gemm_n, gemm_n_tile * gemm_n_thread);
    if (n_loop > 1) {
        block_function_call =
            ComputeDirectConv2DBlockThreaded<SpineConv2DDispatchDirectConv, DirectConvScheduleType::NM>;
    } else {
        block_function_call =
            ComputeDirectConv2DBlockThreaded<SpineConv2DDispatchDirectConv, DirectConvScheduleType::MN>;
    }
}

bool SpineConv2DDispatchDirectConv::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                            SpineOperator *                   operator_impl_raw) {
    auto * operator_impl = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & kernel_shape  = operator_impl->KernelShape();
    auto & strides       = operator_impl->Strides();
    auto & dilations     = operator_impl->Dilations();

    auto & feature_tensor_pkg = operator_impl->GetInputTensor(0);
    auto & weight_tensor_pkg  = operator_impl->GetInputTensor(1);

    auto feature_type = feature_tensor_pkg.tensor->tensor_info.data_type;
    auto weight_type  = weight_tensor_pkg.tensor->tensor_info.data_type;

    if (!operator_impl->GetInputTensor(1).tensor->IsConstant()) {
        return false;
    }

    if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA60 ||
        subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX100) {
        if (operator_impl->IsStaticQuantized() || operator_impl->IsDynamicQuantized()) {
            if (kernel_shape.size() == 2 &&
                std::all_of(kernel_shape.begin(), kernel_shape.end(), [](const int64_t ki) { return ki == 3; }) &&
                std::all_of(strides.begin(), strides.end(), [](const int64_t si) { return si == 1 || si == 2; }) &&
                std::all_of(dilations.begin(), dilations.end(), [](const int64_t di) { return di == 1; }) &&
                strides[0] == strides[1]) {
                return true;
            }

            if (kernel_shape.size() == 1 && operator_impl->IsStaticQuantized() &&
                (kernel_shape[0] == 3 || kernel_shape[0] == 5 || kernel_shape[0] == 7 || kernel_shape[0] == 11) &&
                std::all_of(strides.begin(), strides.end(), [](const int64_t si) { return si == 1; }) &&
                std::all_of(dilations.begin(), dilations.end(), [](const int64_t di) { return di == 1; })) {
                return true;
            }
        }
    } else if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100) {
        if (operator_impl->IsStaticQuantized()) {
            // 3X3 s1 s2
            if (kernel_shape.size() == 2 &&
                std::all_of(kernel_shape.begin(), kernel_shape.end(), [](const int64_t ki) { return ki == 3; }) &&
                std::all_of(strides.begin(), strides.end(), [](const int64_t si) { return si == 1 || si == 2; }) &&
                std::all_of(dilations.begin(), dilations.end(), [](const int64_t di) { return di == 1; }) &&
                strides[0] == strides[1]) {
                return true;
            }

            // 7X7 s2
            if (kernel_shape.size() == 2 &&
                std::all_of(kernel_shape.begin(), kernel_shape.end(), [](const int64_t ki) { return ki == 7; }) &&
                std::all_of(strides.begin(), strides.end(), [](const int64_t si) { return si == 2; }) &&
                std::all_of(dilations.begin(), dilations.end(), [](const int64_t di) { return di == 1; })) {
                return true;
            }
        } else if (operator_impl->IsDynamicQuantized()) {
            // 1X3/1X7/1X11 s1
            if (kernel_shape.size() == 1 && (kernel_shape[0] == 3 || kernel_shape[0] == 7 || kernel_shape[0] == 11) &&
                std::all_of(strides.begin(), strides.end(), [](const int64_t si) { return si == 1; }) &&
                std::all_of(dilations.begin(), dilations.end(),
                            [](const int64_t di) { return di == 1 || di == 3 || di == 5; })) {
                return true;
            }
        } else if (feature_type == SpineDType::kFloat16 && weight_type == SpineDType::kFloat16) {
            if (kernel_shape.size() == 2 &&
                std::all_of(kernel_shape.begin(), kernel_shape.end(), [](const int64_t ki) { return ki == 3; }) &&
                std::all_of(strides.begin(), strides.end(), [](const int64_t si) { return si == 1 || si == 2; }) &&
                std::all_of(dilations.begin(), dilations.end(), [](const int64_t di) { return di == 1; }) &&
                strides[0] == strides[1]) {
                return true;
            }
        }
    }

    return false;
}

void SpineConv2DDispatchDirectConv::operator()(SpineComputeContext *       context,
                                               SpineOperatorPackedTensor * input_tensors,
                                               int64_t                     input_tensor_size,
                                               SpineOperatorPackedTensor * output_tensors,
                                               int64_t                     output_tensor_size,
                                               void *                      prologue,
                                               void *                      epilogue) {
    mlir::speir::spekernel::spe_epilogue_params_t<float> threaded_epilogue_params;

    auto * epilogue_args = &threaded_epilogue_params;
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

    auto * a_ptr = a_tensor_pkg.tensor->GetBuffer<int8_t>();
    auto * c_ptr = c_tensor_pkg.tensor->GetBuffer<int8_t>();

    auto & c_shape = c_tensor_pkg.tensor->tensor_info.shape;
    auto & a_shape = a_tensor_pkg.tensor->tensor_info.shape;

    auto batch_size   = c_shape[0];
    auto in_channels  = a_shape[a_shape.size() - 1];
    auto out_channels = c_shape[c_shape.size() - 1];

    auto nc           = ::spacemit::utils::ceil_divide(gemm_n, nb);
    auto per_thread_h = ::spacemit::utils::ceil_divide(output_image_shape[0], conv2d_h_thread);
    auto per_thread_w = ::spacemit::utils::ceil_divide(output_image_shape[1], conv2d_w_thread);
    auto per_thread_n = ::spacemit::utils::ceil_divide(nc, gemm_n_thread) * nb;
    auto per_thread_g = ::spacemit::utils::ceil_divide(group, convnd_group_thread);

    auto threaded_h_start = (ith % conv2d_h_thread) * per_thread_h;
    auto threaded_h_end   = std::min(threaded_h_start + per_thread_h, output_image_shape[0]);

    auto threaded_w_start = (ith % conv2d_w_thread) * per_thread_w;
    auto threaded_w_end   = std::min(threaded_w_start + per_thread_w, output_image_shape[1]);

    auto threaded_n_start = (ith % gemm_n_thread) * per_thread_n;
    auto threaded_n_end   = std::min(threaded_n_start + per_thread_n, gemm_n);

    auto threaded_g_start = (ith % convnd_group_thread) * per_thread_g;
    auto threaded_g_end   = std::min(threaded_g_start + per_thread_g, group);

    [[maybe_unused]] auto threaded_h_tile = threaded_h_end - threaded_h_start;
    [[maybe_unused]] auto threaded_w_tile = threaded_w_end - threaded_w_start;
    [[maybe_unused]] auto threaded_n_tile = threaded_n_end - threaded_n_start;
    [[maybe_unused]] auto threaded_g_tile = threaded_g_end - threaded_g_start;

    const auto input_image_stride  = in_channels * a_byte_size;
    const auto output_image_stride = out_channels * c_byte_size;

    if (threaded_g_start > 0) {
        epilogue_args->Advance(0, threaded_g_start * nc, 0);
    }
    for (int64_t gi = threaded_g_start; gi < threaded_g_end; gi++, epilogue_args->Advance(0, nc, 0)) {
        if (dynamic_quantized) {
            DynamicQuantizeEpilogueUpdate(context, input_tensors, input_tensor_size, output_tensors, output_tensor_size,
                                          gi, threaded_n_start, threaded_n_end, epilogue_args);
            if (kernel_rank == 1 && direct_conv1d_quantize_channel_function) {
                context->LocalBarrier();
            }
        }
        auto threaded_a_block_ptr =
            makeBlockPtr<4>(a_tensor_pkg.tensor->tensor_info.data_type, a_ptr + gi * group_in_channels * a_byte_size,
                            batch_size, input_image_shape[0], input_image_shape[1], in_channels,
                            input_image_shape[0] * input_image_shape[1] * input_image_stride,
                            input_image_shape[1] * input_image_stride, input_image_stride, a_byte_size);

        auto threaded_b_block_ptr = b_block_ptr;
        threaded_b_block_ptr.Advance(threaded_n_start / nb + gi * threaded_b_block_ptr.Dim(0), 0);
        threaded_b_block_ptr.SetAddress(threaded_b_block_ptr.GetRawPtr());

        auto threaded_c_block_ptr =
            makeBlockPtr<4>(c_tensor_pkg.tensor->tensor_info.data_type, c_ptr + gi * gemm_n * c_byte_size, batch_size,
                            output_image_shape[0], output_image_shape[1], out_channels,
                            output_image_shape[0] * output_image_shape[1] * output_image_stride,
                            output_image_shape[1] * output_image_stride, output_image_stride, c_byte_size);

        threaded_c_block_ptr.Advance(0, threaded_h_start, threaded_w_start, threaded_n_start);
        threaded_c_block_ptr.SetAddress(threaded_c_block_ptr.GetRawPtr());

        block_function_call(context, this, threaded_a_block_ptr, threaded_b_block_ptr, threaded_c_block_ptr,
                            int64_t{ 0 }, batch_size, threaded_h_start, threaded_h_end, threaded_w_start,
                            threaded_w_end, threaded_n_start, threaded_n_end, prologue, epilogue_args,
                            context->GetWorkspaceBuffer());
    }
}

}  // namespace spacemit::operators
