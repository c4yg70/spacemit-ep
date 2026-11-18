// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_conv_nd_dw_opt_impl.h"

#include "backend/default_legacy/impl/spine_compute_window2d_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_dense_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

namespace {
template <typename T>
SPINE_FORCE_INLINE void DWConvPackA(void *  in,
                                    int64_t in_stride_0,  // W * C * sizeof(T)
                                    int64_t in_stride_1,  // C * sizeof(T)
                                    int64_t h,
                                    int64_t w,
                                    int64_t c_remain,
                                    int64_t cb,
                                    int64_t pl,
                                    int64_t pr,
                                    int64_t pt,
                                    int64_t pd,
                                    float   pad,
                                    void *  out) {
    T pad_ = (T) pad;
#ifndef __riscv
    T * out_ptr = reinterpret_cast<T *>(out);
    for (int64_t hi = 0; hi < (h + pt + pd); ++hi) {
        for (int64_t wi = 0; wi < (w + pl + pr); ++wi, out_ptr += cb) {
            if ((hi - pt) < 0 || hi >= (h + pt) || (wi - pl) < 0 || wi >= (w + pl)) {
                for (int64_t ci = 0; ci < c_remain; ++ci) {
                    out_ptr[ci] = pad_;
                }
            } else {
                T * src_ptr = reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(in) + (hi - pt) * in_stride_0 +
                                                    (wi - pl) * in_stride_1);
                for (int64_t ci = 0; ci < c_remain; ++ci) {
                    out_ptr[ci] = src_ptr[ci];
                }
            }
        }
    }
#else
    auto * out_bytes = reinterpret_cast<uint8_t *>(out);
    spe_fill_n<sizeof(T)>(out_bytes, pt * (w + pl + pr) * cb, &pad_);
    out_bytes += pt * (w + pl + pr) * cb * sizeof(T);
    for (int64_t hi = 0; hi < h; hi++) {
        spe_fill_n<sizeof(T)>(out_bytes, pl * cb, &pad_);
        out_bytes += pl * cb * sizeof(T);

        auto    out_stride_0 = cb * sizeof(T);
        auto *  input_ptr    = reinterpret_cast<int8_t *>(in) + hi * in_stride_0;
        auto *  output_ptr   = reinterpret_cast<int8_t *>(out_bytes);
        auto    copy_size    = c_remain * sizeof(T);
        int64_t i            = 0;
        if (copy_size <= __riscv_vsetvlmax_e8m1()) {
            size_t vl = __riscv_vsetvl_e8m1(copy_size);

            for (; i < (w - 7); i += 8, input_ptr += in_stride_1 * 8, output_ptr += out_stride_0 * 8) {
                vint8m1_t vec_s8_n0 = __riscv_vle8_v_i8m1(input_ptr, vl);
                vint8m1_t vec_s8_n1 = __riscv_vle8_v_i8m1(input_ptr + in_stride_1, vl);
                vint8m1_t vec_s8_n2 = __riscv_vle8_v_i8m1(input_ptr + in_stride_1 * 2, vl);
                vint8m1_t vec_s8_n3 = __riscv_vle8_v_i8m1(input_ptr + in_stride_1 * 3, vl);
                vint8m1_t vec_s8_n4 = __riscv_vle8_v_i8m1(input_ptr + in_stride_1 * 4, vl);
                vint8m1_t vec_s8_n5 = __riscv_vle8_v_i8m1(input_ptr + in_stride_1 * 5, vl);
                vint8m1_t vec_s8_n6 = __riscv_vle8_v_i8m1(input_ptr + in_stride_1 * 6, vl);
                vint8m1_t vec_s8_n7 = __riscv_vle8_v_i8m1(input_ptr + in_stride_1 * 7, vl);

                __riscv_vse8_v_i8m1(output_ptr, vec_s8_n0, vl);
                __riscv_vse8_v_i8m1(output_ptr + out_stride_0, vec_s8_n1, vl);
                __riscv_vse8_v_i8m1(output_ptr + out_stride_0 * 2, vec_s8_n2, vl);
                __riscv_vse8_v_i8m1(output_ptr + out_stride_0 * 3, vec_s8_n3, vl);
                __riscv_vse8_v_i8m1(output_ptr + out_stride_0 * 4, vec_s8_n4, vl);
                __riscv_vse8_v_i8m1(output_ptr + out_stride_0 * 5, vec_s8_n5, vl);
                __riscv_vse8_v_i8m1(output_ptr + out_stride_0 * 6, vec_s8_n6, vl);
                __riscv_vse8_v_i8m1(output_ptr + out_stride_0 * 7, vec_s8_n7, vl);
            }

            for (; i < w; i++, input_ptr += in_stride_1, output_ptr += out_stride_0) {
                vint8m1_t vec_s8_n0 = __riscv_vle8_v_i8m1(input_ptr, vl);
                __riscv_vse8_v_i8m1(output_ptr, vec_s8_n0, vl);
            }
        } else {
            for (; i < w; i++, input_ptr += in_stride_1, output_ptr += out_stride_0) {
                spe_memcpy(output_ptr, input_ptr, copy_size);
            }
        }

        out_bytes += w * cb * sizeof(T);
        spe_fill_n<sizeof(T)>(out_bytes, pr * cb, &pad_);
        out_bytes += pr * cb * sizeof(T);
    }

    spe_fill_n<sizeof(T)>(out_bytes, pd * (w + pl + pr) * cb, &pad_);

#endif
}

void ComputeWeightColsum(const void * weight_data,
                         int32_t *    cols_sum_out,
                         int          group_out_channels,
                         int          group,
                         int          kernel_h,
                         int          kernel_w,
                         int32_t      feature_zp) {
    const int8_t * w_ptr       = static_cast<const int8_t *>(weight_data);
    int            kernel_size = kernel_h * kernel_w;

    for (int g = 0; g < group; ++g) {
        for (int n = 0; n < group_out_channels; ++n) {
            const int8_t * kernel_ptr = w_ptr + (g * group_out_channels + n) * kernel_size;

            int32_t sum = 0;
            for (int i = 0; i < kernel_size; ++i) {
                sum += (int32_t) (kernel_ptr[i]);
            }

            cols_sum_out[n * group + g] = sum * (-feature_zp);
        }
    }
}

}  // namespace

void SpineConvNDDispatchDWOptConv::InitDenseEpilogue(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                     SpineOperator *                   operator_impl,
                                                     int64_t                           group) {
    auto & weight_tensor_pkg = operator_impl->GetInputTensor(1);
    size_t C_c               = 1;
    if (group < c_tile) {
        C_c = 1;
    } else {
        C_c = (weight_tensor_pkg.tensor->tensor_info.shape[0] + group_out_channels * c_tile - 1) /
              (group_out_channels * c_tile);
    }

    b_block_ptr.SetDim(0, kernel_element_size * c_tile);
    b_block_ptr.SetDim(1, C_c * group_out_channels);

    b_block_ptr.SetStride(1, b_byte_size);
    b_block_ptr.SetStride(0, b_block_ptr.Stride(1) * b_block_ptr.Dim(1));

    auto is_quantized = operator_impl->IsDynamicQuantized() || operator_impl->IsStaticQuantized();

    const int64_t epilogue_byte_size         = fp16_epilogue && is_quantized ? sizeof(uint16_t) : sizeof(float);
    const int64_t epilogue_item_size         = fp16_epilogue && is_quantized ? 2 : (is_quantized ? 3 : 1);
    const int64_t packed_epilogue_blk_stride = epilogue_byte_size * nb * epilogue_item_size;
    const int64_t packed_weight_size =
        b_block_ptr.Stride(0) * b_block_ptr.Dim(0) + group * packed_epilogue_blk_stride * group_out_channels;

    auto * packd_buffer_alloc = reinterpret_cast<uint8_t *>(
        subgraph_executor.AllocateData(packed_weight_size, ::spacemit::core::SpineMemoryType::MMZ));

    auto * epilogue_args = new mlir::speir::spekernel::spe_epilogue_params_t<float>();
    operator_impl->SetKernelEpilogue(reinterpret_cast<uint8_t *>(epilogue_args));

    if (is_quantized) {
        epilogue_offset[0] = 0;
        epilogue_offset[1] = fp16_epilogue ? 0 : epilogue_offset[0] + group * epilogue_byte_size * group_out_channels;
        epilogue_offset[2] = epilogue_offset[1] + group * epilogue_byte_size * group_out_channels;
    } else {
        epilogue_offset[0] = 0;
        epilogue_offset[1] = 0;
        epilogue_offset[2] = 0;
    }
    // weight
    weight_tensor_pkg.tensor->SetPackedBufferRaw(packd_buffer_alloc, b_block_ptr.Stride(0) * b_block_ptr.Dim(0));
    auto packed_weight_tensor_info = OnnxTensorInfo(weight_tensor_pkg.tensor->tensor_info.data_type,
                                                    { kernel_element_size * c_tile, C_c * group_out_channels });
    weight_tensor_pkg.tensor->SetPackedLayout(packed_weight_tensor_info);

    b_block_ptr.SetAddress(packd_buffer_alloc);

    packd_buffer_alloc += b_block_ptr.Stride(0) * b_block_ptr.Dim(0);

    epilogue_buffer      = packd_buffer_alloc;
    epilogue_buffer_size = packed_epilogue_blk_stride * group * group_out_channels;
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

void SpineConvNDDispatchDWOptConv::SetDenseEpilogue(SpineComputeContext *       context,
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
    auto   kernel_h      = weight_tensor_pkg.tensor->tensor_info.shape[2];
    auto   kernel_w      = weight_tensor_pkg.tensor->tensor_info.shape[3];

    if (weight_tensor_pkg.scale) {
        auto * weight_scale_data = weight_tensor_pkg.scale->GetBuffer<float>();
        auto   weight_scale_size = weight_tensor_pkg.scale_size;

        auto feature_zp   = feature_tensor_pkg.zero_point_value;
        auto weight_zp    = weight_tensor_pkg.zero_point_value;
        auto output_zp    = output_tensor_pkg.zero_point_value;
        auto input_scale  = feature_tensor_pkg.scale_value;
        auto output_scale = output_tensor_pkg.scale_value;

        pad_value = feature_zp;

        epilogue_args->parameters.ReQuantAndDeQuant.zero_point = output_zp;
        if (!weight_tensor_pkg.tensor->IsConstant()) {
            return;
        }

        if (weight_zp != 0) {
            throw std::invalid_argument("weight zero point must be 0");
        }

        ComputeWeightColsum(weight_data, epilogue_args->parameters.MMT4D.cols_sum, group_out_channels, group, kernel_h,
                            kernel_w, feature_zp);

        float rep_output_scale = 1.0f / output_scale;
        for (int g = 0; g < group; ++g) {
            for (int n = 0; n < group_out_channels; ++n) {
                float scale_val  = weight_scale_data[g * group_out_channels + n];
                float scaled_val = scale_val * rep_output_scale * input_scale;
                epilogue_args->parameters.ReQuantAndDeQuant.scale[n * group + g] = scaled_val;
            }
        }
    }
}

void SpineConvNDDispatchDWOptConv::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                            SpineOperator *                   operator_impl_raw) {
    SpineDenseDispatch::Dispatch(subgraph_executor, operator_impl_raw);
    SpineConvNDDispatchBase::SetConvNDParams(subgraph_executor, operator_impl_raw);

    auto * operator_impl        = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & feature_tensor_pkg   = operator_impl->GetInputTensor(0);
    auto & weight_tensor_pkg    = operator_impl->GetInputTensor(1);
    auto & output_tensor_pkg    = operator_impl->GetOutputTensor(0);
    auto * packed_weight_tensor = weight_tensor_pkg.tensor;

    auto feature_type = feature_tensor_pkg.tensor->tensor_info.data_type;
    auto output_type  = output_tensor_pkg.tensor->tensor_info.data_type;
    auto weight_type  = weight_tensor_pkg.tensor->tensor_info.data_type;
    auto kernel_h     = weight_tensor_pkg.tensor->tensor_info.shape[2];
    auto kernel_w     = weight_tensor_pkg.tensor->tensor_info.shape[3];

    SpineCoreArchID core_arch_id = subgraph_executor.GetCoreArchID();
    if (core_arch_id == SpineCoreArchID::CoreArchX60 || core_arch_id == SpineCoreArchID::CoreArchA60) {
        c_tile = 32;
    } else if (core_arch_id == SpineCoreArchID::CoreArchA100) {
        c_tile = 32;
    }

    if (in_channels % c_tile != 0 && in_channels % (c_tile / 2) == 0) {
        c_tile = c_tile / 2;
    }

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

    SpineConvNDDispatchDWOptConv::InitDenseEpilogue(subgraph_executor, operator_impl, group);
    auto * epilogue_args =
        reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(operator_impl->GetKernelEpilogue());
    SetActivationEpilogue(subgraph_executor, operator_impl_raw, epilogue_args);
    SetPadBuffer(feature_tensor_pkg);
    auto * bias_tensor_pkg   = operator_impl->InputTensorCount() > 2 ? &(operator_impl->GetInputTensor(2)) : nullptr;
    auto * binary_tensor_pkg = operator_impl->InputTensorCount() > 3 ? &(operator_impl->GetInputTensor(3)) : nullptr;
    SetDenseEpilogue(nullptr, feature_tensor_pkg, weight_tensor_pkg, output_tensor_pkg, bias_tensor_pkg,
                     binary_tensor_pkg, nullptr, group, epilogue_args);
    auto        group              = operator_impl->Group();
    auto        bias_type          = SpineDType::kUndefined;
    float *     bias_ptr           = nullptr;
    int64_t     bias_size          = 0;
    const float bias_requant_scale = operator_impl->IsStaticQuantized() ? (1.0f / output_tensor_pkg.scale_value) : 1.0f;
    if (bias_tensor_pkg) {
        bias_type           = bias_tensor_pkg->tensor->tensor_info.data_type;
        bias_ptr            = bias_tensor_pkg->tensor->GetBuffer<float>();
        bias_size           = ::spacemit::core::ShapeSize(bias_tensor_pkg->tensor->tensor_info.shape);
        auto * out_bias_raw = epilogue_args->parameters.AddBias.bias ?
                                  reinterpret_cast<float *>(epilogue_args->parameters.AddBias.bias) :
                                  nullptr;
        if (bias_type == SpineDType::kFloat32) {
            for (int64_t i = 0; i < group; i++) {
                for (int64_t j = 0; j < group_out_channels; j++) {
                    float bias_value = 0.0f;
                    if (bias_ptr && out_bias_raw) {
                        bias_value                  = bias_ptr[i * group_out_channels + j] * bias_requant_scale;
                        out_bias_raw[group * j + i] = bias_value;
                    }
                }
            }
        } else if (bias_type == SpineDType::kFloat16) {
            auto * bias_ptr_temp = reinterpret_cast<_spe_fp16_ *>(bias_ptr);
            for (int64_t i = 0; i < group; i++) {
                for (int64_t j = 0; j < group_out_channels; j++) {
                    float bias_value = 0.0f;
                    if (bias_ptr_temp && out_bias_raw) {
                        bias_value = static_cast<float>(bias_ptr_temp[i * group_out_channels + j]) * bias_requant_scale;
                        out_bias_raw[group * j + i] = bias_value;
                    }
                }
            }
        } else {
            SPINE_THROW_EX("bias dtype {0} not implemente.", ::spacemit::core::SpineDTypeToString(bias_type));
        }
    } else {
        epilogue_args->parameters.AddBias.bias = nullptr;
    }

    auto * weight_src_data = reinterpret_cast<int8_t *>(weight_tensor_pkg.tensor->GetBufferRaw());
    switch (weight_type) {
        case SpineDType::kInt8:
            SpineReorderDWConvFilter<int8_t>(
                (const int8_t *) weight_src_data, (int8_t *) packed_weight_tensor->GetPackedBufferRaw(), kernel_h,
                kernel_w, in_channels, out_channels, format_dilations[0], format_dilations[1], c_tile);
            break;
        case SpineDType::kFloat32:
            SpineReorderDWConvFilter<float>(
                (const float *) weight_src_data, (float *) packed_weight_tensor->GetPackedBufferRaw(), kernel_h,
                kernel_w, in_channels, out_channels, format_dilations[0], format_dilations[1], c_tile);
            break;
        case SpineDType::kFloat16:
            SpineReorderDWConvFilter<_spe_fp16_>(
                (const _spe_fp16_ *) weight_src_data, (_spe_fp16_ *) packed_weight_tensor->GetPackedBufferRaw(),
                kernel_h, kernel_w, in_channels, out_channels, format_dilations[0], format_dilations[1], c_tile);
            break;
        default:
            break;
    }

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    if (operator_impl->IsStaticQuantized()) {
        if (weight_type == SpineDType::kInt8) {
            size_t epilogue_type = (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);
            if (fp16_epilogue) {
                epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_REQUANT) |
                                (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_ADD_BIAS);
            } else {
                epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::REQUANT) |
                                (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS);
            }
            dwconv_opt_kernel_function = mlir::speir::spekernel::get_spe_dwconv2d_nc_function(
                core_info_u64, typeid(int8_t), typeid(int8_t), typeid(int8_t), kernel_h, kernel_w, format_strides[0],
                format_strides[1], epilogue_type);
            dwconv_packa_function = DWConvPackA<int8_t>;

        } else {
            SPINE_THROW_EX("feature dtype {0} not implemented for quantize.",
                           ::spacemit::core::SpineDTypeToString(feature_type));
        }
    } else if (feature_type == SpineDType::kFloat16 && weight_type == SpineDType::kFloat16) {
        size_t epilogue_type = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;

        const auto & activation_type = operator_impl->ActivationType();
        if (activation_type == "LeakyRelu") {
            epilogue_type |= (0x01 << mlir::speir::spekernel::spe_epilogue_type::LeakyRelu);
        }

        dwconv_opt_kernel_function = mlir::speir::spekernel::get_spe_dwconv2d_nc_function(
            core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), kernel_h, kernel_w,
            format_strides[0], format_strides[1], epilogue_type);
        dwconv_packa_function = DWConvPackA<_spe_fp16_>;
    } else {
        SPINE_THROW_EX("feature dtype {0} and weight dtype {1} not implemented for conv nd.",
                       ::spacemit::core::SpineDTypeToString(feature_type),
                       ::spacemit::core::SpineDTypeToString(weight_type));
    }

    SPINE_EXPECT(dwconv_opt_kernel_function, "Failed to get kernel function for conv nd.");
}

void SpineConvNDDispatchDWOptConv::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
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

    packed_a_to_tcm   = false;
    packed_b_to_tcm   = false;
    packed_acc_to_tcm = false;

    packed_b_buffer_size          = weight_tensor_pkg.tensor->GetPackedBufferRawSize();
    size_t  kh                    = format_kernel_shape[0];
    int64_t aligned_epilogue_size = ::spacemit::utils::ceil_align(epilogue_buffer_size, int64_t{ SPINE_CACHE_LINE });
    h_tile                        = kh;
    w_tile = floor(tcm_size - ::spacemit::utils::ceil_align(packed_b_buffer_size, int64_t{ SPINE_CACHE_LINE }) -
                   aligned_epilogue_size) /
             (c_tile * h_tile * a_byte_size + kh * c_tile * sizeof(float));
    if (tcm_size <= ::spacemit::utils::ceil_align(packed_b_buffer_size, int64_t{ SPINE_CACHE_LINE })) {
        w_tile = floor(tcm_size) / (c_tile * h_tile * a_byte_size + kh * c_tile * sizeof(float));
    }
    if (w_tile > (feature_shape[2] + format_pads[1] + format_pads[3])) {
        w_tile = feature_shape[2] + format_pads[1] + format_pads[3];
        h_tile = tcm_size <= ::spacemit::utils::ceil_align(packed_b_buffer_size, int64_t{ SPINE_CACHE_LINE }) ?
                     floor(tcm_size - kh * w_tile * c_tile * sizeof(float)) / (c_tile * w_tile * a_byte_size) :
                     floor(tcm_size - ::spacemit::utils::ceil_align(packed_b_buffer_size, int64_t{ SPINE_CACHE_LINE }) -
                           aligned_epilogue_size - kh * w_tile * c_tile * sizeof(float)) /
                         (c_tile * w_tile * a_byte_size);
        if (h_tile > (feature_shape[1] + format_pads[0] + format_pads[2])) {
            h_tile = feature_shape[1] + format_pads[0] + format_pads[2];
        }
    }

    {
        int64_t nth           = subgraph_executor.GetThreadNum();
        int64_t oh            = output_image_shape[0];
        int64_t ow            = output_image_shape[1];
        int64_t ic            = feature_shape[kernel_rank + 1];
        int64_t num_batch     = feature_shape[0];
        size_t  kw            = format_kernel_shape[1];
        int64_t ohb           = ((h_tile - kh) / format_strides[0] + 1);
        int64_t owb           = ((w_tile - kw) / format_strides[1] + 1);
        int64_t num_c_blocks  = ::spacemit::utils::ceil_divide(ic, c_tile);
        int64_t num_oh_blocks = ::spacemit::utils::ceil_divide(oh, ohb);
        int64_t num_ow_blocks = ::spacemit::utils::ceil_divide(ow, owb);
        int64_t total_tasks   = num_batch * num_c_blocks * num_oh_blocks * num_ow_blocks;

        if (total_tasks < nth || total_tasks % nth != 0) {
            int64_t other_oh = num_batch * num_c_blocks * num_ow_blocks;
            for (int64_t try_blocks = num_oh_blocks; try_blocks <= oh; try_blocks++) {
                int64_t try_total = other_oh * try_blocks;
                if (try_total >= nth && try_total % nth == 0) {
                    ohb           = ::spacemit::utils::ceil_divide(oh, try_blocks);
                    num_oh_blocks = ::spacemit::utils::ceil_divide(oh, ohb);
                    h_tile        = (ohb - 1) * format_strides[0] + kh;
                    total_tasks   = num_batch * num_c_blocks * num_oh_blocks * num_ow_blocks;
                    break;
                }
            }

            if (total_tasks < nth || total_tasks % nth != 0) {
                int64_t other_ow = num_batch * num_c_blocks * num_oh_blocks;
                for (int64_t try_blocks = num_ow_blocks; try_blocks <= ow; try_blocks++) {
                    int64_t try_total = other_ow * try_blocks;
                    if (try_total >= nth && try_total % nth == 0) {
                        owb           = ::spacemit::utils::ceil_divide(ow, try_blocks);
                        num_ow_blocks = ::spacemit::utils::ceil_divide(ow, owb);
                        w_tile        = (owb - 1) * format_strides[1] + kw;
                        break;
                    }
                }
            }
        }
    }

    acc_buffer_size = kh * w_tile * c_tile * sizeof(float);
    if (weight_shape[2] == 3 && weight_shape[3] == 3) {
        acc_buffer_size = 0;
    }

    packed_a_buffer_size = h_tile * w_tile * c_tile * a_byte_size;

    packed_b_to_tcm = packed_b_buffer_size <= tcm_size;
    packed_b_offset = 0;
    packed_acc_offset =
        packed_b_offset + ::spacemit::utils::ceil_align(packed_b_buffer_size, int64_t{ SPINE_CACHE_LINE });

    extra_tcm_size   = tcm_size - ::spacemit::utils::ceil_align(packed_b_buffer_size, int64_t{ SPINE_CACHE_LINE });
    extra_tcm_offset = packed_acc_offset;

    packed_acc_to_tcm = acc_buffer_size <= extra_tcm_size;
    packed_a_offset   = packed_acc_offset + ::spacemit::utils::ceil_align(acc_buffer_size, int64_t{ SPINE_CACHE_LINE });
    extra_tcm_size    = extra_tcm_size - ::spacemit::utils::ceil_align(acc_buffer_size, int64_t{ SPINE_CACHE_LINE });
    extra_tcm_offset  = packed_a_offset;

    packed_a_to_tcm = packed_a_buffer_size <= extra_tcm_size;
    extra_tcm_size  = extra_tcm_size - ::spacemit::utils::ceil_align(packed_a_buffer_size, int64_t{ SPINE_CACHE_LINE });

    // epilogue_to_tcm_offset
    extra_tcm_offset =
        packed_a_offset + ::spacemit::utils::ceil_align(packed_a_buffer_size, int64_t{ SPINE_CACHE_LINE });
    epilogue_to_tcm = epilogue_buffer_size > 0 && extra_tcm_size >= epilogue_buffer_size;
}

bool SpineConvNDDispatchDWOptConv::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                           SpineOperator *                   operator_impl_raw) {
    auto * operator_impl = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & kernel_shape  = operator_impl->KernelShape();
    auto & strides       = operator_impl->Strides();
    auto & dilations     = operator_impl->Dilations();
    auto   group         = operator_impl->Group();
    auto & weight_shape  = operator_impl->GetInputTensor(1).tensor->tensor_info.shape;
    auto & feature_shape = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;

    auto    feature_type = operator_impl->GetInputTensor(0).tensor->tensor_info.data_type;
    auto    weight_type  = operator_impl->GetInputTensor(1).tensor->tensor_info.data_type;
    int64_t ic           = feature_shape[feature_shape.size() - 1];

    if (!operator_impl->GetInputTensor(1).tensor->IsConstant()) {
        return false;
    }

    // DWOpt packs a dense HxW window and does not expand taps by dilation.
    if (!std::all_of(dilations.begin(), dilations.end(), [](const int64_t di) { return di == 1; })) {
        return false;
    }

    if (feature_type == SpineDType::kFloat16 && weight_type == SpineDType::kFloat16) {
        if (((ic == weight_shape[0] && weight_shape[0] == group) || (ic == group && weight_shape[0] % group == 0)) &&
            weight_shape.size() == 4 && group != 1 &&
            (weight_shape[2] == 3 || weight_shape[2] == 5 || weight_shape[2] == 7 || weight_shape[2] == 11) &&
            (weight_shape[2] == weight_shape[3])) {
            return true;
        }
    } else if (operator_impl->IsStaticQuantized()) {
        if (((ic == weight_shape[0] && weight_shape[0] == group) || (ic == group && weight_shape[0] % group == 0)) &&
            weight_shape.size() == 4 && group != 1 &&
            (weight_shape[2] == 3 || weight_shape[2] == 5 || weight_shape[2] == 7) &&
            (weight_shape[2] == weight_shape[3])) {
            return true;
        }
    }

    return false;
}

void SpineConvNDDispatchDWOptConv::operator()(SpineComputeContext *       context,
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
    auto   ith           = context->tid;
    auto   nth           = context->tnum;
    void * packed_b_data = input_tensors[1].tensor->GetPackedBufferRaw();
    void * tcm_buffer    = context->GetTCMBuffer(ith);

    ::spacemit::core::SpineThreadedBufAlloc(packed_a_buffer_size + packed_b_buffer_size + acc_buffer_size + 16 * 1024);
    auto *   packed_buffer   = tcm_buffer && packed_a_to_tcm && packed_b_to_tcm && packed_acc_to_tcm ?
                                   reinterpret_cast<int8_t *>(tcm_buffer) :
                                   reinterpret_cast<int8_t *>(::spacemit::core::SpineThreadedBufGet());
    int8_t * weight_buffer   = nullptr;
    auto *   packed_b_buffer = reinterpret_cast<int8_t *>(packed_buffer) + packed_b_offset;
    if (packed_b_buffer) {
        spe_memcpy(packed_b_buffer, packed_b_data, packed_b_buffer_size);
        weight_buffer = packed_b_buffer;
    } else {
        weight_buffer = reinterpret_cast<int8_t *>(packed_b_data);
    }

    CopyEpilogueToTCM(context, epilogue_args);
    auto * bias_start         = epilogue_args ? epilogue_args->parameters.AddBias.bias : nullptr;
    auto * colsum_start       = epilogue_args ? epilogue_args->parameters.MMT4D.cols_sum : nullptr;
    auto * requantscale_start = epilogue_args ? epilogue_args->parameters.ReQuantAndDeQuant.scale : nullptr;
    if (dynamic_quantized) {
        DynamicQuantizeInputUpdate(context, input_tensors, input_tensor_size);
        DynamicQuantizeEpilogueUpdate(context, input_tensors, input_tensor_size, output_tensors, output_tensor_size, 0,
                                      0, group, epilogue_args);
        context->LocalBarrier();
    }

    // 输入、weight、output
    auto & a_tensor_pkg = input_tensors[0];
    auto & c_tensor_pkg = output_tensors[0];

    auto * a_ptr = a_tensor_pkg.tensor->GetBuffer<int8_t>();
    auto * c_ptr = c_tensor_pkg.tensor->GetBuffer<int8_t>();

    // nhwc
    auto h = input_image_shape[0];
    auto w = input_image_shape[1];
    auto c = input_tensors[0].tensor->tensor_info.shape[kernel_rank + 1];

    // Cout,Cin,kh,kw
    auto kh = format_kernel_shape[0];
    auto kw = format_kernel_shape[1];

    auto oh = output_image_shape[0];
    auto ow = output_image_shape[1];
    auto oc = output_tensors[0].tensor->tensor_info.shape[kernel_rank + 1];

    auto     c_remian                   = (c % c_tile) > 0 ? (c % c_tile) : c_tile;
    auto     pl                         = format_pads[1];
    auto     pr                         = format_pads[3];
    auto     pt                         = format_pads[0];
    auto     pd                         = format_pads[2];
    auto *   fmap_tcm_ptr               = packed_buffer + packed_a_offset;
    auto *   acc_buffer_tcm_ptr         = packed_buffer + packed_acc_offset;
    int8_t * tcm_weight_ptr_with_offset = nullptr;
    auto *   out_ptr                    = c_ptr;
    int64_t  ohb                        = ((h_tile - kh) / format_strides[0] + 1);
    int64_t  owb                        = ((w_tile - kw) / format_strides[1] + 1);

    if (acc_buffer_size) {
        epilogue_args->tls_scratch_buffer      = acc_buffer_tcm_ptr;
        epilogue_args->tls_scratch_buffer_size = acc_buffer_size;
    }

    std::array<int64_t, 2> lhs_stride{};
    std::array<int64_t, 2> rhs_stride{};
    std::array<int64_t, 2> out_stride{};
    lhs_stride[0]         = (w + pl + pr) * c_tile * a_byte_size;
    lhs_stride[1]         = c_tile * a_byte_size;
    rhs_stride[0]         = kw * c_tile * b_byte_size;
    rhs_stride[1]         = c_tile * b_byte_size;
    out_stride[0]         = ow * oc * c_byte_size;
    out_stride[1]         = oc * c_byte_size;
    // calculate task num
    int64_t num_c_blocks  = ::spacemit::utils::ceil_divide(c, c_tile);
    int64_t num_oh_blocks = ::spacemit::utils::ceil_divide(oh, ohb);
    int64_t num_ow_blocks = ::spacemit::utils::ceil_divide(ow, owb);
    int64_t num_batch     = input_tensors[0].tensor->tensor_info.shape[0];

    int64_t total_tasks = num_batch * num_c_blocks * num_oh_blocks * num_ow_blocks;
    int64_t base_tasks  = total_tasks / nth;
    int64_t extra_tasks = total_tasks % nth;
    int64_t start_task =
        ith < extra_tasks ? ith * (base_tasks + 1) : extra_tasks * (base_tasks + 1) + (ith - extra_tasks) * base_tasks;
    int64_t end_task = start_task + (ith < extra_tasks ? base_tasks + 1 : base_tasks);
    // === for ===
    for (int64_t task_id = start_task; task_id < end_task; ++task_id) {
        // caculate (ci_block, ohi_block)
        int64_t batch_id = task_id / (num_c_blocks * num_oh_blocks * num_ow_blocks);
        int64_t ci_block = (task_id % (num_c_blocks * num_oh_blocks * num_ow_blocks)) / (num_oh_blocks * num_ow_blocks);
        int64_t ohi_block =
            ((task_id % (num_c_blocks * num_oh_blocks * num_ow_blocks)) % (num_oh_blocks * num_ow_blocks)) /
            num_ow_blocks;
        int64_t owi_block =
            ((task_id % (num_c_blocks * num_oh_blocks * num_ow_blocks)) % (num_oh_blocks * num_ow_blocks)) %
            num_ow_blocks;

        // caculate physical index
        int64_t ci  = ci_block * c_tile;
        int64_t ohi = ohi_block * ohb;
        int64_t owi = owi_block * owb;

        int64_t hi       = ohi * format_strides[0];
        int64_t wi       = owi * format_strides[1];
        int64_t c_remain = (c - ci) > c_tile ? c_tile : (c - ci);
        int64_t w_remain = (w + pl + pr - wi) > w_tile ? w_tile : (w + pl + pr - wi);
        int64_t h_remain = (h + pt + pd - hi) > h_tile ? h_tile : (h + pt + pd - hi);
        int64_t h_org    = hi - pt >= 0 ? hi - pt : 0;
        int64_t w_org    = wi - pl >= 0 ? wi - pl : 0;
        int64_t _pt      = (hi - pt < 0) ? pt - hi : 0;
        int64_t _pd      = (hi + h_remain) >= (h + pt) ? (hi + h_remain - h - pt) : 0;
        int64_t _pl      = (wi - pl < 0) ? pl - wi : 0;
        int64_t _pr      = (wi + w_remain) >= (w + pl) ? (wi + w_remain - w - pl) : 0;

        lhs_stride[0] = (w_remain) *c_tile * a_byte_size;
        SPINE_KERNEL_DEBUG_PROFILE(
            dwconv_packa_function(a_ptr + (batch_id * h * w * c + h_org * w * c + w_org * c + ci) * a_byte_size,
                                  w * c * a_byte_size, c * a_byte_size, h_remain - _pt - _pd, w_remain - _pl - _pr,
                                  c_remain, c_tile, _pl, _pr, _pt, _pd, (float) pad_value, fmap_tcm_ptr),
            "pack_a", context, context->tid,
            { "packed_a_size", std::to_string(h_remain * w_remain * c_tile * a_byte_size) },
            { "packed_a_to_tcm", packed_a_to_tcm ? "true" : "false" });

        for (size_t n_i = 0; n_i < group_out_channels; ++n_i) {
            if (bias_start) {
                epilogue_args->parameters.AddBias.bias = bias_start + n_i * c;
            }
            if (colsum_start) {
                epilogue_args->parameters.MMT4D.cols_sum = colsum_start + n_i * c;
            }
            if (requantscale_start) {
                epilogue_args->parameters.ReQuantAndDeQuant.scale = requantscale_start + n_i * c;
            }
            SPINE_KERNEL_DEBUG_PROFILE(
                dwconv_opt_kernel_function(
                    fmap_tcm_ptr, 0, lhs_stride, weight_buffer,
                    (kh * kw * ci) * b_byte_size + n_i * (kh * kw * num_c_blocks * c_tile) * b_byte_size, rhs_stride,
                    out_ptr,
                    (batch_id * oh * ow * oc + ohi * ow * oc + owi * oc + ci * group_out_channels + n_i) * c_byte_size,
                    out_stride, h_remain, w_remain, c_remain, c_remain * group_out_channels, c_remain, ci,
                    epilogue_args),
                "dwconv_kernel", context, context->tid, { "group_out_channels", std::to_string(group_out_channels) });
        }
    }
}

}  // namespace spacemit::operators
