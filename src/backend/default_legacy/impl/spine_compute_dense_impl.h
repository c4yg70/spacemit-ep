// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_dense_dispatch.h"
#include "backend/default_legacy/impl/spine_kernel_def.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

// [oc, ic, k] -> [oc, k, ic]
template <typename weight_type>
void SpineReorderConvFilter(const weight_type * input,
                            weight_type *       output,
                            size_t              output_channels,
                            size_t              input_channels,
                            size_t              kernel_size,
                            size_t              expand_kernel_size    = 0,
                            size_t              expand_input_channels = 0,
                            weight_type         padding_value         = (weight_type) 0) {
    size_t channel_stride = (input_channels + expand_input_channels);
    size_t kernel_stride  = (kernel_size + expand_kernel_size);

    for (size_t oc = 0; oc < output_channels; oc++) {
        size_t input_oc_offset  = oc * kernel_size * input_channels;
        size_t output_oc_offset = oc * channel_stride * kernel_stride;
#ifdef __riscv_v_intrinsic
        size_t ic = 0;
        if constexpr (sizeof(weight_type) == 1) {
            auto * output_raw = (uint8_t *) (output + output_oc_offset);
            auto * input_raw  = (uint8_t *) (input + input_oc_offset);
            size_t vl;
            for (; ic < input_channels - 1; ic += 2, output_raw += 2, input_raw += kernel_size * 2) {
                int64_t kernel_size_temp = kernel_size;
                for (; kernel_size_temp > 0; kernel_size_temp -= vl) {
                    int64_t kernel_offset = kernel_size - kernel_size_temp;
                    vl                    = __riscv_vsetvl_e8m4(kernel_size_temp);

                    vuint8m4_t vec_src   = __riscv_vle8_v_u8m4(input_raw + kernel_offset, vl);
                    vuint8m4_t vec_src_1 = __riscv_vle8_v_u8m4(input_raw + kernel_size + kernel_offset, vl);

                    __riscv_vsse8_v_u8m4(output_raw + kernel_offset * channel_stride, channel_stride, vec_src, vl);
                    __riscv_vsse8_v_u8m4(output_raw + (kernel_offset * channel_stride) + 1, channel_stride, vec_src_1,
                                         vl);
                }
            }

            for (; ic < input_channels; ic++, output_raw++, input_raw += kernel_size) {
                int64_t kernel_size_temp = kernel_size;
                for (; kernel_size_temp > 0; kernel_size_temp -= vl) {
                    int64_t kernel_offset = kernel_size - kernel_size_temp;
                    vl                    = __riscv_vsetvl_e8m4(kernel_size_temp);
                    vuint8m4_t vec_src    = __riscv_vle8_v_u8m4(input_raw + kernel_offset, vl);
                    __riscv_vsse8_v_u8m4(output_raw + kernel_offset * channel_stride, channel_stride, vec_src, vl);
                }
            }
        } else if constexpr (sizeof(weight_type) == 4) {
            auto * output_raw = (uint32_t *) (output + output_oc_offset);
            auto * input_raw  = (uint32_t *) (input + input_oc_offset);
            for (; ic < input_channels; ic++, output_raw++, input_raw += kernel_size) {
                size_t  vl;
                int64_t kernel_size_temp = kernel_size;
                for (; kernel_size_temp > 0; kernel_size_temp -= vl) {
                    int64_t kernel_offset = kernel_size - kernel_size_temp;
                    vl                    = __riscv_vsetvl_e32m4(kernel_size_temp);
                    vuint32m4_t vec_src   = __riscv_vle32_v_u32m4(input_raw + kernel_offset, vl);
                    __riscv_vsse32_v_u32m4(output_raw + kernel_offset * channel_stride,
                                           channel_stride * sizeof(weight_type), vec_src, vl);
                }
            }
        } else if constexpr (sizeof(weight_type) == 2) {
            auto * output_raw = (int16_t *) (output + output_oc_offset);
            auto * input_raw  = (int16_t *) (input + input_oc_offset);
            size_t vl;
            for (; ic < input_channels - 1; ic += 2, output_raw += 2, input_raw += kernel_size * 2) {
                int64_t kernel_size_temp = kernel_size;
                for (; kernel_size_temp > 0; kernel_size_temp -= vl) {
                    int64_t kernel_offset = kernel_size - kernel_size_temp;

                    vl                   = __riscv_vsetvl_e16m4(kernel_size_temp);
                    vint16m4_t vec_src   = __riscv_vle16_v_i16m4(input_raw + kernel_offset, vl);
                    vint16m4_t vec_src_1 = __riscv_vle16_v_i16m4(input_raw + kernel_size + kernel_offset, vl);
                    __riscv_vsse16_v_i16m4(output_raw + kernel_offset * channel_stride,
                                           channel_stride * sizeof(weight_type), vec_src, vl);
                    __riscv_vsse16_v_i16m4(output_raw + (kernel_offset * channel_stride) + 1,
                                           channel_stride * sizeof(weight_type), vec_src_1, vl);
                }
            }

            for (; ic < input_channels; ic++, output_raw++, input_raw += kernel_size) {
                int64_t kernel_size_temp = kernel_size;
                for (; kernel_size_temp > 0; kernel_size_temp -= vl) {
                    int64_t kernel_offset = kernel_size - kernel_size_temp;
                    vl                    = __riscv_vsetvl_e16m4(kernel_size_temp);
                    vint16m4_t vec_src    = __riscv_vle16_v_i16m4(input_raw + kernel_offset, vl);
                    __riscv_vsse16_v_i16m4(output_raw + kernel_offset * channel_stride,
                                           channel_stride * sizeof(weight_type), vec_src, vl);
                }
            }
        } else {
            throw std::invalid_argument("unsupported data type for SpineReorderConvFilter");
        }

        for (; ic < (input_channels + expand_input_channels); ic++) {
            for (size_t k = 0; k < kernel_size; k++) {
                output[output_oc_offset + (k * channel_stride) + ic] = padding_value;
            }
        }
#else
        for (size_t k = 0; k < kernel_size; k++) {
            for (size_t ic = 0; ic < (input_channels + expand_input_channels); ic++) {
                if (ic < input_channels) {
                    output[output_oc_offset + (k * channel_stride) + ic] =
                        input[input_oc_offset + (ic * kernel_size) + k];
                } else {
                    output[output_oc_offset + (k * channel_stride) + ic] = padding_value;
                }
            }
        }
#endif

        for (size_t k = 0; k < expand_kernel_size; k++) {
            for (size_t ic = 0; ic < channel_stride; ic++) {
                output[output_oc_offset + ((k + kernel_size) * channel_stride) + ic] = padding_value;
            }
        }
    }
}

// [oc, ic, k] -> [oc, k + expand_kernel_size, ic + expand_input_channels]
template <typename weight_type>
void SpineReorderConv2DFilter(const weight_type * input,
                              weight_type *       output,
                              size_t              output_channels,
                              size_t              input_channels,
                              size_t              kernel_h,
                              size_t              kernel_w,
                              size_t              expand_kernel_w       = 0,
                              size_t              expand_input_channels = 0,
                              weight_type         padding_value         = (weight_type) 0) {
    size_t kernel_size    = kernel_h * kernel_w;
    size_t channel_stride = (input_channels + expand_input_channels);
    size_t kernel_stride  = kernel_h * (kernel_w + expand_kernel_w);
    for (size_t oc = 0; oc < output_channels; oc++) {
        size_t input_oc_offset  = oc * kernel_size * input_channels;
        size_t output_oc_offset = oc * channel_stride * kernel_stride;
        for (size_t kh = 0; kh < kernel_h; kh++) {
            for (size_t kw = 0; kw < (kernel_w + expand_kernel_w); kw++) {
                size_t ki = kh * kernel_w + kw;
                size_t ko = kh * (kernel_w + expand_kernel_w) + kw;
                if (kw < kernel_w) {
                    for (size_t ic = 0; ic < (input_channels + expand_input_channels); ic++) {
                        if (ic < input_channels) {
                            output[output_oc_offset + (ko * channel_stride) + ic] =
                                input[input_oc_offset + (ic * kernel_size) + ki];
                        } else {
                            output[output_oc_offset + (ko * channel_stride) + ic] = padding_value;
                        }
                    }
                } else {
                    for (size_t ic = 0; ic < (input_channels + expand_input_channels); ic++) {
                        output[output_oc_offset + (ko * channel_stride) + ic] = padding_value;
                    }
                }
            }
        }
    }
}

template <typename weight_type>
void SpineGemmColSumNK(void *    weight,
                       int64_t   n_stride,
                       int64_t   k_stride,
                       int32_t * weight_col_sum,
                       int64_t   n,
                       int64_t   k,
                       int64_t   nb,
                       int64_t   kb,
                       int32_t   weight_zp) {
    auto * weight_raw = reinterpret_cast<int8_t *>(weight);

    auto    k_align       = ::spacemit::utils::ceil_align(k, kb);
    int32_t col_sum_extra = (k_align - k) * weight_zp;
    int64_t nc            = 0;
    for (int64_t ni = 0; ni < n; ni += nb, nc++) {
        int64_t nb_real = std::min(nb, n - ni);
        int64_t i       = 0;
        for (; i < nb_real; i++, weight_raw += n_stride) {
            auto *  weight_ptr = reinterpret_cast<weight_type *>(weight_raw);
            int32_t col_sum    = col_sum_extra;
#ifdef __riscv_v_intrinsic
            int64_t    k_temp    = k;
            int64_t    vl        = __riscv_vsetvlmax_e32m4();
            vint32m4_t col_sum_v = __riscv_vmv_v_x_i32m4(0, vl);
            for (; k_temp > 0; k_temp -= vl, weight_ptr += vl) {
                if constexpr (std::is_same_v<weight_type, int8_t>) {
                    vl                    = __riscv_vsetvl_e8m1(k_temp);
                    vint8m1_t  vec_src    = __riscv_vle8_v_i8m1(weight_ptr, vl);
                    vint16m2_t vec_src_16 = __riscv_vwcvt_x_x_v_i16m2(vec_src, vl);
                    col_sum_v             = __riscv_vwmacc_vx_i32m4(col_sum_v, 1, vec_src_16, vl);
                } else {
                    throw std::invalid_argument("dtype not support");
                }
            }

            vl                      = __riscv_vsetvlmax_e32m1();
            vint32m1_t col_sum_init = __riscv_vmv_v_x_i32m1(0, vl);
            vl                      = __riscv_vsetvlmax_e32m4();
            col_sum_init            = __riscv_vredsum_vs_i32m4_i32m1(col_sum_v, col_sum_init, vl);
            col_sum += __riscv_vmv_x(col_sum_init);
#else
            for (int64_t ki = 0; ki < k; ki++) {
                col_sum += static_cast<int32_t>(weight_ptr[ki]);
            }
#endif
            weight_col_sum[nc * nb + i] = col_sum;
        }
    }
}

template <typename weight_type>
void SpineGemmColSumKN(void *    weight,
                       int64_t   n_stride,
                       int64_t   k_stride,
                       int32_t * weight_col_sum,
                       int64_t   n,
                       int64_t   k,
                       int64_t   nb,
                       int64_t   kb,
                       int32_t   weight_zp) {
    auto * weight_raw = reinterpret_cast<int8_t *>(weight);

    auto    k_align       = ::spacemit::utils::ceil_align(k, kb);
    int32_t col_sum_extra = (k_align - k) * weight_zp;
#ifdef __riscv_v_intrinsic
    if constexpr (std::is_same_v<weight_type, int8_t>) {
        for (int64_t ni = 0; ni < n;) {
            int64_t    vl        = __riscv_vsetvl_e8m1(n - ni);
            vint32m4_t col_sum_v = __riscv_vmv_v_x_i32m4(col_sum_extra, vl);
            for (int64_t ki = 0; ki < k; ki++) {
                vint8m1_t  vec_src    = __riscv_vle8_v_i8m1(weight_raw + ni + ki * k_stride, vl);
                vint16m2_t vec_src_16 = __riscv_vwcvt_x_x_v_i16m2(vec_src, vl);
                col_sum_v             = __riscv_vwmacc_vx_i32m4(col_sum_v, 1, vec_src_16, vl);
            }
            __riscv_vse32_v_i32m4(weight_col_sum + ni, col_sum_v, vl);
            ni += vl;
        }
    } else {
        throw std::invalid_argument("dtype not support");
    }
#else
    for (int64_t ni = 0; ni < n; ni++) {
        auto *  weight_ptr = weight_raw + ni;
        int32_t col_sum    = col_sum_extra;
        for (int64_t ki = 0; ki < k; ki++) {
            col_sum += static_cast<int32_t>(*reinterpret_cast<weight_type *>(weight_ptr + ki * k_stride));
        }
        weight_col_sum[ni] = col_sum;
    }
#endif
}

template <typename weight_type>
void SpineGemmRowSum(void *    feature,
                     int64_t   m_stride,
                     int64_t   k_stride,
                     int32_t * feature_row_sum,
                     int64_t   m,
                     int64_t   k,
                     int64_t   mb,
                     int64_t   kb,
                     int32_t   feature_zp,
                     int32_t   weight_zp) {
    auto *  feature_raw   = reinterpret_cast<int8_t *>(feature);
    auto    k_align       = ::spacemit::utils::ceil_align(k, kb);
    int32_t col_sum_extra = (k_align - k) * feature_zp;
    int64_t mc            = 0;
    for (int64_t mi = 0; mi < m; mi += mb, mc++) {
        int64_t mb_real = std::min(mb, m - mi);
        int64_t i       = 0;
        for (; i < mb_real; i++, feature_raw += m_stride) {
            auto *  feature_ptr = reinterpret_cast<weight_type *>(feature_raw);
            int32_t col_sum     = col_sum_extra;
#ifdef __riscv_v_intrinsic
            int64_t    k_temp    = k;
            size_t     vl        = __riscv_vsetvlmax_e32m4();
            vint32m4_t col_sum_v = __riscv_vmv_v_x_i32m4(0, vl);
            for (; k_temp > 0; k_temp -= vl, feature_ptr += vl) {
                if constexpr (std::is_same_v<weight_type, int8_t>) {
                    vl                    = __riscv_vsetvl_e8m1(k_temp);
                    vint8m1_t  vec_src    = __riscv_vle8_v_i8m1(feature_ptr, vl);
                    vint16m2_t vec_src_16 = __riscv_vwcvt_x_x_v_i16m2(vec_src, vl);
                    col_sum_v             = __riscv_vwmacc_vx_i32m4(col_sum_v, 1, vec_src_16, vl);
                } else {
                    throw std::invalid_argument("dtype not support");
                }
            }

            vl                      = __riscv_vsetvlmax_e32m1();
            vint32m1_t col_sum_init = __riscv_vmv_v_x_i32m1(0, vl);
            vl                      = __riscv_vsetvlmax_e32m4();
            col_sum_init            = __riscv_vredsum_vs_i32m4_i32m1(col_sum_v, col_sum_init, vl);
            col_sum += __riscv_vmv_x(col_sum_init);
#else
            for (int64_t ki = 0; ki < k; ki++) {
                col_sum += static_cast<int32_t>(feature_ptr[ki]);
            }
#endif
            feature_row_sum[mc * mb + i] = -col_sum * weight_zp + feature_zp * weight_zp * k_align;
        }
    }
}

template <typename weight_type>
void SpineReorderDWConvFilter(const weight_type * weight_src_data,
                              weight_type *       packed_buffer,
                              size_t              kh,
                              size_t              kw,
                              size_t              input_channel,
                              size_t              output_channel,
                              size_t              dilations_h,
                              size_t              dilations_w,
                              size_t              cb,
                              weight_type         padding_value = (weight_type) 0) {
    assert(input_channel > 0);
    assert(output_channel > 0);
    assert(kh > 0 && kw > 0);
    assert(cb > 0);
    assert(output_channel % input_channel == 0);
    size_t n_val = output_channel / input_channel;
    size_t cc    = (input_channel + cb - 1) / cb;
    if (input_channel == output_channel) {
        for (size_t cci = 0; cci < cc; ++cci) {
            auto src = (weight_src_data) + cci * cb * kh * kw;
            auto dst = (packed_buffer) + cci * cb * kh * kw;

            const size_t c_remain = (input_channel - cci * cb) > cb ? cb : (input_channel - cci * cb);

            for (size_t hi = 0; hi < kh; ++hi) {
                for (size_t wi = 0; wi < kw; ++wi) {
                    auto dst_tmp = (dst + (hi * kw + wi) * cb);
                    for (size_t cbi = 0; cbi < c_remain; ++cbi) {
                        dst_tmp[cbi] = src[cbi * kh * kw + hi * kw + wi];
                    }
                }
            }
        }
    } else {
        for (size_t n = 0; n < n_val; ++n) {
            for (size_t cci = 0; cci < cc; ++cci) {
                auto src = (weight_src_data) + cci * cb * kh * kw * n_val;
                auto dst = (packed_buffer) + cci * cb * kh * kw + n * cc * cb * kh * kw;

                const size_t c_remain = (input_channel - cci * cb) > cb ? cb : (input_channel - cci * cb);

                for (size_t hi = 0; hi < kh; ++hi) {
                    for (size_t wi = 0; wi < kw; ++wi) {
                        auto dst_tmp = (dst + (hi * kw + wi) * cb);
                        for (size_t cbi = 0; cbi < c_remain; ++cbi) {
                            dst_tmp[cbi] = src[cbi * kh * kw * n_val + kh * kw * n + hi * kw + wi];
                        }
                    }
                }
            }
        }
    }
}

template <typename epilogue_type>
void SpineGemmEpilogue(void *    epilogue,
                       float *   weight_scale,
                       int64_t   weight_scale_size,
                       float *   bias,
                       int64_t   bias_size,
                       int32_t * weight_col_sum,
                       int64_t   n_idx,
                       int64_t   n,
                       int64_t   nb,
                       float     input_scale,
                       int32_t   input_zero_point,
                       float     output_scale,
                       int32_t   output_zero_point) {
    auto * epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<epilogue_type> *>(epilogue);

    auto * out_scale_raw = reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                           (n_idx / nb) * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0;

    auto * out_col_sum_raw = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                             (n_idx / nb) * epilogue_params->parameters.MMT4D.cols_sum_stride_0;

    auto * out_bias_raw = epilogue_params->parameters.AddBias.bias ?
                              reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                  (n_idx / nb) * epilogue_params->parameters.AddBias.bias_stride_0 :
                              nullptr;

    int64_t nc      = 0;
    int64_t ni_real = 0;
    for (int64_t ni = 0; ni < n; ni += nb, nc++,
                 out_scale_raw += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                 out_col_sum_raw += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                 out_bias_raw += epilogue_params->parameters.AddBias.bias_stride_0, weight_col_sum += nb) {
        int64_t nb_real = std::min(nb, n - ni);
        int64_t i       = 0;
        for (; i < nb_real; i++) {
            auto * out_scale_ptr   = reinterpret_cast<epilogue_type *>(out_scale_raw);
            auto * out_col_sum_ptr = reinterpret_cast<int32_t *>(out_col_sum_raw);
            auto * out_bias_ptr    = reinterpret_cast<epilogue_type *>(out_bias_raw);

            auto  weight_scale_value = weight_scale_size > 1 ? weight_scale[ni_real + i] : weight_scale[0];
            auto  col_sum            = weight_col_sum[i];
            float rep_output_scale   = 1.0f / output_scale;

            if constexpr (std::is_same_v<epilogue_type, float>) {
                // nearbyintf((acc + colsum) * scale + bias) + zp
                if (epilogue_params->parameters.AddBias.bias) {
                    float bias_value = bias ? bias[ni_real + i] : 0.0f;
                    out_bias_ptr[i]  = bias_value * rep_output_scale;
                }
                out_col_sum_ptr[i] = col_sum * (-input_zero_point);
                out_scale_ptr[i]   = weight_scale_value * input_scale * rep_output_scale;
            } else if constexpr (std::is_same_v<epilogue_type, _spe_fp16_>) {
                // nearbyintf(acc * scale + bias)
                float scale_value = weight_scale_value * input_scale * rep_output_scale;
                if (epilogue_params->parameters.AddBias.bias) {
                    float bias_value = col_sum * (-input_zero_point) * scale_value;
                    bias_value += bias ? (bias[ni_real + i] * rep_output_scale) : 0;
                    bias_value += output_zero_point;
                    out_bias_ptr[i] = static_cast<_spe_fp16_>(bias_value);
                }

                out_scale_ptr[i] = static_cast<_spe_fp16_>(scale_value);
            } else {
                throw std::invalid_argument("epilogue not implemented");
            }
        }

        ni_real += nb_real;
    }

    (void) bias_size;
}

template <typename T, typename epilogue_type>
void SpineGemmEpilogueFp(void * epilogue, void * bias, int64_t bias_size, int64_t n_idx, int64_t n, int64_t nb) {
    auto * epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    auto * out_bias_raw    = reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          (n_idx / nb) * epilogue_params->parameters.AddBias.bias_stride_0;
    if (out_bias_raw == nullptr) {
        return;
    }
    auto * bias_ptr = reinterpret_cast<T *>(bias);

    int64_t nc      = 0;
    int64_t ni_real = 0;
    for (int64_t ni = 0; ni < n;  //
         ni += nb, nc++,          //
         out_bias_raw += epilogue_params->parameters.AddBias.bias_stride_0) {
        auto *  out_bias_ptr = reinterpret_cast<epilogue_type *>(out_bias_raw);
        int64_t nb_real      = std::min(nb, n - ni);
        int64_t i            = 0;
        for (; i < nb_real; i++) {
            float bias_value = 0.0f;
            if (bias_ptr) {
                bias_value = bias_ptr[ni_real + i];
            }
            out_bias_ptr[i] = bias_value;
        }

        ni_real += nb_real;
    }

    (void) bias_size;
}

struct SpineGemmDispatchMMT4D : SpineDenseDispatch {
    using SpineDenseDispatch::SpineDenseDispatch;

    using gemm_block_function_call = std::function<void(SpineComputeContext *,
                                                        SpineGemmDispatchMMT4D *,
                                                        BlockPtr<2> &,
                                                        BlockPtr<2> &,
                                                        BlockPtr<2> &,
                                                        int64_t,
                                                        int64_t,
                                                        int64_t,
                                                        int64_t,
                                                        void *,
                                                        void *,
                                                        void *)>;
    // kernel sum per N
    int32_t * kernel_col_zp;
    int32_t * kernel_col_sum;

    // for gemm kernel
    int64_t gemm_batch{ 0 };
    int64_t gemm_m{ 0 };
    int64_t gemm_n{ 0 };
    int64_t gemm_k{ 0 };

    int64_t gemm_m_tile{ 0 };
    int64_t gemm_n_tile{ 0 };

    int64_t gemm_m_thread{ 0 };
    int64_t gemm_n_thread{ 0 };

    mlir::speir::spekernel::spe_pack_function_def  pack_function;
    mlir::speir::spekernel::spe_pack_function_def  repack_function;
    mlir::speir::spekernel::spe_pack_function_def  pack_b_function;
    mlir::speir::spekernel::spe_mmt4d_function_def kernel_function;
    mlir::speir::spekernel::spe_mmt4d_function_def kernel_repack_function;
    gemm_block_function_call                       gemm_block_function;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;

    bool SpecialLayout(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    void ReCompileLayout(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    void ReCompileLayoutPost(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    void Dispatch(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    void ReDispatch(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    bool Support(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    virtual void SetGemmShapeInfo(SpineDefaultLegacyGraphExecutor &, SpineOperator *);

    virtual void SetFunctionPackB(SpineDefaultLegacyGraphExecutor &,
                                  SpineOperator *,
                                  const uint64_t pack_core_info_u64);

    virtual void PackOnlineWeight(SpineComputeContext *, SpineOperatorPackedTensor *);

    virtual void PackOnlineRowSum(SpineComputeContext *, SpineOperatorPackedTensor *, void *);

    virtual BlockPtr<2> MakeThreadedABlockPtr(SpineOperatorPackedTensor & a_tensor_pkg,
                                              int8_t *                    a_ptr,
                                              int64_t                     batch_index,
                                              int64_t                     threaded_m_tile);

    virtual BlockPtr<2> MakeThreadedCBlockPtr(SpineOperatorPackedTensor & c_tensor_pkg,
                                              int8_t *                    c_ptr,
                                              int64_t                     batch_index,
                                              int64_t                     threaded_m_tile,
                                              int64_t                     threaded_n_tile);

    void InitDenseQuantParameters(SpineDefaultLegacyGraphExecutor &,
                                  SpineOperator *,
                                  int64_t,
                                  bool enable_fp16_epilogue = false);

    void DynamicQuantizeInputUpdate(SpineComputeContext *,
                                    SpineOperatorPackedTensor * input_tensors,
                                    int64_t                     input_tensor_size);

    void DynamicQuantizeEpilogueUpdate(SpineComputeContext *,
                                       SpineOperatorPackedTensor * input_tensors,
                                       int64_t                     input_tensor_size,
                                       SpineOperatorPackedTensor * output_tensors,
                                       int64_t                     output_tensor_size,
                                       int64_t,
                                       int64_t,
                                       int64_t,
                                       void * epilogue);

    virtual void SetMMT4DKernelConfig(SpineDefaultLegacyGraphExecutor &, SpineOperator *);

    virtual void SetMMT4DTile(SpineDefaultLegacyGraphExecutor &, SpineOperator *, int64_t, int64_t);

    virtual void InitDenseEpilogue(SpineDefaultLegacyGraphExecutor &, SpineOperator *, int64_t);

    virtual void RecompileDenseEpilogue(SpineDefaultLegacyGraphExecutor &, SpineOperator *, int64_t);

    virtual void SetDenseEpilogue(SpineComputeContext *,
                                  SpineOperatorPackedTensor &,
                                  SpineOperatorPackedTensor &,
                                  SpineOperatorPackedTensor &,
                                  SpineOperatorPackedTensor *,
                                  SpineOperatorPackedTensor *,
                                  void *,
                                  int64_t,
                                  void *);
};

}  // namespace spacemit::operators
