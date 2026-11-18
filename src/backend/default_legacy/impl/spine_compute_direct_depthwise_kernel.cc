// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License
// TODO: AI

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_direct_depthwise_kernel.h"

#include "backend/default_legacy/impl/spine_kernel_def.h"

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
#include <riscv_vector.h>
#endif

namespace mlir::speir::spekernel {
namespace {

inline bool IsInsideConvSource(int64_t   out_pos,
                               int64_t   kernel,
                               int64_t   stride,
                               int64_t   dilation,
                               int64_t   pad,
                               int64_t   limit,
                               int64_t & input_pos) {
    input_pos = out_pos * stride + kernel * dilation - pad;
    return input_pos >= 0 && input_pos < limit;
}

inline bool IsValidDeconvSource(int64_t   pos,
                                int64_t   kernel,
                                int64_t   dilation,
                                int64_t   stride,
                                int64_t   limit,
                                int64_t & input_pos) {
    if (stride <= 0) {
        return false;
    }
    const int64_t numerator = pos - kernel * dilation;
    if (numerator < 0 || numerator % stride != 0) {
        return false;
    }
    input_pos = numerator / stride;
    return input_pos >= 0 && input_pos < limit;
}

void spe_direct_depthwise_conv2d_dyn_s8f32(const int8_t *                 input,
                                           const int8_t *                 weight,
                                           float *                        output,
                                           const std::array<int64_t, 2> & input_shape,
                                           const std::array<int64_t, 2> & output_shape,
                                           const std::array<int64_t, 2> & kernel_shape,
                                           const std::array<int64_t, 2> & stride,
                                           const std::array<int64_t, 2> & dilation,
                                           const std::array<int64_t, 4> & pad,
                                           int64_t                        batch_size,
                                           int64_t                        channels,
                                           int64_t                        task_beg,
                                           int64_t                        task_end,
                                           int32_t                        feature_zp,
                                           void *                         epilogue_raw) {
    auto * epilogue_args = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue_raw);

    const int64_t input_h  = input_shape[0];
    const int64_t input_w  = input_shape[1];
    const int64_t output_w = output_shape[1];
    const int64_t kernel_h = kernel_shape[0];
    const int64_t kernel_w = kernel_shape[1];
    const int64_t input_hw = input_h * input_w;
    (void) batch_size;

    auto * scale = epilogue_args->parameters.ReQuantAndDeQuant.scale;
    auto * bias  = epilogue_args->parameters.AddBias.bias;

    const float min_f = epilogue_args->parameters.MinMaxClip.f_min_value;
    const float max_f = epilogue_args->parameters.MinMaxClip.f_max_value;

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    const int16_t feature_zp_i16 = static_cast<int16_t>(feature_zp);
    assert(static_cast<int32_t>(feature_zp_i16) == feature_zp);
#endif

    const int64_t output_hw = output_shape[0] * output_shape[1];
    for (int64_t task = task_beg; task < task_end; ++task) {
        const int64_t batch = task / output_hw;
        const int64_t oidx  = task - batch * output_hw;
        const int64_t oh    = oidx / output_w;
        const int64_t ow    = oidx - oh * output_w;

        auto * out_ptr = output + (batch * output_hw + oidx) * channels;

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
        for (int64_t ch = 0; ch < channels;) {
            size_t     vl  = __riscv_vsetvl_e8m1(channels - ch);
            vint32m4_t acc = __riscv_vmv_v_x_i32m4(0, vl);

            for (int64_t kh = 0; kh < kernel_h; ++kh) {
                int64_t ih = 0;
                if (!IsInsideConvSource(oh, kh, stride[0], dilation[0], pad[0], input_h, ih)) {
                    continue;
                }
                for (int64_t kw = 0; kw < kernel_w; ++kw) {
                    int64_t iw = 0;
                    if (!IsInsideConvSource(ow, kw, stride[1], dilation[1], pad[1], input_w, iw)) {
                        continue;
                    }

                    const auto * input_ptr  = input + (batch * input_hw + ih * input_w + iw) * channels + ch;
                    const auto * weight_ptr = weight + (kh * kernel_w + kw) * channels + ch;
                    vint8m1_t    vin        = __riscv_vle8_v_i8m1(input_ptr, vl);
                    vint8m1_t    vw         = __riscv_vle8_v_i8m1(weight_ptr, vl);
                    vint16m2_t   vinw       = __riscv_vwcvt_x_x_v_i16m2(vin, vl);
                    vint16m2_t   vww        = __riscv_vwcvt_x_x_v_i16m2(vw, vl);
                    vinw                    = __riscv_vsub_vx_i16m2(vinw, feature_zp_i16, vl);
                    acc                     = __riscv_vwmacc_vv_i32m4(acc, vinw, vww, vl);
                }
            }

            vfloat32m4_t vf = __riscv_vfcvt_f_x_v_f32m4(acc, vl);
            vf              = __riscv_vfmul_vv_f32m4(vf, __riscv_vle32_v_f32m4(scale + ch, vl), vl);
            if (bias) {
                vf = __riscv_vfadd_vv_f32m4(vf, __riscv_vle32_v_f32m4(bias + ch, vl), vl);
            }
            vf = __riscv_vfmax_vf_f32m4(vf, min_f, vl);
            vf = __riscv_vfmin_vf_f32m4(vf, max_f, vl);
            __riscv_vse32_v_f32m4(out_ptr + ch, vf, vl);
            ch += vl;
        }
#else
        for (int64_t ch = 0; ch < channels; ++ch) {
            int32_t acc = 0;
            for (int64_t kh = 0; kh < kernel_h; ++kh) {
                int64_t ih = 0;
                if (!IsInsideConvSource(oh, kh, stride[0], dilation[0], pad[0], input_h, ih)) {
                    continue;
                }
                for (int64_t kw = 0; kw < kernel_w; ++kw) {
                    int64_t iw = 0;
                    if (!IsInsideConvSource(ow, kw, stride[1], dilation[1], pad[1], input_w, iw)) {
                        continue;
                    }
                    const int32_t in_val = input[(batch * input_hw + ih * input_w + iw) * channels + ch] - feature_zp;
                    const int32_t w_val  = weight[(kh * kernel_w + kw) * channels + ch];
                    acc += in_val * w_val;
                }
            }
            float out_val = static_cast<float>(acc) * scale[ch];
            if (bias) {
                out_val += bias[ch];
            }
            out_val     = std::max(out_val, min_f);
            out_val     = std::min(out_val, max_f);
            out_ptr[ch] = out_val;
        }
#endif
    }
}

void spe_direct_depthwise_convtranspose2d_f32(const float *                  input,
                                              const float *                  weight,
                                              float *                        output,
                                              const std::array<int64_t, 2> & input_shape,
                                              const std::array<int64_t, 2> & output_shape,
                                              const std::array<int64_t, 2> & kernel_shape,
                                              const std::array<int64_t, 2> & stride,
                                              const std::array<int64_t, 2> & dilation,
                                              const std::array<int64_t, 4> & pad,
                                              int64_t                        batch_size,
                                              int64_t                        channels,
                                              int64_t                        task_beg,
                                              int64_t                        task_end,
                                              void *                         epilogue_raw) {
    auto * epilogue_args = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue_raw);

    const int64_t input_h   = input_shape[0];
    const int64_t input_w   = input_shape[1];
    const int64_t output_w  = output_shape[1];
    const int64_t kernel_h  = kernel_shape[0];
    const int64_t kernel_w  = kernel_shape[1];
    const int64_t input_hw  = input_shape[0] * input_shape[1];
    const int64_t output_hw = output_shape[0] * output_shape[1];
    (void) batch_size;

    auto * bias = epilogue_args->parameters.AddBias.bias;

    const float min_f = epilogue_args->parameters.MinMaxClip.f_min_value;
    const float max_f = epilogue_args->parameters.MinMaxClip.f_max_value;

    for (int64_t task = task_beg; task < task_end; ++task) {
        const int64_t batch = task / output_hw;
        const int64_t oidx  = task - batch * output_hw;
        const int64_t oh    = oidx / output_w;
        const int64_t ow    = oidx - oh * output_w;

        auto * out_ptr = output + (batch * output_hw + oidx) * channels;

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
        for (int64_t ch = 0; ch < channels;) {
            size_t       vl  = __riscv_vsetvl_e32m4(channels - ch);
            vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vl);

            for (int64_t kh = 0; kh < kernel_h; ++kh) {
                int64_t ih = 0;
                if (!IsValidDeconvSource(oh + pad[0], kh, dilation[0], stride[0], input_h, ih)) {
                    continue;
                }
                for (int64_t kw = 0; kw < kernel_w; ++kw) {
                    int64_t iw = 0;
                    if (!IsValidDeconvSource(ow + pad[1], kw, dilation[1], stride[1], input_w, iw)) {
                        continue;
                    }

                    const auto * input_ptr  = input + (batch * input_hw + ih * input_w + iw) * channels + ch;
                    const auto * weight_ptr = weight + (kh * kernel_w + kw) * channels + ch;
                    acc                     = __riscv_vfmacc_vv_f32m4(acc, __riscv_vle32_v_f32m4(input_ptr, vl),
                                                                      __riscv_vle32_v_f32m4(weight_ptr, vl), vl);
                }
            }

            if (bias) {
                acc = __riscv_vfadd_vv_f32m4(acc, __riscv_vle32_v_f32m4(bias + ch, vl), vl);
            }
            acc = __riscv_vfmax_vf_f32m4(acc, min_f, vl);
            acc = __riscv_vfmin_vf_f32m4(acc, max_f, vl);
            __riscv_vse32_v_f32m4(out_ptr + ch, acc, vl);
            ch += vl;
        }
#else
        for (int64_t ch = 0; ch < channels; ++ch) {
            float acc = 0.0f;
            for (int64_t kh = 0; kh < kernel_h; ++kh) {
                int64_t ih = 0;
                if (!IsValidDeconvSource(oh + pad[0], kh, dilation[0], stride[0], input_h, ih)) {
                    continue;
                }
                for (int64_t kw = 0; kw < kernel_w; ++kw) {
                    int64_t iw = 0;
                    if (!IsValidDeconvSource(ow + pad[1], kw, dilation[1], stride[1], input_w, iw)) {
                        continue;
                    }
                    acc += input[(batch * input_hw + ih * input_w + iw) * channels + ch] *
                           weight[(kh * kernel_w + kw) * channels + ch];
                }
            }
            if (bias) {
                acc += bias[ch];
            }
            acc         = std::max(acc, min_f);
            acc         = std::min(acc, max_f);
            out_ptr[ch] = acc;
        }
#endif
    }
}

void spe_direct_depthwise_convtranspose2d_f16(const _spe_fp16_ *             input,
                                              const _spe_fp16_ *             weight,
                                              _spe_fp16_ *                   output,
                                              const std::array<int64_t, 2> & input_shape,
                                              const std::array<int64_t, 2> & output_shape,
                                              const std::array<int64_t, 2> & kernel_shape,
                                              const std::array<int64_t, 2> & stride,
                                              const std::array<int64_t, 2> & dilation,
                                              const std::array<int64_t, 4> & pad,
                                              int64_t                        batch_size,
                                              int64_t                        channels,
                                              int64_t                        task_beg,
                                              int64_t                        task_end,
                                              void *                         epilogue_raw) {
    auto * epilogue_args = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue_raw);

    const int64_t input_h   = input_shape[0];
    const int64_t input_w   = input_shape[1];
    const int64_t output_w  = output_shape[1];
    const int64_t kernel_h  = kernel_shape[0];
    const int64_t kernel_w  = kernel_shape[1];
    const int64_t input_hw  = input_shape[0] * input_shape[1];
    const int64_t output_hw = output_shape[0] * output_shape[1];
    (void) batch_size;

    auto * bias = epilogue_args->parameters.AddBias.bias;

    const float min_f = epilogue_args->parameters.MinMaxClip.f_min_value;
    const float max_f = epilogue_args->parameters.MinMaxClip.f_max_value;

    for (int64_t task = task_beg; task < task_end; ++task) {
        const int64_t batch = task / output_hw;
        const int64_t oidx  = task - batch * output_hw;
        const int64_t oh    = oidx / output_w;
        const int64_t ow    = oidx - oh * output_w;

        auto * out_ptr = output + (batch * output_hw + oidx) * channels;

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
        for (int64_t ch = 0; ch < channels;) {
            // Accumulate in fp32 for numerical accuracy, load/store in fp16.
            size_t       vl  = __riscv_vsetvl_e16m2(channels - ch);
            vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vl);

            for (int64_t kh = 0; kh < kernel_h; ++kh) {
                int64_t ih = 0;
                if (!IsValidDeconvSource(oh + pad[0], kh, dilation[0], stride[0], input_h, ih)) {
                    continue;
                }
                for (int64_t kw = 0; kw < kernel_w; ++kw) {
                    int64_t iw = 0;
                    if (!IsValidDeconvSource(ow + pad[1], kw, dilation[1], stride[1], input_w, iw)) {
                        continue;
                    }

                    const auto * input_ptr  = input + (batch * input_hw + ih * input_w + iw) * channels + ch;
                    const auto * weight_ptr = weight + (kh * kernel_w + kw) * channels + ch;
                    vfloat16m2_t vin        = __riscv_vle16_v_f16m2(input_ptr, vl);
                    vfloat16m2_t vw         = __riscv_vle16_v_f16m2(weight_ptr, vl);
                    vfloat32m4_t vin_f32    = __riscv_vfwcvt_f_f_v_f32m4(vin, vl);
                    vfloat32m4_t vw_f32     = __riscv_vfwcvt_f_f_v_f32m4(vw, vl);
                    acc                     = __riscv_vfmacc_vv_f32m4(acc, vin_f32, vw_f32, vl);
                }
            }

            if (bias) {
                acc = __riscv_vfadd_vv_f32m4(acc, __riscv_vle32_v_f32m4(bias + ch, vl), vl);
            }
            acc                  = __riscv_vfmax_vf_f32m4(acc, min_f, vl);
            acc                  = __riscv_vfmin_vf_f32m4(acc, max_f, vl);
            vfloat16m2_t acc_f16 = __riscv_vfncvt_f_f_w_f16m2(acc, vl);
            __riscv_vse16_v_f16m2(out_ptr + ch, acc_f16, vl);
            ch += vl;
        }
#else
        for (int64_t ch = 0; ch < channels; ++ch) {
            float acc = 0.0f;
            for (int64_t kh = 0; kh < kernel_h; ++kh) {
                int64_t ih = 0;
                if (!IsValidDeconvSource(oh + pad[0], kh, dilation[0], stride[0], input_h, ih)) {
                    continue;
                }
                for (int64_t kw = 0; kw < kernel_w; ++kw) {
                    int64_t iw = 0;
                    if (!IsValidDeconvSource(ow + pad[1], kw, dilation[1], stride[1], input_w, iw)) {
                        continue;
                    }
                    acc += static_cast<float>(input[(batch * input_hw + ih * input_w + iw) * channels + ch]) *
                           static_cast<float>(weight[(kh * kernel_w + kw) * channels + ch]);
                }
            }
            if (bias) {
                acc += bias[ch];
            }
            acc         = std::max(acc, min_f);
            acc         = std::min(acc, max_f);
            out_ptr[ch] = static_cast<_spe_fp16_>(acc);
        }
#endif
    }
}

}  // namespace

spe_direct_depthwise_conv2d_dyn_s8f32_function_def get_spe_direct_depthwise_conv2d_dyn_s8f32_function(uint64_t march) {
    (void) march;
    return spe_direct_depthwise_conv2d_dyn_s8f32;
}

spe_direct_depthwise_convtranspose2d_f32_function_def get_spe_direct_depthwise_convtranspose2d_f32_function(
    uint64_t march) {
    (void) march;
    return spe_direct_depthwise_convtranspose2d_f32;
}

spe_direct_depthwise_convtranspose2d_f16_function_def get_spe_direct_depthwise_convtranspose2d_f16_function(
    uint64_t march) {
    (void) march;
    return spe_direct_depthwise_convtranspose2d_f16;
}

}  // namespace mlir::speir::spekernel
