// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Migrated from spine-kernel spe_unary_f32.cc / spe_unary_f16.cc.
// Row kernels preserve byte pitches; config preparation is per call.

#include "asm/spe_unary_inner_kernel.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include <riscv_vector.h>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
using namespace mlir::speir::spekernel;
using namespace pointwise_detail;

namespace {
// A seven-bit rsqrt estimate is insufficient for either the F32 output or a
// half QDQ bridge. Evaluate in F32, narrowing only the final half output.
template <typename T> void ReciprocalSqrtRow(const T * input, T * output, int64_t count) {
    for (int64_t i = 0; i < count;) {
        const size_t vl = __riscv_vsetvl_e32m4(count - i);
        vfloat32m4_t value;
        if constexpr (std::is_same_v<T, float>) {
            value = __riscv_vle32_v_f32m4(input + i, vl);
        } else {
            value = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(input + i, vl), vl);
        }
        const auto result = __riscv_vfrdiv_vf_f32m4(__riscv_vfsqrt_v_f32m4(value, vl), 1.0f, vl);
        if constexpr (std::is_same_v<T, float>) {
            __riscv_vse32_v_f32m4(output + i, result, vl);
        } else {
            __riscv_vse16_v_f16m2(output + i, __riscv_vfncvt_f_f_w_f16m2(result, vl), vl);
        }
        i += vl;
    }
}
}  // namespace

template <>
void spe_unary_2d<float, float, spe_unary_op::Relu>(void *  in,
                                                    int64_t in_offset,
                                                    int64_t in_stride,
                                                    void *  out,
                                                    int64_t out_offset,
                                                    int64_t out_stride,
                                                    int64_t x0,
                                                    int64_t x1,
                                                    void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_relu(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::LeakyRelu>(void *  in,
                                                         int64_t in_offset,
                                                         int64_t in_stride,
                                                         void *  out,
                                                         int64_t out_offset,
                                                         int64_t out_stride,
                                                         int64_t x0,
                                                         int64_t x1,
                                                         void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg  = (spe_unary_config *) config;
    const float              relu_min   = 0.0f;
    const float              relu_alpha = unary_cfg->parameters.LeakyRelu.alpha;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        // max(0, x) + a * min(0, x)
        _spe_unary_f32f32_leakyrelu(in_ptr, out_ptr, x1, relu_min, relu_alpha);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Tanh>(void *  in,
                                                    int64_t in_offset,
                                                    int64_t in_stride,
                                                    void *  out,
                                                    int64_t out_offset,
                                                    int64_t out_stride,
                                                    int64_t x0,
                                                    int64_t x1,
                                                    void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_tanh(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Sigmoid>(void *  in,
                                                       int64_t in_offset,
                                                       int64_t in_stride,
                                                       void *  out,
                                                       int64_t out_offset,
                                                       int64_t out_stride,
                                                       int64_t x0,
                                                       int64_t x1,
                                                       void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_sigmoid(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Clip>(void *  in,
                                                    int64_t in_offset,
                                                    int64_t in_stride,
                                                    void *  out,
                                                    int64_t out_offset,
                                                    int64_t out_stride,
                                                    int64_t x0,
                                                    int64_t x1,
                                                    void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              minimum   = unary_cfg->parameters.Clip.minimum;
    const float              maximum   = unary_cfg->parameters.Clip.maximum;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_clip(in_ptr, out_ptr, x1, minimum, maximum);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::HardSigmoid>(void *  in,
                                                           int64_t in_offset,
                                                           int64_t in_stride,
                                                           void *  out,
                                                           int64_t out_offset,
                                                           int64_t out_stride,
                                                           int64_t x0,
                                                           int64_t x1,
                                                           void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.HardSigmoid.alpha;
    const float              beta      = unary_cfg->parameters.HardSigmoid.beta;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_hardsigmoid(in_ptr, out_ptr, x1, alpha, beta);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Swish>(void *  in,
                                                     int64_t in_offset,
                                                     int64_t in_stride,
                                                     void *  out,
                                                     int64_t out_offset,
                                                     int64_t out_stride,
                                                     int64_t x0,
                                                     int64_t x1,
                                                     void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Swish.alpha;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_swish(in_ptr, out_ptr, x1, alpha);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::HardSwish>(void *  in,
                                                         int64_t in_offset,
                                                         int64_t in_stride,
                                                         void *  out,
                                                         int64_t out_offset,
                                                         int64_t out_stride,
                                                         int64_t x0,
                                                         int64_t x1,
                                                         void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.HardSigmoid.alpha;
    const float              beta      = unary_cfg->parameters.HardSigmoid.beta;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_hardswish(in_ptr, out_ptr, x1, alpha, beta);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Elu>(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride,
                                                   int64_t x0,
                                                   int64_t x1,
                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Elu.alpha;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_elu(in_ptr, out_ptr, x1, alpha);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Selu>(void *  in,
                                                    int64_t in_offset,
                                                    int64_t in_stride,
                                                    void *  out,
                                                    int64_t out_offset,
                                                    int64_t out_stride,
                                                    int64_t x0,
                                                    int64_t x1,
                                                    void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Selu.alpha;
    const float              gamma     = unary_cfg->parameters.Selu.gamma;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_selu(in_ptr, out_ptr, x1, alpha, gamma);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::GeluTanh>(void *  in,
                                                        int64_t in_offset,
                                                        int64_t in_stride,
                                                        void *  out,
                                                        int64_t out_offset,
                                                        int64_t out_stride,
                                                        int64_t x0,
                                                        int64_t x1,
                                                        void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_gelutanh(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::GeluErf>(void *  in,
                                                       int64_t in_offset,
                                                       int64_t in_stride,
                                                       void *  out,
                                                       int64_t out_offset,
                                                       int64_t out_stride,
                                                       int64_t x0,
                                                       int64_t x1,
                                                       void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 1;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        if (precision_mode == 1) {
            _spe_unary_f32f32_quickgelu(in_ptr, out_ptr, x1);
        } else {
            _spe_unary_f32f32_geluerf(in_ptr, out_ptr, x1);
        }
    }
}

template <>
void spe_unary_2d<_spe_fp16_, float, spe_unary_op::Exp>(void *  in,
                                                        int64_t in_offset,
                                                        int64_t in_stride,
                                                        void *  out,
                                                        int64_t out_offset,
                                                        int64_t out_stride,
                                                        int64_t x0,
                                                        int64_t x1,
                                                        void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        if (precision_mode == 0) {
            _spe_unary_f16f32_exp_hp(in_ptr, out_ptr, x1);
        } else {
            _spe_unary_f16f32_exp_lp(in_ptr, out_ptr, x1);
        }
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Exp>(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride,
                                                   int64_t x0,
                                                   int64_t x1,
                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        if (precision_mode == 0) {
            _spe_unary_f32f32_exp_hp(in_ptr, out_ptr, x1);
        } else {
            _spe_unary_f32f32_exp_lp(in_ptr, out_ptr, x1);
        }
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Sqrt>(void *  in,
                                                    int64_t in_offset,
                                                    int64_t in_stride,
                                                    void *  out,
                                                    int64_t out_offset,
                                                    int64_t out_stride,
                                                    int64_t x0,
                                                    int64_t x1,
                                                    void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_sqrt(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Reciprocal>(void *  in,
                                                          int64_t in_offset,
                                                          int64_t in_stride,
                                                          void *  out,
                                                          int64_t out_offset,
                                                          int64_t out_stride,
                                                          int64_t x0,
                                                          int64_t x1,
                                                          void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_reciprocal(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::RSqrt>(void *  in,
                                                     int64_t in_offset,
                                                     int64_t in_stride,
                                                     void *  out,
                                                     int64_t out_offset,
                                                     int64_t out_stride,
                                                     int64_t x0,
                                                     int64_t x1,
                                                     void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        ReciprocalSqrtRow(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Abs>(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride,
                                                   int64_t x0,
                                                   int64_t x1,
                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_abs(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Neg>(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride,
                                                   int64_t x0,
                                                   int64_t x1,
                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_neg(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Log>(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride,
                                                   int64_t x0,
                                                   int64_t x1,
                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_log(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Sin>(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride,
                                                   int64_t x0,
                                                   int64_t x1,
                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_sin(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Cos>(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride,
                                                   int64_t x0,
                                                   int64_t x1,
                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_cos(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Erf>(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride,
                                                   int64_t x0,
                                                   int64_t x1,
                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        for (int64_t i = 0; i < x1; i++) {
            out_ptr[i] = std::erff(in_ptr[i]);
        }
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Relu>(void *  in,
                                                              int64_t in_offset,
                                                              int64_t in_stride,
                                                              void *  out,
                                                              int64_t out_offset,
                                                              int64_t out_stride,
                                                              int64_t x0,
                                                              int64_t x1,
                                                              void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_relu(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::LeakyRelu>(void *  in,
                                                                   int64_t in_offset,
                                                                   int64_t in_stride,
                                                                   void *  out,
                                                                   int64_t out_offset,
                                                                   int64_t out_stride,
                                                                   int64_t x0,
                                                                   int64_t x1,
                                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg  = (spe_unary_config *) config;
    const _spe_fp16_         relu_min   = (_spe_fp16_) (0);
    const _spe_fp16_         relu_alpha = (_spe_fp16_) (unary_cfg->parameters.LeakyRelu.alpha);
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        // max(0, x) + a * min(0, x)
        _spe_unary_f16f16_leakyrelu(in_ptr, out_ptr, x1, relu_min, relu_alpha);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Tanh>(void *  in,
                                                              int64_t in_offset,
                                                              int64_t in_stride,
                                                              void *  out,
                                                              int64_t out_offset,
                                                              int64_t out_stride,
                                                              int64_t x0,
                                                              int64_t x1,
                                                              void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_tanh(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sigmoid>(void *  in,
                                                                 int64_t in_offset,
                                                                 int64_t in_stride,
                                                                 void *  out,
                                                                 int64_t out_offset,
                                                                 int64_t out_stride,
                                                                 int64_t x0,
                                                                 int64_t x1,
                                                                 void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_sigmoid(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Clip>(void *  in,
                                                              int64_t in_offset,
                                                              int64_t in_stride,
                                                              void *  out,
                                                              int64_t out_offset,
                                                              int64_t out_stride,
                                                              int64_t x0,
                                                              int64_t x1,
                                                              void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const _spe_fp16_         minimum   = (_spe_fp16_) (unary_cfg->parameters.Clip.minimum);
    const _spe_fp16_         maximum   = (_spe_fp16_) (unary_cfg->parameters.Clip.maximum);
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_clip(in_ptr, out_ptr, x1, minimum, maximum);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSigmoid>(void *  in,
                                                                     int64_t in_offset,
                                                                     int64_t in_stride,
                                                                     void *  out,
                                                                     int64_t out_offset,
                                                                     int64_t out_stride,
                                                                     int64_t x0,
                                                                     int64_t x1,
                                                                     void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const _spe_fp16_         alpha     = _spe_fp16_(unary_cfg->parameters.HardSigmoid.alpha);
    const _spe_fp16_         beta      = _spe_fp16_(unary_cfg->parameters.HardSigmoid.beta);
    _spe_fp16_               temp_min  = (_spe_fp16_) (0);
    _spe_fp16_               temp_max  = (_spe_fp16_) (1);
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_hardsigmoid(in_ptr, out_ptr, x1, alpha, beta, temp_min, temp_max);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Swish>(void *  in,
                                                               int64_t in_offset,
                                                               int64_t in_stride,
                                                               void *  out,
                                                               int64_t out_offset,
                                                               int64_t out_stride,
                                                               int64_t x0,
                                                               int64_t x1,
                                                               void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Swish.alpha;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_swish(in_ptr, out_ptr, x1, alpha);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSwish>(void *  in,
                                                                   int64_t in_offset,
                                                                   int64_t in_stride,
                                                                   void *  out,
                                                                   int64_t out_offset,
                                                                   int64_t out_stride,
                                                                   int64_t x0,
                                                                   int64_t x1,
                                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = (float) (unary_cfg->parameters.HardSigmoid.alpha);
    const float              beta      = (float) (unary_cfg->parameters.HardSigmoid.beta);
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_hardswish(in_ptr, out_ptr, x1, alpha, beta);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Elu>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Elu.alpha;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_elu(in_ptr, out_ptr, x1, alpha);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Selu>(void *  in,
                                                              int64_t in_offset,
                                                              int64_t in_stride,
                                                              void *  out,
                                                              int64_t out_offset,
                                                              int64_t out_stride,
                                                              int64_t x0,
                                                              int64_t x1,
                                                              void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Selu.alpha;
    const float              gamma     = unary_cfg->parameters.Selu.gamma;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_selu(in_ptr, out_ptr, x1, alpha, gamma);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluTanh>(void *  in,
                                                                  int64_t in_offset,
                                                                  int64_t in_stride,
                                                                  void *  out,
                                                                  int64_t out_offset,
                                                                  int64_t out_stride,
                                                                  int64_t x0,
                                                                  int64_t x1,
                                                                  void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_gelutanh(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluErf>(void *  in,
                                                                 int64_t in_offset,
                                                                 int64_t in_stride,
                                                                 void *  out,
                                                                 int64_t out_offset,
                                                                 int64_t out_stride,
                                                                 int64_t x0,
                                                                 int64_t x1,
                                                                 void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 1;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        if (precision_mode == 1) {
            _spe_unary_f16f16_quickgelu(in_ptr, out_ptr, x1);
        } else {
            _spe_unary_f16f16_geluerf(in_ptr, out_ptr, x1);
        }
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Exp>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        if (precision_mode == 0) {
            _spe_unary_f16f16_exp_hp(in_ptr, out_ptr, x1);
        } else {
            _spe_unary_f16f16_exp_lp(in_ptr, out_ptr, x1);
        }
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sqrt>(void *  in,
                                                              int64_t in_offset,
                                                              int64_t in_stride,
                                                              void *  out,
                                                              int64_t out_offset,
                                                              int64_t out_stride,
                                                              int64_t x0,
                                                              int64_t x1,
                                                              void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_sqrt(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Reciprocal>(void *  in,
                                                                    int64_t in_offset,
                                                                    int64_t in_stride,
                                                                    void *  out,
                                                                    int64_t out_offset,
                                                                    int64_t out_stride,
                                                                    int64_t x0,
                                                                    int64_t x1,
                                                                    void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_reciprocal(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::RSqrt>(void *  in,
                                                               int64_t in_offset,
                                                               int64_t in_stride,
                                                               void *  out,
                                                               int64_t out_offset,
                                                               int64_t out_stride,
                                                               int64_t x0,
                                                               int64_t x1,
                                                               void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        ReciprocalSqrtRow(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Abs>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_abs(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Neg>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_neg(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Log>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_log(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sin>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_sin(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Cos>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_cos(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Erf>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        for (int64_t i = 0; i < x1; i++) {
            out_ptr[i] = (_spe_fp16_) std::erff((float) in_ptr[i]);
        }
    }
}

}  // namespace mlir::speir::spekernel_ext::rvv
