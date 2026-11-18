// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Arithmetic migrated from thirdparty/spine-kernel; see pointwise_2d.md.
#include "asm/spe_unary_quantize_inner_kernel.h"
#include "pointwise_2d_geometry.h"
#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext::rvv {
using namespace mlir::speir::spekernel;
using namespace pointwise_detail;
namespace geometry = mlir::speir::spekernel_ext::pointwise_detail;

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Relu>(void *  in,
                                                               int64_t in_offset,
                                                               int64_t in_stride,
                                                               void *  out,
                                                               int64_t out_offset,
                                                               int64_t out_stride,
                                                               int64_t x0,
                                                               int64_t x1,
                                                               void *  config,
                                                               float   in_scale,
                                                               int32_t in_zero_point,
                                                               float   out_scale,
                                                               int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto *         in_ptr       = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *         out_ptr      = reinterpret_cast<int8_t *>(out) + out_offset;
    constexpr auto MinimumValue = numeric_limits_min<int8_t>();
    constexpr auto MaximumValue = numeric_limits_max<int8_t>();

    float out_scale_d = 1.0 / out_scale;
    _spe_unary_quantize_s8s8_relu(in_ptr, out_ptr, size, MinimumValue, MaximumValue, in_scale, out_scale_d,
                                  in_zero_point, out_zero_point, x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::LeakyRelu>(void *  in,
                                                                    int64_t in_offset,
                                                                    int64_t in_stride,
                                                                    void *  out,
                                                                    int64_t out_offset,
                                                                    int64_t out_stride,
                                                                    int64_t x0,
                                                                    int64_t x1,
                                                                    void *  config,
                                                                    float   in_scale,
                                                                    int32_t in_zero_point,
                                                                    float   out_scale,
                                                                    int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.LeakyRelu.alpha;

    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    constexpr auto MinimumValue = numeric_limits_min<int8_t>();
    constexpr auto MaximumValue = numeric_limits_max<int8_t>();

    float out_scale_d = 1.0 / out_scale;
    _spe_unary_quantize_s8s8_leakyrelu(in_ptr, out_ptr, size, MinimumValue, MaximumValue, in_scale, out_scale_d,
                                       in_zero_point, out_zero_point, alpha, x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Tanh>(void *  in,
                                                               int64_t in_offset,
                                                               int64_t in_stride,
                                                               void *  out,
                                                               int64_t out_offset,
                                                               int64_t out_stride,
                                                               int64_t x0,
                                                               int64_t x1,
                                                               void *  config,
                                                               float   in_scale,
                                                               int32_t in_zero_point,
                                                               float   out_scale,
                                                               int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto *      in_ptr      = reinterpret_cast<char *>(in) + in_offset;
    auto *      out_ptr     = reinterpret_cast<char *>(out) + out_offset;
    const float out_scale_d = 1.0 / out_scale;
    _spe_unary_quantize_s8s8_tanh(in_ptr, out_ptr, size, in_scale, out_scale_d, in_zero_point, out_zero_point, x0,
                                  in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>(void *  in,
                                                                  int64_t in_offset,
                                                                  int64_t in_stride,
                                                                  void *  out,
                                                                  int64_t out_offset,
                                                                  int64_t out_stride,
                                                                  int64_t x0,
                                                                  int64_t x1,
                                                                  void *  config,
                                                                  float   in_scale,
                                                                  int32_t in_zero_point,
                                                                  float   out_scale,
                                                                  int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    size_t      vlenb          = __riscv_vlenb();
    auto *      in_ptr         = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *      out_ptr        = reinterpret_cast<int8_t *>(out) + out_offset;
    const float out_scale_d    = 1.0 / out_scale;
    int64_t     precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    if (precision_mode == 1 && size >= 512 && vlenb == 128) {
        _spe_unary_quantize_s8s8_sigmoid_table(in_ptr, out_ptr, size, in_scale, out_scale_d, in_zero_point,
                                               out_zero_point, x0, in_stride, out_stride);
    } else {
        _spe_unary_quantize_s8s8_sigmoid(in_ptr, out_ptr, size, in_scale, out_scale_d, in_zero_point, out_zero_point,
                                         x0, in_stride, out_stride);
    }
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Clip>(void *  in,
                                                               int64_t in_offset,
                                                               int64_t in_stride,
                                                               void *  out,
                                                               int64_t out_offset,
                                                               int64_t out_stride,
                                                               int64_t x0,
                                                               int64_t x1,
                                                               void *  config,
                                                               float   in_scale,
                                                               int32_t in_zero_point,
                                                               float   out_scale,
                                                               int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              minimum   = unary_cfg->parameters.Clip.minimum;
    const float              maximum   = unary_cfg->parameters.Clip.maximum;

    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    const float out_scale_d = 1.0 / out_scale;
    _spe_unary_quantize_s8s8_clip(in_ptr, out_ptr, size, in_scale, out_scale_d, in_zero_point, out_zero_point, minimum,
                                  maximum, x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::HardSigmoid>(void *  in,
                                                                      int64_t in_offset,
                                                                      int64_t in_stride,
                                                                      void *  out,
                                                                      int64_t out_offset,
                                                                      int64_t out_stride,
                                                                      int64_t x0,
                                                                      int64_t x1,
                                                                      void *  config,
                                                                      float   in_scale,
                                                                      int32_t in_zero_point,
                                                                      float   out_scale,
                                                                      int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.HardSigmoid.alpha;
    const float              beta      = unary_cfg->parameters.HardSigmoid.beta;
    auto *                   in_ptr    = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *                   out_ptr   = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_unary_quantize_s8s8_hardsigmoid(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point,
                                         alpha, beta, x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Swish>(void *  in,
                                                                int64_t in_offset,
                                                                int64_t in_stride,
                                                                void *  out,
                                                                int64_t out_offset,
                                                                int64_t out_stride,
                                                                int64_t x0,
                                                                int64_t x1,
                                                                void *  config,
                                                                float   in_scale,
                                                                int32_t in_zero_point,
                                                                float   out_scale,
                                                                int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg      = (spe_unary_config *) config;
    const float              alpha          = unary_cfg->parameters.Swish.alpha;
    size_t                   vlenb          = __riscv_vlenb();
    auto *                   in_ptr         = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *                   out_ptr        = reinterpret_cast<int8_t *>(out) + out_offset;
    int64_t                  precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    // Ordinary Swish processes VLEN bytes per arithmetic iteration (e8,m1).
    // K3 crossover measurements retain eight such iterations for short rows;
    // table construction is shared by the rectangle, not repeated per row.
    constexpr int64_t        kMinArithmeticVectorWork   = 8;
    const int64_t            arithmetic_vectors_per_row = 1 + (size - 1) / static_cast<int64_t>(vlenb);
    const bool table_amortized = size >= 512 || x0 >= 1 + (kMinArithmeticVectorWork - 1) / arithmetic_vectors_per_row;
    if (precision_mode == 1 && table_amortized && vlenb == 128) {
        _spe_unary_quantize_s8s8_swish_table(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point,
                                             alpha, x0, in_stride, out_stride);
    } else {
        _spe_unary_quantize_s8s8_swish(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha,
                                       x0, in_stride, out_stride);
    }
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::HardSwish>(void *  in,
                                                                    int64_t in_offset,
                                                                    int64_t in_stride,
                                                                    void *  out,
                                                                    int64_t out_offset,
                                                                    int64_t out_stride,
                                                                    int64_t x0,
                                                                    int64_t x1,
                                                                    void *  config,
                                                                    float   in_scale,
                                                                    int32_t in_zero_point,
                                                                    float   out_scale,
                                                                    int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.HardSigmoid.alpha;
    const float              beta      = unary_cfg->parameters.HardSigmoid.beta;
    auto *                   in_ptr    = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *                   out_ptr   = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_unary_quantize_s8s8_hardswish(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha,
                                       beta, x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Elu>(void *  in,
                                                              int64_t in_offset,
                                                              int64_t in_stride,
                                                              void *  out,
                                                              int64_t out_offset,
                                                              int64_t out_stride,
                                                              int64_t x0,
                                                              int64_t x1,
                                                              void *  config,
                                                              float   in_scale,
                                                              int32_t in_zero_point,
                                                              float   out_scale,
                                                              int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Elu.alpha;

    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_unary_quantize_s8s8_elu(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha, x0,
                                 in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::GeluTanh>(void *  in,
                                                                   int64_t in_offset,
                                                                   int64_t in_stride,
                                                                   void *  out,
                                                                   int64_t out_offset,
                                                                   int64_t out_stride,
                                                                   int64_t x0,
                                                                   int64_t x1,
                                                                   void *  config,
                                                                   float   in_scale,
                                                                   int32_t in_zero_point,
                                                                   float   out_scale,
                                                                   int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto *  in_ptr         = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *  out_ptr        = reinterpret_cast<int8_t *>(out) + out_offset;
    size_t  vlenb          = __riscv_vlenb();
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    if (precision_mode == 1 && size >= 512 && vlenb == 128) {
        _spe_unary_quantize_s8s8_gelutanh_table(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point,
                                                out_zero_point, x0, in_stride, out_stride);
    } else {
        _spe_unary_quantize_s8s8_gelutanh(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, x0,
                                          in_stride, out_stride);
    }
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::GeluErf>(void *  in,
                                                                  int64_t in_offset,
                                                                  int64_t in_stride,
                                                                  void *  out,
                                                                  int64_t out_offset,
                                                                  int64_t out_stride,
                                                                  int64_t x0,
                                                                  int64_t x1,
                                                                  void *  config,
                                                                  float   in_scale,
                                                                  int32_t in_zero_point,
                                                                  float   out_scale,
                                                                  int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto *  in_ptr         = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *  out_ptr        = reinterpret_cast<int8_t *>(out) + out_offset;
    size_t  vlenb          = __riscv_vlenb();
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    if (precision_mode == 1 && size >= 512 && vlenb == 128) {
        _spe_unary_quantize_s8s8_geluerf_table(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point,
                                               out_zero_point, x0, in_stride, out_stride);
    } else {
        _spe_unary_quantize_s8s8_geluerf(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, x0,
                                         in_stride, out_stride);
    }
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Relu>(void *  in,
                                                                 int64_t in_offset,
                                                                 int64_t in_stride,
                                                                 void *  out,
                                                                 int64_t out_offset,
                                                                 int64_t out_stride,
                                                                 int64_t x0,
                                                                 int64_t x1,
                                                                 void *  config,
                                                                 float   in_scale,
                                                                 int32_t in_zero_point,
                                                                 float   out_scale,
                                                                 int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_relu(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, x0,
                                  in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::LeakyRelu>(void *  in,
                                                                      int64_t in_offset,
                                                                      int64_t in_stride,
                                                                      void *  out,
                                                                      int64_t out_offset,
                                                                      int64_t out_stride,
                                                                      int64_t x0,
                                                                      int64_t x1,
                                                                      void *  config,
                                                                      float   in_scale,
                                                                      int32_t in_zero_point,
                                                                      float   out_scale,
                                                                      int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.LeakyRelu.alpha;

    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_leakyrelu(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha,
                                       x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Tanh>(void *  in,
                                                                 int64_t in_offset,
                                                                 int64_t in_stride,
                                                                 void *  out,
                                                                 int64_t out_offset,
                                                                 int64_t out_stride,
                                                                 int64_t x0,
                                                                 int64_t x1,
                                                                 void *  config,
                                                                 float   in_scale,
                                                                 int32_t in_zero_point,
                                                                 float   out_scale,
                                                                 int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto * in_ptr  = reinterpret_cast<char *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<char *>(out) + out_offset;
    _spe_unary_quantize_u8u8_tanh(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, x0,
                                  in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Sigmoid>(void *  in,
                                                                    int64_t in_offset,
                                                                    int64_t in_stride,
                                                                    void *  out,
                                                                    int64_t out_offset,
                                                                    int64_t out_stride,
                                                                    int64_t x0,
                                                                    int64_t x1,
                                                                    void *  config,
                                                                    float   in_scale,
                                                                    int32_t in_zero_point,
                                                                    float   out_scale,
                                                                    int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto * in_ptr  = reinterpret_cast<char *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<char *>(out) + out_offset;
    _spe_unary_quantize_u8u8_sigmoid(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, x0,
                                     in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Clip>(void *  in,
                                                                 int64_t in_offset,
                                                                 int64_t in_stride,
                                                                 void *  out,
                                                                 int64_t out_offset,
                                                                 int64_t out_stride,
                                                                 int64_t x0,
                                                                 int64_t x1,
                                                                 void *  config,
                                                                 float   in_scale,
                                                                 int32_t in_zero_point,
                                                                 float   out_scale,
                                                                 int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              minimum   = unary_cfg->parameters.Clip.minimum;
    const float              maximum   = unary_cfg->parameters.Clip.maximum;

    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_clip(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, minimum,
                                  maximum, x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::HardSigmoid>(void *  in,
                                                                        int64_t in_offset,
                                                                        int64_t in_stride,
                                                                        void *  out,
                                                                        int64_t out_offset,
                                                                        int64_t out_stride,
                                                                        int64_t x0,
                                                                        int64_t x1,
                                                                        void *  config,
                                                                        float   in_scale,
                                                                        int32_t in_zero_point,
                                                                        float   out_scale,
                                                                        int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.HardSigmoid.alpha;
    const float              beta      = unary_cfg->parameters.HardSigmoid.beta;
    auto *                   in_ptr    = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto *                   out_ptr   = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_hardsigmoid(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point,
                                         alpha, beta, x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Swish>(void *  in,
                                                                  int64_t in_offset,
                                                                  int64_t in_stride,
                                                                  void *  out,
                                                                  int64_t out_offset,
                                                                  int64_t out_stride,
                                                                  int64_t x0,
                                                                  int64_t x1,
                                                                  void *  config,
                                                                  float   in_scale,
                                                                  int32_t in_zero_point,
                                                                  float   out_scale,
                                                                  int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Swish.alpha;
    auto *                   in_ptr    = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto *                   out_ptr   = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_swish(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha, x0,
                                   in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::HardSwish>(void *  in,
                                                                      int64_t in_offset,
                                                                      int64_t in_stride,
                                                                      void *  out,
                                                                      int64_t out_offset,
                                                                      int64_t out_stride,
                                                                      int64_t x0,
                                                                      int64_t x1,
                                                                      void *  config,
                                                                      float   in_scale,
                                                                      int32_t in_zero_point,
                                                                      float   out_scale,
                                                                      int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.HardSigmoid.alpha;
    const float              beta      = unary_cfg->parameters.HardSigmoid.beta;
    auto *                   in_ptr    = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto *                   out_ptr   = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_hardswish(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha,
                                       beta, x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Elu>(void *  in,
                                                                int64_t in_offset,
                                                                int64_t in_stride,
                                                                void *  out,
                                                                int64_t out_offset,
                                                                int64_t out_stride,
                                                                int64_t x0,
                                                                int64_t x1,
                                                                void *  config,
                                                                float   in_scale,
                                                                int32_t in_zero_point,
                                                                float   out_scale,
                                                                int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Elu.alpha;

    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;

    _spe_unary_quantize_u8u8_elu(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha, x0,
                                 in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::GeluTanh>(void *  in,
                                                                     int64_t in_offset,
                                                                     int64_t in_stride,
                                                                     void *  out,
                                                                     int64_t out_offset,
                                                                     int64_t out_stride,
                                                                     int64_t x0,
                                                                     int64_t x1,
                                                                     void *  config,
                                                                     float   in_scale,
                                                                     int32_t in_zero_point,
                                                                     float   out_scale,
                                                                     int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_gelutanh(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, x0,
                                      in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::GeluErf>(void *  in,
                                                                    int64_t in_offset,
                                                                    int64_t in_stride,
                                                                    void *  out,
                                                                    int64_t out_offset,
                                                                    int64_t out_stride,
                                                                    int64_t x0,
                                                                    int64_t x1,
                                                                    void *  config,
                                                                    float   in_scale,
                                                                    int32_t in_zero_point,
                                                                    float   out_scale,
                                                                    int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_geluerf(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, x0,
                                     in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<int8_t, float, spe_unary_op::Exp>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config,
                                                             float   in_scale,
                                                             int32_t in_zero_point,
                                                             float   out_scale,
                                                             int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto * in_ptr  = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_quantize_s8f32_exp(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, x0, in_stride, out_stride);
}

}  // namespace mlir::speir::spekernel_ext::rvv
