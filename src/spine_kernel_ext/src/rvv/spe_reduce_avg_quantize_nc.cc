// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "quantized_average.h"
#include <cassert>
#include <limits>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_kernel_func_types.h"
#include "spe_quantization_utils.h"

namespace mlir::speir::spekernel_ext::rvv {
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_quantize_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                                MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                                int64_t n,
                                int64_t c,
                                int64_t c_start,
                                float   in_scale,
                                int32_t in_zero_point,
                                float   out_scale,
                                int32_t out_zero_point,
                                void *  epilogue) {
    static_assert(std::is_same_v<out_type, int8_t> || std::is_same_v<out_type, float> ||
                  std::is_same_v<out_type, _spe_fp16_>);
    static_assert(std::is_same_v<in_type, int8_t>, "quantized average requires int8 input");
    static_assert((std::is_same_v<out_type, int8_t> && epilogue_type == EPILOGUE_TYPE_MINMAXCLIP_REQUANT) ||
                      (!std::is_same_v<out_type, int8_t> && epilogue_type == EPILOGUE_TYPE_MINMAXCLIP_DEQUANT),
                  "quantized average output and epilogue must agree");
    assert(n > 0);
    const auto * clip = static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    (void) c_start;
    // Keep the general byte-strided ABI and int64 accumulation fallback. With
    // an i8 zero point, 255*n bounds every corrected channel sum.
    if (in_stride[1] != 1 || out_stride[0] != sizeof(out_type) || n > std::numeric_limits<int32_t>::max() / 255 ||
        in_zero_point < -128 || in_zero_point > 127 ||
        (std::is_same_v<out_type, int8_t> && (out_zero_point < -128 || out_zero_point > 127))) {
        scalar::spe_reduce_avg_quantize_nc<in_type, out_type, epilogue_type>(
            in, in_offset, in_stride, out, out_offset, out_stride, n, c, c_start, in_scale, in_zero_point, out_scale,
            out_zero_point, epilogue);
        return;
    }
    const auto * input  = static_cast<const int8_t *>(in) + in_offset;
    auto *       output = static_cast<uint8_t *>(out) + out_offset;
    const auto   params =
        PrepareQuantizedAverage(n, n, in_scale, in_zero_point, std::is_same_v<out_type, int8_t> ? out_scale : 1.0f);
    const float clip_divisor = std::is_same_v<out_type, int8_t> ? out_scale : 1.0f;
    const float clip_min     = clip ? clip->parameters.MinMaxClip.f_min_value / clip_divisor : 0.0f;
    const float clip_max     = clip ? clip->parameters.MinMaxClip.f_max_value / clip_divisor : 0.0f;
    for (int64_t channel = 0; channel < c;) {
        const size_t vl = __riscv_vsetvl_e8m1(c - channel);
        auto         a  = __riscv_vmv_v_x_i32m4(-params.colsum, vl);
        auto         b  = __riscv_vmv_v_x_i32m4(0, vl);
        int64_t      i  = 0;
        for (; i + 1 < n; i += 2) {
            a = AddAverageTap(a, input + i * in_stride[0] + channel, vl);
            b = AddAverageTap(b, input + (i + 1) * in_stride[0] + channel, vl);
        }
        a = __riscv_vadd_vv_i32m4(a, b, vl);
        if (i < n) {
            a = AddAverageTap(a, input + i * in_stride[0] + channel, vl);
        }
        auto average = __riscv_vfmul_vf_f32m4(__riscv_vfcvt_f_x_v_f32m4(a, vl), params.scale, vl);
        if (clip != nullptr) {
            average = __riscv_vfmax_vf_f32m4(average, clip_min, vl);
            average = __riscv_vfmin_vf_f32m4(average, clip_max, vl);
        }
        auto * dst = reinterpret_cast<out_type *>(output + channel * sizeof(out_type));
        if constexpr (std::is_same_v<out_type, int8_t>) {
            __riscv_vse8_v_i8m1(dst, QuantizeAverage(average, out_zero_point, vl), vl);
        } else if constexpr (std::is_same_v<out_type, float>) {
            __riscv_vse32_v_f32m4(dst, average, vl);
        } else {
            __riscv_vse16_v_f16m2(dst, __riscv_vfncvt_f_f_w_f16m2(average, vl), vl);
        }
        channel += vl;
    }
}

#define INSTANTIATE(out_type, epilogue_type)                                                                       \
    template void spe_reduce_avg_quantize_nc<int8_t, out_type, epilogue_type>(                                     \
        void *, int64_t, const std::array<int64_t, 2> &, void *, int64_t, const std::array<int64_t, 2> &, int64_t, \
        int64_t, int64_t, float, int32_t, float, int32_t, void *)
INSTANTIATE(int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT);
INSTANTIATE(float, EPILOGUE_TYPE_MINMAXCLIP_DEQUANT);
INSTANTIATE(_spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP_DEQUANT);
#undef INSTANTIATE
}  // namespace mlir::speir::spekernel_ext::rvv
