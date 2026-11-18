// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <cassert>
#include <limits>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_kernel_func_types.h"
#include "spe_quantization_utils.h"

namespace mlir::speir::spekernel_ext::scalar {
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_sum_quantize_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                                MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                                int64_t n,
                                int64_t c,
                                int64_t c_start,
                                float   in_scale,
                                int32_t in_zero_point,
                                float   out_scale,
                                int32_t out_zero_point,
                                void *  epilogue) {
    static_assert(std::is_same_v<out_type, int8_t>, "quantized sum currently stores int8");
    static_assert(std::is_same_v<in_type, int8_t>, "quantized sum requires int8 input");
    static_assert(epilogue_type == EPILOGUE_TYPE_MINMAXCLIP_REQUANT);
    assert(n > 0 && n <= std::numeric_limits<int64_t>::max() / 255);
    const auto * clip = static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    (void) c_start;
    const auto * input        = static_cast<const int8_t *>(in) + in_offset;
    auto *       output       = static_cast<uint8_t *>(out) + out_offset;
    const auto   params       = PrepareQuantizedAverage(n, 1, in_scale, in_zero_point, out_scale);
    const float  clip_divisor = out_scale;
    const float  clip_min     = clip ? clip->parameters.MinMaxClip.f_min_value / clip_divisor : 0.0f;
    const float  clip_max     = clip ? clip->parameters.MinMaxClip.f_max_value / clip_divisor : 0.0f;
    for (int64_t channel = 0; channel < c; ++channel) {
        int64_t sum = 0;
        for (int64_t i = 0; i < n; ++i) {
            sum += static_cast<int32_t>(input[i * in_stride[0] + channel * in_stride[1]]);
        }
        float real = static_cast<float>(sum - params.colsum) * params.scale;
        if (clip != nullptr) {
            real = std::max(real, clip_min);
            real = std::min(real, clip_max);
        }
        const int8_t result                                             = QuantizeInt8(real, out_zero_point);
        *reinterpret_cast<out_type *>(output + channel * out_stride[0]) = result;
    }
}

#define INSTANTIATE(out_type, epilogue_type)                                                                       \
    template void spe_reduce_sum_quantize_nc<int8_t, out_type, epilogue_type>(                                     \
        void *, int64_t, const std::array<int64_t, 2> &, void *, int64_t, const std::array<int64_t, 2> &, int64_t, \
        int64_t, int64_t, float, int32_t, float, int32_t, void *)
INSTANTIATE(int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT);

#undef INSTANTIATE
}  // namespace mlir::speir::spekernel_ext::scalar
