// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_kernel_func_types.h"

namespace mlir::speir::spekernel_ext::scalar {

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t n,
                       int64_t c,
                       int64_t c_start,
                       void *  epilogue) {
    static_assert(
        std::is_same_v<in_type, out_type> && (std::is_same_v<in_type, float> || std::is_same_v<in_type, _spe_fp16_>),
        "spekernel_ext::scalar::spe_reduce_avg_nc supports f32 and f16 only");
    static_assert(epilogue_type == EPILOGUE_TYPE_MINMAXCLIP,
                  "spekernel_ext::scalar::spe_reduce_avg_nc supports MINMAXCLIP only");
    (void) c_start;
    assert(n > 0);
    assert(c > 0);
    assert(in_stride[1] == static_cast<int64_t>(sizeof(in_type)));
    assert(out_stride[0] == static_cast<int64_t>(sizeof(out_type)));

    const auto * input  = reinterpret_cast<const int8_t *>(in) + in_offset;
    auto *       output = reinterpret_cast<int8_t *>(out) + out_offset;
    const auto * params = reinterpret_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);

    for (int64_t channel = 0; channel < c; ++channel) {
        double sum = 0.0;
        for (int64_t reduce_index = 0; reduce_index < n; ++reduce_index) {
            const auto * value =
                reinterpret_cast<const in_type *>(input + reduce_index * in_stride[0] + channel * in_stride[1]);
            sum += static_cast<double>(*value);
        }

        double average = sum / static_cast<double>(n);
        if (params != nullptr) {
            average = std::max(average, static_cast<double>(params->parameters.MinMaxClip.f_min_value));
            average = std::min(average, static_cast<double>(params->parameters.MinMaxClip.f_max_value));
        }
        *reinterpret_cast<out_type *>(output + channel * out_stride[0]) = static_cast<out_type>(average);
    }
}

}  // namespace mlir::speir::spekernel_ext::scalar

#define INSTANTIATE_EXT_REDUCE_AVG_NC(type)                                                                        \
    template void mlir::speir::spekernel_ext::scalar::spe_reduce_avg_nc<type, type, EPILOGUE_TYPE_MINMAXCLIP>(     \
        void *, int64_t, const std::array<int64_t, 2> &, void *, int64_t, const std::array<int64_t, 2> &, int64_t, \
        int64_t, int64_t, void *);

INSTANTIATE_EXT_REDUCE_AVG_NC(float)
INSTANTIATE_EXT_REDUCE_AVG_NC(_spe_fp16_)

#undef INSTANTIATE_EXT_REDUCE_AVG_NC
