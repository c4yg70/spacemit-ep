// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_kernel_func_types.h"

namespace mlir::speir::spekernel_ext::scalar {
namespace {

inline double ApplyMinMaxClip(double value, const mlir::speir::spekernel::spe_epilogue_params_t<float> * params) {
    if (params != nullptr && !std::isnan(value)) {
        value = std::max(value, static_cast<double>(params->parameters.MinMaxClip.f_min_value));
        value = std::min(value, static_cast<double>(params->parameters.MinMaxClip.f_max_value));
    }
    return value;
}

}  // namespace

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t c,
                       int64_t n,
                       int64_t n_start,
                       void *  epilogue) {
    static_assert(
        std::is_same_v<in_type, out_type> && (std::is_same_v<in_type, float> || std::is_same_v<in_type, _spe_fp16_>),
        "spekernel_ext::scalar::spe_reduce_avg_nc supports f32 and f16 only");
    static_assert(epilogue_type == EPILOGUE_TYPE_MINMAXCLIP,
                  "spekernel_ext::scalar::spe_reduce_avg_nc supports MINMAXCLIP only");
    (void) n_start;
    assert(c > 0);
    assert(n > 0);
    assert(in_stride[1] == static_cast<int64_t>(sizeof(in_type)));
    assert(out_stride[0] == static_cast<int64_t>(sizeof(out_type)));

    const auto * input  = reinterpret_cast<const int8_t *>(in) + in_offset;
    auto *       output = reinterpret_cast<int8_t *>(out) + out_offset;
    const auto * params = reinterpret_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);

    for (int64_t ni = 0; ni < n; ++ni) {
        double sum = 0.0;
        for (int64_t ci = 0; ci < c; ++ci) {
            const auto * value = reinterpret_cast<const in_type *>(input + ni * in_stride[0] + ci * in_stride[1]);
            sum += static_cast<double>(*value);
        }
        const double average = ApplyMinMaxClip(sum / static_cast<double>(c), params);
        *reinterpret_cast<out_type *>(output + ni * out_stride[0]) = static_cast<out_type>(average);
    }
}

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t c,
                       int64_t n,
                       int64_t n_start,
                       void *  epilogue) {
    static_assert(
        std::is_same_v<in_type, out_type> && (std::is_same_v<in_type, float> || std::is_same_v<in_type, _spe_fp16_>),
        "spekernel_ext::scalar::spe_reduce_avg_cn supports f32 and f16 only");
    static_assert(epilogue_type == EPILOGUE_TYPE_MINMAXCLIP,
                  "spekernel_ext::scalar::spe_reduce_avg_cn supports MINMAXCLIP only");
    (void) n_start;
    assert(c > 0);
    assert(n > 0);
    assert(in_stride[1] == static_cast<int64_t>(sizeof(in_type)));
    assert(out_stride[0] == static_cast<int64_t>(sizeof(out_type)));

    const auto * input  = reinterpret_cast<const int8_t *>(in) + in_offset;
    auto *       output = reinterpret_cast<int8_t *>(out) + out_offset;
    const auto * params = reinterpret_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);

    for (int64_t ni = 0; ni < n; ++ni) {
        double sum = 0.0;
        for (int64_t ci = 0; ci < c; ++ci) {
            const auto * value = reinterpret_cast<const in_type *>(input + ci * in_stride[0] + ni * in_stride[1]);
            sum += static_cast<double>(*value);
        }
        const double average = ApplyMinMaxClip(sum / static_cast<double>(c), params);
        *reinterpret_cast<out_type *>(output + ni * out_stride[0]) = static_cast<out_type>(average);
    }
}

}  // namespace mlir::speir::spekernel_ext::scalar

#define INSTANTIATE_EXT_REDUCE_AVG(type)                                                                           \
    template void mlir::speir::spekernel_ext::scalar::spe_reduce_avg_nc<type, type, EPILOGUE_TYPE_MINMAXCLIP>(     \
        void *, int64_t, const std::array<int64_t, 2> &, void *, int64_t, const std::array<int64_t, 2> &, int64_t, \
        int64_t, int64_t, void *);                                                                                 \
    template void mlir::speir::spekernel_ext::scalar::spe_reduce_avg_cn<type, type, EPILOGUE_TYPE_MINMAXCLIP>(     \
        void *, int64_t, const std::array<int64_t, 2> &, void *, int64_t, const std::array<int64_t, 2> &, int64_t, \
        int64_t, int64_t, void *);

INSTANTIATE_EXT_REDUCE_AVG(float)
INSTANTIATE_EXT_REDUCE_AVG(_spe_fp16_)

#undef INSTANTIATE_EXT_REDUCE_AVG
