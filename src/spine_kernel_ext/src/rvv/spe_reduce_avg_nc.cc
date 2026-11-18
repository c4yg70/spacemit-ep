// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// NHWC global-average reduction. Channels are contiguous, so RVV walks one
// channel vector at a time and accumulates that vector across all N spatial
// rows. The f16 path widens every load and accumulates in f32, then narrows
// once when storing the final average.

#include <riscv_vector.h>

#include <cassert>
#include <cstdint>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_kernel_func_types.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {

inline vfloat32m4_t Clip(vfloat32m4_t                                                 value,
                         const mlir::speir::spekernel::spe_epilogue_params_t<float> * params,
                         size_t                                                       vl) {
    if (params == nullptr) {
        return value;
    }
    const vfloat32m4_t original = value;
    const vbool8_t     nan      = __riscv_vmfne_vv_f32m4_b8(value, value, vl);
    value                       = __riscv_vfmax_vf_f32m4(value, params->parameters.MinMaxClip.f_min_value, vl);
    value                       = __riscv_vfmin_vf_f32m4(value, params->parameters.MinMaxClip.f_max_value, vl);
    return __riscv_vmerge_vvm_f32m4(value, original, nan, vl);
}

}  // namespace

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t n,
                       int64_t c,
                       int64_t c_start,
                       void *  epilogue) {
    static_assert(
        std::is_same_v<in_type, out_type> && (std::is_same_v<in_type, float> || std::is_same_v<in_type, _spe_fp16_>),
        "spekernel_ext::rvv::spe_reduce_avg_nc supports f32 and f16 only");
    static_assert(epilogue_type == EPILOGUE_TYPE_MINMAXCLIP,
                  "spekernel_ext::rvv::spe_reduce_avg_nc supports MINMAXCLIP only");
    (void) c_start;
    assert(n > 0);
    assert(c > 0);
    assert(in_stride[1] == static_cast<int64_t>(sizeof(in_type)));
    assert(out_stride[0] == static_cast<int64_t>(sizeof(out_type)));

    const auto * input      = reinterpret_cast<const int8_t *>(in) + in_offset;
    auto *       output     = reinterpret_cast<int8_t *>(out) + out_offset;
    const auto * params     = reinterpret_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const float  reciprocal = 1.0f / static_cast<float>(n);

    for (int64_t channel = 0; channel < c;) {
        const size_t vl =
            std::is_same_v<in_type, float> ? __riscv_vsetvl_e32m4(c - channel) : __riscv_vsetvl_e16m2(c - channel);
        vfloat32m4_t sum = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        for (int64_t reduce_index = 0; reduce_index < n; ++reduce_index) {
            const auto * row = input + reduce_index * in_stride[0] + channel * in_stride[1];
            if constexpr (std::is_same_v<in_type, float>) {
                sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(reinterpret_cast<const float *>(row), vl), vl);
            } else {
                const vfloat16m2_t value = __riscv_vle16_v_f16m2(reinterpret_cast<const _spe_fp16_ *>(row), vl);
                sum                      = __riscv_vfadd_vv_f32m4(sum, __riscv_vfwcvt_f_f_v_f32m4(value, vl), vl);
            }
        }

        const vfloat32m4_t average     = Clip(__riscv_vfmul_vf_f32m4(sum, reciprocal, vl), params, vl);
        auto *             destination = output + channel * out_stride[0];
        if constexpr (std::is_same_v<out_type, float>) {
            __riscv_vse32_v_f32m4(reinterpret_cast<float *>(destination), average, vl);
        } else {
            __riscv_vse16_v_f16m2(reinterpret_cast<_spe_fp16_ *>(destination), __riscv_vfncvt_f_f_w_f16m2(average, vl),
                                  vl);
        }
        channel += static_cast<int64_t>(vl);
    }
}

}  // namespace mlir::speir::spekernel_ext::rvv

#define INSTANTIATE_EXT_REDUCE_AVG_NC(type)                                                                        \
    template void mlir::speir::spekernel_ext::rvv::spe_reduce_avg_nc<type, type, EPILOGUE_TYPE_MINMAXCLIP>(        \
        void *, int64_t, const std::array<int64_t, 2> &, void *, int64_t, const std::array<int64_t, 2> &, int64_t, \
        int64_t, int64_t, void *);

INSTANTIATE_EXT_REDUCE_AVG_NC(float)
INSTANTIATE_EXT_REDUCE_AVG_NC(_spe_fp16_)

#undef INSTANTIATE_EXT_REDUCE_AVG_NC
